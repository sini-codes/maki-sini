//! Single-threaded ratatui event loop; the agent runs on tokio tasks off the UI thread.
//! `AgentHandles` bundles all channels to the agent. `dispatch()` processes
//! `Action`s returned by `App::update()`. Scroll and drag events are coalesced from
//! the queue to avoid jank.

#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub mod animation;
pub mod app;
mod appearance;
#[doc(hidden)]
pub mod bench_support;
pub mod chat;
mod clipboard;
mod clock;
mod color_compat;
mod components;
mod decor_worker;
pub use components::command::{BUILTIN_COMMANDS, BuiltinCommand, PluginAccess, SUBMITS_PROMPT};
pub use components::keybindings;
mod highlight;
pub use highlight::highlight_ansi;
pub mod image;
mod markdown;
pub use markdown::text_to_lines;
mod render_worker;
pub mod repaint;
mod selection;
pub mod splash;
mod storage_writer;
mod text_buffer;
mod theme;
mod trust_card;
mod tty_probe;
pub use theme::BUNDLED_THEMES;
pub use trust_card::ask_trust;
pub mod update;
pub mod wrap;

mod agent;
mod backend;
mod event_loop;
mod input;
mod present;
mod terminal;
mod terminal_image;

use std::time::Instant;

use color_eyre::Result;
use maki_agent::SessionMailbox;
use maki_agent::session::{StoreError, save_new};
use maki_lua::PackPlan;
use maki_storage::StateDir;
use maki_storage::blocking;
use maki_storage::history_store::{SessionHistoryStore, is_journal};
use maki_storage::id::MakiId;
use maki_storage::journal::{BranchId, EventId, MAIN_BRANCH_ID, ROOT_EVENT_ID};
use maki_storage::sessions::{SAVE_FAILED, SESSIONS_DIR, SessionClaim, SessionError};

/// The tabs keep their own name, but the type is the same one the drivers
/// persist, by construction rather than by coincidence.
pub use maki_agent::session::StoredSession as AppSession;

/// Initial v4 journal & compaction metadata pre-loaded off the UI thread so
/// `spawn_runtime`, `reattach_v4_lane`, and `restore_display` never perform
/// synchronous disk scans on the event loop thread.
#[derive(Debug, Clone, Default)]
pub struct InitialV4Meta {
    pub active_branch: BranchId,
    pub active_cursor: EventId,
    pub branch_name: Option<String>,
    pub has_nodes: bool,
    pub has_compaction_history: bool,
    pub exists_on_disk: bool,
}

impl InitialV4Meta {
    pub fn fresh() -> Self {
        Self {
            active_branch: MAIN_BRANCH_ID,
            active_cursor: ROOT_EVENT_ID,
            branch_name: None,
            has_nodes: false,
            has_compaction_history: false,
            exists_on_disk: false,
        }
    }

    pub fn from_store(store: &SessionHistoryStore, has_archives: bool) -> Self {
        let info = store.commit_info();
        let has_v4_compactions = !store.compaction_epochs(ROOT_EVENT_ID).is_empty();
        Self {
            active_branch: info.active_branch,
            active_cursor: info.active_cursor,
            branch_name: store.active_branch_name(),
            has_nodes: store.has_nodes(),
            has_compaction_history: has_archives || has_v4_compactions,
            exists_on_disk: true,
        }
    }

    pub fn load(id: MakiId, storage: &StateDir) -> Self {
        let sessions_dir = storage.path().join(SESSIONS_DIR);
        let exists_on_disk = sessions_dir.join(format!("{id}.jsonl")).exists();
        let has_archives = !AppSession::archive_windows_in(id, &sessions_dir).is_empty();
        if !exists_on_disk || !is_journal(&sessions_dir, id).unwrap_or(false) {
            // Never trigger `read_only_inspect` / `stage_legacy` on legacy v3 sessions.
            return Self {
                has_nodes: has_archives,
                has_compaction_history: has_archives,
                exists_on_disk,
                ..Self::fresh()
            };
        }
        if let Ok(view) = SessionHistoryStore::read_only_inspect(&sessions_dir, id) {
            Self::from_store(&view, has_archives)
        } else {
            Self {
                has_compaction_history: has_archives,
                exists_on_disk,
                ..Self::fresh()
            }
        }
    }
}

/// A session a tab has open, with the right to write it. Kept as one value so a
/// tab never gets a session without its claim, and the claim follows the
/// session across `/reload` and into every snapshot the storage writer queues.
pub struct OpenSession {
    pub session: AppSession,
    pub claim: SessionClaim,
    pub initial_v4: InitialV4Meta,
    /// Pre-opened v4 store from [`Self::load`] / [`Self::load_async`] so opening
    /// a v4 session replays the journal ONCE instead of reopening it in the lane.
    pub preopened_store: Option<Box<SessionHistoryStore>>,
}

impl OpenSession {
    pub fn fresh(model_spec: &str, cwd: &str, storage: &StateDir) -> Self {
        let claim = SessionClaim::fresh(storage);
        let mut session = AppSession::new(model_spec, cwd);
        session.id = claim.id();
        Self {
            session,
            claim,
            initial_v4: InitialV4Meta::fresh(),
            preopened_store: None,
        }
    }

    fn load_with_claim(claim: SessionClaim, storage: &StateDir) -> Result<Self, SessionError> {
        let id = claim.id();
        let sessions_dir = storage.ensure_subdir(SESSIONS_DIR)?;
        let has_archives = !AppSession::archive_windows_in(id, &sessions_dir).is_empty();
        if is_journal(&sessions_dir, id)? {
            let store = SessionHistoryStore::open_existing(&sessions_dir, claim.clone())?;
            let session = store.session_at(store.commit_info().active_cursor)?;
            let initial_v4 = InitialV4Meta::from_store(&store, has_archives);
            return Ok(Self {
                session,
                claim,
                initial_v4,
                preopened_store: Some(Box::new(store)),
            });
        }
        let session = AppSession::load_claimed(&claim, storage)?;
        let exists_on_disk = sessions_dir.join(format!("{id}.jsonl")).exists();
        let initial_v4 = InitialV4Meta {
            has_nodes: has_archives,
            has_compaction_history: has_archives,
            exists_on_disk,
            ..InitialV4Meta::fresh()
        };
        Ok(Self {
            session,
            claim,
            initial_v4,
            preopened_store: None,
        })
    }

    pub fn load(id: MakiId, storage: &StateDir) -> Result<Self, SessionError> {
        let claim = SessionClaim::acquire(id, storage)?;
        Self::load_with_claim(claim, storage)
    }

    /// [`Self::load`] with a busy claim waited out on the tokio timer. The
    /// parse is CPU work, so it still goes to the blocking pool.
    pub(crate) async fn load_async(id: MakiId, storage: StateDir) -> Result<Self, SessionError> {
        let claim = SessionClaim::acquire_async(id, &storage).await?;
        blocking(move || Self::load_with_claim(claim, &storage)).await
    }

    /// For a session no tab opens. The write lands before this returns, so a
    /// caller told the id already finds it in a listing.
    pub(crate) fn store(self, storage: &StateDir) -> Result<MakiId, StoreError> {
        save_new(self.session, &self.claim, storage)
    }
}

#[cfg(test)]
impl OpenSession {
    /// For sessions a test built by hand. Production code claims before it
    /// reads, see [`Self::load`].
    pub(crate) fn claimed(session: AppSession, storage: &StateDir) -> Self {
        let claim = SessionClaim::acquire(session.id, storage).expect("a session no test holds");
        let initial_v4 = InitialV4Meta::load(session.id, storage);
        Self {
            session,
            claim,
            initial_v4,
            preopened_store: None,
        }
    }
}

/// Width of the controlling terminal, if any. Answers even when stdout is
/// redirected, so callers that care gate on [`std::io::IsTerminal`].
pub fn terminal_width() -> Option<u16> {
    crossterm::terminal::size().ok().map(|(w, _)| w)
}

pub use event_loop::EventLoopParams;
pub use terminal::set_resume_token;

/// How a UI generation ended. On `Reload`, each tab carries its in-memory
/// session so the caller reopens everything without re-reading from disk, and
/// its claim, so no other process can take the session while the UI rebuilds,
/// and their mailboxes, which go back in as `EventLoopParams::handed_over`.
pub enum RunOutcome {
    Exit {
        session_id: Option<MakiId>,
        code: i32,
    },
    Reload {
        tabs: Vec<OpenSession>,
        focused: usize,
        pack: Option<PackPlan>,
        mailboxes: Vec<SessionMailbox>,
    },
}

pub async fn run(params: EventLoopParams, initial_prompt: Option<String>) -> Result<RunOutcome> {
    let report = {
        let (_guard, mut terminal) = terminal::TerminalGuard::init(params.max_log_bytes)?;
        color_compat::init();
        appearance::init(params.ui_config.theme.as_ref());
        terminal::detect_ctrl_h();
        let el = event_loop::EventLoop::new(&mut terminal, params).await?;
        el.run(initial_prompt).await?
    };
    // Nothing is going to ask for a file list after the last frame, and a walk
    // of a large tree has no business burning cores through teardown.
    maki_agent::cancel_walks();
    let event_loop::ShutdownReport {
        exit,
        tabs,
        focused,
        focused_has_durable_history,
        unsaved,
        mailboxes,
    } = report;
    for id in unsaved {
        eprintln!("{SAVE_FAILED}{id}");
    }
    Ok(match exit {
        components::ExitRequest::Reload => RunOutcome::Reload {
            tabs,
            focused,
            pack: None,
            mailboxes,
        },
        components::ExitRequest::Pack(request) => RunOutcome::Reload {
            tabs,
            focused,
            pack: Some(request),
            mailboxes,
        },
        exit => {
            let session_id = tabs
                .get(focused)
                .filter(|tab| focused_has_durable_history || app::session_has_content(&tab.session))
                .map(|tab| tab.session.id);
            let started = Instant::now();
            drop(tabs);
            tracing::info!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                "session buffers dropped"
            );
            RunOutcome::Exit {
                session_id,
                code: exit.code(),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{AppSession, InitialV4Meta};
    use maki_providers::Message;
    use maki_storage::StateDir;
    use maki_storage::journal::{MAIN_BRANCH_ID, ROOT_EVENT_ID};
    use maki_storage::sessions::{SESSIONS_DIR, SessionClaim};
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn initial_v4_meta_load_on_legacy_v3_with_archives_skips_stage_legacy() {
        let tmp = tempdir().unwrap();
        let storage = StateDir::from_path(tmp.path().to_path_buf());
        let mut session = AppSession::new("anthropic/claude-opus-4-6", "/tmp/legacy");
        let id = session.id;
        let claim = SessionClaim::acquire(id, &storage).unwrap();
        session.push_message(Message::user("window 1".into()));
        session.save(&claim, &storage).unwrap();
        // Force an archive window creation by replacing messages.
        session.replace_messages(vec![Message::user("window 2".into())]);
        session.save(&claim, &storage).unwrap();

        let sessions_dir = storage.path().join(SESSIONS_DIR);
        let archive_dir = sessions_dir.join("archive").join(id.to_string());
        let archive_jsonl = archive_dir.join("1.jsonl");
        assert!(archive_jsonl.exists());
        // Corrupt the archived JSONL payload (keeping .meta intact): if
        // `InitialV4Meta::load` ran `stage_legacy`, it would read and fail on this file.
        fs::write(&archive_jsonl, "{corrupt legacy archive\n").unwrap();
        let active_before = fs::read(sessions_dir.join(format!("{id}.jsonl"))).unwrap();

        let meta = InitialV4Meta::load(id, &storage);
        assert_eq!(meta.active_branch, MAIN_BRANCH_ID);
        assert_eq!(meta.active_cursor, ROOT_EVENT_ID);
        assert!(meta.has_nodes);
        assert!(meta.has_compaction_history);
        assert!(meta.exists_on_disk);
        assert_eq!(
            fs::read(sessions_dir.join(format!("{id}.jsonl"))).unwrap(),
            active_before,
            "InitialV4Meta::load must never mutate legacy v3 files"
        );
    }
}
