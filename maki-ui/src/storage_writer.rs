//! Coalescing write-behind cache with incremental JSONL persistence and
//! authoritative per-session FIFO v4 journal writer lanes.
//!
//! Legacy paths post session snapshots keyed by session id; the writer task
//! drains the newest snapshot of every session per wake and performs O(delta)
//! appends. Deletes travel through the same per-session slot as saves, so
//! whichever the app asked for last is what reaches disk.
//!
//! Live v4 sessions instead open a dedicated FIFO writer lane owning
//! `SessionHistoryStore`. Semantic `HistoryOp`s (messages, frames, compactions,
//! tool outputs, branch summaries, checkouts, labels, flush barriers) are
//! committed in strict order via `SessionHistoryStore::apply_ops` — never
//! coalesced through the legacy snapshot map. Only UI metadata/draft updates
//! coalesce between barriers.
//!
//! Other state files have no session to coalesce under, so they ride the
//! wake itself as one-off jobs and land in the order they were queued.

use std::collections::{HashMap, HashSet};
use std::io;
use std::mem;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use maki_agent::{ContextRewriteItem, HistoryOp, HistorySink, UNAVAILABLE_RESULT, close_dangling_tool_calls};
use maki_providers::Message;
use maki_storage::catalog::MAX_SNIPPET_CHARS;
use maki_storage::frame::StoredFrame;
use maki_storage::history_store::{SessionHistoryStore, message_details, message_details_with_flags};
use maki_storage::id::MakiId;
use maki_storage::journal::{
    BranchId, CommitInfo, ContextItemRef, EventId, JournalError, JournalRecord, ROOT_EVENT_ID,
    Transaction,
};
use maki_storage::sessions::{SESSIONS_DIR, SessionClaim, SessionError, SessionMeta};
use maki_storage::{StateDir, StorageError, blocking, now_epoch};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tracing::warn;

use crate::AppSession;

const SAVE_FAILED_PREFIX: &str = "Session save failed";
const SAVE_RECOVERED: &str = "Session save recovered";
const LANE_CLOSED_ERR: &str = "v4 history writer lane closed";
const LANE_POISONED_PREFIX: &str = "v4 history writer lane poisoned after prior failure";

type Pending = Arc<Mutex<HashMap<MakiId, Entry>>>;
type ClosingLanes = Arc<Mutex<HashMap<MakiId, Vec<JoinHandle<Option<MakiId>>>>>>;
type LaneActivity = Arc<Mutex<HashSet<MakiId>>>;

type DeleteCallback = Box<dyn FnOnce(Result<(), SessionError>) + Send>;

type Job = Box<dyn FnOnce(&StateDir) + Send>;

/// Metadata & UI state snapshot sent from `App::checkpoint` for a v4 session.
/// Only metadata/draft/usage/subagent state rides here — never semantic messages.
#[derive(Debug, Clone)]
pub struct V4MetaUpdate {
    pub title: String,
    pub updated_at: u64,
    pub cwd: String,
    pub model: String,
    pub session_meta: SessionMeta,
    pub checkpoint_extra: Value,
    pub subagent_messages: HashMap<String, Vec<Message>>,
}

/// Request to execute a custom `SessionHistoryStore` transaction on the lane's
/// authoritative store (e.g. branch allocation + checkout, atomic checkout +
/// branch summary commit, or reading the committed `CommitInfo` / `session_at`).
pub type StoreTx = Box<dyn FnOnce(&mut SessionHistoryStore) -> Result<(), String> + Send>;

pub enum LaneCommand {
    Meta(Box<V4MetaUpdate>),
    RunStore(StoreTx, oneshot::Sender<Result<(), String>>),
    Close(oneshot::Sender<Result<(), String>>),
}

#[derive(Clone)]
pub struct V4SessionLane {
    id: MakiId,
    tx: UnboundedSender<LaneCommand>,
    sink: HistorySink,
}

impl V4SessionLane {
    pub fn id(&self) -> MakiId {
        self.id
    }

    pub fn sink(&self) -> HistorySink {
        self.sink.clone()
    }

    pub fn send_meta(&self, meta: V4MetaUpdate) {
        let _ = self.tx.send(LaneCommand::Meta(Box::new(meta)));
    }

    pub async fn flush(&self) -> Result<(), String> {
        self.sink.flush().await
    }

    /// Execute an authoritative store operation in FIFO order after all prior
    /// `HistoryOp`s and coalesced metadata updates.
    pub async fn run_store<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut SessionHistoryStore) -> Result<R, String> + Send + 'static,
    ) -> Result<R, String> {
        let (val_tx, val_rx) = oneshot::channel::<R>();
        let (done_tx, done_rx) = oneshot::channel();
        let job: StoreTx = Box::new(move |store| {
            let result = f(store)?;
            let _ = val_tx.send(result);
            Ok(())
        });
        self.tx
            .send(LaneCommand::RunStore(job, done_tx))
            .map_err(|_| LANE_CLOSED_ERR.to_owned())?;
        done_rx
            .await
            .map_err(|_| LANE_CLOSED_ERR.to_owned())??;
        val_rx.await.map_err(|_| LANE_CLOSED_ERR.to_owned())
    }

    /// Flush and close this lane, releasing its `SessionHistoryStore` and claim.
    pub async fn close(&self) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(LaneCommand::Close(tx)).is_err() {
            return Ok(());
        }
        rx.await.map_err(|_| LANE_CLOSED_ERR.to_owned())?
    }
}

pub struct V4LaneSpec {
    pub id: MakiId,
    pub claim: SessionClaim,
    pub cwd: String,
    pub model: String,
    pub created_at: u64,
    /// Optional initial seed when opening a brand-new or forked/imported session
    /// that already carries messages in memory but has no journal on disk yet.
    pub seed_session: Option<Arc<AppSession>>,
    /// Already-opened v4 store from `OpenSession::load` to avoid replaying the
    /// journal a second time when opening the lane.
    pub preopened_store: Option<Box<SessionHistoryStore>>,
    /// Already-persisted subagent message counts on resume so the first meta
    /// checkpoint does not re-emit unchanged subagent transcripts.
    pub initial_subagent_counts: HashMap<String, usize>,
}

enum Wake {
    Flush,
    Run(Job),
}

/// One slot per session, holding whatever the app asked for last. Deletes
/// used to ride a side channel, where a flush queued before a delete could
/// drain a save enqueued after it, so the delete unlinked a session the app
/// had just saved.
enum Entry {
    Save(Arc<AppSession>, SessionClaim),
    /// The claim when the caller holds one. Acquiring it again here would
    /// conflict with that holder, since a lock is per open file.
    /// `closing` holds any in-flight v4 lane tasks for this session that MUST
    /// finish and release their store/claim before deletion touches disk.
    Delete(
        Option<SessionClaim>,
        Vec<JoinHandle<Option<MakiId>>>,
        DeleteCallback,
    ),
}

struct LaneHandle {
    tx: UnboundedSender<LaneCommand>,
    task: JoinHandle<Option<MakiId>>,
}

pub struct StorageWriter {
    dir: StateDir,
    warn_tx: UnboundedSender<String>,
    pending: Pending,
    wake: UnboundedSender<Wake>,
    /// Not aborted on drop: a writer let go without [`Self::shutdown`] still
    /// drains what was queued, as long as the runtime lives.
    task: JoinHandle<Vec<MakiId>>,
    lanes: Arc<Mutex<HashMap<MakiId, LaneHandle>>>,
    /// Lanes that have been asked to close via [`Self::close_v4_lane`], kept so
    /// subsequent deletes, re-opens, and shutdown can fence on their termination.
    closing_lanes: ClosingLanes,
}

impl StorageWriter {
    /// Spawns the writer task, so it needs a runtime.
    pub fn new(dir: StateDir, warn_tx: UnboundedSender<String>) -> Self {
        let pending: Pending = Arc::default();
        let writer_pending = Arc::clone(&pending);
        let (wake, mut wake_rx) = unbounded_channel::<Wake>();
        let writer_dir = dir.clone();
        let writer_warn = warn_tx.clone();

        let task = tokio::spawn(async move {
            let mut writer = Writer {
                dir: writer_dir,
                warn_tx: writer_warn,
                failing: HashSet::new(),
            };
            while let Some(wake) = wake_rx.recv().await {
                match wake {
                    Wake::Flush => writer = writer.flushed(&writer_pending).await,
                    Wake::Run(job) => {
                        let dir = writer.dir.clone();
                        blocking(move || job(&dir)).await;
                    }
                }
            }
            writer
                .flushed(&writer_pending)
                .await
                .failing
                .into_iter()
                .collect()
        });

        Self {
            dir,
            warn_tx,
            pending,
            wake,
            task,
            lanes: Arc::default(),
            closing_lanes: Arc::default(),
        }
    }

    /// Open (or attach) a per-session FIFO v4 writer lane owning
    /// `SessionHistoryStore::open_claimed`.
    ///
    /// Semantic `HistoryOp`s flow through the returned `HistorySink` directly
    /// into the lane task (no detached forwarder), and are drained strictly
    /// before any `RunStore` or `Close` command completes.
    pub fn open_v4_lane(&self, spec: V4LaneSpec) -> V4SessionLane {
        let id = spec.id;
        // Close any previously open lane for this session and chain its join
        // handle so the new lane waits for the old lane to finish cleanly.
        self.close_v4_lane(id);
        let prev_tasks = self
            .closing_lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
            .unwrap_or_default();

        let (cmd_tx, cmd_rx) = unbounded_channel::<LaneCommand>();
        let (op_tx, op_rx) = unbounded_channel::<HistoryOp>();
        let sink = HistorySink::new(op_tx);

        let sessions_dir = self.dir.path().join(SESSIONS_DIR);
        let warn_tx = self.warn_tx.clone();
        let task = tokio::spawn(run_v4_lane(
            sessions_dir,
            spec,
            prev_tasks,
            op_rx,
            cmd_rx,
            warn_tx,
        ));

        let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        lanes.insert(
            id,
            LaneHandle {
                tx: cmd_tx.clone(),
                task,
            },
        );

        V4SessionLane {
            id,
            tx: cmd_tx,
            sink,
        }
    }

    /// Close a session's v4 lane if open (e.g. before deleting or replacing).
    /// Retains the lane's `JoinHandle` in `closing_lanes` so `delete`,
    /// `open_v4_lane`, and `shutdown` fence on full lane termination.
    pub fn close_v4_lane(&self, id: MakiId) {
        let handle = self
            .lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        if let Some(handle) = handle {
            let (tx, _rx) = oneshot::channel();
            let _ = handle.tx.send(LaneCommand::Close(tx));
            drop(handle.tx);
            let mut closing = self
                .closing_lanes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            closing.entry(id).or_default().push(handle.task);
        }
    }

    /// Close a session's v4 lane and await its full termination (returning
    /// `Some(id)` if the lane exited in a failed/poisoned state).
    #[cfg(test)]
    pub async fn close_v4_lane_and_wait(&self, id: MakiId) -> Option<MakiId> {
        self.close_v4_lane(id);
        let tasks = self
            .closing_lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
            .unwrap_or_default();
        let mut failed = None;
        for task in tasks {
            match task.await {
                Ok(Some(fid)) => failed = Some(fid),
                Ok(None) => {}
                Err(_) => failed = Some(id),
            }
        }
        failed
    }

    pub fn send(&self, session: Arc<AppSession>, claim: SessionClaim) {
        self.enqueue(session.id, Entry::Save(session, claim));
    }

    /// Delete a session's files on the writer task; `done` fires there, so
    /// callers never block on disk. Deleting a session that was never written
    /// reports success, and a save enqueued afterwards supersedes the delete.
    /// Any open/closing v4 lane for `id` is closed and awaited before files
    /// are removed so deletion can never race in-flight journal writes.
    pub fn delete(
        &self,
        id: MakiId,
        claim: Option<SessionClaim>,
        done: impl FnOnce(Result<(), SessionError>) + Send + 'static,
    ) {
        self.close_v4_lane(id);
        let closing_tasks = self
            .closing_lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
            .unwrap_or_default();
        self.enqueue(id, Entry::Delete(claim, closing_tasks, Box::new(done)));
    }

    /// Runs `job` on the writer task after every job queued before it, and
    /// before [`Self::shutdown`] returns.
    pub fn persist(&self, job: impl FnOnce(&StateDir) + Send + 'static) {
        let _ = self.wake.send(Wake::Run(Box::new(job)));
    }

    fn enqueue(&self, id: MakiId, entry: Entry) {
        lock(&self.pending).insert(id, entry);
        if self.wake.send(Wake::Flush).is_err()
            && let Some(Entry::Delete(_, _, done)) = lock(&self.pending).remove(&id)
        {
            done(Err(writer_gone()));
        }
    }

    /// Returns every session whose last write never reached disk — including
    /// any lane or legacy session still in-flight/unacknowledged when `limit`
    /// expires.
    #[must_use]
    pub async fn shutdown(self, limit: Duration) -> Vec<MakiId> {
        let lane_handles: Vec<(MakiId, LaneHandle)> = {
            let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
            lanes.drain().collect()
        };
        let closing_handles: Vec<(MakiId, Vec<JoinHandle<Option<MakiId>>>)> = {
            let mut closing = self
                .closing_lanes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            closing.drain().collect()
        };

        let in_flight: LaneActivity = Arc::default();
        {
            let mut active = in_flight.lock().unwrap_or_else(|e| e.into_inner());
            for (id, _) in &lane_handles {
                active.insert(*id);
            }
            for (id, tasks) in &closing_handles {
                if !tasks.is_empty() {
                    active.insert(*id);
                }
            }
            for (id, entry) in lock(&self.pending).iter() {
                if matches!(entry, Entry::Save(..)) {
                    active.insert(*id);
                }
            }
        }

        for (_, handle) in &lane_handles {
            let (tx, _rx) = oneshot::channel();
            let _ = handle.tx.send(LaneCommand::Close(tx));
        }
        drop(self.wake);

        let failed_so_far: LaneActivity = Arc::default();
        let drain_in_flight = Arc::clone(&in_flight);
        let drain_failed = Arc::clone(&failed_so_far);
        let pending_ref = Arc::clone(&self.pending);

        let drain_all = async move {
            let mut failing = match self.task.await {
                Ok(f) => f,
                Err(error) => {
                    warn!(%error, "storage writer stopped before it drained");
                    Vec::new()
                }
            };
            {
                let mut fset = drain_failed.lock().unwrap_or_else(|e| e.into_inner());
                for id in &failing {
                    fset.insert(*id);
                }
            }
            for (id, handle) in lane_handles {
                drop(handle.tx);
                match handle.task.await {
                    Ok(Some(failed_id)) => {
                        drain_failed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(failed_id);
                        if !failing.contains(&failed_id) {
                            failing.push(failed_id);
                        }
                    }
                    Ok(None) => {
                        drain_in_flight
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&id);
                    }
                    Err(error) => {
                        warn!(%error, %id, "v4 storage lane task failed during shutdown");
                        drain_failed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(id);
                        if !failing.contains(&id) {
                            failing.push(id);
                        }
                    }
                }
            }
            for (id, tasks) in closing_handles {
                let mut lane_failed = false;
                for task in tasks {
                    match task.await {
                        Ok(Some(failed_id)) => {
                            lane_failed = true;
                            drain_failed
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(failed_id);
                            if !failing.contains(&failed_id) {
                                failing.push(failed_id);
                            }
                        }
                        Ok(None) => {}
                        Err(error) => {
                            lane_failed = true;
                            warn!(%error, %id, "closing v4 lane task failed during shutdown");
                            drain_failed
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(id);
                            if !failing.contains(&id) {
                                failing.push(id);
                            }
                        }
                    }
                }
                if !lane_failed {
                    drain_in_flight
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id);
                }
            }
            failing
        };

        match timeout(limit, drain_all).await {
            Ok(failing) => failing,
            Err(_) => {
                warn!("storage writer did not drain within {limit:?}");
                let mut unsaved: HashSet<MakiId> = in_flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .copied()
                    .collect();
                unsaved.extend(
                    failed_so_far
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .iter()
                        .copied(),
                );
                for (id, entry) in lock(&pending_ref).iter() {
                    if matches!(entry, Entry::Save(..)) {
                        unsaved.insert(*id);
                    }
                }
                unsaved.into_iter().collect()
            }
        }
    }
}

struct V4LaneState {
    sessions_dir: PathBuf,
    id: MakiId,
    claim: SessionClaim,
    cwd: String,
    model: String,
    created_at: u64,
    seed_session: Option<Arc<AppSession>>,
    store: Option<SessionHistoryStore>,
    current_frame_id: u64,
    last_frame: Option<StoredFrame>,
    pending_meta: Option<V4MetaUpdate>,
    saved_subagent_counts: HashMap<String, usize>,
    failing: bool,
    /// Set permanently when a semantic commit or initial seed fails. Once set,
    /// `failing` can NEVER be cleared, subsequent mutations are refused, and
    /// `Flush` / `Close` return `Err(...)`.
    poisoned_err: Option<String>,
    warn_tx: UnboundedSender<String>,
}

impl V4LaneState {
    fn new(sessions_dir: PathBuf, spec: V4LaneSpec, warn_tx: UnboundedSender<String>) -> Self {
        let preopened_store = spec.preopened_store.map(|b| *b);
        let (current_frame_id, last_frame) = match preopened_store.as_ref() {
            Some(store) => {
                let cursor = store.commit_info().active_cursor;
                let fid = store.current_frame_id(cursor);
                let frame = store.load_frame(fid);
                (fid, frame)
            }
            None => (0, None),
        };
        Self {
            sessions_dir,
            id: spec.id,
            claim: spec.claim,
            cwd: spec.cwd,
            model: spec.model,
            created_at: spec.created_at,
            seed_session: spec.seed_session,
            store: preopened_store,
            current_frame_id,
            last_frame,
            pending_meta: None,
            saved_subagent_counts: spec.initial_subagent_counts,
            failing: false,
            poisoned_err: None,
            warn_tx,
        }
    }

    fn check_not_poisoned(&self) -> Result<(), String> {
        if let Some(ref err) = self.poisoned_err {
            return Err(format!("{LANE_POISONED_PREFIX}: {err}"));
        }
        Ok(())
    }

    fn poison(&mut self, err: String) -> Result<(), String> {
        warn!(error = %err, id = %self.id, "v4 session semantic write failed; poisoning lane");
        if self.poisoned_err.is_none() {
            self.poisoned_err = Some(err.clone());
        }
        if !self.failing {
            self.failing = true;
            let _ = self.warn_tx.send(format!("{SAVE_FAILED_PREFIX}: {err}"));
        }
        Err(err)
    }

    fn report_meta(&mut self, result: Result<(), String>) -> Result<(), String> {
        match result {
            Ok(()) => {
                // Only clear `failing` if no semantic op or seed was ever lost.
                if self.failing && self.poisoned_err.is_none() {
                    self.failing = false;
                    let _ = self.warn_tx.send(SAVE_RECOVERED.to_owned());
                }
                Ok(())
            }
            Err(err) => {
                warn!(error = %err, id = %self.id, "v4 session meta write failed");
                if !self.failing {
                    self.failing = true;
                    let _ = self.warn_tx.send(format!("{SAVE_FAILED_PREFIX}: {err}"));
                }
                Err(err)
            }
        }
    }

    fn report_semantic(&mut self, result: Result<(), String>) -> Result<(), String> {
        match result {
            Ok(()) => Ok(()),
            Err(err) => self.poison(err),
        }
    }

    fn ensure_open(&mut self) -> Result<&mut SessionHistoryStore, String> {
        self.check_not_poisoned()?;
        if self.store.is_none() {
            std::fs::create_dir_all(&self.sessions_dir).map_err(|e| e.to_string())?;
            let mut store = SessionHistoryStore::open_claimed(
                &self.sessions_dir,
                self.claim.clone(),
                &self.cwd,
                &self.model,
                self.created_at,
            )
            .map_err(|e| e.to_string())?;

            // If this lane was seeded with in-memory messages (e.g. a fork or
            // imported session whose journal is brand new / empty), materialize
            // them into the v4 journal once. Retain `seed_session` on failure so
            // it is never silently consumed without reaching disk!
            if let Some(ref seed) = self.seed_session {
                if !store.has_nodes() && !seed.messages().is_empty() {
                    seed_initial_session(&mut store, seed).map_err(|e| e.to_string())?;
                }
                self.seed_session = None;
            }

            let cursor = store.commit_info().active_cursor;
            self.current_frame_id = store.current_frame_id(cursor);
            self.last_frame = store.load_frame(self.current_frame_id);
            self.store = Some(store);
        }
        Ok(self.store.as_mut().expect("store initialized"))
    }

    fn flush_seed_and_meta(&mut self) -> Result<(), String> {
        self.check_not_poisoned()?;
        // If a forked/imported seed is still waiting to land, materialize it
        // durably even when no meta update arrived yet.
        if self.seed_session.is_some()
            && let Err(err) = self.ensure_open()
        {
            return self.poison(err);
        }
        self.flush_pending_meta()
    }

    fn flush_pending_meta(&mut self) -> Result<(), String> {
        self.check_not_poisoned()?;
        let Some(meta) = self.pending_meta.take() else {
            return Ok(());
        };
        // Avoid materializing an empty journal file solely for UI draft/meta on
        // a brand-new blank session that has never had any durable history.
        let exists_on_disk = self
            .sessions_dir
            .join(format!("{}.jsonl", self.id))
            .exists();
        if self.store.is_none() && !exists_on_disk && self.seed_session.is_none() {
            return Ok(());
        }

        let saved_subagents = self.saved_subagent_counts.clone();
        let store = match self.ensure_open() {
            Ok(s) => s,
            Err(err) => {
                self.pending_meta = Some(meta);
                return self.report_meta(Err(err));
            }
        };
        let active_cursor = store.commit_info().active_cursor;
        let result = store.apply_ops(|tx| {
            if active_cursor != ROOT_EVENT_ID {
                for (sub_id, msgs) in &meta.subagent_messages {
                    let prev_len = saved_subagents.get(sub_id).copied().unwrap_or(0);
                    if msgs.len() != prev_len {
                        let payload = write_json(tx, &serde_json::to_value(msgs)?)?;
                        tx.append(JournalRecord::Subagent {
                            seq: tx.next_seq(),
                            parent_tool_id: sub_id.clone(),
                            node_id: active_cursor,
                            payload,
                        })?;
                    }
                }
                let payload = write_json(tx, &meta.checkpoint_extra)?;
                tx.append(JournalRecord::Checkpoint {
                    seq: tx.next_seq(),
                    node_id: active_cursor,
                    payload,
                })?;
            }
            tx.append(JournalRecord::Meta {
                seq: tx.next_seq(),
                title: meta.title.clone(),
                updated_at: meta.updated_at,
                cwd: Some(meta.cwd.clone()),
                model: Some(meta.model.clone()),
                session_meta: Some(meta.session_meta.clone()),
            })
        });
        match result {
            Ok(_) => {
                for (sub_id, msgs) in &meta.subagent_messages {
                    self.saved_subagent_counts.insert(sub_id.clone(), msgs.len());
                }
                self.report_meta(Ok(()))
            }
            Err(err) => {
                // Keep pending_meta so a later flush or shutdown can retry.
                self.pending_meta = Some(meta);
                self.report_meta(Err(err.to_string()))
            }
        }
    }

    fn apply_history_op(&mut self, op: HistoryOp) -> Result<(), String> {
        match op {
            HistoryOp::Flush(ack) => {
                let res = self.flush_seed_and_meta();
                let _ = ack.send(res.clone());
                res
            }
            HistoryOp::PushMessage {
                message,
                frame,
                files,
                tools,
            } => {
                self.check_not_poisoned()?;
                let res = self.commit_push_message(message, frame, files, tools);
                self.report_semantic(res)
            }
            HistoryOp::SetFrame { frame, model } => {
                self.check_not_poisoned()?;
                let res = self.commit_set_frame(frame, model);
                self.report_semantic(res)
            }
            HistoryOp::RewriteContext {
                reason,
                frame,
                model,
                items,
            } => {
                self.check_not_poisoned()?;
                let res = self.commit_rewrite_context(reason, frame, model, items);
                self.report_semantic(res)
            }
            HistoryOp::Compaction {
                reason,
                frame,
                head,
                tail,
                carry_from,
                lead,
                tokens_before,
                tokens_after,
            } => {
                self.check_not_poisoned()?;
                let res = self.commit_compaction(
                    reason,
                    frame,
                    head,
                    tail,
                    carry_from,
                    lead,
                    tokens_before,
                    tokens_after,
                );
                self.report_semantic(res)
            }
            HistoryOp::ToolOutput {
                tool_use_id,
                tool_name,
                is_error,
                output,
            } => {
                self.check_not_poisoned()?;
                let res = self.commit_tool_output(tool_use_id, tool_name, is_error, output);
                self.report_semantic(res)
            }
            HistoryOp::BranchSummary {
                from_id,
                lca_id,
                destination,
                model,
                summary_text,
                message,
                files,
            } => {
                self.check_not_poisoned()?;
                let res = self.commit_branch_summary(
                    from_id,
                    lca_id,
                    destination,
                    model,
                    summary_text,
                    message,
                    files,
                );
                self.report_semantic(res)
            }
            HistoryOp::Checkout { branch_id, cursor } => {
                self.check_not_poisoned()?;
                let res = self.commit_checkout(branch_id, cursor);
                self.report_semantic(res)
            }
            HistoryOp::Label { target, key, value } => {
                self.check_not_poisoned()?;
                let res = self.commit_label(target, key, value);
                self.report_semantic(res)
            }
        }
    }

    fn commit_set_frame(&mut self, frame: Arc<StoredFrame>, model: String) -> Result<(), String> {
        if self.last_frame.as_ref() == Some(frame.as_ref()) && self.current_frame_id != 0 {
            return Ok(());
        }
        let store = self.ensure_open()?;
        let next_id = store.next_frame_id();
        store
            .apply_ops(|tx| tx.append_frame(next_id, &frame, model))
            .map_err(|e| e.to_string())?;
        self.current_frame_id = next_id;
        self.last_frame = Some((*frame).clone());
        Ok(())
    }

    fn commit_rewrite_context(
        &mut self,
        reason: &'static str,
        frame: Option<Arc<StoredFrame>>,
        model: Option<String>,
        items: Vec<ContextRewriteItem>,
    ) -> Result<(), String> {
        let model = model.unwrap_or_else(|| self.model.clone());
        let last_frame = self.last_frame.clone();
        let current_frame_id = self.current_frame_id;
        let store = self.ensure_open()?;
        let info = store.commit_info().clone();
        if info.active_cursor == ROOT_EVENT_ID {
            if let Some(f) = frame {
                return self.commit_set_frame(f, model);
            }
            return Ok(());
        }
        let mut frame_id = if current_frame_id != 0 {
            current_frame_id
        } else {
            store.current_frame_id(info.active_cursor)
        };
        let need_frame = frame
            .as_ref()
            .is_some_and(|f| frame_id == 0 || last_frame.as_ref() != Some(f.as_ref()));
        let allocated_frame_id = if need_frame {
            store.next_frame_id()
        } else {
            frame_id
        };
        let projected = store
            .project_context_refs(info.active_cursor)
            .map_err(|e| e.to_string())?;
        let new_event_id = info.last_event_id.saturating_add(1);
        let ts = now_millis_u64();
        let preview = if reason == "frame_update" {
            "Frame updated".to_owned()
        } else {
            "Context rewritten".to_owned()
        };

        store
            .apply_ops(|tx| {
                if need_frame && let Some(ref f) = frame {
                    tx.append_frame(allocated_frame_id, f, model)?;
                    frame_id = allocated_frame_id;
                }
                let mut tail_refs = Vec::with_capacity(items.len());
                for item in &items {
                    tail_refs.push(resolve_context_item(tx, &projected.items, item)?);
                }
                tx.append(JournalRecord::Compaction {
                    id: new_event_id,
                    parent_id: info.active_cursor,
                    branch_id: info.active_branch,
                    ts,
                    source_tip: info.active_cursor,
                    reason: reason.to_owned(),
                    frame_id,
                    head: Vec::new(),
                    tail: tail_refs,
                    carry_from: 0,
                    lead: 0,
                    tokens_before: 0,
                    tokens_after: 0,
                    preview,
                })
            })
            .map_err(|e| e.to_string())?;

        if need_frame && let Some(ref f) = frame {
            self.current_frame_id = allocated_frame_id;
            self.last_frame = Some((**f).clone());
        }
        Ok(())
    }

    fn commit_push_message(
        &mut self,
        message: Message,
        frame: Option<Arc<StoredFrame>>,
        files: Vec<String>,
        tools: Vec<String>,
    ) -> Result<(), String> {
        let model = self.model.clone();
        let last_frame = self.last_frame.clone();
        let current_frame_id = self.current_frame_id;
        let store = self.ensure_open()?;
        let info = store.commit_info().clone();
        let mut frame_id = if current_frame_id != 0 {
            current_frame_id
        } else {
            store.current_frame_id(info.active_cursor)
        };
        let need_frame = frame
            .as_ref()
            .is_some_and(|f| frame_id == 0 || last_frame.as_ref() != Some(f.as_ref()));
        let allocated_frame_id = if need_frame {
            store.next_frame_id()
        } else {
            frame_id
        };
        let msg_val = serde_json::to_value(&message).map_err(|e| e.to_string())?;
        let (role, preview, det_files, det_tools, flags) = message_details_with_flags(&msg_val);
        let merged_files = if files.is_empty() { det_files } else { files };
        let merged_tools = if tools.is_empty() { det_tools } else { tools };
        let new_event_id = info.last_event_id.saturating_add(1);
        let ts = now_millis_u64();

        store
            .apply_ops(|tx| {
                if need_frame && let Some(ref f) = frame {
                    tx.append_frame(allocated_frame_id, f, model)?;
                    frame_id = allocated_frame_id;
                }
                let payload = write_json(tx, &msg_val)?;
                tx.append(JournalRecord::Message {
                    id: new_event_id,
                    parent_id: info.active_cursor,
                    branch_id: info.active_branch,
                    ts,
                    role,
                    flags,
                    frame_id,
                    preview,
                    payload,
                    files: merged_files,
                    tools: merged_tools,
                })
            })
            .map_err(|e| e.to_string())?;

        if need_frame && let Some(ref f) = frame {
            self.current_frame_id = allocated_frame_id;
            self.last_frame = Some((**f).clone());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_compaction(
        &mut self,
        reason: maki_agent::CompactReason,
        frame: Arc<StoredFrame>,
        head: Vec<ContextRewriteItem>,
        tail: Vec<ContextRewriteItem>,
        carry_from: usize,
        lead: usize,
        tokens_before: u32,
        tokens_after: u32,
    ) -> Result<(), String> {
        let model = self.model.clone();
        let store = self.ensure_open()?;
        let info = store.commit_info().clone();
        let projected = store
            .project_context_refs(info.active_cursor)
            .map_err(|e| e.to_string())?;
        let frame_id = store.next_frame_id();
        let new_event_id = info.last_event_id.saturating_add(1);
        let ts = now_millis_u64();
        let reason_str = format!("{reason:?}").to_lowercase();
        let preview = head
            .first()
            .and_then(|item| {
                serde_json::to_value(&item.message)
                    .ok()
                    .map(|v| message_details(&v).1)
            })
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| "Compaction summary".to_owned());

        store
            .apply_ops(|tx| {
                tx.append_frame(frame_id, &frame, model)?;
                let mut head_refs = Vec::with_capacity(head.len());
                for item in &head {
                    head_refs.push(resolve_context_item(tx, &projected.items, item)?);
                }
                let mut tail_refs = Vec::with_capacity(tail.len());
                for item in &tail {
                    tail_refs.push(resolve_context_item(tx, &projected.items, item)?);
                }
                tx.append(JournalRecord::Compaction {
                    id: new_event_id,
                    parent_id: info.active_cursor,
                    branch_id: info.active_branch,
                    ts,
                    source_tip: info.active_cursor,
                    reason: reason_str,
                    frame_id,
                    head: head_refs,
                    tail: tail_refs,
                    carry_from,
                    lead,
                    tokens_before,
                    tokens_after,
                    preview,
                })
            })
            .map_err(|e| e.to_string())?;

        self.current_frame_id = frame_id;
        self.last_frame = Some((*frame).clone());
        Ok(())
    }

    fn commit_tool_output(
        &mut self,
        tool_use_id: String,
        tool_name: String,
        is_error: bool,
        output: Arc<maki_agent::ToolOutput>,
    ) -> Result<(), String> {
        let store = self.ensure_open()?;
        let active_cursor = store.commit_info().active_cursor;
        if active_cursor == ROOT_EVENT_ID {
            return Ok(());
        }
        let val = serde_json::to_value(output.as_ref()).map_err(|e| e.to_string())?;
        let preview = val
            .as_str()
            .or_else(|| val["text"].as_str())
            .unwrap_or_default()
            .chars()
            .take(MAX_SNIPPET_CHARS)
            .collect::<String>();
        store
            .apply_ops(|tx| {
                let payload = write_json(tx, &val)?;
                tx.append(JournalRecord::Output {
                    seq: tx.next_seq(),
                    tool_use_id,
                    node_id: active_cursor,
                    tool_name,
                    is_error,
                    preview,
                    payload,
                })
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_branch_summary(
        &mut self,
        from_id: EventId,
        lca_id: EventId,
        destination: EventId,
        model: String,
        summary_text: String,
        message: Message,
        files: Vec<String>,
    ) -> Result<(), String> {
        let store = self.ensure_open()?;
        let info = store.commit_info().clone();
        let new_event_id = info.last_event_id.saturating_add(1);
        let ts = now_millis_u64();
        let summary_preview: String = summary_text
            .trim()
            .chars()
            .take(MAX_SNIPPET_CHARS)
            .collect();
        let msg_val = serde_json::to_value(&message).map_err(|e| e.to_string())?;
        store
            .apply_ops(|tx| {
                let payload = write_json(tx, &msg_val)?;
                tx.append(JournalRecord::BranchSummary {
                    id: new_event_id,
                    parent_id: destination,
                    branch_id: info.active_branch,
                    ts,
                    from_id,
                    lca_id,
                    model,
                    summary_preview,
                    payload,
                    files,
                })
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn commit_checkout(&mut self, branch_id: BranchId, cursor: EventId) -> Result<(), String> {
        let store = self.ensure_open()?;
        store
            .checkout(branch_id, cursor)
            .map_err(|e| e.to_string())?;
        let frame_id = store.current_frame_id(cursor);
        let loaded = store.load_frame(frame_id);
        self.current_frame_id = frame_id;
        self.last_frame = loaded;
        Ok(())
    }

    fn commit_label(
        &mut self,
        target: maki_storage::journal::LabelTarget,
        key: String,
        value: Option<String>,
    ) -> Result<(), String> {
        let store = self.ensure_open()?;
        store
            .set_label(target, key, value)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn run_store_tx(&mut self, tx_fn: StoreTx) -> Result<(), String> {
        self.flush_seed_and_meta()?;
        let store = self.ensure_open()?;
        let res = tx_fn(store);
        if res.is_ok() {
            let cursor = store.commit_info().active_cursor;
            let frame_id = store.current_frame_id(cursor);
            let loaded = store.load_frame(frame_id);
            self.current_frame_id = frame_id;
            self.last_frame = loaded;
        }
        res
    }
}

fn resolve_context_item(
    tx: &mut Transaction<'_>,
    projected_items: &[ContextItemRef],
    item: &ContextRewriteItem,
) -> Result<ContextItemRef, JournalError> {
    let prev_ref = item.origin_index.and_then(|idx| projected_items.get(idx));
    if item.unchanged
        && let Some(prev) = prev_ref
    {
        return Ok(prev.clone());
    }
    let origin = prev_ref.and_then(|r| match r {
        ContextItemRef::Existing(id) => Some(*id),
        ContextItemRef::Transformed { origin, .. } => *origin,
    });
    let payload = write_json(tx, &serde_json::to_value(&item.message)?)?;
    Ok(ContextItemRef::Transformed { origin, payload })
}

enum LaneItem {
    Op(Box<HistoryOp>),
    Cmd(LaneCommand),
}

async fn run_v4_lane(
    sessions_dir: PathBuf,
    spec: V4LaneSpec,
    prev_tasks: Vec<JoinHandle<Option<MakiId>>>,
    mut op_rx: UnboundedReceiver<HistoryOp>,
    mut cmd_rx: UnboundedReceiver<LaneCommand>,
    warn_tx: UnboundedSender<String>,
) -> Option<MakiId> {
    // Fence on any previous lane for this same session before touching disk.
    for prev in prev_tasks {
        let _ = prev.await;
    }

    let mut state = Some(V4LaneState::new(sessions_dir, spec, warn_tx));
    let mut ops_closed = false;
    let mut cmds_closed = false;

    while !(ops_closed && cmds_closed) {
        let first = tokio::select! {
            biased;
            op = op_rx.recv(), if !ops_closed => {
                match op {
                    Some(op) => Some(LaneItem::Op(Box::new(op))),
                    None => {
                        ops_closed = true;
                        None
                    }
                }
            }
            cmd = cmd_rx.recv(), if !cmds_closed => {
                match cmd {
                    Some(cmd) => Some(LaneItem::Cmd(cmd)),
                    None => {
                        cmds_closed = true;
                        None
                    }
                }
            }
        };

        let Some(first) = first else {
            continue;
        };

        // Drain all immediately buffered HistoryOps BEFORE buffered LaneCommands
        // so that Close / RunStore NEVER bypasses ops already queued in the sink.
        let mut batch = Vec::new();
        let mut cmds = Vec::new();
        match first {
            LaneItem::Op(op) => batch.push(LaneItem::Op(op)),
            LaneItem::Cmd(cmd) => cmds.push(cmd),
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "runs on a dedicated tokio worker task, draining already-buffered ops"
        )]
        while let Ok(op) = op_rx.try_recv() {
            batch.push(LaneItem::Op(Box::new(op)));
        }
        for cmd in cmds {
            batch.push(LaneItem::Cmd(cmd));
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "runs on a dedicated tokio worker task, draining already-buffered commands"
        )]
        while let Ok(cmd) = cmd_rx.try_recv() {
            // Pull any ops that arrived before this command too.
            while let Ok(op) = op_rx.try_recv() {
                batch.push(LaneItem::Op(Box::new(op)));
            }
            batch.push(LaneItem::Cmd(cmd));
        }

        let mut st = state.take().expect("v4 lane state present");
        let (st, close_reply) = blocking(move || {
            let mut close_reply: Option<oneshot::Sender<Result<(), String>>> = None;
            for item in batch {
                match item {
                    LaneItem::Op(op) => {
                        let _ = st.apply_history_op(*op);
                    }
                    LaneItem::Cmd(LaneCommand::Meta(meta)) => {
                        st.pending_meta = Some(*meta);
                    }
                    LaneItem::Cmd(LaneCommand::RunStore(tx_fn, reply)) => {
                        let res = st.run_store_tx(tx_fn);
                        let _ = reply.send(res);
                    }
                    LaneItem::Cmd(LaneCommand::Close(reply)) => {
                        close_reply = Some(reply);
                        break;
                    }
                }
            }
            if close_reply.is_none() && st.pending_meta.is_some() && st.poisoned_err.is_none() {
                let _ = st.flush_pending_meta();
            }
            (st, close_reply)
        })
        .await;

        state = Some(st);
        if let Some(reply) = close_reply {
            // Close the receiver first so no concurrent sender can enqueue new ops
            // while we drain buffered ones and flush to disk.
            op_rx.close();
            // Drain any final ops still sitting in `op_rx` right before closing.
            let mut trailing_ops = Vec::new();
            #[expect(
                clippy::disallowed_methods,
                reason = "draining final buffered HistoryOps before lane shutdown"
            )]
            while let Ok(op) = op_rx.try_recv() {
                trailing_ops.push(op);
            }
            let mut st = state.take().expect("v4 lane state present");
            let (st, res) = blocking(move || {
                for op in trailing_ops {
                    let _ = st.apply_history_op(op);
                }
                let res = st.flush_seed_and_meta();
                (st, res)
            })
            .await;
            let _ = reply.send(res);
            state = Some(st);
            break;
        }
    }

    // Channel closed without explicit Close (or after explicit Close): final
    // flush of any remaining seed/meta and report failure if poisoned/failing.
    if let Some(mut st) = state.take() {
        let st = blocking(move || {
            let _ = st.flush_seed_and_meta();
            st
        })
        .await;
        if st.failing || st.poisoned_err.is_some() {
            return Some(st.id);
        }
    }
    None
}

fn seed_initial_session(
    store: &mut SessionHistoryStore,
    session: &AppSession,
) -> Result<(), JournalError> {
    let info = store.commit_info().clone();
    let ts = now_millis_u64();
    let frame_id = if session.frame().is_some() {
        store.next_frame_id()
    } else {
        0
    };
    store.apply_ops(|tx| {
        if let Some(frame) = session.frame() {
            tx.append_frame(frame_id, frame, session.model.clone())?;
        }
        let mut parent = info.active_cursor;
        let mut event_id = info.last_event_id;
        for msg in session.messages() {
            event_id = event_id.saturating_add(1);
            let msg_val = serde_json::to_value(msg)?;
            let (role, preview, files, tools, flags) = message_details_with_flags(&msg_val);
            let payload = write_json(tx, &msg_val)?;
            tx.append(JournalRecord::Message {
                id: event_id,
                parent_id: parent,
                branch_id: info.active_branch,
                ts,
                role,
                flags,
                frame_id,
                preview,
                payload,
                files,
                tools,
            })?;
            parent = event_id;
        }
        if parent != ROOT_EVENT_ID {
            for (tool_id, output) in session.tool_outputs() {
                let val = serde_json::to_value(output.as_ref())?;
                let payload = write_json(tx, &val)?;
                tx.append(JournalRecord::Output {
                    seq: tx.next_seq(),
                    tool_use_id: tool_id.clone(),
                    node_id: parent,
                    tool_name: String::new(),
                    is_error: false,
                    preview: String::new(),
                    payload,
                })?;
            }
            for (sub_id, msgs) in session.subagent_messages() {
                let payload = write_json(tx, &serde_json::to_value(msgs.as_ref())?)?;
                tx.append(JournalRecord::Subagent {
                    seq: tx.next_seq(),
                    parent_tool_id: sub_id.clone(),
                    node_id: parent,
                    payload,
                })?;
            }
            let extra = json!({
                "token_usage": session.token_usage,
                "subagents": session.subagents(),
                "usage_by_spec": session.usage_by_spec(),
            });
            let payload = write_json(tx, &extra)?;
            tx.append(JournalRecord::Checkpoint {
                seq: tx.next_seq(),
                node_id: parent,
                payload,
            })?;
        }
        tx.append(JournalRecord::Meta {
            seq: tx.next_seq(),
            title: session.title.clone(),
            updated_at: session.updated_at.max(now_epoch()),
            cwd: Some(session.cwd.clone()),
            model: Some(session.model.clone()),
            session_meta: Some(session.meta.clone()),
        })
    })?;
    Ok(())
}

/// Resolve the destination branch ID for checking out `target` WITHOUT mutating
/// the store. Returns `(destination_branch_id, will_allocate_new_branch)`.
pub fn resolve_checkout_branch(
    store: &SessionHistoryStore,
    preferred_branch: BranchId,
    target: EventId,
) -> Result<(BranchId, bool), JournalError> {
    let heads = collect_branch_heads(store)?;
    if heads
        .iter()
        .any(|&(b, head)| b == preferred_branch && head == target)
    {
        return Ok((preferred_branch, false));
    }
    if let Some(&(existing, _)) = heads.iter().find(|&&(_, head)| head == target) {
        return Ok((existing, false));
    }
    Ok((store.next_branch_id(), true))
}

/// If `session` ends on an unanswered tool-call message, append a synthetic
/// unavailable `ToolResult` message and return it so callers can persist the
/// same repair boundary to a v4 journal.
pub fn repair_dangling_tool_calls(session: &mut AppSession) -> Option<Message> {
    let mut check = session.messages().to_vec();
    let before = check.len();
    close_dangling_tool_calls(&mut check, UNAVAILABLE_RESULT);
    let repair = (check.len() > before).then(|| check.pop().expect("repair message appended"))?;
    session.push_message(repair.clone());
    Some(repair)
}

/// Pre-materialize `target` into `AppSession` BEFORE committing any checkout
/// transaction, appending any required synthetic unavailable `ToolResult`
/// repair message directly onto the materialized session so disk and in-memory
/// transcripts are guaranteed identical without a fallible post-commit reload.
fn prepare_destination_session(
    store: &SessionHistoryStore,
    target: EventId,
) -> Result<(AppSession, Option<Message>), JournalError> {
    let mut session: AppSession = store.session_at(target)?;
    let repair = repair_dangling_tool_calls(&mut session);
    Ok((session, repair))
}

/// Choose the target branch for a checkout to `target` in `store`.
/// - If `preferred_branch` already has its head at `target`, reuse it.
/// - Else if any existing branch has its head at `target`, reactivate it.
/// - Else allocate a new `JournalRecord::Branch` forked at `target` and return its `BranchId`.
pub fn allocate_or_reuse_branch_in_tx(
    store_snapshot_branch_heads: &[(BranchId, EventId)],
    next_branch_id: BranchId,
    preferred_branch: BranchId,
    target: EventId,
    tx: &mut Transaction<'_>,
) -> Result<BranchId, JournalError> {
    if store_snapshot_branch_heads
        .iter()
        .any(|&(b, head)| b == preferred_branch && head == target)
    {
        return Ok(preferred_branch);
    }
    if let Some(&(existing, _)) = store_snapshot_branch_heads
        .iter()
        .find(|&&(_, head)| head == target)
    {
        return Ok(existing);
    }
    tx.append(JournalRecord::Branch {
        seq: tx.next_seq(),
        id: next_branch_id,
        fork_point: target,
        name: None,
        created_at: now_epoch(),
    })?;
    Ok(next_branch_id)
}

/// Commit a checkout to `target` on `store`, allocating a new branch if `target`
/// is not already the head of an existing branch.
///
/// Pre-materializes the exact destination `AppSession` (including any synthetic
/// unavailable `ToolResult` repair message for an unanswered tool-call turn)
/// BEFORE writing to disk, returning `(CommitInfo, AppSession)` so callers do
/// not need a fallible post-commit `session_at` reload.
pub fn checkout_branch_in_store(
    store: &mut SessionHistoryStore,
    preferred_branch: BranchId,
    target: EventId,
) -> Result<(CommitInfo, AppSession), JournalError> {
    let (session, repair) = prepare_destination_session(store, target)?;
    let heads = collect_branch_heads(store)?;
    let next_id = store.next_branch_id();
    let frame_id = store.current_frame_id(target);
    let repair_event_id = store.commit_info().last_event_id.saturating_add(1);
    let ts = now_millis_u64();
    let repair_val = repair.as_ref().map(serde_json::to_value).transpose()?;

    let info = store.apply_ops(|tx| {
        let branch_id =
            allocate_or_reuse_branch_in_tx(&heads, next_id, preferred_branch, target, tx)?;
        tx.append(JournalRecord::Checkout {
            seq: tx.next_seq(),
            branch_id,
            cursor: target,
            ts: now_epoch(),
        })?;
        if let Some(ref val) = repair_val {
            let (role, preview, files, tools, flags) = message_details_with_flags(val);
            let payload = write_json(tx, val)?;
            tx.append(JournalRecord::Message {
                id: repair_event_id,
                parent_id: target,
                branch_id,
                ts,
                role,
                flags,
                frame_id,
                preview,
                payload,
                files,
                tools,
            })?;
        }
        Ok(())
    })?;
    Ok((info, session))
}

/// Atomically commit checkout to `target` AND a `BranchSummary` node in ONE
/// `SessionHistoryStore::apply_ops` transaction.
///
/// Pre-materializes the exact destination `AppSession` (including any synthetic
/// unavailable `ToolResult` repair message and the appended `BranchSummary`
/// message) BEFORE writing to disk, returning `(CommitInfo, AppSession)` so
/// callers do not need a fallible post-commit `session_at` reload.
#[allow(clippy::too_many_arguments)]
pub fn checkout_and_commit_summary_in_store(
    store: &mut SessionHistoryStore,
    preferred_branch: BranchId,
    target: EventId,
    from_id: EventId,
    lca_id: EventId,
    model: String,
    summary_text: String,
    message: &Message,
    files: Vec<String>,
) -> Result<(CommitInfo, AppSession), JournalError> {
    let (mut session, repair) = prepare_destination_session(store, target)?;
    let heads = collect_branch_heads(store)?;
    let next_branch_id = store.next_branch_id();
    let frame_id = store.current_frame_id(target);
    let base_event_id = store.commit_info().last_event_id;
    let ts = now_millis_u64();
    let summary_preview: String = summary_text
        .trim()
        .chars()
        .take(MAX_SNIPPET_CHARS)
        .collect();
    let msg_val = serde_json::to_value(message)?;
    let repair_val = repair.as_ref().map(serde_json::to_value).transpose()?;
    session.push_message(message.clone());

    let info = store.apply_ops(|tx| {
        let branch_id =
            allocate_or_reuse_branch_in_tx(&heads, next_branch_id, preferred_branch, target, tx)?;
        tx.append(JournalRecord::Checkout {
            seq: tx.next_seq(),
            branch_id,
            cursor: target,
            ts: now_epoch(),
        })?;
        let mut parent_for_summary = target;
        let mut next_ev = base_event_id;
        if let Some(ref val) = repair_val {
            next_ev = next_ev.saturating_add(1);
            let (role, preview, r_files, r_tools, flags) = message_details_with_flags(val);
            let payload = write_json(tx, val)?;
            tx.append(JournalRecord::Message {
                id: next_ev,
                parent_id: target,
                branch_id,
                ts,
                role,
                flags,
                frame_id,
                preview,
                payload,
                files: r_files,
                tools: r_tools,
            })?;
            parent_for_summary = next_ev;
        }
        next_ev = next_ev.saturating_add(1);
        let payload = write_json(tx, &msg_val)?;
        tx.append(JournalRecord::BranchSummary {
            id: next_ev,
            parent_id: parent_for_summary,
            branch_id,
            ts,
            from_id,
            lca_id,
            model,
            summary_preview,
            payload,
            files,
        })
    })?;
    Ok((info, session))
}

fn collect_branch_heads(store: &SessionHistoryStore) -> Result<Vec<(BranchId, EventId)>, JournalError> {
    let index = match store.open_tree_index() {
        Ok(idx) => idx,
        Err(maki_storage::tree_index::TreeIndexError::Journal(j)) => return Err(j),
        Err(_) => return Err(JournalError::Invalid("cannot open tree index")),
    };
    let rows = index.rows();
    Ok(index
        .branches()
        .iter()
        .map(|b| {
            let head = rows
                .get(b.head_row as usize)
                .map_or(ROOT_EVENT_ID, |r| r.event_id);
            (b.id, head)
        })
        .collect())
}

fn write_json(
    tx: &mut Transaction<'_>,
    value: &Value,
) -> Result<maki_storage::pack::PayloadRef, JournalError> {
    tx.write_payload(&serde_json::to_vec(value)?)
}

fn now_millis_u64() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn lock(pending: &Pending) -> std::sync::MutexGuard<'_, HashMap<MakiId, Entry>> {
    pending.lock().unwrap_or_else(|e| e.into_inner())
}

fn writer_gone() -> SessionError {
    StorageError::Io(io::Error::other("storage writer unavailable")).into()
}

/// Everything the writer task owns. One flush has it at a time, so nothing
/// here needs a lock.
struct Writer {
    dir: StateDir,
    warn_tx: UnboundedSender<String>,
    /// Sessions whose last write failed, so a sick disk warns once instead of
    /// once per frame.
    /// Whatever is still in here when the task ends never reached disk.
    failing: HashSet<MakiId>,
}

impl Writer {
    /// The session files are written by sync code, so a whole flush is one
    /// hop to the blocking pool. Any v4 lane tasks attached to a `Delete` are
    /// awaited first so deletion can never race in-flight journal writes.
    async fn flushed(mut self, pending: &Pending) -> Self {
        let batch = mem::take(&mut *lock(pending));
        if batch.is_empty() {
            return self;
        }
        let mut ready = Vec::with_capacity(batch.len());
        for (id, entry) in batch {
            match entry {
                Entry::Delete(claim, closing_tasks, done) => {
                    for task in closing_tasks {
                        let _ = task.await;
                    }
                    ready.push((id, Entry::Delete(claim, Vec::new(), done)));
                }
                other => ready.push((id, other)),
            }
        }
        let pending = Arc::clone(pending);
        blocking(move || {
            self.flush(ready, &pending);
            self
        })
        .await
    }

    fn flush(&mut self, batch: Vec<(MakiId, Entry)>, pending: &Pending) {
        for (id, entry) in batch {
            match entry {
                Entry::Save(session, claim) => {
                    let result = claim.persist(&*session);
                    if result.is_err() {
                        // `checkpoint` never resends an unchanged revision, so
                        // a dropped snapshot would miss disk for good.
                        // `or_insert` lets a newer op win; the shutdown flush
                        // is the last retry. The claim stays queued with it, so
                        // the session stays locked while a write is owed.
                        lock(pending)
                            .entry(id)
                            .or_insert(Entry::Save(session, claim));
                    }
                    self.report(id, result);
                }
                Entry::Delete(claim, _, done) => {
                    self.failing.remove(&id);
                    done(self.remove(id, claim));
                }
            }
        }
    }

    fn remove(&self, id: MakiId, claim: Option<SessionClaim>) -> Result<(), SessionError> {
        let claim = match claim {
            Some(claim) => claim,
            None => SessionClaim::acquire(id, &self.dir)?,
        };
        match AppSession::delete(&claim, &self.dir) {
            Err(e) if e.is_not_found() => Ok(()),
            result => result,
        }
    }

    fn report(&mut self, id: MakiId, result: Result<(), SessionError>) {
        match result {
            Ok(()) => {
                if self.failing.remove(&id) {
                    let _ = self.warn_tx.send(SAVE_RECOVERED.to_string());
                }
            }
            Err(e) => {
                warn!(error = %e, %id, "session write failed");
                if self.failing.insert(id) {
                    let _ = self.warn_tx.send(format!("{SAVE_FAILED_PREFIX}: {e}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use maki_agent::HistoryOp;
    use maki_storage::journal::{LabelTarget, MAIN_BRANCH_ID};
    use maki_storage::model::{persist_model, push_recent, read_model, read_recents};
    use maki_storage::sessions::SESSIONS_DIR;
    use tempfile::TempDir;
    use tokio::sync::mpsc::UnboundedReceiver;
    use tokio::sync::oneshot;

    use super::*;
    use crate::OpenSession;

    const DRAIN_TIMEOUT: Duration = Duration::from_secs(30);
    const MODEL: &str = "test-model";
    const FIRST_PICK: &str = "test/first";
    const SECOND_PICK: &str = "test/second";
    const CWD: &str = "/tmp/writer";
    const MSG_PREFIX: &str = "msg-";
    const RESUMED_MSG: &str = "resumed";
    const TOOL_ID: &str = "tool-1";
    const TOOL_TEXT: &str = "tool output";
    const TITLE: &str = "renamed after reload";
    const OWED_WRITE_HOLDS: &str = "a session with a write still owed must stay claimed";
    const LANDED_RELEASES: &str = "a session let go is free once its last snapshot landed";
    const NO_WARNING: &str = "the writer never warned";
    const JOB_PANIC: &str = "job panicked";
    const WRITER_GONE: &str = "the writer task ended without warning";
    const ALL_LANDED: &str = "a drain that wrote everything reports nothing unsaved";
    const REPORTED_UNSAVED: &str = "a transcript that never landed must be named on the way out";

    fn state_dir() -> (TempDir, StateDir) {
        let tmp = TempDir::new().unwrap();
        let dir = StateDir::from_path(tmp.path().to_path_buf());
        (tmp, dir)
    }

    fn writer(dir: &StateDir) -> (StorageWriter, UnboundedReceiver<String>) {
        let (warn_tx, warn_rx) = unbounded_channel();
        (StorageWriter::new(dir.clone(), warn_tx), warn_rx)
    }

    async fn next_warning(warn_rx: &mut UnboundedReceiver<String>) -> String {
        timeout(DRAIN_TIMEOUT, warn_rx.recv())
            .await
            .expect(NO_WARNING)
            .expect(WRITER_GONE)
    }

    async fn drain(writer: StorageWriter) {
        let unsaved = writer.shutdown(DRAIN_TIMEOUT).await;
        assert!(unsaved.is_empty(), "{ALL_LANDED}");
    }

    fn fresh(dir: &StateDir) -> (AppSession, SessionClaim) {
        let OpenSession { session, claim, .. } = OpenSession::fresh(MODEL, CWD, dir);
        (session, claim)
    }

    fn sessions_dir(dir: &StateDir) -> PathBuf {
        dir.path().join(SESSIONS_DIR)
    }

    fn message_texts(session: &AppSession) -> Vec<String> {
        session
            .messages()
            .iter()
            .map(|m| m.user_text().unwrap_or_default().to_string())
            .collect()
    }

    fn msg_text(n: usize) -> String {
        format!("{MSG_PREFIX}{n}")
    }

    fn user_message(n: usize) -> maki_providers::Message {
        maki_providers::Message::user(msg_text(n))
    }

    /// A plain file where the sessions dir should be. `create_dir_all` cannot
    /// turn that into a directory, so every flush fails until it is removed.
    fn block_sessions_dir(dir: &StateDir) {
        std::fs::write(sessions_dir(dir), "").unwrap();
    }

    /// A directory at the session's target `.jsonl` path, so renaming a temp
    /// file onto it fails while its lock and every other session keep working.
    fn block_log(dir: &StateDir, id: MakiId) -> PathBuf {
        let blocker = sessions_dir(dir).join(format!("{id}.jsonl"));
        std::fs::create_dir_all(&blocker).unwrap();
        blocker
    }

    #[tokio::test]
    async fn persist_jobs_land_in_order_before_shutdown_returns() {
        let (_tmp, dir) = state_dir();
        let (writer, _warn_rx) = writer(&dir);
        for spec in [FIRST_PICK, SECOND_PICK] {
            writer.persist(move |dir| {
                persist_model(dir, spec);
                push_recent(dir, spec);
            });
        }
        drain(writer).await;

        assert_eq!(read_model(&dir).as_deref(), Some(SECOND_PICK));
        assert_eq!(read_recents(&dir), [SECOND_PICK, FIRST_PICK]);
    }

    #[tokio::test]
    async fn a_writer_that_panicked_lets_shutdown_finish() {
        let (_tmp, dir) = state_dir();
        let (writer, _warn_rx) = writer(&dir);
        writer.delete(MakiId::generate(), None, |_| panic!("{JOB_PANIC}"));

        assert!(writer.shutdown(DRAIN_TIMEOUT).await.is_empty());
    }

    /// Snapshots must coalesce per session id, not into one `latest` slot:
    /// two racing sessions used to silently drop one.
    #[tokio::test]
    async fn shutdown_drains_newest_snapshot_of_every_session() {
        let (_tmp, dir) = state_dir();
        let (writer, _warn_rx) = writer(&dir);
        let (a, a_claim) = fresh(&dir);
        let (mut b, b_claim) = fresh(&dir);
        let (a_id, b_id) = (a.id, b.id);
        writer.send(Arc::new(a), a_claim);
        writer.send(Arc::new(b.clone()), b_claim.clone());
        b.set_title("renamed".into());
        writer.send(Arc::new(b), b_claim);
        drain(writer).await;

        assert!(AppSession::load(a_id, &dir).is_ok());
        assert_eq!(AppSession::load(b_id, &dir).unwrap().title, "renamed");
    }

    #[tokio::test]
    async fn delete_discards_pending_snapshot() {
        let (_tmp, dir) = state_dir();
        let (writer, _warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        writer.send(Arc::new(session), claim.clone());
        let (done_tx, done_rx) = oneshot::channel();
        writer.delete(id, Some(claim), move |res| {
            let _ = done_tx.send(res);
        });
        drain(writer).await;

        assert!(done_rx.await.unwrap().is_ok());
        assert!(AppSession::load(id, &dir).is_err());
    }

    /// A later run over an existing file holds a new claim and so no cursor.
    /// Its first write must start the file over instead of landing on offsets
    /// that describe the session as the earlier run left it.
    #[tokio::test]
    async fn a_new_claim_rewrites_the_file_instead_of_appending() {
        let (_tmp, dir) = state_dir();
        let (mut session, claim) = fresh(&dir);
        let id = session.id;
        for i in 0..5 {
            session.push_message(user_message(i));
        }
        let (first, _first_warn_rx) = writer(&dir);
        first.send(Arc::new(session.clone()), claim);
        drain(first).await;

        session.truncate_messages(2);
        session.push_message(maki_providers::Message::user(RESUMED_MSG.into()));
        session.insert_tool_output(
            TOOL_ID.into(),
            Arc::new(maki_agent::ToolOutput::Plain(TOOL_TEXT.to_string().into())),
        );
        session.set_title(TITLE.into());

        let (second, second_warn_rx) = writer(&dir);
        let claim = SessionClaim::acquire(id, &dir).expect("the first run let go");
        second.send(Arc::new(session.clone()), claim);
        drain(second).await;

        let loaded = AppSession::load(id, &dir).unwrap();
        assert_eq!(
            message_texts(&loaded),
            [msg_text(0), msg_text(1), RESUMED_MSG.to_string()]
        );
        assert_eq!(loaded.title, TITLE);
        match loaded.tool_outputs().get(TOOL_ID).map(Arc::as_ref) {
            Some(maki_agent::ToolOutput::Plain(out)) => assert_eq!(out.text, TOOL_TEXT),
            other => panic!("tool output lost: {other:?}"),
        }
        assert!(second_warn_rx.is_empty());
    }

    /// A disk that keeps failing warns once, not once per frame, and says so
    /// exactly once when writes start working again.
    #[tokio::test]
    async fn failing_flush_warns_once_and_reports_recovery() {
        let (_tmp, dir) = state_dir();
        block_sessions_dir(&dir);
        let (writer, mut warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let session = Arc::new(session);
        let id = session.id;

        writer.send(Arc::clone(&session), claim.clone());
        let warning = next_warning(&mut warn_rx).await;
        assert!(warning.starts_with(SAVE_FAILED_PREFIX), "{warning}");

        // The save is enqueued before the delete, so the flush that runs the
        // delete has already drained it; a repeat failure must stay silent.
        writer.send(Arc::clone(&session), claim.clone());
        let (done_tx, done_rx) = oneshot::channel();
        writer.delete(MakiId::generate(), None, move |res| {
            let _ = done_tx.send(res);
        });
        assert!(done_rx.await.unwrap().is_err());
        assert!(warn_rx.is_empty(), "second failure warned again");

        std::fs::remove_file(sessions_dir(&dir)).unwrap();
        writer.send(session, claim);
        let recovered = next_warning(&mut warn_rx).await;
        assert_eq!(recovered, SAVE_RECOVERED);
        drain(writer).await;

        assert!(warn_rx.is_empty());
        assert!(AppSession::load(id, &dir).is_ok());
    }

    /// A tab that swaps its session out drops its claim right after queueing
    /// the last snapshot. The session must stay locked until that snapshot is
    /// on disk and be free right after, without anyone telling the writer.
    #[tokio::test]
    async fn a_session_let_go_stays_claimed_until_its_last_snapshot_lands() {
        let (_tmp, dir) = state_dir();
        let (writer, mut warn_rx) = writer(&dir);
        let (mut session, claim) = fresh(&dir);
        session.push_message(user_message(0));
        let id = session.id;
        let blocker = block_log(&dir, id);

        writer.send(Arc::new(session), claim);
        let warning = next_warning(&mut warn_rx).await;
        assert!(warning.starts_with(SAVE_FAILED_PREFIX), "{warning}");
        assert!(
            SessionClaim::acquire(id, &dir).is_err(),
            "{OWED_WRITE_HOLDS}"
        );

        std::fs::remove_dir(blocker).unwrap();
        drain(writer).await;

        SessionClaim::acquire(id, &dir).expect(LANDED_RELEASES);
        assert_eq!(
            message_texts(&AppSession::load(id, &dir).unwrap()),
            [msg_text(0)]
        );
    }

    /// The final flush runs after the status bar is gone, so the return value
    /// is the only way a lost transcript gets reported.
    #[tokio::test]
    async fn a_transcript_that_never_landed_is_named_at_shutdown() {
        let (_tmp, dir) = state_dir();
        let (mut session, claim) = fresh(&dir);
        session.push_message(user_message(0));
        let id = session.id;
        let _blocker = block_log(&dir, id);

        let (writer, _warn_rx) = writer(&dir);
        writer.send(Arc::new(session), claim);

        assert_eq!(
            writer.shutdown(DRAIN_TIMEOUT).await,
            vec![id],
            "{REPORTED_UNSAVED}"
        );
    }

    /// A save enqueued after a delete must win: clear a draft and retype it
    /// fast enough, and the queued delete used to unlink the file the retype
    /// had just saved.
    #[tokio::test]
    async fn save_enqueued_after_delete_survives() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (mut session, claim) = fresh(&dir);
        let id = session.id;
        session.push_message(user_message(0));
        writer.send(Arc::new(session.clone()), claim.clone());
        writer.delete(id, Some(claim.clone()), |_| {});
        session.push_message(maki_providers::Message::user(RESUMED_MSG.into()));
        writer.send(Arc::new(session), claim);
        drain(writer).await;

        let loaded = AppSession::load(id, &dir).unwrap();
        assert_eq!(
            message_texts(&loaded),
            [msg_text(0), RESUMED_MSG.to_string()]
        );
        assert!(warn_rx.is_empty());
    }

    /// A failed write stays queued: `checkpoint` never resends an unchanged
    /// revision, so the writer owns the retry, and the shutdown flush is the
    /// last one.
    #[tokio::test]
    async fn failed_write_is_retried_by_a_later_flush() {
        let (_tmp, dir) = state_dir();
        block_sessions_dir(&dir);
        let (writer, mut warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;

        writer.send(Arc::new(session), claim);
        let warning = next_warning(&mut warn_rx).await;
        assert!(warning.starts_with(SAVE_FAILED_PREFIX), "{warning}");

        std::fs::remove_file(sessions_dir(&dir)).unwrap();
        drain(writer).await;

        assert!(AppSession::load(id, &dir).is_ok());
        assert_eq!(next_warning(&mut warn_rx).await, SAVE_RECOVERED);
    }

    /// After a delete the cursor still holds an open handle to the unlinked
    /// file, which still looks unchanged, so an append would write the session
    /// into nothing. The delete voids the claim's cursor, so the next snapshot
    /// writes a whole file.
    #[tokio::test]
    async fn session_recreated_after_delete_is_written_in_full() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (mut session, claim) = fresh(&dir);
        let id = session.id;
        session.push_message(user_message(0));
        writer.send(Arc::new(session.clone()), claim.clone());

        let (done_tx, done_rx) = oneshot::channel();
        writer.delete(id, Some(claim.clone()), move |res| {
            let _ = done_tx.send(res);
        });
        done_rx.await.unwrap().unwrap();
        assert!(AppSession::load(id, &dir).is_err());

        session.push_message(maki_providers::Message::user(RESUMED_MSG.into()));
        writer.send(Arc::new(session), claim);
        drain(writer).await;

        let loaded = AppSession::load(id, &dir).unwrap();
        assert_eq!(
            message_texts(&loaded),
            [msg_text(0), RESUMED_MSG.to_string()]
        );
        assert!(warn_rx.is_empty());
    }

    #[tokio::test]
    async fn v4_lane_commits_fifo_ops_and_flush_barrier() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim,
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();

        for i in 0..3 {
            sink.emit(HistoryOp::PushMessage {
                message: user_message(i),
                frame: None,
                files: vec![],
                tools: vec![],
            });
        }
        sink.emit(HistoryOp::Label {
            target: LabelTarget::Branch(MAIN_BRANCH_ID),
            key: "branch_name".into(),
            value: Some("feature-x".into()),
        });
        sink.flush().await.expect("flush barrier succeeds after commit");

        let view = SessionHistoryStore::read_only_inspect(&sessions_dir(&dir), id).unwrap();
        assert_eq!(view.commit_info().active_cursor, 3);
        assert_eq!(view.active_branch_name().as_deref(), Some("feature-x"));
        let loaded: AppSession = view.session_at(3).unwrap();
        assert_eq!(
            message_texts(&loaded),
            [msg_text(0), msg_text(1), msg_text(2)]
        );

        drain(writer).await;
        assert!(warn_rx.is_empty());
    }

    #[tokio::test]
    async fn v4_lane_atomic_checkout_and_branch_summary_preserves_old_branch() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim,
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();
        sink.emit(HistoryOp::PushMessage {
            message: user_message(0),
            frame: None,
            files: vec![],
            tools: vec![],
        });
        sink.emit(HistoryOp::PushMessage {
            message: user_message(1),
            frame: None,
            files: vec![],
            tools: vec![],
        });
        sink.flush().await.unwrap();

        let summary_msg = maki_providers::Message::synthetic("summary of branch".into());
        let (commit_info, materialized) = lane
            .run_store(move |store| {
                checkout_and_commit_summary_in_store(
                    store,
                    MAIN_BRANCH_ID,
                    1,
                    2,
                    1,
                    MODEL.into(),
                    "summary of branch".into(),
                    &summary_msg,
                    vec!["a.rs".into()],
                )
                .map_err(|e| e.to_string())
            })
            .await
            .unwrap();

        assert_ne!(commit_info.active_branch, MAIN_BRANCH_ID);
        assert_eq!(commit_info.active_cursor, 3);

        let view = SessionHistoryStore::read_only_inspect(&sessions_dir(&dir), id).unwrap();
        // Old main branch tip (event 2) is intact
        let old_main: AppSession = view.session_at(2).unwrap();
        assert_eq!(message_texts(&old_main), [msg_text(0), msg_text(1)]);
        // New branch tip (event 3) has event 1 + branch summary, matching pre-materialized session
        let new_branch: AppSession = view.session_at(3).unwrap();
        assert_eq!(new_branch.messages().len(), 2);
        assert_eq!(materialized.messages(), new_branch.messages());

        drain(writer).await;
        assert!(warn_rx.is_empty());
    }

    #[tokio::test]
    async fn p0_1_v4_lane_drains_buffered_ops_before_close_and_fences_delete() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim: claim.clone(),
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();
        // Queue several ops and immediately close WITHOUT flushing first.
        for i in 0..5 {
            sink.emit(HistoryOp::PushMessage {
                message: user_message(i),
                frame: None,
                files: vec![],
                tools: vec![],
            });
        }
        lane.close().await.unwrap();
        // `op_rx.close()` runs before the final drain, so any further emit fails immediately.
        assert!(
            sink.flush().await.is_err(),
            "sink must observe closed receiver immediately after lane close"
        );
        drop(sink);
        drop(lane);

        // Every buffered HistoryOp MUST have drained durably before Close returned.
        let view = SessionHistoryStore::read_only_inspect(&sessions_dir(&dir), id).unwrap();
        let loaded: AppSession = view
            .session_at(view.commit_info().active_cursor)
            .unwrap();
        assert_eq!(
            message_texts(&loaded),
            (0..5).map(msg_text).collect::<Vec<_>>()
        );

        // Now open a fresh lane, enqueue writes, and immediately call `delete`:
        // delete MUST fence on lane termination and cleanly remove the session files.
        let lane2 = writer.open_v4_lane(V4LaneSpec {
            id,
            claim: claim.clone(),
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        lane2.sink().emit(HistoryOp::PushMessage {
            message: user_message(9),
            frame: None,
            files: vec![],
            tools: vec![],
        });
        let (done_tx, done_rx) = oneshot::channel();
        writer.delete(id, Some(claim), move |res| {
            let _ = done_tx.send(res);
        });
        done_rx.await.unwrap().unwrap();
        assert!(
            !sessions_dir(&dir).join(format!("{id}.jsonl")).exists(),
            "session journal must stay deleted without race resurrection"
        );
        drain(writer).await;
        assert!(warn_rx.is_empty());
    }

    #[tokio::test]
    async fn p0_2_failed_semantic_op_poisons_lane_propagates_flush_and_retains_seed() {
        let (_tmp, dir) = state_dir();
        let (writer, mut warn_rx) = writer(&dir);
        let (mut seeded, claim) = fresh(&dir);
        seeded.push_message(user_message(0));
        let id = seeded.id;

        // Block opening the session journal with a directory at `{id}.jsonl` so
        // initial seed + ensure_open fails on the first semantic op.
        let blocker_path = sessions_dir(&dir).join(format!("{id}.jsonl"));
        std::fs::create_dir_all(&blocker_path).unwrap();

        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim: claim.clone(),
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: Some(Arc::new(seeded)),
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();
        sink.emit(HistoryOp::PushMessage {
            message: user_message(1),
            frame: None,
            files: vec![],
            tools: vec![],
        });
        // Flush MUST propagate the semantic failure error (not silently succeed).
        assert!(sink.flush().await.is_err());
        assert!(warn_rx.try_recv().is_ok());

        // Even if the filesystem recovers later, a poisoned lane MUST NEVER clear
        // `failing` or silently accept subsequent mutations after a lost op.
        std::fs::remove_dir(&blocker_path).unwrap();
        assert!(sink.flush().await.is_err());

        let unsaved = writer.shutdown(DRAIN_TIMEOUT).await;
        assert!(
            unsaved.contains(&id),
            "poisoned v4 lane must be reported in shutdown unsaved list"
        );
    }

    #[tokio::test]
    async fn p0_2_shutdown_timeout_reports_unacknowledged_in_flight_lanes() {
        let (_tmp, dir) = state_dir();
        let (writer, _warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim,
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        // Hold the lane inside a blocking `run_store` call so shutdown hits its timeout.
        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let lane_clone = lane.clone();
        let blocker = tokio::spawn(async move {
            let _ = lane_clone
                .run_store(move |_store| {
                    let _ = started_tx.send(());
                    let _ = release_rx.blocking_recv();
                    Ok(())
                })
                .await;
        });
        started_rx.await.unwrap();
        let unsaved = writer.shutdown(Duration::from_millis(20)).await;
        let _ = release_tx.send(());
        let _ = blocker.await;
        assert!(
            unsaved.contains(&id),
            "shutdown timeout MUST report every in-flight unacknowledged lane"
        );
    }

    #[tokio::test]
    async fn p0_4_late_mcp_tools_and_thinking_strip_persist_in_v4_journal() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim,
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();

        // 1. Initial frame with empty mcp_tools + assistant message containing bound thinking.
        let frame_v1 = Arc::new(StoredFrame::new("sys".into(), "same-fp".into(), None, vec![]));
        let thinking_msg = Message {
            role: maki_providers::Role::Assistant,
            content: vec![
                maki_providers::ContentBlock::Thinking {
                    thinking: "secret thought".into(),
                    signature: Some("sig-1".into()),
                    reasoning_id: None,
                    progress_update: false,
                },
                maki_providers::ContentBlock::Text {
                    text: "answer".into(),
                },
            ],
            ..Default::default()
        };
        sink.emit(HistoryOp::PushMessage {
            message: user_message(0),
            frame: Some(Arc::clone(&frame_v1)),
            files: vec![],
            tools: vec![],
        });
        sink.emit(HistoryOp::PushMessage {
            message: thinking_msg.clone(),
            frame: Some(Arc::clone(&frame_v1)),
            files: vec![],
            tools: vec![],
        });

        // 2. Late MCP tool arrives with the SAME fingerprint but grown `mcp_tools`!
        let frame_v2 = Arc::new(StoredFrame::new(
            "sys".into(),
            "same-fp".into(),
            None,
            vec![json!({"name": "mcp__late__tool"})],
        ));
        sink.emit(HistoryOp::RewriteContext {
            reason: "frame_update",
            frame: Some(Arc::clone(&frame_v2)),
            model: Some(MODEL.into()),
            items: vec![
                ContextRewriteItem {
                    origin_index: Some(0),
                    unchanged: true,
                    message: user_message(0),
                },
                ContextRewriteItem {
                    origin_index: Some(1),
                    unchanged: true,
                    message: thinking_msg,
                },
            ],
        });

        // 3. Thinking recovery strips thinking blocks via RewriteContext.
        let stripped_msg = Message {
            role: maki_providers::Role::Assistant,
            content: vec![maki_providers::ContentBlock::Text {
                text: "answer".into(),
            }],
            ..Default::default()
        };
        sink.emit(HistoryOp::RewriteContext {
            reason: "rewrite",
            frame: Some(Arc::clone(&frame_v2)),
            model: Some(MODEL.into()),
            items: vec![
                ContextRewriteItem {
                    origin_index: Some(0),
                    unchanged: true,
                    message: user_message(0),
                },
                ContextRewriteItem {
                    origin_index: Some(1),
                    unchanged: false,
                    message: stripped_msg,
                },
            ],
        });
        sink.flush().await.unwrap();

        let view = SessionHistoryStore::read_only_inspect(&sessions_dir(&dir), id).unwrap();
        let reloaded: AppSession = view
            .session_at(view.commit_info().active_cursor)
            .unwrap();
        // Reload MUST restore the late MCP tool even though fingerprint stayed identical!
        assert_eq!(
            reloaded.frame().map(|f| f.mcp_tools.clone()),
            Some(vec![json!({"name": "mcp__late__tool"})])
        );
        // Reload MUST NOT resurrect stripped thinking blocks!
        assert!(
            reloaded.messages()[1]
                .content
                .iter()
                .all(|b| !b.is_thinking())
        );
        // Internal frame/rewrite records must NOT pollute user-visible compaction epochs.
        assert!(view.compaction_epochs(ROOT_EVENT_ID).is_empty());

        drain(writer).await;
        assert!(warn_rx.is_empty());
    }

    #[tokio::test]
    async fn p1_1_compaction_preserves_exact_origins_existing_vs_transformed() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim,
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();
        // Push 3 messages (event IDs 1, 2, 3): #1 summarized, #2 dropped ctx update, #3 kept unchanged.
        let m0 = user_message(0);
        let m1 = Message::context_update("cwd changed".into(), Default::default());
        let m2 = user_message(2);
        for m in [&m0, &m1, &m2] {
            sink.emit(HistoryOp::PushMessage {
                message: m.clone(),
                frame: None,
                files: vec![],
                tools: vec![],
            });
        }
        let frame = Arc::new(StoredFrame::new("sys".into(), "fp2".into(), None, vec![]));
        let modified_m2 = Message {
            role: maki_providers::Role::User,
            content: vec![maki_providers::ContentBlock::Text {
                text: "modified".into(),
            }],
            ..Default::default()
        };
        sink.emit(HistoryOp::Compaction {
            reason: maki_agent::CompactReason::Manual,
            frame,
            head: vec![ContextRewriteItem {
                origin_index: None,
                unchanged: false,
                message: Message::user("What did we do so far?".into()),
            }],
            tail: vec![
                // Exact origin_index=2 (event 3), unchanged -> Existing(3)
                ContextRewriteItem {
                    origin_index: Some(2),
                    unchanged: true,
                    message: m2.clone(),
                },
                // Exact origin_index=2 (event 3), modified -> Transformed { origin: Some(3), .. }
                ContextRewriteItem {
                    origin_index: Some(2),
                    unchanged: false,
                    message: modified_m2,
                },
            ],
            carry_from: 1,
            lead: 1,
            tokens_before: 1000,
            tokens_after: 100,
        });
        sink.flush().await.unwrap();

        let items = lane
            .run_store(|store| {
                let cursor = store.commit_info().active_cursor;
                store
                    .project_context_refs(cursor)
                    .map(|p| p.items)
                    .map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert_eq!(items.len(), 3);
        assert!(matches!(
            items[0],
            ContextItemRef::Transformed { origin: None, .. }
        ));
        assert_eq!(items[1], ContextItemRef::Existing(3));
        assert!(matches!(
            items[2],
            ContextItemRef::Transformed {
                origin: Some(3),
                ..
            }
        ));

        drain(writer).await;
        assert!(warn_rx.is_empty());
    }

    #[tokio::test]
    async fn p0_5_and_p1_2_and_p1_7_checkout_validates_resolves_branch_and_repairs_dangling_tools() {
        let (_tmp, dir) = state_dir();
        let (writer, warn_rx) = writer(&dir);
        let (session, claim) = fresh(&dir);
        let id = session.id;
        let lane = writer.open_v4_lane(V4LaneSpec {
            id,
            claim,
            cwd: CWD.into(),
            model: MODEL.into(),
            created_at: 1,
            seed_session: None,
            preopened_store: None,
            initial_subagent_counts: HashMap::new(),
        });
        let sink = lane.sink();
        // Event 1: user prompt; Event 2: assistant with unanswered ToolUse; Event 3: later user msg
        sink.emit(HistoryOp::PushMessage {
            message: user_message(0),
            frame: None,
            files: vec![],
            tools: vec![],
        });
        let tool_call_msg = Message {
            role: maki_providers::Role::Assistant,
            content: vec![maki_providers::ContentBlock::tool_use(
                "call_dangling",
                "bash",
                json!({"cmd": "ls"}),
            )],
            ..Default::default()
        };
        sink.emit(HistoryOp::PushMessage {
            message: tool_call_msg,
            frame: None,
            files: vec![],
            tools: vec!["bash".into()],
        });
        sink.emit(HistoryOp::PushMessage {
            message: user_message(2),
            frame: None,
            files: vec![],
            tools: vec![],
        });
        sink.flush().await.unwrap();

        // P0-5: Invalid target MUST fail pre-commit validation without mutating active cursor.
        let invalid = lane
            .run_store(|store| {
                let before = store.commit_info().clone();
                let res = checkout_branch_in_store(store, MAIN_BRANCH_ID, 999);
                assert!(res.is_err());
                assert_eq!(store.commit_info(), &before);
                Ok(())
            })
            .await;
        assert!(invalid.is_ok());

        // P1-2: resolve_checkout_branch identifies head reuse vs new branch allocation BEFORE commit.
        let (reuse_branch, reuse_alloc, fork_branch, fork_alloc) = lane
            .run_store(|store| {
                let (b1, a1) = resolve_checkout_branch(store, MAIN_BRANCH_ID, 3)
                    .map_err(|e| e.to_string())?;
                let (b2, a2) = resolve_checkout_branch(store, MAIN_BRANCH_ID, 2)
                    .map_err(|e| e.to_string())?;
                Ok((b1, a1, b2, a2))
            })
            .await
            .unwrap();
        assert_eq!((reuse_branch, reuse_alloc), (MAIN_BRANCH_ID, false));
        assert_ne!(fork_branch, MAIN_BRANCH_ID);
        assert!(fork_alloc);

        // P1-7: Checking out with summary at event 2 (unanswered ToolUse) MUST
        // transactionally record a synthetic ToolResult BEFORE the BranchSummary!
        let summary_msg = Message::synthetic("summary text".into());
        let (info, materialized) = lane
            .run_store(move |store| {
                checkout_and_commit_summary_in_store(
                    store,
                    MAIN_BRANCH_ID,
                    2,
                    3,
                    2,
                    MODEL.into(),
                    "summary text".into(),
                    &summary_msg,
                    vec![],
                )
                .map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert_eq!(info.active_branch, fork_branch);

        let view = SessionHistoryStore::read_only_inspect(&sessions_dir(&dir), id).unwrap();
        let reloaded: AppSession = view.session_at(info.active_cursor).unwrap();
        // Expect: [User(0), Assistant(ToolUse), User(synthetic ToolResult), User(BranchSummary)]
        assert_eq!(reloaded.messages().len(), 4);
        assert_eq!(materialized.messages(), reloaded.messages());
        assert!(reloaded.messages()[2].content.iter().any(|b| matches!(
            b,
            maki_providers::ContentBlock::ToolResult { tool_use_id, is_error: true, .. }
                if tool_use_id == "call_dangling"
        )));

        // Direct checkout to unanswered ToolUse also returns pre-materialized session
        // matching the repaired on-disk projection without needing post-commit reload.
        let (jump_info, jump_mat) = lane
            .run_store(move |store| {
                checkout_branch_in_store(store, MAIN_BRANCH_ID, 2).map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        let jump_view = SessionHistoryStore::read_only_inspect(&sessions_dir(&dir), id).unwrap();
        let jump_reloaded: AppSession = jump_view.session_at(jump_info.active_cursor).unwrap();
        assert_eq!(jump_reloaded.messages().len(), 3);
        assert_eq!(jump_mat.messages(), jump_reloaded.messages());

        drain(writer).await;
        assert!(warn_rx.is_empty());
    }
}
