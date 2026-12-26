//! Read-only overlay for viewing pre-compaction conversation history without
//! mutating the active context or live `MessagesPanel` scroll invariants.

use std::collections::HashMap;
use std::sync::Arc;

use crossterm::event::{KeyCode, KeyEvent};
use maki_agent::ToolOutput;
use maki_config::UiConfig;
use maki_lua::EventHandle;
use maki_providers::{Message, format_tokens};
use maki_storage::id::MakiId;
use maki_storage::journal::EventId;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use crate::chat::history_to_display;
use crate::components::keybindings::key;
use crate::components::messages::MessagesPanel;
use crate::components::modal::{BORDER, Modal};
use crate::components::scrollbar::ScrollOwner;
use crate::components::{Overlay, hint_footer};
use crate::repaint::Dirty;
use crate::theme;

const MODAL_TITLE: &str = " History ";
const MODAL_WIDTH_PERCENT: u16 = 92;
const MODAL_MAX_HEIGHT_PERCENT: u16 = 90;
const MODAL_MIN_WIDTH: u16 = 60;

pub const HISTORY_BANNER_PREFIX: &str = "History · original text outside active context";
const HISTORY_BANNER_HINT: &str = " · ←/→ epoch · F2 tree · Esc live";
const HISTORY_LOADING_MSG: &str = "  Loading earlier conversation history…";
const HISTORY_EMPTY_MSG: &str = "  Earlier transcript unavailable · summary only";

const FOOTER_HINTS: &[(&str, &str)] = &[
    ("↑/↓", "scroll"),
    ("←/→", "epoch"),
    ("F2", "tree"),
    ("Esc", "live"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryEpochSource {
    V4Compaction {
        compaction_event_id: EventId,
        source_tip: EventId,
        tokens_before: u32,
        tokens_after: u32,
    },
    LegacyArchive {
        seq: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryEpochSummary {
    pub source: HistoryEpochSource,
    pub label: String,
}

impl HistoryEpochSummary {
    pub fn from_v4(
        compaction_event_id: EventId,
        source_tip: EventId,
        tokens_before: u32,
        tokens_after: u32,
    ) -> Self {
        let label = if tokens_before > 0 || tokens_after > 0 {
            format!(
                "{} → {}",
                format_tokens(tokens_before),
                format_tokens(tokens_after),
            )
        } else {
            format!("event #{source_tip}")
        };
        Self {
            source: HistoryEpochSource::V4Compaction {
                compaction_event_id,
                source_tip,
                tokens_before,
                tokens_after,
            },
            label,
        }
    }

    pub fn from_archive(seq: u64) -> Self {
        Self {
            source: HistoryEpochSource::LegacyArchive { seq },
            label: format!("archive #{seq}"),
        }
    }

    pub fn tree_event_id(&self) -> Option<EventId> {
        match self.source {
            HistoryEpochSource::V4Compaction { source_tip, .. } => Some(source_tip),
            HistoryEpochSource::LegacyArchive { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryOverlayAction {
    Close,
    Consumed,
    LoadEpoch {
        generation: u64,
        session_id: MakiId,
        source: HistoryEpochSource,
    },
    OpenTree {
        session_id: MakiId,
        event_id: Option<EventId>,
    },
}

struct OpenState {
    session_id: MakiId,
    generation: u64,
    epochs: Vec<HistoryEpochSummary>,
    current: usize,
    loading: bool,
    error: Option<String>,
    panel: MessagesPanel,
    popup_area: Rect,
    body_area: Rect,
}

pub struct HistoryOverlay {
    owner: ScrollOwner,
    ui_config: UiConfig,
    lua_event_handle: EventHandle,
    state: Option<OpenState>,
}

impl HistoryOverlay {
    pub fn new(ui_config: UiConfig, lua_event_handle: EventHandle) -> Self {
        Self {
            owner: ScrollOwner::HistoryOverlay,
            ui_config,
            lua_event_handle,
            state: None,
        }
    }

    pub fn with_scroll_owner(mut self, owner: ScrollOwner) -> Self {
        self.owner = owner;
        self
    }

    pub fn open(
        &mut self,
        session_id: MakiId,
        epochs: Vec<HistoryEpochSummary>,
        initial_index: Option<usize>,
    ) -> Option<HistoryOverlayAction> {
        let generation = self
            .state
            .as_ref()
            .map_or(1, |st| st.generation.wrapping_add(1).max(1));
        let current = if epochs.is_empty() {
            0
        } else {
            initial_index
                .unwrap_or_else(|| epochs.len().saturating_sub(1))
                .min(epochs.len().saturating_sub(1))
        };
        let loading = !epochs.is_empty();
        let panel = MessagesPanel::new(self.ui_config.clone(), self.lua_event_handle.clone())
            .with_scroll_owner(self.owner.clone());
        let load_action = epochs.get(current).map(|epoch| HistoryOverlayAction::LoadEpoch {
            generation,
            session_id,
            source: epoch.source.clone(),
        });
        self.state = Some(OpenState {
            session_id,
            generation,
            epochs,
            current,
            loading,
            error: None,
            panel,
            popup_area: Rect::default(),
            body_area: Rect::default(),
        });
        load_action
    }

    pub fn is_open(&self) -> bool {
        self.state.is_some()
    }

    pub fn close(&mut self) {
        self.state = None;
    }

    #[cfg(test)]
    pub fn generation(&self) -> u64 {
        self.state.as_ref().map_or(0, |st| st.generation)
    }

    #[cfg(test)]
    pub fn epoch_count(&self) -> usize {
        self.state.as_ref().map_or(0, |st| st.epochs.len())
    }

    #[cfg(test)]
    pub fn current_epoch_index(&self) -> Option<usize> {
        self.state.as_ref().map(|st| st.current)
    }

    #[cfg(test)]
    pub fn loaded_message_count(&self) -> usize {
        self.state
            .as_ref()
            .map_or(0, |st| st.panel.message_count())
    }

    pub fn set_epoch_messages(
        &mut self,
        generation: u64,
        messages: &[Message],
        tool_outputs: &HashMap<String, Arc<ToolOutput>>,
    ) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if st.generation != generation {
            return;
        }
        st.loading = false;
        st.error = None;
        let display = history_to_display(
            messages,
            tool_outputs,
            &self.ui_config.tool_output_lines,
            self.ui_config.clock_format,
        );
        st.panel.load_messages(display);
        st.panel.scroll_to_top();
    }

    pub fn set_epoch_error(&mut self, generation: u64, err: String) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if st.generation != generation {
            return;
        }
        st.loading = false;
        st.error = Some(err);
    }

    pub fn tick(&mut self) -> Dirty {
        self.state
            .as_mut()
            .map_or(Dirty::NO, |st| st.panel.tick())
    }

    pub fn contains(&self, pos: Position) -> bool {
        self.state
            .as_ref()
            .is_some_and(|st| st.popup_area.contains(pos))
    }

    pub fn scroll(&mut self, delta: i32) {
        if let Some(st) = self.state.as_mut() {
            st.panel.scroll(delta);
        }
    }

    pub fn scroll_to(&mut self, position: u32) {
        if let Some(st) = self.state.as_mut() {
            st.panel.scroll_to_row(position);
        }
    }

    pub fn handle_mouse_click(&mut self, pos: Position) -> HistoryOverlayAction {
        let Some(st) = self.state.as_mut() else {
            return HistoryOverlayAction::Close;
        };
        if !st.popup_area.contains(pos) {
            return HistoryOverlayAction::Consumed;
        }
        if st.body_area.contains(pos) {
            let _ = st.panel.handle_click(pos.y, pos.x, st.body_area);
        }
        HistoryOverlayAction::Consumed
    }

    pub fn handle_key(&mut self, key_ev: KeyEvent) -> HistoryOverlayAction {
        let Some(st) = self.state.as_mut() else {
            return HistoryOverlayAction::Close;
        };
        if key::QUIT.matches(key_ev) {
            self.state = None;
            return HistoryOverlayAction::Close;
        }
        if key::TREE.matches(key_ev) {
            let session_id = st.session_id;
            let event_id = st.epochs.get(st.current).and_then(HistoryEpochSummary::tree_event_id);
            self.state = None;
            return HistoryOverlayAction::OpenTree {
                session_id,
                event_id,
            };
        }
        if key::SCROLL_HALF_UP.matches(key_ev) {
            let half = st.panel.half_page();
            st.panel.scroll(half);
            return HistoryOverlayAction::Consumed;
        }
        if key::SCROLL_HALF_DOWN.matches(key_ev) {
            let half = st.panel.half_page();
            st.panel.scroll(-half);
            return HistoryOverlayAction::Consumed;
        }
        match key_ev.code {
            KeyCode::Esc => {
                self.state = None;
                HistoryOverlayAction::Close
            }
            KeyCode::Up | KeyCode::Char('k') => {
                st.panel.scroll(1);
                HistoryOverlayAction::Consumed
            }
            KeyCode::Down | KeyCode::Char('j') => {
                st.panel.scroll(-1);
                HistoryOverlayAction::Consumed
            }
            KeyCode::PageUp => {
                let page = st.panel.page();
                st.panel.scroll(page);
                HistoryOverlayAction::Consumed
            }
            KeyCode::PageDown => {
                let page = st.panel.page();
                st.panel.scroll(-page);
                HistoryOverlayAction::Consumed
            }
            KeyCode::Home | KeyCode::Char('g') => {
                st.panel.scroll_to_top();
                HistoryOverlayAction::Consumed
            }
            KeyCode::End | KeyCode::Char('G') => {
                st.panel.enable_auto_scroll();
                HistoryOverlayAction::Consumed
            }
            KeyCode::Left | KeyCode::Char('[') => self.step_epoch(-1),
            KeyCode::Right | KeyCode::Char(']') => self.step_epoch(1),
            _ => HistoryOverlayAction::Consumed,
        }
    }

    fn step_epoch(&mut self, delta: isize) -> HistoryOverlayAction {
        let Some(st) = self.state.as_mut() else {
            return HistoryOverlayAction::Consumed;
        };
        if st.epochs.len() <= 1 {
            return HistoryOverlayAction::Consumed;
        }
        let next = (st.current as isize + delta).clamp(0, (st.epochs.len() - 1) as isize) as usize;
        if next == st.current {
            return HistoryOverlayAction::Consumed;
        }
        st.current = next;
        st.generation = st.generation.wrapping_add(1).max(1);
        st.loading = true;
        st.error = None;
        st.panel.load_messages(Vec::new());
        HistoryOverlayAction::LoadEpoch {
            generation: st.generation,
            session_id: st.session_id,
            source: st.epochs[next].source.clone(),
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        let Some(st) = self.state.as_mut() else {
            return (Rect::default(), None);
        };
        let desired_h = area.height.saturating_sub(BORDER).max(6);
        let modal = Modal {
            title: MODAL_TITLE,
            width_percent: MODAL_WIDTH_PERCENT,
            min_width: MODAL_MIN_WIDTH.min(area.width),
            max_height_percent: MODAL_MAX_HEIGHT_PERCENT,
        };
        let (popup, inner) = modal.render_with_footer(
            frame,
            area,
            desired_h,
            Some(hint_footer(FOOTER_HINTS)),
        );
        st.popup_area = popup;
        st.body_area = Rect::default();
        if inner.width == 0 || inner.height == 0 {
            return (popup, None);
        }

        let [banner_area, body_area] =
            Layout::vertical([Constraint::Length(1), Constraint::Min(1)]).areas(inner);
        st.body_area = body_area;

        let t = theme::current();
        let epoch_tag = if st.epochs.is_empty() {
            String::new()
        } else {
            format!(
                " · epoch {}/{} ({})",
                st.current + 1,
                st.epochs.len(),
                st.epochs[st.current].label,
            )
        };
        let banner = Line::from(vec![
            Span::styled(
                format!(" {HISTORY_BANNER_PREFIX}"),
                t.keybind_key.add_modifier(Modifier::BOLD),
            ),
            Span::styled(epoch_tag, t.panel_title),
            Span::styled(HISTORY_BANNER_HINT, t.tool_dim),
        ]);
        frame.render_widget(Paragraph::new(banner), banner_area);

        if st.loading {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(HISTORY_LOADING_MSG, t.tool_dim))),
                body_area,
            );
        } else if let Some(err) = st.error.as_deref() {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(format!("  {err}"), t.error))),
                body_area,
            );
        } else if st.epochs.is_empty() {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(HISTORY_EMPTY_MSG, t.tool_dim))),
                body_area,
            );
        } else {
            st.panel.view(frame, body_area, false, false, &[]);
        }

        (popup, None)
    }
}

impl Overlay for HistoryOverlay {
    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn is_prompting(&self) -> bool {
        false
    }

    fn close(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn render_overlay(overlay: &mut HistoryOverlay, w: u16, h: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal
            .draw(|frame| {
                let area = frame.area();
                overlay.view(frame, area);
            })
            .unwrap();
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn renders_sticky_banner_steps_epochs_jumps_to_tree_and_closes_on_esc() {
        let mut overlay =
            HistoryOverlay::new(UiConfig::default(), EventHandle::disconnected_for_test());
        let id = MakiId::generate();
        let epochs = vec![
            HistoryEpochSummary::from_v4(10, 8, 120_000, 20_000),
            HistoryEpochSummary::from_archive(2),
        ];
        let act = overlay.open(id, epochs, None).unwrap();
        assert_eq!(overlay.epoch_count(), 2);
        assert_eq!(overlay.current_epoch_index(), Some(1));
        let gen1 = overlay.generation();
        assert_eq!(
            act,
            HistoryOverlayAction::LoadEpoch {
                generation: gen1,
                session_id: id,
                source: HistoryEpochSource::LegacyArchive { seq: 2 },
            }
        );

        overlay.set_epoch_messages(
            gen1,
            &[Message::user("archived original prompt".into())],
            &HashMap::new(),
        );
        assert_eq!(overlay.loaded_message_count(), 1);
        let screen = render_overlay(&mut overlay, 100, 20);
        assert!(screen.contains(HISTORY_BANNER_PREFIX), "{screen}");
        assert!(screen.contains("archived original prompt"), "{screen}");

        // Left arrow steps to epoch 0 (v4 compaction).
        let step = overlay.handle_key(KeyEvent::from(KeyCode::Left));
        assert_eq!(overlay.current_epoch_index(), Some(0));
        let gen2 = overlay.generation();
        assert_eq!(
            step,
            HistoryOverlayAction::LoadEpoch {
                generation: gen2,
                session_id: id,
                source: HistoryEpochSource::V4Compaction {
                    compaction_event_id: 10,
                    source_tip: 8,
                    tokens_before: 120_000,
                    tokens_after: 20_000,
                },
            }
        );

        // Stale generation update is ignored.
        overlay.set_epoch_messages(
            gen1,
            &[Message::user("stale".into())],
            &HashMap::new(),
        );
        assert_eq!(overlay.loaded_message_count(), 0);

        // F2 jumps to tree at source_tip = 8.
        let tree_act = overlay.handle_key(KeyEvent::from(KeyCode::F(2)));
        assert_eq!(
            tree_act,
            HistoryOverlayAction::OpenTree {
                session_id: id,
                event_id: Some(8),
            }
        );
        assert!(!overlay.is_open());

        // Esc closes cleanly back to live chat.
        let _ = overlay.open(id, vec![HistoryEpochSummary::from_archive(1)], None);
        assert!(overlay.is_open());
        assert_eq!(
            overlay.handle_key(KeyEvent::from(KeyCode::Esc)),
            HistoryOverlayAction::Close
        );
        assert!(!overlay.is_open());
    }
}
