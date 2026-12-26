// Wired into App and EventLoop in Phase 3B.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use maki_storage::catalog::{CatalogEntry, CatalogQuery, ChipKind, QueryContext, SessionCatalog};
use maki_storage::id::MakiId;
use maki_storage::search::{SearchHit, SearchUpdate};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::animation::{animation_elapsed_ms, spinner_str};
use crate::components::keybindings::key;
use crate::components::modal::{BORDER, Modal};
use crate::components::scrollbar::{ScrollOwner, render_vertical_scrollbar};
use crate::components::{CHEVRON, Overlay, hint_footer, is_ctrl, painted_width, render_field};
use crate::repaint::Cadence;
use crate::text_buffer::TextBuffer;
use crate::theme;

const MODAL_TITLE: &str = " Sessions ";
const MODAL_WIDTH_PERCENT: u16 = 88;
const MODAL_MAX_HEIGHT_PERCENT: u16 = 84;
const MODAL_MIN_WIDTH: u16 = 64;
const SPLIT_PREVIEW_BREAKPOINT: u16 = 96;
const LIST_SPLIT_PERCENT: u16 = 56;
const PREVIEW_SPLIT_PERCENT: u16 = 44;
const DEFAULT_VISIBLE_HITS_PER_SESSION: usize = 2;

const RENAME_PREFIX: &str = "Rename: ";
const CONFIRM_DELETE_HINT: &str = "  Ctrl+D again to delete";
const CURRENT_LABEL: &str = "current";
const EMPTY_SESSIONS_HINT: &str = "  No sessions yet. Press Ctrl+N to start one.";
const NO_MATCHES_HINT: &str = "  No matches";

const FOOTER_CATALOG: &[(&str, &str)] = &[
    ("Enter", "open"),
    ("Tab", "scope"),
    (key::DEEP_SEARCH.label, "full text"),
    (key::TREE.label, "tree"),
    ("Ctrl+N", "new"),
    ("Ctrl+R", "rename"),
    ("Ctrl+D", "delete"),
];

const FOOTER_DEEP: &[(&str, &str)] = &[
    ("Enter", "inspect"),
    ("Tab", "scope"),
    (key::TREE.label, "tree"),
    ("Esc", "back to catalog"),
];

const FOOTER_RENAME: &[(&str, &str)] = &[("Enter", "save"), ("Esc", "cancel")];

const AGE_UNITS: &[(u64, &str)] = &[
    (31_536_000, "y"),
    (2_592_000, "mo"),
    (604_800, "w"),
    (86_400, "d"),
    (3_600, "h"),
    (60, "m"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchScope {
    ThisDir,
    ThisRepo,
    AllProjects,
}

impl SearchScope {
    pub const ALL: [Self; 3] = [Self::ThisDir, Self::ThisRepo, Self::AllProjects];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ThisDir => "This dir",
            Self::ThisRepo => "This repo",
            Self::AllProjects => "All projects",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::ThisDir => Self::ThisRepo,
            Self::ThisRepo => Self::AllProjects,
            Self::AllProjects => Self::ThisDir,
        }
    }

    pub const fn prev(self) -> Self {
        match self {
            Self::ThisDir => Self::AllProjects,
            Self::ThisRepo => Self::ThisDir,
            Self::AllProjects => Self::ThisRepo,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveSessionStatus {
    NeedsInput,
    Working,
    Idle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSessionInfo {
    pub id: MakiId,
    pub title: String,
    pub cwd: String,
    pub status: LiveSessionStatus,
    pub focused: bool,
    pub updated_at: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSearchAction {
    Close,
    Consumed,
    ResumeSession(MakiId),
    InspectNode {
        session_id: MakiId,
        event_id: u64,
        archive_seq: Option<u64>,
    },
    OpenTreeAt {
        session_id: MakiId,
        event_id: u64,
    },
    NewSession,
    RenameSession {
        id: MakiId,
        title: String,
    },
    DeleteSession(MakiId),
    StartDeepSearch {
        generation: u64,
        query: Box<CatalogQuery>,
        scope: SearchScope,
    },
    CancelDeepSearch(u64),
}

#[derive(Debug, Clone)]
struct CatalogRowItem {
    entry: CatalogEntry,
    live: Option<LiveSessionInfo>,
}

impl CatalogRowItem {
    fn id(&self) -> MakiId {
        self.entry.id
    }

    fn title(&self) -> &str {
        self.live
            .as_ref()
            .filter(|l| !l.title.is_empty())
            .map_or(self.entry.title.as_str(), |l| l.title.as_str())
    }

    fn updated_at(&self) -> u64 {
        self.live
            .as_ref()
            .map_or(self.entry.updated_at, |l| l.updated_at.max(self.entry.updated_at))
    }

    fn is_focused(&self) -> bool {
        self.live.as_ref().is_some_and(|l| l.focused)
    }

    fn is_working(&self) -> bool {
        self.live
            .as_ref()
            .is_some_and(|l| l.status == LiveSessionStatus::Working)
    }
}

#[derive(Debug, Clone)]
struct DeepSessionGroup {
    session_id: MakiId,
    session_title: String,
    cwd: String,
    hits: Vec<SearchHit>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DeepRowKey {
    SessionHeader(MakiId),
    Hit {
        session_id: MakiId,
        event_id: u64,
        archive_seq: Option<u64>,
    },
    MoreToggle(MakiId),
}

#[derive(Debug, Clone)]
enum DeepDisplayRow {
    SessionHeader {
        group_idx: usize,
    },
    Hit {
        group_idx: usize,
        hit_idx: usize,
    },
    MoreToggle {
        group_idx: usize,
        hidden_count: usize,
    },
}

impl DeepDisplayRow {
    fn key(&self, groups: &[DeepSessionGroup]) -> DeepRowKey {
        match *self {
            Self::SessionHeader { group_idx } => {
                DeepRowKey::SessionHeader(groups[group_idx].session_id)
            }
            Self::Hit { group_idx, hit_idx } => {
                let hit = &groups[group_idx].hits[hit_idx];
                DeepRowKey::Hit {
                    session_id: hit.session_id,
                    event_id: hit.event_id,
                    archive_seq: hit.archive_seq,
                }
            }
            Self::MoreToggle { group_idx, .. } => {
                DeepRowKey::MoreToggle(groups[group_idx].session_id)
            }
        }
    }
}

struct RenameState {
    id: MakiId,
    buffer: TextBuffer,
}

struct OpenState {
    catalog: SessionCatalog,
    live_map: HashMap<MakiId, LiveSessionInfo>,
    deleted_ids: HashSet<MakiId>,
    renamed_titles: HashMap<MakiId, String>,
    query_ctx: QueryContext,
    scope: SearchScope,
    scope_locked: bool,
    search: TextBuffer,
    parsed_query: CatalogQuery,
    catalog_rows: Vec<CatalogRowItem>,
    selected: usize,
    scroll_offset: usize,
    viewport_height: usize,
    confirm_delete: Option<MakiId>,
    rename: Option<RenameState>,
    // Tier 2 streaming deep search state
    deep_active: bool,
    deep_running: bool,
    deep_gen: u64,
    deep_scanned: usize,
    deep_total: usize,
    deep_hits_found: usize,
    deep_truncated: bool,
    deep_groups: Vec<DeepSessionGroup>,
    deep_group_index: HashMap<MakiId, usize>,
    deep_expanded: HashSet<MakiId>,
    deep_rows: Vec<DeepDisplayRow>,
    // Cached layout rects for mouse handling
    popup_area: Rect,
    scope_rects: Vec<(SearchScope, Rect)>,
    list_area: Rect,
}

pub struct SessionSearchModal {
    owner: ScrollOwner,
    state: Option<OpenState>,
}

impl Default for SessionSearchModal {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionSearchModal {
    pub fn new() -> Self {
        Self {
            owner: ScrollOwner::Search,
            state: None,
        }
    }

    pub fn with_scroll_owner(mut self, owner: ScrollOwner) -> Self {
        self.owner = owner;
        self
    }

    pub fn open(
        &mut self,
        catalog: SessionCatalog,
        live_sessions: Vec<LiveSessionInfo>,
        query_ctx: QueryContext,
    ) {
        self.open_with_options(catalog, live_sessions, query_ctx, false);
    }

    pub fn open_with_options(
        &mut self,
        catalog: SessionCatalog,
        live_sessions: Vec<LiveSessionInfo>,
        query_ctx: QueryContext,
        select_latest_stored: bool,
    ) {
        let mut live_map = HashMap::with_capacity(live_sessions.len());
        for live in live_sessions {
            live_map.insert(live.id, live);
        }
        let mut st = OpenState {
            catalog,
            live_map,
            deleted_ids: HashSet::new(),
            renamed_titles: HashMap::new(),
            query_ctx,
            scope: SearchScope::ThisDir,
            scope_locked: false,
            search: TextBuffer::new(String::new()),
            parsed_query: CatalogQuery::default(),
            catalog_rows: Vec::new(),
            selected: 0,
            scroll_offset: 0,
            viewport_height: 20,
            confirm_delete: None,
            rename: None,
            deep_active: false,
            deep_running: false,
            deep_gen: 0,
            deep_scanned: 0,
            deep_total: 0,
            deep_hits_found: 0,
            deep_truncated: false,
            deep_groups: Vec::new(),
            deep_group_index: HashMap::new(),
            deep_expanded: HashSet::new(),
            deep_rows: Vec::new(),
            popup_area: Rect::default(),
            scope_rects: Vec::new(),
            list_area: Rect::default(),
        };
        st.rebuild_catalog_rows();
        if select_latest_stored
            && let Some(pos) = st
                .catalog_rows
                .iter()
                .position(|row| !row.is_focused() && (row.entry.turn_count > 0 || row.entry.file_size > 0 || row.live.is_none()))
        {
            st.selected = pos;
        }
        self.state = Some(st);
    }

    pub fn selected_session_id(&self) -> Option<MakiId> {
        let st = self.state.as_ref()?;
        if st.deep_active {
            st.deep_rows.get(st.selected).map(|row| match *row {
                DeepDisplayRow::SessionHeader { group_idx }
                | DeepDisplayRow::Hit { group_idx, .. }
                | DeepDisplayRow::MoreToggle { group_idx, .. } => {
                    st.deep_groups[group_idx].session_id
                }
            })
        } else {
            st.catalog_rows.get(st.selected).map(CatalogRowItem::id)
        }
    }

    pub fn apply_rename(&mut self, id: MakiId, title: String) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        st.renamed_titles.insert(id, title.clone());
        if let Some(live) = st.live_map.get_mut(&id) {
            live.title = title.clone();
        }
        for group in &mut st.deep_groups {
            if group.session_id == id {
                group.session_title = title.clone();
            }
        }
        st.rebuild_catalog_rows();
        if let Some(pos) = st.catalog_rows.iter().position(|row| row.id() == id) {
            st.selected = pos;
        }
    }

    pub fn mark_deleted(&mut self, id: MakiId) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        st.deleted_ids.insert(id);
        st.live_map.remove(&id);
        let prev = st.selected;
        st.rebuild_catalog_rows();
        if !st.catalog_rows.is_empty() {
            st.selected = prev.min(st.catalog_rows.len() - 1);
        }
    }

    pub fn is_open(&self) -> bool {
        self.state.is_some()
    }

    pub fn close(&mut self) {
        self.state = None;
    }

    pub fn scope(&self) -> Option<SearchScope> {
        self.state.as_ref().map(|s| s.scope)
    }

    pub fn is_deep_search_active(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.deep_active)
    }

    pub fn deep_search_gen(&self) -> u64 {
        self.state.as_ref().map_or(0, |s| s.deep_gen)
    }

    pub fn visible_row_count(&self) -> usize {
        self.state.as_ref().map_or(0, OpenState::active_len)
    }

    pub fn deep_search_candidates(&self) -> Vec<CatalogEntry> {
        let Some(st) = self.state.as_ref() else {
            return Vec::new();
        };
        let eff = st.effective_query();
        st.catalog
            .candidates_for_deep_search(&eff, &st.query_ctx)
            .into_iter()
            .filter(|e| !st.deleted_ids.contains(&e.id))
            .collect()
    }

    pub fn apply_search_update(&mut self, generation: u64, update: SearchUpdate) -> bool {
        let Some(st) = self.state.as_mut() else {
            return false;
        };
        if !st.deep_active || generation != st.deep_gen {
            return false;
        }
        match update {
            SearchUpdate::Hits(batch) => {
                let prev_key = st.selected_deep_key();
                for hit in batch {
                    if st.deleted_ids.contains(&hit.session_id) {
                        continue;
                    }
                    if let Some(&gidx) = st.deep_group_index.get(&hit.session_id) {
                        st.deep_groups[gidx].hits.push(hit);
                    } else {
                        let gidx = st.deep_groups.len();
                        let sid = hit.session_id;
                        let title = st
                            .renamed_titles
                            .get(&sid)
                            .cloned()
                            .unwrap_or_else(|| hit.session_title.clone());
                        let cwd = hit.cwd.clone();
                        st.deep_group_index.insert(sid, gidx);
                        st.deep_groups.push(DeepSessionGroup {
                            session_id: sid,
                            session_title: title,
                            cwd,
                            hits: vec![hit],
                        });
                    }
                }
                st.rebuild_deep_rows(prev_key);
            }
            SearchUpdate::Progress {
                scanned_sessions,
                total_sessions,
                hits_found,
            } => {
                st.deep_scanned = scanned_sessions;
                st.deep_total = total_sessions;
                st.deep_hits_found = hits_found;
            }
            SearchUpdate::Done {
                scanned_sessions,
                total_sessions,
                truncated,
            } => {
                st.deep_scanned = scanned_sessions;
                st.deep_total = total_sessions;
                st.deep_truncated = truncated;
                st.deep_running = false;
            }
        }
        true
    }

    pub fn contains(&self, pos: Position) -> bool {
        self.state
            .as_ref()
            .is_some_and(|s| s.popup_area.contains(pos))
    }

    pub fn scroll(&mut self, delta: i32) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        let len = st.active_len();
        let max_offset = len.saturating_sub(st.viewport_height);
        if delta > 0 {
            st.scroll_offset = st.scroll_offset.saturating_sub(delta as usize);
        } else {
            st.scroll_offset =
                (st.scroll_offset + delta.unsigned_abs() as usize).min(max_offset);
        }
    }

    pub fn scroll_to(&mut self, offset: u32) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        let len = st.active_len();
        if len == 0 {
            return;
        }
        let max_offset = len.saturating_sub(st.viewport_height);
        st.scroll_offset = (offset as usize).min(max_offset);
        let bottom = (st.scroll_offset + st.viewport_height.saturating_sub(1)).min(len - 1);
        st.selected = st.selected.clamp(st.scroll_offset, bottom);
        st.confirm_delete = None;
    }

    pub fn handle_mouse_click(&mut self, pos: Position) -> SessionSearchAction {
        let Some(st) = self.state.as_mut() else {
            return SessionSearchAction::Close;
        };
        if !st.popup_area.contains(pos) || st.rename.is_some() {
            return SessionSearchAction::Consumed;
        }
        for &(scope, rect) in &st.scope_rects {
            if rect.contains(pos) {
                st.scope = scope;
                st.scope_locked = true;
                return st.on_scope_or_query_changed(false);
            }
        }
        if st.list_area.contains(pos) {
            let rel = pos.y.saturating_sub(st.list_area.y) as usize;
            let idx = st.scroll_offset + rel;
            if idx < st.active_len() {
                let already = st.selected == idx;
                st.selected = idx;
                st.confirm_delete = None;
                if already
                    && st.deep_active
                    && let Some(DeepDisplayRow::MoreToggle { group_idx, .. }) =
                        st.deep_rows.get(idx).cloned()
                {
                    let sid = st.deep_groups[group_idx].session_id;
                    st.deep_expanded.insert(sid);
                    let key = Some(DeepRowKey::SessionHeader(sid));
                    st.rebuild_deep_rows(key);
                }
            }
        }
        SessionSearchAction::Consumed
    }

    pub fn handle_paste(&mut self, text: &str) -> SessionSearchAction {
        let Some(st) = self.state.as_mut() else {
            return SessionSearchAction::Close;
        };
        if let Some(rename) = st.rename.as_mut() {
            rename.buffer.insert_text(text);
            return SessionSearchAction::Consumed;
        }
        let was_empty = st.search.value().trim().is_empty();
        st.search.insert_text(text);
        st.on_query_edited(was_empty)
    }

    pub fn handle_key(&mut self, key_ev: KeyEvent) -> SessionSearchAction {
        let Some(st) = self.state.as_mut() else {
            return SessionSearchAction::Close;
        };
        if key::QUIT.matches(key_ev) {
            let cancel_gen = st.deep_active.then_some(st.deep_gen);
            self.state = None;
            return cancel_gen.map_or(
                SessionSearchAction::Close,
                SessionSearchAction::CancelDeepSearch,
            );
        }

        if st.rename.is_some() {
            return st.handle_rename_key(key_ev);
        }

        // Ctrl+G toggles Tier 2 full-text deep search.
        if key::DEEP_SEARCH.matches(key_ev) {
            return st.toggle_deep_search();
        }
        if key::TREE.matches(key_ev) {
            if let Some((session_id, event_id)) = st.selected_tree_target() {
                return SessionSearchAction::OpenTreeAt {
                    session_id,
                    event_id,
                };
            }
            return SessionSearchAction::Consumed;
        }
        if key_ev.code == KeyCode::Char('n') && key_ev.modifiers == KeyModifiers::CONTROL {
            self.state = None;
            return SessionSearchAction::NewSession;
        }
        if key::REFRESH.matches(key_ev) && !st.deep_active {
            st.start_rename();
            return SessionSearchAction::Consumed;
        }
        if key::DELETE.matches(key_ev) && !st.deep_active {
            return st.handle_delete_key();
        }
        if key::DELETE_WORD.matches(key_ev) {
            let was_empty = st.search.value().trim().is_empty();
            st.search.remove_word_before_cursor();
            return st.on_query_edited(was_empty);
        }
        if key::SCROLL_HALF_UP.matches(key_ev) {
            st.move_page(-(st.half_page() as isize));
            return SessionSearchAction::Consumed;
        }
        if is_ctrl(&key_ev) {
            return SessionSearchAction::Consumed;
        }

        match key_ev.code {
            KeyCode::Esc => {
                if st.deep_active {
                    let generation = st.cancel_deep_search();
                    return SessionSearchAction::CancelDeepSearch(generation);
                }
                self.state = None;
                SessionSearchAction::Close
            }
            KeyCode::Tab => {
                st.scope = st.scope.next();
                st.scope_locked = true;
                st.on_scope_or_query_changed(false)
            }
            KeyCode::BackTab => {
                st.scope = st.scope.prev();
                st.scope_locked = true;
                st.on_scope_or_query_changed(false)
            }
            KeyCode::Up => {
                st.move_selection(-1);
                SessionSearchAction::Consumed
            }
            KeyCode::Down => {
                st.move_selection(1);
                SessionSearchAction::Consumed
            }
            KeyCode::PageUp => {
                st.move_page(-(st.viewport_height.max(1) as isize));
                SessionSearchAction::Consumed
            }
            KeyCode::PageDown => {
                st.move_page(st.viewport_height.max(1) as isize);
                SessionSearchAction::Consumed
            }
            KeyCode::Right if st.deep_active && st.search.cursor_byte() == st.search.value().len() => {
                st.expand_selected_deep_group();
                SessionSearchAction::Consumed
            }
            KeyCode::Left if st.deep_active && st.search.cursor_byte() == 0 => {
                st.collapse_selected_deep_group();
                SessionSearchAction::Consumed
            }
            KeyCode::Enter => self.handle_enter(),
            KeyCode::Left => {
                st.search.move_left();
                SessionSearchAction::Consumed
            }
            KeyCode::Right => {
                st.search.move_right();
                SessionSearchAction::Consumed
            }
            KeyCode::Home => {
                st.search.move_home();
                SessionSearchAction::Consumed
            }
            KeyCode::End => {
                st.search.move_end();
                SessionSearchAction::Consumed
            }
            KeyCode::Backspace => {
                let was_empty = st.search.value().trim().is_empty();
                st.search.remove_char();
                st.on_query_edited(was_empty)
            }
            KeyCode::Char(c) => {
                let was_empty = st.search.value().trim().is_empty();
                st.search.push_char(c);
                st.on_query_edited(was_empty)
            }
            _ => SessionSearchAction::Consumed,
        }
    }

    fn handle_enter(&mut self) -> SessionSearchAction {
        let st = self.state.as_mut().unwrap();
        if st.deep_active {
            let Some(row) = st.deep_rows.get(st.selected).cloned() else {
                return SessionSearchAction::Consumed;
            };
            match row {
                DeepDisplayRow::MoreToggle { group_idx, .. } => {
                    let sid = st.deep_groups[group_idx].session_id;
                    let first_hidden_key = st.deep_groups[group_idx]
                        .hits
                        .get(DEFAULT_VISIBLE_HITS_PER_SESSION)
                        .map(|h| DeepRowKey::Hit {
                            session_id: h.session_id,
                            event_id: h.event_id,
                            archive_seq: h.archive_seq,
                        });
                    st.deep_expanded.insert(sid);
                    st.rebuild_deep_rows(first_hidden_key);
                    SessionSearchAction::Consumed
                }
                DeepDisplayRow::SessionHeader { group_idx } => {
                    let sid = st.deep_groups[group_idx].session_id;
                    self.state = None;
                    SessionSearchAction::ResumeSession(sid)
                }
                DeepDisplayRow::Hit { group_idx, hit_idx } => {
                    let hit = &st.deep_groups[group_idx].hits[hit_idx];
                    SessionSearchAction::InspectNode {
                        session_id: hit.session_id,
                        event_id: hit.event_id,
                        archive_seq: hit.archive_seq,
                    }
                }
            }
        } else if let Some(item) = st.catalog_rows.get(st.selected) {
            let id = item.id();
            self.state = None;
            SessionSearchAction::ResumeSession(id)
        } else {
            SessionSearchAction::Consumed
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        let Some(st) = self.state.as_mut() else {
            return (Rect::default(), None);
        };
        let footer_hints = if st.rename.is_some() {
            FOOTER_RENAME
        } else if st.deep_active {
            FOOTER_DEEP
        } else {
            FOOTER_CATALOG
        };
        let desired_h = area.height.saturating_sub(BORDER).max(8);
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
            Some(hint_footer(footer_hints)),
        );
        st.popup_area = popup;
        st.scope_rects.clear();
        st.list_area = Rect::default();

        if inner.width == 0 || inner.height < 3 {
            return (popup, None);
        }

        let [header_area, input_area, body_area] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .areas(inner);

        render_scope_header(frame, header_area, st);
        let caret = render_search_input(frame, input_area, st);

        if area.width >= SPLIT_PREVIEW_BREAKPOINT {
            let [list_area, divider, preview_area] = Layout::horizontal([
                Constraint::Percentage(LIST_SPLIT_PERCENT),
                Constraint::Length(1),
                Constraint::Percentage(PREVIEW_SPLIT_PERCENT),
            ])
            .areas(body_area);
            st.list_area = list_area;
            render_vertical_divider(frame, divider);
            render_results_list(frame, list_area, st, &self.owner);
            render_preview(frame, preview_area, st);
        } else {
            st.list_area = body_area;
            render_results_list(frame, body_area, st, &self.owner);
        }

        (popup, caret)
    }
}

impl Overlay for SessionSearchModal {
    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn close(&mut self) {
        self.close();
    }

    fn is_prompting(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.rename.is_some())
    }

    fn cadence(&self) -> Cadence {
        let spinning = self.state.as_ref().is_some_and(|s| {
            s.deep_running || s.catalog_rows.iter().any(CatalogRowItem::is_working)
        });
        Cadence::when(spinning, Cadence::SPINNER)
    }
}

impl OpenState {
    fn half_page(&self) -> usize {
        (self.viewport_height / 2).max(1)
    }

    fn active_len(&self) -> usize {
        if self.deep_active {
            self.deep_rows.len()
        } else {
            self.catalog_rows.len()
        }
    }

    fn selected_deep_key(&self) -> Option<DeepRowKey> {
        self.deep_rows
            .get(self.selected)
            .map(|r| r.key(&self.deep_groups))
    }

    fn selected_tree_target(&self) -> Option<(MakiId, u64)> {
        if self.deep_active {
            match self.deep_rows.get(self.selected)? {
                DeepDisplayRow::SessionHeader { group_idx }
                | DeepDisplayRow::MoreToggle { group_idx, .. } => {
                    let g = &self.deep_groups[*group_idx];
                    Some((g.session_id, g.hits.first().map_or(0, |h| h.event_id)))
                }
                DeepDisplayRow::Hit { group_idx, hit_idx } => {
                    let h = &self.deep_groups[*group_idx].hits[*hit_idx];
                    Some((h.session_id, h.event_id))
                }
            }
        } else {
            self.catalog_rows.get(self.selected).map(|c| (c.id(), 0))
        }
    }

    fn effective_query(&self) -> CatalogQuery {
        let mut q = self.parsed_query.clone();
        if q.cwd.is_empty() && q.repo.is_empty() {
            match self.scope {
                SearchScope::ThisDir => q.cwd.push(".".to_owned()),
                SearchScope::ThisRepo => q.repo.push(".".to_owned()),
                SearchScope::AllProjects => {}
            }
        }
        q
    }

    fn on_query_edited(&mut self, was_empty: bool) -> SessionSearchAction {
        let is_empty = self.search.value().trim().is_empty();
        if !self.scope_locked {
            if was_empty && !is_empty {
                self.scope = SearchScope::AllProjects;
            } else if !was_empty && is_empty {
                self.scope = SearchScope::ThisDir;
            }
        }
        self.on_scope_or_query_changed(true)
    }

    fn on_scope_or_query_changed(&mut self, query_changed: bool) -> SessionSearchAction {
        self.confirm_delete = None;
        self.parsed_query = CatalogQuery::parse(self.search.value());
        self.rebuild_catalog_rows();

        let wants_deep = self.parsed_query.wants_deep_search();
        if wants_deep {
            self.deep_active = true;
            return self.start_deep_search_run();
        }
        if self.deep_active {
            if self.search.value().trim().is_empty() && query_changed {
                let generation = self.cancel_deep_search();
                return SessionSearchAction::CancelDeepSearch(generation);
            }
            return self.start_deep_search_run();
        }
        SessionSearchAction::Consumed
    }

    fn toggle_deep_search(&mut self) -> SessionSearchAction {
        if self.deep_active {
            let generation = self.cancel_deep_search();
            return SessionSearchAction::CancelDeepSearch(generation);
        }
        self.deep_active = true;
        self.start_deep_search_run()
    }

    fn start_deep_search_run(&mut self) -> SessionSearchAction {
        self.deep_gen = self.deep_gen.wrapping_add(1).max(1);
        self.deep_running = true;
        self.deep_scanned = 0;
        let eff = self.effective_query();
        self.deep_total = self
            .catalog
            .candidates_for_deep_search(&eff, &self.query_ctx)
            .iter()
            .filter(|e| !self.deleted_ids.contains(&e.id))
            .count();
        self.deep_hits_found = 0;
        self.deep_truncated = false;
        self.deep_groups.clear();
        self.deep_group_index.clear();
        self.deep_expanded.clear();
        self.deep_rows.clear();
        self.selected = 0;
        self.scroll_offset = 0;

        SessionSearchAction::StartDeepSearch {
            generation: self.deep_gen,
            query: Box::new(eff),
            scope: self.scope,
        }
    }

    fn cancel_deep_search(&mut self) -> u64 {
        let generation = self.deep_gen;
        self.deep_active = false;
        self.deep_running = false;
        self.deep_groups.clear();
        self.deep_group_index.clear();
        self.deep_expanded.clear();
        self.deep_rows.clear();
        self.selected = 0;
        self.scroll_offset = 0;
        generation
    }

    fn rebuild_catalog_rows(&mut self) {
        let query_empty = self.search.value().trim().is_empty();
        let eff = self.effective_query();
        let ranked = self.catalog.filter_and_rank(&eff, &self.query_ctx);

        let mut seen: HashSet<MakiId> = HashSet::with_capacity(ranked.len() + self.live_map.len());
        let mut items: Vec<CatalogRowItem> = Vec::with_capacity(ranked.len() + self.live_map.len());

        for m in ranked {
            if self.deleted_ids.contains(&m.entry.id) {
                continue;
            }
            let mut entry = m.entry;
            if let Some(renamed) = self.renamed_titles.get(&entry.id) {
                entry.title = renamed.clone();
            }
            let live = self.live_map.get(&entry.id).cloned();
            seen.insert(entry.id);
            items.push(CatalogRowItem { entry, live });
        }

        // Include live sessions that may not yet have flushed to the catalog when query is empty.
        if query_empty {
            for live in self.live_map.values() {
                if self.deleted_ids.contains(&live.id) || seen.contains(&live.id) {
                    continue;
                }
                if self.scope == SearchScope::ThisDir
                    && let Some(cur) = self.query_ctx.current_cwd.as_deref()
                    && !path_matches_scope(&live.cwd, cur)
                {
                    continue;
                }
                let title = self
                    .renamed_titles
                    .get(&live.id)
                    .cloned()
                    .unwrap_or_else(|| live.title.clone());
                items.push(CatalogRowItem {
                    entry: CatalogEntry {
                        id: live.id,
                        cwd: live.cwd.clone(),
                        repo_root: None,
                        title,
                        first_user_msg: String::new(),
                        last_user_msg: String::new(),
                        created_at: live.updated_at,
                        updated_at: live.updated_at,
                        turn_count: 0,
                        branch_count: 1,
                        branch_names: Vec::new(),
                        labels: Vec::new(),
                        touched_files: Vec::new(),
                        touched_files_truncated: false,
                        format_version: 4,
                        file_size: 0,
                    },
                    live: Some(live.clone()),
                });
            }
            // Empty query matches /sessions ergonomics: current session first, then recency.
            items.sort_by(|a, b| {
                b.is_focused()
                    .cmp(&a.is_focused())
                    .then_with(|| b.updated_at().cmp(&a.updated_at()))
                    .then_with(|| a.id().cmp(&b.id()))
            });
        }

        self.catalog_rows = items;
        if !self.deep_active {
            self.selected = 0;
            self.scroll_offset = 0;
        }
    }

    fn rebuild_deep_rows(&mut self, preserve_key: Option<DeepRowKey>) {
        self.deep_rows.clear();
        for (gidx, group) in self.deep_groups.iter().enumerate() {
            self.deep_rows
                .push(DeepDisplayRow::SessionHeader { group_idx: gidx });
            let expanded = self.deep_expanded.contains(&group.session_id);
            let show_count = if expanded {
                group.hits.len()
            } else {
                group.hits.len().min(DEFAULT_VISIBLE_HITS_PER_SESSION)
            };
            for hidx in 0..show_count {
                self.deep_rows.push(DeepDisplayRow::Hit {
                    group_idx: gidx,
                    hit_idx: hidx,
                });
            }
            if !expanded && group.hits.len() > DEFAULT_VISIBLE_HITS_PER_SESSION {
                self.deep_rows.push(DeepDisplayRow::MoreToggle {
                    group_idx: gidx,
                    hidden_count: group.hits.len() - DEFAULT_VISIBLE_HITS_PER_SESSION,
                });
            }
        }

        if let Some(target_key) = preserve_key
            && let Some(pos) = self
                .deep_rows
                .iter()
                .position(|r| r.key(&self.deep_groups) == target_key)
        {
            self.selected = pos;
        } else if self.deep_rows.is_empty() {
            self.selected = 0;
        } else {
            self.selected = self.selected.min(self.deep_rows.len() - 1);
        }
        self.ensure_visible();
    }

    fn expand_selected_deep_group(&mut self) {
        let Some(row) = self.deep_rows.get(self.selected) else {
            return;
        };
        let gidx = match *row {
            DeepDisplayRow::SessionHeader { group_idx }
            | DeepDisplayRow::Hit { group_idx, .. }
            | DeepDisplayRow::MoreToggle { group_idx, .. } => group_idx,
        };
        let sid = self.deep_groups[gidx].session_id;
        if self.deep_expanded.insert(sid) {
            let key = self.selected_deep_key();
            self.rebuild_deep_rows(key);
        }
    }

    fn collapse_selected_deep_group(&mut self) {
        let Some(row) = self.deep_rows.get(self.selected) else {
            return;
        };
        let gidx = match *row {
            DeepDisplayRow::SessionHeader { group_idx }
            | DeepDisplayRow::Hit { group_idx, .. }
            | DeepDisplayRow::MoreToggle { group_idx, .. } => group_idx,
        };
        let sid = self.deep_groups[gidx].session_id;
        if self.deep_expanded.remove(&sid) {
            self.rebuild_deep_rows(Some(DeepRowKey::SessionHeader(sid)));
        }
    }

    fn start_rename(&mut self) {
        let Some(item) = self.catalog_rows.get(self.selected) else {
            return;
        };
        self.confirm_delete = None;
        let mut buffer = TextBuffer::new(item.title().to_owned());
        buffer.move_end();
        self.rename = Some(RenameState {
            id: item.id(),
            buffer,
        });
    }

    fn handle_rename_key(&mut self, key_ev: KeyEvent) -> SessionSearchAction {
        if key::DELETE_WORD.matches(key_ev) {
            if let Some(r) = self.rename.as_mut() {
                r.buffer.remove_word_before_cursor();
            }
            return SessionSearchAction::Consumed;
        }
        match key_ev.code {
            KeyCode::Esc => {
                self.rename = None;
                SessionSearchAction::Consumed
            }
            KeyCode::Enter => {
                let Some(rename) = self.rename.take() else {
                    return SessionSearchAction::Consumed;
                };
                let title = rename.buffer.value().trim().to_owned();
                if title.is_empty() {
                    return SessionSearchAction::Consumed;
                }
                self.renamed_titles.insert(rename.id, title.clone());
                if let Some(live) = self.live_map.get_mut(&rename.id) {
                    live.title = title.clone();
                }
                self.rebuild_catalog_rows();
                if let Some(pos) = self.catalog_rows.iter().position(|c| c.id() == rename.id) {
                    self.selected = pos;
                    self.ensure_visible();
                }
                SessionSearchAction::RenameSession {
                    id: rename.id,
                    title,
                }
            }
            _ => {
                if let Some(r) = self.rename.as_mut() {
                    r.buffer.handle_key(key_ev);
                }
                SessionSearchAction::Consumed
            }
        }
    }

    fn handle_delete_key(&mut self) -> SessionSearchAction {
        let Some(item) = self.catalog_rows.get(self.selected) else {
            return SessionSearchAction::Consumed;
        };
        let id = item.id();
        if self.confirm_delete == Some(id) {
            self.confirm_delete = None;
            self.deleted_ids.insert(id);
            self.live_map.remove(&id);
            let prev = self.selected;
            self.rebuild_catalog_rows();
            if !self.catalog_rows.is_empty() {
                self.selected = prev.min(self.catalog_rows.len() - 1);
                self.ensure_visible();
            }
            return SessionSearchAction::DeleteSession(id);
        }
        self.confirm_delete = Some(id);
        SessionSearchAction::Consumed
    }

    fn move_selection(&mut self, delta: isize) {
        let len = self.active_len();
        if len == 0 {
            return;
        }
        self.selected = if delta > 0 {
            (self.selected + 1) % len
        } else if self.selected == 0 {
            len - 1
        } else {
            self.selected - 1
        };
        self.confirm_delete = None;
        self.ensure_visible();
    }

    fn move_page(&mut self, delta: isize) {
        let len = self.active_len();
        if len == 0 {
            return;
        }
        self.selected = if delta < 0 {
            self.selected.saturating_sub(delta.unsigned_abs())
        } else {
            (self.selected + delta as usize).min(len - 1)
        };
        self.confirm_delete = None;
        self.ensure_visible();
    }

    fn ensure_visible(&mut self) {
        let len = self.active_len();
        if self.viewport_height == 0 || len == 0 {
            return;
        }
        if self.selected < self.scroll_offset {
            self.scroll_offset = self.selected;
        } else if self.selected >= self.scroll_offset + self.viewport_height {
            self.scroll_offset = self.selected + 1 - self.viewport_height;
        }
        let max_offset = len.saturating_sub(self.viewport_height);
        self.scroll_offset = self.scroll_offset.min(max_offset);
    }
}

fn path_matches_scope(candidate: &str, scope: &str) -> bool {
    let cand = candidate.trim_end_matches(['/', '\\']);
    let base = scope.trim_end_matches(['/', '\\']);
    if cand == base {
        return true;
    }
    cand.strip_prefix(base)
        .is_some_and(|rest| rest.starts_with('/') || rest.starts_with('\\'))
}

fn basename_or_full(path: &str) -> &str {
    let trimmed = path.trim_end_matches(['/', '\\']);
    trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

fn format_age(ts: u64, now_secs: u64) -> String {
    let ts_secs = if ts >= 10_000_000_000 { ts / 1_000 } else { ts };
    let delta = now_secs.saturating_sub(ts_secs);
    for &(unit, suffix) in AGE_UNITS {
        if delta >= unit {
            return format!("{}{suffix} ago", delta / unit);
        }
    }
    "just now".to_owned()
}

fn truncate_cols(s: &str, max_cols: usize) -> String {
    if s.width() <= max_cols {
        return s.to_owned();
    }
    if max_cols == 0 {
        return String::new();
    }
    let target = max_cols.saturating_sub(1);
    let mut width = 0usize;
    let mut out = String::with_capacity(s.len().min(max_cols + 4));
    for ch in s.chars() {
        let cw = ch.width().unwrap_or(0);
        if width + cw > target {
            break;
        }
        width += cw;
        out.push(ch);
    }
    out.push('…');
    out
}

// --- Rendering ---

fn render_scope_header(frame: &mut Frame, area: Rect, st: &mut OpenState) {
    let t = theme::current();
    let mut spans = vec![Span::raw("  ")];
    let mut col = area.x + 2;

    for scope in SearchScope::ALL {
        let active = scope == st.scope;
        let text = if active {
            format!("[{}]", scope.label())
        } else {
            format!(" {} ", scope.label())
        };
        let w = text.width() as u16;
        let rect = Rect::new(col, area.y, w.min(area.right().saturating_sub(col)), 1);
        st.scope_rects.push((scope, rect));
        let style = if active {
            t.accent.add_modifier(Modifier::BOLD)
        } else {
            t.tool_dim
        };
        spans.push(Span::styled(text, style));
        spans.push(Span::raw(" "));
        col = col.saturating_add(w + 1);
    }

    if st.deep_active {
        let prefix = if st.deep_running {
            format!("  {}", spinner_str(animation_elapsed_ms()))
        } else {
            "  ".to_owned()
        };
        let trunc = if st.deep_truncated { " (truncated)" } else { "" };
        spans.push(Span::styled(prefix, t.spinner));
        spans.push(Span::styled(
            format!(
                "Full text · {}/{} sessions{trunc}",
                st.deep_scanned, st.deep_total
            ),
            t.todo_in_progress,
        ));
    } else {
        spans.push(Span::styled(
            format!("  Catalog · {} sessions", st.catalog_rows.len()),
            t.tool_dim,
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_search_input(frame: &mut Frame, area: Rect, st: &OpenState) -> Option<Position> {
    let t = theme::current();
    if let Some(rename) = st.rename.as_ref() {
        return render_field(
            frame,
            area,
            vec![Span::styled(format!("  {RENAME_PREFIX}"), t.accent)],
            rename.buffer.value(),
            rename.buffer.cursor_byte(),
            t.cursor,
        );
    }

    let text = st.search.value();
    let cursor = st.search.cursor_byte();
    let chips = st.parsed_query.chips();

    let mut spans = vec![Span::styled(format!("  {CHEVRON}"), t.tool_dim)];
    let mut caret_col = painted_width(&spans);
    let mut pos = 0usize;
    let mut caret_placed = false;

    for (idx, ch) in text.char_indices() {
        let ch_style = chip_style_at(idx, chips, &t);
        if idx == cursor {
            caret_col = painted_width(&spans);
            let sym = if ch.is_control() { ' ' } else { ch };
            spans.push(Span::styled(sym.to_string(), t.cursor));
            caret_placed = true;
        } else {
            spans.push(Span::styled(ch.to_string(), ch_style));
        }
        pos = idx + ch.len_utf8();
    }
    if !caret_placed {
        let _ = pos;
        caret_col = painted_width(&spans);
        spans.push(Span::styled(" ", t.cursor));
    }

    if text.is_empty() {
        spans.push(Span::styled(
            "Filter or chip (cwd: repo: label: branch: file: text:)",
            t.input_placeholder,
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), area);
    let x = area.x.saturating_add(caret_col as u16);
    (x < area.right()).then_some(Position::new(x, area.y))
}

fn chip_style_at(byte_idx: usize, chips: &[maki_storage::catalog::QueryChip], t: &theme::Theme) -> Style {
    for chip in chips {
        if chip.span.contains(&byte_idx) {
            return match chip.kind {
                ChipKind::Text | ChipKind::Role | ChipKind::Tool => {
                    t.todo_in_progress.add_modifier(Modifier::BOLD)
                }
                _ => t.accent.add_modifier(Modifier::BOLD),
            };
        }
    }
    t.item
}

fn render_vertical_divider(frame: &mut Frame, area: Rect) {
    let style = theme::current().panel_border;
    let buf = frame.buffer_mut();
    for y in area.y..area.bottom() {
        if let Some(cell) = buf.cell_mut(Position::new(area.x, y)) {
            cell.set_symbol("│").set_style(style);
        }
    }
}

fn render_results_list(
    frame: &mut Frame,
    area: Rect,
    st: &mut OpenState,
    owner: &ScrollOwner,
) {
    let viewport_h = area.height as usize;
    st.viewport_height = viewport_h;
    st.ensure_visible();

    if st.deep_active {
        render_deep_list(frame, area, st, owner);
    } else {
        render_catalog_list(frame, area, st, owner);
    }
}

fn render_catalog_list(
    frame: &mut Frame,
    area: Rect,
    st: &OpenState,
    owner: &ScrollOwner,
) {
    let t = theme::current();
    let viewport_h = area.height as usize;

    if st.catalog_rows.is_empty() {
        let msg = if st.search.value().trim().is_empty() {
            EMPTY_SESSIONS_HINT
        } else {
            NO_MATCHES_HINT
        };
        frame.render_widget(Paragraph::new(Line::from(Span::styled(msg, t.item_desc))), area);
        return;
    }

    let end = (st.scroll_offset + viewport_h).min(st.catalog_rows.len());
    let mut lines = Vec::with_capacity(end.saturating_sub(st.scroll_offset));
    let show_dir_badge = st.scope != SearchScope::ThisDir;
    let avail = area.width.saturating_sub(1) as usize;

    for idx in st.scroll_offset..end {
        let item = &st.catalog_rows[idx];
        let selected = idx == st.selected;
        let base = if selected { t.item_selected } else { t.item };
        let dim = if selected {
            theme::dim_style(t.item_selected, 0.35)
        } else {
            t.item_desc
        };

        let (icon, icon_style) = session_status_icon(item, selected, &t);
        let right = if item.is_focused() {
            CURRENT_LABEL.to_owned()
        } else {
            format_age(item.updated_at(), st.query_ctx.now_secs)
        };
        let right_style = if selected {
            t.item_selected
        } else if item.is_focused() {
            t.accent
        } else {
            t.tool_dim
        };

        let dir_tag = if show_dir_badge && !item.entry.cwd.is_empty() {
            format!(" [{}]", basename_or_full(&item.entry.cwd))
        } else {
            String::new()
        };
        let confirm = if st.confirm_delete == Some(item.id()) {
            CONFIRM_DELETE_HINT
        } else {
            ""
        };
        let reserved = 2 + icon.width() + dir_tag.width() + confirm.width() + right.width() + 2;
        let title = truncate_cols(item.title(), avail.saturating_sub(reserved));
        let used = 2 + icon.width() + title.width() + dir_tag.width() + confirm.width();
        let pad = avail.saturating_sub(used + right.width()).max(1);

        let mut spans = vec![
            Span::styled("  ", base),
            Span::styled(icon, icon_style),
            Span::styled(title, base),
        ];
        if !dir_tag.is_empty() {
            spans.push(Span::styled(dir_tag, dim));
        }
        if !confirm.is_empty() {
            spans.push(Span::styled(
                confirm,
                if selected {
                    t.item_match_selected
                } else {
                    t.error
                },
            ));
        }
        spans.push(Span::styled(" ".repeat(pad), base));
        spans.push(Span::styled(right, right_style));
        lines.push(Line::from(spans));
    }

    frame.render_widget(Paragraph::new(lines), area);

    if st.catalog_rows.len() > viewport_h {
        render_vertical_scrollbar(
            frame,
            area,
            owner.clone(),
            st.catalog_rows.len() as u32,
            st.scroll_offset as u32,
        );
    }
}

fn session_status_icon(
    item: &CatalogRowItem,
    selected: bool,
    t: &theme::Theme,
) -> (String, Style) {
    let base = if selected { t.item_selected } else { t.accent };
    match item.live.as_ref() {
        Some(live) if live.status == LiveSessionStatus::NeedsInput => (
            "◆ ".to_owned(),
            if selected {
                t.item_selected
            } else {
                t.todo_in_progress
            },
        ),
        Some(live) if live.status == LiveSessionStatus::Working => (
            spinner_str(animation_elapsed_ms()).to_owned(),
            if selected { t.item_selected } else { t.spinner },
        ),
        Some(live) if live.focused => ("● ".to_owned(), base),
        Some(_) => ("○ ".to_owned(), base),
        None => ("  ".to_owned(), if selected { t.item_selected } else { t.tool_dim }),
    }
}

fn render_deep_list(
    frame: &mut Frame,
    area: Rect,
    st: &OpenState,
    owner: &ScrollOwner,
) {
    let t = theme::current();
    let viewport_h = area.height as usize;

    if st.deep_rows.is_empty() {
        let msg = if st.deep_running {
            format!("  {}Scanning transcripts…", spinner_str(animation_elapsed_ms()))
        } else {
            "  No full-text matches".to_owned()
        };
        frame.render_widget(Paragraph::new(Line::from(Span::styled(msg, t.item_desc))), area);
        return;
    }

    let end = (st.scroll_offset + viewport_h).min(st.deep_rows.len());
    let mut lines = Vec::with_capacity(end.saturating_sub(st.scroll_offset));
    let avail = area.width.saturating_sub(1) as usize;

    for idx in st.scroll_offset..end {
        let row = &st.deep_rows[idx];
        let selected = idx == st.selected;
        let base = if selected { t.item_selected } else { t.item };
        let dim = if selected {
            theme::dim_style(t.item_selected, 0.35)
        } else {
            t.item_desc
        };

        let line = match *row {
            DeepDisplayRow::SessionHeader { group_idx } => {
                let g = &st.deep_groups[group_idx];
                let count = format!(" ({} hits)", g.hits.len());
                let dir = format!(" [{}]", basename_or_full(&g.cwd));
                let title = truncate_cols(
                    &g.session_title,
                    avail.saturating_sub(2 + count.width() + dir.width()),
                );
                Line::from(vec![
                    Span::styled("  ", base),
                    Span::styled(
                        title,
                        if selected {
                            t.item_selected
                        } else {
                            t.keybind_section
                        },
                    ),
                    Span::styled(dir, dim),
                    Span::styled(count, dim),
                ])
            }
            DeepDisplayRow::Hit { group_idx, hit_idx } => {
                let hit = &st.deep_groups[group_idx].hits[hit_idx];
                let role_badge = format!("    [{}] ", hit.role);
                let max_snip = avail.saturating_sub(role_badge.width());
                let mut spans = vec![Span::styled(role_badge, dim)];
                spans.extend(highlight_snippet(
                    &hit.snippet,
                    hit.match_byte_range,
                    max_snip,
                    base,
                    if selected {
                        t.item_match_selected
                    } else {
                        t.item_match
                    },
                ));
                Line::from(spans)
            }
            DeepDisplayRow::MoreToggle { hidden_count, .. } => Line::from(Span::styled(
                format!("    +{hidden_count} more (Enter to expand)"),
                if selected { t.item_selected } else { t.accent },
            )),
        };
        lines.push(line);
    }

    frame.render_widget(Paragraph::new(lines), area);

    if st.deep_rows.len() > viewport_h {
        render_vertical_scrollbar(
            frame,
            area,
            owner.clone(),
            st.deep_rows.len() as u32,
            st.scroll_offset as u32,
        );
    }
}

fn highlight_snippet(
    snippet: &str,
    range: (usize, usize),
    max_cols: usize,
    base: Style,
    match_style: Style,
) -> Vec<Span<'static>> {
    let clipped = truncate_cols(snippet, max_cols);
    let len = clipped.len();
    let start = clipped.floor_char_boundary(range.0.min(len));
    let end = clipped.floor_char_boundary(range.1.min(len));
    if start >= end {
        return vec![Span::styled(clipped, base)];
    }
    let mut spans = Vec::with_capacity(3);
    if start > 0 {
        spans.push(Span::styled(clipped[..start].to_owned(), base));
    }
    spans.push(Span::styled(clipped[start..end].to_owned(), match_style));
    if end < len {
        spans.push(Span::styled(clipped[end..].to_owned(), base));
    }
    spans
}

fn render_preview(frame: &mut Frame, area: Rect, st: &OpenState) {
    let t = theme::current();
    let mut lines: Vec<Line<'static>> = Vec::new();

    if st.deep_active {
        match st.deep_rows.get(st.selected) {
            Some(DeepDisplayRow::Hit { group_idx, hit_idx }) => {
                let g = &st.deep_groups[*group_idx];
                let hit = &g.hits[*hit_idx];
                lines.push(Line::from(Span::styled(
                    format!("  {}", g.session_title),
                    t.keybind_section,
                )));
                lines.push(Line::from(Span::styled(
                    format!("  cwd: {}", hit.cwd),
                    t.tool_path,
                )));
                let mut meta = format!(
                    "  #{} · {} · {}",
                    hit.event_id,
                    hit.role,
                    format_age(hit.timestamp_ms, st.query_ctx.now_secs)
                );
                if let Some(branch) = hit.branch_name.as_deref() {
                    meta.push_str(&format!(" · branch: {branch}"));
                }
                if let Some(tool) = hit.tool_name.as_deref() {
                    meta.push_str(&format!(" · tool: {tool}"));
                }
                if let Some(seq) = hit.archive_seq {
                    meta.push_str(&format!(" · archive #{seq}"));
                }
                lines.push(Line::from(Span::styled(meta, t.tool_dim)));
                lines.push(Line::raw(""));
                let mut snip_spans = vec![Span::raw("  ")];
                snip_spans.extend(highlight_snippet(
                    &hit.snippet,
                    hit.match_byte_range,
                    usize::MAX,
                    t.item,
                    t.item_match,
                ));
                lines.push(Line::from(snip_spans));
            }
            Some(
                DeepDisplayRow::SessionHeader { group_idx }
                | DeepDisplayRow::MoreToggle { group_idx, .. },
            ) => {
                let g = &st.deep_groups[*group_idx];
                lines.push(Line::from(Span::styled(
                    format!("  {}", g.session_title),
                    t.keybind_section,
                )));
                lines.push(Line::from(Span::styled(
                    format!("  cwd: {}", g.cwd),
                    t.tool_path,
                )));
                lines.push(Line::from(Span::styled(
                    format!("  {} matching turns", g.hits.len()),
                    t.tool_dim,
                )));
            }
            None => {
                lines.push(Line::from(Span::styled("  No match selected", t.item_desc)));
            }
        }
    } else if let Some(item) = st.catalog_rows.get(st.selected) {
        let e = &item.entry;
        lines.push(Line::from(Span::styled(
            format!("  {}", item.title()),
            t.keybind_section,
        )));
        lines.push(Line::from(Span::styled(
            format!("  cwd: {}", e.cwd),
            t.tool_path,
        )));
        if let Some(repo) = e.repo_root.as_deref() {
            lines.push(Line::from(Span::styled(
                format!("  repo: {repo}"),
                t.tool_dim,
            )));
        }
        lines.push(Line::from(Span::styled(
            format!(
                "  {} turns · {} branches · {}",
                e.turn_count,
                e.branch_count,
                format_age(item.updated_at(), st.query_ctx.now_secs)
            ),
            t.tool_dim,
        )));
        if !e.branch_names.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("  branches: {}", e.branch_names.join(", ")),
                t.accent,
            )));
        }
        if !e.labels.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("  labels: ★ {}", e.labels.join(", ")),
                t.todo_in_progress,
            )));
        }
        if !e.touched_files.is_empty() {
            let preview_files: Vec<&str> =
                e.touched_files.iter().take(4).map(String::as_str).collect();
            lines.push(Line::from(Span::styled(
                format!("  files: {}", preview_files.join(", ")),
                t.tool_path,
            )));
        }
        if !e.first_user_msg.is_empty() {
            lines.push(Line::raw(""));
            lines.push(Line::from(Span::styled(
                format!("  First: {}", e.first_user_msg),
                t.item,
            )));
        }
        if !e.last_user_msg.is_empty() && e.last_user_msg != e.first_user_msg {
            lines.push(Line::from(Span::styled(
                format!("  Last: {}", e.last_user_msg),
                t.item_desc,
            )));
        }
    } else {
        lines.push(Line::from(Span::styled("  No session selected", t.item_desc)));
    }

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), area);
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyModifiers};
    use maki_storage::catalog::CatalogEntry;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use tempfile::tempdir;
    use test_case::test_case;

    use super::*;
    use crate::components::{buffer_text, key};

    const CWD_A: &str = "/work/maki";
    const CWD_B: &str = "/work/other";
    const REPO_A: &str = "/work/maki";
    const REPO_B: &str = "/work/other";
    const NOW_SECS: u64 = 1_770_000_000;

    fn render_screen(modal: &mut SessionSearchModal, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal
            .draw(|frame| {
                modal.view(frame, frame.area());
            })
            .unwrap();
        buffer_text(terminal.backend().buffer())
    }

    fn entry(
        id: MakiId,
        cwd: &str,
        repo: Option<&str>,
        title: &str,
        updated_at: u64,
        labels: &[&str],
        branches: &[&str],
    ) -> CatalogEntry {
        CatalogEntry {
            id,
            cwd: cwd.to_owned(),
            repo_root: repo.map(str::to_owned),
            title: title.to_owned(),
            first_user_msg: format!("First prompt for {title}"),
            last_user_msg: format!("Last prompt for {title}"),
            created_at: updated_at.saturating_sub(120),
            updated_at,
            turn_count: 5,
            branch_count: branches.len().max(1) as u32,
            branch_names: branches.iter().map(|s| (*s).to_owned()).collect(),
            labels: labels.iter().map(|s| (*s).to_owned()).collect(),
            touched_files: vec!["src/lib.rs".to_owned()],
            touched_files_truncated: false,
            format_version: 4,
            file_size: 4096,
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        id_cur: MakiId,
        id_dir_old: MakiId,
        id_repo_sub: MakiId,
        id_other: MakiId,
        modal: SessionSearchModal,
    }

    fn fixture() -> Fixture {
        let dir = tempdir().unwrap();
        let id_cur = MakiId::generate();
        let id_dir_old = MakiId::generate();
        let id_repo_sub = MakiId::generate();
        let id_other = MakiId::generate();

        let entries = [
            entry(
                id_cur,
                CWD_A,
                Some(REPO_A),
                "Current cache fix",
                NOW_SECS - 30,
                &["perf"],
                &["main", "cache-v2"],
            ),
            entry(
                id_dir_old,
                CWD_A,
                Some(REPO_A),
                "Earlier maki work",
                NOW_SECS - 600,
                &["refactor"],
                &["main"],
            ),
            entry(
                id_repo_sub,
                "/work/maki/crates/ui",
                Some(REPO_A),
                "UI modal work",
                NOW_SECS - 300,
                &["ui"],
                &["modal-dev"],
            ),
            entry(
                id_other,
                CWD_B,
                Some(REPO_B),
                "Other project auth",
                NOW_SECS - 10,
                &["auth"],
                &["oauth"],
            ),
        ];
        for e in entries {
            SessionCatalog::upsert(dir.path(), e).unwrap();
        }
        let catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        let live = vec![
            LiveSessionInfo {
                id: id_cur,
                title: "Current cache fix".to_owned(),
                cwd: CWD_A.to_owned(),
                status: LiveSessionStatus::Idle,
                focused: true,
                updated_at: NOW_SECS - 30,
            },
            LiveSessionInfo {
                id: id_dir_old,
                title: "Earlier maki work".to_owned(),
                cwd: CWD_A.to_owned(),
                status: LiveSessionStatus::NeedsInput,
                focused: false,
                updated_at: NOW_SECS - 600,
            },
        ];
        let ctx = QueryContext {
            current_cwd: Some(CWD_A.to_owned()),
            current_repo_root: Some(REPO_A.to_owned()),
            now_secs: NOW_SECS,
        };
        let mut modal = SessionSearchModal::new();
        modal.open(catalog, live, ctx);
        Fixture {
            _dir: dir,
            id_cur,
            id_dir_old,
            id_repo_sub,
            id_other,
            modal,
        }
    }

    fn make_hit(session_id: MakiId, event_id: u64, snippet: &str, archive_seq: Option<u64>) -> SearchHit {
        SearchHit {
            session_id,
            session_title: "Other project auth".to_owned(),
            cwd: CWD_B.to_owned(),
            event_id,
            branch_name: Some("oauth".to_owned()),
            role: "user".to_owned(),
            tool_name: None,
            timestamp_ms: (NOW_SECS - 60) * 1_000,
            snippet: snippet.to_owned(),
            match_byte_range: (0, snippet.len().min(5)),
            score: 100 - event_id as u32,
            archive_seq,
        }
    }

    #[test]
    fn empty_query_lists_current_dir_sessions_current_first_with_live_icons() {
        let mut fx = fixture();
        assert_eq!(fx.modal.scope(), Some(SearchScope::ThisDir));
        // CWD_A matches both CWD_A and its subdir /work/maki/crates/ui, excludes CWD_B.
        let screen = render_screen(&mut fx.modal, 110, 26);
        assert!(screen.contains("Current cache fix"), "{screen}");
        assert!(screen.contains("current"), "{screen}");
        assert!(screen.contains("◆"), "needs_input icon should render: {screen}");
        assert!(!screen.contains("Other project auth"), "{screen}");

        // Enter resumes the focused/selected session.
        let act = fx.modal.handle_key(key(KeyCode::Enter));
        assert_eq!(act, SessionSearchAction::ResumeSession(fx.id_cur));
        assert!(!fx.modal.is_open());
    }

    #[test]
    fn typing_switches_to_all_projects_and_highlights_chips() {
        let mut fx = fixture();
        assert_eq!(fx.modal.scope(), Some(SearchScope::ThisDir));

        for ch in "label:auth".chars() {
            fx.modal.handle_key(key(KeyCode::Char(ch)));
        }
        assert_eq!(fx.modal.scope(), Some(SearchScope::AllProjects));
        assert_eq!(fx.modal.visible_row_count(), 1);
        let screen = render_screen(&mut fx.modal, 110, 26);
        assert!(screen.contains("Other project auth"), "{screen}");
        assert!(screen.contains("label:auth"), "{screen}");

        // Verify CatalogQuery::chips recognized the chip.
        let chips = fx.modal.state.as_ref().unwrap().parsed_query.chips();
        assert_eq!(chips.len(), 1);
        assert_eq!(chips[0].kind, ChipKind::Label);

        // Clearing query returns to ThisDir.
        for _ in 0.."label:auth".len() {
            fx.modal.handle_key(key(KeyCode::Backspace));
        }
        assert_eq!(fx.modal.scope(), Some(SearchScope::ThisDir));
    }

    #[test]
    fn tab_cycles_scope_through_dir_repo_and_all() {
        let mut fx = fixture();
        assert_eq!(fx.modal.scope(), Some(SearchScope::ThisDir));

        fx.modal.handle_key(key(KeyCode::Tab));
        assert_eq!(fx.modal.scope(), Some(SearchScope::ThisRepo));

        fx.modal.handle_key(key(KeyCode::Tab));
        assert_eq!(fx.modal.scope(), Some(SearchScope::AllProjects));
        assert_eq!(fx.modal.visible_row_count(), 4);

        fx.modal.handle_key(key(KeyCode::Tab));
        assert_eq!(fx.modal.scope(), Some(SearchScope::ThisDir));
    }

    #[test]
    fn ctrl_g_deep_search_streaming_batches_stale_gen_expand_and_esc_cancel() {
        let mut fx = fixture();
        for ch in "token".chars() {
            fx.modal.handle_key(key(KeyCode::Char(ch)));
        }
        let start = fx
            .modal
            .handle_key(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL));
        let generation = match start {
            SessionSearchAction::StartDeepSearch {
                generation, scope, ..
            } => {
                assert_eq!(scope, SearchScope::AllProjects);
                generation
            }
            other => panic!("expected StartDeepSearch, got {other:?}"),
        };
        assert!(fx.modal.is_deep_search_active());
        assert_eq!(fx.modal.cadence(), Cadence::SPINNER);

        // Stale generation updates must be rejected.
        assert!(!fx.modal.apply_search_update(
            generation + 99,
            SearchUpdate::Hits(vec![make_hit(fx.id_other, 1, "stale hit", None)])
        ));
        assert_eq!(fx.modal.visible_row_count(), 0);

        // First batch with 3 hits for id_other -> header + 2 hits + "+1 more" = 4 rows.
        assert!(fx.modal.apply_search_update(
            generation,
            SearchUpdate::Hits(vec![
                make_hit(fx.id_other, 10, "token refresh flow", None),
                make_hit(fx.id_other, 11, "token expiry check", Some(2)),
                make_hit(fx.id_other, 12, "token revocation list", None),
            ])
        ));
        assert!(fx.modal.apply_search_update(
            generation,
            SearchUpdate::Progress {
                scanned_sessions: 2,
                total_sessions: 4,
                hits_found: 3,
            }
        ));
        assert_eq!(fx.modal.visible_row_count(), 4);

        // Move selection to hit #11 (index 2).
        fx.modal.handle_key(key(KeyCode::Down)); // hit #10
        fx.modal.handle_key(key(KeyCode::Down)); // hit #11

        // Incoming batch for another session preserves selection on hit #11!
        assert!(fx.modal.apply_search_update(
            generation,
            SearchUpdate::Hits(vec![make_hit(fx.id_cur, 20, "token cache key", None)])
        ));
        assert_eq!(
            fx.modal.state.as_ref().unwrap().selected_deep_key(),
            Some(DeepRowKey::Hit {
                session_id: fx.id_other,
                event_id: 11,
                archive_seq: Some(2),
            })
        );

        let screen = render_screen(&mut fx.modal, 110, 28);
        assert!(screen.contains("Full text · 2/4 sessions"), "{screen}");
        assert!(screen.contains("+1 more"), "{screen}");

        // Move down to "+1 more" and press Enter to expand.
        fx.modal.handle_key(key(KeyCode::Down));
        assert_eq!(
            fx.modal.handle_key(key(KeyCode::Enter)),
            SessionSearchAction::Consumed
        );
        let expanded_screen = render_screen(&mut fx.modal, 110, 28);
        assert!(expanded_screen.contains("token revocation list"), "{expanded_screen}");

        // Done stops spinner cadence.
        assert!(fx.modal.apply_search_update(
            generation,
            SearchUpdate::Done {
                scanned_sessions: 4,
                total_sessions: 4,
                truncated: false,
            }
        ));
        assert_eq!(fx.modal.cadence(), Cadence::IDLE);

        // Esc cancels deep search back to Catalog without closing modal.
        assert_eq!(
            fx.modal.handle_key(key(KeyCode::Esc)),
            SessionSearchAction::CancelDeepSearch(generation)
        );
        assert!(!fx.modal.is_deep_search_active());
        assert!(fx.modal.is_open());

        // Second Esc closes the modal.
        assert_eq!(
            fx.modal.handle_key(key(KeyCode::Esc)),
            SessionSearchAction::Close
        );
        assert!(!fx.modal.is_open());
    }

    #[test]
    fn deep_search_enter_inspects_node_and_f2_opens_tree_at_match() {
        let mut fx = fixture();
        // Typing `text:oauth` automatically triggers Tier 2 deep search.
        let mut last_act = SessionSearchAction::Consumed;
        for ch in "text:oauth".chars() {
            last_act = fx.modal.handle_key(key(KeyCode::Char(ch)));
        }
        let generation = match last_act {
            SessionSearchAction::StartDeepSearch { generation, .. } => generation,
            other => panic!("expected StartDeepSearch from text: chip, got {other:?}"),
        };
        fx.modal.apply_search_update(
            generation,
            SearchUpdate::Hits(vec![make_hit(fx.id_other, 42, "oauth callback handler", Some(3))]),
        );

        // Row 0 is session header, Row 1 is hit #42.
        fx.modal.handle_key(key(KeyCode::Down));

        // F2 emits OpenTreeAt with the exact session_id and event_id.
        let tree_act = fx.modal.handle_key(key(KeyCode::F(2)));
        assert_eq!(
            tree_act,
            SessionSearchAction::OpenTreeAt {
                session_id: fx.id_other,
                event_id: 42,
            }
        );

        // Re-test Enter on hit emits InspectNode with archive_seq.
        let mut fx2 = fixture();
        let gen2 = match fx2
            .modal
            .handle_key(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL))
        {
            SessionSearchAction::StartDeepSearch { generation, .. } => generation,
            other => panic!("expected StartDeepSearch, got {other:?}"),
        };
        fx2.modal.apply_search_update(
            gen2,
            SearchUpdate::Hits(vec![make_hit(fx2.id_other, 42, "oauth callback handler", Some(3))]),
        );
        fx2.modal.handle_key(key(KeyCode::Down));
        let inspect = fx2.modal.handle_key(key(KeyCode::Enter));
        assert_eq!(
            inspect,
            SessionSearchAction::InspectNode {
                session_id: fx2.id_other,
                event_id: 42,
                archive_seq: Some(3),
            }
        );
    }

    #[test]
    fn ctrl_d_double_confirm_delete_and_ctrl_r_rename_and_ctrl_n_new() {
        let mut fx = fixture();
        let initial = fx.modal.visible_row_count();

        // First Ctrl+D arms confirmation without deleting.
        let ctrl_d = KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL);
        assert_eq!(fx.modal.handle_key(ctrl_d), SessionSearchAction::Consumed);
        let screen = render_screen(&mut fx.modal, 110, 24);
        assert!(screen.contains(CONFIRM_DELETE_HINT.trim()), "{screen}");

        // Moving away disarms confirmation.
        fx.modal.handle_key(key(KeyCode::Down));
        assert_eq!(fx.modal.handle_key(ctrl_d), SessionSearchAction::Consumed);
        // Second Ctrl+D on same row deletes it.
        let del = fx.modal.handle_key(ctrl_d);
        assert!(matches!(del, SessionSearchAction::DeleteSession(id) if id == fx.id_repo_sub || id == fx.id_dir_old));
        assert_eq!(fx.modal.visible_row_count(), initial - 1);

        // Ctrl+R renames selected session inline.
        fx.modal
            .handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL));
        fx.modal.handle_key(key(KeyCode::Char('!')));
        let renamed = fx.modal.handle_key(key(KeyCode::Enter));
        assert!(matches!(renamed, SessionSearchAction::RenameSession { .. }));

        // Ctrl+N starts new session.
        let new_act = fx
            .modal
            .handle_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL));
        assert_eq!(new_act, SessionSearchAction::NewSession);
        assert!(!fx.modal.is_open());
    }

    #[test_case(80, 22, false ; "narrow_no_split")]
    #[test_case(110, 26, true ; "wide_split_preview")]
    fn responsive_preview_pane_appears_at_96_cols(width: u16, height: u16, expect_preview: bool) {
        let mut fx = fixture();
        let screen = render_screen(&mut fx.modal, width, height);
        assert!(screen.contains("Current cache fix"), "{screen}");
        assert_eq!(
            screen.contains("branches: main, cache-v2"),
            expect_preview,
            "{screen}"
        );
    }
}
