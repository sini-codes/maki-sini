// Wired into App and EventLoop in Phase 3B.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

use crossterm::event::{KeyCode, KeyEvent};
use maki_storage::history_store::{detect_wakeup_text, format_wakeup_preview};
use maki_storage::journal::{
    BranchId, EventId, LabelTarget, MAIN_BRANCH_ID, NodeFlags, NodeRole, ROOT_EVENT_ID,
};
use maki_storage::tree_index::{
    KIND_BRANCH_SUMMARY, KIND_COMPACTION, KIND_MESSAGE, Labels, NO_ROW, TreeIndex,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Clear, Paragraph, Wrap};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::animation::{animation_elapsed_ms, spinner_str};
use crate::components::keybindings::key;
use crate::components::modal::{BORDER, Modal};
use crate::components::scrollbar::{ScrollOwner, render_vertical_scrollbar};
use crate::components::{ModalScroll, Overlay, hint_footer, is_ctrl, render_field};
use crate::repaint::Cadence;
use crate::text_buffer::TextBuffer;
use crate::theme;

const MODAL_TITLE: &str = " Tree ";
const MODAL_WIDTH_PERCENT: u16 = 90;
const MODAL_MAX_HEIGHT_PERCENT: u16 = 86;
const MODAL_MIN_WIDTH: u16 = 60;
const WIDE_BREAKPOINT: u16 = 100;
const STACKED_BREAKPOINT: u16 = 75;
const MIN_SPLIT_HEIGHT: u16 = 16;
const MIN_STACKED_HEIGHT: u16 = 18;
const TREE_SPLIT_PERCENT: u16 = 46;
const PREVIEW_SPLIT_PERCENT: u16 = 54;
const STACKED_TREE_PERCENT: u16 = 55;
const STACKED_PREVIEW_PERCENT: u16 = 45;

const MAX_BRANCH_INDENT: u8 = 2;
const ACTIVE_NEIGHBORHOOD: usize = 8;
const FOLD_MIN_TURNS: usize = 6;
const ALL_VIEW_FOLD_CHUNK: usize = 64;
const MAX_SEARCH_HITS: usize = 200;
pub const COMPACTION_SUMMARY_QUESTION: &str = "What did we do so far?";
const COMPACTION_CONTINUATION_LABEL: &str = "Continued after compaction";
pub const MAX_TURN_PREVIEW_STEPS: usize = 64;

pub const BOOKMARK_LABEL_KEY: &str = "bookmark";
pub const NODE_LABEL_KEY: &str = "label";
pub const BRANCH_NAME_KEY: &str = "name";
pub const CONVERSATION_ONLY_NOTE: &str = "Conversation only. Files on disk stay unchanged.";

const POPOVER_OPTIONS: &[&str] = &[
    "1  Jump clean",
    "2  Jump + summarize abandoned branch",
    "3  Custom summary…",
    "4  Fork into new tab",
];

const FOOTER_NORMAL: &[(&str, &str)] = &[
    ("Tab", "view"),
    ("←/→", "fold/drill"),
    ("[/]", "branch"),
    ("/", "search"),
    ("l", "label"),
    ("b", "bookmark"),
    ("Space", "preview"),
    ("Enter", "act"),
    ("Esc", "close"),
];
const FOOTER_READ_ONLY: &[(&str, &str)] = &[
    ("Tab", "view"),
    ("←/→", "fold/drill"),
    ("/", "search"),
    ("Space", "preview"),
    ("Esc", "back"),
];
const READ_ONLY_BANNER: &str = "Read-only inspection · Esc to return";

const FOOTER_SEARCH: &[(&str, &str)] = &[
    ("↑/↓", "move"),
    ("Enter", "reveal"),
    ("Esc", "restore"),
];

const FOOTER_LABEL: &[(&str, &str)] = &[("Enter", "save"), ("Esc", "cancel")];

const FOOTER_POPOVER: &[(&str, &str)] = &[
    ("←/→", "before/after"),
    ("↑/↓", "choose"),
    ("1-4/Enter", "confirm"),
    ("Esc", "back"),
];

const FOOTER_SUMMARY_PENDING: &[(&str, &str)] = &[("Esc", "cancel")];

const FOOTER_SUMMARY_REVIEW: &[(&str, &str)] = &[
    ("Enter", "accept"),
    ("e", "edit"),
    ("r", "regenerate"),
    ("Esc", "cancel"),
];

const FOOTER_FULL_PREVIEW: &[(&str, &str)] = &[
    ("↑/↓", "scroll"),
    ("Space/Esc", "back"),
];

const AGE_UNITS: &[(u64, &str)] = &[
    (31_536_000, "y"),
    (2_592_000, "mo"),
    (604_800, "w"),
    (86_400, "d"),
    (3_600, "h"),
    (60, "m"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeViewMode {
    Turns,
    Branches,
    Labels,
    All,
}

impl TreeViewMode {
    pub const ALL: [Self; 4] = [Self::Turns, Self::Branches, Self::Labels, Self::All];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Turns => "Turns",
            Self::Branches => "Branches",
            Self::Labels => "Labels",
            Self::All => "All",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Turns => Self::Branches,
            Self::Branches => Self::Labels,
            Self::Labels => Self::All,
            Self::All => Self::Turns,
        }
    }

    pub const fn prev(self) -> Self {
        match self {
            Self::Turns => Self::All,
            Self::Branches => Self::Turns,
            Self::Labels => Self::Branches,
            Self::All => Self::Labels,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeNodeKind {
    Message { role: NodeRole, flags: NodeFlags },
    Compaction,
    BranchSummary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNode {
    pub row: u32,
    pub event_id: EventId,
    pub parent_row: Option<u32>,
    pub branch_id: BranchId,
    pub kind: TreeNodeKind,
    pub timestamp_ms: u64,
    pub preview: String,
    pub files_touched: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchInfo {
    pub id: BranchId,
    pub fork_point_row: Option<u32>,
    pub head_row: Option<u32>,
    pub name: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PreviewTarget {
    Node(EventId),
    Turn {
        start: EventId,
        tip: EventId,
    },
    Compaction {
        id: EventId,
        summary_id: Option<EventId>,
    },
    Subagent {
        launch_event_id: EventId,
        tool_use_id: String,
        label: String,
    },
    SubagentStep {
        launch_event_id: EventId,
        parent_tool_id: String,
        step_index: usize,
    },
}

impl PreviewTarget {
    pub fn primary_event_id(&self) -> EventId {
        match self {
            Self::Node(id)
            | Self::Turn { start: id, .. }
            | Self::Compaction { id, .. }
            | Self::Subagent {
                launch_event_id: id,
                ..
            }
            | Self::SubagentStep {
                launch_event_id: id,
                ..
            } => *id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentStepItem {
    pub parent_tool_id: String,
    pub step_index: usize,
    pub role_tag: &'static str,
    pub preview: String,
    pub preview_content: PreviewContent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpBoundary {
    Before,
    After,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewContent {
    pub target: PreviewTarget,
    pub event_id: EventId,
    pub header: String,
    pub lines: Vec<String>,
    pub files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchSummaryDraft {
    pub from: EventId,
    pub target: EventId,
    pub branch_id: BranchId,
    pub lca: Option<EventId>,
    pub summary: String,
    pub files: Vec<String>,
    pub model: String,
    pub instructions: Option<String>,
    pub restore_prompt_from: Option<EventId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeNavAction {
    Close,
    Consumed,
    RequestPreview(PreviewTarget),
    JumpClean {
        target: EventId,
        branch_id: BranchId,
        restore_prompt_from: Option<EventId>,
    },
    RequestBranchSummary {
        from: EventId,
        target: EventId,
        lca: Option<EventId>,
        instructions: Option<String>,
        restore_prompt_from: Option<EventId>,
    },
    AcceptBranchSummary(BranchSummaryDraft),
    CancelBranchSummary,
    Fork {
        target: EventId,
        branch_id: BranchId,
        restore_prompt_from: Option<EventId>,
    },
    SetLabel {
        target: LabelTarget,
        key: String,
        value: Option<String>,
    },
    ToggleBookmark {
        target: EventId,
    },
    RequestSubagentSteps {
        launch_event_id: EventId,
        parent_tool_id: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct TreeViewData {
    nodes: Vec<TreeNode>,
    journal_spans: Vec<(u64, u32)>,
    children: Vec<Vec<u32>>,
    depths: Vec<u32>,
    roots: Vec<u32>,
    event_to_row: HashMap<EventId, u32>,
    branches: Vec<BranchInfo>,
    branch_map: HashMap<BranchId, usize>,
    labels: Labels,
    active_cursor: EventId,
    active_branch: BranchId,
    active_path: HashSet<u32>,
    now_secs: u64,
}

impl TreeViewData {
    pub fn from_tree_index(
        index: &TreeIndex,
        active_cursor: EventId,
        active_branch: BranchId,
        now_secs: u64,
    ) -> Self {
        let rows = index.rows();
        let mut nodes = Vec::with_capacity(rows.len());
        let mut journal_spans = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            let row_u32 = idx as u32;
            let parent_row = (row.parent_row != NO_ROW && row.parent_row < row_u32)
                .then_some(row.parent_row);
            let kind = decode_kind_role_flags(row.kind_role_flags);
            nodes.push(TreeNode {
                row: row_u32,
                event_id: row.event_id,
                parent_row,
                branch_id: row.branch_id,
                kind,
                timestamp_ms: row.timestamp_ms,
                preview: index.preview(row_u32).to_owned(),
                files_touched: Vec::new(),
            });
            journal_spans.push((row.journal_offset, row.journal_len));
        }
        let branches = index
            .branches()
            .iter()
            .map(|b| BranchInfo {
                id: b.id,
                fork_point_row: (b.fork_point_row != NO_ROW).then_some(b.fork_point_row),
                head_row: (b.head_row != NO_ROW).then_some(b.head_row),
                name: b.name.clone(),
            })
            .collect();
        let mut view = Self::new(
            nodes,
            branches,
            index.all_labels().clone(),
            active_cursor,
            active_branch,
            now_secs,
        );
        view.journal_spans = journal_spans;
        view
    }

    pub fn new(
        nodes: Vec<TreeNode>,
        branches: Vec<BranchInfo>,
        labels: Labels,
        active_cursor: EventId,
        active_branch: BranchId,
        now_secs: u64,
    ) -> Self {
        let len = nodes.len();
        let mut children = vec![Vec::new(); len];
        let mut roots = Vec::new();
        let mut event_to_row = HashMap::with_capacity(len);

        for (i, node) in nodes.iter().enumerate() {
            let row = i as u32;
            event_to_row.insert(node.event_id, row);
            if let Some(parent) = node.parent_row
                && (parent as usize) < len
                && parent != row
            {
                children[parent as usize].push(row);
            } else {
                roots.push(row);
            }
        }

        // Compute depths iteratively via explicit stack (safe for 50k+ deep chains).
        let mut depths = vec![0u32; len];
        let mut stack: Vec<(u32, u32)> = roots.iter().rev().map(|&r| (r, 0)).collect();
        while let Some((row, d)) = stack.pop() {
            depths[row as usize] = d;
            for &child in children[row as usize].iter().rev() {
                stack.push((child, d.saturating_add(1)));
            }
        }

        let mut branch_map = HashMap::with_capacity(branches.len());
        for (i, b) in branches.iter().enumerate() {
            branch_map.insert(b.id, i);
        }

        let mut active_path = HashSet::new();
        if let Some(mut cur) = event_to_row.get(&active_cursor).copied() {
            while active_path.insert(cur) {
                match nodes[cur as usize].parent_row {
                    Some(p) if (p as usize) < len => cur = p,
                    _ => break,
                }
            }
        }

        Self {
            nodes,
            journal_spans: Vec::new(),
            children,
            depths,
            roots,
            event_to_row,
            branches,
            branch_map,
            labels,
            active_cursor,
            active_branch,
            active_path,
            now_secs,
        }
    }

    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    pub fn row_for_event(&self, event_id: EventId) -> Option<u32> {
        self.event_to_row.get(&event_id).copied()
    }

    pub fn journal_span(&self, event_id: EventId) -> Option<(u64, u32)> {
        let row = *self.event_to_row.get(&event_id)? as usize;
        self.journal_spans
            .get(row)
            .copied()
            .filter(|&(_, len)| len > 0)
    }

    /// Return `(event_id, journal_offset, journal_len)` along the chain `start..=tip`
    /// in chronological order, bounded to `max_steps` (always preserving `start` and `tip`
    /// when truncating intermediate steps).
    pub fn turn_step_spans(
        &self,
        start: EventId,
        tip: EventId,
        max_steps: usize,
    ) -> Vec<(EventId, Option<(u64, u32)>)> {
        let Some(start_row) = self.row_for_event(start) else {
            return Vec::new();
        };
        let Some(tip_row) = self.row_for_event(tip) else {
            return vec![(start, self.journal_span(start))];
        };
        let mut chain = Vec::new();
        let mut cur = Some(tip_row);
        let mut visited = 0usize;
        while let Some(r) = cur {
            if visited > self.nodes.len() {
                break;
            }
            visited += 1;
            chain.push(r);
            if r == start_row {
                break;
            }
            cur = self.nodes[r as usize].parent_row;
        }
        if chain.last() != Some(&start_row) {
            return vec![(start, self.journal_span(start))];
        }
        chain.reverse();
        if max_steps >= 2 && chain.len() > max_steps {
            // Keep start + (max_steps - 1) most recent steps so tool counts & final assistant reply stay intact.
            let mut bounded = Vec::with_capacity(max_steps);
            bounded.push(chain[0]);
            let tail_start = chain.len() - (max_steps - 1);
            bounded.extend_from_slice(&chain[tail_start..]);
            chain = bounded;
        }
        chain
            .into_iter()
            .map(|r| {
                let ev = self.nodes[r as usize].event_id;
                (ev, self.journal_span(ev))
            })
            .collect()
    }

    pub fn parent_event_of(&self, event_id: EventId) -> Option<EventId> {
        let row = self.row_for_event(event_id)?;
        Some(
            self.nodes[row as usize]
                .parent_row
                .map_or(ROOT_EVENT_ID, |p| self.nodes[p as usize].event_id),
        )
    }

    pub fn node_for_event(&self, event_id: EventId) -> Option<&TreeNode> {
        self.row_for_event(event_id)
            .and_then(|r| self.nodes.get(r as usize))
    }

    /// If `compaction_row` is a `Compaction` whose immediate linear descendants are the
    /// synthetic compaction summary question (`User("What did we do so far?")`) followed
    /// by an `Assistant` summary reply, return `(question_row, assistant_row)` when safe to fold.
    fn compaction_summary_pair(&self, compaction_row: u32, current_path_only: bool) -> Option<(u32, u32)> {
        let comp_children: Vec<u32> = self.children.get(compaction_row as usize)?
            .iter()
            .copied()
            .filter(|c| !current_path_only || self.active_path.contains(c))
            .collect();
        if comp_children.len() != 1 || self.is_junction(compaction_row) {
            return None;
        }
        let q_row = comp_children[0];
        let q_node = self.nodes.get(q_row as usize)?;
        if !matches!(
            q_node.kind,
            TreeNodeKind::Message {
                role: NodeRole::User,
                ..
            }
        ) || q_node.preview.trim() != COMPACTION_SUMMARY_QUESTION
            || self.has_non_bookmark_label(q_node.event_id)
            || self.is_bookmarked(q_node.event_id)
            || self.is_junction(q_row)
        {
            return None;
        }
        let q_children: Vec<u32> = self.children.get(q_row as usize)?
            .iter()
            .copied()
            .filter(|c| !current_path_only || self.active_path.contains(c))
            .collect();
        if q_children.len() != 1 {
            return None;
        }
        let a_row = q_children[0];
        let a_node = self.nodes.get(a_row as usize)?;
        if !matches!(
            a_node.kind,
            TreeNodeKind::Message {
                role: NodeRole::Assistant,
                ..
            }
        ) || self.has_non_bookmark_label(a_node.event_id)
            || self.is_bookmarked(a_node.event_id)
            || self.is_junction(a_row)
        {
            return None;
        }
        Some((q_row, a_row))
    }

    fn compaction_summary_event(&self, compaction_row: u32) -> Option<EventId> {
        let comp_children = self.children.get(compaction_row as usize)?;
        if comp_children.len() != 1 {
            return None;
        }
        let q_row = comp_children[0];
        let q_node = self.nodes.get(q_row as usize)?;
        if !matches!(
            q_node.kind,
            TreeNodeKind::Message {
                role: NodeRole::User,
                ..
            }
        ) || q_node.preview.trim() != COMPACTION_SUMMARY_QUESTION
        {
            return None;
        }
        let q_children = self.children.get(q_row as usize)?;
        if q_children.len() != 1 {
            return None;
        }
        let a_node = self.nodes.get(q_children[0] as usize)?;
        matches!(
            a_node.kind,
            TreeNodeKind::Message {
                role: NodeRole::Assistant,
                ..
            }
        )
        .then_some(a_node.event_id)
    }

    pub fn lca(&self, mut a: u32, mut b: u32) -> Option<u32> {
        if (a as usize) >= self.nodes.len() || (b as usize) >= self.nodes.len() {
            return None;
        }
        while self.depths[a as usize] > self.depths[b as usize] {
            a = self.nodes[a as usize].parent_row?;
        }
        while self.depths[b as usize] > self.depths[a as usize] {
            b = self.nodes[b as usize].parent_row?;
        }
        while a != b {
            a = self.nodes[a as usize].parent_row?;
            b = self.nodes[b as usize].parent_row?;
        }
        Some(a)
    }

    pub fn is_junction(&self, row: u32) -> bool {
        self.children
            .get(row as usize)
            .is_some_and(|c| c.len() > 1)
    }

    pub fn is_bookmarked(&self, event_id: EventId) -> bool {
        self.labels
            .get(&(LabelTarget::Node(event_id), BOOKMARK_LABEL_KEY.to_owned()))
            .is_some_and(|v| !v.is_empty())
    }

    pub fn primary_label(&self, event_id: EventId) -> Option<&str> {
        if let Some(v) = self
            .labels
            .get(&(LabelTarget::Node(event_id), NODE_LABEL_KEY.to_owned()))
            && !v.is_empty()
        {
            return Some(v.as_str());
        }
        let target = LabelTarget::Node(event_id);
        self.labels
            .range((target.clone(), String::new())..)
            .take_while(|((t, _), _)| *t == target)
            .find(|((_, k), v)| k != BOOKMARK_LABEL_KEY && !v.is_empty())
            .map(|(_, v)| v.as_str())
    }

    pub fn has_non_bookmark_label(&self, event_id: EventId) -> bool {
        self.primary_label(event_id).is_some()
    }

    pub fn branch_display_name(&self, branch_id: BranchId) -> String {
        if let Some(v) = self
            .labels
            .get(&(LabelTarget::Branch(branch_id), BRANCH_NAME_KEY.to_owned()))
            && !v.trim().is_empty()
        {
            return v.clone();
        }
        if let Some(&idx) = self.branch_map.get(&branch_id)
            && let Some(name) = self.branches[idx].name.as_deref()
            && !name.trim().is_empty()
        {
            return name.to_owned();
        }
        if branch_id == MAIN_BRANCH_ID {
            "main".to_owned()
        } else {
            format!("branch-{branch_id}")
        }
    }

    pub fn apply_label(&mut self, target: LabelTarget, key: String, value: Option<String>) {
        if let LabelTarget::Branch(branch_id) = &target
            && key == BRANCH_NAME_KEY
            && let Some(&idx) = self.branch_map.get(branch_id)
        {
            self.branches[idx].name = value.clone();
        }
        match value {
            Some(v) if !v.trim().is_empty() => {
                self.labels.insert((target, key), v);
            }
            _ => {
                self.labels.remove(&(target, key));
            }
        }
    }

    fn breadcrumb_for_row(&self, row: u32) -> String {
        let mut segments: Vec<String> = Vec::new();
        let mut cur = Some(row);
        let mut last_branch = None;
        let mut hops = 0usize;
        while let Some(r) = cur {
            if hops > self.nodes.len() {
                break;
            }
            hops += 1;
            let node = &self.nodes[r as usize];
            if last_branch != Some(node.branch_id) {
                segments.push(self.branch_display_name(node.branch_id));
                last_branch = Some(node.branch_id);
            }
            if r != row && (self.is_junction(r) || self.has_non_bookmark_label(node.event_id)) {
                let tag = self
                    .primary_label(node.event_id)
                    .map(|l| format!("#{} {l}", node.event_id))
                    .unwrap_or_else(|| format!("#{}", node.event_id));
                segments.push(tag);
            }
            cur = node.parent_row;
        }
        segments.reverse();
        segments.dedup();
        if segments.len() > 4 {
            let tail = segments.split_off(segments.len() - 3);
            segments.truncate(1);
            segments.push("…".to_owned());
            segments.extend(tail);
        }
        segments.join(" / ")
    }
}

fn decode_kind_role_flags(packed: u32) -> TreeNodeKind {
    match (packed & 0xff) as u8 {
        KIND_COMPACTION => TreeNodeKind::Compaction,
        KIND_BRANCH_SUMMARY => TreeNodeKind::BranchSummary,
        KIND_MESSAGE => {
            let role = match ((packed >> 8) & 0xff) as u8 {
                1 => NodeRole::User,
                2 => NodeRole::Assistant,
                3 => NodeRole::System,
                4 => NodeRole::Tool,
                _ => NodeRole::Assistant,
            };
            let flags = NodeFlags(((packed >> 16) & 0xffff) as u16);
            TreeNodeKind::Message { role, flags }
        }
        _ => TreeNodeKind::Message {
            role: NodeRole::Assistant,
            flags: NodeFlags(0),
        },
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FoldKey {
    start_row: u32,
    end_row: u32,
}

#[derive(Debug, Clone)]
struct BreadcrumbSegment {
    row: u32,
    label: String,
}

#[derive(Debug, Clone)]
enum DisplayRowKind {
    Header {
        text: String,
    },
    Turn {
        row: u32,
        tip_row: u32,
        /// Opening prompt event ID used for display/preview/labels.
        display_event_id: EventId,
        /// Completed turn tip event ID used consistently for checkout, fork, and LCA.
        target_event_id: EventId,
        /// For compaction milestones whose synthetic Q/A pair was folded, points to the
        /// assistant summary event ID so preview can O(1)-seek it even on legacy empty-head compactions.
        summary_event_id: Option<EventId>,
        branch_id: BranchId,
        tool_calls: usize,
        subagent_count: usize,
        is_wakeup: bool,
        has_steps: bool,
        is_expanded: bool,
        is_junction: bool,
        is_active: bool,
        is_on_active_path: bool,
        is_bookmarked: bool,
        label: Option<String>,
        preview: String,
        role_tag: &'static str,
    },
    Node {
        row: u32,
        event_id: EventId,
        branch_id: BranchId,
        /// When emitted inline beneath an expanded `Turn` in `Turns` view, records that
        /// parent turn's `(start_event_id, tip_event_id, tip_row, branch_id, is_wakeup)` so
        /// `←` collapses the turn and `Enter` offers explicit parent-turn boundaries.
        parent_turn_start: Option<EventId>,
        parent_turn_tip: Option<(EventId, u32, BranchId, bool)>,
        has_subagent: bool,
        subagent_expanded: bool,
        is_junction: bool,
        is_active: bool,
        is_on_active_path: bool,
        is_bookmarked: bool,
        label: Option<String>,
        preview: String,
        role_tag: &'static str,
    },
    SubagentStep {
        launch_event_id: EventId,
        parent_tool_id: String,
        step_index: usize,
        role_tag: &'static str,
        preview: String,
    },
    FoldRange {
        key: FoldKey,
        start_turn: usize,
        end_turn: usize,
        compactions: usize,
        first_event_id: EventId,
        is_nodes_mode: bool,
    },
    DeepBranch {
        junction_row: u32,
        target_row: u32,
        event_id: EventId,
        branch_id: BranchId,
        branch_name: String,
        descendant_turns: usize,
    },
    BranchTip {
        branch_id: BranchId,
        head_row: u32,
        event_id: EventId,
        name: String,
        turn_count: usize,
        files_count: usize,
        summary_count: usize,
        latest_preview: String,
        latest_ts_ms: u64,
        is_active: bool,
    },
    SearchHit {
        row: u32,
        event_id: EventId,
        branch_id: BranchId,
        breadcrumb: String,
        snippet: String,
    },
}

#[derive(Debug, Clone)]
struct DisplayRow {
    indent: u8,
    kind: DisplayRowKind,
}

#[derive(Debug, Clone, Copy)]
struct PopoverAnchor {
    start_event_id: EventId,
    tip_event_id: EventId,
    tip_row: u32,
    branch_id: BranchId,
    is_user_turn: bool,
    is_parent_turn_step: bool,
    /// When `is_user_turn` is true (and not a background wakeup), pressing `Before` restores this prompt event into the editor.
    prompt_event_id: Option<EventId>,
}

impl DisplayRow {
    fn is_selectable(&self) -> bool {
        !matches!(self.kind, DisplayRowKind::Header { .. })
    }

    fn event_id(&self) -> Option<EventId> {
        match &self.kind {
            DisplayRowKind::Header { .. } | DisplayRowKind::SubagentStep { .. } => None,
            DisplayRowKind::Turn {
                display_event_id, ..
            } => Some(*display_event_id),
            DisplayRowKind::Node { event_id, .. }
            | DisplayRowKind::DeepBranch { event_id, .. }
            | DisplayRowKind::BranchTip { event_id, .. }
            | DisplayRowKind::SearchHit { event_id, .. } => Some(*event_id),
            DisplayRowKind::FoldRange { first_event_id, .. } => Some(*first_event_id),
        }
    }

    fn preview_target(&self, data: &TreeViewData) -> Option<PreviewTarget> {
        match &self.kind {
            DisplayRowKind::Header { .. } => None,
            DisplayRowKind::Turn {
                display_event_id,
                target_event_id,
                summary_event_id,
                role_tag,
                ..
            } => {
                if *role_tag == "compaction" {
                    Some(PreviewTarget::Compaction {
                        id: *display_event_id,
                        summary_id: *summary_event_id,
                    })
                } else if *role_tag == "user" || *display_event_id != *target_event_id {
                    Some(PreviewTarget::Turn {
                        start: *display_event_id,
                        tip: *target_event_id,
                    })
                } else {
                    Some(PreviewTarget::Node(*display_event_id))
                }
            }
            DisplayRowKind::Node { event_id, row, .. }
            | DisplayRowKind::SearchHit { event_id, row, .. } => {
                if data
                    .nodes
                    .get(*row as usize)
                    .is_some_and(|n| matches!(n.kind, TreeNodeKind::Compaction))
                {
                    Some(PreviewTarget::Compaction {
                        id: *event_id,
                        summary_id: data.compaction_summary_event(*row),
                    })
                } else {
                    Some(PreviewTarget::Node(*event_id))
                }
            }
            DisplayRowKind::SubagentStep {
                launch_event_id,
                parent_tool_id,
                step_index,
                ..
            } => Some(PreviewTarget::SubagentStep {
                launch_event_id: *launch_event_id,
                parent_tool_id: parent_tool_id.clone(),
                step_index: *step_index,
            }),
            DisplayRowKind::DeepBranch { event_id, .. }
            | DisplayRowKind::BranchTip { event_id, .. } => Some(PreviewTarget::Node(*event_id)),
            DisplayRowKind::FoldRange { first_event_id, .. } => {
                Some(PreviewTarget::Node(*first_event_id))
            }
        }
    }

    fn matches_event(&self, id: EventId) -> bool {
        match &self.kind {
            DisplayRowKind::Turn {
                display_event_id,
                target_event_id,
                summary_event_id,
                ..
            } => *display_event_id == id || *target_event_id == id || *summary_event_id == Some(id),
            _ => self.event_id() == Some(id),
        }
    }

    fn action_target(&self) -> Option<(EventId, BranchId, u32)> {
        match &self.kind {
            DisplayRowKind::Turn {
                tip_row,
                target_event_id,
                branch_id,
                ..
            } => Some((*target_event_id, *branch_id, *tip_row)),
            DisplayRowKind::Node {
                row,
                event_id,
                branch_id,
                parent_turn_tip,
                ..
            } => {
                if let Some((tip_ev, tip_row, tip_branch, _)) = parent_turn_tip {
                    Some((*tip_ev, *tip_branch, *tip_row))
                } else {
                    Some((*event_id, *branch_id, *row))
                }
            }
            DisplayRowKind::DeepBranch {
                target_row,
                event_id,
                branch_id,
                ..
            } => Some((*event_id, *branch_id, *target_row)),
            DisplayRowKind::BranchTip {
                branch_id,
                head_row,
                event_id,
                ..
            } => Some((*event_id, *branch_id, *head_row)),
            DisplayRowKind::SearchHit {
                row,
                event_id,
                branch_id,
                ..
            } => Some((*event_id, *branch_id, *row)),
            DisplayRowKind::Header { .. }
            | DisplayRowKind::FoldRange { .. }
            | DisplayRowKind::SubagentStep { .. } => None,
        }
    }

    fn popover_anchor(&self, data: &TreeViewData) -> Option<PopoverAnchor> {
        match &self.kind {
            DisplayRowKind::Turn {
                row,
                tip_row,
                display_event_id,
                target_event_id,
                branch_id,
                is_wakeup,
                role_tag,
                ..
            } => {
                let is_user_msg = data.nodes.get(*row as usize).is_some_and(|n| {
                    matches!(
                        n.kind,
                        TreeNodeKind::Message {
                            role: NodeRole::User,
                            ..
                        }
                    )
                });
                let is_user_turn = *role_tag == "user" && is_user_msg && !*is_wakeup;
                Some(PopoverAnchor {
                    start_event_id: *display_event_id,
                    tip_event_id: *target_event_id,
                    tip_row: *tip_row,
                    branch_id: *branch_id,
                    is_user_turn,
                    is_parent_turn_step: false,
                    prompt_event_id: is_user_turn.then_some(*display_event_id),
                })
            }
            DisplayRowKind::Node {
                row,
                event_id,
                branch_id,
                parent_turn_start,
                parent_turn_tip,
                ..
            } => {
                if let (Some(parent_start), Some((tip_ev, tip_row, tip_branch, parent_is_wakeup))) =
                    (parent_turn_start, parent_turn_tip)
                {
                    let parent_is_user = !*parent_is_wakeup
                        && data.row_for_event(*parent_start).is_some_and(|pr| {
                            matches!(
                                data.nodes[pr as usize].kind,
                                TreeNodeKind::Message {
                                    role: NodeRole::User,
                                    ..
                                }
                            )
                        });
                    return Some(PopoverAnchor {
                        start_event_id: *parent_start,
                        tip_event_id: *tip_ev,
                        tip_row: *tip_row,
                        branch_id: *tip_branch,
                        is_user_turn: parent_is_user,
                        is_parent_turn_step: true,
                        prompt_event_id: parent_is_user.then_some(*parent_start),
                    });
                }
                let node_opt = data.nodes.get(*row as usize);
                let is_wakeup = node_opt.is_some_and(node_is_wakeup);
                let is_user_msg = !is_wakeup
                    && node_opt.is_some_and(|n| {
                        matches!(
                            n.kind,
                            TreeNodeKind::Message {
                                role: NodeRole::User,
                                ..
                            }
                        )
                    });
                Some(PopoverAnchor {
                    start_event_id: *event_id,
                    tip_event_id: *event_id,
                    tip_row: *row,
                    branch_id: *branch_id,
                    is_user_turn: false,
                    is_parent_turn_step: false,
                    prompt_event_id: is_user_msg.then_some(*event_id),
                })
            }
            DisplayRowKind::SearchHit {
                row,
                event_id,
                branch_id,
                ..
            } => {
                let node_opt = data.nodes.get(*row as usize);
                let is_wakeup = node_opt.is_some_and(node_is_wakeup);
                let is_user_msg = !is_wakeup
                    && node_opt.is_some_and(|n| {
                        matches!(
                            n.kind,
                            TreeNodeKind::Message {
                                role: NodeRole::User,
                                ..
                            }
                        )
                    });
                Some(PopoverAnchor {
                    start_event_id: *event_id,
                    tip_event_id: *event_id,
                    tip_row: *row,
                    branch_id: *branch_id,
                    is_user_turn: false,
                    is_parent_turn_step: false,
                    prompt_event_id: is_user_msg.then_some(*event_id),
                })
            }
            DisplayRowKind::DeepBranch {
                target_row,
                event_id,
                branch_id,
                ..
            } => Some(PopoverAnchor {
                start_event_id: *event_id,
                tip_event_id: *event_id,
                tip_row: *target_row,
                branch_id: *branch_id,
                is_user_turn: false,
                is_parent_turn_step: false,
                prompt_event_id: None,
            }),
            DisplayRowKind::BranchTip {
                branch_id,
                head_row,
                event_id,
                ..
            } => Some(PopoverAnchor {
                start_event_id: *event_id,
                tip_event_id: *event_id,
                tip_row: *head_row,
                branch_id: *branch_id,
                is_user_turn: false,
                is_parent_turn_step: false,
                prompt_event_id: None,
            }),
            DisplayRowKind::Header { .. }
            | DisplayRowKind::FoldRange { .. }
            | DisplayRowKind::SubagentStep { .. } => None,
        }
    }

    fn is_junction(&self) -> bool {
        match &self.kind {
            DisplayRowKind::Turn { is_junction, .. } | DisplayRowKind::Node { is_junction, .. } => {
                *is_junction
            }
            DisplayRowKind::DeepBranch { .. } => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
struct SavedTreeState {
    view: TreeViewMode,
    local_root: Option<u32>,
    breadcrumbs: Vec<BreadcrumbSegment>,
    expanded_ranges: HashSet<FoldKey>,
    expanded_turns: HashSet<EventId>,
    expanded_subagents: HashSet<EventId>,
    collapsed_nodes: HashSet<u32>,
    selected: usize,
    scroll_offset: usize,
    current_path_only: bool,
}

enum InputMode {
    Normal,
    Search {
        buffer: TextBuffer,
        saved: SavedTreeState,
    },
    LabelEdit {
        target: LabelTarget,
        key: String,
        buffer: TextBuffer,
        prompt: &'static str,
    },
    BranchPopover {
        anchor: PopoverAnchor,
        boundary: JumpBoundary,
        target: EventId,
        branch_id: BranchId,
        from: EventId,
        lca: Option<EventId>,
        restore_prompt_from: Option<EventId>,
        selected_option: usize,
        instructions: Option<TextBuffer>,
    },
    SummaryPending {
        from: EventId,
        target: EventId,
        branch_id: BranchId,
        lca: Option<EventId>,
        instructions: Option<String>,
        restore_prompt_from: Option<EventId>,
    },
    SummaryReview {
        draft: BranchSummaryDraft,
        editor: TextBuffer,
        editing: bool,
        scroll: ModalScroll,
    },
}

struct OpenState {
    data: TreeViewData,
    read_only: bool,
    view: TreeViewMode,
    local_root: Option<u32>,
    breadcrumbs: Vec<BreadcrumbSegment>,
    expanded_ranges: HashSet<FoldKey>,
    expanded_turns: HashSet<EventId>,
    expanded_subagents: HashSet<EventId>,
    subagent_steps: HashMap<EventId, Vec<SubagentStepItem>>,
    requested_subagent_steps: HashSet<EventId>,
    collapsed_nodes: HashSet<u32>,
    current_path_only: bool,
    full_preview: bool,
    rows: Vec<DisplayRow>,
    selected: usize,
    scroll_offset: usize,
    viewport_height: usize,
    preview_scroll: ModalScroll,
    preview_cache: HashMap<PreviewTarget, PreviewContent>,
    requested_previews: HashSet<PreviewTarget>,
    mode: InputMode,
    error_banner: Option<String>,
    popup_area: Rect,
    tab_rects: Vec<(TreeViewMode, Rect)>,
    list_area: Rect,
    preview_area: Rect,
    popover_option_rects: Vec<Rect>,
}

pub struct TreeNavigator {
    owner: ScrollOwner,
    state: Option<OpenState>,
}

impl Default for TreeNavigator {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeNavigator {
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

    fn open_internal(
        &mut self,
        data: TreeViewData,
        read_only: bool,
        target_event: Option<EventId>,
        full_preview: bool,
    ) -> Option<PreviewTarget> {
        let mut st = OpenState {
            data,
            read_only,
            view: TreeViewMode::Turns,
            local_root: None,
            breadcrumbs: Vec::new(),
            expanded_ranges: HashSet::new(),
            expanded_turns: HashSet::new(),
            expanded_subagents: HashSet::new(),
            subagent_steps: HashMap::new(),
            requested_subagent_steps: HashSet::new(),
            collapsed_nodes: HashSet::new(),
            current_path_only: false,
            full_preview,
            rows: Vec::new(),
            selected: 0,
            scroll_offset: 0,
            viewport_height: 20,
            preview_scroll: ModalScroll::new_top(),
            preview_cache: HashMap::new(),
            requested_previews: HashSet::new(),
            mode: InputMode::Normal,
            error_banner: None,
            popup_area: Rect::default(),
            tab_rects: Vec::new(),
            list_area: Rect::default(),
            preview_area: Rect::default(),
            popover_option_rects: Vec::new(),
        };
        st.rebuild_rows();
        if let Some(ev) = target_event
            && let Some(row) = st.data.row_for_event(ev)
        {
            st.reveal_row(row);
        } else {
            st.select_active_cursor();
        }
        st.preview_scroll.reset();
        let preview_req = st.pending_preview_request();
        self.state = Some(st);
        preview_req
    }

    pub fn open(&mut self, data: TreeViewData) -> Option<PreviewTarget> {
        self.open_internal(data, false, None, false)
    }

    pub fn open_at(&mut self, data: TreeViewData, target_event: EventId) -> Option<PreviewTarget> {
        self.open_internal(data, false, Some(target_event), false)
    }

    pub fn open_read_only(
        &mut self,
        data: TreeViewData,
        target_event: Option<EventId>,
        full_preview: bool,
    ) -> Option<PreviewTarget> {
        self.open_internal(data, true, target_event, full_preview)
    }

    pub fn is_read_only(&self) -> bool {
        self.state.as_ref().is_some_and(|st| st.read_only)
    }

    pub fn set_preview(&mut self, preview: PreviewContent) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        let target = preview.target.clone();
        st.preview_cache.insert(target.clone(), preview);
        if st.selected_preview_target() == Some(target) {
            st.preview_scroll.reset();
        }
    }

    pub fn set_subagent_steps(&mut self, launch_event_id: EventId, steps: Vec<SubagentStepItem>) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        for step in &steps {
            let target = PreviewTarget::SubagentStep {
                launch_event_id,
                parent_tool_id: step.parent_tool_id.clone(),
                step_index: step.step_index,
            };
            st.preview_cache.insert(target, step.preview_content.clone());
        }
        st.subagent_steps.insert(launch_event_id, steps);
        st.expanded_subagents.insert(launch_event_id);
        let keep = st.selected_event_id();
        st.rebuild_rows();
        if let Some(ev) = keep {
            st.select_exact_event(ev);
        }
    }

    pub fn set_summary_draft(&mut self, draft: BranchSummaryDraft) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if matches!(st.mode, InputMode::SummaryPending { .. }) {
            let mut editor = TextBuffer::new(draft.summary.clone());
            editor.move_end();
            st.mode = InputMode::SummaryReview {
                draft,
                editor,
                editing: false,
                scroll: ModalScroll::new_top(),
            };
            st.error_banner = None;
        }
    }

    pub fn set_summary_error(&mut self, message: String) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if matches!(st.mode, InputMode::SummaryPending { .. }) {
            st.mode = InputMode::Normal;
            st.error_banner = Some(message);
        }
    }

    pub fn set_error_banner(&mut self, message: Option<String>) {
        if let Some(st) = self.state.as_mut() {
            st.error_banner = message;
        }
    }

    pub fn apply_label(&mut self, target: LabelTarget, key: String, value: Option<String>) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        st.data.apply_label(target, key, value);
        let keep = st.selected_event_id();
        st.rebuild_rows();
        if let Some(ev) = keep {
            st.select_event(ev);
        }
    }

    pub fn is_bookmarked(&self, event_id: EventId) -> bool {
        self.state
            .as_ref()
            .is_some_and(|st| st.data.is_bookmarked(event_id))
    }

    pub fn is_open(&self) -> bool {
        self.state.is_some()
    }

    pub fn close(&mut self) {
        self.state = None;
    }

    pub fn view_mode(&self) -> Option<TreeViewMode> {
        self.state.as_ref().map(|s| s.view)
    }

    pub fn selected_event_id(&self) -> Option<EventId> {
        self.state.as_ref().and_then(OpenState::selected_event_id)
    }

    pub fn selected_preview_target(&self) -> Option<PreviewTarget> {
        self.state
            .as_ref()
            .and_then(OpenState::selected_preview_target)
    }

    pub fn journal_span(&self, event_id: EventId) -> Option<(u64, u32)> {
        self.state.as_ref()?.data.journal_span(event_id)
    }

    pub fn turn_step_spans(
        &self,
        start: EventId,
        tip: EventId,
    ) -> Vec<(EventId, Option<(u64, u32)>)> {
        self.state
            .as_ref()
            .map(|st| st.data.turn_step_spans(start, tip, MAX_TURN_PREVIEW_STEPS))
            .unwrap_or_default()
    }

    pub fn visible_row_count(&self) -> usize {
        self.state.as_ref().map_or(0, |s| s.rows.len())
    }

    pub fn max_visible_indent(&self) -> u8 {
        self.state
            .as_ref()
            .and_then(|s| s.rows.iter().map(|r| r.indent).max())
            .unwrap_or(0)
    }

    pub fn breadcrumb_text(&self) -> String {
        self.state
            .as_ref()
            .map(OpenState::breadcrumb_text)
            .unwrap_or_default()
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
        if st.full_preview {
            st.preview_scroll.scroll(delta);
            return;
        }
        if let InputMode::SummaryReview { scroll, .. } = &mut st.mode {
            scroll.scroll(delta);
            return;
        }
        st.scroll_list(delta);
    }

    pub fn scroll_at(&mut self, pos: Position, delta: i32) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if st.full_preview || st.preview_area.contains(pos) {
            st.preview_scroll.scroll(delta);
        } else {
            st.scroll_list(delta);
        }
    }

    pub fn scroll_to(&mut self, offset: u32) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        if st.full_preview {
            st.preview_scroll.scroll_to(offset as u16);
            return;
        }
        let max_offset = st.rows.len().saturating_sub(st.viewport_height);
        st.scroll_offset = (offset as usize).min(max_offset);
        let bottom = (st.scroll_offset + st.viewport_height.saturating_sub(1))
            .min(st.rows.len().saturating_sub(1));
        st.selected = st.selected.clamp(st.scroll_offset, bottom);
        st.snap_selection_forward();
    }

    pub fn handle_mouse_click(&mut self, pos: Position) -> TreeNavAction {
        let Some(st) = self.state.as_mut() else {
            return TreeNavAction::Close;
        };
        if !st.popup_area.contains(pos) {
            return TreeNavAction::Consumed;
        }
        if let InputMode::BranchPopover {
            selected_option,
            instructions: None,
            ..
        } = &mut st.mode
        {
            for (idx, rect) in st.popover_option_rects.iter().enumerate() {
                if rect.contains(pos) {
                    *selected_option = idx;
                    return self.activate_popover_option();
                }
            }
            return TreeNavAction::Consumed;
        }
        if !matches!(st.mode, InputMode::Normal) {
            return TreeNavAction::Consumed;
        }
        for &(mode, rect) in &st.tab_rects {
            if rect.contains(pos) {
                st.switch_view(mode);
                return st
                    .pending_preview_request()
                    .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
            }
        }
        if st.list_area.contains(pos) && !st.full_preview {
            let rel_y = pos.y.saturating_sub(st.list_area.y) as usize;
            let idx = st.scroll_offset + rel_y;
            if idx < st.rows.len() && st.rows[idx].is_selectable() {
                let already_selected = st.selected == idx;
                st.selected = idx;
                st.preview_scroll.reset();
                if already_selected && matches!(st.rows[idx].kind, DisplayRowKind::FoldRange { .. })
                {
                    st.expand_or_drill();
                }
                return st
                    .pending_preview_request()
                    .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
            }
        }
        TreeNavAction::Consumed
    }

    pub fn handle_paste(&mut self, text: &str) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        match &mut st.mode {
            InputMode::Search { buffer, .. } => {
                buffer.insert_text(text);
                st.rebuild_search_rows();
            }
            InputMode::LabelEdit { buffer, .. } => {
                buffer.insert_text(text);
            }
            InputMode::BranchPopover {
                instructions: Some(buffer),
                ..
            } => {
                buffer.insert_text(text);
            }
            InputMode::SummaryReview {
                editor,
                editing: true,
                ..
            } => {
                editor.insert_text(text);
            }
            _ => {}
        }
    }

    pub fn handle_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        if self.state.is_none() {
            return TreeNavAction::Close;
        }
        if key::QUIT.matches(key_ev) {
            self.state = None;
            return TreeNavAction::Close;
        }

        let is_normal = matches!(self.state.as_ref().unwrap().mode, InputMode::Normal);
        if is_normal {
            return self.handle_normal_key(key_ev);
        }

        let mode_tag = match &self.state.as_ref().unwrap().mode {
            InputMode::Normal => unreachable!(),
            InputMode::Search { .. } => 1,
            InputMode::LabelEdit { .. } => 2,
            InputMode::BranchPopover { .. } => 3,
            InputMode::SummaryPending { .. } => 4,
            InputMode::SummaryReview { .. } => 5,
        };
        match mode_tag {
            1 => self.handle_search_key(key_ev),
            2 => self.handle_label_key(key_ev),
            3 => self.handle_popover_key(key_ev),
            4 => self.handle_summary_pending_key(key_ev),
            5 => self.handle_summary_review_key(key_ev),
            _ => TreeNavAction::Consumed,
        }
    }

    fn handle_normal_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        let st = self.state.as_mut().unwrap();
        st.error_banner = None;

        if st.full_preview {
            match key_ev.code {
                KeyCode::Esc | KeyCode::Char(' ') => {
                    st.full_preview = false;
                }
                KeyCode::Up | KeyCode::Char('k') => st.preview_scroll.scroll(1),
                KeyCode::Down | KeyCode::Char('j') => st.preview_scroll.scroll(-1),
                KeyCode::Home => st.preview_scroll.scroll_to(0),
                KeyCode::End => st.preview_scroll.scroll(-10_000),
                _ => {
                    st.preview_scroll.handle_key(key_ev);
                }
            }
            return TreeNavAction::Consumed;
        }

        if key::FORK.matches(key_ev) {
            if st.read_only {
                st.error_banner = Some(READ_ONLY_BANNER.to_owned());
                return TreeNavAction::Consumed;
            }
            if let Some((target, branch_id, _)) =
                st.rows.get(st.selected).and_then(DisplayRow::action_target)
            {
                self.state = None;
                return TreeNavAction::Fork {
                    target,
                    branch_id,
                    restore_prompt_from: None,
                };
            }
            return TreeNavAction::Consumed;
        }
        if key::SCROLL_HALF_UP.matches(key_ev) {
            st.move_page(-(st.half_page() as isize));
            return st
                .pending_preview_request()
                .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
        }
        if key::SCROLL_HALF_DOWN.matches(key_ev) {
            st.move_page(st.half_page() as isize);
            return st
                .pending_preview_request()
                .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
        }
        if is_ctrl(&key_ev) {
            return TreeNavAction::Consumed;
        }

        match key_ev.code {
            KeyCode::Esc => {
                self.state = None;
                return TreeNavAction::Close;
            }
            KeyCode::Up | KeyCode::Char('k') => st.move_selection(-1),
            KeyCode::Down | KeyCode::Char('j') => st.move_selection(1),
            KeyCode::PageUp => st.move_page(-(st.viewport_height.max(1) as isize)),
            KeyCode::PageDown => st.move_page(st.viewport_height.max(1) as isize),
            KeyCode::Home => st.select_first(),
            KeyCode::End => st.select_last(),
            KeyCode::Tab => st.switch_view(st.view.next()),
            KeyCode::BackTab => st.switch_view(st.view.prev()),
            KeyCode::Right => {
                if let Some(action) = st.expand_or_drill() {
                    return action;
                }
            }
            KeyCode::Left => st.collapse_or_climb(),
            KeyCode::Char('[') => st.jump_junction(false),
            KeyCode::Char(']') => st.jump_junction(true),
            KeyCode::Char('c') => {
                st.current_path_only = !st.current_path_only;
                let keep = st.selected_event_id();
                st.rebuild_rows();
                if let Some(ev) = keep {
                    st.select_event(ev);
                }
            }
            KeyCode::Char(' ') => {
                st.full_preview = true;
                st.preview_scroll.reset();
                return TreeNavAction::Consumed;
            }
            KeyCode::Char('/') => {
                let saved = st.snapshot_state();
                st.mode = InputMode::Search {
                    buffer: TextBuffer::new(String::new()),
                    saved,
                };
                st.rebuild_search_rows();
                return TreeNavAction::Consumed;
            }
            KeyCode::Char('l') => {
                if st.read_only {
                    st.error_banner = Some(READ_ONLY_BANNER.to_owned());
                    return TreeNavAction::Consumed;
                }
                st.open_label_editor();
                return TreeNavAction::Consumed;
            }
            KeyCode::Char('b') => {
                if st.read_only {
                    st.error_banner = Some(READ_ONLY_BANNER.to_owned());
                    return TreeNavAction::Consumed;
                }
                if let Some(ev) = st.selected_event_id() {
                    let next = if st.data.is_bookmarked(ev) {
                        None
                    } else {
                        Some("1".to_owned())
                    };
                    st.data.apply_label(
                        LabelTarget::Node(ev),
                        BOOKMARK_LABEL_KEY.to_owned(),
                        next,
                    );
                    st.rebuild_rows();
                    st.select_event(ev);
                    return TreeNavAction::ToggleBookmark { target: ev };
                }
                return TreeNavAction::Consumed;
            }
            KeyCode::Enter => {
                if let Some(row) = st.rows.get(st.selected) {
                    if matches!(row.kind, DisplayRowKind::FoldRange { .. }) {
                        if let Some(action) = st.expand_or_drill() {
                            return action;
                        }
                    } else if matches!(row.kind, DisplayRowKind::SubagentStep { .. })
                        || st.read_only
                    {
                        st.full_preview = true;
                        st.preview_scroll.reset();
                        return TreeNavAction::Consumed;
                    } else if let Some(anchor) = row.popover_anchor(&st.data) {
                        let from = st.data.active_cursor;
                        let boundary = JumpBoundary::After;
                        let (target, branch_id, lca, restore_prompt_from) =
                            resolve_popover_boundary(&st.data, anchor, boundary, from);
                        st.mode = InputMode::BranchPopover {
                            anchor,
                            boundary,
                            target,
                            branch_id,
                            from,
                            lca,
                            restore_prompt_from,
                            selected_option: 0,
                            instructions: None,
                        };
                        return TreeNavAction::Consumed;
                    }
                }
            }
            _ => return TreeNavAction::Consumed,
        }

        st.pending_preview_request()
            .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview)
    }

    fn handle_search_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        let st = self.state.as_mut().unwrap();
        if key::DELETE_WORD.matches(key_ev) {
            if let InputMode::Search { buffer, .. } = &mut st.mode {
                buffer.remove_word_before_cursor();
            }
            st.rebuild_search_rows();
            return TreeNavAction::Consumed;
        }
        match key_ev.code {
            KeyCode::Esc => {
                let prev = std::mem::replace(&mut st.mode, InputMode::Normal);
                if let InputMode::Search { saved, .. } = prev {
                    st.restore_state(saved);
                }
                return st
                    .pending_preview_request()
                    .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
            }
            KeyCode::Up => {
                st.move_selection(-1);
                return st
                    .pending_preview_request()
                    .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
            }
            KeyCode::Down => {
                st.move_selection(1);
                return st
                    .pending_preview_request()
                    .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
            }
            KeyCode::Enter => {
                let chosen = st.rows.get(st.selected).and_then(|r| match r.kind {
                    DisplayRowKind::SearchHit { row, .. } => Some(row),
                    _ => None,
                });
                let prev = std::mem::replace(&mut st.mode, InputMode::Normal);
                if let InputMode::Search { saved, .. } = prev {
                    st.restore_state(saved);
                }
                if let Some(target_row) = chosen {
                    st.reveal_row(target_row);
                }
                return st
                    .pending_preview_request()
                    .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview);
            }
            _ => {
                if let InputMode::Search { buffer, .. } = &mut st.mode {
                    buffer.handle_key(key_ev);
                }
                st.rebuild_search_rows();
            }
        }
        st.pending_preview_request()
            .map_or(TreeNavAction::Consumed, TreeNavAction::RequestPreview)
    }

    fn handle_label_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        let st = self.state.as_mut().unwrap();
        if key::DELETE_WORD.matches(key_ev) {
            if let InputMode::LabelEdit { buffer, .. } = &mut st.mode {
                buffer.remove_word_before_cursor();
            }
            return TreeNavAction::Consumed;
        }
        match key_ev.code {
            KeyCode::Esc => {
                st.mode = InputMode::Normal;
                TreeNavAction::Consumed
            }
            KeyCode::Enter => {
                let prev = std::mem::replace(&mut st.mode, InputMode::Normal);
                let InputMode::LabelEdit {
                    target,
                    key,
                    buffer,
                    ..
                } = prev
                else {
                    return TreeNavAction::Consumed;
                };
                let trimmed = buffer.value().trim().to_owned();
                let value = (!trimmed.is_empty()).then_some(trimmed);
                st.data.apply_label(target.clone(), key.clone(), value.clone());
                let keep = st.selected_event_id();
                st.rebuild_rows();
                if let Some(ev) = keep {
                    st.select_event(ev);
                }
                TreeNavAction::SetLabel { target, key, value }
            }
            _ => {
                if let InputMode::LabelEdit { buffer, .. } = &mut st.mode {
                    buffer.handle_key(key_ev);
                }
                TreeNavAction::Consumed
            }
        }
    }

    fn handle_popover_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        let has_instructions = matches!(
            &self.state.as_ref().unwrap().mode,
            InputMode::BranchPopover {
                instructions: Some(_),
                ..
            }
        );

        if has_instructions {
            let st = self.state.as_mut().unwrap();
            if key::DELETE_WORD.matches(key_ev) {
                if let InputMode::BranchPopover {
                    instructions: Some(buf),
                    ..
                } = &mut st.mode
                {
                    buf.remove_word_before_cursor();
                }
                return TreeNavAction::Consumed;
            }
            match key_ev.code {
                KeyCode::Esc => {
                    if let InputMode::BranchPopover { instructions, .. } = &mut st.mode {
                        *instructions = None;
                    }
                    return TreeNavAction::Consumed;
                }
                KeyCode::Enter => {
                    let prev = std::mem::replace(&mut st.mode, InputMode::Normal);
                    let InputMode::BranchPopover {
                        target,
                        branch_id,
                        from,
                        lca,
                        restore_prompt_from,
                        instructions: Some(buf),
                        ..
                    } = prev
                    else {
                        return TreeNavAction::Consumed;
                    };
                    let text = buf.value().trim().to_owned();
                    let instr = (!text.is_empty()).then_some(text);
                    st.mode = InputMode::SummaryPending {
                        from,
                        target,
                        branch_id,
                        lca,
                        instructions: instr.clone(),
                        restore_prompt_from,
                    };
                    return TreeNavAction::RequestBranchSummary {
                        from,
                        target,
                        lca,
                        instructions: instr,
                        restore_prompt_from,
                    };
                }
                _ => {
                    if let InputMode::BranchPopover {
                        instructions: Some(buf),
                        ..
                    } = &mut st.mode
                    {
                        buf.handle_key(key_ev);
                    }
                    return TreeNavAction::Consumed;
                }
            }
        }

        let st = self.state.as_mut().unwrap();
        match key_ev.code {
            KeyCode::Esc => {
                st.mode = InputMode::Normal;
                TreeNavAction::Consumed
            }
            KeyCode::Left | KeyCode::Char('h') | KeyCode::Right | KeyCode::Char('l') => {
                if let InputMode::BranchPopover {
                    anchor,
                    boundary,
                    target,
                    branch_id,
                    from,
                    lca,
                    restore_prompt_from,
                    ..
                } = &mut st.mode
                {
                    let next = match *boundary {
                        JumpBoundary::Before => JumpBoundary::After,
                        JumpBoundary::After => JumpBoundary::Before,
                    };
                    *boundary = next;
                    let (t, b, l, rp) =
                        resolve_popover_boundary(&st.data, *anchor, next, *from);
                    *target = t;
                    *branch_id = b;
                    *lca = l;
                    *restore_prompt_from = rp;
                }
                TreeNavAction::Consumed
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if let InputMode::BranchPopover {
                    selected_option, ..
                } = &mut st.mode
                {
                    *selected_option = if *selected_option == 0 {
                        POPOVER_OPTIONS.len() - 1
                    } else {
                        *selected_option - 1
                    };
                }
                TreeNavAction::Consumed
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if let InputMode::BranchPopover {
                    selected_option, ..
                } = &mut st.mode
                {
                    *selected_option = (*selected_option + 1) % POPOVER_OPTIONS.len();
                }
                TreeNavAction::Consumed
            }
            KeyCode::Char(c @ '1'..='4') => {
                if let InputMode::BranchPopover {
                    selected_option, ..
                } = &mut st.mode
                {
                    *selected_option = (c as usize) - ('1' as usize);
                }
                self.activate_popover_option()
            }
            KeyCode::Enter => self.activate_popover_option(),
            _ => TreeNavAction::Consumed,
        }
    }

    fn activate_popover_option(&mut self) -> TreeNavAction {
        let st = self.state.as_mut().unwrap();
        let opt = match &st.mode {
            InputMode::BranchPopover {
                selected_option, ..
            } => *selected_option,
            _ => return TreeNavAction::Consumed,
        };
        if opt == 2 {
            if let InputMode::BranchPopover { instructions, .. } = &mut st.mode {
                *instructions = Some(TextBuffer::new(String::new()));
            }
            return TreeNavAction::Consumed;
        }
        let prev = std::mem::replace(&mut st.mode, InputMode::Normal);
        let InputMode::BranchPopover {
            target,
            branch_id,
            from,
            lca,
            restore_prompt_from,
            ..
        } = prev
        else {
            return TreeNavAction::Consumed;
        };
        match opt {
            0 => {
                self.state = None;
                TreeNavAction::JumpClean {
                    target,
                    branch_id,
                    restore_prompt_from,
                }
            }
            1 => {
                st.mode = InputMode::SummaryPending {
                    from,
                    target,
                    branch_id,
                    lca,
                    instructions: None,
                    restore_prompt_from,
                };
                TreeNavAction::RequestBranchSummary {
                    from,
                    target,
                    lca,
                    instructions: None,
                    restore_prompt_from,
                }
            }
            3 => {
                self.state = None;
                TreeNavAction::Fork {
                    target,
                    branch_id,
                    restore_prompt_from,
                }
            }
            _ => TreeNavAction::Consumed,
        }
    }

    fn handle_summary_pending_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        let st = self.state.as_mut().unwrap();
        if key_ev.code == KeyCode::Esc {
            st.mode = InputMode::Normal;
            return TreeNavAction::CancelBranchSummary;
        }
        TreeNavAction::Consumed
    }

    fn handle_summary_review_key(&mut self, key_ev: KeyEvent) -> TreeNavAction {
        let st = self.state.as_mut().unwrap();
        let editing = matches!(
            st.mode,
            InputMode::SummaryReview { editing: true, .. }
        );
        if editing {
            if key::DELETE_WORD.matches(key_ev) {
                if let InputMode::SummaryReview { editor, .. } = &mut st.mode {
                    editor.remove_word_before_cursor();
                }
                return TreeNavAction::Consumed;
            }
            match key_ev.code {
                KeyCode::Esc => {
                    if let InputMode::SummaryReview { editing, .. } = &mut st.mode {
                        *editing = false;
                    }
                    return TreeNavAction::Consumed;
                }
                KeyCode::Enter => {
                    if let InputMode::SummaryReview {
                        draft,
                        editor,
                        editing,
                        ..
                    } = &mut st.mode
                    {
                        draft.summary = editor.value().to_owned();
                        *editing = false;
                    }
                    return TreeNavAction::Consumed;
                }
                _ => {
                    if let InputMode::SummaryReview { editor, .. } = &mut st.mode {
                        editor.handle_key(key_ev);
                    }
                    return TreeNavAction::Consumed;
                }
            }
        }

        match key_ev.code {
            KeyCode::Esc => {
                st.mode = InputMode::Normal;
                TreeNavAction::CancelBranchSummary
            }
            KeyCode::Char('e') => {
                if let InputMode::SummaryReview { editing, .. } = &mut st.mode {
                    *editing = true;
                }
                TreeNavAction::Consumed
            }
            KeyCode::Char('r') => {
                let prev = std::mem::replace(&mut st.mode, InputMode::Normal);
                let InputMode::SummaryReview { draft, .. } = prev else {
                    return TreeNavAction::Consumed;
                };
                st.mode = InputMode::SummaryPending {
                    from: draft.from,
                    target: draft.target,
                    branch_id: draft.branch_id,
                    lca: draft.lca,
                    instructions: draft.instructions.clone(),
                    restore_prompt_from: draft.restore_prompt_from,
                };
                TreeNavAction::RequestBranchSummary {
                    from: draft.from,
                    target: draft.target,
                    lca: draft.lca,
                    instructions: draft.instructions,
                    restore_prompt_from: draft.restore_prompt_from,
                }
            }
            KeyCode::Enter => {
                let InputMode::SummaryReview {
                    ref mut draft,
                    ref editor,
                    ..
                } = st.mode
                else {
                    return TreeNavAction::Consumed;
                };
                draft.summary = editor.value().to_owned();
                st.error_banner = None;
                TreeNavAction::AcceptBranchSummary(draft.clone())
            }
            _ => {
                if let InputMode::SummaryReview { scroll, .. } = &mut st.mode {
                    scroll.handle_key(key_ev);
                }
                TreeNavAction::Consumed
            }
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        let Some(st) = self.state.as_mut() else {
            return (Rect::default(), None);
        };
        let footer_hints = match &st.mode {
            InputMode::Normal if st.full_preview => FOOTER_FULL_PREVIEW,
            InputMode::Normal if st.read_only => FOOTER_READ_ONLY,
            InputMode::Normal => FOOTER_NORMAL,
            InputMode::Search { .. } => FOOTER_SEARCH,
            InputMode::LabelEdit { .. } => FOOTER_LABEL,
            InputMode::BranchPopover { .. } => FOOTER_POPOVER,
            InputMode::SummaryPending { .. } => FOOTER_SUMMARY_PENDING,
            InputMode::SummaryReview { .. } => FOOTER_SUMMARY_REVIEW,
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
            Some(hint_footer(footer_hints)),
        );
        st.popup_area = popup;
        st.tab_rects.clear();
        st.popover_option_rects.clear();
        st.list_area = Rect::default();
        st.preview_area = Rect::default();

        if inner.width == 0 || inner.height == 0 {
            return (popup, None);
        }

        let has_banner = st.error_banner.is_some();
        let has_input = matches!(
            st.mode,
            InputMode::Search { .. } | InputMode::LabelEdit { .. }
        );
        let mut constraints = vec![Constraint::Length(1), Constraint::Length(1)];
        if has_banner {
            constraints.push(Constraint::Length(1));
        }
        constraints.push(Constraint::Min(1));
        if has_input {
            constraints.push(Constraint::Length(1));
        }
        let regions = Layout::vertical(constraints).split(inner);
        let mut idx = 0;
        let tabs_area = regions[idx];
        idx += 1;
        let crumb_area = regions[idx];
        idx += 1;
        if let Some(err) = st.error_banner.as_deref() {
            let line = Line::from(Span::styled(format!("  {err}"), theme::current().error));
            frame.render_widget(Paragraph::new(line), regions[idx]);
            idx += 1;
        }
        let body_area = regions[idx];
        idx += 1;
        let input_area = has_input.then(|| regions[idx]);

        render_tabs(frame, tabs_area, st);
        render_breadcrumb(frame, crumb_area, st);

        let mut caret = None;
        match &st.mode {
            InputMode::SummaryPending { .. } => {
                render_summary_pending(frame, body_area);
            }
            InputMode::SummaryReview { .. } => {
                caret = render_summary_review(frame, body_area, &mut st.mode);
            }
            _ => {
                render_body(frame, body_area, area, st, &self.owner);
                if let Some(inp) = input_area {
                    caret = render_inline_input(frame, inp, &st.mode);
                }
                if matches!(st.mode, InputMode::BranchPopover { .. }) {
                    caret = render_branch_popover(frame, inner, st);
                }
            }
        }

        (popup, caret)
    }
}

impl Overlay for TreeNavigator {
    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn close(&mut self) {
        self.close();
    }

    fn is_prompting(&self) -> bool {
        self.state.as_ref().is_some_and(|s| {
            matches!(
                s.mode,
                InputMode::BranchPopover { .. }
                    | InputMode::SummaryPending { .. }
                    | InputMode::SummaryReview { .. }
            )
        })
    }

    fn cadence(&self) -> Cadence {
        Cadence::when(
            self.state
                .as_ref()
                .is_some_and(|s| matches!(s.mode, InputMode::SummaryPending { .. })),
            Cadence::SPINNER,
        )
    }
}

impl OpenState {
    fn half_page(&self) -> usize {
        (self.viewport_height / 2).max(1)
    }

    fn selected_event_id(&self) -> Option<EventId> {
        self.rows.get(self.selected).and_then(DisplayRow::event_id)
    }

    fn selected_preview_target(&self) -> Option<PreviewTarget> {
        self.rows
            .get(self.selected)
            .and_then(|r| r.preview_target(&self.data))
    }

    fn pending_preview_request(&mut self) -> Option<PreviewTarget> {
        let target = self.selected_preview_target()?;
        if self.preview_cache.contains_key(&target)
            || !self.requested_previews.insert(target.clone())
        {
            return None;
        }
        Some(target)
    }

    fn breadcrumb_text(&self) -> String {
        let root_name = self.data.branch_display_name(self.data.active_branch);
        if self.breadcrumbs.is_empty() {
            return root_name;
        }
        let mut parts = Vec::with_capacity(self.breadcrumbs.len() + 1);
        parts.push(root_name);
        for seg in &self.breadcrumbs {
            parts.push(seg.label.clone());
        }
        parts.join(" / ")
    }

    fn snapshot_state(&self) -> SavedTreeState {
        SavedTreeState {
            view: self.view,
            local_root: self.local_root,
            breadcrumbs: self.breadcrumbs.clone(),
            expanded_ranges: self.expanded_ranges.clone(),
            expanded_turns: self.expanded_turns.clone(),
            expanded_subagents: self.expanded_subagents.clone(),
            collapsed_nodes: self.collapsed_nodes.clone(),
            selected: self.selected,
            scroll_offset: self.scroll_offset,
            current_path_only: self.current_path_only,
        }
    }

    fn restore_state(&mut self, saved: SavedTreeState) {
        self.view = saved.view;
        self.local_root = saved.local_root;
        self.breadcrumbs = saved.breadcrumbs;
        self.expanded_ranges = saved.expanded_ranges;
        self.expanded_turns = saved.expanded_turns;
        self.expanded_subagents = saved.expanded_subagents;
        self.collapsed_nodes = saved.collapsed_nodes;
        self.current_path_only = saved.current_path_only;
        self.rebuild_rows();
        self.selected = saved.selected.min(self.rows.len().saturating_sub(1));
        self.scroll_offset = saved.scroll_offset.min(self.selected);
        self.snap_selection_forward();
        self.ensure_visible();
    }

    fn switch_view(&mut self, next: TreeViewMode) {
        if self.view == next {
            return;
        }
        let keep = self.selected_event_id();
        self.view = next;
        self.rebuild_rows();
        if !keep.is_some_and(|ev| self.select_event(ev)) {
            self.select_first();
        }
        self.preview_scroll.reset();
    }

    fn open_label_editor(&mut self) {
        let Some(row) = self.rows.get(self.selected) else {
            return;
        };
        match &row.kind {
            DisplayRowKind::BranchTip { branch_id, .. }
            | DisplayRowKind::DeepBranch { branch_id, .. } => {
                let current = self.data.branch_display_name(*branch_id);
                let mut buffer = TextBuffer::new(current);
                buffer.move_end();
                self.mode = InputMode::LabelEdit {
                    target: LabelTarget::Branch(*branch_id),
                    key: BRANCH_NAME_KEY.to_owned(),
                    buffer,
                    prompt: "Branch name: ",
                };
            }
            _ => {
                if let Some(ev) = row.event_id() {
                    let current = self.data.primary_label(ev).unwrap_or("").to_owned();
                    let mut buffer = TextBuffer::new(current);
                    buffer.move_end();
                    self.mode = InputMode::LabelEdit {
                        target: LabelTarget::Node(ev),
                        key: NODE_LABEL_KEY.to_owned(),
                        buffer,
                        prompt: "Label: ",
                    };
                }
            }
        }
    }

    fn select_active_cursor(&mut self) {
        if !self.select_event(self.data.active_cursor) {
            self.select_last();
        }
    }

    fn select_event(&mut self, target: EventId) -> bool {
        if let Some(pos) = self
            .rows
            .iter()
            .position(|r| r.is_selectable() && r.matches_event(target))
        {
            self.selected = pos;
            self.ensure_visible();
            return true;
        }
        false
    }

    fn select_exact_event(&mut self, target: EventId) -> bool {
        if let Some(pos) = self
            .rows
            .iter()
            .position(|r| r.is_selectable() && r.event_id() == Some(target))
        {
            self.selected = pos;
            self.ensure_visible();
            return true;
        }
        false
    }

    fn select_first(&mut self) {
        if let Some(pos) = self.rows.iter().position(DisplayRow::is_selectable) {
            self.selected = pos;
            self.ensure_visible();
            self.preview_scroll.reset();
        }
    }

    fn select_last(&mut self) {
        if let Some(pos) = self.rows.iter().rposition(DisplayRow::is_selectable) {
            self.selected = pos;
            self.ensure_visible();
            self.preview_scroll.reset();
        }
    }

    fn snap_selection_forward(&mut self) {
        if self.rows.is_empty() {
            self.selected = 0;
            return;
        }
        if self.selected < self.rows.len() && self.rows[self.selected].is_selectable() {
            return;
        }
        if let Some(pos) = self.rows[self.selected..]
            .iter()
            .position(DisplayRow::is_selectable)
        {
            self.selected += pos;
        } else if let Some(pos) = self.rows[..self.selected]
            .iter()
            .rposition(DisplayRow::is_selectable)
        {
            self.selected = pos;
        }
    }

    fn move_selection(&mut self, delta: isize) {
        let len = self.rows.len();
        if len == 0 {
            return;
        }
        let mut idx = self.selected;
        for _ in 0..len {
            idx = if delta > 0 {
                (idx + 1) % len
            } else if idx == 0 {
                len - 1
            } else {
                idx - 1
            };
            if self.rows[idx].is_selectable() {
                self.selected = idx;
                self.ensure_visible();
                self.preview_scroll.reset();
                return;
            }
        }
    }

    fn move_page(&mut self, delta: isize) {
        let len = self.rows.len();
        if len == 0 {
            return;
        }
        let target = if delta < 0 {
            self.selected.saturating_sub(delta.unsigned_abs())
        } else {
            (self.selected + delta as usize).min(len - 1)
        };
        self.selected = target;
        if !self.rows[self.selected].is_selectable() {
            if delta >= 0 {
                self.snap_selection_forward();
            } else if let Some(pos) = self.rows[..self.selected]
                .iter()
                .rposition(DisplayRow::is_selectable)
            {
                self.selected = pos;
            } else {
                self.snap_selection_forward();
            }
        }
        self.ensure_visible();
        self.preview_scroll.reset();
    }

    fn scroll_list(&mut self, delta: i32) {
        let max_offset = self.rows.len().saturating_sub(self.viewport_height);
        if delta > 0 {
            self.scroll_offset = self.scroll_offset.saturating_sub(delta as usize);
        } else {
            self.scroll_offset =
                (self.scroll_offset + delta.unsigned_abs() as usize).min(max_offset);
        }
    }

    fn ensure_visible(&mut self) {
        if self.viewport_height == 0 || self.rows.is_empty() {
            return;
        }
        if self.selected < self.scroll_offset {
            self.scroll_offset = self.selected;
        } else if self.selected >= self.scroll_offset + self.viewport_height {
            self.scroll_offset = self.selected + 1 - self.viewport_height;
        }
        let max_offset = self.rows.len().saturating_sub(self.viewport_height);
        self.scroll_offset = self.scroll_offset.min(max_offset);
    }

    fn jump_junction(&mut self, forward: bool) {
        let len = self.rows.len();
        if len == 0 {
            return;
        }
        let mut idx = self.selected;
        for _ in 0..len {
            idx = if forward {
                (idx + 1) % len
            } else if idx == 0 {
                len - 1
            } else {
                idx - 1
            };
            if self.rows[idx].is_junction() {
                self.selected = idx;
                self.ensure_visible();
                self.preview_scroll.reset();
                return;
            }
        }
    }

    fn expand_or_drill(&mut self) -> Option<TreeNavAction> {
        let row = self.rows.get(self.selected).cloned()?;
        match row.kind {
            DisplayRowKind::FoldRange { key, .. } => {
                let start_row = key.start_row;
                self.expanded_ranges.insert(key);
                self.rebuild_rows();
                let target_ev = self.data.nodes[start_row as usize].event_id;
                if !self.select_event(target_ev) {
                    self.selected = self.selected.min(self.rows.len().saturating_sub(1));
                    self.snap_selection_forward();
                }
                self.ensure_visible();
            }
            DisplayRowKind::DeepBranch {
                junction_row,
                target_row,
                branch_id,
                ..
            } => {
                self.drill_into(junction_row, branch_id, Some(target_row));
            }
            DisplayRowKind::BranchTip { head_row, .. } => {
                self.view = TreeViewMode::Turns;
                self.reveal_row(head_row);
            }
            DisplayRowKind::Turn {
                row: node_row,
                tip_row,
                display_event_id,
                has_steps,
                is_expanded,
                is_junction,
                branch_id,
                ..
            } => {
                // Prioritize inline turn expansion before junction drilling!
                if has_steps && !is_expanded {
                    self.expanded_turns.insert(display_event_id);
                    self.rebuild_rows();
                    self.select_exact_event(display_event_id);
                    return None;
                }
                let anchor = if self.data.is_junction(tip_row) {
                    tip_row
                } else {
                    node_row
                };
                if self.collapsed_nodes.remove(&anchor) {
                    self.rebuild_rows();
                    self.select_event(self.data.nodes[node_row as usize].event_id);
                } else if is_junction && self.local_root != Some(anchor) {
                    self.drill_into(anchor, branch_id, None);
                }
            }
            DisplayRowKind::Node {
                row: node_row,
                event_id,
                has_subagent,
                subagent_expanded,
                is_junction,
                branch_id,
                ..
            } => {
                if has_subagent && !subagent_expanded {
                    self.expanded_subagents.insert(event_id);
                    if self.subagent_steps.contains_key(&event_id) {
                        self.rebuild_rows();
                        self.select_exact_event(event_id);
                        return None;
                    }
                    if self.requested_subagent_steps.insert(event_id) {
                        return Some(TreeNavAction::RequestSubagentSteps {
                            launch_event_id: event_id,
                            parent_tool_id: None,
                        });
                    }
                    return None;
                }
                if self.collapsed_nodes.remove(&node_row) {
                    self.rebuild_rows();
                    self.select_event(self.data.nodes[node_row as usize].event_id);
                } else if is_junction && self.local_root != Some(node_row) {
                    self.drill_into(node_row, branch_id, None);
                }
            }
            DisplayRowKind::Header { .. }
            | DisplayRowKind::SearchHit { .. }
            | DisplayRowKind::SubagentStep { .. } => {}
        }
        None
    }

    fn drill_into(&mut self, junction_row: u32, branch_id: BranchId, select_row: Option<u32>) {
        let node = &self.data.nodes[junction_row as usize];
        let seg_label = self
            .data
            .primary_label(node.event_id)
            .map(|l| format!("#{} {l}", node.event_id))
            .unwrap_or_else(|| {
                let bname = self.data.branch_display_name(branch_id);
                format!("#{} {bname}", node.event_id)
            });
        self.breadcrumbs.push(BreadcrumbSegment {
            row: junction_row,
            label: seg_label,
        });
        self.local_root = Some(junction_row);
        self.rebuild_rows();
        if let Some(target_row) = select_row {
            let ev = self.data.nodes[target_row as usize].event_id;
            if !self.select_event(ev) {
                self.select_first();
            }
        } else {
            self.select_first();
        }
    }

    fn collapse_or_climb(&mut self) {
        let Some(row) = self.rows.get(self.selected).cloned() else {
            return;
        };
        // Pressing `←` on an expanded Turn header collapses its inline steps cleanly.
        if let DisplayRowKind::Turn {
            display_event_id,
            is_expanded: true,
            ..
        } = row.kind
        {
            self.expanded_turns.remove(&display_event_id);
            self.rebuild_rows();
            self.select_exact_event(display_event_id);
            return;
        }
        // Pressing `←` on a subagent step collapses its launch node's inline subagent steps.
        if let DisplayRowKind::SubagentStep {
            launch_event_id, ..
        } = row.kind
        {
            self.expanded_subagents.remove(&launch_event_id);
            self.rebuild_rows();
            self.select_exact_event(launch_event_id);
            return;
        }
        // Pressing `←` on a launch node whose subagent steps are expanded collapses them first.
        if let DisplayRowKind::Node {
            event_id,
            subagent_expanded: true,
            ..
        } = row.kind
        {
            self.expanded_subagents.remove(&event_id);
            self.rebuild_rows();
            self.select_exact_event(event_id);
            return;
        }
        // Pressing `←` on ANY inline expanded child collapses its parent turn and reselects the turn header.
        if let DisplayRowKind::Node {
            parent_turn_start: Some(parent_start),
            ..
        } = row.kind
        {
            self.expanded_turns.remove(&parent_start);
            self.rebuild_rows();
            self.select_exact_event(parent_start);
            return;
        }

        let node_anchor = match row.kind {
            DisplayRowKind::Turn {
                row: node_row,
                tip_row,
                is_junction,
                ..
            } if is_junction => Some((
                if self.data.is_junction(tip_row) {
                    tip_row
                } else {
                    node_row
                },
                self.data.nodes[node_row as usize].event_id,
            )),
            DisplayRowKind::Node {
                row: node_row,
                is_junction,
                ..
            } if is_junction => Some((node_row, self.data.nodes[node_row as usize].event_id)),
            _ => None,
        };

        if let Some((anchor, ev)) = node_anchor
            && !self.collapsed_nodes.contains(&anchor)
            && self.local_root != Some(anchor)
        {
            self.collapsed_nodes.insert(anchor);
            self.rebuild_rows();
            self.select_event(ev);
            return;
        }

        if let Some(popped) = self.breadcrumbs.pop() {
            self.local_root = self.breadcrumbs.last().map(|b| b.row);
            self.rebuild_rows();
            let ev = self.data.nodes[popped.row as usize].event_id;
            if !self.select_event(ev) {
                self.select_first();
            }
        }
    }

    fn reveal_row(&mut self, target_row: u32) {
        if (target_row as usize) >= self.data.nodes.len() {
            return;
        }
        // Uncollapse any collapsed ancestors of target_row.
        let mut cur = Some(target_row);
        let mut ancestors = HashSet::new();
        while let Some(r) = cur {
            if !ancestors.insert(r) {
                break;
            }
            self.collapsed_nodes.remove(&r);
            cur = self.data.nodes[r as usize].parent_row;
        }
        if let Some(root) = self.local_root
            && !ancestors.contains(&root)
        {
            self.local_root = None;
            self.breadcrumbs.clear();
        }
        self.rebuild_rows();
        let target_ev = self.data.nodes[target_row as usize].event_id;
        // Require exact `event_id()` match here so that if `target_ev` is an
        // absorbed assistant/tool node inside a collapsed turn, we do NOT stop
        // on the turn's opening prompt row — we expand into All view below so
        // preview shows the exact matched node!
        if self.select_exact_event(target_ev) {
            return;
        }
        // Expand any fold range that contains target_row.
        let containing: Vec<FoldKey> = self
            .rows
            .iter()
            .filter_map(|r| match &r.kind {
                DisplayRowKind::FoldRange { key, .. }
                    if key.start_row <= target_row && target_row <= key.end_row =>
                {
                    Some(key.clone())
                }
                _ => None,
            })
            .collect();
        if !containing.is_empty() {
            for k in containing {
                self.expanded_ranges.insert(k);
            }
            self.rebuild_rows();
            if self.select_exact_event(target_ev) {
                return;
            }
        }
        // If hidden behind a deep-branch drill row, drill toward target_row.
        if let Some(DisplayRowKind::DeepBranch {
            junction_row,
            branch_id,
            ..
        }) = self
            .rows
            .iter()
            .find(|r| match r.kind {
                DisplayRowKind::DeepBranch { junction_row, .. } => {
                    ancestors.contains(&junction_row)
                }
                _ => false,
            })
            .map(|r| r.kind.clone())
        {
            self.drill_into(junction_row, branch_id, Some(target_row));
            return;
        }
        // If target_row is an interior/tip node absorbed inside a collapsed turn
        // (or a folded compaction Q/A pair) in Turns view, switch to All view so the
        // exact matched node is expanded, selected, and previewed.
        if self.view == TreeViewMode::Turns
            && self.rows.iter().any(|r| match r.kind {
                DisplayRowKind::Turn {
                    row,
                    tip_row,
                    display_event_id,
                    summary_event_id,
                    ..
                } => {
                    (row <= target_row && target_row <= tip_row && display_event_id != target_ev)
                        || summary_event_id == Some(target_ev)
                        || summary_event_id.is_some_and(|sid| {
                            self.data
                                .row_for_event(sid)
                                .is_some_and(|srow| row <= target_row && target_row <= srow)
                                && display_event_id != target_ev
                        })
                }
                _ => false,
            })
        {
            self.view = TreeViewMode::All;
            self.rebuild_rows();
            if self.select_event(target_ev) {
                return;
            }
            let all_containing: Vec<FoldKey> = self
                .rows
                .iter()
                .filter_map(|r| match &r.kind {
                    DisplayRowKind::FoldRange { key, .. }
                        if key.start_row <= target_row && target_row <= key.end_row =>
                    {
                        Some(key.clone())
                    }
                    _ => None,
                })
                .collect();
            if !all_containing.is_empty() {
                for k in all_containing {
                    self.expanded_ranges.insert(k);
                }
                self.rebuild_rows();
                if self.select_event(target_ev) {
                    return;
                }
            }
        }
        // Fallback: if target_row was folded inside a turn, find the turn containing it.
        if let Some(pos) = self.rows.iter().position(|r| match r.kind {
            DisplayRowKind::Turn { row, tip_row, .. } => row <= target_row && target_row <= tip_row,
            _ => false,
        }) {
            self.selected = pos;
            self.ensure_visible();
        }
    }

    fn rebuild_rows(&mut self) {
        self.rows = match self.view {
            TreeViewMode::Turns => build_turns_rows(
                &self.data,
                self.local_root,
                self.current_path_only,
                &self.expanded_ranges,
                &self.expanded_turns,
                &self.expanded_subagents,
                &self.subagent_steps,
                &self.collapsed_nodes,
            ),
            TreeViewMode::Branches => build_branches_rows(&self.data),
            TreeViewMode::Labels => build_labels_rows(&self.data),
            TreeViewMode::All => build_all_rows(
                &self.data,
                self.local_root,
                self.current_path_only,
                &self.expanded_ranges,
                &self.expanded_subagents,
                &self.subagent_steps,
                &self.collapsed_nodes,
            ),
        };
        if self.selected >= self.rows.len() {
            self.selected = self.rows.len().saturating_sub(1);
        }
        self.snap_selection_forward();
        self.ensure_visible();
    }

    fn rebuild_search_rows(&mut self) {
        let query = match &self.mode {
            InputMode::Search { buffer, .. } => buffer.value().trim().to_lowercase(),
            _ => return,
        };
        let mut hits = Vec::new();
        for (i, node) in self.data.nodes.iter().enumerate() {
            let row = i as u32;
            let label = self.data.primary_label(node.event_id);
            let branch = self.data.branch_display_name(node.branch_id);
            let id_tag = format!("#{}", node.event_id);
            let matched = if query.is_empty() {
                self.data.is_junction(row)
                    || label.is_some()
                    || self.data.is_bookmarked(node.event_id)
                    || node.event_id == self.data.active_cursor
            } else {
                contains_ci(&node.preview, &query)
                    || label.is_some_and(|l| contains_ci(l, &query))
                    || contains_ci(&branch, &query)
                    || id_tag.contains(&query)
            };
            if matched {
                let snippet = if node.preview.is_empty() {
                    label.unwrap_or(&id_tag).to_owned()
                } else {
                    first_meaningful_line(&node.preview)
                };
                hits.push(DisplayRow {
                    indent: 0,
                    kind: DisplayRowKind::SearchHit {
                        row,
                        event_id: node.event_id,
                        branch_id: node.branch_id,
                        breadcrumb: self.data.breadcrumb_for_row(row),
                        snippet,
                    },
                });
                if hits.len() >= MAX_SEARCH_HITS {
                    break;
                }
            }
        }
        self.rows = hits;
        self.selected = 0;
        self.scroll_offset = 0;
    }
}

fn node_flags(node: &TreeNode) -> NodeFlags {
    match node.kind {
        TreeNodeKind::Message { flags, .. } => flags,
        _ => NodeFlags::default(),
    }
}

fn node_is_wakeup(node: &TreeNode) -> bool {
    node_flags(node).is_wakeup()
        || node.preview.starts_with("⚙ Task finished")
        || node.preview.starts_with("⚙ Batch finished")
        || node.preview.starts_with("⚙ Subagent asks")
        || detect_wakeup_text(&node.preview).is_some()
}

fn node_has_subagent(node: &TreeNode) -> bool {
    if !matches!(
        node.kind,
        TreeNodeKind::Message {
            role: NodeRole::Assistant,
            ..
        }
    ) {
        return false;
    }
    node_flags(node).has_subagent()
        || node.preview.starts_with("⚙ task")
        || node.preview.contains("batch(") && node.preview.contains("task")
}

fn count_subagents_in_node(node: &TreeNode) -> usize {
    if !node_has_subagent(node) {
        return 0;
    }
    if let Some(inner) = node
        .preview
        .strip_prefix("batch(")
        .and_then(|s| s.strip_suffix(')'))
    {
        for part in inner.split(',') {
            let p = part.trim();
            if p == "task" {
                return 1;
            }
            if let Some(count_str) = p.strip_prefix("task ×")
                && let Ok(n) = count_str.trim().parse::<usize>()
            {
                return n.max(1);
            }
        }
    }
    1
}

fn display_preview_for_node(node: &TreeNode) -> String {
    if let Some((kind, detail)) = detect_wakeup_text(&node.preview) {
        return format_wakeup_preview(&kind, &detail);
    }
    first_meaningful_line(&node.preview)
}

struct TurnUnit {
    start_row: u32,
    tip_row: u32,
    summary_event_id: Option<EventId>,
    tool_calls: usize,
    subagent_count: usize,
    is_wakeup: bool,
    is_milestone: bool,
    is_compaction: bool,
    is_important: bool,
    role_tag: &'static str,
    preview_override: Option<&'static str>,
}

fn resolve_popover_boundary(
    data: &TreeViewData,
    anchor: PopoverAnchor,
    boundary: JumpBoundary,
    from: EventId,
) -> (EventId, BranchId, Option<EventId>, Option<EventId>) {
    match boundary {
        JumpBoundary::After => {
            let lca = data
                .row_for_event(from)
                .and_then(|from_row| data.lca(from_row, anchor.tip_row))
                .map(|r| data.nodes[r as usize].event_id);
            (anchor.tip_event_id, anchor.branch_id, lca, None)
        }
        JumpBoundary::Before => {
            let parent_ev = data
                .parent_event_of(anchor.start_event_id)
                .unwrap_or(ROOT_EVENT_ID);
            let (branch_id, lca) = if parent_ev == ROOT_EVENT_ID {
                (MAIN_BRANCH_ID, None)
            } else if let Some(parent_row) = data.row_for_event(parent_ev) {
                let b = data.nodes[parent_row as usize].branch_id;
                let l = data
                    .row_for_event(from)
                    .and_then(|from_row| data.lca(from_row, parent_row))
                    .map(|r| data.nodes[r as usize].event_id);
                (b, l)
            } else {
                (anchor.branch_id, None)
            };
            (parent_ev, branch_id, lca, anchor.prompt_event_id)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_turns_rows(
    data: &TreeViewData,
    local_root: Option<u32>,
    current_path_only: bool,
    expanded_ranges: &HashSet<FoldKey>,
    expanded_turns: &HashSet<EventId>,
    expanded_subagents: &HashSet<EventId>,
    subagent_steps: &HashMap<EventId, Vec<SubagentStepItem>>,
    collapsed_nodes: &HashSet<u32>,
) -> Vec<DisplayRow> {
    if data.nodes.is_empty() {
        return Vec::new();
    }
    let starts: Vec<u32> = match local_root {
        Some(r) if (r as usize) < data.nodes.len() => vec![r],
        _ => data.roots.clone(),
    };
    let mut rows = Vec::new();
    // Explicit stack of (start_row, branch_depth) for iterative DFS.
    let mut stack: Vec<(u32, u8)> = starts.into_iter().rev().map(|r| (r, 0)).collect();
    let mut turn_counter = 0usize;

    while let Some((chain_start, branch_depth)) = stack.pop() {
        if current_path_only && !data.active_path.contains(&chain_start) {
            continue;
        }
        let mut units: Vec<TurnUnit> = Vec::new();
        let mut cur = chain_start;
        let mut tail_children: Vec<u32> = Vec::new();
        let mut after_compaction_summary = false;

        loop {
            let node = &data.nodes[cur as usize];
            let is_compaction = matches!(node.kind, TreeNodeKind::Compaction);
            let is_branch_summary = matches!(node.kind, TreeNodeKind::BranchSummary);
            let is_active = node.event_id == data.active_cursor;
            let is_labeled =
                data.has_non_bookmark_label(node.event_id) || data.is_bookmarked(node.event_id);
            let children: Vec<u32> = data.children[cur as usize]
                .iter()
                .copied()
                .filter(|c| !current_path_only || data.active_path.contains(c))
                .collect();
            let is_junction = children.len() > 1;
            let is_collapsed = collapsed_nodes.contains(&cur);
            let is_important =
                is_active || is_labeled || is_junction || is_branch_summary || is_collapsed;

            if is_compaction {
                after_compaction_summary = false;
                if !is_collapsed
                    && let Some((q_row, a_row)) =
                        data.compaction_summary_pair(cur, current_path_only)
                {
                    let q_node = &data.nodes[q_row as usize];
                    let a_node = &data.nodes[a_row as usize];
                    let pair_active =
                        q_node.event_id == data.active_cursor || a_node.event_id == data.active_cursor;
                    let a_children: Vec<u32> = data.children[a_row as usize]
                        .iter()
                        .copied()
                        .filter(|c| !current_path_only || data.active_path.contains(c))
                        .collect();
                    let a_collapsed = collapsed_nodes.contains(&a_row);
                    units.push(TurnUnit {
                        start_row: cur,
                        tip_row: cur,
                        summary_event_id: Some(a_node.event_id),
                        tool_calls: 0,
                        subagent_count: 0,
                        is_wakeup: false,
                        is_milestone: true,
                        is_compaction: true,
                        is_important: is_active
                            || pair_active
                            || is_labeled
                            || is_junction
                            || a_children.len() > 1
                            || a_collapsed,
                        role_tag: "compaction",
                        preview_override: None,
                    });
                    if a_children.len() == 1 && !a_collapsed {
                        cur = a_children[0];
                        after_compaction_summary = true;
                        continue;
                    }
                    if !a_collapsed {
                        tail_children = a_children;
                    }
                    break;
                }
                units.push(TurnUnit {
                    start_row: cur,
                    tip_row: cur,
                    summary_event_id: None,
                    tool_calls: 0,
                    subagent_count: 0,
                    is_wakeup: false,
                    is_milestone: true,
                    is_compaction: true,
                    is_important: is_active || is_labeled || is_junction,
                    role_tag: "compaction",
                    preview_override: None,
                });
                if children.len() == 1 && !is_collapsed {
                    cur = children[0];
                    after_compaction_summary = true;
                    continue;
                }
            } else if is_branch_summary {
                after_compaction_summary = false;
                units.push(TurnUnit {
                    start_row: cur,
                    tip_row: cur,
                    summary_event_id: None,
                    tool_calls: 0,
                    subagent_count: 0,
                    is_wakeup: false,
                    is_milestone: true,
                    is_compaction: false,
                    is_important: true,
                    role_tag: "summary",
                    preview_override: None,
                });
            } else {
                let is_post_compact_continuation = after_compaction_summary
                    && matches!(
                        node.kind,
                        TreeNodeKind::Message {
                            role: NodeRole::System | NodeRole::Assistant | NodeRole::Tool,
                            ..
                        }
                    );
                after_compaction_summary = false;

                let mut tip_row = cur;
                let mut tool_calls = usize::from(matches!(
                    node.kind,
                    TreeNodeKind::Message {
                        role: NodeRole::Tool,
                        ..
                    }
                ));
                let mut subagent_count = count_subagents_in_node(node);
                let is_wakeup = node_is_wakeup(node);
                let mut unit_important = is_important;
                let mut next_children = children;
                let role_tag = node_role_tag(&node.kind);

                // Collapse trailing Assistant/Tool/System messages into a User turn
                // (or post-compaction continuation run / wakeup turn) on a linear path.
                let absorbs_run = (matches!(
                    node.kind,
                    TreeNodeKind::Message {
                        role: NodeRole::User,
                        ..
                    }
                ) || is_post_compact_continuation
                    || is_wakeup)
                    && !is_junction
                    && !is_collapsed;
                if absorbs_run {
                    while next_children.len() == 1 {
                        let next_r = next_children[0];
                        let next_node = &data.nodes[next_r as usize];
                        let absorbs = matches!(
                            next_node.kind,
                            TreeNodeKind::Message {
                                role: NodeRole::Assistant | NodeRole::Tool | NodeRole::System,
                                ..
                            }
                        ) && !node_is_wakeup(next_node);
                        if !absorbs {
                            break;
                        }
                        let next_labeled = data.has_non_bookmark_label(next_node.event_id)
                            || data.is_bookmarked(next_node.event_id);
                        let next_active = next_node.event_id == data.active_cursor;
                        if next_labeled {
                            break;
                        }
                        if matches!(
                            next_node.kind,
                            TreeNodeKind::Message {
                                role: NodeRole::Tool,
                                ..
                            }
                        ) {
                            tool_calls += 1;
                        }
                        subagent_count += count_subagents_in_node(next_node);
                        tip_row = next_r;
                        if next_active {
                            unit_important = true;
                        }
                        next_children = data.children[tip_row as usize]
                            .iter()
                            .copied()
                            .filter(|c| !current_path_only || data.active_path.contains(c))
                            .collect();
                        if next_children.len() > 1 || collapsed_nodes.contains(&tip_row) {
                            unit_important = true;
                            break;
                        }
                    }
                }

                let preview_override =
                    is_post_compact_continuation.then_some(COMPACTION_CONTINUATION_LABEL);
                units.push(TurnUnit {
                    start_row: cur,
                    tip_row,
                    summary_event_id: None,
                    tool_calls,
                    subagent_count,
                    is_wakeup,
                    is_milestone: false,
                    is_compaction: false,
                    is_important: unit_important,
                    role_tag,
                    preview_override,
                });

                if next_children.len() == 1 && !collapsed_nodes.contains(&tip_row) {
                    cur = next_children[0];
                    continue;
                }
                if !collapsed_nodes.contains(&tip_row) {
                    tail_children = next_children;
                }
                break;
            }

            if children.len() == 1 && !is_collapsed {
                cur = children[0];
            } else {
                if !is_collapsed {
                    tail_children = children;
                }
                break;
            }
        }

        let indent = branch_depth.min(MAX_BRANCH_INDENT);
        emit_turn_units(
            data,
            &units,
            indent,
            expanded_ranges,
            expanded_turns,
            expanded_subagents,
            subagent_steps,
            &mut turn_counter,
            &mut rows,
        );

        let junction_row = units.last().map_or(chain_start, |u| {
            u.summary_event_id
                .and_then(|sid| data.row_for_event(sid))
                .unwrap_or(u.tip_row)
        });
        if tail_children.len() > 1 {
            let parent_branch = data.nodes[junction_row as usize].branch_id;
            let primary = tail_children
                .iter()
                .copied()
                .find(|&c| data.nodes[c as usize].branch_id == parent_branch)
                .or_else(|| {
                    tail_children
                        .iter()
                        .copied()
                        .find(|&c| data.active_path.contains(&c))
                });
            let mut side_children: Vec<u32> = tail_children
                .into_iter()
                .filter(|&c| Some(c) != primary)
                .collect();
            side_children.sort_by_key(|&c| (!data.active_path.contains(&c), c));

            // Push primary continuation first onto stack so side branches render right beneath
            // the junction before the trunk continues (or vice versa if active).
            if let Some(p) = primary {
                stack.push((p, branch_depth));
            }
            if branch_depth >= MAX_BRANCH_INDENT {
                for child in side_children {
                    let branch_id = data.nodes[child as usize].branch_id;
                    let descendant_turns = count_subtree_nodes(data, child);
                    rows.push(DisplayRow {
                        indent: MAX_BRANCH_INDENT,
                        kind: DisplayRowKind::DeepBranch {
                            junction_row,
                            target_row: child,
                            event_id: data.nodes[child as usize].event_id,
                            branch_id,
                            branch_name: data.branch_display_name(branch_id),
                            descendant_turns,
                        },
                    });
                }
            } else {
                for child in side_children.into_iter().rev() {
                    stack.push((child, branch_depth.saturating_add(1)));
                }
            }
        } else if let Some(&only_child) = tail_children.first() {
            stack.push((only_child, branch_depth));
        }
    }

    rows
}

fn is_range_expanded(expanded_ranges: &HashSet<FoldKey>, key: &FoldKey) -> bool {
    expanded_ranges
        .iter()
        .any(|r| r.start_row <= key.start_row && key.end_row <= r.end_row)
}

#[allow(clippy::too_many_arguments)]
fn emit_turn_units(
    data: &TreeViewData,
    units: &[TurnUnit],
    indent: u8,
    expanded_ranges: &HashSet<FoldKey>,
    expanded_turns: &HashSet<EventId>,
    expanded_subagents: &HashSet<EventId>,
    subagent_steps: &HashMap<EventId, Vec<SubagentStepItem>>,
    turn_counter: &mut usize,
    out: &mut Vec<DisplayRow>,
) {
    let total = units.len();
    let keep_tail_from = total.saturating_sub(ACTIVE_NEIGHBORHOOD);
    let mut i = 0;

    while i < total {
        let can_fold = |u: &TurnUnit, idx: usize| -> bool {
            idx < keep_tail_from && !u.is_important && (u.is_compaction || !u.is_milestone)
        };

        if can_fold(&units[i], i) {
            let run_start = i;
            let mut compactions = 0usize;
            while i < total && can_fold(&units[i], i) {
                if units[i].is_compaction {
                    compactions += 1;
                }
                i += 1;
            }
            let run_len = i - run_start;
            let key = FoldKey {
                start_row: units[run_start].start_row,
                end_row: units[i - 1].tip_row,
            };
            if run_len >= FOLD_MIN_TURNS && !is_range_expanded(expanded_ranges, &key) {
                let start_turn = *turn_counter + 1;
                let end_turn = *turn_counter + run_len;
                *turn_counter = end_turn;
                let first_event_id = data.nodes[key.start_row as usize].event_id;
                out.push(DisplayRow {
                    indent,
                    kind: DisplayRowKind::FoldRange {
                        key,
                        start_turn,
                        end_turn,
                        compactions,
                        first_event_id,
                        is_nodes_mode: false,
                    },
                });
                continue;
            }
            for u in &units[run_start..i] {
                *turn_counter += 1;
                emit_single_turn_unit(
                    data,
                    u,
                    indent,
                    expanded_turns,
                    expanded_subagents,
                    subagent_steps,
                    out,
                );
            }
        } else {
            *turn_counter += 1;
            emit_single_turn_unit(
                data,
                &units[i],
                indent,
                expanded_turns,
                expanded_subagents,
                subagent_steps,
                out,
            );
            i += 1;
        }
    }
}

fn turn_internal_step_rows(data: &TreeViewData, unit: &TurnUnit) -> Vec<u32> {
    if unit.start_row == unit.tip_row {
        return Vec::new();
    }
    let mut chain = Vec::new();
    let mut cur = Some(unit.tip_row);
    let mut guard = 0usize;
    while let Some(r) = cur {
        if r == unit.start_row || guard > data.nodes.len() {
            break;
        }
        guard += 1;
        chain.push(r);
        cur = data.nodes[r as usize].parent_row;
    }
    chain.reverse();
    chain
        .into_iter()
        .filter(|&r| match data.nodes[r as usize].kind {
            TreeNodeKind::Message {
                role: NodeRole::Assistant | NodeRole::Tool,
                ..
            } => true,
            TreeNodeKind::Message {
                role: NodeRole::System,
                ..
            } => !data.nodes[r as usize].preview.trim().is_empty(),
            _ => false,
        })
        .collect()
}

fn emit_subagent_step_rows(
    launch_event_id: EventId,
    indent: u8,
    expanded_subagents: &HashSet<EventId>,
    subagent_steps: &HashMap<EventId, Vec<SubagentStepItem>>,
    out: &mut Vec<DisplayRow>,
) {
    if !expanded_subagents.contains(&launch_event_id) {
        return;
    }
    let Some(steps) = subagent_steps.get(&launch_event_id) else {
        return;
    };
    let sub_indent = indent.saturating_add(1);
    for step in steps {
        out.push(DisplayRow {
            indent: sub_indent,
            kind: DisplayRowKind::SubagentStep {
                launch_event_id,
                parent_tool_id: step.parent_tool_id.clone(),
                step_index: step.step_index,
                role_tag: step.role_tag,
                preview: step.preview.clone(),
            },
        });
    }
}

fn emit_single_turn_unit(
    data: &TreeViewData,
    unit: &TurnUnit,
    indent: u8,
    expanded_turns: &HashSet<EventId>,
    expanded_subagents: &HashSet<EventId>,
    subagent_steps: &HashMap<EventId, Vec<SubagentStepItem>>,
    out: &mut Vec<DisplayRow>,
) {
    let start_ev = data.nodes[unit.start_row as usize].event_id;
    let tip = &data.nodes[unit.tip_row as usize];
    let steps = turn_internal_step_rows(data, unit);
    let has_steps = !steps.is_empty();
    let is_expanded = has_steps && expanded_turns.contains(&start_ev);
    out.push(make_turn_display_row(
        data,
        unit,
        indent,
        has_steps,
        is_expanded,
    ));
    if is_expanded {
        let child_indent = indent.saturating_add(1);
        for step_row in steps {
            let step_ev = data.nodes[step_row as usize].event_id;
            out.push(make_turn_step_display_row(
                data,
                step_row,
                child_indent,
                start_ev,
                (tip.event_id, unit.tip_row, tip.branch_id, unit.is_wakeup),
                expanded_subagents,
            ));
            emit_subagent_step_rows(
                step_ev,
                child_indent,
                expanded_subagents,
                subagent_steps,
                out,
            );
        }
    }
}

fn make_turn_display_row(
    data: &TreeViewData,
    unit: &TurnUnit,
    indent: u8,
    has_steps: bool,
    is_expanded: bool,
) -> DisplayRow {
    let node = &data.nodes[unit.start_row as usize];
    let tip = &data.nodes[unit.tip_row as usize];
    let is_junction = data.is_junction(unit.tip_row) || data.is_junction(unit.start_row);
    let is_active = node.event_id == data.active_cursor
        || tip.event_id == data.active_cursor
        || unit.summary_event_id == Some(data.active_cursor);
    let is_on_active_path = data.active_path.contains(&unit.start_row);
    let is_bookmarked = data.is_bookmarked(node.event_id);
    let label = data.primary_label(node.event_id).map(str::to_owned);
    let preview = if let Some(over) = unit.preview_override {
        over.to_owned()
    } else if unit.is_compaction && unit.summary_event_id.is_some() {
        "Compacted".to_owned()
    } else if node.preview.is_empty() {
        format!("#{} ({})", node.event_id, unit.role_tag)
    } else {
        display_preview_for_node(node)
    };
    DisplayRow {
        indent,
        kind: DisplayRowKind::Turn {
            row: unit.start_row,
            tip_row: unit.tip_row,
            display_event_id: node.event_id,
            target_event_id: tip.event_id,
            summary_event_id: unit.summary_event_id,
            branch_id: tip.branch_id,
            tool_calls: unit.tool_calls,
            subagent_count: unit.subagent_count,
            is_wakeup: unit.is_wakeup,
            has_steps,
            is_expanded,
            is_junction,
            is_active,
            is_on_active_path,
            is_bookmarked,
            label,
            preview,
            role_tag: unit.role_tag,
        },
    }
}

fn make_turn_step_display_row(
    data: &TreeViewData,
    r: u32,
    indent: u8,
    parent_turn_start: EventId,
    parent_turn_tip: (EventId, u32, BranchId, bool),
    expanded_subagents: &HashSet<EventId>,
) -> DisplayRow {
    let node = &data.nodes[r as usize];
    let has_subagent = node_has_subagent(node);
    let subagent_expanded = has_subagent && expanded_subagents.contains(&node.event_id);
    DisplayRow {
        indent,
        kind: DisplayRowKind::Node {
            row: r,
            event_id: node.event_id,
            branch_id: node.branch_id,
            parent_turn_start: Some(parent_turn_start),
            parent_turn_tip: Some(parent_turn_tip),
            has_subagent,
            subagent_expanded,
            is_junction: data.is_junction(r),
            is_active: node.event_id == data.active_cursor,
            is_on_active_path: data.active_path.contains(&r),
            is_bookmarked: data.is_bookmarked(node.event_id),
            label: data.primary_label(node.event_id).map(str::to_owned),
            preview: display_preview_for_node(node),
            role_tag: node_role_tag(&node.kind),
        },
    }
}

fn build_branches_rows(data: &TreeViewData) -> Vec<DisplayRow> {
    if data.branches.is_empty() {
        return Vec::new();
    }
    let mut grouped: BTreeMap<Option<u32>, Vec<&BranchInfo>> = BTreeMap::new();
    for b in &data.branches {
        grouped.entry(b.fork_point_row).or_default().push(b);
    }

    let mut rows = Vec::new();
    for (fork_row, branches) in grouped {
        let header = match fork_row.and_then(|r| data.nodes.get(r as usize)) {
            Some(node) => {
                let hint = data
                    .primary_label(node.event_id)
                    .map(|l| format!(" · {l}"))
                    .unwrap_or_default();
                format!("Split at #{}{hint}", node.event_id)
            }
            None => "Root branches".to_owned(),
        };
        rows.push(DisplayRow {
            indent: 0,
            kind: DisplayRowKind::Header { text: header },
        });

        for b in branches {
            let Some(head_row) = b.head_row.filter(|&r| (r as usize) < data.nodes.len()) else {
                continue;
            };
            let head = &data.nodes[head_row as usize];
            let mut cur = Some(head_row);
            let mut turn_count = 0usize;
            let mut summary_count = 0usize;
            let mut files: HashSet<&str> = HashSet::new();
            let mut hops = 0usize;
            while let Some(r) = cur {
                if Some(r) == fork_row || hops > data.nodes.len() {
                    break;
                }
                hops += 1;
                let n = &data.nodes[r as usize];
                match n.kind {
                    TreeNodeKind::Message {
                        role: NodeRole::User,
                        ..
                    } => turn_count += 1,
                    TreeNodeKind::BranchSummary => summary_count += 1,
                    _ => {}
                }
                for f in &n.files_touched {
                    files.insert(f.as_str());
                }
                cur = n.parent_row;
            }
            rows.push(DisplayRow {
                indent: 1,
                kind: DisplayRowKind::BranchTip {
                    branch_id: b.id,
                    head_row,
                    event_id: head.event_id,
                    name: data.branch_display_name(b.id),
                    turn_count: turn_count.max(1),
                    files_count: files.len(),
                    summary_count,
                    latest_preview: first_meaningful_line(&head.preview),
                    latest_ts_ms: head.timestamp_ms,
                    is_active: b.id == data.active_branch,
                },
            });
        }
    }
    rows
}

fn build_labels_rows(data: &TreeViewData) -> Vec<DisplayRow> {
    let mut by_branch: BTreeMap<BranchId, Vec<u32>> = BTreeMap::new();
    for (i, node) in data.nodes.iter().enumerate() {
        if data.has_non_bookmark_label(node.event_id) || data.is_bookmarked(node.event_id) {
            by_branch.entry(node.branch_id).or_default().push(i as u32);
        }
    }
    let mut rows = Vec::new();
    for (branch_id, node_rows) in by_branch {
        rows.push(DisplayRow {
            indent: 0,
            kind: DisplayRowKind::Header {
                text: format!("Branch: {}", data.branch_display_name(branch_id)),
            },
        });
        for r in node_rows {
            let node = &data.nodes[r as usize];
            rows.push(DisplayRow {
                indent: 1,
                kind: DisplayRowKind::Node {
                    row: r,
                    event_id: node.event_id,
                    branch_id: node.branch_id,
                    parent_turn_start: None,
                    parent_turn_tip: None,
                    has_subagent: node_has_subagent(node),
                    subagent_expanded: false,
                    is_junction: data.is_junction(r),
                    is_active: node.event_id == data.active_cursor,
                    is_on_active_path: data.active_path.contains(&r),
                    is_bookmarked: data.is_bookmarked(node.event_id),
                    label: data.primary_label(node.event_id).map(str::to_owned),
                    preview: display_preview_for_node(node),
                    role_tag: node_role_tag(&node.kind),
                },
            });
        }
    }
    rows
}

fn build_all_rows(
    data: &TreeViewData,
    local_root: Option<u32>,
    current_path_only: bool,
    expanded_ranges: &HashSet<FoldKey>,
    expanded_subagents: &HashSet<EventId>,
    subagent_steps: &HashMap<EventId, Vec<SubagentStepItem>>,
    collapsed_nodes: &HashSet<u32>,
) -> Vec<DisplayRow> {
    if data.nodes.is_empty() {
        return Vec::new();
    }
    let starts: Vec<u32> = match local_root {
        Some(r) if (r as usize) < data.nodes.len() => vec![r],
        _ => data.roots.clone(),
    };
    let mut rows = Vec::new();
    let mut stack: Vec<(u32, u8)> = starts.into_iter().rev().map(|r| (r, 0)).collect();
    let mut counter = 0usize;

    while let Some((chain_start, branch_depth)) = stack.pop() {
        if current_path_only && !data.active_path.contains(&chain_start) {
            continue;
        }
        let mut chain: Vec<u32> = Vec::new();
        let mut cur = chain_start;
        let mut tail_children: Vec<u32> = Vec::new();

        loop {
            chain.push(cur);
            let children: Vec<u32> = data.children[cur as usize]
                .iter()
                .copied()
                .filter(|c| !current_path_only || data.active_path.contains(c))
                .collect();
            if collapsed_nodes.contains(&cur) {
                break;
            }
            if children.len() == 1 {
                cur = children[0];
            } else {
                tail_children = children;
                break;
            }
        }

        let indent = branch_depth.min(MAX_BRANCH_INDENT);
        let keep_tail_from = chain.len().saturating_sub(ACTIVE_NEIGHBORHOOD);
        let mut i = 0;
        while i < chain.len() {
            let is_plain = |r: u32, idx: usize| -> bool {
                let n = &data.nodes[r as usize];
                idx < keep_tail_from
                    && n.event_id != data.active_cursor
                    && !data.has_non_bookmark_label(n.event_id)
                    && !data.is_bookmarked(n.event_id)
                    && !data.is_junction(r)
                    && !collapsed_nodes.contains(&r)
            };
            if is_plain(chain[i], i) {
                let run_start = i;
                while i < chain.len()
                    && i - run_start < ALL_VIEW_FOLD_CHUNK
                    && is_plain(chain[i], i)
                {
                    i += 1;
                }
                let run_len = i - run_start;
                let key = FoldKey {
                    start_row: chain[run_start],
                    end_row: chain[i - 1],
                };
                if run_len >= FOLD_MIN_TURNS && !is_range_expanded(expanded_ranges, &key) {
                    let start_n = counter + 1;
                    let end_n = counter + run_len;
                    counter = end_n;
                    let compactions = chain[run_start..i]
                        .iter()
                        .filter(|&&r| matches!(data.nodes[r as usize].kind, TreeNodeKind::Compaction))
                        .count();
                    let first_event_id = data.nodes[key.start_row as usize].event_id;
                    rows.push(DisplayRow {
                        indent,
                        kind: DisplayRowKind::FoldRange {
                            key,
                            start_turn: start_n,
                            end_turn: end_n,
                            compactions,
                            first_event_id,
                            is_nodes_mode: true,
                        },
                    });
                    continue;
                }
                for &r in &chain[run_start..i] {
                    counter += 1;
                    let ev = data.nodes[r as usize].event_id;
                    rows.push(make_node_display_row(data, r, indent, expanded_subagents));
                    emit_subagent_step_rows(
                        ev,
                        indent,
                        expanded_subagents,
                        subagent_steps,
                        &mut rows,
                    );
                }
            } else {
                counter += 1;
                let r = chain[i];
                let ev = data.nodes[r as usize].event_id;
                rows.push(make_node_display_row(data, r, indent, expanded_subagents));
                emit_subagent_step_rows(
                    ev,
                    indent,
                    expanded_subagents,
                    subagent_steps,
                    &mut rows,
                );
                i += 1;
            }
        }

        let junction_row = *chain.last().unwrap_or(&chain_start);
        if tail_children.len() > 1 {
            let parent_branch = data.nodes[junction_row as usize].branch_id;
            let primary = tail_children
                .iter()
                .copied()
                .find(|&c| data.nodes[c as usize].branch_id == parent_branch)
                .or_else(|| {
                    tail_children
                        .iter()
                        .copied()
                        .find(|&c| data.active_path.contains(&c))
                });
            let mut side_children: Vec<u32> = tail_children
                .into_iter()
                .filter(|&c| Some(c) != primary)
                .collect();
            side_children.sort_by_key(|&c| (!data.active_path.contains(&c), c));

            if let Some(p) = primary {
                stack.push((p, branch_depth));
            }
            if branch_depth >= MAX_BRANCH_INDENT {
                for child in side_children {
                    let branch_id = data.nodes[child as usize].branch_id;
                    rows.push(DisplayRow {
                        indent: MAX_BRANCH_INDENT,
                        kind: DisplayRowKind::DeepBranch {
                            junction_row,
                            target_row: child,
                            event_id: data.nodes[child as usize].event_id,
                            branch_id,
                            branch_name: data.branch_display_name(branch_id),
                            descendant_turns: count_subtree_nodes(data, child),
                        },
                    });
                }
            } else {
                for child in side_children.into_iter().rev() {
                    stack.push((child, branch_depth.saturating_add(1)));
                }
            }
        }
    }

    rows
}

fn make_node_display_row(
    data: &TreeViewData,
    r: u32,
    indent: u8,
    expanded_subagents: &HashSet<EventId>,
) -> DisplayRow {
    let node = &data.nodes[r as usize];
    let has_subagent = node_has_subagent(node);
    let subagent_expanded = has_subagent && expanded_subagents.contains(&node.event_id);
    DisplayRow {
        indent,
        kind: DisplayRowKind::Node {
            row: r,
            event_id: node.event_id,
            branch_id: node.branch_id,
            parent_turn_start: None,
            parent_turn_tip: None,
            has_subagent,
            subagent_expanded,
            is_junction: data.is_junction(r),
            is_active: node.event_id == data.active_cursor,
            is_on_active_path: data.active_path.contains(&r),
            is_bookmarked: data.is_bookmarked(node.event_id),
            label: data.primary_label(node.event_id).map(str::to_owned),
            preview: display_preview_for_node(node),
            role_tag: node_role_tag(&node.kind),
        },
    }
}

fn count_subtree_nodes(data: &TreeViewData, start: u32) -> usize {
    let mut stack = vec![start];
    let mut count = 0usize;
    while let Some(r) = stack.pop() {
        count += 1;
        for &c in &data.children[r as usize] {
            stack.push(c);
        }
    }
    count
}

fn node_role_tag(kind: &TreeNodeKind) -> &'static str {
    match kind {
        TreeNodeKind::Message {
            role: NodeRole::User,
            ..
        } => "user",
        TreeNodeKind::Message {
            role: NodeRole::Assistant,
            ..
        } => "asst",
        TreeNodeKind::Message {
            role: NodeRole::Tool,
            ..
        } => "tool",
        TreeNodeKind::Message {
            role: NodeRole::System,
            ..
        } => "sys",
        TreeNodeKind::Compaction => "compaction",
        TreeNodeKind::BranchSummary => "summary",
    }
}

fn first_meaningful_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .to_owned()
}

fn contains_ci(haystack: &str, needle_lower: &str) -> bool {
    if haystack.is_ascii() && needle_lower.is_ascii() {
        let h = haystack.as_bytes();
        let n = needle_lower.as_bytes();
        if n.is_empty() {
            return true;
        }
        return h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n));
    }
    haystack.to_lowercase().contains(needle_lower)
}

fn format_relative_age(ts_ms: u64, now_secs: u64) -> String {
    let ts_secs = if ts_ms >= 10_000_000_000 {
        ts_ms / 1_000
    } else {
        ts_ms
    };
    let delta = now_secs.saturating_sub(ts_secs);
    for &(unit_secs, suffix) in AGE_UNITS {
        if delta >= unit_secs {
            return format!("{}{suffix} ago", delta / unit_secs);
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

fn render_tabs(frame: &mut Frame, area: Rect, st: &mut OpenState) {
    let t = theme::current();
    let mut spans = vec![Span::raw("  ")];
    let mut col = area.x + 2;

    for mode in TreeViewMode::ALL {
        let active = mode == st.view;
        let text = if active {
            format!("[{}]", mode.label())
        } else {
            format!(" {} ", mode.label())
        };
        let w = text.width() as u16;
        let rect = Rect::new(col, area.y, w.min(area.right().saturating_sub(col)), 1);
        st.tab_rects.push((mode, rect));
        let style = if active {
            t.accent.add_modifier(Modifier::BOLD)
        } else {
            t.tool_dim
        };
        spans.push(Span::styled(text, style));
        spans.push(Span::raw(" "));
        col = col.saturating_add(w + 1);
    }

    if st.current_path_only {
        spans.push(Span::styled("  · current path only", t.todo_in_progress));
    }
    if st.full_preview {
        spans.push(Span::styled("  · full preview", t.accent));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_breadcrumb(frame: &mut Frame, area: Rect, st: &OpenState) {
    let t = theme::current();
    let crumb = st.breadcrumb_text();
    let line = Line::from(vec![
        Span::styled("  ", t.tool_dim),
        Span::styled(
            truncate_cols(&crumb, area.width.saturating_sub(4) as usize),
            t.keybind_section,
        ),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

fn render_body(
    frame: &mut Frame,
    body_area: Rect,
    screen_area: Rect,
    st: &mut OpenState,
    owner: &ScrollOwner,
) {
    if st.full_preview {
        st.preview_area = body_area;
        render_preview_pane(frame, body_area, st, owner);
        return;
    }

    let wide = screen_area.width >= WIDE_BREAKPOINT && screen_area.height >= MIN_SPLIT_HEIGHT;
    let stacked = !wide
        && screen_area.width >= STACKED_BREAKPOINT
        && screen_area.height >= MIN_STACKED_HEIGHT;

    if wide {
        let [left, divider, right] = Layout::horizontal([
            Constraint::Percentage(TREE_SPLIT_PERCENT),
            Constraint::Length(1),
            Constraint::Percentage(PREVIEW_SPLIT_PERCENT),
        ])
        .areas(body_area);
        render_vertical_divider(frame, divider);
        st.list_area = left;
        st.preview_area = right;
        render_tree_list(frame, left, st, owner);
        render_preview_pane(frame, right, st, owner);
    } else if stacked {
        let [top, divider, bottom] = Layout::vertical([
            Constraint::Percentage(STACKED_TREE_PERCENT),
            Constraint::Length(1),
            Constraint::Percentage(STACKED_PREVIEW_PERCENT),
        ])
        .areas(body_area);
        render_horizontal_divider(frame, divider);
        st.list_area = top;
        st.preview_area = bottom;
        render_tree_list(frame, top, st, owner);
        render_preview_pane(frame, bottom, st, owner);
    } else {
        st.list_area = body_area;
        render_tree_list(frame, body_area, st, owner);
    }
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

fn render_horizontal_divider(frame: &mut Frame, area: Rect) {
    let style = theme::current().panel_border;
    let line = Line::from(Span::styled("─".repeat(area.width as usize), style));
    frame.render_widget(Paragraph::new(line), area);
}

fn render_tree_list(
    frame: &mut Frame,
    area: Rect,
    st: &mut OpenState,
    owner: &ScrollOwner,
) {
    let t = theme::current();
    let viewport_h = area.height as usize;
    st.viewport_height = viewport_h;
    st.ensure_visible();

    if st.rows.is_empty() {
        let msg = match &st.mode {
            InputMode::Search { .. } => "  No matching nodes",
            _ => match st.view {
                TreeViewMode::Labels => "  No labels or bookmarks yet (press l or b)",
                TreeViewMode::Branches => "  No branches yet",
                _ => "  Empty conversation tree",
            },
        };
        frame.render_widget(Paragraph::new(Line::from(Span::styled(msg, t.item_desc))), area);
        return;
    }

    let end = (st.scroll_offset + viewport_h).min(st.rows.len());
    let mut lines = Vec::with_capacity(end.saturating_sub(st.scroll_offset));
    let avail_width = area.width.saturating_sub(1) as usize;

    for row_idx in st.scroll_offset..end {
        let row = &st.rows[row_idx];
        let selected = row_idx == st.selected;
        lines.push(format_display_row(
            row,
            selected,
            avail_width,
            st.data.now_secs,
            &t,
        ));
    }

    frame.render_widget(Paragraph::new(lines), area);

    if st.rows.len() > viewport_h {
        render_vertical_scrollbar(
            frame,
            area,
            owner.clone(),
            st.rows.len() as u32,
            st.scroll_offset as u32,
        );
    }
}

fn format_display_row(
    row: &DisplayRow,
    selected: bool,
    max_width: usize,
    now_secs: u64,
    t: &theme::Theme,
) -> Line<'static> {
    let base = if selected { t.item_selected } else { t.item };
    let dim = if selected {
        theme::dim_style(t.item_selected, 0.35)
    } else {
        t.item_desc
    };
    let indent_str = "  ".repeat(usize::from(row.indent) + 1);

    match &row.kind {
        DisplayRowKind::Header { text } => Line::from(Span::styled(
            truncate_cols(&format!("  {text}"), max_width),
            t.keybind_section,
        )),
        DisplayRowKind::FoldRange {
            start_turn,
            end_turn,
            compactions,
            is_nodes_mode,
            ..
        } => {
            let noun = if *is_nodes_mode {
                "Nodes"
            } else {
                "Earlier history"
            };
            let comp_suffix = match *compactions {
                0 => String::new(),
                1 => " · 1 compaction".to_owned(),
                n => format!(" · {n} compactions"),
            };
            let text = format!("{indent_str}▸ {start_turn}–{end_turn} {noun}{comp_suffix}");
            let style = if selected { t.item_selected } else { t.tool_dim };
            Line::from(Span::styled(truncate_cols(&text, max_width), style))
        }
        DisplayRowKind::DeepBranch {
            branch_name,
            descendant_turns,
            ..
        } => {
            let text = format!(
                "{indent_str}▸ {branch_name} · +{descendant_turns} nodes (→ drill)"
            );
            let style = if selected {
                t.item_selected
            } else {
                t.accent
            };
            Line::from(Span::styled(truncate_cols(&text, max_width), style))
        }
        DisplayRowKind::Turn {
            tool_calls,
            subagent_count,
            is_wakeup,
            has_steps,
            is_expanded,
            is_junction,
            is_active,
            is_bookmarked,
            label,
            preview,
            role_tag,
            ..
        } => {
            let glyph = if *role_tag == "summary" {
                "↳ "
            } else if *role_tag == "compaction" {
                "⚡ "
            } else if *is_junction {
                "◆ "
            } else if *is_active {
                "● "
            } else if *has_steps {
                if *is_expanded { "▾ " } else { "▸ " }
            } else {
                "· "
            };
            let disclosure = if *has_steps && (*is_junction || *is_active) {
                if *is_expanded { "▾ " } else { "▸ " }
            } else {
                ""
            };
            let glyph_style = if selected {
                t.item_selected
            } else if *is_active || *is_junction {
                t.accent
            } else {
                t.tool_dim
            };
            let mut badges = String::new();
            if *is_bookmarked {
                badges.push_str("⚑ ");
            }
            if let Some(lbl) = label {
                badges.push_str(&format!("★ {lbl} · "));
            }
            let mut suffix = String::new();
            if *tool_calls > 0 {
                suffix.push_str(&format!(" · {tool_calls} calls"));
            }
            if *subagent_count > 0 {
                let noun = if *subagent_count == 1 { "task" } else { "tasks" };
                suffix.push_str(&format!(" · ⚙ {subagent_count} {noun}"));
            }
            let prefix_w = indent_str.width()
                + glyph.width()
                + disclosure.width()
                + badges.width()
                + suffix.width();
            let body = truncate_cols(preview, max_width.saturating_sub(prefix_w));
            let body_style = if selected {
                t.item_selected
            } else if *is_wakeup {
                t.tool_dim
            } else {
                base
            };
            let mut spans = vec![
                Span::styled(indent_str, base),
                Span::styled(glyph, glyph_style),
            ];
            if !disclosure.is_empty() {
                spans.push(Span::styled(
                    disclosure,
                    if selected { t.item_selected } else { t.tool_dim },
                ));
            }
            if !badges.is_empty() {
                spans.push(Span::styled(
                    badges,
                    if selected {
                        t.item_match_selected
                    } else {
                        t.todo_in_progress
                    },
                ));
            }
            spans.push(Span::styled(body, body_style));
            if !suffix.is_empty() {
                spans.push(Span::styled(suffix, dim));
            }
            Line::from(spans)
        }
        DisplayRowKind::Node {
            event_id,
            has_subagent,
            subagent_expanded,
            is_junction,
            is_active,
            is_bookmarked,
            label,
            preview,
            role_tag,
            ..
        } => {
            let glyph = if *is_junction {
                "◆ "
            } else if *is_active {
                "● "
            } else if *has_subagent {
                if *subagent_expanded { "▾ " } else { "▸ " }
            } else {
                "· "
            };
            let mut prefix = format!("{indent_str}{glyph}#{event_id} [{role_tag}] ");
            if *is_bookmarked {
                prefix.push_str("⚑ ");
            }
            if let Some(lbl) = label {
                prefix.push_str(&format!("★ {lbl} · "));
            }
            let body = truncate_cols(preview, max_width.saturating_sub(prefix.width()));
            Line::from(vec![
                Span::styled(prefix, if selected { t.item_selected } else { t.tool_dim }),
                Span::styled(body, base),
            ])
        }
        DisplayRowKind::SubagentStep {
            role_tag, preview, ..
        } => {
            let prefix = format!("{indent_str}⚙ [{role_tag}] ");
            let body = truncate_cols(preview, max_width.saturating_sub(prefix.width()));
            Line::from(vec![
                Span::styled(prefix, if selected { t.item_selected } else { t.accent }),
                Span::styled(body, if selected { t.item_selected } else { t.item_desc }),
            ])
        }
        DisplayRowKind::BranchTip {
            name,
            turn_count,
            files_count,
            summary_count,
            latest_preview,
            latest_ts_ms,
            is_active,
            ..
        } => {
            let marker = if *is_active { "● " } else { "○ " };
            let age = format_relative_age(*latest_ts_ms, now_secs);
            let mut meta = format!(" ({turn_count} turns");
            if *files_count > 0 {
                meta.push_str(&format!(", {files_count} files"));
            }
            if *summary_count > 0 {
                meta.push_str(&format!(", ↳ {summary_count}"));
            }
            meta.push_str(&format!(", {age}) "));
            let prefix = format!("{indent_str}{marker}{name}");
            let body = truncate_cols(
                latest_preview,
                max_width.saturating_sub(prefix.width() + meta.width()),
            );
            Line::from(vec![
                Span::styled(
                    prefix,
                    if selected {
                        t.item_selected
                    } else if *is_active {
                        t.accent
                    } else {
                        t.item
                    },
                ),
                Span::styled(meta, dim),
                Span::styled(body, base),
            ])
        }
        DisplayRowKind::SearchHit {
            event_id,
            breadcrumb,
            snippet,
            ..
        } => {
            let prefix = format!("  #{event_id} {breadcrumb} · ");
            let body = truncate_cols(snippet, max_width.saturating_sub(prefix.width()));
            Line::from(vec![
                Span::styled(prefix, dim),
                Span::styled(body, base),
            ])
        }
    }
}

fn render_preview_pane(
    frame: &mut Frame,
    area: Rect,
    st: &mut OpenState,
    owner: &ScrollOwner,
) {
    let t = theme::current();
    let Some(target) = st.selected_preview_target() else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled("  Select a node to preview", t.item_desc))),
            area,
        );
        return;
    };
    let ev = target.primary_event_id();

    let mut lines: Vec<Line<'static>> = Vec::new();
    if let Some(cached) = st.preview_cache.get(&target) {
        lines.push(Line::from(Span::styled(
            format!("  {}", cached.header),
            t.keybind_section,
        )));
        if !cached.files.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("  Files: {}", cached.files.join(", ")),
                t.tool_path,
            )));
        }
        lines.push(Line::raw(""));
        for body_line in &cached.lines {
            let style = if matches!(
                body_line.as_str(),
                "You"
                    | "Subagent notification"
                    | "Tools"
                    | "Subagents"
                    | "Assistant"
                    | "Prompt"
                    | "Result"
                    | "Transcript"
            ) {
                t.keybind_section
            } else {
                t.item
            };
            lines.push(Line::from(Span::styled(format!("  {body_line}"), style)));
        }
    } else if let Some(row_idx) = st.data.row_for_event(ev) {
        let node = &st.data.nodes[row_idx as usize];
        let branch = st.data.branch_display_name(node.branch_id);
        let age = format_relative_age(node.timestamp_ms, st.data.now_secs);
        lines.push(Line::from(Span::styled(
            format!(
                "  #{} · {} · {} · {}",
                node.event_id,
                node_role_tag(&node.kind),
                branch,
                age
            ),
            t.keybind_section,
        )));
        if let Some(lbl) = st.data.primary_label(ev) {
            lines.push(Line::from(Span::styled(
                format!("  ★ {lbl}"),
                t.todo_in_progress,
            )));
        }
        if st.data.is_bookmarked(ev) {
            lines.push(Line::from(Span::styled("  ⚑ Bookmarked", t.accent)));
        }
        if !node.files_touched.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("  Files: {}", node.files_touched.join(", ")),
                t.tool_path,
            )));
        }
        lines.push(Line::raw(""));
        for preview_line in node.preview.lines() {
            lines.push(Line::from(Span::styled(format!("  {preview_line}"), t.item)));
        }
    }

    let total = lines.len() as u16;
    st.preview_scroll.update_dimensions(total, area.height);
    let offset = st.preview_scroll.offset();
    let paragraph = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((offset, 0));
    frame.render_widget(paragraph, area);

    if total > area.height {
        render_vertical_scrollbar(
            frame,
            area,
            owner.clone(),
            u32::from(total),
            u32::from(offset),
        );
    }
}

fn render_inline_input(frame: &mut Frame, area: Rect, mode: &InputMode) -> Option<Position> {
    let t = theme::current();
    match mode {
        InputMode::Search { buffer, .. } => render_field(
            frame,
            area,
            vec![Span::styled("  / ", t.accent)],
            buffer.value(),
            buffer.cursor_byte(),
            t.cursor,
        ),
        InputMode::LabelEdit { buffer, prompt, .. } => render_field(
            frame,
            area,
            vec![Span::styled(format!("  {prompt}"), t.accent)],
            buffer.value(),
            buffer.cursor_byte(),
            t.cursor,
        ),
        _ => None,
    }
}

fn render_branch_popover(frame: &mut Frame, container: Rect, st: &mut OpenState) -> Option<Position> {
    let InputMode::BranchPopover {
        anchor,
        boundary,
        target,
        branch_id,
        from,
        selected_option,
        instructions,
        ..
    } = &st.mode
    else {
        return None;
    };

    let t = theme::current();
    let pop_w = container.width.clamp(42, 62).min(container.width);
    let pop_h = if instructions.is_some() { 13 } else { 11 }.min(container.height);
    let rect = container.centered(Constraint::Length(pop_w), Constraint::Length(pop_h));

    frame.render_widget(Clear, rect);
    let bname = st.data.branch_display_name(*branch_id);
    let target_label = if *target == ROOT_EVENT_ID {
        "root (#0)".to_owned()
    } else {
        format!("#{target}")
    };
    let title = format!(" Jump · #{from} → {target_label} ({bname}) ");
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(t.accent)
        .title(title)
        .title_style(t.panel_title)
        .style(Style::new().bg(t.background));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    let mut y = inner.y;
    if y < inner.bottom() {
        let before_label = if anchor.is_parent_turn_step {
            "Before parent turn"
        } else {
            "Before this item"
        };
        let after_label = if anchor.is_parent_turn_step {
            "After parent turn"
        } else if anchor.is_user_turn {
            "After LLM finished"
        } else {
            "After this item"
        };
        let (before_span, after_span) = match boundary {
            JumpBoundary::Before => (
                Span::styled(
                    format!("[{before_label}]"),
                    t.accent.add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!(" {after_label}"), t.tool_dim),
            ),
            JumpBoundary::After => (
                Span::styled(format!("{before_label} "), t.tool_dim),
                Span::styled(
                    format!("[{after_label}]"),
                    t.accent.add_modifier(Modifier::BOLD),
                ),
            ),
        };
        let toggle_line = Line::from(vec![
            Span::styled("← ", t.tool_dim),
            before_span,
            Span::raw("  "),
            after_span,
            Span::styled(" →", t.tool_dim),
        ]);
        frame.render_widget(
            Paragraph::new(toggle_line),
            Rect::new(inner.x, y, inner.width, 1),
        );
        y += 2;
    }

    for (idx, opt) in POPOVER_OPTIONS.iter().enumerate() {
        if y >= inner.bottom() {
            break;
        }
        let is_sel = idx == *selected_option;
        let prefix = if is_sel { "❯ " } else { "  " };
        let style = if is_sel { t.item_selected } else { t.item };
        let row_rect = Rect::new(inner.x, y, inner.width, 1);
        st.popover_option_rects.push(row_rect);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(format!("{prefix}{opt}"), style))),
            row_rect,
        );
        y += 1;
    }

    let mut caret = None;
    if let Some(buf) = instructions
        && y + 1 < inner.bottom()
    {
        y += 1;
        let field_rect = Rect::new(inner.x, y, inner.width, 1);
        caret = render_field(
            frame,
            field_rect,
            vec![Span::styled("Prompt: ", t.accent)],
            buf.value(),
            buf.cursor_byte(),
            t.cursor,
        );
        y += 1;
    }

    if y < inner.bottom() {
        let note_rect = Rect::new(
            inner.x,
            inner.bottom().saturating_sub(1),
            inner.width,
            1,
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                truncate_cols(CONVERSATION_ONLY_NOTE, inner.width as usize),
                t.tool_dim,
            ))),
            note_rect,
        );
    }

    caret
}

fn render_summary_pending(frame: &mut Frame, area: Rect) {
    let t = theme::current();
    let spin = spinner_str(animation_elapsed_ms());
    let lines = vec![
        Line::raw(""),
        Line::from(vec![
            Span::styled(format!("  {spin}"), t.spinner),
            Span::styled("Summarizing abandoned branch…", t.item),
        ]),
        Line::from(Span::styled(
            format!("  {CONVERSATION_ONLY_NOTE}"),
            t.tool_dim,
        )),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_summary_review(
    frame: &mut Frame,
    area: Rect,
    mode: &mut InputMode,
) -> Option<Position> {
    let InputMode::SummaryReview {
        draft,
        editor,
        editing,
        scroll,
    } = mode
    else {
        return None;
    };
    let t = theme::current();
    let [header_area, body_area] =
        Layout::vertical([Constraint::Length(2), Constraint::Min(1)]).areas(area);

    let mode_tag = if *editing {
        "EDITING (Enter save edit · Esc stop)"
    } else {
        "Review branch summary (Enter accept · e edit · r regenerate · Esc cancel)"
    };
    let header_lines = vec![
        Line::from(Span::styled(
            format!("  Branch summary #{} → #{} ({})", draft.from, draft.target, draft.model),
            t.keybind_section,
        )),
        Line::from(Span::styled(format!("  {mode_tag}"), t.accent)),
    ];
    frame.render_widget(Paragraph::new(header_lines), header_area);

    if *editing {
        return render_field(
            frame,
            body_area,
            vec![Span::styled("  ❯ ", t.accent)],
            editor.value(),
            editor.cursor_byte(),
            t.cursor,
        );
    }

    let mut lines: Vec<Line<'static>> = editor
        .value()
        .lines()
        .map(|l| Line::from(Span::styled(format!("  {l}"), t.item)))
        .collect();
    if !draft.files.is_empty() {
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            format!("  Files: {}", draft.files.join(", ")),
            t.tool_path,
        )));
    }
    let total = lines.len() as u16;
    scroll.update_dimensions(total, body_area.height);
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((scroll.offset(), 0)),
        body_area,
    );
    None
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use crossterm::event::{KeyCode, KeyModifiers};
    use maki_storage::id::MakiId;
    use maki_storage::journal::{JournalRecord, JournalWriter, NodeFlags, NodeRole};
    use maki_storage::pack::PayloadRef;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use tempfile::tempdir;
    use test_case::test_case;

    use super::*;
    use crate::components::{buffer_text, key};

    const BASE_NOW_SECS: u64 = 1_770_000_000;
    const BASE_TS_MS: u64 = 1_769_996_400_000;
    const SCALE_TURNS: usize = 10_000;
    const SCALE_COMPACTIONS: usize = 100;
    const SCALE_BRANCHES: usize = 100;

    fn render_screen(nav: &mut TreeNavigator, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal
            .draw(|frame| {
                nav.view(frame, frame.area());
            })
            .unwrap();
        buffer_text(terminal.backend().buffer())
    }

    fn user_node(row: u32, event_id: EventId, parent: Option<u32>, branch: BranchId, text: &str) -> TreeNode {
        TreeNode {
            row,
            event_id,
            parent_row: parent,
            branch_id: branch,
            kind: TreeNodeKind::Message {
                role: NodeRole::User,
                flags: NodeFlags(0),
            },
            timestamp_ms: BASE_TS_MS + event_id * 1_000,
            preview: text.to_owned(),
            files_touched: Vec::new(),
        }
    }

    fn tool_node(row: u32, event_id: EventId, parent: Option<u32>, branch: BranchId, text: &str) -> TreeNode {
        TreeNode {
            row,
            event_id,
            parent_row: parent,
            branch_id: branch,
            kind: TreeNodeKind::Message {
                role: NodeRole::Tool,
                flags: NodeFlags(0),
            },
            timestamp_ms: BASE_TS_MS + event_id * 1_000,
            preview: text.to_owned(),
            files_touched: vec!["src/cache.rs".to_owned()],
        }
    }

    fn compaction_node(row: u32, event_id: EventId, parent: Option<u32>, branch: BranchId) -> TreeNode {
        TreeNode {
            row,
            event_id,
            parent_row: parent,
            branch_id: branch,
            kind: TreeNodeKind::Compaction,
            timestamp_ms: BASE_TS_MS + event_id * 1_000,
            preview: "Compacted context".to_owned(),
            files_touched: Vec::new(),
        }
    }

    fn branch_summary_node(row: u32, event_id: EventId, parent: Option<u32>, branch: BranchId, text: &str) -> TreeNode {
        TreeNode {
            row,
            event_id,
            parent_row: parent,
            branch_id: branch,
            kind: TreeNodeKind::BranchSummary,
            timestamp_ms: BASE_TS_MS + event_id * 1_000,
            preview: text.to_owned(),
            files_touched: vec!["src/store.rs".to_owned()],
        }
    }

    /// Builds a tree with earlier folded turns + compaction, tool call collapse,
    /// labels/bookmarks, a branch summary, and 4 levels of nested branches.
    fn rich_fixture() -> TreeViewData {
        let mut nodes = Vec::new();
        let mut parent = None;
        for i in 1..=14u64 {
            let row = nodes.len() as u32;
            if i == 5 {
                nodes.push(compaction_node(row, i, parent, MAIN_BRANCH_ID));
            } else {
                nodes.push(user_node(row, i, parent, MAIN_BRANCH_ID, &format!("Early turn {i} alpha")));
            }
            parent = Some(row);
        }
        // Turn 15 with 2 tool calls collapsed into one turn row.
        let r15 = nodes.len() as u32;
        nodes.push(user_node(r15, 15, parent, MAIN_BRANCH_ID, "Inspect cache strategy\nsecond line"));
        let r16 = nodes.len() as u32;
        nodes.push(tool_node(r16, 16, Some(r15), MAIN_BRANCH_ID, "read src/cache.rs"));
        let r17 = nodes.len() as u32;
        nodes.push(tool_node(r17, 17, Some(r16), MAIN_BRANCH_ID, "grep cache"));

        // Branch 2 forks off r17 (depth 1).
        let r18 = nodes.len() as u32;
        nodes.push(user_node(r18, 18, Some(r17), MAIN_BRANCH_ID, "Continue on main"));
        let r19 = nodes.len() as u32;
        nodes.push(branch_summary_node(r19, 19, Some(r17), 2, "Carried summary from main"));
        let r20 = nodes.len() as u32;
        nodes.push(user_node(r20, 20, Some(r19), 2, "Try LRU cache"));

        // Depth 2 split at r20 -> branches 2 and 3.
        let r21 = nodes.len() as u32;
        nodes.push(user_node(r21, 21, Some(r20), 2, "LRU benchmark"));
        let r22 = nodes.len() as u32;
        nodes.push(user_node(r22, 22, Some(r20), 3, "Try S3-FIFO cache"));

        // Depth 3 split at r22 -> branches 3 and 4 (exceeds max indent 2 -> drill row).
        let r23 = nodes.len() as u32;
        nodes.push(user_node(r23, 23, Some(r22), 3, "S3-FIFO tuning"));
        let r24 = nodes.len() as u32;
        nodes.push(user_node(r24, 24, Some(r22), 4, "Deep cache-v3 experiment"));

        let branches = vec![
            BranchInfo {
                id: MAIN_BRANCH_ID,
                fork_point_row: None,
                head_row: Some(r18),
                name: Some("main".to_owned()),
            },
            BranchInfo {
                id: 2,
                fork_point_row: Some(r17),
                head_row: Some(r21),
                name: Some("cache-lru".to_owned()),
            },
            BranchInfo {
                id: 3,
                fork_point_row: Some(r20),
                head_row: Some(r23),
                name: Some("cache-fifo".to_owned()),
            },
            BranchInfo {
                id: 4,
                fork_point_row: Some(r22),
                head_row: Some(r24),
                name: Some("cache-v3".to_owned()),
            },
        ];

        let mut labels = Labels::new();
        labels.insert(
            (LabelTarget::Node(15), NODE_LABEL_KEY.to_owned()),
            "Cache strategy".to_owned(),
        );
        labels.insert(
            (LabelTarget::Node(18), BOOKMARK_LABEL_KEY.to_owned()),
            "1".to_owned(),
        );

        TreeViewData::new(nodes, branches, labels, 18, MAIN_BRANCH_ID, BASE_NOW_SECS)
    }

    #[test]
    fn scale_ten_thousand_turns_folds_and_renders_fast_with_capped_indent() {
        let mut nodes = Vec::with_capacity(SCALE_TURNS + SCALE_COMPACTIONS + SCALE_BRANCHES);
        let mut branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: None,
            name: Some("main".to_owned()),
        }];

        let mut main_tip = None;
        let mut next_event = 1u64;
        let compaction_every = SCALE_TURNS / SCALE_COMPACTIONS;
        let branch_every = SCALE_TURNS / SCALE_BRANCHES;
        let mut next_branch_id = 2u32;

        for turn in 0..SCALE_TURNS {
            let row = nodes.len() as u32;
            nodes.push(user_node(
                row,
                next_event,
                main_tip,
                MAIN_BRANCH_ID,
                &format!("Turn {turn} work"),
            ));
            main_tip = Some(row);
            next_event += 1;

            if turn % compaction_every == compaction_every / 2 {
                let comp_row = nodes.len() as u32;
                nodes.push(compaction_node(comp_row, next_event, main_tip, MAIN_BRANCH_ID));
                main_tip = Some(comp_row);
                next_event += 1;
            }

            if turn > 0 && turn % branch_every == 0 && (next_branch_id as usize) <= SCALE_BRANCHES + 1 {
                let b_id = next_branch_id;
                next_branch_id += 1;
                let b_row = nodes.len() as u32;
                nodes.push(user_node(
                    b_row,
                    next_event,
                    main_tip,
                    b_id,
                    &format!("Branch {b_id} tip"),
                ));
                next_event += 1;
                branches.push(BranchInfo {
                    id: b_id,
                    fork_point_row: main_tip,
                    head_row: Some(b_row),
                    name: Some(format!("exp-{b_id}")),
                });
            }
        }
        branches[0].head_row = main_tip;
        let active_cursor = nodes[main_tip.unwrap() as usize].event_id;

        let started = Instant::now();
        let data = TreeViewData::new(nodes, branches, Labels::new(), active_cursor, MAIN_BRANCH_ID, BASE_NOW_SECS);
        let mut nav = TreeNavigator::new();
        nav.open(data);
        let screen = render_screen(&mut nav, 120, 32);
        let elapsed = started.elapsed();

        assert!(
            nav.visible_row_count() < 1_500,
            "10k turns should fold into a compact outline, got {} rows",
            nav.visible_row_count()
        );
        assert!(
            nav.max_visible_indent() <= MAX_BRANCH_INDENT,
            "indentation must stay capped at {MAX_BRANCH_INDENT}"
        );
        assert!(
            elapsed.as_millis() < 500,
            "scale build + render took too long: {elapsed:?}"
        );
        assert!(screen.contains("Earlier history"), "{screen}");
        assert!(screen.contains("compaction"), "{screen}");

        // Switching to All view must NOT eagerly expand 10k nodes.
        nav.handle_key(key(KeyCode::Tab)); // Branches
        nav.handle_key(key(KeyCode::Tab)); // Labels
        nav.handle_key(key(KeyCode::Tab)); // All
        assert_eq!(nav.view_mode(), Some(TreeViewMode::All));
        assert!(
            nav.visible_row_count() < 2_000,
            "All view must keep long runs folded, got {} rows",
            nav.visible_row_count()
        );
    }

    #[test]
    fn views_cycle_via_tab_and_render_distinct_content() {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());
        assert_eq!(nav.view_mode(), Some(TreeViewMode::Turns));

        let turns_screen = render_screen(&mut nav, 110, 30);
        assert!(turns_screen.contains("Earlier history"), "{turns_screen}");
        assert!(turns_screen.contains("2 calls"), "{turns_screen}");
        assert!(turns_screen.contains("↳"), "{turns_screen}");
        assert!(turns_screen.contains("★ Cache strategy"), "{turns_screen}");

        nav.handle_key(key(KeyCode::Tab));
        assert_eq!(nav.view_mode(), Some(TreeViewMode::Branches));
        let branches_screen = render_screen(&mut nav, 110, 30);
        assert!(branches_screen.contains("Split at #"), "{branches_screen}");
        assert!(branches_screen.contains("cache-lru"), "{branches_screen}");

        nav.handle_key(key(KeyCode::Tab));
        assert_eq!(nav.view_mode(), Some(TreeViewMode::Labels));
        let labels_screen = render_screen(&mut nav, 110, 30);
        assert!(labels_screen.contains("Cache strategy"), "{labels_screen}");
        assert!(labels_screen.contains("Branch: main"), "{labels_screen}");

        nav.handle_key(key(KeyCode::Tab));
        assert_eq!(nav.view_mode(), Some(TreeViewMode::All));
        let all_screen = render_screen(&mut nav, 110, 30);
        assert!(all_screen.contains("[tool]"), "{all_screen}");

        nav.handle_key(key(KeyCode::Tab));
        assert_eq!(nav.view_mode(), Some(TreeViewMode::Turns));
    }

    #[test]
    fn fold_unfold_and_deep_breadcrumb_drill_and_climb() {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());
        assert!(nav.max_visible_indent() <= MAX_BRANCH_INDENT);

        // Select the folded earlier-history row at top and expand it.
        nav.handle_key(key(KeyCode::Home));
        let before_count = nav.visible_row_count();
        nav.handle_key(key(KeyCode::Right));
        assert!(
            nav.visible_row_count() > before_count,
            "unfolding earlier history should reveal turns"
        );

        // Find the deep drill row and drill in, then climb back with Left.
        let deep_idx = nav
            .state
            .as_ref()
            .unwrap()
            .rows
            .iter()
            .position(|r| matches!(r.kind, DisplayRowKind::DeepBranch { .. }))
            .expect("depth > 2 branch should render as a drillable row");
        nav.state.as_mut().unwrap().selected = deep_idx;
        let crumb_before = nav.breadcrumb_text();
        nav.handle_key(key(KeyCode::Right));
        let crumb_after = nav.breadcrumb_text();
        assert_ne!(crumb_before, crumb_after);
        assert!(crumb_after.contains("#22"), "{crumb_after}");

        // Climb back cleanly.
        nav.handle_key(key(KeyCode::Left));
        assert_eq!(nav.breadcrumb_text(), crumb_before);
    }

    #[test]
    fn slash_search_finds_folded_node_and_esc_restores_folds() {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());
        let initial_rows = nav.visible_row_count();
        let initial_sel = nav.selected_event_id();

        nav.handle_key(key(KeyCode::Char('/')));
        for ch in "turn 3".chars() {
            nav.handle_key(key(KeyCode::Char(ch)));
        }
        assert_eq!(nav.selected_event_id(), Some(3));
        let screen = render_screen(&mut nav, 110, 28);
        assert!(screen.contains("#3"), "{screen}");
        assert!(screen.contains("Early turn 3"), "{screen}");

        // Esc restores prior folds and selection.
        nav.handle_key(key(KeyCode::Esc));
        assert_eq!(nav.visible_row_count(), initial_rows);
        assert_eq!(nav.selected_event_id(), initial_sel);

        // Searching again and pressing Enter reveals the folded node.
        nav.handle_key(key(KeyCode::Char('/')));
        for ch in "turn 3".chars() {
            nav.handle_key(key(KeyCode::Char(ch)));
        }
        nav.handle_key(key(KeyCode::Enter));
        assert_eq!(nav.selected_event_id(), Some(3));
        assert!(nav.visible_row_count() > initial_rows);
    }

    #[test]
    fn inline_label_editor_and_bookmark_toggle_emit_actions() {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());

        // Toggle bookmark off on active cursor #18 (initially bookmarked).
        let act = nav.handle_key(key(KeyCode::Char('b')));
        assert_eq!(act, TreeNavAction::ToggleBookmark { target: 18 });

        // Open label editor on #18, type label, press Enter.
        nav.handle_key(key(KeyCode::Char('l')));
        for ch in "ship-it".chars() {
            nav.handle_key(key(KeyCode::Char(ch)));
        }
        let act = nav.handle_key(key(KeyCode::Enter));
        assert_eq!(
            act,
            TreeNavAction::SetLabel {
                target: LabelTarget::Node(18),
                key: NODE_LABEL_KEY.to_owned(),
                value: Some("ship-it".to_owned()),
            }
        );

        // Re-opening label editor prefills the existing label.
        nav.handle_key(key(KeyCode::Char('l')));
        let screen = render_screen(&mut nav, 100, 26);
        assert!(screen.contains("ship-it"), "{screen}");
        nav.handle_key(key(KeyCode::Esc));
    }

    #[test]
    fn enter_popover_jump_clean_and_summary_review_flow() {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());

        // Enter opens popover showing the explicit conversation-only note.
        assert_eq!(nav.handle_key(key(KeyCode::Enter)), TreeNavAction::Consumed);
        let popover_screen = render_screen(&mut nav, 110, 28);
        assert!(popover_screen.contains(CONVERSATION_ONLY_NOTE), "{popover_screen}");
        assert!(popover_screen.contains("Jump clean"), "{popover_screen}");

        // Second Enter executes JumpClean immediately.
        let act = nav.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            act,
            TreeNavAction::JumpClean {
                target: 18,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: None,
            }
        ));
        assert!(!nav.is_open());

        // Reopen and test Jump + summary -> SummaryPending -> SummaryReview -> Edit -> Accept.
        nav.open(rich_fixture());
        nav.handle_key(key(KeyCode::Enter)); // open popover
        nav.handle_key(key(KeyCode::Down)); // option 2: Jump + summary
        let req = nav.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            req,
            TreeNavAction::RequestBranchSummary {
                instructions: None,
                ..
            }
        ));
        assert_eq!(nav.cadence(), Cadence::SPINNER);

        // Feed generated draft -> enters SummaryReview.
        nav.set_summary_draft(BranchSummaryDraft {
            from: 18,
            target: 18,
            branch_id: MAIN_BRANCH_ID,
            lca: Some(18),
            summary: "Initial summary".to_owned(),
            files: vec!["src/cache.rs".to_owned()],
            model: "test-model".to_owned(),
            instructions: None,
            restore_prompt_from: None,
        });
        assert_eq!(nav.cadence(), Cadence::IDLE);
        let review_screen = render_screen(&mut nav, 110, 28);
        assert!(review_screen.contains("Initial summary"), "{review_screen}");

        // Edit draft inline, save edit, then accept.
        nav.handle_key(key(KeyCode::Char('e')));
        nav.handle_key(key(KeyCode::Char('!')));
        nav.handle_key(key(KeyCode::Enter)); // save edit
        let accept = nav.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            accept,
            TreeNavAction::AcceptBranchSummary(draft) if draft.summary == "Initial summary!"
        ));
        // Navigator stays open in SummaryReview until checkout completes (so
        // incompatible-task confirmation can re-confirm the reviewed draft).
        assert!(nav.is_open());
    }

    #[test]
    fn popover_summarize_with_instructions_and_ctrl_f_fork() {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());

        // Popover option 3: custom instructions.
        nav.handle_key(key(KeyCode::Enter));
        nav.handle_key(key(KeyCode::Char('3')));
        for ch in "focus on cache".chars() {
            nav.handle_key(key(KeyCode::Char(ch)));
        }
        let act = nav.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            act,
            TreeNavAction::RequestBranchSummary {
                instructions: Some(ref s),
                ..
            } if s == "focus on cache"
        ));

        // Esc cancels pending summary.
        assert_eq!(
            nav.handle_key(key(KeyCode::Esc)),
            TreeNavAction::CancelBranchSummary
        );

        // Ctrl+F forks directly.
        let fork_act = nav.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
        assert!(matches!(
            fork_act,
            TreeNavAction::Fork {
                target: 18,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: None,
            }
        ));
        assert!(!nav.is_open());
    }

    #[test_case(70, 22 ; "narrow_outline_only")]
    #[test_case(84, 24 ; "stacked_medium")]
    #[test_case(110, 28 ; "wide_split")]
    fn responsive_layouts_and_space_full_preview_render_cleanly(width: u16, height: u16) {
        let mut nav = TreeNavigator::new();
        nav.open(rich_fixture());
        nav.set_preview(PreviewContent {
            target: PreviewTarget::Turn { start: 18, tip: 18 },
            event_id: 18,
            header: "#18 · user · main".to_owned(),
            lines: vec!["Detailed preview line".to_owned()],
            files: vec!["src/cache.rs".to_owned()],
        });

        let screen = render_screen(&mut nav, width, height);
        assert!(screen.contains("Tree"), "{screen}");
        if width >= WIDE_BREAKPOINT {
            assert!(screen.contains("Detailed preview line"), "{screen}");
        }

        // Space toggles full-height preview even on narrow 70-col terminals.
        nav.handle_key(key(KeyCode::Char(' ')));
        let preview_screen = render_screen(&mut nav, width, height);
        assert!(preview_screen.contains("Detailed preview line"), "{preview_screen}");
        nav.handle_key(key(KeyCode::Char(' ')));
    }

    #[test]
    fn builds_from_real_storage_tree_index() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let journal = dir.path().join(format!("{id}.jsonl"));
        let idx = dir.path().join(format!("{id}.idx"));
        let mut writer = JournalWriter::open_or_recover(
            dir.path(),
            id,
            "/tmp/project",
            "test-model",
            BASE_NOW_SECS,
        )
        .unwrap();
        let mut tx = writer.begin_tx();
        tx.append(JournalRecord::Message {
            id: 1,
            parent_id: 0,
            branch_id: MAIN_BRANCH_ID,
            ts: BASE_TS_MS,
            role: NodeRole::User,
            flags: NodeFlags(0),
            frame_id: 0,
            preview: "Hello tree".into(),
            payload: PayloadRef::Inline(b"{\"text\":\"Hello tree\"}".to_vec()),
            files: vec![],
            tools: vec![],
        })
        .unwrap();
        tx.commit().unwrap();

        let tree_index = TreeIndex::build_from_journal(&journal, &idx).unwrap();
        let data = TreeViewData::from_tree_index(&tree_index, 1, MAIN_BRANCH_ID, BASE_NOW_SECS);
        let mut nav = TreeNavigator::new();
        nav.open(data);
        let screen = render_screen(&mut nav, 100, 24);
        assert!(screen.contains("Hello tree"), "{screen}");
    }

    #[test]
    fn p1_3_collapsed_turn_uses_tip_for_checkout_fork_lca_and_expands_interior_hit() {
        // Turn 1: User (#1) -> Tool (#2) -> Assistant (#3); Turn 2: User (#4) -> Assistant (#5)
        let nodes = vec![
            TreeNode {
                row: 0,
                event_id: 1,
                parent_row: None,
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: BASE_TS_MS,
                preview: "First user prompt".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 1,
                event_id: 2,
                parent_row: Some(0),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Tool,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: BASE_TS_MS + 1000,
                preview: "deep search hit inside tool".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 2,
                event_id: 3,
                parent_row: Some(1),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: BASE_TS_MS + 2000,
                preview: "First assistant answer".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 3,
                event_id: 4,
                parent_row: Some(2),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: BASE_TS_MS + 3000,
                preview: "Second prompt".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 4,
                event_id: 5,
                parent_row: Some(3),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: BASE_TS_MS + 4000,
                preview: "Second answer".into(),
                files_touched: vec![],
            },
        ];
        let branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: Some(4),
            name: None,
        }];
        let data = TreeViewData::new(nodes, branches, Labels::new(), 5, MAIN_BRANCH_ID, BASE_NOW_SECS);

        // In Turns view, selecting Turn 1 (display #1, tip #3) targets #3 for checkout & fork.
        let mut nav = TreeNavigator::new();
        nav.open(data.clone());
        nav.handle_key(key(KeyCode::Up)); // Move from Turn 2 to Turn 1
        assert_eq!(nav.selected_event_id(), Some(1)); // Display shows opening prompt #1
        // Enter -> Enter (Jump clean) MUST target the completed turn tip #3, NOT #1!
        assert_eq!(nav.handle_key(key(KeyCode::Enter)), TreeNavAction::Consumed);
        assert_eq!(
            nav.handle_key(key(KeyCode::Enter)),
            TreeNavAction::JumpClean {
                target: 3,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: None,
            }
        );

        // Opening directly at an interior search hit (#2 inside Turn 1) MUST expand to
        // All view, select #2 directly, and request preview for #2 (not #1).
        let mut hit_nav = TreeNavigator::new();
        let req = hit_nav.open_at(data, 2);
        assert_eq!(hit_nav.view_mode(), Some(TreeViewMode::All));
        assert_eq!(hit_nav.selected_event_id(), Some(2));
        assert_eq!(req, Some(PreviewTarget::Node(2)));
    }

    #[test]
    fn p1_4_open_at_and_open_read_only_emit_initial_preview_without_suppression() {
        let data = rich_fixture();
        // Active cursor in rich_fixture is #18; opening at #18 directly must STILL
        // emit `Some(Turn { start: 18, tip: 18 })` (not suppress it after an internal `open()` pre-mark!).
        let mut nav_at = TreeNavigator::new();
        assert_eq!(
            nav_at.open_at(data.clone(), 18),
            Some(PreviewTarget::Turn { start: 18, tip: 18 })
        );

        let mut nav_ro = TreeNavigator::new();
        assert_eq!(
            nav_ro.open_read_only(data, Some(18), true),
            Some(PreviewTarget::Turn { start: 18, tip: 18 })
        );
        assert!(nav_ro.is_read_only());
    }

    #[test]
    fn retroactive_v3_reclassification_collapses_tool_and_system_nodes_into_user_turn() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = JournalWriter::open_or_recover(
            dir.path(),
            id,
            "/tmp/project",
            "test-model",
            BASE_NOW_SECS,
        )
        .unwrap();
        let mut tx = writer.begin_tx();

        let p_user = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "user",
                    "content": [{"type": "text", "text": "did we smoke it?"}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        let p_asst1 = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        let p_tool_inline = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "## bash ok\ndetails"}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        let p_sys = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "user",
                    "kind": "context_update",
                    "facts": {},
                    "content": [{"type": "text", "text": "model switched"}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        let p_asst2 = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t2", "name": "read", "input": {}}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        let big_output = format!(
            "## read output\n{}",
            "a".repeat(maki_storage::pack::PACK_INLINE_THRESHOLD + 256)
        );
        let p_tool_packed = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t2", "content": big_output}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        let p_final_asst = tx
            .write_payload(
                serde_json::to_vec(&serde_json::json!({
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Yes, smoked."}]
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();

        // Write legacy v4 records where tool results and context_update were stored as `NodeRole::User`.
        for (ev, parent, role, preview, payload, tools) in [
            (1, 0, NodeRole::User, "did we smoke it?", p_user, vec![]),
            (2, 1, NodeRole::Assistant, "", p_asst1, vec!["bash".into()]),
            (3, 2, NodeRole::User, "", p_tool_inline, vec![]),
            (4, 3, NodeRole::User, "model switched", p_sys, vec![]),
            (5, 4, NodeRole::Assistant, "", p_asst2, vec!["read".into()]),
            (6, 5, NodeRole::User, "", p_tool_packed, vec![]),
            (7, 6, NodeRole::Assistant, "Yes, smoked.", p_final_asst, vec![]),
        ] {
            tx.append(JournalRecord::Message {
                id: ev,
                parent_id: parent,
                branch_id: MAIN_BRANCH_ID,
                ts: BASE_TS_MS + ev * 1000,
                role,
                flags: NodeFlags::default(),
                frame_id: 0,
                preview: preview.into(),
                payload,
                files: vec![],
                tools,
            })
            .unwrap();
        }
        let info = tx.commit().unwrap();

        let (tree_index, _) = TreeIndex::open_or_build_fast(dir.path(), id, true).unwrap();
        let data = TreeViewData::from_tree_index(
            &tree_index,
            info.active_cursor,
            MAIN_BRANCH_ID,
            BASE_NOW_SECS,
        );
        let mut nav = TreeNavigator::new();
        nav.open(data);

        // Turns view: everything collapses into ONE user turn row with `· 2 calls` and no `#3 (user)` leaks.
        let turns_screen = render_screen(&mut nav, 120, 20);
        assert!(turns_screen.contains("did we smoke it?"), "{turns_screen}");
        assert!(turns_screen.contains("2 calls"), "{turns_screen}");
        assert!(!turns_screen.contains("#3 (user)"), "{turns_screen}");
        assert!(!turns_screen.contains("#6 (user)"), "{turns_screen}");
        assert!(!turns_screen.contains("model switched"), "{turns_screen}");

        // Switch to All view (Turns -> Branches -> Labels -> All): every node shows its true role and meaningful preview.
        nav.handle_key(key(KeyCode::Tab));
        nav.handle_key(key(KeyCode::Tab));
        nav.handle_key(key(KeyCode::Tab));
        assert_eq!(nav.view_mode(), Some(TreeViewMode::All));
        let all_screen = render_screen(&mut nav, 120, 20);
        assert!(all_screen.contains("[user]") && all_screen.contains("did we smoke it?"), "{all_screen}");
        assert!(all_screen.contains("[asst]") && all_screen.contains("bash"), "{all_screen}");
        assert!(all_screen.contains("[tool]") && all_screen.contains("## bash ok"), "{all_screen}");
        assert!(all_screen.contains("[sys]") && all_screen.contains("model switched"), "{all_screen}");
        assert!(all_screen.contains("## read output"), "{all_screen}");
        assert!(all_screen.contains("Yes, smoked."), "{all_screen}");
    }

    fn asst_node(
        row: u32,
        event_id: EventId,
        parent: Option<u32>,
        branch: BranchId,
        text: &str,
    ) -> TreeNode {
        TreeNode {
            row,
            event_id,
            parent_row: parent,
            branch_id: branch,
            kind: TreeNodeKind::Message {
                role: NodeRole::Assistant,
                flags: NodeFlags(0),
            },
            timestamp_ms: BASE_TS_MS + event_id * 1_000,
            preview: text.to_owned(),
            files_touched: Vec::new(),
        }
    }

    fn sys_node(
        row: u32,
        event_id: EventId,
        parent: Option<u32>,
        branch: BranchId,
        text: &str,
    ) -> TreeNode {
        TreeNode {
            row,
            event_id,
            parent_row: parent,
            branch_id: branch,
            kind: TreeNodeKind::Message {
                role: NodeRole::System,
                flags: NodeFlags(0),
            },
            timestamp_ms: BASE_TS_MS + event_id * 1_000,
            preview: text.to_owned(),
            files_touched: Vec::new(),
        }
    }

    #[test]
    fn inline_turn_expansion_shows_steps_and_left_collapses_from_child_or_header() {
        let nodes = vec![
            user_node(0, 1, None, MAIN_BRANCH_ID, "Refactor parser"),
            asst_node(1, 2, Some(0), MAIN_BRANCH_ID, "read"),
            tool_node(2, 3, Some(1), MAIN_BRANCH_ID, "## read src/parser.rs"),
            sys_node(3, 4, Some(2), MAIN_BRANCH_ID, ""),
            asst_node(4, 5, Some(3), MAIN_BRANCH_ID, "Parser refactored."),
            user_node(5, 6, Some(4), MAIN_BRANCH_ID, "Follow up"),
        ];
        let branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: Some(5),
            name: None,
        }];
        let data = TreeViewData::new(nodes, branches, Labels::new(), 6, MAIN_BRANCH_ID, BASE_NOW_SECS);
        let mut nav = TreeNavigator::new();
        let init_req = nav.open(data);
        assert_eq!(init_req, Some(PreviewTarget::Turn { start: 6, tip: 6 }));

        // Move up to Turn #1 (which has internal steps #2, #3, #5; empty system #4 omitted).
        let req = nav.handle_key(key(KeyCode::Up));
        assert_eq!(
            req,
            TreeNavAction::RequestPreview(PreviewTarget::Turn { start: 1, tip: 5 })
        );
        let collapsed_screen = render_screen(&mut nav, 110, 20);
        assert!(collapsed_screen.contains("▸ Refactor parser"), "{collapsed_screen}");
        assert!(!collapsed_screen.contains("Parser refactored."), "{collapsed_screen}");

        // Pressing `→` expands inline right inside Turns view.
        nav.handle_key(key(KeyCode::Right));
        assert_eq!(nav.view_mode(), Some(TreeViewMode::Turns));
        assert_eq!(nav.selected_event_id(), Some(1));
        let expanded_screen = render_screen(&mut nav, 110, 20);
        assert!(expanded_screen.contains("▾ Refactor parser"), "{expanded_screen}");
        assert!(expanded_screen.contains("#2 [asst]"), "{expanded_screen}");
        assert!(expanded_screen.contains("#3 [tool]"), "{expanded_screen}");
        assert!(expanded_screen.contains("#5 [asst]"), "{expanded_screen}");
        assert!(!expanded_screen.contains("#4 [sys]"), "{expanded_screen}");

        // Moving down to an expanded child selects it with `PreviewTarget::Node(2)`.
        let child_req = nav.handle_key(key(KeyCode::Down));
        assert_eq!(nav.selected_event_id(), Some(2));
        assert_eq!(child_req, TreeNavAction::RequestPreview(PreviewTarget::Node(2)));

        // Pressing `←` on ANY expanded child collapses its parent turn and reselects the turn header!
        nav.handle_key(key(KeyCode::Left));
        assert_eq!(nav.selected_event_id(), Some(1));
        let recollapsed = render_screen(&mut nav, 110, 20);
        assert!(recollapsed.contains("▸ Refactor parser"), "{recollapsed}");
        assert!(!recollapsed.contains("#2 [asst]"), "{recollapsed}");

        // Expand again and collapse directly from the expanded Turn header with `←`.
        nav.handle_key(key(KeyCode::Right));
        assert!(render_screen(&mut nav, 110, 20).contains("▾ Refactor parser"));
        nav.handle_key(key(KeyCode::Left));
        assert_eq!(nav.selected_event_id(), Some(1));
        assert!(render_screen(&mut nav, 110, 20).contains("▸ Refactor parser"));
    }

    #[test]
    fn compaction_folds_synthetic_summary_pair_preserves_continuation_and_standalone_prompt() {
        let nodes = vec![
            user_node(0, 1, None, MAIN_BRANCH_ID, "Start work"),
            asst_node(1, 2, Some(0), MAIN_BRANCH_ID, "Working"),
            compaction_node(2, 3, Some(1), MAIN_BRANCH_ID),
            user_node(3, 4, Some(2), MAIN_BRANCH_ID, COMPACTION_SUMMARY_QUESTION),
            asst_node(4, 5, Some(3), MAIN_BRANCH_ID, "Summary of prior work"),
            // Post-compaction continuation (e.g. CONTINUE_AFTER_COMPACT + tool + reply)
            sys_node(5, 6, Some(4), MAIN_BRANCH_ID, "Continue executing immediately"),
            tool_node(6, 7, Some(5), MAIN_BRANCH_ID, "## bash ok"),
            asst_node(7, 8, Some(6), MAIN_BRANCH_ID, "Continued and finished"),
            // Standalone user prompt with the exact same text (no immediately preceding Compaction!)
            user_node(8, 9, Some(7), MAIN_BRANCH_ID, COMPACTION_SUMMARY_QUESTION),
            asst_node(9, 10, Some(8), MAIN_BRANCH_ID, "Here is a recap"),
        ];
        let branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: Some(9),
            name: None,
        }];
        let data = TreeViewData::new(nodes, branches, Labels::new(), 10, MAIN_BRANCH_ID, BASE_NOW_SECS);
        let mut nav = TreeNavigator::new();
        nav.open(data);

        let turns_screen = render_screen(&mut nav, 120, 24);
        // Compaction milestone renders cleanly with folded Q/A pair.
        assert!(
            turns_screen.contains('⚡') && turns_screen.contains("Compacted"),
            "{turns_screen}"
        );
        // Post-compaction continuation work is preserved as an expandable row, NEVER swallowed!
        assert!(
            turns_screen.contains("Continued after compaction") && turns_screen.contains("1 calls"),
            "{turns_screen}"
        );
        // Standalone user prompt `"What did we do so far?"` is NOT suppressed!
        assert!(
            turns_screen.contains(COMPACTION_SUMMARY_QUESTION),
            "{turns_screen}"
        );

        // Navigating to the compaction milestone requests `PreviewTarget::Compaction { id: 3, summary_id: Some(5) }`.
        // Currently on Turn #9 -> Up lands on continuation (#6..#8) -> Up lands on Compaction (#3).
        let cont_req = nav.handle_key(key(KeyCode::Up));
        assert_eq!(nav.selected_event_id(), Some(6));
        assert_eq!(
            cont_req,
            TreeNavAction::RequestPreview(PreviewTarget::Turn { start: 6, tip: 8 })
        );
        let comp_req = nav.handle_key(key(KeyCode::Up));
        assert_eq!(nav.selected_event_id(), Some(3));
        assert_eq!(
            comp_req,
            TreeNavAction::RequestPreview(PreviewTarget::Compaction {
                id: 3,
                summary_id: Some(5),
            })
        );

        // Jumping on compaction milestone targets the milestone's own event_id (#3), NOT #5.
        nav.handle_key(key(KeyCode::Enter));
        let act = nav.handle_key(key(KeyCode::Enter));
        assert_eq!(
            act,
            TreeNavAction::JumpClean {
                target: 3,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: None,
            }
        );

        // Reopen and switch to All view: raw #4 and #5 remain visible.
        let mut all_nav = TreeNavigator::new();
        all_nav.open(TreeViewData::new(
            vec![
                compaction_node(0, 3, None, MAIN_BRANCH_ID),
                user_node(1, 4, Some(0), MAIN_BRANCH_ID, COMPACTION_SUMMARY_QUESTION),
                asst_node(2, 5, Some(1), MAIN_BRANCH_ID, "Summary of prior work"),
            ],
            vec![BranchInfo {
                id: MAIN_BRANCH_ID,
                fork_point_row: None,
                head_row: Some(2),
                name: None,
            }],
            Labels::new(),
            5,
            MAIN_BRANCH_ID,
            BASE_NOW_SECS,
        ));
        all_nav.handle_key(key(KeyCode::Tab));
        all_nav.handle_key(key(KeyCode::Tab));
        all_nav.handle_key(key(KeyCode::Tab));
        let all_screen = render_screen(&mut all_nav, 120, 20);
        assert!(all_screen.contains("#3 [compaction]"), "{all_screen}");
        assert!(all_screen.contains("#4 [user]"), "{all_screen}");
        assert!(all_screen.contains("#5 [asst]"), "{all_screen}");
    }

    #[test]
    fn popover_before_after_toggle_recomputes_target_lca_and_restore_prompt() {
        let nodes = vec![
            user_node(0, 1, None, MAIN_BRANCH_ID, "First prompt"),
            asst_node(1, 2, Some(0), MAIN_BRANCH_ID, "First reply"),
            user_node(2, 3, Some(1), MAIN_BRANCH_ID, "Second prompt"),
            asst_node(3, 4, Some(2), MAIN_BRANCH_ID, "Second reply"),
            user_node(4, 5, Some(3), MAIN_BRANCH_ID, "Third prompt"),
            asst_node(5, 6, Some(4), MAIN_BRANCH_ID, "Third reply"),
        ];
        let branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: Some(5),
            name: None,
        }];
        let data = TreeViewData::new(nodes, branches, Labels::new(), 6, MAIN_BRANCH_ID, BASE_NOW_SECS);

        // Select Turn 2 (#3..#4), open popover -> defaults to After (#4).
        let mut nav = TreeNavigator::new();
        nav.open(data.clone());
        nav.handle_key(key(KeyCode::Up));
        assert_eq!(nav.selected_event_id(), Some(3));
        nav.handle_key(key(KeyCode::Enter));
        let after_screen = render_screen(&mut nav, 110, 28);
        assert!(after_screen.contains("[After LLM finished]"), "{after_screen}");
        assert!(after_screen.contains("#6 → #4"), "{after_screen}");

        // Press `←` to toggle to Before -> target becomes parent of #3 (#2), restore_prompt_from = Some(3).
        nav.handle_key(key(KeyCode::Left));
        let before_screen = render_screen(&mut nav, 110, 28);
        assert!(before_screen.contains("[Before this item]"), "{before_screen}");
        assert!(before_screen.contains("#6 → #2"), "{before_screen}");

        // Option 1 (Jump clean) emits target = 2, restore_prompt_from = Some(3).
        let jump_before = nav.handle_key(key(KeyCode::Char('1')));
        assert_eq!(
            jump_before,
            TreeNavAction::JumpClean {
                target: 2,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: Some(3),
            }
        );

        // Option 2 (Jump + summary) on Before propagates lca = Some(2) and restore_prompt_from = Some(3).
        nav.open(data.clone());
        nav.handle_key(key(KeyCode::Up));
        nav.handle_key(key(KeyCode::Enter));
        nav.handle_key(key(KeyCode::Char('h')));
        let summary_before = nav.handle_key(key(KeyCode::Char('2')));
        assert_eq!(
            summary_before,
            TreeNavAction::RequestBranchSummary {
                from: 6,
                target: 2,
                lca: Some(2),
                instructions: None,
                restore_prompt_from: Some(3),
            }
        );

        // Option 4 (Fork) on Before propagates target = 2, restore_prompt_from = Some(3).
        nav.open(data.clone());
        nav.handle_key(key(KeyCode::Up));
        nav.handle_key(key(KeyCode::Enter));
        nav.handle_key(key(KeyCode::Char('l'))); // toggles After -> Before
        let fork_before = nav.handle_key(key(KeyCode::Char('4')));
        assert_eq!(
            fork_before,
            TreeNavAction::Fork {
                target: 2,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: Some(3),
            }
        );

        // Before on the VERY FIRST turn (#1..#2) targets ROOT_EVENT_ID = 0, lca = None, restore_prompt_from = Some(1).
        nav.open(data);
        nav.handle_key(key(KeyCode::Home));
        assert_eq!(nav.selected_event_id(), Some(1));
        nav.handle_key(key(KeyCode::Enter));
        nav.handle_key(key(KeyCode::Left));
        let root_screen = render_screen(&mut nav, 110, 28);
        assert!(root_screen.contains("root (#0)"), "{root_screen}");
        let jump_root = nav.handle_key(key(KeyCode::Enter));
        assert_eq!(
            jump_root,
            TreeNavAction::JumpClean {
                target: ROOT_EVENT_ID,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: Some(1),
            }
        );
    }

    fn linear_turns_with_steps_fixture(turn_count: usize) -> TreeViewData {
        let mut nodes = Vec::with_capacity(turn_count * 2);
        let mut parent = None;
        let mut next_event = 1u64;
        for turn in 1..=turn_count {
            let user_row = nodes.len() as u32;
            nodes.push(user_node(
                user_row,
                next_event,
                parent,
                MAIN_BRANCH_ID,
                &format!("Prompt for turn {turn}"),
            ));
            next_event += 1;
            let asst_row = nodes.len() as u32;
            nodes.push(asst_node(
                asst_row,
                next_event,
                Some(user_row),
                MAIN_BRANCH_ID,
                &format!("Reply for turn {turn}"),
            ));
            next_event += 1;
            parent = Some(asst_row);
        }
        let active_cursor = nodes.last().unwrap().event_id;
        let branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: parent,
            name: Some("main".to_owned()),
        }];
        TreeViewData::new(
            nodes,
            branches,
            Labels::new(),
            active_cursor,
            MAIN_BRANCH_ID,
            BASE_NOW_SECS,
        )
    }

    fn fold_range_count(nav: &TreeNavigator) -> usize {
        nav.state
            .as_ref()
            .unwrap()
            .rows
            .iter()
            .filter(|r| matches!(r.kind, DisplayRowKind::FoldRange { .. }))
            .count()
    }

    #[test]
    fn expanding_turn_inside_expanded_earlier_history_does_not_refold_siblings() {
        const TOTAL_TURNS: usize = ACTIVE_NEIGHBORHOOD + FOLD_MIN_TURNS * 3;
        const TARGET_TURN: usize = FOLD_MIN_TURNS + 2;
        const TARGET_USER_EVENT: EventId = (TARGET_TURN as u64 - 1) * 2 + 1;
        const TARGET_ASST_EVENT: EventId = TARGET_USER_EVENT + 1;

        let mut nav = TreeNavigator::new();
        nav.open(linear_turns_with_steps_fixture(TOTAL_TURNS));
        assert_eq!(fold_range_count(&nav), 1);

        // Expand the earlier-history fold range.
        nav.handle_key(key(KeyCode::Home));
        nav.handle_key(key(KeyCode::Right));
        assert_eq!(fold_range_count(&nav), 0);
        let expanded_rows = nav.visible_row_count();

        // Navigate to a turn deep inside the expanded range (>= FOLD_MIN_TURNS siblings on each side).
        for _ in 1..TARGET_TURN {
            nav.handle_key(key(KeyCode::Down));
        }
        assert_eq!(nav.selected_event_id(), Some(TARGET_USER_EVENT));

        // Expanding this turn inline must keep all siblings expanded (no split/refold).
        nav.handle_key(key(KeyCode::Right));
        assert_eq!(fold_range_count(&nav), 0);
        assert_eq!(nav.selected_event_id(), Some(TARGET_USER_EVENT));
        assert_eq!(nav.visible_row_count(), expanded_rows + 1);
        let rows = &nav.state.as_ref().unwrap().rows;
        assert!(rows.iter().any(|r| r.event_id() == Some(1)));
        assert!(rows.iter().any(|r| r.event_id() == Some(TARGET_ASST_EVENT)));
        assert!(
            rows.iter()
                .any(|r| r.event_id() == Some(((FOLD_MIN_TURNS * 3 - 1) * 2 + 1) as u64))
        );

        // Collapsing with `←` from the inline child collapses only that turn, not the range.
        nav.handle_key(key(KeyCode::Down));
        assert_eq!(nav.selected_event_id(), Some(TARGET_ASST_EVENT));
        nav.handle_key(key(KeyCode::Left));
        assert_eq!(fold_range_count(&nav), 0);
        assert_eq!(nav.selected_event_id(), Some(TARGET_USER_EVENT));
        assert_eq!(nav.visible_row_count(), expanded_rows);

        // Re-expand and collapse directly from the turn header with `←`.
        nav.handle_key(key(KeyCode::Right));
        assert_eq!(nav.visible_row_count(), expanded_rows + 1);
        nav.handle_key(key(KeyCode::Left));
        assert_eq!(fold_range_count(&nav), 0);
        assert_eq!(nav.selected_event_id(), Some(TARGET_USER_EVENT));
        assert_eq!(nav.visible_row_count(), expanded_rows);
    }

    #[test]
    fn labeling_turn_inside_expanded_earlier_history_does_not_refold_siblings() {
        const TOTAL_TURNS: usize = ACTIVE_NEIGHBORHOOD + FOLD_MIN_TURNS * 3;
        const TARGET_TURN: usize = FOLD_MIN_TURNS + 2;
        const TARGET_USER_EVENT: EventId = (TARGET_TURN as u64 - 1) * 2 + 1;
        const LABEL_TEXT: &str = "checkpoint";

        let mut nav = TreeNavigator::new();
        nav.open(linear_turns_with_steps_fixture(TOTAL_TURNS));
        assert_eq!(fold_range_count(&nav), 1);

        // Expand the earlier-history fold range.
        nav.handle_key(key(KeyCode::Home));
        nav.handle_key(key(KeyCode::Right));
        assert_eq!(fold_range_count(&nav), 0);
        let expanded_rows = nav.visible_row_count();

        // Select a turn in the middle of the expanded range and add a label.
        for _ in 1..TARGET_TURN {
            nav.handle_key(key(KeyCode::Down));
        }
        assert_eq!(nav.selected_event_id(), Some(TARGET_USER_EVENT));

        nav.handle_key(key(KeyCode::Char('l')));
        for ch in LABEL_TEXT.chars() {
            nav.handle_key(key(KeyCode::Char(ch)));
        }
        let act = nav.handle_key(key(KeyCode::Enter));
        assert_eq!(
            act,
            TreeNavAction::SetLabel {
                target: LabelTarget::Node(TARGET_USER_EVENT),
                key: NODE_LABEL_KEY.to_owned(),
                value: Some(LABEL_TEXT.to_owned()),
            }
        );
        assert_eq!(fold_range_count(&nav), 0);
        assert_eq!(nav.visible_row_count(), expanded_rows);
        assert_eq!(nav.selected_event_id(), Some(TARGET_USER_EVENT));

        // Bookmarking a sibling turn inside the expanded range must also keep everything unfolded.
        nav.handle_key(key(KeyCode::Up));
        let bm_ev = nav.selected_event_id().unwrap();
        let bm_act = nav.handle_key(key(KeyCode::Char('b')));
        assert_eq!(bm_act, TreeNavAction::ToggleBookmark { target: bm_ev });
        assert_eq!(fold_range_count(&nav), 0);
        assert_eq!(nav.visible_row_count(), expanded_rows);
        assert_eq!(nav.selected_event_id(), Some(bm_ev));
    }

    #[test]
    fn tree_navigator_shows_subagent_badge_wakeup_without_prompt_restore_and_readonly_subagent_steps() {
        let nodes = vec![
            TreeNode {
                row: 0,
                event_id: 1,
                parent_row: None,
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: 1000,
                preview: "Run investigation".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 1,
                event_id: 2,
                parent_row: Some(0),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags(NodeFlags::FLAG_IS_BATCH | NodeFlags::FLAG_HAS_SUBAGENT),
                },
                timestamp_ms: 1001,
                preview: "batch(bash, task ×2)".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 2,
                event_id: 3,
                parent_row: Some(1),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Tool,
                    flags: NodeFlags(NodeFlags::FLAG_IS_BATCH),
                },
                timestamp_ms: 1002,
                preview: "batch results: bash, task ×2 (3/3 ok)".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 3,
                event_id: 4,
                parent_row: Some(2),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: 1003,
                preview: "Started tasks.".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 4,
                event_id: 5,
                parent_row: Some(3),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::User,
                    flags: NodeFlags(NodeFlags::FLAG_IS_WAKEUP),
                },
                timestamp_ms: 1004,
                preview: "⚙ Task finished · Investigate decoder".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 5,
                event_id: 6,
                parent_row: Some(4),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: 1005,
                preview: "Decoder bug fixed.".into(),
                files_touched: vec![],
            },
        ];
        let branches = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: Some(5),
            name: Some("main".into()),
        }];
        let data = TreeViewData::new(nodes, branches, Labels::new(), 6, MAIN_BRANCH_ID, 2000);
        let mut nav = TreeNavigator::new();
        nav.open(data);

        let screen = render_screen(&mut nav, 120, 28);
        assert!(screen.contains("⚙ 2 tasks"), "{screen}");
        assert!(
            screen.contains("⚙ Task finished · Investigate decoder"),
            "{screen}"
        );

        // Selecting the wakeup turn (#5..#6) and choosing `Before` must NOT restore prompt text!
        // Cursor starts on active tip (#6 -> wakeup turn #5..#6).
        assert_eq!(nav.selected_event_id(), Some(5));
        nav.handle_key(key(KeyCode::Enter)); // open popover
        nav.handle_key(key(KeyCode::Left)); // switch to Before
        let jump_before = nav.handle_key(key(KeyCode::Enter));
        assert_eq!(
            jump_before,
            TreeNavAction::JumpClean {
                target: 4,
                branch_id: MAIN_BRANCH_ID,
                restore_prompt_from: None,
            }
        );

        // Reopen, expand turn 1 (#1), select launch step (#2), press `→` -> RequestSubagentSteps.
        let nodes2 = vec![
            TreeNode {
                row: 0,
                event_id: 1,
                parent_row: None,
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: 1000,
                preview: "Run investigation".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 1,
                event_id: 2,
                parent_row: Some(0),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags(NodeFlags::FLAG_IS_BATCH | NodeFlags::FLAG_HAS_SUBAGENT),
                },
                timestamp_ms: 1001,
                preview: "batch(bash, task ×2)".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 2,
                event_id: 3,
                parent_row: Some(1),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Tool,
                    flags: NodeFlags(NodeFlags::FLAG_IS_BATCH),
                },
                timestamp_ms: 1002,
                preview: "batch results: bash, task ×2 (3/3 ok)".into(),
                files_touched: vec![],
            },
            TreeNode {
                row: 3,
                event_id: 4,
                parent_row: Some(2),
                branch_id: MAIN_BRANCH_ID,
                kind: TreeNodeKind::Message {
                    role: NodeRole::Assistant,
                    flags: NodeFlags::default(),
                },
                timestamp_ms: 1003,
                preview: "Started tasks.".into(),
                files_touched: vec![],
            },
        ];
        let branches2 = vec![BranchInfo {
            id: MAIN_BRANCH_ID,
            fork_point_row: None,
            head_row: Some(3),
            name: Some("main".into()),
        }];
        let mut nav2 = TreeNavigator::new();
        nav2.open(TreeViewData::new(
            nodes2,
            branches2,
            Labels::new(),
            4,
            MAIN_BRANCH_ID,
            2000,
        ));
        nav2.handle_key(key(KeyCode::Home));
        nav2.handle_key(key(KeyCode::Right)); // expand turn #1
        nav2.handle_key(key(KeyCode::Down)); // select launch step #2
        assert_eq!(nav2.selected_event_id(), Some(2));

        // Pressing Enter on internal step #2 opens popover with parent-turn boundaries (#1..#4),
        // never splitting the tool_use/tool_result pair.
        nav2.handle_key(key(KeyCode::Enter));
        let step_pop = render_screen(&mut nav2, 120, 28);
        assert!(step_pop.contains("After parent turn"), "{step_pop}");
        nav2.handle_key(key(KeyCode::Esc));

        // Pressing Right on launch step #2 requests lazy subagent steps.
        let req = nav2.handle_key(key(KeyCode::Right));
        assert_eq!(
            req,
            TreeNavAction::RequestSubagentSteps {
                launch_event_id: 2,
                parent_tool_id: None,
            }
        );

        // Supply subagent transcript steps and verify read-only inline rendering & Enter behavior.
        nav2.set_subagent_steps(
            2,
            vec![SubagentStepItem {
                parent_tool_id: "session-sub1".into(),
                step_index: 0,
                role_tag: "asst",
                preview: "Checked decoder header".into(),
                preview_content: PreviewContent {
                    target: PreviewTarget::SubagentStep {
                        launch_event_id: 2,
                        parent_tool_id: "session-sub1".into(),
                        step_index: 0,
                    },
                    event_id: 2,
                    header: "⚙ [asst] step #1 (session-sub1)".into(),
                    lines: vec!["Checked decoder header".into()],
                    files: vec![],
                },
            }],
        );
        let expanded_screen = render_screen(&mut nav2, 120, 28);
        assert!(
            expanded_screen.contains("⚙ [asst] Checked decoder header"),
            "{expanded_screen}"
        );

        // Move to subagent step: Enter opens full preview (inspection-only, never jumps!).
        nav2.handle_key(key(KeyCode::Down));
        assert_eq!(
            nav2.selected_preview_target(),
            Some(PreviewTarget::SubagentStep {
                launch_event_id: 2,
                parent_tool_id: "session-sub1".into(),
                step_index: 0,
            })
        );
        let enter_sub = nav2.handle_key(key(KeyCode::Enter));
        assert_eq!(enter_sub, TreeNavAction::Consumed);
        assert!(nav2.state.as_ref().unwrap().full_preview);
    }
}
