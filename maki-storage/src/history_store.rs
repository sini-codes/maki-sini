//! Claimed writes and immutable committed views of session history.
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio::task::spawn_blocking;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::catalog::{
    CatalogEntry, CatalogQuery, MAX_SNIPPET_CHARS, QueryContext, SessionCatalog, catalog_path,
    detect_repo_root,
};
use crate::frame::StoredFrame;
use crate::id::MakiId;
use crate::journal::{
    BranchId, CommitInfo, ContextItemRef, EventId, JOURNAL_VERSION, JournalError, JournalRecord,
    JournalWriter, LabelTarget, MAIN_BRANCH_ID, NodeFlags, NodeRole, ROOT_EVENT_ID, Transaction,
    read_committed, read_legacy_session_events, read_record_at,
};
use crate::pack::{PACK_CHUNK_BYTES, PackReader, PayloadRef, checksum};
use crate::search::{
    DeepSearchRequest, SearchBackend, SearchHit, SearchUpdate, StreamingDeepSearch,
};
use crate::sessions::{
    SESSION_VERSION, Session, SessionClaim, SessionError, SessionMeta, jsonl_path, normalize_title,
    rekey_bare_usage, update_cwd_index,
};
use crate::tree_index::{TreeIndex, TreeIndexBuilder, TreeIndexError};
use crate::{StorageError, atomic_write, now_epoch, sync_parent_dir};

const OBJECTS: &str = "objects";
const DEFAULT_TITLE: &str = "New session";
const INVALID_WINDOW: JournalError = JournalError::Invalid("invalid legacy window");
const UNSYNCED_GEN: u64 = u64::MAX;

impl From<JournalError> for SessionError {
    fn from(error: JournalError) -> Self {
        match error {
            JournalError::Session(e) => e,
            JournalError::Version(found) if found > JOURNAL_VERSION => {
                Self::NewerLogFormat { found }
            }
            e => Self::History(e.to_string()),
        }
    }
}

pub(crate) fn index_path(dir: &Path, id: MakiId) -> PathBuf {
    dir.join("tree").join(format!("{id}.idx"))
}

pub fn is_journal(dir: &Path, id: MakiId) -> Result<bool, SessionError> {
    let file = match File::open(jsonl_path(dir, id)) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(StorageError::from(e).into()),
    };
    let mut line = String::new();
    if BufReader::new(file)
        .read_line(&mut line)
        .map_err(StorageError::from)?
        == 0
    {
        return Ok(false);
    }
    let header: Value = serde_json::from_str(&line).map_err(StorageError::from)?;
    let version = header["v"].as_u64().ok_or(INVALID_WINDOW)?;
    if version > u64::from(JOURNAL_VERSION) {
        return Err(SessionError::NewerLogFormat {
            found: version.try_into().unwrap_or(u32::MAX),
        });
    }
    Ok(version == u64::from(JOURNAL_VERSION))
}

pub(crate) fn catalog_entry(
    id: MakiId,
    cwd: &str,
    created_at: u64,
    format_version: u32,
) -> CatalogEntry {
    CatalogEntry {
        id,
        cwd: cwd.into(),
        repo_root: detect_repo_root(Path::new(cwd)),
        title: DEFAULT_TITLE.into(),
        first_user_msg: String::new(),
        last_user_msg: String::new(),
        created_at,
        updated_at: created_at,
        turn_count: 0,
        branch_count: 1,
        branch_names: Vec::new(),
        labels: Vec::new(),
        touched_files: Vec::new(),
        touched_files_truncated: false,
        format_version,
        file_size: 0,
    }
}

pub(crate) fn upsert(dir: &Path, entry: &CatalogEntry) {
    if !catalog_path(dir).exists()
        && let Err(e) = SessionCatalog::rebuild_from_sessions_dir(dir)
    {
        warn!(error = %e, "cannot initialize session catalog");
        return;
    }
    if let Err(e) = SessionCatalog::upsert(dir, entry.clone()) {
        warn!(error = %e, session_id = %entry.id, "cannot update session catalog");
    }
}

const IMAGE_PREVIEW: &str = "[image]";
const MAX_ARG_PREVIEW_CHARS: usize = 48;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WakeupKind {
    TaskFinished,
    BatchFinished,
    SubagentAsks,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskLaunch {
    pub tool_use_id: Option<String>,
    pub description: Option<String>,
    pub agent: Option<String>,
    pub resume: Option<String>,
    pub model: Option<String>,
    pub model_tier: Option<String>,
    pub thinking: Option<String>,
    pub background: bool,
    pub prompt: Option<String>,
}

impl TaskLaunch {
    pub fn label(&self) -> String {
        if let Some(desc) = self.description.as_deref().filter(|s| !s.trim().is_empty()) {
            desc.trim().to_owned()
        } else if let Some(resume) = self.resume.as_deref().filter(|s| !s.trim().is_empty()) {
            resume.trim().to_owned()
        } else if let Some(agent) = self.agent.as_deref().filter(|s| !s.trim().is_empty()) {
            agent.trim().to_owned()
        } else {
            "subagent".to_owned()
        }
    }

    pub fn format_outline(&self) -> String {
        let mut parts = vec![format!("⚙ task · {}", self.label())];
        if let Some(agent) = self.agent.as_deref().filter(|s| !s.trim().is_empty()) {
            parts.push(agent.trim().to_owned());
        }
        if let Some(model) = self
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.model_tier.as_deref().filter(|s| !s.trim().is_empty()))
        {
            parts.push(model.trim().to_owned());
        }
        if self.background {
            parts.push("bg".to_owned());
        }
        if self.resume.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            parts.push("↻ resume".to_owned());
        }
        parts.join(" · ")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LeafToolCall {
    pub name: String,
    pub tool_use_id: Option<String>,
    pub input: Value,
    pub from_batch: bool,
    pub task: Option<TaskLaunch>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MessageCallSummary {
    pub calls: Vec<LeafToolCall>,
    pub files: Vec<String>,
    pub has_batch: bool,
    pub subagents: Vec<TaskLaunch>,
}

fn canonical_tool_name(raw: &str) -> &str {
    raw.strip_prefix("functions.").unwrap_or(raw)
}

fn non_empty_str(val: &Value, key: &str) -> Option<String> {
    val.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn extract_task_launch(tool_use_id: Option<String>, input: &Value) -> TaskLaunch {
    TaskLaunch {
        tool_use_id,
        description: non_empty_str(input, "description"),
        agent: non_empty_str(input, "agent"),
        resume: non_empty_str(input, "resume"),
        model: non_empty_str(input, "model"),
        model_tier: non_empty_str(input, "model_tier"),
        thinking: non_empty_str(input, "thinking"),
        background: input
            .get("background")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        prompt: non_empty_str(input, "prompt"),
    }
}

/// Normalize a single `batch` entry supporting both `{ "tool": ..., "parameters": { ... } }`
/// and flat `{ "tool": ..., ...params }` (matching `plugins/batch/init.lua`).
pub fn normalize_batch_entry(entry: &Value) -> Option<(String, Value)> {
    let obj = entry.as_object()?;
    let raw_tool = obj.get("tool").and_then(Value::as_str)?;
    let tool = canonical_tool_name(raw_tool).to_owned();
    let mut merged = serde_json::Map::new();
    for (k, v) in obj {
        if k != "tool" && k != "parameters" {
            merged.insert(k.clone(), v.clone());
        }
    }
    if let Some(nested) = obj.get("parameters").and_then(Value::as_object) {
        for (k, v) in nested {
            merged.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    Some((tool, Value::Object(merged)))
}

fn push_unique_file(files: &mut Vec<String>, path: &str) {
    let trimmed = path.trim();
    if !trimmed.is_empty() && !files.iter().any(|existing| existing == trimmed) {
        files.push(trimmed.to_owned());
    }
}

fn collect_input_files(input: &Value, files: &mut Vec<String>) {
    for key in ["path", "file_path", "workdir"] {
        if let Some(path) = input.get(key).and_then(Value::as_str) {
            push_unique_file(files, path);
        }
    }
}

/// Walk all `tool_use` blocks in a message, expanding `batch` calls into their
/// leaf calls while recording files and subagent (`task`) launches.
pub fn walk_message_tool_calls(message: &Value) -> MessageCallSummary {
    let mut summary = MessageCallSummary::default();
    for block in message["content"].as_array().into_iter().flatten() {
        if block["type"].as_str() != Some("tool_use") {
            continue;
        }
        let Some(raw_name) = block["name"].as_str() else {
            continue;
        };
        let name = canonical_tool_name(raw_name);
        let tool_use_id = block["id"].as_str().map(str::to_owned);
        let input = &block["input"];
        if name == "batch" {
            summary.has_batch = true;
            if let Some(tool_calls) = input.get("tool_calls").and_then(Value::as_array) {
                for entry in tool_calls {
                    let Some((child_name, child_input)) = normalize_batch_entry(entry) else {
                        continue;
                    };
                    collect_input_files(&child_input, &mut summary.files);
                    let task = if child_name == "task" {
                        let launch = extract_task_launch(None, &child_input);
                        summary.subagents.push(launch.clone());
                        Some(launch)
                    } else {
                        None
                    };
                    summary.calls.push(LeafToolCall {
                        name: child_name,
                        tool_use_id: None,
                        input: child_input,
                        from_batch: true,
                        task,
                    });
                }
            }
        } else {
            collect_input_files(input, &mut summary.files);
            let task = if name == "task" {
                let launch = extract_task_launch(tool_use_id.clone(), input);
                summary.subagents.push(launch.clone());
                Some(launch)
            } else {
                None
            };
            summary.calls.push(LeafToolCall {
                name: name.to_owned(),
                tool_use_id,
                input: input.clone(),
                from_batch: false,
                task,
            });
        }
    }
    summary
}

pub fn detect_wakeup_text(text: &str) -> Option<(WakeupKind, String)> {
    let first = first_non_empty_line(text)?;
    if let Some(rest) = first
        .strip_prefix("Background task finished:")
        .or_else(|| first.strip_prefix("Background agent finished:"))
        .or_else(|| first.strip_prefix("Background agent failed:"))
        .or_else(|| first.strip_prefix("Background task failed:"))
        .or_else(|| first.strip_prefix("Background agent cancelled:"))
        .or_else(|| first.strip_prefix("Background task cancelled:"))
    {
        return Some((WakeupKind::TaskFinished, rest.trim().to_owned()));
    }
    if first.starts_with("Background task ") && first.contains(" finished") {
        let rest = first
            .trim_start_matches("Background task ")
            .trim_end_matches(':')
            .trim();
        return Some((WakeupKind::TaskFinished, rest.to_owned()));
    }
    if let Some(rest) = first
        .strip_prefix("Background batch finished:")
        .or_else(|| first.strip_prefix("Background batch failed:"))
        .or_else(|| first.strip_prefix("Background batch cancelled:"))
    {
        return Some((WakeupKind::BatchFinished, rest.trim().to_owned()));
    }
    if first.starts_with("Background batch ") && first.contains(" finished") {
        let rest = first
            .trim_start_matches("Background batch ")
            .trim_end_matches(':')
            .trim();
        return Some((WakeupKind::BatchFinished, rest.to_owned()));
    }
    if first.starts_with("Subagent ")
        && (first.contains(" is paused waiting for your answer:") || first.contains(" asks:"))
    {
        let rest = first.strip_prefix("Subagent ").unwrap_or(first).trim();
        return Some((WakeupKind::SubagentAsks, rest.to_owned()));
    }
    None
}

pub fn detect_wakeup_message(message: &Value) -> Option<(WakeupKind, String)> {
    if let Some(display) = message["display_text"].as_str()
        && let Some(hit) = detect_wakeup_text(display)
    {
        return Some(hit);
    }
    if let Some(text) = message["text"].as_str()
        && let Some(hit) = detect_wakeup_text(text)
    {
        return Some(hit);
    }
    if let Some(content) = message["content"].as_str()
        && let Some(hit) = detect_wakeup_text(content)
    {
        return Some(hit);
    }
    for block in message["content"].as_array().into_iter().flatten() {
        if block["type"].as_str() == Some("text")
            && let Some(t) = block["text"].as_str()
            && let Some(hit) = detect_wakeup_text(t)
        {
            return Some(hit);
        }
    }
    None
}

pub fn format_wakeup_preview(kind: &WakeupKind, detail: &str) -> String {
    let prefix = match kind {
        WakeupKind::TaskFinished => "⚙ Task finished",
        WakeupKind::BatchFinished => "⚙ Batch finished",
        WakeupKind::SubagentAsks => "⚙ Subagent asks",
    };
    if detail.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix} · {detail}")
    }
}

fn format_counted_names(names: &[String]) -> String {
    let mut order: Vec<String> = Vec::new();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for name in names {
        if !counts.contains_key(name.as_str()) {
            order.push(name.clone());
        }
        *counts.entry(name.as_str()).or_insert(0) += 1;
    }
    order
        .into_iter()
        .map(|name| {
            let count = counts[name.as_str()];
            if count > 1 {
                format!("{name} ×{count}")
            } else {
                name
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn shorten_inline(raw: &str, max_chars: usize) -> String {
    let one_line = first_non_empty_line(raw).unwrap_or("");
    let char_count = one_line.chars().count();
    if char_count <= max_chars {
        one_line.to_owned()
    } else {
        let mut out: String = one_line.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn basename_of(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

fn format_single_tool_outline(call: &LeafToolCall) -> String {
    if let Some(ref task) = call.task {
        return task.format_outline();
    }
    let input = &call.input;
    match call.name.as_str() {
        "bash" | "pwsh" => {
            if let Some(desc) = non_empty_str(input, "description") {
                format!("{} · {}", call.name, shorten_inline(&desc, MAX_ARG_PREVIEW_CHARS))
            } else if let Some(cmd) = non_empty_str(input, "command") {
                format!("{} · {}", call.name, shorten_inline(&cmd, MAX_ARG_PREVIEW_CHARS))
            } else {
                call.name.clone()
            }
        }
        "read" | "index" | "list" | "edit" | "multiedit" | "edit_lines" | "write" => {
            if let Some(path) = non_empty_str(input, "path")
                .or_else(|| non_empty_str(input, "file_path"))
            {
                format!("{} · {}", call.name, basename_of(&path))
            } else {
                call.name.clone()
            }
        }
        "grep" | "glob" => {
            if let Some(pat) = non_empty_str(input, "pattern") {
                format!("{} · {}", call.name, shorten_inline(&pat, MAX_ARG_PREVIEW_CHARS))
            } else {
                call.name.clone()
            }
        }
        _ => {
            for key in ["description", "query", "url", "command", "path", "pattern"] {
                if let Some(v) = non_empty_str(input, key) {
                    return format!("{} · {}", call.name, shorten_inline(&v, MAX_ARG_PREVIEW_CHARS));
                }
            }
            call.name.clone()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchResultCounts {
    pub ok: usize,
    pub total: usize,
    pub failed: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchResultSummary {
    pub sections: Vec<String>,
    pub counts: Option<BatchResultCounts>,
}

/// Parse a `batch` tool-result text formatted as `## <tool>\n...\n\nAll N tools executed successfully.`
/// or `Executed X/Y successfully. Z failed.`.
pub fn parse_batch_result_summary(content: &str) -> Option<BatchResultSummary> {
    let mut sections: Vec<String> = Vec::new();
    let mut prev_blank = true;
    for line in content.lines() {
        let trimmed = line.trim();
        if prev_blank && let Some(heading) = trimmed.strip_prefix("## ") {
            let tool = heading
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim();
            if !tool.is_empty() {
                sections.push(tool.to_owned());
            }
        }
        prev_blank = trimmed.is_empty();
    }
    if sections.is_empty() {
        return None;
    }

    let last_non_empty = content
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");

    let counts = if let Some(rest) = last_non_empty
        .strip_prefix("All ")
        .and_then(|s| s.strip_suffix(" tools executed successfully."))
        && let Ok(n) = rest.parse::<usize>()
    {
        Some(BatchResultCounts {
            ok: n,
            total: n,
            failed: 0,
        })
    } else if let Some(rest) = last_non_empty.strip_prefix("Executed ")
        && let Some((frac, tail)) = rest.split_once(" successfully. ")
        && let Some((ok_s, total_s)) = frac.split_once('/')
        && let Some(err_s) = tail.strip_suffix(" failed.")
        && let (Ok(ok), Ok(total), Ok(failed)) = (
            ok_s.parse::<usize>(),
            total_s.parse::<usize>(),
            err_s.parse::<usize>(),
        )
    {
        Some(BatchResultCounts { ok, total, failed })
    } else {
        None
    };

    Some(BatchResultSummary { sections, counts })
}

fn format_batch_result_preview(content: &str) -> Option<String> {
    let summary = parse_batch_result_summary(content)?;
    // Avoid misclassifying a plain single-tool markdown result whose heading is prose like `## bash output`
    // unless there are multiple sections or an explicit batch summary footer.
    let single_heading_has_spaces = summary.sections.len() == 1
        && content
            .lines()
            .find_map(|l| l.trim().strip_prefix("## "))
            .is_some_and(|h| h.contains(' ') && !h.contains("(task "));
    if summary.counts.is_none() && summary.sections.len() == 1 && single_heading_has_spaces {
        return None;
    }
    let names = format_counted_names(&summary.sections);
    let formatted = match summary.counts {
        Some(BatchResultCounts {
            ok,
            total,
            failed: 0,
        }) => format!("batch results: {names} ({ok}/{total} ok)"),
        Some(BatchResultCounts { ok, total, failed }) => {
            format!("batch results: {names} ({ok}/{total} ok, {failed} err)")
        }
        None => format!("batch results: {names}"),
    };
    Some(formatted)
}

fn truncate_preview(raw: &str) -> String {
    raw.trim().chars().take(MAX_SNIPPET_CHARS).collect()
}

fn first_non_empty_line(raw: &str) -> Option<&str> {
    raw.lines().map(str::trim).find(|line| !line.is_empty())
}

fn is_system_user_message(message: &Value) -> bool {
    if let Some(kind) = message.get("kind") {
        if matches!(kind.as_str(), Some("context_update" | "observation")) {
            return true;
        }
        if let Some(obj) = kind.as_object()
            && (obj.contains_key("context_update") || obj.contains_key("observation"))
        {
            return true;
        }
    }
    message["display_text"].as_str() == Some("")
}

pub fn message_flags(message: &Value) -> NodeFlags {
    let mut flags = NodeFlags::default();
    let call_summary = walk_message_tool_calls(message);
    if !call_summary.subagents.is_empty() {
        flags = flags.with(NodeFlags::FLAG_HAS_SUBAGENT);
    }
    if call_summary.has_batch {
        flags = flags.with(NodeFlags::FLAG_IS_BATCH);
    }
    if detect_wakeup_message(message).is_some() {
        flags = flags.with(NodeFlags::FLAG_IS_WAKEUP);
    }
    for block in message["content"].as_array().into_iter().flatten() {
        if block["type"].as_str() == Some("tool_result")
            && let Some(content) = block["content"].as_str()
            && format_batch_result_preview(content).is_some()
        {
            flags = flags.with(NodeFlags::FLAG_IS_BATCH);
        }
    }
    flags
}

pub fn message_details(message: &Value) -> (NodeRole, String, Vec<String>, Vec<String>) {
    let (role, preview, files, tools, _) = message_details_with_flags(message);
    (role, preview, files, tools)
}

pub fn message_details_with_flags(
    message: &Value,
) -> (NodeRole, String, Vec<String>, Vec<String>, NodeFlags) {
    let raw_role = message["role"].as_str();
    let display_text = message["display_text"].as_str();
    let mut text = display_text
        .filter(|s| !s.trim().is_empty())
        .or_else(|| message["text"].as_str().filter(|s| !s.trim().is_empty()))
        .or_else(|| message["content"].as_str().filter(|s| !s.trim().is_empty()));
    let call_summary = walk_message_tool_calls(message);
    let files = call_summary.files.clone();
    let tools: Vec<String> = call_summary.calls.iter().map(|c| c.name.clone()).collect();
    let mut flags = NodeFlags::default();
    if !call_summary.subagents.is_empty() {
        flags = flags.with(NodeFlags::FLAG_HAS_SUBAGENT);
    }
    if call_summary.has_batch {
        flags = flags.with(NodeFlags::FLAG_IS_BATCH);
    }

    let mut has_tool_result = false;
    let mut has_image = false;
    let mut first_tool_result_line: Option<&str> = None;
    let mut batch_result_preview: Option<String> = None;

    for block in message["content"].as_array().into_iter().flatten() {
        match block["type"].as_str() {
            Some("text") => {
                if text.is_none() {
                    text = block["text"].as_str().filter(|s| !s.trim().is_empty());
                }
            }
            Some("tool_result") => {
                has_tool_result = true;
                if let Some(content) = block["content"].as_str() {
                    if batch_result_preview.is_none()
                        && let Some(bp) = format_batch_result_preview(content)
                    {
                        batch_result_preview = Some(bp);
                        flags = flags.with(NodeFlags::FLAG_IS_BATCH);
                    }
                    if first_tool_result_line.is_none() {
                        first_tool_result_line = first_non_empty_line(content);
                    }
                }
            }
            Some("image") => {
                has_image = true;
            }
            _ => {}
        }
    }

    let wakeup = detect_wakeup_message(message);
    if wakeup.is_some() {
        flags = flags.with(NodeFlags::FLAG_IS_WAKEUP);
    }

    let (role, preview) = match raw_role {
        Some("user") => {
            if is_system_user_message(message) {
                let preview = if let Some((ref kind, ref detail)) = wakeup {
                    truncate_preview(&format_wakeup_preview(kind, detail))
                } else {
                    text.and_then(first_non_empty_line)
                        .map(truncate_preview)
                        .unwrap_or_default()
                };
                (NodeRole::System, preview)
            } else if has_tool_result && text.is_none() {
                let preview = batch_result_preview
                    .as_deref()
                    .or(first_tool_result_line)
                    .map(truncate_preview)
                    .unwrap_or_default();
                (NodeRole::Tool, preview)
            } else if let Some((ref kind, ref detail)) = wakeup {
                (
                    NodeRole::User,
                    truncate_preview(&format_wakeup_preview(kind, detail)),
                )
            } else if let Some(user_text) = text {
                (NodeRole::User, truncate_preview(user_text))
            } else if has_image {
                (NodeRole::User, IMAGE_PREVIEW.to_owned())
            } else {
                (NodeRole::User, String::new())
            }
        }
        Some("assistant") => {
            let preview = if let Some(asst_text) = text {
                truncate_preview(asst_text)
            } else if call_summary.has_batch && !call_summary.calls.is_empty() {
                let names: Vec<String> = call_summary.calls.iter().map(|c| c.name.clone()).collect();
                truncate_preview(&format!("batch({})", format_counted_names(&names)))
            } else if call_summary.calls.len() == 1 {
                truncate_preview(&format_single_tool_outline(&call_summary.calls[0]))
            } else if !call_summary.calls.is_empty() {
                let names: Vec<String> = call_summary.calls.iter().map(|c| c.name.clone()).collect();
                truncate_preview(&format_counted_names(&names))
            } else {
                String::new()
            };
            (NodeRole::Assistant, preview)
        }
        Some("tool") => {
            let preview = batch_result_preview
                .as_deref()
                .or(text)
                .or(first_tool_result_line)
                .map(truncate_preview)
                .unwrap_or_default();
            (NodeRole::Tool, preview)
        }
        _ => (
            NodeRole::System,
            text.map(truncate_preview).unwrap_or_default(),
        ),
    };

    (role, preview, files, tools, flags)
}

fn inline_has_kind_field(bytes: &[u8]) -> bool {
    bytes.windows(7).any(|w| w == b"\"kind\":")
}

fn needs_assistant_backfill(preview: &str, tools: &[String], flags: NodeFlags) -> bool {
    if preview.is_empty() && !tools.is_empty() {
        return true;
    }
    if flags.0 == 0 && tools.iter().any(|t| matches!(t.as_str(), "batch" | "task")) {
        return true;
    }
    let trimmed = preview.trim();
    if matches!(trimmed, "batch" | "task") {
        return true;
    }
    if !tools.is_empty() && trimmed == tools.join(", ") {
        return true;
    }
    false
}

/// Re-classify legacy v4 `JournalRecord::Message` entries written before
/// `message_details` distinguished tool results, system messages, rich batch/task
/// outlines, wakeups, and `NodeFlags`.
pub(crate) fn resolve_legacy_message_meta<'a>(
    role: NodeRole,
    flags: NodeFlags,
    preview: &'a str,
    tools: &[String],
    payload: &PayloadRef,
    reader: Option<&mut PackReader>,
) -> (NodeRole, NodeFlags, Cow<'a, str>) {
    let needs_recompute = match role {
        NodeRole::Assistant => needs_assistant_backfill(preview, tools, flags),
        NodeRole::Tool => preview.trim_start().starts_with("## ") || preview.is_empty(),
        NodeRole::User => {
            preview.is_empty()
                || detect_wakeup_text(preview).is_some()
                || matches!(payload, PayloadRef::Inline(bytes) if inline_has_kind_field(bytes))
        }
        NodeRole::System => {
            flags.0 == 0 && detect_wakeup_text(preview).is_some()
        }
    };
    if !needs_recompute {
        return (role, flags, Cow::Borrowed(preview));
    }
    let owned;
    let bytes = match payload {
        PayloadRef::Inline(bytes) => bytes.as_slice(),
        PayloadRef::Blob(_) | PayloadRef::Chunks(_) => {
            let Some(reader) = reader else {
                if role == NodeRole::Assistant && preview.is_empty() && !tools.is_empty() {
                    return (role, flags, Cow::Owned(truncate_preview(&tools.join(", "))));
                }
                return (role, flags, Cow::Borrowed(preview));
            };
            let Ok(decoded) = reader.read_payload(payload) else {
                return (role, flags, Cow::Borrowed(preview));
            };
            owned = decoded;
            owned.as_slice()
        }
    };
    let Ok(val) = serde_json::from_slice::<Value>(bytes) else {
        if role == NodeRole::Assistant && preview.is_empty() && !tools.is_empty() {
            return (role, flags, Cow::Owned(truncate_preview(&tools.join(", "))));
        }
        return (role, flags, Cow::Borrowed(preview));
    };
    let (resolved_role, resolved_preview, _, _, resolved_flags) = message_details_with_flags(&val);
    (
        resolved_role,
        NodeFlags(flags.0 | resolved_flags.0),
        Cow::Owned(resolved_preview),
    )
}

fn catalog_message(entry: &mut CatalogEntry, role: NodeRole, preview: &str, files: &[String]) {
    if role == NodeRole::User {
        entry.turn_count = entry.turn_count.saturating_add(1);
        if entry.first_user_msg.is_empty() {
            preview.clone_into(&mut entry.first_user_msg);
        }
        if !preview.is_empty() {
            preview.clone_into(&mut entry.last_user_msg);
        }
    }
    entry.touched_files.extend_from_slice(files);
}

pub(crate) fn catalog_delta(entry: &mut CatalogEntry, bytes: &[u8], title: &str, updated_at: u64) {
    title.clone_into(&mut entry.title);
    entry.updated_at = updated_at;
    entry.file_size += bytes.len() as u64;
    for line in bytes.split(|b| *b == b'\n') {
        if line.starts_with(br#"{"t":"msg""#)
            && let Ok(record) = serde_json::from_slice::<Value>(line)
        {
            let (role, preview, files, _) = message_details(&record["d"]);
            catalog_message(entry, role, &preview, &files);
        }
    }
    *entry = entry.clone().normalized();
}

pub struct ProjectedContext {
    pub messages: Vec<Value>,
    pub frame: Option<StoredFrame>,
    pub carry_from: usize,
    pub lead: usize,
}

struct ResolvedMeta {
    cwd: String,
    model: String,
    created_at: u64,
    updated_at: u64,
    title: String,
    session_meta: SessionMeta,
}

impl Default for ResolvedMeta {
    fn default() -> Self {
        Self {
            cwd: String::new(),
            model: String::new(),
            created_at: 0,
            updated_at: 0,
            title: DEFAULT_TITLE.into(),
            session_meta: SessionMeta::default(),
        }
    }
}

struct StoreIndex {
    nodes: HashMap<EventId, usize>,
    frames: HashMap<u64, usize>,
    max_frame_id: u64,
    max_branch_id: BranchId,
    header_idx: Option<usize>,
    meta_indices: Vec<usize>,
    latest_meta: ResolvedMeta,
    commits: Vec<(usize, EventId)>,
    branch_names: HashMap<BranchId, Option<String>>,
    branch_heads: HashMap<BranchId, EventId>,
    outputs_by_node: HashMap<EventId, Vec<usize>>,
    subagents_by_node: HashMap<EventId, Vec<usize>>,
    checkpoints_by_node: HashMap<EventId, Vec<usize>>,
    catalog: CatalogEntry,
    catalog_labels: HashMap<(LabelTarget, String), Option<String>>,
    repo_root_cwd: Option<String>,
}

impl StoreIndex {
    fn new(session_id: MakiId) -> Self {
        let mut entry = catalog_entry(session_id, "", 0, JOURNAL_VERSION);
        entry.branch_count = 0;
        Self {
            nodes: HashMap::new(),
            frames: HashMap::new(),
            max_frame_id: 0,
            max_branch_id: MAIN_BRANCH_ID,
            header_idx: None,
            meta_indices: Vec::new(),
            latest_meta: ResolvedMeta::default(),
            commits: Vec::new(),
            branch_names: HashMap::new(),
            branch_heads: HashMap::new(),
            outputs_by_node: HashMap::new(),
            subagents_by_node: HashMap::new(),
            checkpoints_by_node: HashMap::new(),
            catalog: entry,
            catalog_labels: HashMap::new(),
            repo_root_cwd: None,
        }
    }

    fn ingest(
        &mut self,
        rec_idx: usize,
        record: &JournalRecord,
        resolved_msg: Option<(NodeRole, &str)>,
    ) {
        if let JournalRecord::Message { ts, .. }
        | JournalRecord::Compaction { ts, .. }
        | JournalRecord::BranchSummary { ts, .. }
        | JournalRecord::Label { ts, .. }
        | JournalRecord::Checkout { ts, .. } = record
        {
            let seconds = if *ts >= 10_000_000_000 {
                ts / 1000
            } else {
                *ts
            };
            self.catalog.updated_at = self.catalog.updated_at.max(seconds);
        }
        match record {
            JournalRecord::Header {
                cwd,
                model,
                created_at,
                ..
            } => {
                self.header_idx = Some(rec_idx);
                self.latest_meta.cwd = cwd.clone();
                self.latest_meta.model = model.clone();
                self.latest_meta.created_at = *created_at;
                self.latest_meta.updated_at = *created_at;
                self.catalog.cwd = cwd.clone();
                self.catalog.created_at = *created_at;
                self.catalog.updated_at = *created_at;
            }
            JournalRecord::Frame { id, .. } => {
                self.frames.insert(*id, rec_idx);
                self.max_frame_id = self.max_frame_id.max(*id);
            }
            JournalRecord::Branch {
                id,
                fork_point,
                name,
                ..
            } => {
                self.max_branch_id = self.max_branch_id.max(*id);
                self.branch_heads.insert(*id, *fork_point);
                self.branch_names.insert(*id, name.clone());
                self.catalog.branch_count += 1;
                self.catalog.branch_names.extend(name.clone());
            }
            JournalRecord::Message {
                id,
                branch_id,
                role,
                preview,
                files,
                ..
            } => {
                self.nodes.insert(*id, rec_idx);
                self.branch_heads.insert(*branch_id, *id);
                let (resolved_role, resolved_preview) =
                    resolved_msg.unwrap_or((*role, preview.as_str()));
                catalog_message(&mut self.catalog, resolved_role, resolved_preview, files);
            }
            JournalRecord::Compaction { id, branch_id, .. } => {
                self.nodes.insert(*id, rec_idx);
                self.branch_heads.insert(*branch_id, *id);
            }
            JournalRecord::BranchSummary {
                id,
                branch_id,
                files,
                ..
            } => {
                self.nodes.insert(*id, rec_idx);
                self.branch_heads.insert(*branch_id, *id);
                self.catalog.touched_files.extend_from_slice(files);
            }
            JournalRecord::Output { node_id, .. } => {
                self.outputs_by_node
                    .entry(*node_id)
                    .or_default()
                    .push(rec_idx);
            }
            JournalRecord::Subagent { node_id, .. } => {
                self.subagents_by_node
                    .entry(*node_id)
                    .or_default()
                    .push(rec_idx);
            }
            JournalRecord::Checkpoint { node_id, .. } => {
                self.checkpoints_by_node
                    .entry(*node_id)
                    .or_default()
                    .push(rec_idx);
            }
            JournalRecord::Label {
                target, key, value, ..
            } => {
                if let LabelTarget::Branch(id) = target
                    && key == "branch_name"
                {
                    self.branch_names.insert(
                        *id,
                        value.clone().filter(|v| !v.trim().is_empty()),
                    );
                }
                self.catalog_labels
                    .insert((target.clone(), key.clone()), value.clone());
            }
            JournalRecord::Meta {
                title,
                updated_at,
                cwd,
                model,
                session_meta,
                ..
            } => {
                self.meta_indices.push(rec_idx);
                self.latest_meta.title = normalize_title(title);
                self.latest_meta.updated_at = *updated_at;
                if let Some(cwd) = cwd {
                    self.latest_meta.cwd = cwd.clone();
                    self.catalog.cwd = cwd.clone();
                }
                if let Some(model) = model {
                    self.latest_meta.model = model.clone();
                }
                if let Some(meta) = session_meta {
                    self.latest_meta.session_meta = meta.clone();
                }
                self.catalog.title = title.clone();
                self.catalog.updated_at = self.catalog.updated_at.max(*updated_at);
            }
            JournalRecord::Commit { last_event_id, .. } => {
                self.commits.push((rec_idx, *last_event_id));
            }
            JournalRecord::Checkout { .. } => {}
        }
    }

    fn build_catalog_entry(&mut self, journal_end: u64) -> CatalogEntry {
        if self.repo_root_cwd.as_deref() != Some(self.catalog.cwd.as_str()) {
            self.catalog.repo_root = detect_repo_root(Path::new(&self.catalog.cwd));
            self.repo_root_cwd = Some(self.catalog.cwd.clone());
        }
        let mut entry = self.catalog.clone();
        entry.file_size = journal_end;
        entry.labels = self.catalog_labels.values().flatten().cloned().collect();
        entry.labels.sort();
        entry.normalized()
    }
}

pub struct SessionHistoryStore {
    dir: PathBuf,
    writer: Option<JournalWriter>,
    info: CommitInfo,
    records: Vec<JournalRecord>,
    index: StoreIndex,
    tree_builder: TreeIndexBuilder,
    idx_synced_gen: AtomicU64,
    // Legacy inspection uses a private journal, never the original directory.
    _stage: Option<TempDir>,
}

impl SessionHistoryStore {
    pub fn open_or_create(
        dir: &Path,
        id: MakiId,
        cwd: &str,
        model: &str,
        created_at: u64,
    ) -> Result<Self, JournalError> {
        Self::open_claimed(
            dir,
            SessionClaim::acquire_in(id, dir)?,
            cwd,
            model,
            created_at,
        )
    }

    pub fn open_existing(dir: &Path, claim: SessionClaim) -> Result<Self, JournalError> {
        let id = claim.id();
        if !jsonl_path(dir, id).try_exists()? {
            return Err(StorageError::NotFound(id.to_string()).into());
        }
        Self::open_claimed(dir, claim, "", "", 0)
    }

    pub fn open_claimed(
        dir: &Path,
        claim: SessionClaim,
        cwd: &str,
        model: &str,
        created_at: u64,
    ) -> Result<Self, JournalError> {
        if !claim.protects(dir) {
            return Err(JournalError::Invalid("missing session write lock"));
        }
        let id = claim.id();
        let path = jsonl_path(dir, id);
        let exists = path.try_exists()?;
        let migrate = exists && !is_journal(dir, id)?;
        if migrate {
            claim.forget_cursor();
            let stage = TempDir::new_in(dir)?;
            stage_legacy(dir, id, stage.path())?;
            let backup = dir.join("archive").join(id.to_string()).join("pre-v4.bak");
            fs::create_dir_all(backup.parent().ok_or(INVALID_WINDOW)?)?;
            atomic_write(&backup, &fs::read(&path)?)?;
            sync_parent_dir(&backup);
            // Install packs first. Until the final rename the old log is authoritative.
            let objects = dir.join(OBJECTS).join(id.to_string());
            fs::create_dir_all(dir.join(OBJECTS))?;
            if objects.try_exists()? {
                // An interrupted migration can leave packs beside a still-legacy log.
                fs::rename(&objects, stage.path().join("previous-objects"))?;
            }
            fs::rename(stage.path().join(OBJECTS).join(id.to_string()), &objects)?;
            sync_parent_dir(&objects);
            fs::rename(jsonl_path(stage.path(), id), &path)?;
            sync_parent_dir(&path);
        }
        let (writer, raw_records) =
            JournalWriter::open_claimed_with_records(dir, claim, cwd, model, created_at)?;
        let info = writer.commit_info().clone();
        let mut store = Self::from_records(dir, Some(writer), info, raw_records, None);
        if migrate || !exists {
            store.refresh_caches(!exists, migrate);
        }
        Ok(store)
    }

    pub fn read_only_inspect(dir: &Path, id: MakiId) -> Result<Self, JournalError> {
        if !jsonl_path(dir, id).try_exists()? {
            return Err(StorageError::NotFound(id.to_string()).into());
        }
        if is_journal(dir, id)? {
            return Self::inspect(dir, id);
        }
        let stage = TempDir::new()?;
        stage_legacy(dir, id, stage.path())?;
        let mut store = Self::inspect(stage.path(), id)?;
        store._stage = Some(stage);
        Ok(store)
    }

    fn inspect(dir: &Path, id: MakiId) -> Result<Self, JournalError> {
        let mut raw_records = Vec::new();
        let info = read_committed(&jsonl_path(dir, id), |offset, len, record| {
            raw_records.push((offset, len, record));
        })?;
        if info.session_id != id {
            return Err(JournalError::Invalid("session id mismatch"));
        }
        Ok(Self::from_records(dir, None, info, raw_records, None))
    }

    fn from_records(
        dir: &Path,
        writer: Option<JournalWriter>,
        info: CommitInfo,
        raw_records: Vec<(u64, u32, JournalRecord)>,
        stage: Option<TempDir>,
    ) -> Self {
        let mut store = Self {
            dir: dir.into(),
            writer,
            index: StoreIndex::new(info.session_id),
            records: Vec::with_capacity(raw_records.len()),
            info,
            tree_builder: TreeIndexBuilder::default(),
            idx_synced_gen: AtomicU64::new(UNSYNCED_GEN),
            _stage: stage,
        };
        let mut reader = PackReader::new(&store.dir, store.info.session_id);
        for (offset, len, record) in raw_records {
            store.ingest_record(offset, len, record, Some(&mut reader));
        }
        store
    }

    fn ingest_record(
        &mut self,
        offset: u64,
        len: u32,
        record: JournalRecord,
        reader: Option<&mut PackReader>,
    ) -> bool {
        let rec_idx = self.records.len();
        let tree_changed = self
            .tree_builder
            .consume(offset, len, &record, reader)
            .unwrap_or(false);
        let resolved_msg = if let JournalRecord::Message { id, .. } = &record
            && let Some(row_idx) = self.tree_builder.index().rows().len().checked_sub(1)
        {
            let row = &self.tree_builder.index().rows()[row_idx];
            (row.event_id == *id)
                .then(|| {
                    row.node_role()
                        .map(|role| (role, self.tree_builder.index().preview(row_idx as u32)))
                })
                .flatten()
        } else {
            None
        };
        self.index.ingest(rec_idx, &record, resolved_msg);
        self.records.push(record);
        tree_changed
    }

    pub fn commit_info(&self) -> &CommitInfo {
        &self.info
    }

    /// Compaction records reachable from `target` (or the active cursor when `target == 0`),
    /// returned oldest-first as `(compaction_event_id, source_tip, tokens_before, tokens_after, ts)`.
    pub fn compaction_epochs(&self, target: EventId) -> Vec<(EventId, EventId, u32, u32, u64)> {
        let mut cursor = if target == ROOT_EVENT_ID {
            self.info.active_cursor
        } else {
            target
        };
        let mut epochs = Vec::new();
        let mut visited = HashSet::new();
        while cursor != ROOT_EVENT_ID && visited.insert(cursor) {
            let Ok(record) = self.node(cursor) else {
                break;
            };
            match record {
                JournalRecord::Compaction {
                    id,
                    parent_id,
                    source_tip,
                    reason,
                    tokens_before,
                    tokens_after,
                    ts,
                    ..
                } => {
                    if reason != "rewrite" && reason != "frame_update" {
                        epochs.push((*id, *source_tip, *tokens_before, *tokens_after, *ts));
                    }
                    cursor = if *source_tip != ROOT_EVENT_ID {
                        *source_tip
                    } else {
                        *parent_id
                    };
                }
                JournalRecord::Message { parent_id, .. }
                | JournalRecord::BranchSummary { parent_id, .. } => {
                    cursor = *parent_id;
                }
                _ => break,
            }
        }
        epochs.reverse();
        epochs
    }

    /// Returns a reference to the incrementally-maintained in-memory `TreeIndex`.
    pub fn tree_index(&self) -> &TreeIndex {
        self.tree_builder.index()
    }

    pub fn open_tree_index(&self) -> Result<TreeIndex, TreeIndexError> {
        let index = self.tree_builder.index();
        if self.writer.is_some()
            && self.idx_synced_gen.load(Ordering::Relaxed) != self.info.r#gen
        {
            let path = index_path(&self.dir, self.info.session_id);
            if TreeIndex::open_if_fresh(
                &path,
                self.info.session_id,
                self.info.r#gen,
                self.info.journal_end,
                self.info.checksum,
            )
            .is_none()
            {
                index.write_to_file(&path, &self.info)?;
            }
            self.idx_synced_gen
                .store(self.info.r#gen, Ordering::Relaxed);
        }
        Ok(index.clone())
    }

    pub fn branch_head(&self, branch: &str) -> Result<EventId, TreeIndexError> {
        let index = self.tree_builder.index();
        let entry = index
            .branches()
            .iter()
            .find(|b| {
                Some(b.id) == branch.parse().ok()
                    || b.name.as_deref() == Some(branch)
                    || (b.id == MAIN_BRANCH_ID && branch == "main" && b.name.is_none())
            })
            .ok_or(JournalError::Invalid("unknown branch"))?;
        Ok(index
            .rows()
            .get(entry.head_row as usize)
            .map_or(ROOT_EVENT_ID, |row| row.event_id))
    }

    fn reader(&self) -> PackReader {
        PackReader::new(&self.dir, self.info.session_id)
    }

    fn node(&self, id: EventId) -> Result<&JournalRecord, JournalError> {
        self.index
            .nodes
            .get(&id)
            .map(|i| &self.records[*i])
            .ok_or(JournalError::Invalid("unknown event"))
    }

    pub fn load_node_payload(&self, id: EventId) -> Result<Value, JournalError> {
        match self.node(id)? {
            JournalRecord::Message { payload, .. }
            | JournalRecord::BranchSummary { payload, .. } => decode(&mut self.reader(), payload),
            _ => Ok(Value::Array(self.project_context_at(id)?.messages)),
        }
    }

    fn context_path(&self, mut target: EventId) -> Result<Vec<EventId>, JournalError> {
        let mut path = Vec::new();
        while target != ROOT_EVENT_ID {
            path.push(target);
            target = match self.node(target)? {
                JournalRecord::Message { parent_id, .. }
                | JournalRecord::BranchSummary { parent_id, .. } => *parent_id,
                JournalRecord::Compaction { .. } => break,
                _ => return Err(JournalError::Invalid("invalid structural node")),
            };
        }
        Ok(path)
    }

    pub fn project_context_at(&self, target: EventId) -> Result<ProjectedContext, JournalError> {
        let mut reader = self.reader();
        let mut messages = Vec::new();
        let mut frame = None;
        let mut carry_from = 0;
        let mut lead = 0;
        let mut frame_id = None;
        for id in self.context_path(target)? {
            match self.node(id)? {
                JournalRecord::Message {
                    payload,
                    frame_id: f,
                    ..
                } => {
                    frame_id.get_or_insert(*f);
                    messages.push(decode(&mut reader, payload)?);
                }
                JournalRecord::BranchSummary { payload, .. } => {
                    messages.push(decode(&mut reader, payload)?)
                }
                JournalRecord::Compaction {
                    head,
                    tail,
                    frame_id: f,
                    carry_from: carry,
                    lead: l,
                    ..
                } => {
                    frame_id.get_or_insert(*f);
                    carry_from = *carry;
                    lead = *l;
                    for item in head.iter().chain(tail).rev() {
                        messages.push(match item {
                            ContextItemRef::Existing(id) => match self.node(*id)? {
                                JournalRecord::Message { payload, .. }
                                | JournalRecord::BranchSummary { payload, .. } => {
                                    decode(&mut reader, payload)?
                                }
                                _ => self.load_node_payload(*id)?,
                            },
                            ContextItemRef::Transformed { payload, .. } => {
                                decode(&mut reader, payload)?
                            }
                        });
                    }
                    break;
                }
                _ => unreachable!(),
            }
        }
        messages.reverse();
        if let Some(wanted) = frame_id.filter(|id| *id != 0)
            && let Some(&rec_idx) = self.index.frames.get(&wanted)
            && let JournalRecord::Frame { payload, .. } = &self.records[rec_idx]
        {
            frame = Some(decode(&mut reader, payload)?);
        }
        Ok(ProjectedContext {
            messages,
            frame,
            carry_from,
            lead,
        })
    }

    pub fn session_at<
        M: DeserializeOwned,
        U: DeserializeOwned + Default + Serialize,
        T: DeserializeOwned,
    >(
        &self,
        target: EventId,
    ) -> Result<Session<M, U, T>, JournalError> {
        let mut value = self.snapshot_at(target)?;
        if value["token_usage"].is_null() {
            value["token_usage"] = serde_json::to_value(U::default())?;
        }
        Ok(serde_json::from_value(value)?)
    }

    fn snapshot_at(&self, target: EventId) -> Result<Value, JournalError> {
        let cutoff = if target == self.info.active_cursor {
            self.records.len()
        } else {
            let pos = self
                .index
                .commits
                .partition_point(|&(_, last_ev)| last_ev < target);
            self.index
                .commits
                .get(pos)
                .map_or(self.records.len(), |&(rec_idx, _)| rec_idx)
        };
        self.snapshot_at_cutoff(target, cutoff)
    }

    fn snapshot_at_commit(&self, target: EventId, commit_gen: u64) -> Result<Value, JournalError> {
        let idx = usize::try_from(commit_gen)
            .ok()
            .and_then(|g| g.checked_sub(1))
            .ok_or(JournalError::Invalid("unknown commit generation"))?;
        let &(cutoff, _) = self
            .index
            .commits
            .get(idx)
            .ok_or(JournalError::Invalid("unknown commit generation"))?;
        self.snapshot_at_cutoff(target, cutoff)
    }

    fn snapshot_at_cutoff(&self, target: EventId, cutoff: usize) -> Result<Value, JournalError> {
        let context = self.project_context_at(target)?;
        let mut path = HashSet::new();
        for id in self.context_path(target)? {
            path.insert(id);
            if let JournalRecord::Compaction { head, tail, .. } = self.node(id)? {
                for item in head.iter().chain(tail) {
                    if let ContextItemRef::Existing(origin)
                    | ContextItemRef::Transformed {
                        origin: Some(origin),
                        ..
                    } = item
                    {
                        path.insert(*origin);
                    }
                }
            }
        }

        let mut reader = self.reader();
        let (cwd, model, created_at, updated_at, title, meta) =
            if cutoff == self.records.len() {
                let m = &self.index.latest_meta;
                (
                    m.cwd.clone(),
                    m.model.clone(),
                    m.created_at,
                    m.updated_at,
                    m.title.clone(),
                    m.session_meta.clone(),
                )
            } else {
                let mut cwd = String::new();
                let mut model = String::new();
                let mut created_at = 0u64;
                let mut updated_at = 0u64;
                let mut title = DEFAULT_TITLE.to_owned();
                let mut meta = SessionMeta::default();
                if let Some(h_idx) = self.index.header_idx
                    && h_idx < cutoff
                    && let JournalRecord::Header {
                        cwd: c,
                        model: m,
                        created_at: ca,
                        ..
                    } = &self.records[h_idx]
                {
                    cwd = c.clone();
                    model = m.clone();
                    created_at = *ca;
                    updated_at = *ca;
                }
                for &m_idx in &self.index.meta_indices {
                    if m_idx >= cutoff {
                        break;
                    }
                    if let JournalRecord::Meta {
                        title: t,
                        cwd: c,
                        model: m,
                        updated_at: ua,
                        session_meta,
                        ..
                    } = &self.records[m_idx]
                    {
                        title = normalize_title(t);
                        updated_at = *ua;
                        if let Some(c) = c {
                            cwd = c.clone();
                        }
                        if let Some(m) = m {
                            model = m.clone();
                        }
                        if let Some(sm) = session_meta {
                            meta = sm.clone();
                        }
                    }
                }
                (cwd, model, created_at, updated_at, title, meta)
            };

        let mut doc = json!({
            "version": SESSION_VERSION,
            "id": self.info.session_id,
            "title": title,
            "cwd": cwd,
            "model": model,
            "created_at": created_at,
            "updated_at": updated_at,
            "messages": context.messages,
            "frame": context.frame,
            "tool_outputs": {},
            "subagent_messages": {},
        });

        // Pick only the latest Output / Subagent per key across `path` (never decode superseded ones).
        let mut latest_outputs: HashMap<&str, (usize, &PayloadRef)> = HashMap::new();
        let mut latest_subagents: HashMap<&str, (usize, &PayloadRef)> = HashMap::new();
        let mut checkpoint_indices: Vec<usize> = Vec::new();

        for node_id in &path {
            if let Some(indices) = self.index.outputs_by_node.get(node_id) {
                for &rec_idx in indices {
                    if rec_idx >= cutoff {
                        break;
                    }
                    if let JournalRecord::Output {
                        tool_use_id,
                        payload,
                        ..
                    } = &self.records[rec_idx]
                    {
                        match latest_outputs.get_mut(tool_use_id.as_str()) {
                            Some(entry) if entry.0 < rec_idx => *entry = (rec_idx, payload),
                            None => {
                                latest_outputs.insert(tool_use_id.as_str(), (rec_idx, payload));
                            }
                            _ => {}
                        }
                    }
                }
            }
            if let Some(indices) = self.index.subagents_by_node.get(node_id) {
                for &rec_idx in indices {
                    if rec_idx >= cutoff {
                        break;
                    }
                    if let JournalRecord::Subagent {
                        parent_tool_id,
                        payload,
                        ..
                    } = &self.records[rec_idx]
                    {
                        match latest_subagents.get_mut(parent_tool_id.as_str()) {
                            Some(entry) if entry.0 < rec_idx => *entry = (rec_idx, payload),
                            None => {
                                latest_subagents
                                    .insert(parent_tool_id.as_str(), (rec_idx, payload));
                            }
                            _ => {}
                        }
                    }
                }
            }
            if let Some(indices) = self.index.checkpoints_by_node.get(node_id) {
                for &rec_idx in indices {
                    if rec_idx >= cutoff {
                        break;
                    }
                    checkpoint_indices.push(rec_idx);
                }
            }
        }

        if let Some(outputs_map) = doc["tool_outputs"].as_object_mut() {
            for (tool_use_id, (_, payload)) in latest_outputs {
                outputs_map.insert(tool_use_id.to_owned(), decode(&mut reader, payload)?);
            }
        }
        if let Some(sub_map) = doc["subagent_messages"].as_object_mut() {
            for (parent_tool_id, (_, payload)) in latest_subagents {
                sub_map.insert(parent_tool_id.to_owned(), decode(&mut reader, payload)?);
            }
        }

        // Walk checkpoints newest-first and stop as soon as all 3 keys are populated.
        checkpoint_indices.sort_unstable_by(|a, b| b.cmp(a));
        let mut have_usage_by_spec = false;
        let mut have_token_usage = false;
        let mut have_subagents = false;
        for rec_idx in checkpoint_indices {
            if have_usage_by_spec && have_token_usage && have_subagents {
                break;
            }
            if let JournalRecord::Checkpoint { payload, .. } = &self.records[rec_idx] {
                let mut data: Value = decode(&mut reader, payload)?;
                if !have_usage_by_spec && data.get("usage_by_spec").is_some() {
                    doc["usage_by_spec"] = data["usage_by_spec"].take();
                    have_usage_by_spec = true;
                }
                if !have_token_usage && data.get("token_usage").is_some() {
                    doc["token_usage"] = data["token_usage"].take();
                    have_token_usage = true;
                }
                if !have_subagents && data.get("subagents").is_some() {
                    doc["subagents"] = data["subagents"].take();
                    have_subagents = true;
                }
            }
        }

        if let (Value::Object(fields), Value::Object(settings)) =
            (&mut doc, serde_json::to_value(meta)?)
        {
            fields.extend(settings);
        }
        Ok(doc)
    }

    /// The closure allocates payloads and emits storage records in a single transaction.
    pub fn apply_ops(
        &mut self,
        append: impl FnOnce(&mut Transaction<'_>) -> Result<(), JournalError>,
    ) -> Result<CommitInfo, JournalError> {
        let writer = self
            .writer
            .as_mut()
            .ok_or(JournalError::Invalid("read-only session"))?;
        let previous_tip = self.info.last_event_id;
        let mut tx = writer.begin_tx();
        append(&mut tx)?;
        let (info, committed) = tx.commit_with_records()?;
        let mut tree_changed = false;
        let mut reader = self.reader();
        for (offset, len, record) in committed {
            tree_changed |= self.ingest_record(offset, len, record, Some(&mut reader));
        }
        self.info = info.clone();
        self.refresh_caches(info.last_event_id != previous_tip, tree_changed);
        Ok(info)
    }

    pub fn checkout(
        &mut self,
        branch_id: BranchId,
        cursor: EventId,
    ) -> Result<CommitInfo, JournalError> {
        self.apply_ops(|tx| {
            tx.append(JournalRecord::Checkout {
                seq: tx.next_seq(),
                branch_id,
                cursor,
                ts: now_epoch(),
            })
        })
    }

    pub fn set_label(
        &mut self,
        target: LabelTarget,
        key: String,
        value: Option<String>,
    ) -> Result<CommitInfo, JournalError> {
        if key.trim().is_empty() {
            return Err(JournalError::Invalid("empty label key"));
        }
        self.apply_ops(|tx| {
            tx.append(JournalRecord::Label {
                seq: tx.next_seq(),
                target,
                key,
                value,
                ts: now_epoch(),
            })
        })
    }

    pub(crate) fn catalog_entry(&self) -> CatalogEntry {
        let mut entry = self.index.catalog.clone();
        entry.file_size = self.info.journal_end;
        if self.index.repo_root_cwd.as_deref() != Some(entry.cwd.as_str()) {
            entry.repo_root = detect_repo_root(Path::new(&entry.cwd));
        }
        entry.labels = self
            .index
            .catalog_labels
            .values()
            .flatten()
            .cloned()
            .collect();
        entry.labels.sort();
        entry.normalized()
    }

    fn refresh_caches(&mut self, update_latest: bool, tree_changed: bool) {
        let entry = self.index.build_catalog_entry(self.info.journal_end);
        upsert(&self.dir, &entry);
        if update_latest && let Err(e) = update_cwd_index(&self.dir, &entry.cwd, entry.id) {
            warn!(error = %e, "cannot update latest session");
        }
        if self.writer.is_some() {
            let path = index_path(&self.dir, entry.id);
            if tree_changed || path.exists() {
                match self.tree_builder.index().write_to_file(&path, &self.info) {
                    Ok(()) => {
                        self.idx_synced_gen
                            .store(self.info.r#gen, Ordering::Relaxed);
                    }
                    Err(e) => {
                        warn!(error = %e, "cannot refresh tree index");
                    }
                }
            }
        }
    }

    pub(crate) fn persist_snapshot(&mut self, doc: Value) -> Result<(), JournalError> {
        let old = self.snapshot_at(self.info.active_cursor)?;
        let info = self.info.clone();
        let frame_id = if old["frame"] == doc["frame"] && !old["frame"].is_null() {
            let refs = self
                .writer
                .as_ref()
                .ok_or(JournalError::Invalid("read-only session"))?
                .project_context_refs(info.active_cursor)?;
            (refs.frame_id, false)
        } else {
            (self.next_frame(), true)
        };
        self.apply_ops(|tx| append_snapshot(tx, &info, &old, &doc, frame_id))?;
        Ok(())
    }

    pub fn next_frame_id(&self) -> u64 {
        self.next_frame()
    }

    pub fn next_branch_id(&self) -> BranchId {
        self.index.max_branch_id.saturating_add(1)
    }

    pub fn project_context_refs(
        &self,
        target: EventId,
    ) -> Result<crate::journal::ContextProjection, JournalError> {
        self.writer
            .as_ref()
            .ok_or(JournalError::Invalid("read-only session"))?
            .project_context_refs(target)
    }

    pub fn branch_head_id(&self, branch_id: BranchId) -> Option<EventId> {
        self.index.branch_heads.get(&branch_id).copied()
    }

    pub fn current_frame_id(&self, target: EventId) -> u64 {
        if let Some(writer) = &self.writer
            && let Ok(proj) = writer.project_context_refs(target)
        {
            return proj.frame_id;
        }
        0
    }

    pub fn load_frame(&self, frame_id: u64) -> Option<StoredFrame> {
        if frame_id == 0 {
            return None;
        }
        let &rec_idx = self.index.frames.get(&frame_id)?;
        let JournalRecord::Frame { payload, .. } = &self.records[rec_idx] else {
            return None;
        };
        decode(&mut self.reader(), payload).ok()
    }

    pub fn active_branch_name(&self) -> Option<String> {
        self.index
            .branch_names
            .get(&self.info.active_branch)
            .cloned()
            .flatten()
    }

    /// Projected event IDs corresponding 1-to-1 with `project_context_at(target).messages`.
    /// Each entry is the `EventId` of the structural node (or `origin` for compaction items),
    /// or `None` for synthetic compaction items without an origin event.
    pub fn projected_event_ids_at(
        &self,
        target: EventId,
    ) -> Result<Vec<Option<EventId>>, JournalError> {
        let mut ids = Vec::new();
        for id in self.context_path(target)? {
            match self.node(id)? {
                JournalRecord::Message { .. } | JournalRecord::BranchSummary { .. } => {
                    ids.push(Some(id));
                }
                JournalRecord::Compaction { head, tail, .. } => {
                    for item in head.iter().chain(tail).rev() {
                        match item {
                            ContextItemRef::Existing(origin) => ids.push(Some(*origin)),
                            ContextItemRef::Transformed { origin, .. } => ids.push(*origin),
                        }
                    }
                    break;
                }
                _ => unreachable!(),
            }
        }
        ids.reverse();
        Ok(ids)
    }

    /// Like `projected_event_ids_at`, but maps origin-less compaction items to
    /// their enclosing `Compaction` node so every projected message has a valid
    /// navigable `EventId`.
    fn projected_structural_event_ids_at(
        &self,
        target: EventId,
    ) -> Result<Vec<EventId>, JournalError> {
        let mut ids = Vec::new();
        for id in self.context_path(target)? {
            match self.node(id)? {
                JournalRecord::Message { .. } | JournalRecord::BranchSummary { .. } => {
                    ids.push(id);
                }
                JournalRecord::Compaction { head, tail, .. } => {
                    for item in head.iter().chain(tail).rev() {
                        match item {
                            ContextItemRef::Existing(origin) => ids.push(*origin),
                            ContextItemRef::Transformed { origin, .. } => {
                                ids.push(origin.unwrap_or(id));
                            }
                        }
                    }
                    break;
                }
                _ => unreachable!(),
            }
        }
        ids.reverse();
        Ok(ids)
    }

    pub fn parent_of(&self, id: EventId) -> Result<EventId, JournalError> {
        if id == ROOT_EVENT_ID {
            return Ok(ROOT_EVENT_ID);
        }
        match self.node(id)? {
            JournalRecord::Message { parent_id, .. }
            | JournalRecord::Compaction { parent_id, .. }
            | JournalRecord::BranchSummary { parent_id, .. } => Ok(*parent_id),
            _ => Err(JournalError::Invalid("invalid structural node")),
        }
    }

    fn branch_nodes_for_anchor(&self, anchor: EventId) -> Result<Vec<EventId>, JournalError> {
        let mut set = HashSet::new();
        let mut ordered = Vec::new();
        let mut push_path = |tip: EventId| -> Result<(), JournalError> {
            if tip == ROOT_EVENT_ID {
                return Ok(());
            }
            for id in self.context_path(tip)? {
                if set.insert(id) {
                    ordered.push(id);
                }
            }
            Ok(())
        };

        let effective = if anchor == ROOT_EVENT_ID {
            self.info.active_cursor
        } else {
            anchor
        };
        push_path(effective)?;

        // Checkpoints carrying `JournalRecord::Subagent` often attach to a node
        // *after* the launch node on the same branch (e.g., at turn end or on the
        // branch head / active cursor). Include the branch head and active tip if
        // `anchor` is an ancestor of them.
        if effective != ROOT_EVENT_ID {
            let active_tip = self.info.active_cursor;
            if active_tip != ROOT_EVENT_ID
                && active_tip != effective
                && let Ok(active_path) = self.context_path(active_tip)
                && active_path.contains(&effective)
            {
                for id in active_path {
                    if set.insert(id) {
                        ordered.push(id);
                    }
                }
            }
            if let Ok(rec) = self.node(effective) {
                let branch_id = match rec {
                    JournalRecord::Message { branch_id, .. }
                    | JournalRecord::Compaction { branch_id, .. }
                    | JournalRecord::BranchSummary { branch_id, .. } => Some(*branch_id),
                    _ => None,
                };
                if let Some(branch_head) = branch_id.and_then(|b| self.branch_head_id(b))
                    && branch_head != ROOT_EVENT_ID
                    && branch_head != effective
                    && let Ok(head_path) = self.context_path(branch_head)
                    && head_path.contains(&effective)
                {
                    for id in head_path {
                        if set.insert(id) {
                            ordered.push(id);
                        }
                    }
                }
            }
        }
        Ok(ordered)
    }

    /// Return all `parent_tool_id`s that have saved `JournalRecord::Subagent` transcripts
    /// along the branch containing `anchor`.
    pub fn subagent_ids_for_branch(&self, anchor: EventId) -> Result<Vec<String>, JournalError> {
        let nodes = self.branch_nodes_for_anchor(anchor)?;
        let mut ids = Vec::new();
        let mut seen = HashSet::new();
        for node_id in nodes {
            if let Some(indices) = self.index.subagents_by_node.get(&node_id) {
                for &rec_idx in indices {
                    if let JournalRecord::Subagent { parent_tool_id, .. } = &self.records[rec_idx]
                        && seen.insert(parent_tool_id.as_str())
                    {
                        ids.push(parent_tool_id.clone());
                    }
                }
            }
        }
        Ok(ids)
    }

    /// Load the latest saved `JournalRecord::Subagent` transcript matching `parent_tool_id`
    /// verbatim along the branch containing `anchor`. Never guesses by description.
    pub fn load_subagent_transcript(
        &self,
        anchor: EventId,
        parent_tool_id: &str,
    ) -> Result<Option<Vec<Value>>, JournalError> {
        if parent_tool_id.trim().is_empty() {
            return Ok(None);
        }
        let nodes = self.branch_nodes_for_anchor(anchor)?;
        let mut best: Option<(usize, &PayloadRef)> = None;
        for node_id in nodes {
            if let Some(indices) = self.index.subagents_by_node.get(&node_id) {
                for &rec_idx in indices {
                    if let JournalRecord::Subagent {
                        parent_tool_id: rec_id,
                        payload,
                        ..
                    } = &self.records[rec_idx]
                        && rec_id == parent_tool_id
                    {
                        match best {
                            Some((prev_idx, _)) if prev_idx >= rec_idx => {}
                            _ => best = Some((rec_idx, payload)),
                        }
                    }
                }
            }
        }
        let Some((_, payload)) = best else {
            return Ok(None);
        };
        let mut reader = self.reader();
        let decoded: Value = decode(&mut reader, payload)?;
        match decoded {
            Value::Array(messages) => Ok(Some(messages)),
            _ => Ok(None),
        }
    }

    pub fn has_nodes(&self) -> bool {
        !self.index.nodes.is_empty()
    }

    fn next_frame(&self) -> u64 {
        self.index.max_frame_id.saturating_add(1)
    }

    /// Include only committed journal bytes and referenced pack ranges, never abandoned writes.
    pub fn tree_bundle(&self) -> Result<Value, JournalError> {
        let mut journal = String::new();
        File::open(jsonl_path(&self.dir, self.info.session_id))?
            .take(self.info.journal_end)
            .read_to_string(&mut journal)?;
        if journal.len() as u64 != self.info.journal_end {
            return Err(JournalError::Invalid("truncated journal"));
        }
        let objects = self
            .dir
            .join(OBJECTS)
            .join(self.info.session_id.to_string());
        let mut payloads = Vec::new();
        let mut seen = HashSet::new();
        let mut add = |payload: &PayloadRef| -> Result<(), JournalError> {
            let blobs = match payload {
                PayloadRef::Inline(_) => return Ok(()),
                PayloadRef::Blob(blob) => std::slice::from_ref(blob),
                PayloadRef::Chunks(blobs) => blobs.as_slice(),
            };
            for blob in blobs {
                if !seen.insert((blob.pack_id, blob.offset)) {
                    continue;
                }
                if blob.encoded_len as usize > PACK_CHUNK_BYTES {
                    return Err(JournalError::Invalid("invalid blob length"));
                }
                let mut file = File::open(objects.join(format!("{:06}.pack", blob.pack_id)))?;
                file.seek(SeekFrom::Start(blob.offset))?;
                let mut bytes = vec![0; blob.encoded_len as usize];
                file.read_exact(&mut bytes)?;
                if checksum(&bytes) != blob.checksum {
                    return Err(JournalError::Invalid("pack checksum mismatch"));
                }
                payloads.push(json!({"reference":blob, "bytes":bytes}));
            }
            Ok(())
        };
        for record in &self.records {
            match record {
                JournalRecord::Frame { payload, .. }
                | JournalRecord::Message { payload, .. }
                | JournalRecord::BranchSummary { payload, .. }
                | JournalRecord::Output { payload, .. }
                | JournalRecord::Subagent { payload, .. }
                | JournalRecord::Checkpoint { payload, .. } => add(payload)?,
                JournalRecord::Compaction { head, tail, .. } => {
                    for item in head.iter().chain(tail) {
                        if let ContextItemRef::Transformed { payload, .. } = item {
                            add(payload)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(
            json!({"format":"maki.session.tree.v4","session_id":self.info.session_id,"journal":journal,"payloads":payloads}),
        )
    }
}

/// O(1) direct seek to a single committed record's JSON payload.
/// Returns `Ok(None)` for `Compaction` nodes that reference `Existing` events
/// (callers with an open store can fall back to `load_node_payload`).
pub fn load_node_payload_at_offset(
    dir: &Path,
    session_id: MakiId,
    offset: u64,
    len: u32,
) -> Result<Option<Value>, JournalError> {
    let record = read_record_at(&jsonl_path(dir, session_id), offset, len)?;
    let mut reader = PackReader::new(dir, session_id);
    match record {
        JournalRecord::Message { payload, .. }
        | JournalRecord::BranchSummary { payload, .. } => Ok(Some(decode(&mut reader, &payload)?)),
        JournalRecord::Compaction { head, tail, .. } => {
            let mut messages = Vec::with_capacity(head.len() + tail.len());
            for item in head.iter().chain(&tail) {
                match item {
                    ContextItemRef::Transformed { payload, .. } => {
                        messages.push(decode(&mut reader, payload)?);
                    }
                    ContextItemRef::Existing(_) => return Ok(None),
                }
            }
            Ok(Some(Value::Array(messages)))
        }
        _ => Ok(None),
    }
}

/// Load the latest saved `JournalRecord::Subagent` transcript matching `parent_tool_id`
/// verbatim from a session on disk without holding a live writer claim.
pub fn load_subagent_transcript_from_dir(
    dir: &Path,
    session_id: MakiId,
    anchor: EventId,
    parent_tool_id: &str,
) -> Result<Option<Vec<Value>>, JournalError> {
    let store = SessionHistoryStore::read_only_inspect(dir, session_id)?;
    store.load_subagent_transcript(anchor, parent_tool_id)
}

/// Extract unambiguous subagent task IDs (e.g. `session-...` or `(task <id>)` or `[agent: ... (<id>)]`)
/// from a receipt or tool result text. Never guesses by description.
pub fn extract_task_ids_from_text(text: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let mut push = |candidate: &str| {
        let trimmed = candidate.trim();
        if !trimmed.is_empty()
            && !trimmed.contains(char::is_whitespace)
            && !ids.iter().any(|existing| existing == trimmed)
        {
            ids.push(trimmed.to_owned());
        }
    };

    // Match `(task <id>)` tags produced by receipt_tag / batch tool_label.
    let mut rest = text;
    while let Some(idx) = rest.find("(task ") {
        let after = &rest[idx + 6..];
        if let Some(end) = after.find(')') {
            push(&after[..end]);
            rest = &after[end + 1..];
        } else {
            break;
        }
    }

    // Match `[agent: alias (<id>)]` or `[agent: <id>]` footers.
    rest = text;
    while let Some(idx) = rest.find("[agent: ") {
        let after = &rest[idx + 8..];
        if let Some(end) = after.find(']') {
            let inside = after[..end].trim();
            if let Some(open) = inside.rfind('(')
                && inside.ends_with(')')
            {
                push(&inside[open + 1..inside.len() - 1]);
            } else {
                push(inside);
            }
            rest = &after[end + 1..];
        } else {
            break;
        }
    }

    // Match explicit `session-<id>` tokens.
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if text[i..].starts_with("session-") {
            let start = i;
            i += 8;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-' || bytes[i] == b'_')
            {
                i += 1;
            }
            if i > start + 8 {
                push(&text[start..i]);
            }
        } else {
            i += text[i..].chars().next().map_or(1, char::len_utf8);
        }
    }

    ids
}

/// O(1) seek-based preview text for a single committed record at `(offset, len)`.
pub fn load_preview_at_offset(
    dir: &Path,
    session_id: MakiId,
    offset: u64,
    len: u32,
) -> Result<String, JournalError> {
    let record = read_record_at(&jsonl_path(dir, session_id), offset, len)?;
    let mut reader = PackReader::new(dir, session_id);
    match record {
        JournalRecord::Message {
            payload, preview, ..
        }
        | JournalRecord::BranchSummary {
            payload,
            summary_preview: preview,
            ..
        } => {
            let value: Value = decode(&mut reader, &payload)?;
            let (_, text, _, _) = message_details(&value);
            if text.is_empty() { Ok(preview) } else { Ok(text) }
        }
        JournalRecord::Compaction { preview, .. } => Ok(preview),
        _ => Ok(String::new()),
    }
}

fn decode<T: DeserializeOwned>(
    reader: &mut PackReader,
    payload: &PayloadRef,
) -> Result<T, JournalError> {
    Ok(serde_json::from_slice(&reader.read_payload(payload)?)?)
}

#[cfg(test)]
fn write_json(tx: &mut Transaction<'_>, value: &Value) -> Result<PayloadRef, JournalError> {
    tx.write_payload(&serde_json::to_vec(value)?)
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn write_json_dedup(
    tx: &mut Transaction<'_>,
    value: &Value,
    seen_packs: &mut HashMap<[u8; 32], PayloadRef>,
) -> Result<PayloadRef, JournalError> {
    let bytes = serde_json::to_vec(value)?;
    let digest = sha256_bytes(&bytes);
    if let Some(existing) = seen_packs.get(&digest) {
        return Ok(existing.clone());
    }
    let payload = tx.write_payload(&bytes)?;
    if !matches!(payload, PayloadRef::Inline(_)) {
        seen_packs.insert(digest, payload.clone());
    }
    Ok(payload)
}

fn json_map_superset(sup: &Value, sub: &Value) -> bool {
    let Some(sub_map) = sub.as_object() else {
        return true;
    };
    let Some(sup_map) = sup.as_object() else {
        return sub_map.is_empty();
    };
    sub_map.iter().all(|(k, v)| sup_map.get(k) == Some(v))
}

fn checkpoint_keys_superset(sup: &Value, sub: &Value) -> bool {
    ["token_usage", "subagents", "usage_by_spec"]
        .into_iter()
        .all(|k| sub.get(k).is_none() || sup.get(k).is_some())
}

// A legacy window is a complete context, not a suffix of the previous one.
// Keep its structural ancestry but stop projection at an empty context recipe.
fn append_snapshot(
    tx: &mut Transaction<'_>,
    info: &CommitInfo,
    old: &Value,
    doc: &Value,
    (next_frame, write_frame): (u64, bool),
) -> Result<(), JournalError> {
    let mut seen_packs = HashMap::new();
    let mut clean_messages = HashMap::new();
    append_snapshot_dedup(
        tx,
        info,
        old,
        doc,
        (next_frame, write_frame),
        &mut seen_packs,
        &mut clean_messages,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_snapshot_dedup(
    tx: &mut Transaction<'_>,
    info: &CommitInfo,
    old: &Value,
    doc: &Value,
    (next_frame, write_frame): (u64, bool),
    seen_packs: &mut HashMap<[u8; 32], PayloadRef>,
    clean_messages: &mut HashMap<[u8; 32], EventId>,
    reuse_clean_messages: bool,
) -> Result<(), JournalError> {
    let messages = doc["messages"].as_array().ok_or(INVALID_WINDOW)?;
    let model = doc["model"].as_str().ok_or(INVALID_WINDOW)?;
    let cwd = doc["cwd"].as_str().ok_or(INVALID_WINDOW)?;
    let ts = doc["updated_at"].as_u64().ok_or(INVALID_WINDOW)?;
    let frame_id = if doc["frame"].is_null() {
        0
    } else {
        if write_frame {
            let frame = StoredFrame::deserialize(&doc["frame"])?;
            tx.append_frame(next_frame, &frame, model.into())?;
        }
        next_frame
    };
    let branch_id = info.active_branch;
    let mut parent = info.active_cursor;
    let mut id = info.last_event_id;
    let prefix = old["messages"].as_array().filter(|prev| {
        messages.starts_with(prev)
            && old["frame"] == doc["frame"]
            && json_map_superset(&doc["tool_outputs"], &old["tool_outputs"])
            && json_map_superset(&doc["subagent_messages"], &old["subagent_messages"])
            && checkpoint_keys_superset(doc, old)
    });
    let reset = prefix.is_none() && parent != ROOT_EVENT_ID;
    let mut msg_start = prefix.map_or(0, Vec::len);
    if reset || (messages.is_empty() && parent == ROOT_EVENT_ID) {
        let mut head = Vec::new();
        if reset && reuse_clean_messages && !clean_messages.is_empty() {
            let hashes: Vec<Option<[u8; 32]>> = messages
                .iter()
                .map(|m| serde_json::to_vec(m).ok().map(|b| sha256_bytes(&b)))
                .collect();
            if let Some(reuse_end) = hashes
                .iter()
                .rposition(|h| h.is_some_and(|digest| clean_messages.contains_key(&digest)))
            {
                for (message, hash) in messages[..=reuse_end].iter().zip(&hashes[..=reuse_end]) {
                    if let Some(orig_id) = hash.and_then(|d| clean_messages.get(&d).copied()) {
                        head.push(ContextItemRef::Existing(orig_id));
                    } else {
                        let payload = write_json_dedup(tx, message, seen_packs)?;
                        head.push(ContextItemRef::Transformed {
                            origin: None,
                            payload,
                        });
                    }
                }
                msg_start = reuse_end + 1;
            }
        }
        id += 1;
        tx.append(JournalRecord::Compaction {
            id,
            parent_id: parent,
            branch_id,
            ts,
            source_tip: parent,
            reason: "window".into(),
            frame_id,
            head,
            tail: vec![],
            carry_from: 0,
            lead: 0,
            tokens_before: 0,
            tokens_after: 0,
            preview: "Context window".into(),
        })?;
        parent = id;
    }
    let slice = &messages[msg_start..];
    for (idx, message) in slice.iter().enumerate() {
        id += 1;
        let (role, preview, files, tools, flags) = message_details_with_flags(message);
        let bytes = serde_json::to_vec(message)?;
        let digest = sha256_bytes(&bytes);
        let payload = if let Some(existing) = seen_packs.get(&digest) {
            existing.clone()
        } else {
            let p = tx.write_payload(&bytes)?;
            if !matches!(p, PayloadRef::Inline(_)) {
                seen_packs.insert(digest, p.clone());
            }
            p
        };
        tx.append(JournalRecord::Message {
            id,
            parent_id: parent,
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
        parent = id;
        // Every non-tip message has no attached outputs/subagents/checkpoints,
        // so later compaction windows can safely reuse it via `Existing(id)`.
        if reuse_clean_messages && idx + 1 < slice.len() {
            clean_messages.entry(digest).or_insert(id);
        }
    }
    for (key, output) in doc["tool_outputs"].as_object().into_iter().flatten() {
        if !reset && old["tool_outputs"].get(key) == Some(output) {
            continue;
        }
        let payload = write_json_dedup(tx, output, seen_packs)?;
        tx.append(JournalRecord::Output {
            seq: tx.next_seq(),
            node_id: parent,
            tool_use_id: key.clone(),
            tool_name: output["name"].as_str().unwrap_or_default().into(),
            is_error: output["is_error"].as_bool().unwrap_or(false),
            preview: String::new(),
            payload,
        })?;
    }
    for (key, sub) in doc["subagent_messages"].as_object().into_iter().flatten() {
        if !reset && old["subagent_messages"].get(key) == Some(sub) {
            continue;
        }
        let payload = write_json_dedup(tx, sub, seen_packs)?;
        tx.append(JournalRecord::Subagent {
            seq: tx.next_seq(),
            node_id: parent,
            parent_tool_id: key.clone(),
            payload,
        })?;
    }
    let mut extra = json!({});
    for key in ["token_usage", "subagents", "usage_by_spec"] {
        if let Some(value) = doc.get(key) {
            extra[key] = value.clone();
        }
    }
    let payload = write_json_dedup(tx, &extra, seen_packs)?;
    tx.append(JournalRecord::Checkpoint {
        seq: tx.next_seq(),
        node_id: parent,
        payload,
    })?;
    tx.append(JournalRecord::Meta {
        seq: tx.next_seq(),
        title: doc["title"].as_str().unwrap_or(DEFAULT_TITLE).into(),
        updated_at: ts,
        cwd: Some(cwd.into()),
        model: Some(model.into()),
        session_meta: Some(SessionMeta::deserialize(doc)?),
    })
}

fn legacy_snapshot(records: Vec<Value>) -> Result<Value, JournalError> {
    let mut doc = json!({"messages":[],"frame":null,"tool_outputs":{},"subagent_messages":{},"title":DEFAULT_TITLE});
    for mut record in records {
        match record["t"].as_str() {
            Some("header") => {
                for key in ["model", "cwd", "created_at"] {
                    doc[key] = record[key].take();
                }
                doc["updated_at"] = doc["created_at"].clone();
            }
            Some("msg") => doc["messages"]
                .as_array_mut()
                .ok_or(INVALID_WINDOW)?
                .push(record["d"].take()),
            Some("frame") => {
                doc["frame"] = serde_json::to_value(serde_json::from_value::<StoredFrame>(
                    record["d"].take(),
                )?)?
            }
            Some("out") => {
                let data = record["d"].take();
                doc["tool_outputs"][record["id"].as_str().ok_or(INVALID_WINDOW)?] = data;
            }
            Some("sub_msg") => {
                let data = record["d"].take();
                let sub =
                    &mut doc["subagent_messages"][record["sub"].as_str().ok_or(INVALID_WINDOW)?];
                if sub.is_null() {
                    *sub = json!([]);
                }
                sub.as_array_mut().ok_or(INVALID_WINDOW)?.push(data);
            }
            Some("meta") => {
                // Meta records replace, rather than merge with, earlier drafts and settings.
                doc.as_object_mut().ok_or(INVALID_WINDOW)?.retain(|key, _| {
                    matches!(
                        key.as_str(),
                        "messages"
                            | "frame"
                            | "tool_outputs"
                            | "subagent_messages"
                            | "model"
                            | "cwd"
                            | "created_at"
                    )
                });
                if let Value::Object(fields) = record {
                    doc.as_object_mut().ok_or(INVALID_WINDOW)?.extend(fields);
                }
            }
            _ => return Err(INVALID_WINDOW),
        }
    }
    if let Some(bare) = doc.get("usage_by_model") {
        let mut rows = doc
            .get("usage_by_spec")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or_default();
        rekey_bare_usage(
            doc["model"].as_str().ok_or(INVALID_WINDOW)?,
            &mut rows,
            serde_json::from_value(bare.clone())?,
        );
        doc["usage_by_spec"] = json!(rows);
    }
    Ok(doc)
}

struct LegacyWindowEvents {
    tip: EventId,
    by_msg_index: Vec<EventId>,
}

fn stage_legacy(
    dir: &Path,
    id: MakiId,
    dest: &Path,
) -> Result<HashMap<Option<u64>, LegacyWindowEvents>, JournalError> {
    let mut windows: Vec<(Option<u64>, Vec<Value>)> = Vec::new();
    let mut current_seq: Option<u64> = None;
    let mut records = Vec::new();
    read_legacy_session_events(dir, id, |window, record| {
        if record["t"] == "header" && !records.is_empty() {
            windows.push((current_seq, std::mem::take(&mut records)));
        }
        current_seq = window.seq;
        records.push(record);
    })?;
    windows.push((current_seq, records));
    let mut window_seqs = Vec::with_capacity(windows.len());
    let mut entry_kinds = Vec::with_capacity(windows.len());
    let mut docs = Vec::with_capacity(windows.len());
    for (seq, recs) in windows {
        let kinds: Vec<bool> = recs
            .iter()
            .filter_map(|r| match r["t"].as_str() {
                Some("msg") => Some(true),
                Some("sub_msg") => Some(false),
                _ => None,
            })
            .collect();
        window_seqs.push(seq);
        entry_kinds.push(kinds);
        docs.push(legacy_snapshot(recs)?);
    }
    let current = docs.last().ok_or(INVALID_WINDOW)?;
    let mut writer = JournalWriter::open_or_recover(
        dest,
        id,
        current["cwd"].as_str().ok_or(INVALID_WINDOW)?,
        current["model"].as_str().ok_or(INVALID_WINDOW)?,
        current["created_at"].as_u64().ok_or(INVALID_WINDOW)?,
    )?;
    let mut commits = Vec::with_capacity(docs.len());
    let mut seen_frames: HashMap<[u8; 32], u64> = HashMap::new();
    let mut next_frame_id = 1u64;
    let mut seen_packs: HashMap<[u8; 32], PayloadRef> = HashMap::new();
    let mut clean_messages: HashMap<[u8; 32], EventId> = HashMap::new();
    let mut prev_doc = &Value::Null;
    for doc in &docs {
        let info = writer.commit_info().clone();
        let frame_arg = if doc["frame"].is_null() {
            (0, false)
        } else {
            let digest = sha256_bytes(&serde_json::to_vec(&doc["frame"])?);
            if let Some(&fid) = seen_frames.get(&digest) {
                (fid, false)
            } else {
                let fid = next_frame_id;
                next_frame_id += 1;
                seen_frames.insert(digest, fid);
                (fid, true)
            }
        };
        let mut tx = writer.begin_tx();
        append_snapshot_dedup(
            &mut tx,
            &info,
            prev_doc,
            doc,
            frame_arg,
            &mut seen_packs,
            &mut clean_messages,
            true,
        )?;
        let committed = tx.commit()?;
        commits.push((committed.active_cursor, committed.r#gen));
        prev_doc = doc;
    }
    drop(writer);
    let view = SessionHistoryStore::inspect(dest, id)?;
    let mut hit_map = HashMap::with_capacity(docs.len());
    for (((tip, commit_gen), doc), (seq, kinds)) in commits
        .into_iter()
        .zip(docs)
        .zip(window_seqs.into_iter().zip(entry_kinds))
    {
        let result = view.snapshot_at_commit(tip, commit_gen)?;
        if SessionMeta::deserialize(&result)? != SessionMeta::deserialize(&doc)? {
            return Err(JournalError::Invalid("legacy settings mismatch"));
        }
        for key in [
            "cwd",
            "model",
            "updated_at",
            "messages",
            "frame",
            "tool_outputs",
            "subagent_messages",
            "subagents",
            "token_usage",
            "usage_by_spec",
        ] {
            if result[key] != doc[key] {
                return Err(JournalError::Invalid("legacy round-trip mismatch"));
            }
        }
        let projected = view.projected_structural_event_ids_at(tip)?;
        let mut msg_pos = 0usize;
        let mut by_msg_index = Vec::with_capacity(kinds.len());
        for is_msg in kinds {
            if is_msg {
                by_msg_index.push(*projected.get(msg_pos).ok_or(INVALID_WINDOW)?);
                msg_pos += 1;
            } else {
                by_msg_index.push(tip);
            }
        }
        hit_map.insert(seq, LegacyWindowEvents { tip, by_msg_index });
    }
    Ok(hit_map)
}

// The streaming scanner numbers legacy messages from zero in each window.
// Translate hits to the exact migrated event IDs produced by `stage_legacy`.
fn map_legacy_hits(dir: &Path, id: MakiId, hits: &mut [SearchHit]) -> Result<(), JournalError> {
    let stage = TempDir::new()?;
    let windows = stage_legacy(dir, id, stage.path())?;
    for hit in hits {
        let window = windows.get(&hit.archive_seq).ok_or(INVALID_WINDOW)?;
        let node = if hit.role == "tool" {
            Some(&window.tip)
        } else {
            window.by_msg_index.get(hit.event_id as usize)
        };
        hit.event_id = *node.ok_or(INVALID_WINDOW)?;
        hit.branch_name = Some("main".into());
    }
    Ok(())
}

#[derive(Debug, Serialize)]
pub struct SessionMatch {
    pub session_id: MakiId,
    pub event_id: Option<EventId>,
    pub branch: Option<String>,
    pub role: String,
    pub snippet: String,
}

pub async fn search(
    dir: PathBuf,
    cwd: PathBuf,
    raw: String,
    global: bool,
    full_text: bool,
    limit: usize,
) -> Result<Vec<SessionMatch>, String> {
    let mut query = CatalogQuery::parse(&raw);
    if !global {
        query.cwd.push(".".into());
    }
    let deep = full_text || query.deep_text_explicit;
    let (dir, query, candidates, mut results) = spawn_blocking(move || {
        let ctx = QueryContext::with_now(
            Some(cwd.to_string_lossy().into_owned()),
            detect_repo_root(&cwd),
        );
        let catalog = if catalog_path(&dir).exists() {
            SessionCatalog::open_or_load(&dir)
        } else {
            SessionCatalog::rebuild_from_sessions_dir(&dir)
        }
        .map_err(|e| e.to_string())?;
        let mut results = Vec::new();
        let mut candidates = Vec::new();
        if deep {
            candidates = catalog.candidates_for_deep_search(&query, &ctx);
        } else {
            for hit in catalog
                .filter_and_rank(&query, &ctx)
                .into_iter()
                .take(limit)
            {
                results.push(SessionMatch {
                    session_id: hit.entry.id,
                    event_id: None,
                    branch: None,
                    role: "session".into(),
                    snippet: hit.entry.title,
                });
            }
        }
        Ok::<_, String>((dir, query, candidates, results))
    })
    .await
    .map_err(|e| e.to_string())??;
    if !deep || limit == 0 {
        return Ok(results);
    }
    let cancel = CancellationToken::new();
    let _guard = cancel.clone().drop_guard();
    let formats: HashMap<_, _> = candidates
        .iter()
        .map(|entry| (entry.id, (entry.format_version, entry.branch_count)))
        .collect();
    let mut request = DeepSearchRequest::new(candidates, query, dir.clone(), cancel);
    request.max_hits = limit;
    request.max_hits_per_session = limit;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let worker = StreamingDeepSearch::new().start(request, tx);
    let mut matches = Vec::new();
    while let Some(update) = rx.recv().await {
        if let SearchUpdate::Hits(hits) = update {
            matches.extend(hits);
        }
    }
    worker.await.map_err(|e| e.to_string())?;
    spawn_blocking(move || {
        for hits in matches.chunk_by_mut(|a, b| a.session_id == b.session_id) {
            let id = hits[0].session_id;
            let (version, branches) = formats[&id];
            if version < JOURNAL_VERSION {
                map_legacy_hits(&dir, id, hits).map_err(|e| e.to_string())?;
            } else if branches == 1 {
                for hit in hits {
                    hit.branch_name.get_or_insert_with(|| "main".into());
                }
            } else if hits.iter().any(|hit| hit.branch_name.is_none()) {
                let store =
                    SessionHistoryStore::read_only_inspect(&dir, id).map_err(|e| e.to_string())?;
                for hit in hits {
                    if hit.branch_name.is_none()
                        && let Ok(
                            JournalRecord::Message { branch_id, .. }
                            | JournalRecord::Compaction { branch_id, .. }
                            | JournalRecord::BranchSummary { branch_id, .. },
                        ) = store.node(hit.event_id)
                    {
                        hit.branch_name = Some(branch_id.to_string());
                    }
                }
            }
        }
        results.extend(matches.into_iter().map(|hit| SessionMatch {
            session_id: hit.session_id,
            event_id: Some(hit.event_id),
            branch: hit.branch_name,
            role: hit.role,
            snippet: hit.snippet,
        }));
        Ok(results)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::{SessionHistoryStore, index_path, search};
    use crate::catalog::SessionCatalog;
    use crate::frame::StoredFrame;
    use crate::id::MakiId;
    use crate::journal::{
        ContextItemRef, JournalRecord, JournalWriter, LabelTarget, MAIN_BRANCH_ID, NodeFlags,
        NodeRole,
    };
    use crate::pack::{PACK_INLINE_THRESHOLD, PayloadRef};
    use crate::sessions::{Session, SessionClaim, jsonl_path};
    use crate::tree_index::TreeIndex;
    use serde_json::{Value, json};
    use std::fs;
    use tempfile::tempdir;

    type Saved = Session<Value, Value, Value>;

    #[tokio::test]
    async fn migrate_archive_inspect_and_continue_without_flattening_the_tree() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let mut session = Saved::new("model", "/project");
        let id = session.id;
        let claim = SessionClaim::acquire_in(id, dir).unwrap();
        let large =
            json!({"role":"user", "content":[{"type":"text","text":"original".repeat(2048)}]});
        session.push_message(large.clone());
        session.save_to(&claim, dir).unwrap();
        let current = json!({"role":"user", "content":[{"type":"text","text":"needle"}]});
        session.replace_messages(vec![current.clone()]);
        let frame = StoredFrame::new("system".into(), "fingerprint".into(), None, vec![]);
        session.set_frame(Some(frame.clone().into()));
        session.save_to(&claim, dir).unwrap();
        let path = jsonl_path(dir, id);
        let before = fs::read(&path).unwrap();
        let view = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        let cursor = view.commit_info().active_cursor;
        let hits = search(
            dir.into(),
            "/project".into(),
            "text:needle".into(),
            false,
            false,
            3,
        )
        .await
        .unwrap();
        assert_eq!(hits[0].event_id, Some(cursor));
        assert_eq!(view.load_node_payload(1).unwrap(), large);
        assert_eq!(view.open_tree_index().unwrap().rows().len(), 3);
        assert_eq!(fs::read(&path).unwrap(), before);
        assert!(!index_path(dir, id).exists());
        let mut store = SessionHistoryStore::open_claimed(dir, claim.clone(), "", "", 0).unwrap();
        assert_eq!(
            fs::read(dir.join("archive").join(id.to_string()).join("pre-v4.bak")).unwrap(),
            before
        );
        assert_eq!(store.commit_info().active_cursor, cursor);
        let restored: Saved = store.session_at(cursor).unwrap();
        assert_eq!(restored.messages(), &[current]);
        assert_eq!(restored.frame().unwrap().as_ref(), &frame);
        let bundle = store.tree_bundle().unwrap();
        let copy = tempdir().unwrap();
        fs::write(
            jsonl_path(copy.path(), id),
            bundle["journal"].as_str().unwrap(),
        )
        .unwrap();
        let objects = copy.path().join("objects").join(id.to_string());
        fs::create_dir_all(&objects).unwrap();
        let bytes: Vec<u8> =
            serde_json::from_value(bundle["payloads"][0]["bytes"].clone()).unwrap();
        fs::write(objects.join("000000.pack"), bytes).unwrap();
        assert_eq!(
            SessionHistoryStore::read_only_inspect(copy.path(), id)
                .unwrap()
                .load_node_payload(1)
                .unwrap(),
            large
        );
        store.open_tree_index().unwrap();
        store
            .set_label(LabelTarget::Node(1), "tag".into(), Some("kept".into()))
            .unwrap();
        store
            .apply_ops(|tx| {
                tx.append(JournalRecord::Branch {
                    seq: tx.next_seq(),
                    id: 2,
                    fork_point: 1,
                    name: Some("fork".into()),
                    created_at: 1,
                })
            })
            .unwrap();
        store.checkout(2, 1).unwrap();
        assert_eq!(store.branch_head("fork").unwrap(), 1);
        assert_eq!(store.branch_head("main").unwrap(), cursor);
        let mut resumed: Saved = store.session_at(1).unwrap();
        drop(store);
        resumed.push_message(json!({"role":"assistant","text":"reply"}));
        claim.persist(&resumed).unwrap();
        let mut store = SessionHistoryStore::open_claimed(dir, claim.clone(), "", "", 0).unwrap();
        let index = store.open_tree_index().unwrap();
        assert_eq!(index.labels_for_node(1).next(), Some(("tag", "kept")));
        assert_eq!(
            store
                .project_context_at(store.commit_info().active_cursor)
                .unwrap()
                .messages,
            resumed.messages()
        );
        store.checkout(MAIN_BRANCH_ID, cursor).unwrap();
        store
            .set_label(LabelTarget::Node(1), "tag".into(), None)
            .unwrap();
        assert!(store.open_tree_index().unwrap().all_labels().is_empty());
        let hits = search(
            dir.into(),
            "/project".into(),
            "text:needle".into(),
            false,
            false,
            3,
        )
        .await
        .unwrap();
        assert_eq!(hits[0].event_id, Some(cursor));
        drop(store);
        Saved::delete_from(&claim, dir).unwrap();
        assert!(!index_path(dir, id).exists());
        assert!(!dir.join("objects").join(id.to_string()).exists());
        assert!(SessionCatalog::open_or_load(dir).unwrap().is_empty());
    }

    #[test]
    fn read_only_compaction_uses_the_recipe_and_keeps_the_original_node() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let mut store =
            SessionHistoryStore::open_or_create(dir, id, "/project", "model", 1).unwrap();
        let original = json!({"role":"user","text":"question"});
        let summary = json!({"role":"assistant","text":"summary"});
        store
            .apply_ops(|tx| {
                let payload = super::write_json(tx, &original)?;
                tx.append(JournalRecord::Message {
                    id: 1,
                    parent_id: 0,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 1,
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                    frame_id: 0,
                    preview: "question".into(),
                    payload,
                    files: vec![],
                    tools: vec![],
                })?;
                let payload = super::write_json(tx, &summary)?;
                tx.append(JournalRecord::Compaction {
                    id: 2,
                    parent_id: 1,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 2,
                    source_tip: 1,
                    reason: "test".into(),
                    frame_id: 0,
                    head: vec![ContextItemRef::Transformed {
                        origin: None,
                        payload,
                    }],
                    tail: vec![ContextItemRef::Existing(1)],
                    carry_from: 1,
                    lead: 1,
                    tokens_before: 2,
                    tokens_after: 1,
                    preview: "summary".into(),
                })
            })
            .unwrap();
        let mut view = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        let context = view.project_context_at(2).unwrap();
        assert_eq!(view.load_node_payload(1).unwrap(), original);
        assert_eq!(context.messages, vec![summary, original]);
        assert_eq!((context.carry_from, context.lead), (1, 1));
        assert!(view.checkout(MAIN_BRANCH_ID, 1).is_err());
    }

    #[tokio::test]
    async fn catalog_follows_appends_and_rebuilds_with_project_scope() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let mut session = Saved::new("model", "/project");
        let claim = SessionClaim::acquire_in(session.id, dir).unwrap();
        claim.persist(&session).unwrap();
        session
            .push_message(json!({"role":"user","content":[{"type":"text","text":"searchable"}]}));
        claim.persist(&session).unwrap();
        let query = |cwd: &str, global| {
            search(
                dir.into(),
                cwd.into(),
                "searchable".into(),
                global,
                false,
                1,
            )
        };
        assert_eq!(
            query("/project", false).await.unwrap()[0].session_id,
            session.id
        );
        fs::remove_file(crate::catalog::catalog_path(dir)).unwrap();
        assert!(query("/other", false).await.unwrap().is_empty());
        assert_eq!(
            query("/other", true).await.unwrap()[0].session_id,
            session.id
        );
        let mut store = SessionHistoryStore::open_existing(dir, claim.clone()).unwrap();
        store
            .set_label(LabelTarget::Node(1), "tag".into(), Some("keep".into()))
            .unwrap();
        drop(store);
        session.push_message(json!({"role":"assistant","text":"reply"}));
        claim.persist(&session).unwrap();
        let view = SessionHistoryStore::read_only_inspect(dir, session.id).unwrap();
        assert_eq!(
            view.project_context_at(view.commit_info().active_cursor)
                .unwrap()
                .messages,
            session.messages()
        );
    }

    #[test]
    fn failed_migration_does_not_replace_current_file() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let path = jsonl_path(dir, id);
        let header = json!({"t":"header","v":2,"id":id,"cwd":"/","model":"m","created_at":1});
        let raw = format!("{header}\n{{\"t\":\"msg\"");
        fs::write(&path, &raw).unwrap();
        assert!(SessionHistoryStore::open_or_create(dir, id, "", "", 0).is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), raw);
    }

    #[test]
    fn p1_4_read_only_inspect_open_tree_index_never_writes_idx_file() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let mut store = SessionHistoryStore::open_or_create(dir, id, "/", "m", 1).unwrap();
        store
            .apply_ops(|tx| {
                let payload = super::write_json(tx, &json!({"role":"user","text":"hello"}))?;
                tx.append(JournalRecord::Message {
                    id: 1,
                    parent_id: crate::journal::ROOT_EVENT_ID,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 1000,
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                    frame_id: 0,
                    preview: "hello".into(),
                    payload,
                    files: vec![],
                    tools: vec![],
                })
            })
            .unwrap();
        drop(store);

        let idx = index_path(dir, id);
        let _ = fs::remove_file(&idx);
        assert!(!idx.exists());

        let ro = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        let tree_index = ro.open_tree_index().unwrap();
        assert_eq!(tree_index.rows().len(), 1);
        assert!(
            !idx.exists(),
            "read_only_inspect must NEVER write an .idx file to disk"
        );
    }

    #[test]
    fn incremental_apply_ops_persists_idx_and_supports_o1_seek_preview() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let mut store = SessionHistoryStore::open_or_create(dir, id, "/work", "m", 1).unwrap();
        let msg_json = json!({"role": "user", "text": "hello seek preview"});
        let info = store
            .apply_ops(|tx| {
                let payload = super::write_json(tx, &msg_json)?;
                tx.append(JournalRecord::Message {
                    id: 1,
                    parent_id: crate::journal::ROOT_EVENT_ID,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 1000,
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                    frame_id: 0,
                    preview: "hello seek preview".into(),
                    payload,
                    files: vec!["src/lib.rs".into()],
                    tools: vec![],
                })
            })
            .unwrap();

        let idx = index_path(dir, id);
        assert!(idx.exists(), "claimed structural apply_ops must persist .idx");

        let (fast_tree, fast_info) =
            crate::tree_index::TreeIndex::open_or_build_fast(dir, id, false).unwrap();
        assert_eq!(fast_info, info);
        assert_eq!(fast_tree.rows().len(), 1);
        let row = &fast_tree.rows()[0];
        assert!(row.journal_len > 0);

        let payload =
            super::load_node_payload_at_offset(dir, id, row.journal_offset, row.journal_len)
                .unwrap()
                .unwrap();
        assert_eq!(payload, msg_json);
        let preview =
            super::load_preview_at_offset(dir, id, row.journal_offset, row.journal_len).unwrap();
        assert_eq!(preview, "hello seek preview");

        // Verify incremental in-memory state matches a fresh inspect.
        let catalog_before = store.catalog_entry();
        let fresh = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        assert_eq!(catalog_before, fresh.catalog_entry());
        assert_eq!(store.open_tree_index().unwrap(), fresh.open_tree_index().unwrap());
    }

    #[test]
    fn stage_legacy_deduplicates_carried_messages_and_frames() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let mut session = Saved::new("model", "/project");
        let id = session.id;
        let claim = SessionClaim::acquire_in(id, dir).unwrap();
        let frame = StoredFrame::new("system prompt".repeat(200), "fp".into(), None, vec![]);
        session.set_frame(Some(frame.clone().into()));
        let carried_a = json!({"role": "user", "text": "carried message A".repeat(50)});
        let carried_b = json!({"role": "assistant", "text": "carried message B".repeat(50)});
        let dropped = json!({"role": "user", "text": "dropped early turn"});
        session.push_message(dropped);
        session.push_message(carried_a.clone());
        session.push_message(carried_b.clone());
        session.push_message(json!({"role": "user", "text": "window 0 tip"}));
        session.save_to(&claim, dir).unwrap();

        // Simulate compaction carrying over `carried_a` and `carried_b` with the same frame.
        let summary = json!({"role": "assistant", "text": "compaction summary"});
        let fresh_msg = json!({"role": "user", "text": "after compaction"});
        session.replace_messages(vec![
            summary.clone(),
            carried_a.clone(),
            carried_b.clone(),
            fresh_msg.clone(),
        ]);
        session.save_to(&claim, dir).unwrap();

        let store = SessionHistoryStore::open_claimed(dir, claim, "", "", 0).unwrap();
        let restored: Saved = store.session_at(store.commit_info().active_cursor).unwrap();
        assert_eq!(restored.messages(), &[summary, carried_a, carried_b, fresh_msg]);
        assert_eq!(restored.frame().unwrap().as_ref(), &frame);

        let frame_count = store
            .records
            .iter()
            .filter(|r| matches!(r, JournalRecord::Frame { .. }))
            .count();
        assert_eq!(frame_count, 1, "identical frame across windows must be written once");
        let existing_refs = store
            .records
            .iter()
            .filter_map(|r| match r {
                JournalRecord::Compaction { head, .. } => Some(
                    head.iter()
                        .filter(|item| matches!(item, ContextItemRef::Existing(_)))
                        .count(),
                ),
                _ => None,
            })
            .sum::<usize>();
        assert_eq!(
            existing_refs, 2,
            "carried-over non-tip messages must reuse Existing(event_id)"
        );
    }

    #[test]
    fn stage_legacy_verifies_consecutive_metadata_only_windows() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let archive_dir = dir.join("archive").join(id.to_string());
        fs::create_dir_all(&archive_dir).unwrap();

        let msg = json!({"role": "user", "text": "same message across windows"});
        let frame = StoredFrame::new("same frame".into(), "fp-same".into(), None, vec![]);
        let header = json!({
            "t": "header",
            "v": 3,
            "id": id.to_string(),
            "model": "model",
            "cwd": "/project",
            "created_at": 100,
        });
        let frame_rec = json!({"t": "frame", "d": frame});
        let msg_rec = json!({"t": "msg", "d": msg});

        let window0 = [
            header.clone(),
            frame_rec.clone(),
            msg_rec.clone(),
            json!({
                "t": "meta",
                "title": "First Title",
                "updated_at": 100,
                "input_draft": "draft one",
                "context_size": 10,
                "token_usage": {"input": 10},
            }),
        ]
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
            + "\n";
        let window1 = [
            header,
            frame_rec,
            msg_rec,
            json!({
                "t": "meta",
                "title": "Second Title",
                "updated_at": 200,
                "input_draft": "draft two",
                "context_size": 20,
                "token_usage": {"input": 20},
            }),
        ]
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
            + "\n";

        fs::write(archive_dir.join("1.jsonl"), window0).unwrap();
        fs::write(jsonl_path(dir, id), window1).unwrap();

        let view = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        let restored: Saved = view.session_at(view.commit_info().active_cursor).unwrap();
        assert_eq!(restored.title, "Second Title");
        assert_eq!(restored.meta.input_draft.as_deref(), Some("draft two"));
        assert_eq!(restored.meta.context_size, 20);
        assert_eq!(restored.messages(), std::slice::from_ref(&msg));

        let claim = SessionClaim::acquire_in(id, dir).unwrap();
        let migrated = SessionHistoryStore::open_claimed(dir, claim, "", "", 0).unwrap();
        let final_session: Saved = migrated
            .session_at(migrated.commit_info().active_cursor)
            .unwrap();
        assert_eq!(final_session.title, "Second Title");
        assert_eq!(final_session.meta.input_draft.as_deref(), Some("draft two"));
        assert_eq!(final_session.messages(), &[msg]);
    }

    #[tokio::test]
    async fn legacy_search_hit_mapping_matches_deduplicated_carried_messages() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let mut session = Saved::new("model", "/project");
        let id = session.id;
        let claim = SessionClaim::acquire_in(id, dir).unwrap();
        let frame = StoredFrame::new("system prompt".into(), "fp".into(), None, vec![]);
        session.set_frame(Some(frame.into()));

        let dropped = json!({"role": "user", "content": [{"type": "text", "text": "alpha_dropped_unique"}]});
        let carried_a = json!({"role": "user", "content": [{"type": "text", "text": "beta_carried_unique"}]});
        let carried_b = json!({"role": "assistant", "content": [{"type": "text", "text": "gamma_carried_unique"}]});
        let w0_tip = json!({"role": "user", "content": [{"type": "text", "text": "delta_tip_unique"}]});
        session.push_message(dropped.clone());
        session.push_message(carried_a.clone());
        session.push_message(carried_b.clone());
        session.push_message(w0_tip.clone());
        session.save_to(&claim, dir).unwrap();

        let summary = json!({"role": "assistant", "content": [{"type": "text", "text": "epsilon_summary_unique"}]});
        let fresh = json!({"role": "user", "content": [{"type": "text", "text": "zeta_fresh_unique"}]});
        session.replace_messages(vec![
            summary.clone(),
            carried_a.clone(),
            carried_b.clone(),
            fresh.clone(),
        ]);
        session.save_to(&claim, dir).unwrap();

        // Inspect migrated event IDs without modifying the legacy files yet.
        let view = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        let projected = view
            .projected_event_ids_at(view.commit_info().active_cursor)
            .unwrap();
        let compaction_id = view
            .records
            .iter()
            .find_map(|r| match r {
                JournalRecord::Compaction { id, .. } => Some(*id),
                _ => None,
            })
            .unwrap();
        // Projected messages in window 1: [summary (None -> compaction_id), carried_a (2), carried_b (3), fresh (6)]
        assert_eq!(projected.len(), 4);
        let carried_a_id = projected[1].unwrap();
        let carried_b_id = projected[2].unwrap();
        let fresh_id = projected[3].unwrap();
        assert_eq!(view.load_node_payload(carried_a_id).unwrap(), carried_a);
        assert_eq!(view.load_node_payload(carried_b_id).unwrap(), carried_b);
        assert_eq!(view.load_node_payload(fresh_id).unwrap(), fresh);

        for (needle, expected_id, expected_payload) in [
            ("alpha_dropped_unique", 1, Some(&dropped)),
            ("beta_carried_unique", carried_a_id, Some(&carried_a)),
            ("gamma_carried_unique", carried_b_id, Some(&carried_b)),
            ("epsilon_summary_unique", compaction_id, None),
            ("zeta_fresh_unique", fresh_id, Some(&fresh)),
        ] {
            let hits = search(
                dir.into(),
                "/project".into(),
                format!("text:{needle}"),
                false,
                false,
                5,
            )
            .await
            .unwrap();
            assert!(!hits.is_empty(), "expected search hit for {needle}");
            assert_eq!(
                hits[0].event_id,
                Some(expected_id),
                "search hit for {needle} mapped to wrong event_id"
            );
            if let Some(payload) = expected_payload {
                assert_eq!(&view.load_node_payload(expected_id).unwrap(), payload);
            }
        }
    }

    #[test]
    fn message_details_classifies_wire_messages_and_builds_previews() {
        let user_prompt = json!({
            "role": "user",
            "content": [{"type": "text", "text": "did we smoke it?"}]
        });
        assert_eq!(
            super::message_details(&user_prompt),
            (NodeRole::User, "did we smoke it?".into(), vec![], vec![])
        );

        let user_display = json!({
            "role": "user",
            "display_text": "short label",
            "content": [{"type": "text", "text": "expanded prompt"}]
        });
        assert_eq!(
            super::message_details(&user_display).1,
            "short label"
        );
        assert_eq!(super::message_details(&user_display).0, NodeRole::User);

        let image_only = json!({
            "role": "user",
            "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]
        });
        assert_eq!(
            super::message_details(&image_only),
            (NodeRole::User, "[image]".into(), vec![], vec![])
        );

        let tool_result = json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": "\n  ## bash output\nsecond line"
            }]
        });
        assert_eq!(
            super::message_details(&tool_result),
            (NodeRole::Tool, "## bash output".into(), vec![], vec![])
        );

        let context_update_flat = json!({
            "role": "user",
            "kind": "context_update",
            "facts": {},
            "content": [{"type": "text", "text": "Switched to plan mode."}]
        });
        assert_eq!(
            super::message_details(&context_update_flat).0,
            NodeRole::System
        );

        let context_update_legacy = json!({
            "role": "user",
            "kind": {"context_update": {}},
            "content": [{"type": "text", "text": "Switched model."}]
        });
        assert_eq!(
            super::message_details(&context_update_legacy).0,
            NodeRole::System
        );

        let observation = json!({
            "role": "user",
            "kind": "observation",
            "content": [{"type": "text", "text": "Background task finished."}]
        });
        assert_eq!(super::message_details(&observation).0, NodeRole::System);

        let synthetic_nudge = json!({
            "role": "user",
            "display_text": "",
            "content": [{"type": "text", "text": "Internal host nudge"}]
        });
        assert_eq!(
            super::message_details(&synthetic_nudge),
            (NodeRole::System, "Internal host nudge".into(), vec![], vec![])
        );

        let assistant_text = json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "All tests pass."}]
        });
        assert_eq!(
            super::message_details(&assistant_text),
            (NodeRole::Assistant, "All tests pass.".into(), vec![], vec![])
        );

        let assistant_tools_only = json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}},
                {"type": "tool_use", "id": "t2", "name": "read", "input": {"path": "src/lib.rs"}}
            ]
        });
        assert_eq!(
            super::message_details(&assistant_tools_only),
            (
                NodeRole::Assistant,
                "bash, read".into(),
                vec!["src/lib.rs".into()],
                vec!["bash".into(), "read".into()],
            )
        );
    }

    #[test]
    fn tree_index_v3_retroactively_reclassifies_legacy_v4_inline_and_packed_records() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let mut writer = JournalWriter::open_or_recover(dir, id, "/work", "m", 1).unwrap();

        let user_json = json!({"role": "user", "content": [{"type": "text", "text": "did we smoke it?"}]});
        let asst_tool_json = json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "c1", "name": "bash", "input": {}},
                {"type": "tool_use", "id": "c2", "name": "read", "input": {}}
            ]
        });
        let inline_tool_result = json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok inline result\nmore"}]
        });
        let big_body = format!("## packed bash output\n{}", "x".repeat(PACK_INLINE_THRESHOLD + 512));
        let packed_tool_result = json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c2", "content": big_body}]
        });
        let synthetic_nudge = json!({
            "role": "user",
            "display_text": "",
            "content": [{"type": "text", "text": "host nudge"}]
        });
        let context_update = json!({
            "role": "user",
            "kind": "context_update",
            "facts": {},
            "content": [{"type": "text", "text": "plan mode updated"}]
        });

        let mut tx = writer.begin_tx();
        let p1 = super::write_json(&mut tx, &user_json).unwrap();
        let p2 = super::write_json(&mut tx, &asst_tool_json).unwrap();
        let p3 = super::write_json(&mut tx, &inline_tool_result).unwrap();
        let p4 = super::write_json(&mut tx, &packed_tool_result).unwrap();
        let p5 = super::write_json(&mut tx, &synthetic_nudge).unwrap();
        let p6 = super::write_json(&mut tx, &context_update).unwrap();
        assert!(matches!(p3, PayloadRef::Inline(_)));
        assert!(!matches!(p4, PayloadRef::Inline(_)));

        // Write legacy v4 records as old builds wrote them: User with empty preview for tool results / nudges.
        for (ev, parent, role, preview, payload, tools) in [
            (1, 0, NodeRole::User, "did we smoke it?", p1, vec![]),
            (2, 1, NodeRole::Assistant, "", p2, vec!["bash".into(), "read".into()]),
            (3, 2, NodeRole::User, "", p3, vec![]),
            (4, 3, NodeRole::User, "", p4, vec![]),
            (5, 4, NodeRole::User, "", p5, vec![]),
            (6, 5, NodeRole::User, "plan mode updated", p6, vec![]),
        ] {
            tx.append(JournalRecord::Message {
                id: ev,
                parent_id: parent,
                branch_id: MAIN_BRANCH_ID,
                ts: 1000 + ev,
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

        // Plant a stale v2 `.idx` file and verify v3 rejects it and rebuilds accurately.
        let idx = index_path(dir, id);
        fs::create_dir_all(idx.parent().unwrap()).unwrap();
        let mut stale_v2 = Vec::new();
        stale_v2.extend_from_slice(b"MKTR");
        stale_v2.extend_from_slice(&2u32.to_le_bytes());
        stale_v2.resize(128, 0);
        fs::write(&idx, &stale_v2).unwrap();
        assert!(
            TreeIndex::open_if_fresh(&idx, id, info.r#gen, info.journal_end, info.checksum).is_none(),
            "v2 .idx must be rejected as stale under VERSION 3"
        );

        let (built, _) = TreeIndex::open_or_build_fast(dir, id, true).unwrap();
        let roles: Vec<Option<NodeRole>> = built.rows().iter().map(|r| r.node_role()).collect();
        assert_eq!(
            roles,
            vec![
                Some(NodeRole::User),
                Some(NodeRole::Assistant),
                Some(NodeRole::Tool),
                Some(NodeRole::Tool),
                Some(NodeRole::System),
                Some(NodeRole::System),
            ]
        );
        assert_eq!(built.preview(0), "did we smoke it?");
        assert_eq!(built.preview(1), "bash, read");
        assert_eq!(built.preview(2), "ok inline result");
        assert_eq!(built.preview(3), "## packed bash output");
        assert_eq!(built.preview(4), "host nudge");
        assert_eq!(built.preview(5), "plan mode updated");

        // Warm v3 reload must preserve reclassified roles and previews.
        let cached = TreeIndex::open_if_fresh(&idx, id, info.r#gen, info.journal_end, info.checksum)
            .expect("v3 .idx should be fresh after rebuild");
        assert_eq!(cached, built);

        // SessionHistoryStore::read_only_inspect must agree on both tree index and catalog turn_count.
        let inspected = SessionHistoryStore::read_only_inspect(dir, id).unwrap();
        assert_eq!(inspected.open_tree_index().unwrap(), built);
        assert_eq!(inspected.catalog_entry().turn_count, 1);
    }

    #[test]
    fn message_details_and_call_walker_handle_batch_task_results_and_wakeups() {
        // 1. Batch with BOTH nested `parameters` and flat params.
        let batch_msg = json!({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "call_batch_1",
                "name": "batch",
                "input": {
                    "tool_calls": [
                        {"tool": "bash", "parameters": {"command": "cargo test", "workdir": "/repo"}},
                        {"tool": "read", "path": "src/a.rs"},
                        {"tool": "read", "parameters": {"file_path": "src/b.rs"}},
                        {"tool": "task", "description": "Investigate decoder", "model": "gpt-6.3-astra", "background": true}
                    ]
                }
            }]
        });
        let (role, preview, files, tools, flags) = super::message_details_with_flags(&batch_msg);
        assert_eq!(role, NodeRole::Assistant);
        assert_eq!(preview, "batch(bash, read ×2, task)");
        assert_eq!(tools, vec!["bash", "read", "read", "task"]);
        assert_eq!(files, vec!["/repo", "src/a.rs", "src/b.rs"]);
        assert!(flags.is_batch());
        assert!(flags.has_subagent());
        assert!(!flags.is_wakeup());

        let summary = super::walk_message_tool_calls(&batch_msg);
        assert_eq!(summary.calls.len(), 4);
        assert_eq!(summary.subagents.len(), 1);
        assert_eq!(
            summary.subagents[0].description.as_deref(),
            Some("Investigate decoder")
        );
        assert_eq!(summary.subagents[0].model.as_deref(), Some("gpt-6.3-astra"));
        assert!(summary.subagents[0].background);

        // 2. Standalone task node outline preview.
        let task_msg = json!({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "call_task_1",
                "name": "task",
                "input": {
                    "description": "Audit parser",
                    "agent": "parser-auditor",
                    "model_tier": "strong",
                    "background": true,
                    "resume": "parser-auditor"
                }
            }]
        });
        let (role, preview, _, _, flags) = super::message_details_with_flags(&task_msg);
        assert_eq!(role, NodeRole::Assistant);
        assert_eq!(
            preview,
            "⚙ task · Audit parser · parser-auditor · strong · bg · ↻ resume"
        );
        assert!(flags.has_subagent());
        assert!(!flags.is_batch());

        // 3. Batch tool-result with explicit all-ok and mixed summary footers.
        let batch_res_ok = json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_batch_1",
                "content": "## bash\nok\n\n## read\nline1\n\n## read\nline2\n\n## task (task session-abc)\ndone\n\nAll 4 tools executed successfully."
            }]
        });
        let (role, preview, _, _, flags) = super::message_details_with_flags(&batch_res_ok);
        assert_eq!(role, NodeRole::Tool);
        assert_eq!(preview, "batch results: bash, read ×2, task (4/4 ok)");
        assert!(flags.is_batch());

        let batch_res_mixed = json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_batch_2",
                "content": "## bash\nok\n\n## read\n[ERROR] missing\n\nExecuted 1/2 successfully. 1 failed."
            }]
        });
        assert_eq!(
            super::message_details(&batch_res_mixed).1,
            "batch results: bash, read (1/2 ok, 1 err)"
        );

        // 4. Background wakeup messages set FLAG_IS_WAKEUP and recognizable prefix.
        let wakeup_task = json!({
            "role": "user",
            "content": [{"type": "text", "text": "Background task finished: Investigate decoder\n\nFound bug"}]
        });
        let (role, preview, _, _, flags) = super::message_details_with_flags(&wakeup_task);
        assert_eq!(role, NodeRole::User);
        assert_eq!(preview, "⚙ Task finished · Investigate decoder");
        assert!(flags.is_wakeup());

        let wakeup_batch = json!({
            "role": "user",
            "content": [{"type": "text", "text": "Background batch finished: 4 tools completed"}]
        });
        let (_, preview, _, _, flags) = super::message_details_with_flags(&wakeup_batch);
        assert_eq!(preview, "⚙ Batch finished · 4 tools completed");
        assert!(flags.is_wakeup());

        let wakeup_ask = json!({
            "role": "user",
            "content": [{"type": "text", "text": "Subagent session-9 (auditor) is paused waiting for your answer:\n\nWhich branch?"}]
        });
        let (_, preview, _, _, flags) = super::message_details_with_flags(&wakeup_ask);
        assert!(preview.starts_with("⚙ Subagent asks · "));
        assert!(flags.is_wakeup());
    }

    #[test]
    fn tree_index_v4_retroactively_backfills_batch_task_result_and_wakeup_flags() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let mut writer = JournalWriter::open_or_recover(dir, id, "/work", "m", 1).unwrap();

        let batch_asst = json!({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "call_b1",
                "name": "batch",
                "input": {
                    "tool_calls": [
                        {"tool": "bash", "parameters": {"command": "echo hi"}},
                        {"tool": "task", "description": "Check logs"}
                    ]
                }
            }]
        });
        let batch_res = json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_b1",
                "content": "## bash\nhi\n\n## task (task session-xyz)\nok\n\nAll 2 tools executed successfully."
            }]
        });
        let wakeup_msg = json!({
            "role": "user",
            "content": [{"type": "text", "text": "Background batch finished: 2 tools"}]
        });

        let mut tx = writer.begin_tx();
        let p1 = super::write_json(&mut tx, &batch_asst).unwrap();
        let p2 = super::write_json(&mut tx, &batch_res).unwrap();
        let p3 = super::write_json(&mut tx, &wakeup_msg).unwrap();

        // Simulate existing v4 records written before v4 TreeIndex (bare "batch", "## bash", flags=0).
        for (ev, parent, role, preview, payload, tools) in [
            (1, 0, NodeRole::Assistant, "batch", p1, vec!["batch".into()]),
            (2, 1, NodeRole::Tool, "## bash", p2, vec![]),
            (3, 2, NodeRole::User, "Background batch finished: 2 tools", p3, vec![]),
        ] {
            tx.append(JournalRecord::Message {
                id: ev,
                parent_id: parent,
                branch_id: MAIN_BRANCH_ID,
                ts: 1000 + ev,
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

        // Plant a stale v3 `.idx` and verify v4 rejects it and rebuilds rich previews + flags.
        let idx = index_path(dir, id);
        fs::create_dir_all(idx.parent().unwrap()).unwrap();
        let mut stale_v3 = Vec::new();
        stale_v3.extend_from_slice(b"MKTR");
        stale_v3.extend_from_slice(&3u32.to_le_bytes());
        stale_v3.resize(128, 0);
        fs::write(&idx, &stale_v3).unwrap();
        assert!(
            TreeIndex::open_if_fresh(&idx, id, info.r#gen, info.journal_end, info.checksum)
                .is_none(),
            "v3 .idx must be rejected as stale under VERSION 4"
        );

        let (built, _) = TreeIndex::open_or_build_fast(dir, id, true).unwrap();
        assert_eq!(built.preview(0), "batch(bash, task)");
        assert_eq!(built.preview(1), "batch results: bash, task (2/2 ok)");
        assert_eq!(built.preview(2), "⚙ Batch finished · 2 tools");

        let f0 = NodeFlags((built.rows()[0].kind_role_flags >> 16) as u16);
        let f1 = NodeFlags((built.rows()[1].kind_role_flags >> 16) as u16);
        let f2 = NodeFlags((built.rows()[2].kind_role_flags >> 16) as u16);
        assert!(f0.is_batch() && f0.has_subagent());
        assert!(f1.is_batch());
        assert!(f2.is_wakeup());
    }

    #[test]
    fn load_subagent_transcript_resolves_latest_attached_at_later_checkpoint_and_never_guesses() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let id = MakiId::generate();
        let mut store = SessionHistoryStore::open_or_create(dir, id, "/work", "m", 1).unwrap();

        let launch_msg = json!({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "toolu_sub_1",
                "name": "task",
                "input": {"description": "Investigate decoder"}
            }]
        });
        let result_msg = json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_sub_1",
                "content": "Done"
            }]
        });
        let final_asst = json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Summary ready"}]
        });
        let v1_transcript = json!([
            {"role": "user", "content": [{"type": "text", "text": "Investigate decoder"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Partial finding"}]}
        ]);
        let v2_transcript = json!([
            {"role": "user", "content": [{"type": "text", "text": "Investigate decoder"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Final finding"}]}
        ]);

        store
            .apply_ops(|tx| {
                let p1 = super::write_json(tx, &launch_msg)?;
                let p2 = super::write_json(tx, &result_msg)?;
                let p3 = super::write_json(tx, &final_asst)?;
                let sub_p1 = super::write_json(tx, &v1_transcript)?;
                let sub_p2 = super::write_json(tx, &v2_transcript)?;

                tx.append(JournalRecord::Message {
                    id: 1,
                    parent_id: crate::journal::ROOT_EVENT_ID,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 1001,
                    role: NodeRole::Assistant,
                    flags: NodeFlags(NodeFlags::FLAG_HAS_SUBAGENT),
                    frame_id: 0,
                    preview: "⚙ task · Investigate decoder".into(),
                    payload: p1,
                    files: vec![],
                    tools: vec!["task".into()],
                })?;
                tx.append(JournalRecord::Message {
                    id: 2,
                    parent_id: 1,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 1002,
                    role: NodeRole::Tool,
                    flags: NodeFlags::default(),
                    frame_id: 0,
                    preview: "Done".into(),
                    payload: p2,
                    files: vec![],
                    tools: vec![],
                })?;
                // Earlier transcript attached at node #2.
                tx.append(JournalRecord::Subagent {
                    seq: tx.next_seq(),
                    parent_tool_id: "toolu_sub_1".into(),
                    node_id: 2,
                    payload: sub_p1,
                })?;
                tx.append(JournalRecord::Message {
                    id: 3,
                    parent_id: 2,
                    branch_id: MAIN_BRANCH_ID,
                    ts: 1003,
                    role: NodeRole::Assistant,
                    flags: NodeFlags::default(),
                    frame_id: 0,
                    preview: "Summary ready".into(),
                    payload: p3,
                    files: vec![],
                    tools: vec![],
                })?;
                // Newer transcript attached at later checkpoint node #3 (after launch node #1!).
                tx.append(JournalRecord::Subagent {
                    seq: tx.next_seq(),
                    parent_tool_id: "toolu_sub_1".into(),
                    node_id: 3,
                    payload: sub_p2,
                })?;
                Ok(())
            })
            .unwrap();

        // Anchor at launch node #1 finds latest transcript attached downstream on the branch (#3).
        let loaded = store
            .load_subagent_transcript(1, "toolu_sub_1")
            .unwrap()
            .expect("transcript should resolve from downstream checkpoint");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[1]["content"][0]["text"], "Final finding");

        // Never guesses by description or unknown ID.
        assert_eq!(
            store
                .load_subagent_transcript(1, "Investigate decoder")
                .unwrap(),
            None
        );
        assert_eq!(
            store.load_subagent_transcript(1, "toolu_unknown").unwrap(),
            None
        );

        // Static dir helper agrees.
        let from_dir =
            super::load_subagent_transcript_from_dir(dir, id, 1, "toolu_sub_1")
                .unwrap()
                .expect("dir helper should resolve transcript");
        assert_eq!(from_dir, loaded);
    }
}
