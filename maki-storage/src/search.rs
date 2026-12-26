//! Opt-in Tier 2 streaming deep full-text search across session transcripts,
//! pre-compaction archives, and v4 event journals.
//!
//! Scans decoded text only (never raw JSON keys, base64 image payloads,
//! `redacted_thinking`, or `encrypted_reasoning`), streams v4 pack payloads
//! chunk-by-chunk via `PackReader::read_text_chunks` without whole-payload
//! buffering, streams results deterministically in candidate order, and
//! checks cancellation per session, per line, and per chunk.

use std::cmp::{Ordering, Reverse};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::{JoinHandle, spawn_blocking};
use tokio_util::sync::CancellationToken;

use crate::catalog::{CatalogEntry, CatalogQuery, RoleFilter};
use crate::id::MakiId;
use crate::journal::{
    BranchId, ContextItemRef, EventId, JOURNAL_VERSION, JournalRecord, NodeRole, read_committed,
};
use crate::pack::{PackReader, PayloadRef};

pub const DEFAULT_MAX_HITS: usize = 200;
pub const DEFAULT_MAX_HITS_PER_SESSION: usize = 6;

const MAX_PARALLEL_WORKERS: usize = 4;
const ARCHIVE_DIR: &str = "archive";
const JSONL_EXTENSION: &str = "jsonl";
const CANCEL_CHECK_LINE_INTERVAL: usize = 32;
const SNIPPET_TARGET_CHARS: usize = 120;
const SNIPPET_HALF_CHARS: usize = SNIPPET_TARGET_CHARS / 2;
const SNIPPET_CONTEXT_MARGIN_CHARS: usize = SNIPPET_TARGET_CHARS * 2;
const UNICODE_WINDOW_BYTES: usize = 16 * 1024;
const ELLIPSIS: &str = "…";
const ROLE_USER: &str = "user";
const ROLE_ASSISTANT: &str = "assistant";
const ROLE_TOOL: &str = "tool";
const ROLE_SUMMARY: &str = "summary";
const SCORE_PHRASE_HIT: u32 = 80;
const SCORE_TERM_HIT: u32 = 30;
const SCORE_LIVE_BONUS: u32 = 20;
const SCORE_USER_BONUS: u32 = 15;
const SCORE_ASSISTANT_BONUS: u32 = 10;
const SCORE_TOOL_BONUS: u32 = 5;
const MIN_BASE64_SKIP_LEN: usize = 128;
const MAX_STREAM_STRING_HOLD_BYTES: usize = 128;
const MIN_LEGACY_VERSION: u32 = 2;
const MAX_LEGACY_VERSION: u32 = 3;

const PATH_INPUT_KEYS: &[&str] = &["path", "file_path", "file", "target", "workdir"];
const SKIP_JSON_KEYS: &[&str] = &[
    "data",
    "base64",
    "signature",
    "thought_signature",
    "media_type",
];

#[derive(Debug, Error)]
pub enum SearchError {
    #[error("deep search query has no searchable terms or filters")]
    EmptyQuery,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    pub session_id: MakiId,
    pub session_title: String,
    pub cwd: String,
    pub event_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_name: Option<String>,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    pub timestamp_ms: u64,
    pub snippet: String,
    pub match_byte_range: (usize, usize),
    pub score: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_seq: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchUpdate {
    Hits(Vec<SearchHit>),
    Progress {
        scanned_sessions: usize,
        total_sessions: usize,
        hits_found: usize,
    },
    Done {
        scanned_sessions: usize,
        total_sessions: usize,
        truncated: bool,
    },
}

#[derive(Debug, Clone)]
pub struct DeepSearchRequest {
    pub candidates: Vec<CatalogEntry>,
    pub query: CatalogQuery,
    pub sessions_dir: PathBuf,
    pub cancel: CancellationToken,
    pub max_hits: usize,
    pub max_hits_per_session: usize,
}

impl DeepSearchRequest {
    pub fn new(
        candidates: Vec<CatalogEntry>,
        query: CatalogQuery,
        sessions_dir: PathBuf,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            candidates,
            query,
            sessions_dir,
            cancel,
            max_hits: DEFAULT_MAX_HITS,
            max_hits_per_session: DEFAULT_MAX_HITS_PER_SESSION,
        }
    }
}

pub trait SearchBackend: Send + Sync {
    fn start(
        &self,
        request: DeepSearchRequest,
        tx: mpsc::UnboundedSender<SearchUpdate>,
    ) -> JoinHandle<()>;
}

pub struct StreamingDeepSearch {
    max_workers: usize,
}

impl Default for StreamingDeepSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingDeepSearch {
    pub fn new() -> Self {
        let workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MAX_PARALLEL_WORKERS);
        Self {
            max_workers: workers.max(1),
        }
    }
}

impl SearchBackend for StreamingDeepSearch {
    fn start(
        &self,
        request: DeepSearchRequest,
        tx: mpsc::UnboundedSender<SearchUpdate>,
    ) -> JoinHandle<()> {
        let max_workers = self.max_workers;
        tokio::spawn(async move {
            run_streaming_search(request, max_workers, tx).await;
        })
    }
}

struct WorkerOutcome {
    order: usize,
    hits: Vec<SearchHit>,
}

async fn run_streaming_search(
    request: DeepSearchRequest,
    max_workers: usize,
    tx: mpsc::UnboundedSender<SearchUpdate>,
) {
    let total_sessions = request.candidates.len();
    let max_hits = request.max_hits;
    let max_hits_per_session = request.max_hits_per_session;

    if total_sessions == 0 || max_hits == 0 || max_hits_per_session == 0 {
        let _ = tx.send(SearchUpdate::Done {
            scanned_sessions: 0,
            total_sessions,
            truncated: false,
        });
        return;
    }

    let matcher = Arc::new(CompiledMatcher::from_query(&request.query));
    let sessions_dir = Arc::new(request.sessions_dir);
    let cancel = request.cancel;
    let internal_cancel = CancellationToken::new();
    let semaphore = Arc::new(Semaphore::new(max_workers));
    let (result_tx, mut result_rx) = mpsc::unbounded_channel::<WorkerOutcome>();

    let dispatcher_cancel = cancel.clone();
    let dispatcher_internal_cancel = internal_cancel.clone();
    let dispatcher_handle = tokio::spawn(async move {
        let mut handles = Vec::with_capacity(total_sessions);
        for (order, candidate) in request.candidates.into_iter().enumerate() {
            if dispatcher_cancel.is_cancelled() || dispatcher_internal_cancel.is_cancelled() {
                break;
            }
            let permit = match Arc::clone(&semaphore).acquire_owned().await {
                Ok(p) => p,
                Err(_) => break,
            };
            if dispatcher_cancel.is_cancelled() || dispatcher_internal_cancel.is_cancelled() {
                drop(permit);
                break;
            }

            let matcher = Arc::clone(&matcher);
            let sessions_dir = Arc::clone(&sessions_dir);
            let cancel = dispatcher_cancel.clone();
            let internal_cancel = dispatcher_internal_cancel.clone();
            let result_tx = result_tx.clone();

            let handle = spawn_blocking(move || {
                let _permit = permit;
                if cancel.is_cancelled() || internal_cancel.is_cancelled() {
                    return;
                }
                let stop = StopSignal::new(&cancel, &internal_cancel);
                let hits = scan_session(
                    &candidate,
                    &sessions_dir,
                    &matcher,
                    &stop,
                    max_hits_per_session,
                );
                let _ = result_tx.send(WorkerOutcome { order, hits });
            });
            handles.push(handle);
        }
        drop(result_tx);
        for handle in handles {
            let _ = handle.await;
        }
    });

    // Deterministic ordered merge: emit completed worker batches strictly in candidate order
    // so parallel completion timing never alters hit order or truncation boundaries.
    let mut ready: HashMap<usize, Vec<SearchHit>> = HashMap::new();
    let mut next_order = 0usize;
    let mut scanned_sessions = 0usize;
    let mut hits_found = 0usize;
    let mut truncated = false;

    while let Some(outcome) = result_rx.recv().await {
        ready.insert(outcome.order, outcome.hits);
        while let Some(mut session_hits) = ready.remove(&next_order) {
            next_order += 1;
            scanned_sessions += 1;

            if !truncated && !cancel.is_cancelled() && !session_hits.is_empty() {
                let remaining = max_hits.saturating_sub(hits_found);
                if session_hits.len() > remaining {
                    session_hits.truncate(remaining);
                    truncated = true;
                    internal_cancel.cancel();
                } else if session_hits.len() == remaining {
                    truncated = true;
                    internal_cancel.cancel();
                }
                hits_found += session_hits.len();
                if !session_hits.is_empty() {
                    let _ = tx.send(SearchUpdate::Hits(session_hits));
                }
            }

            if !cancel.is_cancelled() {
                let _ = tx.send(SearchUpdate::Progress {
                    scanned_sessions,
                    total_sessions,
                    hits_found,
                });
            }
        }
    }

    let _ = dispatcher_handle.await;

    let _ = tx.send(SearchUpdate::Done {
        scanned_sessions,
        total_sessions,
        truncated,
    });
}

struct StopSignal<'a> {
    user: &'a CancellationToken,
    internal: &'a CancellationToken,
}

impl<'a> StopSignal<'a> {
    fn new(user: &'a CancellationToken, internal: &'a CancellationToken) -> Self {
        Self { user, internal }
    }

    fn is_cancelled(&self) -> bool {
        self.user.is_cancelled() || self.internal.is_cancelled()
    }
}

struct CompiledMatcher {
    phrases: Vec<String>,
    terms: Vec<String>,
    roles: Vec<RoleFilter>,
    tools: Vec<String>,
    files: Vec<String>,
    max_needle_chars: usize,
}

impl CompiledMatcher {
    fn from_query(query: &CatalogQuery) -> Self {
        let phrases: Vec<String> = query
            .phrases
            .iter()
            .map(|p| p.to_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        let terms: Vec<String> = query
            .terms
            .iter()
            .map(|t| t.to_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        let max_needle_chars = phrases
            .iter()
            .chain(terms.iter())
            .map(|n| n.chars().count())
            .max()
            .unwrap_or(0);

        Self {
            phrases,
            terms,
            roles: query.roles.clone(),
            tools: query
                .tools
                .iter()
                .map(|t| t.to_lowercase())
                .filter(|t| !t.is_empty())
                .collect(),
            files: query
                .files
                .iter()
                .map(|f| f.to_lowercase())
                .filter(|f| !f.is_empty())
                .collect(),
            max_needle_chars,
        }
    }

    fn is_metadata_only(&self) -> bool {
        self.phrases.is_empty() && self.terms.is_empty()
    }

    fn needle_count(&self) -> usize {
        self.phrases.len() + self.terms.len()
    }

    fn matches_metadata(
        &self,
        role: &str,
        tool_name: Option<&str>,
        envelope_tools: &[String],
        file_paths: &[String],
    ) -> bool {
        if !self.roles.is_empty() && !self.roles.iter().any(|r| r.as_str() == role) {
            return false;
        }
        if !self.tools.is_empty() {
            let matched_single = tool_name.is_some_and(|name| {
                let lower = name.to_lowercase();
                self.tools.iter().any(|wanted| lower.contains(wanted))
            });
            let matched_envelope = envelope_tools.iter().any(|name| {
                let lower = name.to_lowercase();
                self.tools.iter().any(|wanted| lower.contains(wanted))
            });
            if !matched_single && !matched_envelope {
                return false;
            }
        }
        if !self.files.is_empty() {
            let matched = file_paths.iter().any(|p| {
                let lower = p.to_lowercase();
                self.files.iter().any(|wanted| lower.contains(wanted))
            });
            if !matched {
                return false;
            }
        }
        true
    }

    fn text_score(&self) -> u32 {
        if self.is_metadata_only() {
            return SCORE_TERM_HIT;
        }
        let mut score = 0u32;
        for _ in &self.phrases {
            score = score.saturating_add(SCORE_PHRASE_HIT);
        }
        for _ in &self.terms {
            score = score.saturating_add(SCORE_TERM_HIT);
        }
        score
    }
}

/// Bounded streaming text matcher that tracks all query phrases and terms across
/// arbitrary chunk boundaries with constant memory overhead.
struct StreamingTextMatcher<'a> {
    matcher: &'a CompiledMatcher,
    matched: Vec<bool>,
    remaining: usize,
    overlap_chars: usize,
    // Rolling UTF-8 tail retained from the previous feed so matches spanning chunk
    // boundaries are never missed.
    tail: String,
    // Primary match snippet captured from the first matching phrase (or first term).
    primary_snippet: Option<(String, (usize, usize))>,
    primary_is_phrase: bool,
    // When a match lands near the end of a chunk, we hold a small context buffer to
    // collect trailing characters for a clean centered snippet before finalizing.
    pending_snippet: Option<PendingSnippet>,
    metadata_snippet: Option<String>,
    saw_any_text: bool,
}

struct PendingSnippet {
    buf: String,
    match_start: usize,
    match_end: usize,
    is_phrase: bool,
}

impl<'a> StreamingTextMatcher<'a> {
    fn new(matcher: &'a CompiledMatcher) -> Self {
        let count = matcher.needle_count();
        Self {
            matcher,
            matched: vec![false; count],
            remaining: count,
            overlap_chars: matcher.max_needle_chars.saturating_sub(1),
            tail: String::new(),
            primary_snippet: None,
            primary_is_phrase: false,
            pending_snippet: None,
            metadata_snippet: None,
            saw_any_text: false,
        }
    }

    fn is_done(&self) -> bool {
        if self.matcher.is_metadata_only() {
            self.metadata_snippet
                .as_ref()
                .is_some_and(|s| s.chars().count() >= SNIPPET_TARGET_CHARS)
        } else {
            self.remaining == 0 && self.primary_snippet.is_some() && self.pending_snippet.is_none()
        }
    }

    fn feed_str(&mut self, piece: &str) {
        if piece.is_empty() || self.is_done() {
            return;
        }
        if piece.chars().any(|c| !c.is_whitespace()) {
            self.saw_any_text = true;
        }

        if let Some(mut pending) = self.pending_snippet.take() {
            let after_chars = pending.buf[pending.match_end..].chars().count();
            if after_chars < SNIPPET_HALF_CHARS {
                let need = SNIPPET_HALF_CHARS - after_chars;
                let take_end = char_to_byte_idx(piece, need);
                pending.buf.push_str(&piece[..take_end]);
            }
            if pending.buf[pending.match_end..].chars().count() >= SNIPPET_HALF_CHARS {
                let built =
                    build_centered_snippet(&pending.buf, pending.match_start, pending.match_end);
                self.primary_snippet = Some(built);
                self.primary_is_phrase = pending.is_phrase;
            } else {
                self.pending_snippet = Some(pending);
            }
        }

        if self.matcher.is_metadata_only() {
            let buf = self.metadata_snippet.get_or_insert_with(String::new);
            let existing = buf.chars().count();
            if existing < SNIPPET_TARGET_CHARS {
                let take_end = char_to_byte_idx(piece, SNIPPET_TARGET_CHARS - existing);
                buf.push_str(&piece[..take_end]);
            }
            return;
        }

        // Process in bounded windows so even an unchunked huge string keeps
        // Unicode folding memory strictly bounded.
        let mut cursor = 0usize;
        while cursor < piece.len() && !self.is_done() {
            let next = piece.floor_char_boundary((cursor + UNICODE_WINDOW_BYTES).min(piece.len()));
            let sub = &piece[cursor..next];
            self.feed_window(sub);
            cursor = next;
        }
    }

    fn feed_window(&mut self, sub: &str) {
        let prev_tail_len = self.tail.len();
        let mut window = String::with_capacity(prev_tail_len + sub.len());
        window.push_str(&self.tail);
        window.push_str(sub);

        let phrase_count = self.matcher.phrases.len();
        for (idx, phrase) in self.matcher.phrases.iter().enumerate() {
            if self.matched[idx] && (self.primary_is_phrase || self.primary_snippet.is_some()) {
                continue;
            }
            if let Some((start, end)) = find_ci_byte_span_bounded(&window, phrase) {
                if !self.matched[idx] {
                    self.matched[idx] = true;
                    self.remaining -= 1;
                }
                if !self.primary_is_phrase {
                    self.capture_snippet(&window, start, end, true);
                }
            }
        }

        for (i, term) in self.matcher.terms.iter().enumerate() {
            let idx = phrase_count + i;
            if self.matched[idx]
                && (self.primary_snippet.is_some() || self.pending_snippet.is_some())
            {
                continue;
            }
            if let Some((start, end)) = find_ci_byte_span_bounded(&window, term) {
                if !self.matched[idx] {
                    self.matched[idx] = true;
                    self.remaining -= 1;
                }
                if self.primary_snippet.is_none() && self.pending_snippet.is_none() {
                    self.capture_snippet(&window, start, end, false);
                }
            }
        }

        // Keep enough tail for both boundary-spanning needle matching AND left snippet
        // context around a future boundary match.
        let keep_chars = self.overlap_chars.max(SNIPPET_HALF_CHARS);
        self.tail = take_last_chars(&window, keep_chars).to_string();
    }

    fn capture_snippet(&mut self, window: &str, start: usize, end: usize, is_phrase: bool) {
        let after_chars = window[end..].chars().count();
        if after_chars >= SNIPPET_HALF_CHARS {
            self.primary_snippet = Some(build_centered_snippet(window, start, end));
            self.primary_is_phrase = is_phrase;
            self.pending_snippet = None;
        } else {
            // Trim left side so the pending buffer stays tiny while waiting for right context.
            let left_chars = window[..start].chars().count();
            let drop_chars = left_chars.saturating_sub(SNIPPET_CONTEXT_MARGIN_CHARS);
            let slice_start = char_to_byte_idx(window, drop_chars);
            self.pending_snippet = Some(PendingSnippet {
                buf: window[slice_start..].to_string(),
                match_start: start - slice_start,
                match_end: end - slice_start,
                is_phrase,
            });
        }
    }

    fn finish(mut self) -> Option<(String, (usize, usize), u32)> {
        if !self.saw_any_text {
            return None;
        }
        if self.matcher.is_metadata_only() {
            let text = self.metadata_snippet.unwrap_or_default();
            if text.trim().is_empty() {
                return None;
            }
            let end = text.floor_char_boundary(text.len().min(32));
            let (snippet, range) = build_centered_snippet(&text, 0, end);
            return Some((snippet, range, self.matcher.text_score()));
        }

        if self.remaining > 0 {
            return None;
        }
        if let Some(pending) = self.pending_snippet.take() {
            let built =
                build_centered_snippet(&pending.buf, pending.match_start, pending.match_end);
            self.primary_snippet = Some(built);
        }
        let (snippet, range) = self.primary_snippet?;
        Some((snippet, range, self.matcher.text_score()))
    }
}

/// Streaming JSON string extractor that scans arbitrarily large JSON payloads
/// chunk-by-chunk without buffering the whole payload in memory.
///
/// Only emits decoded JSON string values (never object keys), skipping binary,
/// image, signature, redacted thinking, and encrypted reasoning subtrees as well
/// as base64-like blobs.
struct StreamingJsonTextExtractor<'a, 'b> {
    text_matcher: &'a mut StreamingTextMatcher<'b>,
    in_string: bool,
    escape_next: bool,
    unicode_escape: Option<UnicodeEscapeState>,
    string_is_key: bool,
    current_key: String,
    key_buf: String,
    // Stack tracking container kind and whether the subtree is skipped.
    stack: Vec<JsonFrame>,
    expecting_value_for_key: bool,
    // Small buffer at the start of each string value to detect base64 blobs and
    // structural discriminant tags (e.g. `"type":"image"`) without buffering megabytes.
    str_prefix: String,
    str_streaming: bool,
    str_is_base64_candidate: bool,
    str_len: usize,
    // Pending UTF-8 bytes split across chunks inside raw JSON stream.
    pending_utf8: Vec<u8>,
    saw_json_start: bool,
    is_json: bool,
    aborted_as_non_json: bool,
}

#[derive(Clone, Copy)]
struct UnicodeEscapeState {
    digits: [u8; 4],
    count: usize,
    pending_high_surrogate: Option<u16>,
}

#[derive(Clone, Copy)]
struct JsonFrame {
    is_object: bool,
    expect_key: bool,
    skip_subtree: bool,
    skip_current_value: bool,
}

impl<'a, 'b> StreamingJsonTextExtractor<'a, 'b> {
    fn new(text_matcher: &'a mut StreamingTextMatcher<'b>) -> Self {
        Self {
            text_matcher,
            in_string: false,
            escape_next: false,
            unicode_escape: None,
            string_is_key: false,
            current_key: String::new(),
            key_buf: String::new(),
            stack: Vec::new(),
            expecting_value_for_key: false,
            str_prefix: String::new(),
            str_streaming: false,
            str_is_base64_candidate: true,
            str_len: 0,
            pending_utf8: Vec::with_capacity(4),
            saw_json_start: false,
            is_json: false,
            aborted_as_non_json: false,
        }
    }

    fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.text_matcher.is_done() {
            return false;
        }
        if !self.pending_utf8.is_empty() {
            let take = (4 - self.pending_utf8.len()).min(bytes.len());
            self.pending_utf8.extend_from_slice(&bytes[..take]);
            let mut rest = &bytes[take..];
            loop {
                match std::str::from_utf8(&self.pending_utf8) {
                    Ok(valid) => {
                        let owned = valid.to_string();
                        self.pending_utf8.clear();
                        self.feed_str(&owned);
                        break;
                    }
                    Err(err) => {
                        let valid_len = err.valid_up_to();
                        if valid_len > 0 {
                            let valid = std::str::from_utf8(&self.pending_utf8[..valid_len])
                                .unwrap()
                                .to_string();
                            self.pending_utf8.drain(..valid_len);
                            self.feed_str(&valid);
                            continue;
                        }
                        if let Some(bad_len) = err.error_len() {
                            self.pending_utf8.drain(..bad_len);
                            if self.pending_utf8.is_empty() {
                                break;
                            }
                            continue;
                        }
                        if rest.is_empty() {
                            return !self.text_matcher.is_done();
                        }
                        self.pending_utf8.push(rest[0]);
                        rest = &rest[1..];
                    }
                }
            }
            self.feed_clean_bytes(rest);
        } else {
            self.feed_clean_bytes(bytes);
        }
        !self.text_matcher.is_done()
    }

    fn feed_clean_bytes(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() && !self.text_matcher.is_done() {
            match std::str::from_utf8(bytes) {
                Ok(valid) => {
                    self.feed_str(valid);
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        let valid = std::str::from_utf8(&bytes[..valid_len]).unwrap();
                        self.feed_str(valid);
                    }
                    if let Some(bad_len) = err.error_len() {
                        bytes = &bytes[valid_len + bad_len..];
                    } else {
                        self.pending_utf8.extend_from_slice(&bytes[valid_len..]);
                        break;
                    }
                }
            }
        }
    }

    fn feed_str(&mut self, s: &str) {
        if self.aborted_as_non_json {
            self.text_matcher.feed_str(s);
            return;
        }
        for (idx, ch) in s.char_indices() {
            if self.text_matcher.is_done() {
                return;
            }
            if !self.saw_json_start {
                if ch.is_ascii_whitespace() {
                    continue;
                }
                self.saw_json_start = true;
                if ch == '{' || ch == '[' {
                    self.is_json = true;
                } else {
                    self.aborted_as_non_json = true;
                    self.text_matcher.feed_str(&s[idx..]);
                    return;
                }
            }
            self.step_json_char(ch);
        }
    }

    fn current_skipped(&self) -> bool {
        self.stack
            .last()
            .is_some_and(|f| f.skip_subtree || f.skip_current_value)
    }

    fn step_json_char(&mut self, ch: char) {
        if self.in_string {
            self.step_string_char(ch);
            return;
        }

        match ch {
            '"' => {
                self.in_string = true;
                self.escape_next = false;
                self.unicode_escape = None;
                self.string_is_key = self.stack.last().is_some_and(|f| f.is_object && f.expect_key);
                if self.string_is_key {
                    self.key_buf.clear();
                } else {
                    self.str_prefix.clear();
                    self.str_streaming = false;
                    self.str_is_base64_candidate = true;
                    self.str_len = 0;
                }
            }
            '{' => {
                let parent_skip = self.current_skipped();
                if let Some(parent) = self.stack.last_mut()
                    && parent.is_object
                {
                    parent.expect_key = false;
                }
                self.stack.push(JsonFrame {
                    is_object: true,
                    expect_key: true,
                    skip_subtree: parent_skip,
                    skip_current_value: false,
                });
                self.expecting_value_for_key = false;
            }
            '[' => {
                let parent_skip = self.current_skipped();
                if let Some(parent) = self.stack.last_mut()
                    && parent.is_object
                {
                    parent.expect_key = false;
                }
                self.stack.push(JsonFrame {
                    is_object: false,
                    expect_key: false,
                    skip_subtree: parent_skip,
                    skip_current_value: false,
                });
                self.expecting_value_for_key = false;
            }
            '}' | ']' => {
                self.stack.pop();
                if let Some(parent) = self.stack.last_mut()
                    && parent.is_object
                {
                    parent.skip_current_value = false;
                }
                self.expecting_value_for_key = false;
            }
            ':' => {
                if let Some(frame) = self.stack.last_mut()
                    && frame.is_object
                {
                    frame.expect_key = false;
                    frame.skip_current_value = should_skip_json_key(&self.current_key);
                }
                self.expecting_value_for_key = true;
            }
            ',' => {
                if let Some(frame) = self.stack.last_mut()
                    && frame.is_object
                {
                    frame.expect_key = true;
                    frame.skip_current_value = false;
                }
                self.current_key.clear();
                self.expecting_value_for_key = false;
            }
            _ => {}
        }
    }

    fn step_string_char(&mut self, ch: char) {
        if let Some(mut state) = self.unicode_escape.take() {
            if ch.is_ascii_hexdigit() {
                state.digits[state.count] = ch as u8;
                state.count += 1;
                if state.count < 4 {
                    self.unicode_escape = Some(state);
                    return;
                }
                let hex = std::str::from_utf8(&state.digits).unwrap_or("0000");
                let code = u16::from_str_radix(hex, 16).unwrap_or(0);
                if let Some(high) = state.pending_high_surrogate {
                    if (0xDC00..=0xDFFF).contains(&code) {
                        let combined =
                            0x10000 + (((u32::from(high) - 0xD800) << 10) | (u32::from(code) - 0xDC00));
                        if let Some(decoded) = char::from_u32(combined) {
                            self.push_decoded_char(decoded);
                        }
                    } else if let Some(decoded) = char::from_u32(u32::from(code)) {
                        self.push_decoded_char(decoded);
                    }
                } else if (0xD800..=0xDBFF).contains(&code) {
                    // Wait to see if followed by `\uXXXX` low surrogate; emit on finish if not.
                    self.unicode_escape = Some(UnicodeEscapeState {
                        digits: [0; 4],
                        count: 0,
                        pending_high_surrogate: Some(code),
                    });
                } else if let Some(decoded) = char::from_u32(u32::from(code)) {
                    self.push_decoded_char(decoded);
                }
                return;
            }
            // Non-hex after pending high surrogate: ignore unpaired surrogate and continue.
            if state.pending_high_surrogate.is_some() {
                // Fall through to handle `ch` normally.
            } else {
                return;
            }
        }

        if self.escape_next {
            self.escape_next = false;
            match ch {
                '"' => self.push_decoded_char('"'),
                '\\' => self.push_decoded_char('\\'),
                '/' => self.push_decoded_char('/'),
                'b' => self.push_decoded_char('\u{0008}'),
                'f' => self.push_decoded_char('\u{000C}'),
                'n' => self.push_decoded_char('\n'),
                'r' => self.push_decoded_char('\r'),
                't' => self.push_decoded_char('\t'),
                'u' => {
                    self.unicode_escape = Some(UnicodeEscapeState {
                        digits: [0; 4],
                        count: 0,
                        pending_high_surrogate: None,
                    });
                }
                other => self.push_decoded_char(other),
            }
            return;
        }

        match ch {
            '\\' => self.escape_next = true,
            '"' => {
                self.in_string = false;
                if self.string_is_key {
                    std::mem::swap(&mut self.current_key, &mut self.key_buf);
                    self.key_buf.clear();
                } else {
                    self.finish_string_value();
                }
            }
            other => self.push_decoded_char(other),
        }
    }

    fn push_decoded_char(&mut self, ch: char) {
        if self.string_is_key {
            if self.key_buf.len() < 64 {
                self.key_buf.push(ch);
            }
            return;
        }

        if self.current_skipped() {
            return;
        }

        // Ignore metadata/enum fields that are structural tags, not user-visible text.
        if is_structural_tag_key(&self.current_key) {
            if self.str_prefix.len() < 64 {
                self.str_prefix.push(ch);
            }
            return;
        }

        self.str_len += ch.len_utf8();
        if !is_base64_char(ch) {
            self.str_is_base64_candidate = false;
        }

        if self.str_streaming {
            if self.str_is_base64_candidate && self.str_len >= MIN_BASE64_SKIP_LEN {
                return;
            }
            let mut buf = [0u8; 4];
            self.text_matcher.feed_str(ch.encode_utf8(&mut buf));
            return;
        }

        self.str_prefix.push(ch);
        if self.str_prefix.len() >= MAX_STREAM_STRING_HOLD_BYTES {
            if self.str_is_base64_candidate {
                // Looks like a long base64 blob; drop prefix and suppress rest of this string.
                self.str_prefix.clear();
                self.str_streaming = true;
            } else {
                self.str_streaming = true;
                let flushed = std::mem::take(&mut self.str_prefix);
                self.text_matcher.feed_str(&flushed);
            }
        }
    }

    fn finish_string_value(&mut self) {
        if self.current_skipped() {
            self.str_prefix.clear();
            return;
        }

        if self.current_key == "type"
            && matches!(
                self.str_prefix.as_str(),
                "image" | "base64" | "redacted_thinking" | "encrypted_reasoning"
            )
            && let Some(frame) = self.stack.last_mut()
        {
            frame.skip_subtree = true;
            self.str_prefix.clear();
            return;
        }

        if is_structural_tag_key(&self.current_key) {
            self.str_prefix.clear();
            return;
        }

        if !self.str_streaming && !self.str_prefix.is_empty() {
            let flushed = std::mem::take(&mut self.str_prefix);
            if !looks_like_base64_blob(&flushed) {
                self.text_matcher.feed_str(&flushed);
                self.text_matcher.feed_str("\n");
            }
        } else if self.str_streaming && !self.str_is_base64_candidate {
            self.text_matcher.feed_str("\n");
        }
        self.str_prefix.clear();
    }

    fn finish(self) {
        let _ = self;
    }
}

fn should_skip_json_key(key: &str) -> bool {
    SKIP_JSON_KEYS.contains(&key)
        || matches!(
            key,
            "id" | "tool_use_id"
                | "role"
                | "type"
                | "created_at"
                | "updated_at"
                | "source"
                | "encrypted_content"
                | "redacted_thinking"
                | "encrypted_reasoning"
        )
}

fn is_structural_tag_key(key: &str) -> bool {
    matches!(key, "type" | "role" | "id" | "tool_use_id" | "media_type")
}

fn is_base64_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '+' | '/' | '=' | '-' | '_')
}

#[derive(Hash, PartialEq, Eq)]
enum HitDedupKey {
    V4 {
        session_id: MakiId,
        event_id: EventId,
        segment_idx: u32,
    },
    Legacy {
        role: String,
        tool_name: Option<String>,
        snippet: String,
    },
}

struct TopKCollector {
    max_hits: usize,
    hits: Vec<SearchHit>,
    dedup: HashSet<HitDedupKey>,
}

impl TopKCollector {
    fn new(max_hits: usize) -> Self {
        Self {
            max_hits,
            hits: Vec::with_capacity(max_hits.min(32)),
            dedup: HashSet::new(),
        }
    }

    fn push(&mut self, key: HitDedupKey, hit: SearchHit) {
        if self.max_hits == 0 || !self.dedup.insert(key) {
            return;
        }
        if self.hits.len() < self.max_hits {
            self.hits.push(hit);
            return;
        }
        if let Some((worst_idx, worst)) = self
            .hits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| cmp_search_hit(a, b))
            && cmp_search_hit(&hit, worst) == Ordering::Less
        {
            self.hits[worst_idx] = hit;
        }
    }

    fn into_sorted(mut self) -> Vec<SearchHit> {
        self.hits.sort_unstable_by(cmp_search_hit);
        self.hits
    }
}

fn cmp_search_hit(a: &SearchHit, b: &SearchHit) -> Ordering {
    b.score
        .cmp(&a.score)
        .then_with(|| b.timestamp_ms.cmp(&a.timestamp_ms))
        .then_with(|| a.event_id.cmp(&b.event_id))
        .then_with(|| a.branch_name.cmp(&b.branch_name))
        .then_with(|| a.snippet.cmp(&b.snippet))
}

struct ScanContext<'a> {
    candidate: &'a CatalogEntry,
    sessions_dir: &'a Path,
    matcher: &'a CompiledMatcher,
    stop: &'a StopSignal<'a>,
    collector: TopKCollector,
}

fn scan_session(
    candidate: &CatalogEntry,
    sessions_dir: &Path,
    matcher: &CompiledMatcher,
    stop: &StopSignal<'_>,
    max_hits_per_session: usize,
) -> Vec<SearchHit> {
    let mut ctx = ScanContext {
        candidate,
        sessions_dir,
        matcher,
        stop,
        collector: TopKCollector::new(max_hits_per_session),
    };

    let live_path = sessions_dir.join(format!("{}.{JSONL_EXTENSION}", candidate.id));
    if live_path.is_file() {
        match detect_journal_version(&live_path) {
            Some(JOURNAL_VERSION) => {
                scan_v4_journal(&live_path, &mut ctx);
                return ctx.collector.into_sorted();
            }
            Some(v) if (MIN_LEGACY_VERSION..=MAX_LEGACY_VERSION).contains(&v) => {
                scan_legacy_jsonl_file(&live_path, None, &mut ctx);
            }
            _ => return Vec::new(),
        }
    }

    if !stop.is_cancelled() {
        let archive_dir = sessions_dir
            .join(ARCHIVE_DIR)
            .join(candidate.id.to_string());
        for (seq, path) in list_archives_newest_first(&archive_dir) {
            if stop.is_cancelled() {
                break;
            }
            if matches!(
                detect_journal_version(&path),
                Some(MIN_LEGACY_VERSION..=MAX_LEGACY_VERSION)
            ) {
                scan_legacy_jsonl_file(&path, Some(seq), &mut ctx);
            }
        }
    }

    ctx.collector.into_sorted()
}

fn detect_journal_version(path: &Path) -> Option<u32> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    if reader.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let val: Value = serde_json::from_str(line.trim_end()).ok()?;
    if val.get("t").and_then(Value::as_str) != Some("header") {
        return None;
    }
    val.get("v").and_then(Value::as_u64).map(|v| v as u32)
}

fn scan_v4_journal(path: &Path, ctx: &mut ScanContext<'_>) {
    let mut records = Vec::new();
    let Ok(commit_info) = read_committed(path, |_offset, _len, rec| {
        records.push(rec);
    }) else {
        // Discard accumulated records if committed validation fails.
        return;
    };

    if commit_info.session_id != ctx.candidate.id {
        return;
    }

    let mut pack_reader = PackReader::new(ctx.sessions_dir, ctx.candidate.id);
    let mut branches: HashMap<BranchId, String> = HashMap::new();
    let mut node_meta: HashMap<EventId, V4NodeMeta> = HashMap::new();

    for (idx, record) in records.into_iter().enumerate() {
        if idx.is_multiple_of(CANCEL_CHECK_LINE_INTERVAL) && ctx.stop.is_cancelled() {
            return;
        }
        match record {
            JournalRecord::Branch { id, name, .. } => {
                if let Some(name) = name
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty())
                {
                    branches.insert(id, name);
                }
            }
            JournalRecord::Message {
                id,
                branch_id,
                ts,
                role,
                preview,
                payload,
                files,
                tools,
                ..
            } => {
                let branch_name = branches.get(&branch_id).cloned();
                let ts_ms = normalize_epoch_to_ms(ts);
                node_meta.insert(
                    id,
                    V4NodeMeta {
                        branch_name: branch_name.clone(),
                        timestamp_ms: ts_ms,
                        files: files.clone(),
                    },
                );
                let role_str = node_role_str(role);
                let primary_tool = tools.first().cloned();
                if !ctx.matcher.matches_metadata(
                    role_str,
                    primary_tool.as_deref(),
                    &tools,
                    &files,
                ) {
                    continue;
                }

                let matched = match_v4_payload(
                    &mut pack_reader,
                    &payload,
                    ctx.matcher,
                    ctx.stop,
                    Some(&preview),
                );
                if let Some((snippet, range, text_score)) = matched {
                    record_v4_hit(
                        ctx,
                        id,
                        0,
                        branch_name,
                        role_str,
                        primary_tool,
                        ts_ms,
                        snippet,
                        range,
                        text_score,
                    );
                }
            }
            JournalRecord::BranchSummary {
                id,
                branch_id,
                ts,
                summary_preview,
                payload,
                files,
                ..
            } => {
                let branch_name = branches.get(&branch_id).cloned();
                let ts_ms = normalize_epoch_to_ms(ts);
                node_meta.insert(
                    id,
                    V4NodeMeta {
                        branch_name: branch_name.clone(),
                        timestamp_ms: ts_ms,
                        files: files.clone(),
                    },
                );
                if !ctx
                    .matcher
                    .matches_metadata(ROLE_SUMMARY, None, &[], &files)
                {
                    continue;
                }

                let matched = match_v4_payload(
                    &mut pack_reader,
                    &payload,
                    ctx.matcher,
                    ctx.stop,
                    Some(&summary_preview),
                );
                if let Some((snippet, range, text_score)) = matched {
                    record_v4_hit(
                        ctx,
                        id,
                        0,
                        branch_name,
                        ROLE_SUMMARY,
                        None,
                        ts_ms,
                        snippet,
                        range,
                        text_score,
                    );
                }
            }
            JournalRecord::Compaction {
                id,
                branch_id,
                ts,
                head,
                tail,
                preview,
                ..
            } => {
                let branch_name = branches.get(&branch_id).cloned();
                let ts_ms = normalize_epoch_to_ms(ts);
                node_meta.insert(
                    id,
                    V4NodeMeta {
                        branch_name: branch_name.clone(),
                        timestamp_ms: ts_ms,
                        files: Vec::new(),
                    },
                );
                if !ctx.matcher.matches_metadata(ROLE_SUMMARY, None, &[], &[]) {
                    continue;
                }

                // Search only `ContextItemRef::Transformed` items (never re-search
                // `ContextItemRef::Existing` refs already visited as original events).
                let mut seg_idx = 0u32;
                let mut had_transformed = false;
                for item in head.iter().chain(&tail) {
                    if ctx.stop.is_cancelled() {
                        return;
                    }
                    if let ContextItemRef::Transformed { payload, .. } = item {
                        had_transformed = true;
                        if let Some((snippet, range, text_score)) =
                            match_v4_payload(&mut pack_reader, payload, ctx.matcher, ctx.stop, None)
                        {
                            record_v4_hit(
                                ctx,
                                id,
                                seg_idx,
                                branch_name.clone(),
                                ROLE_SUMMARY,
                                None,
                                ts_ms,
                                snippet,
                                range,
                                text_score,
                            );
                        }
                        seg_idx = seg_idx.saturating_add(1);
                    }
                }

                if !had_transformed
                    && !preview.trim().is_empty()
                    && let Some((snippet, range, text_score)) =
                        match_inline_str(&preview, ctx.matcher)
                {
                    record_v4_hit(
                        ctx,
                        id,
                        0,
                        branch_name,
                        ROLE_SUMMARY,
                        None,
                        ts_ms,
                        snippet,
                        range,
                        text_score,
                    );
                }
            }
            JournalRecord::Output {
                seq,
                node_id,
                tool_name,
                preview,
                payload,
                ..
            } => {
                let parent = node_meta.get(&node_id);
                let branch_name = parent.and_then(|m| m.branch_name.clone());
                let ts_ms = parent.map_or(0, |m| m.timestamp_ms);
                let files = parent.map(|m| m.files.as_slice()).unwrap_or(&[]);
                let tool_opt = (!tool_name.is_empty()).then_some(tool_name);
                if !ctx
                    .matcher
                    .matches_metadata(ROLE_TOOL, tool_opt.as_deref(), &[], files)
                {
                    continue;
                }

                let matched = match_v4_payload(
                    &mut pack_reader,
                    &payload,
                    ctx.matcher,
                    ctx.stop,
                    Some(&preview),
                );
                if let Some((snippet, range, text_score)) = matched {
                    let seg_idx = u32::try_from(seq).unwrap_or(u32::MAX);
                    record_v4_hit(
                        ctx,
                        node_id,
                        seg_idx,
                        branch_name,
                        ROLE_TOOL,
                        tool_opt,
                        ts_ms,
                        snippet,
                        range,
                        text_score,
                    );
                }
            }
            JournalRecord::Subagent {
                seq,
                node_id,
                payload,
                ..
            } => {
                let parent = node_meta.get(&node_id);
                let branch_name = parent.and_then(|m| m.branch_name.clone());
                let ts_ms = parent.map_or(0, |m| m.timestamp_ms);
                let files = parent.map(|m| m.files.as_slice()).unwrap_or(&[]);
                if !ctx
                    .matcher
                    .matches_metadata(ROLE_ASSISTANT, None, &[], files)
                {
                    continue;
                }

                if let Some((snippet, range, text_score)) =
                    match_v4_payload(&mut pack_reader, &payload, ctx.matcher, ctx.stop, None)
                {
                    let seg_idx = u32::try_from(seq).unwrap_or(u32::MAX);
                    record_v4_hit(
                        ctx,
                        node_id,
                        seg_idx,
                        branch_name,
                        ROLE_ASSISTANT,
                        None,
                        ts_ms,
                        snippet,
                        range,
                        text_score,
                    );
                }
            }
            JournalRecord::Header { .. }
            | JournalRecord::Frame { .. }
            | JournalRecord::Label { .. }
            | JournalRecord::Checkout { .. }
            | JournalRecord::Checkpoint { .. }
            | JournalRecord::Meta { .. }
            | JournalRecord::Commit { .. } => {}
        }
    }
}

struct V4NodeMeta {
    branch_name: Option<String>,
    timestamp_ms: u64,
    files: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn record_v4_hit(
    ctx: &mut ScanContext<'_>,
    event_id: EventId,
    segment_idx: u32,
    branch_name: Option<String>,
    role: &'static str,
    tool_name: Option<String>,
    timestamp_ms: u64,
    snippet: String,
    match_byte_range: (usize, usize),
    text_score: u32,
) {
    let score = text_score + role_bonus(role) + SCORE_LIVE_BONUS;
    let key = HitDedupKey::V4 {
        session_id: ctx.candidate.id,
        event_id,
        segment_idx,
    };
    ctx.collector.push(
        key,
        SearchHit {
            session_id: ctx.candidate.id,
            session_title: ctx.candidate.title.clone(),
            cwd: ctx.candidate.cwd.clone(),
            event_id,
            branch_name,
            role: role.to_string(),
            tool_name,
            timestamp_ms,
            snippet,
            match_byte_range,
            score,
            archive_seq: None,
        },
    );
}

fn match_v4_payload(
    pack_reader: &mut PackReader,
    payload: &PayloadRef,
    matcher: &CompiledMatcher,
    stop: &StopSignal<'_>,
    fallback_preview: Option<&str>,
) -> Option<(String, (usize, usize), u32)> {
    let mut text_matcher = StreamingTextMatcher::new(matcher);
    let mut saw_payload_bytes = false;
    let mut read_ok = true;
    {
        let mut extractor = StreamingJsonTextExtractor::new(&mut text_matcher);
        let result = pack_reader.read_text_chunks(payload, |chunk| {
            if stop.is_cancelled() {
                return false;
            }
            if !chunk.is_empty() {
                saw_payload_bytes = true;
            }
            extractor.feed_bytes(chunk)
        });
        if result.is_err() {
            read_ok = false;
        }
        extractor.finish();
    }

    if stop.is_cancelled() {
        return None;
    }

    if read_ok && saw_payload_bytes {
        // Never fall back to raw serialized JSON when structured extraction yielded
        // no searchable text (e.g. image-only or redacted-thinking payloads).
        return text_matcher.finish();
    }

    // Only fall back to preview when payload bytes were empty or pack blob was missing.
    fallback_preview
        .filter(|p| !p.trim().is_empty())
        .and_then(|p| match_inline_str(p, matcher))
}

fn match_inline_str(text: &str, matcher: &CompiledMatcher) -> Option<(String, (usize, usize), u32)> {
    let mut stream = StreamingTextMatcher::new(matcher);
    stream.feed_str(text);
    stream.finish()
}

fn node_role_str(role: NodeRole) -> &'static str {
    match role {
        NodeRole::User => ROLE_USER,
        NodeRole::Assistant | NodeRole::System => ROLE_ASSISTANT,
        NodeRole::Tool => ROLE_TOOL,
    }
}

fn role_bonus(role: &str) -> u32 {
    match role {
        ROLE_USER => SCORE_USER_BONUS,
        ROLE_ASSISTANT => SCORE_ASSISTANT_BONUS,
        ROLE_TOOL => SCORE_TOOL_BONUS,
        _ => 0,
    }
}

fn list_archives_newest_first(archive_dir: &Path) -> Vec<(u64, PathBuf)> {
    let Ok(entries) = fs::read_dir(archive_dir) else {
        return Vec::new();
    };
    let mut archives: Vec<(u64, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(JSONL_EXTENSION))
            {
                return None;
            }
            let seq = path.file_stem()?.to_str()?.parse::<u64>().ok()?;
            Some((seq, path))
        })
        .collect();
    archives.sort_unstable_by_key(|a| Reverse(a.0));
    archives
}

struct LegacySegment {
    event_id: u64,
    role: &'static str,
    tool_name: Option<String>,
    timestamp_ms: u64,
    text: String,
    file_paths: Vec<String>,
}

fn scan_legacy_jsonl_file(path: &Path, archive_seq: Option<u64>, ctx: &mut ScanContext<'_>) {
    let Ok(file) = File::open(path) else {
        return;
    };
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut line_idx = 0usize;
    let mut msg_index = 0u64;
    let mut tool_names_by_id: HashMap<String, String> = HashMap::new();
    let mut tool_paths_by_id: HashMap<String, Vec<String>> = HashMap::new();

    loop {
        if line_idx.is_multiple_of(CANCEL_CHECK_LINE_INTERVAL) && ctx.stop.is_cancelled() {
            break;
        }
        line.clear();
        let read = match reader.read_line(&mut line) {
            Ok(n) => n,
            Err(_) => break,
        };
        if read == 0 {
            break;
        }
        line_idx += 1;

        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            continue;
        }

        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(tag) = val.get("t").and_then(Value::as_str) else {
            continue;
        };

        let segments = extract_legacy_segments(
            tag,
            &val,
            &mut msg_index,
            &mut tool_names_by_id,
            &mut tool_paths_by_id,
        );

        for segment in segments {
            if ctx.stop.is_cancelled() {
                return;
            }
            evaluate_legacy_segment(segment, archive_seq, ctx);
        }
    }
}

fn evaluate_legacy_segment(
    segment: LegacySegment,
    archive_seq: Option<u64>,
    ctx: &mut ScanContext<'_>,
) {
    if !ctx.matcher.matches_metadata(
        segment.role,
        segment.tool_name.as_deref(),
        &[],
        &segment.file_paths,
    ) {
        return;
    }

    let Some((snippet, match_byte_range, text_score)) =
        match_inline_str(&segment.text, ctx.matcher)
    else {
        return;
    };

    let live_bonus = if archive_seq.is_none() {
        SCORE_LIVE_BONUS
    } else {
        0
    };
    let key = HitDedupKey::Legacy {
        role: segment.role.to_string(),
        tool_name: segment.tool_name.clone(),
        snippet: snippet.clone(),
    };

    ctx.collector.push(
        key,
        SearchHit {
            session_id: ctx.candidate.id,
            session_title: ctx.candidate.title.clone(),
            cwd: ctx.candidate.cwd.clone(),
            event_id: segment.event_id,
            branch_name: None,
            role: segment.role.to_string(),
            tool_name: segment.tool_name,
            timestamp_ms: segment.timestamp_ms,
            snippet,
            match_byte_range,
            score: text_score + role_bonus(segment.role) + live_bonus,
            archive_seq,
        },
    );
}

fn extract_legacy_segments(
    tag: &str,
    val: &Value,
    msg_index: &mut u64,
    tool_names_by_id: &mut HashMap<String, String>,
    tool_paths_by_id: &mut HashMap<String, Vec<String>>,
) -> Vec<LegacySegment> {
    let mut out = Vec::new();

    match tag {
        "msg" | "sub_msg" => {
            let event_id = val.get("id").and_then(Value::as_u64).unwrap_or_else(|| {
                let idx = *msg_index;
                *msg_index += 1;
                idx
            });
            let timestamp_ms = extract_timestamp_ms(val);
            let msg_obj = val.get("d").unwrap_or(val);
            extract_message_object(
                msg_obj,
                event_id,
                timestamp_ms,
                tool_names_by_id,
                tool_paths_by_id,
                &mut out,
            );
        }
        "out" => {
            let event_id = val.get("event_id").and_then(Value::as_u64).unwrap_or(0);
            let timestamp_ms = extract_timestamp_ms(val);
            let call_id = val
                .get("id")
                .or_else(|| val.get("tool_use_id"))
                .and_then(Value::as_str);
            let tool_name = val
                .get("tool")
                .or_else(|| val.get("tool_name"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| call_id.and_then(|id| tool_names_by_id.get(id).cloned()));

            let mut file_paths = call_id
                .and_then(|id| tool_paths_by_id.get(id).cloned())
                .unwrap_or_default();
            if let Some(p) = val.get("path").and_then(Value::as_str) {
                file_paths.push(p.to_string());
            }

            let mut text = String::new();
            if let Some(d) = val.get("d") {
                extract_tool_output_text(d, &mut text, &mut file_paths);
            }

            if !text.trim().is_empty() {
                out.push(LegacySegment {
                    event_id,
                    role: ROLE_TOOL,
                    tool_name,
                    timestamp_ms,
                    text,
                    file_paths,
                });
            }
        }
        _ => {}
    }

    out
}

fn extract_message_object(
    msg_obj: &Value,
    event_id: u64,
    fallback_ts_ms: u64,
    tool_names_by_id: &mut HashMap<String, String>,
    tool_paths_by_id: &mut HashMap<String, Vec<String>>,
    out: &mut Vec<LegacySegment>,
) {
    let timestamp_ms = msg_obj
        .get("created_at")
        .and_then(Value::as_u64)
        .map(normalize_epoch_to_ms)
        .unwrap_or(fallback_ts_ms);
    let base_role = parse_role_str(msg_obj.get("role").and_then(Value::as_str));

    if let Some(display_text) = msg_obj.get("display_text").and_then(Value::as_str)
        && !display_text.trim().is_empty()
    {
        out.push(LegacySegment {
            event_id,
            role: base_role,
            tool_name: None,
            timestamp_ms,
            text: display_text.to_string(),
            file_paths: Vec::new(),
        });
    }

    let Some(blocks) = msg_obj.get("content").and_then(Value::as_array) else {
        return;
    };

    for block in blocks {
        let Some(block_type) = block.get("type").and_then(Value::as_str) else {
            continue;
        };
        match block_type {
            "text" => {
                if let Some(text) = block.get("text").and_then(Value::as_str)
                    && !text.trim().is_empty()
                {
                    out.push(LegacySegment {
                        event_id,
                        role: base_role,
                        tool_name: None,
                        timestamp_ms,
                        text: text.to_string(),
                        file_paths: Vec::new(),
                    });
                }
            }
            "thinking" => {
                if let Some(thinking) = block.get("thinking").and_then(Value::as_str)
                    && !thinking.trim().is_empty()
                {
                    out.push(LegacySegment {
                        event_id,
                        role: base_role,
                        tool_name: None,
                        timestamp_ms,
                        text: thinking.to_string(),
                        file_paths: Vec::new(),
                    });
                }
            }
            "tool_use" => {
                let tool_name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let mut paths = Vec::new();
                let mut text = String::new();
                if let Some(input) = block.get("input") {
                    collect_json_strings_and_paths(input, &mut text, &mut paths);
                }
                if let Some(id) = block.get("id").and_then(Value::as_str) {
                    if let Some(ref name) = tool_name {
                        tool_names_by_id.insert(id.to_string(), name.clone());
                    }
                    if !paths.is_empty() {
                        tool_paths_by_id.insert(id.to_string(), paths.clone());
                    }
                }
                if !text.trim().is_empty() || tool_name.is_some() {
                    out.push(LegacySegment {
                        event_id,
                        role: ROLE_TOOL,
                        tool_name,
                        timestamp_ms,
                        text,
                        file_paths: paths,
                    });
                }
            }
            "tool_result" => {
                let call_id = block.get("tool_use_id").and_then(Value::as_str);
                let tool_name = call_id.and_then(|id| tool_names_by_id.get(id).cloned());
                let file_paths = call_id
                    .and_then(|id| tool_paths_by_id.get(id).cloned())
                    .unwrap_or_default();
                if let Some(content) = block.get("content").and_then(Value::as_str)
                    && !content.trim().is_empty()
                {
                    out.push(LegacySegment {
                        event_id,
                        role: ROLE_TOOL,
                        tool_name,
                        timestamp_ms,
                        text: content.to_string(),
                        file_paths,
                    });
                }
            }
            "image" | "redacted_thinking" | "encrypted_reasoning" => {}
            _ => {}
        }
    }
}

fn extract_tool_output_text(val: &Value, text_out: &mut String, paths_out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            if !looks_like_base64_blob(s) {
                push_text_piece(text_out, s);
            }
        }
        Value::Object(map) => {
            if let Some(img) = map.get("Image") {
                if let Some(caption) = img.get("text").and_then(Value::as_str) {
                    push_text_piece(text_out, caption);
                }
                return;
            }
            collect_json_strings_and_paths(val, text_out, paths_out);
        }
        Value::Array(items) => {
            for item in items {
                extract_tool_output_text(item, text_out, paths_out);
            }
        }
        _ => {}
    }
}

fn collect_json_strings_and_paths(val: &Value, text_out: &mut String, paths_out: &mut Vec<String>) {
    match val {
        Value::String(s) => {
            if !looks_like_base64_blob(s) {
                push_text_piece(text_out, s);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_json_strings_and_paths(item, text_out, paths_out);
            }
        }
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("base64") {
                return;
            }
            for (key, value) in map {
                if SKIP_JSON_KEYS.contains(&key.as_str()) {
                    continue;
                }
                if PATH_INPUT_KEYS.contains(&key.as_str())
                    && let Some(path_str) = value.as_str()
                    && !path_str.is_empty()
                {
                    paths_out.push(path_str.to_string());
                }
                collect_json_strings_and_paths(value, text_out, paths_out);
            }
        }
        _ => {}
    }
}

fn push_text_piece(buf: &mut String, piece: &str) {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return;
    }
    if !buf.is_empty() {
        buf.push('\n');
    }
    buf.push_str(trimmed);
}

fn looks_like_base64_blob(s: &str) -> bool {
    if s.len() < MIN_BASE64_SKIP_LEN {
        return false;
    }
    let bytes = s.as_bytes();
    if bytes.iter().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
}

fn extract_timestamp_ms(val: &Value) -> u64 {
    if let Some(ts) = val.get("ts").and_then(Value::as_u64) {
        return normalize_epoch_to_ms(ts);
    }
    if let Some(ts) = val
        .get("d")
        .and_then(|d| d.get("created_at"))
        .and_then(Value::as_u64)
    {
        return normalize_epoch_to_ms(ts);
    }
    0
}

fn normalize_epoch_to_ms(ts: u64) -> u64 {
    const MS_THRESHOLD: u64 = 10_000_000_000;
    if ts > 0 && ts < MS_THRESHOLD {
        ts.saturating_mul(1_000)
    } else {
        ts
    }
}

fn parse_role_str(raw: Option<&str>) -> &'static str {
    match raw {
        Some(ROLE_USER) => ROLE_USER,
        Some(ROLE_ASSISTANT) => ROLE_ASSISTANT,
        Some(ROLE_TOOL) => ROLE_TOOL,
        _ => ROLE_ASSISTANT,
    }
}

// -- Bounded UTF-8-Safe Case-Insensitive Search & Snippet Slicing --

/// Finds the first case-insensitive match of `needle_lower` inside `haystack`,
/// keeping Unicode case-folding buffers strictly bounded to `UNICODE_WINDOW_BYTES`.
fn find_ci_byte_span_bounded(haystack: &str, needle_lower: &str) -> Option<(usize, usize)> {
    if needle_lower.is_empty() {
        return Some((0, 0));
    }

    if haystack.is_ascii() && needle_lower.is_ascii() {
        let h = haystack.as_bytes();
        let n = needle_lower.as_bytes();
        if n.len() > h.len() {
            return None;
        }
        let first = n[0];
        for start in 0..=(h.len() - n.len()) {
            if h[start].to_ascii_lowercase() != first {
                continue;
            }
            if h[start..start + n.len()].eq_ignore_ascii_case(n) {
                return Some((start, start + n.len()));
            }
        }
        return None;
    }

    if haystack.len() <= UNICODE_WINDOW_BYTES {
        return find_ci_unicode_window(haystack, needle_lower);
    }

    let overlap_chars = needle_lower.chars().count().saturating_sub(1);
    let mut start = 0usize;
    while start < haystack.len() {
        let end = haystack.floor_char_boundary((start + UNICODE_WINDOW_BYTES).min(haystack.len()));
        if let Some((rel_start, rel_end)) =
            find_ci_unicode_window(&haystack[start..end], needle_lower)
        {
            return Some((start + rel_start, start + rel_end));
        }
        if end >= haystack.len() {
            break;
        }
        let next_start = step_back_chars(haystack, end, overlap_chars);
        start = if next_start > start { next_start } else { end };
    }
    None
}

fn find_ci_unicode_window(window: &str, needle_lower: &str) -> Option<(usize, usize)> {
    let mut lowered = String::with_capacity(window.len());
    let mut origin_ranges: Vec<(usize, usize)> = Vec::with_capacity(window.len());
    for (orig_start, ch) in window.char_indices() {
        let orig_end = orig_start + ch.len_utf8();
        for lower_ch in ch.to_lowercase() {
            let mut buf = [0u8; 4];
            let encoded = lower_ch.encode_utf8(&mut buf);
            lowered.push_str(encoded);
            for _ in 0..encoded.len() {
                origin_ranges.push((orig_start, orig_end));
            }
        }
    }

    let pos = lowered.find(needle_lower)?;
    let end_pos = pos + needle_lower.len();
    let orig_start = origin_ranges[pos].0;
    let orig_end = origin_ranges[end_pos - 1].1;
    Some((orig_start, orig_end))
}

fn take_last_chars(s: &str, count: usize) -> &str {
    if count == 0 {
        return "";
    }
    let idx = step_back_chars(s, s.len(), count);
    &s[idx..]
}

fn step_back_chars(s: &str, byte_end: usize, count: usize) -> usize {
    let mut idx = byte_end;
    let mut remaining = count;
    for (byte_idx, _) in s[..byte_end].char_indices().rev() {
        if remaining == 0 {
            break;
        }
        idx = byte_idx;
        remaining -= 1;
    }
    idx
}

/// Builds a single-line, UTF-8-safe centered snippet (~120 chars) around
/// `text[match_start..match_end]`, returning `(snippet, (hl_start, hl_end))`
/// where `(hl_start, hl_end)` are exact valid UTF-8 byte offsets into `snippet`.
pub fn build_centered_snippet(
    text: &str,
    match_start: usize,
    match_end: usize,
) -> (String, (usize, usize)) {
    let match_start = text.floor_char_boundary(match_start.min(text.len()));
    let match_end = text
        .ceil_char_boundary(match_end.min(text.len()))
        .max(match_start);

    let before_chars = text[..match_start].chars().count();
    let match_chars = text[match_start..match_end].chars().count();
    let total_chars = before_chars + match_chars + text[match_end..].chars().count();

    let left_budget = SNIPPET_HALF_CHARS.saturating_sub(match_chars / 2);
    let window_start_char = before_chars.saturating_sub(left_budget);
    let window_end_char = (window_start_char + SNIPPET_TARGET_CHARS).min(total_chars);
    let window_start_char = window_end_char.saturating_sub(SNIPPET_TARGET_CHARS);

    let slice_start = char_to_byte_idx(text, window_start_char);
    let slice_end = char_to_byte_idx(text, window_end_char);

    let prefix_ellipsis = slice_start > 0;
    let suffix_ellipsis = slice_end < text.len();

    let mut snippet = String::with_capacity(SNIPPET_TARGET_CHARS * 2);
    if prefix_ellipsis {
        snippet.push_str(ELLIPSIS);
    }

    let mut hl_start = snippet.len();
    let mut hl_end = snippet.len();
    let mut set_start = false;
    let mut prev_space = false;

    for (rel_idx, ch) in text[slice_start..slice_end].char_indices() {
        let abs_idx = slice_start + rel_idx;
        if !set_start && abs_idx >= match_start {
            hl_start = snippet.len();
            set_start = true;
        }

        if ch.is_whitespace() || ch.is_control() {
            if !prev_space && (!snippet.is_empty() && !snippet.ends_with(ELLIPSIS)) {
                snippet.push(' ');
                prev_space = true;
            }
        } else {
            snippet.push(ch);
            prev_space = false;
        }

        let abs_next = abs_idx + ch.len_utf8();
        if abs_next <= match_end {
            hl_end = snippet.len();
        }
    }

    if !set_start {
        hl_start = snippet.len();
        hl_end = snippet.len();
    } else if hl_end < hl_start {
        hl_end = hl_start;
    }

    while snippet.ends_with(' ') && snippet.len() > hl_end {
        snippet.pop();
    }

    if suffix_ellipsis {
        snippet.push_str(ELLIPSIS);
    }

    (snippet, (hl_start, hl_end))
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::io::Write;

    use test_case::test_case;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use super::{
        DeepSearchRequest, SearchBackend, SearchHit, SearchUpdate, StreamingDeepSearch,
        build_centered_snippet,
    };
    use crate::catalog::{CatalogEntry, CatalogQuery};
    use crate::id::MakiId;
    use crate::journal::{
        ContextItemRef, JournalRecord, JournalWriter, MAIN_BRANCH_ID, NodeFlags, NodeRole,
    };
    use crate::pack::{PACK_CHUNK_BYTES, PayloadRef};

    const SAMPLE_CWD: &str = "/work/maki";

    fn make_entry(id: MakiId, title: &str, updated_at: u64, format_version: u32) -> CatalogEntry {
        CatalogEntry {
            id,
            cwd: SAMPLE_CWD.to_string(),
            repo_root: Some(SAMPLE_CWD.to_string()),
            title: title.to_string(),
            first_user_msg: String::new(),
            last_user_msg: String::new(),
            created_at: updated_at.saturating_sub(60),
            updated_at,
            turn_count: 1,
            branch_count: 1,
            branch_names: vec!["main".to_string()],
            labels: Vec::new(),
            touched_files: Vec::new(),
            touched_files_truncated: false,
            format_version,
            file_size: 1024,
        }
    }

    async fn collect_updates(
        mut rx: mpsc::UnboundedReceiver<SearchUpdate>,
    ) -> (Vec<SearchHit>, Option<(usize, usize, bool)>) {
        let mut hits = Vec::new();
        let mut done = None;
        while let Some(update) = rx.recv().await {
            match update {
                SearchUpdate::Hits(batch) => hits.extend(batch),
                SearchUpdate::Progress { .. } => {}
                SearchUpdate::Done {
                    scanned_sessions,
                    total_sessions,
                    truncated,
                } => {
                    done = Some((scanned_sessions, total_sessions, truncated));
                }
            }
        }
        (hits, done)
    }

    #[tokio::test]
    async fn streams_hits_including_pre_compaction_archives_and_respects_filters() {
        let dir = tempfile::TempDir::new().unwrap();
        let newer_id = MakiId::generate();
        let older_id = MakiId::generate();

        let base64_payload = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU2Nzg5".repeat(4);
        let newer_live = format!(
            concat!(
                r#"{{"t":"header","v":3,"id":"{id}","model":"anthropic/claude","cwd":"/work/maki","created_at":1700000100}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"user","created_at":1700000101000,"content":[{{"type":"text","text":"Check cache read latency"}}]}}}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"assistant","created_at":1700000102000,"content":[{{"type":"tool_use","id":"call_1","name":"grep","input":{{"path":"src/cache.rs","pattern":"cache read"}}}},{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}}]}}}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"user","created_at":1700000103000,"content":[{{"type":"tool_result","tool_use_id":"call_1","content":"hit: cache read hit rate 95%"}}]}}}}"#,
                "\n"
            ),
            id = newer_id,
            b64 = base64_payload,
        );
        std::fs::write(dir.path().join(format!("{newer_id}.jsonl")), newer_live).unwrap();

        let older_live = format!(
            concat!(
                r#"{{"t":"header","v":3,"id":"{id}","model":"anthropic/claude","cwd":"/work/maki","created_at":1700000000}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"assistant","created_at":1700000050000,"content":[{{"type":"text","text":"Compacted summary without keyword"}}]}}}}"#,
                "\n"
            ),
            id = older_id,
        );
        std::fs::write(dir.path().join(format!("{older_id}.jsonl")), older_live).unwrap();

        let archive_dir = dir.path().join("archive").join(older_id.to_string());
        std::fs::create_dir_all(&archive_dir).unwrap();
        let archived_log = format!(
            concat!(
                r#"{{"t":"header","v":3,"id":"{id}","model":"anthropic/claude","cwd":"/work/maki","created_at":1700000000}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"user","created_at":1700000010000,"content":[{{"type":"text","text":"Before compaction we investigated cache read spikes"}}]}}}}"#,
                "\n"
            ),
            id = older_id,
        );
        std::fs::write(archive_dir.join("1.jsonl"), archived_log).unwrap();

        let candidates = vec![
            make_entry(newer_id, "Newer session", 1_700_000_200, 3),
            make_entry(older_id, "Older session", 1_700_000_100, 3),
        ];

        let backend = StreamingDeepSearch::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let req = DeepSearchRequest::new(
            candidates.clone(),
            CatalogQuery::parse(r#""cache read""#),
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        let handle = backend.start(req, tx);
        let (hits, done) = collect_updates(rx).await;
        handle.await.unwrap();

        assert_eq!(done, Some((2, 2, false)));
        assert!(
            hits.iter()
                .any(|h| h.session_id == newer_id && h.archive_seq.is_none())
        );
        assert!(
            hits.iter()
                .any(|h| h.session_id == older_id && h.archive_seq == Some(1))
        );

        let (tx2, rx2) = mpsc::unbounded_channel();
        let req2 = DeepSearchRequest::new(
            candidates.clone(),
            CatalogQuery::parse(r#"role:tool tool:grep "cache read""#),
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        let handle2 = backend.start(req2, tx2);
        let (tool_hits, _) = collect_updates(rx2).await;
        handle2.await.unwrap();
        assert!(!tool_hits.is_empty());
        assert!(
            tool_hits
                .iter()
                .all(|h| h.role == "tool" && h.tool_name.as_deref() == Some("grep"))
        );

        for forbidden in ["tool_use_id", "media_type", "QUJDREVGR0hJ"] {
            let (tx3, rx3) = mpsc::unbounded_channel();
            let req3 = DeepSearchRequest::new(
                candidates.clone(),
                CatalogQuery::parse(forbidden),
                dir.path().to_path_buf(),
                CancellationToken::new(),
            );
            let handle3 = backend.start(req3, tx3);
            let (bad_hits, _) = collect_updates(rx3).await;
            handle3.await.unwrap();
            assert!(
                bad_hits.is_empty(),
                "must not match raw json key or base64 payload `{forbidden}`, got {bad_hits:?}"
            );
        }
    }

    #[tokio::test]
    async fn resolves_v4_journal_events_and_ignores_uncommitted_tail() {
        let dir = tempfile::TempDir::new().unwrap();
        let id = MakiId::generate();

        {
            let mut writer = JournalWriter::open_or_recover(
                dir.path(),
                id,
                SAMPLE_CWD,
                "anthropic/claude",
                1_700_001_000,
            )
            .unwrap();
            let mut tx = writer.begin_tx();
            let seq2 = tx.next_seq();
            tx.append(JournalRecord::Branch {
                seq: seq2,
                id: 2,
                fork_point: 0,
                name: Some("search-v4".to_string()),
                created_at: 1_700_001_000,
            })
            .unwrap();
            let msg_payload = tx
                .write_payload(
                    br#"{"role":"assistant","content":[{"type":"text","text":"Decoded pack payload containing needle token"}]}"#,
                )
                .unwrap();
            tx.append(JournalRecord::Message {
                id: 1,
                parent_id: 0,
                branch_id: 2,
                ts: 1_700_001_005_000,
                role: NodeRole::Assistant,
                flags: NodeFlags(0),
                frame_id: 0,
                preview: "preview".to_string(),
                payload: msg_payload,
                files: vec!["src/search.rs".to_string()],
                tools: vec!["grep".to_string()],
            })
            .unwrap();
            let bsum_payload = tx
                .write_payload(b"Branch summary mentioning needle token")
                .unwrap();
            tx.append(JournalRecord::BranchSummary {
                id: 2,
                parent_id: 1,
                branch_id: 2,
                ts: 1_700_001_009_000,
                from_id: 1,
                lca_id: 0,
                model: "anthropic/claude".to_string(),
                summary_preview: "Branch summary mentioning needle token".to_string(),
                payload: bsum_payload,
                files: Vec::new(),
            })
            .unwrap();
            let cmp_transformed = tx
                .write_payload(b"Compaction summary with needle token")
                .unwrap();
            tx.append(JournalRecord::Compaction {
                id: 3,
                parent_id: 2,
                branch_id: 2,
                ts: 1_700_001_010_000,
                source_tip: 2,
                reason: "auto".to_string(),
                frame_id: 0,
                head: vec![ContextItemRef::Existing(1)],
                tail: vec![ContextItemRef::Transformed {
                    origin: Some(1),
                    payload: cmp_transformed,
                }],
                carry_from: 0,
                lead: 0,
                tokens_before: 1000,
                tokens_after: 100,
                preview: String::new(),
            })
            .unwrap();
            let out_seq = tx.next_seq();
            let out_payload = tx
                .write_payload(b"Tool output with needle token")
                .unwrap();
            tx.append(JournalRecord::Output {
                seq: out_seq,
                tool_use_id: "call_1".to_string(),
                node_id: 1,
                tool_name: "grep".to_string(),
                is_error: false,
                preview: "Tool output".to_string(),
                payload: out_payload,
            })
            .unwrap();
            let sub_seq = tx.next_seq();
            let sub_payload = tx
                .write_payload(b"Subagent report containing needle token")
                .unwrap();
            tx.append(JournalRecord::Subagent {
                seq: sub_seq,
                parent_tool_id: "call_sub".to_string(),
                node_id: 1,
                payload: sub_payload,
            })
            .unwrap();
            tx.commit().unwrap();
        }

        // Append an uncommitted record + corrupt partial line after the commit marker.
        let path = dir.path().join(format!("{id}.jsonl"));
        {
            let mut file = OpenOptions::new().append(true).open(&path).unwrap();
            writeln!(
                file,
                r#"{{"t":"msg","id":99,"parent_id":3,"branch_id":1,"ts":1700009999000,"role":"user","flags":0,"frame_id":0,"preview":"uncommitted_ghost_token","payload":{{"inline":[117,110,99,111,109,109,105,116,116,101,100,95,103,104,111,115,116,95,116,111,107,101,110]}},"files":[],"tools":[]}}"#
            )
            .unwrap();
            file.write_all(br#"{"t":"corrupt_unterminated"#).unwrap();
        }

        let backend = StreamingDeepSearch::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let req = DeepSearchRequest::new(
            vec![make_entry(id, "v4 session", 1_700_001_010, 4)],
            CatalogQuery::parse(r#""needle token""#),
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        let handle = backend.start(req, tx);
        let (hits, done) = collect_updates(rx).await;
        handle.await.unwrap();

        assert_eq!(done, Some((1, 1, false)));
        assert_eq!(hits.len(), 5);
        assert!(
            hits.iter()
                .any(|h| h.event_id == 1 && h.branch_name.as_deref() == Some("search-v4"))
        );
        assert!(hits.iter().any(|h| h.event_id == 2 && h.role == "summary"));
        assert!(hits.iter().any(|h| h.event_id == 3 && h.role == "summary"));
        assert!(
            hits.iter()
                .any(|h| h.event_id == 1 && h.role == "tool" && h.tool_name.as_deref() == Some("grep"))
        );

        // Uncommitted ghost token must never appear in search results.
        let (tx2, rx2) = mpsc::unbounded_channel();
        let req2 = DeepSearchRequest::new(
            vec![make_entry(id, "v4 session", 1_700_001_010, 4)],
            CatalogQuery::parse("uncommitted_ghost_token"),
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        let handle2 = backend.start(req2, tx2);
        let (ghost_hits, _) = collect_updates(rx2).await;
        handle2.await.unwrap();
        assert!(ghost_hits.is_empty());
    }

    #[tokio::test]
    async fn packed_chunk_boundary_utf8_phrase_and_cross_chunk_multi_term_match() {
        let dir = tempfile::TempDir::new().unwrap();
        let id = MakiId::generate();

        // Construct a > 512 KiB payload so PackWriter splits it into 256 KiB chunks:
        // - `alpha_early_term` is near the start of chunk 0
        // - multi-byte UTF-8 phrase `"café boundary 🚀 phrase"` straddles the exact 256 KiB boundary
        // - `omega_late_term` is in chunk 2
        let phrase = "café boundary 🚀 phrase";
        let phrase_bytes = phrase.as_bytes();
        let split_offset = phrase_bytes.len() / 2;

        let mut payload_text = String::with_capacity(PACK_CHUNK_BYTES * 2 + 4096);
        payload_text.push_str("alpha_early_term ");
        let pad_needed = PACK_CHUNK_BYTES - payload_text.len() - split_offset;
        for _ in 0..pad_needed {
            payload_text.push('x');
        }
        payload_text.push_str(phrase);
        while payload_text.len() < PACK_CHUNK_BYTES * 2 + 1024 {
            payload_text.push('y');
        }
        payload_text.push_str(" omega_late_term");

        {
            let mut writer = JournalWriter::open_or_recover(
                dir.path(),
                id,
                SAMPLE_CWD,
                "anthropic/claude",
                1_700_002_000,
            )
            .unwrap();
            let mut tx = writer.begin_tx();
            let payload_ref = tx.write_payload(payload_text.as_bytes()).unwrap();
            assert!(matches!(payload_ref, PayloadRef::Chunks(ref c) if c.len() >= 3));
            tx.append(JournalRecord::Message {
                id: 1,
                parent_id: 0,
                branch_id: MAIN_BRANCH_ID,
                ts: 1_700_002_005_000,
                role: NodeRole::Assistant,
                flags: NodeFlags(0),
                frame_id: 0,
                preview: "large chunked output".to_string(),
                payload: payload_ref,
                files: Vec::new(),
                tools: Vec::new(),
            })
            .unwrap();
            tx.commit().unwrap();
        }

        let backend = StreamingDeepSearch::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let query = CatalogQuery::parse(r#""café boundary 🚀 phrase" alpha_early_term omega_late_term"#);
        let req = DeepSearchRequest::new(
            vec![make_entry(id, "chunked", 1_700_002_005, 4)],
            query,
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        let handle = backend.start(req, tx);
        let (hits, done) = collect_updates(rx).await;
        handle.await.unwrap();

        assert_eq!(done, Some((1, 1, false)));
        assert_eq!(hits.len(), 1);
        let hit = &hits[0];
        let (s, e) = hit.match_byte_range;
        assert!(hit.snippet.is_char_boundary(s));
        assert!(hit.snippet.is_char_boundary(e));
        assert_eq!(&hit.snippet[s..e], phrase);
    }

    #[tokio::test]
    async fn multi_mib_base64_image_only_json_returns_zero_false_hits() {
        let dir = tempfile::TempDir::new().unwrap();
        let id = MakiId::generate();

        // Build a ~2 MiB JSON message with ONLY an image block, redacted_thinking,
        // and encrypted_reasoning. None of these may produce hits for JSON keys or
        // base64/redacted contents.
        let b64_chunk = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU2Nzg5".repeat(40_000);
        assert!(b64_chunk.len() > 1_500_000);
        let json_payload = format!(
            concat!(
                r#"{{"role":"assistant","content":["#,
                r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}},"#,
                r#"{{"type":"redacted_thinking","data":"SECRET_REDACTED_NEEDLE"}},"#,
                r#"{{"type":"encrypted_reasoning","encrypted_content":"SECRET_ENCRYPTED_NEEDLE"}}"#,
                r#"]}}"#
            ),
            b64 = b64_chunk
        );

        {
            let mut writer = JournalWriter::open_or_recover(
                dir.path(),
                id,
                SAMPLE_CWD,
                "anthropic/claude",
                1_700_003_000,
            )
            .unwrap();
            let mut tx = writer.begin_tx();
            let payload_ref = tx.write_payload(json_payload.as_bytes()).unwrap();
            assert!(matches!(payload_ref, PayloadRef::Chunks(_)));
            tx.append(JournalRecord::Message {
                id: 1,
                parent_id: 0,
                branch_id: MAIN_BRANCH_ID,
                ts: 1_700_003_005_000,
                role: NodeRole::Assistant,
                flags: NodeFlags(0),
                frame_id: 0,
                preview: String::new(),
                payload: payload_ref,
                files: Vec::new(),
                tools: Vec::new(),
            })
            .unwrap();
            tx.commit().unwrap();
        }

        let backend = StreamingDeepSearch::new();
        for forbidden in [
            "QUJDREVGR0hJ",
            "media_type",
            "SECRET_REDACTED_NEEDLE",
            "SECRET_ENCRYPTED_NEEDLE",
            "encrypted_reasoning",
        ] {
            let (tx, rx) = mpsc::unbounded_channel();
            let req = DeepSearchRequest::new(
                vec![make_entry(id, "image-only", 1_700_003_005, 4)],
                CatalogQuery::parse(forbidden),
                dir.path().to_path_buf(),
                CancellationToken::new(),
            );
            let handle = backend.start(req, tx);
            let (hits, _) = collect_updates(rx).await;
            handle.await.unwrap();
            assert!(
                hits.is_empty(),
                "expected zero hits for `{forbidden}`, got {hits:?}"
            );
        }
    }

    #[tokio::test]
    async fn identical_text_in_two_distinct_v4_branches_returns_both_hits() {
        let dir = tempfile::TempDir::new().unwrap();
        let id = MakiId::generate();

        {
            let mut writer = JournalWriter::open_or_recover(
                dir.path(),
                id,
                SAMPLE_CWD,
                "anthropic/claude",
                1_700_004_000,
            )
            .unwrap();
            let mut tx = writer.begin_tx();
            let s2 = tx.next_seq();
            tx.append(JournalRecord::Branch {
                seq: s2,
                id: 2,
                fork_point: 0,
                name: Some("alt-branch".to_string()),
                created_at: 1_700_004_001,
            })
            .unwrap();
            let identical = b"Identical fix explanation for shared_needle";
            let p1 = tx.write_payload(identical).unwrap();
            tx.append(JournalRecord::Message {
                id: 1,
                parent_id: 0,
                branch_id: MAIN_BRANCH_ID,
                ts: 1_700_004_010_000,
                role: NodeRole::Assistant,
                flags: NodeFlags(0),
                frame_id: 0,
                preview: String::new(),
                payload: p1,
                files: Vec::new(),
                tools: Vec::new(),
            })
            .unwrap();
            let p2 = tx.write_payload(identical).unwrap();
            tx.append(JournalRecord::Message {
                id: 2,
                parent_id: 0,
                branch_id: 2,
                ts: 1_700_004_020_000,
                role: NodeRole::Assistant,
                flags: NodeFlags(0),
                frame_id: 0,
                preview: String::new(),
                payload: p2,
                files: Vec::new(),
                tools: Vec::new(),
            })
            .unwrap();
            tx.commit().unwrap();
        }

        let backend = StreamingDeepSearch::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let req = DeepSearchRequest::new(
            vec![make_entry(id, "two-branches", 1_700_004_020, 4)],
            CatalogQuery::parse("shared_needle"),
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        let handle = backend.start(req, tx);
        let (hits, done) = collect_updates(rx).await;
        handle.await.unwrap();

        assert_eq!(done, Some((1, 1, false)));
        assert_eq!(hits.len(), 2);
        let event_ids: Vec<u64> = hits.iter().map(|h| h.event_id).collect();
        assert!(event_ids.contains(&1));
        assert!(event_ids.contains(&2));
        assert!(
            hits.iter()
                .any(|h| h.event_id == 2 && h.branch_name.as_deref() == Some("alt-branch"))
        );
    }

    #[tokio::test]
    async fn cancellation_token_aborts_immediately_and_bounds_max_hits() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut candidates = Vec::new();

        for i in 0..10u64 {
            let id = MakiId::generate();
            let mut body = format!(
                r#"{{"t":"header","v":3,"id":"{id}","model":"m","cwd":"/work/maki","created_at":1700000000}}"#,
            );
            body.push('\n');
            for turn in 0..8u64 {
                body.push_str(&format!(
                    r#"{{"t":"msg","d":{{"role":"user","created_at":{ts},"content":[{{"type":"text","text":"unique match #{i}-{turn} target_keyword"}}]}}}}"#,
                    ts = 1_700_000_000_000 + i * 1000 + turn
                ));
                body.push('\n');
            }
            std::fs::write(dir.path().join(format!("{id}.jsonl")), body).unwrap();
            candidates.push(make_entry(id, &format!("s{i}"), 1_700_000_100 + i, 3));
        }

        let cancel = CancellationToken::new();
        cancel.cancel();
        let backend = StreamingDeepSearch::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let req = DeepSearchRequest::new(
            candidates.clone(),
            CatalogQuery::parse("target_keyword"),
            dir.path().to_path_buf(),
            cancel,
        );
        let handle = backend.start(req, tx);
        let (hits, done) = collect_updates(rx).await;
        handle.await.unwrap();
        assert!(hits.is_empty());
        assert_eq!(done, Some((0, 10, false)));

        let (tx2, rx2) = mpsc::unbounded_channel();
        let mut req2 = DeepSearchRequest::new(
            candidates,
            CatalogQuery::parse("target_keyword"),
            dir.path().to_path_buf(),
            CancellationToken::new(),
        );
        req2.max_hits = 5;
        req2.max_hits_per_session = 3;
        let handle2 = backend.start(req2, tx2);
        let (bounded_hits, done2) = collect_updates(rx2).await;
        handle2.await.unwrap();
        assert_eq!(bounded_hits.len(), 5);
        assert_eq!(done2.map(|(_, _, trunc)| trunc), Some(true));
    }

    #[test_case("hello world", "world" ; "ascii_simple")]
    #[test_case("日本語のテキストで検索テストを実行します", "検索" ; "cjk_multibyte")]
    #[test_case("prefix 🚀✨ emoji match café suffix", "match" ; "emoji_and_accent")]
    #[test_case("line1\n\t  spaced   MATCH\tline2", "MATCH" ; "whitespace_collapsed")]
    fn snippet_slicing_preserves_utf8_boundaries_and_exact_match_range(
        input: &str,
        expected_match: &str,
    ) {
        let padded = format!("{} {} {}", "前".repeat(80), input, "後".repeat(80));
        let start = padded.find(expected_match).unwrap();
        let end = start + expected_match.len();
        let (snippet, (hl_start, hl_end)) = build_centered_snippet(&padded, start, end);

        assert!(snippet.is_char_boundary(hl_start));
        assert!(snippet.is_char_boundary(hl_end));
        assert_eq!(&snippet[hl_start..hl_end], expected_match);
    }
}
