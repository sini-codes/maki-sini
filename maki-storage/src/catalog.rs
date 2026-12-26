//! Lightweight machine-wide session catalog stored as a single append-only
//! JSONL file (`<sessions_dir>/catalog.jsonl`) with periodic atomic compaction.
//!
//! Replaces directory-statting scans for fast session discovery and Tier 1
//! faceted search.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
#[cfg(not(unix))]
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tracing::warn;

use crate::history_store::{message_details, resolve_legacy_message_meta};
use crate::id::MakiId;
use crate::journal::{
    BranchId, JOURNAL_VERSION, JournalRecord, LabelTarget, NodeRole, read_committed,
};
use crate::lock::{Lock, LockError};
use crate::pack::PackReader;
use crate::paths::{GIT_MARKER, canonicalize_clean};
use crate::sessions::normalize_title;
use crate::{StorageError, atomic_write, now_epoch, sync_parent_dir};

pub const CATALOG_FILE: &str = "catalog.jsonl";
pub const MAX_SNIPPET_CHARS: usize = 240;
pub const MAX_TOUCHED_FILES: usize = 64;

const LOCKS_DIR: &str = "locks";
const CATALOG_LOCK_NAME: &str = "catalog";
const DEFAULT_TITLE: &str = "New session";
const JSONL_EXTENSION: &str = "jsonl";
const MIN_LOG_FORMAT_VERSION: u32 = 2;
const MAX_LEGACY_LOG_FORMAT_VERSION: u32 = 3;
const COMPACT_MIN_STALE_RECORDS: usize = 256;
const COMPACT_STALE_MULTIPLIER: usize = 2;
const COMPACT_CHECK_MIN_FILE_BYTES: u64 = 64 * 1024;
const SECS_PER_HOUR: u64 = 3_600;
const SECS_PER_DAY: u64 = 86_400;
const SECS_PER_WEEK: u64 = 604_800;
const DAYS_PER_400_YEARS: i64 = 146_097;
const UNIX_EPOCH_CIVIL_DAYS: i64 = 719_468;
const MAX_INLINE_TEXT_SCAN_BYTES: usize = 65_536;

const SCORE_EXACT_LABEL: u32 = 120;
const SCORE_EXACT_TITLE: u32 = 100;
const SCORE_TITLE_PREFIX: u32 = 80;
const SCORE_TITLE_SUBSTRING: u32 = 64;
const SCORE_LABEL_SUBSTRING: u32 = 60;
const SCORE_BRANCH_SUBSTRING: u32 = 52;
const SCORE_FILE_SUBSTRING: u32 = 48;
const SCORE_USER_MSG_SUBSTRING: u32 = 40;
const SCORE_CWD_SUBSTRING: u32 = 30;
const SCORE_WORD_MATCH: u32 = 28;
const SCORE_SUBSEQUENCE_BASE: u32 = 16;
const SCORE_PHRASE_BONUS: u32 = 40;
const SCORE_CURRENT_REPO_BOOST: u32 = 25;
const SCORE_CURRENT_CWD_BOOST: u32 = 15;
const SCORE_RECENCY_DAY_BOOST: u32 = 15;
const SCORE_RECENCY_WEEK_BOOST: u32 = 8;
const SCORE_RECENCY_MONTH_BOOST: u32 = 3;
const RECENCY_MONTH_SECS: u64 = 30 * SECS_PER_DAY;

const CHIP_CWD: &str = "cwd";
const CHIP_REPO: &str = "repo";
const CHIP_LABEL: &str = "label";
const CHIP_BRANCH: &str = "branch";
const CHIP_FILE: &str = "file";
const CHIP_ROLE: &str = "role";
const CHIP_TOOL: &str = "tool";
const CHIP_SINCE: &str = "since";
const CHIP_BEFORE: &str = "before";
const CHIP_TEXT: &str = "text";

const ROLE_USER: &str = "user";
const ROLE_ASSISTANT: &str = "assistant";
const ROLE_TOOL: &str = "tool";

const PATH_PARAM_KEYS: &[&str] = &["path", "file_path", "file", "target", "workdir"];

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Lock(#[from] LockError),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub id: MakiId,
    pub cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_root: Option<String>,
    pub title: String,
    #[serde(default)]
    pub first_user_msg: String,
    #[serde(default)]
    pub last_user_msg: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub turn_count: u32,
    #[serde(default)]
    pub branch_count: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branch_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touched_files: Vec<String>,
    #[serde(default)]
    pub touched_files_truncated: bool,
    #[serde(default)]
    pub format_version: u32,
    #[serde(default)]
    pub file_size: u64,
}

impl CatalogEntry {
    pub fn normalized(mut self) -> Self {
        self.title = normalize_title(&self.title);
        if self.title.is_empty() {
            self.title = DEFAULT_TITLE.to_string();
        }
        self.first_user_msg = truncate_snippet(&self.first_user_msg, MAX_SNIPPET_CHARS);
        self.last_user_msg = truncate_snippet(&self.last_user_msg, MAX_SNIPPET_CHARS);
        dedup_non_empty(&mut self.branch_names);
        dedup_non_empty(&mut self.labels);
        dedup_non_empty(&mut self.touched_files);
        if self.touched_files.len() > MAX_TOUCHED_FILES {
            self.touched_files.truncate(MAX_TOUCHED_FILES);
            self.touched_files_truncated = true;
        }
        self
    }
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum CatalogRecord {
    Upsert(CatalogEntry),
    Delete { id: MakiId, deleted_at: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(not(unix))]
    modified: Option<SystemTime>,
    #[cfg(not(unix))]
    first_line: Vec<u8>,
}

impl FileIdentity {
    fn from_metadata(meta: &Metadata, _path: &Path) -> Self {
        #[cfg(unix)]
        {
            Self {
                dev: meta.dev(),
                ino: meta.ino(),
            }
        }
        #[cfg(not(unix))]
        {
            let first_line = File::open(_path)
                .ok()
                .and_then(|file| {
                    let mut reader = BufReader::new(file);
                    let mut line = Vec::new();
                    reader.read_until(b'\n', &mut line).ok()?;
                    Some(line)
                })
                .unwrap_or_default();
            Self {
                modified: meta.modified().ok(),
                first_line,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionCatalog {
    sessions_dir: PathBuf,
    loaded_offset: u64,
    file_identity: Option<FileIdentity>,
    total_records: usize,
    entries: HashMap<MakiId, CatalogEntry>,
}

impl SessionCatalog {
    pub fn open_or_load(sessions_dir: &Path) -> Result<Self, CatalogError> {
        let mut catalog = Self {
            sessions_dir: sessions_dir.to_path_buf(),
            loaded_offset: 0,
            file_identity: None,
            total_records: 0,
            entries: HashMap::new(),
        };
        let path = catalog_path(sessions_dir);
        if path.exists() {
            catalog.read_from_offset(&path, 0)?;
        }
        Ok(catalog)
    }

    pub fn sessions_dir(&self) -> &Path {
        &self.sessions_dir
    }

    pub fn entries(&self) -> &HashMap<MakiId, CatalogEntry> {
        &self.entries
    }

    pub fn get(&self, id: &MakiId) -> Option<&CatalogEntry> {
        self.entries.get(id)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn loaded_offset(&self) -> u64 {
        self.loaded_offset
    }

    pub fn total_records(&self) -> usize {
        self.total_records
    }

    pub fn refresh(&mut self) -> Result<bool, CatalogError> {
        let path = catalog_path(&self.sessions_dir);
        let meta = match fs::metadata(&path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if self.entries.is_empty() && self.loaded_offset == 0 && self.file_identity.is_none()
                {
                    return Ok(false);
                }
                self.entries.clear();
                self.loaded_offset = 0;
                self.file_identity = None;
                self.total_records = 0;
                return Ok(true);
            }
            Err(e) => return Err(CatalogError::Io(e)),
        };

        let identity = FileIdentity::from_metadata(&meta, &path);
        let identity_changed = self.file_identity.as_ref() != Some(&identity);
        let file_len = meta.len();

        if !identity_changed && file_len == self.loaded_offset {
            return Ok(false);
        }
        if identity_changed || file_len < self.loaded_offset {
            self.entries.clear();
            self.loaded_offset = 0;
            self.total_records = 0;
            let loaded = self.read_from_offset(&path, 0)?;
            return Ok(loaded || identity_changed);
        }

        self.read_from_offset(&path, self.loaded_offset)
    }

    pub fn upsert(sessions_dir: &Path, entry: CatalogEntry) -> Result<(), CatalogError> {
        let normalized = entry.normalized();
        append_record_and_maybe_compact(sessions_dir, &CatalogRecord::Upsert(normalized))
    }

    pub fn delete(sessions_dir: &Path, id: MakiId) -> Result<(), CatalogError> {
        let record = CatalogRecord::Delete {
            id,
            deleted_at: now_epoch(),
        };
        append_record_and_maybe_compact(sessions_dir, &record)
    }

    pub fn rebuild_from_sessions_dir(sessions_dir: &Path) -> Result<Self, CatalogError> {
        fs::create_dir_all(sessions_dir)?;

        let path = catalog_path(sessions_dir);
        let pre_snapshot = snapshot_file_head(&path);

        // Scan session files outside the catalog lock so concurrent upserts/deletes
        // aren't blocked while rebuilding across thousands of session files.
        let mut entries = HashMap::new();
        for entry in fs::read_dir(sessions_dir)? {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            let entry_path = entry.path();
            if !is_session_jsonl(&entry_path) {
                continue;
            }
            if let Some(catalog_entry) = scan_session_file(&entry_path) {
                entries.insert(catalog_entry.id, catalog_entry);
            }
        }

        let _lock = Lock::acquire_retrying(&catalog_lock_path(sessions_dir))?;
        reconcile_concurrent_records(&path, pre_snapshot.as_ref(), &mut entries)?;

        let buf = serialize_compacted(&entries)?;
        atomic_write(&path, &buf)?;
        let file_identity = fs::metadata(&path)
            .ok()
            .map(|meta| FileIdentity::from_metadata(&meta, &path));

        Ok(Self {
            sessions_dir: sessions_dir.to_path_buf(),
            loaded_offset: buf.len() as u64,
            file_identity,
            total_records: entries.len(),
            entries,
        })
    }

    pub fn filter_and_rank(&self, query: &CatalogQuery, ctx: &QueryContext) -> Vec<CatalogMatch> {
        let mut results = Vec::new();
        for entry in self.entries.values() {
            if !matches_facets(entry, query, ctx, true) {
                continue;
            }
            if let Some(score) = score_entry(entry, query, ctx) {
                results.push(CatalogMatch {
                    entry: entry.clone(),
                    score,
                });
            }
        }
        results.sort_unstable_by(cmp_catalog_match);
        results
    }

    /// Selects candidate sessions for Tier 2 deep search using metadata facets only
    /// (`cwd`, `repo`, `label`, `branch`, `since`, `before`, and `file` only when
    /// `!entry.touched_files_truncated`), sorted newest-first. Never rejects a session
    /// because free-text query terms or phrases don't appear in catalog metadata.
    pub fn candidates_for_deep_search(
        &self,
        query: &CatalogQuery,
        ctx: &QueryContext,
    ) -> Vec<CatalogEntry> {
        let mut candidates: Vec<CatalogEntry> = self
            .entries
            .values()
            .filter(|entry| matches_facets(entry, query, ctx, false))
            .cloned()
            .collect();
        candidates.sort_unstable_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        candidates
    }

    fn read_from_offset(&mut self, path: &Path, start_offset: u64) -> Result<bool, CatalogError> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        let identity = FileIdentity::from_metadata(&meta, path);
        file.seek(SeekFrom::Start(start_offset))?;
        let mut reader = BufReader::new(file);
        let mut offset = start_offset;
        let mut line = Vec::new();
        let mut changed = false;

        loop {
            line.clear();
            let read_bytes = reader.read_until(b'\n', &mut line)?;
            if read_bytes == 0 {
                break;
            }
            if !line.ends_with(b"\n") {
                break;
            }
            offset += read_bytes as u64;
            let trimmed = trim_ascii_line(&line);
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_slice::<CatalogRecord>(trimmed) {
                Ok(record) => {
                    self.apply_record(record);
                    changed = true;
                }
                Err(error) => {
                    warn!(offset, %error, "skipping corrupt catalog record");
                }
            }
        }

        self.loaded_offset = offset;
        self.file_identity = Some(identity);
        Ok(changed)
    }

    fn apply_record(&mut self, record: CatalogRecord) {
        self.total_records += 1;
        match record {
            CatalogRecord::Upsert(entry) => {
                self.entries.insert(entry.id, entry);
            }
            CatalogRecord::Delete { id, .. } => {
                self.entries.remove(&id);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChipKind {
    Cwd,
    Repo,
    Label,
    Branch,
    File,
    Role,
    Tool,
    Since,
    Before,
    Text,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryChip {
    pub kind: ChipKind,
    pub value: String,
    pub span: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoleFilter {
    User,
    Assistant,
    Tool,
}

impl RoleFilter {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::User => ROLE_USER,
            Self::Assistant => ROLE_ASSISTANT,
            Self::Tool => ROLE_TOOL,
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            ROLE_USER => Some(Self::User),
            ROLE_ASSISTANT => Some(Self::Assistant),
            ROLE_TOOL => Some(Self::Tool),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimeBound {
    RelativeSecs(u64),
    EpochSecs(u64),
}

impl TimeBound {
    pub fn resolve_since(&self, now_secs: u64) -> u64 {
        match self {
            Self::RelativeSecs(delta) => now_secs.saturating_sub(*delta),
            Self::EpochSecs(epoch) => *epoch,
        }
    }

    pub fn resolve_before(&self, now_secs: u64) -> u64 {
        match self {
            Self::RelativeSecs(delta) => now_secs.saturating_sub(*delta),
            Self::EpochSecs(epoch) => *epoch,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CatalogQuery {
    pub cwd: Vec<String>,
    pub repo: Vec<String>,
    pub labels: Vec<String>,
    pub branches: Vec<String>,
    pub files: Vec<String>,
    pub roles: Vec<RoleFilter>,
    pub tools: Vec<String>,
    pub since: Option<TimeBound>,
    pub before: Option<TimeBound>,
    pub deep_text_explicit: bool,
    pub phrases: Vec<String>,
    pub terms: Vec<String>,
    chips: Vec<QueryChip>,
}

impl CatalogQuery {
    pub fn parse(raw: &str) -> Self {
        let mut query = Self::default();
        let tokens = tokenize_query(raw);

        for token in tokens {
            if token.quoted {
                if !token.value.is_empty() {
                    query.phrases.push(token.value);
                }
                continue;
            }
            if let Some((key, val)) = split_chip_token(&token.value)
                && try_apply_chip(&mut query, key, val, token.span.clone())
            {
                continue;
            }
            if !token.value.is_empty() {
                query.terms.push(token.value);
            }
        }

        query
    }

    pub fn chips(&self) -> &[QueryChip] {
        &self.chips
    }

    pub fn has_text_terms(&self) -> bool {
        !self.terms.is_empty() || !self.phrases.is_empty()
    }

    pub fn wants_deep_search(&self) -> bool {
        self.deep_text_explicit || !self.roles.is_empty() || !self.tools.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub struct QueryContext {
    pub current_cwd: Option<String>,
    pub current_repo_root: Option<String>,
    pub now_secs: u64,
}

impl QueryContext {
    pub fn with_now(current_cwd: Option<String>, current_repo_root: Option<String>) -> Self {
        Self {
            current_cwd,
            current_repo_root,
            now_secs: now_epoch(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogMatch {
    pub entry: CatalogEntry,
    pub score: u32,
}

pub fn catalog_path(sessions_dir: &Path) -> PathBuf {
    sessions_dir.join(CATALOG_FILE)
}

pub fn detect_repo_root(cwd: &Path) -> Option<String> {
    cwd.ancestors()
        .find(|dir| dir.join(GIT_MARKER).exists())
        .map(|root| canonicalize_clean(root).to_string_lossy().into_owned())
}

fn catalog_lock_path(sessions_dir: &Path) -> PathBuf {
    sessions_dir.join(LOCKS_DIR).join(CATALOG_LOCK_NAME)
}

struct FileHeadSnapshot {
    identity: FileIdentity,
    len: u64,
}

fn snapshot_file_head(path: &Path) -> Option<FileHeadSnapshot> {
    let meta = fs::metadata(path).ok()?;
    Some(FileHeadSnapshot {
        identity: FileIdentity::from_metadata(&meta, path),
        len: meta.len(),
    })
}

fn reconcile_concurrent_records(
    path: &Path,
    pre: Option<&FileHeadSnapshot>,
    entries: &mut HashMap<MakiId, CatalogEntry>,
) -> Result<(), CatalogError> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(CatalogError::Io(e)),
    };
    let cur_identity = FileIdentity::from_metadata(&meta, path);
    let cur_len = meta.len();

    let start_offset = match pre {
        Some(prev) if prev.identity == cur_identity && cur_len >= prev.len => {
            if cur_len == prev.len {
                return Ok(());
            }
            prev.len
        }
        Some(_) | None => 0,
    };

    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(start_offset))?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 || !line.ends_with(b"\n") {
            break;
        }
        let trimmed = trim_ascii_line(&line);
        if trimmed.is_empty() {
            continue;
        }
        let Ok(record) = serde_json::from_slice::<CatalogRecord>(trimmed) else {
            continue;
        };
        match record {
            CatalogRecord::Upsert(concurrent) => {
                let replace = match entries.get(&concurrent.id) {
                    Some(scanned) => concurrent.updated_at >= scanned.updated_at,
                    None => true,
                };
                if replace {
                    entries.insert(concurrent.id, concurrent);
                }
            }
            CatalogRecord::Delete { id, deleted_at } => {
                let should_delete = entries
                    .get(&id)
                    .is_some_and(|scanned| deleted_at >= scanned.updated_at);
                if should_delete {
                    entries.remove(&id);
                }
            }
        }
    }
    Ok(())
}

fn truncate_torn_tail(file: &mut File) -> Result<(), CatalogError> {
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::Start(len - 1))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok(());
    }

    let mut end = len;
    let mut buf = [0u8; 4096];
    let mut new_len = 0u64;
    while end > 0 {
        let chunk_len = end.min(buf.len() as u64) as usize;
        let start = end - chunk_len as u64;
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut buf[..chunk_len])?;
        if let Some(rel_pos) = buf[..chunk_len].iter().rposition(|&b| b == b'\n') {
            new_len = start + rel_pos as u64 + 1;
            break;
        }
        end = start;
    }

    file.set_len(new_len)?;
    file.sync_data()?;
    Ok(())
}

fn append_record_and_maybe_compact(
    sessions_dir: &Path,
    record: &CatalogRecord,
) -> Result<(), CatalogError> {
    fs::create_dir_all(sessions_dir)?;
    let _lock = Lock::acquire_retrying(&catalog_lock_path(sessions_dir))?;
    let path = catalog_path(sessions_dir);

    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');

    let existed = path.exists();
    let file_len = {
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)?;
        truncate_torn_tail(&mut file)?;
        file.seek(SeekFrom::End(0))?;
        file.write_all(&line)?;
        file.sync_data()?;
        file.metadata()?.len()
    };
    if !existed {
        sync_parent_dir(&path);
    }

    if file_len < COMPACT_CHECK_MIN_FILE_BYTES {
        return Ok(());
    }

    // Cheaply count lines first so full JSON parsing only runs once the file
    // actually has enough total records to exceed the compaction threshold.
    let line_count = count_newline_terminated_lines(&path)?;
    if line_count <= COMPACT_MIN_STALE_RECORDS {
        return Ok(());
    }

    let (total_records, live_entries) = load_all_for_compaction_check(&path)?;
    let stale_records = total_records.saturating_sub(live_entries.len());
    if should_compact(stale_records, live_entries.len()) {
        let compacted = serialize_compacted(&live_entries)?;
        atomic_write(&path, &compacted)?;
    }

    Ok(())
}

fn count_newline_terminated_lines(path: &Path) -> Result<usize, CatalogError> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; 8192];
    let mut count = 0usize;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        count += buf[..n].iter().filter(|&&b| b == b'\n').count();
    }
    Ok(count)
}

fn should_compact(stale_records: usize, live_count: usize) -> bool {
    stale_records > COMPACT_MIN_STALE_RECORDS
        && stale_records > live_count.saturating_mul(COMPACT_STALE_MULTIPLIER)
}

fn load_all_for_compaction_check(
    path: &Path,
) -> Result<(usize, HashMap<MakiId, CatalogEntry>), CatalogError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let mut total = 0usize;
    let mut live = HashMap::new();

    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        if !line.ends_with(b"\n") {
            break;
        }
        let trimmed = trim_ascii_line(&line);
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(record) = serde_json::from_slice::<CatalogRecord>(trimmed) {
            total += 1;
            match record {
                CatalogRecord::Upsert(entry) => {
                    live.insert(entry.id, entry);
                }
                CatalogRecord::Delete { id, .. } => {
                    live.remove(&id);
                }
            }
        }
    }

    Ok((total, live))
}

fn serialize_compacted(entries: &HashMap<MakiId, CatalogEntry>) -> Result<Vec<u8>, CatalogError> {
    let mut ordered: Vec<&CatalogEntry> = entries.values().collect();
    ordered.sort_unstable_by_key(|a| a.id);
    let mut buf = Vec::new();
    for entry in ordered {
        serde_json::to_writer(&mut buf, &CatalogRecord::Upsert(entry.clone()))?;
        buf.push(b'\n');
    }
    Ok(buf)
}

fn trim_ascii_line(line: &[u8]) -> &[u8] {
    let mut end = line.len();
    while end > 0 && matches!(line[end - 1], b'\n' | b'\r' | b' ' | b'\t') {
        end -= 1;
    }
    &line[..end]
}

fn is_session_jsonl(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    if path.file_name().and_then(|n| n.to_str()) == Some(CATALOG_FILE) {
        return false;
    }
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(JSONL_EXTENSION))
}

#[derive(Deserialize)]
struct RawHeader {
    #[serde(default)]
    v: u32,
    id: MakiId,
    #[serde(default)]
    cwd: String,
    #[serde(default)]
    created_at: u64,
    #[serde(default)]
    repo_root: Option<String>,
}

fn expected_session_id_from_path(path: &Path) -> Option<MakiId> {
    path.file_stem()?.to_str()?.parse::<MakiId>().ok()
}

fn scan_session_file(path: &Path) -> Option<CatalogEntry> {
    let expected_id = expected_session_id_from_path(path)?;
    let file_size = fs::metadata(path).ok()?.len();
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();

    if reader.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let first_val: Value = serde_json::from_str(line.trim_end()).ok()?;
    if first_val.get("t").and_then(Value::as_str) != Some("header") {
        return None;
    }
    let version = first_val.get("v").and_then(Value::as_u64)? as u32;

    if version == JOURNAL_VERSION {
        return scan_v4_session_file(path, expected_id);
    }

    if !(MIN_LOG_FORMAT_VERSION..=MAX_LEGACY_LOG_FORMAT_VERSION).contains(&version) {
        return None;
    }

    let header: RawHeader = serde_json::from_value(first_val).ok()?;
    if header.id != expected_id {
        return None;
    }

    let mut state = LegacyScanState::new(header, file_size);
    loop {
        line.clear();
        let read = match reader.read_line(&mut line) {
            Ok(n) => n,
            Err(_) => break,
        };
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            continue;
        }
        state.consume_line(trimmed);
    }

    Some(state.finish())
}

fn scan_v4_session_file(path: &Path, expected_id: MakiId) -> Option<CatalogEntry> {
    let mut state = V4ScanState::default();
    let mut reader = path.parent().map(|dir| PackReader::new(dir, expected_id));
    let commit_info = read_committed(path, |_offset, _len, record| {
        state.consume_record(record, reader.as_mut());
    })
    .ok()?;

    if commit_info.session_id != expected_id {
        return None;
    }

    state.finish(commit_info.session_id, commit_info.journal_end)
}

#[derive(Default)]
struct V4ScanState {
    has_header: bool,
    cwd: String,
    repo_root: Option<String>,
    title: Option<String>,
    first_user_msg: Option<String>,
    last_user_msg: Option<String>,
    created_at: u64,
    updated_at: u64,
    turn_count: u32,
    branches: HashMap<BranchId, Option<String>>,
    labels: HashMap<(LabelTarget, String), Option<String>>,
    touched_files: Vec<String>,
    touched_seen: HashSet<String>,
    touched_files_truncated: bool,
}

impl V4ScanState {
    fn consume_record(&mut self, record: JournalRecord, reader: Option<&mut PackReader>) {
        match record {
            JournalRecord::Header {
                v, cwd, created_at, ..
            } if v == JOURNAL_VERSION => {
                self.has_header = true;
                self.repo_root = if cwd.is_empty() {
                    None
                } else {
                    detect_repo_root(Path::new(&cwd))
                };
                self.cwd = cwd;
                self.created_at = created_at;
                self.updated_at = self.updated_at.max(created_at);
            }
            JournalRecord::Branch {
                id,
                name,
                created_at,
                ..
            } => {
                let normalized_name = name
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty());
                self.branches.insert(id, normalized_name);
                self.bump_updated_at(created_at);
            }
            JournalRecord::Message {
                ts,
                role,
                flags,
                preview,
                payload,
                files,
                tools,
                ..
            } => {
                self.bump_updated_at(ts);
                let (resolved_role, _, resolved_preview) =
                    resolve_legacy_message_meta(role, flags, &preview, &tools, &payload, reader);
                if resolved_role == NodeRole::User {
                    self.turn_count = self.turn_count.saturating_add(1);
                    let trimmed = resolved_preview.trim();
                    if !trimmed.is_empty() {
                        let snippet = truncate_snippet(trimmed, MAX_SNIPPET_CHARS);
                        if self.first_user_msg.is_none() {
                            self.first_user_msg = Some(snippet.clone());
                        }
                        self.last_user_msg = Some(snippet);
                    }
                }
                for file in &files {
                    self.record_touched_file(file);
                }
            }
            JournalRecord::Compaction { ts, .. } => {
                self.bump_updated_at(ts);
            }
            JournalRecord::BranchSummary { ts, files, .. } => {
                self.bump_updated_at(ts);
                for file in &files {
                    self.record_touched_file(file);
                }
            }
            JournalRecord::Label {
                target,
                key,
                value,
                ts,
                ..
            } => {
                self.bump_updated_at(ts);
                let map_key = (target, key);
                match value {
                    Some(v) => {
                        let trimmed = v.trim();
                        if trimmed.is_empty() {
                            self.labels.remove(&map_key);
                        } else {
                            self.labels.insert(map_key, Some(trimmed.to_string()));
                        }
                    }
                    None => {
                        self.labels.remove(&map_key);
                    }
                }
            }
            JournalRecord::Checkout { ts, .. } => {
                self.bump_updated_at(ts);
            }
            JournalRecord::Meta {
                title,
                updated_at,
                cwd,
                ..
            } => {
                if !title.trim().is_empty() {
                    self.title = Some(title);
                }
                self.bump_updated_at(updated_at);
                if let Some(new_cwd) = cwd
                    && !new_cwd.is_empty()
                {
                    if self.repo_root.is_none() {
                        self.repo_root = detect_repo_root(Path::new(&new_cwd));
                    }
                    self.cwd = new_cwd;
                }
            }
            JournalRecord::Header { .. }
            | JournalRecord::Frame { .. }
            | JournalRecord::Output { .. }
            | JournalRecord::Subagent { .. }
            | JournalRecord::Checkpoint { .. }
            | JournalRecord::Commit { .. } => {}
        }
    }

    fn bump_updated_at(&mut self, ts: u64) {
        let secs = normalize_epoch_to_secs(ts);
        if secs > self.updated_at {
            self.updated_at = secs;
        }
    }

    fn record_touched_file(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 512 || trimmed.contains('\n') {
            return;
        }
        let normalized = relativize_path(trimmed, &self.cwd);
        if self.touched_seen.contains(&normalized) {
            return;
        }
        if self.touched_files.len() >= MAX_TOUCHED_FILES {
            self.touched_files_truncated = true;
            return;
        }
        self.touched_seen.insert(normalized.clone());
        self.touched_files.push(normalized);
    }

    fn finish(self, id: MakiId, journal_end: u64) -> Option<CatalogEntry> {
        if !self.has_header {
            return None;
        }

        let mut branch_names: Vec<String> = self.branches.values().flatten().cloned().collect();
        dedup_non_empty(&mut branch_names);
        branch_names.sort();
        let branch_count = (self.branches.len() as u32).max(1);

        let mut labels: Vec<String> = self.labels.values().flatten().cloned().collect();
        dedup_non_empty(&mut labels);
        labels.sort();

        let title = self
            .title
            .or_else(|| self.first_user_msg.clone())
            .unwrap_or_else(|| DEFAULT_TITLE.to_string());

        Some(
            CatalogEntry {
                id,
                cwd: self.cwd,
                repo_root: self.repo_root,
                title,
                first_user_msg: self.first_user_msg.unwrap_or_default(),
                last_user_msg: self.last_user_msg.unwrap_or_default(),
                created_at: self.created_at,
                updated_at: self.updated_at,
                turn_count: self.turn_count,
                branch_count,
                branch_names,
                labels,
                touched_files: self.touched_files,
                touched_files_truncated: self.touched_files_truncated,
                format_version: JOURNAL_VERSION,
                file_size: journal_end,
            }
            .normalized(),
        )
    }
}

struct LegacyScanState {
    id: MakiId,
    cwd: String,
    repo_root: Option<String>,
    title: Option<String>,
    first_user_msg: Option<String>,
    last_user_msg: Option<String>,
    created_at: u64,
    updated_at: u64,
    turn_count: u32,
    format_version: u32,
    file_size: u64,
    touched_files: Vec<String>,
    touched_seen: HashSet<String>,
    touched_files_truncated: bool,
}

impl LegacyScanState {
    fn new(header: RawHeader, file_size: u64) -> Self {
        let repo_root = header.repo_root.or_else(|| {
            if header.cwd.is_empty() {
                None
            } else {
                detect_repo_root(Path::new(&header.cwd))
            }
        });
        Self {
            id: header.id,
            cwd: header.cwd,
            repo_root,
            title: None,
            first_user_msg: None,
            last_user_msg: None,
            created_at: header.created_at,
            updated_at: header.created_at,
            turn_count: 0,
            format_version: header.v,
            file_size,
            touched_files: Vec::new(),
            touched_seen: HashSet::new(),
            touched_files_truncated: false,
        }
    }

    fn consume_line(&mut self, line: &str) {
        if line.len() > MAX_INLINE_TEXT_SCAN_BYTES && !line.starts_with(r#"{"t":"meta""#) {
            if line.starts_with(r#"{"t":"msg""#) {
                self.consume_large_msg_prefix(line);
            }
            return;
        }

        let Ok(val) = serde_json::from_str::<Value>(line) else {
            return;
        };
        let Some(tag) = val.get("t").and_then(Value::as_str) else {
            return;
        };

        if let Some(ts) = extract_timestamp_secs(&val)
            && ts > self.updated_at
        {
            self.updated_at = ts;
        }

        match tag {
            "meta" => self.consume_meta(&val),
            "msg" => self.consume_msg(&val),
            "out" => self.consume_out(&val),
            "cwd" => {
                if let Some(cwd) = val.get("cwd").and_then(Value::as_str)
                    && !cwd.is_empty()
                {
                    self.cwd = cwd.to_string();
                }
            }
            _ => {}
        }
    }

    fn consume_large_msg_prefix(&mut self, line: &str) {
        if line.contains(r#""role":"user""#)
            && !line.contains(r#""type":"tool_result""#)
            && !line.contains(r#""kind":"context_update""#)
            && !line.contains(r#""kind":{"context_update""#)
            && !line.contains(r#""kind":"observation""#)
            && !line.contains(r#""display_text":"""#)
        {
            self.turn_count = self.turn_count.saturating_add(1);
        }
    }

    fn consume_meta(&mut self, val: &Value) {
        if let Some(title) = val.get("title").and_then(Value::as_str)
            && !title.trim().is_empty()
        {
            self.title = Some(title.to_string());
        }
        if let Some(updated_at) = val.get("updated_at").and_then(Value::as_u64)
            && updated_at > self.updated_at
        {
            self.updated_at = updated_at;
        }
        if let Some(cwd) = val.get("cwd").and_then(Value::as_str)
            && !cwd.is_empty()
        {
            self.cwd = cwd.to_string();
        }
        if let Some(repo) = val.get("repo_root").and_then(Value::as_str)
            && !repo.is_empty()
        {
            self.repo_root = Some(repo.to_string());
        }
    }

    fn consume_msg(&mut self, val: &Value) {
        let msg_obj = val.get("d").unwrap_or(val);
        let msg_for_role = if msg_obj.get("role").is_some() {
            msg_obj
        } else {
            val
        };
        let (role, preview, _, _) = message_details(msg_for_role);
        let text = if !preview.is_empty() {
            Some(preview)
        } else {
            msg_obj
                .get("preview")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };

        if role == NodeRole::User
            && let Some(text) = text
        {
            self.turn_count = self.turn_count.saturating_add(1);
            let snippet = truncate_snippet(&text, MAX_SNIPPET_CHARS);
            if self.first_user_msg.is_none() {
                self.first_user_msg = Some(snippet.clone());
            }
            self.last_user_msg = Some(snippet);
        }

        if let Some(blocks) = msg_obj.get("content").and_then(Value::as_array) {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("tool_use")
                    && let Some(input) = block.get("input")
                {
                    self.collect_paths_from_value(input);
                }
            }
        }
    }

    fn consume_out(&mut self, val: &Value) {
        if let Some(d) = val.get("d") {
            self.collect_paths_from_value(d);
        }
        if let Some(path) = val.get("path").and_then(Value::as_str) {
            self.record_touched_file(path);
        }
    }

    fn collect_paths_from_value(&mut self, val: &Value) {
        match val {
            Value::Object(map) => {
                for key in PATH_PARAM_KEYS {
                    if let Some(s) = map.get(*key).and_then(Value::as_str) {
                        self.record_touched_file(s);
                    }
                }
                for nested in map.values() {
                    if let Value::Object(inner) = nested {
                        for key in PATH_PARAM_KEYS {
                            if let Some(s) = inner.get(*key).and_then(Value::as_str) {
                                self.record_touched_file(s);
                            }
                        }
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Value::Object(_) = item {
                        self.collect_paths_from_value(item);
                    }
                }
            }
            _ => {}
        }
    }

    fn record_touched_file(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 512 || trimmed.contains('\n') {
            return;
        }
        let normalized = relativize_path(trimmed, &self.cwd);
        if self.touched_seen.contains(&normalized) {
            return;
        }
        if self.touched_files.len() >= MAX_TOUCHED_FILES {
            self.touched_files_truncated = true;
            return;
        }
        self.touched_seen.insert(normalized.clone());
        self.touched_files.push(normalized);
    }

    fn finish(self) -> CatalogEntry {
        let title = self
            .title
            .or_else(|| self.first_user_msg.clone())
            .unwrap_or_else(|| DEFAULT_TITLE.to_string());

        CatalogEntry {
            id: self.id,
            cwd: self.cwd,
            repo_root: self.repo_root,
            title,
            first_user_msg: self.first_user_msg.unwrap_or_default(),
            last_user_msg: self.last_user_msg.unwrap_or_default(),
            created_at: self.created_at,
            updated_at: self.updated_at,
            turn_count: self.turn_count,
            branch_count: 1,
            branch_names: Vec::new(),
            labels: Vec::new(),
            touched_files: self.touched_files,
            touched_files_truncated: self.touched_files_truncated,
            format_version: self.format_version,
            file_size: self.file_size,
        }
        .normalized()
    }
}

fn extract_timestamp_secs(val: &Value) -> Option<u64> {
    if let Some(ts_ms) = val.get("ts").and_then(Value::as_u64) {
        return Some(normalize_epoch_to_secs(ts_ms));
    }
    if let Some(ts) = val.get("updated_at").and_then(Value::as_u64) {
        return Some(normalize_epoch_to_secs(ts));
    }
    if let Some(ts) = val
        .get("d")
        .and_then(|d| d.get("created_at"))
        .and_then(Value::as_u64)
    {
        return Some(normalize_epoch_to_secs(ts));
    }
    None
}

fn normalize_epoch_to_secs(ts: u64) -> u64 {
    // Threshold: ~year 2286 in seconds vs year 2001 in milliseconds.
    const MS_THRESHOLD: u64 = 10_000_000_000;
    if ts >= MS_THRESHOLD { ts / 1_000 } else { ts }
}

fn relativize_path(raw: &str, cwd: &str) -> String {
    if cwd.is_empty() {
        return raw.to_string();
    }
    let path = Path::new(raw);
    if let Ok(rel) = path.strip_prefix(cwd) {
        let s = rel.to_string_lossy();
        if !s.is_empty() {
            return s.into_owned();
        }
    }
    raw.to_string()
}

fn truncate_snippet(raw: &str, max_chars: usize) -> String {
    let collapsed = normalize_title(raw);
    let mut chars = collapsed.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

fn dedup_non_empty(items: &mut Vec<String>) {
    let mut seen = HashSet::new();
    items.retain(|item| {
        let trimmed = item.trim();
        !trimmed.is_empty() && seen.insert(trimmed.to_string())
    });
}

// -- Query Tokenizer & Parser --

struct RawToken {
    value: String,
    span: Range<usize>,
    quoted: bool,
}

fn tokenize_query(raw: &str) -> Vec<RawToken> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }

        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            let mut value = String::new();
            while i < len && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < len && matches!(bytes[i + 1], b'"' | b'\\') {
                    i += 1;
                }
                let ch = raw[i..].chars().next().unwrap();
                value.push(ch);
                i += ch.len_utf8();
            }
            if i < len && bytes[i] == b'"' {
                i += 1;
            }
            tokens.push(RawToken {
                value,
                span: start..i,
                quoted: true,
            });
            continue;
        }

        let start = i;
        let mut value = String::new();
        while i < len && !bytes[i].is_ascii_whitespace() {
            if bytes[i] == b'"' {
                // Allow quoted value inside a chip like `label:"needs review"` or `text:"cache read"`.
                i += 1;
                while i < len && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < len && matches!(bytes[i + 1], b'"' | b'\\') {
                        i += 1;
                    }
                    let ch = raw[i..].chars().next().unwrap();
                    value.push(ch);
                    i += ch.len_utf8();
                }
                if i < len && bytes[i] == b'"' {
                    i += 1;
                }
            } else {
                let ch = raw[i..].chars().next().unwrap();
                value.push(ch);
                i += ch.len_utf8();
            }
        }
        tokens.push(RawToken {
            value,
            span: start..i,
            quoted: false,
        });
    }

    tokens
}

fn split_chip_token(token: &str) -> Option<(&str, &str)> {
    let (key, val) = token.split_once(':')?;
    if key.is_empty() || val.is_empty() {
        return None;
    }
    Some((key, val))
}

fn try_apply_chip(query: &mut CatalogQuery, key: &str, val: &str, span: Range<usize>) -> bool {
    let lower_key = key.to_ascii_lowercase();
    let kind = match lower_key.as_str() {
        CHIP_CWD => {
            query.cwd.push(val.to_string());
            ChipKind::Cwd
        }
        CHIP_REPO => {
            query.repo.push(val.to_string());
            ChipKind::Repo
        }
        CHIP_LABEL => {
            query.labels.push(val.to_string());
            ChipKind::Label
        }
        CHIP_BRANCH => {
            query.branches.push(val.to_string());
            ChipKind::Branch
        }
        CHIP_FILE => {
            query.files.push(val.to_string());
            ChipKind::File
        }
        CHIP_ROLE => {
            let Some(role) = RoleFilter::parse(val) else {
                return false;
            };
            query.roles.push(role);
            ChipKind::Role
        }
        CHIP_TOOL => {
            query.tools.push(val.to_string());
            ChipKind::Tool
        }
        CHIP_SINCE => {
            let Some(bound) = parse_time_bound(val, false) else {
                return false;
            };
            query.since = Some(bound);
            ChipKind::Since
        }
        CHIP_BEFORE => {
            let Some(bound) = parse_time_bound(val, true) else {
                return false;
            };
            query.before = Some(bound);
            ChipKind::Before
        }
        CHIP_TEXT => {
            query.deep_text_explicit = true;
            if val.contains(char::is_whitespace) {
                query.phrases.push(val.to_string());
            } else {
                query.terms.push(val.to_string());
            }
            ChipKind::Text
        }
        _ => return false,
    };

    query.chips.push(QueryChip {
        kind,
        value: val.to_string(),
        span,
    });
    true
}

fn parse_time_bound(raw: &str, end_of_day: bool) -> Option<TimeBound> {
    if let Some(rel) = parse_relative_duration(raw) {
        return Some(TimeBound::RelativeSecs(rel));
    }
    parse_ymd_epoch(raw, end_of_day).map(TimeBound::EpochSecs)
}

fn parse_relative_duration(raw: &str) -> Option<u64> {
    let (num_str, mult) = if let Some(n) = raw.strip_suffix(['h', 'H']) {
        (n, SECS_PER_HOUR)
    } else if let Some(n) = raw.strip_suffix(['d', 'D']) {
        (n, SECS_PER_DAY)
    } else {
        (raw.strip_suffix(['w', 'W'])?, SECS_PER_WEEK)
    };
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let count: u64 = num_str.parse().ok()?;
    if count == 0 {
        return None;
    }
    count.checked_mul(mult)
}

fn parse_ymd_epoch(raw: &str, end_of_day: bool) -> Option<u64> {
    let mut parts = raw.split('-');
    let y_str = parts.next()?;
    let m_str = parts.next()?;
    let d_str = parts.next()?;
    if parts.next().is_some() || y_str.len() != 4 || m_str.len() != 2 || d_str.len() != 2 {
        return None;
    }
    let year: i64 = y_str.parse().ok()?;
    let month: u32 = m_str.parse().ok()?;
    let day: u32 = d_str.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=days_in_month(year, month)).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if days < 0 {
        return None;
    }
    let base = (days as u64).checked_mul(SECS_PER_DAY)?;
    if end_of_day {
        base.checked_add(SECS_PER_DAY - 1)
    } else {
        Some(base)
    }
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days algorithm (UTC days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * DAYS_PER_400_YEARS + doe - UNIX_EPOCH_CIVIL_DAYS
}

// -- Facet Filtering & Deterministic Scoring --

fn matches_facets(
    entry: &CatalogEntry,
    query: &CatalogQuery,
    ctx: &QueryContext,
    enforce_file_when_truncated: bool,
) -> bool {
    for cwd_filter in &query.cwd {
        if cwd_filter == "." {
            let Some(cur) = ctx.current_cwd.as_deref() else {
                return false;
            };
            if !path_matches_scope(&entry.cwd, cur) {
                return false;
            }
        } else if !contains_ascii_or_unicode_ci(&entry.cwd, cwd_filter) {
            return false;
        }
    }

    for repo_filter in &query.repo {
        let target = if repo_filter == "." {
            let Some(cur_repo) = ctx.current_repo_root.as_deref() else {
                return false;
            };
            cur_repo
        } else {
            repo_filter.as_str()
        };
        let matched = match entry.repo_root.as_deref() {
            Some(repo) if repo_filter == "." => path_matches_scope(repo, target),
            Some(repo) => contains_ascii_or_unicode_ci(repo, target),
            None => false,
        };
        if !matched {
            return false;
        }
    }

    for label in &query.labels {
        if !entry
            .labels
            .iter()
            .any(|l| contains_ascii_or_unicode_ci(l, label))
        {
            return false;
        }
    }

    for branch in &query.branches {
        if !entry
            .branch_names
            .iter()
            .any(|b| contains_ascii_or_unicode_ci(b, branch))
        {
            return false;
        }
    }

    if enforce_file_when_truncated || !entry.touched_files_truncated {
        for file in &query.files {
            if !entry
                .touched_files
                .iter()
                .any(|f| contains_ascii_or_unicode_ci(f, file))
            {
                return false;
            }
        }
    }

    if let Some(since) = &query.since {
        let min_ts = since.resolve_since(ctx.now_secs);
        if entry.updated_at < min_ts {
            return false;
        }
    }

    if let Some(before) = &query.before {
        let max_ts = before.resolve_before(ctx.now_secs);
        if entry.updated_at > max_ts {
            return false;
        }
    }

    true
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

fn score_entry(entry: &CatalogEntry, query: &CatalogQuery, ctx: &QueryContext) -> Option<u32> {
    let mut score = context_boost(entry, ctx);

    for phrase in &query.phrases {
        let phrase_score = score_needle(entry, phrase, true)?;
        score = score.saturating_add(phrase_score + SCORE_PHRASE_BONUS);
    }

    for term in &query.terms {
        let term_score = score_needle(entry, term, false)?;
        score = score.saturating_add(term_score);
    }

    Some(score)
}

fn context_boost(entry: &CatalogEntry, ctx: &QueryContext) -> u32 {
    let mut boost = 0u32;
    if let Some(cur_repo) = ctx.current_repo_root.as_deref()
        && entry
            .repo_root
            .as_deref()
            .is_some_and(|r| path_matches_scope(r, cur_repo))
    {
        boost += SCORE_CURRENT_REPO_BOOST;
    }
    if let Some(cur_cwd) = ctx.current_cwd.as_deref()
        && path_matches_scope(&entry.cwd, cur_cwd)
    {
        boost += SCORE_CURRENT_CWD_BOOST;
    }

    let age = ctx.now_secs.saturating_sub(entry.updated_at);
    if age <= SECS_PER_DAY {
        boost += SCORE_RECENCY_DAY_BOOST;
    } else if age <= SECS_PER_WEEK {
        boost += SCORE_RECENCY_WEEK_BOOST;
    } else if age <= RECENCY_MONTH_SECS {
        boost += SCORE_RECENCY_MONTH_BOOST;
    }
    boost
}

fn score_needle(entry: &CatalogEntry, needle: &str, exact_only: bool) -> Option<u32> {
    let needle_lower = needle.to_lowercase();
    if needle_lower.is_empty() {
        return Some(0);
    }

    let mut best = 0u32;

    for label in &entry.labels {
        let label_lower = label.to_lowercase();
        if label_lower == needle_lower {
            best = best.max(SCORE_EXACT_LABEL);
        } else if label_lower.contains(&needle_lower) {
            best = best.max(SCORE_LABEL_SUBSTRING);
        }
    }

    let title_lower = entry.title.to_lowercase();
    if title_lower == needle_lower {
        best = best.max(SCORE_EXACT_TITLE);
    } else if title_lower.starts_with(&needle_lower) {
        best = best.max(SCORE_TITLE_PREFIX);
    } else if title_lower.contains(&needle_lower) {
        best = best.max(SCORE_TITLE_SUBSTRING);
    }

    for branch in &entry.branch_names {
        if contains_lower(branch, &needle_lower) {
            best = best.max(SCORE_BRANCH_SUBSTRING);
        }
    }

    for file in &entry.touched_files {
        if contains_lower(file, &needle_lower) {
            best = best.max(SCORE_FILE_SUBSTRING);
        }
    }

    if contains_lower(&entry.first_user_msg, &needle_lower)
        || contains_lower(&entry.last_user_msg, &needle_lower)
    {
        best = best.max(SCORE_USER_MSG_SUBSTRING);
    }

    if contains_lower(&entry.cwd, &needle_lower) {
        best = best.max(SCORE_CWD_SUBSTRING);
    }

    if best > 0 || exact_only {
        return (best > 0).then_some(best);
    }

    if let Some(sub_score) = score_fuzzy_field(&title_lower, &needle_lower) {
        best = best.max(sub_score);
    }
    for label in &entry.labels {
        if let Some(sub_score) = score_fuzzy_field(&label.to_lowercase(), &needle_lower) {
            best = best.max(sub_score);
        }
    }
    for branch in &entry.branch_names {
        if let Some(sub_score) = score_fuzzy_field(&branch.to_lowercase(), &needle_lower) {
            best = best.max(sub_score);
        }
    }
    for file in &entry.touched_files {
        if let Some(sub_score) = score_fuzzy_field(&file.to_lowercase(), &needle_lower) {
            best = best.max(sub_score);
        }
    }

    (best > 0).then_some(best)
}

fn score_fuzzy_field(haystack_lower: &str, needle_lower: &str) -> Option<u32> {
    if haystack_lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|word| word.starts_with(needle_lower))
    {
        return Some(SCORE_WORD_MATCH);
    }
    subsequence_score(haystack_lower, needle_lower)
}

fn subsequence_score(haystack: &str, needle: &str) -> Option<u32> {
    let mut needle_chars = needle.chars();
    let mut target = needle_chars.next()?;
    let mut matched = 0u32;
    let mut consecutive = 0u32;
    let mut bonus = 0u32;
    let mut prev_matched = false;

    for ch in haystack.chars() {
        if ch == target {
            matched += 1;
            if prev_matched {
                consecutive += 1;
                bonus += consecutive.min(4);
            } else {
                consecutive = 0;
            }
            prev_matched = true;
            match needle_chars.next() {
                Some(next) => target = next,
                None => return Some(SCORE_SUBSEQUENCE_BASE + bonus.min(12) + matched.min(8)),
            }
        } else {
            prev_matched = false;
        }
    }

    None
}

fn contains_lower(haystack: &str, needle_lower: &str) -> bool {
    if haystack.is_ascii() && needle_lower.is_ascii() {
        return contains_ascii_ci(haystack.as_bytes(), needle_lower.as_bytes());
    }
    haystack.to_lowercase().contains(needle_lower)
}

fn contains_ascii_or_unicode_ci(haystack: &str, needle: &str) -> bool {
    if haystack.is_ascii() && needle.is_ascii() {
        return contains_ascii_ci(haystack.as_bytes(), needle.as_bytes());
    }
    haystack.to_lowercase().contains(&needle.to_lowercase())
}

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0].to_ascii_lowercase();
    for start in 0..=(haystack.len() - needle.len()) {
        if haystack[start].to_ascii_lowercase() != first {
            continue;
        }
        if haystack[start..start + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
    }
    false
}

/// Compare two catalog matches in canonical rank order (score desc, updated_at desc, id asc).
pub fn cmp_catalog_match(a: &CatalogMatch, b: &CatalogMatch) -> Ordering {
    b.score
        .cmp(&a.score)
        .then_with(|| b.entry.updated_at.cmp(&a.entry.updated_at))
        .then_with(|| a.entry.id.cmp(&b.entry.id))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use test_case::test_case;

    use super::{
        CATALOG_FILE, CatalogEntry, CatalogQuery, ChipKind, MAX_INLINE_TEXT_SCAN_BYTES,
        MAX_SNIPPET_CHARS, MAX_TOUCHED_FILES, QueryContext, RoleFilter, SECS_PER_DAY,
        SECS_PER_HOUR, SECS_PER_WEEK, SessionCatalog, TimeBound, catalog_path,
    };
    use crate::id::MakiId;
    use crate::journal::{JournalRecord, JournalWriter, MAIN_BRANCH_ID, NodeFlags, NodeRole};
    use crate::pack::PACK_INLINE_THRESHOLD;

    const SAMPLE_CWD: &str = "/work/maki";
    const SAMPLE_REPO: &str = "/work/maki";
    const OTHER_CWD: &str = "/work/other";
    const BASE_EPOCH: u64 = 1_770_000_000;

    fn sample_entry(title: &str, updated_at: u64) -> CatalogEntry {
        CatalogEntry {
            id: MakiId::generate(),
            cwd: SAMPLE_CWD.to_string(),
            repo_root: Some(SAMPLE_REPO.to_string()),
            title: title.to_string(),
            first_user_msg: format!("first message for {title}"),
            last_user_msg: format!("last message for {title}"),
            created_at: updated_at.saturating_sub(60),
            updated_at,
            turn_count: 3,
            branch_count: 1,
            branch_names: vec!["main".to_string()],
            labels: vec!["perf".to_string()],
            touched_files: vec!["src/catalog.rs".to_string()],
            touched_files_truncated: false,
            format_version: 3,
            file_size: 4096,
        }
    }

    #[test_case("cwd:.", ChipKind::Cwd, "." ; "cwd_dot")]
    #[test_case("repo:.", ChipKind::Repo, "." ; "repo_dot")]
    #[test_case("label:bugfix", ChipKind::Label, "bugfix" ; "label_chip")]
    #[test_case("branch:exp-1", ChipKind::Branch, "exp-1" ; "branch_chip")]
    #[test_case("file:src/lib.rs", ChipKind::File, "src/lib.rs" ; "file_chip")]
    #[test_case("role:assistant", ChipKind::Role, "assistant" ; "role_chip")]
    #[test_case("tool:bash", ChipKind::Tool, "bash" ; "tool_chip")]
    #[test_case("since:7d", ChipKind::Since, "7d" ; "since_days")]
    #[test_case("since:12h", ChipKind::Since, "12h" ; "since_hours")]
    #[test_case("since:2w", ChipKind::Since, "2w" ; "since_weeks")]
    #[test_case("since:2026-01-15", ChipKind::Since, "2026-01-15" ; "since_date")]
    #[test_case("before:2026-02-01", ChipKind::Before, "2026-02-01" ; "before_date")]
    #[test_case("text:cache", ChipKind::Text, "cache" ; "text_chip")]
    fn parses_single_filter_chip_with_exact_span(
        input: &str,
        expected_kind: ChipKind,
        expected_val: &str,
    ) {
        let padded = format!("  {input}  ");
        let parsed = CatalogQuery::parse(&padded);

        assert_eq!(parsed.chips().len(), 1);
        let chip = &parsed.chips()[0];
        assert_eq!(chip.kind, expected_kind);
        assert_eq!(chip.value, expected_val);
        assert_eq!(&padded[chip.span.clone()], input);
    }

    #[test]
    fn parses_mixed_chips_quoted_phrases_and_free_terms() {
        let raw = r#"repo:. label:perf "cache read" since:7d role:tool tool:grep retry"#;
        let parsed = CatalogQuery::parse(raw);

        assert_eq!(parsed.repo, vec!["."]);
        assert_eq!(parsed.labels, vec!["perf"]);
        assert_eq!(parsed.phrases, vec!["cache read"]);
        assert_eq!(
            parsed.since,
            Some(TimeBound::RelativeSecs(7 * SECS_PER_DAY))
        );
        assert_eq!(parsed.roles, vec![RoleFilter::Tool]);
        assert_eq!(parsed.tools, vec!["grep"]);
        assert_eq!(parsed.terms, vec!["retry"]);
        assert!(parsed.wants_deep_search());
        assert_eq!(parsed.chips().len(), 5);

        for chip in parsed.chips() {
            assert!(!raw[chip.span.clone()].contains(' '));
        }
    }

    #[test]
    fn parses_quoted_text_chip_and_relative_units() {
        let parsed = CatalogQuery::parse(r#"text:"exact phrase" since:3h before:2026-01-02"#);
        assert!(parsed.deep_text_explicit);
        assert_eq!(parsed.phrases, vec!["exact phrase"]);
        assert_eq!(
            parsed.since,
            Some(TimeBound::RelativeSecs(3 * SECS_PER_HOUR))
        );
        assert!(matches!(parsed.before, Some(TimeBound::EpochSecs(_))));

        let week = CatalogQuery::parse("since:2w");
        assert_eq!(week.since, Some(TimeBound::RelativeSecs(2 * SECS_PER_WEEK)));
    }

    #[test]
    fn unknown_key_and_invalid_chip_values_fall_back_to_terms() {
        let parsed = CatalogQuery::parse("http://example.com role:system since:never since:é");
        assert!(parsed.chips().is_empty());
        assert_eq!(
            parsed.terms,
            vec![
                "http://example.com",
                "role:system",
                "since:never",
                "since:é"
            ]
        );
    }

    #[test]
    fn torn_append_is_truncated_cleanly_before_next_upsert() {
        let dir = tempfile::TempDir::new().unwrap();
        let e1 = sample_entry("durable", BASE_EPOCH);
        SessionCatalog::upsert(dir.path(), e1.clone()).unwrap();

        let path = catalog_path(dir.path());
        {
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            std::io::Write::write_all(&mut file, br#"{"op":"upsert","id":"torn-without-newline"#)
                .unwrap();
        }

        let e2 = sample_entry("recovered", BASE_EPOCH + 30);
        SessionCatalog::upsert(dir.path(), e2.clone()).unwrap();

        let catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        assert_eq!(catalog.len(), 2);
        assert!(catalog.get(&e1.id).is_some());
        assert_eq!(catalog.get(&e2.id).unwrap().title, "recovered");
    }

    #[test]
    fn refresh_detects_equal_size_atomic_replacement() {
        let dir = tempfile::TempDir::new().unwrap();
        let e1 = sample_entry("alpha title", BASE_EPOCH);
        let mut e2 = sample_entry("omega title", BASE_EPOCH);
        e2.id = e1.id;

        SessionCatalog::upsert(dir.path(), e1.clone()).unwrap();
        let mut catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        assert_eq!(catalog.get(&e1.id).unwrap().title, "alpha title");

        let mut replacement =
            serde_json::to_vec(&super::CatalogRecord::Upsert(e2.clone())).unwrap();
        replacement.push(b'\n');
        let orig_len = std::fs::metadata(catalog_path(dir.path())).unwrap().len();
        assert_eq!(replacement.len() as u64, orig_len);

        crate::atomic_write(&catalog_path(dir.path()), &replacement).unwrap();
        assert!(catalog.refresh().unwrap());
        assert_eq!(catalog.get(&e1.id).unwrap().title, "omega title");
    }

    #[test]
    fn candidates_for_deep_search_filters_facets_only_and_keeps_truncated_files() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut match_old = sample_entry("unrelated title", BASE_EPOCH - 100);
        match_old.touched_files = vec!["src/a.rs".to_string()];
        match_old.touched_files_truncated = false;

        let mut truncated = sample_entry("another title", BASE_EPOCH);
        truncated.touched_files = vec!["src/other.rs".to_string()];
        truncated.touched_files_truncated = true;

        let mut wrong_repo = sample_entry("needle in title", BASE_EPOCH + 50);
        wrong_repo.cwd = OTHER_CWD.to_string();
        wrong_repo.repo_root = Some(OTHER_CWD.to_string());

        SessionCatalog::upsert(dir.path(), match_old.clone()).unwrap();
        SessionCatalog::upsert(dir.path(), truncated.clone()).unwrap();
        SessionCatalog::upsert(dir.path(), wrong_repo).unwrap();

        let catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        let ctx = QueryContext {
            current_cwd: Some(SAMPLE_CWD.to_string()),
            current_repo_root: Some(SAMPLE_REPO.to_string()),
            now_secs: BASE_EPOCH,
        };

        // Free-text term "secret_needle" is NOT in metadata, yet both repo-matching
        // sessions are returned (newest first), and `file:src/a.rs` keeps `truncated`
        // because its touched_files list was truncated.
        let query = CatalogQuery::parse("repo:. file:src/a.rs secret_needle");
        let candidates = catalog.candidates_for_deep_search(&query, &ctx);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].id, truncated.id);
        assert_eq!(candidates[1].id, match_old.id);
    }

    #[test]
    fn append_refresh_delete_and_compaction_lifecycle() {
        let dir = tempfile::TempDir::new().unwrap();
        let e1 = sample_entry("first session", BASE_EPOCH);
        let e2 = sample_entry("second session", BASE_EPOCH + 10);

        SessionCatalog::upsert(dir.path(), e1.clone()).unwrap();
        let mut catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        assert_eq!(catalog.len(), 1);
        assert!(!catalog.refresh().unwrap());

        SessionCatalog::upsert(dir.path(), e2.clone()).unwrap();
        assert!(catalog.refresh().unwrap());
        assert_eq!(catalog.len(), 2);

        SessionCatalog::delete(dir.path(), e1.id).unwrap();
        assert!(catalog.refresh().unwrap());
        assert_eq!(catalog.len(), 1);
        assert!(catalog.get(&e1.id).is_none());
        assert!(catalog.get(&e2.id).is_some());

        // Trigger compaction by exceeding > 256 stale records and > 2x live count.
        let mut updated = e2;
        for i in 0..270u64 {
            updated.updated_at = BASE_EPOCH + 100 + i;
            SessionCatalog::upsert(dir.path(), updated.clone()).unwrap();
        }

        let compacted_bytes = std::fs::read(catalog_path(dir.path())).unwrap();
        let line_count = compacted_bytes.iter().filter(|&&b| b == b'\n').count();
        assert!(
            line_count < 20,
            "expected compacted catalog, got {line_count} lines"
        );

        // Refresh detects file shrinkage and reloads cleanly.
        assert!(catalog.refresh().unwrap());
        assert_eq!(catalog.len(), 1);
        assert_eq!(
            catalog.get(&updated.id).unwrap().updated_at,
            BASE_EPOCH + 369
        );
    }

    #[test]
    fn ignores_crash_truncated_trailing_line_until_completed() {
        let dir = tempfile::TempDir::new().unwrap();
        let e1 = sample_entry("durable", BASE_EPOCH);
        SessionCatalog::upsert(dir.path(), e1.clone()).unwrap();

        let path = catalog_path(dir.path());
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        std::io::Write::write_all(&mut file, br#"{"op":"upsert","id":"partial"#).unwrap();

        let mut catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        assert_eq!(catalog.len(), 1);
        assert!(catalog.get(&e1.id).is_some());

        // Rewrite with valid newline-terminated content and ensure refresh picks it up.
        let e2 = sample_entry("after crash", BASE_EPOCH + 20);
        let mut valid = serde_json::to_vec(&super::CatalogRecord::Upsert(e1)).unwrap();
        valid.push(b'\n');
        valid.extend(serde_json::to_vec(&super::CatalogRecord::Upsert(e2.clone())).unwrap());
        valid.push(b'\n');
        std::fs::write(&path, valid).unwrap();

        assert!(catalog.refresh().unwrap());
        assert_eq!(catalog.len(), 2);
        assert!(catalog.get(&e2.id).is_some());
    }

    #[test]
    fn rebuild_scans_mixed_legacy_v3_and_v4_sessions() {
        use crate::journal::{
            JournalRecord, JournalWriter, LabelTarget, NodeFlags, NodeRole,
        };
        use crate::pack::PayloadRef;

        let dir = tempfile::TempDir::new().unwrap();
        let legacy_id = MakiId::generate();
        let v4_id = MakiId::generate();

        let legacy_jsonl = format!(
            concat!(
                r#"{{"t":"header","v":3,"id":"{id}","model":"anthropic/claude","cwd":"/work/app","created_at":1700000000}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"user","content":[{{"type":"text","text":"Fix login timeout"}}]}}}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"read","input":{{"path":"/work/app/src/auth.rs"}}}}]}}}}"#,
                "\n",
                r#"{{"t":"msg","d":{{"role":"user","content":[{{"type":"text","text":"Also check retry logic"}}]}}}}"#,
                "\n",
                r#"{{"t":"meta","title":"Fix login timeout","token_usage":{{}},"updated_at":1700000500}}"#,
                "\n"
            ),
            id = legacy_id
        );
        std::fs::write(dir.path().join(format!("{legacy_id}.jsonl")), legacy_jsonl).unwrap();

        let committed_end = {
            let mut writer = JournalWriter::open_or_recover(
                dir.path(),
                v4_id,
                "/work/maki",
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
                name: Some("tree-v4".to_string()),
                created_at: 1_700_001_050,
            })
            .unwrap();
            tx.append(JournalRecord::Message {
                id: 1,
                parent_id: 0,
                branch_id: 2,
                ts: 1_700_001_100_000,
                role: NodeRole::User,
                flags: NodeFlags(0),
                frame_id: 0,
                preview: "Explore tree storage".to_string(),
                payload: PayloadRef::Inline(b"Explore tree storage".to_vec()),
                files: vec!["/work/maki/maki-storage/src/pack.rs".to_string()],
                tools: Vec::new(),
            })
            .unwrap();
            let seq3 = tx.next_seq();
            tx.append(JournalRecord::Label {
                seq: seq3,
                target: LabelTarget::Node(1),
                key: "tag".to_string(),
                value: Some("draft".to_string()),
                ts: 1_700_001_200,
            })
            .unwrap();
            let seq4 = tx.next_seq();
            tx.append(JournalRecord::Label {
                seq: seq4,
                target: LabelTarget::Node(1),
                key: "tag".to_string(),
                value: Some("milestone".to_string()),
                ts: 1_700_001_250,
            })
            .unwrap();
            let seq5 = tx.next_seq();
            tx.append(JournalRecord::Label {
                seq: seq5,
                target: LabelTarget::Branch(2),
                key: "status".to_string(),
                value: Some("wip".to_string()),
                ts: 1_700_001_260,
            })
            .unwrap();
            let seq6 = tx.next_seq();
            tx.append(JournalRecord::Label {
                seq: seq6,
                target: LabelTarget::Branch(2),
                key: "status".to_string(),
                value: None,
                ts: 1_700_001_270,
            })
            .unwrap();
            let seq7 = tx.next_seq();
            tx.append(JournalRecord::Meta {
                seq: seq7,
                title: "Tree storage design".to_string(),
                updated_at: 1_700_001_500,
                cwd: None,
                model: None,
                session_meta: None,
            })
            .unwrap();
            tx.commit().unwrap().journal_end
        };

        // Append uncommitted + corrupt tail after the commit marker; catalog must ignore it
        // and report `commit_info.journal_end` rather than the physical file size.
        let v4_path = dir.path().join(format!("{v4_id}.jsonl"));
        {
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&v4_path)
                .unwrap();
            std::io::Write::write_all(
                &mut file,
                concat!(
                    r#"{"t":"meta","seq":99,"title":"UNCOMMITTED TITLE","updated_at":1999999999}"#,
                    "\n",
                    r#"{"t":"corrupt_partial_tail"#
                )
                .as_bytes(),
            )
            .unwrap();
        }
        assert!(std::fs::metadata(&v4_path).unwrap().len() > committed_end);

        // Noise file that should be ignored.
        std::fs::write(dir.path().join("notes.txt"), "ignore me").unwrap();

        let catalog = SessionCatalog::rebuild_from_sessions_dir(dir.path()).unwrap();
        assert_eq!(catalog.len(), 2);
        assert!(dir.path().join(CATALOG_FILE).exists());

        let legacy = catalog.get(&legacy_id).unwrap();
        assert_eq!(legacy.format_version, 3);
        assert_eq!(legacy.title, "Fix login timeout");
        assert_eq!(legacy.first_user_msg, "Fix login timeout");
        assert_eq!(legacy.last_user_msg, "Also check retry logic");
        assert_eq!(legacy.turn_count, 2);
        assert_eq!(legacy.touched_files, vec!["src/auth.rs"]);

        let v4 = catalog.get(&v4_id).unwrap();
        assert_eq!(v4.format_version, 4);
        assert_eq!(v4.title, "Tree storage design");
        assert_eq!(v4.branch_count, 2);
        assert_eq!(v4.branch_names, vec!["tree-v4"]);
        assert_eq!(v4.labels, vec!["milestone"]);
        assert_eq!(v4.touched_files, vec!["maki-storage/src/pack.rs"]);
        assert_eq!(v4.updated_at, 1_700_001_500);
        assert_eq!(v4.file_size, committed_end);
    }

    #[test]
    fn filter_and_rank_respects_facets_and_boosts_exact_and_context() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut exact_label = sample_entry("general work", BASE_EPOCH - 500);
        exact_label.labels = vec!["auth".to_string()];

        let mut other_repo = sample_entry("auth", BASE_EPOCH);
        other_repo.cwd = OTHER_CWD.to_string();
        other_repo.repo_root = Some(OTHER_CWD.to_string());
        other_repo.labels.clear();

        let mut old_entry = sample_entry("auth old", BASE_EPOCH - 20 * SECS_PER_DAY);
        old_entry.branch_names = vec!["legacy".to_string()];

        SessionCatalog::upsert(dir.path(), exact_label.clone()).unwrap();
        SessionCatalog::upsert(dir.path(), other_repo.clone()).unwrap();
        SessionCatalog::upsert(dir.path(), old_entry.clone()).unwrap();

        let catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        let ctx = QueryContext {
            current_cwd: Some(SAMPLE_CWD.to_string()),
            current_repo_root: Some(SAMPLE_REPO.to_string()),
            now_secs: BASE_EPOCH,
        };

        let ranked = catalog.filter_and_rank(&CatalogQuery::parse("auth"), &ctx);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].entry.id, exact_label.id);

        let repo_scoped = catalog.filter_and_rank(&CatalogQuery::parse("repo:. since:7d"), &ctx);
        assert_eq!(repo_scoped.len(), 1);
        assert_eq!(repo_scoped[0].entry.id, exact_label.id);

        let branch_scoped = catalog.filter_and_rank(&CatalogQuery::parse("branch:legacy"), &ctx);
        assert_eq!(branch_scoped.len(), 1);
        assert_eq!(branch_scoped[0].entry.id, old_entry.id);
    }

    #[test]
    fn normalization_bounds_snippets_and_touched_files() {
        let mut entry = sample_entry("line1\n\tline2", BASE_EPOCH);
        entry.first_user_msg = "a".repeat(MAX_SNIPPET_CHARS + 50);
        entry.touched_files = (0..(MAX_TOUCHED_FILES + 10))
            .map(|i| format!("src/file_{i}.rs"))
            .collect();

        let normalized = entry.normalized();
        assert_eq!(normalized.title, "line1 line2");
        assert_eq!(
            normalized.first_user_msg.chars().count(),
            MAX_SNIPPET_CHARS + 1
        );
        assert_eq!(normalized.touched_files.len(), MAX_TOUCHED_FILES);
        assert!(normalized.touched_files_truncated);
    }

    #[test]
    fn scale_10k_entries_load_and_query_is_fast() {
        const COUNT: usize = 10_000;
        let dir = tempfile::TempDir::new().unwrap();
        let path = catalog_path(dir.path());
        let mut buf = Vec::with_capacity(COUNT * 320);

        for i in 0..COUNT {
            let repo = if i % 10 == 0 { SAMPLE_REPO } else { OTHER_CWD };
            let label = if i % 50 == 0 { "perf" } else { "chore" };
            let title = if i % 200 == 0 {
                format!("Optimize cache read path #{i}")
            } else {
                format!("Routine task #{i}")
            };
            let entry = CatalogEntry {
                id: MakiId::generate(),
                cwd: repo.to_string(),
                repo_root: Some(repo.to_string()),
                title,
                first_user_msg: format!("prompt {i}"),
                last_user_msg: format!("followup {i}"),
                created_at: BASE_EPOCH - (i as u64 * 10),
                updated_at: BASE_EPOCH - (i as u64 * 5),
                turn_count: 4,
                branch_count: 1,
                branch_names: vec!["main".to_string()],
                labels: vec![label.to_string()],
                touched_files: vec![format!("src/mod_{}.rs", i % 100)],
                touched_files_truncated: false,
                format_version: 3,
                file_size: 8192,
            };
            serde_json::to_writer(&mut buf, &super::CatalogRecord::Upsert(entry)).unwrap();
            buf.push(b'\n');
        }
        std::fs::write(&path, buf).unwrap();

        let load_start = Instant::now();
        let catalog = SessionCatalog::open_or_load(dir.path()).unwrap();
        let load_elapsed = load_start.elapsed();
        assert_eq!(catalog.len(), COUNT);

        let ctx = QueryContext {
            current_cwd: Some(SAMPLE_CWD.to_string()),
            current_repo_root: Some(SAMPLE_REPO.to_string()),
            now_secs: BASE_EPOCH,
        };
        let query = CatalogQuery::parse(r#"repo:. label:perf "cache read""#);

        let query_start = Instant::now();
        let matches = catalog.filter_and_rank(&query, &ctx);
        let query_elapsed = query_start.elapsed();

        assert_eq!(matches.len(), COUNT / 200);
        assert!(
            load_elapsed.as_secs() < 5,
            "10k catalog load unexpectedly slow: {load_elapsed:?}"
        );
        assert!(
            query_elapsed.as_millis() < 500,
            "10k catalog query unexpectedly slow: {query_elapsed:?}"
        );
    }

    #[test]
    fn turn_count_ignores_tool_results_and_host_system_messages_in_legacy_and_v4() {
        let dir = tempfile::TempDir::new().unwrap();

        // 1. Legacy v3 session: real user prompt + tool_result + large (>64KB) tool_result +
        //    context_update + observation + synthetic nudge + second real user prompt.
        let legacy_id = MakiId::generate();
        let big_tool_output = "z".repeat(MAX_INLINE_TEXT_SCAN_BYTES + 2048);
        let legacy_lines = [
            serde_json::json!({"t": "header", "v": 3, "id": legacy_id, "cwd": SAMPLE_CWD, "created_at": BASE_EPOCH}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "content": [{"type": "text", "text": "first prompt"}]}}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "small output"}]}}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": big_tool_output}]}}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "kind": "context_update", "facts": {}, "content": [{"type": "text", "text": "plan mode on"}]}}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "kind": "observation", "content": [{"type": "text", "text": "task done"}]}}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "display_text": "", "content": [{"type": "text", "text": "synthetic nudge"}]}}),
            serde_json::json!({"t": "msg", "d": {"role": "user", "content": [{"type": "text", "text": "second prompt"}]}}),
        ]
        .into_iter()
        .map(|v| serde_json::to_string(&v).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
            + "\n";
        std::fs::write(dir.path().join(format!("{legacy_id}.jsonl")), legacy_lines).unwrap();

        // 2. Already-migrated v4 session with legacy `role: User, preview: ""` tool results (inline + packed)
        //    and `context_update`.
        let v4_id = MakiId::generate();
        {
            let mut writer =
                JournalWriter::open_or_recover(dir.path(), v4_id, SAMPLE_CWD, "m", BASE_EPOCH)
                    .unwrap();
            let mut tx = writer.begin_tx();
            let p_user1 = tx
                .write_payload(
                    serde_json::to_vec(&serde_json::json!({
                        "role": "user",
                        "content": [{"type": "text", "text": "v4 first"}]
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .unwrap();
            let p_tool_inline = tx
                .write_payload(
                    serde_json::to_vec(&serde_json::json!({
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "inline tool out"}]
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .unwrap();
            let p_tool_packed = tx
                .write_payload(
                    serde_json::to_vec(&serde_json::json!({
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "c2", "content": "p".repeat(PACK_INLINE_THRESHOLD + 128)}]
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .unwrap();
            let p_ctx = tx
                .write_payload(
                    serde_json::to_vec(&serde_json::json!({
                        "role": "user",
                        "kind": "context_update",
                        "facts": {},
                        "content": [{"type": "text", "text": "ctx changed"}]
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .unwrap();
            let p_user2 = tx
                .write_payload(
                    serde_json::to_vec(&serde_json::json!({
                        "role": "user",
                        "content": [{"type": "text", "text": "v4 second"}]
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .unwrap();

            for (ev, parent, preview, payload) in [
                (1, 0, "v4 first", p_user1),
                (2, 1, "", p_tool_inline),
                (3, 2, "", p_tool_packed),
                (4, 3, "ctx changed", p_ctx),
                (5, 4, "v4 second", p_user2),
            ] {
                tx.append(JournalRecord::Message {
                    id: ev,
                    parent_id: parent,
                    branch_id: MAIN_BRANCH_ID,
                    ts: BASE_EPOCH + ev,
                    role: NodeRole::User,
                    flags: NodeFlags::default(),
                    frame_id: 0,
                    preview: preview.into(),
                    payload,
                    files: vec![],
                    tools: vec![],
                })
                .unwrap();
            }
            tx.commit().unwrap();
        }

        let catalog = SessionCatalog::rebuild_from_sessions_dir(dir.path()).unwrap();

        let legacy = catalog.get(&legacy_id).unwrap();
        assert_eq!(legacy.turn_count, 2);
        assert_eq!(legacy.first_user_msg, "first prompt");
        assert_eq!(legacy.last_user_msg, "second prompt");

        let v4 = catalog.get(&v4_id).unwrap();
        assert_eq!(v4.turn_count, 2);
        assert_eq!(v4.first_user_msg, "v4 first");
        assert_eq!(v4.last_user_msg, "v4 second");
    }
}
