//! V4 session trees. Only structural records link parents; compaction recipes
//! describe context separately and never rewrite the historical path.

use crate::frame::StoredFrame;
use crate::id::MakiId;
use crate::pack::{PackError, PackWriter, PayloadRef};
use crate::sessions::{SessionClaim, SessionError, SessionMeta};
use crate::{StorageError, atomic_write};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const JOURNAL_VERSION: u32 = 4;
pub const ROOT_EVENT_ID: EventId = 0;
pub const MAIN_BRANCH_ID: BranchId = 1;
const COMMIT_PREFIX: &[u8] = br#"{"t":"commit""#;
const TAIL_BYTES: u64 = 16 * 1024;
const ARCHIVE_DIR: &str = "archive";

pub type EventId = u64;
pub type BranchId = u32;
pub type IndexedRecord = (u64, u32, JournalRecord);

#[derive(Debug, thiserror::Error)]
pub enum JournalError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Pack(#[from] PackError),
    #[error("unsupported journal version {0}")]
    Version(u32),
    #[error("invalid journal: {0}")]
    Invalid(&'static str),
    #[error("invalid transaction at byte {0}")]
    Corrupt(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum NodeRole {
    User = 1,
    Assistant = 2,
    System = 3,
    Tool = 4,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeFlags(pub u16);

impl NodeFlags {
    pub const FLAG_HAS_SUBAGENT: u16 = 1 << 0;
    pub const FLAG_IS_BATCH: u16 = 1 << 1;
    pub const FLAG_IS_WAKEUP: u16 = 1 << 2;

    pub const fn contains(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }

    pub const fn with(self, bit: u16) -> Self {
        Self(self.0 | bit)
    }

    pub const fn has_subagent(self) -> bool {
        self.contains(Self::FLAG_HAS_SUBAGENT)
    }

    pub const fn is_batch(self) -> bool {
        self.contains(Self::FLAG_IS_BATCH)
    }

    pub const fn is_wakeup(self) -> bool {
        self.contains(Self::FLAG_IS_WAKEUP)
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelTarget {
    Node(EventId),
    Branch(BranchId),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextItemRef {
    Existing(EventId),
    Transformed {
        origin: Option<EventId>,
        payload: PayloadRef,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContextProjection {
    pub items: Vec<ContextItemRef>,
    pub frame_id: u64,
    pub carry_from: usize,
    pub lead: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum JournalRecord {
    Header {
        v: u32,
        id: MakiId,
        cwd: String,
        model: String,
        created_at: u64,
    },
    Frame {
        seq: u64,
        id: u64,
        payload: PayloadRef,
        fingerprint: String,
        model: String,
    },
    Branch {
        seq: u64,
        id: BranchId,
        fork_point: EventId,
        name: Option<String>,
        created_at: u64,
    },
    #[serde(rename = "msg")]
    Message {
        id: EventId,
        parent_id: EventId,
        branch_id: BranchId,
        ts: u64,
        role: NodeRole,
        flags: NodeFlags,
        frame_id: u64,
        preview: String,
        payload: PayloadRef,
        files: Vec<String>,
        tools: Vec<String>,
    },
    Compaction {
        id: EventId,
        parent_id: EventId,
        branch_id: BranchId,
        ts: u64,
        source_tip: EventId,
        reason: String,
        frame_id: u64,
        head: Vec<ContextItemRef>,
        tail: Vec<ContextItemRef>,
        carry_from: usize,
        lead: usize,
        tokens_before: u32,
        tokens_after: u32,
        preview: String,
    },
    BranchSummary {
        id: EventId,
        parent_id: EventId,
        branch_id: BranchId,
        ts: u64,
        from_id: EventId,
        lca_id: EventId,
        model: String,
        summary_preview: String,
        payload: PayloadRef,
        files: Vec<String>,
    },
    #[serde(rename = "out")]
    Output {
        seq: u64,
        tool_use_id: String,
        node_id: EventId,
        tool_name: String,
        is_error: bool,
        preview: String,
        payload: PayloadRef,
    },
    Subagent {
        seq: u64,
        parent_tool_id: String,
        node_id: EventId,
        payload: PayloadRef,
    },
    Label {
        seq: u64,
        target: LabelTarget,
        key: String,
        value: Option<String>,
        ts: u64,
    },
    Checkout {
        seq: u64,
        branch_id: BranchId,
        cursor: EventId,
        ts: u64,
    },
    Checkpoint {
        seq: u64,
        node_id: EventId,
        payload: PayloadRef,
    },
    Meta {
        seq: u64,
        title: String,
        updated_at: u64,
        cwd: Option<String>,
        model: Option<String>,
        session_meta: Option<SessionMeta>,
    },
    Commit {
        r#gen: u64,
        last_event_id: EventId,
        last_seq: u64,
        journal_end: u64,
        active_branch: BranchId,
        active_cursor: EventId,
        checksum: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitInfo {
    pub session_id: MakiId,
    pub r#gen: u64,
    pub last_event_id: EventId,
    pub last_seq: u64,
    pub journal_end: u64,
    pub active_branch: BranchId,
    pub active_cursor: EventId,
    pub checksum: u64,
}

impl CommitInfo {
    fn initial(session_id: MakiId) -> Self {
        Self {
            session_id,
            r#gen: 0,
            last_event_id: ROOT_EVENT_ID,
            last_seq: 0,
            journal_end: 0,
            active_branch: MAIN_BRANCH_ID,
            active_cursor: ROOT_EVENT_ID,
            checksum: 0,
        }
    }

    fn marker(&self) -> JournalRecord {
        JournalRecord::Commit {
            r#gen: self.r#gen,
            last_event_id: self.last_event_id,
            last_seq: self.last_seq,
            journal_end: self.journal_end,
            active_branch: self.active_branch,
            active_cursor: self.active_cursor,
            checksum: self.checksum,
        }
    }

    fn seal(&mut self, bytes: &mut Vec<u8>) -> Result<(JournalRecord, u64, u32), JournalError> {
        self.checksum = digest_prefix(Sha256::new_with_prefix(&*bytes));
        self.r#gen += 1;
        let start = self.journal_end;
        let body_len = bytes.len();
        // journal_end includes its own decimal representation and the newline.
        loop {
            bytes.truncate(body_len);
            let marker = self.marker();
            append_line(bytes, &marker)?;
            let end = start + bytes.len() as u64;
            if self.journal_end == end {
                let commit_offset = start + body_len as u64;
                let commit_len = (bytes.len() - body_len) as u32;
                return Ok((marker, commit_offset, commit_len));
            }
            self.journal_end = end;
        }
    }
}

fn digest_prefix(hash: Sha256) -> u64 {
    let mut prefix = [0; 8];
    prefix.copy_from_slice(&hash.finalize()[..8]);
    u64::from_le_bytes(prefix)
}

fn append_line(bytes: &mut Vec<u8>, record: &JournalRecord) -> Result<(), JournalError> {
    let start = bytes.len();
    serde_json::to_writer(&mut *bytes, record)?;
    bytes.push(b'\n');
    if u32::try_from(bytes.len() - start).is_err() {
        return Err(JournalError::Invalid("record exceeds 4 GiB"));
    }
    Ok(())
}

struct Link {
    parent: EventId,
    frame_id: u64,
}

#[derive(Default)]
struct History {
    links: HashMap<EventId, Link>,
    recipes: HashMap<EventId, ContextProjection>,
    frames: HashSet<u64>,
    branches: HashSet<BranchId>,
}

impl History {
    fn node(&self, id: EventId) -> Result<&Link, JournalError> {
        self.links
            .get(&id)
            .ok_or(JournalError::Invalid("unknown event"))
    }

    fn cursor(&self, id: EventId) -> Result<u64, JournalError> {
        if id == ROOT_EVENT_ID {
            Ok(0)
        } else {
            Ok(self.node(id)?.frame_id)
        }
    }

    fn branch(&self, id: BranchId) -> Result<(), JournalError> {
        if self.branches.contains(&id) {
            Ok(())
        } else {
            Err(JournalError::Invalid("unknown branch"))
        }
    }

    fn apply(
        &mut self,
        state: &mut CommitInfo,
        record: &JournalRecord,
    ) -> Result<(), JournalError> {
        match record {
            JournalRecord::Message {
                id,
                parent_id,
                branch_id,
                ..
            }
            | JournalRecord::Compaction {
                id,
                parent_id,
                branch_id,
                ..
            }
            | JournalRecord::BranchSummary {
                id,
                parent_id,
                branch_id,
                ..
            } => {
                if *id <= state.last_event_id || parent_id >= id {
                    return Err(JournalError::Invalid("non-monotonic tree edge"));
                }
                let parent_frame = self.cursor(*parent_id)?;
                self.branch(*branch_id)?;
                let frame_id = match record {
                    JournalRecord::Message { frame_id, .. }
                    | JournalRecord::Compaction { frame_id, .. } => *frame_id,
                    _ => parent_frame,
                };
                if frame_id != 0 && !self.frames.contains(&frame_id) {
                    return Err(JournalError::Invalid("unknown frame"));
                }
                if let JournalRecord::BranchSummary {
                    from_id, lca_id, ..
                } = record
                {
                    self.node(*from_id)?;
                    self.cursor(*lca_id)?;
                }
                if let JournalRecord::Compaction {
                    source_tip,
                    head,
                    tail,
                    carry_from,
                    lead,
                    ..
                } = record
                {
                    self.cursor(*source_tip)?;
                    for item in head.iter().chain(tail) {
                        if let ContextItemRef::Existing(origin)
                        | ContextItemRef::Transformed {
                            origin: Some(origin),
                            ..
                        } = item
                            && (self.recipes.contains_key(origin)
                                || !self.links.contains_key(origin))
                        {
                            return Err(JournalError::Invalid("invalid context item"));
                        }
                    }
                    self.recipes.insert(
                        *id,
                        ContextProjection {
                            items: head.iter().chain(tail).cloned().collect(),
                            frame_id,
                            carry_from: *carry_from,
                            lead: *lead,
                        },
                    );
                }
                self.links.insert(
                    *id,
                    Link {
                        parent: *parent_id,
                        frame_id,
                    },
                );
                state.last_event_id = *id;
                state.active_branch = *branch_id;
                state.active_cursor = *id;
                return Ok(());
            }
            JournalRecord::Header { .. } | JournalRecord::Commit { .. } => {
                return Err(JournalError::Invalid("unexpected journal boundary"));
            }
            JournalRecord::Frame { seq, .. }
            | JournalRecord::Branch { seq, .. }
            | JournalRecord::Output { seq, .. }
            | JournalRecord::Subagent { seq, .. }
            | JournalRecord::Label { seq, .. }
            | JournalRecord::Checkout { seq, .. }
            | JournalRecord::Checkpoint { seq, .. }
            | JournalRecord::Meta { seq, .. } => {
                if *seq <= state.last_seq {
                    return Err(JournalError::Invalid("non-monotonic sequence"));
                }
                match record {
                    JournalRecord::Frame { id, .. } => {
                        if *id == 0 || !self.frames.insert(*id) {
                            return Err(JournalError::Invalid("invalid frame id"));
                        }
                    }
                    JournalRecord::Branch { id, fork_point, .. } => {
                        self.cursor(*fork_point)?;
                        if *id == 0 || !self.branches.insert(*id) {
                            return Err(JournalError::Invalid("invalid branch id"));
                        }
                    }
                    JournalRecord::Output { node_id, .. }
                    | JournalRecord::Subagent { node_id, .. }
                    | JournalRecord::Checkpoint { node_id, .. }
                    | JournalRecord::Label {
                        target: LabelTarget::Node(node_id),
                        ..
                    } => {
                        self.node(*node_id)?;
                    }
                    JournalRecord::Label {
                        target: LabelTarget::Branch(id),
                        ..
                    } => self.branch(*id)?,
                    JournalRecord::Checkout {
                        branch_id, cursor, ..
                    } => {
                        self.branch(*branch_id)?;
                        self.cursor(*cursor)?;
                        state.active_branch = *branch_id;
                        state.active_cursor = *cursor;
                    }
                    _ => {}
                }
                state.last_seq = *seq;
            }
        }
        Ok(())
    }
}

fn journal_path(dir: &Path, id: MakiId) -> PathBuf {
    dir.join(format!("{id}.jsonl"))
}

fn header_id(record: &JournalRecord) -> Result<MakiId, JournalError> {
    match record {
        JournalRecord::Header {
            v: JOURNAL_VERSION,
            id,
            ..
        } => Ok(*id),
        JournalRecord::Header { v, .. } => Err(JournalError::Version(*v)),
        _ => Err(JournalError::Invalid("missing header")),
    }
}

// Seek backwards by bounded windows: an interrupted append can be many MiB.
fn last_marker(
    file: &mut File,
    mut end: u64,
) -> Result<(u64, u64, JournalRecord), JournalError> {
    let mut tail = vec![0; TAIL_BYTES as usize];
    while end != 0 {
        let start = end.saturating_sub(TAIL_BYTES);
        file.seek(SeekFrom::Start(start))?;
        let bytes = &mut tail[..(end - start) as usize];
        file.read_exact(bytes)?;
        let mut pos = end;
        for line in bytes.split_inclusive(|b| *b == b'\n').rev() {
            let line_start = pos - line.len() as u64;
            if line.starts_with(COMMIT_PREFIX)
                && line.ends_with(b"\n")
                && let Ok(
                    record @ JournalRecord::Commit {
                        journal_end, ..
                    },
                ) = serde_json::from_slice(line)
                && journal_end == pos
            {
                return Ok((line_start, pos, record));
            }
            pos = line_start;
        }
        if start == 0 {
            break;
        }
        end = start + TAIL_BYTES / 2;
    }
    Err(JournalError::Invalid("no complete commit"))
}

fn hash_range(file: &mut File, start: u64, end: u64) -> Result<u64, JournalError> {
    if start > end {
        return Err(JournalError::Corrupt(end));
    }
    file.seek(SeekFrom::Start(start))?;
    let mut remaining = end - start;
    let mut hash = Sha256::new();
    let mut buf = [0u8; 8192];
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = file.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(JournalError::Corrupt(end - remaining));
        }
        hash.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(digest_prefix(hash))
}

/// Tail seek: reads the header line and the last complete `Commit` marker, and
/// verifies the final transaction's SHA-256 checksum and file-length bounds.
pub fn read_tail_commit(path: &Path) -> Result<CommitInfo, JournalError> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut header_line = Vec::new();
    BufReader::new(&file).read_until(b'\n', &mut header_line)?;
    let header: JournalRecord = serde_json::from_slice(&header_line)?;
    let session_id = header_id(&header)?;
    let (
        commit_start,
        pos,
        JournalRecord::Commit {
            r#gen,
            last_event_id,
            last_seq,
            journal_end,
            active_branch,
            active_cursor,
            checksum,
        },
    ) = last_marker(&mut file, len)?
    else {
        return Err(JournalError::Invalid("no complete commit"));
    };
    if r#gen == 0 || journal_end != pos || journal_end > len || commit_start < header_line.len() as u64
    {
        return Err(JournalError::Corrupt(pos));
    }
    let tx_start = if r#gen == 1 {
        0
    } else {
        let (_, prev_end, prev_record) = last_marker(&mut file, commit_start)?;
        match prev_record {
            JournalRecord::Commit {
                r#gen: prev_gen, ..
            } if prev_gen + 1 == r#gen && prev_end >= header_line.len() as u64 => prev_end,
            _ => return Err(JournalError::Corrupt(pos)),
        }
    };
    if hash_range(&mut file, tx_start, commit_start)? != checksum {
        return Err(JournalError::Corrupt(pos));
    }
    Ok(CommitInfo {
        session_id,
        r#gen,
        last_event_id,
        last_seq,
        journal_end,
        active_branch,
        active_cursor,
        checksum,
    })
}

/// O(1) direct seek to a single committed journal line by byte offset and length.
pub fn read_record_at(path: &Path, offset: u64, len: u32) -> Result<JournalRecord, JournalError> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len as usize];
    file.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

/// Single-pass verification and replay. Checks transaction SHA-256 and JSON
/// while buffering each transaction's records before applying or exposing them
/// to `visit`. Only a checksum-invalid final transaction past an earlier
/// verified commit can be discarded, never an interior transaction or a
/// checksum-valid commit containing unsupported records.
fn replay(
    file: &mut File,
    mut visit: impl FnMut(u64, u32, JournalRecord),
) -> Result<(CommitInfo, History), JournalError> {
    let file_len = file.metadata()?.len();
    let (_, limit, _) = last_marker(file, file_len)?;
    file.rewind()?;
    let mut input = BufReader::new(file.take(limit));
    let mut hash = Sha256::new();
    let mut line = Vec::new();
    let mut pending: Vec<(u64, u32, JournalRecord)> = Vec::new();
    let mut pending_parse_err: Option<u64> = None;
    let mut offset = 0u64;
    let mut committed = 0u64;
    let mut generation = 0u64;
    let mut state: Option<CommitInfo> = None;
    let mut history = History::default();
    let mut header_seen = false;
    // Buffer all verified transactions until the entire prefix up to `limit`
    // is verified so a damaged interior transaction never leaks records to `visit`.
    let mut verified_records: Vec<(u64, u32, JournalRecord)> = Vec::new();

    while offset < limit {
        line.clear();
        let n = input.read_until(b'\n', &mut line)?;
        if n == 0 {
            return Err(JournalError::Corrupt(offset));
        }
        let len = u32::try_from(n).map_err(|_| JournalError::Corrupt(offset))?;
        let next_offset = offset + u64::from(len);

        if !line.starts_with(COMMIT_PREFIX) {
            hash.update(&line);
            if pending_parse_err.is_none() {
                match serde_json::from_slice::<JournalRecord>(&line) {
                    Ok(record) => pending.push((offset, len, record)),
                    Err(_) => pending_parse_err = Some(offset),
                }
            }
            offset = next_offset;
            continue;
        }

        generation += 1;
        let commit_record = match serde_json::from_slice::<JournalRecord>(&line) {
            Ok(record) => record,
            Err(_) => {
                return Err(JournalError::Corrupt(pending_parse_err.unwrap_or(offset)));
            }
        };
        let JournalRecord::Commit {
            r#gen,
            checksum,
            journal_end,
            ..
        } = commit_record
        else {
            return Err(JournalError::Corrupt(
                pending_parse_err.unwrap_or(next_offset),
            ));
        };
        if generation != r#gen {
            return Err(JournalError::Corrupt(
                pending_parse_err.unwrap_or(next_offset),
            ));
        }
        let actual_checksum = digest_prefix(std::mem::replace(&mut hash, Sha256::new()));
        if journal_end != next_offset || checksum != actual_checksum {
            if next_offset == limit && committed != 0 {
                pending.clear();
                pending_parse_err = None;
                break;
            }
            return Err(JournalError::Corrupt(
                pending_parse_err.unwrap_or(next_offset),
            ));
        }
        if let Some(err_offset) = pending_parse_err.take() {
            return Err(JournalError::Corrupt(err_offset));
        }

        let mut iter = pending.drain(..);
        if !header_seen {
            let (h_off, h_len, header) = iter
                .next()
                .ok_or(JournalError::Invalid("missing header"))?;
            state = Some(CommitInfo::initial(header_id(&header)?));
            header_seen = true;
            verified_records.push((h_off, h_len, header));
        }
        let st = state.as_mut().ok_or(JournalError::Invalid("missing header"))?;
        for (rec_off, rec_len, record) in iter {
            history.apply(st, &record)?;
            verified_records.push((rec_off, rec_len, record));
        }
        st.r#gen += 1;
        st.journal_end = next_offset;
        st.checksum = checksum;
        history.branch(st.active_branch)?;
        if st.marker() != commit_record {
            return Err(JournalError::Corrupt(offset));
        }
        verified_records.push((offset, len, commit_record));
        committed = next_offset;
        offset = next_offset;
    }

    if !pending.is_empty() || pending_parse_err.is_some() {
        return Err(JournalError::Corrupt(pending_parse_err.unwrap_or(offset)));
    }
    let state = state.ok_or(JournalError::Invalid("no complete commit"))?;
    for (rec_off, rec_len, record) in verified_records {
        visit(rec_off, rec_len, record);
    }
    Ok((state, history))
}

/// Visits the header, records and commit markers with byte offsets and lengths
/// (including newlines). Discard visitor results if validation returns an error.
pub fn read_committed(
    path: &Path,
    visit: impl FnMut(u64, u32, JournalRecord),
) -> Result<CommitInfo, JournalError> {
    replay(&mut File::open(path)?, visit).map(|(info, _)| info)
}

pub struct JournalWriter {
    _claim: SessionClaim,
    file: File,
    packs: PackWriter,
    info: CommitInfo,
    history: History,
}

impl JournalWriter {
    pub fn open_or_recover(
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

    /// `dir` must be the sessions directory used to acquire `claim`. Creation
    /// metadata is used only if the journal does not already exist.
    pub fn open_claimed(
        dir: &Path,
        claim: SessionClaim,
        cwd: &str,
        model: &str,
        created_at: u64,
    ) -> Result<Self, JournalError> {
        let (writer, _) = Self::open_claimed_with_records(dir, claim, cwd, model, created_at)?;
        Ok(writer)
    }

    /// Opens or initializes a claimed journal in ONE single-pass replay,
    /// returning both the writer and every committed `(offset, len, record)`.
    pub fn open_claimed_with_records(
        dir: &Path,
        claim: SessionClaim,
        cwd: &str,
        model: &str,
        created_at: u64,
    ) -> Result<(Self, Vec<IndexedRecord>), JournalError> {
        let id = claim.id();
        let path = journal_path(dir, id);
        if !path.try_exists()? {
            let mut bytes = Vec::new();
            append_line(
                &mut bytes,
                &JournalRecord::Header {
                    v: JOURNAL_VERSION,
                    id,
                    cwd: cwd.into(),
                    model: model.into(),
                    created_at,
                },
            )?;
            append_line(
                &mut bytes,
                &JournalRecord::Branch {
                    seq: 1,
                    id: MAIN_BRANCH_ID,
                    fork_point: ROOT_EVENT_ID,
                    name: None,
                    created_at,
                },
            )?;
            let mut info = CommitInfo::initial(id);
            info.last_seq = 1;
            info.seal(&mut bytes)?;
            atomic_write(&path, &bytes)?;
        }
        let mut file = OpenOptions::new().read(true).append(true).open(path)?;
        let mut records = Vec::new();
        let (info, history) = replay(&mut file, |offset, len, record| {
            records.push((offset, len, record));
        })?;
        if info.session_id != id {
            return Err(JournalError::Invalid("session id mismatch"));
        }
        if file.metadata()?.len() > info.journal_end {
            file.set_len(info.journal_end)?;
            file.sync_data()?;
        }
        Ok((
            Self {
                _claim: claim,
                file,
                packs: PackWriter::open(dir, id)?,
                info,
                history,
            },
            records,
        ))
    }

    pub fn commit_info(&self) -> &CommitInfo {
        &self.info
    }

    pub fn begin_tx(&mut self) -> Transaction<'_> {
        Transaction {
            info: self.info.clone(),
            writer: self,
            undo: Vec::new(),
            bytes: Vec::new(),
            staged: Vec::new(),
        }
    }

    pub fn project_context_refs(
        &self,
        mut target: EventId,
    ) -> Result<ContextProjection, JournalError> {
        let mut result = ContextProjection {
            frame_id: self.history.cursor(target)?,
            ..ContextProjection::default()
        };
        while target != ROOT_EVENT_ID {
            if let Some(base) = self.history.recipes.get(&target) {
                result.items.extend(base.items.iter().rev().cloned());
                result.carry_from = base.carry_from;
                result.lead = base.lead;
                break;
            }
            result.items.push(ContextItemRef::Existing(target));
            target = self.history.node(target)?.parent;
        }
        result.items.reverse();
        Ok(result)
    }
}

enum Insertion {
    Node(EventId),
    Branch(BranchId),
    Frame(u64),
}

pub struct Transaction<'a> {
    writer: &'a mut JournalWriter,
    info: CommitInfo,
    undo: Vec<Insertion>,
    bytes: Vec<u8>,
    staged: Vec<IndexedRecord>,
}

impl Transaction<'_> {
    pub fn write_payload(&mut self, bytes: &[u8]) -> Result<PayloadRef, JournalError> {
        Ok(self.writer.packs.write_payload(bytes)?)
    }

    pub fn append_frame(
        &mut self,
        id: u64,
        frame: &StoredFrame,
        model: String,
    ) -> Result<(), JournalError> {
        let payload = self.write_payload(&serde_json::to_vec(frame)?)?;
        self.append(JournalRecord::Frame {
            seq: self.next_seq(),
            id,
            payload,
            fingerprint: frame.fingerprint.clone(),
            model,
        })
    }

    pub fn next_seq(&self) -> u64 {
        self.info.last_seq.saturating_add(1)
    }

    pub fn append(&mut self, record: JournalRecord) -> Result<(), JournalError> {
        let rel_offset = self.bytes.len();
        if let Err(error) = append_line(&mut self.bytes, &record)
            .and_then(|()| self.writer.history.apply(&mut self.info, &record))
        {
            self.bytes.truncate(rel_offset);
            return Err(error);
        }
        let len = (self.bytes.len() - rel_offset) as u32;
        match &record {
            JournalRecord::Message { id, .. }
            | JournalRecord::Compaction { id, .. }
            | JournalRecord::BranchSummary { id, .. } => self.undo.push(Insertion::Node(*id)),
            JournalRecord::Branch { id, .. } => self.undo.push(Insertion::Branch(*id)),
            JournalRecord::Frame { id, .. } => self.undo.push(Insertion::Frame(*id)),
            _ => {}
        }
        self.staged.push((
            self.writer.info.journal_end + rel_offset as u64,
            len,
            record,
        ));
        Ok(())
    }

    pub fn commit(self) -> Result<CommitInfo, JournalError> {
        self.commit_with_records().map(|(info, _)| info)
    }

    pub(crate) fn commit_with_records(
        mut self,
    ) -> Result<(CommitInfo, Vec<IndexedRecord>), JournalError> {
        self.writer.packs.sync()?;
        if self.writer.file.metadata()?.len() != self.writer.info.journal_end {
            return Err(JournalError::Invalid(
                "journal changed; reopen before appending",
            ));
        }
        let (marker, commit_offset, commit_len) = self.info.seal(&mut self.bytes)?;
        self.writer.file.write_all(&self.bytes)?;
        self.writer.file.sync_data()?;
        self.writer.info = self.info.clone();
        self.undo.clear();
        let mut records = std::mem::take(&mut self.staged);
        records.push((commit_offset, commit_len, marker));
        Ok((self.info.clone(), records))
    }
}

impl Drop for Transaction<'_> {
    fn drop(&mut self) {
        let history = &mut self.writer.history;
        for insertion in &self.undo {
            match insertion {
                Insertion::Node(id) => {
                    history.links.remove(id);
                    history.recipes.remove(id);
                }
                Insertion::Branch(id) => {
                    history.branches.remove(id);
                }
                Insertion::Frame(id) => {
                    history.frames.remove(id);
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyWindow {
    /// None identifies the current transcript, visited after archived windows.
    pub seq: Option<u64>,
    pub path: PathBuf,
}

/// Streams unmodified legacy JSON records, preserving provider-specific fields.
pub fn read_legacy_session_events(
    dir: &Path,
    id: MakiId,
    mut visit: impl FnMut(&LegacyWindow, Value),
) -> Result<(), JournalError> {
    let mut windows = Vec::new();
    match fs::read_dir(dir.join(ARCHIVE_DIR).join(id.to_string())) {
        Ok(entries) => {
            for entry in entries {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "jsonl")
                    && let Some(seq) = path
                        .file_stem()
                        .and_then(|stem| stem.to_str()?.parse().ok())
                {
                    windows.push(LegacyWindow {
                        seq: Some(seq),
                        path,
                    });
                }
            }
            windows.sort_unstable_by_key(|w| w.seq);
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    windows.push(LegacyWindow {
        seq: None,
        path: journal_path(dir, id),
    });
    for window in windows {
        let mut lines = BufReader::new(File::open(&window.path)?).lines();
        let first = lines
            .next()
            .transpose()?
            .ok_or(JournalError::Invalid("empty legacy window"))?;
        let header: Value = serde_json::from_str(&first)?;
        if header["t"] != "header"
            || header["id"] != id.to_string()
            || !matches!(header["v"].as_u64(), Some(2 | 3))
        {
            return Err(JournalError::Invalid("invalid legacy header"));
        }
        visit(&window, header);
        for line in lines {
            let line = line?;
            if !line.is_empty() {
                visit(&window, serde_json::from_str(&line)?);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        ContextItemRef, JournalError, JournalRecord, JournalWriter, MAIN_BRANCH_ID, NodeFlags,
        NodeRole, TAIL_BYTES, journal_path, read_committed, read_legacy_session_events,
    };
    use crate::frame::StoredFrame;
    use crate::id::MakiId;
    use crate::pack::{PACK_CHUNK_BYTES, PackReader, PayloadRef};
    use crate::sessions::{Session, SessionError};
    use serde_json::Value;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::Path;
    use tempfile::tempdir;
    use test_case::test_case;

    pub(crate) fn open(dir: &Path, id: MakiId) -> JournalWriter {
        JournalWriter::open_or_recover(dir, id, "/work", "model", 1).unwrap()
    }

    #[test]
    fn legacy_reader_refuses_v4_as_a_newer_log_format() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        drop(open(dir.path(), id));
        assert!(matches!(
            Session::<Value, Value, Value>::load_from(id, dir.path()),
            Err(SessionError::NewerLogFormat { found: 4 })
        ));
    }

    pub(crate) fn message(id: u64, parent_id: u64, branch_id: u32) -> JournalRecord {
        JournalRecord::Message {
            id,
            parent_id,
            branch_id,
            ts: id,
            role: NodeRole::User,
            flags: NodeFlags(3),
            frame_id: 0,
            preview: format!("message {id}"),
            payload: PayloadRef::Inline(vec![]),
            files: vec![],
            tools: vec![],
        }
    }

    pub(crate) fn branch(seq: u64) -> JournalRecord {
        JournalRecord::Branch {
            seq,
            id: 2,
            fork_point: 1,
            name: Some("other".into()),
            created_at: 2,
        }
    }

    #[test]
    fn context_recipe_is_not_historical_ancestry() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        tx.append(message(2, 1, 1)).unwrap();
        tx.append(branch(tx.next_seq())).unwrap();
        tx.append(message(3, 1, 2)).unwrap();
        tx.append(JournalRecord::BranchSummary {
            id: 4,
            parent_id: 3,
            branch_id: 2,
            ts: 4,
            from_id: 2,
            lca_id: 1,
            model: "model".into(),
            summary_preview: "summary".into(),
            payload: PayloadRef::Inline(vec![]),
            files: vec![],
        })
        .unwrap();
        tx.append_frame(
            1,
            &StoredFrame::new("prefix".into(), "fingerprint".into(), None, vec![]),
            "model".into(),
        )
        .unwrap();
        let transformed = ContextItemRef::Transformed {
            origin: Some(3),
            payload: PayloadRef::Inline(b"edited".to_vec()),
        };
        tx.append(JournalRecord::Compaction {
            id: 5,
            parent_id: 4,
            branch_id: 2,
            ts: 5,
            source_tip: 4,
            reason: "budget".into(),
            frame_id: 1,
            head: vec![transformed.clone()],
            tail: vec![ContextItemRef::Existing(4)],
            carry_from: 1,
            lead: 1,
            tokens_before: 20,
            tokens_after: 10,
            preview: "short".into(),
        })
        .unwrap();
        let mut after = message(6, 5, 2);
        if let JournalRecord::Message { frame_id, .. } = &mut after {
            *frame_id = 1;
        }
        tx.append(after).unwrap();
        tx.append(JournalRecord::Checkout {
            seq: tx.next_seq(),
            branch_id: MAIN_BRANCH_ID,
            cursor: 2,
            ts: 7,
        })
        .unwrap();
        let commit = tx.commit().unwrap();
        drop(writer);
        let writer = open(dir.path(), id);
        assert_eq!(writer.commit_info(), &commit);
        assert_eq!((commit.active_branch, commit.active_cursor), (1, 2));
        assert_eq!(
            writer.project_context_refs(4).unwrap().items,
            [1, 3, 4].map(ContextItemRef::Existing)
        );
        let projection = writer.project_context_refs(6).unwrap();
        assert_eq!(
            projection.items,
            [
                transformed,
                ContextItemRef::Existing(4),
                ContextItemRef::Existing(6)
            ]
        );
        assert_eq!(
            (projection.frame_id, projection.carry_from, projection.lead),
            (1, 1, 1)
        );
    }

    #[test_case(0, 0; "virtual_root")]
    #[test_case(1, 1; "self_link")]
    #[test_case(1, 2; "forward_link")]
    #[test_case(4, 3; "missing_parent")]
    fn rejects_bad_edge(id: u64, parent: u64) {
        let dir = tempdir().unwrap();
        let mut writer = open(dir.path(), MakiId::generate());
        assert!(writer.begin_tx().append(message(id, parent, 1)).is_err());
    }

    #[test_case(true; "future_version")]
    #[test_case(false; "invalid_edge")]
    fn rejects_well_checksummed_invalid_journals(future_version: bool) {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut info = super::CommitInfo::initial(id);
        let mut bytes = Vec::new();
        super::append_line(
            &mut bytes,
            &JournalRecord::Header {
                v: super::JOURNAL_VERSION + u32::from(future_version),
                id,
                cwd: String::new(),
                model: String::new(),
                created_at: 1,
            },
        )
        .unwrap();
        super::append_line(
            &mut bytes,
            &JournalRecord::Branch {
                seq: 1,
                id: 1,
                fork_point: 0,
                name: None,
                created_at: 1,
            },
        )
        .unwrap();
        super::append_line(&mut bytes, &message(1, u64::from(!future_version), 1)).unwrap();
        info.last_seq = 1;
        info.last_event_id = 1;
        info.active_cursor = 1;
        info.seal(&mut bytes).unwrap();
        let path = journal_path(dir.path(), id);
        fs::write(&path, &bytes).unwrap();
        let error = read_committed(&path, |_, _, _| {}).unwrap_err();
        if future_version {
            assert!(matches!(error, JournalError::Version(_)));
        } else {
            assert!(matches!(error, JournalError::Invalid(_)));
        }
        assert_eq!(fs::read(path).unwrap(), bytes);
    }

    #[test]
    fn dropped_transaction_does_not_publish_or_reuse_pack_bytes() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        let bytes = vec![42; PACK_CHUNK_BYTES];
        let orphan = tx.write_payload(&bytes).unwrap();
        tx.append(message(1, 0, 1)).unwrap();
        assert!(tx.append(branch(1)).is_err());
        drop(tx);
        assert!(writer.project_context_refs(1).is_err());
        drop(writer);
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        let live = tx.write_payload(&bytes).unwrap();
        assert_ne!(orphan, live);
        tx.append(message(1, 0, 1)).unwrap();
        tx.append(JournalRecord::Checkpoint {
            seq: tx.next_seq(),
            node_id: 1,
            payload: live.clone(),
        })
        .unwrap();
        tx.commit().unwrap();
        assert_eq!(
            PackReader::new(dir.path(), id).read_payload(&live).unwrap(),
            bytes
        );
    }

    #[test_case(1; "missing_newline")]
    #[test_case(90; "torn_commit")]
    #[test_case(0; "bad_checksum")]
    fn recovers_only_last_intact_transaction(cut: usize) {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let mut writer = open(dir.path(), id);
        let initial = writer.commit_info().clone();
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        tx.commit().unwrap();
        drop(writer);
        let mut bytes = fs::read(&path).unwrap();
        if cut == 0 {
            bytes[initial.journal_end as usize + 1] ^= 1;
        }
        bytes.truncate(bytes.len() - cut);
        fs::write(&path, &bytes).unwrap();
        assert_eq!(read_committed(&path, |_, _, _| {}).unwrap(), initial);
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(open(dir.path(), id).commit_info(), &initial);
        assert_eq!(fs::metadata(&path).unwrap().len(), initial.journal_end);
        OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&vec![b'?'; 3 * TAIL_BYTES as usize])
            .unwrap();
        assert_eq!(open(dir.path(), id).commit_info(), &initial);
        assert_eq!(fs::metadata(path).unwrap().len(), initial.journal_end);
    }

    #[test]
    fn interior_damage_never_truncates_later_commits() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let mut writer = open(dir.path(), id);
        let start = writer.commit_info().journal_end;
        for i in 1..=2 {
            let mut tx = writer.begin_tx();
            tx.append(message(i, i - 1, 1)).unwrap();
            tx.commit().unwrap();
        }
        drop(writer);
        let mut bytes = fs::read(&path).unwrap();
        bytes[start as usize] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            JournalWriter::open_or_recover(dir.path(), id, "", "", 0),
            Err(JournalError::Corrupt(_))
        ));
        assert_eq!(fs::read(path).unwrap(), bytes);
    }

    #[test]
    fn legacy_windows_are_read_only_and_numeric() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let archive = dir.path().join("archive").join(id.to_string());
        fs::create_dir_all(&archive).unwrap();
        let header = format!(r#"{{"t":"header","v":2,"id":"{id}"}}"#);
        for seq in [10, 2] {
            fs::write(archive.join(format!("{seq}.jsonl")), &header).unwrap();
        }
        let path = journal_path(dir.path(), id);
        fs::write(&path, header.replace(":2", ":3")).unwrap();
        let mut seen = Vec::new();
        read_legacy_session_events(dir.path(), id, |w, _| seen.push(w.seq)).unwrap();
        assert_eq!(seen, [Some(2), Some(10), None]);
        assert!(JournalWriter::open_or_recover(dir.path(), id, "", "", 0).is_err());
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            header.replace(":2", ":3")
        );
    }

    #[test]
    fn read_tail_commit_and_read_record_at_seek_o1() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        tx.append(message(2, 1, 1)).unwrap();
        let (commit, records) = tx.commit_with_records().unwrap();
        drop(writer);

        let tail = super::read_tail_commit(&path).unwrap();
        assert_eq!(tail, commit);

        for (offset, len, expected) in records {
            let fetched = super::read_record_at(&path, offset, len).unwrap();
            assert_eq!(fetched, expected);
        }
    }

    #[test]
    fn interior_malformed_json_with_damaged_commit_prefix_never_truncates_later_commit() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let mut writer = open(dir.path(), id);
        let gen1_end = writer.commit_info().journal_end;
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        let gen2 = tx.commit().unwrap();
        let mut tx = writer.begin_tx();
        tx.append(message(2, 1, 1)).unwrap();
        tx.commit().unwrap();
        drop(writer);

        let mut bytes = fs::read(&path).unwrap();
        // Corrupt gen 2's message JSON AND damage gen 2's commit prefix so it
        // no longer starts with `{"t":"commit"`. Gen 3 remains intact.
        bytes[gen1_end as usize] = b'!';
        let gen2_slice = &mut bytes[gen1_end as usize..gen2.journal_end as usize];
        let commit_pos = gen2_slice
            .windows(super::COMMIT_PREFIX.len())
            .rposition(|w| w == super::COMMIT_PREFIX)
            .unwrap();
        gen2_slice[commit_pos + 6] = b'X';
        fs::write(&path, &bytes).unwrap();

        assert!(matches!(
            read_committed(&path, |_, _, _| {}),
            Err(JournalError::Corrupt(_))
        ));
        assert!(matches!(
            JournalWriter::open_or_recover(dir.path(), id, "", "", 0),
            Err(JournalError::Corrupt(_))
        ));
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn checksum_valid_unsupported_final_record_returns_corrupt() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let writer = open(dir.path(), id);
        let mut info = writer.commit_info().clone();
        drop(writer);

        let mut bytes = fs::read(&path).unwrap();
        let mut tx_bytes = br#"{"t":"future_record_type","seq":99}"#.to_vec();
        tx_bytes.push(b'\n');
        info.seal(&mut tx_bytes).unwrap();
        bytes.extend_from_slice(&tx_bytes);
        fs::write(&path, &bytes).unwrap();

        assert!(matches!(
            read_committed(&path, |_, _, _| {}),
            Err(JournalError::Corrupt(_))
        ));
        assert!(matches!(
            JournalWriter::open_or_recover(dir.path(), id, "", "", 0),
            Err(JournalError::Corrupt(_))
        ));
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn truncated_trailing_bytes_after_final_commit_recover_cleanly() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        let final_commit = tx.commit().unwrap();
        drop(writer);

        let mut bytes = fs::read(&path).unwrap();
        bytes.extend_from_slice(br#"{"t":"msg","id":2,"partial_uncommitted"#);
        fs::write(&path, &bytes).unwrap();

        assert_eq!(read_committed(&path, |_, _, _| {}).unwrap(), final_commit);
        let recovered = open(dir.path(), id);
        assert_eq!(recovered.commit_info(), &final_commit);
        assert_eq!(fs::metadata(&path).unwrap().len(), final_commit.journal_end);
    }

    #[test]
    fn read_tail_commit_rejects_corrupted_final_tx_and_bogus_marker() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let path = journal_path(dir.path(), id);
        let mut writer = open(dir.path(), id);
        let gen1_end = writer.commit_info().journal_end;
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        let commit = tx.commit().unwrap();
        drop(writer);

        let original = fs::read(&path).unwrap();
        assert_eq!(super::read_tail_commit(&path).unwrap(), commit);

        // Flip a byte inside the final transaction body while leaving its commit marker intact.
        let mut damaged = original.clone();
        damaged[gen1_end as usize + 5] ^= 1;
        fs::write(&path, &damaged).unwrap();
        assert!(matches!(
            super::read_tail_commit(&path),
            Err(JournalError::Corrupt(_))
        ));

        // Append a bogus commit marker with a skipped generation number.
        let mut bogus = original;
        let mut fake = commit;
        fake.r#gen += 5;
        let mut suffix = Vec::new();
        fake.seal(&mut suffix).unwrap();
        bogus.extend_from_slice(&suffix);
        fs::write(&path, &bogus).unwrap();
        assert!(matches!(
            super::read_tail_commit(&path),
            Err(JournalError::Corrupt(_))
        ));
    }
}
