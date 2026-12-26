//! Disposable navigation cache. Rows use little-endian integers and refer to
//! earlier parents, so traversal never needs recursion or a depth stack.

use crate::history_store::resolve_legacy_message_meta;
use crate::id::MakiId;
use crate::journal::{
    BranchId, CommitInfo, EventId, JournalError, JournalRecord, LabelTarget, NodeRole,
    ROOT_EVENT_ID, read_committed, read_tail_commit,
};
use crate::pack::{PackReader, checksum};
use crate::sessions::jsonl_path;
use crate::{StorageError, atomic_write};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, Read};
use std::iter;
use std::mem::size_of;
use std::path::Path;
use std::str;

pub const NO_ROW: u32 = u32::MAX;
pub const KIND_MESSAGE: u8 = 1;
pub const KIND_COMPACTION: u8 = 2;
pub const KIND_BRANCH_SUMMARY: u8 = 3;
const MAGIC: &[u8; 4] = b"MKTR";
const VERSION: u32 = 4;
const HEADER_BYTES: usize = 72;
const CHECKSUM_BYTES: usize = size_of::<u64>();
const ROW_BYTES: usize = 56;
const _: () = assert!(size_of::<TreeNodeRow>() == ROW_BYTES);

#[derive(Debug, thiserror::Error)]
pub enum TreeIndexError {
    #[error(transparent)]
    Journal(#[from] JournalError),
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("tree index exceeds 32-bit row or preview space")]
    TooLarge,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TreeNodeRow {
    pub event_id: EventId,
    pub parent_row: u32,
    pub first_child_row: u32,
    pub next_sibling_row: u32,
    pub context_base_row: u32,
    pub branch_id: BranchId,
    pub kind_role_flags: u32,
    pub timestamp_ms: u64,
    pub journal_offset: u64,
    pub preview_offset: u32,
    pub journal_len: u32,
}

impl TreeNodeRow {
    pub fn node_role(&self) -> Option<NodeRole> {
        if self.kind_role_flags as u8 != KIND_MESSAGE {
            return None;
        }
        match (self.kind_role_flags >> 8) as u8 {
            1 => Some(NodeRole::User),
            2 => Some(NodeRole::Assistant),
            3 => Some(NodeRole::System),
            4 => Some(NodeRole::Tool),
            _ => None,
        }
    }

    fn encode(&self, bytes: &mut Vec<u8>) {
        bytes.extend(self.event_id.to_le_bytes());
        for value in [
            self.parent_row,
            self.first_child_row,
            self.next_sibling_row,
            self.context_base_row,
            self.branch_id,
            self.kind_role_flags,
        ] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend(self.timestamp_ms.to_le_bytes());
        bytes.extend(self.journal_offset.to_le_bytes());
        bytes.extend(self.preview_offset.to_le_bytes());
        bytes.extend(self.journal_len.to_le_bytes());
    }

    fn decode(mut bytes: &[u8]) -> Option<Self> {
        Some(Self {
            event_id: read_u64(&mut bytes)?,
            parent_row: read_u32(&mut bytes)?,
            first_child_row: read_u32(&mut bytes)?,
            next_sibling_row: read_u32(&mut bytes)?,
            context_base_row: read_u32(&mut bytes)?,
            branch_id: read_u32(&mut bytes)?,
            kind_role_flags: read_u32(&mut bytes)?,
            timestamp_ms: read_u64(&mut bytes)?,
            journal_offset: read_u64(&mut bytes)?,
            preview_offset: read_u32(&mut bytes)?,
            journal_len: read_u32(&mut bytes)?,
        })
    }
}

fn take<const N: usize>(bytes: &mut &[u8]) -> Option<[u8; N]> {
    let (first, rest) = bytes.split_first_chunk()?;
    *bytes = rest;
    Some(*first)
}

fn read_u32(bytes: &mut &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(take(bytes)?))
}

fn read_u64(bytes: &mut &[u8]) -> Option<u64> {
    Some(u64::from_le_bytes(take(bytes)?))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchEntry {
    pub id: BranchId,
    pub fork_point_row: u32,
    pub head_row: u32,
    pub name: Option<String>,
}

type LabelKey = (LabelTarget, String);
pub type Labels = BTreeMap<LabelKey, String>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TreeIndex {
    rows: Vec<TreeNodeRow>,
    previews: Vec<u8>,
    branches: Vec<BranchEntry>,
    labels: Labels,
}

#[derive(Default)]
pub(crate) struct TreeIndexBuilder {
    index: TreeIndex,
    last_child: Vec<u32>,
    branch_indices: HashMap<BranchId, usize>,
}

fn compact_len(len: usize) -> Result<u32, TreeIndexError> {
    u32::try_from(len)
        .ok()
        .filter(|n| *n != NO_ROW)
        .ok_or(TreeIndexError::TooLarge)
}

impl TreeIndexBuilder {
    pub(crate) fn consume(
        &mut self,
        journal_offset: u64,
        journal_len: u32,
        record: &JournalRecord,
        reader: Option<&mut PackReader>,
    ) -> Result<bool, TreeIndexError> {
        let (event_id, parent_id, branch_id, timestamp_ms, kind_role_flags, preview) = match record
        {
            JournalRecord::Message {
                id,
                parent_id,
                branch_id,
                ts,
                role,
                flags,
                preview,
                payload,
                tools,
                ..
            } => {
                let (resolved_role, resolved_flags, resolved_preview) =
                    resolve_legacy_message_meta(*role, *flags, preview, tools, payload, reader);
                let packed = u32::from(KIND_MESSAGE)
                    | ((resolved_role as u32) << 8)
                    | (u32::from(resolved_flags.0) << 16);
                (*id, *parent_id, *branch_id, *ts, packed, resolved_preview)
            }
            JournalRecord::Compaction {
                id,
                parent_id,
                branch_id,
                ts,
                preview,
                ..
            } => (
                *id,
                *parent_id,
                *branch_id,
                *ts,
                u32::from(KIND_COMPACTION),
                Cow::Borrowed(preview.as_str()),
            ),
            JournalRecord::BranchSummary {
                id,
                parent_id,
                branch_id,
                ts,
                summary_preview,
                ..
            } => (
                *id,
                *parent_id,
                *branch_id,
                *ts,
                u32::from(KIND_BRANCH_SUMMARY),
                Cow::Borrowed(summary_preview.as_str()),
            ),
            JournalRecord::Branch {
                id,
                fork_point,
                name,
                ..
            } => {
                let fork_point_row = self.index.row_for_event(*fork_point).unwrap_or(NO_ROW);
                self.branch_indices.insert(*id, self.index.branches.len());
                self.index.branches.push(BranchEntry {
                    id: *id,
                    fork_point_row,
                    head_row: fork_point_row,
                    name: name.clone(),
                });
                return Ok(true);
            }
            JournalRecord::Label {
                target, key, value, ..
            } => {
                if let Some(value) = value {
                    self.index
                        .labels
                        .insert((target.clone(), key.clone()), value.clone());
                } else {
                    self.index.labels.remove(&(target.clone(), key.clone()));
                }
                return Ok(true);
            }
            _ => return Ok(false),
        };
        let row = compact_len(self.index.rows.len())?;
        let parent_row = self.index.row_for_event(parent_id).unwrap_or(NO_ROW);
        let mut context_base_row = NO_ROW;
        if parent_row != NO_ROW {
            let parent = parent_row as usize;
            context_base_row = self.index.rows[parent].context_base_row;
            let last = self.last_child[parent];
            if last == NO_ROW {
                self.index.rows[parent].first_child_row = row;
            } else {
                self.index.rows[last as usize].next_sibling_row = row;
            }
            self.last_child[parent] = row;
        }
        if kind_role_flags as u8 == KIND_COMPACTION {
            context_base_row = row;
        }
        let preview_offset = compact_len(self.index.previews.len())?;
        self.index
            .previews
            .extend(compact_len(preview.len())?.to_le_bytes());
        self.index.previews.extend(preview.as_bytes());
        self.index.branches[self.branch_indices[&branch_id]].head_row = row;
        self.last_child.push(NO_ROW);
        self.index.rows.push(TreeNodeRow {
            event_id,
            parent_row,
            first_child_row: NO_ROW,
            next_sibling_row: NO_ROW,
            context_base_row,
            branch_id,
            kind_role_flags,
            timestamp_ms,
            journal_offset,
            preview_offset,
            journal_len,
        });
        Ok(true)
    }

    pub(crate) fn index(&self) -> &TreeIndex {
        &self.index
    }

    pub(crate) fn into_index(mut self) -> TreeIndex {
        self.index.rows.shrink_to_fit();
        self.index
    }
}

impl TreeIndex {
    pub fn build_in_memory(journal_path: &Path) -> Result<Self, TreeIndexError> {
        Ok(Self::build_with_info(journal_path, None)?.0)
    }

    pub fn build_from_records<'a>(
        records: impl IntoIterator<Item = (u64, u32, &'a JournalRecord)>,
    ) -> Result<Self, TreeIndexError> {
        let mut builder = TreeIndexBuilder::default();
        for (offset, len, record) in records {
            builder.consume(offset, len, record, None)?;
        }
        Ok(builder.into_index())
    }

    fn build_with_info(
        journal_path: &Path,
        mut reader: Option<PackReader>,
    ) -> Result<(Self, CommitInfo), TreeIndexError> {
        let mut builder = TreeIndexBuilder::default();
        let mut result = Ok(());
        let parent_dir = journal_path.parent();
        let info = read_committed(journal_path, |offset, len, record| {
            if reader.is_none()
                && let JournalRecord::Header { id, .. } = &record
                && let Some(dir) = parent_dir
            {
                reader = Some(PackReader::new(dir, *id));
            }
            if result.is_ok() {
                result = builder
                    .consume(offset, len, &record, reader.as_mut())
                    .map(|_| ());
            }
        })?;
        result?;
        Ok((builder.into_index(), info))
    }

    pub fn write_to_file(&self, idx_path: &Path, info: &CommitInfo) -> Result<(), TreeIndexError> {
        let bytes = self.encode(info.session_id, info.r#gen, info.journal_end, info.checksum)?;
        if let Some(dir) = idx_path.parent() {
            fs::create_dir_all(dir)?;
        }
        atomic_write(idx_path, &bytes)?;
        Ok(())
    }

    pub fn build_from_journal(
        journal_path: &Path,
        idx_path: &Path,
    ) -> Result<Self, TreeIndexError> {
        let (index, info) = Self::build_with_info(journal_path, None)?;
        index.write_to_file(idx_path, &info)?;
        Ok(index)
    }

    /// Warm path via verified `read_tail_commit` + `open_if_fresh`; single-pass
    /// fallback on cache miss. Writes `<dir>/tree/<id>.idx` atomically when
    /// `allow_write_cache` is true.
    pub fn open_or_build_fast(
        dir: &Path,
        id: MakiId,
        allow_write_cache: bool,
    ) -> Result<(Self, CommitInfo), TreeIndexError> {
        let jpath = jsonl_path(dir, id);
        let idx_path = crate::history_store::index_path(dir, id);
        if let Ok(info) = read_tail_commit(&jpath)
            && info.session_id == id
            && let Some(index) =
                Self::open_if_fresh(&idx_path, id, info.r#gen, info.journal_end, info.checksum)
        {
            return Ok((index, info));
        }
        let (index, info) = Self::build_with_info(&jpath, Some(PackReader::new(dir, id)))?;
        if info.session_id != id {
            return Err(JournalError::Invalid("session id mismatch").into());
        }
        if allow_write_cache {
            let _ = index.write_to_file(&idx_path, &info);
        }
        Ok((index, info))
    }

    fn encode(
        &self,
        id: MakiId,
        generation: u64,
        end: u64,
        commit_checksum: u64,
    ) -> Result<Vec<u8>, TreeIndexError> {
        let mut bytes = Vec::with_capacity(
            HEADER_BYTES + ROW_BYTES * self.rows.len() + self.previews.len() + CHECKSUM_BYTES,
        );
        bytes.extend(MAGIC);
        bytes.extend(VERSION.to_le_bytes());
        bytes.extend(id.as_bytes());
        bytes.extend(generation.to_le_bytes());
        bytes.extend(end.to_le_bytes());
        bytes.extend(commit_checksum.to_le_bytes());
        for len in [
            self.rows.len(),
            self.branches.len(),
            self.labels.len(),
            self.previews.len(),
        ] {
            bytes.extend(compact_len(len)?.to_le_bytes());
        }
        bytes.extend(checksum(&bytes).to_le_bytes());
        debug_assert_eq!(bytes.len(), HEADER_BYTES);
        for row in &self.rows {
            row.encode(&mut bytes);
        }
        bytes.extend(&self.previews);
        // Sparse variable-size tables stay out of the hot row and preview slabs.
        let labels = self.labels.iter().collect::<Vec<_>>();
        serde_json::to_writer(&mut bytes, &(&self.branches, labels))?;
        bytes.extend(checksum(&bytes[HEADER_BYTES..]).to_le_bytes());
        Ok(bytes)
    }

    /// Freshness is checked against a fixed header before reading any rows.
    /// Missing, malformed and stale caches are all cache misses.
    pub fn open_if_fresh(
        idx_path: &Path,
        session_id: MakiId,
        commit_gen: u64,
        committed_journal_end: u64,
        commit_checksum: u64,
    ) -> Option<Self> {
        let mut file = File::open(idx_path).ok()?;
        let mut header = [0; HEADER_BYTES];
        file.read_exact(&mut header).ok()?;
        let mut fields = header.as_slice();
        if &take(&mut fields)? != MAGIC
            || read_u32(&mut fields)? != VERSION
            || &take(&mut fields)? != session_id.as_bytes()
            || read_u64(&mut fields)? != commit_gen
            || read_u64(&mut fields)? != committed_journal_end
            || read_u64(&mut fields)? != commit_checksum
        {
            return None;
        }
        let node_count = read_u32(&mut fields)? as usize;
        let branch_count = read_u32(&mut fields)? as usize;
        let label_count = read_u32(&mut fields)? as usize;
        let preview_len = read_u32(&mut fields)? as usize;
        if read_u64(&mut fields)? != checksum(&header[..HEADER_BYTES - CHECKSUM_BYTES]) {
            return None;
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).ok()?;
        let (body, digest) = bytes.split_last_chunk()?;
        if checksum(body) != u64::from_le_bytes(*digest) {
            return None;
        }
        let (row_bytes, rest) = body.split_at_checked(node_count.checked_mul(ROW_BYTES)?)?;
        let (previews, tables) = rest.split_at_checked(preview_len)?;
        let (branches, entries): (Vec<BranchEntry>, Vec<(LabelKey, String)>) =
            serde_json::from_slice(tables).ok()?;
        let labels: Labels = entries.into_iter().collect();
        if branches.len() != branch_count || labels.len() != label_count {
            return None;
        }
        let mut rows = Vec::with_capacity(node_count);
        for row in row_bytes.as_chunks::<ROW_BYTES>().0 {
            rows.push(TreeNodeRow::decode(row)?);
        }
        Some(Self {
            rows,
            previews: previews.to_vec(),
            branches,
            labels,
        })
    }

    pub fn rows(&self) -> &[TreeNodeRow] {
        &self.rows
    }

    pub fn row_for_event(&self, id: EventId) -> Option<u32> {
        if id == ROOT_EVENT_ID {
            return None;
        }
        self.rows
            .binary_search_by_key(&id, |row| row.event_id)
            .ok()
            .map(|i| i as u32)
    }

    fn parent(&self, row: u32) -> Option<u32> {
        let parent = self.rows.get(row as usize)?.parent_row;
        (parent < row).then_some(parent)
    }

    /// Nearest parent first, excluding the input row and virtual root.
    pub fn ancestors(&self, row: u32) -> Vec<u32> {
        iter::successors(self.parent(row), |&r| self.parent(r)).collect()
    }

    pub fn lca(&self, mut a: u32, mut b: u32) -> Option<u32> {
        self.rows.get(a as usize)?;
        self.rows.get(b as usize)?;
        while a != b {
            if a > b {
                a = self.parent(a)?;
            } else {
                b = self.parent(b)?;
            }
        }
        Some(a)
    }

    pub fn children(&self, row: u32) -> ChildrenIter<'_> {
        let next = self
            .rows
            .get(row as usize)
            .map_or(NO_ROW, |r| r.first_child_row);
        ChildrenIter {
            rows: &self.rows,
            next,
        }
    }

    /// Abandoned path, oldest first, excluding the common ancestor and including `from`.
    pub fn path_since_lca(&self, from: u32, to: u32) -> Vec<u32> {
        if self.rows.get(to as usize).is_none() || self.rows.get(from as usize).is_none() {
            return vec![];
        }
        let common = self.lca(from, to);
        let mut path: Vec<_> = iter::successors(Some(from), |&row| self.parent(row))
            .take_while(|&row| Some(row) != common)
            .collect();
        path.reverse();
        path
    }

    pub fn preview(&self, row: u32) -> &str {
        self.rows
            .get(row as usize)
            .and_then(|row| {
                let mut bytes = self.previews.get(row.preview_offset as usize..)?;
                let len = read_u32(&mut bytes)? as usize;
                str::from_utf8(bytes.get(..len)?).ok()
            })
            .unwrap_or_default()
    }

    pub fn branches(&self) -> &[BranchEntry] {
        &self.branches
    }

    pub fn branch_name(&self, id: BranchId) -> Option<&str> {
        self.branches
            .iter()
            .find(|entry| entry.id == id)?
            .name
            .as_deref()
    }

    pub fn labels_for_node(&self, event_id: EventId) -> impl Iterator<Item = (&str, &str)> {
        let target = LabelTarget::Node(event_id);
        self.labels
            .range((target.clone(), String::new())..)
            .take_while(move |((t, _), _)| *t == target)
            .map(|((_, k), v)| (k.as_str(), v.as_str()))
    }

    pub fn all_labels(&self) -> &Labels {
        &self.labels
    }
}

pub struct ChildrenIter<'a> {
    rows: &'a [TreeNodeRow],
    next: u32,
}

impl Iterator for ChildrenIter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.next;
        self.next = self.rows.get(current as usize)?.next_sibling_row;
        if self.next <= current {
            self.next = NO_ROW;
        }
        Some(current)
    }
}

#[cfg(test)]
mod tests {
    use super::{HEADER_BYTES, NO_ROW, TreeIndex, TreeNodeRow};
    use crate::id::MakiId;
    use crate::journal::tests::{branch, message, open};
    use crate::journal::{ContextItemRef, JournalRecord, LabelTarget};
    use std::fs;
    use std::mem::{size_of, size_of_val};
    use tempfile::tempdir;
    use test_case::test_case;

    const SCALE: u32 = 50_000;

    #[test]
    fn round_trip_links_labels_previews_and_freshness() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let journal = dir.path().join(format!("{id}.jsonl"));
        let idx = dir.path().join(format!("tree/{id}.idx"));
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        tx.append(message(2, 1, 1)).unwrap();
        tx.append(message(3, 2, 1)).unwrap();
        tx.append(branch(tx.next_seq())).unwrap();
        tx.append(JournalRecord::Compaction {
            id: 6,
            parent_id: 1,
            branch_id: 2,
            ts: 5,
            source_tip: 1,
            reason: "budget".into(),
            frame_id: 0,
            head: vec![ContextItemRef::Existing(1)],
            tail: vec![],
            carry_from: 1,
            lead: 0,
            tokens_before: 10,
            tokens_after: 5,
            preview: "Résumé".into(),
        })
        .unwrap();
        tx.append(message(7, 6, 2)).unwrap();
        for (key, value) in [
            ("tag", Some("first")),
            ("tag", Some("second")),
            ("clear", Some("x")),
            ("clear", None),
        ] {
            tx.append(JournalRecord::Label {
                seq: tx.next_seq(),
                target: LabelTarget::Node(3),
                key: key.into(),
                value: value.map(str::to_owned),
                ts: 10,
            })
            .unwrap();
        }
        let info = tx.commit().unwrap();
        let built = TreeIndex::build_from_journal(&journal, &idx).unwrap();
        let tree = TreeIndex::open_if_fresh(
            &idx,
            id,
            info.r#gen,
            info.journal_end,
            info.checksum,
        )
        .unwrap();
        assert_eq!(tree, built);
        assert_eq!(tree.ancestors(4), [3, 0]);
        assert_eq!(tree.children(0).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(tree.lca(2, 4), Some(0));
        assert_eq!(tree.path_since_lca(2, 4), [1, 2]);
        assert_eq!(tree.path_since_lca(4, 1), [3, 4]);
        assert_eq!(tree.branch_name(2), Some("other"));
        assert_eq!(tree.branches()[1].head_row, 4);
        assert_eq!(tree.branches()[1].fork_point_row, 0);
        assert_eq!(tree.preview(3), "Résumé");
        assert_eq!(tree.row_for_event(7), Some(4));
        assert_eq!(tree.rows()[4].context_base_row, 3);
        assert_eq!(tree.rows()[2].context_base_row, NO_ROW);
        assert_eq!(
            tree.labels_for_node(3).collect::<Vec<_>>(),
            [("tag", "second")]
        );
        assert_eq!(tree.all_labels().len(), 1);
        let bytes = fs::read(journal).unwrap();
        let row = &tree.rows()[4];
        let start = row.journal_offset as usize;
        assert_eq!(
            serde_json::from_slice::<JournalRecord>(
                &bytes[start..start + row.journal_len as usize]
            )
            .unwrap(),
            message(7, 6, 2)
        );
        let newer = writer.begin_tx().commit().unwrap();
        assert!(
            TreeIndex::open_if_fresh(&idx, id, newer.r#gen, info.journal_end, info.checksum)
                .is_none()
        );
        assert!(
            TreeIndex::open_if_fresh(&idx, id, info.r#gen, newer.journal_end, info.checksum)
                .is_none()
        );
        assert!(
            TreeIndex::open_if_fresh(
                &idx,
                id,
                info.r#gen,
                info.journal_end,
                info.checksum ^ 1
            )
            .is_none()
        );
        assert!(
            TreeIndex::open_if_fresh(
                &idx,
                MakiId::generate(),
                info.r#gen,
                info.journal_end,
                info.checksum
            )
            .is_none()
        );
    }

    #[test_case(0; "bad_magic")]
    #[test_case(HEADER_BYTES - 1; "bad_header_checksum")]
    #[test_case(HEADER_BYTES + 1; "damaged_row")]
    fn corrupt_index_is_a_cache_miss(offset: usize) {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        let info = tx.commit().unwrap();
        let idx = dir.path().join("cache.idx");
        TreeIndex::build_from_journal(&dir.path().join(format!("{id}.jsonl")), &idx).unwrap();
        let mut bytes = fs::read(&idx).unwrap();
        bytes[offset] ^= 1;
        fs::write(&idx, bytes).unwrap();
        assert!(
            TreeIndex::open_if_fresh(&idx, id, info.r#gen, info.journal_end, info.checksum)
                .is_none()
        );
    }

    #[test]
    fn all_pairs_match_reference_paths_in_an_irregular_tree() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        let mut paths: Vec<Vec<u32>> = vec![vec![]];
        for event in 1..=128 {
            let parent = if event % 2 == 0 {
                event - 1
            } else {
                (event * 37 % 131) % event
            };
            let mut path = paths[parent as usize].clone();
            path.push(event as u32 - 1);
            paths.push(path);
            tx.append(message(event, parent, 1)).unwrap();
        }
        tx.commit().unwrap();
        let tree = TreeIndex::build_from_journal(
            &dir.path().join(format!("{id}.jsonl")),
            &dir.path().join("cache.idx"),
        )
        .unwrap();
        for a in &paths[1..] {
            for b in &paths[1..] {
                let shared = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                let (from, to) = (*a.last().unwrap(), *b.last().unwrap());
                assert_eq!(tree.lca(from, to), a[..shared].last().copied());
                assert_eq!(tree.path_since_lca(from, to), &a[shared..]);
            }
        }
    }

    #[test]
    fn fifty_thousand_nodes_are_iterative_and_compact() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = open(dir.path(), id);
        let mut tx = writer.begin_tx();
        for i in 1..=u64::from(SCALE) {
            tx.append(message(i, i - 1, 1)).unwrap();
        }
        let info = tx.commit().unwrap();
        drop(writer);
        let idx = dir.path().join("tree.idx");
        let tree =
            TreeIndex::build_from_journal(&dir.path().join(format!("{id}.jsonl")), &idx).unwrap();
        assert_eq!(size_of::<TreeNodeRow>(), 56);
        assert_eq!(size_of_val(tree.rows()), 2_800_000);
        assert_eq!(tree.lca(0, SCALE - 1), Some(0));
        drop(tree);
        let tree = TreeIndex::open_if_fresh(
            &idx,
            id,
            info.r#gen,
            info.journal_end,
            info.checksum,
        )
        .unwrap();
        assert_eq!(tree.rows().len(), SCALE as usize);
        assert_eq!(tree.rows.capacity(), SCALE as usize);
        assert_eq!(tree.preview(SCALE - 1), "message 50000");
        assert_eq!(tree.ancestors(SCALE - 1).len(), SCALE as usize - 1);
        for ancestor in [0, 1, SCALE / 2, SCALE - 1] {
            assert_eq!(tree.lca(SCALE - 1, ancestor), Some(ancestor));
            assert_eq!(
                tree.path_since_lca(SCALE - 1, ancestor).len(),
                (SCALE - 1 - ancestor) as usize
            );
        }
    }

    #[test]
    fn open_or_build_fast_rejects_stale_idx_on_corrupted_commit() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = open(dir.path(), id);
        let initial = writer.commit_info().clone();
        let mut tx = writer.begin_tx();
        tx.append(message(1, 0, 1)).unwrap();
        let info = tx.commit().unwrap();
        drop(writer);

        let (warm, warm_info) = TreeIndex::open_or_build_fast(dir.path(), id, true).unwrap();
        assert_eq!(warm_info, info);
        assert_eq!(warm.rows().len(), 1);

        let idx = crate::history_store::index_path(dir.path(), id);
        assert!(
            TreeIndex::open_if_fresh(
                &idx,
                id,
                info.r#gen,
                info.journal_end,
                info.checksum ^ 0xDEAD
            )
            .is_none(),
            "mismatched commit checksum must reject stale .idx"
        );

        // Corrupt a byte inside the final transaction while keeping r#gen and journal_end identical.
        let jpath = dir.path().join(format!("{id}.jsonl"));
        let mut bytes = fs::read(&jpath).unwrap();
        bytes[initial.journal_end as usize + 5] ^= 1;
        fs::write(&jpath, &bytes).unwrap();

        // Warm path must reject the corrupted tail and fall back to replay,
        // recovering only the intact initial commit instead of trusting the stale .idx.
        let (recovered, recovered_info) =
            TreeIndex::open_or_build_fast(dir.path(), id, false).unwrap();
        assert_eq!(recovered_info, initial);
        assert!(recovered.rows().is_empty());
    }
}
