//! Append-only per-session payloads. Only references in committed records are live.

use crate::{id::MakiId, sync_parent_dir};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::collections::{HashMap, hash_map::Entry};
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use zstd::bulk::{compress, decompress};

pub const PACK_INLINE_THRESHOLD: usize = 4 * 1024;
pub const PACK_CHUNK_BYTES: usize = 256 * 1024;
pub const PACK_MAX_BYTES: u64 = 64 * 1024 * 1024;
const MIN_COMPRESS_BYTES: usize = 512;
const COMPRESSION_LEVEL: i32 = 3;
const OBJECTS_DIR: &str = "objects";

#[derive(Debug, thiserror::Error)]
pub enum PackError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("corrupt pack {pack_id} at offset {offset}")]
    Corrupt { pack_id: u32, offset: u64 },
    #[error("pack id space exhausted")]
    Exhausted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum PackCodec {
    Raw = 0,
    Zstd = 1,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobRef {
    pub pack_id: u32,
    pub offset: u64,
    pub encoded_len: u32,
    pub raw_len: u32,
    pub codec: PackCodec,
    pub checksum: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PayloadRef {
    Inline(Vec<u8>),
    Blob(BlobRef),
    Chunks(Vec<BlobRef>),
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum PayloadRefWireOut<'a> {
    Text(&'a str),
    B64(String),
    Blob(&'a BlobRef),
    Chunks(&'a [BlobRef]),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum PayloadRefWireIn {
    Text(String),
    B64(String),
    Inline(Vec<u8>),
    Blob(BlobRef),
    Chunks(Vec<BlobRef>),
}

impl Serialize for PayloadRef {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Inline(bytes) => match std::str::from_utf8(bytes) {
                Ok(text) => PayloadRefWireOut::Text(text).serialize(serializer),
                Err(_) => PayloadRefWireOut::B64(BASE64.encode(bytes)).serialize(serializer),
            },
            Self::Blob(blob) => PayloadRefWireOut::Blob(blob).serialize(serializer),
            Self::Chunks(chunks) => PayloadRefWireOut::Chunks(chunks).serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for PayloadRef {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match PayloadRefWireIn::deserialize(deserializer)? {
            PayloadRefWireIn::Text(text) => Ok(Self::Inline(text.into_bytes())),
            PayloadRefWireIn::B64(encoded) => BASE64
                .decode(encoded)
                .map(Self::Inline)
                .map_err(serde::de::Error::custom),
            PayloadRefWireIn::Inline(bytes) => Ok(Self::Inline(bytes)),
            PayloadRefWireIn::Blob(blob) => Ok(Self::Blob(blob)),
            PayloadRefWireIn::Chunks(chunks) => Ok(Self::Chunks(chunks)),
        }
    }
}

pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    let mut prefix = [0; 8];
    prefix.copy_from_slice(&Sha256::digest(bytes)[..8]);
    u64::from_le_bytes(prefix)
}

fn pack_dir(dir: &Path, id: MakiId) -> PathBuf {
    dir.join(OBJECTS_DIR).join(id.to_string())
}

fn pack_path(dir: &Path, id: u32) -> PathBuf {
    dir.join(format!("{id:06}.pack"))
}

/// The caller must hold the session's exclusive claim for the writer's lifetime.
pub struct PackWriter {
    dir: PathBuf,
    pack_id: u32,
    offset: u64,
    file: Option<File>,
    created: Cell<bool>,
}

impl PackWriter {
    pub fn open(sessions_dir: &Path, id: MakiId) -> Result<Self, PackError> {
        let dir = pack_dir(sessions_dir, id);
        let mut pack_id = 0;
        match fs::read_dir(&dir) {
            Ok(entries) => {
                for entry in entries {
                    let name = entry?.file_name();
                    if let Some(n) = name.to_str().and_then(|s| s.strip_suffix(".pack"))
                        && let Ok(n) = n.parse::<u32>()
                    {
                        pack_id = pack_id.max(n);
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                fs::create_dir_all(&dir)?;
                sync_parent_dir(&dir);
                sync_parent_dir(&sessions_dir.join(OBJECTS_DIR));
            }
            Err(e) => return Err(e.into()),
        }
        Ok(Self {
            dir,
            pack_id,
            offset: 0,
            file: None,
            created: Cell::new(false),
        })
    }

    pub fn write_payload(&mut self, bytes: &[u8]) -> Result<PayloadRef, PackError> {
        if bytes.len() <= PACK_INLINE_THRESHOLD {
            return Ok(PayloadRef::Inline(bytes.to_vec()));
        }
        if bytes.len() <= PACK_CHUNK_BYTES {
            return self.write_chunk(bytes).map(PayloadRef::Blob);
        }
        bytes
            .chunks(PACK_CHUNK_BYTES)
            .map(|chunk| self.write_chunk(chunk))
            .collect::<Result<_, _>>()
            .map(PayloadRef::Chunks)
    }

    fn write_chunk(&mut self, raw: &[u8]) -> Result<BlobRef, PackError> {
        let compressed = (raw.len() >= MIN_COMPRESS_BYTES)
            .then(|| compress(raw, COMPRESSION_LEVEL))
            .transpose()?;
        let (codec, bytes) = match compressed.as_deref() {
            Some(bytes) if bytes.len() < raw.len() => (PackCodec::Zstd, bytes),
            _ => (PackCodec::Raw, raw),
        };
        loop {
            let file = match &mut self.file {
                Some(file) => file,
                None => {
                    let path = pack_path(&self.dir, self.pack_id);
                    let file = OpenOptions::new().append(true).create(true).open(path)?;
                    self.offset = file.metadata()?.len();
                    self.created.set(self.offset == 0 || self.created.get());
                    self.file.insert(file)
                }
            };
            if self.offset <= PACK_MAX_BYTES - bytes.len() as u64 {
                if let Err(err) = file.write_all(bytes) {
                    self.file = None;
                    return Err(err.into());
                }
                let offset = self.offset;
                self.offset += bytes.len() as u64;
                return Ok(BlobRef {
                    pack_id: self.pack_id,
                    offset,
                    encoded_len: bytes.len() as u32,
                    raw_len: raw.len() as u32,
                    codec,
                    checksum: checksum(bytes),
                });
            }
            self.sync()?;
            self.pack_id = self.pack_id.checked_add(1).ok_or(PackError::Exhausted)?;
            self.file = None;
        }
    }

    pub fn sync(&self) -> Result<(), PackError> {
        if let Some(file) = &self.file {
            file.sync_data()?;
            if self.created.replace(false) {
                sync_parent_dir(&pack_path(&self.dir, self.pack_id));
            }
        }
        Ok(())
    }
}

pub struct PackReader {
    dir: PathBuf,
    files: HashMap<u32, File>,
}

impl PackReader {
    pub fn new(sessions_dir: &Path, id: MakiId) -> Self {
        Self {
            dir: pack_dir(sessions_dir, id),
            files: HashMap::new(),
        }
    }

    fn read_blob(&mut self, blob: &BlobRef) -> Result<Vec<u8>, PackError> {
        let corrupt = || PackError::Corrupt {
            pack_id: blob.pack_id,
            offset: blob.offset,
        };
        let raw_len = blob.raw_len as usize;
        if raw_len > PACK_CHUNK_BYTES
            || blob.encoded_len == 0
            || blob.encoded_len > blob.raw_len
            || blob.offset > PACK_MAX_BYTES - u64::from(blob.encoded_len)
        {
            return Err(corrupt());
        }
        let file = match self.files.entry(blob.pack_id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(File::open(pack_path(&self.dir, blob.pack_id))?),
        };
        file.seek(SeekFrom::Start(blob.offset))?;
        let mut bytes = vec![0; blob.encoded_len as usize];
        file.read_exact(&mut bytes).map_err(|e| match e.kind() {
            ErrorKind::UnexpectedEof => corrupt(),
            _ => e.into(),
        })?;
        if checksum(&bytes) != blob.checksum {
            return Err(corrupt());
        }
        let decoded = match blob.codec {
            PackCodec::Raw => bytes,
            PackCodec::Zstd => decompress(&bytes, raw_len).map_err(|_| corrupt())?,
        };
        if decoded.len() != raw_len {
            return Err(corrupt());
        }
        Ok(decoded)
    }

    pub fn read_payload(&mut self, payload: &PayloadRef) -> Result<Vec<u8>, PackError> {
        match payload {
            PayloadRef::Inline(bytes) => Ok(bytes.clone()),
            PayloadRef::Blob(blob) => self.read_blob(blob),
            PayloadRef::Chunks(_) => {
                let mut bytes = Vec::new();
                self.read_text_chunks(payload, |chunk| {
                    bytes.extend_from_slice(chunk);
                    true
                })?;
                Ok(bytes)
            }
        }
    }

    /// Return false to stop early. Byte boundaries may split UTF-8 characters.
    pub fn read_text_chunks(
        &mut self,
        payload: &PayloadRef,
        mut on_chunk: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), PackError> {
        match payload {
            PayloadRef::Inline(bytes) => {
                on_chunk(bytes);
            }
            PayloadRef::Blob(blob) => {
                on_chunk(&self.read_blob(blob)?);
            }
            PayloadRef::Chunks(blobs) => {
                for blob in blobs {
                    if !on_chunk(&self.read_blob(blob)?) {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PACK_CHUNK_BYTES, PACK_INLINE_THRESHOLD, PACK_MAX_BYTES, PackCodec, PackError, PackReader,
        PackWriter, PayloadRef, pack_path,
    };
    use crate::id::MakiId;
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use tempfile::tempdir;
    use test_case::test_case;

    #[test_case(0; "empty")]
    #[test_case(PACK_INLINE_THRESHOLD; "inline_limit")]
    #[test_case(PACK_INLINE_THRESHOLD + 1; "compressed")]
    #[test_case(PACK_CHUNK_BYTES; "single_chunk_limit")]
    #[test_case(PACK_CHUNK_BYTES * 2 + 1; "chunked_with_raw_tail")]
    fn round_trip(size: usize) {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = PackWriter::open(dir.path(), id).unwrap();
        let input = vec![b'x'; size];
        let payload = writer.write_payload(&input).unwrap();
        writer.sync().unwrap();
        match &payload {
            PayloadRef::Inline(_) => assert!(size <= PACK_INLINE_THRESHOLD),
            PayloadRef::Blob(blob) => {
                assert!((PACK_INLINE_THRESHOLD + 1..=PACK_CHUNK_BYTES).contains(&size));
                assert_eq!(blob.codec, PackCodec::Zstd);
            }
            PayloadRef::Chunks(chunks) => {
                assert_eq!(chunks.len(), 3);
                assert_eq!(chunks[2].codec, PackCodec::Raw);
            }
        }
        let mut reader = PackReader::new(dir.path(), id);
        assert_eq!(reader.read_payload(&payload).unwrap(), input);
        let mut calls = 0;
        reader
            .read_text_chunks(&payload, |chunk| {
                calls += 1;
                assert_eq!(chunk, &input[..size.min(PACK_CHUNK_BYTES)]);
                false
            })
            .unwrap();
        assert_eq!(calls, 1);
    }

    #[test]
    fn rotates_and_resumes_at_eof() {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = PackWriter::open(dir.path(), id).unwrap();
        File::create(pack_path(&writer.dir, 0))
            .unwrap()
            .set_len(PACK_MAX_BYTES - 1)
            .unwrap();
        let bytes: Vec<u8> = (0..=PACK_INLINE_THRESHOLD / 8)
            .flat_map(|i| super::checksum(&i.to_le_bytes()).to_le_bytes())
            .collect();
        for offset in [0, bytes.len() as u64] {
            let payload = writer.write_payload(&bytes).unwrap();
            writer.sync().unwrap();
            let PayloadRef::Blob(blob) = &payload else {
                panic!()
            };
            assert_eq!(blob.codec, PackCodec::Raw);
            assert_eq!((blob.pack_id, blob.offset), (1, offset));
            assert_eq!(
                PackReader::new(dir.path(), id)
                    .read_payload(&payload)
                    .unwrap(),
                bytes
            );
            writer = PackWriter::open(dir.path(), id).unwrap();
        }
    }

    #[test_case(true; "truncated")]
    #[test_case(false; "flipped_byte")]
    fn rejects_corruption(truncate: bool) {
        let dir = tempdir().unwrap();
        let id = MakiId::generate();
        let mut writer = PackWriter::open(dir.path(), id).unwrap();
        let payload = writer.write_payload(&vec![1; PACK_CHUNK_BYTES]).unwrap();
        let path = pack_path(&writer.dir, 0);
        let mut file = OpenOptions::new().write(true).open(path).unwrap();
        if truncate {
            file.set_len(1).unwrap();
        } else {
            file.write_all(&[0]).unwrap();
        }
        assert!(matches!(
            PackReader::new(dir.path(), id).read_payload(&payload),
            Err(PackError::Corrupt { .. })
        ));
    }

    #[test]
    fn inline_payload_ref_wire_formats() {
        let utf8 = PayloadRef::Inline(br#"{"role":"user","text":"hello"}"#.to_vec());
        let json = serde_json::to_string(&utf8).unwrap();
        assert!(json.starts_with(r#"{"text":"#), "unexpected wire: {json}");
        assert!(!json.contains("\"inline\""), "must not emit integer array: {json}");
        assert_eq!(serde_json::from_str::<PayloadRef>(&json).unwrap(), utf8);

        let binary = PayloadRef::Inline(vec![0xff, 0x00, 0xfe, 0x7f]);
        let bin_json = serde_json::to_string(&binary).unwrap();
        assert!(bin_json.starts_with(r#"{"b64":"#), "unexpected wire: {bin_json}");
        assert_eq!(serde_json::from_str::<PayloadRef>(&bin_json).unwrap(), binary);

        let legacy = r#"{"inline":[104,101,108,108,111]}"#;
        assert_eq!(
            serde_json::from_str::<PayloadRef>(legacy).unwrap(),
            PayloadRef::Inline(b"hello".to_vec())
        );

        let dir = tempdir().unwrap();
        let mut reader = PackReader::new(dir.path(), MakiId::generate());
        for encoded in [json.as_str(), bin_json.as_str(), legacy] {
            let parsed: PayloadRef = serde_json::from_str(encoded).unwrap();
            let mut seen = Vec::new();
            reader
                .read_text_chunks(&parsed, |chunk| {
                    seen.extend_from_slice(chunk);
                    true
                })
                .unwrap();
            assert_eq!(seen, reader.read_payload(&parsed).unwrap());
        }
    }
}
