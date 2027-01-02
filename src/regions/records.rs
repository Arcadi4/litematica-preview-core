//! Lazy Anvil record access for a set of region files.
//!
//! Only the location header is read eagerly; each chunk record is seeked and
//! copied on demand, then parsed through nucleation's chunk reader.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(test)]
use super::chunk::parse_record;
use crate::decode::bounded_nbt::validate_nbt;
use flate2::read::{GzDecoder, ZlibDecoder};
#[cfg(test)]
use nucleation::formats::anvil::ChunkData;
use nucleation::formats::limits::DecodeLimits;

/// Anvil sector size; every record and the location table align to it.
pub(crate) const SECTOR_BYTES: usize = 4096;
/// Largest record length nucleation's `RegionReader` accepts, compressed or not.
const MAX_RECORD_LENGTH: usize = 255 * SECTOR_BYTES - 4;

/// One region for a [`RegionSession`](super::RegionSession).
#[derive(Clone, Debug)]
pub enum RegionSource {
    /// An `r.<x>.<z>.mca` file, opened on demand.
    File(PathBuf),
    /// The contents of the file for `region`.
    Memory {
        region: (i32, i32),
        bytes: Arc<[u8]>,
    },
}

impl From<PathBuf> for RegionSource {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

impl From<&PathBuf> for RegionSource {
    fn from(path: &PathBuf) -> Self {
        Self::File(path.clone())
    }
}

impl RegionSource {
    fn region(&self) -> Option<(i32, i32)> {
        match self {
            Self::File(path) => parse_region_coords(path),
            Self::Memory { region, .. } => Some(*region),
        }
    }

    fn name(&self) -> String {
        match self {
            Self::File(path) => format!("{path:?}"),
            Self::Memory { region: (x, z), .. } => format!("r.{x}.{z}.mca"),
        }
    }

    fn open(&self) -> std::io::Result<Reader> {
        Ok(match self {
            Self::File(path) => Reader::File(File::open(path)?),
            Self::Memory { bytes, .. } => Reader::Memory(Cursor::new(Arc::clone(bytes))),
        })
    }
}

enum Reader {
    File(File),
    Memory(Cursor<Arc<[u8]>>),
}

impl Read for Reader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buffer),
            Self::Memory(bytes) => bytes.read(buffer),
        }
    }
}

impl Seek for Reader {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::File(file) => file.seek(position),
            Self::Memory(bytes) => bytes.seek(position),
        }
    }
}

#[derive(Clone, Copy)]
struct Location {
    offset: u64,
    sectors: usize,
}

struct Meta {
    entries: Vec<Option<Location>>,
    external: Vec<bool>,
    len: u64,
}

enum Cached {
    Loaded(Meta),
    Failed,
}

/// Every region, with headers and open files loaded on demand. Large
/// worlds never hold one descriptor per region.
pub(crate) struct RegionFiles {
    sources: HashMap<(i32, i32), RegionSource>,
    meta: HashMap<(i32, i32), Cached>,
    open: VecDeque<((i32, i32), Reader)>,
    warnings: Vec<String>,
    limits: DecodeLimits,
}

const OPEN_FILES: usize = 8;

impl RegionFiles {
    /// Indexes regions without opening them. Unreadable files are only
    /// reported when first used.
    pub(crate) fn open(
        sources: impl IntoIterator<Item = impl Into<RegionSource>>,
        limits: &DecodeLimits,
    ) -> (Self, Vec<String>) {
        let mut indexed = HashMap::new();
        let mut warnings = Vec::new();
        for source in sources {
            let source = source.into();
            match source.region() {
                Some(region) => {
                    indexed.insert(region, source);
                }
                None => warnings.push(format!(
                    "Region file {} does not use an r.<x>.<z>.mca name and was skipped.",
                    source.name()
                )),
            }
        }
        (
            Self {
                sources: indexed,
                meta: HashMap::new(),
                open: VecDeque::new(),
                warnings: Vec::new(),
                limits: limits.clone(),
            },
            warnings,
        )
    }

    /// Drops every source with its header and reader, and indexes `sources` instead.
    pub(crate) fn replace(&mut self, sources: impl IntoIterator<Item = impl Into<RegionSource>>) {
        let (mut next, skipped) = Self::open(sources, &self.limits);
        next.warnings = self.take_warnings();
        next.warnings.extend(skipped);
        *self = next;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    pub(crate) fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }

    pub(crate) fn contains(&mut self, chunk: (i32, i32)) -> bool {
        let region = region_of(chunk);
        let Some(index) = local_index(chunk) else {
            return false;
        };
        let Some(meta) = self.meta_for(region) else {
            return false;
        };
        meta.entries[index].is_some()
    }

    /// True after a read observed an external `.mcc` location entry.
    pub(crate) fn is_external(&mut self, chunk: (i32, i32)) -> bool {
        let region = region_of(chunk);
        let Some(index) = local_index(chunk) else {
            return false;
        };
        self.meta_for(region)
            .is_some_and(|meta| meta.external[index])
    }

    /// Reads and parses one source chunk. Missing/absent/external records
    /// return Ok(None). Corrupt records return Err.
    #[cfg(test)]
    pub(crate) fn read_chunk(
        &mut self,
        chunk: (i32, i32),
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<ChunkData>, String> {
        let Some(record) = self.read_record(chunk, current)? else {
            return Ok(None);
        };
        parse_record(record, region_of(chunk), chunk)
    }

    /// Reads the raw record for a set of chunks sequentially (I/O only), so
    /// NBT parsing can run on worker threads.
    pub(crate) fn read_records(
        &mut self,
        chunks: &[(i32, i32)],
        current: &impl Fn() -> Result<(), String>,
    ) -> Vec<((i32, i32), Result<Option<Vec<u8>>, String>)> {
        chunks
            .iter()
            .map(|&chunk| (chunk, self.read_record(chunk, current)))
            .collect()
    }

    fn meta_for(&mut self, region: (i32, i32)) -> Option<&Meta> {
        if !self.meta.contains_key(&region) {
            let loaded = match open_meta(self.sources.get(&region)?) {
                Ok(meta) => Cached::Loaded(meta),
                Err(error) => {
                    self.warnings.push(error);
                    Cached::Failed
                }
            };
            self.meta.insert(region, loaded);
        }
        match self.meta.get(&region) {
            Some(Cached::Loaded(meta)) => Some(meta),
            _ => None,
        }
    }

    fn file_for(&mut self, region: (i32, i32)) -> Option<&mut Reader> {
        if let Some(index) = self.open.iter().position(|(key, _)| *key == region) {
            let entry = self.open.remove(index).expect("index came from the LRU");
            self.open.push_back(entry);
            return self.open.back_mut().map(|(_, file)| file);
        }
        let source = self.sources.get(&region)?;
        let file = match source.open() {
            Ok(file) => file,
            Err(error) => {
                self.warnings.push(format!(
                    "Region file {} could not be opened: {error}.",
                    source.name()
                ));
                return None;
            }
        };
        self.open.push_back((region, file));
        while self.open.len() > OPEN_FILES {
            self.open.pop_front();
        }
        self.open.back_mut().map(|(_, file)| file)
    }

    /// Returns a record that nucleation can parse; see [`reframe_record`].
    fn read_record(
        &mut self,
        chunk: (i32, i32),
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<Vec<u8>>, String> {
        current()?;
        let region = region_of(chunk);
        if !self.sources.contains_key(&region) {
            return Ok(None);
        }
        let Some(index) = local_index(chunk) else {
            return Ok(None);
        };
        for attempt in 0..2 {
            let Some(location) = self.meta_for(region).and_then(|meta| meta.entries[index]) else {
                return Ok(None);
            };
            let max_input = self.limits.max_input_bytes;
            let len = self.meta_for(region).map(|meta| meta.len).unwrap_or(0);
            let Some(file) = self.file_for(region) else {
                return Ok(None);
            };
            match read_location(file, location, max_input, len) {
                Ok(record) if record.external => {
                    if let Some(Cached::Loaded(meta)) = self.meta.get_mut(&region) {
                        meta.external[index] = true;
                    }
                    return Ok(None);
                }
                Ok(record) if record.payload.is_empty() => return Ok(None),
                Ok(record) => {
                    return reframe_record(
                        record.compression,
                        &record.payload,
                        chunk,
                        &self.limits,
                    )
                    .map(Some);
                }
                Err(error) if attempt == 0 => {
                    self.meta.remove(&region);
                    self.open.retain(|(key, _)| *key != region);
                    let _ = error;
                }
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }
}

struct RawRecord {
    compression: u8,
    payload: Vec<u8>,
    external: bool,
}

fn read_location(
    file: &mut Reader,
    location: Location,
    max_input: usize,
    len: u64,
) -> Result<RawRecord, String> {
    file.seek(SeekFrom::Start(location.offset))
        .map_err(|error| format!("Region record could not be seeked: {error}."))?;
    let mut header = [0u8; 5];
    file.read_exact(&mut header)
        .map_err(|error| format!("Region record could not be read: {error}."))?;
    let chunk_len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
    if chunk_len == 0 {
        return Ok(RawRecord {
            compression: 3,
            payload: Vec::new(),
            external: false,
        });
    }
    let compression = header[4];
    if compression >= 128 {
        return Ok(RawRecord {
            compression: 3,
            payload: Vec::new(),
            external: true,
        });
    }
    if chunk_len == 1 {
        return Ok(RawRecord {
            compression: 3,
            payload: Vec::new(),
            external: false,
        });
    }
    if !matches!(compression, 1..=4) {
        return Err(format!(
            "A region record uses unknown compression {compression}."
        ));
    }
    let total = 4usize
        .checked_add(chunk_len)
        .ok_or_else(|| "A region record has an oversized length.".to_string())?;
    if total > max_input {
        return Err("A region record exceeds the input limit.".to_string());
    }
    if location.offset.saturating_add(total as u64) > len {
        return Err("A region record is truncated.".to_string());
    }
    if 5 + (chunk_len - 1) > location.sectors.saturating_mul(SECTOR_BYTES) {
        return Err("A region record is larger than its allocated sectors.".to_string());
    }
    let mut payload = vec![0u8; chunk_len - 1];
    file.read_exact(&mut payload)
        .map_err(|error| format!("Region record could not be read: {error}."))?;
    Ok(RawRecord {
        compression,
        payload,
        external: false,
    })
}

fn open_meta(source: &RegionSource) -> Result<Meta, String> {
    let name = source.name();
    let mut file = source
        .open()
        .map_err(|error| format!("Region file {name} could not be opened: {error}."))?;
    let len = file
        .seek(SeekFrom::End(0))
        .and_then(|len| file.rewind().map(|()| len))
        .map_err(|error| format!("Region file {name} could not be inspected: {error}."))?;
    let mut header = [0u8; 2 * SECTOR_BYTES];
    file.read_exact(&mut header)
        .map_err(|error| format!("Region file {name} is not a readable Anvil region: {error}."))?;
    let mut entries = Vec::with_capacity(1024);
    for index in 0..1024 {
        let entry = index * 4;
        let sector = ((header[entry] as u64) << 16)
            | ((header[entry + 1] as u64) << 8)
            | header[entry + 2] as u64;
        let sectors = header[entry + 3] as usize;
        entries.push((sector >= 2 && sectors != 0).then_some(Location {
            offset: sector * SECTOR_BYTES as u64,
            sectors,
        }));
    }
    Ok(Meta {
        entries,
        external: vec![false; 1024],
        len,
    })
}

fn region_of(chunk: (i32, i32)) -> (i32, i32) {
    (chunk.0.div_euclid(32), chunk.1.div_euclid(32))
}

fn local_index(chunk: (i32, i32)) -> Option<usize> {
    let local_x = chunk.0.rem_euclid(32);
    let local_z = chunk.1.rem_euclid(32);
    (local_x < 32 && local_z < 32).then_some((local_z * 32 + local_x) as usize)
}

fn parse_region_coords(path: &PathBuf) -> Option<(i32, i32)> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let middle = name.strip_prefix("r.")?.strip_suffix(".mca")?;
    let mut parts = middle.split('.');
    let x = parts.next()?.parse::<i32>().ok()?;
    let z = parts.next()?.parse::<i32>().ok()?;
    parts.next().is_none().then_some((x, z))
}

/// Frames a chunk as an Anvil record: a big-endian length prefix, a compression byte and the
/// payload. The chunk must decompress to valid NBT within `limits`.
///
/// Workaround: nucleation keeps chunk NBT parsing private, so records go through its
/// `RegionReader`, which caps the length of a record. A chunk that only fits compressed stays
/// compressed; the others are framed uncompressed so they are inflated once.
fn reframe_record(
    compression: u8,
    payload: &[u8],
    chunk: (i32, i32),
    limits: &DecodeLimits,
) -> Result<Vec<u8>, String> {
    let max_decompressed = limits.max_decompressed_bytes;
    let mut out = Vec::new();
    let limit = max_decompressed as u64;
    let error = |error: std::io::Error| {
        format!(
            "Chunk ({}, {}) could not be decompressed: {error}.",
            chunk.0, chunk.1
        )
    };
    let read = match compression {
        1 => GzDecoder::new(payload)
            .take(limit + 1)
            .read_to_end(&mut out),
        2 => ZlibDecoder::new(payload)
            .take(limit + 1)
            .read_to_end(&mut out),
        3 => {
            if payload.len() > max_decompressed {
                return Err(format!(
                    "Chunk ({}, {}) exceeds the decompressed region limit.",
                    chunk.0, chunk.1
                ));
            }
            out.extend_from_slice(payload);
            Ok(payload.len())
        }
        4 => {
            out = crate::decode::mca::lz4_java_block_stream_decompress(payload, max_decompressed)
                .map_err(|error| {
                format!(
                    "Chunk ({}, {}) has an unreadable LZ4 record: {error}.",
                    chunk.0, chunk.1
                )
            })?;
            Ok(out.len())
        }
        _ => unreachable!("compression is validated before this call"),
    }
    .map_err(error)?;
    if read > max_decompressed {
        return Err(format!(
            "Chunk ({}, {}) exceeds the decompressed region limit.",
            chunk.0, chunk.1
        ));
    }
    validate_nbt(&out, limits)
        .map_err(|error| format!("Chunk ({}, {}) is damaged: {error}.", chunk.0, chunk.1))?;
    let recompressed;
    let (compression, payload) = if out.len() < MAX_RECORD_LENGTH {
        (3, out.as_slice())
    } else if compression == 4 {
        // nucleation does not read LZ4.
        recompressed = crate::decode::mca::zlib(&out).map_err(error)?;
        (2, recompressed.as_slice())
    } else {
        (compression, payload)
    };
    let length = u32::try_from(payload.len() + 1)
        .map_err(|_| format!("Chunk ({}, {}) is too large.", chunk.0, chunk.1))?;
    let mut record = Vec::with_capacity(5 + payload.len());
    record.extend_from_slice(&length.to_be_bytes());
    record.push(compression);
    record.extend_from_slice(payload);
    Ok(record)
}

#[cfg(test)]
pub(crate) mod fixtures {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use nucleation::formats::anvil::pack_block_states;
    use quartz_nbt::{NbtCompound, NbtList, NbtTag};
    use std::io::Write;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn temp_dir(label: &str) -> PathBuf {
        let serial = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "litematica-region-{label}-{}-{serial}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temporary directory");
        path
    }

    /// One section at y=0. `blocks` are chunk-local positions and names.
    pub(crate) fn chunk_nbt(cx: i32, cz: i32, blocks: &[([i32; 3], &str)]) -> Vec<u8> {
        chunk_with_entities(cx, cz, blocks, Vec::new())
    }

    pub(crate) fn chunk_with_entities(
        cx: i32,
        cz: i32,
        blocks: &[([i32; 3], &str)],
        entities: Vec<NbtTag>,
    ) -> Vec<u8> {
        let mut names = vec!["minecraft:air"];
        let mut cells = vec![0u16; 4096];
        for &(position, name) in blocks {
            let state = names.iter().position(|&known| known == name);
            let state = state.unwrap_or_else(|| {
                names.push(name);
                names.len() - 1
            });
            let index = (position[1] * 256 + position[2] * 16 + position[0]) as usize;
            cells[index] = state as u16;
        }
        let mut palette = NbtCompound::new();
        let states: Vec<_> = names
            .iter()
            .map(|name| NbtTag::Compound(palette_state(name)))
            .collect();
        palette.insert("palette", NbtTag::List(NbtList::from(states)));
        let packed = pack_block_states(&cells, names.len());
        palette.insert("data", NbtTag::LongArray(packed));
        let mut section = NbtCompound::new();
        section.insert("Y", 0i8);
        section.insert("block_states", NbtTag::Compound(palette));
        let mut root = NbtCompound::new();
        root.insert("DataVersion", 3700i32);
        root.insert("xPos", cx);
        root.insert("zPos", cz);
        root.insert("yPos", -4i32);
        root.insert("Status", "minecraft:full");
        root.insert(
            "sections",
            NbtTag::List(NbtList::from(vec![NbtTag::Compound(section)])),
        );
        if !entities.is_empty() {
            root.insert("block_entities", NbtTag::List(NbtList::from(entities)));
        }
        let mut bytes = Vec::new();
        quartz_nbt::io::write_nbt(
            &mut bytes,
            None,
            &root,
            quartz_nbt::io::Flavor::Uncompressed,
        )
        .expect("write chunk NBT");
        bytes
    }

    /// `name` may carry block state properties: `minecraft:id[key=value,...]`.
    fn palette_state(name: &str) -> NbtCompound {
        let mut state = NbtCompound::new();
        let (id, properties) = name
            .strip_suffix(']')
            .and_then(|name| name.split_once('['))
            .unwrap_or((name, ""));
        state.insert("Name", id.to_string());
        if !properties.is_empty() {
            let mut compound = NbtCompound::new();
            for property in properties.split(',') {
                let (key, value) = property.split_once('=').expect("key=value property");
                compound.insert(key, value.to_string());
            }
            state.insert("Properties", compound);
        }
        state
    }

    pub(crate) fn zlib(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(bytes).expect("compress chunk NBT");
        encoder.finish().expect("finish compressed chunk NBT")
    }

    pub(crate) fn zlib_record(nbt: &[u8]) -> Vec<u8> {
        let payload = zlib(nbt);
        record(2, &payload)
    }

    pub(crate) fn record(compression: u8, payload: &[u8]) -> Vec<u8> {
        let mut record = Vec::with_capacity(5 + payload.len());
        record.extend_from_slice(&(payload.len() as u32 + 1).to_be_bytes());
        record.push(compression);
        record.extend_from_slice(payload);
        record
    }

    /// Build a region image from `(absolute chunk coord, record bytes)`.
    pub(crate) fn region_bytes(chunks: &[((i32, i32), Vec<u8>)]) -> Vec<u8> {
        let mut image = vec![0u8; 2 * super::SECTOR_BYTES];
        let mut next_sector = 2u32;
        for ((cx, cz), record) in chunks {
            let index = ((cz.rem_euclid(32) * 32 + cx.rem_euclid(32)) as usize) * 4;
            let sectors = record.len().div_ceil(super::SECTOR_BYTES);
            image[index..index + 3].copy_from_slice(&next_sector.to_be_bytes()[1..4]);
            image[index + 3] = sectors as u8;
            let start = image.len();
            image.extend_from_slice(record);
            image.resize(start + sectors * super::SECTOR_BYTES, 0);
            next_sector += sectors as u32;
        }
        image
    }

    pub(crate) fn write_region(
        directory: &PathBuf,
        region: (i32, i32),
        chunks: &[((i32, i32), Vec<u8>)],
    ) -> PathBuf {
        let path = directory.join(format!("r.{}.{}.mca", region.0, region.1));
        std::fs::write(&path, region_bytes(chunks)).expect("write region file");
        path
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;

    #[test]
    fn adjacent_region_files_keep_absolute_chunk_coordinates() {
        let directory = temp_dir("adjacent");
        let west = write_region(
            &directory,
            (0, 0),
            &[(
                (31, 0),
                zlib_record(&chunk_nbt(31, 0, &[([15, 0, 0], "minecraft:stone")])),
            )],
        );
        let east = write_region(
            &directory,
            (1, 0),
            &[(
                (32, 0),
                zlib_record(&chunk_nbt(32, 0, &[([0, 0, 0], "minecraft:stone")])),
            )],
        );
        let (mut files, warnings) = RegionFiles::open(&[west, east], &Default::default());
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(files.contains((31, 0)));
        assert!(files.contains((32, 0)));
        let first = files.read_chunk((31, 0), &|| Ok(())).unwrap().unwrap();
        let second = files.read_chunk((32, 0), &|| Ok(())).unwrap().unwrap();
        assert_eq!((first.x, first.z), (31, 0));
        assert_eq!((second.x, second.z), (32, 0));
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_chunk_over_one_mebibyte_decompressed_is_read() {
        let mut nbt = chunk_nbt(0, 0, &[([0, 0, 0], "minecraft:stone")]);
        assert_eq!(nbt.pop(), Some(0), "the root compound ends the chunk");
        let padding = 2 * 1024 * 1024;
        nbt.extend_from_slice(&[7, 0, 3]);
        nbt.extend_from_slice(b"pad");
        nbt.extend_from_slice(&(padding as u32).to_be_bytes());
        nbt.resize(nbt.len() + padding + 1, 0);

        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut gzip, &nbt).unwrap();
        let gzip = gzip.finish().unwrap();
        let lz4 = crate::decode::mca::tests::frame_lz4_java_stream(&nbt, 1 << 16, 0x20);
        for (compression, payload) in [(1, gzip), (2, zlib(&nbt)), (4, lz4)] {
            let directory = temp_dir("large");
            let path = write_region(
                &directory,
                (0, 0),
                &[((0, 0), record(compression, &payload))],
            );
            let (mut files, _) = RegionFiles::open(&[path], &Default::default());
            let chunk = files
                .read_chunk((0, 0), &|| Ok(()))
                .unwrap_or_else(|error| panic!("compression {compression}: {error}"))
                .expect("the chunk is present");
            assert_eq!(chunk.sections.len(), 1, "compression {compression}");
            let _ = std::fs::remove_dir_all(directory);
        }
    }

    #[test]
    fn a_compressed_record_over_the_decompressed_limit_is_rejected() {
        let directory = temp_dir("bomb");
        let path = write_region(
            &directory,
            (0, 0),
            &[((0, 0), zlib_record(&vec![0u8; 1 << 20]))],
        );
        let limits = DecodeLimits {
            max_decompressed_bytes: 1_024,
            ..Default::default()
        };
        let (mut files, warnings) = RegionFiles::open(&[path], &limits);
        assert!(warnings.is_empty(), "{warnings:?}");
        let error = files.read_chunk((0, 0), &|| Ok(())).unwrap_err();
        assert!(error.contains("decompressed"), "{error}");
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn regions_in_memory_load_beside_files() {
        let stone = |cx| {
            let nbt = chunk_nbt(cx, 0, &[([0, 0, 0], "minecraft:stone")]);
            [((cx, 0), zlib_record(&nbt))]
        };
        let directory = temp_dir("memory");
        let file = write_region(&directory, (0, 0), &stone(0));
        let memory = RegionSource::Memory {
            region: (1, 0),
            bytes: region_bytes(&stone(32)).into(),
        };
        let truncated = RegionSource::Memory {
            region: (2, 0),
            bytes: vec![0; 100].into(),
        };
        let (mut files, warnings) =
            RegionFiles::open([file.into(), memory, truncated], &Default::default());
        assert!(warnings.is_empty(), "{warnings:?}");
        for cx in [0, 32] {
            let chunk = files.read_chunk((cx, 0), &|| Ok(())).unwrap().unwrap();
            assert_eq!((chunk.x, chunk.z), (cx, 0));
        }
        assert!(!files.contains((33, 0)));
        assert!(!files.contains((64, 0)));
        let warnings = files.take_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("r.2.0.mca"), "{warnings:?}");
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_region_file_without_coordinates_is_skipped_with_a_warning() {
        let directory = temp_dir("unnamed");
        let good = write_region(
            &directory,
            (0, 0),
            &[(
                (0, 0),
                zlib_record(&chunk_nbt(0, 0, &[([0, 0, 0], "minecraft:stone")])),
            )],
        );
        let unnamed = directory.join("world.mca");
        std::fs::copy(&good, &unnamed).unwrap();
        let (files, warnings) = RegionFiles::open(&[good, unnamed], &Default::default());
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(!files.is_empty());
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_corrupt_peer_is_reported_and_the_readable_region_still_loads() {
        let directory = temp_dir("corrupt");
        let good = write_region(
            &directory,
            (0, 0),
            &[(
                (0, 0),
                zlib_record(&chunk_nbt(0, 0, &[([0, 0, 0], "minecraft:stone")])),
            )],
        );
        let broken = directory.join("r.-1.0.mca");
        std::fs::write(&broken, b"not a region file").unwrap();
        let (mut files, warnings) = RegionFiles::open(&[good, broken], &Default::default());
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(files.read_chunk((0, 0), &|| Ok(())).unwrap().is_some());
        assert!(!files.contains((-32, 0)));
        let warnings = files.take_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
    }

    #[test]
    fn an_lz4_framed_record_is_transcoded() {
        let directory = temp_dir("lz4");
        let nbt = chunk_nbt(0, 0, &[([0, 0, 0], "minecraft:stone")]);
        let payload = lz4_stream(&nbt);
        let path = write_region(&directory, (0, 0), &[((0, 0), record(4, &payload))]);
        let (mut files, warnings) = RegionFiles::open(&[path], &Default::default());
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(
            files.read_chunk((0, 0), &|| Ok(())).unwrap().is_some(),
            "the LZ4 record decodes through the transcoder"
        );
    }

    fn lz4_stream(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in payload.chunks(1 << 16) {
            let compressed = lz4_flex::block::compress(chunk);
            out.extend_from_slice(b"LZ4Block");
            out.push(0x20);
            out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&compressed);
        }
        out
    }
}
