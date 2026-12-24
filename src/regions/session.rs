//! Incremental region sessions over a set of Anvil region files.

use std::collections::{HashMap, HashSet, VecDeque};

use nucleation::formats::anvil::ChunkData;
use nucleation::formats::limits::DecodeLimits;
use nucleation::meshing::{MeshConfig, ResourcePackSource};
use schematic_mesher::{BlockPosition, BoundingBox, InputBlock};

use crate::batch::BatchPacker;
use crate::meshing::EntityInstance;
use crate::{DecodeFailure, MeshBatch, PreviewInfo, PreviewOptions, Texture};

use super::atlas::PackAtlas;
use super::chunk::{self, DecodedChunk, SessionPalette};
use super::mesh::{self, MeshChunkView};
use super::records::{RegionFiles, RegionSource};

type ChunkCoord = (i32, i32, i32);
type SourceChunk = (i32, i32);

/// Decoded columns are an independent cache: a re-request re-decodes.
const COLUMN_CACHE: usize = 64;

/// Session construction options. `preview.chunk_size` selects the mesh grid.
#[derive(Clone, Debug)]
pub struct RegionSessionOptions {
    pub preview: PreviewOptions,
    pub limits: DecodeLimits,
}

/// One step of a region session.
pub enum RegionStep {
    Batch(MeshBatch),
    Empty(ChunkCoord),
    Idle,
}

struct MeshEntry {
    bytes: usize,
    triangles: u64,
    parts: u32,
    block_count: i64,
    block_entity_count: i64,
    texture_count: u32,
    geometry: Option<([f32; 3], [f32; 3])>,
    /// Occupied cell layers, independent of whether a mesh was emitted.
    layers: Option<(i32, i32)>,
}

/// A streaming preview over a set of Anvil regions, read from `r.<x>.<z>.mca` files or
/// from memory; see [`RegionSource`].
pub struct RegionSession<'a> {
    pack: &'a ResourcePackSource,
    records: RegionFiles,
    palette: SessionPalette,
    atlas: PackAtlas,
    config: MeshConfig,
    chunk_size: i32,
    independent_columns: bool,
    thread_count: usize,
    /// `None` marks absent, unreadable or external source columns.
    loaded: HashMap<SourceChunk, Option<DecodedChunk>>,
    /// Bounded cache of decoded columns, oldest first.
    column_lru: VecDeque<SourceChunk>,
    column_bytes: usize,
    mesh: HashMap<ChunkCoord, MeshEntry>,
    mesh_bytes: usize,
    /// Greedy texture pixels are session-level and never released.
    texture_bytes: usize,
    /// Uploaded atlas pixels stay counted for the session's lifetime.
    atlas_bytes: usize,
    queue: VecDeque<ChunkCoord>,
    queued: HashSet<ChunkCoord>,
    /// Columns needed by queued targets; the LRU may not evict them.
    queued_columns: HashMap<SourceChunk, usize>,
    resident_order: Vec<ChunkCoord>,
    warnings: Vec<String>,
    atlas_texture: Option<Texture>,
    packer: BatchPacker,
    atlas_only: Vec<bool>,
    wet: Vec<crate::meshing::builder::Wet>,
    plain: Vec<bool>,
    block_count: i64,
    block_entity_count: i64,
    triangle_count: u64,
    part_count: u32,
    texture_count: u32,
    bounds: Option<([f32; 3], [f32; 3])>,
}

impl<'a> RegionSession<'a> {
    pub fn open(
        regions: impl IntoIterator<Item = impl Into<RegionSource>>,
        pack: &'a ResourcePackSource,
        mut atlas: PackAtlas,
        options: RegionSessionOptions,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, DecodeFailure> {
        options.preview.validate().map_err(DecodeFailure::Format)?;
        options
            .limits
            .validate()
            .map_err(|error| DecodeFailure::Format(error.to_string()))?;
        let chunk_size = options
            .preview
            .chunk_size
            .ok_or_else(|| DecodeFailure::Format("Region previews require chunking.".into()))?
            as i32;
        current().map_err(DecodeFailure::Format)?;
        let (records, warnings) = RegionFiles::open(regions, &options.limits);
        if records.is_empty() {
            return Err(DecodeFailure::Format(format!(
                "No region files could be read. {}",
                warnings.join(" ")
            )));
        }
        // The atlas pixels leave once to the host; batches never carry them.
        let atlas_texture = atlas.take_texture();
        let atlas_bytes = atlas_texture
            .as_ref()
            .map_or(0, |texture| texture.pixels.len());
        let packer = BatchPacker::new(None, 0, 0, f32::INFINITY);
        Ok(Self {
            pack,
            records,
            palette: SessionPalette::new(),
            atlas,
            config: crate::mesh_config(),
            chunk_size,
            independent_columns: false,
            thread_count: usize::from(options.preview.thread_count.unwrap_or(1)),
            loaded: HashMap::new(),
            column_lru: VecDeque::new(),
            column_bytes: 0,
            mesh: HashMap::new(),
            mesh_bytes: 0,
            texture_bytes: 0,
            atlas_bytes,
            queue: VecDeque::new(),
            queued: HashSet::new(),
            queued_columns: HashMap::new(),
            resident_order: Vec::new(),
            warnings,
            atlas_texture,
            packer,
            atlas_only: Vec::new(),
            wet: Vec::new(),
            plain: Vec::new(),
            block_count: 0,
            block_entity_count: 0,
            triangle_count: 0,
            part_count: 0,
            texture_count: 0,
            bounds: None,
        })
    }

    /// Inclusive block layers in the central Anvil column band.
    pub const COLUMN_LAYERS: (i32, i32) = (-64, 319);

    /// One request at `(x, 0, z)` meshes all [`Self::COLUMN_LAYERS`] in one
    /// batch. `chunk_size` controls only the horizontal footprint. Adjacent
    /// Y coordinates select equally tall bands for extended worlds.
    /// Solid cut faces stay closed while fluids join across column edges.
    pub fn open_columns(
        regions: impl IntoIterator<Item = impl Into<RegionSource>>,
        pack: &'a ResourcePackSource,
        atlas: PackAtlas,
        options: RegionSessionOptions,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, DecodeFailure> {
        let mut session = Self::open(regions, pack, atlas, options, current)?;
        session.independent_columns = true;
        Ok(session)
    }

    fn mesh_bounds(&self, (x, y, z): ChunkCoord) -> ([i64; 3], [i64; 3]) {
        let size = i64::from(self.chunk_size);
        let (bottom, height) = if self.independent_columns {
            let (low, high) = Self::COLUMN_LAYERS;
            (i64::from(low), i64::from(high - low + 1))
        } else {
            (0, size)
        };
        let min = [
            i64::from(x) * size,
            bottom + i64::from(y) * height,
            i64::from(z) * size,
        ];
        (min, [min[0] + size, min[1] + height, min[2] + size])
    }

    /// Replaces the pending queue with `chunks` in the given order. Resident
    /// chunks are skipped; everything no longer wanted is cancelled.
    pub fn set_requests(&mut self, chunks: &[(i32, i32, i32)]) {
        self.queue.clear();
        self.queued.clear();
        self.queued_columns.clear();
        for &chunk in chunks {
            if self.mesh.contains_key(&chunk) || !self.queued.insert(chunk) {
                continue;
            }
            let (min, max) = self.mesh_bounds(chunk);
            for column in required_columns(min, max) {
                *self.queued_columns.entry(column).or_insert(0) += 1;
            }
            self.queue.push_back(chunk);
        }
    }

    pub fn step(
        &mut self,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<RegionStep, String> {
        current()?;
        let Some(coord) = self.queue.pop_front() else {
            return Ok(RegionStep::Idle);
        };
        self.queued.remove(&coord);
        let (mesh_min, mesh_max) = self.mesh_bounds(coord);
        let required = required_columns(mesh_min, mesh_max);
        for column in &required {
            if let Some(count) = self.queued_columns.get_mut(column) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.queued_columns.remove(column);
                }
            }
        }
        let missing: Vec<SourceChunk> = required
            .iter()
            .copied()
            .filter(|chunk| !self.loaded.contains_key(chunk))
            .collect();
        self.load_columns(&missing, current)?;
        current()?;

        let Gathered {
            blocks,
            context,
            entities,
            block_entities,
        } = gather(
            required
                .iter()
                .filter_map(|source| match self.loaded.get(source) {
                    Some(Some(decoded)) => Some((*source, decoded)),
                    _ => None,
                }),
            mesh_min,
            mesh_max,
        )?;
        for &source in &required {
            self.touch_column(source);
        }
        self.trim_columns();
        if blocks.is_empty() && entities.is_empty() {
            self.store_empty(coord, 0, block_entities, None);
            return Ok(RegionStep::Empty(coord));
        }
        self.ensure_palette_vectors();
        let context_blocks: Vec<(BlockPosition, &InputBlock)> = context
            .iter()
            .map(|&(position, index)| {
                self.palette
                    .blocks
                    .get(index as usize)
                    .map(|block| (position, block))
                    .ok_or_else(|| "A source chunk has an invalid palette index.".to_string())
            })
            .collect::<Result<_, _>>()?;

        let bounds = BoundingBox::new(
            mesh_min.map(|value| value as f32),
            mesh_max.map(|value| value as f32),
        );
        let view = MeshChunkView {
            palette: &self.palette.blocks,
            atlas_only: &self.atlas_only,
            wet: &self.wet,
            plain: &self.plain,
            blocks: &blocks,
            context: &context_blocks,
            entities: &entities,
            bounds,
            coord,
            column_cuts: self.independent_columns,
        };
        let mesh_result = mesh::mesh_chunk(self.pack, &self.atlas, &self.config, view);

        let layers =
            blocks
                .iter()
                .map(|(position, _)| position.y)
                .fold(None, |range, y| match range {
                    None => Some((y, y)),
                    Some((low, high)) => Some((low.min(y), high.max(y))),
                });
        let mesh = match mesh_result {
            Ok(mesh) => mesh,
            Err(error) => {
                self.warnings.push(format!(
                    "Chunk ({}, {}, {}) could not be meshed and is empty: {error}",
                    coord.0, coord.1, coord.2
                ));
                self.store_empty(coord, blocks.len() as i64, block_entities, layers);
                return Ok(RegionStep::Empty(coord));
            }
        };
        current()?;
        if mesh.is_empty() {
            self.store_empty(coord, blocks.len() as i64, block_entities, layers);
            return Ok(RegionStep::Empty(coord));
        }

        let next_blocks = self
            .block_count
            .checked_add(blocks.len() as i64)
            .ok_or("Block count exceeds i64.")?;
        let next_entities = self
            .block_entity_count
            .checked_add(block_entities)
            .ok_or("Block entity count exceeds i64.")?;
        self.packer.set_source_counts(next_blocks, next_entities);
        let batch = match self.packer.pack_prepared(mesh) {
            Ok(batch) => batch,
            Err(error) => {
                self.warnings.push(format!(
                    "Chunk ({}, {}, {}) could not be packed and is empty: {error}",
                    coord.0, coord.1, coord.2
                ));
                self.store_empty(coord, blocks.len() as i64, block_entities, layers);
                return Ok(RegionStep::Empty(coord));
            }
        };
        // Greedy texture pixels are session-level: counted once, never released.
        let texture_bytes: usize = batch
            .textures
            .iter()
            .map(|texture| texture.pixels.len())
            .sum();
        self.texture_bytes = self.texture_bytes.saturating_add(texture_bytes);
        let entry = MeshEntry {
            bytes: batch.geometry.len()
                + batch.parts.len() * std::mem::size_of::<crate::MeshPart>(),
            triangles: batch.info.triangle_count,
            parts: batch.info.part_count,
            block_count: blocks.len() as i64,
            block_entity_count: block_entities,
            texture_count: batch.info.texture_count,
            geometry: Some((batch.info.min, batch.info.max)),
            layers,
        };
        self.block_count = next_blocks;
        self.block_entity_count = next_entities;
        self.mesh_bytes = self.mesh_bytes.saturating_add(entry.bytes);
        self.triangle_count = self.triangle_count.saturating_add(entry.triangles);
        self.part_count = self.part_count.saturating_add(entry.parts);
        self.texture_count = self.texture_count.max(entry.texture_count);
        if let Some((min, max)) = entry.geometry {
            self.bounds = Some(match self.bounds {
                None => (min, max),
                Some((current_min, current_max)) => {
                    (min_each(current_min, min), max_each(current_max, max))
                }
            });
        }
        self.insert_resident(coord);
        self.mesh.insert(coord, entry);
        Ok(RegionStep::Batch(batch))
    }

    pub fn release(&mut self, chunks: &[(i32, i32, i32)]) {
        if chunks.is_empty() {
            return;
        }
        let removed: HashSet<ChunkCoord> = chunks.iter().copied().collect();
        for chunk in &removed {
            let Some(entry) = self.mesh.remove(chunk) else {
                continue;
            };
            self.mesh_bytes = self.mesh_bytes.saturating_sub(entry.bytes);
            self.block_count = self.block_count.saturating_sub(entry.block_count);
            self.block_entity_count = self
                .block_entity_count
                .saturating_sub(entry.block_entity_count);
            self.triangle_count = self.triangle_count.saturating_sub(entry.triangles);
            self.part_count = self.part_count.saturating_sub(entry.parts);
        }
        for coord in &removed {
            if self.queued.remove(coord) {
                let (mesh_min, mesh_max) = self.mesh_bounds(*coord);
                for column in required_columns(mesh_min, mesh_max) {
                    if let Some(count) = self.queued_columns.get_mut(&column) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            self.queued_columns.remove(&column);
                        }
                    }
                }
            }
        }
        self.resident_order.retain(|chunk| !removed.contains(chunk));
        self.queue.retain(|chunk| !removed.contains(chunk));
        self.recompute_bounds();
        if self.part_count == 0 {
            self.texture_count = 0;
        }
    }

    pub fn is_resident(&self, chunk: (i32, i32, i32)) -> bool {
        self.mesh.contains_key(&chunk)
    }

    /// Bytes reclaimed by releasing this coordinate, excluding shared textures and columns.
    pub fn geometry_bytes(&self, chunk: (i32, i32, i32)) -> usize {
        self.mesh.get(&chunk).map_or(0, |entry| entry.bytes)
    }

    pub fn take_atlas(&mut self) -> Option<Texture> {
        self.atlas_texture.take()
    }

    pub fn resident(&self) -> &[(i32, i32, i32)] {
        &self.resident_order
    }

    /// Resident bytes: decoded columns, mesh batches, greedy textures and the
    /// uploaded atlas, all maintained incrementally.
    pub fn resident_bytes(&self) -> usize {
        self.column_bytes
            .saturating_add(self.mesh_bytes)
            .saturating_add(self.texture_bytes)
            .saturating_add(self.atlas_bytes)
    }

    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        self.bounds
    }

    /// Occupied cell layers of resident chunks, including enclosed terrain
    /// that produced no geometry.
    pub fn layer_range(&self) -> Option<(i32, i32)> {
        self.mesh
            .values()
            .filter_map(|entry| entry.layers)
            .fold(None, |range, (low, high)| match range {
                None => Some((low, high)),
                Some((current_low, current_high)) => {
                    Some((current_low.min(low), current_high.max(high)))
                }
            })
    }

    pub fn info(&self) -> PreviewInfo {
        let (min, max) = self.bounds.unwrap_or(([0.0; 3], [0.0; 3]));
        PreviewInfo {
            block_count: self.block_count,
            block_entity_count: self.block_entity_count,
            triangle_count: self.triangle_count,
            part_count: self.part_count,
            texture_count: if self.part_count == 0 {
                0
            } else {
                self.texture_count.max(1)
            },
            min,
            max,
        }
    }

    pub fn take_warnings(&mut self) -> Vec<String> {
        let mut warnings = std::mem::take(&mut self.warnings);
        warnings.extend(self.records.take_warnings());
        warnings
    }

    fn load_columns(
        &mut self,
        missing: &[SourceChunk],
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        if missing.is_empty() {
            return Ok(());
        }
        let raw = self.records.read_records(missing, current);
        current()?;
        let parsed = parse_records(raw, self.thread_count, current)?;
        for (chunk, result) in parsed {
            let entry = match result {
                Ok(Some(data)) => match chunk::decode_chunk(&data, &mut self.palette) {
                    Ok(decoded) => Some(decoded),
                    Err(error) => {
                        self.warnings.push(format!(
                            "Chunk ({}, {}) could not be decoded and is empty: {error}",
                            chunk.0, chunk.1
                        ));
                        None
                    }
                },
                Ok(None) => {
                    if let Some(notice) = record_notice(&mut self.records, chunk) {
                        self.warnings.push(notice);
                    }
                    None
                }
                Err(error) => {
                    self.warnings.push(format!(
                        "Chunk ({}, {}) could not be read and is empty: {error}",
                        chunk.0, chunk.1
                    ));
                    None
                }
            };
            let bytes = entry.as_ref().map_or(0, |decoded| decoded.bytes);
            self.column_bytes = self.column_bytes.saturating_add(bytes);
            self.loaded.insert(chunk, entry);
            self.touch_column(chunk);
        }
        Ok(())
    }

    fn ensure_palette_vectors(&mut self) {
        let known = self.atlas_only.len();
        if self.palette.blocks.len() <= known {
            return;
        }
        let added = self.palette.blocks.len() - known;
        match mesh::atlas_only_and_wet(self.pack, &self.palette.blocks[known..]) {
            Ok((atlas_only, wet)) => {
                self.atlas_only.extend(atlas_only);
                self.wet.extend(wet);
            }
            Err(error) => {
                self.warnings.push(format!(
                    "New region block states could not be classified: {error}"
                ));
                self.atlas_only.extend(std::iter::repeat_n(true, added));
                self.wet
                    .extend((0..added).map(|_| crate::meshing::builder::Wet::Dry));
            }
        }
        let plain: Vec<bool> = self.palette.blocks[known..]
            .iter()
            .map(mesh::is_plain)
            .collect();
        self.plain.extend(plain);
    }

    fn touch_column(&mut self, chunk: SourceChunk) {
        self.column_lru.retain(|&queued| queued != chunk);
        self.column_lru.push_back(chunk);
    }

    /// Drop the least recently used decoded columns past the cache cap.
    fn trim_columns(&mut self) {
        while self.column_lru.len() > COLUMN_CACHE {
            let Some(index) = self
                .column_lru
                .iter()
                .position(|column| !self.queued_columns.contains_key(column))
            else {
                break;
            };
            let Some(oldest) = self.column_lru.remove(index) else {
                break;
            };
            if let Some(Some(decoded)) = self.loaded.remove(&oldest) {
                self.column_bytes = self.column_bytes.saturating_sub(decoded.bytes);
            }
        }
    }

    fn store_empty(
        &mut self,
        coord: ChunkCoord,
        block_count: i64,
        block_entity_count: i64,
        layers: Option<(i32, i32)>,
    ) {
        self.insert_resident(coord);
        self.block_count = self.block_count.saturating_add(block_count);
        self.block_entity_count = self.block_entity_count.saturating_add(block_entity_count);
        self.mesh.insert(
            coord,
            MeshEntry {
                bytes: 0,
                triangles: 0,
                parts: 0,
                block_count,
                block_entity_count,
                texture_count: 0,
                geometry: None,
                layers,
            },
        );
    }

    fn insert_resident(&mut self, coord: ChunkCoord) {
        match self.resident_order.binary_search(&coord) {
            Ok(_) => {}
            Err(index) => self.resident_order.insert(index, coord),
        }
    }

    fn recompute_bounds(&mut self) {
        let mut bounds: Option<([f32; 3], [f32; 3])> = None;
        for entry in self.mesh.values() {
            let Some((min, max)) = entry.geometry else {
                continue;
            };
            bounds = Some(match bounds {
                None => (min, max),
                Some((current_min, current_max)) => {
                    (min_each(current_min, min), max_each(current_max, max))
                }
            });
        }
        self.bounds = bounds;
    }
}

/// The blocks, halo context, entities and block-entity count of one mesh chunk.
struct Gathered {
    blocks: Vec<(BlockPosition, u32)>,
    /// Halo positions with their session palette index.
    context: Vec<(BlockPosition, u32)>,
    entities: Vec<EntityInstance>,
    block_entities: i64,
}

/// Collect only the sections intersecting the mesh bounds plus one halo block.
fn gather<'a>(
    columns: impl Iterator<Item = (SourceChunk, &'a DecodedChunk)>,
    mesh_min: [i64; 3],
    mesh_max: [i64; 3],
) -> Result<Gathered, String> {
    let context_min = expand_min(mesh_min);
    let context_max = expand_max(mesh_max);
    let mut blocks = Vec::new();
    let mut context = Vec::new();
    let mut entities = Vec::new();
    let mut block_entities = 0i64;
    for (source, decoded) in columns {
        block_entities = block_entities
            .checked_add(
                decoded
                    .block_entities
                    .iter()
                    .filter(|position| inside(**position, mesh_min, mesh_max))
                    .count() as i64,
            )
            .ok_or("Block entity count exceeds i64.")?;
        let origin_x = i64::from(source.0) * 16;
        let origin_z = i64::from(source.1) * 16;
        let overlap = |axis: usize, origin: i64| {
            (context_min[axis] - origin).clamp(0, 16)..(context_max[axis] - origin).clamp(0, 16)
        };
        let xs = overlap(0, origin_x);
        let zs = overlap(2, origin_z);
        for (&section_y, cells) in &decoded.sections {
            let base_y = i64::from(section_y) * 16;
            for y in overlap(1, base_y) {
                for z in zs.clone() {
                    let row = (y * 16 + z) * 16;
                    for x in xs.clone() {
                        let index = cells[(row + x) as usize];
                        if index == chunk::AIR_INDEX {
                            continue;
                        }
                        let position = BlockPosition::new(
                            (origin_x + x) as i32,
                            (base_y + y) as i32,
                            (origin_z + z) as i32,
                        );
                        let index = u32::from(index);
                        if inside(position, mesh_min, mesh_max) {
                            blocks.push((position, index));
                        }
                        context.push((position, index));
                    }
                }
            }
        }
        for entity in &decoded.entities {
            if inside(entity.cell, mesh_min, mesh_max) {
                entities.push(*entity);
            }
        }
    }
    blocks.sort_unstable_by_key(|(position, _)| (position.y, position.z, position.x));
    entities.sort_unstable_by_key(|entity| (entity.cell.y, entity.cell.z, entity.cell.x));
    Ok(Gathered {
        blocks,
        context,
        entities,
        block_entities,
    })
}

fn parse_records(
    raw: Vec<(SourceChunk, Result<Option<Vec<u8>>, String>)>,
    threads: usize,
    current: &impl Fn() -> Result<(), String>,
) -> Result<Vec<(SourceChunk, Result<Option<ChunkData>, String>)>, String> {
    let mut parsed = Vec::with_capacity(raw.len());
    if threads > 1 {
        crate::parallel::ordered(
            raw.into_iter().map(Ok),
            threads,
            false,
            |(chunk, result), _| Ok((chunk, parse_raw(chunk, result))),
            |entry| {
                parsed.push(entry);
                Ok(())
            },
            current,
        )?;
    } else {
        for (chunk, result) in raw {
            parsed.push((chunk, parse_raw(chunk, result)));
        }
    }
    Ok(parsed)
}

fn parse_raw(
    chunk: SourceChunk,
    result: Result<Option<Vec<u8>>, String>,
) -> Result<Option<ChunkData>, String> {
    match result {
        Ok(Some(record)) => chunk::parse_record(record, region_of(chunk), chunk),
        Ok(None) => Ok(None),
        Err(error) => Err(error),
    }
}

fn region_of(chunk: SourceChunk) -> SourceChunk {
    (chunk.0.div_euclid(32), chunk.1.div_euclid(32))
}

fn record_notice(records: &mut RegionFiles, chunk: SourceChunk) -> Option<String> {
    if records.is_external(chunk) {
        Some(format!(
            "Chunk ({}, {}) is stored in the external c.{}.{}.mcc file and is not shown.",
            chunk.0, chunk.1, chunk.0, chunk.1
        ))
    } else if records.contains(chunk) {
        Some(format!(
            "Chunk ({}, {}) has an empty record and is not shown.",
            chunk.0, chunk.1
        ))
    } else {
        None
    }
}

fn required_columns(min: [i64; 3], max: [i64; 3]) -> Vec<SourceChunk> {
    let (min, max) = (expand_min(min), expand_max(max));
    let first_x = (min[0].div_euclid(16)) as i32;
    let last_x = ((max[0] - 1).div_euclid(16)) as i32;
    let first_z = (min[2].div_euclid(16)) as i32;
    let last_z = ((max[2] - 1).div_euclid(16)) as i32;
    (first_x..=last_x)
        .flat_map(|x| (first_z..=last_z).map(move |z| (x, z)))
        .collect()
}

fn expand_min(min: [i64; 3]) -> [i64; 3] {
    min.map(|value| value - 1)
}

fn expand_max(max: [i64; 3]) -> [i64; 3] {
    max.map(|value| value + 1)
}

fn inside(position: BlockPosition, min: [i64; 3], max: [i64; 3]) -> bool {
    let value = [
        i64::from(position.x),
        i64::from(position.y),
        i64::from(position.z),
    ];
    (0..3).all(|axis| value[axis] >= min[axis] && value[axis] < max[axis])
}

fn min_each(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| left[axis].min(right[axis]))
}

fn max_each(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| left[axis].max(right[axis]))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use nucleation::BlockState;
    use quartz_nbt::{NbtCompound, NbtList, NbtTag};

    use super::*;
    use crate::regions::chunk::SECTION_CELLS;
    use crate::regions::records::fixtures::*;

    fn pack() -> Option<ResourcePackSource> {
        let pack = ResourcePackSource::builtin_procedural();
        (pack.pack().texture_count() > 0).then_some(pack)
    }

    fn atlas(pack: &ResourcePackSource) -> PackAtlas {
        PackAtlas::build_for_states(pack, &[BlockState::new("minecraft:stone")], 2_048)
            .expect("stone atlas")
    }

    fn sign_atlas(pack: &ResourcePackSource) -> PackAtlas {
        PackAtlas::build_for_states(pack, &[BlockState::new("minecraft:oak_sign")], 2_048)
            .expect("sign atlas")
    }

    /// One standalone sign at the chunk origin whose front board carries
    /// `text`. Board messages are JSON components, as Anvil stores them.
    fn sign_chunk(cx: i32, cz: i32, text: &str) -> Vec<u8> {
        let mut board = NbtCompound::new();
        let messages: Vec<NbtTag> = [text, "", "", ""]
            .into_iter()
            .map(|line| NbtTag::String(format!("{{\"text\":{line:?}}}")))
            .collect();
        board.insert("messages", NbtTag::List(NbtList::from(messages)));
        board.insert("color", "black".to_owned());
        board.insert("has_glowing_text", 0i8);
        let mut entity = NbtCompound::new();
        entity.insert("id", "minecraft:sign".to_owned());
        entity.insert("x", cx * 16);
        entity.insert("y", 0i32);
        entity.insert("z", cz * 16);
        entity.insert("front_text", NbtTag::Compound(board));

        let sign = "minecraft:oak_sign";
        zlib_record(&chunk_with_entities(
            cx,
            cz,
            &[([0, 0, 0], sign)],
            vec![NbtTag::Compound(entity)],
        ))
    }

    fn options(chunk_size: u16) -> RegionSessionOptions {
        RegionSessionOptions {
            preview: PreviewOptions {
                chunk_size: Some(chunk_size),
                ..PreviewOptions::default()
            },
            limits: DecodeLimits::default(),
        }
    }

    /// One stone block at the chunk origin, plus one decoded section of bytes.
    fn stone_chunk(cx: i32, cz: i32) -> Vec<u8> {
        zlib_record(&chunk_nbt(cx, cz, &[([0, 0, 0], "minecraft:stone")]))
    }

    fn entry_bytes(geometry: usize, parts: usize) -> usize {
        geometry + parts * std::mem::size_of::<crate::MeshPart>()
    }

    #[test]
    fn one_column_step_and_release_cover_bedrock_through_build_height() {
        let Some(pack) = pack() else { return };
        let directory = temp_dir("column-height");
        let path = write_region(&directory, (0, 0), &[((0, 0), stone_chunk(0, 0))]);
        let mut session =
            RegionSession::open_columns(&[path], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap();
        session.load_columns(&[(0, 0)], &|| Ok(())).unwrap();
        let decoded = session.loaded.get_mut(&(0, 0)).unwrap().as_mut().unwrap();
        let stone = decoded.sections[&0][0];
        for (section, cell) in [(-4, 0), (19, SECTION_CELLS - 1)] {
            let mut cells = Box::new([chunk::AIR_INDEX; SECTION_CELLS]);
            cells[cell] = stone;
            decoded.sections.insert(section, cells);
        }
        let column = (0, 0, 0);
        session.set_requests(&[column]);
        let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
            panic!("missing column");
        };
        assert_eq!(batch.info.block_count, 3);
        assert_eq!((batch.info.min[1], batch.info.max[1]), (-64.5, 319.5));
        assert_eq!(session.layer_range(), Some((-64, 319)));
        assert_eq!(session.pending(), 0);
        session.release(&[column]);
        assert_eq!(session.layer_range(), None);
        assert_eq!(session.info().triangle_count, 0);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn standalone_columns_keep_the_cut_face_against_an_unloaded_neighbour() {
        let Some(pack) = pack() else { return };
        let directory = temp_dir("column-cut");
        let edge = zlib_record(&chunk_nbt(0, 0, &[([15, 0, 0], "minecraft:stone")]));
        let path = write_region(
            &directory,
            (0, 0),
            &[((0, 0), edge), ((1, 0), stone_chunk(1, 0))],
        );
        let mut session =
            RegionSession::open_columns(&[path], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap();
        session.set_requests(&[(0, 0, 0), (1, 0, 0)]);
        for x in 0..2 {
            let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
                panic!("missing column {x}");
            };
            assert_eq!(batch.info.triangle_count, 12);
            let before = session.resident_bytes();
            let bytes = session.geometry_bytes((x, 0, 0));
            session.release(&[(x, 0, 0)]);
            assert_eq!(before - session.resident_bytes(), bytes);
        }
        let _ = std::fs::remove_dir_all(directory);
    }

    /// Meshes column (0, 0) with `edge` beside `neighbour` in column (1, 0).
    fn edge_batch(
        columns: bool,
        edge: &[([i32; 3], &str)],
        neighbour: &[([i32; 3], &str)],
        name: &str,
    ) -> crate::MeshBatch {
        let pack = pack().unwrap();
        let directory = temp_dir(name);
        let path = write_region(
            &directory,
            (0, 0),
            &[
                ((0, 0), zlib_record(&chunk_nbt(0, 0, edge))),
                ((1, 0), zlib_record(&chunk_nbt(1, 0, neighbour))),
            ],
        );
        let open = if columns {
            RegionSession::open_columns
        } else {
            RegionSession::open
        };
        let mut session = open(&[path], &pack, atlas(&pack), options(16), &|| Ok(())).unwrap();
        session.set_requests(&[(0, 0, 0)]);
        let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
            panic!("missing column");
        };
        let _ = std::fs::remove_dir_all(directory);
        batch
    }

    #[test]
    fn column_edges_keep_ambient_occlusion_from_the_neighbour_column() {
        if pack().is_none() {
            return;
        }
        let top_colors = |batch: &crate::MeshBatch| {
            let stride = batch.vertex_stride as usize;
            let mut colors: Vec<u8> = batch
                .parts
                .iter()
                .flat_map(|part| {
                    (0..part.vertex_count as usize).map(move |v| part.vertex_offset + v * stride)
                })
                .filter(|&vertex| batch.geometry[vertex + stride - 7] == 127)
                .map(|vertex| batch.geometry[vertex + stride - 4])
                .collect();
            colors.sort_unstable();
            colors
        };
        let edge = [([15, 0, 0], "minecraft:stone")];
        let step = [([0, 1, 0], "minecraft:stone")];
        let regions = top_colors(&edge_batch(false, &edge, &step, "ao-region"));
        let columns = top_colors(&edge_batch(true, &edge, &step, "ao-columns"));
        assert!(regions[0] < 255, "the neighbour column shades the edge");
        assert_eq!(columns, regions);
    }

    #[test]
    fn waterlogged_neighbours_do_not_cull_column_cut_faces() {
        if pack().is_none() {
            return;
        }
        let leaves = "minecraft:oak_leaves[distance=1,persistent=true,waterlogged=false]";
        let edge = [([15, 0, 0], leaves)];
        let wet = [(
            [0, 0, 0],
            "minecraft:oak_leaves[distance=1,persistent=true,waterlogged=true]",
        )];
        let dry = [([0, 0, 0], leaves)];
        let wet = edge_batch(true, &edge, &wet, "waterlogged-cut");
        let dry = edge_batch(true, &edge, &dry, "dry-cut");
        assert_eq!(wet.info.triangle_count, dry.info.triangle_count);
        assert!(dry.info.triangle_count >= 12, "the +X leaf face is kept");
    }

    #[test]
    fn neighbouring_water_columns_tag_their_shared_cut_walls() {
        let Some(pack) = pack() else { return };
        let directory = temp_dir("water-cut");
        let water = "minecraft:water";
        let path = write_region(
            &directory,
            (0, 0),
            &[
                (
                    (0, 0),
                    zlib_record(&chunk_nbt(0, 0, &[([15, 0, 0], water)])),
                ),
                ((1, 0), zlib_record(&chunk_nbt(1, 0, &[([0, 0, 0], water)]))),
                ((2, 0), zlib_record(&chunk_nbt(2, 0, &[([0, 0, 0], water)]))),
            ],
        );
        let mut session =
            RegionSession::open_columns(&[path], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap();
        session.set_requests(&[(0, 0, 0), (1, 0, 0), (2, 0, 0)]);
        let mut batches = Vec::new();
        for _ in 0..3 {
            let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
                panic!("missing water");
            };
            batches.push(batch);
        }
        let tagged = |batch: &crate::MeshBatch, side: crate::CutSide| {
            batch.parts.iter().any(|part| {
                part.cut_side == side
                    && part.cut_group == crate::CutGroup::Water
                    && part.liquid == Some(crate::Liquid::Water)
                    && part.alpha_mode == 2
                    && part.vertex_count > 0
            })
        };
        assert!(tagged(&batches[0], crate::CutSide::PosX));
        assert!(tagged(&batches[1], crate::CutSide::NegX));
        assert_eq!(
            batches[0].info.triangle_count,
            batches[1].info.triangle_count
        );
        assert_eq!(
            batches[0].info.triangle_count,
            batches[2].info.triangle_count
        );
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn translucent_column_cuts_keep_one_tagged_quad_per_cell() {
        let Some(pack) = pack() else { return };
        let directory = temp_dir("translucent-cut-tags");
        let glass = "minecraft:white_stained_glass";
        let cells = [
            ([15, 0, 2], glass),
            ([15, 0, 3], glass),
            ([15, 0, 4], glass),
            ([15, 0, 5], glass),
        ];
        let path = write_region(
            &directory,
            (0, 0),
            &[
                ((0, 0), zlib_record(&chunk_nbt(0, 0, &cells))),
                (
                    (1, 0),
                    zlib_record(&chunk_nbt(
                        1,
                        0,
                        &[
                            ([0, 0, 2], glass),
                            ([0, 0, 3], glass),
                            ([0, 0, 4], glass),
                            ([0, 0, 5], glass),
                        ],
                    )),
                ),
            ],
        );
        let mut session =
            RegionSession::open_columns(&[path], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap();
        session.set_requests(&[(0, 0, 0)]);
        let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
            panic!("missing glass column");
        };
        let cut: Vec<_> = batch
            .parts
            .iter()
            .filter(|part| {
                part.cut_side == crate::CutSide::PosX
                    && part.cut_group == crate::CutGroup::StainedGlass
            })
            .collect();
        assert!(!cut.is_empty());
        assert!(cut.iter().all(|part| part.alpha_mode == 2));
        assert_eq!(cut.iter().map(|part| part.vertex_count).sum::<u32>(), 16);
        assert_eq!(cut.iter().map(|part| part.index_count).sum::<u32>(), 24);
        for part in &batch.parts {
            if part.cut_side != crate::CutSide::None {
                assert_eq!(part.vertex_count % 4, 0);
                assert_eq!(part.index_count, part.vertex_count / 4 * 6);
            }
        }
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn lava_cut_against_lava_stays_opaque_like_an_exposed_wall() {
        if pack().is_none() {
            return;
        }
        let edge = [([15, 0, 2], "minecraft:lava")];
        let exposed = edge_batch(true, &edge, &[([0, 0, 2], "minecraft:stone")], "lava-stone");
        let joined = edge_batch(true, &edge, &[([0, 0, 2], "minecraft:lava")], "lava-lava");
        assert_eq!(joined.info.triangle_count, exposed.info.triangle_count);
        assert!(
            joined
                .parts
                .iter()
                .all(|part| { part.alpha_mode == 0 && part.liquid == Some(crate::Liquid::Lava) })
        );
    }

    #[test]
    fn water_column_cut_against_solid_keeps_its_water_group() {
        let Some(pack) = pack() else { return };
        let directory = temp_dir("water-cut-group");
        let path = write_region(
            &directory,
            (0, 0),
            &[
                (
                    (0, 0),
                    zlib_record(&chunk_nbt(0, 0, &[([15, 0, 2], "minecraft:water")])),
                ),
                (
                    (1, 0),
                    zlib_record(&chunk_nbt(
                        1,
                        0,
                        &[
                            ([0, 0, 2], "minecraft:stone"),
                            ([0, 1, 2], "minecraft:stone"),
                        ],
                    )),
                ),
            ],
        );
        let mut session =
            RegionSession::open_columns(&[path], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap();
        session.set_requests(&[(0, 0, 0)]);
        let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
            panic!("missing water column");
        };
        let cut: Vec<_> = batch
            .parts
            .iter()
            .filter(|part| {
                part.cut_side == crate::CutSide::PosX && part.cut_group == crate::CutGroup::Water
            })
            .collect();
        assert!(!cut.is_empty());
        assert!(cut.iter().all(|part| part.alpha_mode == 2));
        for part in &cut {
            assert_eq!(part.vertex_count % 4, 0);
            assert_eq!(part.index_count, part.vertex_count / 4 * 6);
        }
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn water_wall_against_water_neighbour_keeps_a_tagged_cut() {
        let Some(pack) = pack() else { return };
        let directory = temp_dir("water-water-cut");
        let water = "minecraft:water";
        let path = write_region(
            &directory,
            (0, 0),
            &[
                (
                    (0, 0),
                    zlib_record(&chunk_nbt(0, 0, &[([15, 0, 2], water)])),
                ),
                ((1, 0), zlib_record(&chunk_nbt(1, 0, &[([0, 0, 2], water)]))),
            ],
        );
        let mut session =
            RegionSession::open_columns(&[path], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap();
        session.set_requests(&[(0, 0, 0)]);
        let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
            panic!("missing water column");
        };
        let cut: Vec<_> = batch
            .parts
            .iter()
            .filter(|part| {
                part.cut_side == crate::CutSide::PosX && part.cut_group == crate::CutGroup::Water
            })
            .collect();
        assert_eq!(cut.len(), 1, "one water cut part on +X");
        assert_eq!(cut[0].alpha_mode, 2);
        assert_eq!(cut[0].vertex_count, 8, "front and back side quads");
        assert_eq!(cut[0].index_count, 12);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn request_yields_batch_empty_and_idle_and_release_keeps_columns() {
        let Some(pack) = pack() else {
            return;
        };
        let directory = temp_dir("session");
        let path = write_region(&directory, (0, 0), &[((0, 0), stone_chunk(0, 0))]);
        let pack_atlas = atlas(&pack);
        let atlas_pixels = pack_atlas.pixels_len();
        let mut session = RegionSession::open(
            std::slice::from_ref(&path),
            &pack,
            pack_atlas,
            options(16),
            &|| Ok(()),
        )
        .unwrap();
        assert!(session.take_atlas().is_some());
        assert!(session.take_atlas().is_none());
        assert_eq!(session.resident_bytes(), atlas_pixels);
        session.set_requests(&[(0, 0, 0), (0, 0, 1)]);
        assert_eq!(session.pending(), 2);
        let batch = match session.step(&|| Ok(())).unwrap() {
            RegionStep::Batch(batch) => batch,
            _ => panic!("the occupied mesh chunk should produce a batch"),
        };
        assert_eq!(batch.chunk_coord, Some((0, 0, 0)));
        assert!(batch.index_count > 0);
        assert_eq!(session.resident().len(), 1);
        assert_eq!(session.resident()[0], (0, 0, 0));
        match session.step(&|| Ok(())).unwrap() {
            RegionStep::Empty(chunk) => assert_eq!(chunk, (0, 0, 1)),
            _ => panic!("expected an empty chunk"),
        }
        assert!(matches!(
            session.step(&|| Ok(())).unwrap(),
            RegionStep::Idle
        ));

        let resident = session.resident_bytes();
        assert!(resident > atlas_pixels);
        session.release(&[(0, 0, 0), (0, 0, 1)]);
        assert!(session.resident().is_empty());
        // Batches are gone; the decoded column stays in the bounded cache.
        assert!(session.resident_bytes() < resident);
        assert!(session.resident_bytes() > atlas_pixels);
        session.set_requests(&[(0, 0, 0)]);
        assert_eq!(session.pending(), 1);
        assert!(matches!(
            session.step(&|| Ok(())).unwrap(),
            RegionStep::Batch(_)
        ));
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn resident_bytes_count_columns_batches_textures_and_atlas_once() {
        let Some(pack) = pack() else {
            return;
        };
        let directory = temp_dir("session-bytes");
        let path = write_region(
            &directory,
            (0, 0),
            &[((0, 0), stone_chunk(0, 0)), ((1, 0), stone_chunk(1, 0))],
        );
        let pack_atlas = atlas(&pack);
        let atlas_pixels = pack_atlas.pixels_len();
        let mut session = RegionSession::open(
            std::slice::from_ref(&path),
            &pack,
            pack_atlas,
            options(16),
            &|| Ok(()),
        )
        .unwrap();
        let column_bytes = SECTION_CELLS * 2 + 64;
        // Both source chunks sit in the first chunk's halo, so both decode now.
        let columns = 2 * column_bytes;
        session.set_requests(&[(0, 0, 0)]);
        let first = match session.step(&|| Ok(())).unwrap() {
            RegionStep::Batch(batch) => batch,
            _ => panic!("expected the first batch"),
        };
        let first_bytes = entry_bytes(first.geometry.len(), first.parts.len());
        let texture_bytes: usize = first
            .textures
            .iter()
            .map(|texture| texture.pixels.len())
            .sum();
        assert!(texture_bytes > 0, "stone must publish a greedy texture");
        assert_eq!(
            session.resident_bytes(),
            atlas_pixels + columns + first_bytes + texture_bytes
        );

        session.set_requests(&[(1, 0, 0)]);
        let second = match session.step(&|| Ok(())).unwrap() {
            RegionStep::Batch(batch) => batch,
            _ => panic!("expected the second batch"),
        };
        assert!(
            second.textures.is_empty(),
            "a shared greedy texture is published once"
        );
        let second_bytes = entry_bytes(second.geometry.len(), second.parts.len());
        assert_eq!(
            session.resident_bytes(),
            atlas_pixels + columns + first_bytes + second_bytes + texture_bytes
        );

        session.release(&[(0, 0, 0), (1, 0, 0)]);
        assert_eq!(
            session.resident_bytes(),
            atlas_pixels + columns + texture_bytes
        );
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_chunk_with_an_impossible_length_is_skipped_and_the_world_stays_open() {
        let Some(pack) = pack() else {
            return;
        };
        for (tag, item) in [(7, None), (9, Some(10)), (11, None), (12, None)] {
            for length in [-1i32, i32::MAX] {
                let mut nbt = chunk_nbt(0, 0, &[([0, 0, 0], "minecraft:stone")]);
                nbt.pop();
                nbt.extend([tag, 0, 1, b'x']);
                nbt.extend(item);
                nbt.extend(length.to_be_bytes());
                nbt.push(0);
                let region = RegionSource::Memory {
                    region: (0, 0),
                    bytes: region_bytes(&[
                        ((0, 0), zlib_record(&nbt)),
                        ((1, 0), stone_chunk(1, 0)),
                    ])
                    .into(),
                };
                let mut session =
                    RegionSession::open([region], &pack, atlas(&pack), options(16), &|| Ok(()))
                        .unwrap();
                session.set_requests(&[(0, 0, 0), (1, 0, 0)]);
                let steps = [(); 2].map(|()| session.step(&|| Ok(())).unwrap());
                assert!(
                    matches!(steps, [RegionStep::Empty(_), RegionStep::Batch(_)]),
                    "tag {tag}, length {length}"
                );
                let warnings = session.take_warnings();
                assert_eq!(warnings.len(), 1, "{warnings:?}");
                assert!(warnings[0].starts_with("Chunk (0, 0) could not be read and is empty"));
            }
        }
    }

    #[test]
    fn the_column_cache_is_bounded_and_a_re_request_re_decodes() {
        let Some(pack) = pack() else {
            return;
        };
        let directory = temp_dir("session-cache");
        let mut groups: HashMap<SourceChunk, Vec<((i32, i32), Vec<u8>)>> = HashMap::new();
        for x in -1..=8 {
            for z in -1..=8 {
                let record = zlib_record(&chunk_nbt(x, z, &[]));
                groups
                    .entry(region_of((x, z)))
                    .or_default()
                    .push(((x, z), record));
            }
        }
        let paths: Vec<PathBuf> = groups
            .iter()
            .map(|(&region, chunks)| write_region(&directory, region, chunks))
            .collect();
        let pack_atlas = atlas(&pack);
        let atlas_pixels = pack_atlas.pixels_len();
        let mut session =
            RegionSession::open(&paths, &pack, pack_atlas, options(128), &|| Ok(())).unwrap();
        session.set_requests(&[(0, 0, 0)]);
        assert!(matches!(
            session.step(&|| Ok(())).unwrap(),
            RegionStep::Empty(_)
        ));
        assert_eq!(session.loaded.len(), COLUMN_CACHE);
        let cached = session.resident_bytes();
        assert!(cached > atlas_pixels);
        session.release(&[(0, 0, 0)]);
        // Releasing a mesh chunk frees no decoded column; only the cap does.
        assert_eq!(session.loaded.len(), COLUMN_CACHE);
        assert_eq!(session.resident_bytes(), cached);
        session.set_requests(&[(0, 0, 0)]);
        assert!(matches!(
            session.step(&|| Ok(())).unwrap(),
            RegionStep::Empty(_)
        ));
        assert!(session.take_warnings().is_empty());
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn section_gather_matches_the_decoded_blocks_within_bounds() {
        let mut palette = SessionPalette::new();
        let stone = palette
            .index_of(crate::meshing::block_state_to_input_block(
                &BlockState::new("minecraft:stone"),
            ))
            .unwrap();
        let stone = u16::try_from(stone).unwrap();
        let mut sections = HashMap::new();
        let mut first = Box::new([0u16; SECTION_CELLS]);
        first[0] = stone;
        first[255] = stone;
        sections.insert(0, first);
        let mut second = Box::new([0u16; SECTION_CELLS]);
        second[0] = stone;
        sections.insert(1, second);
        let mut outside = Box::new([0u16; SECTION_CELLS]);
        outside[0] = stone;
        sections.insert(-1, outside);
        let decoded = DecodedChunk {
            sections,
            entities: Vec::new(),
            block_entities: Vec::new(),
            bytes: 0,
        };

        let gathered =
            gather(std::iter::once(((0, 0), &decoded)), [0, 0, 0], [16, 16, 16]).unwrap();
        assert_eq!(
            gathered
                .blocks
                .iter()
                .map(|(position, index)| ((position.x, position.y, position.z), *index))
                .collect::<Vec<_>>(),
            vec![
                ((0, 0, 0), u32::from(stone)),
                ((15, 0, 15), u32::from(stone))
            ]
        );
        // Section 1 sits past the mesh but inside the halo; section -1 is out.
        let context: Vec<_> = gathered
            .context
            .iter()
            .map(|(position, _)| (position.x, position.y, position.z))
            .collect();
        assert!(context.contains(&(0, 16, 0)));
        assert!(context.contains(&(0, 0, 0)));
        assert!(!context.contains(&(0, -16, 0)));
        assert!(gathered.entities.is_empty());
        assert_eq!(gathered.block_entities, 0);
    }

    #[test]
    fn files_without_region_names_are_reported_and_skipped() {
        let directory = temp_dir("session-names");
        let path = write_region(&directory, (0, 0), &[((0, 0), stone_chunk(0, 0))]);
        let unnamed = directory.join("world.mca");
        std::fs::copy(&path, &unnamed).unwrap();
        let Some(pack) = pack() else {
            return;
        };
        let mut session =
            RegionSession::open(&[path, unnamed], &pack, atlas(&pack), options(16), &|| {
                Ok(())
            })
            .unwrap();
        let warnings = session.take_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("r.<x>.<z>.mca"));
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn a_unicode_font_page_is_published_once_and_reused_after_release() {
        let pack = crate::meshing::tests::test_pack();
        let directory = temp_dir("session-font-page");
        // Both boards draw different characters from U+0400..U+04FF.
        let path = write_region(
            &directory,
            (0, 0),
            &[
                ((0, 0), sign_chunk(0, 0, "\u{0410}\u{0411}")),
                ((1, 0), sign_chunk(1, 0, "\u{0412}\u{0413}")),
            ],
        );
        let mut session = RegionSession::open(
            std::slice::from_ref(&path),
            &pack,
            sign_atlas(&pack),
            options(16),
            &|| Ok(()),
        )
        .unwrap();
        session.take_atlas();
        session.set_requests(&[(0, 0, 0), (1, 0, 0)]);

        let first = match session.step(&|| Ok(())).unwrap() {
            RegionStep::Batch(batch) => batch,
            _ => panic!("missing first sign batch: {:?}", session.take_warnings()),
        };
        assert_eq!(first.chunk_coord, Some((0, 0, 0)));
        assert_eq!(
            first.textures.len(),
            1,
            "the first sign chunk publishes its Unicode page"
        );
        let page = &first.textures[0];
        assert_eq!((page.width, page.height), (256, 256));
        assert_eq!(page.pixels.len(), 256 * 256 * 4);
        assert!(!page.repeat, "a Unicode page is clamped, not repeated");

        let second = match session.step(&|| Ok(())).unwrap() {
            RegionStep::Batch(batch) => batch,
            _ => panic!("the second sign chunk should produce a batch"),
        };
        assert_eq!(second.chunk_coord, Some((1, 0, 0)));
        assert!(
            second
                .parts
                .iter()
                .any(|part| part.texture_index == page.index && part.alpha_mode == 1)
        );
        assert!(
            second.textures.is_empty(),
            "different signs on the same Unicode page must reuse the published texture"
        );
        assert!(matches!(
            session.step(&|| Ok(())).unwrap(),
            RegionStep::Idle
        ));

        session.release(&[(0, 0, 0), (1, 0, 0)]);
        assert!(session.resident().is_empty());
        // A re-request after release must not republish the session texture.
        session.set_requests(&[(1, 0, 0), (0, 0, 0)]);
        for chunk in [(1, 0, 0), (0, 0, 0)] {
            let batch = match session.step(&|| Ok(())).unwrap() {
                RegionStep::Batch(batch) => batch,
                _ => panic!("chunk {chunk:?} should produce a batch"),
            };
            assert_eq!(batch.chunk_coord, Some(chunk));
            assert!(
                batch
                    .parts
                    .iter()
                    .any(|part| part.texture_index == page.index && part.alpha_mode == 1)
            );
            assert!(
                batch.textures.is_empty(),
                "chunk {chunk:?} reused the session texture after release"
            );
        }
        let _ = std::fs::remove_dir_all(directory);
    }
}
