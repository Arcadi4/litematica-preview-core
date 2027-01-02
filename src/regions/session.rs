//! Incremental region sessions over a set of Anvil region files.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::Arc;

use nucleation::formats::anvil::ChunkData;
use nucleation::formats::limits::DecodeLimits;
use nucleation::meshing::{MeshConfig, ResourcePackSource};
use schematic_mesher::{BlockPosition, BoundingBox, InputBlock};

use crate::batch::BatchPacker;
use crate::meshing::{EntityInstance, builder, light};
use crate::{DecodeFailure, MeshBatch, PreviewInfo, PreviewOptions, ShaderRules, Texture};

use super::atlas::PackAtlas;
use super::chunk::{self, DecodedChunk, SessionPalette};
use super::mesh::{self, MeshChunkView, SessionShading};
use super::records::{RegionFiles, RegionSource};

type ChunkCoord = (i32, i32, i32);
type SourceChunk = (i32, i32);

/// Decoded columns are an independent cache: a re-request re-decodes.
const COLUMN_CACHE: usize = 64;

/// Session construction options. `preview.chunk_size` selects the mesh grid.
#[derive(Clone)]
pub struct RegionSessionOptions {
    pub preview: PreviewOptions,
    pub limits: DecodeLimits,
    /// Include hidden top faces for ceiling cuts in [`RegionSession::open_columns`].
    /// Batches with `rules` have [`MeshBatch::shaded_caps`] instead of `caps`.
    pub caps: bool,
    /// Mesh for a shader pack. Every batch then has
    /// [`SHADER_VERTEX_STRIDE`](crate::SHADER_VERTEX_STRIDE) vertices and
    /// samples only the atlas and font pages.
    pub rules: Option<Arc<dyn ShaderRules>>,
}

impl fmt::Debug for RegionSessionOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            preview,
            limits,
            caps,
            rules,
        } = self;
        formatter
            .debug_struct("RegionSessionOptions")
            .field("preview", preview)
            .field("limits", limits)
            .field("caps", caps)
            .field("rules", &rules.is_some())
            .finish()
    }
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
    caps: bool,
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
    wet: Vec<builder::Wet>,
    plain: Vec<bool>,
    /// Present when the session has shader rules.
    shading: Option<SessionShading>,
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
        let mut config = crate::mesh_config();
        config.greedy_meshing &= options.rules.is_none();
        Ok(Self {
            pack,
            records,
            palette: SessionPalette::new(),
            atlas,
            config,
            chunk_size,
            independent_columns: false,
            caps: options.caps,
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
            shading: options.rules.map(SessionShading::new),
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

    /// Replaces the regions that later steps read, for another part of the same
    /// world. Resident meshes, pending requests and texture indices stay valid.
    ///
    /// Meshing a chunk also reads the columns around it, so `regions` must hold
    /// those records too. Decoded columns stay cached: blocks must not differ
    /// from the regions replaced. Columns that had no readable record are
    /// looked up again.
    pub fn set_regions(&mut self, regions: impl IntoIterator<Item = impl Into<RegionSource>>) {
        self.records.replace(regions);
        self.loaded.retain(|_, column| column.is_some());
        self.column_lru
            .retain(|column| self.loaded.contains_key(column));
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
        } = gather(decoded_columns(&self.loaded, &required), mesh_min, mesh_max)?;
        let drawn = !(blocks.is_empty() && entities.is_empty());
        let light = if drawn {
            self.ensure_palette_vectors()?;
            // Trimming may drop the columns this reads.
            self.shading.as_ref().map(|shading| {
                for source in &required {
                    if let Some(Some(decoded)) = self.loaded.get_mut(source) {
                        let added = decoded.cache_sky(|state| shading.cell(state));
                        self.column_bytes = self.column_bytes.saturating_add(added);
                    }
                }
                let columns = decoded_columns(&self.loaded, &required);
                shading.light(columns, &self.loaded, &blocks, &entities)
            })
        } else {
            None
        };
        for &source in &required {
            self.touch_column(source);
        }
        self.trim_columns();
        if !drawn {
            self.store_empty(coord, 0, block_entities, None);
            return Ok(RegionStep::Empty(coord));
        }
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
        let shading = self
            .shading
            .as_ref()
            .zip(light.as_ref())
            .map(|(shading, light)| shading.with_light(light));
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
            caps: self.caps,
            shading: shading.as_ref(),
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
        let batch = match self.packer.pack_prepared(mesh, Some(self.pack.pack())) {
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
                + std::mem::size_of_val(batch.parts.as_slice())
                + std::mem::size_of_val(batch.caps.as_slice())
                + batch
                    .shaded_caps
                    .as_ref()
                    .map_or(0, |caps| caps.byte_length()),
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
        if self.bounds.is_none() {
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
            texture_count: if self.bounds.is_none() {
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
            let bytes = entry.as_ref().map_or(0, DecodedChunk::bytes);
            if let Some(Some(old)) = self.loaded.insert(chunk, entry) {
                self.column_bytes = self.column_bytes.saturating_sub(old.bytes());
            }
            self.column_bytes = self.column_bytes.saturating_add(bytes);
            self.touch_column(chunk);
        }
        Ok(())
    }

    /// Classify the palette states added since the last call.
    fn ensure_palette_vectors(&mut self) -> Result<(), String> {
        let known = self.wet.len();
        let added = &self.palette.blocks[known..];
        if added.is_empty() {
            return Ok(());
        }
        if let Some(shading) = &mut self.shading {
            let wet: Vec<_> = added.iter().map(builder::wet).collect();
            let warnings = shading.extend(self.pack, &self.atlas, &self.config, added, &wet)?;
            self.warnings.extend(warnings);
            self.wet.extend(wet);
            // Only greedy meshing reads these.
            self.atlas_only.resize(known + added.len(), false);
        } else {
            match mesh::atlas_only_and_wet(self.pack, added) {
                Ok((atlas_only, wet)) => {
                    self.atlas_only.extend(atlas_only);
                    self.wet.extend(wet);
                }
                Err(error) => {
                    self.warnings.push(format!(
                        "New region block states could not be classified: {error}"
                    ));
                    self.atlas_only
                        .extend(std::iter::repeat_n(true, added.len()));
                    self.wet.extend(added.iter().map(|_| builder::Wet::Dry));
                }
            }
        }
        self.plain.extend(added.iter().map(mesh::is_plain));
        Ok(())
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
                self.column_bytes = self.column_bytes.saturating_sub(decoded.bytes());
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

impl light::Sky for HashMap<SourceChunk, Option<DecodedChunk>> {
    fn heights(&self, tile: SourceChunk) -> Option<&light::SkyTile> {
        self.get(&tile)?.as_ref()?.sky.as_deref()
    }
}

/// The columns of `wanted` that hold any data.
fn decoded_columns<'a>(
    loaded: &'a HashMap<SourceChunk, Option<DecodedChunk>>,
    wanted: &'a [SourceChunk],
) -> impl Iterator<Item = (SourceChunk, &'a DecodedChunk)> {
    wanted
        .iter()
        .filter_map(move |source| Some((*source, loaded.get(source)?.as_ref()?)))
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
        decoded
            .cells_in(source, context_min, context_max)
            .for_each(|(position, index)| {
                if inside(position, mesh_min, mesh_max) {
                    blocks.push((position, index));
                }
                context.push((position, index));
            });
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

// Shader light reads this far around a mesh chunk.
const _: () = assert!(light::REACH <= 16);

/// The source columns under a mesh chunk and its one-block halo. Mesh chunks
/// span whole source columns, so these include every column within 16 blocks.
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
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;

    use nucleation::{BlockState, UniversalSchematic};
    use quartz_nbt::{NbtCompound, NbtList, NbtTag};

    use super::*;
    use crate::regions::chunk::SECTION_CELLS;
    use crate::regions::records::fixtures::*;
    use crate::{BlockRule, CutGroup, CutSide, DecodedSchematic, MeshStream};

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
            caps: false,
            rules: None,
        }
    }

    /// One stone block at the chunk origin, plus one decoded section of bytes.
    fn stone_chunk(cx: i32, cz: i32) -> Vec<u8> {
        zlib_record(&chunk_nbt(cx, cz, &[([0, 0, 0], "minecraft:stone")]))
    }

    fn entry_bytes(geometry: usize, parts: usize) -> usize {
        geometry + parts * std::mem::size_of::<crate::MeshPart>()
    }

    fn column<'a>(
        pack: &'a ResourcePackSource,
        blocks: &[([i32; 3], &str)],
        caps: bool,
    ) -> RegionSession<'a> {
        let record = zlib_record(&chunk_nbt(0, 0, blocks));
        let source = RegionSource::Memory {
            region: (0, 0),
            bytes: region_bytes(&[((0, 0), record)]).into(),
        };
        let options = RegionSessionOptions {
            caps,
            ..options(16)
        };
        let mut session =
            RegionSession::open_columns([source], pack, atlas(pack), options, &|| Ok(())).unwrap();
        session.set_requests(&[(0, 0, 0)]);
        session
    }

    fn column_batch(session: &mut RegionSession<'_>) -> MeshBatch {
        let RegionStep::Batch(batch) = session.step(&|| Ok(())).unwrap() else {
            panic!("missing batch: {:?}", session.take_warnings());
        };
        batch
    }

    fn assert_cap_ranges(batch: &MeshBatch) {
        let mut ranges = batch.caps.iter().peekable();
        for (index, part) in batch.parts.iter().enumerate() {
            assert_eq!(part.cap, index >= batch.info.part_count as usize);
            if !part.cap {
                continue;
            }
            let mut first = 0;
            let mut previous = None;
            while let Some(range) = ranges.next_if(|range| range.part == index) {
                assert!(previous.is_none_or(|layer| layer < range.layer));
                previous = Some(range.layer);
                assert_eq!(range.first_index, first);
                assert!(range.index_count > 0 && range.index_count % 6 == 0);
                first += range.index_count;
                for i in range.first_index..first {
                    let offset = part.index_offset + i as usize * part.index_size as usize;
                    let bytes = &batch.geometry[offset..offset + part.index_size as usize];
                    let vertex = if part.index_size == 2 {
                        u16::from_le_bytes(bytes.try_into().unwrap()) as usize
                    } else {
                        u32::from_le_bytes(bytes.try_into().unwrap()) as usize
                    };
                    assert_eq!(vertex / 4, i as usize / 6);
                    let v = part.vertex_offset + vertex * batch.vertex_stride as usize;
                    let y = u16::from_le_bytes(batch.geometry[v + 2..v + 4].try_into().unwrap());
                    let y = batch.origin[1] + batch.extent[1] * f32::from(y) / 65535.0;
                    assert!((y - (range.layer as f32 + 0.5)).abs() < 0.004);
                    assert_eq!(&batch.geometry[v + 16..v + 19], &[0, 127, 0]);
                }
            }
            assert_eq!(first, part.index_count);
        }
        assert!(ranges.next().is_none());
    }

    #[test]
    fn stone_stack_adds_only_the_hidden_top_without_changing_ordinary_geometry() {
        let pack = crate::meshing::tests::test_pack();
        let blocks = [
            ([4, 1, 4], "minecraft:stone"),
            ([4, 2, 4], "minecraft:stone"),
        ];
        let plain = column_batch(&mut column(&pack, &blocks, false));
        let cut = column_batch(&mut column(&pack, &blocks, true));
        assert!(plain.caps.is_empty() && plain.parts.iter().all(|p| !p.cap));
        assert_eq!(cut.caps.len(), 1);
        assert_eq!((cut.caps[0].layer, cut.caps[0].index_count), (1, 6));
        assert_cap_ranges(&cut);
        assert_eq!(plain.vertex_count, cut.vertex_count);
        assert_eq!(plain.index_count, cut.index_count);
        assert_eq!(plain.info.triangle_count, cut.info.triangle_count);
        assert_eq!(plain.info.part_count, cut.info.part_count);
        assert_eq!((plain.origin, plain.extent), (cut.origin, cut.extent));
        fn vertices(batch: &MeshBatch) -> Vec<(u32, &[u8])> {
            let mut quads = Vec::new();
            for part in batch.parts.iter().filter(|p| !p.cap) {
                let bytes = &batch.geometry[part.vertex_offset..part.index_offset];
                for quad in bytes.chunks_exact(4 * batch.vertex_stride as usize) {
                    quads.push((part.texture_index, quad));
                }
            }
            quads.sort_unstable();
            quads
        }
        assert_eq!(vertices(&plain), vertices(&cut));
    }

    #[test]
    fn solid_and_flooded_columns_merge_every_hidden_layer_including_enclosed_cells() {
        use crate::Liquid;
        use schematic_mesher::resource_pack::TextureData;

        let mut pack = crate::meshing::tests::test_pack();
        let first = [20, 90, 180, 255].repeat(8 * 8);
        for name in ["water", "lava"] {
            let pixels = [first.as_slice(), &[0; 8 * 8 * 4]].concat();
            pack.pack_mut().add_texture(
                "minecraft",
                &format!("block/{name}_still"),
                TextureData::new(8, 16, pixels),
            );
        }
        for (name, liquid) in [
            ("minecraft:stone", None),
            ("minecraft:water", Some(Liquid::Water)),
            ("minecraft:lava", Some(Liquid::Lava)),
        ] {
            let mut blocks = Vec::new();
            for y in 0..3 {
                for z in 0..16 {
                    for x in 0..16 {
                        blocks.push(([x, y, z], name));
                    }
                }
            }
            let mut session = column(&pack, &blocks, true);
            let batch = column_batch(&mut session);
            assert_cap_ranges(&batch);
            assert_eq!(batch.caps.len(), 2);
            let cap = &batch.parts[batch.caps[0].part];
            assert_eq!(cap.liquid, liquid);
            assert_eq!(cap.min, [-0.5, 0.5, -0.5]);
            assert_eq!(cap.max, [15.5, 1.5, 15.5]);
            for (y, range) in batch.caps.iter().enumerate() {
                assert_eq!(range.part, batch.caps[0].part);
                assert_eq!((range.layer, range.index_count), (y as i32, 6));
            }
            let texture = batch
                .textures
                .iter()
                .find(|t| t.index == cap.texture_index)
                .unwrap();
            assert!(texture.repeat);
            if liquid.is_some() {
                assert_eq!((texture.width, texture.height), (8, 8));
                assert_eq!(texture.pixels, first);
                let water = liquid == Some(Liquid::Water);
                assert_eq!(cap.alpha_mode, if water { 2 } else { 0 });
                assert_eq!(
                    batch.geometry[cap.vertex_offset + 23],
                    if water { 204 } else { 255 }
                );
            }
            let bytes = batch.geometry.len()
                + std::mem::size_of_val(batch.parts.as_slice())
                + std::mem::size_of_val(batch.caps.as_slice());
            assert_eq!(session.geometry_bytes((0, 0, 0)), bytes);
            let before = session.resident_bytes();
            session.release(&[(0, 0, 0)]);
            assert_eq!(before - session.resident_bytes(), bytes);
            session.set_requests(&[(0, 0, 0)]);
            assert!(column_batch(&mut session).textures.is_empty());
        }
    }

    #[test]
    fn underwater_plants_hold_the_water_around_them() {
        use crate::Liquid;

        let pack = crate::meshing::tests::test_pack();
        let water = |plant: &str| {
            let blocks = ["minecraft:water", plant, "minecraft:water"];
            let blocks: Vec<_> = (0..).map(|y| [4, y, 4]).zip(blocks).collect();
            let mut session = column(&pack, &blocks, true);
            let batch = column_batch(&mut session);
            let part = |cap| {
                let parts = batch.parts.iter().filter(move |part| part.cap == cap);
                parts
                    .filter(|part| part.liquid == Some(Liquid::Water))
                    .map(|part| part.index_count)
                    .sum::<u32>()
            };
            (part(false), part(true))
        };
        let open = water("minecraft:water");
        assert_eq!(open.1, 12);
        for plant in [
            "kelp",
            "kelp_plant",
            "seagrass",
            "tall_seagrass",
            "bubble_column",
        ] {
            assert_eq!(water(&format!("minecraft:{plant}")), open, "{plant}");
        }
    }

    #[test]
    fn a_liquid_walled_in_by_solid_blocks_surfaces_only_at_its_own_cut() {
        use crate::Liquid;

        let pack = crate::meshing::tests::test_pack();
        for (name, liquid) in [
            ("minecraft:water", Liquid::Water),
            ("minecraft:lava", Liquid::Lava),
        ] {
            let mut blocks = vec![([4, 1, 4], name)];
            for [x, y, z] in [
                [3, 1, 4],
                [5, 1, 4],
                [4, 0, 4],
                [4, 2, 4],
                [4, 1, 3],
                [4, 1, 5],
            ] {
                blocks.push(([x, y, z], "minecraft:stone"));
            }
            let surfaces = |blocks: &[_]| {
                let mut session = column(&pack, blocks, true);
                let batch = column_batch(&mut session);
                assert_cap_ranges(&batch);
                let ordinary = batch
                    .parts
                    .iter()
                    .any(|part| !part.cap && part.liquid == Some(liquid));
                let caps: Vec<_> = batch
                    .caps
                    .iter()
                    .filter(|range| batch.parts[range.part].liquid == Some(liquid))
                    .map(|range| (range.layer, range.index_count))
                    .collect();
                (ordinary, caps)
            };
            assert_eq!(surfaces(&blocks), (false, vec![(1, 6)]), "{name}");
            if liquid == Liquid::Water {
                for (host, caps) in [
                    ("minecraft:stone[waterlogged=true]", vec![]),
                    ("minecraft:oak_leaves[waterlogged=true]", vec![(1, 6)]),
                    ("minecraft:packed_ice[waterlogged=true]", vec![(1, 6)]),
                ] {
                    blocks[0].1 = host;
                    assert_eq!(surfaces(&blocks), (false, caps), "{host}");
                }
                blocks[0].1 = name;
            }
            blocks.pop();
            assert_eq!(
                surfaces(&blocks),
                (true, Vec::new()),
                "{name} seen from a side"
            );
        }
    }

    #[test]
    fn a_cut_draws_water_before_glass_and_dry_caps_last() {
        use crate::Liquid;

        let pack = crate::meshing::tests::test_pack();
        let blocks = [
            ([4, 0, 4], "minecraft:water"),
            ([4, 1, 4], "minecraft:water"),
            ([6, 0, 4], "minecraft:glass"),
            ([8, 0, 4], "minecraft:white_stained_glass"),
            ([8, 1, 4], "minecraft:white_stained_glass"),
        ];
        let mut session = column(&pack, &blocks, true);
        let batch = column_batch(&mut session);
        assert_cap_ranges(&batch);
        let order = |ceiling| -> Vec<_> {
            batch
                .draws(ceiling)
                .filter(|(part, _)| part.alpha_mode == 2)
                .map(|(part, indices)| (part.cap, part.liquid, indices.len()))
                .collect()
        };
        let ordinary = order(None);
        assert!(ordinary.iter().all(|draw| !draw.0));
        let dry = ordinary.iter().position(|draw| draw.1.is_none()).unwrap();
        assert!(dry > 0 && ordinary[dry..].iter().all(|draw| draw.1.is_none()));
        let cut = order(Some(0));
        assert_eq!(cut[0], (true, Some(Liquid::Water), 6));
        assert_eq!(cut[1..=ordinary.len()], ordinary);
        assert_eq!(cut[ordinary.len() + 1..], [(true, None, 6)]);
        assert_eq!(order(Some(1)), ordinary);
    }

    #[test]
    fn high_water_does_not_stand_in_for_the_covered_slab_it_floods() {
        use crate::Liquid;

        let mut pack = crate::meshing::tests::test_pack();
        let resources = pack.pack_mut();
        let models = resources.models.get_mut("minecraft").unwrap();
        let mut slab = models["block/packed_ice"].clone();
        slab.elements[0].from[1] = 8.0;
        for face in slab.elements[0].faces.values_mut() {
            face.texture = "block/stone".into();
        }
        models.insert("block/packed_ice".into(), slab);
        let slab = "minecraft:packed_ice[waterlogged=true]";
        let mut blocks = vec![([4, 0, 4], slab), ([4, 1, 4], "minecraft:stone")];
        for x in [3, 5] {
            for y in 0..2 {
                blocks.push(([x, y, 4], "minecraft:water"));
            }
        }
        let mut session = column(&pack, &blocks, true);
        let batch = column_batch(&mut session);
        assert_cap_ranges(&batch);
        let lifted = batch.parts.iter().any(|part| {
            let bytes = &batch.geometry[part.vertex_offset..part.index_offset];
            part.liquid == Some(Liquid::Water)
                && !part.cap
                && bytes.chunks_exact(4 * 24).any(|quad| {
                    quad.chunks_exact(24).all(|vertex| {
                        let at = |axis: usize| {
                            let value = [vertex[axis * 2], vertex[axis * 2 + 1]];
                            batch.origin[axis]
                                + batch.extent[axis] * f32::from(u16::from_le_bytes(value))
                                    / 65535.0
                        };
                        (at(0) - 4.0).abs() < 0.51 && (at(1) - 0.5).abs() < 0.001
                    })
                })
        });
        assert!(lifted, "the neighbours lift the flooded cell's surface");
        let dry: Vec<_> = batch
            .caps
            .iter()
            .filter(|range| batch.parts[range.part].liquid.is_none())
            .map(|range| (range.layer, range.index_count))
            .collect();
        assert_eq!(dry, [(0, 6)]);
    }

    #[test]
    fn a_covered_upper_slab_with_no_other_faces_still_returns_a_batch() {
        use schematic_mesher::Direction;

        let mut pack = crate::meshing::tests::test_pack();
        let model = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let slab = &mut model.get_mut("block/stone").unwrap().elements[0];
        slab.from[1] = 8.0;
        slab.faces.retain(|dir, _| *dir == Direction::Up);
        let mut session = column(&pack, &[([0, 0, 0], "minecraft:stone")], true);
        session.load_columns(&[(0, 0)], &|| Ok(())).unwrap();
        let roof = session
            .palette
            .index_of(InputBlock::new("minecraft:unknown_texture"))
            .unwrap() as u16;
        let decoded = session.loaded.get_mut(&(0, 0)).unwrap().as_mut().unwrap();
        let stone = decoded.sections.remove(&0).unwrap()[0];
        for (section, y, block) in [(19, 15, stone), (20, 0, roof)] {
            let mut cells = Box::new([chunk::AIR_INDEX; SECTION_CELLS]);
            cells[y * 256 + 17] = block;
            decoded.sections.insert(section, cells);
        }
        let batch = column_batch(&mut session);
        assert_cap_ranges(&batch);
        assert_eq!((batch.vertex_count, batch.index_count), (0, 0));
        assert_eq!((batch.info.triangle_count, batch.info.part_count), (0, 0));
        assert_eq!(batch.caps.len(), 1);
        assert_eq!(batch.caps[0].layer, 319);
        assert_eq!(batch.info.min, [0.5, 319.5, 0.5]);
        assert_eq!(batch.info.max, [1.5, 319.5, 1.5]);
        assert_eq!(session.bounds(), Some((batch.info.min, batch.info.max)));
    }

    #[test]
    fn an_enclosed_slab_is_there_for_a_cut_to_expose() {
        use schematic_mesher::Direction;

        let mut pack = crate::meshing::tests::test_pack();
        let models = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let mut slab = models["block/packed_ice"].clone();
        slab.elements[0].to[1] = 8.0;
        for face in slab.elements[0].faces.values_mut() {
            face.texture = "block/stone".into();
        }
        let top = slab.elements[0].faces.get_mut(&Direction::Up).unwrap();
        top.cullface = None;
        models.insert("block/packed_ice".into(), slab);
        let mut blocks = vec![([4, 1, 4], "minecraft:packed_ice")];
        for [x, y, z] in [
            [3, 1, 4],
            [5, 1, 4],
            [4, 0, 4],
            [4, 2, 4],
            [4, 1, 3],
            [4, 1, 5],
        ] {
            blocks.push(([x, y, z], "minecraft:stone"));
        }
        let quads_at_its_top = |caps: bool| {
            let batch = column_batch(&mut column(&pack, &blocks, caps));
            assert_cap_ranges(&batch);
            let height = |vertex: &[u8]| {
                let y = u16::from_le_bytes([vertex[2], vertex[3]]);
                batch.origin[1] + batch.extent[1] * f32::from(y) / 65535.0
            };
            let ordinary = batch.parts.iter().filter(|part| !part.cap);
            ordinary
                .flat_map(|part| {
                    batch.geometry[part.vertex_offset..part.index_offset].chunks_exact(4 * 24)
                })
                .filter(|quad| {
                    quad.chunks_exact(24)
                        .all(|vertex| (height(vertex) - 1.0).abs() < 0.001)
                })
                .count()
        };
        assert_eq!(quads_at_its_top(true), 1);
        assert_eq!(quads_at_its_top(false), 0, "nothing can expose it");
    }

    #[test]
    fn a_model_without_top_culling_never_draws_a_second_visible_surface() {
        use schematic_mesher::Direction;

        let mut pack = crate::meshing::tests::test_pack();
        let model = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let stone = &mut model.get_mut("block/stone").unwrap().elements[0];
        stone.faces.get_mut(&Direction::Up).unwrap().cullface = None;
        let blocks = [
            ([1, 0, 1], "minecraft:stone"),
            ([1, 1, 1], "minecraft:stone"),
        ];
        assert!(
            column_batch(&mut column(&pack, &blocks, true))
                .caps
                .is_empty()
        );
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

    /// Region (0, 0) holding only `columns` of a world with water across every column edge.
    fn flooded(columns: &[i32]) -> RegionSource {
        let blocks: Vec<_> = (0..16)
            .flat_map(|x| {
                [
                    ([x, 0, 4], "minecraft:stone"),
                    ([x, 1, 4], "minecraft:water"),
                ]
            })
            .collect();
        let records: Vec<_> = columns
            .iter()
            .map(|&x| ((x, 0), zlib_record(&chunk_nbt(x, 0, &blocks))))
            .collect();
        RegionSource::Memory {
            region: (0, 0),
            bytes: region_bytes(&records).into(),
        }
    }

    #[test]
    fn replaced_regions_mesh_like_one_complete_region() {
        let pack = crate::meshing::tests::test_pack();
        let open = |source| {
            RegionSession::open_columns([source], &pack, atlas(&pack), options(16), &|| Ok(()))
                .unwrap()
        };
        // Quad order varies between sessions, even over the same blocks.
        let signature = |batch: &MeshBatch| {
            let stride = batch.vertex_stride as usize;
            let mut parts: Vec<_> = batch
                .parts
                .iter()
                .map(|part| {
                    let end = part.vertex_offset + part.vertex_count as usize * stride;
                    let bytes = &batch.geometry[part.vertex_offset..end];
                    let mut vertices: Vec<_> = bytes.chunks_exact(stride).collect();
                    vertices.sort_unstable();
                    let cut = format!("{:?} {:?}", part.cut_side, part.cut_group);
                    (part.texture_index, part.alpha_mode, cut, vertices.concat())
                })
                .collect();
            parts.sort_unstable();
            let textures: Vec<_> = batch.textures.iter().map(|texture| texture.index).collect();
            (batch.origin, batch.extent, parts, textures)
        };
        let columns = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)];
        let mut whole = open(flooded(&[0, 1, 2, 3, 4]));
        let expected = request(&mut whole, columns);
        assert!(!expected[0].textures.is_empty());

        let mut moving = open(flooded(&[0, 1]));
        let [first] = request(&mut moving, [columns[0]]);
        assert_eq!(signature(&first), signature(&expected[0]));
        // Column 2 is missing here, as at the edge of a partly read world.
        let [edge] = request(&mut moving, [columns[1]]);
        assert_ne!(signature(&edge), signature(&expected[1]));
        moving.release(&[columns[1]]);

        moving.set_regions([flooded(&[0, 1, 2, 3, 4])]);
        assert!(moving.is_resident(columns[0]));
        let rest = request(&mut moving, [columns[1], columns[2], columns[3]]);
        for (batch, expected) in rest.iter().zip(&expected[1..]) {
            assert_eq!(signature(batch), signature(expected));
        }
        assert_eq!(moving.info().triangle_count, whole.info().triangle_count);
        assert_eq!(moving.bounds(), whole.bounds());
        assert!(moving.take_warnings().is_empty());
    }

    #[test]
    fn replacing_regions_keeps_requests_and_reports_sources_it_skips() {
        let pack = crate::meshing::tests::test_pack();
        let mut session =
            RegionSession::open_columns([flooded(&[0])], &pack, atlas(&pack), options(16), &|| {
                Ok(())
            })
            .unwrap();
        session.set_requests(&[(0, 0, 0), (8, 0, 0), (9, 0, 0)]);
        column_batch(&mut session);
        let resident = session.info().triangle_count;

        session.set_regions([flooded(&[7, 8, 9, 10])]);
        assert_eq!(session.pending(), 2);
        column_batch(&mut session);

        session.set_regions([PathBuf::from("level.dat")]);
        let warnings = session.take_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("level.dat"));
        session.set_regions([] as [RegionSource; 0]);
        session.set_requests(&[(20, 0, 0)]);
        assert!(matches!(
            session.step(&|| Ok(())).unwrap(),
            RegionStep::Empty((20, 0, 0))
        ));
        assert!(session.take_warnings().is_empty());
        assert!(session.info().triangle_count > resident);
        assert!(session.is_resident((0, 0, 0)) && session.is_resident((8, 0, 0)));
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
            sky: None,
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
        for rules in [None, Some(Arc::new(Rules) as Arc<dyn ShaderRules>)] {
            check_font_page_reuse(rules);
        }
    }

    fn check_font_page_reuse(rules: Option<Arc<dyn ShaderRules>>) {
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
            RegionSessionOptions {
                rules,
                ..options(16)
            },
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

    const STONE: i32 = 1;
    const WATER: i32 = 2;
    const GLASS: i32 = 3;
    const ICE: i32 = 4;

    struct Rules;

    impl ShaderRules for Rules {
        fn block(&self, name: &str, _: &[(&str, &str)]) -> BlockRule {
            let id = match name {
                "minecraft:stone" => STONE,
                "minecraft:water" => WATER,
                "minecraft:glass" => GLASS,
                "minecraft:packed_ice" => ICE,
                _ => -1,
            };
            BlockRule { id, layer: None }
        }

        fn entity(&self, _: &str) -> i32 {
            -1
        }
    }

    /// A session with rules over absolute `blocks` of region (0, 0), y in 0..16.
    fn shader_session<'a>(
        pack: &'a ResourcePackSource,
        columns: bool,
        blocks: &[([i32; 3], &str)],
    ) -> RegionSession<'a> {
        let mut chunks: BTreeMap<SourceChunk, Vec<([i32; 3], &str)>> = BTreeMap::new();
        for &([x, y, z], name) in blocks {
            let local = [x.rem_euclid(16), y, z.rem_euclid(16)];
            let chunk = (x.div_euclid(16), z.div_euclid(16));
            chunks.entry(chunk).or_default().push((local, name));
        }
        let records: Vec<_> = chunks
            .iter()
            .map(|(&(x, z), blocks)| ((x, z), zlib_record(&chunk_nbt(x, z, blocks))))
            .collect();
        let source = RegionSource::Memory {
            region: (0, 0),
            bytes: region_bytes(&records).into(),
        };
        let options = RegionSessionOptions {
            caps: true,
            rules: Some(Arc::new(Rules)),
            ..options(16)
        };
        let open = if columns {
            RegionSession::open_columns
        } else {
            RegionSession::open
        };
        open([source], pack, atlas(pack), options, &|| Ok(())).unwrap()
    }

    fn request<const N: usize>(
        session: &mut RegionSession<'_>,
        chunks: [ChunkCoord; N],
    ) -> [MeshBatch; N] {
        session.set_requests(&chunks);
        chunks.map(|_| column_batch(session))
    }

    /// Everything in a shader vertex that does not depend on the atlas.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct ShaderVertex {
        /// In 64ths of a block, like `to_centre`.
        position: [i32; 3],
        normal: [i8; 3],
        to_centre: [i8; 3],
        id: i32,
        block_light: u8,
        sky_light: u8,
        occlusion: u8,
    }

    const UP: [i8; 3] = [0, 127, 0];
    /// The plane between columns 0 and 1, in 64ths of a block.
    const BORDER: i32 = 31 * 32;

    fn shader_vertices(batch: &MeshBatch) -> Vec<ShaderVertex> {
        assert_eq!(batch.vertex_stride, 44);
        let vertices = batch.parts.iter().flat_map(|part| {
            let end = part.vertex_offset + part.vertex_count as usize * 44;
            batch.geometry[part.vertex_offset..end].as_chunks::<44>().0
        });
        vertices
            .map(|bytes| ShaderVertex {
                position: std::array::from_fn(|axis| {
                    let value = u16::from_le_bytes([bytes[axis * 2], bytes[axis * 2 + 1]]);
                    let offset = f32::from(value) / 65535.0 * batch.extent[axis];
                    ((batch.origin[axis] + offset) * 64.0).round() as i32
                }),
                normal: std::array::from_fn(|axis| bytes[16 + axis] as i8),
                to_centre: std::array::from_fn(|axis| bytes[36 + axis] as i8),
                id: i32::from_le_bytes(bytes[40..44].try_into().unwrap()),
                block_light: bytes[24],
                sky_light: bytes[25],
                occlusion: bytes[26],
            })
            .collect()
    }

    /// A floor across the border of columns 0 and 1, with a torch beside it.
    fn torch_floor() -> Vec<([i32; 3], &'static str)> {
        let mut blocks: Vec<_> = (0..16)
            .flat_map(|z| (8..24).map(move |x| ([x, 0, z], "minecraft:stone")))
            .collect();
        blocks.push(([14, 1, 8], "minecraft:torch"));
        blocks
    }

    #[test]
    fn shader_rules_replace_greedy_parts_but_keep_cut_tags() {
        let pack = crate::meshing::tests::test_pack();
        let blocks = [
            ([4, 0, 4], "minecraft:stone"),
            ([4, 1, 4], "minecraft:stone"),
            ([8, 0, 4], "minecraft:water"),
            ([15, 0, 4], "minecraft:glass"),
            ([68, 0, 4], "minecraft:packed_ice"),
        ];
        let mut session = shader_session(&pack, true, &blocks);
        let [near] = request(&mut session, [(0, 0, 0)]);
        // Its column decodes only now and brings a new palette state.
        let [far] = request(&mut session, [(4, 0, 0)]);
        for (batch, expected) in [
            (&near, BTreeSet::from([STONE, WATER, GLASS])),
            (&far, BTreeSet::from([ICE])),
        ] {
            assert!(batch.caps.is_empty() && batch.textures.is_empty());
            assert!(
                batch
                    .parts
                    .iter()
                    .all(|part| !part.cap && part.texture_index == 0)
            );
            let ids: BTreeSet<_> = shader_vertices(batch).iter().map(|v| v.id).collect();
            assert_eq!(ids, expected);
        }
        assert!(near.parts.iter().any(|part| {
            part.cut_side == CutSide::PosX
                && part.cut_group == CutGroup::Glass
                && part.alpha_mode == 2
        }));
        assert!(far.shaded_caps.is_none());
        let caps = near.shaded_caps.as_ref().unwrap();
        let exposed = |low, high| -> Vec<_> {
            let parts = caps.expose(low, high).parts;
            parts
                .iter()
                .map(|part| (part.index_count, part.min[1]))
                .collect()
        };
        // The stone at y = 0 lies under the one at y = 1.
        assert_eq!(exposed(0, 0), [(6, 0.5)]);
        assert_eq!(exposed(1, 1), [(6, 0.5)]);
        assert!(exposed(0, 1).is_empty());
    }

    #[test]
    fn torch_light_crosses_a_column_border_in_either_request_order() {
        let pack = crate::meshing::tests::test_pack();
        let blocks = torch_floor();
        let (west, east) = ((0, 0, 0), (1, 0, 0));
        let mut session = shader_session(&pack, true, &blocks);
        let [west_first, east_last] = request(&mut session, [west, east]);
        let mut session = shader_session(&pack, true, &blocks);
        let [east_first, west_last] = request(&mut session, [east, west]);
        assert!(west_first.geometry == west_last.geometry);
        assert!(east_first.geometry == east_last.geometry);

        let floor = |batch: &MeshBatch, x: i32| -> BTreeSet<(i32, u8)> {
            shader_vertices(batch)
                .into_iter()
                .filter(|v| v.id == STONE && v.normal == UP && v.position[0] == x)
                .map(|v| (v.position[2], v.block_light))
                .collect()
        };
        let border = floor(&west_first, BORDER);
        assert_eq!(border.len(), 17, "one level per block corner");
        assert_eq!(border, floor(&east_first, BORDER));
        // The cells around (15.5, 8.5) hold 13, 12, 12 and 11; those one block
        // further east 12, 11, 11 and 10.
        let z = 17 * 32;
        assert!(border.contains(&(z, 12 * 17)));
        assert!(floor(&east_first, BORDER + 64).contains(&(z, 11 * 17)));
    }

    #[test]
    fn a_room_across_a_column_border_is_dark_inside() {
        let pack = crate::meshing::tests::test_pack();
        let mut blocks = Vec::new();
        for x in 10..=21 {
            for y in 0..=5 {
                for z in 2..=13 {
                    let inside =
                        (11..=20).contains(&x) && (1..=4).contains(&y) && (3..=12).contains(&z);
                    if !inside {
                        blocks.push(([x, y, z], "minecraft:stone"));
                    }
                }
            }
        }
        let mut session = shader_session(&pack, true, &blocks);
        for batch in request(&mut session, [(0, 0, 0), (1, 0, 0)]) {
            let vertices = shader_vertices(&batch);
            let sky = |y: i32| -> BTreeSet<u8> {
                vertices
                    .iter()
                    .filter(|v| v.normal == UP && v.position[1] == y)
                    .map(|v| v.sky_light)
                    .collect()
            };
            assert_eq!(sky(32), BTreeSet::from([0]), "floor");
            assert_eq!(sky(5 * 64 + 32), BTreeSet::from([255]), "roof");
        }
    }

    #[test]
    fn a_high_roof_shades_lower_requests_until_the_column_is_replaced() {
        let pack = crate::meshing::tests::test_pack();
        let mut session = shader_session(&pack, false, &[([3, 0, 10], "minecraft:stone")]);
        let idle = session.resident_bytes();
        let source = (0, 0);
        session.load_columns(&[source], &|| Ok(())).unwrap();
        let base = session.column_bytes;
        let decoded = session.loaded.get_mut(&source).unwrap().as_mut().unwrap();
        let stone = decoded.sections[&0][10 * 16 + 3];
        let mut roof = Box::new([chunk::AIR_INDEX; SECTION_CELLS]);
        for z in 9..=11 {
            roof[z * 16 + 2..z * 16 + 5].fill(stone);
        }
        decoded.sections.insert(8, roof);
        session.column_bytes = decoded.bytes();
        let cached = idle + session.column_bytes + std::mem::size_of::<light::SkyTile>();
        let sky = |batch: &MeshBatch| {
            shader_vertices(batch)
                .into_iter()
                .filter(|v| v.normal == UP)
                .map(|v| v.sky_light)
                .collect::<BTreeSet<_>>()
        };
        let floor = (0, 0, 0);
        let upper = (0, 8, 0);
        let [below, above] = request(&mut session, [floor, upper]);
        assert!(sky(&below).last().is_some_and(|&level| level < 255));
        assert_eq!(sky(&above), BTreeSet::from([255]));
        session.release(&[floor, upper]);
        assert_eq!(session.resident_bytes(), cached);

        // Refresh from the original one-section record without the roof.
        session.load_columns(&[source], &|| Ok(())).unwrap();
        assert_eq!(session.resident_bytes(), idle + base);
        let [open] = request(&mut session, [floor]);
        assert_eq!(sky(&open), BTreeSet::from([255]));
    }

    #[test]
    fn a_shaded_column_returns_byte_identical_after_its_sources_were_evicted() {
        let pack = crate::meshing::tests::test_pack();
        let mut blocks = torch_floor();
        blocks.push(([12, 1, 8], "minecraft:stone"));
        let mut session = shader_session(&pack, true, &blocks);
        let column = (0, 0, 0);
        let idle = session.resident_bytes();
        let [first] = request(&mut session, [column]);
        let caps = first.shaded_caps.as_ref().unwrap();
        let cut = caps.expose(0, 0);
        assert!(!cut.geometry.is_empty());
        let bytes = entry_bytes(first.geometry.len(), first.parts.len()) + caps.byte_length();
        assert_eq!(session.geometry_bytes(column), bytes);
        let resident = session.resident_bytes();
        session.release(&[column]);
        assert_eq!(resident - session.resident_bytes(), bytes);
        // Each distant chunk looks up nine absent columns.
        for x in 1..=8 {
            session.set_requests(&[(x * 3, 0, 8)]);
            let step = session.step(&|| Ok(())).unwrap();
            assert!(matches!(step, RegionStep::Empty(_)));
        }
        assert!(!session.loaded.contains_key(&(0, 0)));
        assert_eq!(session.resident_bytes(), idle);
        let [second] = request(&mut session, [column]);
        assert!(first.geometry == second.geometry);
        let second_cut = second.shaded_caps.as_ref().unwrap().expose(0, 0);
        assert_eq!(cut.geometry, second_cut.geometry);
        assert_eq!(session.resident_bytes(), resident);
    }

    #[test]
    fn a_session_and_a_stream_shade_the_same_blocks_alike() {
        let pack = crate::meshing::tests::test_pack();
        let mut blocks: Vec<_> = (4..12)
            .flat_map(|z| (8..24).map(move |x| ([x, 0, z], "minecraft:stone")))
            .collect();
        blocks.extend([
            ([14, 1, 5], "minecraft:torch"),
            ([15, 1, 8], "minecraft:stone"),
            ([16, 2, 8], "minecraft:stone"),
            ([17, 1, 8], "minecraft:glass"),
            ([10, 1, 6], "minecraft:water"),
            ([20, 1, 6], "minecraft:oak_leaves[waterlogged=true]"),
        ]);
        let mut schematic = UniversalSchematic::new("shading".into());
        for &([x, y, z], name) in &blocks {
            let state = BlockState::from_block_string(name).unwrap();
            schematic.set_block(x, y, z, &state);
        }
        let source = crate::meshing::CompactBlocks::from_schematic(
            schematic,
            Some(16),
            None,
            false,
            &|| Ok(()),
        )
        .unwrap();
        let source = DecodedSchematic {
            source,
            warnings: Vec::new(),
        };
        let config = crate::mesh_config();
        let mut stream =
            MeshStream::with_rules(&source, &pack, &config, &Rules, 2, &|| Ok(())).unwrap();
        let mut pulled = Vec::new();
        while let Some(batch) = stream.next(&|| Ok(())).unwrap() {
            pulled.extend(shader_vertices(&batch));
        }
        pulled.sort_unstable();
        assert!(pulled.iter().any(|v| v.occlusion < 255));
        assert!(pulled.iter().any(|v| (1..255).contains(&v.block_light)));
        assert!(pulled.iter().any(|v| v.sky_light < 255));

        for columns in [false, true] {
            // Faces on a column cut never see the blocks beyond it.
            let comparable =
                |v: &ShaderVertex| !(columns && v.normal[0] != 0 && v.position[0] == BORDER);
            let mut session = shader_session(&pack, columns, &blocks);
            let mut vertices: Vec<_> = request(&mut session, [(0, 0, 0), (1, 0, 0)])
                .iter()
                .flat_map(shader_vertices)
                .filter(comparable)
                .collect();
            vertices.sort_unstable();
            let expected: Vec<_> = pulled.iter().copied().filter(comparable).collect();
            assert_eq!(vertices, expected, "columns: {columns}");
        }
    }
}
