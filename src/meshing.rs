//! Application-owned compact chunk scheduling over Nucleation's public data model.
//!
//! Nucleation 0.10.14 block/entity and chunk scheduling; the MIT license
//! and copyright notice are in ThirdParty/Nucleation-LICENSE.txt.
use crate::batch::PreparedMesh;
use crate::shading::{BlockRule, ShaderRules};
use crate::sign_text::{self, SignText};
use nucleation::meshing::player_heads::{self, PlayerProfile};
use nucleation::meshing::{MeshConfig, ResourcePackSource};
use nucleation::{BlockState, Entity, NbtValue, UniversalSchematic};
use schematic_mesher::resolver::ModelResolver;
use schematic_mesher::{
    BlockPosition, BoundingBox, InputBlock, MesherConfig, ResourcePack, TextureAtlas,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, hash_map::Entry};

pub(crate) mod atlas;
pub(crate) mod builder;
pub(crate) mod font;
pub(crate) mod light;
mod partition;
mod rows;
pub(crate) mod sign_board;

type ChunkCoord = (i32, i32, i32);

/// One occupied block, packed as `y | z | x | palette entry`: twelve bits per
/// axis of chunk-local coordinates and a twenty-eight-bit palette index. A
/// chunked build then costs 8 bytes per occupied block instead of 16, which is
/// the difference between holding the model twice and holding it once.
type IndexedBlock = u64;

const INDEX_BITS: u32 = 28;
const AXIS_BITS: u32 = 12;
const INDEX_MASK: u64 = (1 << INDEX_BITS) - 1;
const AXIS_MASK: u64 = (1 << AXIS_BITS) - 1;
const X_SHIFT: u32 = INDEX_BITS;
const Z_SHIFT: u32 = INDEX_BITS + AXIS_BITS;
const Y_SHIFT: u32 = INDEX_BITS + 2 * AXIS_BITS;

/// A block outside the range a packed record can describe. Only reachable
/// through a mesh chunk size the builder rejects up front.
const OUT_OF_RANGE: &str = "A block sits outside its mesh chunk.";

/// Pack a chunk-local position and palette index. The index stays a source
/// alias until [`CompactBlocksBuilder::finish`] resolves it.
fn pack_block(relative: [i32; 3], index: u32) -> Result<IndexedBlock, String> {
    if u64::from(index) > INDEX_MASK {
        return Err("The schematic has too many block states.".into());
    }
    let axis = |value: i32, shift: u32| -> Result<u64, String> {
        let value = u32::try_from(value).map_err(|_| OUT_OF_RANGE.to_string())?;
        if u64::from(value) > AXIS_MASK {
            return Err(OUT_OF_RANGE.into());
        }
        Ok(u64::from(value) << shift)
    };
    // y | z | x | index, so plain integer order walks a chunk in the y-z-x
    // order the mesher consumes.
    Ok(axis(relative[1], Y_SHIFT)?
        | axis(relative[2], Z_SHIFT)?
        | axis(relative[0], X_SHIFT)?
        | u64::from(index))
}

fn block_axes(packed: IndexedBlock) -> (i32, i32, i32) {
    (
        ((packed >> X_SHIFT) & AXIS_MASK) as i32,
        ((packed >> Y_SHIFT) & AXIS_MASK) as i32,
        ((packed >> Z_SHIFT) & AXIS_MASK) as i32,
    )
}

fn block_position(packed: IndexedBlock, origin: [i32; 3]) -> BlockPosition {
    let (x, y, z) = block_axes(packed);
    BlockPosition::new(origin[0] + x, origin[1] + y, origin[2] + z)
}

fn block_index(packed: IndexedBlock) -> u32 {
    (packed & INDEX_MASK) as u32
}

/// Order entity instances the way blocks are ordered, then resolve their
/// source aliases to global palette entries.
fn sort_entities(instances: &mut [EntityInstance], order: Option<&[(usize, u32)]>) {
    match order {
        Some(order) => instances.sort_by_key(|instance| {
            (
                instance.cell.y,
                instance.cell.z,
                instance.cell.x,
                order[instance.index as usize].0,
            )
        }),
        None => {
            instances.sort_by_key(|instance| (instance.cell.y, instance.cell.z, instance.cell.x))
        }
    }
    if let Some(order) = order {
        for instance in instances {
            instance.index = order[instance.index as usize].1;
        }
    }
}

fn chunk_origin(coord: ChunkCoord, size: i32) -> [i32; 3] {
    let size = i64::from(size);
    [coord.0, coord.1, coord.2].map(|value| {
        // A chunk origin never exceeds the position of a block it holds, and
        // clamping only the negative edge keeps `origin + relative` exact for
        // every stored block even when the product leaves `i32`.
        (i64::from(value) * size).max(i64::from(i32::MIN)) as i32
    })
}

/// One entity of a mesh chunk. Entities keep their exact world position:
/// `cell` is the block the mesher builds the model around, and `offset` moves
/// that model from the block center to the position the entity occupies.
/// Several entities may share one cell, so they live outside the packed block
/// records and every instance is meshed.
#[derive(Clone, Copy)]
pub(crate) struct EntityInstance {
    pub(crate) cell: BlockPosition,
    pub(crate) offset: [f32; 3],
    pub(crate) index: u32,
}

/// The occupied blocks of one mesh chunk, in the y-z-x order the mesher reads.
///
/// A chunked preview stores eight-byte packed records. An unseparated preview
/// keeps absolute positions instead: it is a single chunk, and a whole build
/// can span further than the packed axis range describes.
enum ChunkBlocks {
    Packed(Vec<IndexedBlock>),
    Rows(rows::Rows),
    Absolute(Vec<(BlockPosition, u32)>),
}

/// Occupied records translated back to absolute positions, without copying.
enum Records<'a> {
    Rows(rows::RowIter<'a>),
    Packed {
        origin: [i32; 3],
        blocks: std::slice::Iter<'a, IndexedBlock>,
    },
    Absolute(std::slice::Iter<'a, (BlockPosition, u32)>),
}

impl Iterator for Records<'_> {
    type Item = (BlockPosition, u32);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Rows(rows) => rows.next(),
            Self::Packed { origin, blocks } => blocks
                .next()
                .map(|&packed| (block_position(packed, *origin), block_index(packed))),
            Self::Absolute(blocks) => blocks.next().copied(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len();
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for Records<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Rows(rows) => rows.remaining,
            Self::Packed { blocks, .. } => blocks.len(),
            Self::Absolute(blocks) => blocks.len(),
        }
    }
}

impl ChunkBlocks {
    fn len(&self) -> usize {
        match self {
            Self::Rows(rows) => rows.len,
            Self::Packed(blocks) => blocks.len(),
            Self::Absolute(blocks) => blocks.len(),
        }
    }

    fn push(&mut self, packed: IndexedBlock) -> Result<(), String> {
        let Self::Packed(blocks) = self else {
            // Pushing a packed record into an unseparated build would silently
            // relabel the chunk's stored layout.
            return Err(OUT_OF_RANGE.into());
        };
        blocks.try_reserve(1).map_err(|error| error.to_string())?;
        blocks.push(packed);
        Ok(())
    }

    fn push_absolute(&mut self, entry: (BlockPosition, u32)) -> Result<(), String> {
        let Self::Absolute(blocks) = self else {
            return Err(OUT_OF_RANGE.into());
        };
        blocks.try_reserve(1).map_err(|error| error.to_string())?;
        blocks.push(entry);
        Ok(())
    }

    /// Release geometric-growth slack: decode pushes blocks one at a time, so
    /// chunk Vecs would carry slack a preview holds for its whole life.
    fn shrink(&mut self) {
        match self {
            Self::Rows(rows) => rows.spans.shrink_to_fit(),
            Self::Packed(blocks) => blocks.shrink_to_fit(),
            Self::Absolute(blocks) => blocks.shrink_to_fit(),
        }
    }

    fn records(&self, origin: [i32; 3]) -> Records<'_> {
        match self {
            Self::Rows(rows) => rows.records(origin, i64::MIN, i64::MAX),
            Self::Packed(blocks) => Records::Packed {
                origin,
                blocks: blocks.iter(),
            },
            Self::Absolute(blocks) => Records::Absolute(blocks.iter()),
        }
    }

    /// The records whose y falls in `[min_y, max_y)`. Records are stored in
    /// y-z-x order, so the band is two binary searches rather than a scan.
    fn y_band(&self, origin: [i32; 3], min_y: i64, max_y: i64) -> Records<'_> {
        let (start, end) = match self {
            Self::Rows(rows) => return rows.records(origin, min_y, max_y),
            Self::Packed(blocks) => {
                let height =
                    |&packed: &IndexedBlock| i64::from(block_axes(packed).1) + i64::from(origin[1]);
                (
                    blocks.partition_point(|&packed| height(&packed) < min_y),
                    blocks.partition_point(|&packed| height(&packed) < max_y),
                )
            }
            Self::Absolute(blocks) => {
                let height = |&(position, _): &(BlockPosition, u32)| i64::from(position.y);
                (
                    blocks.partition_point(|&entry| height(&entry) < min_y),
                    blocks.partition_point(|&entry| height(&entry) < max_y),
                )
            }
        };
        match self {
            Self::Rows(_) => unreachable!(),
            Self::Packed(blocks) => Records::Packed {
                origin,
                blocks: blocks[start..end].iter(),
            },
            Self::Absolute(blocks) => Records::Absolute(blocks[start..end].iter()),
        }
    }

    /// Order records the way the mesher reads them, then resolve source
    /// aliases to their global palette entries.
    fn sort(&mut self, order: Option<&[(usize, u32)]>) {
        match self {
            Self::Rows(rows) => {
                if !rows.resolve(order.expect("Litematic source ranks")) {
                    *self = Self::Packed(rows.packed());
                    self.sort(order);
                }
                return;
            }
            Self::Packed(blocks) => {
                match order {
                    // Stable ties preserve additive entries; streamed aliases
                    // restore source precedence before resolving.
                    Some(order) => blocks.sort_by_key(|&packed| {
                        let (x, y, z) = block_axes(packed);
                        (y, z, x, order[block_index(packed) as usize].0)
                    }),
                    None => blocks.sort_by_key(|&packed| {
                        let (x, y, z) = block_axes(packed);
                        (y, z, x)
                    }),
                }
                if let Some(order) = order {
                    for packed in blocks.iter_mut() {
                        let index = order[block_index(*packed) as usize].1;
                        *packed = (*packed & !INDEX_MASK) | u64::from(index);
                    }
                }
            }
            Self::Absolute(blocks) => {
                match order {
                    Some(order) => blocks.sort_by_key(|&(position, index)| {
                        (position.y, position.z, position.x, order[index as usize].0)
                    }),
                    None => {
                        blocks.sort_by_key(|&(position, _)| (position.y, position.z, position.x))
                    }
                }
                if let Some(order) = order {
                    for (_, index) in blocks.iter_mut() {
                        *index = order[*index as usize].1;
                    }
                }
            }
        }
        self.shrink();
    }
}

pub(crate) struct CompactBlocks {
    pub(crate) metadata: crate::SchematicMetadata,
    chunks: Vec<(ChunkCoord, ChunkBlocks, Vec<EntityInstance>)>,
    palette: Vec<InputBlock>,
    chunk_size: Option<i32>,
    block_count: i64,
    block_entity_count: i64,
    tight_min: [i32; 3],
    tight_max: [i32; 3],
    has_blocks: bool,
}

pub(crate) struct PaletteEntry {
    index: Option<u32>,
    counted: bool,
}

pub(crate) struct CompactBlocksBuilder {
    pub(crate) metadata: crate::SchematicMetadata,
    saved_bounds: Option<nucleation::BoundingBox>,
    chunks: HashMap<ChunkCoord, ChunkBlocks>,
    rows: bool,
    entities: HashMap<ChunkCoord, Vec<EntityInstance>>,
    palette: Vec<InputBlock>,
    states: HashMap<BlockState, u32>,
    inputs: HashMap<String, u32>,
    chunk_size: Option<i32>,
    block_count: i64,
    block_entity_count: i64,
    // Streaming regions arrive in file order. Temporary palette aliases carry
    // their logical source order without growing every stored block index.
    source_order: Option<Vec<(usize, u32)>>,
    source: usize,
    tight_min: [i32; 3],
    tight_max: [i32; 3],
    has_blocks: bool,
}

impl CompactBlocksBuilder {
    pub(crate) fn new(chunk_size: Option<i32>) -> Result<Self, String> {
        if chunk_size.is_some_and(|size| size <= 0) {
            return Err("The mesh chunk size must be positive.".into());
        }
        if chunk_size.is_some_and(|size| size > 1 << AXIS_BITS) {
            return Err("The mesh chunk size exceeds the packed block range.".into());
        }
        Ok(Self {
            metadata: crate::SchematicMetadata::default(),
            saved_bounds: None,
            chunks: HashMap::new(),
            rows: false,
            entities: HashMap::new(),
            palette: Vec::new(),
            states: HashMap::new(),
            inputs: HashMap::new(),
            chunk_size,
            block_count: 0,
            block_entity_count: 0,
            source_order: None,
            source: 0,
            tight_min: [i32::MAX; 3],
            tight_max: [i32::MIN; 3],
            has_blocks: false,
        })
    }

    /// Accumulate the saved selection as each region is prepared. Neither
    /// occupied cells nor entity geometry define its outer edges.
    pub(crate) fn record_region(&mut self, bounds: nucleation::BoundingBox, entities: usize) {
        self.saved_bounds = Some(match &self.saved_bounds {
            Some(previous) => previous.union(&bounds),
            None => bounds,
        });
        *self.metadata.region_count.get_or_insert(0) += 1;
        self.metadata.entity_count += entities as u64;
    }

    pub(crate) fn begin_source(&mut self) -> Result<(), String> {
        self.source = self.source.checked_add(1).ok_or("source order overflow")?;
        self.source_order.get_or_insert_with(Vec::new);
        Ok(())
    }

    fn source_index(&mut self, index: u32) -> Result<u32, String> {
        let Some(order) = &mut self.source_order else {
            return Ok(index);
        };
        let alias = u32::try_from(order.len())
            .map_err(|_| "The schematic has too many source block states.")?;
        order.try_reserve(1).map_err(|error| error.to_string())?;
        order.push((self.source, index));
        Ok(alias)
    }

    pub(crate) fn source_rank(&self) -> usize {
        self.source
    }

    /// Set the rank for inputs pushed after preparation. Streaming preparation
    /// assigns every palette and entity rank up front; per-region emission
    /// restores its block rank so profiled heads sort with their own blocks.
    pub(crate) fn set_source_rank(&mut self, source: usize) {
        self.source = source;
    }

    pub(crate) fn register_palette(
        &mut self,
        palette: &[BlockState],
    ) -> Result<Vec<PaletteEntry>, String> {
        let mut remap = Vec::new();
        remap
            .try_reserve_exact(palette.len())
            .map_err(|e| e.to_string())?;
        for state in palette {
            // Ordinary air is implicit; cave and void air count as blocks but do not render.
            let counted = state.name != "minecraft:air" || !state.properties.is_empty();
            let index = if is_air(&state.name) {
                None
            } else {
                let index = match self.states.entry(state.clone()) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let index = u32::try_from(self.palette.len())
                            .map_err(|_| "The schematic has too many block states.")?;
                        self.palette.try_reserve(1).map_err(|e| e.to_string())?;
                        self.palette.push(block_state_to_input_block(entry.key()));
                        entry.insert(index);
                        index
                    }
                };
                Some(self.source_index(index)?)
            };
            remap.push(PaletteEntry { index, counted });
        }
        Ok(remap)
    }

    pub(crate) fn push_entity(&mut self, entity: &Entity) -> Result<(), String> {
        let (x, y, z) = entity.position;
        // Finite positions outside `i32` saturate to a cell without a usable
        // remainder, matching the clamp a block position would take.
        let split = |value: f64| {
            let floor = value.floor();
            let cell = floor as i32;
            let remainder = if f64::from(cell) == floor {
                value - floor
            } else {
                0.0
            };
            (cell, remainder)
        };
        let (cell_x, remainder_x) = split(x);
        let (cell_y, remainder_y) = split(y);
        let (cell_z, remainder_z) = split(z);
        let cell = BlockPosition::new(cell_x, cell_y, cell_z);
        // The mesher draws a model around the center of its block, with a mob's
        // feet on that block's lower face. A schematic entity NBT `Pos` is its
        // exact feet position, so carry the remainder from the block to place
        // each instance where it stood; stacking entities in one cell must not
        // collapse them onto the same model.
        let offset = [
            (remainder_x - 0.5) as f32,
            remainder_y as f32,
            (remainder_z - 0.5) as f32,
        ];
        // Identical entities share one palette entry: a build packed with the
        // same mob would otherwise hold a property map per entity. Each push
        // still gets its own instance and source alias, so source ordering is
        // unchanged.
        let index = self.input_index(entity_to_input_block(entity))?;
        let index = self.source_index(index)?;
        let coord = self
            .chunk_size
            .map_or((0, 0, 0), |size| chunk_coord(cell, size));
        // An entity-only chunk still needs a slot so its model survives the
        // chunk walk; it has no block records of its own.
        self.chunks
            .entry(coord)
            .or_insert_with(|| match self.chunk_size {
                Some(_) => ChunkBlocks::Packed(Vec::new()),
                None => ChunkBlocks::Absolute(Vec::new()),
            });
        let instances = self.entities.entry(coord).or_default();
        instances
            .try_reserve(1)
            .map_err(|error| error.to_string())?;
        instances.push(EntityInstance {
            cell,
            offset,
            index,
        });
        Ok(())
    }

    /// Push a block whose input carries per-instance properties, such as a
    /// player head's skin profile. A dense conversion pre-counts blocks from
    /// the region; a streamed conversion counts each pushed block.
    pub(crate) fn push_head(
        &mut self,
        position: BlockPosition,
        state: &BlockState,
        profile: &PlayerProfile,
        counted: bool,
    ) -> Result<(), String> {
        if counted {
            self.block_count = self
                .block_count
                .checked_add(1)
                .ok_or("Block count exceeds i64.")?;
        }
        let mut block = block_state_to_input_block(state);
        player_heads::apply_profile(&mut block, profile);
        let index = self.input_index(block)?;
        let index = self.source_index(index)?;
        self.push_index(position, index)
    }

    /// Push a sign block whose input carries the block entity's board text,
    /// which the mesher composites into the board texture.
    pub(crate) fn push_sign(
        &mut self,
        position: BlockPosition,
        state: &BlockState,
        text: &SignText,
        counted: bool,
    ) -> Result<(), String> {
        if counted {
            self.block_count = self
                .block_count
                .checked_add(1)
                .ok_or("Block count exceeds i64.")?;
        }
        let mut block = block_state_to_input_block(state);
        sign_text::apply(&mut block, text);
        let index = self.input_index(block)?;
        let index = self.source_index(index)?;
        self.push_index(position, index)
    }

    fn input_index(&mut self, block: InputBlock) -> Result<u32, String> {
        let signature = input_signature(&block);
        if let Some(&index) = self.inputs.get(&signature) {
            return Ok(index);
        }
        let index = u32::try_from(self.palette.len())
            .map_err(|_| "The schematic has too many block states.")?;
        self.palette.try_reserve(1).map_err(|e| e.to_string())?;
        self.palette.push(block);
        self.inputs.insert(signature, index);
        Ok(index)
    }

    pub(crate) fn add_block_entities(&mut self, count: usize) -> Result<(), String> {
        self.block_entity_count = self
            .block_entity_count
            .checked_add(i64::try_from(count).map_err(|_| "Block entity count exceeds i64.")?)
            .ok_or("Block entity count exceeds i64.")?;
        Ok(())
    }

    fn push_index(&mut self, position: BlockPosition, index: u32) -> Result<(), String> {
        if self.rows {
            return self.insert_row(position, index, 1);
        }
        match self.chunk_size {
            Some(size) => {
                let coord = chunk_coord(position, size);
                let origin = chunk_origin(coord, size);
                let packed = pack_block(
                    [
                        position.x - origin[0],
                        position.y - origin[1],
                        position.z - origin[2],
                    ],
                    index,
                )?;
                let chunk = self
                    .chunks
                    .entry(coord)
                    .or_insert_with(|| ChunkBlocks::Packed(Vec::new()));
                chunk.push(packed)?;
            }
            // Unseparated means one real core holding every occupied block,
            // not a hidden series of meshing windows merged after meshing.
            None => {
                let chunk = self
                    .chunks
                    .entry((0, 0, 0))
                    .or_insert_with(|| ChunkBlocks::Absolute(Vec::new()));
                chunk.push_absolute((position, index))?;
            }
        }
        self.include(position);
        Ok(())
    }

    fn include(&mut self, position: BlockPosition) {
        for (axis, value) in [position.x, position.y, position.z].into_iter().enumerate() {
            self.tight_min[axis] = self.tight_min[axis].min(value);
            self.tight_max[axis] = self.tight_max[axis].max(value);
        }
        self.has_blocks = true;
    }

    pub(crate) fn finish(self) -> CompactBlocks {
        let Self {
            mut metadata,
            saved_bounds,
            mut chunks,
            mut entities,
            palette,
            chunk_size,
            block_count,
            block_entity_count,
            source_order,
            tight_min,
            tight_max,
            has_blocks,
            ..
        } = self;
        let mut chunks: Vec<_> = chunks
            .drain()
            .map(|(coord, blocks)| {
                let mut instances = entities.remove(&coord).unwrap_or_default();
                sort_entities(&mut instances, source_order.as_deref());
                (coord, blocks, instances)
            })
            .collect();
        chunks.sort_unstable_by_key(|(coord, _, _)| *coord);
        for (_, blocks, _) in &mut chunks {
            blocks.sort(source_order.as_deref());
        }
        // Two individually valid regions can be more than i32::MAX apart.
        metadata.dimensions = saved_bounds.and_then(|bounds| {
            let (min, max) = (bounds.min, bounds.max);
            let span = |lo: i32, hi: i32| hi.checked_sub(lo)?.checked_add(1);
            Some([
                span(min.0, max.0)?,
                span(min.1, max.1)?,
                span(min.2, max.2)?,
            ])
        });
        CompactBlocks {
            metadata,
            chunks,
            palette,
            chunk_size,
            block_count,
            block_entity_count,
            tight_min,
            tight_max,
            has_blocks,
        }
    }
}

impl CompactBlocks {
    pub(crate) fn from_schematic(
        schematic: UniversalSchematic,
        chunk_size: Option<i32>,
        thread_count: Option<u8>,
        speed_first: bool,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut builder = CompactBlocksBuilder::new(chunk_size)?;
        let UniversalSchematic {
            metadata,
            default_region,
            other_regions,
            ..
        } = schematic;
        builder.metadata.name = metadata.name;
        builder.metadata.author = metadata.author;
        builder.metadata.description = metadata.description;
        builder.metadata.created_ms = metadata.created.map(|time| time as i64);
        builder.metadata.modified_ms = metadata.modified.map(|time| time as i64);
        builder.metadata.data_version = metadata.source_data_version.or(metadata.mc_version);
        let mut regions: Vec<_> = other_regions.into_iter().collect();
        regions.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
        for region in std::iter::once(default_region).chain(regions.into_iter().map(|(_, r)| r)) {
            current()?;
            builder.record_region(region.get_bounding_box(), region.entities.len());
            builder.block_count = builder
                .block_count
                .checked_add(
                    i64::try_from(region.count_blocks()).map_err(|_| "Block count exceeds i64.")?,
                )
                .ok_or("Block count exceeds i64.")?;
            let palette = region.get_palette();
            let remap = builder.register_palette(&palette)?;
            let head_list = head_profiles(&region);
            let heads_present = !head_list.is_empty();
            let heads: HashSet<(i32, i32, i32)> =
                head_list.iter().map(|(position, _, _)| *position).collect();
            let head_states: Vec<bool> = if heads_present {
                palette
                    .iter()
                    .map(|state| player_heads::is_player_head(&state.name))
                    .collect()
            } else {
                Vec::new()
            };
            let sign_list = sign_texts(&region);
            let signs_present = !sign_list.is_empty();
            let signs: HashSet<(i32, i32, i32)> =
                sign_list.iter().map(|(position, _, _)| *position).collect();
            let sign_states: Vec<bool> = if signs_present {
                palette
                    .iter()
                    .map(|state| sign_text::is_sign(&state.name))
                    .collect()
            } else {
                Vec::new()
            };
            let tight = region.get_tight_bounds();
            let cell_count = tight.as_ref().map_or(0, |bounds| {
                let dimension = |min: i32, max: i32| (i64::from(max) - i64::from(min) + 1) as usize;
                dimension(bounds.min.0, bounds.max.0)
                    .saturating_mul(dimension(bounds.min.1, bounds.max.1))
                    .saturating_mul(dimension(bounds.min.2, bounds.max.2))
            });
            // `content_cells` overflows its x range at `i32::MAX`, so walk the
            // tight bounds directly; that cell range stays representable.
            let region_ref = &region;
            let mut cells = tight.into_iter().flat_map(move |bounds| {
                let (min, max) = (bounds.min, bounds.max);
                (min.1..=max.1).flat_map(move |y| {
                    (min.2..=max.2).flat_map(move |z| {
                        (min.0..=max.0).map(move |x| {
                            (
                                (x, y, z),
                                region_ref
                                    .get_block_index(x, y, z)
                                    .map_or(0, |index| index as u32),
                            )
                        })
                    })
                })
            });
            if let Some(count) = thread_count {
                let batches = cell_count.div_ceil(crate::parallel::BATCH_BLOCKS);
                let jobs = (0..batches).map(|_| {
                    let batch: Vec<_> =
                        cells.by_ref().take(crate::parallel::BATCH_BLOCKS).collect();
                    Ok(batch)
                });
                crate::parallel::ordered(
                    jobs,
                    usize::from(count),
                    speed_first,
                    |batch, cancelled| {
                        let mut converted = Vec::new();
                        converted
                            .try_reserve_exact(batch.len())
                            .map_err(|e| e.to_string())?;
                        for (offset, ((x, y, z), state)) in batch.into_iter().enumerate() {
                            if offset % 1024 == 0 {
                                crate::parallel::check_cancelled(cancelled)?;
                            }
                            let entry = remap
                                .get(state as usize)
                                .ok_or("The schematic contains an invalid palette index.")?;
                            if let Some(index) = entry.index {
                                if heads_present
                                    && head_states[state as usize]
                                    && heads.contains(&(x, y, z))
                                {
                                    continue;
                                }
                                if signs_present
                                    && sign_states[state as usize]
                                    && signs.contains(&(x, y, z))
                                {
                                    continue;
                                }
                                converted.push((BlockPosition::new(x, y, z), index));
                            }
                        }
                        Ok(converted)
                    },
                    |converted| {
                        for (position, index) in converted {
                            builder.push_index(position, index)?;
                        }
                        Ok(())
                    },
                    current,
                )?;
            } else {
                for ((x, y, z), state) in cells {
                    let entry = remap
                        .get(state as usize)
                        .ok_or("The schematic contains an invalid palette index.")?;
                    if let Some(index) = entry.index {
                        if heads_present
                            && head_states[state as usize]
                            && heads.contains(&(x, y, z))
                        {
                            continue;
                        }
                        if signs_present
                            && sign_states[state as usize]
                            && signs.contains(&(x, y, z))
                        {
                            continue;
                        }
                        builder.push_index(BlockPosition::new(x, y, z), index)?;
                    }
                }
            }
            for (position, state, profile) in head_list {
                builder.push_head(
                    BlockPosition::new(position.0, position.1, position.2),
                    &state,
                    &profile,
                    false,
                )?;
            }
            for (position, state, text) in sign_list {
                builder.push_sign(
                    BlockPosition::new(position.0, position.1, position.2),
                    &state,
                    &text,
                    false,
                )?;
            }
            for entity in &region.entities {
                builder.push_entity(entity)?;
            }
            builder.add_block_entities(region.block_entities.len())?;
            // Drop each region before loading the next to bound peak storage.
        }
        Ok(builder.finish())
    }

    pub(crate) fn block_count(&self) -> i64 {
        self.block_count
    }

    pub(crate) fn block_counts(&self) -> Vec<(String, u64)> {
        if !self.has_blocks {
            return Vec::new();
        }
        // Count resolved indices without unpacking positions or visiting entities.
        let mut counts = vec![0u64; self.palette.len()];
        for (_, blocks, _) in &self.chunks {
            match blocks {
                ChunkBlocks::Rows(rows) => {
                    for row in &rows.spans {
                        counts[row.index as usize] += row.len() as u64;
                    }
                }
                ChunkBlocks::Packed(blocks) => {
                    for &block in blocks {
                        counts[block_index(block) as usize] += 1;
                    }
                }
                ChunkBlocks::Absolute(blocks) => {
                    for &(_, index) in blocks {
                        counts[index as usize] += 1;
                    }
                }
            }
        }

        // Borrow name components so only the final, distinct IDs need strings.
        let mut totals = HashMap::new();
        for (state, count) in self.palette.iter().zip(counts) {
            if count == 0 {
                continue;
            }
            let name = state.name.as_str();
            let id = name.split_once(':').unwrap_or(("minecraft", name));
            if !matches!(id, ("minecraft", "air" | "cave_air" | "void_air")) {
                *totals.entry(id).or_insert(0) += count;
            }
        }
        totals
            .into_iter()
            .map(|((namespace, path), count)| (format!("{namespace}:{path}"), count))
            .collect()
    }

    pub(crate) fn block_entity_count(&self) -> i64 {
        self.block_entity_count
    }

    pub(crate) fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Lower corner of the occupied-block box, for framing a preview before
    /// any geometry exists. Entity geometry never widens it, so a mob standing
    /// beside a build cannot change its fit. Zero when the schematic has no
    /// blocks.
    pub(crate) fn content_origin(&self) -> (i32, i32, i32) {
        if self.has_blocks {
            (self.tight_min[0], self.tight_min[1], self.tight_min[2])
        } else {
            (0, 0, 0)
        }
    }

    /// Extent of the occupied-block box in blocks. A build whose blocks span
    /// the whole coordinate range saturates instead of overflowing.
    pub(crate) fn content_dimensions(&self) -> (i32, i32, i32) {
        if self.has_blocks {
            let extent = [0usize, 1, 2].map(|axis| {
                (i64::from(self.tight_max[axis]) - i64::from(self.tight_min[axis]) + 1)
                    .min(i64::from(i32::MAX)) as i32
            });
            (extent[0], extent[1], extent[2])
        } else {
            (0, 0, 0)
        }
    }

    fn origin_of(&self, coord: ChunkCoord) -> [i32; 3] {
        self.chunk_size
            .map_or([0; 3], |size| chunk_origin(coord, size))
    }

    fn atlas(
        &self,
        pack: &ResourcePackSource,
        config: &MesherConfig,
    ) -> Result<TextureAtlas, String> {
        let positioned: Vec<_> = self
            .palette
            .iter()
            .map(|block| block.name.starts_with(ENTITY_PREFIX) || atlas::position_dependent(block))
            .collect();
        let representatives = self
            .palette
            .iter()
            .zip(&positioned)
            .filter(|(_, positioned)| !**positioned)
            .map(|(block, _)| (BlockPosition::new(0, 0, 0), block));
        // Static palettes need no additional volume scan. Entities and generated
        // position-keyed textures must be discovered at every actual position.
        let chunks = if positioned.iter().any(|&value| value) {
            self.chunks.as_slice()
        } else {
            &[]
        };
        let block_positions = chunks.iter().flat_map(|(coord, blocks, _)| {
            let positioned = &positioned;
            let origin = self.origin_of(*coord);
            blocks.records(origin).filter_map(move |(pos, index)| {
                let index = index as usize;
                positioned[index].then_some((pos, &self.palette[index]))
            })
        });
        let entity_positions = chunks.iter().flat_map(|(_, _, instances)| {
            let positioned = &positioned;
            instances.iter().filter_map(move |instance| {
                let index = instance.index as usize;
                positioned[index].then_some((instance.cell, &self.palette[index]))
            })
        });
        atlas::build(
            pack.pack(),
            config,
            representatives
                .chain(block_positions)
                .chain(entity_positions),
        )
        .map_err(|error| format!("Unable to prepare schematic textures: {error}"))
    }

    /// The blocks with `min <= position < max`, chunk by chunk.
    fn blocks_in(
        &self,
        min: [i64; 3],
        max: [i64; 3],
    ) -> impl Iterator<Item = (BlockPosition, u32)> {
        let chunks = |axis: usize| match self.chunk_size.map(i64::from) {
            Some(size) => min[axis].div_euclid(size)..=(max[axis] - 1).div_euclid(size),
            None => 0..=0,
        };
        let (xs, ys, zs) = (chunks(0), chunks(1), chunks(2));
        xs.flat_map(move |x| {
            let zs = zs.clone();
            ys.clone()
                .flat_map(move |y| zs.clone().map(move |z| [x, y, z]))
        })
        .filter_map(move |coord| {
            let [x, y, z] = coord.map(|value| i32::try_from(value).ok());
            let coord = (x?, y?, z?);
            let index = self
                .chunks
                .binary_search_by_key(&coord, |(coord, _, _)| *coord)
                .ok()?;
            let blocks = &self.chunks[index].1;
            Some(blocks.y_band(self.origin_of(coord), min[1], max[1]))
        })
        .flatten()
        .filter(move |(position, _)| {
            (min[0]..max[0]).contains(&i64::from(position.x))
                && (min[2]..max[2]).contains(&i64::from(position.z))
        })
    }

    /// The complete halo one chunk is meshed against: the chunk itself plus the
    /// one-block shell that face culling, corner ambient occlusion, and liquid
    /// heights read through.
    fn context(&self, coord: ChunkCoord) -> Vec<(BlockPosition, &InputBlock)> {
        let input =
            |(position, state): (BlockPosition, u32)| (position, &self.palette[state as usize]);
        let Some(size) = self.chunk_size else {
            let Some((_, blocks, _)) = self.chunks.first() else {
                return Vec::new();
            };
            return blocks.records([0; 3]).map(input).collect();
        };
        let (min, max) = chunk_bounds(coord, size);
        let halo = || self.blocks_in(min.map(|value| value - 1), max.map(|value| value + 1));
        // Count before filling: the context spans the one-block shell around
        // the chunk, so sizing from the chunk's own blocks would grow a Vec
        // that is already several megabytes per worker.
        let mut context = Vec::with_capacity(halo().count());
        context.extend(halo().map(input));
        context
    }
}

fn chunk_coord(pos: BlockPosition, size: i32) -> ChunkCoord {
    (
        pos.x.div_euclid(size),
        pos.y.div_euclid(size),
        pos.z.div_euclid(size),
    )
}

fn chunk_bounds(coord: ChunkCoord, size: i32) -> ([i64; 3], [i64; 3]) {
    let size = i64::from(size);
    let min = [coord.0, coord.1, coord.2].map(|value| i64::from(value) * size);
    (min, min.map(|value| value + size))
}

/// What shader attributes need from the whole source, built once per stream.
struct SourceShading {
    states: Vec<builder::StateShading>,
    water: BlockRule,
    sky: light::SkyTops,
}

impl SourceShading {
    fn new(
        source: &CompactBlocks,
        pack: &ResourcePack,
        config: &MesherConfig,
        atlas: &TextureAtlas,
        wet: &[builder::Wet],
        rules: &dyn ShaderRules,
    ) -> Result<Self, String> {
        let palette: Vec<_> = source.palette.iter().zip(wet).collect();
        let states = crate::parallel::shard_map(
            &palette,
            || builder::StateMesher::new(pack, config, atlas, false),
            |mesher, &(block, wet)| mesher.shading(block, wet, rules),
        )?
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let cells = &states;
        let sky = light::SkyTops::collect(source.chunks.iter().flat_map(|(coord, blocks, _)| {
            blocks
                .records(source.origin_of(*coord))
                .map(move |(position, state)| (position, cells[state as usize].light))
        }));
        Ok(Self {
            water: rules.block("minecraft:water", &[("level", "0")]),
            sky,
            states,
        })
    }

    /// Light around the cells one chunk draws.
    fn light(
        &self,
        source: &CompactBlocks,
        blocks: &[(BlockPosition, u32)],
        entities: &[EntityInstance],
    ) -> light::Light<'_> {
        let (min, max) = light::volume(blocks, entities);
        let near = source
            .blocks_in(min.map(i64::from), max.map(i64::from))
            .map(|(position, state)| (position, self.states[state as usize].light));
        light::Light::new(min, max, near, &self.sky)
    }
}

/// Retain compact source data through the final chunk for backward-looking halo
/// queries. Source, atlas and pack are borrowed, never copied; only the output
/// being consumed is owned, so no mesh is retained.
pub(super) struct ChunkMeshes<'a> {
    source: &'a CompactBlocks,
    index: usize,
    pack: &'a ResourcePack,
    config: MesherConfig,
    atlas: TextureAtlas,
    atlas_only: Vec<bool>,
    wet: Vec<builder::Wet>,
    font: Option<sign_board::Metrics>,
    shading: Option<SourceShading>,
}

impl<'a> ChunkMeshes<'a> {
    /// With `rules`, every mesh carries shader attributes and samples only the
    /// shared atlas and font pages, whatever `config` says about greedy meshing.
    pub(super) fn from_source(
        source: &'a CompactBlocks,
        pack: &'a ResourcePackSource,
        config: &MeshConfig,
        rules: Option<&dyn ShaderRules>,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        current()?;
        let mut config = mesher_config(config);
        config.greedy_meshing &= rules.is_none();
        let atlas = source.atlas(pack, &config)?;
        let font = sign_board::Metrics::load(pack.pack(), &atlas);
        let atlas_only: Vec<bool> = if config.greedy_meshing {
            // Per-palette-state verdicts are independent lookups over the same
            // shared pack, so they shard cleanly; each worker rebuilds one
            // ModelResolver, whose inheritance cache stays warm for its shard.
            crate::parallel::shard_map(
                &source.palette,
                || ModelResolver::new(pack.pack()),
                |resolver, block| builder::atlas_only(pack.pack(), resolver, block),
            )?
        } else {
            vec![false; source.palette.len()]
        };
        let wet: Vec<_> = source.palette.iter().map(builder::wet).collect();
        let shading = rules
            .map(|rules| SourceShading::new(source, pack.pack(), &config, &atlas, &wet, rules))
            .transpose()?;
        current()?;
        Ok(Self {
            source,
            index: 0,
            pack: pack.pack(),
            config,
            atlas,
            atlas_only,
            wet,
            font,
            shading,
        })
    }

    pub(super) fn batch_count(&self) -> usize {
        self.source.chunk_count()
    }

    /// Bounds of the source cells, not the emitted geometry. A block's
    /// integer position is its center, and the upper cell limit is exclusive.
    pub(super) fn chunk_bounds(&self, index: usize) -> Option<([f32; 3], [f32; 3])> {
        let coord = self.source.chunks.get(index)?.0;
        let (min, max) = chunk_bounds(coord, self.source.chunk_size?);
        let edge = |value: i64| value as f32 - 0.5;
        Some((min.map(edge), max.map(edge)))
    }

    pub(super) fn atlas_width(&self) -> u32 {
        self.atlas.width
    }

    pub(super) fn atlas_height(&self) -> u32 {
        self.atlas.height
    }

    pub(super) fn material_maps(&self) -> atlas::MaterialMaps {
        atlas::material_maps(self.pack, &self.atlas)
    }

    /// Move the shared atlas pixels to the host. Every generated mesh carries
    /// atlas metadata only, so the host uploads these pixels once.
    pub(super) fn take_atlas_pixels(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.atlas.pixels)
    }

    /// On threaded hosts only short classic jobs can run without the coordinator polling in
    /// parallel. Even a few blocks can span a large greedy or culler grid,
    /// require a large atlas copy, or draw on a dense neighbouring chunk.
    pub(super) fn can_mesh_inline(&self, index: usize) -> bool {
        if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
            return true;
        }
        let (_, blocks, entities) = &self.source.chunks[index];
        if blocks.len() > 8
            || !entities.is_empty()
            || self.shading.is_some()
            || self.source.block_entity_count != 0
            || self.source.palette.len() > 64
            || self.atlas.width > 256
            || self.atlas.regions.len() > 128
        {
            return false;
        }
        let small_grid = self.source.chunk_size.is_some_and(|size| size <= 64) || {
            let (x, y, z) = self.source.content_dimensions();
            x.max(y).max(z) <= 64
        };
        small_grid
            && (self.source.block_count <= 1024
                || (!self.config.cull_hidden_faces
                    && self.wet.iter().all(|wet| matches!(wet, builder::Wet::Dry))))
    }

    pub(super) fn mesh_at(&self, index: usize) -> Result<PreparedMesh, String> {
        let (coord, chunk, entities) = &self.source.chunks[index];
        let origin = self.source.origin_of(*coord);
        let bounds = if let Some(size) = self.source.chunk_size {
            let (min, max) = chunk_bounds(*coord, size);
            BoundingBox::new(min.map(|value| value as f32), max.map(|value| value as f32))
        } else {
            BoundingBox::from_points(
                chunk
                    .records(origin)
                    .map(|(pos, _)| [pos.x as f32, pos.y as f32, pos.z as f32])
                    .chain(entities.iter().map(|instance| {
                        let cell = instance.cell;
                        [cell.x as f32, cell.y as f32, cell.z as f32]
                    })),
            )
            .expect("Only occupied groups are retained")
        };
        // Unpack once, exactly sized: the mesher consumes absolute positions,
        // and a batch's blocks are a few hundred kilobytes either way.
        let mut blocks: Vec<(BlockPosition, u32)> = chunk.records(origin).collect();
        // Without culling, only the liquid pass reads neighbours in a classic
        // chunk. A waterlogged host also emits water and needs the full halo.
        let context = if self.config.cull_hidden_faces
            || self.shading.is_some()
            || blocks
                .iter()
                .any(|&(_, state)| !matches!(self.wet[state as usize], builder::Wet::Dry))
        {
            self.source.context(*coord)
        } else {
            Vec::new()
        };
        let light = self
            .shading
            .as_ref()
            .map(|shading| shading.light(self.source, &blocks, entities));
        let mut entities = Cow::Borrowed(entities.as_slice());
        if let Some(light::Light::Tiles(_)) = light {
            blocks.sort_by_key(|(position, _)| light::light_tile(*position));
            entities
                .to_mut()
                .sort_by_key(|entity| light::light_tile(entity.cell));
        }
        let shading = self
            .shading
            .as_ref()
            .zip(light.as_ref())
            .map(|(shading, light)| builder::Shading {
                states: &shading.states,
                water: shading.water,
                light,
            });
        let caps = self.shading.is_some();
        let params = builder::MeshParams {
            pack: self.pack,
            config: &self.config,
            shared_atlas: &self.atlas,
            palette: &self.source.palette,
            atlas_only: &self.atlas_only,
            plain: None,
            wet: &self.wet,
            blocks: &blocks,
            context: &context,
            entities: &entities,
            bounds,
            alias_missing_refs: false,
            font: self.font.as_ref(),
            shading: shading.as_ref(),
        };
        let mut mesh = builder::mesh(params, caps)?;
        mesh.chunk_coord = self.source.chunk_size.map(|_| *coord);
        Ok(mesh)
    }

    /// Memory-first windows share a 128K-entry context-allocation budget; speed
    /// mode uses the requested workers and refills consumed slots immediately.
    /// Both modes retain at most N outputs, including the one being consumed.
    /// Models have no fixed output-byte bound. Source, atlas and pack are
    /// borrowed, never copied.
    pub(super) fn consume(
        &mut self,
        thread_count: Option<u8>,
        speed_first: bool,
        mut consume: impl FnMut(PreparedMesh) -> Result<(), String>,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(count) = thread_count else {
            loop {
                current()?;
                let Some(mesh) = self.next() else {
                    return Ok(());
                };
                let mesh = mesh.map_err(|error| {
                    format!("This schematic is too detailed to preview: {error}")
                })?;
                consume(mesh)?;
            }
        };
        let admission = self.worker_admission(count, speed_first);
        crate::parallel::ordered(
            (self.index..self.source.chunk_count()).map(Ok),
            admission,
            speed_first,
            |index, cancelled| {
                crate::parallel::check_cancelled(cancelled)?;
                let mesh = self.mesh_at(index).map_err(|error| {
                    format!("This schematic is too detailed to preview: {error}")
                })?;
                crate::parallel::check_cancelled(cancelled)?;
                Ok(mesh)
            },
            consume,
            current,
        )?;
        self.index = self.source.chunk_count();
        Ok(())
    }

    fn worker_admission(&self, count: u8, speed_first: bool) -> usize {
        if speed_first {
            return usize::from(count);
        }
        let max_chunk = self
            .source
            .chunks
            .iter()
            .map(|(_, blocks, _)| blocks.len())
            .max()
            .unwrap_or(0);
        // Budget the largest core, its 27 neighbors, and Vec growth; an oversize
        // chunk runs alone in memory-first mode.
        let context_bound = max_chunk.saturating_mul(54).max(1);
        usize::from(count).min((128 * 1024 / context_bound).max(1))
    }
}

impl Iterator for ChunkMeshes<'_> {
    type Item = Result<PreparedMesh, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index == self.source.chunk_count() {
            return None;
        }
        let result = self.mesh_at(self.index);
        self.index += 1;
        Some(result)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.source.chunk_count() - self.index;
        (remaining, Some(remaining))
    }
}

pub(crate) fn mesher_config(config: &MeshConfig) -> MesherConfig {
    // Keep unspecified mesher settings at library defaults, then apply the
    // optional biome after mapping the public configuration.
    let mut result = MesherConfig {
        cull_hidden_faces: config.cull_hidden_faces,
        ambient_occlusion: config.ambient_occlusion,
        ao_intensity: config.ao_intensity,
        atlas_max_size: config.atlas_max_size,
        cull_occluded_blocks: config.cull_occluded_blocks,
        greedy_meshing: config.greedy_meshing,
        ..MesherConfig::default()
    };
    if let Some(biome) = &config.biome {
        result = result.with_biome(biome);
    }
    result
}

fn is_air(name: &str) -> bool {
    matches!(
        name,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
    )
}

/// Skins of placed player heads, in block-entity order. A head without a
/// profile keeps its plain block-state input and the mesher's default-skin
/// fallback.
fn head_profiles(region: &nucleation::Region) -> Vec<((i32, i32, i32), BlockState, PlayerProfile)> {
    region
        .block_entities
        .iter()
        .filter_map(|(position, entity)| {
            let state = region.get_block(position.0, position.1, position.2)?;
            if !player_heads::is_player_head(&state.name) {
                return None;
            }
            let profile = player_heads::read_profile(entity.nbt.as_ref())?;
            Some((position, state.clone(), profile))
        })
        .collect()
}

/// Board text of placed signs, in block-entity order. A sign without text
/// keeps its plain block-state input and renders a blank board.
fn sign_texts(region: &nucleation::Region) -> Vec<((i32, i32, i32), BlockState, SignText)> {
    region
        .block_entities
        .iter()
        .filter_map(|(position, entity)| {
            let state = region.get_block(position.0, position.1, position.2)?;
            if !sign_text::is_sign(&state.name) {
                return None;
            }
            let text = sign_text::read(entity.nbt.as_ref())?;
            Some((position, state.clone(), text))
        })
        .collect()
}

/// A stable identity for an [`InputBlock`], whose property map cannot key a
/// hash map on its own.
pub(crate) fn input_signature(block: &InputBlock) -> String {
    let mut pairs: Vec<_> = block.properties.iter().collect();
    pairs.sort_unstable();
    let mut signature = String::with_capacity(64);
    signature.push_str(&block.name);
    for (key, value) in pairs {
        signature.push('\u{0}');
        signature.push_str(key);
        signature.push('\u{1}');
        signature.push_str(value);
    }
    signature
}

/// Mirror the 16 sign steps between Java and the mesher. The same reflection
/// restores the Java value for shader rules. Leave fixed and invalid steps alone.
pub(crate) fn sign_rotation(rotation: &str) -> Option<String> {
    match rotation.parse::<u8>().ok()? {
        step @ (1..=7 | 9..=15) => Some((16 - step).to_string()),
        _ => None,
    }
}

pub(crate) fn block_state_to_input_block(state: &BlockState) -> InputBlock {
    let mut input = InputBlock::new(state.name.to_string());
    // A bare id denotes its default state. Explicit schematic properties win.
    if let Some(facts) = nucleation::blockpedia::get_block(&state.name) {
        for (key, value) in facts.default_state {
            input.properties.insert(key.to_string(), value.to_string());
        }
    }
    for (key, value) in &state.properties {
        input.properties.insert(key.to_string(), value.to_string());
    }
    // These always hold a water source, yet their states have no waterlogged property.
    if matches!(
        input.block_id(),
        "kelp" | "kelp_plant" | "seagrass" | "tall_seagrass" | "bubble_column"
    ) {
        input.properties.insert("waterlogged".into(), "true".into());
    }
    // Java sign rotation 4 faces west. schematic-mesher 0.2.2 turns it east.
    // Convert the board and its lettering together, never wall facings.
    if sign_text::is_sign(&state.name) {
        if let Some(rotation) = input.properties.get_mut("rotation")
            && let Some(reflected) = sign_rotation(rotation)
        {
            *rotation = reflected;
        }
        if state.name.ends_with("_wall_sign") || state.name.ends_with("_wall_hanging_sign") {
            input
                .properties
                .entry("facing".into())
                .or_insert_with(|| "north".into());
        }
    }
    input
}

/// Mesher name prefix of entity inputs.
const ENTITY_PREFIX: &str = "entity:";

/// Property naming the actual entity when the mesher draws it as another one.
const ENTITY_ID: &str = "entity_id";

/// The namespaced ID of the entity an input stands for, `None` for blocks.
fn entity_name(input: &InputBlock) -> Option<Cow<'_, str>> {
    let drawn = input.name.strip_prefix(ENTITY_PREFIX)?;
    Some(namespaced(
        input
            .properties
            .get(ENTITY_ID)
            .map_or(drawn, String::as_str),
    ))
}

fn namespaced(name: &str) -> Cow<'_, str> {
    if name.contains(':') {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("minecraft:{name}"))
    }
}

pub(crate) fn entity_to_input_block(entity: &Entity) -> InputBlock {
    let entity_id = entity.id.strip_prefix("minecraft:").unwrap_or(&entity.id);
    let mesher_id = match entity_id {
        "furnace_minecart"
        | "chest_minecart"
        | "tnt_minecart"
        | "hopper_minecart"
        | "spawner_minecart"
        | "command_block_minecart" => "minecart",
        id if id.ends_with("_chest_boat") || id.ends_with("_chest_raft") => "chest_boat",
        id if id.ends_with("_boat") || id.ends_with("_raft") => "boat",
        id => id,
    };
    let mut input = InputBlock::new(format!("{ENTITY_PREFIX}{mesher_id}"));
    if mesher_id != entity_id {
        input.properties.insert(ENTITY_ID.into(), entity_id.into());
    }
    // Item frames store their mount direction as a `Facing` byte, not as a
    // `Rotation` yaw: a floor or ceiling frame keeps yaw 0, so the yaw would
    // report a wall direction. `Rotation` stays the fallback for the frames
    // that carry no `Facing`.
    let item_frame = matches!(mesher_id, "item_frame" | "glow_item_frame");
    if item_frame {
        if let Some(NbtValue::Byte(facing)) = entity.nbt.get("Facing") {
            input
                .properties
                .insert("facing".into(), frame_facing(*facing).into());
        }
        if let Some(NbtValue::Byte(rotation)) = entity.nbt.get("ItemRotation") {
            input
                .properties
                .insert("item_rotation".into(), (*rotation as u8 & 7).to_string());
        }
    }
    if !input.properties.contains_key("facing")
        && let Some(NbtValue::List(rotation)) = entity.nbt.get("Rotation")
        && let Some(NbtValue::Float(yaw)) = rotation.first()
    {
        input
            .properties
            .insert("facing".into(), yaw_to_facing(*yaw).into());
    }
    if let Some(NbtValue::Compound(item)) = entity.nbt.get("Item")
        && let Some(NbtValue::String(id)) = item.get("id")
    {
        input.properties.insert("item".into(), id.clone());
    }
    if matches!(entity.nbt.get("IsBaby"), Some(NbtValue::Byte(1)))
        || matches!(entity.nbt.get("Age"), Some(NbtValue::Int(age)) if *age < 0)
    {
        input.properties.insert("is_baby".into(), "true".into());
    }
    if let Some(NbtValue::Byte(color)) = entity.nbt.get("Color") {
        input
            .properties
            .insert("color".into(), dye_color_name(*color as u8).into());
    }
    for pose_key in [
        "RightArmPose",
        "LeftArmPose",
        "RightLegPose",
        "LeftLegPose",
        "HeadPose",
        "BodyPose",
    ] {
        if let Some(NbtValue::List(angles)) = entity.nbt.get(pose_key) {
            use std::fmt::Write;
            let mut pose = String::new();
            for angle in angles {
                if let NbtValue::Float(angle) = angle {
                    if !pose.is_empty() {
                        pose.push(',');
                    }
                    write!(&mut pose, "{angle}").expect("writing to a String cannot fail");
                }
            }
            if !pose.is_empty() {
                input.properties.insert(pose_key.into(), pose);
            }
        }
    }
    if let Some(NbtValue::List(items)) = entity.nbt.get("ArmorItems") {
        for (index, property) in ["boots", "leggings", "chestplate", "helmet"]
            .iter()
            .enumerate()
        {
            if let Some(NbtValue::Compound(item)) = items.get(index)
                && let Some(NbtValue::String(id)) = item.get("id")
            {
                input.properties.insert((*property).into(), id.clone());
            }
        }
    }
    input
}

fn yaw_to_facing(yaw: f32) -> &'static str {
    let normalized = ((yaw % 360.0) + 360.0) % 360.0;
    if !(45.0..315.0).contains(&normalized) {
        "south"
    } else if (45.0..135.0).contains(&normalized) {
        "west"
    } else if (135.0..225.0).contains(&normalized) {
        "north"
    } else {
        "east"
    }
}

/// Item frame `Facing` byte: 0 down, 1 up, 2 north, 3 south, 4 west, 5 east.
/// schematic-mesher 0.2.0 mounts a `north` or a `south` frame on the opposite
/// block boundary, so the frame hangs one block face away from its wall. Swap
/// those two labels here to correct the mount. Remove with the upstream fix.
fn frame_facing(facing: i8) -> &'static str {
    match facing {
        0 => "down",
        1 => "up",
        2 => "south",
        3 => "north",
        4 => "west",
        5 => "east",
        _ => "south",
    }
}

fn dye_color_name(color: u8) -> &'static str {
    match color {
        0 => "white",
        1 => "orange",
        2 => "magenta",
        3 => "light_blue",
        4 => "yellow",
        5 => "lime",
        6 => "pink",
        7 => "gray",
        8 => "light_gray",
        9 => "cyan",
        10 => "purple",
        11 => "blue",
        12 => "brown",
        13 => "green",
        14 => "red",
        15 => "black",
        _ => "white",
    }
}

#[cfg(test)]
pub(crate) mod tests;
