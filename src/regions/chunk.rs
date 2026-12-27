//! Chunk conversion from nucleation's Anvil parser into session palette data.

use std::collections::HashMap;
use std::io::Cursor;

use nucleation::formats::anvil::{ChunkData, RegionReader};
use nucleation::meshing::player_heads::{self, PlayerProfile};
use nucleation::{BlockState, Entity};
use schematic_mesher::{BlockPosition, InputBlock};

use crate::meshing::light::{LightCell, SkyTile};
use crate::meshing::{self, EntityInstance};
use crate::sign_text::{self, SignText};

use super::records::SECTOR_BYTES;

/// Reserved session palette index for every air state.
pub(crate) const AIR_INDEX: u16 = 0;
/// Cells in one 16-high chunk section.
pub(crate) const SECTION_CELLS: usize = 4096;

/// Global palette shared by every decoded source chunk in a session.
pub(crate) struct SessionPalette {
    pub blocks: Vec<InputBlock>,
    inputs: HashMap<String, u32>,
}

impl SessionPalette {
    pub(crate) fn new() -> Self {
        let air = meshing::block_state_to_input_block(&BlockState::new("minecraft:air"));
        let mut inputs = HashMap::new();
        inputs.insert(meshing::input_signature(&air), u32::from(AIR_INDEX));
        Self {
            blocks: vec![air],
            inputs,
        }
    }

    pub(crate) fn index_of(&mut self, block: InputBlock) -> Result<u32, String> {
        let signature = meshing::input_signature(&block);
        if let Some(&index) = self.inputs.get(&signature) {
            return Ok(index);
        }
        let index = u32::try_from(self.blocks.len())
            .map_err(|_| "The region set has too many block states.".to_string())?;
        self.blocks
            .try_reserve(1)
            .map_err(|error| error.to_string())?;
        self.blocks.push(block);
        self.inputs.insert(signature, index);
        Ok(index)
    }
}

/// One source chunk converted to absolute section Y indices; cell 0 is air.
pub(crate) struct DecodedChunk {
    pub sections: HashMap<i32, Box<[u16; SECTION_CELLS]>>,
    pub entities: Vec<EntityInstance>,
    pub block_entities: Vec<BlockPosition>,
    /// Built on the first shaded read, after the palette has been resolved.
    pub sky: Option<Box<SkyTile>>,
}

impl DecodedChunk {
    pub(crate) fn bytes(&self) -> usize {
        self.sections.len() * SECTION_CELLS * 2
            + std::mem::size_of_val(self.entities.as_slice())
            + std::mem::size_of_val(self.block_entities.as_slice())
            + self.sky.as_deref().map_or(0, std::mem::size_of_val)
            + 64
    }

    /// Include all sections, even those above the current light grid. Return
    /// only the additional bytes retained by this call.
    pub(crate) fn cache_sky(&mut self, light: impl Fn(u32) -> LightCell) -> usize {
        if self.sky.is_some() || self.sections.is_empty() {
            return 0;
        }
        let mut sky: Box<SkyTile> = Box::new([None; 256]);
        for (&section, cells) in &self.sections {
            for (offset, layer) in cells.as_chunks::<256>().0.iter().enumerate() {
                let y = section * 16 + offset as i32;
                for (top, &index) in sky.iter_mut().zip(layer) {
                    if index != AIR_INDEX {
                        *top = (*top).max(light(u32::from(index)).sky_top(y));
                    }
                }
            }
        }
        self.sky = Some(sky);
        std::mem::size_of::<SkyTile>()
    }

    /// The occupied cells with `min <= position < max` and their palette
    /// indices, in runs along x. `chunk` is this column's own coordinate.
    pub(crate) fn cells_in(
        &self,
        chunk: (i32, i32),
        min: [i64; 3],
        max: [i64; 3],
    ) -> impl Iterator<Item = (BlockPosition, u32)> {
        let overlap = move |axis: usize, origin: i64| {
            let offset = |bound: i64| (bound - origin).clamp(0, 16) as usize;
            offset(min[axis])..offset(max[axis])
        };
        let origin_x = i64::from(chunk.0) * 16;
        let origin_z = i64::from(chunk.1) * 16;
        let (xs, zs) = (overlap(0, origin_x), overlap(2, origin_z));
        self.sections.iter().flat_map(move |(&section_y, cells)| {
            let (xs, zs) = (xs.clone(), zs.clone());
            let origin_y = i64::from(section_y) * 16;
            overlap(1, origin_y).flat_map(move |y| {
                let xs = xs.clone();
                zs.clone().flat_map(move |z| {
                    let row = (y * 16 + z) * 16;
                    xs.clone().filter_map(move |x| {
                        let index = cells[row + x];
                        (index != AIR_INDEX).then(|| {
                            let position = BlockPosition::new(
                                (origin_x + x as i64) as i32,
                                (origin_y + y as i64) as i32,
                                (origin_z + z as i64) as i32,
                            );
                            (position, u32::from(index))
                        })
                    })
                })
            })
        })
    }
}

pub(crate) struct HeadOverride {
    pub state: BlockState,
    pub profile: PlayerProfile,
}

pub(crate) struct SignOverride {
    pub state: BlockState,
    pub text: SignText,
}

/// Block entities that replace their plain block state with per-instance data.
pub(crate) struct ChunkOverrides {
    pub heads: HashMap<(i32, i32, i32), HeadOverride>,
    pub signs: HashMap<(i32, i32, i32), SignOverride>,
}

fn is_air(name: &str) -> bool {
    matches!(
        name,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
    )
}

pub(crate) fn block_state_at(chunk: &ChunkData, position: (i32, i32, i32)) -> Option<&BlockState> {
    let (x, y, z) = position;
    for section in &chunk.sections {
        let base = i32::from(section.y) * 16;
        if y < base || y >= base + 16 {
            continue;
        }
        let index = ((y - base) * 256 + z.rem_euclid(16) * 16 + x.rem_euclid(16)) as usize;
        let palette_index = *section.block_states.get(index)? as usize;
        return section.palette.get(palette_index);
    }
    None
}

/// Collect the player-head profiles and sign text placed in one chunk.
pub(crate) fn chunk_overrides(chunk: &ChunkData) -> ChunkOverrides {
    let mut overrides = ChunkOverrides {
        heads: HashMap::new(),
        signs: HashMap::new(),
    };
    for entity in &chunk.block_entities {
        let Some(state) = block_state_at(chunk, entity.position) else {
            continue;
        };
        if player_heads::is_player_head(&state.name) {
            if let Some(profile) = player_heads::read_profile(entity.nbt.as_ref()) {
                overrides.heads.insert(
                    entity.position,
                    HeadOverride {
                        state: state.clone(),
                        profile,
                    },
                );
            }
        } else if sign_text::is_sign(&state.name)
            && let Some(text) = sign_text::read(entity.nbt.as_ref())
        {
            overrides.signs.insert(
                entity.position,
                SignOverride {
                    state: state.clone(),
                    text,
                },
            );
        }
    }
    overrides
}

/// Parse one raw region record off the coordinator. The record is a full
/// Anvil record: a big-endian length prefix, one compression byte, and payload.
pub(crate) fn parse_record(
    record: Vec<u8>,
    region: (i32, i32),
    chunk: (i32, i32),
) -> Result<Option<ChunkData>, String> {
    if record.len() < 5 {
        return Err(format!(
            "Chunk ({}, {}) has a truncated record header.",
            chunk.0, chunk.1
        ));
    }
    let compression = record[4];
    if compression == 4 {
        return Err(format!(
            "Chunk ({}, {}) was not transcoded from LZ4.",
            chunk.0, chunk.1
        ));
    }
    if !matches!(compression, 1..=3) {
        return Err(format!(
            "Chunk ({}, {}) uses unknown compression {compression}.",
            chunk.0, chunk.1
        ));
    }
    let declared = u32::from_be_bytes([record[0], record[1], record[2], record[3]]) as usize;
    if declared + 4 != record.len() {
        return Err(format!(
            "Chunk ({}, {}) has a record length that does not match its data.",
            chunk.0, chunk.1
        ));
    }
    let local_x = chunk.0 - region.0 * 32;
    let local_z = chunk.1 - region.1 * 32;
    if !(0..32).contains(&local_x) || !(0..32).contains(&local_z) {
        return Ok(None);
    }
    let sectors = record.len().div_ceil(SECTOR_BYTES);
    let index = (local_z * 32 + local_x) as usize;
    let mut image = vec![0u8; 2 * SECTOR_BYTES];
    let entry = index * 4;
    image[entry..entry + 3].copy_from_slice(&2u32.to_be_bytes()[1..4]);
    // The reader only needs a count above zero, and rejects oversized records by their length.
    image[entry + 3] = sectors.min(255) as u8;
    image.extend_from_slice(&record);
    image.resize(2 * SECTOR_BYTES + sectors * SECTOR_BYTES, 0);
    let mut reader = RegionReader::new(Cursor::new(image), region.0, region.1)
        .map_err(|error| format!("region image: {error}"))?;
    let parsed = reader.read_chunk(chunk.0, chunk.1).map_err(|error| {
        format!(
            "Chunk ({}, {}) could not be parsed: {error}",
            chunk.0, chunk.1
        )
    })?;
    Ok(parsed.map(|mut data| {
        data.x = chunk.0;
        data.z = chunk.1;
        data
    }))
}

pub(crate) fn decode_chunk(
    chunk: &ChunkData,
    palette: &mut SessionPalette,
) -> Result<DecodedChunk, String> {
    let overrides = chunk_overrides(chunk);
    let replaced = override_indices(&overrides, palette)?;
    let chunk_x = chunk.x * 16;
    let chunk_z = chunk.z * 16;
    let mut sections: HashMap<i32, Box<[u16; SECTION_CELLS]>> = HashMap::new();

    for section in &chunk.sections {
        if section.palette.is_empty() {
            continue;
        }
        let mut remap = Vec::with_capacity(section.palette.len());
        for state in &section.palette {
            remap.push(if is_air(&state.name) {
                AIR_INDEX
            } else {
                cell_index(palette.index_of(meshing::block_state_to_input_block(state))?)?
            });
        }
        if remap.iter().all(|&index| index == AIR_INDEX) {
            continue;
        }
        let base_y = i32::from(section.y) * 16;
        let mut cells = Box::new([0u16; SECTION_CELLS]);
        let mut occupied = false;
        for cell in 0..SECTION_CELLS {
            let palette_index = *section
                .block_states
                .get(cell)
                .ok_or("A chunk section is missing block state data.")?
                as usize;
            let index = *remap
                .get(palette_index)
                .ok_or("A chunk section has an invalid palette index.")?;
            if index == AIR_INDEX {
                continue;
            }
            occupied = true;
            let position = (
                chunk_x + (cell % 16) as i32,
                base_y + (cell / 256) as i32,
                chunk_z + ((cell / 16) % 16) as i32,
            );
            cells[cell] = replaced.get(&position).copied().unwrap_or(index);
        }
        if occupied {
            sections.insert(i32::from(section.y), cells);
        }
    }

    let mut entities = Vec::with_capacity(chunk.entities.len());
    for entity in &chunk.entities {
        entities.push(entity_instance(entity, palette)?);
    }
    let block_entities: Vec<BlockPosition> = chunk
        .block_entities
        .iter()
        .map(|entity| BlockPosition::new(entity.position.0, entity.position.1, entity.position.2))
        .collect();
    Ok(DecodedChunk {
        sections,
        entities,
        block_entities,
        sky: None,
    })
}

/// Session palette index for a head or sign override at its position.
fn override_indices(
    overrides: &ChunkOverrides,
    palette: &mut SessionPalette,
) -> Result<HashMap<(i32, i32, i32), u16>, String> {
    let mut indices = HashMap::new();
    for (position, head) in &overrides.heads {
        let mut block = meshing::block_state_to_input_block(&head.state);
        player_heads::apply_profile(&mut block, &head.profile);
        indices.insert(*position, cell_index(palette.index_of(block)?)?);
    }
    for (position, sign) in &overrides.signs {
        let mut block = meshing::block_state_to_input_block(&sign.state);
        sign_text::apply(&mut block, &sign.text);
        indices.insert(*position, cell_index(palette.index_of(block)?)?);
    }
    Ok(indices)
}

fn cell_index(index: u32) -> Result<u16, String> {
    u16::try_from(index).map_err(|_| "The region set has too many block states.".to_string())
}

fn entity_instance(
    entity: &Entity,
    palette: &mut SessionPalette,
) -> Result<EntityInstance, String> {
    let (x, y, z) = entity.position;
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
    let index = palette.index_of(meshing::entity_to_input_block(entity))?;
    Ok(EntityInstance {
        cell: BlockPosition::new(cell_x, cell_y, cell_z),
        offset: [
            (remainder_x - 0.5) as f32,
            remainder_y as f32,
            (remainder_z - 0.5) as f32,
        ],
        index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::records::fixtures::{chunk_nbt, zlib_record};

    #[test]
    fn an_oversized_record_reports_the_readers_error() {
        let record = crate::regions::records::fixtures::record(3, &vec![0; 2 << 20]);
        let error = parse_record(record, (0, 0), (2, 3)).err().unwrap();
        assert!(
            error.starts_with("Chunk (2, 3) ") && error.contains("MCA sector limit"),
            "{error}"
        );
    }

    #[test]
    fn a_chunk_decodes_into_absolute_sections() {
        let record = zlib_record(&chunk_nbt(
            2,
            3,
            &[
                ([0, 0, 0], "minecraft:stone"),
                ([15, 0, 15], "minecraft:stone"),
            ],
        ));
        let parsed = parse_record(record, (0, 0), (2, 3))
            .expect("the record parses")
            .expect("the chunk is present");
        let mut palette = SessionPalette::new();
        assert!(palette.blocks[usize::from(AIR_INDEX)].is_air());
        let decoded = decode_chunk(&parsed, &mut palette).expect("the chunk converts");
        assert_eq!(palette.blocks.len(), 2);
        let cells = decoded
            .sections
            .get(&0)
            .expect("section 0 holds both blocks");
        assert_eq!(cells[0], 1);
        assert_eq!(cells[255], 1);
        assert_eq!(cells.iter().filter(|&&cell| cell != AIR_INDEX).count(), 2);
        assert_eq!(decoded.bytes(), SECTION_CELLS * 2 + 64);
    }

    #[test]
    fn sky_is_cached_once_across_negative_and_positive_sections() {
        use crate::meshing::light::light_cell;

        let stone = light_cell(&InputBlock::new("minecraft:stone"));
        let slab =
            light_cell(&InputBlock::new("minecraft:oak_slab").with_property("type", "bottom"));
        let mut below = Box::new([AIR_INDEX; SECTION_CELLS]);
        below[255] = 1;
        below[1] = 1;
        let mut above = Box::new([AIR_INDEX; SECTION_CELLS]);
        above[1] = 2;
        let mut decoded = DecodedChunk {
            sections: HashMap::from([(-1, below), (10, above)]),
            entities: Vec::new(),
            block_entities: Vec::new(),
            sky: None,
        };
        let before = decoded.bytes();
        let added = decoded.cache_sky(|index| if index == 1 { stone } else { slab });
        assert_eq!(decoded.bytes() - before, added);
        assert_eq!(decoded.cache_sky(|_| panic!("rescanned the column")), 0);
        let sky = decoded.sky.as_deref().unwrap();
        assert_eq!(sky[255], Some(-16));
        assert_eq!(sky[1], Some(159));
        assert_eq!(sky[16], None);
    }
}
