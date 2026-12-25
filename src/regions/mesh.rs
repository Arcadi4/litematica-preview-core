//! Bridge one region mesh chunk to the mesher's shared-atlas path.

use std::sync::Arc;

use nucleation::meshing::{MeshConfig, ResourcePackSource};
use schematic_mesher::resolver::ModelResolver;
use schematic_mesher::{BlockPosition, BoundingBox, InputBlock};

use crate::batch::PreparedMesh;
use crate::meshing::{
    self, EntityInstance,
    builder::{self, MeshParams, Shading, StateMesher, StateShading, Wet},
    light::{Light, LightGrid, REACH, SkyTops},
};
use crate::shading::{BlockRule, ShaderRules};

use super::chunk::DecodedChunk;

/// Everything one mesh chunk contributes. Positions are absolute world blocks.
pub(crate) struct MeshChunkView<'a> {
    pub palette: &'a [InputBlock],
    pub atlas_only: &'a [bool],
    pub wet: &'a [Wet],
    /// `true` when the palette state carries board text the mesher strips.
    pub plain: &'a [bool],
    pub blocks: &'a [(BlockPosition, u32)],
    pub context: &'a [(BlockPosition, &'a InputBlock)],
    pub entities: &'a [EntityInstance],
    pub bounds: BoundingBox,
    pub coord: (i32, i32, i32),
    pub column_cuts: bool,
    pub caps: bool,
    /// Emits shader attributes, and then neither greedy textures nor caps.
    pub shading: Option<&'a Shading<'a>>,
}

/// What shader attributes need to know about a session's palette.
pub(crate) struct SessionShading {
    rules: Arc<dyn ShaderRules>,
    water: BlockRule,
    /// One entry per palette state, in palette order.
    states: Vec<StateShading>,
}

impl SessionShading {
    pub(crate) fn new(rules: Arc<dyn ShaderRules>) -> Self {
        Self {
            water: rules.block("minecraft:water", &[("level", "0")]),
            rules,
            states: Vec::new(),
        }
    }

    /// Adds the palette states that follow the known ones and returns a warning
    /// for each the mesher cannot draw. Such a state keeps its light and its
    /// water but shows no model, so it cannot blank every chunk of the session.
    pub(crate) fn extend(
        &mut self,
        pack: &ResourcePackSource,
        atlas: &crate::PackAtlas,
        config: &MeshConfig,
        blocks: &[InputBlock],
        wet: &[Wet],
    ) -> Result<Vec<String>, String> {
        let config = meshing::mesher_config(config);
        let (pack, shared_atlas) = (pack.pack(), atlas.atlas());
        let rules = &*self.rules;
        let mesher = || StateMesher::new(pack, &config, shared_atlas, true);
        let added: Vec<_> = blocks.iter().zip(wet).collect();
        let shaded = crate::parallel::shard_map(
            &added,
            &mesher,
            |state, &(block, wet)| -> Result<_, String> {
                let error = match state.shading(block, wet, rules) {
                    Ok(shading) => return Ok((shading, None)),
                    Err(error) => error,
                };
                // The failed build may have consumed the mesher's atlas copy.
                *state = mesher();
                // Fluids have no model quads, whatever the block is.
                let shading = state.shading(block, &Wet::Fluid, rules)?;
                let warning = format!(
                    "Block state {} could not be meshed and is not shown: {error}",
                    block.name
                );
                Ok((shading, Some(warning)))
            },
        )?
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let mut warnings = Vec::new();
        for (state, warning) in shaded {
            self.states.push(state);
            warnings.extend(warning);
        }
        Ok(warnings)
    }

    /// Light around the cells a chunk draws. `columns` holds every decoded
    /// source column within [`REACH`] of them; one left out counts as air.
    /// Nothing else decides the result, so neighbouring chunks agree at their
    /// border whichever is meshed first.
    pub(crate) fn light<'c>(
        &self,
        columns: impl Iterator<Item = ((i32, i32), &'c DecodedChunk)> + Clone,
        blocks: &[(BlockPosition, u32)],
        entities: &[EntityInstance],
    ) -> Light<'static> {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let drawn = blocks.iter().map(|(position, _)| *position);
        for cell in drawn.chain(entities.iter().map(|entity| entity.cell)) {
            for (axis, value) in [cell.x, cell.y, cell.z].into_iter().enumerate() {
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
            }
        }
        let min = min.map(|value| value.saturating_sub(REACH));
        let max = max.map(|value| value.saturating_add(REACH + 1));
        let states = &self.states;
        let cells_below = |top: i32| {
            let min = min.map(i64::from);
            let max = [max[0], top, max[2]].map(i64::from);
            columns
                .clone()
                .flat_map(move |(chunk, decoded)| decoded.cells_in(chunk, min, max))
                .map(move |(position, state)| (position, states[state as usize].light))
        };
        // Blocks above the grid still keep the sky out of it.
        let sky = SkyTops::collect(cells_below(i32::MAX));
        Light::Grid(LightGrid::flood(min, max, cells_below(max[1]), &sky))
    }

    pub(crate) fn with_light<'a>(&'a self, light: &'a Light<'a>) -> Shading<'a> {
        Shading {
            states: &self.states,
            water: self.water,
            light,
        }
    }
}

/// Per-palette-state greedy and liquid classification, one pass per state.
pub(crate) fn atlas_only_and_wet(
    pack: &ResourcePackSource,
    palette: &[InputBlock],
) -> Result<(Vec<bool>, Vec<Wet>), String> {
    let atlas_only = crate::parallel::shard_map(
        palette,
        || ModelResolver::new(pack.pack()),
        |resolver, block| builder::atlas_only(pack.pack(), resolver, block),
    )?;
    let wet = palette.iter().map(builder::wet).collect();
    Ok((atlas_only, wet))
}

/// Whether the palette state carries board text that the mesher strips.
pub(crate) fn is_plain(block: &InputBlock) -> bool {
    crate::meshing::sign_board::has_text(block)
}

/// Mesh one region chunk against the shared atlas. The atlas covers every tile
/// the palette can reference; a tile outside it fails the build.
pub(crate) fn mesh_chunk(
    pack: &ResourcePackSource,
    atlas: &crate::PackAtlas,
    config: &MeshConfig,
    view: MeshChunkView<'_>,
) -> Result<PreparedMesh, String> {
    let config = meshing::mesher_config(config);
    let coord = view.coord;
    let bounds = view.bounds;
    let params = MeshParams {
        pack: pack.pack(),
        config: &config,
        shared_atlas: atlas.atlas(),
        palette: view.palette,
        atlas_only: view.atlas_only,
        wet: view.wet,
        plain: Some(view.plain),
        blocks: view.blocks,
        context: view.context,
        entities: view.entities,
        bounds,
        alias_missing_refs: true,
        font: atlas.font.as_ref(),
        shading: view.shading,
    };
    let mut prepared = if view.column_cuts {
        builder::mesh_columns(params, view.caps)?
    } else {
        builder::mesh(params)?
    };
    prepared.chunk_coord = Some(coord);
    Ok(prepared)
}

#[cfg(test)]
mod tests {
    use nucleation::BlockState;

    use super::*;
    use crate::PackAtlas;

    #[test]
    fn blended_and_opaque_liquids_stay_separate_from_their_hosts_and_cut_walls() {
        use crate::{CutGroup, CutSide, Liquid, batch::BatchPacker};

        let mut pack = crate::meshing::tests::test_pack();
        let still = "block/water_still";
        pack.pack_mut().add_texture(
            "minecraft",
            still,
            schematic_mesher::resource_pack::TextureData::new(8, 16, vec![255; 8 * 16 * 4]),
        );
        let models = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let stone = &mut models.get_mut("block/stone").unwrap().elements[0];
        for face in stone.faces.values_mut() {
            face.texture = still.into();
        }
        let states = [
            BlockState::new("minecraft:stone").with_property("waterlogged", "true"),
            BlockState::new("minecraft:lava"),
            BlockState::new("minecraft:glass"),
            BlockState::new("minecraft:stone"),
        ];
        let atlas = PackAtlas::build_for_states(&pack, &states, 2_048).unwrap();
        let palette = states.map(|state| meshing::block_state_to_input_block(&state));
        let (atlas_only, wet) = atlas_only_and_wet(&pack, &palette).unwrap();
        let mut blocks = Vec::new();
        for y in -3..=0 {
            for (index, x) in [0, 4, 8, 15].into_iter().enumerate() {
                blocks.push((BlockPosition::new(x, y, 0), index as u32));
            }
        }
        let mut context: Vec<_> = blocks
            .iter()
            .map(|&(p, state)| (p, &palette[state as usize]))
            .collect();
        context.push((BlockPosition::new(-1, -3, 0), &palette[0]));
        context.push((BlockPosition::new(4, -3, -1), &palette[1]));
        let prepared = mesh_chunk(
            &pack,
            &atlas,
            &crate::mesh_config(),
            MeshChunkView {
                palette: &palette,
                atlas_only: &atlas_only,
                wet: &wet,
                plain: &[false; 4],
                blocks: &blocks,
                context: &context,
                entities: &[],
                bounds: BoundingBox::new([0.0, -64.0, 0.0], [16.0, 320.0, 16.0]),
                coord: (0, 0, 0),
                column_cuts: true,
                caps: true,
                shading: None,
            },
        )
        .unwrap();
        let batch = BatchPacker::new(None, 16, 0, f32::INFINITY)
            .pack_prepared(prepared, Some(pack.pack()))
            .unwrap();
        let mut dry_blend = false;
        for part in &batch.parts {
            match part.liquid {
                Some(Liquid::Water) => {
                    assert_eq!(part.alpha_mode, 2);
                    assert!(part.min[0] >= -0.5 && part.max[0] <= 0.5);
                    assert!(part.cap || !dry_blend);
                }
                Some(Liquid::Lava) => {
                    assert_eq!(part.alpha_mode, 0);
                    assert!(part.min[0] >= 3.5 && part.max[0] <= 4.5);
                    if part.cap {
                        assert_eq!(part.texture_index, 0, "missing still uses the atlas");
                    }
                }
                None if part.alpha_mode == 2 => {
                    assert!(part.min[0] >= 7.5 && part.max[0] <= 8.5);
                    dry_blend |= !part.cap;
                }
                None => {}
            }
        }
        assert!(dry_blend);
        assert!(batch.parts.iter().any(|part| {
            part.cut_side == CutSide::NegX
                && part.cut_group == CutGroup::Water
                && part.liquid == Some(Liquid::Water)
        }));
        for liquid in [Some(Liquid::Water), Some(Liquid::Lava)] {
            let ranges: Vec<_> = batch
                .caps
                .iter()
                .filter(|range| batch.parts[range.part].liquid == liquid)
                .map(|range| (range.layer, range.first_index, range.index_count))
                .collect();
            assert_eq!(ranges, [(-3, 0, 6), (-2, 6, 6), (-1, 12, 6)]);
        }
        let dry = batch
            .parts
            .iter()
            .find(|part| part.cap && part.liquid.is_none() && part.alpha_mode == 0)
            .unwrap();
        assert_eq!((dry.min[0], dry.max[0]), (-0.5, 15.5));
        assert_eq!(dry.index_count, 3 * 2 * 6);
        let water = batch
            .parts
            .iter()
            .find(|part| part.cap && part.liquid == Some(Liquid::Water))
            .unwrap();
        assert_ne!(dry.texture_index, water.texture_index);
        let size = |index| {
            let texture = batch.textures.iter().find(|t| t.index == index).unwrap();
            (texture.width, texture.height)
        };
        assert_eq!(size(dry.texture_index), (8, 16));
        assert_eq!(size(water.texture_index), (8, 8));
    }

    #[test]
    fn a_stone_chunk_meshes_against_the_pack_atlas() {
        let pack = ResourcePackSource::builtin_procedural();
        if pack.pack().texture_count() == 0 {
            return;
        }
        let state = BlockState::new("minecraft:stone");
        let atlas = PackAtlas::build_for_states(&pack, std::slice::from_ref(&state), 2_048)
            .expect("builtin stone atlas");
        let palette = vec![meshing::block_state_to_input_block(&state)];
        let (atlas_only, wet) = atlas_only_and_wet(&pack, &palette).unwrap();
        let plain: Vec<bool> = palette.iter().map(is_plain).collect();
        let position = BlockPosition::new(0, 0, 0);
        let blocks = [(position, 0)];
        let context = [(position, &palette[0])];
        let bounds = BoundingBox::new([0.0; 3], [16.0; 3]);
        let output = mesh_chunk(
            &pack,
            &atlas,
            &crate::mesh_config(),
            MeshChunkView {
                palette: &palette,
                atlas_only: &atlas_only,
                wet: &wet,
                plain: &plain,
                blocks: &blocks,
                context: &context,
                entities: &[],
                bounds,
                coord: (0, 0, 0),
                column_cuts: false,
                caps: false,
                shading: None,
            },
        )
        .unwrap();
        assert_eq!(output.chunk_coord, Some((0, 0, 0)));
        assert_eq!(output.bounds, bounds);
        assert!(!output.is_empty(), "the stone chunk produced no geometry");
    }
}
