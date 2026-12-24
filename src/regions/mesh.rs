//! Bridge one region mesh chunk to the mesher's shared-atlas path.

use nucleation::meshing::{MeshConfig, ResourcePackSource};
use schematic_mesher::resolver::ModelResolver;
use schematic_mesher::{BlockPosition, BoundingBox, InputBlock};

use crate::batch::PreparedMesh;
use crate::meshing::{
    self, EntityInstance,
    builder::{self, MeshParams, Wet},
};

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
    };
    let mut prepared = if view.column_cuts {
        builder::mesh_columns(params)?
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

        let pack = crate::meshing::tests::test_pack();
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
            },
        )
        .unwrap();
        let batch = BatchPacker::new(None, 16, 0, f32::INFINITY)
            .pack_prepared(prepared)
            .unwrap();
        let mut dry_blend = false;
        for part in &batch.parts {
            match part.liquid {
                Some(Liquid::Water) => {
                    assert_eq!(part.alpha_mode, 2);
                    assert!(part.min[0] >= -0.5 && part.max[0] <= 0.5);
                    assert!(!dry_blend);
                }
                Some(Liquid::Lava) => {
                    assert_eq!(part.alpha_mode, 0);
                    assert!(part.min[0] >= 3.5 && part.max[0] <= 4.5);
                }
                None if part.alpha_mode == 2 => {
                    assert!(part.min[0] >= 7.5 && part.max[0] <= 8.5);
                    dry_blend = true;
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
            },
        )
        .unwrap();
        assert_eq!(output.chunk_coord, Some((0, 0, 0)));
        assert_eq!(output.bounds, bounds);
        assert!(!output.is_empty(), "the stone chunk produced no geometry");
    }
}
