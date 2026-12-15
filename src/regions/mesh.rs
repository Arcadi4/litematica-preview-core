//! Bridge one region mesh chunk to the mesher's shared-atlas path.

use nucleation::meshing::{MeshConfig, ResourcePackSource};
use schematic_mesher::resolver::ModelResolver;
use schematic_mesher::{BlockPosition, BoundingBox, InputBlock, MeshOutput};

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
    pub fluid_context: Option<&'a [(BlockPosition, &'a InputBlock)]>,
    pub entities: &'a [EntityInstance],
    pub bounds: BoundingBox,
    pub coord: (i32, i32, i32),
}

pub(crate) struct PaletteClasses {
    pub(crate) atlas_only: Vec<bool>,
    pub(crate) opaque: Vec<bool>,
    pub(crate) wet: Vec<Wet>,
}

/// Per-palette-state greedy, halo and liquid classification, one pass per state.
pub(crate) fn classify_palette(
    pack: &ResourcePackSource,
    palette: &[InputBlock],
) -> Result<PaletteClasses, String> {
    let classes = crate::parallel::shard_map(
        palette,
        || ModelResolver::new(pack.pack()),
        |resolver, block| builder::classify(pack.pack(), resolver, block),
    )?;
    Ok(PaletteClasses {
        atlas_only: classes.iter().map(|class| class.atlas_only).collect(),
        opaque: classes.iter().map(|class| class.opaque).collect(),
        wet: palette.iter().map(builder::wet).collect(),
    })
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
) -> Result<MeshOutput, String> {
    let config = meshing::mesher_config(config);
    let coord = view.coord;
    let bounds = view.bounds;
    let mut output = builder::mesh(MeshParams {
        pack: pack.pack(),
        config: &config,
        shared_atlas: atlas.atlas(),
        palette: view.palette,
        atlas_only: view.atlas_only,
        wet: view.wet,
        plain: Some(view.plain),
        blocks: view.blocks,
        context: view.context,
        fluid_context: view.fluid_context,
        entities: view.entities,
        bounds,
        alias_missing_refs: true,
        font: atlas.font.as_ref(),
    })?;
    output.chunk_coord = Some(coord);
    output.bounds = bounds;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use nucleation::BlockState;

    use super::*;
    use crate::PackAtlas;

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
        let PaletteClasses {
            atlas_only, wet, ..
        } = classify_palette(&pack, &palette).unwrap();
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
                fluid_context: None,
                entities: &[],
                bounds,
                coord: (0, 0, 0),
            },
        )
        .unwrap();
        assert_eq!(output.chunk_coord, Some((0, 0, 0)));
        assert_eq!(output.bounds, bounds);
        assert!(
            crate::parts(&output).next().is_some(),
            "the stone chunk produced no geometry"
        );
    }
}
