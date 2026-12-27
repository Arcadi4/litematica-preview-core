//! Bounded geometry emission through schematic-mesher's public API.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use rustc_hash::{FxHashMap, FxHashSet};
use schematic_mesher::atlas::AtlasRegion;
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::mesher::{
    Mesh,
    element::MeshBuilder,
    entity::{detect_block_entity, detect_mob},
    face_culler::{FaceCuller, get_ao_neighbors},
    liquid,
};
use schematic_mesher::resolver::{ModelResolver, StateResolver};
use schematic_mesher::resource_pack::{ModelFace, TextureData};
use schematic_mesher::{
    BlockPosition, BoundingBox, Direction, InputBlock, MeshLayer, MesherConfig, ResourcePack,
    TextureAtlas,
};

use super::EntityInstance;
use super::light::{Light, LightCell, light_cell};
use crate::batch::{
    CapLayer, ClassicGeometry, CutGroup, CutSide, Liquid, PreparedMesh, ShadedPart, TaggedLayer,
    TextureKey,
};
use crate::shaded_caps::{CapCollector, SURFACE_STRIDE, ShadedCaps, ShadedFace};
use crate::shading::{
    BlockRule, PartClass, QuadSource, RenderLayer, ShaderLayer, ShaderRules, Surface, plane_normal,
};

mod classic;
mod cuts;
mod quad;
mod shaded;
mod state;

pub(super) use cuts::*;
use quad::*;
pub(crate) use shaded::Shading;
pub(crate) use state::*;

/// Greedy materials have no alpha-test layer. States that can emit a binary-alpha
/// face remain in the atlas builder, while their opaque faces stay identical.
/// Missing textures use the atlas sentinel rather than an empty greedy texture.
///
/// `resolver` is shared by the caller across the whole palette, so each
/// distinct model inheritance chain resolves and merges once for the build
/// instead of once per palette state; the blockstate side is a lookup plus a
/// property match, which is the same work `resolve_block` would do.
pub(crate) fn atlas_only(
    pack: &ResourcePack,
    resolver: &ModelResolver,
    block: &InputBlock,
) -> bool {
    let Ok(variants) = StateResolver::new(pack).resolve(block) else {
        return true;
    };
    let Ok(models) = variants
        .iter()
        .map(|variant| resolver.resolve(&variant.model))
        .collect::<Result<Vec<_>, _>>()
    else {
        return true;
    };
    models.iter().any(|model| {
        let textures = resolver.resolve_textures(model);
        model.elements.iter().any(|element| {
            element.faces.values().any(|face| {
                pack.get_texture(face_texture(face, &textures))
                    .is_none_or(|texture| texture.has_transparency() && !texture.has_translucency())
            })
        })
    })
}

/// The texture path the mesher resolves a model face to.
fn face_texture<'a>(face: &'a ModelFace, textures: &'a HashMap<String, String>) -> &'a str {
    face.texture
        .strip_prefix('#')
        .map_or(face.texture.as_str(), |key| {
            textures.get(key).map_or("block/missing", String::as_str)
        })
}

/// How a palette state meets water.
pub(crate) enum Wet {
    Dry,
    /// A water or lava block.
    Fluid,
    /// A block holding a water source, kept here without that water.
    Waterlogged(InputBlock),
}

pub(crate) fn wet(block: &InputBlock) -> Wet {
    if liquid::FluidState::from_block(block).is_some() {
        return Wet::Fluid;
    }
    if !liquid::is_waterlogged(block) {
        return Wet::Dry;
    }
    let mut dry = super::sign_board::strip(block).unwrap_or_else(|| block.clone());
    dry.properties.insert("waterlogged".into(), "false".into());
    Wet::Waterlogged(dry)
}

/// The borrowed inputs for one mesh build, named at the call site.
pub(crate) struct MeshParams<'a> {
    pub(crate) pack: &'a ResourcePack,
    pub(crate) config: &'a MesherConfig,
    pub(crate) shared_atlas: &'a TextureAtlas,
    pub(crate) palette: &'a [InputBlock],
    pub(crate) atlas_only: &'a [bool],
    /// Sign-board flags, one per palette entry, precomputed by the caller.
    pub(crate) plain: Option<&'a [bool]>,
    pub(crate) wet: &'a [Wet],
    pub(crate) blocks: &'a [(BlockPosition, u32)],
    /// Blocks and their one-cell halo, borrowing entries directly from `palette`.
    pub(crate) context: &'a [(BlockPosition, &'a InputBlock)],
    pub(crate) entities: &'a [EntityInstance],
    pub(crate) bounds: BoundingBox,
    /// Point refs the shared atlas cannot know about at the missing tile
    /// instead of repacking. Sessions need this; other callers keep the strict
    /// "no late atlas change" behavior.
    pub(crate) alias_missing_refs: bool,
    /// ASCII advances measured once for the shared atlas.
    pub(crate) font: Option<&'a super::sign_board::Metrics>,
    /// Emits shader attributes. Such a mesh has no greedy textures and samples
    /// the shared atlas for everything but font pages.
    pub(crate) shading: Option<&'a Shading<'a>>,
}

pub(crate) fn mesh(params: MeshParams<'_>, caps: bool) -> Result<PreparedMesh, String> {
    build(params, false, caps)
}

pub(crate) fn mesh_columns(params: MeshParams<'_>, caps: bool) -> Result<PreparedMesh, String> {
    build(params, true, caps)
}

fn build(params: MeshParams<'_>, column_cuts: bool, caps: bool) -> Result<PreparedMesh, String> {
    let MeshParams {
        pack,
        config,
        shared_atlas,
        palette,
        atlas_only,
        plain: plain_flags,
        wet,
        blocks,
        context,
        entities,
        bounds,
        alias_missing_refs,
        font,
        shading,
    } = params;
    // All halo entries participate in neighbor queries; only `blocks` are emitted.
    if config.cull_hidden_faces {
        validate_culler_grid(context)?;
    }
    // Dry classic builds have no liquid heights to sample. Check the precomputed
    // state flags instead of parsing every block name and property in the halo.
    let liquids: FxHashMap<_, _> = if !column_cuts
        && shading.is_none()
        && blocks
            .iter()
            .all(|&(_, i)| matches!(wet[i as usize], Wet::Dry))
    {
        FxHashMap::default()
    } else {
        context
            .iter()
            .copied()
            .filter(|(_, block)| {
                liquid::FluidState::from_block(block).is_some() || liquid::is_waterlogged(block)
            })
            .collect()
    };
    let mut atlas_config = config.clone();
    atlas_config.greedy_meshing = false;
    let source_water = InputBlock::new("minecraft:water").with_property("level", "0");
    // The mesher draws the plain board tile; a separate pass draws its letters.
    // Shaded states already have the stripped boards for the entire stream.
    let boards = match shading {
        Some(shading) => Boards::Shaded(shading.states),
        None => Boards::Classic(match plain_flags {
            Some(flags) => palette
                .iter()
                .zip(flags)
                .map(|(block, &board)| board.then(|| super::sign_board::strip(block)).flatten())
                .collect(),
            None => palette.iter().map(super::sign_board::strip).collect(),
        }),
    };
    let passes = Passes {
        pack,
        config,
        atlas_config: &atlas_config,
        shared_atlas,
        palette,
        atlas_only,
        wet,
        boards,
        source_water: &source_water,
        liquids: (!liquids.is_empty()).then_some(&liquids),
        alias_missing_refs,
        caps,
    };
    let (culler, cuts) = {
        // Use the same visible neighbours for face culling, AO and edge passes.
        // Liquid heights above still see water in hosts without a model.
        let filtered = shading
            .filter(|_| config.cull_hidden_faces)
            .and_then(|shading| passes.visible_context(context, shading.states));
        let context = filtered.as_deref().unwrap_or(context);
        let culler = config
            .cull_hidden_faces
            .then(|| FaceCuller::new(pack, context));
        // Edge faces see only fluids beyond the cut, so they stay closed while
        // the neighbouring column is absent and water still joins across it.
        let cuts = column_cuts
            .then(|| ColumnCuts::new(blocks, context, palette, wet, &bounds, &source_water));
        (culler, cuts)
    };
    let cut_culler = cuts
        .as_ref()
        .filter(|_| config.cull_hidden_faces)
        .map(|cuts| FaceCuller::new(pack, &cuts.context));
    let input = Build {
        passes: &passes,
        blocks,
        entities,
        culler: culler.as_ref(),
        cuts: cuts.as_ref(),
        cut_culler: cut_culler.as_ref(),
        font,
        bounds,
    };
    match shading {
        Some(shading) => shaded::build(input, shading, &liquids),
        None => classic::build(input),
    }
}

/// Geometry to emit and the two neighbourhoods used for its faces.
struct Build<'a> {
    passes: &'a Passes<'a>,
    blocks: &'a [(BlockPosition, u32)],
    entities: &'a [EntityInstance],
    culler: Option<&'a FaceCuller<'a>>,
    cuts: Option<&'a ColumnCuts<'a>>,
    cut_culler: Option<&'a FaceCuller<'a>>,
    font: Option<&'a super::sign_board::Metrics>,
    bounds: BoundingBox,
}

enum Boards<'a> {
    Classic(Vec<Option<InputBlock>>),
    Shaded(&'a [StateShading]),
}

/// Inputs shared by every builder pass of one build.
struct Passes<'a> {
    pack: &'a ResourcePack,
    config: &'a MesherConfig,
    atlas_config: &'a MesherConfig,
    shared_atlas: &'a TextureAtlas,
    palette: &'a [InputBlock],
    atlas_only: &'a [bool],
    wet: &'a [Wet],
    boards: Boards<'a>,
    /// Whether a cut can expose blocks that others enclose.
    caps: bool,
    source_water: &'a InputBlock,
    liquids: Option<&'a FxHashMap<BlockPosition, &'a InputBlock>>,
    alias_missing_refs: bool,
}

impl<'a> Passes<'a> {
    /// Missing models cannot hide their neighbours. Resolve halo entries by
    /// their palette reference, since they have no corresponding drawn block.
    /// Keep the original slice unless this particular build needs a change.
    fn visible_context(
        &self,
        context: &[(BlockPosition, &'a InputBlock)],
        states: &[StateShading],
    ) -> Option<Vec<(BlockPosition, &'a InputBlock)>> {
        let missing = |block: &InputBlock| {
            self.palette
                .element_offset(block)
                .filter(|&state| states[state].missing)
        };
        let first = context
            .iter()
            .position(|&(_, block)| missing(block).is_some())?;
        let mut kept = Vec::with_capacity(context.len());
        kept.extend_from_slice(&context[..first]);
        kept.extend(context[first..].iter().filter_map(|&(position, block)| {
            match missing(block) {
                Some(state) => matches!(self.wet[state], Wet::Waterlogged(_))
                    .then_some((position, self.source_water)),
                None => Some((position, block)),
            }
        }));
        Some(kept)
    }

    fn plain(&self, state: usize) -> Option<&InputBlock> {
        match &self.boards {
            Boards::Classic(boards) => boards[state].as_ref(),
            Boards::Shaded(states) => states[state].plain.as_deref(),
        }
    }

    /// What the mesher draws for a state: its fluid, or its block without water
    /// and board text.
    fn block(&self, fluids: bool, state: usize) -> &InputBlock {
        match &self.wet[state] {
            Wet::Waterlogged(_) if fluids => self.source_water,
            Wet::Waterlogged(dry) => dry,
            _ => self.plain(state).unwrap_or(&self.palette[state]),
        }
    }

    fn fluid_color(&self, fluid: liquid::FluidType) -> [f32; 4] {
        match fluid {
            liquid::FluidType::Water => {
                let [r, g, b, _] = self.config.tint_provider.colors().water;
                [r, g, b, 0.8]
            }
            liquid::FluidType::Lava => [1.0; 4],
        }
    }
}

/// Reject padded culler bounds, dimensions, and address space that cannot be
/// represented before entering the dense unchecked culler. The host's optional
/// worker memory limit remains the physical-memory budget.
fn validate_culler_grid(context: &[(BlockPosition, &InputBlock)]) -> Result<(), String> {
    if context.is_empty() {
        return Ok(());
    }
    let mut min = [i32::MAX; 3];
    let mut max = [i32::MIN; 3];
    for (pos, _) in context {
        for (axis, value) in [pos.x, pos.y, pos.z].into_iter().enumerate() {
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    let mut volume = 1usize;
    for axis in 0..3 {
        let padded_min = min[axis]
            .checked_sub(1)
            .ok_or("Culling bounds exceed i32 coordinates.")?;
        let padded_max = max[axis]
            .checked_add(1)
            .ok_or("Culling bounds exceed i32 coordinates.")?;
        let size = padded_max
            .checked_sub(padded_min)
            .and_then(|span| span.checked_add(1))
            .ok_or("Culling dimensions exceed i32 representation.")?;
        volume = volume
            .checked_mul(size as usize)
            .filter(|&value| value <= isize::MAX as usize)
            .ok_or("Culling grid exceeds addressable memory.")?;
    }
    Ok(())
}

/// Point texture references the shared atlas cannot know about (patterned
/// banners, mob skins) at the missing tile. The mesher then never repacks the
/// atlas and every resident batch keeps its UVs.
fn alias_missing(
    mut atlas: TextureAtlas,
    refs: &std::collections::HashSet<String>,
    shared: &TextureAtlas,
) -> TextureAtlas {
    let sentinel = super::atlas::missing_region(shared).copied();
    if let Some(sentinel) = sentinel {
        for path in refs {
            if !atlas.contains(path) {
                atlas.regions.insert(path.clone(), sentinel.clone());
            }
        }
    }
    atlas
}

fn validate_atlas(shared: &TextureAtlas, actual: &TextureAtlas) -> Result<(), String> {
    let differing = shared.regions.iter().find(|(path, region)| {
        actual.get_region(path).is_none_or(|actual| {
            [actual.u_min, actual.v_min, actual.u_max, actual.v_max]
                != [region.u_min, region.v_min, region.u_max, region.v_max]
        })
    });
    if !actual.pixels.is_empty()
        || actual.width != shared.width
        || actual.height != shared.height
        || differing.is_some()
    {
        return Err(format!(
            "A mesh chunk changed the shared texture atlas; texture discovery is incomplete ({}).",
            differing.map_or("no missing key", |(path, _)| path.as_str()),
        ));
    }
    Ok(())
}

/// A pixel-free atlas copy. The mesher only reads atlas regions to place UVs;
/// pixels reach the host once, as the shared atlas pixels.
fn atlas_metadata(shared: &TextureAtlas) -> TextureAtlas {
    TextureAtlas {
        width: shared.width,
        height: shared.height,
        pixels: Vec::new(),
        regions: shared.regions.clone(),
    }
}
