//! Bounded geometry emission through schematic-mesher's public API.

use rustc_hash::FxHashMap;
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::mesher::{Mesh, element::MeshBuilder, face_culler::FaceCuller, liquid};
use schematic_mesher::resolver::{ModelResolver, StateResolver};
use schematic_mesher::{
    BlockPosition, BoundingBox, Direction, InputBlock, MeshLayer, MeshOutput, MesherConfig,
    ResourcePack, TextureAtlas,
};

use super::EntityInstance;
use crate::batch::{CutGroup, CutSide, PreparedMesh, TaggedLayer};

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
                let path = face
                    .texture
                    .strip_prefix('#')
                    .map_or(face.texture.as_str(), |key| {
                        textures.get(key).map_or("block/missing", String::as_str)
                    });
                pack.get_texture(path)
                    .is_none_or(|texture| texture.has_transparency() && !texture.has_translucency())
            })
        })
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

/// Blended layers draw in emission order, so fluids mesh before every other
/// state: a pane in front of water must blend over it from any side.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Fluids,
    Greedy,
    Atlas,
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
    pub(crate) context: &'a [(BlockPosition, &'a InputBlock)],
    pub(crate) entities: &'a [EntityInstance],
    pub(crate) bounds: BoundingBox,
    /// Point refs the shared atlas cannot know about at the missing tile
    /// instead of repacking. Sessions need this; other callers keep the strict
    /// "no late atlas change" behavior.
    pub(crate) alias_missing_refs: bool,
    /// ASCII advances measured once for the shared atlas.
    pub(crate) font: Option<&'a super::sign_board::Metrics>,
}

pub(crate) fn mesh(params: MeshParams<'_>) -> Result<MeshOutput, String> {
    Ok(build(params, false)?.0)
}

pub(crate) fn mesh_columns(params: MeshParams<'_>) -> Result<PreparedMesh, String> {
    let (output, transparent, greedy_transparent) = build(params, true)?;
    Ok(PreparedMesh {
        output,
        transparent,
        greedy_transparent,
    })
}

fn build(
    params: MeshParams<'_>,
    column_cuts: bool,
) -> Result<(MeshOutput, Vec<TaggedLayer>, Vec<Vec<TaggedLayer>>), String> {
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
    } = params;
    // All halo entries participate in neighbor queries; only `blocks` are emitted.
    if config.cull_hidden_faces {
        validate_culler_grid(context)?;
    }
    let culler = config
        .cull_hidden_faces
        .then(|| FaceCuller::new(pack, context));
    let liquids: FxHashMap<_, _> = context
        .iter()
        .copied()
        .filter(|(_, block)| {
            liquid::FluidState::from_block(block).is_some() || liquid::is_waterlogged(block)
        })
        .collect();
    let liquid_map = (!liquids.is_empty()).then_some(&liquids);
    let mut output = MeshOutput {
        opaque: MeshLayer::new(),
        cutout: MeshLayer::new(),
        transparent: MeshLayer::new(),
        atlas: atlas_metadata(shared_atlas),
        greedy_materials: Vec::new(),
        animated_textures: Vec::new(),
        bounds,
        chunk_coord: None,
        lod_level: 0,
    };
    let (dry_groups, fluid_groups) = if column_cuts {
        boundary_groups(blocks, palette, wet, &bounds)
    } else {
        (FxHashMap::default(), FxHashMap::default())
    };
    let mut transparent_layers: Vec<TaggedLayer> = Vec::new();
    let mut greedy_transparent: Vec<Vec<TaggedLayer>> = Vec::new();
    let mut atlas_config = config.clone();
    atlas_config.greedy_meshing = false;
    let source_water = InputBlock::new("minecraft:water").with_property("level", "0");
    // Board text never reaches the mesher, so it keeps the plain board tile.
    // The stripped copies live once per palette entry, and the glyph pass
    // below draws the characters from the shared font tile.
    let plain: Vec<Option<InputBlock>> = match plain_flags {
        Some(flags) => palette
            .iter()
            .zip(flags)
            .map(|(block, &board)| board.then(|| super::sign_board::strip(block)).flatten())
            .collect(),
        None => palette.iter().map(super::sign_board::strip).collect(),
    };
    let mut boards: Vec<(BlockPosition, usize)> = Vec::new();
    // A second builder is only needed for cutout/missing-texture states in greedy
    // mode. Finish each builder before starting the next to bound scratch memory.
    for pass in [Pass::Fluids, Pass::Greedy, Pass::Atlas] {
        let wanted = |state: u32| {
            let state = state as usize;
            match pass {
                Pass::Fluids => !matches!(wet[state], Wet::Dry),
                Pass::Greedy => {
                    !matches!(wet[state], Wet::Fluid)
                        && !(config.greedy_meshing && atlas_only[state])
                }
                Pass::Atlas => {
                    !matches!(wet[state], Wet::Fluid) && config.greedy_meshing && atlas_only[state]
                }
            }
        };
        if !blocks.iter().any(|&(_, state)| wanted(state)) {
            continue;
        }
        let active_config = if pass == Pass::Greedy {
            config
        } else {
            &atlas_config
        };
        let mut builder = MeshBuilder::new(pack, active_config, culler.as_ref(), liquid_map, None);
        for &(position, state) in blocks {
            if !wanted(state) {
                continue;
            }
            if config.cull_occluded_blocks
                && culler
                    .as_ref()
                    .is_some_and(|c| c.is_fully_occluded(position))
            {
                continue;
            }
            let block = match (pass, &wet[state as usize]) {
                (Pass::Fluids, Wet::Waterlogged(_)) => &source_water,
                (_, Wet::Waterlogged(dry)) => dry,
                _ => plain[state as usize]
                    .as_ref()
                    .unwrap_or(&palette[state as usize]),
            };
            if pass != Pass::Fluids && plain[state as usize].is_some() {
                boards.push((position, state as usize));
            }
            builder
                .add_block(position, block)
                .map_err(|error| error.to_string())?;
        }
        // Hand the mesher a pixel-free atlas copy: it only reads atlas regions
        // to place UVs, and the pixel storage already reached the host as the
        // shared RGBA pixels, so a queued batch never holds a second copy.
        let supplied = if alias_missing_refs {
            alias_missing(output.atlas, builder.texture_refs(), shared_atlas)
        } else {
            output.atlas
        };
        let (opaque, cutout, transparent, atlas, materials, _) = builder
            .build(Some(supplied))
            .map_err(|error| error.to_string())?;
        // `build(Some)` can silently repack when a generated texture was missed.
        if !alias_missing_refs {
            validate_atlas(shared_atlas, &atlas)?;
        }
        output.atlas = atlas;
        append_layer(&mut output.opaque, opaque)?;
        append_layer(&mut output.cutout, cutout)?;
        let groups = match pass {
            Pass::Fluids => &fluid_groups,
            Pass::Greedy | Pass::Atlas => &dry_groups,
        };
        if column_cuts {
            transparent_layers.extend(split_transparent(transparent, groups, &bounds));
            if pass == Pass::Fluids {
                let cut = fluid_cut_layer(&FluidCutInput {
                    blocks,
                    palette,
                    wet,
                    source_water: &source_water,
                    liquids: &liquids,
                    culler: culler.as_ref(),
                    atlas: &output.atlas,
                    config,
                    bounds: &bounds,
                });
                transparent_layers.extend(split_transparent(cut, &fluid_groups, &bounds));
            }
        } else {
            append_layer(&mut output.transparent, transparent)?;
        }
        for material in materials {
            if material.texture_png.is_empty() {
                return Err(format!(
                    "Greedy material {} has no texture.",
                    material.texture_path
                ));
            }
            let transparent = into_layer(material.transparent_mesh);
            let transparent = if column_cuts {
                greedy_transparent.push(split_transparent(transparent, groups, &bounds));
                MeshLayer::new()
            } else {
                transparent
            };
            output.greedy_materials.push(GreedyMaterialOutput {
                texture_path: material.texture_path,
                opaque: into_layer(material.opaque_mesh),
                transparent,
                texture_png: material.texture_png,
            });
        }
    }
    if !entities.is_empty() {
        // The mesher builds every model around a block center; a schematic
        // keeps each entity's exact position. Build each instance alone and
        // move it, so entities sharing one block cell stay separate.
        let mut supplied = std::mem::replace(&mut output.atlas, TextureAtlas::empty());
        for entity in entities {
            let mut builder = MeshBuilder::new(pack, &atlas_config, None, None, None);
            builder
                .add_block(entity.cell, &palette[entity.index as usize])
                .map_err(|error| error.to_string())?;
            let supplied_atlas = if alias_missing_refs {
                alias_missing(
                    std::mem::replace(&mut supplied, TextureAtlas::empty()),
                    builder.texture_refs(),
                    shared_atlas,
                )
            } else {
                std::mem::replace(&mut supplied, TextureAtlas::empty())
            };
            let (mut opaque, mut cutout, mut transparent, atlas, _, _) = builder
                .build(Some(supplied_atlas))
                .map_err(|error| error.to_string())?;
            if !alias_missing_refs {
                validate_atlas(shared_atlas, &atlas)?;
            }
            supplied = atlas;
            for layer in [&mut opaque, &mut cutout, &mut transparent] {
                translate_layer(layer, entity.offset);
            }
            append_layer(&mut output.opaque, opaque)?;
            append_layer(&mut output.cutout, cutout)?;
            if column_cuts {
                transparent_layers.push(TaggedLayer {
                    layer: transparent,
                    cut_side: CutSide::None,
                    cut_group: CutGroup::None,
                });
            } else {
                append_layer(&mut output.transparent, transparent)?;
            }
        }
        output.atlas = supplied;
    }
    if !boards.is_empty() {
        let ascii = font.zip(shared_atlas.get_region(super::sign_board::FONT_TILE));
        let mut pages = std::collections::BTreeMap::new();
        for (position, state) in boards {
            super::sign_board::emit(
                ascii,
                &palette[state],
                plain[state].as_ref().unwrap(),
                position,
                &mut output.cutout,
                &mut pages,
            );
        }
        for page in pages.into_iter().map(super::font::material) {
            if column_cuts {
                greedy_transparent.push(Vec::new());
            }
            output.greedy_materials.push(page);
        }
    }
    tighten_layer(&mut output.opaque);
    tighten_layer(&mut output.cutout);
    tighten_layer(&mut output.transparent);
    for material in &mut output.greedy_materials {
        tighten_layer(&mut material.opaque);
        tighten_layer(&mut material.transparent);
    }
    for tagged in &mut transparent_layers {
        tighten_layer(&mut tagged.layer);
    }
    for layers in &mut greedy_transparent {
        for tagged in layers {
            tighten_layer(&mut tagged.layer);
        }
    }
    Ok((output, transparent_layers, greedy_transparent))
}

type BoundaryGroups = (
    FxHashMap<BlockPosition, CutGroup>,
    FxHashMap<BlockPosition, CutGroup>,
);

fn boundary_groups(
    blocks: &[(BlockPosition, u32)],
    palette: &[InputBlock],
    wet: &[Wet],
    bounds: &BoundingBox,
) -> BoundaryGroups {
    let min_x = bounds.min[0].round() as i32;
    let max_x = bounds.max[0].round() as i32 - 1;
    let min_z = bounds.min[2].round() as i32;
    let max_z = bounds.max[2].round() as i32 - 1;
    let mut dry = FxHashMap::default();
    let mut fluid = FxHashMap::default();
    for &(position, state) in blocks {
        if position.x != min_x && position.x != max_x && position.z != min_z && position.z != max_z
        {
            continue;
        }
        let block = &palette[state as usize];
        match &wet[state as usize] {
            Wet::Dry => {
                let group = host_cut_group(block);
                if group != CutGroup::None {
                    dry.insert(position, group);
                }
            }
            Wet::Fluid => {
                let group = fluid_cut_group(block);
                if group != CutGroup::None {
                    fluid.insert(position, group);
                }
            }
            Wet::Waterlogged(_) => {
                fluid.insert(position, CutGroup::Water);
                let group = host_cut_group(block);
                if group != CutGroup::None {
                    dry.insert(position, group);
                }
            }
        }
    }
    (dry, fluid)
}

fn fluid_cut_group(block: &InputBlock) -> CutGroup {
    match block.block_id() {
        "water" => CutGroup::Water,
        "lava" => CutGroup::Lava,
        _ => CutGroup::None,
    }
}

/// Mirrors schematic-mesher's same-type face culling classes for blended
/// blocks. Leaves and panes stay in the cutout path, so they cannot reach a
/// cut part.
pub(super) fn host_cut_group(block: &InputBlock) -> CutGroup {
    let id = block.block_id();
    if id == "glass" || id.ends_with("_glass") {
        if id.contains("stained") {
            return CutGroup::StainedGlass;
        }
        if id == "tinted_glass" {
            return CutGroup::TintedGlass;
        }
        return CutGroup::Glass;
    }
    if id == "ice" {
        return CutGroup::Ice;
    }
    if id == "packed_ice" {
        return CutGroup::PackedIce;
    }
    if id == "blue_ice" {
        return CutGroup::BlueIce;
    }
    if id == "frosted_ice" {
        return CutGroup::FrostedIce;
    }
    if id == "slime_block" {
        return CutGroup::SlimeBlock;
    }
    if id == "honey_block" {
        return CutGroup::HoneyBlock;
    }
    CutGroup::None
}

struct FluidCutInput<'a, 'c> {
    blocks: &'a [(BlockPosition, u32)],
    palette: &'a [InputBlock],
    wet: &'a [Wet],
    source_water: &'a InputBlock,
    liquids: &'a FxHashMap<BlockPosition, &'a InputBlock>,
    culler: Option<&'c FaceCuller<'c>>,
    atlas: &'a TextureAtlas,
    config: &'a MesherConfig,
    bounds: &'a BoundingBox,
}

fn fluid_cut_layer(input: &FluidCutInput<'_, '_>) -> MeshLayer {
    let min_x = input.bounds.min[0].round() as i32;
    let max_x = input.bounds.max[0].round() as i32 - 1;
    let min_z = input.bounds.min[2].round() as i32;
    let max_z = input.bounds.max[2].round() as i32 - 1;
    let mut layer = MeshLayer::new();
    for &(position, state) in input.blocks {
        let block = match &input.wet[state as usize] {
            Wet::Dry => continue,
            Wet::Waterlogged(_) => input.source_water,
            Wet::Fluid => &input.palette[state as usize],
        };
        let Some(fluid) = liquid::FluidState::from_block(block) else {
            continue;
        };
        let mut cut_sides = [CutSide::None; 4];
        let mut cut_count = 0;
        for (on_boundary, side) in [
            (position.x == min_x, CutSide::NegX),
            (position.x == max_x, CutSide::PosX),
            (position.z == min_z, CutSide::NegZ),
            (position.z == max_z, CutSide::PosZ),
        ] {
            if !on_boundary {
                continue;
            }
            let neighbor = match side {
                CutSide::NegX => BlockPosition::new(position.x - 1, position.y, position.z),
                CutSide::PosX => BlockPosition::new(position.x + 1, position.y, position.z),
                CutSide::NegZ => BlockPosition::new(position.x, position.y, position.z - 1),
                CutSide::PosZ => BlockPosition::new(position.x, position.y, position.z + 1),
                CutSide::None => continue,
            };
            let same_fluid = input.liquids.get(&neighbor).is_some_and(|neighbor| {
                liquid::FluidState::from_block(neighbor)
                    .is_some_and(|neighbor| neighbor.fluid_type == fluid.fluid_type)
                    || (fluid.fluid_type == liquid::FluidType::Water
                        && liquid::is_waterlogged(neighbor))
            });
            let opaque = input
                .culler
                .is_some_and(|culler| culler.is_fully_opaque_at(neighbor));
            if same_fluid || opaque {
                cut_sides[cut_count] = side;
                cut_count += 1;
            }
        }
        if cut_count == 0 {
            continue;
        }
        let heights = liquid::corner_heights(position, &fluid, input.liquids);
        let base_color = match fluid.fluid_type {
            liquid::FluidType::Water => {
                let mut color = input.config.tint_provider.colors().water;
                color[3] = 0.8;
                color
            }
            liquid::FluidType::Lava => [1.0, 1.0, 1.0, 1.0],
        };
        let Some(region) = input
            .atlas
            .get_region(fluid.flow_texture())
            .or_else(|| super::atlas::missing_region(input.atlas))
        else {
            continue;
        };
        for &side in &cut_sides[..cut_count] {
            push_fluid_side(&mut layer, position, heights, base_color, side, region);
        }
    }
    layer
}

fn push_fluid_side(
    layer: &mut MeshLayer,
    position: BlockPosition,
    heights: [f32; 4],
    base_color: [f32; 4],
    side: CutSide,
    region: &schematic_mesher::atlas::AtlasRegion,
) {
    let x = position.x as f32 - 0.5;
    let y = position.y as f32 - 0.5;
    let z = position.z as f32 - 0.5;
    let eps = 0.001;
    let [h_nw, h_ne, h_se, h_sw] = heights;
    let (bl, br, h_left, h_right, normal, direction) = match side {
        CutSide::NegX => (
            [x + eps, y, z],
            [x + eps, y, z + 1.0],
            h_nw,
            h_sw,
            [-1.0, 0.0, 0.0],
            Direction::West,
        ),
        CutSide::PosX => (
            [x + 1.0 - eps, y, z + 1.0],
            [x + 1.0 - eps, y, z],
            h_se,
            h_ne,
            [1.0, 0.0, 0.0],
            Direction::East,
        ),
        CutSide::NegZ => (
            [x + 1.0, y, z + eps],
            [x, y, z + eps],
            h_ne,
            h_nw,
            [0.0, 0.0, -1.0],
            Direction::North,
        ),
        CutSide::PosZ => (
            [x, y, z + 1.0 - eps],
            [x + 1.0, y, z + 1.0 - eps],
            h_sw,
            h_se,
            [0.0, 0.0, 1.0],
            Direction::South,
        ),
        CutSide::None => return,
    };
    let shade = liquid::direction_shade(direction);
    let color = [
        base_color[0] * shade,
        base_color[1] * shade,
        base_color[2] * shade,
        base_color[3],
    ];
    let tl = [bl[0], y + h_left, bl[2]];
    let tr = [br[0], y + h_right, br[2]];
    let quad_uv = |u: f32, v: f32| region.transform_uv(u, v);
    let front_uvs = [
        quad_uv(0.0, 1.0 - h_left),
        quad_uv(1.0, 1.0 - h_right),
        quad_uv(1.0, 1.0),
        quad_uv(0.0, 1.0),
    ];
    push_fluid_quad(layer, [tl, tr, br, bl], [normal; 4], front_uvs, color);
    let back_uvs = [
        quad_uv(1.0, 1.0 - h_right),
        quad_uv(0.0, 1.0 - h_left),
        quad_uv(0.0, 1.0),
        quad_uv(1.0, 1.0),
    ];
    let back_normal = [-normal[0], -normal[1], -normal[2]];
    push_fluid_quad(layer, [tr, tl, bl, br], [back_normal; 4], back_uvs, color);
}

fn push_fluid_quad(
    layer: &mut MeshLayer,
    positions: [[f32; 3]; 4],
    normals: [[f32; 3]; 4],
    uvs: [[f32; 2]; 4],
    color: [f32; 4],
) {
    let base = layer.positions.len() as u32;
    for corner in 0..4 {
        layer.positions.push(positions[corner]);
        layer.normals.push(normals[corner]);
        layer.uvs.push(uvs[corner]);
        layer.colors.push(color);
    }
    for index in [0u32, 3, 2, 0, 2, 1] {
        layer.indices.push(base + index);
    }
}

fn split_transparent(
    layer: MeshLayer,
    groups: &FxHashMap<BlockPosition, CutGroup>,
    bounds: &BoundingBox,
) -> Vec<TaggedLayer> {
    if layer.indices.is_empty() {
        return Vec::new();
    }
    let Some(quads) = quad_layout(&layer) else {
        return vec![TaggedLayer {
            layer,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
        }];
    };
    let sides: Vec<CutSide> = (0..quads)
        .map(|quad| quad_cut_side(&layer, quad, bounds))
        .collect();
    if sides.iter().all(|side| *side == CutSide::None) {
        return vec![TaggedLayer {
            layer,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
        }];
    }
    let mut kept = MeshLayer::new();
    let mut cuts: std::collections::BTreeMap<(CutSide, CutGroup), MeshLayer> =
        std::collections::BTreeMap::new();
    for (quad, &side) in sides.iter().enumerate() {
        let base = quad * 4;
        let pattern: [u32; 6] = std::array::from_fn(|i| {
            layer.indices[quad * 6 + i] - u32::try_from(base).unwrap_or(u32::MAX)
        });
        if side == CutSide::None {
            copy_quad(&layer, base, &pattern, &mut kept);
            continue;
        }
        let positions: [[f32; 3]; 4] = std::array::from_fn(|i| layer.positions[base + i]);
        let uvs: [[f32; 2]; 4] = std::array::from_fn(|i| layer.uvs[base + i]);
        let normals: [[f32; 3]; 4] = std::array::from_fn(|i| layer.normals[base + i]);
        let colors: [[f32; 4]; 4] = std::array::from_fn(|i| layer.colors[base + i]);
        let steps_s = edge_steps(positions[0], positions[1]);
        let steps_t = edge_steps(positions[0], positions[3]);
        if steps_s == 1 && steps_t == 1 {
            let owner = cell_owner(side, &positions, bounds);
            let group = groups.get(&owner).copied().filter(|g| *g != CutGroup::None);
            if let Some(group) = group {
                push_quad(
                    cuts.entry((side, group)).or_default(),
                    &positions,
                    &uvs,
                    &normals,
                    &colors,
                    &pattern,
                );
            } else {
                copy_quad(&layer, base, &pattern, &mut kept);
            }
            continue;
        }
        for j in 0..steps_t {
            for i in 0..steps_s {
                let s0 = i as f32 / steps_s as f32;
                let s1 = (i + 1) as f32 / steps_s as f32;
                let t0 = j as f32 / steps_t as f32;
                let t1 = (j + 1) as f32 / steps_t as f32;
                let corners = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)];
                let cell_positions = corners.map(|(s, t)| bilerp(&positions, s, t));
                let cell_uvs = corners.map(|(s, t)| bilerp(&uvs, s, t));
                let cell_normals = corners.map(|(s, t)| bilerp(&normals, s, t));
                let cell_colors = corners.map(|(s, t)| bilerp(&colors, s, t));
                let owner = cell_owner(side, &cell_positions, bounds);
                let target = if let Some(group) = groups
                    .get(&owner)
                    .copied()
                    .filter(|group| *group != CutGroup::None)
                {
                    cuts.entry((side, group)).or_default()
                } else {
                    &mut kept
                };
                push_quad(
                    target,
                    &cell_positions,
                    &cell_uvs,
                    &cell_normals,
                    &cell_colors,
                    &pattern,
                );
            }
        }
    }
    if cuts.is_empty() {
        return vec![TaggedLayer {
            layer,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
        }];
    }
    let mut result = Vec::with_capacity(cuts.len() + 1);
    if !kept.indices.is_empty() {
        result.push(TaggedLayer {
            layer: kept,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
        });
    }
    for ((cut_side, cut_group), layer) in cuts {
        if !layer.indices.is_empty() {
            result.push(TaggedLayer {
                layer,
                cut_side,
                cut_group,
            });
        }
    }
    result
}

fn quad_layout(layer: &MeshLayer) -> Option<usize> {
    let vertices = layer.positions.len();
    if vertices % 4 != 0
        || layer.indices.len() != vertices / 4 * 6
        || layer.normals.len() != vertices
        || layer.uvs.len() != vertices
        || layer.colors.len() != vertices
    {
        return None;
    }
    let quads = vertices / 4;
    for quad in 0..quads {
        let base = u32::try_from(quad * 4).ok()?;
        for &index in &layer.indices[quad * 6..quad * 6 + 6] {
            if index < base || index >= base + 4 {
                return None;
            }
        }
    }
    Some(quads)
}

fn quad_cut_side(layer: &MeshLayer, quad: usize, bounds: &BoundingBox) -> CutSide {
    const EPSILON: f32 = 0.01;
    let base = quad * 4;
    let planes = [
        (CutSide::NegX, 0, bounds.min[0] - 0.5),
        (CutSide::PosX, 0, bounds.max[0] - 0.5),
        (CutSide::NegZ, 2, bounds.min[2] - 0.5),
        (CutSide::PosZ, 2, bounds.max[2] - 0.5),
    ];
    for (side, axis, plane) in planes {
        let on_plane = (0..4).all(|i| (layer.positions[base + i][axis] - plane).abs() <= EPSILON);
        if on_plane {
            return side;
        }
    }
    CutSide::None
}

fn edge_steps(a: [f32; 3], b: [f32; 3]) -> usize {
    let length = (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs());
    (length.round() as i32).max(1) as usize
}

fn bilerp<const N: usize>(values: &[[f32; N]; 4], s: f32, t: f32) -> [f32; N] {
    let w00 = (1.0 - s) * (1.0 - t);
    let w10 = s * (1.0 - t);
    let w11 = s * t;
    let w01 = (1.0 - s) * t;
    std::array::from_fn(|axis| {
        w00 * values[0][axis]
            + w10 * values[1][axis]
            + w11 * values[2][axis]
            + w01 * values[3][axis]
    })
}

fn cell_owner(side: CutSide, positions: &[[f32; 3]; 4], bounds: &BoundingBox) -> BlockPosition {
    let min = std::array::from_fn::<f32, 3, _>(|axis| {
        positions
            .iter()
            .map(|position| position[axis])
            .fold(f32::INFINITY, f32::min)
    });
    let axis_center = |axis: usize| (min[axis] + 0.5 + 0.001).floor() as i32;
    let (x, z) = match side {
        CutSide::NegX => (bounds.min[0].round() as i32, axis_center(2)),
        CutSide::PosX => (bounds.max[0].round() as i32 - 1, axis_center(2)),
        CutSide::NegZ => (axis_center(0), bounds.min[2].round() as i32),
        CutSide::PosZ => (axis_center(0), bounds.max[2].round() as i32 - 1),
        CutSide::None => return BlockPosition::new(i32::MIN, i32::MIN, i32::MIN),
    };
    BlockPosition::new(x, axis_center(1), z)
}

fn copy_quad(layer: &MeshLayer, base: usize, pattern: &[u32; 6], target: &mut MeshLayer) {
    let positions: [[f32; 3]; 4] = std::array::from_fn(|i| layer.positions[base + i]);
    let uvs: [[f32; 2]; 4] = std::array::from_fn(|i| layer.uvs[base + i]);
    let normals: [[f32; 3]; 4] = std::array::from_fn(|i| layer.normals[base + i]);
    let colors: [[f32; 4]; 4] = std::array::from_fn(|i| layer.colors[base + i]);
    push_quad(target, &positions, &uvs, &normals, &colors, pattern);
}

fn push_quad(
    target: &mut MeshLayer,
    positions: &[[f32; 3]; 4],
    uvs: &[[f32; 2]; 4],
    normals: &[[f32; 3]; 4],
    colors: &[[f32; 4]; 4],
    pattern: &[u32; 6],
) {
    let base = target.positions.len() as u32;
    for i in 0..4 {
        target.positions.push(positions[i]);
        target.uvs.push(uvs[i]);
        target.normals.push(normals[i]);
        target.colors.push(colors[i]);
    }
    for &local in pattern {
        target.indices.push(base + local);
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

/// Move a layer from its block-centered build position to an exact entity
/// position.
fn translate_layer(layer: &mut MeshLayer, offset: [f32; 3]) {
    for position in &mut layer.positions {
        position[0] += offset[0];
        position[1] += offset[1];
        position[2] += offset[2];
    }
}

/// Release capacity a layer does not use, so a queued batch holds its geometry
/// once instead of the mesher's geometric-growth slack.
fn tighten_layer(layer: &mut MeshLayer) {
    fn tighten<T>(vector: &mut Vec<T>) {
        if vector.capacity() > vector.len() {
            vector.shrink_to_fit();
        }
    }
    tighten(&mut layer.positions);
    tighten(&mut layer.normals);
    tighten(&mut layer.uvs);
    tighten(&mut layer.colors);
    tighten(&mut layer.indices);
}

fn append_layer(target: &mut MeshLayer, mut source: MeshLayer) -> Result<(), String> {
    if target.positions.is_empty() {
        *target = source;
        return Ok(());
    }
    let offset =
        u32::try_from(target.positions.len()).map_err(|_| "Too many vertices in a mesh chunk.")?;
    let total = target
        .positions
        .len()
        .checked_add(source.positions.len())
        .ok_or("Too many vertices in a mesh chunk.")?;
    u32::try_from(total).map_err(|_| "Too many vertices in a mesh chunk.")?;
    // Reserve the second pass exactly: geometric growth would briefly hold a
    // doubled copy of the merged chunk.
    target.positions.reserve_exact(source.positions.len());
    target.normals.reserve_exact(source.normals.len());
    target.uvs.reserve_exact(source.uvs.len());
    target.colors.reserve_exact(source.colors.len());
    target.indices.reserve_exact(source.indices.len());
    target.positions.append(&mut source.positions);
    target.normals.append(&mut source.normals);
    target.uvs.append(&mut source.uvs);
    target.colors.append(&mut source.colors);
    target
        .indices
        .extend(source.indices.into_iter().map(|index| index + offset));
    Ok(())
}

fn into_layer(mesh: Mesh) -> MeshLayer {
    let count = mesh.vertices.len();
    let mut layer = MeshLayer {
        positions: Vec::with_capacity(count),
        normals: Vec::with_capacity(count),
        uvs: Vec::with_capacity(count),
        colors: Vec::with_capacity(count),
        indices: mesh.indices,
    };
    for vertex in mesh.vertices {
        layer.positions.push(vertex.position);
        layer.normals.push(vertex.normal);
        layer.uvs.push(vertex.uv);
        layer.colors.push(vertex.color);
    }
    layer
}
