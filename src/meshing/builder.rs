//! Bounded geometry emission through schematic-mesher's public API.

use rustc_hash::FxHashMap;
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::mesher::{Mesh, element::MeshBuilder, face_culler::FaceCuller, liquid};
use schematic_mesher::resolver::{ModelResolver, StateResolver};
use schematic_mesher::{
    BlockModel, BlockPosition, BoundingBox, Direction, InputBlock, MeshLayer, MeshOutput,
    MesherConfig, ResourcePack, TextureAtlas,
};

use super::EntityInstance;

/// How one palette state enters the greedy, atlas and halo paths.
pub(crate) struct Classification {
    /// Greedy materials have no alpha-test layer, so binary-alpha faces stay in
    /// the atlas builder; missing textures use the atlas sentinel instead.
    pub(crate) atlas_only: bool,
    /// `true` when the state is a full opaque cube that culls unlike neighbours.
    pub(crate) opaque: bool,
}

fn transparent_group(block: &InputBlock) -> bool {
    let id = block.block_id();
    matches!(
        id,
        "water"
            | "lava"
            | "ice"
            | "packed_ice"
            | "blue_ice"
            | "frosted_ice"
            | "glass"
            | "glass_pane"
            | "slime_block"
            | "honey_block"
    ) || id.ends_with("_glass")
        || id.ends_with("_glass_pane")
        || id.ends_with("_leaves")
}

fn full_opaque_cube(model: &BlockModel) -> bool {
    const EPSILON: f32 = 0.001;
    if model.elements.len() != 1 {
        return false;
    }
    let element = &model.elements[0];
    if element.from.iter().any(|value| value.abs() > EPSILON)
        || element
            .to
            .iter()
            .any(|value| (value - 16.0).abs() > EPSILON)
        || element.faces.len() != 6
    {
        return false;
    }
    Direction::ALL
        .iter()
        .all(|direction| element.faces.contains_key(direction))
}

/// `resolver` is shared by the caller across the whole palette, so each
/// distinct model inheritance chain resolves and merges once for the build
/// instead of once per palette state; the blockstate side is a lookup plus a
/// property match, which is the same work `resolve_block` would do.
pub(crate) fn classify(
    pack: &ResourcePack,
    resolver: &ModelResolver,
    block: &InputBlock,
) -> Classification {
    let atlas_only = true;
    let Ok(variants) = StateResolver::new(pack).resolve(block) else {
        return Classification {
            atlas_only,
            opaque: false,
        };
    };
    let Ok(models) = variants
        .iter()
        .map(|variant| resolver.resolve(&variant.model))
        .collect::<Result<Vec<_>, _>>()
    else {
        return Classification {
            atlas_only,
            opaque: false,
        };
    };
    let atlas_only = models.iter().any(|model| {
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
    });
    let opaque =
        !transparent_group(block) && !models.is_empty() && models.iter().all(full_opaque_cube);
    Classification { atlas_only, opaque }
}

pub(crate) fn atlas_only(
    pack: &ResourcePack,
    resolver: &ModelResolver,
    block: &InputBlock,
) -> bool {
    classify(pack, resolver, block).atlas_only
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
    /// Complete halo for fluid culling when `context` omits opaque column cuts.
    pub(crate) fluid_context: Option<&'a [(BlockPosition, &'a InputBlock)]>,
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
        fluid_context,
        entities,
        bounds,
        alias_missing_refs,
        font,
    } = params;
    // All halo entries participate in neighbor queries; only `blocks` are emitted.
    let has_fluids = blocks
        .iter()
        .any(|&(_, state)| !matches!(wet[state as usize], Wet::Dry));
    let liquid_context = if has_fluids {
        fluid_context.unwrap_or(context)
    } else {
        context
    };
    if config.cull_hidden_faces {
        validate_culler_grid(context)?;
        if fluids_need_context(fluid_context, has_fluids) {
            validate_culler_grid(liquid_context)?;
        }
    }
    let culler = config
        .cull_hidden_faces
        .then(|| FaceCuller::new(pack, context));
    let fluid_culler = fluids_need_context(fluid_context, has_fluids)
        .then(|| FaceCuller::new(pack, liquid_context));
    let liquids: FxHashMap<_, _> = if has_fluids {
        liquid_context
            .iter()
            .copied()
            .filter(|(_, block)| {
                liquid::FluidState::from_block(block).is_some() || liquid::is_waterlogged(block)
            })
            .collect()
    } else {
        FxHashMap::default()
    };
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
        let pass_culler = if pass == Pass::Fluids {
            fluid_culler.as_ref().or(culler.as_ref())
        } else {
            culler.as_ref()
        };
        let mut builder = MeshBuilder::new(pack, active_config, pass_culler, liquid_map, None);
        for &(position, state) in blocks {
            if !wanted(state) {
                continue;
            }
            if config.cull_occluded_blocks
                && pass_culler.is_some_and(|c| c.is_fully_occluded(position))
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
        append_layer(&mut output.transparent, transparent)?;
        for material in materials {
            if material.texture_png.is_empty() {
                return Err(format!(
                    "Greedy material {} has no texture.",
                    material.texture_path
                ));
            }
            output.greedy_materials.push(GreedyMaterialOutput {
                texture_path: material.texture_path,
                opaque: into_layer(material.opaque_mesh),
                transparent: into_layer(material.transparent_mesh),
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
            append_layer(&mut output.transparent, transparent)?;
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
        output
            .greedy_materials
            .extend(pages.into_iter().map(super::font::material));
    }
    tighten_layer(&mut output.opaque);
    tighten_layer(&mut output.cutout);
    tighten_layer(&mut output.transparent);
    for material in &mut output.greedy_materials {
        tighten_layer(&mut material.opaque);
        tighten_layer(&mut material.transparent);
    }
    Ok(output)
}

fn fluids_need_context(
    fluid_context: Option<&[(BlockPosition, &InputBlock)]>,
    has_fluids: bool,
) -> bool {
    fluid_context.is_some() && has_fluids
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
