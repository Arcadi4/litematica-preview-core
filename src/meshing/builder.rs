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
    CapLayer, CutGroup, CutSide, Liquid, PreparedMesh, ShadedPart, TaggedLayer, TextureKey,
    write_surface,
};
use crate::shaded_caps::{CapCollector, SURFACE_STRIDE, ShadedCaps, ShadedFace};
use crate::shading::{
    BlockRule, PartClass, QuadSource, RenderLayer, ShaderLayer, ShaderRules, Surface, plane_normal,
};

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

/// Blended layers draw in emission order, so fluids mesh before every other
/// state: a pane in front of water must blend over it from any side.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Fluids,
    Greedy,
    Atlas,
}

impl Pass {
    fn opaque(self, mesh: &mut PreparedMesh) -> &mut MeshLayer {
        if self == Self::Fluids {
            &mut mesh.lava
        } else {
            &mut mesh.opaque
        }
    }

    fn blended(self, layer: MeshLayer) -> TaggedLayer {
        let mut tagged = TaggedLayer::untagged(layer);
        tagged.liquid = (self == Self::Fluids).then_some(Liquid::Water);
        tagged
    }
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
    let passes = Passes {
        pack,
        config,
        atlas_config: &atlas_config,
        shared_atlas,
        palette,
        atlas_only,
        wet,
        plain: &plain,
        source_water: &source_water,
        liquids: (!liquids.is_empty()).then_some(&liquids),
        alias_missing_refs,
        caps,
    };
    // The full halo shades and culls every face. Faces on a column cut come
    // from a second mesh of the edge blocks instead, which sees only the
    // fluid beyond the cut: a face stays closed while its neighbour is absent
    // and water still joins across it.
    let cuts =
        column_cuts.then(|| ColumnCuts::new(blocks, context, palette, wet, &bounds, &source_water));
    let cut_culler = cuts
        .as_ref()
        .filter(|_| config.cull_hidden_faces)
        .map(|cuts| FaceCuller::new(pack, &cuts.context));
    let mut boards: Vec<(BlockPosition, usize)> = Vec::new();
    if let Some(shading) = shading {
        let mut shaded = ShadedBuild {
            passes: &passes,
            shading,
            liquids: &liquids,
            positioned: None,
            parts: BTreeMap::new(),
            caps: CapCollector::default(),
            cap_models: vec![Default::default(); if caps { palette.len() } else { 0 }],
        };
        let inner = cuts.as_ref().map_or(Faces::All, Faces::Inner);
        for fluids in [true, false] {
            shaded.run(fluids, blocks, culler.as_ref(), inner, Some(&mut boards))?;
            if let Some(cuts) = &cuts {
                let edge = Faces::Cut(cuts);
                shaded.run(fluids, &cuts.ring, cut_culler.as_ref(), edge, None)?;
                if fluids {
                    shaded.fluid_walls(cuts);
                }
            }
        }
        for entity in entities {
            let state = entity.index as usize;
            shaded.draw(state, entity.cell, entity.offset, None, Faces::All)?;
        }
        for (position, state) in boards {
            shaded.board(position, state, font);
        }
        let shaded_caps = std::mem::take(&mut shaded.caps).finish();
        // Only caps read regions back, and a shaded mesh has none.
        let atlas = TextureAtlas {
            width: shared_atlas.width,
            height: shared_atlas.height,
            pixels: Vec::new(),
            regions: HashMap::new(),
        };
        return Ok(PreparedMesh {
            shaded: Some(shaded.finish()),
            shaded_caps,
            ..PreparedMesh::new(atlas, bounds)
        });
    }
    let mut output = PreparedMesh::new(atlas_metadata(shared_atlas), bounds);
    // A second builder is only needed for cutout/missing-texture states in greedy
    // mode. Finish each builder before starting the next to bound scratch memory.
    for pass in [Pass::Fluids, Pass::Greedy, Pass::Atlas] {
        if let Some(mut main) = passes.run(
            pass,
            culler.as_ref(),
            blocks,
            &mut output.atlas,
            Some(&mut boards),
        )? {
            if let Some(cuts) = &cuts {
                main.retain(|quad| cuts.column.side(quad) == CutSide::None, true);
            }
            append_layer(pass.opaque(&mut output), main.opaque)?;
            append_layer(&mut output.cutout, main.cutout)?;
            if pass == Pass::Fluids || column_cuts {
                if !main.transparent.indices.is_empty() {
                    output.transparent.push(pass.blended(main.transparent));
                }
            } else {
                append_blend(&mut output, main.transparent)?;
            }
            for material in main.materials {
                output.greedy_materials.push(material.into());
            }
        }
        if let Some(cuts) = &cuts
            && let Some(cut) = passes.run(
                pass,
                cut_culler.as_ref(),
                &cuts.ring,
                &mut output.atlas,
                None,
            )?
        {
            cuts.merge(pass, cut, &passes, &mut output)?;
        }
    }
    if caps && let Some(culler) = &culler {
        output.caps = passes.caps(blocks, culler, &mut output)?;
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
                if !transparent.indices.is_empty() {
                    output.transparent.push(TaggedLayer::untagged(transparent));
                }
            } else {
                append_blend(&mut output, transparent)?;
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
            output.greedy_materials.push(page.into());
        }
    }
    tighten_layer(&mut output.opaque);
    tighten_layer(&mut output.cutout);
    tighten_layer(&mut output.lava);
    for material in &mut output.greedy_materials {
        tighten_layer(&mut material.opaque);
        for tagged in &mut material.transparent {
            tighten_layer(&mut tagged.layer);
        }
    }
    for tagged in &mut output.transparent {
        tighten_layer(&mut tagged.layer);
    }
    Ok(output)
}

fn append_blend(output: &mut PreparedMesh, layer: MeshLayer) -> Result<(), String> {
    if !layer.indices.is_empty() {
        if let Some(last) = output.transparent.last_mut()
            && last.liquid.is_none()
        {
            append_layer(&mut last.layer, layer)?;
        } else {
            output.transparent.push(TaggedLayer::untagged(layer));
        }
    }
    Ok(())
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
    plain: &'a [Option<InputBlock>],
    /// Whether a cut can expose blocks that others enclose.
    caps: bool,
    source_water: &'a InputBlock,
    liquids: Option<&'a FxHashMap<BlockPosition, &'a InputBlock>>,
    alias_missing_refs: bool,
}

struct PassOutput {
    opaque: MeshLayer,
    cutout: MeshLayer,
    transparent: MeshLayer,
    materials: Vec<GreedyMaterialOutput>,
}

impl PassOutput {
    /// Keeps the quads `keep` accepts. A layer that is not independent quads
    /// stays whole when `keep_unsplit`, and is dropped otherwise.
    fn retain(&mut self, keep: impl Fn(&[[f32; 3]; 4]) -> bool, keep_unsplit: bool) {
        let layers = [&mut self.opaque, &mut self.cutout, &mut self.transparent]
            .into_iter()
            .chain(
                self.materials
                    .iter_mut()
                    .flat_map(|material| [&mut material.opaque, &mut material.transparent]),
            );
        for layer in layers {
            if !retain_quads(layer, &keep) && !keep_unsplit {
                *layer = MeshLayer::new();
            }
        }
    }
}

impl Passes<'_> {
    fn wanted(&self, pass: Pass, state: u32) -> bool {
        let state = state as usize;
        match pass {
            Pass::Fluids => !matches!(self.wet[state], Wet::Dry),
            Pass::Greedy => {
                !matches!(self.wet[state], Wet::Fluid)
                    && !(self.config.greedy_meshing && self.atlas_only[state])
            }
            Pass::Atlas => {
                !matches!(self.wet[state], Wet::Fluid)
                    && self.config.greedy_meshing
                    && self.atlas_only[state]
            }
        }
    }

    /// What the mesher draws for a state: its fluid, or its block without water
    /// and board text.
    fn block(&self, fluids: bool, state: usize) -> &InputBlock {
        match &self.wet[state] {
            Wet::Waterlogged(_) if fluids => self.source_water,
            Wet::Waterlogged(dry) => dry,
            _ => self.plain[state].as_ref().unwrap_or(&self.palette[state]),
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

    /// Meshes the `pass` states of `blocks`, recording sign boards when given.
    fn run(
        &self,
        pass: Pass,
        culler: Option<&FaceCuller<'_>>,
        blocks: &[(BlockPosition, u32)],
        atlas: &mut TextureAtlas,
        mut boards: Option<&mut Vec<(BlockPosition, usize)>>,
    ) -> Result<Option<PassOutput>, String> {
        if !blocks.iter().any(|&(_, state)| self.wanted(pass, state)) {
            return Ok(None);
        }
        let active_config = if pass == Pass::Greedy {
            self.config
        } else {
            self.atlas_config
        };
        let mut builder = MeshBuilder::new(self.pack, active_config, culler, self.liquids, None);
        for &(position, state) in blocks {
            if !self.wanted(pass, state) {
                continue;
            }
            if self.config.cull_occluded_blocks
                && culler.is_some_and(|c| {
                    // Cut faces stand in for blocks that fill their cell, and for fluids.
                    c.is_fully_occluded(position)
                        && (!self.caps || pass == Pass::Fluids || c.is_fully_opaque_at(position))
                })
            {
                continue;
            }
            let block = self.block(pass == Pass::Fluids, state as usize);
            if pass != Pass::Fluids
                && self.plain[state as usize].is_some()
                && let Some(boards) = &mut boards
            {
                boards.push((position, state as usize));
            }
            builder
                .add_block(position, block)
                .map_err(|error| error.to_string())?;
        }
        // Hand the mesher a pixel-free atlas copy: it only reads atlas regions
        // to place UVs, and the pixel storage already reached the host as the
        // shared RGBA pixels, so a queued batch never holds a second copy.
        let current = std::mem::replace(atlas, TextureAtlas::empty());
        let supplied = if self.alias_missing_refs {
            alias_missing(current, builder.texture_refs(), self.shared_atlas)
        } else {
            current
        };
        let (opaque, cutout, transparent, built, materials, _) = builder
            .build(Some(supplied))
            .map_err(|error| error.to_string())?;
        // `build(Some)` can silently repack when a generated texture was missed.
        if !self.alias_missing_refs {
            validate_atlas(self.shared_atlas, &built)?;
        }
        *atlas = built;
        let materials = materials
            .into_iter()
            .map(|material| {
                if material.texture_png.is_empty() {
                    return Err(format!(
                        "Greedy material {} has no texture.",
                        material.texture_path
                    ));
                }
                Ok(GreedyMaterialOutput {
                    texture_path: material.texture_path,
                    opaque: into_layer(material.opaque_mesh),
                    transparent: into_layer(material.transparent_mesh),
                    texture_png: material.texture_png,
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Some(PassOutput {
            opaque,
            cutout,
            transparent,
            materials,
        }))
    }

    fn caps(
        &self,
        blocks: &[(BlockPosition, u32)],
        culler: &FaceCuller<'_>,
        output: &mut PreparedMesh,
    ) -> Result<Vec<CapLayer>, String> {
        let Some(&(first, _)) = blocks.first() else {
            return Ok(Vec::new());
        };
        let mut min = [first.x, first.z];
        let mut max = min;
        let mut samples = Vec::new();
        let mut slots = vec![usize::MAX; self.palette.len()];
        for &(pos, state) in blocks {
            min = [min[0].min(pos.x), min[1].min(pos.z)];
            max = [max[0].max(pos.x), max[1].max(pos.z)];
            let slot = &mut slots[state as usize];
            if *slot == usize::MAX
                && !matches!(self.wet[state as usize], Wet::Fluid)
                && culler.should_cull(pos, Direction::Up)
            {
                // Separate sample planes keep one unshaded top per palette state.
                *slot = samples.len();
                samples.push((BlockPosition::new(0, *slot as i32 * 2, 0), state));
            }
        }
        let mut layers = vec![
            CapLayer {
                layer: MeshLayer::new(),
                alpha_mode: 2,
                texture: Some(TextureKey::Still(Liquid::Water)),
            },
            CapLayer {
                layer: MeshLayer::new(),
                alpha_mode: 0,
                texture: Some(TextureKey::Still(Liquid::Lava)),
            },
        ];
        let mut tops = vec![Vec::new(); samples.len()];
        for pass in [Pass::Greedy, Pass::Atlas] {
            let Some(mut mesh) = self.run(pass, None, &samples, &mut output.atlas, None)? else {
                continue;
            };
            let mut capture = |layer, texture, alpha| {
                capture_tops(layer, texture, alpha, &mut tops, &mut layers);
            };
            capture(mesh.opaque, None, 0);
            capture(mesh.cutout, None, 1);
            capture(mesh.transparent, None, 2);
            mesh.materials
                .sort_unstable_by(|a, b| a.texture_path.cmp(&b.texture_path));
            for material in mesh.materials {
                if material.opaque.indices.is_empty() {
                    capture(
                        material.transparent,
                        Some(TextureKey::Block(material.texture_path)),
                        2,
                    );
                } else {
                    capture(
                        material.opaque,
                        Some(TextureKey::Block(material.texture_path)),
                        0,
                    );
                }
            }
        }
        let visible = if samples.is_empty() {
            FxHashSet::default()
        } else {
            visible_tops(output, culler)
        };
        let width = (max[0] - min[0] + 1) as usize;
        let cells = width * (max[1] - min[1] + 1) as usize;
        let mut dry = Vec::new();
        let mut fluids = Vec::new();
        let water = self.fluid_color(liquid::FluidType::Water);
        for row in blocks.chunk_by(|a, b| a.0.y == b.0.y) {
            let y = row[0].0.y;
            for &(pos, state) in row {
                let cell = (pos.z - min[1]) as usize * width + (pos.x - min[0]) as usize;
                let state = state as usize;
                if !matches!(self.wet[state], Wet::Dry) {
                    let lava = self.palette[state].block_id() == "lava";
                    let submerged = self
                        .liquids
                        .and_then(|map| map.get(&pos.neighbor(Direction::Up)))
                        .is_some_and(|above| lava == (above.block_id() == "lava"));
                    // The mesher skips an enclosed cell, surface included. An opaque host
                    // that fills the cut plane covers its water.
                    let enclosed = || {
                        self.config.cull_occluded_blocks
                            && culler.is_fully_occluded(pos)
                            && !tops.get(slots[state]).is_some_and(|faces| {
                                faces.iter().any(|face| face.hides_water(&layers))
                            })
                    };
                    if submerged || enclosed() {
                        fluids.resize(cells, None);
                        fluids[cell] = Some(CapTile {
                            part: usize::from(lava),
                            color: if lava { [1.0; 4] } else { water },
                        });
                    }
                }
                if let Some(faces) = tops.get(slots[state])
                    && culler.should_cull(pos, Direction::Up)
                {
                    for face in faces {
                        let part = face.part;
                        let repeat = layers[part].texture.is_some();
                        if !repeat || !visible.is_empty() {
                            let mut quad = face.quad;
                            for p in &mut quad.positions {
                                p[0] += pos.x as f32;
                                p[1] += y as f32;
                                p[2] += pos.z as f32;
                            }
                            if visible.contains(&quad.top_bounds().map(f32::to_bits)) {
                                continue;
                            }
                            if !repeat {
                                quad.push(&mut layers[part].layer, &face.pattern);
                                continue;
                            }
                        }
                        dry.resize(cells, None);
                        dry[cell] = Some(CapTile {
                            part,
                            color: face.quad.colors[0],
                        });
                    }
                }
            }
            for mask in [&mut dry, &mut fluids] {
                merge_caps(mask, width, min, y, &mut layers);
                mask.clear();
            }
        }
        layers.retain(|cap| !cap.layer.indices.is_empty());
        Ok(layers)
    }
}

#[derive(Clone, Copy)]
struct CapFace {
    part: usize,
    quad: Quad,
    pattern: [u32; 6],
}

impl CapFace {
    fn hides_water(&self, layers: &[CapLayer]) -> bool {
        layers[self.part].alpha_mode == 0 && self.quad.top_bounds() == [-0.5, 0.5, -0.5, 0.5, 0.5]
    }
}

fn capture_tops(
    layer: MeshLayer,
    texture: Option<TextureKey>,
    alpha_mode: u32,
    tops: &mut [Vec<CapFace>],
    layers: &mut Vec<CapLayer>,
) {
    let Some(count) = quad_layout(&layer) else {
        return;
    };
    let part = layers
        .iter()
        .position(|l| l.texture == texture && l.alpha_mode == alpha_mode)
        .unwrap_or_else(|| {
            layers.push(CapLayer {
                layer: MeshLayer::new(),
                alpha_mode,
                texture,
            });
            layers.len() - 1
        });
    for index in 0..count {
        let base = index * 4;
        let mut quad = Quad::read(&layer, base);
        let slot = ((quad.positions[0][1] - 0.5) * 0.5).round() as usize;
        if slot >= tops.len() || !quad.is_top(slot as f32 * 2.0 + 0.5) {
            continue;
        }
        for position in &mut quad.positions {
            position[1] = 0.5;
        }
        quad.normals = [[0.0, 1.0, 0.0]; 4];
        tops[slot].push(CapFace {
            part,
            quad,
            pattern: std::array::from_fn(|i| layer.indices[index * 6 + i] - base as u32),
        });
    }
}

#[derive(Clone, Copy, PartialEq)]
struct CapTile {
    part: usize,
    color: [f32; 4],
}

fn merge_caps(
    mask: &mut [Option<CapTile>],
    width: usize,
    min: [i32; 2],
    y: i32,
    layers: &mut [CapLayer],
) {
    for start in 0..mask.len() {
        let Some(tile) = mask[start] else { continue };
        let mut w = 1;
        while start % width + w < width && mask[start + w] == Some(tile) {
            w += 1;
        }
        let mut h = 0;
        for row in mask[start..].chunks_mut(width) {
            if row.len() < w || !row[..w].iter().all(|&cell| cell == Some(tile)) {
                break;
            }
            row[..w].fill(None);
            h += 1;
        }
        let x = (min[0] + (start % width) as i32) as f32 - 0.5;
        let z = (min[1] + (start / width) as i32) as f32 - 0.5;
        let y = y as f32 + 0.5;
        let (w, h) = (w as f32, h as f32);
        Quad {
            positions: [[x, y, z], [x + w, y, z], [x + w, y, z + h], [x, y, z + h]],
            normals: [[0.0, 1.0, 0.0]; 4],
            uvs: [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            colors: [tile.color; 4],
        }
        .push(&mut layers[tile.part].layer, &[0, 3, 2, 0, 2, 1]);
    }
}

// A model may omit cullface even on its upper boundary. Liquid surfaces do not count: they can
// be hidden, and high water reaches the same plane as its host.
fn visible_tops(mesh: &PreparedMesh, culler: &FaceCuller<'_>) -> FxHashSet<[u32; 5]> {
    let mut visible = FxHashSet::default();
    for (layer, texture, _) in mesh.dry_layers() {
        for index in 0..layer.positions.len() / 4 {
            let base = index * 4;
            if layer.normals[base][1] < 0.9999 {
                continue;
            }
            let quad = Quad::read(layer, base);
            let y = (quad.positions[0][1] - 0.5).round() as i32;
            if !quad.is_top(y as f32 + 0.5) {
                continue;
            }
            let bounds @ [x0, x1, z0, z1, plane] = quad.top_bounds();
            if texture == 0 {
                let x = ((x0 + x1) * 0.5).round() as i32;
                let z = ((z0 + z1) * 0.5).round() as i32;
                if culler.should_cull(BlockPosition::new(x, y, z), Direction::Up) {
                    visible.insert(bounds.map(f32::to_bits));
                }
                continue;
            }
            for z in (z0 + 0.5) as i32..(z1 + 0.5) as i32 {
                for x in (x0 + 0.5) as i32..(x1 + 0.5) as i32 {
                    if culler.should_cull(BlockPosition::new(x, y, z), Direction::Up) {
                        let (x, z) = (x as f32, z as f32);
                        visible
                            .insert([x - 0.5, x + 0.5, z - 0.5, z + 0.5, plane].map(f32::to_bits));
                    }
                }
            }
        }
    }
    visible
}

/// Inclusive horizontal block range of the meshed column.
#[derive(Clone, Copy)]
struct Column {
    min: [i32; 2],
    max: [i32; 2],
}

impl Column {
    fn new(bounds: &BoundingBox) -> Self {
        Self {
            min: [bounds.min[0].round() as i32, bounds.min[2].round() as i32],
            max: [
                bounds.max[0].round() as i32 - 1,
                bounds.max[2].round() as i32 - 1,
            ],
        }
    }

    fn contains(self, p: BlockPosition) -> bool {
        (self.min[0]..=self.max[0]).contains(&p.x) && (self.min[1]..=self.max[1]).contains(&p.z)
    }

    fn on_edge(self, p: BlockPosition) -> bool {
        self.contains(p)
            && (p.x == self.min[0]
                || p.x == self.max[0]
                || p.z == self.min[1]
                || p.z == self.max[1])
    }

    /// The cut plane holding all four corners of a quad.
    fn side(self, quad: &[[f32; 3]; 4]) -> CutSide {
        const EPSILON: f32 = 0.01;
        let planes = [
            (CutSide::NegX, 0, self.min[0] as f32 - 0.5),
            (CutSide::PosX, 0, self.max[0] as f32 + 0.5),
            (CutSide::NegZ, 2, self.min[1] as f32 - 0.5),
            (CutSide::PosZ, 2, self.max[1] as f32 + 0.5),
        ];
        planes
            .into_iter()
            .find(|&(_, axis, plane)| {
                quad.iter()
                    .all(|corner| (corner[axis] - plane).abs() <= EPSILON)
            })
            .map_or(CutSide::None, |(side, _, _)| side)
    }

    /// The edge block behind one cell of a cut face.
    fn owner(self, side: CutSide, quad: &[[f32; 3]; 4]) -> BlockPosition {
        let cell = |axis: usize| {
            let low = quad
                .iter()
                .map(|corner| corner[axis])
                .fold(f32::INFINITY, f32::min);
            (low + 0.5 + 0.001).floor() as i32
        };
        let (x, z) = match side {
            CutSide::NegX => (self.min[0], cell(2)),
            CutSide::PosX => (self.max[0], cell(2)),
            CutSide::NegZ => (cell(0), self.min[1]),
            CutSide::PosZ => (cell(0), self.max[1]),
            CutSide::None => return BlockPosition::new(i32::MIN, i32::MIN, i32::MIN),
        };
        BlockPosition::new(x, cell(1), z)
    }
}

/// The edge blocks of a column and what they see across its cuts.
struct ColumnCuts<'s> {
    column: Column,
    ring: Vec<(BlockPosition, u32)>,
    /// Edge blocks plus the fluid beyond each cut. A waterlogged neighbour
    /// contributes only its water, so its block never culls a cut face.
    context: Vec<(BlockPosition, &'s InputBlock)>,
    dry_groups: FxHashMap<BlockPosition, CutGroup>,
    fluid_groups: FxHashMap<BlockPosition, CutGroup>,
}

impl<'s> ColumnCuts<'s> {
    fn new(
        blocks: &[(BlockPosition, u32)],
        context: &[(BlockPosition, &'s InputBlock)],
        palette: &[InputBlock],
        wet: &[Wet],
        bounds: &BoundingBox,
        source_water: &'s InputBlock,
    ) -> Self {
        let column = Column::new(bounds);
        let ring: Vec<_> = blocks
            .iter()
            .copied()
            .filter(|&(position, _)| column.on_edge(position))
            .collect();
        let mut dry_groups = FxHashMap::default();
        let mut fluid_groups = FxHashMap::default();
        for &(position, state) in &ring {
            let block = &palette[state as usize];
            let (dry, fluid) = match &wet[state as usize] {
                Wet::Dry => (host_cut_group(block), CutGroup::None),
                Wet::Fluid if block.block_id() == "water" => (CutGroup::None, CutGroup::Water),
                Wet::Fluid => continue,
                Wet::Waterlogged(_) => (host_cut_group(block), CutGroup::Water),
            };
            if dry != CutGroup::None {
                dry_groups.insert(position, dry);
            }
            if fluid != CutGroup::None {
                fluid_groups.insert(position, fluid);
            }
        }
        let context = context
            .iter()
            .filter_map(|&(position, block)| {
                if column.contains(position) {
                    column.on_edge(position).then_some((position, block))
                } else if liquid::FluidState::from_block(block).is_some() {
                    Some((position, block))
                } else {
                    liquid::is_waterlogged(block).then_some((position, source_water))
                }
            })
            .collect();
        Self {
            column,
            ring,
            context,
            dry_groups,
            fluid_groups,
        }
    }

    /// Adds the cut faces of one edge pass: opaque and cutout faces join
    /// their layers, blended faces split into tagged parts.
    fn merge(
        &self,
        pass: Pass,
        mut cut: PassOutput,
        passes: &Passes<'_>,
        output: &mut PreparedMesh,
    ) -> Result<(), String> {
        cut.retain(|quad| self.column.side(quad) != CutSide::None, false);
        if pass == Pass::Fluids {
            self.fluid_walls(passes, &output.atlas, |wall| {
                let layer = match wall.fluid {
                    liquid::FluidType::Water => &mut cut.transparent,
                    liquid::FluidType::Lava => &mut cut.opaque,
                };
                for quad in wall.quads(passes.fluid_color(wall.fluid)) {
                    quad.push(layer, &FLUID_PATTERN);
                }
            });
        }
        append_layer(pass.opaque(output), cut.opaque)?;
        append_layer(&mut output.cutout, cut.cutout)?;
        output.transparent.extend(self.split(cut.transparent, pass));
        for mut material in cut.materials {
            let layers = self.split(std::mem::take(&mut material.transparent), pass);
            match output
                .greedy_materials
                .iter()
                .position(|known| known.texture_path == material.texture_path)
            {
                Some(index) => {
                    append_layer(&mut output.greedy_materials[index].opaque, material.opaque)?;
                    output.greedy_materials[index].transparent.extend(layers);
                }
                None => {
                    let mut material = crate::batch::PreparedMaterial::from(material);
                    material.transparent = layers;
                    output.greedy_materials.push(material);
                }
            }
        }
        Ok(())
    }

    /// Splits blended cut faces into one part per side and cull group, each
    /// quad covering one edge cell. Faces without a grouped cell stay whole.
    fn split(&self, layer: MeshLayer, pass: Pass) -> Vec<TaggedLayer> {
        let groups = if pass == Pass::Fluids {
            &self.fluid_groups
        } else {
            &self.dry_groups
        };
        if layer.indices.is_empty() {
            return Vec::new();
        }
        if groups.is_empty() {
            return vec![pass.blended(layer)];
        }
        if quad_layout(&layer).is_none() {
            debug_assert!(false, "schematic-mesher emitted shared quad vertices");
            return vec![pass.blended(layer)];
        }
        let mut kept = MeshLayer::new();
        let mut cuts: BTreeMap<(CutSide, CutGroup), MeshLayer> = BTreeMap::new();
        for (quad, pattern) in read_quads(&layer) {
            let side = self.column.side(&quad.positions);
            self.cut_cells(&quad, side, groups, |cell, _, group| match group {
                Some(group) => cell.push(cuts.entry((side, group)).or_default(), &pattern),
                None => cell.push(&mut kept, &pattern),
            });
        }
        let mut result = Vec::with_capacity(cuts.len() + 1);
        if !kept.indices.is_empty() {
            result.push(pass.blended(kept));
        }
        result.extend(
            cuts.into_iter()
                .map(|((cut_side, cut_group), layer)| TaggedLayer {
                    cut_side,
                    cut_group,
                    ..pass.blended(layer)
                }),
        );
        result
    }

    /// Visits a blended quad cell by cell, each with its place in the quad and
    /// its group. A quad off the cut, or without a grouped cell, stays whole.
    fn cut_cells(
        &self,
        quad: &Quad,
        side: CutSide,
        groups: &FxHashMap<BlockPosition, CutGroup>,
        mut visit: impl FnMut(&Quad, &Corners, Option<CutGroup>),
    ) {
        let group = |cell: &Quad| {
            groups
                .get(&self.column.owner(side, &cell.positions))
                .copied()
        };
        let steps = [
            edge_steps(quad.positions[0], quad.positions[1]),
            edge_steps(quad.positions[0], quad.positions[3]),
        ];
        let whole = side == CutSide::None
            || (steps != [1, 1]
                && !unit_cells(steps).any(|corners| group(&quad.at(&corners)).is_some()));
        if whole {
            visit(quad, &WHOLE, None);
            return;
        }
        for corners in unit_cells(steps) {
            let cell = quad.at(&corners);
            visit(&cell, &corners, group(&cell));
        }
    }

    /// Visits the fluid sides the mesher culled against the same fluid beyond
    /// a cut, so a column can draw them while its neighbour is absent.
    fn fluid_walls<'r>(
        &self,
        passes: &Passes<'_>,
        atlas: &'r TextureAtlas,
        mut visit: impl FnMut(FluidWall<'r>),
    ) {
        let Some(liquids) = passes.liquids else {
            return;
        };
        let Column { min, max } = self.column;
        for &(position, state) in &self.ring {
            let state = state as usize;
            let Some(fluid) = liquid::FluidState::from_block(passes.block(true, state)) else {
                continue;
            };
            let mut cut_sides = [CutSide::None; 4];
            let mut cut_count = 0;
            for (on_boundary, side, neighbor) in [
                (
                    position.x == min[0],
                    CutSide::NegX,
                    BlockPosition::new(position.x - 1, position.y, position.z),
                ),
                (
                    position.x == max[0],
                    CutSide::PosX,
                    BlockPosition::new(position.x + 1, position.y, position.z),
                ),
                (
                    position.z == min[1],
                    CutSide::NegZ,
                    BlockPosition::new(position.x, position.y, position.z - 1),
                ),
                (
                    position.z == max[1],
                    CutSide::PosZ,
                    BlockPosition::new(position.x, position.y, position.z + 1),
                ),
            ] {
                let same_fluid = on_boundary
                    && liquids.get(&neighbor).is_some_and(|neighbor| {
                        liquid::FluidState::from_block(neighbor)
                            .is_some_and(|neighbor| neighbor.fluid_type == fluid.fluid_type)
                            || (fluid.fluid_type == liquid::FluidType::Water
                                && liquid::is_waterlogged(neighbor))
                    });
                if same_fluid {
                    cut_sides[cut_count] = side;
                    cut_count += 1;
                }
            }
            if cut_count == 0 {
                continue;
            }
            let heights = liquid::corner_heights(position, &fluid, liquids);
            let Some(region) = atlas
                .get_region(fluid.flow_texture())
                .or_else(|| super::atlas::missing_region(atlas))
            else {
                continue;
            };
            for &side in &cut_sides[..cut_count] {
                visit(FluidWall {
                    position,
                    state,
                    fluid: fluid.fluid_type,
                    heights,
                    side,
                    region,
                });
            }
        }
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

/// Corner order of the mesher's fluid quads.
const FLUID_PATTERN: [u32; 6] = [0, 3, 2, 0, 2, 1];

/// One side of an edge fluid cell that meets the same fluid beyond a cut.
struct FluidWall<'a> {
    position: BlockPosition,
    state: usize,
    fluid: liquid::FluidType,
    heights: [f32; 4],
    side: CutSide,
    region: &'a AtlasRegion,
}

impl FluidWall<'_> {
    /// The outer and inner face, matching the fluid sides the mesher draws.
    fn quads(&self, base_color: [f32; 4]) -> impl Iterator<Item = Quad> {
        self.faces(base_color).into_iter().flatten()
    }

    fn faces(&self, base_color: [f32; 4]) -> Option<[Quad; 2]> {
        let x = self.position.x as f32 - 0.5;
        let y = self.position.y as f32 - 0.5;
        let z = self.position.z as f32 - 0.5;
        let eps = 0.001;
        let [h_nw, h_ne, h_se, h_sw] = self.heights;
        let (bl, br, h_left, h_right, normal, direction) = match self.side {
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
            CutSide::None => return None,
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
        let quad_uv = |u: f32, v: f32| self.region.transform_uv(u, v);
        let front = Quad {
            positions: [tl, tr, br, bl],
            normals: [normal; 4],
            uvs: [
                quad_uv(0.0, 1.0 - h_left),
                quad_uv(1.0, 1.0 - h_right),
                quad_uv(1.0, 1.0),
                quad_uv(0.0, 1.0),
            ],
            colors: [color; 4],
        };
        let back = Quad {
            positions: [tr, tl, bl, br],
            normals: [[-normal[0], -normal[1], -normal[2]]; 4],
            uvs: [
                quad_uv(1.0, 1.0 - h_right),
                quad_uv(0.0, 1.0 - h_left),
                quad_uv(0.0, 1.0),
                quad_uv(1.0, 1.0),
            ],
            colors: [color; 4],
        };
        Some([front, back])
    }
}

/// One independent quad's vertex attributes.
#[derive(Clone, Copy)]
struct Quad {
    positions: [[f32; 3]; 4],
    normals: [[f32; 3]; 4],
    uvs: [[f32; 2]; 4],
    colors: [[f32; 4]; 4],
}

impl Quad {
    fn read(layer: &MeshLayer, base: usize) -> Self {
        Self {
            positions: std::array::from_fn(|i| layer.positions[base + i]),
            normals: std::array::from_fn(|i| layer.normals[base + i]),
            uvs: std::array::from_fn(|i| layer.uvs[base + i]),
            colors: std::array::from_fn(|i| layer.colors[base + i]),
        }
    }

    fn is_top(&self, y: f32) -> bool {
        self.normals.iter().all(|n| n[1] > 0.9999)
            && self.positions.iter().all(|p| (p[1] - y).abs() < 0.0001)
    }

    fn top_bounds(&self) -> [f32; 5] {
        let [x, y, z] = self.positions[0];
        let mut bounds = [x, x, z, z, (y - 0.5).round() + 0.5];
        for &[x, _, z] in &self.positions[1..] {
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].max(x);
            bounds[2] = bounds[2].min(z);
            bounds[3] = bounds[3].max(z);
        }
        bounds
    }

    /// The part of this quad between `corners`.
    fn at(&self, corners: &Corners) -> Quad {
        Quad {
            positions: corners.map(|(s, t)| bilerp(&self.positions, s, t)),
            normals: corners.map(|(s, t)| bilerp(&self.normals, s, t)),
            uvs: corners.map(|(s, t)| bilerp(&self.uvs, s, t)),
            colors: corners.map(|(s, t)| bilerp(&self.colors, s, t)),
        }
    }

    fn translate(&mut self, offset: [f32; 3]) {
        for position in &mut self.positions {
            for (value, offset) in position.iter_mut().zip(offset) {
                *value += offset;
            }
        }
    }

    fn push(&self, target: &mut MeshLayer, pattern: &[u32; 6]) {
        let base = target.positions.len() as u32;
        target.positions.extend_from_slice(&self.positions);
        target.normals.extend_from_slice(&self.normals);
        target.uvs.extend_from_slice(&self.uvs);
        target.colors.extend_from_slice(&self.colors);
        target
            .indices
            .extend(pattern.iter().map(|&local| base + local));
    }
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

/// The quads of a layer [`quad_layout`] accepts, each with its corner order.
fn read_quads(layer: &MeshLayer) -> impl Iterator<Item = (Quad, [u32; 6])> {
    let quads = layer.indices.as_chunks::<6>().0.iter().enumerate();
    quads.map(move |(index, indices)| {
        let base = index * 4;
        let pattern = indices.map(|corner| corner - base as u32);
        (Quad::read(layer, base), pattern)
    })
}

/// Compacts `layer` in place to the quads `keep` accepts. Returns false,
/// leaving the layer untouched, when it is not independent quads.
fn retain_quads(layer: &mut MeshLayer, keep: impl Fn(&[[f32; 3]; 4]) -> bool) -> bool {
    if layer.indices.is_empty() {
        return true;
    }
    let Some(quads) = quad_layout(layer) else {
        debug_assert!(false, "schematic-mesher emitted shared quad vertices");
        return false;
    };
    let mut kept = 0;
    for quad in 0..quads {
        let base = quad * 4;
        let corners: [[f32; 3]; 4] = std::array::from_fn(|i| layer.positions[base + i]);
        if !keep(&corners) {
            continue;
        }
        if kept != quad {
            let to = kept * 4;
            layer.positions.copy_within(base..base + 4, to);
            layer.normals.copy_within(base..base + 4, to);
            layer.uvs.copy_within(base..base + 4, to);
            layer.colors.copy_within(base..base + 4, to);
            for i in 0..6 {
                layer.indices[kept * 6 + i] = layer.indices[quad * 6 + i] - base as u32 + to as u32;
            }
        }
        kept += 1;
    }
    layer.positions.truncate(kept * 4);
    layer.normals.truncate(kept * 4);
    layer.uvs.truncate(kept * 4);
    layer.colors.truncate(kept * 4);
    layer.indices.truncate(kept * 6);
    true
}

fn edge_steps(a: [f32; 3], b: [f32; 3]) -> usize {
    let length = (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs());
    (length.round() as i32).max(1) as usize
}

/// Four points inside a quad, as fractions of its first and last edge.
type Corners = [(f32, f32); 4];

const WHOLE: Corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

/// The `steps[0]` by `steps[1]` unit cells of a quad, row by row.
fn unit_cells(steps: [usize; 2]) -> impl Iterator<Item = Corners> {
    (0..steps[1]).flat_map(move |j| {
        (0..steps[0]).map(move |i| {
            let s = [i, i + 1].map(|v| v as f32 / steps[0] as f32);
            let t = [j, j + 1].map(|v| v as f32 / steps[1] as f32);
            [(s[0], t[0]), (s[1], t[0]), (s[1], t[1]), (s[0], t[1])]
        })
    })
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

/// Inputs of a mesh with shader attributes.
pub(crate) struct Shading<'a> {
    /// One entry per palette state.
    pub(crate) states: &'a [StateShading],
    /// The rule of `minecraft:water`, for the water of waterlogged blocks.
    pub(crate) water: BlockRule,
    /// Light around the meshed blocks, [`REACH`](super::light::REACH) cells
    /// beyond them.
    pub(crate) light: &'a Light<'a>,
}

/// Everything a shaded mesh needs to know about one palette state. Building it
/// is the expensive part, so callers keep it for as long as the palette.
pub(crate) struct StateShading {
    pub(crate) light: LightCell,
    rule: BlockRule,
    /// `None` when texture keys include the position, which leaves every block
    /// with quads of its own.
    quads: Option<Vec<StateQuad>>,
    /// Whether opaque neighbours on all sides hide every quad.
    enclosable: bool,
}

/// A quad with its shader attributes, light aside.
#[derive(Clone, Copy)]
struct ShadedQuad {
    quad: Quad,
    pattern: [u32; 6],
    surface: Surface,
    /// Ambient occlusion brightness per corner, 1 when open.
    occlusion: [f32; 4],
}

impl ShadedQuad {
    fn open(quad: Quad, pattern: [u32; 6]) -> Self {
        Self {
            surface: Surface::new(&quad.positions, quad.normals[0], &quad.uvs),
            quad,
            pattern,
            occlusion: [1.0; 4],
        }
    }
}

/// One quad of a palette state, drawn around the origin.
struct StateQuad {
    quad: ShadedQuad,
    alpha_mode: u32,
    class: PartClass,
    /// Hidden while the culler closes this side of the block.
    cull: Option<Direction>,
    occlusion: Option<Occlusion>,
}

/// Where a quad reads its ambient occlusion from.
struct Occlusion {
    direction: Direction,
    /// The culler's corner for each vertex.
    corners: [usize; 4],
}

impl Occlusion {
    /// The culler numbers the corners of an unrotated face. Matching them by
    /// place keeps rotated models dark in the right corner.
    fn new(direction: Direction, quad: &Quad) -> Self {
        let corners = get_ao_neighbors(direction).map(|(_, _, corner)| corner);
        let middle: [f32; 3] = std::array::from_fn(|axis| {
            quad.positions
                .iter()
                .map(|corner| corner[axis])
                .sum::<f32>()
                * 0.25
        });
        Self {
            direction,
            corners: quad.positions.map(|position| {
                let towards = |corner: usize| -> f32 {
                    (0..3)
                        .map(|axis| (position[axis] - middle[axis]) * corners[corner][axis] as f32)
                        .sum()
                };
                (1..4).fold(0, |best, corner| {
                    if towards(corner) > towards(best) {
                        corner
                    } else {
                        best
                    }
                })
            }),
        }
    }

    fn levels(&self, culler: &FaceCuller<'_>, cell: BlockPosition) -> [u8; 4] {
        let levels = culler.calculate_ao(cell, self.direction);
        self.corners.map(|corner| levels[corner])
    }
}

/// What the mesher's output leaves out about a block model's quad.
#[derive(Clone, Copy)]
struct FaceTraits {
    cull: Option<Direction>,
    /// The side whose ambient occlusion applies, `None` for unshaded elements.
    occlusion: Option<Direction>,
}

/// Draws palette states one at a time, so each quad's block is known.
///
/// `MeshBuilder` merges its blocks without saying which one a quad came from,
/// and a model may reach outside its cell. Dry quads do not depend on their
/// position, so one build per state and a copy per block attribute every quad.
pub(crate) struct StateMesher<'a> {
    pack: &'a ResourcePack,
    config: MesherConfig,
    resolver: ModelResolver<'a>,
    shared_atlas: &'a TextureAtlas,
    /// Pixel-free copy that every build borrows in turn.
    atlas: TextureAtlas,
    alias_missing_refs: bool,
}

impl<'a> StateMesher<'a> {
    pub(crate) fn new(
        pack: &'a ResourcePack,
        config: &MesherConfig,
        shared_atlas: &'a TextureAtlas,
        alias_missing_refs: bool,
    ) -> Self {
        let mut config = config.clone();
        config.greedy_meshing = false;
        config.ambient_occlusion = false;
        Self {
            pack,
            config,
            resolver: ModelResolver::new(pack),
            shared_atlas,
            atlas: atlas_metadata(shared_atlas),
            alias_missing_refs,
        }
    }

    pub(crate) fn shading(
        &mut self,
        block: &InputBlock,
        wet: &Wet,
        rules: &dyn ShaderRules,
    ) -> Result<StateShading, String> {
        let rule = if let Some(entity) = super::entity_name(block) {
            BlockRule {
                id: rules.entity(&entity),
                layer: None,
            }
        } else {
            let mut properties: Vec<_> = block
                .properties
                .iter()
                .map(|(key, value)| (key.as_str(), value.as_str()))
                .collect();
            properties.sort_unstable();
            rules.block(&super::namespaced(&block.name), &properties)
        };
        let plain;
        let dry = match wet {
            Wet::Fluid => None,
            Wet::Waterlogged(dry) => Some(dry),
            Wet::Dry => {
                plain = super::sign_board::strip(block);
                Some(plain.as_ref().unwrap_or(block))
            }
        };
        let quads = match dry {
            None => Some(Vec::new()),
            Some(dry) if super::atlas::position_dependent(dry) => None,
            Some(dry) => Some(self.quads(BlockPosition::new(0, 0, 0), dry, rule.layer)?),
        };
        Ok(StateShading {
            light: light_cell(block),
            rule,
            enclosable: quads
                .as_ref()
                .is_some_and(|quads| quads.iter().all(|quad| quad.cull.is_some())),
            quads,
        })
    }

    /// Every quad `block` can show at `position`, layer by layer in the
    /// mesher's order.
    fn quads(
        &mut self,
        position: BlockPosition,
        block: &InputBlock,
        layer: Option<RenderLayer>,
    ) -> Result<Vec<StateQuad>, String> {
        let mut builder = MeshBuilder::new(self.pack, &self.config, None, None, None);
        builder
            .add_block(position, block)
            .map_err(|error| error.to_string())?;
        let mut supplied = std::mem::replace(&mut self.atlas, TextureAtlas::empty());
        if self.alias_missing_refs {
            supplied = alias_missing(supplied, builder.texture_refs(), self.shared_atlas);
        }
        let (opaque, cutout, transparent, built, _, _) = builder
            .build(Some(supplied))
            .map_err(|error| error.to_string())?;
        // Only a repacked atlas has pixels, so states need no region check each.
        if !self.alias_missing_refs && !built.pixels.is_empty() {
            validate_atlas(self.shared_atlas, &built)?;
        }
        self.atlas = built;
        // Entity models and particles follow the block's own models.
        let model = if block.name.starts_with(super::ENTITY_PREFIX) {
            PartClass::Entity
        } else if detect_block_entity(block).is_some() {
            PartClass::BlockEntity
        } else {
            PartClass::Terrain
        };
        let mut quads = Vec::new();
        for ((alpha_mode, mesh), faces) in (0..)
            .zip([opaque, cutout, transparent])
            .zip(self.model_faces(block))
        {
            if quad_layout(&mesh).is_none_or(|count| count < faces.len()) {
                return Err(format!(
                    "The mesher drew {} differently than its model.",
                    block.name
                ));
            }
            let mut faces = faces.into_iter();
            for (mut quad, pattern) in read_quads(&mesh) {
                quad.normals = [plane_normal(&quad.positions, quad.normals[0]); 4];
                let face = faces.next();
                let class = if face.is_some() {
                    PartClass::Terrain
                } else {
                    model
                };
                quads.push(StateQuad {
                    quad: ShadedQuad::open(quad, pattern),
                    alpha_mode: layer
                        .filter(|_| class == PartClass::Terrain)
                        .map_or(alpha_mode, RenderLayer::alpha_mode),
                    class,
                    cull: face.and_then(|face| face.cull),
                    occlusion: face
                        .and_then(|face| face.occlusion)
                        .map(|direction| Occlusion::new(direction, &quad)),
                });
            }
        }
        Ok(quads)
    }

    /// The faces of a state's block models per alpha mode, in the order and
    /// layers `MeshBuilder::add_block` gives their quads. Empty for states the
    /// mesher resolves no model for.
    fn model_faces(&self, block: &InputBlock) -> [Vec<FaceTraits>; 3] {
        let mut faces = [Vec::new(), Vec::new(), Vec::new()];
        if detect_mob(block).is_some() {
            return faces;
        }
        let Ok(variants) = StateResolver::new(self.pack).resolve(block) else {
            return faces;
        };
        let Ok(models) = variants
            .iter()
            .map(|variant| self.resolver.resolve(&variant.model))
            .collect::<Result<Vec<_>, _>>()
        else {
            return faces;
        };
        for (variant, model) in variants.iter().zip(&models) {
            let turned = |direction: Direction| direction.rotate_by_transform(variant.x, variant.y);
            let textures = self.resolver.resolve_textures(model);
            for element in &model.elements {
                for direction in Direction::ALL {
                    let Some(face) = element.faces.get(&direction) else {
                        continue;
                    };
                    let texture = self.pack.get_texture(face_texture(face, &textures));
                    // The mesher blends lone unshaded faces as glow overlays.
                    let glow =
                        !element.shade && element.faces.len() == 1 && face.cullface.is_none();
                    let alpha_mode = if glow || texture.is_some_and(TextureData::has_translucency) {
                        2
                    } else {
                        usize::from(texture.is_some_and(TextureData::has_transparency))
                    };
                    faces[alpha_mode].push(FaceTraits {
                        cull: face.cullface.map(turned),
                        occlusion: element.shade.then(|| turned(direction)),
                    });
                }
            }
        }
        faces
    }
}

/// Identity of an output part. Parts draw in this order, so lava precedes other
/// opaque geometry and water precedes everything that blends over it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PartKey {
    alpha_mode: u32,
    liquid: Reverse<Option<Liquid>>,
    class: PartClass,
    cut_side: CutSide,
    cut_group: CutGroup,
    /// The font page sampled instead of the atlas.
    page: Option<u8>,
}

impl PartKey {
    fn new(alpha_mode: u32, class: PartClass) -> Self {
        Self {
            alpha_mode,
            liquid: Reverse(None),
            class,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
            page: None,
        }
    }
}

/// Encodes a quad drawn around the origin as a cap under the open sky.
fn cap_face(
    quad: &ShadedQuad,
    alpha_mode: u32,
    liquid: Option<Liquid>,
    source: &QuadSource,
) -> Result<ShadedFace, String> {
    let mut layer = ShaderLayer::default();
    quad.quad.push(&mut layer.mesh, &quad.pattern);
    let positions = &quad.quad.positions;
    let light = [f32::from(source.emission) / 15.0, 1.0, 1.0];
    layer
        .attributes
        .push_quad(positions, [light; 4], source, &quad.surface);
    // Walk around the quad from one end of the diagonal its triangles share.
    let [a, b, c, second @ ..] = quad.pattern.map(|corner| corner as usize);
    let [a, b, c] = if !second.contains(&b) {
        [a, b, c]
    } else if !second.contains(&a) {
        [c, a, b]
    } else {
        [b, c, a]
    };
    let corners = [a, b, c, 6 - a - b - c];
    let mut surfaces = [[0; SURFACE_STRIDE]; 4];
    let mut bytes = Vec::with_capacity(SURFACE_STRIDE);
    for (surface, corner) in surfaces.iter_mut().zip(corners) {
        bytes.clear();
        write_surface(&layer.mesh, Some(&layer.attributes), corner, &mut bytes)?;
        surface.copy_from_slice(&bytes);
    }
    Ok(ShadedFace {
        alpha_mode,
        liquid,
        corners: corners.map(|corner| positions[corner]),
        surfaces,
    })
}

/// Which quads of a run to keep in a mesh with column cuts.
#[derive(Clone, Copy)]
enum Faces<'a> {
    All,
    /// Those off the cut planes.
    Inner(&'a ColumnCuts<'a>),
    /// Those on a cut plane.
    Cut(&'a ColumnCuts<'a>),
}

/// Assembles a mesh with shader attributes.
struct ShadedBuild<'a> {
    passes: &'a Passes<'a>,
    shading: &'a Shading<'a>,
    liquids: &'a FxHashMap<BlockPosition, &'a InputBlock>,
    /// Draws the states whose quads depend on their position.
    positioned: Option<StateMesher<'a>>,
    parts: BTreeMap<PartKey, ShaderLayer>,
    caps: CapCollector,
    /// The cap models of each state, first by whether they are of its fluid, then by a bit for
    /// the top and one for the bottom.
    cap_models: Vec<[[Option<u32>; 4]; 2]>,
}

impl ShadedBuild<'_> {
    /// Draws the fluids of `blocks` or everything else, recording sign boards
    /// when asked to.
    fn run(
        &mut self,
        fluids: bool,
        blocks: &[(BlockPosition, u32)],
        culler: Option<&FaceCuller<'_>>,
        faces: Faces<'_>,
        mut boards: Option<&mut Vec<(BlockPosition, usize)>>,
    ) -> Result<(), String> {
        let passes = self.passes;
        for &(position, state) in blocks {
            let state = state as usize;
            let absent = if fluids {
                matches!(passes.wet[state], Wet::Dry)
            } else {
                matches!(passes.wet[state], Wet::Fluid)
            };
            if absent {
                continue;
            }
            if passes.caps
                && let Some(culler) = culler
                && !matches!(faces, Faces::Cut(_))
            {
                if fluids {
                    self.cap_fluid(state, position, culler)?;
                } else {
                    self.cap_block(state, position, culler)?;
                }
            }
            // A cut can expose blocks that others enclose. Caps stand in for
            // fluids and for the quads their neighbours hide.
            let enclosable = fluids || !passes.caps || self.shading.states[state].enclosable;
            if enclosable
                && (passes.config.cull_occluded_blocks
                    && culler.is_some_and(|culler| culler.is_fully_occluded(position)))
            {
                continue;
            }
            if fluids {
                self.fluid(state, position, culler, faces);
                continue;
            }
            if passes.plain[state].is_some()
                && let Some(boards) = &mut boards
            {
                boards.push((position, state));
            }
            self.draw(state, position, [0.0; 3], culler, faces)?;
        }
        Ok(())
    }

    /// Copies the quads of a dry state or an entity to `cell`, moved by
    /// `offset`.
    fn draw(
        &mut self,
        state: usize,
        cell: BlockPosition,
        offset: [f32; 3],
        culler: Option<&FaceCuller<'_>>,
        faces: Faces<'_>,
    ) -> Result<(), String> {
        let (passes, known) = (self.passes, &self.shading.states[state]);
        let config = passes.config;
        let mut source = self.source(state, cell);
        for (value, offset) in source.centre.iter_mut().zip(offset) {
            *value += offset;
        }
        let built;
        let (quads, shift) = match &known.quads {
            Some(quads) => (quads, source.centre),
            None => {
                let mesher = self.positioned.get_or_insert_with(|| {
                    StateMesher::new(
                        passes.pack,
                        config,
                        passes.shared_atlas,
                        passes.alias_missing_refs,
                    )
                });
                built = mesher.quads(cell, passes.block(false, state), known.rule.layer)?;
                (&built, offset)
            }
        };
        for model in quads {
            // Faces on a cut stay for as long as the column beyond it is absent.
            if let (Some(direction), Some(culler)) = (model.cull, culler)
                && match faces {
                    Faces::Cut(_) => culler.should_cull(cell, direction),
                    Faces::All | Faces::Inner(_) => self.hides(culler, cell, direction),
                }
            {
                continue;
            }
            let mut quad = model.quad;
            quad.quad.translate(shift);
            if let (Some(occlusion), Some(culler)) = (&model.occlusion, culler)
                && config.ambient_occlusion
            {
                let levels = occlusion.levels(culler, cell);
                // The diagonal and the curve are those of the mesher.
                if levels[0] + levels[2] > levels[1] + levels[3] {
                    quad.pattern = [1, 0, 3, 1, 3, 2];
                }
                quad.occlusion =
                    levels.map(|level| 1.0 - config.ao_intensity * (1.0 - f32::from(level) / 3.0));
            }
            let key = PartKey::new(model.alpha_mode, model.class);
            self.place(faces, key, &quad, &source);
        }
        Ok(())
    }

    fn fluid(
        &mut self,
        state: usize,
        position: BlockPosition,
        culler: Option<&FaceCuller<'_>>,
        faces: Faces<'_>,
    ) {
        let passes = self.passes;
        let Some(fluid) = liquid::FluidState::from_block(passes.block(true, state)) else {
            return;
        };
        let color = passes.fluid_color(fluid.fluid_type);
        let (vertices, indices, textures) = liquid::generate_fluid_geometry(
            position,
            &fluid,
            self.liquids,
            |cell| culler.is_some_and(|culler| culler.is_fully_opaque_at(cell)),
            color,
        );
        let (key, source) = self.fluid_part(state, position, fluid.fluid_type);
        let quads = vertices.as_chunks::<4>().0.iter();
        let patterns = indices.as_chunks::<6>().0.iter();
        for (index, ((corners, pattern), texture)) in quads.zip(patterns).zip(&textures).enumerate()
        {
            let atlas = passes.shared_atlas;
            let region = atlas
                .get_region(texture.texture)
                .or_else(|| super::atlas::missing_region(atlas));
            let quad = Quad {
                positions: corners.map(|vertex| vertex.position),
                normals: corners.map(|vertex| vertex.normal),
                uvs: corners.map(|vertex| {
                    let [u, v] = vertex.uv;
                    region.map_or([u, v], |region| region.transform_uv(u, v))
                }),
                // The mesher darkens fluid sides by direction. That is light.
                colors: [color; 4],
            };
            let pattern = pattern.map(|corner| corner - index as u32 * 4);
            self.place(faces, key, &ShadedQuad::open(quad, pattern), &source);
        }
    }

    fn fluid_walls(&mut self, cuts: &ColumnCuts<'_>) {
        let passes = self.passes;
        cuts.fluid_walls(passes, passes.shared_atlas, |wall| {
            let color = passes.fluid_color(wall.fluid);
            let (key, source) = self.fluid_part(wall.state, wall.position, wall.fluid);
            for mut quad in wall.quads(color) {
                quad.colors = [color; 4];
                let quad = ShadedQuad::open(quad, FLUID_PATTERN);
                self.place(Faces::Cut(cuts), key, &quad, &source);
            }
        });
    }

    /// Draws the lettering of a sign whose board is already drawn.
    fn board(
        &mut self,
        position: BlockPosition,
        state: usize,
        font: Option<&super::sign_board::Metrics>,
    ) {
        let passes = self.passes;
        let Some(plain) = &passes.plain[state] else {
            return;
        };
        let mut glyphs = MeshLayer::new();
        let mut pages = BTreeMap::new();
        super::sign_board::emit(
            font.zip(passes.shared_atlas.get_region(super::sign_board::FONT_TILE)),
            &passes.palette[state],
            plain,
            position,
            &mut glyphs,
            &mut pages,
        );
        let source = self.source(state, position);
        let pages = pages.iter().map(|(&page, layer)| (Some(page), layer));
        for (page, layer) in std::iter::once((None, &glyphs)).chain(pages) {
            let key = PartKey {
                page,
                ..PartKey::new(1, PartClass::BlockEntity)
            };
            for (quad, pattern) in read_quads(layer) {
                self.push(key, &ShadedQuad::open(quad, pattern), &source);
            }
        }
    }

    fn source(&self, state: usize, cell: BlockPosition) -> QuadSource {
        let known = &self.shading.states[state];
        QuadSource {
            id: known.rule.id,
            emission: known.light.emission,
            cell,
            centre: [cell.x as f32, cell.y as f32, cell.z as f32],
        }
    }

    /// The part and the source of a state's fluid. The water of a waterlogged
    /// block is water, so it neither glows nor maps like its host.
    fn fluid_part(
        &self,
        state: usize,
        cell: BlockPosition,
        fluid: liquid::FluidType,
    ) -> (PartKey, QuadSource) {
        let mut source = self.source(state, cell);
        let mut layer = self.shading.states[state].rule.layer;
        if matches!(self.passes.wet[state], Wet::Waterlogged(_)) {
            source.id = self.shading.water.id;
            source.emission = 0;
            layer = self.shading.water.layer;
        }
        let (liquid, alpha_mode) = match fluid {
            liquid::FluidType::Water => (Liquid::Water, 2),
            liquid::FluidType::Lava => (Liquid::Lava, 0),
        };
        let alpha_mode = layer.map_or(alpha_mode, RenderLayer::alpha_mode);
        let key = PartKey {
            liquid: Reverse(Some(liquid)),
            ..PartKey::new(alpha_mode, PartClass::Terrain)
        };
        (key, source)
    }

    /// Adds a quad if `faces` admits it. Blended quads on a cut are split and
    /// tagged as [`ColumnCuts::split`] does.
    fn place(&mut self, faces: Faces<'_>, key: PartKey, quad: &ShadedQuad, source: &QuadSource) {
        let (cuts, on_cut) = match faces {
            Faces::All => return self.push(key, quad, source),
            Faces::Inner(cuts) => (cuts, false),
            Faces::Cut(cuts) => (cuts, true),
        };
        let side = cuts.column.side(&quad.quad.positions);
        if (side != CutSide::None) != on_cut {
            return;
        }
        if !on_cut || key.alpha_mode != 2 {
            return self.push(key, quad, source);
        }
        let groups = if key.liquid.0.is_some() {
            &cuts.fluid_groups
        } else {
            &cuts.dry_groups
        };
        cuts.cut_cells(&quad.quad, side, groups, |cell, corners, group| {
            let key = group.map_or(key, |cut_group| PartKey {
                cut_side: side,
                cut_group,
                ..key
            });
            let occlusion = quad.occlusion.map(|value| [value]);
            let cell = ShadedQuad {
                quad: *cell,
                occlusion: corners.map(|(s, t)| bilerp(&occlusion, s, t)[0]),
                ..*quad
            };
            self.push(key, &cell, source);
        });
    }

    fn push(&mut self, key: PartKey, quad: &ShadedQuad, source: &QuadSource) {
        let Quad {
            positions, normals, ..
        } = &quad.quad;
        let light = std::array::from_fn(|corner| {
            let light = self.shading.light;
            let [block, sky] = light.vertex(source.cell, positions[corner], normals[corner]);
            [block, sky, quad.occlusion[corner]]
        });
        let layer = self.parts.entry(key).or_default();
        quad.quad.push(&mut layer.mesh, &quad.pattern);
        layer
            .attributes
            .push_quad(positions, light, source, &quad.surface);
    }

    /// Whether nothing shows on `side` of a block but through a cut.
    fn hides(&self, culler: &FaceCuller<'_>, cell: BlockPosition, side: Direction) -> bool {
        // The culler lets textures with holes show what is behind them, even on grass blocks.
        culler.should_cull(cell, side) || self.shading.light.is_occluded(cell, side)
    }

    /// Records the top and bottom of a dry block that `culler` hides.
    fn cap_block(
        &mut self,
        state: usize,
        cell: BlockPosition,
        culler: &FaceCuller<'_>,
    ) -> Result<(), String> {
        let above = self.hides(culler, cell, Direction::Up);
        let below = self.hides(culler, cell, Direction::Down);
        self.cap(state, cell, false, [above, below], |build| {
            Ok([
                build.dry_caps(state, above, Direction::Up)?,
                build.dry_caps(state, below, Direction::Down)?,
            ])
        })
    }

    /// Records the top and bottom of a fluid block inside its fluid or enclosed by others.
    fn cap_fluid(
        &mut self,
        state: usize,
        cell: BlockPosition,
        culler: &FaceCuller<'_>,
    ) -> Result<(), String> {
        let passes = self.passes;
        let Some(fluid) = liquid::FluidState::from_block(passes.block(true, state)) else {
            return Ok(());
        };
        let fluid = fluid.fluid_type;
        let same = |side| {
            self.liquids.get(&cell.neighbor(side)).is_some_and(|other| {
                let lava = other.block_id() == "lava";
                lava == (fluid == liquid::FluidType::Lava)
            })
        };
        let enclosed = passes.config.cull_occluded_blocks && culler.is_fully_occluded(cell);
        let above = enclosed || same(Direction::Up);
        let below =
            same(Direction::Down) || culler.is_fully_opaque_at(cell.neighbor(Direction::Down));
        self.cap(state, cell, true, [above, below], |build| {
            Ok([
                build.fluid_caps(state, above, fluid, 0.5)?,
                build.fluid_caps(state, below, fluid, -0.5)?,
            ])
        })
    }

    fn cap(
        &mut self,
        state: usize,
        cell: BlockPosition,
        fluid: bool,
        [above, below]: [bool; 2],
        faces: impl FnOnce(&Self) -> Result<[Vec<ShadedFace>; 2], String>,
    ) -> Result<(), String> {
        if !above && !below {
            return Ok(());
        }
        let sides = usize::from(above) | usize::from(below) << 1;
        let model = match self.cap_models[state][usize::from(fluid)][sides] {
            Some(model) => model,
            None => {
                let [tops, bottoms] = faces(self)?;
                let model = self.caps.model(tops, bottoms);
                self.cap_models[state][usize::from(fluid)][sides] = Some(model);
                model
            }
        };
        self.caps.block(cell, model, fluid);
        Ok(())
    }

    fn dry_caps(
        &self,
        state: usize,
        hidden: bool,
        side: Direction,
    ) -> Result<Vec<ShadedFace>, String> {
        let source = self.source(state, BlockPosition::new(0, 0, 0));
        self.shading.states[state]
            .quads
            .iter()
            .flatten()
            .filter(|quad| hidden && quad.cull == Some(side))
            .map(|quad| cap_face(&quad.quad, quad.alpha_mode, None, &source))
            .collect()
    }

    /// The still surface that fills a fluid block at `height` over its middle.
    fn fluid_caps(
        &self,
        state: usize,
        hidden: bool,
        fluid: liquid::FluidType,
        height: f32,
    ) -> Result<Vec<ShadedFace>, String> {
        if !hidden {
            return Ok(Vec::new());
        }
        let (key, source) = self.fluid_part(state, BlockPosition::new(0, 0, 0), fluid);
        let atlas = self.passes.shared_atlas;
        let region = atlas
            .get_region(match fluid {
                liquid::FluidType::Water => "block/water_still",
                liquid::FluidType::Lava => "block/lava_still",
            })
            .or_else(|| super::atlas::missing_region(atlas));
        let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad = Quad {
            positions: corners.map(|[x, z]| [x - 0.5, height, z - 0.5]),
            normals: [[0.0, height.signum(), 0.0]; 4],
            uvs: corners.map(|[u, v]| region.map_or([u, v], |region| region.transform_uv(u, v))),
            colors: [self.passes.fluid_color(fluid); 4],
        };
        let pattern = if height > 0.0 {
            FLUID_PATTERN
        } else {
            [0, 1, 2, 0, 2, 3]
        };
        let quad = ShadedQuad::open(quad, pattern);
        Ok(vec![cap_face(
            &quad,
            key.alpha_mode,
            key.liquid.0,
            &source,
        )?])
    }

    fn finish(self) -> Vec<ShadedPart> {
        self.parts
            .into_iter()
            .map(|(key, layer)| {
                let ShaderLayer {
                    mut mesh,
                    mut attributes,
                } = layer;
                tighten_layer(&mut mesh);
                attributes.shrink_to_fit();
                ShadedPart {
                    tagged: TaggedLayer {
                        layer: mesh,
                        attributes: Some(attributes),
                        class: key.class,
                        cut_side: key.cut_side,
                        cut_group: key.cut_group,
                        liquid: key.liquid.0,
                    },
                    alpha_mode: key.alpha_mode,
                    page: key
                        .page
                        .map(|page| super::font::material((page, MeshLayer::new())).texture_path),
                }
            })
            .collect()
    }
}
