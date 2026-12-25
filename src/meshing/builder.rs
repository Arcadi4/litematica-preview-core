//! Bounded geometry emission through schematic-mesher's public API.

use rustc_hash::{FxHashMap, FxHashSet};
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::mesher::{Mesh, element::MeshBuilder, face_culler::FaceCuller, liquid};
use schematic_mesher::resolver::{ModelResolver, StateResolver};
use schematic_mesher::{
    BlockPosition, BoundingBox, Direction, InputBlock, MeshLayer, MesherConfig, ResourcePack,
    TextureAtlas,
};

use super::EntityInstance;
use crate::batch::{CapLayer, CutGroup, CutSide, Liquid, PreparedMesh, TaggedLayer, TextureKey};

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
}

pub(crate) fn mesh(params: MeshParams<'_>) -> Result<PreparedMesh, String> {
    build(params, false, false)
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
    let mut output = PreparedMesh {
        opaque: MeshLayer::new(),
        lava: MeshLayer::new(),
        cutout: MeshLayer::new(),
        transparent: Vec::new(),
        atlas: atlas_metadata(shared_atlas),
        greedy_materials: Vec::new(),
        caps: Vec::new(),
        bounds,
        chunk_coord: None,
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
            let block = match (pass, &self.wet[state as usize]) {
                (Pass::Fluids, Wet::Waterlogged(_)) => self.source_water,
                (_, Wet::Waterlogged(dry)) => dry,
                _ => self.plain[state as usize]
                    .as_ref()
                    .unwrap_or(&self.palette[state as usize]),
            };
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
        let mut water = self.config.tint_provider.colors().water;
        water[3] = 0.8;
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
            self.restore_fluid_walls(passes, &output.atlas, &mut cut);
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
        let Some(quads) = quad_layout(&layer) else {
            debug_assert!(false, "schematic-mesher emitted shared quad vertices");
            return vec![pass.blended(layer)];
        };
        let mut kept = MeshLayer::new();
        let mut cuts: std::collections::BTreeMap<(CutSide, CutGroup), MeshLayer> =
            std::collections::BTreeMap::new();
        for index in 0..quads {
            let base = index * 4;
            let pattern: [u32; 6] =
                std::array::from_fn(|i| layer.indices[index * 6 + i] - base as u32);
            let quad = Quad::read(&layer, base);
            let side = self.column.side(&quad.positions);
            let group = |cell: &Quad| {
                groups
                    .get(&self.column.owner(side, &cell.positions))
                    .copied()
            };
            let steps = [
                edge_steps(quad.positions[0], quad.positions[1]),
                edge_steps(quad.positions[0], quad.positions[3]),
            ];
            if side == CutSide::None
                || (steps != [1, 1] && !quad.cells(steps).any(|cell| group(&cell).is_some()))
            {
                quad.push(&mut kept, &pattern);
                continue;
            }
            for cell in quad.cells(steps) {
                match group(&cell) {
                    Some(group) => cell.push(cuts.entry((side, group)).or_default(), &pattern),
                    None => cell.push(&mut kept, &pattern),
                }
            }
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

    /// Restores the fluid sides the mesher culled against the same fluid
    /// beyond a cut, so a column can draw them while its neighbour is absent.
    fn restore_fluid_walls(&self, passes: &Passes<'_>, atlas: &TextureAtlas, cut: &mut PassOutput) {
        let Some(liquids) = passes.liquids else {
            return;
        };
        let Column { min, max } = self.column;
        for &(position, state) in &self.ring {
            let block = match &passes.wet[state as usize] {
                Wet::Dry => continue,
                Wet::Waterlogged(_) => passes.source_water,
                Wet::Fluid => &passes.palette[state as usize],
            };
            let Some(fluid) = liquid::FluidState::from_block(block) else {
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
            let (layer, base_color) = match fluid.fluid_type {
                liquid::FluidType::Water => {
                    let mut color = passes.config.tint_provider.colors().water;
                    color[3] = 0.8;
                    (&mut cut.transparent, color)
                }
                liquid::FluidType::Lava => (&mut cut.opaque, [1.0; 4]),
            };
            let Some(region) = atlas
                .get_region(fluid.flow_texture())
                .or_else(|| super::atlas::missing_region(atlas))
            else {
                continue;
            };
            for &side in &cut_sides[..cut_count] {
                push_fluid_side(layer, position, heights, base_color, side, region);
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

    /// The `steps[0]` by `steps[1]` unit cells of this quad, row by row.
    fn cells(self, steps: [usize; 2]) -> impl Iterator<Item = Quad> {
        (0..steps[1]).flat_map(move |j| {
            (0..steps[0]).map(move |i| {
                let s = [i, i + 1].map(|v| v as f32 / steps[0] as f32);
                let t = [j, j + 1].map(|v| v as f32 / steps[1] as f32);
                let corners = [(s[0], t[0]), (s[1], t[0]), (s[1], t[1]), (s[0], t[1])];
                Quad {
                    positions: corners.map(|(s, t)| bilerp(&self.positions, s, t)),
                    normals: corners.map(|(s, t)| bilerp(&self.normals, s, t)),
                    uvs: corners.map(|(s, t)| bilerp(&self.uvs, s, t)),
                    colors: corners.map(|(s, t)| bilerp(&self.colors, s, t)),
                }
            })
        })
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
