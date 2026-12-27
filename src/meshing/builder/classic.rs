use super::*;

mod solid;

/// Blended layers draw in emission order, so fluids mesh before every other
/// state: a pane in front of water must blend over it from any side.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Fluids,
    Greedy,
    Atlas,
}

impl Pass {
    fn opaque(self, mesh: &mut ClassicGeometry) -> &mut MeshLayer {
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

pub(super) fn build(input: Build<'_>) -> Result<PreparedMesh, String> {
    let Build {
        passes,
        blocks,
        entities,
        culler,
        cuts,
        cut_culler,
        font,
        bounds,
    } = input;
    let shared_atlas = passes.shared_atlas;
    let mut boards = Vec::new();
    let mut output = ClassicGeometry::new(atlas_metadata(shared_atlas));
    let reuse_models = culler.is_none() && cuts.is_none() && passes.config.greedy_meshing;
    // A second builder is only needed for cutout/missing-texture states in greedy
    // mode. Finish each builder before starting the next to bound scratch memory.
    for pass in [Pass::Fluids, Pass::Greedy, Pass::Atlas] {
        let main = if reuse_models
            && pass != Pass::Fluids
            && let Some(main) = solid::build(passes, pass, blocks, &mut output.atlas)?
        {
            Some(main)
        } else {
            passes.run(pass, culler, blocks, &mut output.atlas, Some(&mut boards))?
        };
        if let Some(mut main) = main {
            if let Some(cuts) = cuts {
                main.retain(|quad| cuts.column.side(quad) == CutSide::None, true);
            }
            append_layer(pass.opaque(&mut output), main.opaque)?;
            append_layer(&mut output.cutout, main.cutout)?;
            if pass == Pass::Fluids || cuts.is_some() {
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
        if let Some(cuts) = cuts
            && let Some(cut) = passes.run(pass, cut_culler, &cuts.ring, &mut output.atlas, None)?
        {
            cuts.merge(pass, cut, passes, &mut output)?;
        }
    }
    if passes.caps
        && let Some(culler) = culler
    {
        output.caps = passes.caps(blocks, culler, &mut output)?;
    }
    if !entities.is_empty() {
        // The mesher builds every model around a block center; a schematic
        // keeps each entity's exact position. Build each instance alone and
        // move it, so entities sharing one block cell stay separate.
        let mut supplied = std::mem::replace(&mut output.atlas, TextureAtlas::empty());
        for entity in entities {
            let mut builder = MeshBuilder::new(passes.pack, passes.atlas_config, None, None, None);
            builder
                .add_block(entity.cell, &passes.palette[entity.index as usize])
                .map_err(|error| error.to_string())?;
            let supplied_atlas = if passes.alias_missing_refs {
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
            if !passes.alias_missing_refs {
                validate_atlas(shared_atlas, &atlas)?;
            }
            supplied = atlas;
            for layer in [&mut opaque, &mut cutout, &mut transparent] {
                translate_layer(layer, entity.offset);
            }
            append_layer(&mut output.opaque, opaque)?;
            append_layer(&mut output.cutout, cutout)?;
            if cuts.is_some() {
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
        let ascii = font.zip(shared_atlas.get_region(crate::meshing::sign_board::FONT_TILE));
        let mut pages = BTreeMap::new();
        for (position, state) in boards {
            crate::meshing::sign_board::emit(
                ascii,
                &passes.palette[state],
                passes.plain(state).unwrap(),
                position,
                &mut output.cutout,
                &mut pages,
            );
        }
        for page in pages.into_iter().map(crate::meshing::font::material) {
            output.greedy_materials.push(page.into());
        }
    }
    Ok(finish(output, bounds))
}

fn finish(mut output: ClassicGeometry, bounds: BoundingBox) -> PreparedMesh {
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
    PreparedMesh::classic(output, bounds)
}

fn append_blend(output: &mut ClassicGeometry, layer: MeshLayer) -> Result<(), String> {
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
            let block = self.block(pass == Pass::Fluids, state as usize);
            if pass != Pass::Fluids
                && self.plain(state as usize).is_some()
                && let Some(boards) = &mut boards
            {
                boards.push((position, state as usize));
            }
            builder
                .add_block(position, block)
                .map_err(|error| error.to_string())?;
        }
        let output = self.finish_pass(builder, atlas)?;
        if !self.alias_missing_refs {
            validate_atlas(self.shared_atlas, atlas)?;
        }
        Ok(Some(output))
    }

    fn finish_pass(
        &self,
        builder: MeshBuilder<'_>,
        atlas: &mut TextureAtlas,
    ) -> Result<PassOutput, String> {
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
        // `build(Some)` can silently repack. The caller validates once after
        // the pass, including when several model samples share this atlas.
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
        Ok(PassOutput {
            opaque,
            cutout,
            transparent,
            materials,
        })
    }

    fn caps(
        &self,
        blocks: &[(BlockPosition, u32)],
        culler: &FaceCuller<'_>,
        output: &mut ClassicGeometry,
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
fn visible_tops(mesh: &ClassicGeometry, culler: &FaceCuller<'_>) -> FxHashSet<[u32; 5]> {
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

impl ColumnCuts<'_> {
    /// Adds the cut faces of one edge pass: opaque and cutout faces join
    /// their layers, blended faces split into tagged parts.
    fn merge(
        &self,
        pass: Pass,
        mut cut: PassOutput,
        passes: &Passes<'_>,
        output: &mut ClassicGeometry,
    ) -> Result<(), String> {
        cut.retain(|quad| self.column.side(quad) != CutSide::None, false);
        if pass == Pass::Fluids {
            self.fluid_walls(passes, &output.atlas, &self.ring, |wall| {
                let layer = match wall.fluid {
                    liquid::FluidType::Water => &mut cut.transparent,
                    liquid::FluidType::Lava => &mut cut.opaque,
                };
                for quad in wall.quads(passes.fluid_color(wall.fluid)) {
                    quad.push(layer, &FLUID_PATTERN);
                }
                Ok(())
            })?;
        }
        append_layer(pass.opaque(output), cut.opaque)?;
        append_layer(&mut output.cutout, cut.cutout)?;
        output
            .transparent
            .extend(self.split(cut.transparent, pass)?);
        for mut material in cut.materials {
            let layers = self.split(std::mem::take(&mut material.transparent), pass)?;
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
    fn split(&self, layer: MeshLayer, pass: Pass) -> Result<Vec<TaggedLayer>, String> {
        let groups = if pass == Pass::Fluids {
            &self.fluid_groups
        } else {
            &self.dry_groups
        };
        if layer.indices.is_empty() {
            return Ok(Vec::new());
        }
        if groups.is_empty() {
            return Ok(vec![pass.blended(layer)]);
        }
        if quad_layout(&layer).is_none() {
            debug_assert!(false, "schematic-mesher emitted shared quad vertices");
            return Ok(vec![pass.blended(layer)]);
        }
        let mut kept = MeshLayer::new();
        let mut cuts: BTreeMap<(CutSide, CutGroup), MeshLayer> = BTreeMap::new();
        for (quad, pattern) in read_quads(&layer) {
            let side = self.column.side(&quad.positions);
            self.cut_cells(&quad, side, groups, |cell, _, group| {
                match group {
                    Some(group) => cell.push(cuts.entry((side, group)).or_default(), &pattern),
                    None => cell.push(&mut kept, &pattern),
                }
                Ok(())
            })?;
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
        Ok(result)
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
