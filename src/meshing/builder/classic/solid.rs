//! With neither culling nor a light map, ordinary model faces only translate.
//! Sample ordinary models once per state and replay their atlas layers in
//! block order. Greedy faces merge one plane at a time.

use super::*;

pub(super) fn build(
    passes: &Passes<'_>,
    pass: Pass,
    blocks: &[(BlockPosition, u32)],
    atlas: &mut TextureAtlas,
) -> Result<Option<PassOutput>, String> {
    let selected = blocks
        .iter()
        .copied()
        .filter(|&(_, state)| passes.wanted(pass, state));
    if blocks.len() < 256 || selected.clone().next().is_none() {
        return Ok(None);
    }
    // Reject diverse passes before the mesher encodes any material PNGs.
    // Slot zero is air or a block drawn by another pass.
    const MAX_SAMPLES: usize = 256;
    let mut slots = vec![0u16; passes.palette.len()];
    let mut samples = Vec::new();
    let mut repeats = [0usize; MAX_SAMPLES + 1];
    let mut count = 0;
    for (_, state) in selected.clone() {
        count += 1;
        let slot = &mut slots[state as usize];
        if *slot == 0 {
            if samples.len() == MAX_SAMPLES || passes.plain(state as usize).is_some() {
                return Ok(None);
            }
            // A gap prevents merges between samples, even for identical tiles.
            samples.push((BlockPosition::new(2 * samples.len() as i32, 0, 0), state));
            *slot = samples.len() as u16;
        } else {
            repeats[usize::from(*slot)] += 1;
        }
    }
    let limit = (count / 2).min(MAX_SAMPLES);
    if samples.len() > limit {
        return Ok(None);
    }
    let Some(mut grid) = Grid::new(blocks) else {
        return Ok(None);
    };
    let mut templates = Templates::default();
    if pass == Pass::Greedy && samples.len() > 1 && can_batch(passes, &samples) {
        for (p, state) in selected {
            let cell = grid.index(p);
            if grid.cells[cell] != 0 {
                return Ok(None);
            }
            grid.cells[cell] = slots[state as usize];
        }
        let Some(mut output) = passes.run(pass, None, &samples, atlas, None)? else {
            return Ok(None);
        };
        // Only greedy quads have exact cell bounds. Never infer a model's
        // origin from arbitrary atlas geometry, which may overhang its cell.
        if !output.opaque.is_empty() || !output.cutout.is_empty() || !output.transparent.is_empty()
        {
            return Ok(None);
        }
        templates.cubes.resize(samples.len() + 1, [0; 6]);
        if templates
            .capture(output.materials.drain(..), None)
            .is_none()
        {
            return Ok(None);
        }
        output.materials = templates.finish(&grid);
        return Ok(Some(output));
    }
    let mut reusable = [0u16; MAX_SAMPLES + 1];
    let mut required = samples.len();
    let mut models: Vec<Model> = Vec::with_capacity(samples.len());
    for (p, state) in selected.clone() {
        let cell = grid.index(p);
        if grid.cells[cell] != 0 {
            return Ok(None);
        }
        let id = usize::from(slots[state as usize]);
        let slot = &mut reusable[id];
        if *slot != 0 {
            grid.cells[cell] = *slot;
            models[usize::from(*slot - 1)].count += 1;
            continue;
        }
        let block = passes.block(false, state as usize);
        let mut model = Model::sample(passes, pass, block, p, atlas)?;
        if !model.local {
            // A position-dependent state needs one sample per placement.
            required += std::mem::take(&mut repeats[id]);
            if required > limit {
                return Ok(None);
            }
            // Only the greedy faces have exact half-cell bounds in world space.
            for material in &mut model.output.materials {
                translate_layer(&mut material.opaque, [p.x, p.y, p.z].map(|v| -(v as f32)));
            }
        }
        if pass == Pass::Greedy {
            let slot = templates.cubes.len();
            templates.cubes.push([0; 6]);
            if templates
                .capture(model.output.materials.drain(..), Some(slot))
                .is_none()
            {
                return Ok(None);
            }
        }
        grid.cells[cell] = models.len() as u16 + 1;
        if model.local {
            *slot = grid.cells[cell];
        }
        models.push(model);
    }
    if !passes.alias_missing_refs {
        validate_atlas(passes.shared_atlas, atlas)?;
    }
    Ok(Some(PassOutput {
        opaque: grid.expand(selected.clone(), &models, |m| &m.opaque)?,
        cutout: grid.expand(selected.clone(), &models, |m| &m.cutout)?,
        transparent: grid.expand(selected, &models, |m| &m.transparent)?,
        materials: templates.finish(&grid),
    }))
}

// Restrict the shared builder to unrotated cubes. Mixed models need their
// own atlas layers, so avoid building the whole pass speculatively.
fn can_batch(passes: &Passes<'_>, samples: &[(BlockPosition, u32)]) -> bool {
    let states = StateResolver::new(passes.pack);
    let models = ModelResolver::new(passes.pack);
    let mut checked = FxHashSet::default();
    samples.iter().all(|&(_, state)| {
        let block = passes.block(false, state as usize);
        if !local_model(block) {
            return false;
        }
        let Ok(mut variants) = states.resolve(block) else {
            return false;
        };
        if variants.len() != 1 {
            return false;
        }
        let variant = variants.pop().unwrap();
        if variant.x != 0 || variant.y != 0 {
            return false;
        }
        if checked.contains(&variant.model) {
            return true;
        }
        let Ok(model) = models.resolve(&variant.model) else {
            return false;
        };
        checked.insert(variant.model);
        let [element] = model.elements.as_slice() else {
            return false;
        };
        element.from == [0.0; 3]
            && element.to == [16.0; 3]
            && element.rotation.is_none()
            && element
                .faces
                .values()
                .all(|f| f.rotation == 0 && f.uv_or_default() == [0.0, 0.0, 16.0, 16.0])
    })
}

fn local_model(block: &InputBlock) -> bool {
    !crate::meshing::atlas::position_dependent(block)
        && detect_block_entity(block).is_none()
        && detect_mob(block).is_none()
}

struct Model {
    output: PassOutput,
    count: usize,
    local: bool,
}

impl Model {
    fn sample(
        passes: &Passes<'_>,
        pass: Pass,
        block: &InputBlock,
        p: BlockPosition,
        atlas: &mut TextureAtlas,
    ) -> Result<Self, String> {
        let config = if pass == Pass::Greedy {
            passes.config
        } else {
            passes.atlas_config
        };
        let new_builder = || MeshBuilder::new(passes.pack, config, None, passes.liquids, None);
        let mut builder = new_builder();
        let mut local = local_model(block);
        if local {
            builder
                .add_block(BlockPosition::new(0, 0, 0), block)
                .map_err(|error| error.to_string())?;
            // Particles use a different translation (pos - 0.5). Let the
            // builder position them exactly, without duplicating its list of
            // sources or trying to separate particles from the model.
            if config.enable_particles
                && builder
                    .texture_refs()
                    .iter()
                    .any(|t| t.starts_with("_particle/"))
            {
                local = false;
                builder = new_builder();
            }
        }
        if !local {
            builder.add_block(p, block).map_err(|e| e.to_string())?;
        }
        Ok(Self {
            output: passes.finish_pass(builder, atlas)?,
            count: 1,
            local,
        })
    }
}

struct Grid {
    min: [i32; 3],
    size: [usize; 3],
    stride: [usize; 3],
    cells: Vec<u16>,
}

impl Grid {
    fn new(blocks: &[(BlockPosition, u32)]) -> Option<Self> {
        // Bound both the volume and the largest possible plane to 2 MiB each.
        // Very sparse inputs don't amortize scanning every plane.
        const MAX_CELLS: usize = 1 << 20;
        if blocks.len() > MAX_CELLS {
            return None;
        }
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        for &(p, _) in blocks {
            for (i, value) in [p.x, p.y, p.z].into_iter().enumerate() {
                min[i] = min[i].min(value);
                max[i] = max[i].max(value);
            }
        }
        // The template transform needs exact half-block boundaries in f32.
        if min.iter().any(|&x| x <= -(1 << 23)) || max.iter().any(|&x| x >= 1 << 23) {
            return None;
        }
        let size = std::array::from_fn(|i| (max[i] - min[i] + 1) as usize);
        let volume = size.into_iter().try_fold(1usize, usize::checked_mul)?;
        if volume > MAX_CELLS || volume > 8 * blocks.len() {
            return None;
        }
        let stride = [1, size[0] * size[2], size[0]];
        Some(Self {
            min,
            size,
            stride,
            cells: vec![0; volume],
        })
    }

    fn index(&self, p: BlockPosition) -> usize {
        (p.x - self.min[0]) as usize
            + (p.y - self.min[1]) as usize * self.stride[1]
            + (p.z - self.min[2]) as usize * self.stride[2]
    }

    fn expand(
        &self,
        blocks: impl Iterator<Item = (BlockPosition, u32)>,
        models: &[Model],
        layer: impl Fn(&PassOutput) -> &MeshLayer,
    ) -> Result<MeshLayer, String> {
        let mut out = MeshLayer::new();
        let mut vertices = 0;
        let mut indices = 0;
        for model in models {
            let src = layer(&model.output);
            vertices += src.positions.len() * model.count;
            indices += src.indices.len() * model.count;
        }
        if vertices == 0 {
            return Ok(out);
        }
        u32::try_from(vertices).map_err(|_| "Too many vertices in a mesh chunk.")?;
        out.positions.reserve_exact(vertices);
        out.normals.reserve_exact(vertices);
        out.colors.reserve_exact(vertices);
        out.uvs.reserve_exact(vertices);
        out.indices.reserve_exact(indices);
        for (p, _) in blocks {
            let slot = self.cells[self.index(p)];
            let model = &models[usize::from(slot - 1)];
            let src = layer(&model.output);
            if src.is_empty() {
                continue;
            }
            if !model.local {
                out.merge(src);
                continue;
            }
            let base = out.positions.len() as u32;
            out.positions.extend(
                src.positions
                    .iter()
                    .map(|&[x, y, z]| [x + p.x as f32, y + p.y as f32, z + p.z as f32]),
            );
            out.normals.extend_from_slice(&src.normals);
            out.colors.extend_from_slice(&src.colors);
            out.uvs.extend_from_slice(&src.uvs);
            out.indices.extend(src.indices.iter().map(|i| base + i));
        }
        Ok(out)
    }

    fn emit(&self, cubes: &[[u16; 6]], faces: &[Face], materials: &mut [GreedyMaterialOutput]) {
        let mut plane = Vec::new();
        for (side, direction) in Direction::ALL.into_iter().enumerate() {
            // schematic-mesher's pos_to_layer_coords, also used for the strides.
            let [layer, u, v] = match direction {
                Direction::Up | Direction::Down => [1, 0, 2],
                Direction::North | Direction::South => [2, 0, 1],
                Direction::East | Direction::West => [0, 2, 1],
            };
            let width = self.size[u];
            plane.resize(width * self.size[v], 0);
            for depth in 0..self.size[layer] {
                for (y, row) in plane.chunks_exact_mut(width).enumerate() {
                    let base = depth * self.stride[layer] + y * self.stride[v];
                    for (x, id) in row.iter_mut().enumerate() {
                        let slot = self.cells[base + x * self.stride[u]];
                        *id = cubes[slot as usize][side];
                    }
                }
                merge(&mut plane, width, |id, x, y, w, h| {
                    let face = &faces[usize::from(id - 1)];
                    let mut origin = self.min.map(|n| n as f32 - 0.5);
                    origin[layer] += depth as f32;
                    origin[u] += x as f32;
                    origin[v] += y as f32;
                    let mut size = [1.0; 3];
                    size[u] = w as f32;
                    size[v] = h as f32;
                    let mut quad = face.quad;
                    for p in &mut quad.positions {
                        for i in 0..3 {
                            p[i] = origin[i] + p[i] * size[i];
                        }
                    }
                    for uv in &mut quad.uvs {
                        uv[0] *= w as f32;
                        uv[1] *= h as f32;
                    }
                    quad.push(&mut materials[face.material].opaque, &face.pattern);
                });
            }
        }
    }
}

struct Face {
    material: usize,
    quad: Quad,
    pattern: [u32; 6],
}

struct Templates {
    cubes: Vec<[u16; 6]>,
    faces: Vec<Face>,
    ids: FxHashMap<(usize, usize, [u32; 4]), u16>,
    materials: Vec<GreedyMaterialOutput>,
}

impl Default for Templates {
    fn default() -> Self {
        Self {
            cubes: vec![[0; 6]],
            faces: Vec::new(),
            ids: FxHashMap::default(),
            materials: Vec::new(),
        }
    }
}

impl Templates {
    fn capture(
        &mut self,
        meshes: impl Iterator<Item = GreedyMaterialOutput>,
        slot: Option<usize>,
    ) -> Option<()> {
        for mut mesh in meshes {
            // Greedy transparent tiles keep the original builder's draw order.
            if !mesh.transparent.indices.is_empty() {
                return None;
            }
            let opaque = std::mem::take(&mut mesh.opaque);
            let material = self
                .materials
                .iter()
                .position(|m| m.texture_path == mesh.texture_path)
                .unwrap_or_else(|| {
                    self.materials.push(mesh);
                    self.materials.len() - 1
                });
            quad_layout(&opaque)?;
            for (mut quad, pattern) in read_quads(&opaque) {
                let index = slot.unwrap_or_else(|| {
                    let sample = (quad.positions[0][0] * 0.5).round();
                    for p in &mut quad.positions {
                        p[0] -= sample * 2.0;
                    }
                    sample as usize + 1
                });
                let cube = self.cubes.get_mut(index)?;
                let side = Direction::ALL
                    .iter()
                    .position(|d| quad.normals == [d.normal(); 4])?;
                let id = &mut cube[side];
                if *id != 0 || quad.colors != [quad.colors[0]; 4] {
                    return None;
                }
                for value in quad.positions.iter_mut().flatten() {
                    *value += 0.5;
                    if *value != 0.0 && *value != 1.0 {
                        return None;
                    }
                }
                // Equal material and quantized tint merge across palette entries.
                let key = (side, material, quad.colors[0].map(f32::to_bits));
                *id = *self.ids.entry(key).or_insert_with(|| {
                    self.faces.push(Face {
                        material,
                        quad,
                        pattern,
                    });
                    self.faces.len() as u16
                });
            }
        }
        Some(())
    }

    fn finish(mut self, grid: &Grid) -> Vec<GreedyMaterialOutput> {
        if !self.faces.is_empty() {
            grid.emit(&self.cubes, &self.faces, &mut self.materials);
        }
        self.materials
    }
}

/// Match the upstream v-major scan: expand along u first, then take only
/// complete rows of that width. Clearing consumed cells doubles as visited.
fn merge(plane: &mut [u16], width: usize, mut emit: impl FnMut(u16, usize, usize, usize, usize)) {
    for y in 0..plane.len() / width {
        let mut x = 0;
        while x < width {
            let start = y * width + x;
            let id = plane[start];
            if id == 0 {
                x += 1;
                continue;
            }
            let mut w = 1;
            while x + w < width && plane[start + w] == id {
                w += 1;
            }
            let mut h = 1;
            let mut next = start + width;
            while next < plane.len() && plane[next..next + w].iter().all(|&cell| cell == id) {
                plane[next..next + w].fill(0);
                next += width;
                h += 1;
            }
            emit(id, x, y, w, h);
            x += w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshing::{atlas, tests::test_pack};

    // Greedy layers and directions come out of upstream hash maps. Compare
    // complete oriented quads, including the triangulation, not their order.
    fn quads(layer: &MeshLayer) -> impl Eq + std::fmt::Debug {
        quad_layout(layer).unwrap();
        let mut result: Vec<_> = read_quads(layer)
            .map(|(q, pattern)| {
                (
                    q.positions.map(|v| v.map(f32::to_bits)),
                    q.normals.map(|v| v.map(f32::to_bits)),
                    q.colors.map(|v| v.map(f32::to_bits)),
                    q.uvs.map(|v| v.map(f32::to_bits)),
                    pattern,
                )
            })
            .collect();
        result.sort_unstable();
        result
    }

    fn ordered(actual: &MeshLayer, expected: &MeshLayer) {
        assert_eq!(actual.positions, expected.positions);
        assert_eq!(actual.normals, expected.normals);
        assert_eq!(actual.colors, expected.colors);
        assert_eq!(actual.uvs, expected.uvs);
        assert_eq!(actual.indices, expected.indices);
    }

    fn compare(
        pack: &ResourcePack,
        palette: &[InputBlock],
        blocks: &[(BlockPosition, u32)],
        dense: bool,
    ) {
        let config = MesherConfig {
            greedy_meshing: true,
            cull_hidden_faces: false,
            ..MesherConfig::default()
        };
        let origin = BlockPosition::new(0, 0, 0);
        let atlas = atlas::build(pack, &config, palette.iter().map(|b| (origin, b))).unwrap();
        let resolver = ModelResolver::new(pack);
        let flags: Vec<_> = palette
            .iter()
            .map(|b| atlas_only(pack, &resolver, b))
            .collect();
        let wet: Vec<_> = palette.iter().map(wet).collect();
        let passes = Passes {
            pack,
            config: &config,
            atlas_config: &MesherConfig {
                greedy_meshing: false,
                ..config.clone()
            },
            shared_atlas: &atlas,
            palette,
            atlas_only: &flags,
            wet: &wet,
            boards: Boards::Classic(vec![None; palette.len()]),
            caps: false,
            source_water: &InputBlock::new("minecraft:water"),
            liquids: None,
            alias_missing_refs: false,
        };
        let mut reference = passes
            .run(
                Pass::Greedy,
                None,
                blocks,
                &mut atlas_metadata(&atlas),
                None,
            )
            .unwrap()
            .unwrap();
        if let Some(extra) = passes
            .run(Pass::Atlas, None, blocks, &mut atlas_metadata(&atlas), None)
            .unwrap()
        {
            reference.opaque.merge(&extra.opaque);
            reference.cutout.merge(&extra.cutout);
            reference.transparent.merge(&extra.transparent);
        }
        let bounds = BoundingBox::from_points(
            blocks
                .iter()
                .map(|(p, _)| [p.x as f32, p.y as f32, p.z as f32]),
        )
        .unwrap();
        let mesh = if dense {
            let mut output = ClassicGeometry::new(atlas_metadata(&atlas));
            for pass in [Pass::Greedy, Pass::Atlas] {
                if blocks.iter().any(|&(_, state)| passes.wanted(pass, state)) {
                    let part = build(&passes, pass, blocks, &mut output.atlas)
                        .unwrap()
                        .unwrap();
                    output.opaque.merge(&part.opaque);
                    output.cutout.merge(&part.cutout);
                    append_blend(&mut output, part.transparent).unwrap();
                    for material in part.materials {
                        output.greedy_materials.push(material.into());
                    }
                }
            }
            finish(output, bounds)
        } else {
            super::super::build(Build {
                passes: &passes,
                blocks,
                entities: &[],
                culler: None,
                cuts: None,
                cut_culler: None,
                font: None,
                bounds,
            })
            .unwrap()
        };
        let actual = mesh.as_classic();
        ordered(&actual.opaque, &reference.opaque);
        ordered(&actual.cutout, &reference.cutout);
        let empty = MeshLayer::new();
        let blend = actual.transparent.first().map_or(&empty, |t| &t.layer);
        ordered(blend, &reference.transparent);
        assert_eq!(actual.greedy_materials.len(), reference.materials.len());
        for material in &actual.greedy_materials {
            let i = reference
                .materials
                .iter()
                .position(|m| m.texture_path == material.texture_path)
                .unwrap();
            let expected = reference.materials.swap_remove(i);
            assert_eq!(material.texture_png, expected.texture_png);
            assert_eq!(quads(&material.opaque), quads(&expected.opaque));
            let empty = MeshLayer::new();
            let blend = material.transparent.first().map_or(&empty, |t| &t.layer);
            assert_eq!(quads(blend), quads(&expected.transparent));
        }
    }

    #[test]
    fn high_resolution_tile_shared_by_distinct_states_matches_the_full_builder() {
        let mut pack = test_pack();
        let pixels = (0..128u32.pow(2))
            .flat_map(|i| [i as u8, (i >> 7) as u8, (i * 31) as u8, 255])
            .collect();
        pack.pack_mut().add_texture(
            "minecraft",
            "block/stone",
            TextureData::new(128, 128, pixels),
        );
        let palette: Vec<_> = (0..64)
            .map(|i| InputBlock::new("minecraft:stone").with_property("variant", &i.to_string()))
            .collect();
        let blocks: Vec<_> = (0..256)
            .map(|i| (BlockPosition::new(i % 16 - 8, 0, i / 16), (i % 64) as u32))
            .collect();
        compare(pack.pack(), &palette, &blocks, true);
    }

    #[test]
    fn mixed_cube_faces_match_full_builder_across_holes_and_negative_coordinates() {
        let mut pack = test_pack();
        let models = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let mut leaves = models["block/stone"].clone();
        let faces = &mut leaves.elements[0].faces;
        faces.get_mut(&Direction::Up).unwrap().tintindex = 0;
        faces.get_mut(&Direction::North).unwrap().texture = "block/bark".into();
        models.insert("block/oak_leaves".into(), leaves);
        pack.pack_mut().add_texture(
            "minecraft",
            "block/bark",
            TextureData::new(1, 1, vec![48, 20, 10, 255]),
        );
        let palette = [
            InputBlock::new("minecraft:stone"),
            InputBlock::new("minecraft:stone").with_property("variant", "other"),
            InputBlock::new("minecraft:oak_leaves"),
        ];
        let mut blocks = Vec::new();
        for z in -5..4 {
            for x in -9..6 {
                for y in -3..2 {
                    if (x * 3 + y * 7 - z) % 13 != 0 {
                        let state = if x < y || z == 1 { 2 } else { (x & 1) as u32 };
                        blocks.push((BlockPosition::new(x, y, z), state));
                    }
                }
            }
        }
        compare(pack.pack(), &palette, &blocks, true);
    }

    #[test]
    fn mixed_model_layers_keep_block_order_and_partial_greedy_merges() {
        let mut pack = test_pack();
        let models = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let stone = models.get_mut("block/stone").unwrap();
        stone.elements[0]
            .faces
            .get_mut(&Direction::East)
            .unwrap()
            .rotation = 90;
        let mut slab = stone.elements[0].clone();
        slab.to[1] = 7.3;
        let glass = models.get_mut("block/glass").unwrap();
        glass.elements[0].from = [-1.7, 7.3, 0.0];
        glass.elements.push(slab);
        let palette = [
            InputBlock::new("minecraft:stone"),
            InputBlock::new("minecraft:glass"),
            InputBlock::new("minecraft:oak_leaves"),
            InputBlock::new("minecraft:unknown_texture"),
            InputBlock::new("minecraft:torch"),
            InputBlock::new("minecraft:spruce_shelf"),
        ];
        let blocks: Vec<_> = (0..512)
            .rev()
            .map(|i| {
                let state = match i % 53 {
                    0 => 4,
                    1 => 5,
                    2..=15 => 1,
                    16..=21 => 2,
                    22..=24 => 3,
                    _ => 0,
                };
                (BlockPosition::new(i % 8 - 4, i / 64 - 3, i / 8 % 8), state)
            })
            .collect();
        compare(pack.pack(), &palette, &blocks, true);
    }

    #[test]
    fn duplicate_cells_transparency_and_rotated_uvs_keep_full_builder_geometry() {
        let mut pack = test_pack();
        let palette = [
            InputBlock::new("minecraft:stone"),
            InputBlock::new("minecraft:glass"),
        ];
        let mut blocks: Vec<_> = (0..512)
            .map(|i| (BlockPosition::new(i % 8, i / 64, i / 8 % 8), 0))
            .collect();
        blocks[7].1 = 1;
        compare(pack.pack(), &palette, &blocks, false);
        blocks[7].1 = 0;
        blocks.push(blocks[0]);
        compare(pack.pack(), &palette, &blocks, false);
        blocks.pop();
        let models = pack.pack_mut().models.get_mut("minecraft").unwrap();
        let stone = models.get_mut("block/stone").unwrap();
        stone.elements[0]
            .faces
            .get_mut(&Direction::East)
            .unwrap()
            .rotation = 90;
        compare(pack.pack(), &palette, &blocks, false);
    }
}
