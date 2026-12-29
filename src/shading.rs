//! The opt-in vertex layout for shader packs and the rules that fill it.

use schematic_mesher::BlockPosition;

use crate::batch::{encode_material, unorm8};
use crate::shaded_caps::SURFACE_STRIDE;

/// Bytes per vertex of a batch meshed with [`ShaderRules`], little-endian:
///
/// | offset | format | content |
/// |---|---|---|
/// | 0 | UNORM16x4 | position, as in [`VERTEX_STRIDE`](crate::VERTEX_STRIDE) vertices |
/// | 8 | float2 | UV |
/// | 16 | SNORM8x4 | normal |
/// | 20 | UNORM8x4 | tint, free of ambient occlusion and light |
/// | 24 | UNORM8x4 | block light, sky light, ambient occlusion (1 is open), 0 |
/// | 28 | SNORM8x4 | tangent along +U; `cross(tangent.xyz, normal) * w` follows +V |
/// | 32 | UNORM16x2 | centre of the UV rectangle the quad samples |
/// | 36 | SINT8x4 | 64 * (block centre - vertex) clamped to ±127, then light emission 0..=15 |
/// | 40 | SINT32 | ID from the rules |
pub const SHADER_VERTEX_STRIDE: usize = 44;

/// How a shader pack asks for a block to be drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderLayer {
    Solid,
    Cutout,
    Translucent,
}

impl RenderLayer {
    pub(crate) fn alpha_mode(self) -> u32 {
        match self {
            Self::Solid => 0,
            Self::Cutout => 1,
            Self::Translucent => 2,
        }
    }
}

/// What a shader pack says about one block state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRule {
    /// -1 when the pack does not map the state.
    pub id: i32,
    /// Replaces the layer the block's textures select. Entity models such as
    /// chests and signs keep their own layer.
    pub layer: Option<RenderLayer>,
}

impl Default for BlockRule {
    fn default() -> Self {
        Self {
            id: -1,
            layer: None,
        }
    }
}

/// Maps blocks and entities to the numbers a shader pack knows them by. Asked
/// once per distinct state, possibly from several threads.
pub trait ShaderRules: Send + Sync {
    /// `name` is namespaced and `properties` are sorted by key. The water of a
    /// waterlogged block asks for `minecraft:water`.
    fn block(&self, name: &str, properties: &[(&str, &str)]) -> BlockRule;
    /// The ID of an entity, -1 when the pack does not map it. `name` is
    /// namespaced.
    fn entity(&self, name: &str) -> i32;
}

/// What produced a part's geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PartClass {
    #[default]
    Terrain,
    /// Entity models of blocks, such as chests, beds and signs with their text.
    BlockEntity,
    Entity,
}

/// Only position needs the final batch bounds before it can be encoded.
#[derive(Default)]
pub(crate) struct ShaderLayer {
    vertices: Vec<ShaderVertex>,
    pub(crate) indices: Vec<u32>,
}

struct ShaderVertex {
    position: [f32; 3],
    surface: [u8; SURFACE_STRIDE],
}

impl ShaderLayer {
    pub(crate) fn push_quad(
        &mut self,
        positions: &[[f32; 3]; 4],
        surfaces: [[u8; SURFACE_STRIDE]; 4],
        pattern: &[u32; 6],
    ) {
        let base = self.vertices.len() as u32;
        self.vertices.extend(
            positions
                .iter()
                .zip(surfaces)
                .map(|(&position, surface)| ShaderVertex { position, surface }),
        );
        self.indices.extend(pattern.map(|corner| base + corner));
    }

    pub(crate) fn positions(&self) -> impl ExactSizeIterator<Item = &[f32; 3]> {
        self.vertices.iter().map(|vertex| &vertex.position)
    }

    pub(crate) fn surface(&self, index: usize) -> &[u8; SURFACE_STRIDE] {
        &self.vertices[index].surface
    }

    pub(crate) fn shrink_to_fit(&mut self) {
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
    }
}

/// The block or entity a quad belongs to.
#[derive(Clone, Copy)]
pub(crate) struct QuadSource {
    pub(crate) id: i32,
    pub(crate) emission: u8,
    pub(crate) cell: BlockPosition,
    /// Middle of the block the model was drawn around.
    pub(crate) centre: [f32; 3],
}

/// Encodes the bytes after the position, in corner order. `light` holds block
/// light, sky light and ambient occlusion brightness, each in 0..=1.
pub(crate) fn encode_quad(
    positions: &[[f32; 3]; 4],
    normals: &[[f32; 3]; 4],
    uvs: &[[f32; 2]; 4],
    colors: &[[f32; 4]; 4],
    light: [[f32; 3]; 4],
    source: &QuadSource,
    surface: &Surface,
) -> Result<[[u8; SURFACE_STRIDE]; 4], String> {
    let mut surfaces = [[0; SURFACE_STRIDE]; 4];
    for (i, bytes) in surfaces.iter_mut().enumerate() {
        bytes[..16].copy_from_slice(&encode_material(uvs[i], normals[i], colors[i])?);
        bytes[16..19].copy_from_slice(&light[i].map(unorm8));
        bytes[20..24].copy_from_slice(&surface.tangent.map(|value| value as u8));
        bytes[24..26].copy_from_slice(&surface.mid_uv[0].to_le_bytes());
        bytes[26..28].copy_from_slice(&surface.mid_uv[1].to_le_bytes());
        for (axis, offset) in bytes[28..31].iter_mut().enumerate() {
            let distance = (source.centre[axis] - positions[i][axis]) * 64.0;
            *offset = distance.round().clamp(-127.0, 127.0) as i8 as u8;
        }
        bytes[31] = source.emission;
        bytes[32..].copy_from_slice(&source.id.to_le_bytes());
    }
    Ok(surfaces)
}

/// How a quad's texture lies on it. Depends on neither position nor light, so
/// one value serves every copy of a model quad.
#[derive(Clone, Copy)]
pub(crate) struct Surface {
    tangent: [i8; 4],
    mid_uv: [u16; 2],
}

impl Surface {
    pub(crate) fn new(positions: &[[f32; 3]; 4], normal: [f32; 3], uvs: &[[f32; 2]; 4]) -> Self {
        // Diagonals average opposite edges, so a quad that tapers to a triangle
        // still has a frame.
        let edge = |from: usize, to: usize| -> [f32; 3] {
            std::array::from_fn(|axis| positions[to][axis] - positions[from][axis])
        };
        let turn = |from: usize, to: usize| [uvs[to][0] - uvs[from][0], uvs[to][1] - uvs[from][1]];
        let (first, second) = (edge(0, 2), edge(1, 3));
        let ([u1, v1], [u2, v2]) = (turn(0, 2), turn(1, 3));
        let sign = if u1 * v2 < u2 * v1 { -1.0 } else { 1.0 };
        let along_u = std::array::from_fn(|axis| (first[axis] * v2 - second[axis] * v1) * sign);
        let along_v: [f32; 3] =
            std::array::from_fn(|axis| (second[axis] * u1 - first[axis] * u2) * sign);
        // A quad that samples a single texel has no U direction of its own.
        let tangent =
            unit(along_u)
                .or_else(|| unit(edge(0, 1)))
                .unwrap_or(if normal[0].abs() < 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                });
        let mirrored = dot(cross(tangent, normal), along_v) < 0.0;
        let [x, y, z] = tangent.map(|value| (value * 127.0).round() as i8);
        let mid_uv = std::array::from_fn(|axis| {
            let (low, high) = uvs
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), uv| {
                    (low.min(uv[axis]), high.max(uv[axis]))
                });
            (((low + high) * 0.5).clamp(0.0, 1.0) * 65535.0).round() as u16
        });
        Self {
            tangent: [x, y, z, if mirrored { -127 } else { 127 }],
            mid_uv,
        }
    }
}

/// The normal of a quad's plane, on the side of the mesher's `normal`. That one
/// belongs to the part as it was modelled, which rotated parts such as crossed
/// plants no longer face. It stays when it fits.
pub(crate) fn plane_normal(positions: &[[f32; 3]; 4], normal: [f32; 3]) -> [f32; 3] {
    let diagonal = |from: usize, to: usize| -> [f32; 3] {
        std::array::from_fn(|axis| positions[to][axis] - positions[from][axis])
    };
    let Some(plane) = unit(cross(diagonal(1, 3), diagonal(0, 2))) else {
        return normal;
    };
    // Entity models wind the other way around than block models.
    let along = dot(plane, normal);
    if along.abs() > 0.999 {
        normal
    } else {
        plane.map(|value| value * along.signum())
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(vector: [f32; 3]) -> Option<[f32; 3]> {
    let length = dot(vector, vector).sqrt();
    (length > 0.0).then(|| vector.map(|value| value / length))
}

#[cfg(test)]
mod tests {
    mod regressions;

    use std::collections::{BTreeMap, HashMap};

    use nucleation::meshing::{MeshConfig, ResourcePackSource};
    use nucleation::{BlockState, Entity, UniversalSchematic};
    use schematic_mesher::BoundingBox;
    use schematic_mesher::resource_pack::{BlockModel, BlockstateDefinition, ModelVariant};
    use schematic_mesher::types::{Axis, Direction, ElementRotation};

    use super::*;
    use crate::batch::BatchPacker;
    use crate::meshing::{
        self, ChunkMeshes, CompactBlocks, atlas,
        builder::{self, MeshParams, Shading, StateMesher},
        light::{Light, SkyTops},
    };
    use crate::{CapRow, CutGroup, CutSide, Liquid, MeshBatch, MeshPart};

    const STONE: i32 = 1;
    const GRASS: i32 = 2;
    const WATER: i32 = 3;
    const SLAB: i32 = 4;
    const CHEST: i32 = 5;
    const SIGN: i32 = 6;
    const WIDE: i32 = 7;
    const ARMOR_STAND: i32 = 70;

    /// Maps the names above and moves stone to a layer.
    struct Rules(Option<RenderLayer>);

    impl ShaderRules for Rules {
        fn block(&self, name: &str, _: &[(&str, &str)]) -> BlockRule {
            let id = match name {
                "minecraft:stone" => STONE,
                "minecraft:grass_block" => GRASS,
                "minecraft:water" => WATER,
                "minecraft:oak_slab" => SLAB,
                "minecraft:chest" => CHEST,
                "minecraft:oak_sign" => SIGN,
                "minecraft:wide" => WIDE,
                _ => return BlockRule::default(),
            };
            BlockRule {
                id,
                layer: self.0.filter(|_| id == STONE),
            }
        }

        fn entity(&self, name: &str) -> i32 {
            if name == "minecraft:armor_stand" {
                ARMOR_STAND
            } else {
                -1
            }
        }
    }

    /// The shared test pack plus variations of its stone cube.
    fn pack() -> ResourcePackSource {
        let mut source = meshing::tests::test_pack();
        let pack = source.pack_mut();
        let cube = pack.get_model("minecraft:block/stone").unwrap().elements[0].clone();
        let mut tinted = cube.clone();
        for face in tinted.faces.values_mut() {
            face.tintindex = 0;
        }
        let mut slab = cube.clone();
        slab.to[1] = 8.0;
        let mut wide = cube.clone();
        (wide.from[0], wide.to[0]) = (-16.0, 32.0);
        let mut holed = cube.clone();
        for face in holed.faces.values_mut() {
            face.texture = "block/glass".into();
        }
        let mut turned = cube;
        for (direction, face) in &mut turned.faces {
            match direction {
                Direction::North => face.rotation = 90,
                Direction::South => face.uv = Some([16.0, 0.0, 0.0, 16.0]),
                Direction::Up => face.uv = Some([0.0, 16.0, 16.0, 0.0]),
                _ => {}
            }
        }
        let mut leaning = turned.clone();
        leaning.rotation = Some(ElementRotation {
            origin: [8.0; 3],
            axis: Axis::Y,
            angle: 45.0,
            rescale: false,
            euler: None,
        });
        for (name, element) in [
            ("grass_block", tinted),
            ("oak_slab", slab),
            ("wide", wide),
            ("podzol", holed),
            ("turned", turned),
            ("leaning", leaning),
        ] {
            let model = format!("block/{name}");
            pack.add_model(
                "minecraft",
                &model,
                BlockModel {
                    elements: vec![element],
                    ..BlockModel::default()
                },
            );
            let variant = ModelVariant {
                model,
                x: 0,
                y: 0,
                uvlock: false,
                weight: 1,
            };
            pack.add_blockstate(
                "minecraft",
                name,
                BlockstateDefinition::Variants(HashMap::from([(String::new(), vec![variant])])),
            );
        }
        source
    }

    fn build(blocks: &[(i32, i32, i32, BlockState)]) -> UniversalSchematic {
        let mut schematic = UniversalSchematic::new("shading".into());
        for (x, y, z, state) in blocks {
            schematic.set_block(*x, *y, *z, state);
        }
        schematic
    }

    /// Mesh a schematic that fits one 16-block chunk.
    fn batch(schematic: UniversalSchematic, rules: Option<&dyn ShaderRules>) -> MeshBatch {
        single_batch(schematic, Some(16), rules)
    }

    fn single_batch(
        schematic: UniversalSchematic,
        chunk_size: Option<i32>,
        rules: Option<&dyn ShaderRules>,
    ) -> MeshBatch {
        let pack = pack();
        let config = MeshConfig::new().with_greedy_meshing(rules.is_some());
        let source =
            CompactBlocks::from_schematic(schematic, chunk_size, None, false, &|| Ok(())).unwrap();
        let mut chunks =
            ChunkMeshes::from_source(&source, &pack, &config, rules, &|| Ok(())).unwrap();
        let mesh = chunks.next().unwrap().unwrap();
        assert!(chunks.next().is_none());
        BatchPacker::new(None, 0, 0, f32::INFINITY)
            .pack(mesh)
            .unwrap()
    }

    struct Vertex {
        position: [f32; 3],
        uv: [f32; 2],
        normal: [f32; 3],
        tint: [u8; 4],
        light: [u8; 2],
        occlusion: u8,
        tangent: [f32; 4],
        mid_uv: [f32; 2],
        centre: [f32; 3],
        emission: u8,
        id: i32,
    }

    fn vertices(batch: &MeshBatch, part: &MeshPart) -> Vec<Vertex> {
        assert_eq!(batch.vertex_stride, 44);
        read(batch, &batch.geometry, part)
    }

    /// Vertices of `geometry` in the box of `batch`.
    fn read(batch: &MeshBatch, geometry: &[u8], part: &MeshPart) -> Vec<Vertex> {
        let end = part.vertex_offset + part.vertex_count as usize * 44;
        geometry[part.vertex_offset..end]
            .as_chunks::<44>()
            .0
            .iter()
            .map(|bytes| {
                let unorm =
                    |at: usize| f32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) / 65535.0;
                let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                let signed = |at: usize| f32::from(bytes[at] as i8);
                let position: [f32; 3] = std::array::from_fn(|axis| {
                    batch.origin[axis] + unorm(axis * 2) * batch.extent[axis]
                });
                Vertex {
                    position,
                    uv: [float(8), float(12)],
                    normal: std::array::from_fn(|axis| signed(16 + axis) / 127.0),
                    tint: bytes[20..24].try_into().unwrap(),
                    light: [bytes[24], bytes[25]],
                    occlusion: bytes[26],
                    tangent: std::array::from_fn(|axis| signed(28 + axis) / 127.0),
                    mid_uv: [unorm(32), unorm(34)],
                    centre: std::array::from_fn(|axis| position[axis] + signed(36 + axis) / 64.0),
                    emission: bytes[39],
                    id: i32::from_le_bytes(bytes[40..44].try_into().unwrap()),
                }
            })
            .collect()
    }

    fn all_vertices(batch: &MeshBatch) -> Vec<Vertex> {
        batch
            .parts
            .iter()
            .flat_map(|part| vertices(batch, part))
            .collect()
    }

    fn near(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
    }

    #[test]
    fn every_quad_names_the_block_that_drew_it() {
        let batch = batch(
            build(&[
                (0, 0, 0, BlockState::new("minecraft:stone")),
                (1, 0, 0, BlockState::new("minecraft:grass_block")),
                (5, 0, 0, BlockState::new("minecraft:torch")),
                (9, 0, 0, BlockState::new("minecraft:wide")),
            ]),
            Some(&Rules(None)),
        );
        let mut counts = BTreeMap::new();
        for vertex in all_vertices(&batch) {
            let (block, reach, emission) = match vertex.id {
                STONE => (0.0, 0.5, 0),
                GRASS => (1.0, 0.5, 0),
                // Its sides stand in the middle of the neighbouring cells.
                WIDE => (9.0, 1.5, 0),
                _ => (5.0, 0.0, 14),
            };
            assert!(near(vertex.centre, [block, 0.0, 0.0], 0.02));
            if reach > 0.0 {
                let offset = vertex.position[0] - block;
                assert!((offset.abs() - reach).abs() < 0.01);
            }
            assert_eq!(vertex.emission, emission);
            if emission > 0 {
                assert_eq!(vertex.light, [238, 255], "14 of 15 under open sky");
            }
            assert_eq!(vertex.tint != [255; 4], vertex.id == GRASS);
            *counts.entry(vertex.id).or_insert(0) += 1;
        }
        // The faces between stone and grass are hidden.
        assert_eq!((counts[&STONE], counts[&GRASS]), (20, 20));
        assert_eq!(counts[&WIDE], 24);
        assert!(counts.contains_key(&-1));
    }

    /// Alpha mode, height, rounded corners, normal and ID of every quad that lies in a
    /// horizontal plane.
    fn flat_quads<'a>(
        vertices: impl Iterator<Item = (u32, Vec<Vertex>)> + 'a,
    ) -> impl Iterator<Item = (u32, i32, Vec<[i32; 5]>, i32, i32)> + 'a {
        vertices.flat_map(|(alpha_mode, vertices)| {
            let quads = vertices.as_chunks::<4>().0.iter();
            quads
                .filter(|quad| quad[0].normal[1].abs() > 0.99)
                .map(|quad| {
                    let mut corners: Vec<_> = quad
                        .iter()
                        .map(|vertex| {
                            let [x, y, z] = vertex.position;
                            let [u, v] = vertex.uv;
                            [x * 64.0, y * 64.0, z * 64.0, u * 4096.0, v * 4096.0]
                                .map(|value| value.round() as i32)
                        })
                        .collect();
                    corners.sort_unstable();
                    let [vertex, ..] = quad;
                    let height = corners[0][1];
                    (
                        alpha_mode,
                        height,
                        corners,
                        vertex.normal[1] as i32,
                        vertex.id,
                    )
                })
                .collect::<Vec<_>>()
        })
    }

    #[test]
    fn a_cut_exposes_the_faces_of_a_build_without_the_hidden_layers() {
        let mut blocks = Vec::new();
        for (x, name) in ["stone", "grass_block", "glass", "oak_slab", "turned"]
            .into_iter()
            .enumerate()
        {
            for y in 0..4 {
                let state = BlockState::new(format!("minecraft:{name}"));
                blocks.push((x as i32 * 2, y, 0, state));
                blocks.push((x as i32 * 2 + 1, y, 0, BlockState::new("minecraft:stone")));
            }
        }
        let quads = |batch: &MeshBatch| -> Vec<_> {
            let parts = batch.parts.iter();
            flat_quads(parts.map(|part| (part.alpha_mode, vertices(batch, part)))).collect()
        };
        let rules = Rules(None);
        let whole = batch(build(&blocks), Some(&rules));
        let caps = whole.shaded_caps.as_ref().unwrap();
        let largest = |cut: &dyn Fn(i32) -> [i32; 2]| {
            let bytes = (-1..5).map(|y| {
                let [low, high] = cut(y);
                caps.expose(low, high).geometry.len()
            });
            bytes.max().unwrap()
        };
        let tops = largest(&|y| [i32::MIN, y]);
        assert_eq!(caps.largest_cut(), [tops, largest(&|y| [y, i32::MAX])]);
        assert!(tops > 0);
        for (low, high) in [(0, 0), (0, 1), (1, 2), (2, 3), (3, 3)] {
            let kept: Vec<_> = blocks
                .iter()
                .filter(|(_, y, _, _)| (low..=high).contains(y))
                .cloned()
                .collect();
            let mut expected = quads(&batch(build(&kept), Some(&rules)));
            let exposed = caps.expose(low, high);
            let mut cut: Vec<_> = flat_quads(exposed.parts.iter().map(|part| {
                assert!(part.cap && part.texture_index == 0);
                (part.alpha_mode, read(&whole, &exposed.geometry, part))
            }))
            .chain(
                quads(&whole)
                    .into_iter()
                    .filter(|(_, height, _, normal, _)| {
                        (low * 64 - 32..high * 64 + 32).contains(&(height - normal))
                    }),
            )
            .collect();
            expected.sort_unstable();
            cut.sort_unstable();
            assert_eq!(cut, expected, "layers {low} to {high}");
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn transferred_caps_expose_the_same_faces_on_both_sides_of_a_cut() {
        use bincode::{DefaultOptions, Options};

        let mut blocks = Vec::new();
        for y in -5..=-2 {
            for z in -8..=-6 {
                for x in -4..=-2 {
                    let name = if (x, y, z) == (-3, -3, -7) {
                        "minecraft:water"
                    } else {
                        "minecraft:stone"
                    };
                    blocks.push((x, y, z, BlockState::new(name)));
                }
            }
        }
        let batch = batch(build(&blocks), Some(&Rules(None)));
        let caps = batch.shaded_caps.as_deref().unwrap();
        let wire = DefaultOptions::new().serialize(caps).unwrap();
        let received: crate::ShadedCaps = DefaultOptions::new().deserialize(&wire).unwrap();
        assert_eq!(received.largest_cut(), caps.largest_cut());

        let draw = |part: &MeshPart| {
            (
                (part.vertex_offset, part.vertex_count),
                (part.index_offset, part.index_count, part.index_size),
                (part.alpha_mode, part.texture_index, part.liquid),
                (part.cut_side, part.cut_group, part.cap, part.class),
                (part.min, part.max),
            )
        };
        for (low, high) in [(-4, -3), (-3, -2)] {
            let expected = caps.expose(low, high);
            let actual = received.expose(low, high);
            assert!(actual.parts.iter().any(|p| p.liquid == Some(Liquid::Water)));
            assert_eq!(actual.geometry, expected.geometry);
            assert_eq!(actual.parts.len(), expected.parts.len());
            for (actual, expected) in actual.parts.iter().zip(&expected.parts) {
                assert_eq!(draw(actual), draw(expected));
            }
        }
    }

    #[test]
    fn solid_blocks_hide_faces_whatever_their_textures_are() {
        let batch = batch(
            build(&[
                (0, 0, 0, BlockState::new("minecraft:stone")),
                (0, 1, 0, BlockState::new("minecraft:podzol")),
                (4, 0, 0, BlockState::new("minecraft:stone")),
                (4, 1, 0, BlockState::new("minecraft:glass")),
            ]),
            Some(&Rules(None)),
        );
        let tops = |vertices: Vec<Vertex>| -> Vec<_> {
            let top = |vertex: &&Vertex| vertex.id == STONE && vertex.normal[1] > 0.9;
            let vertices = vertices.iter().filter(top);
            vertices
                .map(|vertex| (vertex.centre[0].round() as i32, vertex.light[1]))
                .collect()
        };
        assert_eq!(tops(all_vertices(&batch)), [(4, 255); 4]);
        let exposed = batch.shaded_caps.as_ref().unwrap().expose(0, 0);
        let parts = exposed.parts.iter();
        let exposed = parts.flat_map(|part| read(&batch, &exposed.geometry, part));
        assert_eq!(tops(exposed.collect()), [(0, 255); 4]);
    }

    #[test]
    fn a_cut_shows_what_solid_blocks_enclose() {
        let enclosed = |name: &str| {
            let mut blocks = vec![(1, 1, 1, BlockState::new(format!("minecraft:{name}")))];
            for (x, y, z) in [
                (0, 1, 1),
                (2, 1, 1),
                (1, 0, 1),
                (1, 2, 1),
                (1, 1, 0),
                (1, 1, 2),
            ] {
                blocks.push((x, y, z, BlockState::new("minecraft:stone")));
            }
            batch(build(&blocks), Some(&Rules(None)))
        };
        let ids = |batch: &MeshBatch| -> Vec<_> {
            all_vertices(batch).iter().map(|vertex| vertex.id).collect()
        };
        assert!(ids(&enclosed("chest")).contains(&CHEST));
        assert!(!ids(&enclosed("grass_block")).contains(&GRASS));

        let batch = enclosed("water");
        let exposed = batch.shaded_caps.as_ref().unwrap().expose(1, 1);
        let [water] = exposed.parts.as_slice() else {
            panic!("{} parts", exposed.parts.len());
        };
        assert_eq!((water.alpha_mode, water.liquid), (2, Some(Liquid::Water)));
        let tops: Vec<_> = batch.shaded_caps.as_ref().unwrap().tops().collect();
        let row = |y, liquid| CapRow {
            x: 1,
            y,
            z: 1,
            length: 1,
            alpha_mode: 2,
            liquid,
        };
        assert_eq!(tops, [row(1, Some(Liquid::Water))]);
        let water = read(&batch, &exposed.geometry, water);
        assert_eq!(water.len(), 8);
        for vertex in water {
            assert!(near(vertex.centre, [1.0; 3], 0.02));
            assert_eq!((vertex.id, vertex.light), (WATER, [0, 255]));
            assert!((vertex.position[1] - 1.0 - vertex.normal[1] / 2.0).abs() < 0.01);
        }
    }

    #[test]
    fn a_huge_undivided_build_keeps_its_light() {
        let lit = |far: bool| {
            let stone = || BlockState::new("minecraft:stone");
            let mut blocks = vec![(2, 1, 2, BlockState::new("minecraft:torch"))];
            for (x, z) in (0..5).flat_map(|x| (0..5).map(move |z| (x, z))) {
                blocks.extend([(x, 0, z, stone()), (x, 3, z, stone())]);
            }
            let mut schematic = build(&blocks);
            if far {
                let position = (4000.5, 4000.0, 4000.5);
                schematic.add_entity(Entity::new("minecraft:armor_stand".into(), position));
            }
            let batch = single_batch(schematic, None, Some(&Rules(None)));
            let stride = batch.vertex_stride as usize;
            let mut light = Vec::new();
            for part in &batch.parts {
                let end = part.vertex_offset + part.vertex_count as usize * stride;
                for vertex in batch.geometry[part.vertex_offset..end].chunks_exact(stride) {
                    // Everything behind the position has the same layout in every batch.
                    let vertex = &vertex[stride - 36..];
                    if vertex[32..] == STONE.to_le_bytes() {
                        light.push([vertex[8], vertex[9], vertex[10], vertex[16], vertex[17]]);
                    }
                }
            }
            light.sort_unstable();
            light
        };
        let near = lit(false);
        assert!(near.iter().any(|vertex| vertex[3] > 0 && vertex[4] < 255));
        assert_eq!(lit(true), near);
    }

    /// Position, normal and one more byte of every triangle corner.
    fn triangles(batch: &MeshBatch, byte: usize) -> Vec<[[u8; 13]; 3]> {
        let stride = batch.vertex_stride as usize;
        let mut result = Vec::new();
        for part in &batch.parts {
            assert_eq!(part.index_size, 2);
            let end = part.index_offset + part.index_count as usize * 2;
            for corners in batch.geometry[part.index_offset..end].as_chunks::<6>().0 {
                let mut triangle = [[0; 13]; 3];
                for (corner, index) in triangle.iter_mut().zip(corners.as_chunks::<2>().0) {
                    let start =
                        part.vertex_offset + usize::from(u16::from_le_bytes(*index)) * stride;
                    let vertex = &batch.geometry[start..start + stride];
                    corner[..8].copy_from_slice(&vertex[..8]);
                    corner[8..12].copy_from_slice(&vertex[16..20]);
                    corner[12] = vertex[byte];
                }
                triangle.sort_unstable();
                result.push(triangle);
            }
        }
        result.sort_unstable();
        result
    }

    #[test]
    fn ambient_occlusion_moves_out_of_the_tint_and_keeps_its_curve() {
        let corner = || {
            build(
                &[(1, 0, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2)]
                    .map(|(x, y, z)| (x, y, z, BlockState::new("minecraft:stone"))),
            )
        };
        let shaded = batch(corner(), Some(&Rules(None)));
        let baked = batch(corner(), None);
        let vertices = all_vertices(&shaded);
        assert!(vertices.iter().all(|vertex| vertex.tint == [255; 4]));
        assert!(vertices.iter().any(|vertex| vertex.occlusion < 255));
        assert!(vertices.iter().any(|vertex| vertex.occlusion == 255));
        // Stone is untinted, so its red channel holds the baked brightness.
        assert_eq!(triangles(&shaded, 26), triangles(&baked, 20));
    }

    #[test]
    fn tangent_frames_follow_the_texture_on_every_face() {
        for name in ["minecraft:turned", "minecraft:leaning"] {
            let batch = batch(
                build(&[(0, 0, 0, BlockState::new(name))]),
                Some(&Rules(None)),
            );
            let vertices = all_vertices(&batch);
            let quads = vertices.as_chunks::<4>().0;
            assert_eq!(quads.len(), 6);
            let mut normals = Vec::new();
            for quad in quads {
                let Vertex {
                    position,
                    uv,
                    normal,
                    tangent: [x, y, z, handedness],
                    mid_uv,
                    ..
                } = quad[0];
                let tangent = [x, y, z];
                let bitangent = cross(tangent, normal).map(|value| value * handedness);
                let size: [f32; 2] =
                    std::array::from_fn(|axis| (mid_uv[axis] - uv[axis]).abs() * 2.0);
                for vertex in quad {
                    let [u, v]: [f32; 2] =
                        std::array::from_fn(|axis| (vertex.uv[axis] - uv[axis]) / size[axis]);
                    let expected = std::array::from_fn(|axis| {
                        position[axis] + tangent[axis] * u + bitangent[axis] * v
                    });
                    assert!(
                        near(vertex.position, expected, 0.02),
                        "{name} {normal:?}: {:?} is not {expected:?}",
                        vertex.position
                    );
                }
                // The cube is centred on the origin, so its sides face away from it.
                assert!(dot(normal, position) > 0.0, "{name} {normal:?}");
                normals.push(normal.map(|value| (value * 100.0) as i32));
            }
            normals.sort_unstable();
            normals.dedup();
            assert_eq!(normals.len(), 6);
        }
    }

    #[test]
    fn entity_models_keep_the_normals_of_the_mesher() {
        let chest = || build(&[(0, 0, 0, BlockState::new("minecraft:chest"))]);
        let (shaded, baked) = (batch(chest(), Some(&Rules(None))), batch(chest(), None));
        for axis in 16..19 {
            assert_eq!(triangles(&shaded, axis), triangles(&baked, axis));
        }
    }

    #[test]
    fn entity_models_get_their_own_class_and_id() {
        let mut schematic = build(&[
            (0, 0, 0, BlockState::new("minecraft:stone")),
            (3, 0, 0, BlockState::new("minecraft:chest")),
            (
                6,
                0,
                0,
                // One glyph comes from the pack's tile, the other from a font page.
                BlockState::new("minecraft:oak_sign").with_property("text1", "A\u{4e2d}"),
            ),
        ]);
        schematic.add_entity(Entity::new("minecraft:armor_stand".into(), (9.5, 0.0, 0.5)));
        let batch = batch(schematic, Some(&Rules(None)));
        let mut seen = BTreeMap::new();
        for part in &batch.parts {
            for vertex in vertices(&batch, part) {
                let sheet = part.texture_index != 0;
                *seen.entry((part.class, vertex.id, sheet)).or_insert(0) += 1;
            }
        }
        assert_eq!(
            seen.keys().copied().collect::<Vec<_>>(),
            [
                (PartClass::Terrain, STONE, false),
                (PartClass::BlockEntity, CHEST, false),
                (PartClass::BlockEntity, SIGN, false),
                (PartClass::BlockEntity, SIGN, true),
                (PartClass::Entity, ARMOR_STAND, false),
            ]
        );
    }

    #[test]
    fn water_of_a_waterlogged_block_follows_the_water_rule() {
        let slab = BlockState::new("minecraft:oak_slab")
            .with_property("type", "bottom")
            .with_property("waterlogged", "true");
        let batch = batch(build(&[(0, 0, 0, slab)]), Some(&Rules(None)));
        let mut ids = BTreeMap::new();
        let mut tints = Vec::new();
        for part in &batch.parts {
            for vertex in vertices(&batch, part) {
                ids.insert(vertex.id, (part.liquid, part.alpha_mode));
                if part.liquid.is_some() {
                    tints.push(vertex.tint);
                }
            }
        }
        assert_eq!(
            ids,
            BTreeMap::from([(WATER, (Some(Liquid::Water), 2)), (SLAB, (None, 0))])
        );
        tints.dedup();
        assert_eq!(tints.len(), 1, "face shading is light, not tint");
    }

    #[test]
    fn a_layer_rule_replaces_the_layer_the_texture_selects() {
        let stone = || build(&[(0, 0, 0, BlockState::new("minecraft:stone"))]);
        for (layer, alpha_mode) in [(None, 0), (Some(RenderLayer::Translucent), 2)] {
            let batch = batch(stone(), Some(&Rules(layer)));
            assert_eq!(batch.parts.len(), 1);
            assert_eq!(batch.parts[0].alpha_mode, alpha_mode);
        }
    }

    #[test]
    fn column_cuts_keep_their_parts() {
        let pack = pack();
        let config = meshing::mesher_config(&MeshConfig::new().with_greedy_meshing(false));
        let palette = [
            BlockState::new("minecraft:water"),
            BlockState::new("minecraft:glass"),
            BlockState::new("minecraft:stone"),
            BlockState::new("minecraft:oak_slab").with_property("waterlogged", "true"),
        ]
        .map(|state| meshing::block_state_to_input_block(&state));
        let wet = palette.each_ref().map(builder::wet);
        let origin = BlockPosition::new(0, 0, 0);
        let atlas = atlas::build(
            pack.pack(),
            &config,
            palette.iter().map(|block| (origin, block)),
        )
        .unwrap();
        let mut mesher = StateMesher::new(pack.pack(), &config, &atlas, false);
        let states: Vec<_> = palette
            .iter()
            .zip(&wet)
            .map(|(block, wet)| mesher.shading(block, wet, &Rules(None)).unwrap())
            .collect();
        let sky = SkyTops::collect(std::iter::empty());
        let light = Light::new([0; 3], [0; 3], std::iter::empty(), &sky);
        let shading = Shading {
            states: &states,
            water: BlockRule::default(),
            light: &light,
        };
        let blocks = [
            (0, 0, 0, 0),
            (3, 0, 0, 3),
            (7, 0, 7, 1),
            (15, 0, 5, 1),
            (15, 0, 6, 1),
            (0, 0, 9, 2),
        ]
        .map(|(x, y, z, state)| (BlockPosition::new(x, y, z), state));
        let beyond = [(-1, 0, 0, 0), (16, 0, 5, 1), (-1, 0, 9, 2)]
            .map(|(x, y, z, state)| (BlockPosition::new(x, y, z), state));
        let context: Vec<_> = blocks
            .iter()
            .chain(&beyond)
            .map(|&(position, state)| (position, &palette[state as usize]))
            .collect();
        let parts = |shading: Option<&Shading<'_>>| {
            let mesh = builder::mesh_columns(
                MeshParams {
                    pack: pack.pack(),
                    config: &config,
                    shared_atlas: &atlas,
                    palette: &palette,
                    atlas_only: &[false; 4],
                    plain: None,
                    wet: &wet,
                    blocks: &blocks,
                    context: &context,
                    entities: &[],
                    bounds: BoundingBox::new([0.0, -64.0, 0.0], [16.0, 320.0, 16.0]),
                    alias_missing_refs: false,
                    font: None,
                    shading,
                },
                false,
            )
            .unwrap();
            let batch = BatchPacker::new(None, 0, 0, f32::INFINITY)
                .pack(mesh)
                .unwrap();
            let mut vertices = BTreeMap::new();
            for part in &batch.parts {
                let key = (part.alpha_mode, part.liquid, part.cut_side, part.cut_group);
                *vertices.entry(key).or_insert(0) += part.vertex_count;
            }
            vertices
        };
        let plain = parts(None);
        for key in [
            (2, Some(Liquid::Water), CutSide::NegX, CutGroup::Water),
            (2, Some(Liquid::Water), CutSide::NegZ, CutGroup::Water),
            (2, None, CutSide::PosX, CutGroup::Glass),
        ] {
            assert!(plain.contains_key(&key), "the fixture lacks {key:?}");
        }
        assert_eq!(parts(Some(&shading)), plain);
    }
}
