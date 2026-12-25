//! The faces a layer cut exposes in a batch with shader attributes.

use std::ops::Range;
use std::sync::Arc;

use schematic_mesher::BlockPosition;

use crate::batch::{CutGroup, CutSide, Liquid, MeshPart, Quantizer};
use crate::shading::{PartClass, SHADER_VERTEX_STRIDE};

/// Bytes of a vertex behind its position.
pub(crate) const SURFACE_STRIDE: usize = SHADER_VERTEX_STRIDE - 8;

/// The hidden top and bottom faces of a batch with shader attributes.
///
/// Shader packs sample the atlas, so these faces cannot merge like those of
/// [`MeshBatch::caps`](crate::MeshBatch::caps), and written out they would more than double a
/// batch of shallow terrain. They stay rows of blocks until [`Self::expose`] writes one cut.
#[derive(Default)]
pub struct ShadedCaps {
    origin: [f32; 3],
    extent: [f32; 3],
    faces: Vec<ShadedFace>,
    models: Vec<CapModel>,
    /// Sorted by layer.
    rows: Vec<Row>,
    /// Each layer with rows and the index of its first one.
    layers: Vec<(i32, usize)>,
    largest: [usize; 2],
}

/// The faces of one cut in the layout and the box of their batch.
pub struct ExposedCaps {
    pub geometry: Vec<u8>,
    /// Like the parts of a batch, with `cap` set. They sample the shared atlas.
    pub parts: Vec<MeshPart>,
}

/// Blocks from `x` on along the x axis. See [`ShadedCaps::tops`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapRow {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub length: u32,
    /// As in [`MeshPart::alpha_mode`].
    pub alpha_mode: u32,
    pub liquid: Option<Liquid>,
}

/// One quad around the middle of its block. Its triangles are 0-1-2 and 0-2-3.
pub(crate) struct ShadedFace {
    pub(crate) alpha_mode: u32,
    pub(crate) liquid: Option<Liquid>,
    pub(crate) corners: [[f32; 3]; 4],
    /// What follows the position of each vertex.
    pub(crate) surfaces: [[u8; SURFACE_STRIDE]; 4],
}

impl ShadedFace {
    /// Whether it lies on top of the block and over its middle.
    fn covers_top(&self) -> bool {
        let around = |axis: usize| {
            let values = self.corners.iter().map(|corner| corner[axis]);
            values.clone().any(|value| value < 0.0) && values.clone().any(|value| value > 0.0)
        };
        self.corners.iter().all(|corner| corner[1] > 0.499) && around(0) && around(2)
    }
}

/// The faces a block shows from above and from below.
struct CapModel {
    tops: Range<usize>,
    bottoms: Range<usize>,
}

/// Neighbouring blocks along x that share a model.
#[derive(Clone, Copy)]
struct Row {
    x: i32,
    z: i32,
    length: u32,
    model: u32,
}

impl ShadedCaps {
    /// The top faces of layer `high` and the bottom faces of layer `low`, which hiding
    /// the layers above and below them exposes. The sky lights them fully.
    pub fn expose(&self, low: i32, high: i32) -> ExposedCaps {
        let quantizer = Quantizer::new(self.origin, self.extent);
        let mut parts: [CapPart; PARTS] = std::array::from_fn(|_| CapPart::default());
        for (layer, top) in [(high, true), (low, false)] {
            for row in self.rows_at(layer) {
                let model = &self.models[row.model as usize];
                let faces = if top { &model.tops } else { &model.bottoms };
                for face in &self.faces[faces.clone()] {
                    parts[part_of(face)].push(&quantizer, face, row, layer);
                }
            }
        }
        let mut exposed = ExposedCaps {
            geometry: Vec::new(),
            parts: Vec::new(),
        };
        for (index, part) in parts.into_iter().enumerate() {
            part.append(index, &mut exposed);
        }
        exposed
    }

    /// The rows of blocks whose top a cut at their layer exposes over their middle, for hosts
    /// that look up surface heights.
    pub fn tops(&self) -> impl Iterator<Item = CapRow> {
        self.layers.iter().flat_map(move |&(layer, _)| {
            self.rows_at(layer).iter().filter_map(move |row| {
                let tops = self.models[row.model as usize].tops.clone();
                let face = self.faces[tops].iter().find(|face| face.covers_top())?;
                Some(CapRow {
                    x: row.x,
                    y: layer,
                    z: row.z,
                    length: row.length,
                    alpha_mode: face.alpha_mode,
                    liquid: face.liquid,
                })
            })
        })
    }

    /// The most geometry bytes that the top faces and that the bottom faces of any one layer
    /// take in [`Self::expose`], for hosts that reserve memory for a cut before it moves.
    pub fn largest_cut(&self) -> [usize; 2] {
        self.largest
    }

    fn measure(&self) -> [usize; 2] {
        let mut largest = [0; 2];
        for &(layer, _) in &self.layers {
            let mut vertices = [[0; PARTS]; 2];
            for row in self.rows_at(layer) {
                let model = &self.models[row.model as usize];
                for (vertices, faces) in vertices.iter_mut().zip([&model.tops, &model.bottoms]) {
                    for face in &self.faces[faces.clone()] {
                        vertices[part_of(face)] += row.length as usize * 4;
                    }
                }
            }
            for (largest, vertices) in largest.iter_mut().zip(vertices) {
                let bytes = vertices
                    .map(|count| count * SHADER_VERTEX_STRIDE + count / 4 * 6 * index_size(count));
                *largest = (*largest).max(bytes.iter().sum());
            }
        }
        largest
    }

    /// Bytes this retains.
    pub fn byte_length(&self) -> usize {
        size_of_val(self.faces.as_slice())
            + size_of_val(self.models.as_slice())
            + size_of_val(self.rows.as_slice())
            + size_of_val(self.layers.as_slice())
    }

    fn rows_at(&self, layer: i32) -> &[Row] {
        let Ok(index) = self
            .layers
            .binary_search_by_key(&layer, |(layer, _)| *layer)
        else {
            return &[];
        };
        let end = self.layers.get(index + 1);
        &self.rows[self.layers[index].1..end.map_or(self.rows.len(), |(_, start)| *start)]
    }

    /// The box around the blocks that have faces here.
    pub(crate) fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for &(layer, _) in &self.layers {
            for row in self.rows_at(layer) {
                let first = [row.x as f32, layer as f32, row.z as f32];
                let last = [first[0] + (row.length - 1) as f32, first[1], first[2]];
                min = min3(min, first.map(|value| value - 0.5));
                max = max3(max, last.map(|value| value + 0.5));
            }
        }
        (min, max)
    }

    /// Fixes the box the exposed faces are encoded in.
    pub(crate) fn within(mut self, origin: [f32; 3], extent: [f32; 3]) -> Arc<Self> {
        (self.origin, self.extent) = (origin, extent);
        Arc::new(self)
    }
}

/// Opaque before cutout before blended, and lava before water before the rest.
const PARTS: usize = 9;

fn index_size(vertices: usize) -> usize {
    if vertices <= 65_536 { 2 } else { 4 }
}

fn part_of(face: &ShadedFace) -> usize {
    let liquid = match face.liquid {
        Some(Liquid::Lava) => 0,
        Some(Liquid::Water) => 1,
        None => 2,
    };
    face.alpha_mode as usize * 3 + liquid
}

fn min3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| a[axis].min(b[axis]))
}

fn max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| a[axis].max(b[axis]))
}

struct CapPart {
    vertices: Vec<u8>,
    min: [f32; 3],
    max: [f32; 3],
}

impl Default for CapPart {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }
}

impl CapPart {
    fn push(&mut self, quantizer: &Quantizer, face: &ShadedFace, row: &Row, layer: i32) {
        // Only x changes along the row.
        let mut quad = [0; 4 * SHADER_VERTEX_STRIDE];
        let (first, last) = (row.x as f32, (row.x + (row.length - 1) as i32) as f32);
        let vertices = quad.as_chunks_mut::<SHADER_VERTEX_STRIDE>().0;
        for (vertex, (corner, surface)) in vertices
            .iter_mut()
            .zip(face.corners.iter().zip(&face.surfaces))
        {
            let y = layer as f32 + corner[1];
            let z = row.z as f32 + corner[2];
            vertex[2..4].copy_from_slice(&quantizer.encode(1, y));
            vertex[4..6].copy_from_slice(&quantizer.encode(2, z));
            vertex[8..].copy_from_slice(surface);
            self.min = min3(self.min, [first + corner[0], y, z]);
            self.max = max3(self.max, [last + corner[0], y, z]);
        }
        self.vertices.reserve(row.length as usize * quad.len());
        for step in 0..row.length as i32 {
            let x = (row.x + step) as f32;
            let vertices = quad.as_chunks_mut::<SHADER_VERTEX_STRIDE>().0;
            for (vertex, corner) in vertices.iter_mut().zip(&face.corners) {
                vertex[..2].copy_from_slice(&quantizer.encode(0, x + corner[0]));
            }
            self.vertices.extend_from_slice(&quad);
        }
    }

    fn append(self, index: usize, exposed: &mut ExposedCaps) {
        let vertex_count = (self.vertices.len() / SHADER_VERTEX_STRIDE) as u32;
        if vertex_count == 0 {
            return;
        }
        let vertex_offset = exposed.geometry.len();
        exposed.geometry.extend_from_slice(&self.vertices);
        let index_offset = exposed.geometry.len();
        let index_size = index_size(vertex_count as usize);
        for base in (0..vertex_count).step_by(4) {
            for corner in [0, 1, 2, 0, 2, 3] {
                let index = (base + corner).to_le_bytes();
                exposed.geometry.extend_from_slice(&index[..index_size]);
            }
        }
        exposed.parts.push(MeshPart {
            vertex_offset,
            index_offset,
            vertex_count,
            index_count: vertex_count / 4 * 6,
            index_size: index_size as u32,
            alpha_mode: index as u32 / 3,
            texture_index: 0,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
            liquid: [Some(Liquid::Lava), Some(Liquid::Water), None][index % 3],
            cap: true,
            class: PartClass::Terrain,
            min: self.min,
            max: self.max,
        });
    }
}

/// Collects [`ShadedCaps`]. Blocks may come in any order; those in runs along x share rows.
#[derive(Default)]
pub(crate) struct CapCollector {
    caps: ShadedCaps,
    /// Rows of dry faces and of fluids, which can fill the same block.
    rows: [Vec<(i32, Row)>; 2],
}

impl CapCollector {
    pub(crate) fn model(&mut self, tops: Vec<ShadedFace>, bottoms: Vec<ShadedFace>) -> u32 {
        let mut add = |faces: Vec<ShadedFace>| {
            let start = self.caps.faces.len();
            self.caps.faces.extend(faces);
            start..self.caps.faces.len()
        };
        let model = CapModel {
            tops: add(tops),
            bottoms: add(bottoms),
        };
        self.caps.models.push(model);
        self.caps.models.len() as u32 - 1
    }

    pub(crate) fn block(&mut self, cell: BlockPosition, model: u32, fluid: bool) {
        let rows = &mut self.rows[usize::from(fluid)];
        if let Some((layer, row)) = rows.last_mut()
            && (*layer, row.z, row.model) == (cell.y, cell.z, model)
            && i64::from(row.x) + i64::from(row.length) == i64::from(cell.x)
        {
            row.length += 1;
            return;
        }
        let row = Row {
            x: cell.x,
            z: cell.z,
            length: 1,
            model,
        };
        rows.push((cell.y, row));
    }

    pub(crate) fn finish(self) -> Option<ShadedCaps> {
        let Self {
            mut caps,
            rows: [mut rows, mut fluids],
        } = self;
        rows.append(&mut fluids);
        rows.sort_by_key(|(layer, _)| *layer);
        for (index, (layer, _)) in rows.iter().enumerate() {
            if caps.layers.last().is_none_or(|(last, _)| last != layer) {
                caps.layers.push((*layer, index));
            }
        }
        caps.rows = rows.into_iter().map(|(_, row)| row).collect();
        caps.layers.shrink_to_fit();
        caps.largest = caps.measure();
        (!caps.rows.is_empty()).then_some(caps)
    }
}
