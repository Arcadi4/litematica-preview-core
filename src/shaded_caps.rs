//! The faces a layer cut exposes in a batch with shader attributes.

use std::ops::Range;
use std::sync::Arc;

use schematic_mesher::BlockPosition;

use crate::batch::{CutGroup, CutSide, Liquid, MeshPart, Quantizer};
use crate::shading::{PartClass, SHADER_VERTEX_STRIDE};

#[cfg(feature = "serde")]
mod serde;

/// Bytes of a vertex behind its position.
pub(crate) const SURFACE_STRIDE: usize = SHADER_VERTEX_STRIDE - 8;

/// The hidden top and bottom faces of a batch with shader attributes.
///
/// Shader packs sample the atlas, so these faces cannot merge like those of
/// [`MeshBatch::caps`](crate::MeshBatch::caps), and written out they would more than double a
/// batch of shallow terrain. They stay rows of blocks until [`Self::expose`] writes one cut.
///
/// The `serde` feature supports transfers between copies of the same build.
/// The serialized representation is not a stable storage format.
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
    bounds: Bounds,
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
#[cfg_attr(feature = "serde", derive(::serde::Serialize, ::serde::Deserialize))]
struct CapModel {
    tops: Range<usize>,
    bottoms: Range<usize>,
}

/// Neighbouring blocks along x that share a model.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "serde", derive(::serde::Serialize, ::serde::Deserialize))]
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
        let mut parts = [[CapPart::default(); 2]; PARTS];
        for (side, layer) in [high, low].into_iter().enumerate() {
            for (row, face) in self.faces_at(layer, side == 0) {
                parts[part_of(face)][side].vertices += row.length as usize * 4;
            }
        }

        let mut length = 0;
        let mut count = 0;
        for [top, bottom] in &mut parts {
            // Keep one draw unless it would widen either side's indices beyond
            // the space included in largest_cut.
            let combined = top.vertices + bottom.vertices;
            if index_size(combined) == index_size(top.vertices.min(bottom.vertices)) {
                top.vertices = combined;
                bottom.vertices = 0;
            }
            for part in [top, bottom] {
                part.cursor = length;
                length += geometry_size(part.vertices);
                count += usize::from(part.vertices != 0);
            }
        }
        let mut exposed = ExposedCaps {
            geometry: vec![0; length],
            parts: Vec::with_capacity(count),
        };
        let quantizer = Quantizer::new(self.origin, self.extent);
        for (layer, top) in [(high, true), (low, false)] {
            for (row, face) in self.faces_at(layer, top) {
                let [upper, lower] = &mut parts[part_of(face)];
                let part = if top || lower.vertices == 0 {
                    upper
                } else {
                    lower
                };
                part.write(&mut exposed.geometry, &quantizer, face, row, layer);
            }
        }
        for (index, sides) in parts.into_iter().enumerate() {
            for part in sides {
                part.finish(index, &mut exposed);
            }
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
    /// Their sum also bounds the size of any two-sided cut.
    pub fn largest_cut(&self) -> [usize; 2] {
        self.largest
    }

    fn measure(&mut self) {
        let mut largest = [0; 2];
        let mut bounds = Bounds::default();
        for &(layer, _) in &self.layers {
            let mut vertices = [[0; PARTS]; 2];
            for row in self.rows_at(layer) {
                let model = &self.models[row.model as usize];
                for (vertices, faces) in vertices.iter_mut().zip([&model.tops, &model.bottoms]) {
                    for face in &self.faces[faces.clone()] {
                        vertices[part_of(face)] += row.length as usize * 4;
                        bounds.include(row, layer, face);
                    }
                }
            }
            for (largest, vertices) in largest.iter_mut().zip(vertices) {
                *largest = (*largest).max(vertices.into_iter().map(geometry_size).sum());
            }
        }
        self.largest = largest;
        self.bounds = bounds;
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

    fn faces_at(&self, layer: i32, top: bool) -> impl Iterator<Item = (&Row, &ShadedFace)> {
        self.rows_at(layer).iter().flat_map(move |row| {
            let model = &self.models[row.model as usize];
            let faces = if top { &model.tops } else { &model.bottoms };
            self.faces[faces.clone()]
                .iter()
                .map(move |face| (row, face))
        })
    }

    /// The box around the stored faces, including corners outside their blocks.
    pub(crate) fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds.min, self.bounds.max)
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

fn geometry_size(vertices: usize) -> usize {
    vertices * SHADER_VERTEX_STRIDE + vertices / 4 * 6 * index_size(vertices)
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

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }
}

impl Bounds {
    fn include(&mut self, row: &Row, layer: i32, face: &ShadedFace) {
        let first = row.x as f32;
        let last = (i64::from(row.x) + i64::from(row.length) - 1) as f32;
        for [x, y, z] in face.corners {
            let y = layer as f32 + y;
            let z = row.z as f32 + z;
            self.min = min3(self.min, [first + x, y, z]);
            self.max = max3(self.max, [last + x, y, z]);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CapPart {
    vertices: usize,
    cursor: usize,
    bounds: Bounds,
}

impl CapPart {
    fn write(
        &mut self,
        geometry: &mut [u8],
        quantizer: &Quantizer,
        face: &ShadedFace,
        row: &Row,
        layer: i32,
    ) {
        self.bounds.include(row, layer, face);
        // Only x changes along the row.
        let yz = face.corners.map(|[_, y, z]| {
            [
                quantizer.encode(1, layer as f32 + y),
                quantizer.encode(2, row.z as f32 + z),
            ]
        });
        const QUAD: usize = 4 * SHADER_VERTEX_STRIDE;
        let end = self.cursor + row.length as usize * QUAD;
        let quads = geometry[self.cursor..end].as_chunks_mut::<QUAD>().0;
        for (step, quad) in quads.iter_mut().enumerate() {
            let x = (i64::from(row.x) + step as i64) as f32;
            let vertices = quad.as_chunks_mut::<SHADER_VERTEX_STRIDE>().0;
            for (i, vertex) in vertices.iter_mut().enumerate() {
                vertex[..2].copy_from_slice(&quantizer.encode(0, x + face.corners[i][0]));
                vertex[2..6].copy_from_slice(yz[i].as_flattened());
                vertex[8..].copy_from_slice(&face.surfaces[i]);
            }
        }
        self.cursor = end;
    }

    fn finish(self, index: usize, exposed: &mut ExposedCaps) {
        if self.vertices == 0 {
            return;
        }
        let vertex_count = self.vertices as u32;
        let index_offset = self.cursor;
        let vertex_offset = index_offset - self.vertices * SHADER_VERTEX_STRIDE;
        let index_size = index_size(self.vertices);
        let end = vertex_offset + geometry_size(self.vertices);
        let indices = &mut exposed.geometry[index_offset..end];
        if index_size == 2 {
            write_indices::<2>(indices);
        } else {
            write_indices::<4>(indices);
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
            min: self.bounds.min,
            max: self.bounds.max,
        });
    }
}

fn write_indices<const SIZE: usize>(indices: &mut [u8]) {
    for (quad, bytes) in indices.chunks_exact_mut(6 * SIZE).enumerate() {
        let base = quad as u32 * 4;
        let indices = bytes.as_chunks_mut::<SIZE>().0;
        for (index, corner) in indices.iter_mut().zip([0, 1, 2, 0, 2, 3]) {
            index.copy_from_slice(&(base + corner).to_le_bytes()[..SIZE]);
        }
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
        let faces = &self.caps.models[model as usize];
        if faces.tops.is_empty() && faces.bottoms.is_empty() {
            return;
        }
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
        caps.measure();
        (!caps.rows.is_empty()).then_some(caps)
    }
}

#[cfg(test)]
mod tests;
