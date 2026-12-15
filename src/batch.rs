//! Renderer-neutral, independently owned upload batches.
use std::collections::{HashMap, hash_map::Entry};

use nucleation::meshing::{MeshLayer, MeshOutput};

use crate::{PreviewInfo, meshing::font};

/// UNORM16x4 position, float2 UV, SNORM8x4 normal, UNORM8x4 color.
/// All multibyte values are little-endian; each part starts on a 4-byte boundary.
pub const VERTEX_STRIDE: usize = 24;
const INVALID: &str = "The mesher produced invalid or oversized geometry.";

/// Which horizontal column boundary a geometry part lies on.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutSide {
    #[default]
    None = 0,
    NegX = 1,
    PosX = 2,
    NegZ = 3,
    PosZ = 4,
}

/// Same-type culling class for a translucent or fluid cut face. Parts in the
/// same group meet without a visible face only while both columns are resident.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutGroup {
    #[default]
    None = 0,
    Water = 1,
    Lava = 2,
    Glass = 3,
    StainedGlass = 4,
    TintedGlass = 5,
    GlassPane = 6,
    StainedGlassPane = 7,
    Ice = 8,
    PackedIce = 9,
    BlueIce = 10,
    FrostedIce = 11,
    Leaves = 12,
    SlimeBlock = 13,
    HoneyBlock = 14,
}

/// A draw into a batch's packed geometry. Offsets are measured in bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MeshPart {
    pub vertex_offset: usize,
    pub index_offset: usize,
    pub vertex_count: u32,
    pub index_count: u32,
    /// Two bytes for parts with at most 65,536 vertices; otherwise four.
    pub index_size: u32,
    /// 0 = opaque, 1 = cutout, 2 = blend.
    pub alpha_mode: u32,
    pub texture_index: u32,
    /// Column boundary owned by this blend part; `None` for normal geometry.
    /// Cut parts hold one four-vertex quad per boundary cell.
    pub cut_side: CutSide,
    pub cut_group: CutGroup,
    /// Actual meshed-geometry bounds of this part in block-center coordinates,
    /// the same space as the batch `origin`/`extent` convention.
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// First-use RGBA8 sRGB pixels. Atlas zero and font pages clamp without mipmaps.
/// Only repeating block textures can generate mipmaps. Check `repeat`, not the index.
pub struct Texture {
    pub index: u32,
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub repeat: bool,
}

/// Geometry and first-use textures owned independently of the producer.
/// Compact positions decode as `origin + normalized_position * extent`.
/// Wide batches instead retain absolute float3 positions to preserve detail.
pub struct MeshBatch {
    pub geometry: Vec<u8>,
    /// 24: UNORM16x4 position, float2 UV, SNORM8x4 normal, UNORM8x4 color.
    /// 28: float3 position, float2 UV, SNORM8x4 normal, UNORM8x4 color.
    pub vertex_stride: u32,
    pub parts: Vec<MeshPart>,
    pub textures: Vec<Texture>,
    pub origin: [f32; 3],
    pub extent: [f32; 3],
    /// Source chunk-grid bounds, not actual geometry bounds.
    pub source_min: [f32; 3],
    pub source_max: [f32; 3],
    pub chunk_coord: Option<(i32, i32, i32)>,
    pub vertex_count: u32,
    pub index_count: u32,
    /// Geometry statistics describe this batch. Block counts describe the
    /// source; texture_count includes all distinct textures published so far.
    pub info: PreviewInfo,
}

/// One alpha-blended layer, optionally restricted to a column cut face.
pub(crate) struct TaggedLayer {
    pub(crate) layer: MeshLayer,
    pub(crate) cut_side: CutSide,
    pub(crate) cut_group: CutGroup,
}

impl TaggedLayer {
    fn untagged(layer: MeshLayer) -> Self {
        Self {
            layer,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
        }
    }
}

/// Mesher output with blend layers kept in draw order. Cut layers stay adjacent
/// to the pass that produced them and carry their boundary and cull class.
pub(crate) struct PreparedMesh {
    pub(crate) output: MeshOutput,
    pub(crate) transparent: Vec<TaggedLayer>,
    pub(crate) greedy_transparent: Vec<Vec<TaggedLayer>>,
}

impl PreparedMesh {
    pub(crate) fn from_output(mut output: MeshOutput) -> Self {
        let transparent = if output.transparent.indices.is_empty() {
            Vec::new()
        } else {
            vec![TaggedLayer::untagged(std::mem::take(
                &mut output.transparent,
            ))]
        };
        let greedy_transparent = output
            .greedy_materials
            .iter_mut()
            .map(|material| {
                let layer = std::mem::take(&mut material.transparent);
                if layer.indices.is_empty() {
                    Vec::new()
                } else {
                    vec![TaggedLayer::untagged(layer)]
                }
            })
            .collect();
        Self {
            output,
            transparent,
            greedy_transparent,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.output.opaque.indices.is_empty()
            && self.output.cutout.indices.is_empty()
            && self.transparent.iter().all(|l| l.layer.indices.is_empty())
            && self.output.greedy_materials.iter().all(|material| {
                material.opaque.indices.is_empty() && material.transparent.indices.is_empty()
            })
            && self
                .greedy_transparent
                .iter()
                .all(|layers| layers.iter().all(|layer| layer.layer.indices.is_empty()))
    }
}

pub(crate) struct BatchPacker {
    atlas: Option<Texture>,
    // A stream borrows one immutable resource pack. A texture path therefore
    // identifies the same image across chunks, without retaining PNGs or pixels.
    textures: HashMap<String, u32>,
    block_count: i64,
    block_entity_count: i64,
    max_quantized_extent: f32,
}

impl BatchPacker {
    pub(crate) fn new(
        atlas: Option<Texture>,
        block_count: i64,
        block_entity_count: i64,
        max_quantized_extent: f32,
    ) -> Self {
        Self {
            atlas,
            textures: HashMap::new(),
            block_count,
            block_entity_count,
            max_quantized_extent,
        }
    }

    pub(crate) fn take_atlas(&mut self) -> Option<Texture> {
        self.atlas.take()
    }

    /// Report running source totals with each packed batch.
    pub(crate) fn set_source_counts(&mut self, block_count: i64, block_entity_count: i64) {
        self.block_count = block_count;
        self.block_entity_count = block_entity_count;
    }

    pub(crate) fn pack(&mut self, mesh: MeshOutput) -> Result<MeshBatch, String> {
        self.pack_prepared(PreparedMesh::from_output(mesh))
    }

    pub(crate) fn pack_columns(&mut self, prepared: PreparedMesh) -> Result<MeshBatch, String> {
        self.pack_prepared(prepared)
    }

    fn pack_prepared(&mut self, mesh: PreparedMesh) -> Result<MeshBatch, String> {
        if mesh.output.greedy_materials.len() != mesh.greedy_transparent.len() {
            return Err(INVALID.into());
        }
        let mut stats = PackStats::new();
        stats.add_layer(&mesh.output.opaque)?;
        stats.add_layer(&mesh.output.cutout)?;
        for tagged in &mesh.transparent {
            stats.add_layer(&tagged.layer)?;
        }
        for (material, layers) in mesh
            .output
            .greedy_materials
            .iter()
            .zip(&mesh.greedy_transparent)
        {
            stats.add_layer(&material.opaque)?;
            for tagged in layers {
                stats.add_layer(&tagged.layer)?;
            }
        }
        let (min, max, vertex_count, index_count, part_count) = stats.finish();
        let extent: [f32; 3] = std::array::from_fn(|axis| max[axis] - min[axis]);
        if extent.iter().any(|value| !value.is_finite()) {
            return Err(INVALID.into());
        }
        // The pull API promises the fixed compact layout; the convenience
        // loader preserves wide unchunked geometry with float positions.
        let vertex_stride = if extent
            .iter()
            .any(|&value| value > self.max_quantized_extent)
        {
            28
        } else {
            VERTEX_STRIDE
        };
        let geometry_length = stats
            .geometry_length
            .checked_add(
                vertex_count
                    .checked_mul(vertex_stride - VERTEX_STRIDE)
                    .ok_or(INVALID)?,
            )
            .ok_or(INVALID)?;
        let mut batch = MeshBatch {
            geometry: Vec::with_capacity(geometry_length),
            vertex_stride: vertex_stride as u32,
            parts: Vec::with_capacity(part_count),
            textures: Vec::new(),
            origin: min,
            extent,
            source_min: mesh.output.bounds.min,
            source_max: mesh.output.bounds.max,
            chunk_coord: mesh.output.chunk_coord,
            vertex_count: count(vertex_count)?,
            index_count: count(index_count)?,
            info: PreviewInfo {
                block_count: self.block_count,
                block_entity_count: self.block_entity_count,
                triangle_count: (index_count / 3) as u64,
                part_count: count(part_count)?,
                min,
                max,
                ..PreviewInfo::default()
            },
        };
        if part_count != 0
            && let Some(atlas) = &mut self.atlas
            && !atlas.pixels.is_empty()
        {
            let pixels = std::mem::take(&mut atlas.pixels);
            batch.textures.push(Texture {
                index: 0,
                width: atlas.width,
                height: atlas.height,
                pixels,
                repeat: false,
            });
        }
        append_layer(
            &mut batch,
            mesh.output.opaque,
            0,
            0,
            CutSide::None,
            CutGroup::None,
        )?;
        append_layer(
            &mut batch,
            mesh.output.cutout,
            0,
            1,
            CutSide::None,
            CutGroup::None,
        )?;
        for tagged in mesh.transparent {
            append_layer(
                &mut batch,
                tagged.layer,
                0,
                2,
                tagged.cut_side,
                tagged.cut_group,
            )?;
        }
        let mut greedy: Vec<_> = mesh
            .output
            .greedy_materials
            .into_iter()
            .zip(mesh.greedy_transparent)
            .collect();
        greedy.sort_unstable_by(|(a, _), (b, _)| a.texture_path.cmp(&b.texture_path));
        for (material, layers) in greedy {
            if material.opaque.indices.is_empty()
                && layers.iter().all(|layer| layer.layer.indices.is_empty())
            {
                continue;
            }
            let next = count(self.textures.len() + 1)?;
            let page = font::page(&material.texture_path);
            let texture_index = match self.textures.entry(material.texture_path) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let (width, height, pixels) = if let Some(page) = page {
                        (font::SIDE, font::SIDE, font::pixels(page))
                    } else {
                        let image = image::load_from_memory_with_format(
                            &material.texture_png,
                            image::ImageFormat::Png,
                        )
                        .map_err(|error| format!("Unable to read a block texture: {error}"))?
                        .into_rgba8();
                        (image.width(), image.height(), image.into_raw())
                    };
                    batch.textures.push(Texture {
                        index: next,
                        width,
                        height,
                        pixels,
                        repeat: page.is_none(),
                    });
                    entry.insert(next);
                    next
                }
            };
            append_layer(
                &mut batch,
                material.opaque,
                texture_index,
                u32::from(page.is_some()),
                CutSide::None,
                CutGroup::None,
            )?;
            for tagged in layers {
                append_layer(
                    &mut batch,
                    tagged.layer,
                    texture_index,
                    2,
                    tagged.cut_side,
                    tagged.cut_group,
                )?;
            }
        }
        batch.info.texture_count = count(self.textures.len() + 1)?;
        Ok(batch)
    }
}

struct PackStats {
    min: [f32; 3],
    max: [f32; 3],
    geometry_length: usize,
    vertex_count: usize,
    index_count: usize,
    part_count: usize,
}

impl PackStats {
    fn new() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
            geometry_length: 0,
            vertex_count: 0,
            index_count: 0,
            part_count: 0,
        }
    }

    fn add_layer(&mut self, layer: &MeshLayer) -> Result<(), String> {
        if layer.indices.is_empty() {
            return Ok(());
        }
        let n = layer.positions.len();
        if n > i32::MAX as usize
            || layer.indices.len() > i32::MAX as usize
            || layer.normals.len() != n
            || layer.uvs.len() != n
            || layer.colors.len() != n
            || layer.indices.len() % 3 != 0
            || layer.indices.iter().any(|&i| i as usize >= n)
        {
            return Err(INVALID.into());
        }
        for position in &layer.positions {
            for axis in 0..3 {
                if !position[axis].is_finite() {
                    return Err(INVALID.into());
                }
                self.min[axis] = self.min[axis].min(position[axis]);
                self.max[axis] = self.max[axis].max(position[axis]);
            }
        }
        self.vertex_count = self.vertex_count.checked_add(n).ok_or(INVALID)?;
        self.index_count = self
            .index_count
            .checked_add(layer.indices.len())
            .ok_or(INVALID)?;
        self.part_count += 1;
        self.geometry_length = self
            .geometry_length
            .checked_add(n.checked_mul(VERTEX_STRIDE).ok_or(INVALID)?)
            .and_then(|length| {
                layer
                    .indices
                    .len()
                    .checked_mul(index_size(layer))
                    .and_then(|indices| length.checked_add(indices))
            })
            .and_then(|length| length.checked_add(3))
            .map(|length| length & !3)
            .ok_or(INVALID)?;
        Ok(())
    }

    fn finish(&self) -> ([f32; 3], [f32; 3], usize, usize, usize) {
        let min = if self.part_count == 0 {
            [0.0; 3]
        } else {
            self.min
        };
        let max = if self.part_count == 0 {
            [0.0; 3]
        } else {
            self.max
        };
        (
            min,
            max,
            self.vertex_count,
            self.index_count,
            self.part_count,
        )
    }
}

fn count(value: usize) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| INVALID.to_owned())
}

fn index_size(layer: &MeshLayer) -> usize {
    if layer.positions.len() <= 65_536 {
        2
    } else {
        4
    }
}

fn append_layer(
    batch: &mut MeshBatch,
    layer: MeshLayer,
    texture_index: u32,
    alpha_mode: u32,
    cut_side: CutSide,
    cut_group: CutGroup,
) -> Result<(), String> {
    if layer.indices.is_empty() {
        return Ok(());
    }
    let vertex_offset = batch.geometry.len();
    let mut min = layer.positions.first().copied().unwrap_or_default();
    let mut max = min;
    let scale: [f32; 3] = batch
        .extent
        .map(|extent| if extent > 0.0 { 1.0 / extent } else { 0.0 });
    for i in 0..layer.positions.len() {
        for (axis, position) in layer.positions[i].iter().enumerate() {
            min[axis] = min[axis].min(*position);
            max[axis] = max[axis].max(*position);
        }
        if batch.vertex_stride == VERTEX_STRIDE as u32 {
            for (axis, scale) in scale.iter().enumerate() {
                let delta = layer.positions[i][axis] - batch.origin[axis];
                let normalized = if scale.is_finite() {
                    delta * scale
                } else {
                    delta / batch.extent[axis]
                };
                batch.geometry.extend_from_slice(
                    &((normalized.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes(),
                );
            }
            batch.geometry.extend_from_slice(&0u16.to_le_bytes());
        } else {
            for position in layer.positions[i] {
                batch.geometry.extend_from_slice(&position.to_le_bytes());
            }
        }
        for uv in layer.uvs[i] {
            if !uv.is_finite() {
                return Err(INVALID.into());
            }
            batch.geometry.extend_from_slice(&uv.to_le_bytes());
        }
        for normal in layer.normals[i] {
            if !normal.is_finite() {
                return Err(INVALID.into());
            }
            batch
                .geometry
                .push((normal.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
        }
        batch.geometry.push(0);
        for color in layer.colors[i] {
            if !color.is_finite() {
                return Err(INVALID.into());
            }
            batch
                .geometry
                .push((color.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    let index_offset = batch.geometry.len();
    let index_size = index_size(&layer);
    for &index in &layer.indices {
        if index_size == 2 {
            batch
                .geometry
                .extend_from_slice(&(index as u16).to_le_bytes());
        } else {
            batch.geometry.extend_from_slice(&index.to_le_bytes());
        }
    }
    batch.geometry.resize((batch.geometry.len() + 3) & !3, 0);
    batch.parts.push(MeshPart {
        vertex_offset,
        index_offset,
        vertex_count: count(layer.positions.len())?,
        index_count: count(layer.indices.len())?,
        index_size: index_size as u32,
        alpha_mode,
        texture_index,
        cut_side,
        cut_group,
        min,
        max,
    });
    Ok(())
}

#[cfg(test)]
mod tests;
