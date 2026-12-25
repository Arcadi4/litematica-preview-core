//! Renderer-neutral, independently owned upload batches.
use std::collections::{HashMap, hash_map::Entry};
use std::ops::Range;
use std::sync::Arc;

use nucleation::meshing::MeshLayer;
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::resource_pack::TextureData;
use schematic_mesher::{BoundingBox, ResourcePack, TextureAtlas};

use crate::shaded_caps::ShadedCaps;
use crate::shading::{Attributes, PartClass, SHADER_VERTEX_STRIDE};
use crate::{PreviewInfo, meshing::font};

/// UNORM16x4 position, float2 UV, SNORM8x4 normal, UNORM8x4 color.
/// All multibyte values are little-endian; each part starts on a 4-byte boundary.
pub const VERTEX_STRIDE: usize = 24;
/// The compact layout with float3 positions.
const WIDE_VERTEX_STRIDE: usize = 28;
const INVALID: &str = "The mesher produced invalid or oversized geometry.";

/// Which horizontal column boundary a geometry part lies on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutSide {
    #[default]
    None,
    NegX,
    PosX,
    NegZ,
    PosZ,
}

/// Same-type culling class for a blended cut face. Parts in the
/// same group meet without a visible face only while both columns are resident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutGroup {
    #[default]
    None,
    Water,
    Glass,
    StainedGlass,
    TintedGlass,
    Ice,
    PackedIce,
    BlueIce,
    FrostedIce,
    SlimeBlock,
    HoneyBlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Liquid {
    Water,
    Lava,
}

/// The faces of one source block layer inside a cap part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapRange {
    pub part: usize,
    pub layer: i32,
    /// Offset in indices from the start of this part.
    pub first_index: u32,
    pub index_count: u32,
}

/// A draw into a batch's packed geometry. Offsets are measured in bytes.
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
    /// Cut parts are independent four-vertex quads, each covering one
    /// boundary cell. A water cell has two: its front and its back face.
    pub cut_side: CutSide,
    pub cut_group: CutGroup,
    /// Set for fluid geometry, including the water of waterlogged blocks.
    pub liquid: Option<Liquid>,
    /// Hidden top faces. Draw only the layers a cut exposes; see [`MeshBatch::caps`].
    pub cap: bool,
    /// What produced the part. Batches without shader attributes report
    /// everything as terrain.
    pub class: PartClass,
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
    /// 44: the compact layout followed by shader attributes; see
    /// [`SHADER_VERTEX_STRIDE`].
    pub vertex_stride: u32,
    pub parts: Vec<MeshPart>,
    /// Sorted by part and layer. All cap parts follow the ordinary geometry in storage; see
    /// [`Self::draws`] for the order to draw them in.
    pub caps: Vec<CapRange>,
    /// Stands in for `caps` in a batch with shader attributes.
    pub shaded_caps: Option<Arc<ShadedCaps>>,
    pub textures: Vec<Texture>,
    pub origin: [f32; 3],
    pub extent: [f32; 3],
    /// Source chunk-grid bounds, not actual geometry bounds.
    pub source_min: [f32; 3],
    pub source_max: [f32; 3],
    pub chunk_coord: Option<(i32, i32, i32)>,
    /// Vertex, index, triangle and part counts exclude caps. Bounds include them.
    pub vertex_count: u32,
    pub index_count: u32,
    /// Geometry statistics describe this batch. Block counts describe the
    /// source; texture_count includes all distinct textures published so far.
    pub info: PreviewInfo,
}

impl MeshBatch {
    /// The parts to draw, each with its part-local index range, in blending order. `ceiling`
    /// adds the caps of that layer; the host still clips ordinary parts above it.
    ///
    /// Blended parts are unsorted, so exposed liquid caps come before every ordinary part and
    /// panes blend over them. Dry caps come last. `caps` keeps its storage order.
    pub fn draws(&self, ceiling: Option<i32>) -> impl Iterator<Item = (&MeshPart, Range<u32>)> {
        let caps = move |liquid: bool| {
            self.caps
                .iter()
                .filter(move |range| Some(range.layer) == ceiling)
                .map(|range| {
                    let end = range.first_index + range.index_count;
                    (&self.parts[range.part], range.first_index..end)
                })
                .filter(move |(part, _)| part.liquid.is_some() == liquid)
        };
        let ordinary = self.parts.iter().filter(|part| !part.cap);
        caps(true)
            .chain(ordinary.map(|part| (part, 0..part.index_count)))
            .chain(caps(false))
    }
}

/// One alpha-blended layer, optionally restricted to a column cut face.
pub(crate) struct TaggedLayer {
    pub(crate) layer: MeshLayer,
    /// One entry per vertex of `layer` in a shaded mesh, `None` in any other.
    pub(crate) attributes: Option<Attributes>,
    pub(crate) class: PartClass,
    pub(crate) cut_side: CutSide,
    pub(crate) cut_group: CutGroup,
    pub(crate) liquid: Option<Liquid>,
}

impl TaggedLayer {
    pub(crate) fn untagged(layer: MeshLayer) -> Self {
        Self {
            layer,
            attributes: None,
            class: PartClass::Terrain,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
            liquid: None,
        }
    }
}

/// One draw of a shaded mesh.
pub(crate) struct ShadedPart {
    pub(crate) tagged: TaggedLayer,
    pub(crate) alpha_mode: u32,
    /// Texture path of the font page this part samples instead of the atlas.
    pub(crate) page: Option<String>,
}

pub(crate) struct PreparedMaterial {
    pub(crate) texture_path: String,
    pub(crate) texture_png: Vec<u8>,
    pub(crate) opaque: MeshLayer,
    pub(crate) transparent: Vec<TaggedLayer>,
}

fn blend(layer: MeshLayer) -> Vec<TaggedLayer> {
    if layer.indices.is_empty() {
        Vec::new()
    } else {
        vec![TaggedLayer::untagged(layer)]
    }
}

impl From<GreedyMaterialOutput> for PreparedMaterial {
    fn from(material: GreedyMaterialOutput) -> Self {
        Self {
            texture_path: material.texture_path,
            texture_png: material.texture_png,
            opaque: material.opaque,
            transparent: blend(material.transparent),
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
pub(crate) enum TextureKey {
    Block(String),
    Still(Liquid),
}

pub(crate) struct CapLayer {
    pub(crate) layer: MeshLayer,
    pub(crate) alpha_mode: u32,
    pub(crate) texture: Option<TextureKey>,
}

pub(crate) struct PreparedMesh {
    pub(crate) opaque: MeshLayer,
    pub(crate) lava: MeshLayer,
    pub(crate) cutout: MeshLayer,
    pub(crate) transparent: Vec<TaggedLayer>,
    pub(crate) greedy_materials: Vec<PreparedMaterial>,
    pub(crate) caps: Vec<CapLayer>,
    pub(crate) atlas: TextureAtlas,
    pub(crate) bounds: BoundingBox,
    pub(crate) chunk_coord: Option<(i32, i32, i32)>,
    /// The parts of a mesh with shader attributes, in drawing order. Every
    /// layer above stays empty then.
    pub(crate) shaded: Option<Vec<ShadedPart>>,
    pub(crate) shaded_caps: Option<ShadedCaps>,
}

#[cfg(test)]
impl From<nucleation::meshing::MeshOutput> for PreparedMesh {
    fn from(output: nucleation::meshing::MeshOutput) -> Self {
        Self {
            opaque: output.opaque,
            lava: MeshLayer::new(),
            cutout: output.cutout,
            transparent: blend(output.transparent),
            greedy_materials: output
                .greedy_materials
                .into_iter()
                .map(Into::into)
                .collect(),
            caps: Vec::new(),
            atlas: output.atlas,
            bounds: output.bounds,
            chunk_coord: output.chunk_coord,
            shaded: None,
            shaded_caps: None,
        }
    }
}

impl PreparedMesh {
    pub(crate) fn new(atlas: TextureAtlas, bounds: BoundingBox) -> Self {
        Self {
            opaque: MeshLayer::new(),
            lava: MeshLayer::new(),
            cutout: MeshLayer::new(),
            transparent: Vec::new(),
            greedy_materials: Vec::new(),
            caps: Vec::new(),
            atlas,
            bounds,
            chunk_coord: None,
            shaded: None,
            shaded_caps: None,
        }
    }

    pub(crate) fn layers(&self) -> impl Iterator<Item = (&MeshLayer, u32, u32)> {
        self.tagged_layers().map(|(layer, _)| layer)
    }

    pub(crate) fn dry_layers(&self) -> impl Iterator<Item = (&MeshLayer, u32, u32)> {
        self.tagged_layers()
            .filter_map(|(layer, liquid)| liquid.is_none().then_some(layer))
    }

    fn tagged_layers(&self) -> impl Iterator<Item = ((&MeshLayer, u32, u32), Option<Liquid>)> {
        [
            ((&self.lava, 0, 0), Some(Liquid::Lava)),
            ((&self.opaque, 0, 0), None),
            ((&self.cutout, 0, 1), None),
        ]
        .into_iter()
        .chain(
            self.transparent
                .iter()
                .map(|tag| ((&tag.layer, 0, 2), tag.liquid)),
        )
        .chain(self.greedy_materials.iter().enumerate().flat_map(|(i, m)| {
            let texture = i as u32 + 1;
            let alpha = u32::from(font::page(&m.texture_path).is_some());
            std::iter::once(((&m.opaque, texture, alpha), None)).chain(
                m.transparent
                    .iter()
                    .map(move |tag| ((&tag.layer, texture, 2), tag.liquid)),
            )
        }))
        .chain(self.shaded.iter().flatten().map(|part| {
            let texture = u32::from(part.page.is_some());
            let tagged = &part.tagged;
            ((&tagged.layer, texture, part.alpha_mode), tagged.liquid)
        }))
        .filter(|((layer, _, _), _)| !layer.indices.is_empty())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.caps.is_empty() && self.shaded_caps.is_none() && self.layers().next().is_none()
    }
}

pub(crate) struct BatchPacker {
    atlas: Option<Texture>,
    // A stream borrows one immutable resource pack. A texture path therefore
    // identifies the same image across chunks, without retaining PNGs or pixels.
    textures: HashMap<TextureKey, u32>,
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

    pub(crate) fn pack(&mut self, mesh: impl Into<PreparedMesh>) -> Result<MeshBatch, String> {
        self.pack_prepared(mesh.into(), None)
    }

    fn texture(
        &mut self,
        batch: &mut MeshBatch,
        key: TextureKey,
        repeat: bool,
        pixels: impl FnOnce() -> Result<(u32, u32, Vec<u8>), String>,
    ) -> Result<u32, String> {
        let next = self.textures.len() + 1;
        match self.textures.entry(key) {
            Entry::Occupied(entry) => Ok(*entry.get()),
            Entry::Vacant(entry) => {
                let index = count(next)?;
                let (width, height, pixels) = pixels()?;
                batch.textures.push(Texture {
                    index,
                    width,
                    height,
                    pixels,
                    repeat,
                });
                entry.insert(index);
                Ok(index)
            }
        }
    }

    pub(crate) fn pack_prepared(
        &mut self,
        mut mesh: PreparedMesh,
        pack: Option<&ResourcePack>,
    ) -> Result<MeshBatch, String> {
        let mut stats = PackStats::new();
        for (layer, _, _) in mesh.layers() {
            stats.add_layer(layer)?;
        }
        let (vertex_count, index_count, part_count) =
            (stats.vertex_count, stats.index_count, stats.part_count);
        for cap in &mesh.caps {
            stats.add_layer(&cap.layer)?;
        }
        if let Some(caps) = &mesh.shaded_caps {
            stats.add_box(caps.bounds());
        }
        let (min, max) = stats.bounds();
        let extent: [f32; 3] = std::array::from_fn(|axis| max[axis] - min[axis]);
        if extent.iter().any(|value| !value.is_finite()) {
            return Err(INVALID.into());
        }
        // The pull API promises the fixed compact layout; the convenience
        // loader preserves wide unchunked geometry with float positions.
        let vertex_stride = if mesh.shaded.is_some() {
            SHADER_VERTEX_STRIDE
        } else if extent
            .iter()
            .any(|&value| value > self.max_quantized_extent)
        {
            WIDE_VERTEX_STRIDE
        } else {
            VERTEX_STRIDE
        };
        let geometry_length = stats
            .geometry_length
            .checked_add(
                stats
                    .vertex_count
                    .checked_mul(vertex_stride - VERTEX_STRIDE)
                    .ok_or(INVALID)?,
            )
            .ok_or(INVALID)?;
        let mut batch = MeshBatch {
            geometry: Vec::with_capacity(geometry_length),
            vertex_stride: vertex_stride as u32,
            parts: Vec::with_capacity(stats.part_count),
            caps: Vec::new(),
            shaded_caps: mesh.shaded_caps.map(|caps| caps.within(min, extent)),
            textures: Vec::new(),
            origin: min,
            extent,
            source_min: mesh.bounds.min,
            source_max: mesh.bounds.max,
            chunk_coord: mesh.chunk_coord,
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
        if (stats.part_count != 0 || batch.shaded_caps.is_some())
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
        let mut lava = TaggedLayer::untagged(mesh.lava);
        lava.liquid = Some(Liquid::Lava);
        append_layer(&mut batch, lava, 0, 0, false)?;
        append_layer(&mut batch, TaggedLayer::untagged(mesh.opaque), 0, 0, false)?;
        append_layer(&mut batch, TaggedLayer::untagged(mesh.cutout), 0, 1, false)?;
        for tagged in mesh.transparent {
            append_layer(&mut batch, tagged, 0, 2, false)?;
        }
        for part in mesh.shaded.into_iter().flatten() {
            let texture_index = match part.page {
                None => 0,
                Some(path) => {
                    let page = font::page(&path).ok_or(INVALID)?;
                    self.texture(&mut batch, TextureKey::Block(path), false, || {
                        Ok((font::SIDE, font::SIDE, font::pixels(page)))
                    })?
                }
            };
            append_layer(
                &mut batch,
                part.tagged,
                texture_index,
                part.alpha_mode,
                false,
            )?;
        }
        mesh.greedy_materials
            .sort_unstable_by(|a, b| a.texture_path.cmp(&b.texture_path));
        for material in mesh.greedy_materials {
            if material.opaque.indices.is_empty() && material.transparent.is_empty() {
                continue;
            }
            let page = font::page(&material.texture_path);
            let texture_index = self.texture(
                &mut batch,
                TextureKey::Block(material.texture_path),
                page.is_none(),
                || {
                    if let Some(page) = page {
                        return Ok((font::SIDE, font::SIDE, font::pixels(page)));
                    }
                    let image = image::load_from_memory_with_format(
                        &material.texture_png,
                        image::ImageFormat::Png,
                    )
                    .map_err(|error| format!("Unable to read a block texture: {error}"))?
                    .into_rgba8();
                    Ok((image.width(), image.height(), image.into_raw()))
                },
            )?;
            append_layer(
                &mut batch,
                TaggedLayer::untagged(material.opaque),
                texture_index,
                u32::from(page.is_some()),
                false,
            )?;
            for tagged in material.transparent {
                append_layer(&mut batch, tagged, texture_index, 2, false)?;
            }
        }
        for cap in mesh.caps {
            let mut tagged = TaggedLayer::untagged(cap.layer);
            let texture_index = match cap.texture {
                None => 0,
                Some(TextureKey::Block(path)) => {
                    let texture = pack
                        .and_then(|pack| pack.get_texture(&path))
                        .ok_or(INVALID)?;
                    self.texture(&mut batch, TextureKey::Block(path), true, || {
                        let frame = texture.first_frame();
                        Ok((frame.width, frame.height, frame.pixels))
                    })?
                }
                Some(TextureKey::Still(liquid)) => {
                    tagged.liquid = Some(liquid);
                    let path = match liquid {
                        Liquid::Water => "block/water_still",
                        Liquid::Lava => "block/lava_still",
                    };
                    if let Some(texture) = pack.and_then(|pack| pack.get_texture(path)) {
                        self.texture(&mut batch, TextureKey::Still(liquid), true, || {
                            Ok(still_frame(texture))
                        })?
                    } else {
                        let Some(region) = crate::meshing::atlas::missing_region(&mesh.atlas)
                        else {
                            continue;
                        };
                        for uv in &mut tagged.layer.uvs {
                            *uv = region.transform_uv(uv[0].min(1.0), uv[1].min(1.0));
                        }
                        0
                    }
                }
            };
            append_layer(&mut batch, tagged, texture_index, cap.alpha_mode, true)?;
        }
        batch.info.texture_count = count(self.textures.len() + 1)?;
        Ok(batch)
    }
}

/// The frame an animated texture starts on. Frame sizes follow Minecraft, and frames count
/// row by row. Sizes or indices outside the sheet fall back to a square or the first frame.
fn still_frame(texture: &TextureData) -> (u32, u32, Vec<u8>) {
    let (sheet_width, sheet_height) = (texture.width, texture.height);
    let square = sheet_width.min(sheet_height);
    let meta = texture.animation.as_ref();
    let (width, height) = match meta.map_or((None, None), |m| (m.frame_width, m.frame_height)) {
        (None, None) => (square, square),
        (width, height) => (width.unwrap_or(sheet_width), height.unwrap_or(sheet_height)),
    };
    let fits = (1..=sheet_width).contains(&width) && (1..=sheet_height).contains(&height);
    let (width, height) = if fits {
        (width, height)
    } else {
        (square, square)
    };
    let columns = sheet_width / width;
    let first = meta
        .and_then(|meta| meta.frames.as_ref()?.first())
        .map_or(0, |frame| frame.index);
    let first = if first < columns * (sheet_height / height) {
        first
    } else {
        0
    };
    let left = (first % columns * width) as usize * 4;
    let top = (first / columns * height) as usize;
    let row = width as usize * 4;
    let mut pixels = Vec::with_capacity(row * height as usize);
    for line in texture
        .pixels
        .chunks_exact(sheet_width as usize * 4)
        .skip(top)
        .take(height as usize)
    {
        pixels.extend_from_slice(&line[left..left + row]);
    }
    (width, height, pixels)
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

    fn add_box(&mut self, (min, max): ([f32; 3], [f32; 3])) {
        for axis in 0..3 {
            self.min[axis] = self.min[axis].min(min[axis]);
            self.max[axis] = self.max[axis].max(max[axis]);
        }
    }

    /// Geometry bounds, or the origin when nothing was added.
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        if self.min[0] > self.max[0] {
            ([0.0; 3], [0.0; 3])
        } else {
            (self.min, self.max)
        }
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

/// The UNORM16 positions of the box around a batch.
pub(crate) struct Quantizer {
    origin: [f32; 3],
    extent: [f32; 3],
    scale: [f32; 3],
}

impl Quantizer {
    pub(crate) fn new(origin: [f32; 3], extent: [f32; 3]) -> Self {
        Self {
            origin,
            extent,
            scale: extent.map(|extent| if extent > 0.0 { 1.0 / extent } else { 0.0 }),
        }
    }

    #[inline]
    pub(crate) fn encode(&self, axis: usize, position: f32) -> [u8; 2] {
        let delta = position - self.origin[axis];
        let scale = self.scale[axis];
        let normalized = if scale.is_finite() {
            delta * scale
        } else {
            delta / self.extent[axis]
        };
        ((normalized.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes()
    }
}

/// Appends what follows the position of a vertex.
pub(crate) fn write_surface(
    layer: &MeshLayer,
    attributes: Option<&Attributes>,
    vertex: usize,
    bytes: &mut Vec<u8>,
) -> Result<(), String> {
    for uv in layer.uvs[vertex] {
        if !uv.is_finite() {
            return Err(INVALID.into());
        }
        bytes.extend_from_slice(&uv.to_le_bytes());
    }
    for normal in layer.normals[vertex] {
        if !normal.is_finite() {
            return Err(INVALID.into());
        }
        bytes.push((normal.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
    }
    bytes.push(0);
    for color in layer.colors[vertex] {
        if !color.is_finite() {
            return Err(INVALID.into());
        }
        bytes.push((color.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    if let Some(attributes) = attributes {
        attributes.write(vertex, bytes);
    }
    Ok(())
}

fn append_layer(
    batch: &mut MeshBatch,
    tagged: TaggedLayer,
    texture_index: u32,
    alpha_mode: u32,
    cap: bool,
) -> Result<(), String> {
    let TaggedLayer {
        layer,
        attributes,
        class,
        cut_side,
        cut_group,
        liquid,
    } = tagged;
    if layer.indices.is_empty() {
        return Ok(());
    }
    if cap {
        let part = batch.parts.len();
        for (quad, corners) in layer.positions.as_chunks::<4>().0.iter().enumerate() {
            let layer = (corners[0][1] - 0.5).round() as i32;
            if let Some(last) = batch.caps.last_mut()
                && last.part == part
                && last.layer == layer
            {
                last.index_count += 6;
            } else {
                batch.caps.push(CapRange {
                    part,
                    layer,
                    first_index: count(quad * 6)?,
                    index_count: 6,
                });
            }
        }
    }
    let vertex_offset = batch.geometry.len();
    let mut min = layer.positions.first().copied().unwrap_or_default();
    let mut max = min;
    let quantizer = Quantizer::new(batch.origin, batch.extent);
    for i in 0..layer.positions.len() {
        for (axis, position) in layer.positions[i].iter().enumerate() {
            min[axis] = min[axis].min(*position);
            max[axis] = max[axis].max(*position);
        }
        if batch.vertex_stride != WIDE_VERTEX_STRIDE as u32 {
            for (axis, position) in layer.positions[i].into_iter().enumerate() {
                let encoded = quantizer.encode(axis, position);
                batch.geometry.extend_from_slice(&encoded);
            }
            batch.geometry.extend_from_slice(&0u16.to_le_bytes());
        } else {
            for position in layer.positions[i] {
                batch.geometry.extend_from_slice(&position.to_le_bytes());
            }
        }
        write_surface(&layer, attributes.as_ref(), i, &mut batch.geometry)?;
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
        liquid,
        cap,
        class,
        min,
        max,
    });
    Ok(())
}

#[cfg(test)]
mod tests;
