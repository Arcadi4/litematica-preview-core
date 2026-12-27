//! Renderer-neutral, independently owned upload batches.
use std::collections::{HashMap, hash_map::Entry};
use std::ops::Range;
use std::sync::Arc;

use nucleation::meshing::MeshLayer;
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::resource_pack::TextureData;
use schematic_mesher::{BoundingBox, ResourcePack, TextureAtlas};

use crate::shaded_caps::ShadedCaps;
use crate::shading::{PartClass, SHADER_VERTEX_STRIDE, ShaderLayer};
use crate::{PreviewInfo, meshing::font};

pub(crate) mod replay;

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
    pub(crate) cut_side: CutSide,
    pub(crate) cut_group: CutGroup,
    pub(crate) liquid: Option<Liquid>,
}

impl TaggedLayer {
    pub(crate) fn untagged(layer: MeshLayer) -> Self {
        Self {
            layer,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
            liquid: None,
        }
    }
}

/// One draw of a shaded mesh.
pub(crate) struct ShadedPart {
    pub(crate) layer: ShaderLayer,
    pub(crate) class: PartClass,
    pub(crate) cut_side: CutSide,
    pub(crate) cut_group: CutGroup,
    pub(crate) liquid: Option<Liquid>,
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

pub(crate) struct ClassicGeometry {
    pub(crate) opaque: MeshLayer,
    pub(crate) lava: MeshLayer,
    pub(crate) cutout: MeshLayer,
    pub(crate) transparent: Vec<TaggedLayer>,
    pub(crate) greedy_materials: Vec<PreparedMaterial>,
    pub(crate) caps: Vec<CapLayer>,
    pub(crate) atlas: TextureAtlas,
}

enum PreparedGeometry {
    Classic(ClassicGeometry),
    Shaded {
        /// In drawing order.
        parts: Vec<ShadedPart>,
        caps: Option<ShadedCaps>,
    },
}

pub(crate) struct PreparedMesh {
    geometry: PreparedGeometry,
    pub(crate) bounds: BoundingBox,
    pub(crate) chunk_coord: Option<(i32, i32, i32)>,
}

#[cfg(test)]
impl From<nucleation::meshing::MeshOutput> for PreparedMesh {
    fn from(output: nucleation::meshing::MeshOutput) -> Self {
        let geometry = ClassicGeometry {
            opaque: output.opaque,
            cutout: output.cutout,
            transparent: blend(output.transparent),
            greedy_materials: output
                .greedy_materials
                .into_iter()
                .map(Into::into)
                .collect(),
            ..ClassicGeometry::new(output.atlas)
        };
        let mut mesh = Self::classic(geometry, output.bounds);
        mesh.chunk_coord = output.chunk_coord;
        mesh
    }
}

impl PreparedMesh {
    pub(crate) fn classic(geometry: ClassicGeometry, bounds: BoundingBox) -> Self {
        Self {
            geometry: PreparedGeometry::Classic(geometry),
            bounds,
            chunk_coord: None,
        }
    }

    pub(crate) fn shaded(
        parts: Vec<ShadedPart>,
        caps: Option<ShadedCaps>,
        bounds: BoundingBox,
    ) -> Self {
        Self {
            geometry: PreparedGeometry::Shaded { parts, caps },
            bounds,
            chunk_coord: None,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        match &self.geometry {
            PreparedGeometry::Classic(mesh) => {
                mesh.caps.is_empty() && mesh.layers().next().is_none()
            }
            PreparedGeometry::Shaded { parts, caps } => {
                caps.is_none() && parts.iter().all(|part| part.layer.indices.is_empty())
            }
        }
    }

    /// Storage held before packing. The upload layout omits source attributes,
    /// unused capacity, material images and the per-mesh copy of the atlas map.
    pub(crate) fn retained_bytes(&self) -> usize {
        fn storage<T>(items: &Vec<T>) -> usize {
            items.capacity() * size_of::<T>()
        }

        fn layer(mesh: &MeshLayer) -> usize {
            storage(&mesh.positions)
                + storage(&mesh.normals)
                + storage(&mesh.uvs)
                + storage(&mesh.colors)
                + storage(&mesh.indices)
        }

        fn tagged(layers: &Vec<TaggedLayer>) -> usize {
            storage(layers) + layers.iter().map(|tag| layer(&tag.layer)).sum::<usize>()
        }

        let mut bytes = size_of::<Self>();
        match &self.geometry {
            PreparedGeometry::Classic(mesh) => {
                bytes += layer(&mesh.opaque) + layer(&mesh.lava) + layer(&mesh.cutout);
                bytes += tagged(&mesh.transparent) + storage(&mesh.greedy_materials);
                for material in &mesh.greedy_materials {
                    bytes += material.texture_path.capacity() + material.texture_png.capacity();
                    bytes += layer(&material.opaque) + tagged(&material.transparent);
                }
                bytes += storage(&mesh.caps);
                for cap in &mesh.caps {
                    bytes += layer(&cap.layer);
                    if let Some(TextureKey::Block(path)) = &cap.texture {
                        bytes += path.capacity();
                    }
                }
                let atlas = &mesh.atlas;
                // Allow for spare buckets and control bytes in the hash table.
                let entry = size_of::<(String, schematic_mesher::atlas::AtlasRegion)>();
                bytes += atlas.pixels.capacity() + atlas.regions.capacity() * 2 * entry;
                bytes += atlas.regions.keys().map(String::capacity).sum::<usize>();
            }
            PreparedGeometry::Shaded { parts, caps } => {
                bytes += storage(parts);
                for part in parts {
                    // ShaderLayer trims its vertices and still has float3 positions.
                    let vertex = size_of::<[f32; 3]>() + crate::shaded_caps::SURFACE_STRIDE;
                    bytes += part.layer.positions().len() * vertex + storage(&part.layer.indices);
                    bytes += part.page.as_ref().map_or(0, String::capacity);
                }
                if let Some(caps) = caps {
                    // byte_length counts used rows, models and faces, not growth slack.
                    bytes += 2 * caps.byte_length();
                }
            }
        }
        bytes
    }

    #[cfg(test)]
    pub(crate) fn as_classic(&self) -> &ClassicGeometry {
        let PreparedGeometry::Classic(geometry) = &self.geometry else {
            panic!("expected a classic mesh");
        };
        geometry
    }
}

impl ClassicGeometry {
    pub(crate) fn new(atlas: TextureAtlas) -> Self {
        Self {
            opaque: MeshLayer::new(),
            lava: MeshLayer::new(),
            cutout: MeshLayer::new(),
            transparent: Vec::new(),
            greedy_materials: Vec::new(),
            caps: Vec::new(),
            atlas,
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
        .filter(|((layer, _, _), _)| !layer.indices.is_empty())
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
        mesh: PreparedMesh,
        pack: Option<&ResourcePack>,
    ) -> Result<MeshBatch, String> {
        self.pack_checked(mesh, pack, &|| Ok(()))
    }

    /// Publish first-use textures only if packing and the final cancellation check succeed.
    pub(crate) fn pack_checked(
        &mut self,
        mesh: PreparedMesh,
        pack: Option<&ResourcePack>,
        current: &dyn Fn() -> Result<(), String>,
    ) -> Result<MeshBatch, String> {
        let mut stats = PackStats::new();
        // Caps contribute to the box and storage, not the ordinary draw counts.
        let (vertex_count, index_count, part_count) = match &mesh.geometry {
            PreparedGeometry::Classic(geometry) => {
                for (layer, _, _) in geometry.layers() {
                    stats.add_layer(layer)?;
                }
                let counts = stats.counts();
                for cap in &geometry.caps {
                    stats.add_layer(&cap.layer)?;
                }
                counts
            }
            PreparedGeometry::Shaded { parts, caps } => {
                for part in parts {
                    stats.add_geometry(part.layer.positions(), &part.layer.indices)?;
                }
                if let Some(caps) = caps {
                    stats.add_box(caps.bounds());
                }
                stats.counts()
            }
        };
        let (min, max) = stats.bounds();
        let extent: [f32; 3] = std::array::from_fn(|axis| max[axis] - min[axis]);
        if extent.iter().any(|value| !value.is_finite()) {
            return Err(INVALID.into());
        }
        // The pull API promises the fixed compact layout; the convenience
        // loader preserves wide unchunked geometry with float positions.
        let vertex_stride = if matches!(mesh.geometry, PreparedGeometry::Shaded { .. }) {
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
            shaded_caps: None,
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
        let published = self.textures.len();
        match mesh.geometry {
            PreparedGeometry::Classic(geometry) => self.pack_classic(&mut batch, geometry, pack),
            PreparedGeometry::Shaded { parts, caps } => {
                batch.shaded_caps = caps.map(|caps| caps.within(min, extent));
                self.pack_shaded(&mut batch, parts)
            }
        }
        .and_then(|()| {
            batch.info.texture_count = count(self.textures.len() + 1)?;
            current()
        })
        .inspect_err(|_| {
            // IDs start at one and grow consecutively. Only failed batches
            // that assigned new IDs need to scan the map.
            if self.textures.len() > published {
                self.textures
                    .retain(|_, index| *index as usize <= published);
            }
        })?;
        if !stats.is_empty()
            && let Some(atlas) = self.atlas.take_if(|atlas| !atlas.pixels.is_empty())
        {
            batch.textures.insert(0, atlas);
        }
        Ok(batch)
    }

    fn pack_classic(
        &mut self,
        batch: &mut MeshBatch,
        mut mesh: ClassicGeometry,
        pack: Option<&ResourcePack>,
    ) -> Result<(), String> {
        let mut lava = TaggedLayer::untagged(mesh.lava);
        lava.liquid = Some(Liquid::Lava);
        append_layer(batch, lava, 0, 0, false)?;
        append_layer(batch, TaggedLayer::untagged(mesh.opaque), 0, 0, false)?;
        append_layer(batch, TaggedLayer::untagged(mesh.cutout), 0, 1, false)?;
        for tagged in mesh.transparent {
            append_layer(batch, tagged, 0, 2, false)?;
        }
        mesh.greedy_materials
            .sort_unstable_by(|a, b| a.texture_path.cmp(&b.texture_path));
        for material in mesh.greedy_materials {
            if material.opaque.indices.is_empty() && material.transparent.is_empty() {
                continue;
            }
            let page = font::page(&material.texture_path);
            let texture_index = self.texture(
                batch,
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
                batch,
                TaggedLayer::untagged(material.opaque),
                texture_index,
                u32::from(page.is_some()),
                false,
            )?;
            for tagged in material.transparent {
                append_layer(batch, tagged, texture_index, 2, false)?;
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
                    self.texture(batch, TextureKey::Block(path), true, || {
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
                        self.texture(batch, TextureKey::Still(liquid), true, || {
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
            append_layer(batch, tagged, texture_index, cap.alpha_mode, true)?;
        }
        Ok(())
    }

    fn pack_shaded(&mut self, batch: &mut MeshBatch, parts: Vec<ShadedPart>) -> Result<(), String> {
        for part in parts {
            if part.layer.indices.is_empty() {
                continue;
            }
            let texture_index = match part.page {
                None => 0,
                Some(path) => {
                    let page = font::page(&path).ok_or(INVALID)?;
                    self.texture(batch, TextureKey::Block(path), false, || {
                        Ok((font::SIDE, font::SIDE, font::pixels(page)))
                    })?
                }
            };
            let draw = Draw {
                texture_index,
                alpha_mode: part.alpha_mode,
                cut_side: part.cut_side,
                cut_group: part.cut_group,
                liquid: part.liquid,
                class: part.class,
                cap: false,
            };
            append_geometry::<SHADER_VERTEX_STRIDE>(
                batch,
                part.layer.positions(),
                &part.layer.indices,
                draw,
                |i, bytes| {
                    bytes.copy_from_slice(part.layer.surface(i));
                    Ok(())
                },
            )?;
        }
        Ok(())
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

    fn counts(&self) -> (usize, usize, usize) {
        (self.vertex_count, self.index_count, self.part_count)
    }

    fn add_layer(&mut self, layer: &MeshLayer) -> Result<(), String> {
        let n = layer.positions.len();
        if !layer.indices.is_empty()
            && (layer.normals.len() != n || layer.uvs.len() != n || layer.colors.len() != n)
        {
            return Err(INVALID.into());
        }
        self.add_geometry(layer.positions.iter(), &layer.indices)
    }

    fn add_geometry<'a>(
        &mut self,
        positions: impl ExactSizeIterator<Item = &'a [f32; 3]>,
        indices: &[u32],
    ) -> Result<(), String> {
        if indices.is_empty() {
            return Ok(());
        }
        let n = positions.len();
        if n > i32::MAX as usize
            || indices.len() > i32::MAX as usize
            || indices.len() % 3 != 0
            || indices
                .iter()
                .copied()
                .max()
                .is_some_and(|i| i as usize >= n)
        {
            return Err(INVALID.into());
        }
        let mut min = self.min;
        let mut max = self.max;
        for position in positions {
            if !(position[0].is_finite() & position[1].is_finite() & position[2].is_finite()) {
                return Err(INVALID.into());
            }
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
        self.min = min;
        self.max = max;
        self.vertex_count = self.vertex_count.checked_add(n).ok_or(INVALID)?;
        self.index_count = self.index_count.checked_add(indices.len()).ok_or(INVALID)?;
        self.part_count += 1;
        self.geometry_length = self
            .geometry_length
            .checked_add(n.checked_mul(VERTEX_STRIDE).ok_or(INVALID)?)
            .and_then(|length| {
                indices
                    .len()
                    .checked_mul(index_size(n))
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

    fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
    }

    /// Geometry bounds, or the origin when nothing was added.
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        if self.is_empty() {
            ([0.0; 3], [0.0; 3])
        } else {
            (self.min, self.max)
        }
    }
}

fn count(value: usize) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| INVALID.to_owned())
}

fn index_size(vertices: usize) -> usize {
    if vertices <= 65_536 { 2 } else { 4 }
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
        // Float-to-unsigned casts saturate at both ends of the UNORM range.
        ((normalized * 65535.0).round() as u16).to_le_bytes()
    }
}

#[inline]
pub(crate) fn unorm8(value: f32) -> u8 {
    (value * 255.0).round() as u8
}

#[inline]
fn write_uv(bytes: &mut [u8; 16], uv: [f32; 2]) -> Result<(), String> {
    if !(uv[0].is_finite() & uv[1].is_finite()) {
        return Err(INVALID.into());
    }
    bytes[..4].copy_from_slice(&uv[0].to_le_bytes());
    bytes[4..8].copy_from_slice(&uv[1].to_le_bytes());
    Ok(())
}

/// UV, normal and color have the same representation in all three layouts.
#[inline]
pub(crate) fn encode_material(
    uv: [f32; 2],
    normal: [f32; 3],
    color: [f32; 4],
) -> Result<[u8; 16], String> {
    if !normal.into_iter().all(f32::is_finite) || !color.into_iter().all(f32::is_finite) {
        return Err(INVALID.into());
    }
    let mut bytes = [0; 16];
    write_uv(&mut bytes, uv)?;
    let normal = normal.map(|value| (value.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
    bytes[8..11].copy_from_slice(&normal);
    bytes[12..].copy_from_slice(&color.map(unorm8));
    Ok(bytes)
}

struct Draw {
    texture_index: u32,
    alpha_mode: u32,
    cut_side: CutSide,
    cut_group: CutGroup,
    liquid: Option<Liquid>,
    class: PartClass,
    cap: bool,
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
    let draw = Draw {
        texture_index,
        alpha_mode,
        cut_side,
        cut_group,
        liquid,
        class: PartClass::Terrain,
        cap,
    };
    // Adjacent corners often share a normal and tint, but not their UVs.
    let mut previous = None;
    let mut material = [0; 16];
    let surface = |i: usize, bytes: &mut [u8]| {
        let key = (layer.normals[i], layer.colors[i]);
        if previous == Some(key) {
            write_uv(&mut material, layer.uvs[i])?;
        } else {
            material = encode_material(layer.uvs[i], key.0, key.1)?;
            previous = Some(key);
        }
        bytes.copy_from_slice(&material);
        Ok(())
    };
    let positions = layer.positions.iter();
    if batch.vertex_stride == WIDE_VERTEX_STRIDE as u32 {
        append_geometry::<WIDE_VERTEX_STRIDE>(batch, positions, &layer.indices, draw, surface)
    } else {
        append_geometry::<VERTEX_STRIDE>(batch, positions, &layer.indices, draw, surface)
    }
}

fn append_geometry<'a, const STRIDE: usize>(
    batch: &mut MeshBatch,
    positions: impl ExactSizeIterator<Item = &'a [f32; 3]>,
    indices: &[u32],
    draw: Draw,
    mut surface: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    let vertex_count = positions.len();
    let vertex_offset = batch.geometry.len();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let quantizer = Quantizer::new(batch.origin, batch.extent);
    let mut bytes = [0; STRIDE];
    for (i, vertex) in positions.enumerate() {
        for (axis, position) in vertex.iter().enumerate() {
            min[axis] = min[axis].min(*position);
            max[axis] = max[axis].max(*position);
        }
        let attributes = if STRIDE == WIDE_VERTEX_STRIDE {
            for (axis, position) in vertex.iter().enumerate() {
                bytes[axis * 4..][..4].copy_from_slice(&position.to_le_bytes());
            }
            &mut bytes[12..]
        } else {
            for (axis, &position) in vertex.iter().enumerate() {
                bytes[axis * 2..][..2].copy_from_slice(&quantizer.encode(axis, position));
            }
            &mut bytes[8..]
        };
        surface(i, attributes)?;
        batch.geometry.extend_from_slice(&bytes);
    }
    let index_offset = batch.geometry.len();
    let index_size = index_size(vertex_count);
    if index_size == 2 {
        batch.geometry.extend(
            indices
                .iter()
                .flat_map(|&index| (index as u16).to_le_bytes()),
        );
    } else {
        batch
            .geometry
            .extend(indices.iter().flat_map(|index| index.to_le_bytes()));
    }
    batch.geometry.resize((batch.geometry.len() + 3) & !3, 0);
    batch.parts.push(MeshPart {
        vertex_offset,
        index_offset,
        vertex_count: count(vertex_count)?,
        index_count: count(indices.len())?,
        index_size: index_size as u32,
        alpha_mode: draw.alpha_mode,
        texture_index: draw.texture_index,
        cut_side: draw.cut_side,
        cut_group: draw.cut_group,
        liquid: draw.liquid,
        cap: draw.cap,
        class: draw.class,
        min,
        max,
    });
    Ok(())
}

#[cfg(test)]
mod tests;
