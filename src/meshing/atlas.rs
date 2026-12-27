//! Discover shared atlas tiles through the mesher's public APIs.

use crate::Texture;
use schematic_mesher::atlas::{AtlasRegion, TextureAtlas};
use schematic_mesher::mesher::element::MeshBuilder;
use schematic_mesher::resource_pack::TextureData;
use schematic_mesher::{BlockPosition, InputBlock, MesherConfig, ResourcePack};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Texture keys for these states include world position, so they require
/// discovery at each actual position rather than one palette representative.
pub(super) fn position_dependent(block: &InputBlock) -> bool {
    block.properties.contains_key("inventory")
}

/// The mesher's canonical missing-texture key. Never infer it from a name scan.
pub(crate) const MISSING_TILE: &str = "__missing__";

pub(crate) fn missing_region(atlas: &TextureAtlas) -> Option<&AtlasRegion> {
    atlas.regions.get(MISSING_TILE)
}

/// The input contains unique static states and actual dynamic/entity positions.
/// Only one representative's geometry and temporary atlas are alive at a time;
/// retained storage consists of unique tiles followed by the final shared atlas.
pub(crate) fn build<'a>(
    pack: &ResourcePack,
    config: &MesherConfig,
    blocks: impl Iterator<Item = (BlockPosition, &'a InputBlock)>,
) -> Result<TextureAtlas, String> {
    let mut tiles = TileSet::new(pack, config)?;
    let mut boards = false;
    for (pos, block) in blocks {
        if !config.include_air && block.is_air() {
            continue;
        }
        boards |= tiles.add(pack, pos, block)?;
    }
    if boards {
        tiles.add_font(pack);
    }
    tiles.pack(config.atlas_max_size)
}

/// Discovery must not duplicate a potentially large prebuilt atlas.
fn discovery_config(config: &MesherConfig) -> MesherConfig {
    MesherConfig {
        cull_hidden_faces: false,
        cull_occluded_blocks: false,
        ambient_occlusion: false,
        greedy_meshing: false,
        enable_block_light: false,
        enable_sky_light: false,
        pre_built_atlas: None,
        atlas_max_size: config.atlas_max_size,
        atlas_padding: config.atlas_padding,
        include_air: config.include_air,
        tint_provider: config.tint_provider.clone(),
        ao_intensity: config.ao_intensity,
        sky_light_level: config.sky_light_level,
        enable_particles: config.enable_particles,
    }
}

/// The tiles one shared atlas needs, discovered one representative at a time.
///
/// A tile is keyed by its texture path, so repeated discovery costs a lookup
/// rather than a second copy. Callers that build a pack-wide atlas keep one
/// set across every state and pack it once.
pub(crate) struct TileSet {
    discovery: MesherConfig,
    padding: u32,
    max_size: u32,
    tiles: Vec<(String, TextureData)>,
    discovered: HashSet<String>,
    /// Texture references a model produced that have no tile. They alias the
    /// missing-texture sentinel so a prebuilt atlas is never repacked.
    missing: HashSet<String>,
    /// Texture paths added only to make the atlas exhaustive.
    extras: HashSet<String>,
}

impl TileSet {
    /// Start with the mesher's canonical missing-texture sentinel, which
    /// differs from `TextureData::placeholder()` and is required for empty
    /// inputs.
    pub(crate) fn new(pack: &ResourcePack, config: &MesherConfig) -> Result<Self, String> {
        let discovery = discovery_config(config);
        let (_, _, _, missing, _, _) = MeshBuilder::new(pack, &discovery, None, None, None)
            .build(None)
            .map_err(|error| error.to_string())?;
        let mut tiles = Vec::new();
        let mut discovered = HashSet::new();
        collect_tiles(missing, &mut tiles, &mut discovered)?;
        Ok(Self {
            discovery,
            padding: config.atlas_padding,
            max_size: config.atlas_max_size,
            tiles,
            discovered,
            missing: HashSet::new(),
            extras: HashSet::new(),
        })
    }

    /// Add the tiles one representative position of `block` needs. Returns
    /// whether the block carries board text, whose glyphs need the font tile.
    pub(crate) fn add(
        &mut self,
        pack: &ResourcePack,
        pos: BlockPosition,
        block: &InputBlock,
    ) -> Result<bool, String> {
        // Board text composites into a whole board tile. Discovery keeps the
        // plain board instead, and the font tile carries the characters.
        let plain = super::sign_board::strip(block);
        let block = plain.as_ref().unwrap_or(block);
        let mut representative = MeshBuilder::new(pack, &self.discovery, None, None, None);
        representative
            .add_block(pos, block)
            .map_err(|error| error.to_string())?;

        let refs: Vec<String> = representative.texture_refs().iter().cloned().collect();
        let mut needs_local_atlas = false;
        for path in &refs {
            if self.discovered.contains(path) {
                continue;
            }
            // Synthetic `_` keys must use generated textures rather than
            // resource-pack entries with the same name.
            if !path.starts_with('_')
                && let Some(texture) = pack.get_texture(path)
            {
                self.tiles.push((path.clone(), texture.first_frame()));
                self.discovered.insert(path.clone());
                continue;
            }
            needs_local_atlas = true;
        }
        if needs_local_atlas {
            // Dynamic textures are private, but their pixels and regions are
            // public. Destructuring drops discarded geometry immediately.
            let (_, _, _, local, _, _) = representative
                .build(None)
                .map_err(|error| error.to_string())?;
            collect_tiles(local, &mut self.tiles, &mut self.discovered)?;
        }
        for path in refs {
            if !self.discovered.contains(&path) {
                self.missing.insert(path);
            }
        }
        Ok(plain.is_some())
    }

    /// Add one resource-pack texture by path.
    pub(crate) fn add_extra_texture(&mut self, pack: &ResourcePack, path: &str) {
        if self.discovered.contains(path) {
            return;
        }
        if let Some(texture) = pack.get_texture(path) {
            self.tiles.push((path.to_owned(), texture.first_frame()));
            self.discovered.insert(path.to_owned());
            self.extras.insert(path.to_owned());
        }
    }

    /// Keep the atlas within `max_size` by dropping exhaustive filler tiles.
    /// Model-discovered tiles, the font and the missing sentinel always stay.
    pub(crate) fn fit(&mut self, max_size: u32) {
        let padding = u64::from(self.padding) * 2;
        let area: u64 = self
            .tiles
            .iter()
            .map(|(_, texture)| {
                (u64::from(texture.width) + padding) * (u64::from(texture.height) + padding)
            })
            .sum();
        if area > u64::from(max_size) * u64::from(max_size) {
            self.tiles.retain(|(path, _)| !self.extras.contains(path));
        }
    }

    /// Include the sign font page so signs decoded later can draw text.
    pub(crate) fn add_font(&mut self, pack: &ResourcePack) {
        if self.discovered.contains(super::sign_board::FONT_TILE) {
            return;
        }
        if let Some(texture) = pack.get_texture("font/ascii") {
            let font = texture.first_frame();
            let padding = self.padding * 2;
            if font.width.saturating_add(padding) > self.max_size
                || font.height.saturating_add(padding) > self.max_size
            {
                return;
            }
            self.tiles
                .push((super::sign_board::FONT_TILE.to_owned(), font));
            self.discovered
                .insert(super::sign_board::FONT_TILE.to_owned());
        }
    }

    /// Pack the discovered tiles once. Placement is deterministic.
    pub(crate) fn pack(self, max_size: u32) -> Result<TextureAtlas, String> {
        let Self {
            tiles,
            missing,
            padding,
            ..
        } = self;
        let mut atlas = pack_tiles(tiles, max_size, padding)?;
        if let Some(sentinel) = missing_region(&atlas).copied() {
            for key in missing {
                if !atlas.regions.contains_key(&key) {
                    atlas.regions.insert(key, sentinel.clone());
                }
            }
        }
        // Model references appear both namespaced and stripped; make either
        // spelling address the same tile.
        let aliases: Vec<(String, AtlasRegion)> = atlas
            .regions
            .iter()
            .filter_map(|(key, region)| {
                key.strip_prefix("minecraft:")
                    .map(|stripped| (stripped.to_owned(), region.clone()))
            })
            .collect();
        for (key, region) in aliases {
            atlas.regions.entry(key).or_insert(region);
        }
        Ok(atlas)
    }
}

fn collect_tiles(
    local: TextureAtlas,
    tiles: &mut Vec<(String, TextureData)>,
    discovered: &mut HashSet<String>,
) -> Result<(), String> {
    for (path, region) in &local.regions {
        if !discovered.contains(path) {
            tiles.push((path.clone(), extract_tile(&local, region)?));
            discovered.insert(path.clone());
        }
    }
    Ok(())
}

/// Pack tiles into a deterministic power-of-two atlas. Placement is by height
/// and then key, independent of discovery order.
///
/// The first candidate size covers the padded tile area, then grows until it
/// holds the widest and tallest tiles. The mesher's own builder places a tile
/// wider than its atlas past the texture edge, which leaves a region outside
/// `0..1` for clamped sampling to clip.
pub(crate) fn pack_tiles(
    mut tiles: Vec<(String, TextureData)>,
    max_size: u32,
    padding: u32,
) -> Result<TextureAtlas, String> {
    if tiles.is_empty() {
        return Ok(TextureAtlas::empty());
    }
    tiles.sort_unstable_by(|a, b| b.1.height.cmp(&a.1.height).then_with(|| a.0.cmp(&b.0)));
    let padded = |texture: &TextureData| {
        (
            u64::from(texture.width) + u64::from(padding) * 2,
            u64::from(texture.height) + u64::from(padding) * 2,
        )
    };
    let mut area = 0u64;
    let mut widest = 1u64;
    for (_, texture) in &tiles {
        let (width, height) = padded(texture);
        area = area.saturating_add(width.saturating_mul(height));
        widest = widest.max(width.max(height));
    }
    let min_size = (area as f64).sqrt().ceil() as u64;
    let maximum = u64::from(max_size);
    let mut size = 64u64;
    while size < min_size && size < maximum {
        size *= 2;
    }
    while size < widest && size < maximum {
        size *= 2;
    }
    loop {
        if size > maximum {
            return Err(format!(
                "Atlas building error: Failed to pack {} textures into {max_size}x{max_size} atlas",
                tiles.len()
            ));
        }
        if let Some(atlas) = try_pack(&tiles, size as u32, padding) {
            return Ok(atlas);
        }
        size *= 2;
    }
}

fn try_pack(tiles: &[(String, TextureData)], size: u32, padding: u32) -> Option<TextureAtlas> {
    let length = usize::try_from(u64::from(size) * u64::from(size) * 4).ok()?;
    let mut pixels = vec![0u8; length];
    let mut regions = HashMap::new();
    let (mut cursor_x, mut cursor_y, mut row_height) = (0u32, 0u32, 0u32);
    for (path, texture) in tiles {
        let width = texture.width.checked_add(padding.checked_mul(2)?)?;
        let height = texture.height.checked_add(padding.checked_mul(2)?)?;
        if width > size || height > size {
            return None;
        }
        if width > size - cursor_x {
            cursor_x = 0;
            cursor_y = cursor_y.checked_add(row_height)?;
            row_height = 0;
        }
        if height > size - cursor_y {
            return None;
        }
        write_tile(
            &mut pixels,
            size,
            [cursor_x, cursor_y],
            [texture.width, texture.height],
            padding,
            |x, y| {
                let source = (y as usize * texture.width as usize + x as usize) * 4;
                texture.pixels.get(source..source + 4)
            },
        );
        let left = cursor_x + padding;
        let top = cursor_y + padding;
        let extent = size as f32;
        regions.insert(
            path.clone(),
            AtlasRegion {
                u_min: left as f32 / extent,
                v_min: top as f32 / extent,
                u_max: (left + texture.width) as f32 / extent,
                v_max: (top + texture.height) as f32 / extent,
            },
        );
        cursor_x += width;
        row_height = row_height.max(height);
    }
    Some(TextureAtlas {
        width: size,
        height: size,
        pixels,
        regions,
    })
}

/// Write a tile of `size` and its padding into an atlas `stride` pixels wide.
/// `corner` is the top left of the padded rectangle, which must fit the atlas.
///
/// Padding repeats the edge pixel, so bilinear sampling cannot bleed a
/// neighboring tile into this one. A pixel `texel` lacks is left as it was.
fn write_tile<'a>(
    pixels: &mut [u8],
    stride: u32,
    corner: [u32; 2],
    size: [u32; 2],
    padding: u32,
    texel: impl Fn(u32, u32) -> Option<&'a [u8]>,
) {
    for row in 0..size[1] + padding * 2 {
        let y = row.saturating_sub(padding).min(size[1].saturating_sub(1));
        for column in 0..size[0] + padding * 2 {
            let x = column
                .saturating_sub(padding)
                .min(size[0].saturating_sub(1));
            if let Some(pixel) = texel(x, y) {
                let destination = ((corner[1] + row) as usize * stride as usize
                    + (corner[0] + column) as usize)
                    * 4;
                pixels[destination..destination + 4].copy_from_slice(pixel);
            }
        }
    }
}

/// Normal and specular atlases that line up texel for texel with the shared
/// block atlas. The pixels are linear data rather than sRGB colors.
///
/// Tiles without a map hold a flat normal or an all-zero specular value. A
/// kind is `None` when no tile of the block atlas has a map of that kind.
pub struct MaterialMaps {
    pub normal: Option<Texture>,
    pub specular: Option<Texture>,
}

const NORMAL_SUFFIX: &str = "_n";
const SPECULAR_SUFFIX: &str = "_s";
const FLAT_NORMAL: [u8; 4] = [128, 128, 255, 255];
const FLAT_SPECULAR: [u8; 4] = [0; 4];

fn bare(path: &str) -> &str {
    path.strip_prefix("minecraft:").unwrap_or(path)
}

fn material_base(path: &str) -> Option<&str> {
    path.strip_suffix(NORMAL_SUFFIX)
        .or_else(|| path.strip_suffix(SPECULAR_SUFFIX))
}

/// An explicit model reference takes precedence over the suffix convention.
/// Scan declarations and literal face paths, not just the models selected by
/// representative states: weighted variants and multipart cases can differ.
fn suffix_colors(pack: &ResourcePack) -> HashSet<&str> {
    let mut colors = HashSet::new();
    for model in pack.models.values().flat_map(|models| models.values()) {
        let faces = model
            .elements
            .iter()
            .flat_map(|element| element.faces.values())
            .map(|face| &face.texture);
        for path in model.textures.values().chain(faces) {
            let path = bare(path);
            if !path.starts_with('#') && material_base(path).is_some() {
                colors.insert(path);
            }
        }
    }
    colors
}

/// Filter the exhaustive region pass only. Discovery still adds all the tiles
/// the mesher actually uses, including generated textures.
pub(crate) fn shader_color_filter(pack: &ResourcePack) -> impl Fn(&str) -> bool {
    let colors = suffix_colors(pack);
    move |path| {
        material_base(path)
            .is_none_or(|base| colors.contains(path) || pack.get_texture(base).is_none())
    }
}

/// `ResourcePackSource` in nucleation 0.22 aliases the color, but not its
/// companions. Keep the same source order after trying the exact map name.
fn material_aliases(path: &str) -> &[&str] {
    match path {
        "entity/armorstand/wood" => &["entity/armorstand/armorstand"],
        "entity/minecart" => &["entity/minecart/minecart"],
        "entity/pig/temperate_pig" => &["entity/pig/pig_temperate", "entity/pig/pig"],
        "entity/cow/temperate_cow" => &["entity/cow/cow_temperate", "entity/cow/cow"],
        "entity/chicken/temperate_chicken" => {
            &["entity/chicken/chicken_temperate", "entity/chicken/chicken"]
        }
        "entity/cat/tabby" => &["entity/cat/cat_tabby"],
        "entity/bat" => &["entity/bat/bat"],
        "entity/blaze" => &["entity/blaze/blaze"],
        _ => &[],
    }
}

/// Build the maps matching `atlas`, whose own pixels are not needed.
pub(crate) fn material_maps(pack: &ResourcePack, atlas: &TextureAtlas) -> MaterialMaps {
    // Regions are whole pixels, and the atlas side is a power of two, so these
    // products are exact.
    let corner = |region: &AtlasRegion| {
        [
            (region.u_min * atlas.width as f32) as u32,
            (region.v_min * atlas.height as f32) as u32,
        ]
    };
    let sentinel = missing_region(atlas).map(corner);
    let mut padding = atlas.width;
    let mut tiles = Vec::with_capacity(atlas.regions.len());
    for (path, region) in &atlas.regions {
        let path = bare(path);
        let [left, top] = corner(region);
        // The leftmost tile is inset by exactly the atlas padding.
        padding = padding.min(left);
        if path.starts_with('_') || Some([left, top]) == sentinel {
            continue;
        }
        let width = (region.u_max * atlas.width as f32) as u32 - left;
        let height = (region.v_max * atlas.height as f32) as u32 - top;
        // Malformed animation metadata can leave an empty first frame.
        // Padding still visits texels, for which resampling is undefined.
        if width != 0 && height != 0 {
            tiles.push(([left, top, width, height], path));
        }
    }

    // Several names can share a rectangle. Try every direct name before
    // fallbacks, breaking ties by name, independently for each channel.
    tiles.sort_unstable();
    tiles.dedup();
    let mut key = String::new();
    let mut colors = None;
    let mut normal = None;
    let mut specular = None;
    for tile in tiles.chunk_by(|a, b| a.0 == b.0) {
        let [left, top, width, height] = tile[0].0;
        for (suffix, flat, pixels) in [
            (NORMAL_SUFFIX, FLAT_NORMAL, &mut normal),
            (SPECULAR_SUFFIX, FLAT_SPECULAR, &mut specular),
        ] {
            let names = tile.iter().map(|&(_, path)| path);
            let aliases = names.clone().flat_map(material_aliases).copied();
            let Some(map) = names.chain(aliases).find_map(|base| {
                key.clear();
                key.push_str(base);
                key.push_str(suffix);
                let map = pack.get_texture(&key)?;
                let colors = colors.get_or_insert_with(|| suffix_colors(pack));
                (!colors.contains(key.as_str())).then_some(map)
            }) else {
                continue;
            };
            let map = if map.is_animated {
                Cow::Owned(map.first_frame())
            } else {
                Cow::Borrowed(map)
            };
            let pixels: &mut Vec<u8> = pixels
                .get_or_insert_with(|| flat.repeat(atlas.width as usize * atlas.height as usize));
            // Nearest neighbour at texel centres; the identity for equal sizes.
            let nearest = |position: u32, from: u32, to: u32| {
                (position as usize * 2 + 1) * from as usize / (to as usize * 2)
            };
            write_tile(
                pixels,
                atlas.width,
                [left - padding, top - padding],
                [width, height],
                padding,
                |x, y| {
                    let source = (nearest(y, map.height, height) * map.width as usize
                        + nearest(x, map.width, width))
                        * 4;
                    map.pixels.get(source..source + 4)
                },
            );
        }
    }
    let texture = |pixels| Texture {
        index: 0,
        pixels,
        width: atlas.width,
        height: atlas.height,
        repeat: false,
    };
    MaterialMaps {
        normal: normal.map(texture),
        specular: specular.map(texture),
    }
}

fn extract_tile(atlas: &TextureAtlas, region: &AtlasRegion) -> Result<TextureData, String> {
    // Regions delimit the unpadded integer pixel rectangle without a half-texel
    // inset. Power-of-two atlas dimensions make these normalized boundaries exact;
    // global packing regenerates edge-clamped padding from the interior pixels.
    let edge = |uv: f32, extent: u32| -> Result<u32, String> {
        let pixel = uv * extent as f32;
        if !pixel.is_finite() || pixel < 0.0 || pixel.fract() != 0.0 {
            return Err("Mesher returned a nonintegral atlas region".into());
        }
        // The mesher's builder packs a tile wider than its atlas flush left and
        // reports the right edge past the texture, so the tile loses that edge.
        Ok((pixel as u32).min(extent))
    };
    let x = edge(region.u_min, atlas.width)?;
    let y = edge(region.v_min, atlas.height)?;
    let right = edge(region.u_max, atlas.width)?;
    let bottom = edge(region.v_max, atlas.height)?;
    if right <= x || bottom <= y {
        return Err("Mesher returned an empty atlas region".into());
    }
    let width = right - x;
    let height = bottom - y;
    let stride = atlas.width as usize * 4;
    let row_bytes = width as usize * 4;
    let mut pixels = Vec::with_capacity(row_bytes * height as usize);
    for row in y..bottom {
        let start = row as usize * stride + x as usize * 4;
        let source = atlas
            .pixels
            .get(start..start + row_bytes)
            .ok_or("Mesher returned truncated atlas pixels")?;
        pixels.extend_from_slice(source);
    }
    Ok(TextureData::new(width, height, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Red and green hold the pixel's own column and row.
    fn coordinates(side: u8, blue: u8) -> TextureData {
        let pixels = (0..side)
            .flat_map(|y| (0..side).flat_map(move |x| [x, y, blue, 255]))
            .collect();
        TextureData::new(side.into(), side.into(), pixels)
    }

    /// The pixel at an offset from the tile's top left; padding is negative.
    fn pixel(texture: &Texture, region: &AtlasRegion, x: i32, y: i32) -> [u8; 4] {
        let column = (region.u_min * texture.width as f32) as i32 + x;
        let row = (region.v_min * texture.height as f32) as i32 + y;
        let offset = (row as usize * texture.width as usize + column as usize) * 4;
        texture.pixels[offset..offset + 4].try_into().unwrap()
    }

    #[test]
    fn material_maps_fill_the_padded_tile_and_leave_others_flat() {
        let mut pack = ResourcePack::new();
        pack.add_texture("minecraft", "block/stone", coordinates(16, 0));
        pack.add_texture("minecraft", "block/stone_n", coordinates(16, 1));
        pack.add_texture("minecraft", "block/stone_s", coordinates(16, 2));
        pack.add_texture("minecraft", "block/dirt", coordinates(16, 0));
        let tiles = ["block/dirt", "block/stone"]
            .map(|path| (path.to_owned(), coordinates(16, 0)))
            .to_vec();
        let atlas = pack_tiles(tiles, 256, 2).unwrap();
        let maps = material_maps(&pack, &atlas);
        for (texture, blue, flat) in [
            (maps.normal.unwrap(), 1, [128u8, 128, 255, 255]),
            (maps.specular.unwrap(), 2, [0, 0, 0, 0]),
        ] {
            assert_eq!((texture.width, texture.height), (atlas.width, atlas.height));
            let stone = atlas.get_region("block/stone").unwrap();
            let dirt = atlas.get_region("block/dirt").unwrap();
            for y in -2i32..18 {
                for x in -2i32..18 {
                    let expected = [x.clamp(0, 15) as u8, y.clamp(0, 15) as u8, blue, 255];
                    assert_eq!(pixel(&texture, stone, x, y), expected, "stone {x},{y}");
                    assert_eq!(pixel(&texture, dirt, x, y), flat, "dirt {x},{y}");
                }
            }
        }
    }

    #[test]
    fn a_larger_material_map_is_resampled_to_its_tile() {
        let mut pack = ResourcePack::new();
        pack.add_texture("minecraft", "block/stone", coordinates(16, 0));
        pack.add_texture("minecraft", "block/stone_n", coordinates(32, 1));
        let atlas = pack_tiles(vec![("block/stone".into(), coordinates(16, 0))], 256, 1).unwrap();
        let maps = material_maps(&pack, &atlas);
        assert!(maps.specular.is_none());
        let normal = maps.normal.unwrap();
        let region = atlas.get_region("block/stone").unwrap();
        for y in 0..16 {
            for x in 0..16 {
                let [red, green, blue, _] = pixel(&normal, region, x, y);
                assert_eq!(
                    [i32::from(red) / 2, i32::from(green) / 2, blue.into()],
                    [x, y, 1],
                    "each texel comes from the 2x2 block it covers"
                );
            }
        }
    }

    #[test]
    fn a_pack_without_material_maps_has_no_material_atlases() {
        let mut pack = ResourcePack::new();
        pack.add_texture("minecraft", "block/stone", coordinates(16, 0));
        let atlas = pack_tiles(vec![("block/stone".into(), coordinates(16, 0))], 256, 1).unwrap();
        let maps = material_maps(&pack, &atlas);
        assert!(maps.normal.is_none());
        assert!(maps.specular.is_none());
    }

    #[test]
    fn renamed_entity_maps_follow_the_pack_source_unless_overridden() {
        let mut raw = ResourcePack::new();
        for (path, blue) in [
            ("entity/cow/cow_temperate", 0),
            ("entity/cow/cow_temperate_n", 1),
            ("entity/cow/cow_n", 2),
            ("entity/cow/cow_temperate_s", 3),
            ("entity/cow/temperate_cow_s", 4),
            ("entity/chicken/chicken", 0),
            ("entity/chicken/chicken_s", 5),
        ] {
            raw.add_texture("minecraft", path, coordinates(16, blue));
        }
        let pack = nucleation::meshing::ResourcePackSource::from_resource_pack(raw);
        let cow = "minecraft:entity/cow/temperate_cow";
        let chicken = "entity/chicken/temperate_chicken";
        let tiles = [cow, chicken]
            .into_iter()
            .map(|path| {
                let color = pack.pack().get_texture(path).unwrap().first_frame();
                (path.to_owned(), color)
            })
            .collect();
        let atlas = pack_tiles(tiles, 64, 1).unwrap();
        let maps = material_maps(pack.pack(), &atlas);
        let cow = atlas.get_region(cow).unwrap();
        let chicken = atlas.get_region(chicken).unwrap();
        let normal = maps.normal.unwrap();
        let specular = maps.specular.unwrap();
        assert_eq!(pixel(&normal, cow, 3, 7), [3, 7, 1, 255]);
        assert_eq!(pixel(&specular, cow, 3, 7), [3, 7, 4, 255]);
        assert_eq!(pixel(&specular, chicken, 3, 7), [3, 7, 5, 255]);
    }

    #[test]
    fn shared_tiles_choose_each_map_by_direct_name_then_lexical_order() {
        let mut pack = ResourcePack::new();
        for (path, blue) in [
            ("entity/cow/cow_temperate_n", 1),
            ("particle/z_n", 2),
            ("particle/a_s", 3),
            ("particle/b_s", 4),
        ] {
            pack.add_texture("minecraft", path, coordinates(16, blue));
        }
        let cow = "entity/cow/temperate_cow";
        let mut atlas = pack_tiles(vec![(cow.into(), coordinates(16, 0))], 64, 1).unwrap();
        let tile = *atlas.get_region(cow).unwrap();
        for alias in ["particle/b", "particle/z", "particle/a"] {
            atlas.regions.insert(alias.into(), tile);
        }
        let maps = material_maps(&pack, &atlas);
        assert_eq!(pixel(&maps.normal.unwrap(), &tile, 5, 8), [5, 8, 2, 255]);
        assert_eq!(pixel(&maps.specular.unwrap(), &tile, 5, 8), [5, 8, 3, 255]);
    }

    #[test]
    fn synthetic_tiles_and_sentinel_aliases_ignore_matching_maps() {
        let mut pack = ResourcePack::new();
        pack.add_texture("minecraft", "_font/ascii_n", coordinates(16, 1));
        pack.add_texture("minecraft", "block/gone_n", coordinates(16, 1));
        let tiles = [MISSING_TILE, "_font/ascii"]
            .map(|path| (path.to_owned(), coordinates(16, 0)))
            .to_vec();
        let mut atlas = pack_tiles(tiles, 256, 1).unwrap();
        let sentinel = *missing_region(&atlas).unwrap();
        atlas.regions.insert("block/gone".into(), sentinel);
        assert!(material_maps(&pack, &atlas).normal.is_none());
    }

    #[test]
    fn the_missing_sentinel_is_the_exact_key() {
        let mut atlas = TextureAtlas {
            width: 16,
            height: 16,
            pixels: Vec::new(),
            regions: HashMap::new(),
        };
        let decoy = AtlasRegion {
            u_min: 0.0,
            v_min: 0.0,
            u_max: 0.5,
            v_max: 0.5,
        };
        atlas.regions.insert("looks_missing".into(), decoy);
        assert!(
            missing_region(&atlas).is_none(),
            "a key containing \"missing\" is not the sentinel"
        );
        let sentinel = AtlasRegion {
            u_min: 0.5,
            v_min: 0.5,
            u_max: 1.0,
            v_max: 1.0,
        };
        atlas.regions.insert(MISSING_TILE.into(), sentinel);
        let found = missing_region(&atlas).copied().expect("exact sentinel");
        assert_eq!(
            [found.u_min, found.v_min, found.u_max, found.v_max],
            [0.5, 0.5, 1.0, 1.0]
        );
    }

    #[test]
    fn repacking_preserves_rectangular_pixels_and_regenerates_padding() {
        let pixels: Vec<u8> = (0..24).collect();
        let source = pack_tiles(
            vec![("_dynamic".into(), TextureData::new(3, 2, pixels.clone()))],
            256,
            3,
        )
        .unwrap();
        let tile = extract_tile(&source, source.get_region("_dynamic").unwrap()).unwrap();
        assert_eq!((tile.width, tile.height), (3, 2));
        assert_eq!(tile.pixels, pixels);

        let target = pack_tiles(vec![("_dynamic".into(), tile)], 256, 1).unwrap();
        let region = target.get_region("_dynamic").unwrap();
        let x = (region.u_min * target.width as f32) as usize;
        let y = (region.v_min * target.height as f32) as usize;
        let offset = ((y - 1) * target.width as usize + x - 1) * 4;
        assert_eq!(&target.pixels[offset..offset + 4], &pixels[..4]);
        assert_eq!(extract_tile(&target, region).unwrap().pixels, pixels);
    }

    #[test]
    fn a_tile_wider_than_the_area_sized_atlas_keeps_a_valid_region() {
        // The padded area alone would pick a 256-pixel atlas for one 256-wide
        // tile, leaving its right edge outside the texture.
        let pixels: Vec<u8> = (0..256 * 128 * 4)
            .map(|index| (index % 251) as u8)
            .collect();
        let tile = TextureData::new(256, 128, pixels);
        let atlas = pack_tiles(vec![("_board".into(), tile)], 2048, 1).unwrap();
        assert!(atlas.width > 256, "atlas {}x{}", atlas.width, atlas.height);
        let region = atlas.get_region("_board").unwrap();
        assert!(region.u_max <= 1.0 && region.v_max <= 1.0);
        let extracted = extract_tile(&atlas, region).unwrap();
        assert_eq!((extracted.width, extracted.height), (256, 128));
    }

    #[test]
    fn shared_player_skin_survives_shared_atlas_and_chunk_builds() {
        let mut pack = ResourcePack::new();
        let pixels: Vec<u8> = (0..64 * 64 * 4).map(|index| (index % 251) as u8).collect();
        pack.add_texture(
            "minecraft",
            "entity/player/wide/steve",
            TextureData::new(64, 64, pixels.clone()),
        );
        let config = MesherConfig::default();
        let block = InputBlock::new("minecraft:player_head");
        let positions = [BlockPosition::new(-65, 2, 3), BlockPosition::new(128, 2, 3)];
        let atlas = build(
            &pack,
            &config,
            positions.into_iter().map(|pos| (pos, &block)),
        )
        .unwrap();
        assert!(atlas.contains(MISSING_TILE));
        let key = "_skin/pack/entity/player/wide/steve";
        for pos in positions {
            let region = atlas.get_region(key).unwrap();
            assert_eq!(extract_tile(&atlas, region).unwrap().pixels, pixels);
            let mut builder = MeshBuilder::new(&pack, &config, None, None, None);
            builder.add_block(pos, &block).unwrap();
            let (_, _, _, actual, _, _) = builder.build(Some(atlas.clone())).unwrap();
            assert_eq!((actual.width, actual.height), (atlas.width, atlas.height));
            assert_eq!(actual.pixels, atlas.pixels);
            for (path, expected) in &atlas.regions {
                let actual = actual.get_region(path).unwrap();
                assert_eq!(
                    [actual.u_min, actual.v_min, actual.u_max, actual.v_max],
                    [
                        expected.u_min,
                        expected.v_min,
                        expected.u_max,
                        expected.v_max
                    ]
                );
            }
        }
    }
}
