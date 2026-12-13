//! Embedded Mojangles and Unifont glyph sources for sign boards.
//!
//! Minecraft draws ASCII from the Mojangles page in the resource pack and the
//! remaining BMP characters from Unifont. A board only needs the characters it
//! actually contains, so Unifont pages are decoded on demand and the used
//! glyphs are copied into compact 256 square sheets instead of uploading every
//! page. Each sheet becomes a clamped texture; the shared block atlas never
//! carries Unicode pages.

use std::collections::{BTreeSet, HashMap};
use std::io::{Cursor, Read};
use std::sync::LazyLock;

use image::{ExtendedColorType, ImageEncoder, RgbaImage};
use schematic_mesher::mesh_output::GreedyMaterialOutput;
use schematic_mesher::resource_pack::TextureData;
use schematic_mesher::{InputBlock, MeshLayer};

/// Side of one generated glyph sheet.
const SHEET_SIDE: u32 = 256;
/// Side of one Unifont cell, in pixels.
const CELL_SIDE: u32 = 16;
/// Cells in one sheet.
const CELLS: usize = 16;
/// Glyphs in one sheet.
const GLYPHS_PER_SHEET: usize = CELLS * CELLS;

/// Mojangles ASCII page, used when the pack has no `font/ascii`.
static ASCII_PNG: &[u8] = include_bytes!("../../assets/font/ascii.png");
/// One advance byte per BMP code point.
static GLYPH_SIZES: &[u8] = include_bytes!("../../assets/font/glyph_sizes.bin");
/// The 222 Unifont BMP pages as decompressed-on-demand PNGs.
static UNIFONT_ZIP: &[u8] = include_bytes!("../../assets/font/unifont.zip");

/// One generated glyph, positioned in its sheet.
pub(super) struct Glyph {
    /// Index into [`FontPlan::sheets`].
    sheet: usize,
    /// Display width of the ink in font pixels, at the 0.5 Unifont scale.
    width: f32,
    /// Cursor advance in font pixels.
    advance: f32,
    u_min: f32,
    u_max: f32,
    v_min: f32,
    v_max: f32,
}

impl Glyph {
    pub(super) fn advance(&self) -> f32 {
        self.advance
    }

    pub(super) fn width(&self) -> f32 {
        self.width
    }

    pub(super) fn height(&self) -> f32 {
        8.0
    }

    pub(super) fn sheet(&self) -> usize {
        self.sheet
    }

    pub(super) fn cell(&self) -> [f32; 4] {
        [self.u_min, self.v_min, self.u_max, self.v_max]
    }
}

/// One generated sheet texture and its clamped material key.
struct Sheet {
    key: String,
    png: Vec<u8>,
}

/// The Unifont characters a mesh needs, copied out of their pages once.
pub(crate) struct FontPlan {
    glyphs: HashMap<char, Glyph>,
    sheets: Vec<Sheet>,
}

impl FontPlan {
    /// Collect every non-ASCII BMP character the blocks' sign text uses.
    pub(crate) fn from_blocks<'a>(
        blocks: impl IntoIterator<Item = &'a InputBlock>,
    ) -> Option<Self> {
        let mut characters = BTreeSet::new();
        for block in blocks {
            super::sign_board::collect_characters(block, &mut characters);
        }
        Self::from_characters(characters)
    }

    fn from_characters(characters: BTreeSet<char>) -> Option<Self> {
        let characters: Vec<char> = characters
            .into_iter()
            .filter(|character| {
                let code = *character as u32;
                code > 0x7e && code < 0x1_0000 && !character.is_control()
            })
            .collect();
        if characters.is_empty() {
            return None;
        }
        let mut glyphs = HashMap::new();
        let mut sheets = Vec::new();
        let mut sheet = SheetBuilder::default();
        let mut page: Option<(u8, RgbaImage)> = None;
        for character in characters {
            let code = character as u32;
            let page_number = (code >> 8) as u8;
            if page
                .as_ref()
                .is_none_or(|(number, _)| *number != page_number)
            {
                page = page_for(page_number).map(|image| (page_number, image));
            }
            let Some((_, image)) = page.as_ref() else {
                continue;
            };
            let size = GLYPH_SIZES[code as usize];
            if size == 0 {
                continue;
            }
            let left = usize::from(size >> 4);
            let right = usize::from(size & 0x0f);
            if right < left {
                continue;
            }
            let width = right - left + 1;
            if right >= CELL_SIDE as usize {
                continue;
            }
            if sheet.glyphs == GLYPHS_PER_SHEET {
                sheets.push(sheet.finish());
                sheet = SheetBuilder::default();
            }
            let slot = sheet.glyphs;
            let cell_x = (slot % CELLS) as u32;
            let cell_y = (slot / CELLS) as u32;
            let index = code & 0xff;
            let source_x = (index & 0x0f) * CELL_SIDE + left as u32;
            let source_y = (index >> 4) * CELL_SIDE;
            let destination_x = cell_x * CELL_SIDE;
            let destination_y = cell_y * CELL_SIDE;
            for row in 0..CELL_SIDE {
                for column in 0..width as u32 {
                    let source = ((source_y + row) * image.width() + source_x + column) * 4;
                    let destination =
                        ((destination_y + row) * SHEET_SIDE + destination_x + column) * 4;
                    let Some(pixel) = image.as_raw().get(source as usize..source as usize + 4)
                    else {
                        continue;
                    };
                    sheet.pixels[destination as usize..destination as usize + 4]
                        .copy_from_slice(pixel);
                }
            }
            glyphs.insert(
                character,
                Glyph {
                    sheet: sheets.len(),
                    width: width as f32 / 2.0,
                    advance: width as f32 / 2.0 + 1.0,
                    u_min: destination_x as f32 / SHEET_SIDE as f32,
                    u_max: (destination_x + width as u32) as f32 / SHEET_SIDE as f32,
                    v_min: destination_y as f32 / SHEET_SIDE as f32,
                    v_max: (destination_y + CELL_SIDE) as f32 / SHEET_SIDE as f32,
                },
            );
            sheet.glyphs += 1;
        }
        if sheet.glyphs != 0 {
            sheets.push(sheet.finish());
        }
        if sheets.is_empty() {
            return None;
        }
        Some(Self { glyphs, sheets })
    }

    pub(super) fn glyph(&self, character: char) -> Option<&Glyph> {
        self.glyphs.get(&character)
    }

    pub(super) fn sheet_count(&self) -> usize {
        self.sheets.len()
    }

    /// One sheet as a clamped texture carrying `layer`'s glyph quads.
    pub(super) fn material(&self, index: usize, layer: MeshLayer) -> Option<GreedyMaterialOutput> {
        let sheet = self.sheets.get(index)?;
        Some(GreedyMaterialOutput {
            texture_path: sheet.key.clone(),
            opaque: layer,
            transparent: MeshLayer::new(),
            texture_png: sheet.png.clone(),
        })
    }
}

struct SheetBuilder {
    pixels: Vec<u8>,
    glyphs: usize,
}

impl SheetBuilder {
    fn finish(mut self) -> Sheet {
        if self.pixels.is_empty() {
            self.pixels = vec![0; (SHEET_SIDE * SHEET_SIDE * 4) as usize];
        }
        let key = format!("_font/unifont/{:016x}", hash(&self.pixels));
        let mut png = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut png);
        // A sheet is always the fixed side; an encode failure cannot discard
        // the glyphs, so the material simply carries no texture bytes.
        let _ = encoder.write_image(
            &self.pixels,
            SHEET_SIDE,
            SHEET_SIDE,
            ExtendedColorType::Rgba8,
        );
        Sheet { key, png }
    }
}

impl Default for SheetBuilder {
    fn default() -> Self {
        Self {
            pixels: vec![0; (SHEET_SIDE * SHEET_SIDE * 4) as usize],
            glyphs: 0,
        }
    }
}

/// Mojangles from the pack, or the embedded 1.19.4 page when a pack omits it.
pub(super) fn ascii_tile(pack: &schematic_mesher::ResourcePack) -> Option<TextureData> {
    if let Some(texture) = pack.get_texture("font/ascii") {
        return Some(texture.first_frame());
    }
    let image = image::load_from_memory_with_format(ASCII_PNG, image::ImageFormat::Png).ok()?;
    let image = image.to_rgba8();
    let (width, height) = image.dimensions();
    Some(TextureData::new(width, height, image.into_raw()))
}

fn page_for(page: u8) -> Option<RgbaImage> {
    let bytes = page_png(page)?;
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png).ok()?;
    Some(image.to_rgba8())
}

fn page_png(page: u8) -> Option<&'static [u8]> {
    static PAGES: LazyLock<Vec<Option<Vec<u8>>>> = LazyLock::new(load_pages);
    PAGES.get(page as usize)?.as_deref()
}

fn load_pages() -> Vec<Option<Vec<u8>>> {
    let mut pages = vec![None; 256];
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(UNIFONT_ZIP)) else {
        return pages;
    };
    for index in 0..archive.len() {
        let Ok(mut entry) = archive.by_index(index) else {
            continue;
        };
        let Ok(name) = entry.name() else {
            continue;
        };
        let Some(number) = name
            .strip_prefix("unicode_page_")
            .and_then(|name| name.strip_suffix(".png"))
            .and_then(|number| u8::from_str_radix(number, 16).ok())
        else {
            continue;
        };
        let mut bytes = Vec::new();
        if entry.read_to_end(&mut bytes).is_ok() {
            pages[number as usize] = Some(bytes);
        }
    }
    pages
}

fn hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
