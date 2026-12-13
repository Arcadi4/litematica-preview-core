//! GNU Unifont BMP bitmaps. The high byte selects a stable texture and the
//! low byte selects a 16×16 cell. Only first publication expands bits to RGBA.

use schematic_mesher::MeshLayer;
use schematic_mesher::mesh_output::GreedyMaterialOutput;

const RECORD: usize = 33;
const FONT: &[u8; 65536 * RECORD] = include_bytes!("../../assets/font/unifont.bin");
const PREFIX: &str = "_font/unifont/";
pub(crate) const SIDE: u32 = 256;

pub(super) struct Glyph {
    pub page: u8,
    pub x: u8,
    pub y: u8,
    pub width: u8,
}

pub(super) fn glyph(character: char) -> Option<Glyph> {
    let code = u16::try_from(character).ok()?;
    let width = FONT[usize::from(code) * RECORD];
    if width == 0 || character.is_control() {
        return None;
    }
    let [page, cell] = code.to_be_bytes();
    Some(Glyph {
        page,
        x: cell << 4,
        y: cell & 0xf0,
        width,
    })
}

// MeshOutput only supports independent textures via its greedy material list.
// Reserve a page key there; the packer supplies pixels without an intermediate PNG.
pub(super) fn material((page, layer): (u8, MeshLayer)) -> GreedyMaterialOutput {
    GreedyMaterialOutput {
        texture_path: format!("{PREFIX}{page:02x}"),
        opaque: layer,
        transparent: MeshLayer::new(),
        texture_png: Vec::new(),
    }
}

pub(crate) fn page(path: &str) -> Option<u8> {
    let hex = path.strip_prefix(PREFIX)?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

pub(crate) fn pixels(page: u8) -> Vec<u8> {
    let side = SIDE as usize;
    let mut pixels = vec![0; side * side * 4];
    let start = usize::from(page) * 256 * RECORD;
    let records = &FONT[start..start + 256 * RECORD];
    for (cell, record) in records.chunks_exact(RECORD).enumerate() {
        let x = cell % 16 * 16;
        let y = cell / 16 * 16;
        for (row, bytes) in record[1..].as_chunks::<2>().0.iter().enumerate() {
            let mut bits = u16::from_be_bytes(*bytes);
            while bits != 0 {
                let column = bits.leading_zeros() as usize;
                let offset = ((y + row) * side + x + column) * 4;
                pixels[offset..offset + 4].fill(255);
                bits ^= 0x8000 >> column;
            }
        }
    }
    pixels
}
