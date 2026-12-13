//! Sign board text drawn from one shared font tile.
//!
//! The mesher composites board text into a whole board image, so each distinct
//! board costs a board tile in the shared atlas. This module keeps the board
//! texture plain and draws the characters as quads that sample one font tile.
//!
//! The board faces come from the mesher's public entity geometry: the front
//! face is the largest face whose normal points the way the sign faces. The
//! glyph frame therefore follows the mesher's sign model without repeating it.
//!
//! Layout, scale, ink, and glow follow vanilla's sign renderers: four fixed line
//! slots sized by the model's text scale, a line truncated to the board's line
//! width, plain glyphs at [`TEXT_SHADE`] of the dye, and a glowing board filled
//! with the dye over an outline of that shade or [`BLACK_OUTLINE`].

use schematic_mesher::atlas::AtlasRegion;
use schematic_mesher::mesher::entity::{BlockEntityType, SignWood, generate_entity_geometry};
use schematic_mesher::resource_pack::{ResourcePack, TextureData};
use schematic_mesher::{BlockPosition, InputBlock, MeshLayer};
use std::collections::{BTreeSet, HashMap};

use super::font::FontPlan;

/// Shared atlas key of the font page that glyph quads sample.
pub(super) const FONT_TILE: &str = "_font/ascii";

/// Block properties that make the mesher composite a board image.
const BOARD_PROPERTIES: [&str; 6] = ["text1", "text2", "text3", "text4", "color", "glowing"];

/// Line slots on a board. A written line keeps its slot, so a blank slot leaves
/// the gap vanilla leaves.
const LINES: usize = 4;

/// Blocks per font pixel before the renderer's text scale: vanilla's sign text
/// transform scales by `0.015625 * textScale`.
const TEXT_UNIT: f32 = 0.015625;

/// Vanilla draws a standing or wall board's text at two thirds of [`TEXT_UNIT`]
/// and a hanging board's text at nine tenths (`SignRenderer` and
/// `HangingSignRenderer` text render scales).
const STANDING_TEXT_SCALE: f32 = 2.0 / 3.0;
const HANGING_TEXT_SCALE: f32 = 0.9;

/// Vanilla's line height and widest line, in font pixels: `SignBlockEntity`
/// reports 10 and 90, `HangingSignBlockEntity` 9 and 60. A longer line keeps
/// only the part that fits, at a word boundary where the text has one.
const STANDING_LINE: (f32, f32) = (10.0, 90.0);
const HANGING_LINE: (f32, f32) = (9.0, 60.0);

/// Distance a glyph quad sits in front of the board face, in blocks. Board and
/// glyph planes would z-fight otherwise, because both are flat.
const FACE_OFFSET: f32 = 0.01;

/// Advance of a blank glyph, in font pixels. A space has no opaque pixel, so
/// the scan cannot measure it.
const BLANK_ADVANCE: f32 = 4.0;

/// Glow text draws an outlined copy of each glyph under the fill, in these font
/// pixel offsets.
const GLOW_OFFSETS: [(f32, f32); 8] = [
    (-1.0, 0.0),
    (1.0, 0.0),
    (0.0, -1.0),
    (0.0, 1.0),
    (-1.0, -1.0),
    (-1.0, 1.0),
    (1.0, -1.0),
    (1.0, 1.0),
];

/// Brightness of plain board text and of a glowing board's outline, as vanilla
/// shades both.
const TEXT_SHADE: f32 = 0.4;

/// Vanilla outlines glowing black text in this warm white, because a black
/// outline on black glyphs would be invisible.
const BLACK_OUTLINE: [f32; 3] = [240.0 / 255.0, 235.0 / 255.0, 204.0 / 255.0];

/// Glow copy depth, as a fraction of [`FACE_OFFSET`]. The fill must win at
/// coincident pixels.
const GLOW_DEPTH: f32 = 0.5;

/// One line of board text.
struct Line {
    text: String,
    color: [f32; 3],
}

/// The block without its board text, so the mesher keeps the plain board tile.
pub(super) fn strip(block: &InputBlock) -> Option<InputBlock> {
    if !block.properties.contains_key("text1") {
        return None;
    }
    let mut plain = block.clone();
    for property in BOARD_PROPERTIES {
        plain.properties.remove(property);
    }
    Some(plain)
}

/// The Mojangles page as an atlas tile. Packs without one fall back to the
/// embedded page, so a minimal pack still draws ASCII.
pub(crate) fn font_tile(pack: &ResourcePack) -> Option<TextureData> {
    super::font::ascii_tile(pack)
}

/// Every visible character in the board's four slots.
pub(super) fn collect_characters(block: &InputBlock, characters: &mut BTreeSet<char>) {
    for index in 1..=LINES {
        let Some(raw) = block.properties.get(&format!("text{index}")) else {
            continue;
        };
        if let Some(line) = line(raw, [0.0; 3]) {
            characters.extend(line.text.chars());
        }
    }
}

/// Append the board text of one sign as quads that sample `font`.
///
/// `block` keeps its board text properties; the mesher only ever sees the
/// stripped copy. `font` is the font tile's region in the shared atlas.
pub(super) fn emit(
    pack: &ResourcePack,
    font: Option<&AtlasRegion>,
    unicode: Option<&FontPlan>,
    block: &InputBlock,
    position: BlockPosition,
    sinks: &mut [MeshLayer],
) {
    let Some(lines) = lines(block) else {
        return;
    };
    let metrics = Metrics::load(pack);
    let Some(entity) = entity_type(block) else {
        return;
    };
    let plain = strip(block).unwrap_or_else(|| block.clone());
    let (vertices, _, _) = generate_entity_geometry(&plain, &entity);
    let origin = [
        position.x as f32 - 0.5,
        position.y as f32 - 0.5,
        position.z as f32 - 0.5,
    ];
    let mut glyphs = Glyphs {
        metrics: metrics.as_ref(),
        font,
        unicode,
        lines: &lines,
        glow: block
            .properties
            .get("glowing")
            .is_some_and(|value| value == "true"),
        hanging: matches!(entity, BlockEntityType::HangingSign { .. }),
        sinks,
    };
    for frame in frames(&vertices, block) {
        glyphs.write(&frame, origin);
    }
}

/// The entity the mesher draws for a sign block name.
fn entity_type(block: &InputBlock) -> Option<BlockEntityType> {
    let id = block.block_id();
    let stem = id.strip_suffix("_sign")?;
    let hanging = stem.ends_with("hanging");
    let is_wall = id.contains("wall_");
    let stem = stem
        .trim_end_matches("_hanging")
        .trim_end_matches("_wall")
        .trim_end_matches("_hanging");
    let wood = sign_wood(stem)?;
    Some(if hanging {
        BlockEntityType::HangingSign { wood, is_wall }
    } else {
        BlockEntityType::Sign { wood, is_wall }
    })
}

fn sign_wood(stem: &str) -> Option<SignWood> {
    Some(match stem {
        "oak" => SignWood::Oak,
        "spruce" => SignWood::Spruce,
        "birch" => SignWood::Birch,
        "jungle" => SignWood::Jungle,
        "acacia" => SignWood::Acacia,
        "dark_oak" => SignWood::DarkOak,
        "crimson" => SignWood::Crimson,
        "warped" => SignWood::Warped,
        "mangrove" => SignWood::Mangrove,
        "cherry" => SignWood::Cherry,
        "bamboo" => SignWood::Bamboo,
        _ => return None,
    })
}

/// Board lines in their slot order, or `None` when the board is blank. A blank
/// slot stays blank: vanilla keeps every written line in the slot it was typed
/// into instead of stacking the written lines together.
fn lines(block: &InputBlock) -> Option<Vec<Option<Line>>> {
    let dye = block
        .properties
        .get("color")
        .and_then(|name| color(name))
        .map(rgb)
        .unwrap_or([0.0, 0.0, 0.0]);
    let slots: Vec<Option<Line>> = (1..=LINES)
        .map(|index| {
            block
                .properties
                .get(&format!("text{index}"))
                .and_then(|raw| line(raw, dye))
        })
        .collect();
    slots.iter().any(Option::is_some).then_some(slots)
}

/// One board line: the visible text and its color.
fn line(raw: &str, dye: [f32; 3]) -> Option<Line> {
    let (mut text, declared) = match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(value) => {
            let mut text = String::new();
            let mut color = None;
            component(&value, &mut text, &mut color);
            (text, color)
        }
        Err(_) => (raw.to_owned(), None),
    };
    let mut code = None;
    text = codes(&text, &mut code);
    if text.trim().is_empty() {
        return None;
    }
    let color = code
        .as_deref()
        .or(declared.as_deref())
        .and_then(color)
        .map(rgb)
        .unwrap_or(dye);
    Some(Line { text, color })
}

/// Visible text of a text component.
fn component(value: &serde_json::Value, text: &mut String, color: &mut Option<String>) {
    match value {
        serde_json::Value::String(text_value) => text.push_str(text_value),
        serde_json::Value::Array(items) => {
            for item in items {
                component(item, text, color);
            }
        }
        serde_json::Value::Object(map) => {
            if color.is_none()
                && let Some(serde_json::Value::String(name)) = map.get("color")
            {
                *color = Some(name.clone());
            }
            if let Some(serde_json::Value::String(plain)) = map.get("text") {
                text.push_str(plain);
            }
            for key in ["extra", "with"] {
                if let Some(child) = map.get(key) {
                    component(child, text, color);
                }
            }
        }
        _ => {}
    }
}

/// Remove formatting codes, keeping the last color code.
fn codes(text: &str, color: &mut Option<String>) -> String {
    let mut visible = String::new();
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character != '\u{a7}' {
            visible.push(character);
            continue;
        }
        if let Some(name) = characters.next().and_then(code_color) {
            *color = Some(name.to_owned());
        }
    }
    visible
}

fn code_color(code: char) -> Option<&'static str> {
    Some(match code {
        '0' => "black",
        '1' => "dark_blue",
        '2' => "dark_green",
        '3' => "dark_aqua",
        '4' => "dark_red",
        '5' => "dark_purple",
        '6' => "gold",
        '7' => "gray",
        '8' => "dark_gray",
        '9' => "blue",
        'a' => "green",
        'b' => "aqua",
        'c' => "red",
        'd' => "light_purple",
        'e' => "yellow",
        'f' => "white",
        _ => return None,
    })
}

fn color(name: &str) -> Option<[u8; 3]> {
    Some(match name {
        "black" => [0, 0, 0],
        "dark_blue" => [0, 0, 170],
        "dark_green" => [0, 170, 0],
        "dark_aqua" => [0, 170, 170],
        "dark_red" => [170, 0, 0],
        "dark_purple" => [170, 0, 170],
        "gold" => [255, 170, 0],
        "gray" => [170, 170, 170],
        "dark_gray" => [85, 85, 85],
        "blue" => [85, 85, 255],
        "green" => [85, 255, 85],
        "aqua" => [85, 255, 255],
        "red" => [255, 85, 85],
        "light_purple" => [255, 85, 255],
        "yellow" => [255, 255, 85],
        "white" => [255, 255, 255],
        _ => return None,
    })
}

fn rgb(color: [u8; 3]) -> [f32; 3] {
    [
        color[0] as f32 / 255.0,
        color[1] as f32 / 255.0,
        color[2] as f32 / 255.0,
    ]
}

/// One board face: its lower-left texture corner, its width and height vectors,
/// and its normal.
struct Frame {
    origin: [f32; 3],
    right: [f32; 3],
    down: [f32; 3],
    normal: [f32; 3],
}

/// Board faces of the mesher's sign geometry, oriented the way the sign faces.
fn frames(vertices: &[schematic_mesher::Vertex], block: &InputBlock) -> Vec<Frame> {
    let Some(facing) = facing(&block.properties) else {
        return Vec::new();
    };
    let area = |face: &[schematic_mesher::Vertex; 4]| {
        let (u_min, u_max, v_min, v_max) = uv_bounds(face);
        length(cross(
            sub(corner(face, u_max, v_min), corner(face, u_min, v_min)),
            sub(corner(face, u_min, v_max), corner(face, u_min, v_min)),
        ))
    };
    let (quads, _) = vertices.as_chunks::<4>();
    let widest = quads.iter().map(area).fold(0.0, f32::max);
    if widest <= 0.0 {
        return Vec::new();
    }
    // The composited board texture carries the text on both faces of a wall or
    // hanging sign, and on the front face only of a standing sign.
    let id = block.block_id();
    let both_sides = id.contains("wall") || id.contains("hanging");
    let mut frames = Vec::new();
    for quad in quads {
        if area(quad) < widest * 0.99 {
            continue;
        }
        let normal = quad[0].normal;
        let towards = dot(normal, facing);
        if towards <= 0.9 && !(both_sides && towards < -0.9) {
            continue;
        }
        let (u_min, u_max, v_min, v_max) = uv_bounds(quad);
        let origin = corner(quad, u_min, v_min);
        frames.push(Frame {
            origin,
            right: sub(corner(quad, u_max, v_min), origin),
            down: sub(corner(quad, u_min, v_max), origin),
            normal,
        });
    }
    frames
}

fn uv_bounds(face: &[schematic_mesher::Vertex]) -> (f32, f32, f32, f32) {
    let mut bounds = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for vertex in face {
        bounds.0 = bounds.0.min(vertex.uv[0]);
        bounds.1 = bounds.1.max(vertex.uv[0]);
        bounds.2 = bounds.2.min(vertex.uv[1]);
        bounds.3 = bounds.3.max(vertex.uv[1]);
    }
    bounds
}

fn corner(face: &[schematic_mesher::Vertex], u: f32, v: f32) -> [f32; 3] {
    face.iter()
        .min_by(|left, right| {
            let cost = |vertex: &&schematic_mesher::Vertex| {
                (vertex.uv[0] - u).abs() + (vertex.uv[1] - v).abs()
            };
            cost(left).total_cmp(&cost(right))
        })
        .map(|vertex| vertex.position)
        .unwrap_or([0.0; 3])
}

/// The direction the board text reads from. The mesher draws a sign without a
/// facing property as a south-facing sign, so the text follows the same rule.
fn facing(properties: &HashMap<String, String>) -> Option<[f32; 3]> {
    if let Some(facing) = properties.get("facing") {
        return Some(match facing.as_str() {
            "north" => [0.0, 0.0, -1.0],
            "south" => [0.0, 0.0, 1.0],
            "east" => [1.0, 0.0, 0.0],
            "west" => [-1.0, 0.0, 0.0],
            _ => [0.0, 0.0, 1.0],
        });
    }
    let rotation: u32 = properties
        .get("rotation")
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let angle = rotation as f32 * std::f32::consts::TAU / 16.0;
    Some([angle.sin(), 0.0, angle.cos()])
}

/// Glyph layout for one board.
struct Glyphs<'a> {
    metrics: Option<&'a Metrics>,
    font: Option<&'a AtlasRegion>,
    unicode: Option<&'a FontPlan>,
    lines: &'a [Option<Line>],
    glow: bool,
    hanging: bool,
    /// Index 0 is the cutout layer; the next slots are one per Unifont sheet.
    sinks: &'a mut [MeshLayer],
}

impl Glyphs<'_> {
    fn write(&mut self, frame: &Frame, block: [f32; 3]) {
        // Vanilla lays a board out in its own font pixels: the plate is sized
        // by the model's text scale, and the four slots centre on it.
        let (line_height, line_width) = if self.hanging {
            HANGING_LINE
        } else {
            STANDING_LINE
        };
        let text_scale = if self.hanging {
            HANGING_TEXT_SCALE
        } else {
            STANDING_TEXT_SCALE
        };
        let blocks_per_pixel = TEXT_UNIT * text_scale;
        let width = length(frame.right) / blocks_per_pixel;
        let height = length(frame.down) / blocks_per_pixel;
        let margin = (height - LINES as f32 * line_height) / 2.0;
        let glow = self.glow;
        let metrics = self.metrics;
        let font = self.font;
        let unicode = self.unicode;
        let advance = |character: char| -> f32 {
            if character.is_ascii() {
                metrics.map_or(BLANK_ADVANCE, |metrics| metrics.advance(character))
            } else {
                unicode
                    .and_then(|font| font.glyph(character))
                    .map_or(BLANK_ADVANCE, super::font::Glyph::advance)
            }
        };
        for (index, line) in self.lines.iter().enumerate() {
            let Some(line) = line else {
                continue;
            };
            let ink = if glow { line.color } else { shade(line.color) };
            let outline = glow.then(|| {
                if line.color == [0.0; 3] {
                    BLACK_OUTLINE
                } else {
                    shade(line.color)
                }
            });
            let visible = truncate(&line.text, line_width, advance);
            let total: f32 = visible.chars().map(advance).sum();
            let mut cursor = (width - total).max(0.0) / 2.0;
            let top = margin + index as f32 * line_height;
            for character in visible.chars() {
                let step = advance(character);
                if cursor + step > width {
                    break;
                }
                let glyph = if character.is_ascii() {
                    metrics
                        .and_then(|metrics| metrics.cell(character).map(|cell| (metrics, cell)))
                        .and_then(|(metrics, cell)| {
                            font.map(|font| {
                                (
                                    0,
                                    [font.u_min, font.v_min, font.u_max, font.v_max],
                                    cell,
                                    step,
                                    metrics.cell_h as f32,
                                )
                            })
                        })
                } else {
                    unicode.and_then(|font| {
                        font.glyph(character).map(|glyph| {
                            let cell = glyph.cell();
                            (
                                1 + glyph.sheet(),
                                [0.0, 0.0, 1.0, 1.0],
                                Cell {
                                    u_min: cell[0],
                                    v_min: cell[1],
                                    u_max: cell[2],
                                    v_max: cell[3],
                                },
                                glyph.width(),
                                glyph.height(),
                            )
                        })
                    })
                };
                if let Some((sink, region, cell, glyph_width, glyph_height)) = glyph {
                    let quad_width = glyph_width / width;
                    let quad_height = glyph_height / height;
                    if let Some(outline) = outline {
                        for (dx, dy) in GLOW_OFFSETS {
                            self.quad(
                                frame,
                                block,
                                Quad {
                                    sink,
                                    region,
                                    x: (cursor + dx) / width,
                                    y: (top + dy) / height,
                                    width: quad_width,
                                    height: quad_height,
                                    cell,
                                    color: outline,
                                    outset: FACE_OFFSET * GLOW_DEPTH,
                                },
                            );
                        }
                    }
                    self.quad(
                        frame,
                        block,
                        Quad {
                            sink,
                            region,
                            x: cursor / width,
                            y: top / height,
                            width: quad_width,
                            height: quad_height,
                            cell,
                            color: ink,
                            outset: FACE_OFFSET,
                        },
                    );
                }
                cursor += step;
            }
        }
    }

    fn quad(&mut self, frame: &Frame, block: [f32; 3], quad: Quad) {
        let Some(quad) = clip(quad) else {
            return;
        };
        let sink = quad.sink;
        let Some(layer) = self.sinks.get_mut(sink) else {
            return;
        };
        let base = layer.positions.len() as u32;
        let corners = [
            (quad.x, quad.y),
            (quad.x + quad.width, quad.y),
            (quad.x + quad.width, quad.y + quad.height),
            (quad.x, quad.y + quad.height),
        ];
        let uvs = [
            (quad.cell.u_min, quad.cell.v_min),
            (quad.cell.u_max, quad.cell.v_min),
            (quad.cell.u_max, quad.cell.v_max),
            (quad.cell.u_min, quad.cell.v_max),
        ];
        for ((x, y), (u, v)) in corners.into_iter().zip(uvs) {
            let mut position = [0.0; 3];
            for axis in 0..3 {
                position[axis] = block[axis]
                    + frame.origin[axis]
                    + frame.right[axis] * x
                    + frame.down[axis] * y
                    + frame.normal[axis] * quad.outset;
            }
            layer.positions.push(position);
            layer.normals.push(frame.normal);
            layer.uvs.push([
                quad.region[0] + (quad.region[2] - quad.region[0]) * u,
                quad.region[1] + (quad.region[3] - quad.region[1]) * v,
            ]);
            layer
                .colors
                .push([quad.color[0], quad.color[1], quad.color[2], 1.0]);
        }
        layer
            .indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// One glyph quad in board fractions.
struct Quad {
    /// Draw target: 0 is the cutout layer, the rest are Unifont sheets.
    sink: usize,
    /// Texture region the cell fractions map into.
    region: [f32; 4],
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    cell: Cell,
    color: [f32; 3],
    /// Distance along the face normal, in blocks. The fill sits in front of
    /// the glow copy so coincident depths cannot hide it.
    outset: f32,
}

/// The leading part of `text` that vanilla keeps on one board line: words stay
/// whole while they fit `max`, and a word too wide for the board is cut by that
/// width. Vanilla wraps the line and draws only its first row.
fn truncate(text: &str, max: f32, advance: impl Fn(char) -> f32) -> String {
    let mut end = 0;
    let mut width = 0.0;
    for (index, character) in text.char_indices() {
        let step = advance(character);
        if width + step > max {
            break;
        }
        width += step;
        end = index + character.len_utf8();
    }
    let mut kept = &text[..end];
    if end < text.len()
        && !text[end..].starts_with(' ')
        && let Some(space) = kept.rfind(' ')
    {
        kept = &kept[..space];
    }
    kept.trim_end_matches(' ').to_owned()
}

/// Vanilla's ink for a dye at its plain brightness.
fn shade(color: [f32; 3]) -> [f32; 3] {
    [
        color[0] * TEXT_SHADE,
        color[1] * TEXT_SHADE,
        color[2] * TEXT_SHADE,
    ]
}

/// Trim a glyph quad to the board face, shrinking its cell by the same ratio so
/// the glyph keeps its shape where a glow copy or a font cell overruns an edge.
fn clip(mut quad: Quad) -> Option<Quad> {
    let left = quad.x.max(0.0);
    let right = (quad.x + quad.width).min(1.0);
    let top = quad.y.max(0.0);
    let bottom = (quad.y + quad.height).min(1.0);
    if right <= left || bottom <= top {
        return None;
    }
    let along =
        |min: f32, max: f32, from: f32, to: f32| (min + (max - min) * from, min + (max - min) * to);
    let cell = quad.cell;
    let (u_min, u_max) = along(
        cell.u_min,
        cell.u_max,
        (left - quad.x) / quad.width,
        (right - quad.x) / quad.width,
    );
    let (v_min, v_max) = along(
        cell.v_min,
        cell.v_max,
        (top - quad.y) / quad.height,
        (bottom - quad.y) / quad.height,
    );
    quad.cell = Cell {
        u_min,
        u_max,
        v_min,
        v_max,
    };
    quad.x = left;
    quad.y = top;
    quad.width = right - left;
    quad.height = bottom - top;
    Some(quad)
}

/// One glyph cell, in page fractions.
#[derive(Clone, Copy)]
struct Cell {
    u_min: f32,
    u_max: f32,
    v_min: f32,
    v_max: f32,
}

/// Metrics of the pack's font page: 16 by 16 cells, variable advance.
struct Metrics {
    cell_w: u32,
    cell_h: u32,
    /// Advance per character, in font pixels.
    advances: Vec<f32>,
    page_w: f32,
    page_h: f32,
}

impl Metrics {
    fn load(pack: &ResourcePack) -> Option<Self> {
        let page = super::font::ascii_tile(pack)?;
        let (width, height) = (page.width, page.height);
        let cell_w = width / 16;
        let cell_h = height / 16;
        if cell_w == 0 || cell_h == 0 {
            return None;
        }
        let mut advances = Vec::with_capacity(256);
        for code in 0..256_u32 {
            let column = code % 16;
            let row = code / 16;
            let mut advance = 0;
            for py in 0..cell_h {
                for px in 0..cell_w {
                    let x = column * cell_w + px;
                    let y = row * cell_h + py;
                    let alpha = ((y * width + x) * 4 + 3) as usize;
                    if page.pixels.get(alpha).is_some_and(|value| *value > 0) {
                        advance = advance.max(px + 1);
                    }
                }
            }
            advances.push(if advance == 0 {
                BLANK_ADVANCE
            } else {
                advance as f32 + 1.0
            });
        }
        Some(Self {
            cell_w,
            cell_h,
            advances,
            page_w: width as f32,
            page_h: height as f32,
        })
    }

    /// Advance of one character, in font pixels. A character the page cannot
    /// draw advances like a space.
    fn advance(&self, character: char) -> f32 {
        u8::try_from(character).map_or(BLANK_ADVANCE, |byte| {
            self.advances
                .get(usize::from(byte))
                .copied()
                .unwrap_or(BLANK_ADVANCE)
        })
    }

    /// The glyph cell, in page fractions, or `None` past the page's last cell.
    fn cell(&self, character: char) -> Option<Cell> {
        let code = u32::from(u8::try_from(character).ok()?);
        let x = (code % 16) * self.cell_w;
        let y = (code / 16) * self.cell_h;
        Some(Cell {
            u_min: x as f32 / self.page_w,
            u_max: (x + self.cell_w) as f32 / self.page_w,
            v_min: y as f32 / self.page_h,
            v_max: (y + self.cell_h) as f32 / self.page_h,
        })
    }
}

fn cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn length(vector: [f32; 3]) -> f32 {
    dot(vector, vector).sqrt()
}

fn sub(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn dot(left: [f32; 3], right: [f32; 3]) -> f32 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}
