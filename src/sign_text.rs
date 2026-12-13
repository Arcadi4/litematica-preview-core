//! Independent sign faces carried through the block palette. The glyph pass
//! consumes these properties separately from the plain board model.

use nucleation::nbt::{NbtMap, NbtValue};
use schematic_mesher::InputBlock;

/// Longest board line retained, in bytes. A preview drops a longer line
/// instead of retaining bytes it cannot show.
pub(crate) const MAX_LINE_BYTES: usize = 384;
const MAX_LINES: usize = 4;
const DEFAULT_COLOR: &str = "black";
/// A text component nests through `extra` and mixed-type list wrappers. Real
/// boards stay far shallower; the cap keeps a malformed component from
/// recursing without bound.
const MAX_COMPONENT_DEPTH: usize = 16;
const LEGACY_KEYS: [&str; MAX_LINES] = ["Text1", "Text2", "Text3", "Text4"];

/// Sign dye names in the legacy formatting names the mesher's glyph palette
/// uses. Minecraft maps them the same way.
fn formatting_color(dye: &str) -> &str {
    match dye {
        "orange" | "brown" => "gold",
        "magenta" | "pink" => "light_purple",
        "light_blue" => "aqua",
        "lime" => "green",
        "gray" => "dark_gray",
        "light_gray" => "gray",
        "cyan" => "dark_aqua",
        "purple" => "dark_purple",
        "green" => "dark_green",
        "red" => "dark_red",
        other => other,
    }
}

/// One board face in slot order. A blank slot stays in place, because the board
/// layout keeps each written line where it was typed.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Board {
    lines: [String; MAX_LINES],
    color: String,
    glowing: bool,
}

/// Blank faces have no properties and never inherit the opposite side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SignText {
    front: Option<Board>,
    back: Option<Board>,
}

/// A block a sign renderer draws: `*_sign`, `*_wall_sign`, and the hanging
/// variants, whose names also end in `_sign`.
pub(crate) fn is_sign(name: &str) -> bool {
    name.trim_start_matches("minecraft:").ends_with("_sign")
}

/// Read board text from a sign block entity. Returns `None` when every board is
/// empty. Legacy signs only carry a front board.
pub(crate) fn read(nbt: &NbtMap) -> Option<SignText> {
    let front = board(nbt, "front_text");
    let back = board(nbt, "back_text");
    if front.is_none() && back.is_none() {
        return legacy(nbt).map(|front| SignText {
            front: Some(front),
            back: None,
        });
    }
    Some(SignText { front, back })
}

pub(crate) fn apply(block: &mut InputBlock, text: &SignText) {
    if let Some(front) = &text.front {
        apply_board(block, front, "");
    }
    if let Some(back) = &text.back {
        apply_board(block, back, "back_");
    }
}

fn apply_board(block: &mut InputBlock, board: &Board, prefix: &str) {
    for (index, line) in board.lines.iter().enumerate() {
        block
            .properties
            .insert(format!("{prefix}text{}", index + 1), line.clone());
    }
    block
        .properties
        .insert(format!("{prefix}color"), board.color.clone());
    if board.glowing {
        block
            .properties
            .insert(format!("{prefix}glowing"), "true".to_owned());
    }
}

/// A 1.20+ board: `messages` holds one text component per line.
fn board(nbt: &NbtMap, key: &str) -> Option<Board> {
    let NbtValue::Compound(board) = nbt.get(key)? else {
        return None;
    };
    let NbtValue::List(messages) = board.get("messages")? else {
        return None;
    };
    let mut lines: [String; MAX_LINES] = std::array::from_fn(|_| String::new());
    let mut written = false;
    for (slot, entry) in lines.iter_mut().zip(messages) {
        if let Some(line) = message(entry) {
            written |= !line.is_empty();
            *slot = line;
        }
    }
    written.then(|| Board {
        lines,
        color: formatting_color(string(board.get("color")).unwrap_or(DEFAULT_COLOR)).to_owned(),
        glowing: glowing(board.get("has_glowing_text")),
    })
}

/// A pre-1.20 board: `Text1`..`Text4`, `Color`, and `GlowingText`. Legacy signs
/// have no back board.
fn legacy(nbt: &NbtMap) -> Option<Board> {
    let mut lines: [String; MAX_LINES] = std::array::from_fn(|_| String::new());
    let mut written = false;
    for (slot, key) in lines.iter_mut().zip(LEGACY_KEYS) {
        if let Some(line) = nbt.get(key).and_then(message) {
            written |= !line.is_empty();
            *slot = line;
        }
    }
    written.then(|| Board {
        lines,
        color: formatting_color(string(nbt.get("Color")).unwrap_or(DEFAULT_COLOR)).to_owned(),
        glowing: glowing(nbt.get("GlowingText")),
    })
}

fn glowing(value: Option<&NbtValue>) -> bool {
    matches!(value, Some(NbtValue::Byte(value)) if *value != 0)
}

/// Modern NBT components use the same representation as older JSON messages
/// in the block palette. A fixed writer bounds escaped output as well as input.
fn message(value: &NbtValue) -> Option<String> {
    if let NbtValue::String(text) = value {
        return (text.len() <= MAX_LINE_BYTES).then(|| text.clone());
    }
    let mut bytes = [0; MAX_LINE_BYTES];
    let mut out = bytes.as_mut_slice();
    write_component(&mut out, value, MAX_COMPONENT_DEPTH)?;
    let used = MAX_LINE_BYTES - out.len();
    Some(std::str::from_utf8(&bytes[..used]).ok()?.to_owned())
}

fn write_component(out: &mut &mut [u8], value: &NbtValue, depth: usize) -> Option<()> {
    use std::io::Write;
    let next = depth.checked_sub(1)?;
    match value {
        NbtValue::String(text) => serde_json::to_writer(out, text).ok()?,
        NbtValue::List(items) => {
            out.write_all(b"[").ok()?;
            for (i, item) in items.iter().enumerate() {
                if i != 0 {
                    out.write_all(b",").ok()?;
                }
                write_component(out, item, next)?;
            }
            out.write_all(b"]").ok()?;
        }
        NbtValue::Compound(map) => {
            // Mixed-type NBT lists wrap individual values in an unnamed field.
            if let Some(inner) = map.get("") {
                return write_component(out, inner, next);
            }
            out.write_all(b"{").ok()?;
            let mut first = true;
            for key in ["text", "extra", "with", "color"] {
                if let Some(child) = map.get(key) {
                    if !first {
                        out.write_all(b",").ok()?;
                    }
                    first = false;
                    write!(out, "\"{key}\":").ok()?;
                    write_component(out, child, next)?;
                }
            }
            out.write_all(b"}").ok()?;
        }
        NbtValue::Byte(n) => write!(out, "\"{n}\"").ok()?,
        NbtValue::Short(n) => write!(out, "\"{n}\"").ok()?,
        NbtValue::Int(n) => write!(out, "\"{n}\"").ok()?,
        NbtValue::Long(n) => write!(out, "\"{n}\"").ok()?,
        NbtValue::Float(n) => write!(out, "\"{n}\"").ok()?,
        NbtValue::Double(n) => write!(out, "\"{n}\"").ok()?,
        _ => return None,
    }
    Some(())
}

fn string(value: Option<&NbtValue>) -> Option<&str> {
    match value {
        Some(NbtValue::String(text)) => Some(text),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string_nbt(text: &str) -> NbtValue {
        NbtValue::String(text.to_owned())
    }

    fn board_nbt(messages: Vec<NbtValue>, color: &str, glowing: bool) -> NbtValue {
        let mut board = NbtMap::new();
        board.insert("messages".to_owned(), NbtValue::List(messages));
        board.insert("color".to_owned(), string_nbt(color));
        board.insert(
            "has_glowing_text".to_owned(),
            NbtValue::Byte(i8::from(glowing)),
        );
        NbtValue::Compound(board)
    }

    fn sign_nbt(front: Option<NbtValue>, back: Option<NbtValue>) -> NbtMap {
        let mut nbt = NbtMap::new();
        nbt.insert("id".to_owned(), string_nbt("minecraft:sign"));
        if let Some(front) = front {
            nbt.insert("front_text".to_owned(), front);
        }
        if let Some(back) = back {
            nbt.insert("back_text".to_owned(), back);
        }
        nbt
    }

    fn applied(nbt: &NbtMap) -> InputBlock {
        let text = read(nbt).expect("board text");
        let mut block = InputBlock::new("minecraft:oak_sign");
        apply(&mut block, &text);
        block
    }

    fn property<'a>(block: &'a InputBlock, key: &str) -> Option<&'a str> {
        block.properties.get(key).map(String::as_str)
    }

    fn front(messages: [NbtValue; MAX_LINES], color: &str, glowing: bool) -> NbtValue {
        board_nbt(messages.into(), color, glowing)
    }

    #[test]
    fn keeps_independent_front_and_back_boards() {
        let nbt = sign_nbt(
            Some(front(
                [
                    string_nbt("{\"text\":\"front\"}"),
                    string_nbt(""),
                    string_nbt("{\"text\":\"third\"}"),
                    string_nbt(""),
                ],
                "light_blue",
                true,
            )),
            Some(front(
                [
                    string_nbt(""),
                    string_nbt("{\"text\":\"behind\"}"),
                    string_nbt(""),
                    string_nbt(""),
                ],
                "brown",
                false,
            )),
        );
        let block = applied(&nbt);
        assert_eq!(
            property(&block, "text1"),
            Some("{\"text\":\"front\"}"),
            "the front keeps its own lines"
        );
        assert_eq!(property(&block, "text2"), Some(""));
        assert_eq!(property(&block, "text3"), Some("{\"text\":\"third\"}"));
        assert_eq!(property(&block, "text4"), Some(""));
        assert_eq!(property(&block, "color"), Some("aqua"));
        assert_eq!(property(&block, "glowing"), Some("true"));
        assert_eq!(property(&block, "back_text1"), Some(""));
        assert_eq!(
            property(&block, "back_text2"),
            Some("{\"text\":\"behind\"}"),
            "the back keeps its own lines"
        );
        assert_eq!(property(&block, "back_text3"), Some(""));
        assert_eq!(property(&block, "back_text4"), Some(""));
        assert_eq!(property(&block, "back_color"), Some("gold"));
        assert_eq!(
            property(&block, "back_glowing"),
            None,
            "a plain back board emits no glowing property"
        );
    }

    #[test]
    fn a_blank_face_emits_no_properties() {
        let nbt = sign_nbt(
            Some(front(
                [
                    string_nbt(""),
                    string_nbt(""),
                    string_nbt(""),
                    string_nbt(""),
                ],
                "black",
                false,
            )),
            Some(front(
                [
                    string_nbt("{\"text\":\"behind\"}"),
                    string_nbt(""),
                    string_nbt(""),
                    string_nbt(""),
                ],
                "blue",
                true,
            )),
        );
        let block = applied(&nbt);
        assert_eq!(property(&block, "text1"), None);
        assert_eq!(property(&block, "color"), None);
        assert_eq!(property(&block, "glowing"), None);
        assert_eq!(
            property(&block, "back_text1"),
            Some("{\"text\":\"behind\"}")
        );
        assert_eq!(property(&block, "back_color"), Some("blue"));
        assert_eq!(property(&block, "back_glowing"), Some("true"));
    }

    #[test]
    fn reads_legacy_text_as_a_front_board_only() {
        let mut nbt = NbtMap::new();
        nbt.insert("Text1".to_owned(), string_nbt("hello"));
        nbt.insert("Text2".to_owned(), string_nbt(""));
        nbt.insert("Text4".to_owned(), string_nbt("world"));
        nbt.insert("Color".to_owned(), string_nbt("brown"));
        nbt.insert("GlowingText".to_owned(), NbtValue::Byte(1));
        let block = applied(&nbt);
        assert_eq!(property(&block, "text1"), Some("hello"));
        assert_eq!(property(&block, "text2"), Some(""));
        assert_eq!(property(&block, "text3"), Some(""));
        assert_eq!(property(&block, "text4"), Some("world"));
        assert_eq!(property(&block, "color"), Some("gold"));
        assert_eq!(property(&block, "glowing"), Some("true"));
        assert_eq!(property(&block, "back_text1"), None);
        assert_eq!(property(&block, "back_color"), None);
        assert_eq!(property(&block, "back_glowing"), None);
    }

    #[test]
    fn reads_nbt_text_components() {
        let mut first = NbtMap::new();
        first.insert("text".to_owned(), string_nbt("one"));
        first.insert("color".to_owned(), string_nbt("red"));
        let mut child = NbtMap::new();
        child.insert("text".to_owned(), string_nbt(" two"));
        first.insert(
            "extra".to_owned(),
            NbtValue::List(vec![NbtValue::Compound(child)]),
        );

        let mut wrapped = NbtMap::new();
        wrapped.insert(
            "".to_owned(),
            NbtValue::List(vec![
                string_nbt(" four"),
                NbtValue::Compound({
                    let mut child = NbtMap::new();
                    child.insert("text".to_owned(), string_nbt(" five"));
                    child
                }),
                NbtValue::Compound({
                    let mut literal = NbtMap::new();
                    literal.insert("".to_owned(), string_nbt(" six"));
                    literal
                }),
            ]),
        );
        let mut second = NbtMap::new();
        second.insert("text".to_owned(), string_nbt("three"));
        second.insert("extra".to_owned(), NbtValue::Compound(wrapped));

        let nbt = sign_nbt(
            Some(front(
                [
                    NbtValue::Compound(first),
                    NbtValue::Compound(second),
                    NbtValue::Int(42),
                    string_nbt("\"six\""),
                ],
                "black",
                false,
            )),
            None,
        );
        let block = applied(&nbt);
        let first: serde_json::Value =
            serde_json::from_str(property(&block, "text1").unwrap()).unwrap();
        assert_eq!(first["text"], "one");
        assert_eq!(first["color"], "red");
        assert_eq!(first["extra"][0]["text"], " two");
        let second: serde_json::Value =
            serde_json::from_str(property(&block, "text2").unwrap()).unwrap();
        assert_eq!(second["text"], "three");
        assert_eq!(
            second["extra"],
            serde_json::json!([" four", {"text": " five"}, " six"]),
            "an empty-key compound wraps a mixed component list and literals"
        );
        assert_eq!(property(&block, "text3"), Some("\"42\""));
        assert_eq!(property(&block, "text4"), Some("\"six\""));
    }

    #[test]
    fn escaped_text_stays_valid_json() {
        let mut component = NbtMap::new();
        component.insert(
            "text".to_owned(),
            string_nbt("quote \" slash \\ tab \t newline \n"),
        );
        let mut numeric = NbtMap::new();
        numeric.insert("text".to_owned(), NbtValue::Int(7));
        let nbt = sign_nbt(
            Some(front(
                [
                    NbtValue::Compound(component),
                    NbtValue::Compound(numeric),
                    string_nbt(""),
                    string_nbt(""),
                ],
                "black",
                false,
            )),
            None,
        );
        let block = applied(&nbt);
        let value: serde_json::Value =
            serde_json::from_str(property(&block, "text1").unwrap()).unwrap();
        assert_eq!(value["text"], "quote \" slash \\ tab \t newline \n");
        let value: serde_json::Value =
            serde_json::from_str(property(&block, "text2").unwrap()).unwrap();
        assert_eq!(value["text"], "7");
    }

    #[test]
    fn oversized_lines_leave_their_slots_empty() {
        let oversized = "a".repeat(MAX_LINE_BYTES + 1);
        let mut component = NbtMap::new();
        component.insert("text".to_owned(), string_nbt(&oversized));
        let nbt = sign_nbt(
            Some(front(
                [
                    string_nbt(&oversized),
                    NbtValue::Compound(component),
                    string_nbt("{\"text\":\"kept\"}"),
                    string_nbt(""),
                ],
                "black",
                false,
            )),
            None,
        );
        let block = applied(&nbt);
        assert_eq!(
            property(&block, "text1"),
            Some(""),
            "a raw string over the bound is dropped"
        );
        assert_eq!(
            property(&block, "text2"),
            Some(""),
            "a component over the bound is dropped"
        );
        assert_eq!(
            property(&block, "text3"),
            Some("{\"text\":\"kept\"}"),
            "the line below keeps its slot"
        );
        assert_eq!(property(&block, "text4"), Some(""));
    }

    #[test]
    fn a_blank_sign_is_not_rendered() {
        assert_eq!(
            read(&sign_nbt(
                Some(front(
                    [
                        string_nbt(""),
                        string_nbt(""),
                        string_nbt(""),
                        string_nbt("")
                    ],
                    "black",
                    false,
                )),
                Some(front(
                    [
                        string_nbt(""),
                        string_nbt(""),
                        string_nbt(""),
                        string_nbt("")
                    ],
                    "black",
                    false,
                )),
            )),
            None
        );
        assert_eq!(
            read(&sign_nbt(
                None,
                Some(front(
                    [
                        string_nbt(&"a".repeat(MAX_LINE_BYTES + 1)),
                        string_nbt(""),
                        string_nbt(""),
                        string_nbt(""),
                    ],
                    "black",
                    false,
                )),
            )),
            None,
            "an oversized line leaves the board blank"
        );
    }

    #[test]
    fn recognizes_every_sign_block() {
        for name in [
            "minecraft:oak_sign",
            "minecraft:oak_wall_sign",
            "oak_hanging_sign",
            "oak_wall_hanging_sign",
        ] {
            assert!(is_sign(name), "{name}");
        }
        assert!(!is_sign("minecraft:oak_planks"));
        assert!(!is_sign("minecraft:sign_post"));
    }
}
