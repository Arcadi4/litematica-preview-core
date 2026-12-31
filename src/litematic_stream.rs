//! Two gzip passes: retain only preview metadata, then decode packed spans in
//! file order. Neither pass owns the expanded document or a BlockStates array.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom};

use flate2::bufread::MultiGzDecoder;
use nucleation::block_entity::BlockEntity;
use nucleation::formats::limits::DecodeLimits;
use nucleation::meshing::player_heads::{self, PlayerProfile};
use nucleation::{BlockState, BoundingBox, Entity};
use quartz_nbt::{NbtCompound, NbtList, NbtTag, io::Flavor};
use schematic_mesher::BlockPosition;

use crate::meshing::{CompactBlocks, CompactBlocksBuilder, PaletteEntry};
use crate::parallel::BATCH_BLOCKS;
use crate::sign_text::{self, SignText};

const BUFFER_SIZE: usize = 64 * 1024;
/// Checkpoint packed input every 4 MiB. The 64 KiB reader buffer avoids an IPC
/// acknowledgement for every fill.
const CHECKPOINT_BYTES: usize = 4 * 1024 * 1024;
// A group of 64 indices occupies exactly `bits` NBT longs at any width.
// The palette length comes from a positive signed 32-bit NBT list count.
const GROUP: usize = 64;
const MAX_GROUP_BYTES: usize = i32::BITS as usize * 8;
/// A sign board holds four lines; rows past this are not read into the board.
const SIGN_LINES: usize = 4;
/// NBT retained for one block entity's sign boards. Larger component trees are
/// still scanned in file order but dropped, so a hostile board cannot inflate
/// the preview.
const SIGN_RETAIN_BYTES: usize = 16 * 1024;
/// Deepest NBT level at which a sign text component is retained. Real
/// components nest a few levels; deeper fields are skipped without recursion.
const SIGN_COMPONENT_DEPTH: usize = 32;

type Position = (i32, i32, i32);
type Tiles = Result<HashSet<Position>, String>;

#[derive(Clone, Copy)]
struct PackedSpan {
    offset: usize,
    longs: usize,
}

struct RegionFields {
    coordinates: NbtCompound,
    palette: Option<Result<Vec<BlockState>, String>>,
    packed: Option<PackedSpan>,
    entities: Vec<Entity>,
    entity_count: usize,
    tiles: Tiles,
    tile_count: usize,
    profiles: Vec<(Position, PlayerProfile)>,
    signs: Vec<(Position, SignText)>,
}

impl Default for RegionFields {
    fn default() -> Self {
        Self {
            coordinates: NbtCompound::new(),
            palette: None,
            packed: None,
            entities: Vec::new(),
            entity_count: 0,
            tiles: Ok(HashSet::new()),
            tile_count: 0,
            profiles: Vec::new(),
            signs: Vec::new(),
        }
    }
}
struct Regions {
    // The first serialized name is the default even for a non-compound value;
    // repeated names replace values without changing this order.
    entries: Vec<(String, Option<RegionFields>)>,
}

struct PreparedRegion {
    min: Position,
    width: usize,
    plane: usize,
    volume: usize,
    bits: u32,
    packed: PackedSpan,
    palette: Vec<BlockState>,
    mapping: Vec<PaletteEntry>,
    heads: HashMap<Position, PlayerProfile>,
    signs: HashMap<Position, SignText>,
    source: usize,
}

struct Input<'a, F, R> {
    reader: BufReader<R>,
    limits: &'a DecodeLimits,
    current: &'a F,
    offset: usize,
    next_check: usize,
    cancelled: bool,
}

impl<'a, F: Fn() -> Result<(), String>, R: Read> Input<'a, F, R> {
    fn new(reader: R, limits: &'a DecodeLimits, current: &'a F) -> Self {
        Self {
            reader: BufReader::with_capacity(BUFFER_SIZE, reader),
            limits,
            current,
            offset: 0,
            next_check: 0,
            cancelled: false,
        }
    }

    fn poll(&mut self) -> Result<(), String> {
        if self.offset >= self.next_check {
            if let Err(error) = (self.current)() {
                self.cancelled = true;
                return Err(error);
            }
            self.next_check = self.offset.saturating_add(CHECKPOINT_BYTES);
        }
        Ok(())
    }

    fn advance(&mut self, count: usize) -> Result<(), String> {
        self.offset = self
            .offset
            .checked_add(count)
            .ok_or("decompressed size overflow")?;
        if self.offset > self.limits.max_decompressed_bytes {
            return Err("decompressed byte limit exceeded".into());
        }
        Ok(())
    }

    fn bytes(&mut self, bytes: &mut [u8]) -> Result<(), String> {
        self.poll()?;
        self.reader
            .read_exact(bytes)
            .map_err(|error| error.to_string())?;
        self.advance(bytes.len())
    }

    #[inline]
    fn number<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut bytes = [0; N];
        self.bytes(&mut bytes)?;
        Ok(bytes)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.number::<1>()?[0])
    }

    fn skip(&mut self, mut count: usize) -> Result<(), String> {
        while count != 0 {
            self.poll()?;
            let available = self.reader.fill_buf().map_err(|error| error.to_string())?;
            if available.is_empty() {
                return Err("truncated NBT payload".into());
            }
            let take = count.min(available.len());
            self.reader.consume(take);
            self.advance(take)?;
            count -= take;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        // Reading to actual gzip EOF, not merely TAG_End, checks CRC/ISIZE and
        // truncation even when the document has an unused expanded suffix.
        loop {
            self.poll()?;
            let count = self
                .reader
                .fill_buf()
                .map_err(|error| error.to_string())?
                .len();
            if count == 0 {
                return Ok(());
            }
            self.reader.consume(count);
            self.advance(count)?;
        }
    }
}

#[derive(Clone, Copy)]
enum Keep {
    None,
    Metadata { header_only: bool },
    Count,
    Triple,
    State,
    Properties,
    Entity,
    EntityData,
    Item,
    Tile,
    TileProfile,
    ProfileUuid,
    ProfileProperties,
    ProfileProperty,
    ProfileTextureList,
    ProfileTexture,
    SignBoard,
    SignMessages,
    SignMessage,
    SignComponent,
    SignComponentText,
    SignComponentColor,
    String,
    Int,
    Long,
    SmallInt,
    Byte,
    Position,
    TilePosition,
    Rotation,
    Pose,
    Armor,
}

impl Keep {
    fn field(self, name: &str) -> Self {
        match self {
            Self::Metadata { header_only } => match name {
                "Name" | "Author" | "Description" => Self::String,
                "TimeCreated" | "TimeModified" => Self::Long,
                "EnclosingSize" if header_only => Self::Triple,
                "RegionCount" | "TotalBlocks" if header_only => Self::Count,
                _ => Self::None,
            },
            Self::Triple if matches!(name, "x" | "y" | "z") => Self::Int,
            Self::State => match name {
                "Name" | "id" => Self::String,
                "Properties" | "properties" => Self::Properties,
                _ => Self::None,
            },
            Self::Properties => Self::String,
            Self::Entity => match name {
                "id" | "Id" => Self::String,
                "Pos" => Self::Position,
                "NBT" => Self::EntityData,
                _ => Self::EntityData.field(name),
            },
            Self::EntityData => match name {
                "Rotation" => Self::Rotation,
                "Item" => Self::Item,
                "IsBaby" | "Color" | "Facing" | "ItemRotation" => Self::Byte,
                "Age" => Self::Int,
                "RightArmPose" | "LeftArmPose" | "RightLegPose" | "LeftLegPose" | "HeadPose"
                | "BodyPose" => Self::Pose,
                "ArmorItems" => Self::Armor,
                _ => Self::None,
            },
            Self::Item if name == "id" => Self::String,
            Self::Tile => match name {
                "Pos" => Self::TilePosition,
                "x" | "y" | "z" => Self::SmallInt,
                "profile" | "SkullOwner" => Self::TileProfile,
                "front_text" | "back_text" => Self::SignBoard,
                "Text1" | "Text2" | "Text3" | "Text4" => Self::SignMessage,
                "Color" => Self::SignComponentColor,
                "GlowingText" => Self::Byte,
                _ => Self::None,
            },
            Self::SignBoard => match name {
                "messages" => Self::SignMessages,
                "color" => Self::SignComponentColor,
                "has_glowing_text" => Self::Byte,
                _ => Self::None,
            },
            // A modern message row is an NBT text component: a compound with
            // `text`, `extra`, and `color`, a nested list of components, or a
            // literal string. NBT spells a literal component as a string under
            // the empty key, and a mixed component list under the empty key of
            // a compound.
            Self::SignMessage | Self::SignComponent => match name {
                "text" => Self::SignComponentText,
                "" => Self::SignComponent,
                "extra" | "with" => Self::SignComponent,
                "color" => Self::SignComponentColor,
                _ => Self::None,
            },
            Self::TileProfile => match name {
                "id" | "name" | "Name" | "texture" | "model" => Self::String,
                "Id" => Self::ProfileUuid,
                "properties" | "Properties" => Self::ProfileProperties,
                _ => Self::None,
            },
            Self::ProfileProperties => match name {
                "textures" => Self::ProfileTextureList,
                _ => Self::None,
            },
            Self::ProfileProperty => match name {
                "name" | "Name" | "value" | "Value" => Self::String,
                _ => Self::None,
            },
            Self::ProfileTexture => match name {
                "Value" | "value" => Self::String,
                _ => Self::None,
            },
            _ => Self::None,
        }
    }

    /// Whether this selection belongs to a sign board and therefore spends the
    /// block entity's bounded sign budget.
    fn retains_sign(self) -> bool {
        matches!(
            self,
            Self::SignBoard
                | Self::SignMessages
                | Self::SignMessage
                | Self::SignComponent
                | Self::SignComponentText
                | Self::SignComponentColor
        )
    }

    /// A numeric tag in a text component renders as its decimal text.
    fn is_sign_number(self) -> bool {
        matches!(
            self,
            Self::SignMessage | Self::SignComponent | Self::SignComponentText
        )
    }
}

struct Scan<'a, F, R> {
    input: Input<'a, F, R>,
    regions: Option<Regions>,
    nodes: usize,
    recognized: bool,
    // Remaining NBT bytes retained for the current block entity's sign boards.
    sign_budget: usize,
    // A sign component outgrew the budget, so its whole row reads as blank.
    sign_overflow: bool,
    // At most one NBT string (u16 length) plus a tiny synthetic root header.
    string: Vec<u8>,
}

impl<'a, F: Fn() -> Result<(), String>, R: Read> Scan<'a, F, R> {
    fn new(input: Input<'a, F, R>) -> Self {
        Self {
            input,
            regions: None,
            nodes: 0,
            recognized: false,
            sign_budget: 0,
            sign_overflow: false,
            string: Vec::new(),
        }
    }

    fn node(&mut self, depth: usize) -> Result<(), String> {
        self.nodes = self.nodes.checked_add(1).ok_or("NBT node count overflow")?;
        if depth > self.input.limits.max_nbt_depth || self.nodes > self.input.limits.max_nbt_nodes {
            return Err("NBT depth or node limit exceeded".into());
        }
        Ok(())
    }

    fn count(&mut self) -> Result<usize, String> {
        let count = i32::from_be_bytes(self.input.number()?);
        if count < 0 || count as usize > self.input.limits.max_nbt_collection_items {
            return Err("NBT collection limit exceeded".into());
        }
        Ok(count as usize)
    }

    fn string_length(&mut self) -> Result<usize, String> {
        let length = u16::from_be_bytes(self.input.number()?) as usize;
        if length > self.input.limits.max_nbt_string_bytes {
            return Err("NBT string limit exceeded".into());
        }
        Ok(length)
    }

    fn string(&mut self, retain: bool) -> Result<Option<String>, String> {
        let length = self.string_length()?;
        if !retain {
            self.input.skip(length)?;
            return Ok(None);
        }
        self.read_string(length).map(Some)
    }

    /// One sign string. A whole board row longer than the board can show keeps
    /// its slot but is blank. A nested component that outgrows the block
    /// entity's budget marks its row blank, so a truncated component cannot
    /// still render as visible text.
    fn sign_string(&mut self, row: bool) -> Result<Option<String>, String> {
        let length = self.string_length()?;
        if row && length > sign_text::MAX_LINE_BYTES {
            self.input.skip(length)?;
            return Ok(Some(String::new()));
        }
        if !self.spend_sign(length) {
            self.input.skip(length)?;
            self.sign_overflow |= !row;
            return Ok(Some(String::new()));
        }
        self.read_string(length).map(Some)
    }

    fn read_string(&mut self, length: usize) -> Result<String, String> {
        let needed = length + 4;
        self.string.clear();
        self.string
            .try_reserve(needed)
            .map_err(|error| error.to_string())?;
        self.string.resize(needed, 0);
        self.string[0] = 10;
        self.string[1..3].copy_from_slice(&(length as u16).to_be_bytes());
        self.input.bytes(&mut self.string[3..3 + length])?;
        if let Ok(text) = std::str::from_utf8(&self.string[3..3 + length]) {
            let mut result = String::new();
            result
                .try_reserve_exact(text.len())
                .map_err(|error| error.to_string())?;
            result.push_str(text);
            return Ok(result);
        }
        // Fall back to Quartz's Java CESU-8 root-name decoder for invalid UTF-8.
        let (_, text) =
            quartz_nbt::io::read_nbt(&mut Cursor::new(&self.string), Flavor::Uncompressed)
                .map_err(|error| error.to_string())?;
        Ok(text)
    }

    fn spend_sign(&mut self, bytes: usize) -> bool {
        match self.sign_budget.checked_sub(bytes) {
            Some(remaining) => {
                self.sign_budget = remaining;
                true
            }
            None => false,
        }
    }

    fn field_tag(&mut self, count: &mut usize) -> Result<Option<u8>, String> {
        let tag = self.input.byte()?;
        if tag == 0 {
            return Ok(None);
        }
        *count = count.checked_add(1).ok_or("NBT compound size overflow")?;
        if *count > self.input.limits.max_nbt_collection_items {
            return Err("NBT collection limit exceeded".into());
        }
        Ok(Some(tag))
    }

    fn next_field(&mut self, count: &mut usize) -> Result<Option<(u8, String)>, String> {
        let Some(tag) = self.field_tag(count)? else {
            return Ok(None);
        };
        let name = self.string(true)?.expect("retained NBT name");
        Ok(Some((tag, name)))
    }

    fn list(&mut self) -> Result<(u8, usize), String> {
        let child = self.input.byte()?;
        let count = self.count()?;
        if child > 12 || (child == 0 && count != 0) {
            return Err("invalid NBT list tag".into());
        }
        if count > self.input.limits.max_nbt_nodes.saturating_sub(self.nodes) {
            return Err("NBT node limit exceeded".into());
        }
        Ok((child, count))
    }

    fn payload(&mut self, tag: u8, depth: usize, keep: Keep) -> Result<Option<NbtTag>, String> {
        self.node(depth)?;
        match tag {
            1 => {
                let value = self.input.byte()? as i8;
                Ok(
                    (matches!(keep, Keep::SmallInt | Keep::Byte) || keep.is_sign_number())
                        .then_some(NbtTag::Byte(value)),
                )
            }
            2 => {
                let value = i16::from_be_bytes(self.input.number()?);
                Ok((matches!(keep, Keep::SmallInt) || keep.is_sign_number())
                    .then_some(NbtTag::Short(value)))
            }
            3 => {
                let value = i32::from_be_bytes(self.input.number()?);
                Ok((matches!(keep, Keep::Int | Keep::SmallInt | Keep::Count)
                    || keep.is_sign_number())
                .then_some(NbtTag::Int(value)))
            }
            4 => {
                let value = i64::from_be_bytes(self.input.number()?);
                Ok(
                    (matches!(keep, Keep::Long | Keep::Count) || keep.is_sign_number())
                        .then_some(NbtTag::Long(value)),
                )
            }
            5 => {
                let value = f32::from_be_bytes(self.input.number()?);
                Ok(keep.is_sign_number().then_some(NbtTag::Float(value)))
            }
            6 => {
                let value = f64::from_be_bytes(self.input.number()?);
                Ok(keep.is_sign_number().then_some(NbtTag::Double(value)))
            }
            7 | 11 | 12 => {
                let count = self.count()?;
                // Text components are never arrays, so a row holding one cannot
                // render the same visible text as the dense reader.
                if keep.retains_sign() {
                    self.sign_overflow = true;
                }
                let width = match tag {
                    7 => 1,
                    11 => 4,
                    _ => 8,
                };
                let bytes = count.checked_mul(width).ok_or("NBT array size overflow")?;
                if tag == 11 && matches!(keep, Keep::ProfileUuid) {
                    if count == 4 {
                        let mut values = Vec::new();
                        values
                            .try_reserve_exact(4)
                            .map_err(|error| error.to_string())?;
                        for _ in 0..4 {
                            values.push(i32::from_be_bytes(self.input.number()?));
                        }
                        Ok(Some(NbtTag::IntArray(values)))
                    } else {
                        self.input.skip(bytes)?;
                        Ok(None)
                    }
                } else if tag == 11 && matches!(keep, Keep::TilePosition) {
                    let mut values = Vec::new();
                    values
                        .try_reserve_exact(count.min(3))
                        .map_err(|error| error.to_string())?;
                    for _ in 0..count.min(3) {
                        values.push(i32::from_be_bytes(self.input.number()?));
                    }
                    self.input.skip(bytes - values.len() * 4)?;
                    Ok(Some(NbtTag::IntArray(values)))
                } else {
                    self.input.skip(bytes)?;
                    Ok(None)
                }
            }
            8 => {
                let text = if keep.retains_sign() {
                    self.sign_string(matches!(keep, Keep::SignMessage))?
                } else {
                    self.string(matches!(
                        keep,
                        Keep::String
                            | Keep::TileProfile
                            | Keep::ProfileUuid
                            | Keep::ProfileProperty
                            | Keep::ProfileTexture
                    ))?
                };
                Ok(text.map(NbtTag::String))
            }
            9 => {
                let (child, count) = self.list()?;
                if matches!(keep, Keep::None) && count != 0 && matches!(child, 1..=6) {
                    let width = match child {
                        1 => 1,
                        2 => 2,
                        3 | 5 => 4,
                        _ => 8,
                    };
                    // list() checked the node budget for all children at this depth.
                    self.node(depth + 1)?;
                    self.nodes += count - 1;
                    self.input
                        .skip(count.checked_mul(width).ok_or("NBT list size overflow")?)?;
                    return Ok(None);
                }
                let take = match keep {
                    Keep::Position if child == 6 && count == 3 => 3,
                    Keep::Rotation if child == 5 => count.min(1),
                    Keep::Pose if child == 5 => count,
                    Keep::Armor if child == 10 => count.min(4),
                    _ => 0,
                };
                let element = match keep {
                    Keep::ProfileProperties => Keep::ProfileProperty,
                    Keep::ProfileTextureList => Keep::ProfileTexture,
                    Keep::SignMessages => Keep::SignMessage,
                    Keep::SignMessage | Keep::SignComponent => Keep::SignComponent,
                    _ => Keep::None,
                };
                // A board has four rows; rows past them are scanned and dropped.
                let limit = if matches!(keep, Keep::SignMessages) {
                    count.min(SIGN_LINES)
                } else {
                    count
                };
                // Deeper component lists are scanned but not retained.
                let sign = keep.retains_sign() && depth <= SIGN_COMPONENT_DEPTH;
                let row = matches!(keep, Keep::SignMessages);
                if keep.retains_sign() && !sign {
                    self.sign_overflow = true;
                }
                let element = if keep.retains_sign() && !sign {
                    Keep::None
                } else {
                    element
                };
                let mut values = Vec::new();
                for index in 0..count {
                    if index >= limit {
                        self.payload(child, depth + 1, Keep::None)?;
                        continue;
                    }
                    if sign && !self.spend_sign(1) {
                        self.payload(child, depth + 1, Keep::None)?;
                        if row {
                            values.try_reserve(1).map_err(|error| error.to_string())?;
                            values.push(NbtTag::String(String::new()));
                        } else {
                            self.sign_overflow = true;
                        }
                        continue;
                    }
                    if row {
                        self.sign_overflow = false;
                    }
                    let value = if index < take && matches!(child, 5 | 6) {
                        self.node(depth + 1)?;
                        Some(if child == 5 {
                            NbtTag::Float(f32::from_be_bytes(self.input.number()?))
                        } else {
                            NbtTag::Double(f64::from_be_bytes(self.input.number()?))
                        })
                    } else {
                        self.payload(
                            child,
                            depth + 1,
                            if index < take { Keep::Item } else { element },
                        )?
                    };
                    // A row or component that cannot be retained keeps a blank
                    // string in its slot instead of shifting later content.
                    let value = match value {
                        Some(value) => value,
                        None if sign => NbtTag::String(String::new()),
                        None => continue,
                    };
                    let value = if row && self.sign_overflow {
                        NbtTag::String(String::new())
                    } else {
                        value
                    };
                    values.try_reserve(1).map_err(|error| error.to_string())?;
                    values.push(value);
                }
                Ok((take != 0 || !matches!(element, Keep::None))
                    .then(|| NbtTag::List(NbtList::from(values))))
            }
            10 => {
                let retained = matches!(
                    keep,
                    Keep::Metadata { .. }
                        | Keep::Triple
                        | Keep::State
                        | Keep::Properties
                        | Keep::Entity
                        | Keep::EntityData
                        | Keep::Item
                        | Keep::Tile
                        | Keep::TileProfile
                        | Keep::ProfileProperties
                        | Keep::ProfileProperty
                        | Keep::ProfileTexture
                        | Keep::SignBoard
                        | Keep::SignMessage
                        | Keep::SignComponent
                );
                let retain = retained
                    && (!keep.retains_sign()
                        || (depth <= SIGN_COMPONENT_DEPTH && self.spend_sign(1)));
                if keep.retains_sign() && !retain {
                    self.sign_overflow = true;
                }
                let mut count = 0;
                if !retain {
                    while let Some(child) = self.field_tag(&mut count)? {
                        self.string(false)?;
                        self.payload(child, depth + 1, Keep::None)?;
                    }
                    return Ok(None);
                }
                let mut compound = NbtCompound::new();
                while let Some((child, name)) = self.next_field(&mut count)? {
                    let selection = keep.field(&name);
                    let value = self.payload(child, depth + 1, selection)?;
                    if let Some(value) = value {
                        compound
                            .inner_mut()
                            .try_reserve(1)
                            .map_err(|error| error.to_string())?;
                        compound.insert(name, value);
                    } else {
                        // Later fields replace earlier fields regardless of type.
                        compound.inner_mut().shift_remove(&name);
                    }
                }
                Ok(Some(NbtTag::Compound(compound)))
            }
            _ => Err("invalid NBT tag".into()),
        }
    }

    fn palette(&mut self, depth: usize) -> Result<Result<Vec<BlockState>, String>, String> {
        self.node(depth)?;
        let (child, count) = self.list()?;
        let mut palette = Vec::new();
        let mut invalid = if count == 0 || count > self.input.limits.max_palette_entries {
            Some("empty palette or palette limit exceeded".to_string())
        } else {
            None
        };
        for _ in 0..count {
            let state = self.payload(child, depth + 1, Keep::State)?;
            if invalid.is_none() {
                match state {
                    Some(NbtTag::Compound(state)) => match BlockState::from_nbt(&state) {
                        Ok(state) => {
                            palette.try_reserve(1).map_err(|error| error.to_string())?;
                            palette.push(state);
                        }
                        Err(error) => invalid = Some(error),
                    },
                    _ => invalid = Some("invalid palette state".into()),
                }
            }
        }
        Ok(match invalid {
            Some(error) => Err(error),
            None => Ok(palette),
        })
    }

    fn entities(
        &mut self,
        depth: usize,
        tiles: bool,
        fields: &mut RegionFields,
    ) -> Result<(), String> {
        self.node(depth)?;
        let (child, count) = self.list()?;
        if tiles {
            fields.tile_count = count;
            fields.tiles = Ok(HashSet::new());
        } else {
            fields.entity_count = count;
            fields.entities.clear();
        }
        for _ in 0..count {
            if tiles {
                self.sign_budget = SIGN_RETAIN_BYTES;
                self.sign_overflow = false;
            }
            let value = self.payload(
                child,
                depth + 1,
                if tiles { Keep::Tile } else { Keep::Entity },
            )?;
            if let Some(NbtTag::Compound(entity)) = value {
                if tiles {
                    let position = super::block_entity_position(&entity);
                    match (&mut fields.tiles, position) {
                        (Ok(positions), Ok(position)) => {
                            positions
                                .try_reserve(1)
                                .map_err(|error| error.to_string())?;
                            positions.insert(position);
                            let block_entity = BlockEntity::from_nbt(&entity);
                            if let Some(profile) =
                                player_heads::read_profile(block_entity.nbt.as_ref())
                            {
                                fields
                                    .profiles
                                    .try_reserve(1)
                                    .map_err(|error| error.to_string())?;
                                fields.profiles.push((position, profile));
                            }
                            if let Some(text) = sign_text::read(block_entity.nbt.as_ref()) {
                                fields
                                    .signs
                                    .try_reserve(1)
                                    .map_err(|error| error.to_string())?;
                                fields.signs.push((position, text));
                            }
                        }
                        (result @ Ok(_), Err(error)) => *result = Err(error),
                        _ => {}
                    }
                } else if let Ok(entity) = Entity::from_nbt(&entity) {
                    fields
                        .entities
                        .try_reserve(1)
                        .map_err(|error| error.to_string())?;
                    fields.entities.push(entity);
                }
            }
        }
        Ok(())
    }

    fn region(&mut self, depth: usize) -> Result<RegionFields, String> {
        self.node(depth)?;
        let mut fields = RegionFields {
            tiles: Ok(HashSet::new()),
            ..RegionFields::default()
        };
        let mut count = 0;
        while let Some((tag, name)) = self.next_field(&mut count)? {
            match (name.as_str(), tag) {
                ("Position" | "Size", _) => {
                    if let Some(value) = self.payload(tag, depth + 1, Keep::Triple)? {
                        fields.coordinates.insert(name, value);
                    } else {
                        fields.coordinates.inner_mut().shift_remove(&name);
                    }
                }
                ("BlockStatePalette", 9) => fields.palette = Some(self.palette(depth + 1)?),
                ("BlockStates", 12) => {
                    self.node(depth + 1)?;
                    let longs = self.count()?;
                    fields.packed = Some(PackedSpan {
                        offset: self.input.offset,
                        longs,
                    });
                    self.input
                        .skip(longs.checked_mul(8).ok_or("NBT array size overflow")?)?;
                }
                ("Entities", 9) => self.entities(depth + 1, false, &mut fields)?,
                ("TileEntities", 9) => self.entities(depth + 1, true, &mut fields)?,
                _ => {
                    self.payload(tag, depth + 1, Keep::None)?;
                    match name.as_str() {
                        "BlockStatePalette" => fields.palette = None,
                        "BlockStates" => fields.packed = None,
                        "Entities" => {
                            fields.entities.clear();
                            fields.entity_count = 0;
                        }
                        "TileEntities" => {
                            fields.tiles = Ok(HashSet::new());
                            fields.tile_count = 0;
                            fields.profiles.clear();
                            fields.signs.clear();
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(fields)
    }

    fn regions(&mut self, depth: usize) -> Result<Regions, String> {
        self.node(depth)?;
        let mut indices: HashMap<String, usize> = HashMap::new();
        let mut regions = Regions {
            entries: Vec::new(),
        };
        let mut count = 0;
        while let Some((tag, name)) = self.next_field(&mut count)? {
            let region = if tag == 10 {
                Some(self.region(depth + 1)?)
            } else {
                self.payload(tag, depth + 1, Keep::None)?;
                None
            };
            if let Some(&index) = indices.get(&name) {
                regions.entries[index].1 = region;
            } else {
                indices.try_reserve(1).map_err(|error| error.to_string())?;
                indices.insert(name.clone(), regions.entries.len());
                regions
                    .entries
                    .try_reserve(1)
                    .map_err(|error| error.to_string())?;
                regions.entries.push((name, region));
            }
        }
        Ok(regions)
    }

    fn root(&mut self, header_only: bool) -> Result<Option<crate::LitematicHeader>, String> {
        if self.input.byte()? != 10 {
            return Err("root NBT is not a compound".into());
        }
        self.string(false)?;
        self.node(0)?;
        let mut metadata = None;
        let mut header = crate::LitematicHeader {
            format: "Litematica",
            ..Default::default()
        };
        let mut count = 0;
        while let Some((tag, name)) = self.next_field(&mut count)? {
            match name.as_str() {
                "Regions" if !header_only => {
                    self.recognized = true;
                    if tag == 10 {
                        self.regions = Some(self.regions(1)?);
                    } else {
                        self.regions = None;
                        self.payload(tag, 1, Keep::None)?;
                    }
                }
                "Metadata" => {
                    metadata = self.payload(tag, 1, Keep::Metadata { header_only })?;
                    if header_only {
                        break;
                    }
                }
                "Version" | "MinecraftDataVersion" => {
                    let value = match self.payload(tag, 1, Keep::Int)? {
                        Some(NbtTag::Int(value)) => Some(value),
                        _ => None,
                    };
                    if name == "Version" {
                        header.format_version = value;
                    } else {
                        header.data_version = value;
                    }
                }
                _ => {
                    self.payload(tag, 1, Keep::None)?;
                }
            }
        }
        if !header_only {
            self.input.finish()?;
            if !self.recognized {
                return Ok(None);
            }
        }
        let Some(NbtTag::Compound(mut metadata)) = metadata else {
            return Err("missing Litematic Metadata compound".into());
        };
        if header_only {
            let count = |key: &str| match metadata.inner().get(key) {
                Some(NbtTag::Int(value)) => u64::try_from(*value).ok(),
                Some(NbtTag::Long(value)) => u64::try_from(*value).ok(),
                _ => None,
            };
            header.blocks = count("TotalBlocks");
            header.region_count = count("RegionCount");
            header.dimensions = super::triple(&metadata, "EnclosingSize")
                .ok()
                .map(|(x, y, z)| [x, y, z])
                .filter(|size| size.iter().all(|axis| *axis > 0));
        }
        let mut text = |key: &str| match metadata.inner_mut().shift_remove(key) {
            Some(NbtTag::String(value)) => Some(value),
            _ => None,
        };
        header.name = text("Name");
        header.author = text("Author");
        header.description = text("Description");
        header.created_ms = metadata.get::<_, i64>("TimeCreated").ok();
        header.modified_ms = metadata.get::<_, i64>("TimeModified").ok();
        Ok(Some(header))
    }
}

/// Read a Litematic hover header without decoding blocks or entities. At most
/// 4 MiB of compressed input and 32 MiB of expanded NBT are read, because many
/// files store `Metadata` after `Regions`. Skipped data is not retained.
/// Returns `None` on a read error or if `Metadata` ends beyond either limit.
/// Stops at the end of `Metadata`; this does not validate the rest of the file.
pub fn read_litematic_metadata(reader: impl Read) -> Option<crate::LitematicHeader> {
    let compressed = BufReader::new(reader.take(4 << 20));
    let expanded = MultiGzDecoder::new(compressed).take(32 << 20);
    let limits = DecodeLimits::default();
    let input = Input::new(expanded, &limits, &|| Ok(()));
    Scan::new(input).root(true).ok().flatten()
}

pub(super) fn read(
    data: &[u8],
    limits: &DecodeLimits,
    chunk_size: Option<i32>,
    thread_count: Option<u8>,
    speed_first: bool,
    current: &impl Fn() -> Result<(), String>,
) -> Result<Option<CompactBlocks>, String> {
    current()?;
    limits
        .check_input(data)
        .map_err(|error| error.to_string())?;
    if !data.starts_with(&[0x1f, 0x8b]) {
        return Ok(None);
    }
    let Some((builder, prepared)) = scan(data, limits, chunk_size, current)? else {
        return Ok(None);
    };
    decode_spans(
        data,
        limits,
        builder,
        prepared,
        thread_count,
        speed_first,
        current,
    )
    .map(Some)
}

pub(in crate::decode) fn read_seekable(
    mut reader: impl Read + Seek,
    limits: &DecodeLimits,
    options: crate::PreviewOptions,
    current: &impl Fn() -> Result<(), String>,
) -> Result<Option<CompactBlocks>, String> {
    let length = reader.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    if length > limits.max_input_bytes as u64 {
        return Err("input byte limit exceeded".into());
    }
    reader.rewind().map_err(|e| e.to_string())?;
    let mut input = BufReader::with_capacity(BUFFER_SIZE, (&mut reader).take(length));
    let mut magic = [0; 2];
    if length < 2 {
        return Ok(None);
    }
    input.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if magic != [0x1f, 0x8b] {
        return Ok(None);
    }
    let data = Cursor::new(magic).chain(input);
    let Some((mut builder, prepared)) =
        scan(data, limits, options.chunk_size.map(i32::from), current)?
    else {
        return Ok(None);
    };
    current()?;
    reader.rewind().map_err(|e| e.to_string())?;
    builder.retain_rows();
    decode_spans(
        BufReader::with_capacity(BUFFER_SIZE, reader.take(length)),
        limits,
        builder,
        prepared,
        options.thread_count,
        options.speed_first,
        current,
    )
    .map(Some)
}

fn scan(
    data: impl BufRead,
    limits: &DecodeLimits,
    chunk_size: Option<i32>,
    current: &impl Fn() -> Result<(), String>,
) -> Result<Option<(CompactBlocksBuilder, Vec<PreparedRegion>)>, String> {
    let mut scan = Scan::new(Input::new(MultiGzDecoder::new(data), limits, current));
    let header = match scan.root(false) {
        Ok(Some(header)) => header,
        Ok(None) => return Ok(None),
        Err(error) if scan.recognized || scan.input.cancelled => return Err(error),
        Err(_) => return Ok(None),
    };
    let regions = scan
        .regions
        .take()
        .ok_or("missing Litematic Regions compound")?;
    drop(scan);
    current()?;
    let mut builder = CompactBlocksBuilder::new(chunk_size)?;
    builder.metadata = crate::SchematicMetadata {
        format: header.format,
        name: header.name,
        author: header.author,
        description: header.description,
        created_ms: header.created_ms,
        modified_ms: header.modified_ms,
        data_version: header.data_version,
        format_version: header.format_version,
        region_count: Some(0),
        ..Default::default()
    };
    let mut prepared = prepare(regions, limits, current, &mut builder)?;
    prepared.sort_unstable_by_key(|region| region.packed.offset);
    Ok(Some((builder, prepared)))
}

fn decode_spans(
    data: impl BufRead,
    limits: &DecodeLimits,
    mut builder: CompactBlocksBuilder,
    prepared: Vec<PreparedRegion>,
    thread_count: Option<u8>,
    speed_first: bool,
    current: &impl Fn() -> Result<(), String>,
) -> Result<CompactBlocks, String> {
    let mut input = Input::new(MultiGzDecoder::new(data), limits, current);
    for region in prepared {
        current()?;
        input.skip(
            region
                .packed
                .offset
                .checked_sub(input.offset)
                .ok_or("overlapping packed spans")?,
        )?;
        builder.set_source_rank(region.source);
        let packed = Packed::new(&region);
        // One task needs no worker. Preserve the parallel head-before-sign
        // insertion order even for a small region containing both.
        if let Some(count) = thread_count
            && (region.volume > BATCH_BLOCKS
                || !region.heads.is_empty() && !region.signs.is_empty())
        {
            packed.visit_parallel(
                &mut input,
                &mut builder,
                usize::from(count),
                speed_first,
                current,
            )?;
        } else {
            packed.visit(&mut input, &mut builder)?;
        }
    }
    input.finish()?;
    current()?;
    Ok(builder.finish())
}

fn prepare(
    mut regions: Regions,
    limits: &DecodeLimits,
    current: &impl Fn() -> Result<(), String>,
    builder: &mut CompactBlocksBuilder,
) -> Result<Vec<PreparedRegion>, String> {
    if regions.entries.len() > limits.max_regions {
        return Err("region limit exceeded".into());
    }
    let has_default = regions
        .entries
        .first()
        .is_some_and(|(_, fields)| fields.is_some());
    // Count the synthetic default only when the first serialized region is absent
    // or non-compound.
    let mut total_volume = usize::from(!has_default);
    let mut region_count = usize::from(!has_default);
    let mut total_entities = 0usize;
    let mut total_tiles = 0usize;
    if let Some((_, rest)) = regions.entries.split_first_mut() {
        rest.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
    }
    let mut prepared = Vec::new();
    for (_, fields) in regions.entries {
        current()?;
        let Some(fields) = fields else {
            continue;
        };
        region_count = region_count.checked_add(1).ok_or("region count overflow")?;
        let origin = super::triple(&fields.coordinates, "Position")?;
        let size = super::triple(&fields.coordinates, "Size")?;
        let width = i64::from(size.0).unsigned_abs() as usize;
        let length = i64::from(size.2).unsigned_abs() as usize;
        let volume = limits
            .check_dimensions((width as i64, i64::from(size.1).abs(), length as i64))
            .map_err(|error| error.to_string())?;
        let bounds = BoundingBox::try_from_position_and_size(origin, size)?;
        let min = bounds.min;
        builder.record_region(bounds, fields.entities.len());
        total_volume = total_volume
            .checked_add(volume)
            .ok_or("total volume overflow")?;
        if total_volume > limits.max_volume || region_count > limits.max_regions {
            return Err("total region or volume limit exceeded".into());
        }
        let palette = fields
            .palette
            .ok_or("missing Litematic BlockStatePalette")??;
        let bits = (palette.len() - 1).bit_width().max(2);
        let packed = fields.packed.ok_or("missing Litematic BlockStates")?;
        let total_bits = volume
            .checked_mul(bits as usize)
            .ok_or("packed state size overflow")?;
        let longs = total_bits
            .checked_add(63)
            .ok_or("packed state size overflow")?
            / 64;
        if packed.longs != longs {
            return Err("packed state length does not match region volume".into());
        }
        total_entities = total_entities
            .checked_add(fields.entity_count)
            .ok_or("entity count overflow")?;
        total_tiles = total_tiles
            .checked_add(fields.tile_count)
            .ok_or("block-entity count overflow")?;
        if total_entities > limits.max_entities || total_tiles > limits.max_block_entities {
            return Err("entity or block-entity limit exceeded".into());
        }
        builder.begin_source()?;
        let source = builder.source_rank();
        let mapping = builder.register_palette(&palette)?;
        // Give this region's entities a later source rank than its blocks.
        builder.begin_source()?;
        for mut entity in fields.entities {
            current()?;
            entity.position.0 += f64::from(origin.0);
            entity.position.1 += f64::from(origin.1);
            entity.position.2 += f64::from(origin.2);
            builder.push_entity(&entity)?;
        }
        let tiles = fields.tiles?;
        for &position in &tiles {
            current()?;
            super::offset_position(position, min)?;
        }
        builder.add_block_entities(tiles.len())?;
        let mut heads = HashMap::new();
        for (position, profile) in fields.profiles {
            heads.insert(super::offset_position(position, min)?, profile);
        }
        let mut signs = HashMap::new();
        for (position, text) in fields.signs {
            signs.insert(super::offset_position(position, min)?, text);
        }
        prepared.try_reserve(1).map_err(|error| error.to_string())?;
        prepared.push(PreparedRegion {
            min,
            width,
            plane: width
                .checked_mul(length)
                .ok_or("region plane size overflow")?,
            volume,
            bits,
            packed,
            palette,
            mapping,
            heads,
            signs,
            source,
        });
    }
    if total_volume > limits.max_volume || region_count > limits.max_regions {
        return Err("default region exceeds region or volume limit".into());
    }
    Ok(prepared)
}

struct Packed<'a> {
    region: &'a PreparedRegion,
    air: Option<usize>,
    air_group: [u8; MAX_GROUP_BYTES],
}

enum Block<'a> {
    Plain(u32, i32),
    Head(&'a BlockState, &'a PlayerProfile),
    Sign(&'a BlockState, &'a SignText),
}

impl<'a> Packed<'a> {
    fn new(region: &'a PreparedRegion) -> Self {
        let air = region
            .palette
            .iter()
            .position(|state| state.name == "minecraft:air" && state.properties.is_empty());
        let mut air_group = [0; MAX_GROUP_BYTES];
        if let Some(index) = air.filter(|&index| index != 0) {
            // Fill enough bits for a whole word starting at any phase of
            // the repeating index. NBT longs are big-endian, indices low first.
            let mut repeated = index as u128;
            let mut filled = region.bits;
            while filled < 128 {
                repeated |= repeated << filled;
                filled *= 2;
            }
            let (words, _) = air_group.as_chunks_mut::<8>();
            for (i, word) in words[..region.bits as usize].iter_mut().enumerate() {
                let phase = i * 64 % region.bits as usize;
                *word = ((repeated >> phase) as u64).to_be_bytes();
            }
        }
        Self {
            region,
            air,
            air_group,
        }
    }

    /// Visit at most one task of non-air groups. Empty space costs a byte
    /// comparison, not a job, a decoded vector or a callback per cell.
    fn groups<F: Fn() -> Result<(), String>>(
        &self,
        input: &mut Input<'_, F, impl Read>,
        start: &mut usize,
        mut emit: impl FnMut(usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut scratch = [0; MAX_GROUP_BYTES];
        let mut active = 0;
        let region = self.region;
        while *start < region.volume && active < BATCH_BLOCKS {
            if (*start).is_multiple_of(BUFFER_SIZE) {
                (input.current)()?;
            }
            let count = (region.volume - *start).min(GROUP);
            let len = (count * region.bits as usize).div_ceil(64) * 8;
            input.poll()?;
            let available = input.reader.fill_buf().map_err(|e| e.to_string())?;
            let buffered = available.len() >= len;
            let bytes = if buffered {
                &available[..len]
            } else {
                // Only a group straddling a reader boundary needs a copy.
                input
                    .reader
                    .read_exact(&mut scratch[..len])
                    .map_err(|e| e.to_string())?;
                &scratch[..len]
            };
            if self.air.is_none() || bytes != &self.air_group[..len] {
                emit(*start, bytes)?;
                active += count;
            }
            if buffered {
                input.reader.consume(len);
            }
            input.advance(len)?;
            *start += count;
            // Parallel insertion groups heads before signs within each
            // original source window. Never combine those windows if mixed.
            if (*start).is_multiple_of(BATCH_BLOCKS)
                && !region.heads.is_empty()
                && !region.signs.is_empty()
            {
                break;
            }
        }
        Ok(())
    }

    fn unpack(
        &self,
        start: usize,
        bytes: &[u8],
        mut emit: impl FnMut(BlockPosition, Block<'a>) -> Result<(), String>,
    ) -> Result<(), String> {
        let region = self.region;
        let bits = region.bits;
        let mask = (1u64 << bits) - 1;
        let mut words = bytes.as_chunks::<8>().0.iter();
        let mut word = 0u64;
        let mut remaining = 0u32;
        let count = (region.volume - start).min(GROUP);
        let mut index = start;
        while index < start + count {
            let cell = index;
            index += 1;
            let value = if remaining >= bits {
                let value = word;
                word >>= bits;
                remaining -= bits;
                value
            } else {
                let next = u64::from_be_bytes(*words.next().ok_or("truncated packed group")?);
                let value = word | (next << remaining);
                let used = bits - remaining;
                word = next >> used;
                remaining = 64 - used;
                value
            };
            let id = (value & mask) as usize;
            if Some(id) == self.air {
                continue;
            }
            let state = region
                .palette
                .get(id)
                .ok_or("packed block palette index out of range")?;
            let plane_index = cell % region.plane;
            let position = BlockPosition::new(
                region.min.0 + (plane_index % region.width) as i32,
                region.min.1 + (cell / region.plane) as i32,
                region.min.2 + (plane_index / region.width) as i32,
            );
            let block = if !region.heads.is_empty()
                && player_heads::is_player_head(&state.name)
                && let Some(profile) = region.heads.get(&(position.x, position.y, position.z))
            {
                Block::Head(state, profile)
            } else if !region.signs.is_empty()
                && sign_text::is_sign(&state.name)
                && let Some(text) = region.signs.get(&(position.x, position.y, position.z))
            {
                Block::Sign(state, text)
            } else {
                // Equal adjacent packed fields share one X span. Boards and
                // heads can have different block entities at every position.
                let mut width = 1;
                if remaining >= bits
                    && (region.heads.is_empty() || !player_heads::is_player_head(&state.name))
                    && (region.signs.is_empty() || !sign_text::is_sign(&state.name))
                {
                    let different = word ^ ((word << bits) | (id as u64));
                    let equal = (different.trailing_zeros().min(remaining) / bits) as usize;
                    let extra = equal
                        .min(start + count - index)
                        .min(region.width - plane_index % region.width - 1);
                    width += extra;
                    index += extra;
                    let consumed = extra as u32 * bits;
                    word >>= consumed;
                    remaining -= consumed;
                }
                Block::Plain(id as u32, width as i32)
            };
            emit(position, block)?;
        }
        Ok(())
    }

    fn visit<F: Fn() -> Result<(), String>>(
        &self,
        input: &mut Input<'_, F, impl Read>,
        builder: &mut CompactBlocksBuilder,
    ) -> Result<(), String> {
        let mut start = 0;
        while start < self.region.volume {
            self.groups(input, &mut start, |offset, bytes| {
                self.unpack(offset, bytes, |position, block| match block {
                    Block::Plain(id, count) => {
                        builder.push_row(position, &self.region.mapping[id as usize], count)
                    }
                    Block::Head(state, profile) => {
                        builder.push_head(position, state, profile, true)
                    }
                    Block::Sign(state, text) => builder.push_sign(position, state, text, true),
                })
            })?;
        }
        Ok(())
    }

    fn visit_parallel<F: Fn() -> Result<(), String>>(
        &self,
        input: &mut Input<'_, F, impl Read>,
        builder: &mut CompactBlocksBuilder,
        workers: usize,
        speed_first: bool,
        current: &F,
    ) -> Result<(), String> {
        let mut start = 0;
        let group_bytes = self.region.bits as usize * 8;
        let jobs = std::iter::from_fn(|| {
            if start == self.region.volume {
                return None;
            }
            let mut offsets = Vec::new();
            let mut packed = Vec::new();
            let result = self.groups(input, &mut start, |offset, bytes| {
                if offsets.is_empty() {
                    offsets
                        .try_reserve_exact(BATCH_BLOCKS / GROUP)
                        .map_err(|e| e.to_string())?;
                    packed
                        .try_reserve_exact(BATCH_BLOCKS / GROUP * group_bytes)
                        .map_err(|e| e.to_string())?;
                }
                offsets.push(offset);
                packed.extend_from_slice(bytes);
                Ok(())
            });
            Some(result.map(|()| (offsets, packed)))
        });
        crate::parallel::ordered(
            jobs,
            workers.min(self.region.volume.div_ceil(BATCH_BLOCKS)),
            speed_first,
            |(offsets, packed), cancelled| {
                let mut blocks = Vec::new();
                blocks
                    .try_reserve(offsets.len())
                    .map_err(|e| e.to_string())?;
                let mut heads = Vec::new();
                let mut signs = Vec::new();
                for (offset, bytes) in offsets.into_iter().zip(packed.chunks(group_bytes)) {
                    crate::parallel::check_cancelled(cancelled)?;
                    self.unpack(offset, bytes, |position, block| {
                        match block {
                            Block::Plain(id, count) => {
                                blocks.try_reserve(1).map_err(|e| e.to_string())?;
                                blocks.push((position, id, count));
                            }
                            Block::Head(state, profile) => heads.push((position, state, profile)),
                            Block::Sign(state, text) => signs.push((position, state, text)),
                        }
                        Ok(())
                    })?;
                }
                Ok((blocks, heads, signs))
            },
            |(blocks, heads, signs)| {
                for (position, id, count) in blocks {
                    builder.push_row(position, &self.region.mapping[id as usize], count)?;
                }
                for (position, state, profile) in heads {
                    builder.push_head(position, state, profile, true)?;
                }
                for (position, state, text) in signs {
                    builder.push_sign(position, state, text, true)?;
                }
                Ok(())
            },
            current,
        )
    }
}
