//! Bounded block-light and sky-light propagation for the shader vertex layout.
//!
//! Light travels at most [`REACH`] cells, except sky light falling straight
//! down an unobstructed column, which [`SkyTops`] answers for the whole build.
//! A grid padded by `REACH` therefore holds exact levels for its inner volume
//! and the cells touching it, so adjacent meshes agree along a seam.

use nucleation::blockpedia::{self, physics};
use rustc_hash::FxHashMap;
use schematic_mesher::mesher::lighting::{block_opacity, emission_level};
use schematic_mesher::mesher::liquid;
use schematic_mesher::{BlockPosition, Direction, InputBlock};
use std::cell::RefCell;
use std::collections::VecDeque;

use super::EntityInstance;

/// Margin, in cells, that a lit volume needs around the cells it is read for.
pub(crate) const REACH: i32 = 15;

/// Half-open light volume for all drawn cells, including entity-only chunks.
pub(crate) fn volume(
    blocks: &[(BlockPosition, u32)],
    entities: &[EntityInstance],
) -> ([i32; 3], [i32; 3]) {
    let mut min = [i32::MAX; 3];
    let mut max = [i32::MIN; 3];
    let cells = blocks.iter().map(|(position, _)| *position);
    for cell in cells.chain(entities.iter().map(|entity| entity.cell)) {
        for (axis, value) in [cell.x, cell.y, cell.z].into_iter().enumerate() {
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    (
        min.map(|value| value.saturating_sub(REACH)),
        max.map(|value| value.saturating_add(REACH + 1)),
    )
}

const FULL: u8 = 15;

/// Largest grid worth allocating, at three bytes per cell.
const MAX_CELLS: usize = 1 << 26;

/// Offset from a block's centre at which a vertex counts as lying on the
/// block's boundary. The slack covers `f32` error and overlay offsets, and is
/// narrower than 1/16 block.
const EDGE: f32 = 0.5 - 1.0 / 256.0;

/// Smallest dominant normal component of a face that counts as axis-aligned.
const ALIGNED: f32 = 0.999;

/// How one block state takes part in light propagation.
#[derive(Clone, Copy)]
pub(crate) struct LightCell {
    /// 0..=15.
    pub emission: u8,
    /// 0..=15.
    pub opacity: u8,
    /// The sides no light crosses because the shape covers them completely,
    /// one bit per [`Direction`] in declaration order. Blocks of opacity 15 stop
    /// light on their own and leave this 0.
    pub faces: u8,
    /// Whether the game draws no face against it, whatever its textures are.
    pub occludes: bool,
}

impl LightCell {
    /// Highest cell denied full sky by this block. A bottom face leaves the
    /// block's own cell in the sky but stops light falling through it.
    pub(crate) fn sky_top(self, y: i32) -> Option<i32> {
        if self.opacity > 0 || self.faces & face(Direction::Up) != 0 {
            Some(y)
        } else if self.faces & face(Direction::Down) != 0 {
            Some(y.saturating_sub(1))
        } else {
            None
        }
    }
}

pub(crate) fn light_cell(block: &InputBlock) -> LightCell {
    LightCell {
        emission: emission(block),
        opacity: opacity(block),
        faces: faces(block),
        occludes: occludes(block),
    }
}

fn occludes(block: &InputBlock) -> bool {
    physics::lookup(&block.name, |key| property(block, key))
        .is_some_and(|facts| facts.full_cube() && facts.can_occlude())
}

const fn face(side: Direction) -> u8 {
    1 << side as u8
}

fn property<'a>(block: &'a InputBlock, key: &str) -> Option<&'a str> {
    block.properties.get(key).map(String::as_str)
}

fn emission(block: &InputBlock) -> u8 {
    let id = block.block_id();
    let lit = |level: u8| {
        if property(block, "lit") == Some("true") {
            level
        } else {
            0
        }
    };
    let number = |key: &str| property(block, key).and_then(|value| value.parse::<u8>().ok());
    match id {
        "light" => number("level").unwrap_or(FULL).min(FULL),
        "redstone_ore" | "deepslate_redstone_ore" => lit(9),
        "trial_spawner" => match property(block, "trial_spawner_state") {
            Some("waiting_for_players") => 4,
            Some("active" | "waiting_for_reward_ejection" | "ejecting_reward") => 8,
            _ => 0,
        },
        "vault" => match property(block, "vault_state") {
            Some("active" | "unlocking" | "ejecting") => 12,
            _ => 6,
        },
        "respawn_anchor" => match number("charges").unwrap_or(0) {
            0 => 0,
            charges => charges.min(4) * 4 - 1,
        },
        "cave_vines" | "cave_vines_plant" => {
            if property(block, "berries") == Some("true") {
                14
            } else {
                0
            }
        }
        // `emission_level` overflows on counts no real state has.
        "sea_pickle" => {
            if liquid::is_waterlogged(block) {
                3 + 3 * number("pickles").unwrap_or(1).clamp(1, 4)
            } else {
                0
            }
        }
        _ if id.ends_with("candle_cake") => lit(3),
        _ if id.ends_with("candle") => lit(3 * number("candles").unwrap_or(1).clamp(1, 4)),
        _ if id.ends_with("copper_bulb") => lit(match id.trim_start_matches("waxed_") {
            "copper_bulb" => 15,
            "exposed_copper_bulb" => 12,
            "weathered_copper_bulb" => 8,
            _ => 4,
        }),
        // The registry knows newer emitters, but only their default state.
        _ => match blockpedia::get_block(&block.name) {
            Some(facts)
                if facts.emit_light > 0
                    && facts.default_state.iter().all(|(key, _)| *key != "lit") =>
            {
                facts.emit_light
            }
            _ => emission_level(block),
        },
    }
}

fn opacity(block: &InputBlock) -> u8 {
    let id = block.block_id();
    let facts = physics::lookup(&block.name, |key| property(block, key));
    let dry = if occludes(block) || id == "tinted_glass" {
        FULL
    } else {
        // `block_opacity` reports every block it does not know as solid.
        match (block_opacity(block), facts) {
            (FULL, Some(facts)) => {
                let dims = facts.full_cube() && !id.ends_with("copper_grate");
                u8::from(dims || matches!(id, "lava" | "powder_snow"))
            }
            (FULL, None) if partial_shape(id) => 0,
            (opacity, _) => opacity,
        }
    };
    dry.max(u8::from(liquid::is_waterlogged(block)))
}

fn faces(block: &InputBlock) -> u8 {
    let id = block.block_id();
    let facing = || {
        property(block, "facing")
            .and_then(Direction::from_str)
            .unwrap_or(Direction::North)
    };
    match id {
        "farmland" | "dirt_path" | "grass_path" | "snow" | "daylight_detector"
        | "enchanting_table" | "lectern" | "stonecutter" | "end_portal_frame" => {
            face(Direction::Down)
        }
        "piston_head" => face(facing()),
        "piston" | "sticky_piston" if property(block, "extended") == Some("true") => {
            face(facing().opposite())
        }
        _ if id.ends_with("_slab") => match property(block, "type") {
            Some("double") => 0,
            Some("top") => face(Direction::Up),
            _ => face(Direction::Down),
        },
        _ if id.ends_with("_stairs") => {
            let half = match property(block, "half") {
                Some("top") => face(Direction::Up),
                _ => face(Direction::Down),
            };
            let back = facing();
            half | match property(block, "shape") {
                Some("outer_left" | "outer_right") => 0,
                Some("inner_left") => face(back) | face(back.rotate_y(-90)),
                Some("inner_right") => face(back) | face(back.rotate_y(90)),
                _ => face(back),
            }
        }
        _ => 0,
    }
}

/// Whether an ID the registry lacks, from a mod or an older version, names a
/// shape that never fills its cell.
fn partial_shape(id: &str) -> bool {
    const SHAPES: [&str; 22] = [
        "stairs",
        "fence",
        "gate",
        "wall",
        "door",
        "trapdoor",
        "pane",
        "bars",
        "chain",
        "cauldron",
        "hopper",
        "anvil",
        "chest",
        "bed",
        "head",
        "skull",
        "banner",
        "campfire",
        "scaffolding",
        "farmland",
        "path",
        "grass",
    ];
    SHAPES.iter().any(|shape| {
        id.strip_suffix(shape)
            .is_some_and(|rest| rest.is_empty() || rest.ends_with('_'))
    })
}

const TILE_BITS: u32 = 4;
const TILE_MASK: i32 = (1 << TILE_BITS) - 1;
const TILE_COLUMNS: usize = 1 << (2 * TILE_BITS);

/// Heights in Anvil layer order (z, then x). `None` means unobstructed sky.
pub(crate) type SkyTile = [Option<i32>; TILE_COLUMNS];

/// Borrow the heights of a 16×16 tile, or leave the whole tile open to sky.
pub(crate) trait Sky {
    fn heights(&self, tile: (i32, i32)) -> Option<&SkyTile>;
}

/// Per column, the height above which every cell has sky light 15. Collect it
/// from the whole build, not from one lit volume.
pub(crate) struct SkyTops {
    tiles: FxHashMap<(i32, i32), usize>,
    tops: Vec<SkyTile>,
}

impl Sky for SkyTops {
    fn heights(&self, tile: (i32, i32)) -> Option<&SkyTile> {
        self.tiles.get(&tile).map(|&index| &self.tops[index])
    }
}

impl SkyTops {
    pub(crate) fn collect(blocks: impl Iterator<Item = (BlockPosition, LightCell)>) -> Self {
        let mut tiles = FxHashMap::default();
        let mut tops = Vec::new();
        // Blocks arrive in runs along x, so most share the previous tile.
        let mut last = None;
        for (cell, light) in blocks {
            let Some(y) = light.sky_top(cell.y) else {
                continue;
            };
            let key = Self::tile(cell.x, cell.z);
            let tile = match last {
                Some((previous, tile)) if previous == key => tile,
                _ => *tiles.entry(key).or_insert_with(|| {
                    tops.push([None; TILE_COLUMNS]);
                    tops.len() - 1
                }),
            };
            last = Some((key, tile));
            let top = &mut tops[tile][Self::column(cell.x, cell.z)];
            *top = (*top).max(Some(y));
        }
        Self { tiles, tops }
    }

    fn tile(x: i32, z: i32) -> (i32, i32) {
        (x >> TILE_BITS, z >> TILE_BITS)
    }

    fn column(x: i32, z: i32) -> usize {
        (((z & TILE_MASK) << TILE_BITS) | (x & TILE_MASK)) as usize
    }
}

const BLOCK: u32 = 4;
const SKY: u32 = 0;

/// A [`LightCell`] packed as emission, opacity, faces and whether it occludes, from the low
/// bits up.
#[derive(Clone, Copy)]
struct Matter(u16);

impl Matter {
    const AIR: Self = Self(0);
    const SOLID: Self = Self((FULL as u16) << 4);

    fn new(cell: LightCell) -> Self {
        Self(
            u16::from(cell.occludes) << 14
                | u16::from(cell.faces) << 8
                | u16::from(cell.opacity) << 4
                | u16::from(cell.emission),
        )
    }

    fn occludes(self) -> bool {
        self.0 >> 14 != 0
    }

    fn emission(self) -> u8 {
        self.0 as u8 & FULL
    }

    fn opacity(self) -> u8 {
        self.0 as u8 >> 4
    }

    fn is_solid(self) -> bool {
        self.opacity() == FULL
    }

    /// Whether a full face separates this cell from `next`, its neighbour on `side`.
    fn sealed_from(self, next: Self, side: Direction) -> bool {
        let faces = |matter: Self| (matter.0 >> 8) as u8 & 0x3f;
        faces(self) & face(side) != 0 || faces(next) & face(side.opposite()) != 0
    }
}

/// Light levels of a box of cells. Cells are stored y first, then z, then x,
/// inside a one-cell solid border that stops propagation without bounds checks.
pub(crate) struct LightGrid {
    min: [i32; 3],
    size: [usize; 3],
    /// Index distance to the neighbour on each side, by [`Direction`].
    steps: [isize; 6],
    /// Block light in the high nibble, sky light in the low one.
    light: Vec<u8>,
    matter: Vec<Matter>,
}

impl LightGrid {
    /// Light the cells `min..max`, which include the [`REACH`] margin; `max` is
    /// exclusive. Blocks outside are ignored. `sky` must cover every column of
    /// the volume, including blocks above it.
    ///
    /// Each step costs `max(1, opacity)` of the cell entered, and none crosses a
    /// full face of either cell. Only sky light of level 15 falling through
    /// opacity 0 is free, as in the game. A volume too large to allocate yields a
    /// grid that is fully sky-lit.
    pub(crate) fn flood(
        min: [i32; 3],
        max: [i32; 3],
        blocks: impl Iterator<Item = (BlockPosition, LightCell)>,
        sky: &impl Sky,
    ) -> Self {
        let Some((size, cells)) = grid_size(min, max) else {
            return Self {
                min,
                size: [0; 3],
                steps: [0; 6],
                light: Vec::new(),
                matter: Vec::new(),
            };
        };
        let row = (size[1] + 2) as isize;
        let plane = row * (size[2] + 2) as isize;
        let mut grid = Self {
            min,
            size,
            steps: [-1, 1, -row, row, -plane, plane],
            light: vec![0; cells],
            matter: vec![Matter::SOLID; cells],
        };
        for x in 0..size[0] {
            for z in 0..size[2] {
                let column = grid.offset([x, 0, z]);
                grid.matter[column..column + size[1]].fill(Matter::AIR);
            }
        }

        let mut queue = VecDeque::new();
        for (position, cell) in blocks {
            let Some(index) = grid.index(position) else {
                continue;
            };
            grid.matter[index] = Matter::new(cell);
            if cell.emission > 0 {
                grid.light[index] = cell.emission << BLOCK;
                queue.push_back(index as u32);
            }
        }
        grid.spread::<BLOCK>(&mut queue);

        grid.seed_sky(sky, &mut queue);
        grid.spread::<SKY>(&mut queue);
        grid
    }

    /// Fill the open part of every column, then light the darker cells beside
    /// and below it. Lit cells never enter the queue themselves.
    fn seed_sky(&mut self, sky: &impl Sky, queue: &mut VecDeque<u32>) {
        let [width, height, depth] = self.size;
        // The lowest open cell of each column, `height` when there is none.
        let mut floors = Vec::with_capacity(width * depth);
        for x in 0..width {
            let world_x = self.min[0] + x as i32;
            let mut tile = None;
            for z in 0..depth {
                let world_z = self.min[2] + z as i32;
                if z == 0 || world_z & TILE_MASK == 0 {
                    tile = sky.heights(SkyTops::tile(world_x, world_z));
                }
                let top = tile.and_then(|heights| heights[SkyTops::column(world_x, world_z)]);
                let floor = top.map_or(0, |top| {
                    let above = i64::from(top) + 1 - i64::from(self.min[1]);
                    above.clamp(0, height as i64) as usize
                });
                let column = self.offset([x, 0, z]);
                for light in &mut self.light[column + floor..column + height] {
                    *light |= FULL << SKY;
                }
                floors.push(floor);
            }
        }
        for x in 0..width {
            for z in 0..depth {
                let floor = floors[x * depth + z];
                if floor == height {
                    continue;
                }
                let column = self.offset([x, 0, z]);
                self.enter::<SKY>(column + floor, Direction::Down, FULL, queue);
                for side in [
                    Direction::North,
                    Direction::South,
                    Direction::West,
                    Direction::East,
                ] {
                    let (dx, _, dz) = side.offset();
                    let x = x.wrapping_add_signed(dx as isize);
                    let z = z.wrapping_add_signed(dz as isize);
                    if x >= width || z >= depth {
                        continue;
                    }
                    for y in floor..floors[x * depth + z] {
                        self.enter::<SKY>(column + y, side, FULL, queue);
                    }
                }
            }
        }
    }

    fn spread<const CHANNEL: u32>(&mut self, queue: &mut VecDeque<u32>) {
        while let Some(index) = queue.pop_front() {
            let index = index as usize;
            let level = (self.light[index] >> CHANNEL) & FULL;
            for side in Direction::ALL {
                self.enter::<CHANNEL>(index, side, level, queue);
            }
        }
    }

    /// Carry light of `level` from a cell into its neighbour on `side`.
    #[inline]
    fn enter<const CHANNEL: u32>(
        &mut self,
        from: usize,
        side: Direction,
        level: u8,
        queue: &mut VecDeque<u32>,
    ) {
        let index = from.wrapping_add_signed(self.steps[side as usize]);
        let matter = self.matter[index];
        let level = level.saturating_sub(matter.opacity().max(1));
        let light = self.light[index];
        if level > (light >> CHANNEL) & FULL && !self.matter[from].sealed_from(matter, side) {
            self.light[index] = (light & !(FULL << CHANNEL)) | (level << CHANNEL);
            if level > 1 {
                queue.push_back(index as u32);
            }
        }
    }

    fn offset(&self, [x, y, z]: [usize; 3]) -> usize {
        ((x + 1) * (self.size[2] + 2) + z + 1) * (self.size[1] + 2) + y + 1
    }

    fn index(&self, cell: BlockPosition) -> Option<usize> {
        let mut relative = [0; 3];
        for (axis, value) in [cell.x, cell.y, cell.z].into_iter().enumerate() {
            let distance = i64::from(value) - i64::from(self.min[axis]);
            relative[axis] = usize::try_from(distance)
                .ok()
                .filter(|distance| *distance < self.size[axis])?;
        }
        Some(self.offset(relative))
    }

    /// Block and sky light of a cell, `(0, 15)` outside the grid.
    pub(crate) fn at(&self, cell: BlockPosition) -> (u8, u8) {
        self.index(cell).map_or((0, FULL), |index| {
            let light = self.light[index];
            (light >> BLOCK, light & FULL)
        })
    }

    fn matter(&self, cell: BlockPosition) -> Matter {
        self.index(cell)
            .map_or(Matter::AIR, |index| self.matter[index])
    }

    /// The neighbour on `side`, unless it is solid or behind a full face.
    fn open_neighbor(&self, cell: BlockPosition, side: Direction) -> Option<BlockPosition> {
        let next = cell.neighbor(side);
        let matter = self.matter(next);
        (!matter.is_solid() && !self.matter(cell).sealed_from(matter, side)).then_some(next)
    }

    /// Smooth block and sky light of a vertex of `block`, each level / 15.
    ///
    /// `position` is in core coordinates, with block centres on integers. An
    /// axis-aligned face on the block's boundary is lit by the cell in front of
    /// it, any other face by the block's own cell; if that cell is solid, the
    /// other one takes its place. At the edges and corners of the block an
    /// axis-aligned face averages that cell with the up-to-three others around
    /// the vertex in the same layer, as far as light passes to them: the diagonal
    /// one counts only when it is open to one of the two beside it. Block light
    /// is at least the emission of `block`.
    pub(crate) fn vertex(
        &self,
        block: BlockPosition,
        position: [f32; 3],
        normal: [f32; 3],
    ) -> [f32; 2] {
        let offset = [
            position[0] - block.x as f32,
            position[1] - block.y as f32,
            position[2] - block.z as f32,
        ];
        let mut axis = 0;
        for other in 1..3 {
            if normal[other].abs() > normal[axis].abs() {
                axis = other;
            }
        }
        let aligned = normal[axis].abs() >= ALIGNED;
        let flush = aligned && offset[axis] * normal[axis].signum() >= EDGE;
        let front = block.neighbor(toward(axis, normal[axis]));
        let candidates = if flush {
            [front, block]
        } else {
            [block, front]
        };

        let emission = f32::from(self.matter(block).emission());
        let Some(centre) = candidates
            .into_iter()
            .find(|cell| !self.matter(*cell).is_solid())
        else {
            return [emission / f32::from(FULL), 0.0];
        };

        let mut around = [Some(centre), None, None, None];
        if aligned {
            let edge =
                |axis: usize| (offset[axis].abs() >= EDGE).then(|| toward(axis, offset[axis]));
            let (first, second) = (edge((axis + 1) % 3), edge((axis + 2) % 3));
            let beside = |side: Option<Direction>| self.open_neighbor(centre, side?);
            let beyond = |cell: Option<BlockPosition>, side: Option<Direction>| {
                self.open_neighbor(cell?, side?)
            };
            around[1] = beside(first);
            around[2] = beside(second);
            around[3] = beyond(around[1], second).or_else(|| beyond(around[2], first));
        }
        let (mut block_sum, mut sky_sum, mut count) = (0.0, 0.0, 0.0);
        for cell in around.into_iter().flatten() {
            let (block, sky) = self.at(cell);
            block_sum += f32::from(block);
            sky_sum += f32::from(sky);
            count += 1.0;
        }
        [(block_sum / count).max(emission), sky_sum / count].map(|level| level / f32::from(FULL))
    }
}

/// The light one mesh reads.
pub(crate) enum Light<'a> {
    Grid(LightGrid),
    Tiles(LightTiles<'a>),
}

impl<'a> Light<'a> {
    /// Light the cells `min..max` as [`LightGrid::flood`] does, or in tiles when
    /// they are too many for one grid. Both give the same levels.
    pub(crate) fn new(
        min: [i32; 3],
        max: [i32; 3],
        blocks: impl Iterator<Item = (BlockPosition, LightCell)>,
        sky: &'a SkyTops,
    ) -> Self {
        if grid_size(min, max).is_some() {
            Self::Grid(LightGrid::flood(min, max, blocks, sky))
        } else {
            Self::Tiles(LightTiles::new(min, max, blocks, sky))
        }
    }

    fn read<T>(&self, block: BlockPosition, read: impl FnOnce(&LightGrid) -> T) -> T {
        match self {
            Self::Grid(grid) => read(grid),
            Self::Tiles(tiles) => tiles.read(block, read),
        }
    }

    /// See [`LightGrid::vertex`].
    pub(crate) fn vertex(
        &self,
        block: BlockPosition,
        position: [f32; 3],
        normal: [f32; 3],
    ) -> [f32; 2] {
        self.read(block, |grid| grid.vertex(block, position, normal))
    }

    /// Whether the neighbour of `block` on `side` hides the face between them.
    pub(crate) fn is_occluded(&self, block: BlockPosition, side: Direction) -> bool {
        let next = block.neighbor(side);
        self.read(block, |grid| grid.matter(next).occludes())
    }

    /// A cut between two light-blocking cells has no open side for vertex
    /// sampling. This includes tinted glass, which does not cull model faces.
    pub(crate) fn solid_boundary(&self, block: BlockPosition, side: Direction) -> bool {
        self.read(block, |grid| {
            grid.matter(block).is_solid() && grid.matter(block.neighbor(side)).is_solid()
        })
    }
}

const SECTION_BITS: u32 = 4;
const LIGHT_TILE_BITS: u32 = 7;

/// The tile of [`LightTiles`] a cell belongs to.
pub(crate) fn light_tile(cell: BlockPosition) -> [i32; 3] {
    [cell.x, cell.y, cell.z].map(|value| value >> LIGHT_TILE_BITS)
}

/// Light of a volume too large for one grid. It floods a tile with its [`REACH`]
/// margin when a block needs it and keeps only the last one, so read the
/// blocks in the order of [`light_tile`].
pub(crate) struct LightTiles<'a> {
    min: [i32; 3],
    max: [i32; 3],
    /// The blocks of each 16-cell cube, by their index in it.
    sections: FxHashMap<[i32; 3], Vec<(u16, LightCell)>>,
    sky: &'a SkyTops,
    lit: RefCell<Option<([i32; 3], LightGrid)>>,
}

impl<'a> LightTiles<'a> {
    fn new(
        min: [i32; 3],
        max: [i32; 3],
        blocks: impl Iterator<Item = (BlockPosition, LightCell)>,
        sky: &'a SkyTops,
    ) -> Self {
        let mut sections: FxHashMap<_, Vec<_>> = FxHashMap::default();
        for (cell, light) in blocks {
            let cell = [cell.x, cell.y, cell.z];
            let index = cell.into_iter().fold(0, |index, value| {
                index << SECTION_BITS | (value & ((1 << SECTION_BITS) - 1)) as u16
            });
            sections
                .entry(cell.map(|value| value >> SECTION_BITS))
                .or_default()
                .push((index, light));
        }
        Self {
            min,
            max,
            sections,
            sky,
            lit: RefCell::new(None),
        }
    }

    /// Reads the grid around `block`.
    fn read<T>(&self, block: BlockPosition, read: impl FnOnce(&LightGrid) -> T) -> T {
        let tile = light_tile(block);
        let mut lit = self.lit.borrow_mut();
        if lit.as_ref().is_some_and(|(last, _)| *last != tile) {
            *lit = None;
        }
        let (_, grid) = lit.get_or_insert_with(|| (tile, self.flood(tile)));
        read(grid)
    }

    fn flood(&self, tile: [i32; 3]) -> LightGrid {
        let first = tile.map(|value| value << LIGHT_TILE_BITS);
        let min = [0, 1, 2].map(|axis| first[axis].saturating_sub(REACH).max(self.min[axis]));
        let max = [0, 1, 2].map(|axis| {
            let last = first[axis] + ((1 << LIGHT_TILE_BITS) - 1);
            last.saturating_add(REACH + 1).min(self.max[axis])
        });
        let [xs, ys, zs] =
            [0, 1, 2].map(|axis| min[axis] >> SECTION_BITS..=(max[axis] - 1) >> SECTION_BITS);
        let blocks = xs
            .flat_map(|x| {
                let zs = zs.clone();
                ys.clone()
                    .flat_map(move |y| zs.clone().map(move |z| [x, y, z]))
            })
            .filter_map(|section| Some((section, self.sections.get(&section)?)))
            .flat_map(|(section, blocks)| {
                let [x, y, z] = section.map(|value| value << SECTION_BITS);
                let local = |index: u16, axis: u32| {
                    i32::from(index) >> (axis * SECTION_BITS) & ((1 << SECTION_BITS) - 1)
                };
                blocks.iter().map(move |&(index, light)| {
                    let cell = BlockPosition::new(
                        x + local(index, 2),
                        y + local(index, 1),
                        z + local(index, 0),
                    );
                    (cell, light)
                })
            });
        LightGrid::flood(min, max, blocks, self.sky)
    }
}

/// The side a signed component along an axis (x, y, z) points to.
fn toward(axis: usize, component: f32) -> Direction {
    const SIDES: [[Direction; 2]; 3] = [
        [Direction::West, Direction::East],
        [Direction::Down, Direction::Up],
        [Direction::North, Direction::South],
    ];
    SIDES[axis][usize::from(component > 0.0)]
}

/// The extent of a volume and its cell count with the border, `None` when the
/// count overflows or exceeds [`MAX_CELLS`].
fn grid_size(min: [i32; 3], max: [i32; 3]) -> Option<([usize; 3], usize)> {
    let mut size = [0; 3];
    let mut cells = 1usize;
    for axis in 0..3 {
        size[axis] = usize::try_from(i64::from(max[axis]) - i64::from(min[axis])).ok()?;
        cells = cells.checked_mul(size[axis].checked_add(2)?)?;
    }
    (cells <= MAX_CELLS).then_some((size, cells))
}

#[cfg(test)]
mod tests {
    use super::*;

    const AIR: LightCell = cell(0, 0, 0);
    const STONE: LightCell = cell(0, 15, 0);
    const LEAVES: LightCell = cell(0, 1, 0);
    const TORCH: LightCell = cell(14, 0, 0);
    const GLOWSTONE: LightCell = cell(15, 15, 0);
    const BOTTOM_SLAB: LightCell = cell(0, 0, face(Direction::Down));
    const TOP_SLAB: LightCell = cell(0, 0, face(Direction::Up));
    const EAST_STAIRS: LightCell = cell(0, 0, face(Direction::Down) | face(Direction::East));
    const UP: [f32; 3] = [0.0, 1.0, 0.0];

    type Scene = Vec<(BlockPosition, LightCell)>;

    const fn cell(emission: u8, opacity: u8, faces: u8) -> LightCell {
        LightCell {
            emission,
            opacity,
            faces,
            occludes: false,
        }
    }

    /// Every cell in inclusive ranges along x, y and z.
    fn cells([x, y, z]: [(i32, i32); 3]) -> impl Iterator<Item = BlockPosition> {
        (x.0..=x.1).flat_map(move |x| {
            (y.0..=y.1).flat_map(move |y| (z.0..=z.1).map(move |z| BlockPosition::new(x, y, z)))
        })
    }

    fn at(x: i32, y: i32, z: i32) -> BlockPosition {
        BlockPosition::new(x, y, z)
    }

    /// Every cell of `min..max`, as chosen by `cell`.
    fn scene(min: [i32; 3], max: [i32; 3], cell: impl Fn(i32, i32, i32) -> LightCell) -> Scene {
        cells([0, 1, 2].map(|axis| (min[axis], max[axis] - 1)))
            .map(|p| (p, cell(p.x, p.y, p.z)))
            .collect()
    }

    fn flood(min: [i32; 3], max: [i32; 3], blocks: &[(BlockPosition, LightCell)]) -> LightGrid {
        let sky = SkyTops::collect(blocks.iter().copied());
        LightGrid::flood(min, max, blocks.iter().copied(), &sky)
    }

    fn close(actual: [f32; 2], levels: [f32; 2]) {
        for (actual, level) in actual.into_iter().zip(levels) {
            assert!(
                (actual * 15.0 - level).abs() < 1e-3,
                "{actual} is not {level} / 15"
            );
        }
    }

    #[test]
    fn light_volume_includes_entities_and_saturates_at_coordinate_limits() {
        let entity = EntityInstance {
            cell: at(i32::MIN, 0, 50),
            offset: [0.0; 3],
            index: 0,
        };
        let (min, max) = volume(&[], &[entity]);
        assert_eq!(min, [i32::MIN, -15, 35]);
        assert_eq!(max, [i32::MIN + 16, 16, 66]);
        let (min, max) = volume(&[(at(1, i32::MAX, 0), 0)], &[entity]);
        assert_eq!(min, [i32::MIN, -15, -15]);
        assert_eq!(max, [17, i32::MAX, 66]);
    }

    #[test]
    fn torch_light_falls_by_one_per_block() {
        let grid = flood([-16; 3], [17; 3], &[(at(0, 0, 0), TORCH)]);
        for distance in 0..=15 {
            let level = (14 - distance).max(0) as u8;
            assert_eq!(grid.at(at(distance, 0, 0)).0, level);
            assert_eq!(grid.at(at(0, -distance, 0)).0, level);
        }
        assert_eq!(grid.at(at(2, 3, -4)).0, 5);
    }

    #[test]
    fn a_wall_stops_block_light() {
        let (min, max) = ([-4; 3], [5; 3]);
        let blocks = scene(min, max, |x, y, z| match (x, y, z) {
            (0, 0, 0) => TORCH,
            (2, _, _) => STONE,
            _ => AIR,
        });
        let grid = flood(min, max, &blocks);
        assert_eq!(grid.at(at(1, 0, 0)).0, 13);
        assert_eq!(grid.at(at(2, 0, 0)).0, 0);
        assert_eq!(grid.at(at(3, 0, 0)).0, 0);
    }

    #[test]
    fn block_light_follows_a_bent_corridor() {
        let (min, max) = ([-2; 3], [5; 3]);
        let blocks = scene(min, max, |x, y, z| match (x, y, z) {
            (0, 0, 0) => TORCH,
            (1..=2, 0, 0) | (2, 0, 1..=2) => AIR,
            _ => STONE,
        });
        let grid = flood(min, max, &blocks);
        assert_eq!(grid.at(at(2, 0, 2)).0, 10);
        assert_eq!(grid.at(at(1, 0, 1)).0, 0);
    }

    #[test]
    fn sky_is_full_in_the_open_and_absent_in_a_sealed_room() {
        let blocks = scene([-2; 3], [3; 3], |x, y, z| {
            if [x, y, z].iter().any(|v| v.abs() == 2) {
                STONE
            } else {
                AIR
            }
        });
        let grid = flood([-6; 3], [7; 3], &blocks);
        assert_eq!(grid.at(at(0, 3, 0)).1, 15);
        assert_eq!(grid.at(at(5, -6, 5)).1, 15);
        for cell in cells([(-1, 1); 3]) {
            assert_eq!(grid.at(cell).1, 0);
        }
    }

    #[test]
    fn sky_falls_off_sideways_under_an_overhang() {
        let (min, max) = ([-4, 0, -4], [10, 8, 5]);
        let blocks = scene(
            min,
            max,
            |x, y, _| {
                if y == 5 && x >= 0 { STONE } else { AIR }
            },
        );
        let grid = flood(min, max, &blocks);
        assert_eq!(grid.at(at(-1, 0, 0)).1, 15);
        for x in 0..10 {
            assert_eq!(grid.at(at(x, 0, 0)).1, 14 - x as u8);
        }
    }

    #[test]
    fn a_canopy_dims_the_sky_even_from_above_the_volume() {
        let canopy = scene([-4, 5, -4], [5, 6, 5], |_, _, _| LEAVES);
        let grid = flood([-4, 0, -4], [5, 8, 5], &canopy);
        assert_eq!(grid.at(at(0, 6, 0)).1, 15);
        assert_eq!(grid.at(at(0, 5, 0)).1, 14);
        assert_eq!(grid.at(at(0, 3, 0)).1, 12);

        let below = flood([-4, -30, -4], [5, -20, 5], &canopy);
        assert_eq!(below.at(at(0, -21, 0)).1, 0);
    }

    /// A sealed 5x3x5 room, floor centre at (0, 1, 0). Its walls enclose a roof
    /// layer at y = 4 made of `roof`, with `hole` over that centre.
    fn room(roof: LightCell, hole: LightCell) -> LightGrid {
        let blocks = scene([-3, 0, -3], [4, 5, 4], |x, y, z| match (x, y, z) {
            (-3 | 3, _, _) | (_, _, -3 | 3) | (_, 0, _) => STONE,
            (0, 4, 0) => hole,
            (_, 4, _) => roof,
            _ => AIR,
        });
        flood([-6, -2, -6], [7, 8, 7], &blocks)
    }

    #[test]
    fn slab_and_stair_roofs_keep_the_sky_out() {
        for roof in [BOTTOM_SLAB, TOP_SLAB, EAST_STAIRS] {
            let closed = room(roof, roof);
            for cell in cells([(-2, 2), (1, 3), (-2, 2)]) {
                assert_eq!(closed.at(cell).1, 0);
            }
            let open = room(roof, AIR);
            assert_eq!(open.at(at(0, 1, 0)).1, 15);
            assert_eq!(open.at(at(2, 1, 0)).1, 13);
        }
    }

    #[test]
    fn a_slab_roof_is_lit_above_without_leaking_onto_the_walls_below() {
        let grid = room(BOTTOM_SLAB, BOTTOM_SLAB);
        // The top of the slab lies inside its own cell.
        close(grid.vertex(at(1, 4, 0), [1.0, 4.0, 0.0], UP), [0.0, 15.0]);
        // The top edge of an inner wall touches that sky-lit cell from below.
        let east = [1.0, 0.0, 0.0];
        close(
            grid.vertex(at(-3, 3, 0), [-2.5, 3.5, 0.0], east),
            [0.0, 0.0],
        );
    }

    #[test]
    fn block_light_passes_over_a_slab_but_not_through_a_stair_back() {
        let (min, max) = ([-2; 3], [5; 3]);
        let far_level = |middle: LightCell| {
            let blocks = scene(min, max, |x, y, z| match (x, y, z) {
                (0, 0, 0) => TORCH,
                (1, 0, 0) => middle,
                (2, 0, 0) => AIR,
                _ => STONE,
            });
            flood(min, max, &blocks).at(at(2, 0, 0)).0
        };
        assert_eq!(far_level(BOTTOM_SLAB), 12);
        assert_eq!(far_level(EAST_STAIRS), 0);
    }

    /// Mixed terrain up to y = 20 and a sparse canopy above it.
    fn terrain() -> Scene {
        scene([-16; 3], [48; 3], |x, y, z| {
            let mut hash = 0x9e37_79b9_7f4a_7c15u64;
            for value in [x, y, z] {
                hash = (hash ^ value as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                hash ^= hash >> 29;
            }
            match (y, hash % 64) {
                (40, 0..=20) => LEAVES,
                (40, 22..=40) => STONE,
                (20.., _) => AIR,
                (_, 0) => GLOWSTONE,
                (_, 1) => TORCH,
                (_, 2..=5) => LEAVES,
                (_, 6..=21) => STONE,
                (_, 22..=25) => BOTTOM_SLAB,
                (_, 26..=28) => EAST_STAIRS,
                _ => AIR,
            }
        })
    }

    #[test]
    fn tiles_give_the_levels_of_one_grid() {
        let blocks = terrain();
        let sky = SkyTops::collect(blocks.iter().copied());
        let (min, max) = ([-16 - REACH; 3], [48 + REACH; 3]);
        let grid = LightGrid::flood(min, max, blocks.iter().copied(), &sky);
        let tiles = LightTiles::new(min, max, blocks.iter().copied(), &sky);
        let mut drawn: Vec<_> = blocks.iter().map(|(cell, _)| *cell).collect();
        drawn.sort_by_key(|cell| light_tile(*cell));
        let mut seen = std::collections::BTreeSet::new();
        for cell in drawn {
            seen.insert(light_tile(cell));
            for side in Direction::ALL {
                let (x, y, z) = side.offset();
                let normal = [x, y, z].map(|value| value as f32);
                let position = [
                    cell.x as f32 + if x == 0 { 0.5 } else { normal[0] / 2.0 },
                    cell.y as f32 + if y == 0 { -0.5 } else { normal[1] / 2.0 },
                    cell.z as f32 + if z == 0 { 0.5 } else { normal[2] / 2.0 },
                ];
                assert_eq!(
                    tiles.read(cell, |grid| grid.vertex(cell, position, normal)),
                    grid.vertex(cell, position, normal),
                    "{side:?} of {cell:?}"
                );
            }
        }
        assert_eq!(seen.len(), 8);
    }

    #[test]
    fn adjacent_volumes_agree_on_their_border() {
        let blocks = terrain();
        let sky = SkyTops::collect(blocks.iter().copied());
        let volume = |core: [i32; 3]| {
            LightGrid::flood(
                core.map(|v| v - REACH),
                core.map(|v| v + 16 + REACH),
                blocks.iter().copied(),
                &sky,
            )
        };
        let first = volume([0; 3]);
        let (mut block_lit, mut half_sky) = (false, false);
        for axis in 0..3 {
            let mut core = [0; 3];
            core[axis] = 16;
            let second = volume(core);
            let mut border = [(-1, 16); 3];
            border[axis] = (15, 16);
            for cell in cells(border) {
                let light = first.at(cell);
                assert_eq!(
                    light,
                    second.at(cell),
                    "axis {axis} at {}, {}, {}",
                    cell.x,
                    cell.y,
                    cell.z
                );
                block_lit |= light.0 > 0;
                half_sky |= (1..15).contains(&light.1);
            }
        }
        assert!(block_lit && half_sky);
    }

    #[test]
    fn a_vertex_averages_open_cells_and_skips_solid_ones() {
        let (min, max) = ([-2; 3], [4; 3]);
        let blocks = scene(min, max, |x, y, z| match (x, y, z) {
            (0, 1, 0) => TORCH,
            // Not solid, yet dark right beside the torch.
            (1, 1, 0) => cell(0, 14, 0),
            _ => STONE,
        });
        let grid = flood(min, max, &blocks);
        let floor = at(0, 0, 0);
        close(grid.vertex(floor, [0.5, 0.5, 0.5], UP), [7.0, 0.0]);
        close(grid.vertex(floor, [-0.5, 0.5, -0.5], UP), [14.0, 0.0]);
    }

    #[test]
    fn light_does_not_leak_past_a_missing_corner_post() {
        let (min, max) = ([-2; 3], [4; 3]);
        let blocks = scene(min, max, |x, y, z| match (x, y, z) {
            (0, 1, 0) => TORCH,
            (1, 1, 1) => AIR,
            _ => STONE,
        });
        let grid = flood(min, max, &blocks);
        let corner = [0.5, 0.5, 0.5];
        close(grid.vertex(at(0, 0, 0), corner, UP), [14.0, 0.0]);
        close(grid.vertex(at(1, 0, 1), corner, UP), [0.0, 0.0]);
    }

    #[test]
    fn a_vertex_inside_its_block_samples_that_block() {
        let grid = flood([-3; 3], [4; 3], &[(at(0, 0, 0), TORCH)]);
        let beside = at(1, 0, 0);
        // The cell beside the torch has 13, the one above it 12.
        close(grid.vertex(beside, [1.2, 0.0, 0.2], UP), [13.0, 15.0]);
        let diagonal = [
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        close(
            grid.vertex(beside, [1.5, 0.2, -0.5], diagonal),
            [13.0, 15.0],
        );
        // On the boundary the face looks into the next cell instead.
        close(grid.vertex(beside, [1.2, 0.5, 0.2], UP), [12.0, 15.0]);
    }

    #[test]
    fn only_the_emitting_block_gets_its_emission() {
        let lamp = at(0, 0, 0);
        let stone = at(1, 0, 0);
        let grid = flood([-3; 3], [4; 3], &[(lamp, GLOWSTONE), (stone, STONE)]);
        let shared = [0.5, 0.5, 0.5];
        close(grid.vertex(lamp, shared, UP), [15.0, 15.0]);
        // The four cells above hold 14, 13, 13 and 12.
        close(grid.vertex(stone, shared, UP), [13.0, 15.0]);
    }

    #[test]
    fn an_oversized_volume_is_fully_sky_lit() {
        let block = at(0, 0, 0);
        let grid = flood([i32::MIN; 3], [i32::MAX; 3], &[(block, STONE)]);
        assert_eq!(grid.at(block), (0, 15));
        close(grid.vertex(block, [0.5, 0.5, 0.5], UP), [0.0, 15.0]);
    }

    #[test]
    fn a_solid_cut_boundary_need_not_cull_a_face() {
        let block = at(127, 0, 0);
        let glass = block.neighbor(Direction::East);
        let blocks = [
            (block, STONE),
            (glass, state("minecraft:tinted_glass", &[])),
        ];
        let sky = SkyTops::collect(blocks.into_iter());
        let (min, max) = ([112, -15, -15], [144, 16, 16]);
        for light in [
            Light::new(min, max, blocks.into_iter(), &sky),
            Light::Tiles(LightTiles::new(min, max, blocks.into_iter(), &sky)),
        ] {
            assert!(!light.is_occluded(block, Direction::East));
            assert!(light.solid_boundary(block, Direction::East));
            assert!(light.solid_boundary(glass, Direction::West));
            assert!(!light.solid_boundary(glass, Direction::East));
        }
    }

    fn state(name: &str, properties: &[(&str, &str)]) -> LightCell {
        let mut block = InputBlock::new(name);
        for (key, value) in properties {
            block = block.with_property(*key, *value);
        }
        light_cell(&block)
    }

    #[test]
    fn full_bottoms_stop_sky_and_torch_light_but_leave_the_top_lit() {
        for name in [
            "daylight_detector",
            "enchanting_table",
            "lectern",
            "stonecutter",
            "end_portal_frame",
        ] {
            let roof = state(&format!("minecraft:{name}"), &[]);
            let grid = flood(
                [0; 3],
                [1, 3, 1],
                &[(at(0, 1, 0), roof), (at(0, 2, 0), TORCH)],
            );
            assert_eq!(grid.at(at(0, 1, 0)), (13, 15), "{name}");
            assert_eq!(grid.at(at(0, 0, 0)), (0, 0), "{name}");
        }
    }

    #[test]
    fn trial_and_vault_light_follow_their_encounter_phase() {
        for (name, phase, level) in [
            ("trial_spawner", "inactive", 0u8),
            ("trial_spawner", "waiting_for_players", 4),
            ("trial_spawner", "active", 8),
            ("trial_spawner", "waiting_for_reward_ejection", 8),
            ("trial_spawner", "ejecting_reward", 8),
            ("trial_spawner", "cooldown", 0),
            ("vault", "inactive", 6),
            ("vault", "active", 12),
            ("vault", "unlocking", 12),
            ("vault", "ejecting", 12),
        ] {
            let key = format!("{name}_state");
            let source = state(&format!("minecraft:{name}"), &[(&key, phase)]);
            let grid = flood([0; 3], [2, 1, 1], &[(at(0, 0, 0), source)]);
            assert_eq!(grid.at(at(0, 0, 0)).0, level, "{name} {phase}");
            assert_eq!(
                grid.at(at(1, 0, 0)).0,
                level.saturating_sub(1),
                "{name} {phase}"
            );
        }
    }

    #[test]
    fn partial_shapes_seal_only_their_full_faces() {
        use Direction::{Down, East, North, South, Up, West};
        let cases: &[(&str, &[(&str, &str)], &[Direction])] = &[
            ("oak_slab", &[("type", "bottom")], &[Down]),
            ("oak_slab", &[("type", "top")], &[Up]),
            ("oak_stairs", &[("facing", "east")], &[Down, East]),
            (
                "oak_stairs",
                &[("facing", "west"), ("half", "top")],
                &[Up, West],
            ),
            (
                "oak_stairs",
                &[("facing", "east"), ("shape", "inner_left")],
                &[Down, East, North],
            ),
            (
                "oak_stairs",
                &[("facing", "east"), ("shape", "inner_right")],
                &[Down, East, South],
            ),
            (
                "oak_stairs",
                &[("facing", "east"), ("shape", "outer_left")],
                &[Down],
            ),
            ("farmland", &[], &[Down]),
            ("dirt_path", &[], &[Down]),
            ("snow", &[("layers", "3")], &[Down]),
            ("piston", &[("facing", "up"), ("extended", "true")], &[Down]),
            ("piston_head", &[("facing", "up")], &[Up]),
            ("oak_fence", &[], &[]),
        ];
        for (name, properties, sides) in cases {
            let cell = state(&format!("minecraft:{name}"), properties);
            let mask = sides.iter().fold(0, |mask, side| mask | face(*side));
            assert_eq!(
                (cell.opacity, cell.faces),
                (0, mask),
                "{name} {properties:?}"
            );
        }
    }

    #[test]
    fn block_states_map_to_emission_and_opacity() {
        let cases: &[(&str, &[(&str, &str)], u8, u8)] = &[
            ("stone", &[], 0, 15),
            ("torch", &[], 14, 0),
            ("glowstone", &[], 15, 15),
            ("oak_stairs", &[], 0, 0),
            ("oak_stairs", &[("waterlogged", "true")], 0, 1),
            ("oak_slab", &[("type", "bottom")], 0, 0),
            ("oak_slab", &[("type", "double")], 0, 15),
            ("snow", &[("layers", "1")], 0, 0),
            ("snow", &[("layers", "8")], 0, 15),
            ("cobblestone_wall", &[], 0, 0),
            ("iron_chain", &[], 0, 0),
            ("chain", &[], 0, 0),
            ("red_bed", &[], 0, 0),
            ("farmland", &[], 0, 0),
            ("dirt_path", &[], 0, 0),
            ("bedrock", &[], 0, 15),
            ("oak_leaves", &[], 0, 1),
            ("glass", &[], 0, 0),
            ("tinted_glass", &[], 0, 15),
            ("redstone_ore", &[("lit", "true")], 9, 15),
            ("redstone_ore", &[("lit", "false")], 0, 15),
            ("campfire", &[("lit", "false")], 0, 0),
            ("ochre_froglight", &[], 15, 15),
            ("waxed_copper_bulb", &[("lit", "true")], 15, 15),
            ("exposed_copper_bulb", &[("lit", "true")], 12, 15),
            ("waxed_weathered_copper_bulb", &[("lit", "true")], 8, 15),
            ("oxidized_copper_bulb", &[("lit", "true")], 4, 15),
            ("oxidized_copper_bulb", &[("lit", "false")], 0, 15),
            ("light", &[("level", "6")], 6, 0),
            ("red_candle_cake", &[("lit", "true")], 3, 0),
            ("candle", &[("lit", "true"), ("candles", "4")], 12, 0),
            (
                "sea_pickle",
                &[("pickles", "0"), ("waterlogged", "true")],
                6,
                1,
            ),
        ];
        for (name, properties, emission, opacity) in cases {
            let cell = state(&format!("minecraft:{name}"), properties);
            assert_eq!(
                (cell.emission, cell.opacity),
                (*emission, *opacity),
                "{name} {properties:?}"
            );
        }
        assert_eq!(state("mod:marble_stairs", &[]).opacity, 0);
    }
}
