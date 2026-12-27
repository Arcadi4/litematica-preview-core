use super::*;

/// Inclusive horizontal block range of the meshed column.
#[derive(Clone, Copy)]
pub(super) struct Column {
    min: [i32; 2],
    max: [i32; 2],
}

impl Column {
    fn new(bounds: &BoundingBox) -> Self {
        Self {
            min: [bounds.min[0].round() as i32, bounds.min[2].round() as i32],
            max: [
                bounds.max[0].round() as i32 - 1,
                bounds.max[2].round() as i32 - 1,
            ],
        }
    }

    fn contains(self, p: BlockPosition) -> bool {
        (self.min[0]..=self.max[0]).contains(&p.x) && (self.min[1]..=self.max[1]).contains(&p.z)
    }

    fn on_edge(self, p: BlockPosition) -> bool {
        self.contains(p)
            && (p.x == self.min[0]
                || p.x == self.max[0]
                || p.z == self.min[1]
                || p.z == self.max[1])
    }

    /// The cut plane holding all four corners of a quad.
    pub(super) fn side(self, quad: &[[f32; 3]; 4]) -> CutSide {
        const EPSILON: f32 = 0.01;
        let planes = [
            (CutSide::NegX, 0, self.min[0] as f32 - 0.5),
            (CutSide::PosX, 0, self.max[0] as f32 + 0.5),
            (CutSide::NegZ, 2, self.min[1] as f32 - 0.5),
            (CutSide::PosZ, 2, self.max[1] as f32 + 0.5),
        ];
        planes
            .into_iter()
            .find(|&(_, axis, plane)| {
                quad.iter()
                    .all(|corner| (corner[axis] - plane).abs() <= EPSILON)
            })
            .map_or(CutSide::None, |(side, _, _)| side)
    }

    /// The edge block behind one cell of a cut face.
    fn owner(self, side: CutSide, quad: &[[f32; 3]; 4]) -> BlockPosition {
        let cell = |axis: usize| {
            let low = quad
                .iter()
                .map(|corner| corner[axis])
                .fold(f32::INFINITY, f32::min);
            (low + 0.5 + 0.001).floor() as i32
        };
        let (x, z) = match side {
            CutSide::NegX => (self.min[0], cell(2)),
            CutSide::PosX => (self.max[0], cell(2)),
            CutSide::NegZ => (cell(0), self.min[1]),
            CutSide::PosZ => (cell(0), self.max[1]),
            CutSide::None => return BlockPosition::new(i32::MIN, i32::MIN, i32::MIN),
        };
        BlockPosition::new(x, cell(1), z)
    }
}

/// The edge blocks of a column and what they see across its cuts.
pub(super) struct ColumnCuts<'s> {
    pub(super) column: Column,
    pub(super) ring: Vec<(BlockPosition, u32)>,
    /// Edge blocks plus the fluid beyond each cut. A waterlogged neighbour
    /// contributes only its water, so its block never culls a cut face.
    pub(super) context: Vec<(BlockPosition, &'s InputBlock)>,
    pub(super) dry_groups: FxHashMap<BlockPosition, CutGroup>,
    pub(super) fluid_groups: FxHashMap<BlockPosition, CutGroup>,
}

impl<'s> ColumnCuts<'s> {
    pub(super) fn new(
        blocks: &[(BlockPosition, u32)],
        context: &[(BlockPosition, &'s InputBlock)],
        palette: &[InputBlock],
        wet: &[Wet],
        bounds: &BoundingBox,
        source_water: &'s InputBlock,
    ) -> Self {
        let column = Column::new(bounds);
        let ring: Vec<_> = blocks
            .iter()
            .copied()
            .filter(|&(position, _)| column.on_edge(position))
            .collect();
        let mut dry_groups = FxHashMap::default();
        let mut fluid_groups = FxHashMap::default();
        for &(position, state) in &ring {
            let block = &palette[state as usize];
            let (dry, fluid) = match &wet[state as usize] {
                Wet::Dry => (host_cut_group(block), CutGroup::None),
                Wet::Fluid if block.block_id() == "water" => (CutGroup::None, CutGroup::Water),
                Wet::Fluid => continue,
                Wet::Waterlogged(_) => (host_cut_group(block), CutGroup::Water),
            };
            if dry != CutGroup::None {
                dry_groups.insert(position, dry);
            }
            if fluid != CutGroup::None {
                fluid_groups.insert(position, fluid);
            }
        }
        let context = context
            .iter()
            .filter_map(|&(position, block)| {
                if column.contains(position) {
                    column.on_edge(position).then_some((position, block))
                } else if liquid::FluidState::from_block(block).is_some() {
                    Some((position, block))
                } else {
                    liquid::is_waterlogged(block).then_some((position, source_water))
                }
            })
            .collect();
        Self {
            column,
            ring,
            context,
            dry_groups,
            fluid_groups,
        }
    }

    /// Visits a blended quad cell by cell, each with its place in the quad and
    /// its group. A quad off the cut, or without a grouped cell, stays whole.
    pub(super) fn cut_cells(
        &self,
        quad: &Quad,
        side: CutSide,
        groups: &FxHashMap<BlockPosition, CutGroup>,
        mut visit: impl FnMut(&Quad, &Corners, Option<CutGroup>) -> Result<(), String>,
    ) -> Result<(), String> {
        let group = |cell: &Quad| {
            groups
                .get(&self.column.owner(side, &cell.positions))
                .copied()
        };
        let steps = [
            edge_steps(quad.positions[0], quad.positions[1]),
            edge_steps(quad.positions[0], quad.positions[3]),
        ];
        let whole = side == CutSide::None
            || (steps != [1, 1]
                && !unit_cells(steps).any(|corners| group(&quad.at(&corners)).is_some()));
        if whole {
            return visit(quad, &WHOLE, None);
        }
        for corners in unit_cells(steps) {
            let cell = quad.at(&corners);
            visit(&cell, &corners, group(&cell))?;
        }
        Ok(())
    }

    /// Visits the fluid sides the mesher culled against the same fluid beyond
    /// a cut, so a column can draw them while its neighbour is absent.
    pub(super) fn fluid_walls<'r>(
        &self,
        passes: &Passes<'_>,
        atlas: &'r TextureAtlas,
        ring: &[(BlockPosition, u32)],
        mut visit: impl FnMut(FluidWall<'r>) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(liquids) = passes.liquids else {
            return Ok(());
        };
        let Column { min, max } = self.column;
        for &(position, state) in ring {
            let state = state as usize;
            let Some(fluid) = liquid::FluidState::from_block(passes.block(true, state)) else {
                continue;
            };
            let mut cut_sides = [CutSide::None; 4];
            let mut cut_count = 0;
            for (on_boundary, side, neighbor) in [
                (
                    position.x == min[0],
                    CutSide::NegX,
                    BlockPosition::new(position.x - 1, position.y, position.z),
                ),
                (
                    position.x == max[0],
                    CutSide::PosX,
                    BlockPosition::new(position.x + 1, position.y, position.z),
                ),
                (
                    position.z == min[1],
                    CutSide::NegZ,
                    BlockPosition::new(position.x, position.y, position.z - 1),
                ),
                (
                    position.z == max[1],
                    CutSide::PosZ,
                    BlockPosition::new(position.x, position.y, position.z + 1),
                ),
            ] {
                let same_fluid = on_boundary
                    && liquids.get(&neighbor).is_some_and(|neighbor| {
                        liquid::FluidState::from_block(neighbor)
                            .is_some_and(|neighbor| neighbor.fluid_type == fluid.fluid_type)
                            || (fluid.fluid_type == liquid::FluidType::Water
                                && liquid::is_waterlogged(neighbor))
                    });
                if same_fluid {
                    cut_sides[cut_count] = side;
                    cut_count += 1;
                }
            }
            if cut_count == 0 {
                continue;
            }
            let heights = liquid::corner_heights(position, &fluid, liquids);
            let Some(region) = atlas
                .get_region(fluid.flow_texture())
                .or_else(|| crate::meshing::atlas::missing_region(atlas))
            else {
                continue;
            };
            for &side in &cut_sides[..cut_count] {
                visit(FluidWall {
                    position,
                    state,
                    fluid: fluid.fluid_type,
                    heights,
                    side,
                    region,
                })?;
            }
        }
        Ok(())
    }
}

/// Mirrors schematic-mesher's same-type face culling classes for blended
/// blocks. Leaves and panes stay in the cutout path, so they cannot reach a
/// cut part.
pub(in crate::meshing) fn host_cut_group(block: &InputBlock) -> CutGroup {
    let id = block.block_id();
    if id == "glass" || id.ends_with("_glass") {
        if id.contains("stained") {
            return CutGroup::StainedGlass;
        }
        if id == "tinted_glass" {
            return CutGroup::TintedGlass;
        }
        return CutGroup::Glass;
    }
    if id == "ice" {
        return CutGroup::Ice;
    }
    if id == "packed_ice" {
        return CutGroup::PackedIce;
    }
    if id == "blue_ice" {
        return CutGroup::BlueIce;
    }
    if id == "frosted_ice" {
        return CutGroup::FrostedIce;
    }
    if id == "slime_block" {
        return CutGroup::SlimeBlock;
    }
    if id == "honey_block" {
        return CutGroup::HoneyBlock;
    }
    CutGroup::None
}

/// Corner order of the mesher's fluid quads.
pub(super) const FLUID_PATTERN: [u32; 6] = [0, 3, 2, 0, 2, 1];

/// One side of an edge fluid cell that meets the same fluid beyond a cut.
pub(super) struct FluidWall<'a> {
    pub(super) position: BlockPosition,
    pub(super) state: usize,
    pub(super) fluid: liquid::FluidType,
    pub(super) heights: [f32; 4],
    pub(super) side: CutSide,
    pub(super) region: &'a AtlasRegion,
}

impl FluidWall<'_> {
    /// The outer and inner face, matching the fluid sides the mesher draws.
    pub(super) fn quads(&self, base_color: [f32; 4]) -> impl Iterator<Item = Quad> {
        self.faces(base_color).into_iter().flatten()
    }

    fn faces(&self, base_color: [f32; 4]) -> Option<[Quad; 2]> {
        let x = self.position.x as f32 - 0.5;
        let y = self.position.y as f32 - 0.5;
        let z = self.position.z as f32 - 0.5;
        let eps = 0.001;
        let [h_nw, h_ne, h_se, h_sw] = self.heights;
        let (bl, br, h_left, h_right, normal, direction) = match self.side {
            CutSide::NegX => (
                [x + eps, y, z],
                [x + eps, y, z + 1.0],
                h_nw,
                h_sw,
                [-1.0, 0.0, 0.0],
                Direction::West,
            ),
            CutSide::PosX => (
                [x + 1.0 - eps, y, z + 1.0],
                [x + 1.0 - eps, y, z],
                h_se,
                h_ne,
                [1.0, 0.0, 0.0],
                Direction::East,
            ),
            CutSide::NegZ => (
                [x + 1.0, y, z + eps],
                [x, y, z + eps],
                h_ne,
                h_nw,
                [0.0, 0.0, -1.0],
                Direction::North,
            ),
            CutSide::PosZ => (
                [x, y, z + 1.0 - eps],
                [x + 1.0, y, z + 1.0 - eps],
                h_sw,
                h_se,
                [0.0, 0.0, 1.0],
                Direction::South,
            ),
            CutSide::None => return None,
        };
        let shade = liquid::direction_shade(direction);
        let color = [
            base_color[0] * shade,
            base_color[1] * shade,
            base_color[2] * shade,
            base_color[3],
        ];
        let tl = [bl[0], y + h_left, bl[2]];
        let tr = [br[0], y + h_right, br[2]];
        let quad_uv = |u: f32, v: f32| self.region.transform_uv(u, v);
        let front = Quad {
            positions: [tl, tr, br, bl],
            normals: [normal; 4],
            uvs: [
                quad_uv(0.0, 1.0 - h_left),
                quad_uv(1.0, 1.0 - h_right),
                quad_uv(1.0, 1.0),
                quad_uv(0.0, 1.0),
            ],
            colors: [color; 4],
        };
        let back = Quad {
            positions: [tr, tl, bl, br],
            normals: [[-normal[0], -normal[1], -normal[2]]; 4],
            uvs: [
                quad_uv(1.0, 1.0 - h_right),
                quad_uv(0.0, 1.0 - h_left),
                quad_uv(0.0, 1.0),
                quad_uv(1.0, 1.0),
            ],
            colors: [color; 4],
        };
        Some([front, back])
    }
}
