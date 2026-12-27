//! Shaded geometry, packed as each quad is emitted.

use super::*;
use crate::meshing::{light::light_tile, sign_board};
use crate::shading::encode_quad;

/// Inputs of a mesh with shader attributes.
pub(crate) struct Shading<'a> {
    /// One entry per palette state.
    pub(crate) states: &'a [StateShading],
    /// The rule of `minecraft:water`, for the water of waterlogged blocks.
    pub(crate) water: BlockRule,
    /// Light around the meshed blocks, [`REACH`](crate::meshing::light::REACH) cells
    /// beyond them.
    pub(crate) light: &'a Light<'a>,
}

pub(super) fn build(
    input: Build<'_>,
    shading: &Shading<'_>,
    liquids: &FxHashMap<BlockPosition, &InputBlock>,
) -> Result<PreparedMesh, String> {
    let Build {
        passes,
        mut blocks,
        mut entities,
        culler,
        cuts,
        cut_culler,
        font,
        bounds,
    } = input;
    let mut shaded = ShadedBuild {
        passes,
        shading,
        liquids,
        positioned: None,
        parts: BTreeMap::new(),
        caps: CapCollector::default(),
        cap_models: FxHashMap::default(),
    };
    let mut boards = Vec::new();
    let mut ring = cuts.map_or(&[][..], |cuts| cuts.ring.as_slice());
    let inner = cuts.map_or(Faces::All, Faces::Inner);
    // Tiled light holds only the last grid. Merge the sorted inputs so every
    // pass finishes with a tile before the next flood. PartKey still orders
    // fluids before other geometry, independent of tile order.
    while !blocks.is_empty() || !entities.is_empty() {
        let tile = match shading.light {
            Light::Grid(_) => None,
            Light::Tiles(_) => blocks
                .first()
                .map(|&(position, _)| light_tile(position))
                .into_iter()
                .chain(entities.first().map(|entity| light_tile(entity.cell)))
                .min(),
        };
        let blocks = take_tile(&mut blocks, tile, |block| block.0);
        let ring = take_tile(&mut ring, tile, |block| block.0);
        let entities = take_tile(&mut entities, tile, |entity| entity.cell);
        for fluids in [true, false] {
            shaded.run(fluids, blocks, culler, inner, Some(&mut boards))?;
            if let Some(cuts) = cuts {
                shaded.run(fluids, ring, cut_culler, Faces::Cut(cuts), None)?;
                if fluids {
                    shaded.fluid_walls(cuts, ring)?;
                }
            }
        }
        for entity in entities {
            let state = entity.index as usize;
            shaded.draw(state, entity.cell, entity.offset, None, Faces::All)?;
        }
        for (position, state) in boards.drain(..) {
            shaded.board(position, state, font)?;
        }
    }
    let (parts, caps) = shaded.finish();
    Ok(PreparedMesh::shaded(parts, caps, bounds))
}

/// A single grid needs no ordering or partitioning.
fn take_tile<'a, T>(
    rest: &mut &'a [T],
    tile: Option<[i32; 3]>,
    position: impl Fn(&T) -> BlockPosition,
) -> &'a [T] {
    let Some(tile) = tile else {
        return std::mem::take(rest);
    };
    let count = rest.partition_point(|item| light_tile(position(item)) == tile);
    let (current, remaining) = rest.split_at(count);
    *rest = remaining;
    current
}

/// Identity of an output part. Parts draw in this order, so lava precedes other
/// opaque geometry and water precedes everything that blends over it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PartKey {
    alpha_mode: u32,
    liquid: Reverse<Option<Liquid>>,
    class: PartClass,
    cut_side: CutSide,
    cut_group: CutGroup,
    /// The font page sampled instead of the atlas.
    page: Option<u8>,
}

impl PartKey {
    fn new(alpha_mode: u32, class: PartClass) -> Self {
        Self {
            alpha_mode,
            liquid: Reverse(None),
            class,
            cut_side: CutSide::None,
            cut_group: CutGroup::None,
            page: None,
        }
    }
}

fn encode(
    quad: &ShadedQuad,
    source: &QuadSource,
    light: [[f32; 3]; 4],
) -> Result<[[u8; SURFACE_STRIDE]; 4], String> {
    let Quad {
        positions,
        normals,
        uvs,
        colors,
    } = &quad.quad;
    encode_quad(
        positions,
        normals,
        uvs,
        colors,
        light,
        source,
        &quad.surface,
    )
}

fn open_sky(source: &QuadSource) -> [[f32; 3]; 4] {
    [[f32::from(source.emission) / 15.0, 1.0, 1.0]; 4]
}

/// Encodes a quad drawn around the origin as a cap under the open sky.
fn cap_face(
    quad: &ShadedQuad,
    alpha_mode: u32,
    liquid: Option<Liquid>,
    source: &QuadSource,
) -> Result<ShadedFace, String> {
    let surfaces = encode(quad, source, open_sky(source))?;
    // Walk around the quad from one end of the diagonal its triangles share.
    let [a, b, c, second @ ..] = quad.pattern.map(|corner| corner as usize);
    let [a, b, c] = if !second.contains(&b) {
        [a, b, c]
    } else if !second.contains(&a) {
        [c, a, b]
    } else {
        [b, c, a]
    };
    let corners = [a, b, c, 6 - a - b - c];
    Ok(ShadedFace {
        alpha_mode,
        liquid,
        corners: corners.map(|corner| quad.quad.positions[corner]),
        surfaces: corners.map(|corner| surfaces[corner]),
    })
}

/// Which quads of a run to keep in a mesh with column cuts.
#[derive(Clone, Copy)]
enum Faces<'a> {
    All,
    /// Those off the cut planes.
    Inner(&'a ColumnCuts<'a>),
    /// Those on a cut plane.
    Cut(&'a ColumnCuts<'a>),
}

/// Assembles a mesh with shader attributes.
struct ShadedBuild<'a> {
    passes: &'a Passes<'a>,
    shading: &'a Shading<'a>,
    liquids: &'a FxHashMap<BlockPosition, &'a InputBlock>,
    /// Draws the states whose quads depend on their position.
    positioned: Option<StateMesher<'a>>,
    parts: BTreeMap<PartKey, ShaderLayer>,
    caps: CapCollector,
    /// Only states that meet a cut need models. The flags select fluid, top and bottom.
    cap_models: FxHashMap<(usize, bool, bool, bool), u32>,
}

impl ShadedBuild<'_> {
    /// Draws the fluids of `blocks` or everything else, recording sign boards
    /// when asked to.
    fn run(
        &mut self,
        fluids: bool,
        blocks: &[(BlockPosition, u32)],
        culler: Option<&FaceCuller<'_>>,
        faces: Faces<'_>,
        mut boards: Option<&mut Vec<(BlockPosition, usize)>>,
    ) -> Result<(), String> {
        let passes = self.passes;
        for &(position, state) in blocks {
            let state = state as usize;
            let absent = if fluids {
                matches!(passes.wet[state], Wet::Dry)
            } else {
                matches!(passes.wet[state], Wet::Fluid)
            };
            if absent {
                continue;
            }
            // A cut can expose blocks that others enclose. Caps stand in for
            // fluids and for the quads their neighbours hide.
            let enclosable = fluids || !passes.caps || self.shading.states[state].enclosable;
            let enclosed = enclosable
                && passes.config.cull_occluded_blocks
                && culler.is_some_and(|culler| culler.is_fully_occluded(position));
            if fluids {
                self.fluid(state, position, culler, faces, enclosed)?;
                continue;
            }
            if passes.caps
                && let Some(culler) = culler
                && !matches!(faces, Faces::Cut(_))
            {
                self.cap_block(state, position, culler)?;
            }
            if enclosed {
                continue;
            }
            if let Some(boards) = &mut boards
                && passes.plain(state).is_some()
            {
                boards.push((position, state));
            }
            self.draw(state, position, [0.0; 3], culler, faces)?;
        }
        Ok(())
    }

    /// Copies the quads of a dry state or an entity to `cell`, moved by
    /// `offset`.
    fn draw(
        &mut self,
        state: usize,
        cell: BlockPosition,
        offset: [f32; 3],
        culler: Option<&FaceCuller<'_>>,
        faces: Faces<'_>,
    ) -> Result<(), String> {
        let (passes, known) = (self.passes, &self.shading.states[state]);
        let config = passes.config;
        let mut source = self.source(state, cell);
        for (value, offset) in source.centre.iter_mut().zip(offset) {
            *value += offset;
        }
        let built;
        let (quads, shift) = match &known.quads {
            Some(quads) => (quads, source.centre),
            None => {
                let mesher = self.positioned.get_or_insert_with(|| {
                    StateMesher::new(
                        passes.pack,
                        config,
                        passes.shared_atlas,
                        passes.alias_missing_refs,
                    )
                });
                built = mesher.quads(cell, passes.block(false, state), known.rule.layer)?;
                (&built, offset)
            }
        };
        for model in quads {
            // Faces on a cut stay for as long as the column beyond it is absent.
            if let (Some(direction), Some(culler)) = (model.cull, culler)
                && match faces {
                    Faces::Cut(_) => culler.should_cull(cell, direction),
                    Faces::All | Faces::Inner(_) => self.hides(culler, cell, direction),
                }
            {
                continue;
            }
            let mut quad = model.quad;
            quad.quad.translate(shift);
            if let (Some(occlusion), Some(culler)) = (&model.occlusion, culler)
                && config.ambient_occlusion
            {
                let levels = occlusion.levels(culler, cell);
                // The diagonal and the curve are those of the mesher.
                if levels[0] + levels[2] > levels[1] + levels[3] {
                    quad.pattern = [1, 0, 3, 1, 3, 2];
                }
                quad.occlusion =
                    levels.map(|level| 1.0 - config.ao_intensity * (1.0 - f32::from(level) / 3.0));
            }
            let key = PartKey::new(model.alpha_mode, model.class);
            self.place(faces, key, &quad, &source)?;
        }
        Ok(())
    }

    fn fluid(
        &mut self,
        state: usize,
        position: BlockPosition,
        culler: Option<&FaceCuller<'_>>,
        faces: Faces<'_>,
        enclosed: bool,
    ) -> Result<(), String> {
        let passes = self.passes;
        let Some(fluid) = liquid::FluidState::from_block(passes.block(true, state)) else {
            return Ok(());
        };
        // The liquid mesher hides faces against the same fluid even when
        // block culling is disabled. A layer cut must still expose them.
        if passes.caps && !matches!(faces, Faces::Cut(_)) {
            self.cap_fluid(state, position, fluid.fluid_type, culler, enclosed)?;
        }
        if enclosed {
            return Ok(());
        }
        let color = passes.fluid_color(fluid.fluid_type);
        let (vertices, indices, textures) = liquid::generate_fluid_geometry(
            position,
            &fluid,
            self.liquids,
            |cell| culler.is_some_and(|culler| culler.is_fully_opaque_at(cell)),
            color,
        );
        let (key, source) = self.fluid_part(state, position, fluid.fluid_type);
        let quads = vertices.as_chunks::<4>().0.iter();
        let patterns = indices.as_chunks::<6>().0.iter();
        for (index, ((corners, pattern), texture)) in quads.zip(patterns).zip(&textures).enumerate()
        {
            let atlas = passes.shared_atlas;
            let region = atlas
                .get_region(texture.texture)
                .or_else(|| crate::meshing::atlas::missing_region(atlas));
            let quad = Quad {
                positions: corners.map(|vertex| vertex.position),
                normals: corners.map(|vertex| vertex.normal),
                uvs: corners.map(|vertex| {
                    let [u, v] = vertex.uv;
                    region.map_or([u, v], |region| region.transform_uv(u, v))
                }),
                // The mesher darkens fluid sides by direction. That is light.
                colors: [color; 4],
            };
            let pattern = pattern.map(|corner| corner - index as u32 * 4);
            self.place(faces, key, &ShadedQuad::open(quad, pattern), &source)?;
        }
        Ok(())
    }

    fn fluid_walls(
        &mut self,
        cuts: &ColumnCuts<'_>,
        ring: &[(BlockPosition, u32)],
    ) -> Result<(), String> {
        let passes = self.passes;
        cuts.fluid_walls(passes, passes.shared_atlas, ring, |wall| {
            let color = passes.fluid_color(wall.fluid);
            let (key, source) = self.fluid_part(wall.state, wall.position, wall.fluid);
            for mut quad in wall.quads(color) {
                quad.colors = [color; 4];
                let quad = ShadedQuad::open(quad, FLUID_PATTERN);
                self.place(Faces::Cut(cuts), key, &quad, &source)?;
            }
            Ok(())
        })
    }

    /// Draws the lettering of a sign whose board is already drawn.
    fn board(
        &mut self,
        position: BlockPosition,
        state: usize,
        font: Option<&sign_board::Metrics>,
    ) -> Result<(), String> {
        let passes = self.passes;
        let Some(plain) = passes.plain(state) else {
            return Ok(());
        };
        let mut glyphs = MeshLayer::new();
        let mut pages = BTreeMap::new();
        sign_board::emit(
            font.zip(passes.shared_atlas.get_region(sign_board::FONT_TILE)),
            &passes.palette[state],
            plain,
            position,
            &mut glyphs,
            &mut pages,
        );
        let source = self.source(state, position);
        let pages = pages.iter().map(|(&page, layer)| (Some(page), layer));
        for (page, layer) in std::iter::once((None, &glyphs)).chain(pages) {
            let key = PartKey {
                page,
                ..PartKey::new(1, PartClass::BlockEntity)
            };
            for (quad, pattern) in read_quads(layer) {
                self.push(key, &ShadedQuad::open(quad, pattern), &source, false)?;
            }
        }
        Ok(())
    }

    fn source(&self, state: usize, cell: BlockPosition) -> QuadSource {
        let known = &self.shading.states[state];
        QuadSource {
            id: known.rule.id,
            emission: known.light.emission,
            cell,
            centre: [cell.x as f32, cell.y as f32, cell.z as f32],
        }
    }

    /// The part and the source of a state's fluid. The water of a waterlogged
    /// block is water, so it neither glows nor maps like its host.
    fn fluid_part(
        &self,
        state: usize,
        cell: BlockPosition,
        fluid: liquid::FluidType,
    ) -> (PartKey, QuadSource) {
        let mut source = self.source(state, cell);
        let mut layer = self.shading.states[state].rule.layer;
        if matches!(self.passes.wet[state], Wet::Waterlogged(_)) {
            source.id = self.shading.water.id;
            source.emission = 0;
            layer = self.shading.water.layer;
        }
        let (liquid, alpha_mode) = match fluid {
            liquid::FluidType::Water => (Liquid::Water, 2),
            liquid::FluidType::Lava => (Liquid::Lava, 0),
        };
        let alpha_mode = layer.map_or(alpha_mode, RenderLayer::alpha_mode);
        let key = PartKey {
            liquid: Reverse(Some(liquid)),
            ..PartKey::new(alpha_mode, PartClass::Terrain)
        };
        (key, source)
    }

    /// Blended faces on cuts split into cells tagged with the group they meet.
    fn place(
        &mut self,
        faces: Faces<'_>,
        key: PartKey,
        quad: &ShadedQuad,
        source: &QuadSource,
    ) -> Result<(), String> {
        let (cuts, on_cut) = match faces {
            Faces::All => return self.push(key, quad, source, false),
            Faces::Inner(cuts) => (cuts, false),
            Faces::Cut(cuts) => (cuts, true),
        };
        let side = cuts.column.side(&quad.quad.positions);
        if (side != CutSide::None) != on_cut {
            return Ok(());
        }
        let direction = match side {
            CutSide::None => return self.push(key, quad, source, false),
            CutSide::NegX => Direction::West,
            CutSide::PosX => Direction::East,
            CutSide::NegZ => Direction::North,
            CutSide::PosZ => Direction::South,
        };
        // A cut through two solids has no open cell for vertex light to
        // sample. Only these newly exposed faces are lit like horizontal caps.
        let exposed = self.shading.light.solid_boundary(source.cell, direction);
        if key.alpha_mode != 2 {
            return self.push(key, quad, source, exposed);
        }
        let groups = if key.liquid.0.is_some() {
            &cuts.fluid_groups
        } else {
            &cuts.dry_groups
        };
        cuts.cut_cells(&quad.quad, side, groups, |cell, corners, group| {
            let key = group.map_or(key, |cut_group| PartKey {
                cut_side: side,
                cut_group,
                ..key
            });
            let occlusion = quad.occlusion.map(|value| [value]);
            let cell = ShadedQuad {
                quad: *cell,
                occlusion: corners.map(|(s, t)| bilerp(&occlusion, s, t)[0]),
                ..*quad
            };
            self.push(key, &cell, source, exposed)
        })
    }

    fn push(
        &mut self,
        key: PartKey,
        quad: &ShadedQuad,
        source: &QuadSource,
        exposed: bool,
    ) -> Result<(), String> {
        let positions = &quad.quad.positions;
        let light = if exposed {
            open_sky(source)
        } else {
            let light = self.shading.light;
            std::array::from_fn(|corner| {
                let normal = quad.quad.normals[corner];
                let [block, sky] = light.vertex(source.cell, positions[corner], normal);
                [block, sky, quad.occlusion[corner]]
            })
        };
        let surfaces = encode(quad, source, light)?;
        self.parts
            .entry(key)
            .or_default()
            .push_quad(positions, surfaces, &quad.pattern);
        Ok(())
    }

    /// Whether nothing shows on `side` of a block but through a cut.
    fn hides(&self, culler: &FaceCuller<'_>, cell: BlockPosition, side: Direction) -> bool {
        // The culler lets textures with holes show what is behind them, even on grass blocks.
        culler.should_cull(cell, side) || self.shading.light.is_occluded(cell, side)
    }

    /// Records the top and bottom of a dry block that `culler` hides.
    fn cap_block(
        &mut self,
        state: usize,
        cell: BlockPosition,
        culler: &FaceCuller<'_>,
    ) -> Result<(), String> {
        let above = self.hides(culler, cell, Direction::Up);
        let below = self.hides(culler, cell, Direction::Down);
        self.cap(state, cell, false, [above, below], |build| {
            Ok([
                build.dry_caps(state, above, Direction::Up)?,
                build.dry_caps(state, below, Direction::Down)?,
            ])
        })
    }

    /// Records the top and bottom of a fluid block inside its fluid or enclosed by others.
    fn cap_fluid(
        &mut self,
        state: usize,
        cell: BlockPosition,
        fluid: liquid::FluidType,
        culler: Option<&FaceCuller<'_>>,
        enclosed: bool,
    ) -> Result<(), String> {
        let same = |side| {
            self.liquids.get(&cell.neighbor(side)).is_some_and(|other| {
                let lava = other.block_id() == "lava";
                lava == (fluid == liquid::FluidType::Lava)
            })
        };
        let above = enclosed || same(Direction::Up);
        let below = same(Direction::Down)
            || culler
                .is_some_and(|culler| culler.is_fully_opaque_at(cell.neighbor(Direction::Down)));
        self.cap(state, cell, true, [above, below], |build| {
            Ok([
                build.fluid_caps(state, above, fluid, 0.5)?,
                build.fluid_caps(state, below, fluid, -0.5)?,
            ])
        })
    }

    fn cap(
        &mut self,
        state: usize,
        cell: BlockPosition,
        fluid: bool,
        [above, below]: [bool; 2],
        faces: impl FnOnce(&Self) -> Result<[Vec<ShadedFace>; 2], String>,
    ) -> Result<(), String> {
        if !above && !below {
            return Ok(());
        }
        let key = (state, fluid, above, below);
        let model = match self.cap_models.get(&key) {
            Some(&model) => model,
            None => {
                let [tops, bottoms] = faces(self)?;
                let model = self.caps.model(tops, bottoms);
                self.cap_models.insert(key, model);
                model
            }
        };
        self.caps.block(cell, model, fluid);
        Ok(())
    }

    fn dry_caps(
        &self,
        state: usize,
        hidden: bool,
        side: Direction,
    ) -> Result<Vec<ShadedFace>, String> {
        let source = self.source(state, BlockPosition::new(0, 0, 0));
        self.shading.states[state]
            .quads
            .iter()
            .flatten()
            .filter(|quad| hidden && quad.cull == Some(side))
            .map(|quad| cap_face(&quad.quad, quad.alpha_mode, None, &source))
            .collect()
    }

    /// The still surface that fills a fluid block at `height` over its middle.
    fn fluid_caps(
        &self,
        state: usize,
        hidden: bool,
        fluid: liquid::FluidType,
        height: f32,
    ) -> Result<Vec<ShadedFace>, String> {
        if !hidden {
            return Ok(Vec::new());
        }
        let (key, source) = self.fluid_part(state, BlockPosition::new(0, 0, 0), fluid);
        let atlas = self.passes.shared_atlas;
        let region = atlas
            .get_region(match fluid {
                liquid::FluidType::Water => "block/water_still",
                liquid::FluidType::Lava => "block/lava_still",
            })
            .or_else(|| crate::meshing::atlas::missing_region(atlas));
        let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad = Quad {
            positions: corners.map(|[x, z]| [x - 0.5, height, z - 0.5]),
            normals: [[0.0, height.signum(), 0.0]; 4],
            uvs: corners.map(|[u, v]| region.map_or([u, v], |region| region.transform_uv(u, v))),
            colors: [self.passes.fluid_color(fluid); 4],
        };
        let pattern = if height > 0.0 {
            FLUID_PATTERN
        } else {
            [0, 1, 2, 0, 2, 3]
        };
        let quad = ShadedQuad::open(quad, pattern);
        Ok(vec![cap_face(
            &quad,
            key.alpha_mode,
            key.liquid.0,
            &source,
        )?])
    }

    fn finish(self) -> (Vec<ShadedPart>, Option<ShadedCaps>) {
        let parts = self
            .parts
            .into_iter()
            .map(|(key, mut layer)| {
                layer.shrink_to_fit();
                ShadedPart {
                    layer,
                    class: key.class,
                    cut_side: key.cut_side,
                    cut_group: key.cut_group,
                    liquid: key.liquid.0,
                    alpha_mode: key.alpha_mode,
                    page: key.page.map(|page| {
                        crate::meshing::font::material((page, MeshLayer::new())).texture_path
                    }),
                }
            })
            .collect();
        (parts, self.caps.finish())
    }
}
