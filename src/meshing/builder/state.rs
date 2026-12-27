//! Prepare shader rules, light and reusable geometry for one palette state.

use super::*;

mod provenance;

/// Everything a shaded mesh needs to know about one palette state. Building it
/// is the expensive part, so callers keep it for as long as the palette.
pub(crate) struct StateShading {
    pub(crate) light: LightCell,
    pub(super) rule: BlockRule,
    /// A written board without its text, shared by every chunk using the sign.
    pub(super) plain: Option<Box<InputBlock>>,
    /// An absent dry model must not hide neighbouring faces or cast shadows.
    pub(super) missing: bool,
    /// `None` when texture keys include the position, which leaves every block
    /// with quads of its own.
    pub(super) quads: Option<Vec<StateQuad>>,
    /// Whether opaque neighbours on all sides hide every quad.
    pub(super) enclosable: bool,
}

/// A quad with its shader attributes, light aside.
#[derive(Clone, Copy)]
pub(super) struct ShadedQuad {
    pub(super) quad: Quad,
    pub(super) pattern: [u32; 6],
    pub(super) surface: Surface,
    /// Ambient occlusion brightness per corner, 1 when open.
    pub(super) occlusion: [f32; 4],
}

impl ShadedQuad {
    pub(super) fn open(quad: Quad, pattern: [u32; 6]) -> Self {
        Self {
            surface: Surface::new(&quad.positions, quad.normals[0], &quad.uvs),
            quad,
            pattern,
            occlusion: [1.0; 4],
        }
    }
}

/// One quad of a palette state, drawn around the origin.
pub(super) struct StateQuad {
    pub(super) quad: ShadedQuad,
    pub(super) alpha_mode: u32,
    pub(super) class: PartClass,
    /// Hidden while the culler closes this side of the block.
    pub(super) cull: Option<Direction>,
    pub(super) occlusion: Option<Occlusion>,
}

/// Where a quad reads its ambient occlusion from.
pub(super) struct Occlusion {
    direction: Direction,
    /// The culler's corner for each vertex.
    corners: [usize; 4],
}

impl Occlusion {
    /// The culler numbers the corners of an unrotated face. Matching them by
    /// place keeps rotated models dark in the right corner.
    fn new(direction: Direction, quad: &Quad) -> Self {
        let corners = get_ao_neighbors(direction).map(|(_, _, corner)| corner);
        let middle: [f32; 3] = std::array::from_fn(|axis| {
            quad.positions
                .iter()
                .map(|corner| corner[axis])
                .sum::<f32>()
                * 0.25
        });
        Self {
            direction,
            corners: quad.positions.map(|position| {
                let towards = |corner: usize| -> f32 {
                    (0..3)
                        .map(|axis| (position[axis] - middle[axis]) * corners[corner][axis] as f32)
                        .sum()
                };
                (1..4).fold(0, |best, corner| {
                    if towards(corner) > towards(best) {
                        corner
                    } else {
                        best
                    }
                })
            }),
        }
    }

    pub(super) fn levels(&self, culler: &FaceCuller<'_>, cell: BlockPosition) -> [u8; 4] {
        let levels = culler.calculate_ao(cell, self.direction);
        self.corners.map(|corner| levels[corner])
    }
}

/// Rules match Java properties, not the mesher's reflected sign rotation.
fn shader_rule(block: &InputBlock, rules: &dyn ShaderRules) -> BlockRule {
    if let Some(entity) = crate::meshing::entity_name(block) {
        return BlockRule {
            id: rules.entity(&entity),
            layer: None,
        };
    }
    let rotation = block.properties.get("rotation").and_then(|value| {
        if crate::sign_text::is_sign(&block.name) {
            crate::meshing::sign_rotation(value)
        } else {
            None
        }
    });
    let mut properties: Vec<_> = block
        .properties
        .iter()
        .map(|(key, value)| {
            let value = if key == "rotation" {
                rotation.as_deref().unwrap_or(value)
            } else {
                value.as_str()
            };
            (key.as_str(), value)
        })
        .collect();
    properties.sort_unstable();
    rules.block(&crate::meshing::namespaced(&block.name), &properties)
}

/// Draws palette states one at a time, so each quad's block is known.
///
/// `MeshBuilder` merges its blocks without saying which one a quad came from,
/// and a model may reach outside its cell. Dry quads do not depend on their
/// position, so one build per state and a copy per block attribute every quad.
pub(crate) struct StateMesher<'a> {
    pack: &'a ResourcePack,
    config: MesherConfig,
    resolver: ModelResolver<'a>,
    shared_atlas: &'a TextureAtlas,
    /// The builder takes ownership. Start fresh only on first use or after an error.
    atlas: Option<TextureAtlas>,
    alias_missing_refs: bool,
}

impl<'a> StateMesher<'a> {
    pub(crate) fn new(
        pack: &'a ResourcePack,
        config: &MesherConfig,
        shared_atlas: &'a TextureAtlas,
        alias_missing_refs: bool,
    ) -> Self {
        let mut config = config.clone();
        config.greedy_meshing = false;
        config.ambient_occlusion = false;
        Self {
            pack,
            config,
            resolver: ModelResolver::new(pack),
            shared_atlas,
            atlas: None,
            alias_missing_refs,
        }
    }

    pub(crate) fn shading(
        &mut self,
        block: &InputBlock,
        wet: &Wet,
        rules: &dyn ShaderRules,
    ) -> Result<StateShading, String> {
        let plain = crate::meshing::sign_board::strip(block).map(Box::new);
        let block = plain.as_deref().unwrap_or(block);
        let rule = shader_rule(block, rules);
        let dry = match wet {
            Wet::Fluid => None,
            Wet::Waterlogged(dry) => Some(dry),
            Wet::Dry => Some(block),
        };
        let (quads, missing) = match dry {
            // Region sessions also use this path when a dry build failed.
            None => (
                Some(Vec::new()),
                liquid::FluidState::from_block(block).is_none(),
            ),
            Some(dry) if crate::meshing::atlas::position_dependent(dry) => (None, false),
            Some(dry) => {
                let (quads, missing) = self.model(BlockPosition::new(0, 0, 0), dry, rule.layer)?;
                (Some(quads), missing)
            }
        };
        let mut light = light_cell(block);
        if missing {
            // Keep emission and any water source, but not the absent dry shape.
            light.opacity = u8::from(liquid::is_waterlogged(block));
            light.faces = 0;
            light.occludes = false;
        }
        Ok(StateShading {
            light,
            plain,
            missing,
            rule,
            enclosable: quads
                .as_ref()
                .is_some_and(|quads| quads.iter().all(|quad| quad.cull.is_some())),
            quads,
        })
    }

    /// Position-dependent states supply geometry at each placement, not a
    /// palette-wide occlusion decision.
    pub(super) fn quads(
        &mut self,
        position: BlockPosition,
        block: &InputBlock,
        layer: Option<RenderLayer>,
    ) -> Result<Vec<StateQuad>, String> {
        let (quads, _) = self.model(position, block, layer)?;
        Ok(quads)
    }

    /// Quads in mesher layer order and whether a missing model left the cell empty.
    fn model(
        &mut self,
        position: BlockPosition,
        block: &InputBlock,
        layer: Option<RenderLayer>,
    ) -> Result<(Vec<StateQuad>, bool), String> {
        let mut builder = MeshBuilder::new(self.pack, &self.config, None, None, None);
        builder
            .add_block(position, block)
            .map_err(|error| error.to_string())?;
        let mut supplied = self
            .atlas
            .take()
            .unwrap_or_else(|| atlas_metadata(self.shared_atlas));
        if self.alias_missing_refs {
            supplied = alias_missing(supplied, builder.texture_refs(), self.shared_atlas);
        }
        let (opaque, cutout, transparent, built, _, _) = builder
            .build(Some(supplied))
            .map_err(|error| error.to_string())?;
        // Only a repacked atlas has pixels, so states need no region check each.
        if !self.alias_missing_refs && !built.pixels.is_empty() {
            validate_atlas(self.shared_atlas, &built)?;
        }
        self.atlas = Some(built);
        let meshes = [opaque, cutout, transparent];
        let faces = self.model_faces(block, &meshes);
        let unresolved = faces.is_none();
        // Entity models and particles follow the block's own models.
        let model = if block.name.starts_with(crate::meshing::ENTITY_PREFIX) {
            PartClass::Entity
        } else if detect_block_entity(block).is_some() {
            PartClass::BlockEntity
        } else {
            PartClass::Terrain
        };
        let count = meshes.iter().map(|mesh| mesh.positions.len() / 4).sum();
        let mut quads = Vec::with_capacity(count);
        for ((alpha_mode, mesh), faces) in (0..).zip(meshes).zip(faces.unwrap_or_default()) {
            if quad_layout(&mesh).is_none_or(|count| count < faces.len()) {
                return Err(format!(
                    "The mesher drew {} differently than its model.",
                    block.name
                ));
            }
            let mut faces = faces.into_iter();
            for (mut quad, pattern) in read_quads(&mesh) {
                quad.normals = [plane_normal(&quad.positions, quad.normals[0]); 4];
                let face = faces.next();
                let class = if face.is_some() {
                    PartClass::Terrain
                } else {
                    model
                };
                quads.push(StateQuad {
                    quad: ShadedQuad::open(quad, pattern),
                    alpha_mode: layer
                        .filter(|_| class == PartClass::Terrain)
                        .map_or(alpha_mode, RenderLayer::alpha_mode),
                    class,
                    cull: face.and_then(|face| face.cull),
                    occlusion: face
                        .and_then(|face| face.occlusion)
                        .map(|direction| Occlusion::new(direction, &quad)),
                });
            }
        }
        // A resolved empty model can be deliberate. Block entities can also
        // provide geometry without any JSON model at all.
        let missing = unresolved
            && quads.is_empty()
            && !block.is_air()
            && !matches!(block.block_id(), "barrier" | "light" | "structure_void");
        Ok((quads, missing))
    }
}
