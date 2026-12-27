//! Compatibility with schematic-mesher 0.2.2, which omits face provenance.
//!
//! With greedy merging and culling off, `MeshBuilder` emits one quad per
//! model face in variant, element and `Direction::ALL` order. The split into
//! layers preserves that order. Entities, inventory and particles follow the
//! model faces in each layer. A failed variant discards the entire model prefix.

use super::*;

/// What the mesher's output leaves out about a block model's quad.
#[derive(Clone, Copy)]
pub(super) struct FaceTraits {
    pub(super) cull: Option<Direction>,
    /// The side whose ambient occlusion applies, `None` for unshaded elements.
    pub(super) occlusion: Option<Direction>,
}

impl StateMesher<'_> {
    /// None denotes resolution failure, not a successfully resolved empty model.
    pub(super) fn model_faces(
        &self,
        block: &InputBlock,
        meshes: &[MeshLayer; 3],
    ) -> Option<[Vec<FaceTraits>; 3]> {
        let mut faces = [Vec::new(), Vec::new(), Vec::new()];
        if detect_mob(block).is_some() {
            return Some(faces);
        }
        // For a single output layer the mesher already answered the alpha
        // question. Only mixed states need texture resolution and pixel scans.
        let mut modes = (0..3).filter(|&mode| !meshes[mode].positions.is_empty());
        let first = modes.next().unwrap_or(0);
        let mixed = modes.next().is_some();
        for variant in StateResolver::new(self.pack).resolve(block).ok()? {
            let model = self.resolver.resolve(&variant.model).ok()?;
            let turned = |direction: Direction| direction.rotate_by_transform(variant.x, variant.y);
            let textures = mixed.then(|| self.resolver.resolve_textures(&model));
            for element in &model.elements {
                for direction in Direction::ALL {
                    let Some(face) = element.faces.get(&direction) else {
                        continue;
                    };
                    let alpha_mode = if let Some(textures) = &textures {
                        if !element.shade && element.faces.len() == 1 && face.cullface.is_none() {
                            2 // The mesher gives glow overlays a vertex alpha of 0.4.
                        } else {
                            self.texture_layer(block, face, textures)
                        }
                    } else {
                        first
                    };
                    faces[alpha_mode].push(FaceTraits {
                        cull: face.cullface.map(turned),
                        occlusion: element.shade.then(|| turned(direction)),
                    });
                }
            }
        }
        Some(faces)
    }

    fn texture_layer(
        &self,
        block: &InputBlock,
        face: &ModelFace,
        textures: &HashMap<String, String>,
    ) -> usize {
        let texture = self.pack.get_texture(face_texture(face, textures));
        if !texture.is_some_and(TextureData::has_transparency) {
            0
        } else if texture.is_some_and(TextureData::has_translucency)
            || self.config.tint_provider.get_tint(block, face.tintindex)[3] < 0.99
        {
            2
        } else {
            1
        }
    }
}
