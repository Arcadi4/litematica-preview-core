//! One immutable texture atlas shared by every region mesh batch.

use std::collections::HashSet;

use nucleation::BlockState;
use nucleation::meshing::ResourcePackSource;
use schematic_mesher::BlockPosition;
use schematic_mesher::atlas::TextureAtlas;

use crate::{Texture, meshing};

/// A pack-wide atlas. Pixels leave once through [`PackAtlas::take_texture`];
/// every batch's mesh metadata addresses it.
pub struct PackAtlas {
    atlas: TextureAtlas,
    pixels: Option<Vec<u8>>,
    pub(super) font: Option<meshing::sign_board::Metrics>,
}

impl PackAtlas {
    /// Build an atlas covering every model the pack's blockstates declare.
    /// One representative state per model keeps the discovery pass bounded.
    pub fn build(pack: &ResourcePackSource, max_side: u32) -> Result<Self, String> {
        Self::build_for_states(pack, &pack_states(pack), max_side)
    }

    /// Build an atlas covering `states`. A state whose model cannot be
    /// discovered or built is skipped instead of failing the whole pack.
    ///
    /// A pack too large for `max_side` as a whole retries with only the tiles
    /// its representative states discovered; the first error resurfaces if
    /// even that reduced atlas cannot be packed.
    pub fn build_for_states(
        pack: &ResourcePackSource,
        states: &[BlockState],
        max_side: u32,
    ) -> Result<Self, String> {
        let mut atlas = pack_atlas(pack, states, max_side)?;
        let font = meshing::sign_board::Metrics::load(pack.pack(), &atlas);
        let pixels = std::mem::take(&mut atlas.pixels);
        Ok(Self {
            font,
            atlas,
            pixels: Some(pixels),
        })
    }

    #[cfg(test)]
    pub(crate) fn pixels_len(&self) -> usize {
        self.pixels.as_ref().map_or(0, Vec::len)
    }

    /// Move the RGBA pixels out once; later calls return `None`.
    pub fn take_texture(&mut self) -> Option<Texture> {
        let pixels = self.pixels.take()?;
        Some(Texture {
            index: 0,
            width: self.atlas.width,
            height: self.atlas.height,
            pixels,
            repeat: false,
        })
    }

    /// Build the normal and specular atlases matching this atlas. `pack` must
    /// be the pack it was built from. Works before and after
    /// [`Self::take_texture`].
    pub fn material_maps(&self, pack: &ResourcePackSource) -> meshing::atlas::MaterialMaps {
        meshing::atlas::material_maps(pack.pack(), &self.atlas)
    }

    pub(crate) fn atlas(&self) -> &TextureAtlas {
        &self.atlas
    }
}

fn pack_atlas(
    pack: &ResourcePackSource,
    states: &[BlockState],
    max_side: u32,
) -> Result<TextureAtlas, String> {
    let mut config = meshing::mesher_config(&crate::mesh_config());
    config.atlas_max_size = max_side;
    let mut tiles = meshing::atlas::TileSet::new(pack.pack(), &config)?;
    // Every block-model, entity and particle texture is addressable even when
    // no discovered state happens to reference it. Normal and specular maps
    // belong to their base tile instead.
    for name in pack.list_textures() {
        let bare = name.strip_prefix("minecraft:").unwrap_or(&name);
        if (bare.starts_with("block/")
            || bare.starts_with("entity/")
            || bare.starts_with("particle/"))
            && !meshing::atlas::is_material_map(pack.pack(), &name)
        {
            tiles.add_extra_texture(pack.pack(), &name);
        }
    }
    for state in states {
        let block = meshing::block_state_to_input_block(state);
        if block.is_air() {
            continue;
        }
        // One broken block model must not take the pack atlas down.
        let _ = tiles.add(pack.pack(), BlockPosition::new(0, 0, 0), &block);
    }
    // Signs decoded later draw glyphs from this page, so it is unconditional.
    tiles.add_font(pack.pack());
    tiles.fit(max_side);
    tiles.pack(max_side).map_err(|error| {
        format!("The texture pack is too large for world streaming at {max_side} pixels: {error}")
    })
}

/// Representative states for every distinct block model. A model's tiles do
/// not depend on the state that selects it, so variants that share one model
/// collapse to a single discovery build.
fn pack_states(pack: &ResourcePackSource) -> Vec<BlockState> {
    let mut seen = HashSet::new();
    let mut states = Vec::new();
    for id in pack.list_blockstates() {
        let mut found = false;
        if let Some(json) = pack.get_blockstate_json(&id)
            && let Ok(value) = serde_json::from_str::<serde_json::Value>(&json)
        {
            for (key, entry) in value
                .get("variants")
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flatten()
            {
                let Some(model) = variant_models(entry).into_iter().next() else {
                    continue;
                };
                if !seen.insert(model) {
                    continue;
                }
                let text = if key.is_empty() {
                    id.clone()
                } else {
                    format!("{id}[{key}]")
                };
                if let Ok(state) = BlockState::from_block_string(&text) {
                    states.push(state);
                    found = true;
                }
            }
            for case in value
                .get("multipart")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
            {
                let Some(model) = case
                    .get("apply")
                    .and_then(|apply| variant_models(apply).into_iter().next())
                else {
                    continue;
                };
                if !seen.insert(model) {
                    continue;
                }
                let state = case
                    .get("when")
                    .and_then(|when| when.as_object())
                    .and_then(|when| {
                        let mut properties = Vec::new();
                        for (key, value) in when {
                            let value = match value {
                                serde_json::Value::String(value) => Some(value.as_str()),
                                serde_json::Value::Array(values) => match values.first() {
                                    Some(serde_json::Value::String(value)) => Some(value.as_str()),
                                    Some(serde_json::Value::Object(nested)) => {
                                        for (key, value) in nested {
                                            if let Some(value) = value.as_str() {
                                                properties.push(format!(
                                                    "{key}={}",
                                                    first_alternative(value)
                                                ));
                                            }
                                        }
                                        None
                                    }
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some(value) = value {
                                properties.push(format!("{key}={}", first_alternative(value)));
                            }
                        }
                        let text = if properties.is_empty() {
                            id.clone()
                        } else {
                            format!("{id}[{}]", properties.join(","))
                        };
                        BlockState::from_block_string(&text).ok()
                    })
                    .unwrap_or_else(|| BlockState::new(&id));
                states.push(state);
                found = true;
            }
        }
        if !found {
            states.push(BlockState::new(&id));
        }
    }
    states
}

fn first_alternative(value: &str) -> &str {
    value.split('|').next().unwrap_or(value)
}

fn variant_models(value: &serde_json::Value) -> Vec<String> {
    match value {
        serde_json::Value::Array(entries) => entries
            .iter()
            .filter_map(|entry| entry.get("model")?.as_str().map(str::to_owned))
            .collect(),
        serde_json::Value::Object(entry) => entry
            .get("model")
            .and_then(serde_json::Value::as_str)
            .map(|model| vec![model.to_owned()])
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builtin() -> Option<ResourcePackSource> {
        let pack = ResourcePackSource::builtin_procedural();
        (pack.pack().texture_count() > 0).then_some(pack)
    }

    fn region(atlas: &TextureAtlas, key: &str) -> [f32; 4] {
        let region = atlas.get_region(key).expect(key);
        [region.u_min, region.v_min, region.u_max, region.v_max]
    }

    #[test]
    fn placement_is_deterministic_across_builds() {
        let Some(pack) = builtin() else {
            return;
        };
        let mut first = PackAtlas::build(&pack, 2_048).unwrap();
        let mut second = PackAtlas::build(&pack, 2_048).unwrap();
        assert!(first.atlas().contains("__missing__"));
        assert_eq!(
            first.atlas().regions.len(),
            second.atlas().regions.len(),
            "different tile counts"
        );
        for key in first.atlas().regions.keys() {
            assert_eq!(
                region(first.atlas(), key),
                region(second.atlas(), key),
                "{key}"
            );
        }
        let first_texture = first.take_texture().expect("first pixels");
        let second_texture = second.take_texture().expect("second pixels");
        assert_eq!(first_texture.pixels, second_texture.pixels);
    }

    #[test]
    fn multipart_when_uses_the_first_alternative() {
        let mut raw = schematic_mesher::ResourcePack::new();
        let definition = serde_json::from_str(
            r#"{"multipart":[{"when":{"north":"side|up","east":"none"},"apply":{"model":"block/redstone_side"}}]}"#,
        )
        .unwrap();
        raw.add_blockstate("minecraft", "redstone_wire", definition);
        let pack = ResourcePackSource::from_resource_pack(raw);
        let states = pack_states(&pack);
        let state = states
            .iter()
            .find(|state| state.name.as_str() == "minecraft:redstone_wire")
            .expect("a multipart representative state");
        assert_eq!(
            state.get_property("north").map(|value| value.as_str()),
            Some("side")
        );
        assert!(
            state
                .properties
                .iter()
                .all(|(_, value)| !value.contains('|')),
            "no representative carries a raw alternative list: {:?}",
            state.properties
        );
    }

    #[test]
    fn an_unpackable_exhaustive_atlas_retries_with_model_tiles() {
        let mut raw = schematic_mesher::ResourcePack::new();
        raw.add_blockstate(
            "minecraft",
            "stone",
            serde_json::from_str(r#"{"variants":{"":{"model":"block/stone"}}}"#).unwrap(),
        );
        raw.add_model(
            "minecraft",
            "block/stone",
            serde_json::from_str(
                r##"{"textures":{"all":"block/stone"},"elements":[{"from":[0,0,0],"to":[16,16,16],"faces":{"north":{"texture":"#all"}}}]}"##,
            )
            .unwrap(),
        );
        raw.add_texture(
            "minecraft",
            "block/stone",
            schematic_mesher::resource_pack::TextureData::new(16, 16, vec![0; 16 * 16 * 4]),
        );
        for index in 0..4u8 {
            let texture = schematic_mesher::resource_pack::TextureData::new(
                128,
                128,
                vec![index; 128 * 128 * 4],
            );
            raw.add_texture("minecraft", &format!("block/filler{index}"), texture);
        }
        let pack = ResourcePackSource::from_resource_pack(raw);
        let states = [BlockState::new("minecraft:stone")];
        let atlas = PackAtlas::build_for_states(&pack, &states, 64)
            .expect("the exhaustive set is trimmed to fit");
        assert!(atlas.atlas().width <= 64);
        assert!(
            atlas.atlas().contains("block/stone"),
            "the reduced atlas keeps tiles the representative state discovered"
        );
        assert!(
            !atlas
                .atlas()
                .regions
                .keys()
                .any(|key| key.contains("filler")),
            "the fallback atlas skips the exhaustive texture pass"
        );
    }

    #[test]
    fn material_maps_stay_out_of_the_block_atlas() {
        use schematic_mesher::resource_pack::TextureData;

        let mut raw = schematic_mesher::ResourcePack::new();
        for (path, value) in [
            ("block/stone", 10u8),
            ("block/stone_n", 20),
            ("block/stone_s", 30),
            ("block/foo_s", 40),
        ] {
            let texture = TextureData::new(16, 16, vec![value; 16 * 16 * 4]);
            raw.add_texture("minecraft", path, texture);
        }
        let pack = ResourcePackSource::from_resource_pack(raw);
        let mut atlas = PackAtlas::build_for_states(&pack, &[], 1_024).unwrap();
        assert!(atlas.atlas().contains("block/stone"));
        assert!(!atlas.atlas().contains("block/stone_n"));
        assert!(!atlas.atlas().contains("block/stone_s"));
        assert!(
            atlas.atlas().contains("block/foo_s"),
            "a texture without a base is an ordinary tile"
        );

        atlas.take_texture().expect("first-use pixels");
        let maps = atlas.material_maps(&pack);
        let [left, top, ..] = region(atlas.atlas(), "block/stone");
        for (map, value) in [(maps.normal, 20u8), (maps.specular, 30)] {
            let map = map.expect("the pack has this map");
            let x = (left * map.width as f32) as usize;
            let y = (top * map.height as f32) as usize;
            let offset = (y * map.width as usize + x) * 4;
            assert_eq!(map.pixels[offset..offset + 4], [value; 4]);
        }
    }

    #[test]
    fn take_texture_moves_the_pixels_once() {
        let Some(pack) = builtin() else {
            return;
        };
        let mut atlas =
            PackAtlas::build_for_states(&pack, &[BlockState::new("minecraft:stone")], 2_048)
                .unwrap();
        let (width, height) = (atlas.atlas().width, atlas.atlas().height);
        let texture = atlas.take_texture().expect("first-use pixels");
        assert_eq!((texture.width, texture.height), (width, height));
        assert_eq!(
            texture.pixels.len(),
            (texture.width * texture.height * 4) as usize
        );
        assert_eq!(texture.index, 0);
        assert!(!texture.repeat);
        assert!(atlas.take_texture().is_none(), "pixels leave only once");
        assert_eq!(atlas.pixels_len(), 0);
    }

    #[test]
    fn states_include_stone_and_texture_covers_the_atlas() {
        let Some(pack) = builtin() else {
            return;
        };
        let states = [BlockState::new("minecraft:stone")];
        let mut atlas = PackAtlas::build_for_states(&pack, &states, 2_048).unwrap();
        assert!(
            atlas
                .atlas()
                .regions
                .keys()
                .any(|key| key.contains("stone")),
            "no stone tile among {:?}",
            atlas.atlas().regions.keys().collect::<Vec<_>>()
        );
        let texture = atlas.take_texture().expect("first-use pixels");
        assert_eq!(
            (texture.width, texture.height),
            (atlas.atlas().width, atlas.atlas().height)
        );
        assert_eq!(
            texture.pixels.len(),
            (texture.width * texture.height * 4) as usize
        );
        assert!(!texture.pixels.is_empty());
        assert!(
            atlas.atlas().pixels.is_empty(),
            "the atlas metadata holds no second pixel copy"
        );
        assert!(!texture.repeat);
        assert_eq!(texture.index, 0);
    }
}
