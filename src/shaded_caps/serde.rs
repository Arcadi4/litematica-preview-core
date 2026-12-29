//! Same-build transfers. Only the source data crosses the wire, not the derived bounds or sizes.

use ::serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

use super::{Liquid, SHADER_VERTEX_STRIDE, SURFACE_STRIDE, ShadedCaps, ShadedFace};

// Serde implements fixed arrays up to 32 elements. Split each surface in two
// so the four surfaces still travel inline, without lengths or allocations.
const HALF: usize = SURFACE_STRIDE / 2;
const _: () = assert!(HALF * 2 == SURFACE_STRIDE);
type Surfaces = [[u8; HALF]; 8];

impl Serialize for ShadedFace {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let water = self.liquid.map(|liquid| liquid == Liquid::Water);
        let halves = self.surfaces.as_flattened().as_chunks::<HALF>().0;
        let surfaces: &Surfaces = halves.try_into().unwrap();
        (self.alpha_mode, water, &self.corners, surfaces).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ShadedFace {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (alpha_mode, water, corners, halves): (_, Option<bool>, _, Surfaces) =
            Deserialize::deserialize(deserializer)?;
        let surfaces = halves.as_flattened().as_chunks::<SURFACE_STRIDE>().0;
        Ok(Self {
            alpha_mode,
            liquid: water.map(|water| if water { Liquid::Water } else { Liquid::Lava }),
            corners,
            surfaces: surfaces.try_into().unwrap(),
        })
    }
}

impl Serialize for ShadedCaps {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (
            &self.origin,
            &self.extent,
            &self.faces,
            &self.models,
            &self.rows,
            &self.layers,
        )
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ShadedCaps {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (origin, extent, faces, models, rows, layers) = Deserialize::deserialize(deserializer)?;
        let mut caps = Self {
            origin,
            extent,
            faces,
            models,
            rows,
            layers,
            ..Self::default()
        };
        caps.validate().map_err(D::Error::custom)?;
        caps.measure();
        Ok(caps)
    }
}

impl ShadedCaps {
    fn validate(&self) -> Result<(), &'static str> {
        if !self.origin.iter().all(|v| v.is_finite())
            || !self.extent.iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err("invalid cap quantization box");
        }
        for face in &self.faces {
            if face.alpha_mode > 2 || !face.corners.as_flattened().iter().all(|v| v.is_finite()) {
                return Err("invalid cap face");
            }
        }
        let mut next = 0;
        for model in &self.models {
            for range in [&model.tops, &model.bottoms] {
                if range.start != next || range.end < next || range.end > self.faces.len() {
                    return Err("invalid cap model range");
                }
                next = range.end;
            }
        }
        if next != self.faces.len() || !self.layers.is_sorted_by(|a, b| a.0 < b.0) {
            return Err("invalid cap face or layer order");
        }

        // A cut may combine any top and bottom. Its allocation must fit isize,
        // and even a single merged draw must fit the u32 index count.
        const QUAD_BYTES: usize = 4 * SHADER_VERTEX_STRIDE + 6 * 4;
        let limit = (isize::MAX as usize / QUAD_BYTES).min(u32::MAX as usize / 6);
        let mut largest = [0usize; 2];
        let mut end = self.rows.len();
        for &(_, start) in self.layers.iter().rev() {
            if start >= end {
                return Err("invalid cap layer offset");
            }
            let mut quads = [0usize; 2];
            for row in &self.rows[start..end] {
                let model = self
                    .models
                    .get(row.model as usize)
                    .ok_or("invalid cap model")?;
                if row.length == 0
                    || row.x.checked_add_unsigned(row.length - 1).is_none()
                    || model.tops.start == model.bottoms.end
                {
                    return Err("invalid cap row");
                }
                for (count, faces) in quads.iter_mut().zip([&model.tops, &model.bottoms]) {
                    *count = count.saturating_add(faces.len().saturating_mul(row.length as usize));
                }
            }
            for (max, count) in largest.iter_mut().zip(quads) {
                *max = (*max).max(count);
            }
            end = start;
        }
        if end != 0 || largest[0].saturating_add(largest[1]) > limit {
            return Err("invalid cap layer size");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BlockPosition, CapCollector};
    use super::*;
    use bincode::Options;

    fn reject(change: impl FnOnce(&mut ShadedCaps)) {
        let mut collector = CapCollector::default();
        let face = ShadedFace {
            alpha_mode: 0,
            liquid: None,
            corners: [[0.0; 3]; 4],
            surfaces: [[0; SURFACE_STRIDE]; 4],
        };
        let model = collector.model(vec![face], vec![]);
        for y in 0..2 {
            collector.block(BlockPosition::new(0, y, 0), model, false);
        }
        let mut caps = collector.finish().unwrap();
        change(&mut caps);
        let options = bincode::DefaultOptions::new();
        let bytes = options.serialize(&caps).unwrap();
        assert!(options.deserialize::<ShadedCaps>(&bytes).is_err());
    }

    #[test]
    fn malformed_caps_are_rejected_before_measurement() {
        reject(|caps| caps.layers[1].0 = -1);
        reject(|caps| caps.layers[1].0 = 0);
        reject(|caps| caps.layers[1].1 = 0);
        reject(|caps| caps.layers[1].1 = usize::MAX);
        reject(|caps| caps.rows[0].model = 1);
        reject(|caps| caps.rows[0].length = 0);
        reject(|caps| caps.rows[0].length = u32::MAX);
        reject(|caps| caps.rows[0].length = i32::MAX as u32);
        reject(|caps| caps.models[0].tops.end = 2);
        reject(|caps| caps.faces[0].alpha_mode = 3);
        reject(|caps| caps.faces[0].corners[0][0] = f32::NAN);
    }
}
