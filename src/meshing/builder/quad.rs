use super::*;

/// One independent quad's vertex attributes.
#[derive(Clone, Copy)]
pub(super) struct Quad {
    pub(super) positions: [[f32; 3]; 4],
    pub(super) normals: [[f32; 3]; 4],
    pub(super) uvs: [[f32; 2]; 4],
    pub(super) colors: [[f32; 4]; 4],
}

impl Quad {
    pub(super) fn read(layer: &MeshLayer, base: usize) -> Self {
        Self {
            positions: std::array::from_fn(|i| layer.positions[base + i]),
            normals: std::array::from_fn(|i| layer.normals[base + i]),
            uvs: std::array::from_fn(|i| layer.uvs[base + i]),
            colors: std::array::from_fn(|i| layer.colors[base + i]),
        }
    }

    pub(super) fn is_top(&self, y: f32) -> bool {
        self.normals.iter().all(|n| n[1] > 0.9999)
            && self.positions.iter().all(|p| (p[1] - y).abs() < 0.0001)
    }

    pub(super) fn top_bounds(&self) -> [f32; 5] {
        let [x, y, z] = self.positions[0];
        let mut bounds = [x, x, z, z, (y - 0.5).round() + 0.5];
        for &[x, _, z] in &self.positions[1..] {
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].max(x);
            bounds[2] = bounds[2].min(z);
            bounds[3] = bounds[3].max(z);
        }
        bounds
    }

    /// The part of this quad between `corners`.
    pub(super) fn at(&self, corners: &Corners) -> Quad {
        Quad {
            positions: corners.map(|(s, t)| bilerp(&self.positions, s, t)),
            normals: corners.map(|(s, t)| bilerp(&self.normals, s, t)),
            uvs: corners.map(|(s, t)| bilerp(&self.uvs, s, t)),
            colors: corners.map(|(s, t)| bilerp(&self.colors, s, t)),
        }
    }

    pub(super) fn translate(&mut self, offset: [f32; 3]) {
        for position in &mut self.positions {
            for (value, offset) in position.iter_mut().zip(offset) {
                *value += offset;
            }
        }
    }

    pub(super) fn push(&self, target: &mut MeshLayer, pattern: &[u32; 6]) {
        let base = target.positions.len() as u32;
        target.positions.extend_from_slice(&self.positions);
        target.normals.extend_from_slice(&self.normals);
        target.uvs.extend_from_slice(&self.uvs);
        target.colors.extend_from_slice(&self.colors);
        target
            .indices
            .extend(pattern.iter().map(|&local| base + local));
    }
}

pub(super) fn quad_layout(layer: &MeshLayer) -> Option<usize> {
    let vertices = layer.positions.len();
    if vertices % 4 != 0
        || layer.indices.len() != vertices / 4 * 6
        || layer.normals.len() != vertices
        || layer.uvs.len() != vertices
        || layer.colors.len() != vertices
    {
        return None;
    }
    let quads = vertices / 4;
    for quad in 0..quads {
        let base = u32::try_from(quad * 4).ok()?;
        for &index in &layer.indices[quad * 6..quad * 6 + 6] {
            if index < base || index >= base + 4 {
                return None;
            }
        }
    }
    Some(quads)
}

/// The quads of a layer [`quad_layout`] accepts, each with its corner order.
pub(super) fn read_quads(layer: &MeshLayer) -> impl Iterator<Item = (Quad, [u32; 6])> {
    let quads = layer.indices.as_chunks::<6>().0.iter().enumerate();
    quads.map(move |(index, indices)| {
        let base = index * 4;
        let pattern = indices.map(|corner| corner - base as u32);
        (Quad::read(layer, base), pattern)
    })
}

/// Compacts `layer` in place to the quads `keep` accepts. Returns false,
/// leaving the layer untouched, when it is not independent quads.
pub(super) fn retain_quads(layer: &mut MeshLayer, keep: impl Fn(&[[f32; 3]; 4]) -> bool) -> bool {
    if layer.indices.is_empty() {
        return true;
    }
    let Some(quads) = quad_layout(layer) else {
        debug_assert!(false, "schematic-mesher emitted shared quad vertices");
        return false;
    };
    let mut kept = 0;
    for quad in 0..quads {
        let base = quad * 4;
        let corners: [[f32; 3]; 4] = std::array::from_fn(|i| layer.positions[base + i]);
        if !keep(&corners) {
            continue;
        }
        if kept != quad {
            let to = kept * 4;
            layer.positions.copy_within(base..base + 4, to);
            layer.normals.copy_within(base..base + 4, to);
            layer.uvs.copy_within(base..base + 4, to);
            layer.colors.copy_within(base..base + 4, to);
            for i in 0..6 {
                layer.indices[kept * 6 + i] = layer.indices[quad * 6 + i] - base as u32 + to as u32;
            }
        }
        kept += 1;
    }
    layer.positions.truncate(kept * 4);
    layer.normals.truncate(kept * 4);
    layer.uvs.truncate(kept * 4);
    layer.colors.truncate(kept * 4);
    layer.indices.truncate(kept * 6);
    true
}

pub(super) fn edge_steps(a: [f32; 3], b: [f32; 3]) -> usize {
    let length = (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs());
    (length.round() as i32).max(1) as usize
}

/// Four points inside a quad, as fractions of its first and last edge.
pub(super) type Corners = [(f32, f32); 4];

pub(super) const WHOLE: Corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];

/// The `steps[0]` by `steps[1]` unit cells of a quad, row by row.
pub(super) fn unit_cells(steps: [usize; 2]) -> impl Iterator<Item = Corners> {
    (0..steps[1]).flat_map(move |j| {
        (0..steps[0]).map(move |i| {
            let s = [i, i + 1].map(|v| v as f32 / steps[0] as f32);
            let t = [j, j + 1].map(|v| v as f32 / steps[1] as f32);
            [(s[0], t[0]), (s[1], t[0]), (s[1], t[1]), (s[0], t[1])]
        })
    })
}

pub(super) fn bilerp<const N: usize>(values: &[[f32; N]; 4], s: f32, t: f32) -> [f32; N] {
    let w00 = (1.0 - s) * (1.0 - t);
    let w10 = s * (1.0 - t);
    let w11 = s * t;
    let w01 = (1.0 - s) * t;
    std::array::from_fn(|axis| {
        w00 * values[0][axis]
            + w10 * values[1][axis]
            + w11 * values[2][axis]
            + w01 * values[3][axis]
    })
}
