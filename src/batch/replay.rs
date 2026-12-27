//! Greedy meshing visits directions and layers in hash order, but scans each
//! oriented plane deterministically. Keep just that visit order, not the mesh.
use rustc_hash::FxHashMap;

use super::{HashMap, INVALID, MeshLayer, PreparedGeometry, PreparedMesh};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Plane {
    axis: u8,
    positive: bool,
    coordinate: u32,
}

// Only fully lit faces enter the greedy pass in schematic-mesher 0.2.2.
// Other AO patterns use the atlas, so the texture path identifies the material.
pub(crate) struct BlendOrder(HashMap<Box<str>, Box<[Plane]>>);

impl BlendOrder {
    pub(crate) fn capture(mesh: &PreparedMesh) -> Option<Self> {
        let PreparedGeometry::Classic(mesh) = &mesh.geometry else {
            return None;
        };
        let mut materials = HashMap::new();
        for material in &mesh.greedy_materials {
            // Streams have no column cuts, so each material has at most one blend layer.
            let [tag] = material.transparent.as_slice() else {
                continue;
            };
            let mut planes = runs(&tag.layer).map(|(plane, _)| plane);
            let (Some(first), Some(second)) = (planes.next(), planes.next()) else {
                continue;
            };
            let order = [first, second].into_iter().chain(planes).collect();
            materials.insert(material.texture_path.as_str().into(), order);
        }
        (!materials.is_empty()).then_some(Self(materials))
    }

    pub(crate) fn restore(&self, mesh: &mut PreparedMesh) -> Result<(), String> {
        let PreparedGeometry::Classic(mesh) = &mut mesh.geometry else {
            return Err(INVALID.into());
        };
        let mut restored = 0;
        for material in &mut mesh.greedy_materials {
            let [tag] = material.transparent.as_mut_slice() else {
                continue;
            };
            if let Some(order) = self.0.get(material.texture_path.as_str()) {
                restore_layer(&mut tag.layer, order)?;
                restored += 1;
            }
        }
        if restored != self.0.len() {
            return Err(INVALID.into());
        }
        Ok(())
    }
}

fn runs(layer: &MeshLayer) -> impl Iterator<Item = (Plane, &[u32])> {
    // Each greedy quad contributes two triangles with one cardinal normal.
    let mut planes = layer
        .indices
        .as_chunks::<6>()
        .0
        .iter()
        .map_while(move |quad| {
            let vertex = quad[0] as usize;
            let normal = layer.normals.get(vertex)?;
            let axis = normal.iter().position(|&n| n != 0.0)?;
            Some(Plane {
                axis: axis as u8,
                positive: normal[axis] > 0.0,
                coordinate: layer.positions.get(vertex)?[axis].to_bits(),
            })
        })
        .peekable();
    let mut indices = layer.indices.as_slice();
    std::iter::from_fn(move || {
        let plane = planes.next()?;
        let mut count = 6;
        while planes.next_if_eq(&plane).is_some() {
            count += 6;
        }
        Some((plane, indices.split_off(..count)?))
    })
}

fn restore_layer(layer: &mut MeshLayer, order: &[Plane]) -> Result<(), String> {
    if runs(layer)
        .map(|(plane, _)| plane)
        .eq(order.iter().copied())
    {
        return Ok(());
    }
    let mut by_plane: FxHashMap<_, _> = runs(layer).collect();
    let mut indices = Vec::with_capacity(layer.indices.len());
    for plane in order {
        indices.extend_from_slice(by_plane.remove(plane).ok_or(INVALID)?);
    }
    if indices.len() != layer.indices.len() {
        return Err(INVALID.into());
    }
    layer.indices = indices;
    Ok(())
}

#[test]
fn replay_moves_whole_runs_and_distinguishes_opposite_faces() {
    let mut layer = MeshLayer::new();
    for (x, y, sign) in [
        (0.0, 0.5, 1.0),
        (2.0, 0.5, 1.0),
        (4.0, 0.5, -1.0),
        (0.0, 2.5, 1.0),
    ] {
        let base = layer.positions.len() as u32;
        for [u, v] in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
            layer.positions.push([x + u, y, v * sign]);
            layer.normals.push([0.0, sign, 0.0]);
        }
        layer.indices.extend([0, 2, 1, 0, 3, 2].map(|i| base + i));
    }
    let original = layer.indices.clone();
    let order: Vec<_> = runs(&layer).map(|(plane, _)| plane).collect();
    layer.indices.rotate_left(12);
    restore_layer(&mut layer, &order).unwrap();
    assert_eq!(layer.indices, original);
}
