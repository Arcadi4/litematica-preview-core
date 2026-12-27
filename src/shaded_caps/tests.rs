use super::*;
use crate::batch::{BatchPacker, PreparedMesh};
use schematic_mesher::BoundingBox;

fn face(y: f32) -> ShadedFace {
    ShadedFace {
        alpha_mode: 0,
        liquid: None,
        corners: [
            [-0.5, y, -0.5],
            [-0.5, y, 0.5],
            [0.5, y, 0.5],
            [0.5, y, -0.5],
        ],
        surfaces: [[0; SURFACE_STRIDE]; 4],
    }
}

fn check_indices(cut: &ExposedCaps) {
    let mut offset = 0;
    for part in &cut.parts {
        assert_eq!(part.vertex_offset, offset);
        offset += part.vertex_count as usize * SHADER_VERTEX_STRIDE;
        assert_eq!(part.index_offset, offset);
        let size = part.index_size as usize;
        offset += part.index_count as usize * size;
        let bytes = &cut.geometry[part.index_offset..offset];
        let indices = bytes.chunks_exact(size).map(|index| match size {
            2 => u32::from(u16::from_le_bytes(index.try_into().unwrap())),
            4 => u32::from_le_bytes(index.try_into().unwrap()),
            _ => panic!("unexpected index size {size}"),
        });
        let expected = (0..part.vertex_count)
            .step_by(4)
            .flat_map(|v| [v, v + 1, v + 2, v, v + 2, v + 3]);
        assert!(indices.eq(expected), "indices must be local to each part");
    }
    assert_eq!(offset, cut.geometry.len());
}

#[test]
fn a_cut_keeps_both_full_u16_ranges_within_the_reservation() {
    // The hidden faces of the middle layer of three solid 128 by 128 layers.
    let mut collector = CapCollector::default();
    let model = collector.model(vec![face(0.5)], vec![face(-0.5)]);
    for z in 0..128 {
        for x in 0..128 {
            collector.block(BlockPosition::new(x, 1, z), model, false);
        }
    }
    let caps = collector
        .finish()
        .unwrap()
        .within([-0.5, 0.5, -0.5], [128.0, 1.0, 128.0]);
    let top = caps.expose(i32::MIN, 1).geometry.len();
    let bottom = caps.expose(1, i32::MAX).geometry.len();
    assert_eq!(caps.largest_cut(), [top, bottom]);
    let cut = caps.expose(1, 1);
    assert_eq!(cut.geometry.len(), top + bottom);
    assert_eq!(cut.parts.len(), 2);
    for (part, y) in cut.parts.iter().zip([1.5, 0.5]) {
        assert_eq!((part.vertex_count, part.index_size), (65_536, 2));
        assert_eq!(part.min, [-0.5, y, -0.5]);
        assert_eq!(part.max, [127.5, y, 127.5]);
    }
    check_indices(&cut);
}

#[test]
fn a_wide_top_does_not_widen_a_small_bottom() {
    let mut collector = CapCollector::default();
    let both = collector.model(vec![face(0.5)], vec![face(-0.5)]);
    let tops = collector.model(vec![face(0.5)], vec![]);
    collector.block(BlockPosition::new(0, 0, 0), both, false);
    for x in 1..=16_384 {
        collector.block(BlockPosition::new(x, 0, 0), tops, false);
    }
    let caps = collector
        .finish()
        .unwrap()
        .within([-0.5; 3], [16_385.0, 1.0, 1.0]);
    let cut = caps.expose(0, 0);
    let [top, bottom] = cut.parts.as_slice() else {
        panic!("expected separate draws for the two index widths");
    };
    assert_eq!((top.vertex_count, top.index_size), (65_540, 4));
    assert_eq!((bottom.vertex_count, bottom.index_size), (4, 2));
    assert_eq!(cut.geometry.len(), caps.largest_cut().iter().sum::<usize>());
    check_indices(&cut);
}

#[test]
fn oversized_hidden_corners_survive_batch_quantization() {
    let mut top = face(1.25);
    top.corners[1] = [-1.5, 1.25, 1.5];
    let mut bottom = face(-0.875);
    bottom.corners[3] = [2.0, -0.875, -1.5];
    let corners = [top.corners, bottom.corners];
    let mut collector = CapCollector::default();
    let model = collector.model(vec![top], vec![bottom]);
    for x in -4..=-2 {
        collector.block(BlockPosition::new(x, -7, -9), model, false);
    }
    let empty = collector.model(vec![], vec![]);
    collector.block(BlockPosition::new(i32::MAX, 0, 0), empty, false);
    let bounds = BoundingBox::new([-4.0, -7.0, -9.0], [-2.0, -7.0, -9.0]);
    let mesh = PreparedMesh::shaded(vec![], collector.finish(), bounds);
    let batch = BatchPacker::new(None, 0, 0, f32::INFINITY)
        .pack(mesh)
        .unwrap();
    assert_eq!(batch.origin, [-5.5, -7.875, -10.5]);
    assert_eq!(batch.extent, [5.5, 2.125, 3.0]);
    let cut = batch.shaded_caps.unwrap().expose(-7, -7);
    let [part] = cut.parts.as_slice() else {
        panic!("small top and bottom faces should share a draw");
    };
    assert_eq!(part.min, batch.origin);
    assert_eq!(part.max, [0.0, -5.75, -7.5]);
    assert_eq!(part.vertex_count, 24);
    check_indices(&cut);
    let mut vertices = cut.geometry[..part.index_offset].chunks_exact(SHADER_VERTEX_STRIDE);
    for face in corners {
        for x in -4..=-2 {
            for [dx, dy, dz] in face {
                let vertex = vertices.next().unwrap();
                let position = [x as f32 + dx, -7.0 + dy, -9.0 + dz];
                for (axis, expected) in position.into_iter().enumerate() {
                    let at = axis * 2;
                    let encoded = u16::from_le_bytes([vertex[at], vertex[at + 1]]);
                    let step = batch.extent[axis] / 65535.0;
                    let actual = batch.origin[axis] + f32::from(encoded) * step;
                    assert!((actual - expected).abs() <= step, "{actual} != {expected}");
                }
            }
        }
    }
}
