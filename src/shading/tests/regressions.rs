use super::*;
use nucleation::block_entity::BlockEntity;
use nucleation::nbt::{NbtMap, NbtValue};
use schematic_mesher::mesher::{element::MeshBuilder, face_culler::FaceCuller};
use schematic_mesher::resource_pack::TextureData;

fn origin_chunk(
    blocks: &[(i32, i32, i32, BlockState)],
    pack: &ResourcePackSource,
    config: &MeshConfig,
) -> MeshBatch {
    let source =
        CompactBlocks::from_schematic(build(blocks), Some(16), None, false, &|| Ok(())).unwrap();
    let chunks =
        ChunkMeshes::from_source(&source, pack, config, Some(&Rules(None)), &|| Ok(())).unwrap();
    let mesh = chunks
        .map(Result::unwrap)
        .find(|mesh| mesh.chunk_coord == Some((0, 0, 0)))
        .unwrap();
    BatchPacker::new(None, 0, 0, f32::INFINITY)
        .pack(mesh)
        .unwrap()
}

#[test]
fn missing_dirt_in_the_chunk_and_halo_leaves_stone_open_to_the_sky() {
    let stone = (15, 1, 1, BlockState::new("minecraft:stone"));
    let alone = batch(build(std::slice::from_ref(&stone)), Some(&Rules(None)));
    let surrounded = origin_chunk(
        &[
            stone,
            (15, 2, 1, BlockState::new("minecraft:dirt")),
            (16, 1, 1, BlockState::new("minecraft:dirt")),
        ],
        &pack(),
        &MeshConfig::new(),
    );
    // Match the isolated cube's triangles, including the light and AO at each corner.
    for channel in [25, 26] {
        assert_eq!(triangles(&surrounded, channel), triangles(&alone, channel));
    }
    let exposed: Vec<_> = all_vertices(&surrounded)
        .into_iter()
        .filter(|v| v.normal[0] > 0.9 || v.normal[1] > 0.9)
        .collect();
    assert_eq!(exposed.len(), 8);
    assert!(exposed.iter().all(|v| v.id == STONE && v.light[1] > 0));
}

struct SignRules;

impl ShaderRules for SignRules {
    fn block(&self, name: &str, properties: &[(&str, &str)]) -> BlockRule {
        let id = match (name, properties) {
            ("minecraft:oak_sign", [("rotation", "4"), ("waterlogged", "false")]) => 1,
            (
                "minecraft:oak_hanging_sign",
                [
                    ("attached", "true"),
                    ("rotation", "4"),
                    ("waterlogged", "false"),
                ],
            ) => 2,
            ("minecraft:oak_wall_sign", [("facing", "east"), ("waterlogged", "false")]) => 3,
            ("minecraft:oak_wall_hanging_sign", [("facing", "east"), ("waterlogged", "false")]) => {
                4
            }
            _ => return BlockRule::default(),
        };
        BlockRule { id, layer: None }
    }

    fn entity(&self, _: &str) -> i32 {
        -1
    }
}

#[test]
fn written_signs_match_java_states_and_their_letters_face_the_same_way() {
    let mut world = UniversalSchematic::new("written signs".into());
    for (x, state) in [
        (
            0,
            BlockState::new("minecraft:oak_sign").with_property("rotation", "4"),
        ),
        (
            3,
            BlockState::new("minecraft:oak_hanging_sign")
                .with_property("rotation", "4")
                .with_property("attached", "true"),
        ),
        (
            6,
            BlockState::new("minecraft:oak_wall_sign").with_property("facing", "east"),
        ),
        (
            9,
            BlockState::new("minecraft:oak_wall_hanging_sign").with_property("facing", "east"),
        ),
    ] {
        world.set_block(x, 0, 0, &state.with_property("waterlogged", "false"));
        let mut entity = BlockEntity::new("minecraft:sign".into(), (x, 0, 0));
        let mut text = NbtMap::new();
        text.insert("Text1".into(), NbtValue::String("\u{4e2d}".into()));
        text.insert("GlowingText".into(), NbtValue::Byte(1));
        entity.set_nbt(text);
        world.set_block_entity(
            nucleation::block_position::BlockPosition::new(x, 0, 0),
            entity,
        );
    }
    let batch = batch(world, Some(&SignRules));
    let mut lettering = [false; 4];
    for part in &batch.parts {
        for vertex in vertices(&batch, part) {
            let sign = (vertex.centre[0] / 3.0).round() as usize;
            assert_eq!(vertex.id, sign as i32 + 1);
            if part.texture_index != 0 {
                lettering[sign] = true;
                let facing = if sign < 2 { -1.0 } else { 1.0 };
                assert!(near(vertex.normal, [facing, 0.0, 0.0], 0.01));
            }
        }
    }
    assert!(lettering.into_iter().all(|drawn| drawn));
}

#[test]
fn cutting_unculled_fluid_stacks_exposes_both_sides_of_the_kept_layer() {
    let mut pack = pack();
    for path in ["block/lava_still", "block/lava_flow"] {
        pack.pack_mut().add_texture(
            "minecraft",
            path,
            TextureData::new(16, 16, [255, 90, 0, 255].repeat(16 * 16)),
        );
    }
    let mut blocks = Vec::new();
    for y in 0..3 {
        blocks.push((0, y, 0, BlockState::new("minecraft:water")));
        blocks.push((2, y, 0, BlockState::new("minecraft:lava")));
    }
    let batch = origin_chunk(&blocks, &pack, &MeshConfig::new().with_culling(false));
    let caps = batch.shaded_caps.as_ref().unwrap();
    assert!(caps.expose(0, 2).geometry.is_empty());
    let cut = caps.expose(1, 1);
    let mut sides = BTreeMap::new();
    for part in &cut.parts {
        let liquid = part.liquid.unwrap();
        let (x, alpha) = match liquid {
            Liquid::Water => (0.0, 2),
            Liquid::Lava => (2.0, 0),
        };
        assert_eq!(part.alpha_mode, alpha);
        for vertex in read(&batch, &cut.geometry, part) {
            assert!(near(vertex.centre, [x, 1.0, 0.0], 0.02));
            let up = vertex.normal[1];
            assert!((vertex.position[1] - (1.0 + up * 0.5)).abs() < 0.01);
            *sides.entry((liquid, up as i32)).or_insert(0) += 1;
        }
    }
    for liquid in [Liquid::Water, Liquid::Lava] {
        assert_eq!(sides[&(liquid, 1)], 4);
        assert_eq!(sides[&(liquid, -1)], 4);
    }
}

#[test]
fn an_opaque_column_edge_stays_lit_when_the_next_column_is_not_drawn() {
    let pack = pack();
    let pack = pack.pack();
    let config = meshing::mesher_config(&MeshConfig::new().with_greedy_meshing(false));
    let palette = [meshing::block_state_to_input_block(&BlockState::new(
        "minecraft:stone",
    ))];
    let wet = palette.each_ref().map(builder::wet);
    let edge = BlockPosition::new(15, 1, 8);
    let context = [edge, edge.neighbor(Direction::East)].map(|cell| (cell, &palette[0]));
    let atlas = atlas::build(pack, &config, context.into_iter()).unwrap();
    let mut mesher = StateMesher::new(pack, &config, &atlas, false);
    let states = [mesher.shading(&palette[0], &wet[0], &Rules(None)).unwrap()];
    // The source and light flood include both columns. Only the left one is resident.
    let cells = context.map(|(cell, _)| (cell, states[0].light));
    let sky = SkyTops::collect(cells.into_iter());
    let light = Light::new([-2; 3], [19; 3], cells.into_iter(), &sky);
    let shading = Shading {
        states: &states,
        water: BlockRule::default(),
        light: &light,
    };
    let mesh = builder::mesh_columns(
        MeshParams {
            pack,
            config: &config,
            shared_atlas: &atlas,
            palette: &palette,
            atlas_only: &[false],
            plain: None,
            wet: &wet,
            blocks: &[(edge, 0)],
            context: &context,
            entities: &[],
            bounds: BoundingBox::new([0.0; 3], [16.0; 3]),
            alias_missing_refs: false,
            font: None,
            shading: Some(&shading),
        },
        false,
    )
    .unwrap();
    let batch = BatchPacker::new(None, 0, 0, f32::INFINITY)
        .pack(mesh)
        .unwrap();
    let face: Vec<_> = all_vertices(&batch)
        .into_iter()
        .filter(|v| v.normal[0] > 0.9 && (v.position[0] - 15.5).abs() < 0.01)
        .collect();
    assert_eq!(face.len(), 4);
    assert!(face.iter().all(|v| v.light[1] > 0 && v.occlusion > 0));
}

#[test]
fn rotated_mixed_layers_cull_the_same_triangles_as_the_upstream_mesher() {
    let mut source = meshing::tests::test_pack();
    let pack = source.pack_mut();
    let mut panel = pack.get_model("minecraft:block/stone").unwrap().elements[0].clone();
    for (side, face) in &mut panel.faces {
        face.texture = match side {
            Direction::North | Direction::South => "block/glass",
            Direction::East | Direction::West => "block/oak_leaves",
            Direction::Up | Direction::Down => "block/stone",
        }
        .into();
    }
    // An inset overlay blends despite its opaque tile. The pane behind it
    // culls against a different side than its normal, before variant rotation.
    let mut glow = panel.clone();
    glow.shade = false;
    glow.to = [12.0; 3];
    glow.from = [4.0; 3];
    glow.faces.retain(|side, _| *side == Direction::Up);
    glow.faces.get_mut(&Direction::Up).unwrap().cullface = None;
    panel.faces.get_mut(&Direction::North).unwrap().cullface = Some(Direction::East);
    pack.add_model(
        "minecraft",
        "block/panel",
        BlockModel {
            elements: vec![glow, panel],
            ..BlockModel::default()
        },
    );
    let variant = ModelVariant {
        model: "block/panel".into(),
        x: 90,
        y: 90,
        uvlock: false,
        weight: 1,
    };
    pack.add_blockstate(
        "minecraft",
        "panel",
        BlockstateDefinition::Variants(HashMap::from([(String::new(), vec![variant])])),
    );
    // Put stone against each world side in turn. Swapping two faces of the
    // same alpha mode can keep all the counts while hiding the wrong triangle.
    let mut blocks = Vec::new();
    for (i, side) in Direction::ALL.into_iter().enumerate() {
        let x = 2 + 4 * (i as i32 % 3);
        let z = 2 + 4 * (i as i32 / 3);
        let next = BlockPosition::new(x, 2, z).neighbor(side);
        blocks.push((x, 2, z, BlockState::new("minecraft:panel")));
        blocks.push((next.x, next.y, next.z, BlockState::new("minecraft:stone")));
    }
    let mut config = MeshConfig::new().with_greedy_meshing(false);
    // Rotated AO can legitimately choose a different diagonal.
    config.ambient_occlusion = false;
    let batch = origin_chunk(&blocks, &source, &config);
    let config = meshing::mesher_config(&config);
    let pack = source.pack();
    let inputs: Vec<_> = blocks
        .iter()
        .map(|(x, y, z, state)| {
            (
                BlockPosition::new(*x, *y, *z),
                meshing::block_state_to_input_block(state),
            )
        })
        .collect();
    let context: Vec<_> = inputs.iter().map(|(pos, block)| (*pos, block)).collect();
    let atlas = atlas::build(pack, &config, context.iter().copied()).unwrap();
    let culler = FaceCuller::new(pack, &context);
    let mut upstream = MeshBuilder::new(pack, &config, Some(&culler), None, None);
    for &(pos, block) in &context {
        upstream.add_block(pos, block).unwrap();
    }
    let (solid, cutout, blend, ..) = upstream.build(Some(atlas)).unwrap();
    let corner = |p: [f32; 3], n: [f32; 3], uv: [f32; 2], alpha: u8| {
        (
            p.map(|v| (v * 64.0).round() as i32),
            n.map(|v| (v * 127.0).round() as i8),
            uv.map(f32::to_bits),
            alpha,
        )
    };
    let mut expected = Vec::new();
    for (mode, layer) in (0..).zip([solid, cutout, blend]) {
        for triangle in layer.indices.as_chunks::<3>().0 {
            let corners = triangle.map(|i| {
                let i = i as usize;
                corner(
                    layer.positions[i],
                    layer.normals[i],
                    layer.uvs[i],
                    (layer.colors[i][3] * 255.0).round() as u8,
                )
            });
            expected.push((mode, corners));
        }
    }
    let mut actual = Vec::new();
    for part in &batch.parts {
        let vertices = vertices(&batch, part);
        let end = part.index_offset + part.index_count as usize * 2;
        for triangle in batch.geometry[part.index_offset..end].as_chunks::<6>().0 {
            let corners = [0, 2, 4].map(|i| {
                let index = u16::from_le_bytes([triangle[i], triangle[i + 1]]);
                let v = &vertices[usize::from(index)];
                corner(v.position, v.normal, v.uv, v.tint[3])
            });
            actual.push((part.alpha_mode, corners));
        }
    }
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, expected);
}

#[test]
fn tiled_light_preserves_water_before_glass_and_lights_across_tile_edges() {
    let scene = |tiled| {
        let mut blocks = Vec::new();
        for boundary in [0, 128] {
            blocks.push((boundary - 2, 0, 0, BlockState::new("minecraft:torch")));
            for x in [boundary - 1, boundary] {
                blocks.push((x, 0, 0, BlockState::new("minecraft:water")));
                blocks.push((x, 0, 1, BlockState::new("minecraft:stone")));
                blocks.push((x, 0, 2, BlockState::new("minecraft:glass")));
            }
        }
        let mut world = build(&blocks);
        let stand = |y| Entity::new("minecraft:armor_stand".into(), (0.5, y, 0.5));
        world.add_entity(stand(1.0));
        if tiled {
            // Widen only the light volume, not the schematic's block storage.
            world.add_entity(stand(16_384.0));
        }
        let batch = single_batch(world, None, Some(&Rules(None)));
        let blends: Vec<_> = batch
            .draws(None)
            .filter(|(part, _)| part.alpha_mode == 2 && part.class == PartClass::Terrain)
            .map(|(part, _)| part.liquid)
            .collect();
        assert_eq!(blends, [Some(Liquid::Water), None]);
        let mut lit = Vec::new();
        let mut far = false;
        for vertex in all_vertices(&batch) {
            if vertex.position[1] > 1000.0 {
                assert_eq!(vertex.id, ARMOR_STAND);
                far = true;
                continue;
            }
            lit.push((
                vertex.id,
                vertex.centre.map(|v| v.round() as i32),
                vertex.normal.map(|v| (v * 127.0).round() as i8),
                vertex.light,
                vertex.occlusion,
            ));
        }
        assert_eq!(far, tiled);
        assert!(lit.iter().any(|v| v.0 == ARMOR_STAND));
        for x in [0, 128] {
            assert!(
                lit.iter()
                    .any(|v| v.0 == WATER && v.1[0] == x && v.3[0] > 0)
            );
        }
        lit.sort_unstable();
        lit
    };
    assert_eq!(scene(true), scene(false));
}
