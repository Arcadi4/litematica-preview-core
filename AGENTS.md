# LitematicaPreview Core

Shared Rust library `litematica-preview-core` (`litematica_preview_core`) behind
[LitematicaPreview](https://github.com/Arcadi4/LitematicaPreview) and
[LitematicaQL](https://github.com/Arcadi4/LitematicaQL). The crate root is the
package root; there is no workspace and no app code.

- `src/`: bounded readers (`decode.rs`, `litematic.rs`, `litematic_stream.rs`,
  `mca.rs`, `schematic.rs`, `structure_nbt.rs`, `bounded_nbt.rs`), region
  sessions (`regions/`), meshing
  (`meshing.rs`, `meshing/atlas.rs`, `meshing/builder.rs`, `meshing/light.rs`),
  the shader vertex layout (`shading.rs`), worker fan-out
  (`parallel.rs`), upload-ready batch preparation (`batch.rs`), and the chunked
  public API (`stream.rs`, `lib.rs`).
- `tests/`: five integration suites plus `inspect_memory.rs`, an opt-in ignored
  allocation diagnostic.
- `Fixtures/Formats/`: one minimal fixture per supported format.
- `ThirdParty/`: bundled dependency license texts.

## Commands

There is no Node.js tooling; every task is a cargo command.

- Format check: `cargo fmt -- --check`
- Tests: `cargo test --locked`
- Consumer smoke test: `cargo package --locked --allow-dirty`, then
  `cargo test --manifest-path target/package/litematica-preview-core-<version>/Cargo.toml --lib --locked`

## Constraints

- Preserve bounded decoding, Java binary NBT fallback, and brace-state SNBT
  normalization until real fixtures justify changes.
- schematic-mesher 0.2.2 still mounts `north` and `south` item frames on the
  opposite block boundary. The input mapping in `src/meshing.rs` compensates for
  it. Remove that compensation with the upstream fix. `east`/`west` chest facing
  was fixed in 0.2.2, so chest facing must not be mirrored.
- Blended layers draw in emission order without sorting. Mesh fluids, and the water
  of waterlogged blocks, before every other state so panes blend over the water
  behind them from any side.
- Keep opaque, cutout, and transparent parts separate. Greedy materials use their
  own repeating textures. The atlas is shared and clamped. Never flatten them.
- Include greedy parts in triangle counts and bounds. `schematic_mesher 0.2.1`'s
  `total_triangles()` and `is_empty()` omit them.
- Frame geometry bounds rather than chunk-padded schematic dimensions.
- Entity instances keep their exact NBT `Pos`; `EntityInstance` stores the
  floored cell plus the remainder that places the model. Never pack an entity
  into the block records: one record per cell would stack every entity sharing
  a block and lose their spacing. Each instance is built alone from its cell and
  translated, so entity counts and off-grid positions both survive.
- `MeshStream::new` guarantees compact 24-byte vertices. `load_chunks` uses the
  same packer but preserves positions as float3 in 28-byte vertices when actual
  geometry spans more than 256 blocks along any axis. Consumers use
  `vertex_stride`; origin/extent always describe actual geometry, even when
  the float layout needs an identity shader transform.
- Shader rules (`MeshStream::with_rules`, `RegionSessionOptions::rules`) switch
  every batch to 44-byte vertices without greedy textures; only font
  pages join atlas zero. Rules are asked per palette state, never per block.
  Output without rules must stay byte-identical.
- Faces that sample the atlas cannot merge, so `src/shaded_caps.rs` keeps the
  hidden tops and bottoms of a shaded batch as rows of blocks and writes only
  the layers a cut exposes. Never emit all of them as geometry: they would
  more than double a batch of shallow terrain, and grow with its depth.
- A shaded face against a full block that occludes in the game's registry is
  hidden even when that block's textures have holes, as on grass blocks. The
  mesher's culler keeps such faces, which without a pack only a cut can show.
  Here they would be black, because no light reaches them.
- Shader light is flooded from source blocks per mesh chunk. Never read saved
  `BlockLight`/`SkyLight`: schematics have none, and streams and sessions must
  agree. Each grid reaches `light::REACH` cells past the drawn ones, so
  neighbours match at their border. A session may read only decoded source
  columns, never residency, and must flood before trimming the column LRU. A
  missing column is air. The one-block halo already loads every column in reach
  because mesh chunks span whole source columns and `REACH` is below 16.
- Texture IDs are stream-wide; publish RGBA pixels only on first use and retain
  identity rather than image bytes. Atlas zero clamps without mipmaps; greedy
  textures repeat and can generate mipmaps.
- `src/meshing/atlas.rs` packs the shared atlas. schematic-mesher 0.2.1 places a
  tile wider than its atlas past the texture edge, so a tile read from a local
  atlas is clamped and loses that edge.
- Sign boards keep independent front and back lines, dye and glow. Legacy
  `Text1`..`Text4` are front-only. Use the mesher's sign detection for standing,
  wall and hanging boards, including new woods. Convert Java rotation 4 (west)
  to the mesher's 12 for standing and ceiling signs, never wall facings.
  `meshing/sign_board.rs` strips both faces before meshing the plain board. The
  module draws ASCII from the pack's font tile when it fits. Other BMP glyphs
  and fallback ASCII use GNU Unifont. Each high byte selects one immutable
  clamped cutout page under `_font/unifont/`, expanded to RGBA on first use.
  The shared block atlas never carries a Unicode page. Each line keeps the slot
  it was typed into. Layout copies vanilla's sign renderers: a 10 pixel line
  (9 when hanging) at the model's two thirds (nine tenths when hanging) text
  scale, and a line truncated to 90 pixels (60 when hanging) at a word
  boundary, then centred. Plain board text draws at 40% of its dye; a glowing
  board fills with the dye over an outline of that shade, or warm white
  (`0xFFF0EBCC`) when the dye is black.
- `RegionSession` keeps region files open and meshes requested spatial chunks
  on demand. It uses one `PackAtlas` for its lifetime: the atlas is built from
  every block model, block/entity/particle texture and the missing sentinel, and
  mesh-time references absent from it alias that sentinel instead of repacking.
  Repacking would move every resident batch's UVs. Coordinates are absolute.
  Decoded chunks store `u16` session palette indices per absolute 16-high
  section (index 0 is air), and a mesh chunk gathers only the sections
  intersecting its bounds plus one halo block. Residency never pins decoded
  columns: they live in a bounded 64-column LRU and a re-request re-decodes.
  Releasing a mesh chunk frees only its geometry;
  `resident_bytes` is an incremental O(1) sum over columns, batches,
  session-level greedy textures (counted once) and the uploaded atlas pixels.
  Region paths are indexed without opening; headers and an eight-file
  descriptor LRU load on demand and refresh when length or mtime changes.
  Entity MCA files are not joined yet, and new region files are not discovered
  mid-session, so preview a world while it is closed in Minecraft.
- `RegionSession::open_columns` meshes each request as a full-height column
  band (`COLUMN_LAYERS`), so either neighbour column may be absent. The main
  mesh keeps the full halo for culling and ambient occlusion but drops every
  face on a column cut. A second mesh of only the edge blocks supplies those
  faces against a context of the edge blocks plus the fluid beyond each cut.
  A waterlogged neighbour contributes only its water. Fluid sides culled
  against the same fluid come back as walls. Blended cut faces are split into
  one quad per edge cell (front and back for fluids) and tagged with
  `CutSide`/`CutGroup`. Hosts hide a cell when the resident neighbour has the
  same group on the opposite side.
  With `caps` enabled and no shader rules, cap parts follow ordinary parts.
  Their layer ranges cover only hidden tops. Bounds and resident bytes include
  them, but geometry counts do not. Water and lava never share parts with dry
  geometry. Hosts draw exposed liquid caps before ordinary parts and dry caps
  last, as `MeshBatch::draws` does.
- `panic = "unwind"` is required: hosts recover from a panic in this crate, so a
  malformed schematic must not terminate their process or poison a cached pack.
