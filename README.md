# LitematicaPreview Core

`litematica-preview-core` is the shared Rust backend for
[LitematicaPreview](https://github.com/Arcadi4/LitematicaPreview) (Windows
desktop) and [LitematicaQL](https://github.com/Arcadi4/LitematicaQL) (macOS).
It decodes the seven supported Minecraft schematic formats under fixed budgets
and streams validated, GPU-ready geometry and first-use RGBA textures to the
caller. Consumers upload the buffers without repacking vertices or indices.

## Supported formats

`.litematic`, `.schem`, `.schematic`, `.nbt`, `.snbt`, `.mcstructure`, `.nusn`.

## Usage

```toml
[dependencies]
litematica-preview-core = "0.5.0"
```

`load_chunks` is the main entry point: it decodes input, meshes it against a
resource pack, and invokes a callback per chunk. Callbacks may return an error to
stop early, which discards unpublished work.

```rust
use litematica_preview_core::{load_chunks, PreviewOptions};
use nucleation::meshing::ResourcePackSource;

let pack = ResourcePackSource::from_bytes(&pack_bytes)?;
load_chunks(
    &schematic_bytes,
    &pack,
    PreviewOptions::default(),
    |batch| {
        // Upload batch.geometry using batch.parts and batch.vertex_stride.
        // batch.textures contains only images first used by this stream.
        Ok(())
    },
    |_, _| Ok(()),
    || Ok(()),
)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`decode_with_options` returns a compact `DecodedSchematic`; `MeshStream` borrows
it and a resource pack to produce independently owned batches through a bounded
worker window. Call `take_atlas` to upload the atlas before meshing, or let the
first nonempty batch deliver it. `decode` remains available for callers that
need a dense schematic. Content decoding uses bounded readers.

`DecodedSchematic::metadata()` returns the detected format, saved descriptive
fields and versions, Unix millisecond timestamps, and region and entity counts.
Its `dimensions` include empty margins and gaps between regions. Use
`content_dimensions()` for just the occupied blocks.

For a file list, `read_litematic_metadata(reader)` reads up to 256 KiB each of
compressed and expanded data. It returns the file's declared values, which can
differ from decoded values, or `None` if the header is unavailable.

Count successful `MeshStream::next` batches from zero, including empty ones.
If a call fails or is cancelled, the next call retries the same index. Textures
still reach the caller on their first successful use. Keep those textures if
you discard geometry: `remesh(index, ...)` rebuilds a previously delivered
batch with the same texture IDs and blended draw order, without resending
pixels or advancing the stream.

For `.litematic` previews, `decode_with_options` and `load_chunks` read one
NBT document even when it spans multiple gzip members. They skip inventory
contents and other data that does not affect rendering. Skipped bytes still
count toward the decompression limit.

### Region streaming

A `RegionSession` reads a set of Anvil region files lazily and meshes requested
spatial chunks on demand, so a viewer can load and unload chunks as the camera
moves. All coordinates stay absolute. Build one `PackAtlas` per composed pack
stack; its tiles never move, so resident batches keep their UVs as new regions
enter.

```rust
use litematica_preview_core::{
    PackAtlas, PreviewOptions, RegionSession, RegionSessionOptions, RegionStep,
};
use nucleation::formats::limits::DecodeLimits;

let atlas = PackAtlas::build(&pack, 8_192)?;
let mut session = RegionSession::open(
    &paths,
    &pack,
    atlas,
    RegionSessionOptions {
        preview: PreviewOptions { chunk_size: Some(32), ..PreviewOptions::default() },
        limits: DecodeLimits::default(),
        caps: false,
        rules: None,
    },
    &|| Ok(()),
)?;
session.set_requests(&[(0, 0, 0), (1, 0, 0)]);
while let RegionStep::Batch(batch) = session.step(&|| Ok(()))? {
    // Upload batch; session.release(chunks) frees its geometry.
}
session.release(&[(0, 0, 0)]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Regions are usually paths. Pass `RegionSource::Memory` for data that is not on disk.
The session parses `r.<x>.<z>.mca` names itself; other paths and unreadable
region files are skipped and reported through `take_warnings`, and a corrupt
peer never fails the stream. Region headers and file descriptors are loaded on
demand with a small descriptor LRU, so a world with thousands of regions does
not exhaust the host's file limit. Headers refresh when a file's length or
modification time changes, but new region files are not discovered
mid-session; preview a world while it is closed in Minecraft. Decoded source columns are cached in a bounded
64-column LRU independent of which mesh chunks are resident, so a re-request
re-decodes instead of pinning memory. `take_atlas` hands the atlas pixels to
the host once; `resident_bytes` counts decoded columns, resident geometry,
session-level greedy textures and the uploaded atlas.

Use `RegionSession::open_columns` with `caps: true` to cut a world at a
source block layer. Draw ordinary parts up to the ceiling and only the
`batch.caps` ranges for that layer. `batch.draws(Some(layer))` yields both in
order. Caps are stored after ordinary parts, so a host that keeps its own draw
list must reorder them: selected liquid caps, then ordinary parts in stored
order, then selected dry caps. Otherwise exposed water covers the glass in
front of it. Ranges use part-local index offsets and are sorted by part, then
layer. A batch can contain only caps. Bounds and
resident bytes include caps, but vertex, index, triangle and part counts do
not. `RegionSession::open` ignores `caps`.

### Upload format

The compact vertex layout is 24 bytes: UNORM16x4 position, float2 UV,
SNORM8x4 normal, and UNORM8x4 color. Positions decode using the batch's actual
geometry `origin` and `extent`, not its source chunk-grid bounds. Parts use
16-bit indices up to 65,536 vertices and 32-bit indices above that boundary.
All multibyte values are little-endian, with 4-byte-aligned part offsets.

`MeshStream::new` always uses the compact layout. `load_chunks` preserves detail
in batches spanning more than 256 blocks along any axis by using a 28-byte
layout with absolute float3 positions, followed by the same UV, normal, and
color attributes. Check `vertex_stride` before binding attributes; the float
layout uses an identity position transform. No rendering-platform switch is
needed.

### Shader pack geometry

Hosts that draw with Minecraft shader packs can ask for 44-byte vertices
(`SHADER_VERTEX_STRIDE`) through `MeshStream::with_rules` or
`RegionSessionOptions::rules`. `ShaderRules` maps each block state to a pack's
block ID and render layer, and each entity to its ID. The first 24 bytes match
the compact layout, except that the color leaves out ambient occlusion. The rest is:

| Offset | Format | Content |
|---|---|---|
| 24 | UNORM8x4 | block light, sky light, ambient occlusion, unused |
| 28 | SNORM8x4 | tangent along +U, handedness in w |
| 32 | UNORM16x2 | center of the quad's UV rectangle |
| 36 | SINT8x4 | 64 × offset to the block center, light emission in w |
| 40 | SINT32 | block or entity ID, -1 when unmapped |

Every block face uses the atlas in this layout, so there are no greedy textures.
`MeshPart::class` separates terrain, block entities and entities.

To cut such a batch, use `batch.shaded_caps` in place of `batch.caps`. It keeps the
hidden faces of all layers in a compact form. `expose(low, high)` returns the geometry
for showing only layers `low` to `high`: the top faces of `high` and the bottom faces of
`low`, encoded in the batch's `origin` and `extent`. `largest_cut` tells how much memory
that takes at most. `MeshStream::with_rules` always includes these faces. Sessions
include them with `caps: true`, through `open_columns` only.

Light comes from the blocks, not from light saved in a world. `material_maps`
on `MeshStream` and `PackAtlas` returns the pack's normal and specular textures,
laid out like the atlas. For regions, call `material_maps` before passing the
atlas to the session.

`PackAtlas::build` and `PackAtlas::build_for_states` keep the original texture
layout, including `_n` and `_s` tiles. To save space, use
`PackAtlas::build_for_shaders` instead of `PackAtlas::build`. It omits normal
and specular companions from the color atlas unless a model uses them as
colors. Setting `RegionSessionOptions::rules` does not change the atlas.

### Textures

Texture zero is the clamped atlas and must not generate mipmaps. Greedy
textures repeat and may generate mipmaps. Texture IDs remain stable throughout
the stream; PNGs are decoded only on first use, and the producer retains
neither encoded nor decoded image bytes after delivery. Batch geometry counts
and bounds include greedy parts and entities. `info.texture_count` reports
the distinct textures known to the stream so far.

Water and lava use separate parts in both schematics and regions. Check
`part.liquid` to skip either liquid without hiding a waterlogged host block.
Draw blended parts in order so panes blend over water.

## Resource packs

The crate ships no resource pack. Consumers pass their own bytes to
`ResourcePackSource` (from `nucleation`), the same packs the apps bundle.

## Development

Requires a current stable Rust toolchain.

```bash
cargo fmt -- --check
cargo test --locked
```

`Fixtures/Formats/` holds one minimal fixture per supported format, used by the
integration tests.

`tests/inspect_memory.rs` is an opt-in allocation diagnostic, ignored during a
normal `cargo test`:

```bash
LP_MEMORY_INPUT=path/to/schematic LP_MEMORY_PACK=path/to/pack.zip \
  cargo test --test inspect_memory -- --ignored --nocapture
```

Set `LP_MEMORY_MODE=dense` to measure the dense decoder instead of the preview
path.

To confirm the published crate builds from exactly the files a registry consumer
receives:

```bash
cargo package --locked --allow-dirty
cargo test --manifest-path target/package/litematica-preview-core-0.5.0/Cargo.toml --lib --locked
```

## License

AGPL-3.0-only. See [LICENSE](LICENSE).
