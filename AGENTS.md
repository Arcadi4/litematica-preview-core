# LitematicaPreview Core

Internal Rust library shared by [LitematicaPreview](https://github.com/Arcadi4/LitematicaPreview)
and [LitematicaQL](https://github.com/Arcadi4/LitematicaQL).

## Checks

- `cargo fmt -- --check`
- `cargo test --locked`
- For packaging changes, run `cargo package --locked --allow-dirty`, then
  `cargo test --manifest-path target/package/litematica-preview-core-<version>/Cargo.toml --lib --locked`.

## Input and host safety

- Keep `panic = "unwind"`. Hosts must recover from malformed input without
  losing the process or poisoning a cached resource pack.
- Bound all decoding, including skipped data. One `.litematic` document can
  span gzip members. A missing header within the read budget doesn't imply
  an invalid file.
- Require real fixtures before changing Java binary NBT fallback or brace-state
  SNBT normalization.
- Preserve each entity's exact `Pos`. Multiple entities can share a block cell.

## Rendering contracts

- Frame actual geometry, including greedy parts, rather than declared or padded
  dimensions. Float positions need an identity transform even when the batch
  reports nonzero bounds.
- Keep opaque, cutout and blended parts separate. Hosts draw in emission order:
  emit fluids, including water in waterlogged blocks, before glass and panes.
  Draw exposed liquid caps first and dry caps last.
- Clamp the atlas without mipmaps. Greedy textures repeat. Never repack a live
  atlas: doing so invalidates UVs in resident batches.
- Count empty batches when indexing remesh requests. Failures and cancellations
  don't advance the index. Hosts must keep shared textures after evicting
  geometry because remeshing doesn't resend pixels.
- Shader rules must leave output byte-identical when disabled. Compute light
  from source blocks across chunk boundaries, not saved light or resident
  meshes. Flood before evicting decoded columns so adjacent chunks agree.
- Use registry occlusion for shaded faces. Texture holes can otherwise expose
  unlit faces. Generate hidden cap geometry only for layers a cut exposes.
- At column cuts, keep neighbours for culling and ambient occlusion even when
  their meshes aren't resident. Hide a blended edge cell only when the resident
  neighbour has a matching group on the opposite side.

## Temporary limitations

Document each active upstream limitation here in `AGENTS.md` and state when
to remove the note and any workaround. Recheck on dependency upgrades.
Remove both once a regression test passes without the workaround.

- Remove the `schematic-mesher` facing corrections independently when north
  and south item frames mount on the correct boundaries and Java rotation 4
  faces west on standing and ceiling signs. Never mirror chests or wall signs.
- `MeshOutput` counts and emptiness checks ignore greedy geometry. Drop
  separate accounting once those helpers handle greedy-only meshes.
- Oversized tiles can extend beyond the mesher's local atlas. Retire the
  edge clamp when the mesher preserves the full tile within the atlas.
- The mesher omits per-face culling and ambient occlusion directions. Replace
  the inference from quad order when it supplies both.
- Resource pack ZIP limits rely on declared sizes. Keep the preflight check
  until the parser bounds actual decompressed bytes.
- `nucleation` keeps chunk NBT parsing private. Drop Anvil record reframing
  when it exposes a bounded chunk decoder.
- Region sessions don't notice rewritten files. Reopen to read changed blocks
  until sessions support rescanning. Separate entity `.mca` files aren't merged
  with terrain, and external `.mcc` chunks are skipped.
