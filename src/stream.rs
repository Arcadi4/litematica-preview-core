//! Pull-based, ordered mesh windows borrowing the decoded source and resource pack.
//! Results use the compact 24-byte vertex layout, or the 44-byte shader layout
//! throughout when the stream has shader rules. Use `load_chunks` when wide
//! unchunked geometry needs the float-position fallback.
use crate::{
    DecodedSchematic, MaterialMaps, MeshBatch, ShaderRules, Texture,
    batch::{BatchPacker, PreparedMesh, replay::BlendOrder},
    meshing::ChunkMeshes,
    parallel,
};
use nucleation::meshing::{MeshConfig, ResourcePackSource};
use std::collections::VecDeque;

/// A single producer owns the stream; only the caller's cancellation signal may
/// overlap production. Source and pack must outlive the stream. Each result owns
/// its geometry independently. At most the requested worker window is retained.
pub struct MeshStream<'a> {
    chunks: ChunkMeshes<'a>,
    next_batch: usize,
    pending: VecDeque<PreparedMesh>,
    workers: usize,
    budget: Option<WorkBudget>,
    packer: BatchPacker,
    // Only batches with unordered translucent greedy planes need replay metadata.
    blend_orders: Vec<(usize, BlendOrder)>,
}

struct WorkBudget {
    bytes: usize,
    width: usize,
}

impl<'a> MeshStream<'a> {
    pub fn new(
        source: &'a DecodedSchematic,
        pack: &'a ResourcePackSource,
        config: &MeshConfig,
        workers: usize,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        Self::open(source, pack, config, None, workers, current)
    }

    /// A stream for shader packs. Every batch has
    /// [`SHADER_VERTEX_STRIDE`](crate::SHADER_VERTEX_STRIDE) vertices and samples
    /// only the atlas and font pages, even if `config` asks for greedy meshing.
    pub fn with_rules(
        source: &'a DecodedSchematic,
        pack: &'a ResourcePackSource,
        config: &MeshConfig,
        rules: &dyn ShaderRules,
        workers: usize,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        Self::open(source, pack, config, Some(rules), workers, current)
    }

    fn open(
        source: &'a DecodedSchematic,
        pack: &'a ResourcePackSource,
        config: &MeshConfig,
        rules: Option<&dyn ShaderRules>,
        workers: usize,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        if !(1..=8).contains(&workers) {
            return Err("The mesh worker window must be from 1 to 8.".into());
        }
        current()?;
        let mut chunks = ChunkMeshes::from_source(&source.source, pack, config, rules, current)?;
        let packer = BatchPacker::new(
            Some(Texture {
                index: 0,
                width: chunks.atlas_width(),
                height: chunks.atlas_height(),
                pixels: chunks.take_atlas_pixels(),
                repeat: false,
            }),
            source.block_count(),
            source.block_entity_count(),
            f32::INFINITY,
        );
        Ok(Self {
            chunks,
            next_batch: 0,
            pending: VecDeque::new(),
            workers,
            budget: None,
            packer,
            blend_orders: Vec::new(),
        })
    }

    pub fn batch_count(&self) -> usize {
        self.chunks.batch_count()
    }

    /// Limit newly prepared windows, not batches already queued or handed off.
    /// Start with one substantial job, then grow up to the requested worker
    /// count. Worker scratch and in-flight results can exceed the target; a
    /// single oversized result always makes progress, even at zero bytes.
    pub fn set_work_budget(&mut self, bytes: usize) {
        if let Some(budget) = &mut self.budget {
            if bytes < budget.bytes {
                budget.width = 1;
            }
            budget.bytes = bytes;
        } else {
            self.budget = Some(WorkBudget { bytes, width: 1 });
        }
    }

    /// The pack's normal and specular maps, laid out like the shared atlas. Each call rebuilds them.
    pub fn material_maps(&self) -> MaterialMaps {
        self.chunks.material_maps()
    }

    /// Transfer the atlas pixels once. Subsequent calls return empty pixels.
    pub fn take_atlas(&mut self) -> Texture {
        self.packer.take_atlas().unwrap_or_else(|| Texture {
            index: 0,
            width: self.chunks.atlas_width(),
            height: self.chunks.atlas_height(),
            pixels: Vec::new(),
            repeat: false,
        })
    }

    /// Return the next batch in order. An error, including cancellation, leaves
    /// the same index and its first-use textures available for a retry.
    pub fn next(
        &mut self,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<Option<MeshBatch>, String> {
        current()?;
        if self.next_batch == self.chunks.batch_count() {
            return Ok(None);
        }
        let output = if self.pending.is_empty() && self.chunks.can_mesh_inline(self.next_batch) {
            // A sparse leading chunk need not wait for the rest of a window.
            // Leave the full worker budget for the next substantial job.
            let result = parallel::run_task(|| self.chunks.mesh_at(self.next_batch));
            current()?;
            result?
        } else {
            if self.pending.is_empty() {
                self.fill_window(current)?;
            }
            current()?;
            self.pending.pop_front().expect("nonempty mesh window")
        };
        let order = BlendOrder::capture(&output);
        let batch = self
            .packer
            .pack_checked(output, None, current)
            // The consumed mesh must be regenerated before any queued successors.
            .inspect_err(|_| self.pending.clear())?;
        if let Some(order) = order {
            self.blend_orders.push((self.next_batch, order));
        }
        self.next_batch += 1;
        Ok(Some(batch))
    }

    /// Rebuild a delivered batch with its original blended draw order, without
    /// disturbing the ordered window. The host must retain the first-use textures.
    pub fn remesh(
        &mut self,
        index: usize,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<MeshBatch, String> {
        current()?;
        if index >= self.next_batch {
            return Err("Only a previously emitted mesh batch can be rebuilt.".into());
        }
        let mut mesh = if self.chunks.can_mesh_inline(index) {
            parallel::run_task(|| self.chunks.mesh_at(index))?
        } else {
            // Poll cancellation on the coordinator even for one large chunk.
            let mut mesh = None;
            self.generate(index..index + 1, |output| mesh = Some(output), current)?;
            mesh.expect("one mesh requested")
        };
        current()?;
        if let Ok(slot) = self.blend_orders.binary_search_by_key(&index, |&(i, _)| i) {
            self.blend_orders[slot].1.restore(&mut mesh)?;
        }
        self.packer.pack_checked(mesh, None, current)
    }

    fn fill_window(&mut self, current: &impl Fn() -> Result<(), String>) -> Result<(), String> {
        let width = self.budget.as_ref().map_or(self.workers, |b| b.width);
        let end = (self.next_batch + width).min(self.chunks.batch_count());
        // Reuse the empty queue, but publish it only after the entire window
        // succeeds. Cancellation or a panic must drop any partial results.
        let mut generated = std::mem::take(&mut self.pending);
        generated.reserve_exact(end - self.next_batch);
        let mut peak = 0;
        let mut retained = 0usize;
        self.generate(
            self.next_batch..end,
            |output| {
                if let Some(budget) = &self.budget {
                    let bytes = output.retained_bytes();
                    peak = peak.max(bytes);
                    retained = retained.saturating_add(bytes);
                    // Size is unknown until meshing. Keep an ordered prefix;
                    // a sudden increase is retried in a smaller window.
                    if !generated.is_empty() && retained > budget.bytes {
                        return;
                    }
                }
                generated.push_back(output);
            },
            current,
        )?;
        if let Some(budget) = &mut self.budget {
            budget.width = (budget.bytes / peak).clamp(1, self.workers);
        }
        self.pending = generated;
        Ok(())
    }

    fn generate(
        &self,
        indices: std::ops::Range<usize>,
        mut receive: impl FnMut(PreparedMesh),
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        parallel::ordered(
            indices.map(Ok),
            self.workers,
            true,
            |index, _| self.chunks.mesh_at(index),
            |output| {
                receive(output);
                Ok(())
            },
            current,
        )
    }

    /// Source cell bounds in block-center coordinates, before meshing. Returns
    /// `None` for an unchunked source or an index outside this stream.
    pub fn chunk_bounds(&self, index: usize) -> Option<([f32; 3], [f32; 3])> {
        self.chunks.chunk_bounds(index)
    }
}

#[test]
fn late_cancellation_preserves_the_emitted_prefix_and_first_use_pixels() {
    use crate::meshing::{CompactBlocks, tests::test_pack};
    use nucleation::{BlockState, UniversalSchematic};
    use std::cell::Cell;

    let mut model = UniversalSchematic::new("retry".into());
    let stone = BlockState::new("minecraft:stone");
    // A retry of the first chunk will fill a new worker window.
    for z in 0..9 {
        model.set_block(0, 0, z, &stone);
    }
    model.set_block(32, 0, 0, &BlockState::new("minecraft:glass"));
    model.set_block(64, 0, 0, &stone);
    let current = || Ok(());
    let source = DecodedSchematic {
        source: CompactBlocks::from_schematic(model, Some(32), None, false, &current).unwrap(),
        warnings: Vec::new(),
    };
    let pack = test_pack();
    for take_atlas in [false, true] {
        let mut stream =
            MeshStream::new(&source, &pack, &crate::mesh_config(), 3, &current).unwrap();
        if take_atlas {
            assert!(!stream.take_atlas().pixels.is_empty());
        }
        stream.fill_window(&current).unwrap();
        for index in 0..2 {
            // With a queued mesh there are no worker polls: entry, dequeue, then publication.
            let polls = Cell::new(0);
            let cancelled = stream.next(&|| {
                polls.set(polls.get() + 1);
                if polls.get() == 3 {
                    Err("cancelled".into())
                } else {
                    Ok(())
                }
            });
            assert_eq!(cancelled.err().as_deref(), Some("cancelled"));
            assert!(stream.remesh(index, &current).is_err());
            if index == 1 {
                let first = stream.remesh(0, &current).unwrap();
                assert_eq!(first.chunk_coord, Some((0, 0, 0)));
                assert!(first.textures.is_empty());
                assert_eq!(first.info.texture_count, 2);
            }

            let batch = stream.next(&current).unwrap().unwrap();
            assert_eq!(batch.chunk_coord, Some((index as i32, 0, 0)));
            let atlas = index == 0 && !take_atlas;
            assert_eq!(batch.textures.len(), 1 + usize::from(atlas));
            if atlas {
                assert_eq!(batch.textures[0].index, 0);
                assert!(!batch.textures[0].pixels.is_empty());
            }
            let material = batch.textures.last().unwrap();
            assert_eq!(material.index, index as u32 + 1);
            assert!(!material.pixels.is_empty());
            assert!(
                batch
                    .parts
                    .iter()
                    .any(|p| p.texture_index == material.index)
            );
        }
        let last = stream.next(&current).unwrap().unwrap();
        assert_eq!(last.chunk_coord, Some((2, 0, 0)));
        assert!(last.textures.is_empty());
        assert!(stream.next(&current).unwrap().is_none());
    }
}

#[test]
fn work_windows_expand_for_small_meshes_and_shrink_at_a_detail_boundary() {
    use crate::meshing::{CompactBlocks, tests::test_pack};
    use nucleation::{BlockState, UniversalSchematic};

    let mut model = UniversalSchematic::new("variable detail".into());
    let stone = BlockState::new("minecraft:stone");
    for x in 0..14 {
        // Enough blocks in every chunk to exercise the worker path. Isolated
        // blocks prevent greedy merging in the two larger chunks.
        let count = if (7..9).contains(&x) { 128 } else { 9 };
        for i in 0..count {
            model.set_block(32 * x + 2 * (i % 16), 2 * (i / 16), 0, &stone);
        }
    }
    let current = || Ok(());
    let source = DecodedSchematic {
        source: CompactBlocks::from_schematic(model, Some(32), None, false, &current).unwrap(),
        warnings: Vec::new(),
    };
    let pack = test_pack();
    let mut stream = MeshStream::new(&source, &pack, &crate::mesh_config(), 4, &current).unwrap();
    let small = stream.chunks.mesh_at(0).unwrap().retained_bytes();
    stream.set_work_budget(4 * small);
    for x in 0..14 {
        let batch = stream.next(&current).unwrap().unwrap();
        assert_eq!(batch.chunk_coord, Some((x, 0, 0)));
        match x {
            // Return the first result alone, then use all four workers.
            0 => assert!(stream.pending.is_empty()),
            1 => assert_eq!(stream.pending.len(), 3),
            // Only 5 and 6 fit. Retry 7 and 8 individually, in order.
            5 => assert_eq!(stream.pending.len(), 1),
            7 | 8 => assert!(stream.pending.is_empty()),
            // The smaller result at 9 allows another full window.
            10 => assert_eq!(stream.pending.len(), 3),
            _ => {}
        }
    }
    assert!(stream.next(&current).unwrap().is_none());
}
