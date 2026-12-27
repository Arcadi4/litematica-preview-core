//! Pull-based, ordered mesh windows borrowing the decoded source and resource pack.
//! Results use the compact 24-byte vertex layout, or the 44-byte shader layout
//! throughout when the stream has shader rules. Use `load_chunks` when wide
//! unchunked geometry needs the float-position fallback.
use crate::{
    DecodedSchematic, MaterialMaps, MeshBatch, ShaderRules, Texture,
    batch::{BatchPacker, PreparedMesh},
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
        self.next_batch += 1;
        let batch = self.packer.pack(output)?;
        current()?;
        Ok(Some(batch))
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
}
