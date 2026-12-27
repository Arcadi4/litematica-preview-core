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
    packer: BatchPacker,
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
            packer,
        })
    }

    pub fn batch_count(&self) -> usize {
        self.chunks.batch_count()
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
        if self.pending.is_empty() {
            let end = self
                .next_batch
                .saturating_add(self.workers)
                .min(self.chunks.batch_count());
            let mut generated = VecDeque::with_capacity(end - self.next_batch);
            parallel::ordered(
                (self.next_batch..end).map(Ok),
                self.workers,
                true,
                |index, cancelled| {
                    parallel::check_cancelled(cancelled)?;
                    self.chunks.mesh_at(index)
                },
                |output| {
                    generated.push_back(output);
                    Ok(())
                },
                current,
            )?;
            self.pending = generated;
        }
        current()?;
        let output = self.pending.pop_front().expect("nonempty mesh window");
        self.next_batch += 1;
        let batch = self.packer.pack(output)?;
        current()?;
        Ok(Some(batch))
    }
}
