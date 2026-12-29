//! Choose one grid before opening the preview stream. The halo lookup and
//! emission order then work exactly as for a decode at the chosen edge.
use super::*;

const DENSE: usize = 32 * 32 * 8;
const VARIETY: usize = 32;

impl CompactBlocks {
    pub(crate) fn adapt_for_preview(
        &mut self,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<u16, String> {
        current()?;
        match self.chunk_size {
            Some(16) => return Ok(16),
            Some(32) => (),
            _ => return Err("Adaptive preview requires 32- or 16-block chunks.".into()),
        }
        if !self.needs_smaller_chunks(current)? {
            return Ok(32);
        }

        // Keep the original usable on cancellation or allocation failure. Only
        // the packed records and instances need new storage, not the palette,
        // absolute positions, or any empty cells in the source volume.
        let mut chunks = Vec::new();
        for &((x, y, z), ref blocks, ref entities) in &self.chunks {
            let blocks = blocks.partition_records();
            // Bit 4 of each local axis chooses the child. Clearing just those
            // bits rebases the record without touching its resolved palette ID.
            const CHILD_BITS: u64 = (16 << X_SHIFT) | (16 << Y_SHIFT) | (16 << Z_SHIFT);
            let blocks = split(
                &blocks,
                |block| octant(block_axes(block)),
                |block| block & !CHILD_BITS,
                current,
            )?;
            let entities = split(
                entities,
                |e| octant((e.cell.x, e.cell.y, e.cell.z)),
                std::convert::identity,
                current,
            )?;
            for (slot, (blocks, entities)) in blocks.into_iter().zip(entities).enumerate() {
                if blocks.is_empty() && entities.is_empty() {
                    continue;
                }
                let slot = slot as i32;
                let coord = (2 * x + slot / 4, 2 * y + slot / 2 % 2, 2 * z + slot % 2);
                chunks.try_reserve(1).map_err(|e| e.to_string())?;
                chunks.push((coord, ChunkBlocks::Packed(blocks), entities));
            }
        }
        chunks.sort_unstable_by_key(|&(coord, _, _)| coord);
        current()?;
        self.chunks = chunks;
        self.chunk_size = Some(16);
        Ok(16)
    }

    fn needs_smaller_chunks(
        &self,
        current: &impl Fn() -> Result<(), String>,
    ) -> Result<bool, String> {
        if self.palette.len() < VARIETY || self.block_count < DENSE as i64 {
            return Ok(false);
        }
        // Occupancy alone penalizes solid fills, and a global palette may be
        // mostly unused. Look for sustained local diversity in dense chunks:
        // at least 32 states in 128 consecutive records in three of four bands.
        // Contiguous samples avoid aliasing periodic builds with a fixed stride.
        let mut states = HashSet::new();
        let mut occupied = 0;
        let mut varied = 0;
        for (index, (_, blocks, _)) in self.chunks.iter().enumerate() {
            if index % 256 == 0 {
                current()?;
            }
            occupied += blocks.len();
            if blocks.len() < DENSE {
                continue;
            }
            let blocks = blocks.partition_records();
            let bands = blocks.chunks_exact(blocks.len() / 4).filter(|band| {
                states.clear();
                band.iter().take(128).any(|&block| {
                    states.insert(block_index(block));
                    states.len() >= VARIETY
                })
            });
            if bands.count() >= 3 {
                varied += blocks.len();
            }
        }
        // One detailed corner should not force smaller jobs on a whole build.
        Ok(varied > occupied / 2)
    }
}

impl ChunkBlocks {
    fn partition_records(&self) -> Cow<'_, [IndexedBlock]> {
        match self {
            Self::Packed(blocks) => Cow::Borrowed(blocks),
            Self::Rows(rows) => Cow::Owned(rows.packed()),
            Self::Absolute(_) => unreachable!("chunked sources use local coordinates"),
        }
    }
}

// A parent starts on a multiple of 32, so bit 4 is the same for absolute
// entity cells (including negatives) and chunk-local block coordinates.
fn octant((x, y, z): ChunkCoord) -> usize {
    let side = |axis: i32| usize::from(axis & 16 != 0);
    4 * side(x) + 2 * side(y) + side(z)
}

/// Size each child exactly, then scatter in source order. Stable ties matter
/// for blocks from overlapping regions and entities sharing a cell.
fn split<T: Copy>(
    items: &[T],
    slot: impl Fn(T) -> usize,
    local: impl Fn(T) -> T,
    current: &impl Fn() -> Result<(), String>,
) -> Result<[Vec<T>; 8], String> {
    let mut counts = [0; 8];
    for group in items.chunks(32 * 32 * 32) {
        current()?;
        for &item in group {
            counts[slot(item)] += 1;
        }
    }
    let mut children: [Vec<T>; 8] = Default::default();
    for (child, count) in children.iter_mut().zip(counts) {
        child.try_reserve_exact(count).map_err(|e| e.to_string())?;
    }
    for group in items.chunks(32 * 32 * 32) {
        current()?;
        for &item in group {
            children[slot(item)].push(local(item));
        }
    }
    Ok(children)
}
