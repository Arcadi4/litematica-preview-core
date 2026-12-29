//! Inclusive X spans. Each one costs the same as a single packed block.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Row {
    y: u8,
    z: u8,
    x: u8,
    last: u8,
    pub(super) index: u32,
}

impl Row {
    pub(super) fn len(self) -> usize {
        usize::from(self.last - self.x) + 1
    }

    fn packed(self) -> impl Iterator<Item = IndexedBlock> {
        let base =
            (u64::from(self.y) << Y_SHIFT) | (u64::from(self.z) << Z_SHIFT) | u64::from(self.index);
        (self.x..=self.last).map(move |x| base | (u64::from(x) << X_SHIFT))
    }
}

#[derive(Default)]
pub(super) struct Rows {
    pub(super) spans: Vec<Row>,
    pub(super) len: usize,
}

impl Rows {
    fn push(&mut self, row: Row) -> Result<(), String> {
        self.len = self
            .len
            .checked_add(row.len())
            .ok_or("block count overflow")?;
        if let Some(prev) = self.spans.last_mut()
            && prev.index == row.index
            && (prev.y, prev.z) == (row.y, row.z)
            && prev.last.checked_add(1) == Some(row.x)
        {
            prev.last = row.last;
        } else {
            self.spans.try_reserve(1).map_err(|e| e.to_string())?;
            self.spans.push(row);
        }
        Ok(())
    }

    pub(super) fn packed(&self) -> Vec<IndexedBlock> {
        let mut result = Vec::with_capacity(self.len);
        result.extend(self.spans.iter().flat_map(|row| row.packed()));
        result
    }

    pub(super) fn resolve(&mut self, order: &[(usize, u32)]) -> bool {
        self.spans.sort_by_key(|row| (row.y, row.z, row.x));
        // Additive overlaps require source precedence at each individual cell.
        if self.spans.windows(2).any(|pair| {
            let [a, b] = [pair[0], pair[1]];
            (a.y, a.z) == (b.y, b.z) && a.last >= b.x
        }) {
            return false;
        }
        for row in &mut self.spans {
            row.index = order[row.index as usize].1;
        }
        self.spans.shrink_to_fit();
        true
    }

    pub(super) fn records(&self, origin: [i32; 3], min: i64, max: i64) -> Records<'_> {
        let before = |y: i64| {
            self.spans
                .partition_point(|row| i64::from(origin[1]) + i64::from(row.y) < y)
        };
        let rows = &self.spans[before(min)..before(max)];
        let remaining = if rows.len() == self.spans.len() {
            self.len
        } else {
            rows.iter().map(|row| row.len()).sum()
        };
        Records::Rows(RowIter {
            origin,
            rows,
            offset: 0,
            remaining,
        })
    }
}

pub(super) struct RowIter<'a> {
    origin: [i32; 3],
    rows: &'a [Row],
    offset: u8,
    pub(super) remaining: usize,
}

impl RowIter<'_> {
    pub(super) fn next(&mut self) -> Option<(BlockPosition, u32)> {
        let row = self.rows.first()?;
        let x = row.x + self.offset;
        if x == row.last {
            self.rows = &self.rows[1..];
            self.offset = 0;
        } else {
            self.offset += 1;
        }
        self.remaining -= 1;
        let [ox, oy, oz] = self.origin;
        Some((
            BlockPosition::new(
                ox + i32::from(x),
                oy + i32::from(row.y),
                oz + i32::from(row.z),
            ),
            row.index,
        ))
    }
}

impl CompactBlocksBuilder {
    pub(crate) fn retain_rows(&mut self) {
        self.rows = self.chunk_size.is_some_and(|size| size <= 256);
        if self.rows {
            // Preparation reserves slots for entities before reading any blocks.
            for chunk in self.chunks.values_mut() {
                debug_assert_eq!(chunk.len(), 0);
                *chunk = ChunkBlocks::Rows(Rows::default());
            }
        }
    }

    pub(crate) fn push_row(
        &mut self,
        pos: BlockPosition,
        entry: &PaletteEntry,
        count: i32,
    ) -> Result<(), String> {
        if entry.counted {
            self.block_count = self
                .block_count
                .checked_add(i64::from(count))
                .ok_or("Block count exceeds i64.")?;
        }
        if let Some(index) = entry.index {
            if self.rows {
                self.insert_row(pos, index, count)?;
            } else {
                for dx in 0..count {
                    self.push_index(BlockPosition::new(pos.x + dx, pos.y, pos.z), index)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn insert_row(
        &mut self,
        mut pos: BlockPosition,
        index: u32,
        mut count: i32,
    ) -> Result<(), String> {
        if u64::from(index) > INDEX_MASK {
            return Err("The schematic has too many block states.".into());
        }
        let size = self.chunk_size.expect("rows have a chunk grid");
        self.include(pos);
        self.tight_max[0] = self.tight_max[0].max(pos.x + (count - 1));
        loop {
            let coord = chunk_coord(pos, size);
            let [ox, oy, oz] = chunk_origin(coord, size);
            let x = pos.x - ox;
            let width = count.min(size - x);
            let chunk = self
                .chunks
                .entry(coord)
                .or_insert_with(|| ChunkBlocks::Rows(Rows::default()));
            let ChunkBlocks::Rows(rows) = chunk else {
                unreachable!()
            };
            rows.push(Row {
                y: (pos.y - oy) as u8,
                z: (pos.z - oz) as u8,
                x: x as u8,
                last: (x + width - 1) as u8,
                index,
            })?;
            count -= width;
            if count == 0 {
                return Ok(());
            }
            pos.x += width;
        }
    }
}
