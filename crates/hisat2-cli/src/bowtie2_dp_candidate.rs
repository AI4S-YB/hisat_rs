//! Canonical Rust representation of pristine `DpBtCandidate`.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! `aligner_sw_nuc.h:93-183`.

/// A DP cell selected as a possible backtrace origin.
///
/// The pinned C++ implementation uses this same candidate type for dense and
/// checkpoint gather, final sorting, and `nextAlignment` fate updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpBtCandidate {
    pub row: usize,
    pub column: usize,
    pub score: i64,
    pub fate: i32,
}

impl DpBtCandidate {
    pub const fn new(row: usize, column: usize, score: i64) -> Self {
        Self {
            row,
            column,
            score,
            fate: 0,
        }
    }
}

/// Reusable storage for pristine `NBest<DpBtCandidate>` with `nbest == 2`.
/// `reinitialize` mirrors C++ `NBest::init`: logical contents are reset while
/// allocations remain at their worker-owned high-water capacities.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DpCheckpointCandidateScratch {
    values: Vec<DpBtCandidate>,
    counts: Vec<usize>,
    added: usize,
}

impl DpCheckpointCandidateScratch {
    pub const NBEST: usize = 2;

    pub fn reinitialize(&mut self, diagonal_count: usize) {
        self.values.resize(
            diagonal_count
                .checked_mul(Self::NBEST)
                .expect("checkpoint NBest size overflow"),
            DpBtCandidate::new(0, 0, 0),
        );
        self.counts.resize(diagonal_count, 0);
        self.counts.fill(0);
        self.added = 0;
    }

    pub fn add(&mut self, diagonal: usize, candidate: DpBtCandidate) -> bool {
        assert!(diagonal < self.counts.len());
        let current = self.counts[diagonal];
        assert!(current <= Self::NBEST);
        self.added = self.added.wrapping_add(1);

        for index in 0..Self::NBEST {
            if index > current {
                break;
            }
            let slot = diagonal * Self::NBEST + index;
            if candidate_greater_than(candidate, self.values[slot]) || index >= current {
                for move_index in (index + 1..=current).rev() {
                    if move_index < Self::NBEST {
                        let destination = diagonal * Self::NBEST + move_index;
                        self.values[destination] = self.values[destination - 1];
                    }
                }
                self.values[slot] = candidate;
                if current < Self::NBEST {
                    self.counts[diagonal] += 1;
                }
                return true;
            }
        }
        false
    }

    pub fn dump_into(&self, destination: &mut Vec<DpBtCandidate>) {
        destination.clear();
        if self.added == 0 {
            return;
        }
        for diagonal in 0..self.counts.len() {
            for index in 0..self.counts[diagonal] {
                destination.push(self.values[diagonal * Self::NBEST + index]);
            }
        }
    }

    pub fn values_allocation(&self) -> (usize, usize) {
        (self.values.as_ptr() as usize, self.values.capacity())
    }

    pub fn counts_allocation(&self) -> (usize, usize) {
        (self.counts.as_ptr() as usize, self.counts.capacity())
    }
}

fn candidate_greater_than(left: DpBtCandidate, right: DpBtCandidate) -> bool {
    if left.score < right.score {
        return true;
    }
    if left.score > right.score {
        return false;
    }
    if left.row < right.row {
        return true;
    }
    if left.row > right.row {
        return false;
    }
    left.column < right.column
}

#[cfg(test)]
mod checkpoint_scratch_tests {
    use super::*;

    #[test]
    fn warm_reinitialize_retains_nbest_allocations_and_dump_order() {
        let mut scratch = DpCheckpointCandidateScratch::default();
        scratch.reinitialize(4);
        assert!(scratch.add(1, DpBtCandidate::new(4, 3, 8)));
        assert!(scratch.add(1, DpBtCandidate::new(2, 5, 8)));
        assert!(scratch.add(1, DpBtCandidate::new(1, 6, 7)));
        assert!(scratch.add(3, DpBtCandidate::new(7, 1, 9)));
        let mut dumped = Vec::new();
        scratch.dump_into(&mut dumped);
        assert_eq!(
            dumped,
            vec![
                DpBtCandidate::new(1, 6, 7),
                DpBtCandidate::new(2, 5, 8),
                DpBtCandidate::new(7, 1, 9),
            ]
        );

        let values = scratch.values_allocation();
        let counts = scratch.counts_allocation();
        scratch.reinitialize(4);
        assert_eq!(scratch.values_allocation(), values);
        assert_eq!(scratch.counts_allocation(), counts);
        scratch.dump_into(&mut dumped);
        assert!(dumped.is_empty());
    }
}
