//! Unified storage owner for pristine C++ `Checkpointer`.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `sse_util.h:29-317`: `EList_m128i`
//! - `sse_util.h:320-333`: `CpQuad`
//! - `sse_util.h:339-572`: `Checkpointer`
//!
//! The production gather paths do not use this owner yet. Keeping the core
//! storage independent lets those paths migrate mechanically without adding
//! cross-specialization conversion or allocation-transfer logic.

/// Pristine `CpQuad`: H, E, F, and one unused score.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointQuad {
    pub scores: [i16; 4],
}

/// One aligned `__m128i` backing element from pristine `EList_m128i`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointSimdBlock {
    bytes: [u8; 16],
}

impl CheckpointSimdBlock {
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self { bytes }
    }

    pub const fn as_u8(&self) -> &[u8; 16] {
        &self.bytes
    }

    pub fn as_u8_mut(&mut self) -> &mut [u8; 16] {
        &mut self.bytes
    }

    /// Native-endian 16-bit lane view of the same C++ `__m128i` storage.
    pub fn as_i16(&self) -> &[i16; 8] {
        // `CheckpointSimdBlock` is 16-byte aligned, `bytes` starts at offset
        // zero, and both arrays occupy exactly the same 16 initialized bytes.
        unsafe { &*self.bytes.as_ptr().cast::<[i16; 8]>() }
    }

    /// Mutable native-endian 16-bit lane view of the same storage.
    pub fn as_i16_mut(&mut self) -> &mut [i16; 8] {
        // The mutable borrow of `self` guarantees exclusive access to the
        // backing bytes for the lifetime of the returned lane view.
        unsafe { &mut *self.bytes.as_mut_ptr().cast::<[i16; 8]>() }
    }
}

/// Unified worker-lifetime owner corresponding to pristine `Checkpointer`.
///
/// C++ uses one owner for EE/local, U8/I16, and triangle/square operation.
/// `init()` changes the active lengths but retains all six backing vectors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointer {
    pub period_pow2: usize,
    pub period: usize,
    pub low_mask: usize,
    pub row_count: usize,
    pub column_count: usize,
    pub perfect_score: i64,
    pub local: bool,
    pub diagonal_pair_count: usize,
    pub low_column: usize,
    pub high_column: usize,

    pub commit_map: Vec<usize>,
    pub first_commit: bool,

    pub diagonal_1: Vec<CheckpointQuad>,
    pub diagonal_2: Vec<CheckpointQuad>,
    pub rows: Vec<CheckpointQuad>,

    pub is_8_bit: bool,
    pub vector_iterations: usize,
    pub columns: Vec<CheckpointSimdBlock>,

    pub debug: bool,
    pub debug_columns: Vec<CheckpointSimdBlock>,

    diagonal_1_initialized_len: usize,
    diagonal_2_initialized_len: usize,
    rows_initialized_len: usize,
    columns_initialized_len: usize,
    debug_columns_initialized_len: usize,
}

impl Default for DpCheckpointer {
    fn default() -> Self {
        let mut checkpointer = Self {
            period_pow2: 0,
            period: 0,
            low_mask: 0,
            row_count: 0,
            column_count: 0,
            perfect_score: 0,
            local: false,
            diagonal_pair_count: 0,
            low_column: 0,
            high_column: 0,
            commit_map: Vec::new(),
            first_commit: true,
            diagonal_1: Vec::new(),
            diagonal_2: Vec::new(),
            rows: Vec::new(),
            is_8_bit: false,
            vector_iterations: 0,
            columns: Vec::new(),
            debug: false,
            debug_columns: Vec::new(),
            diagonal_1_initialized_len: 0,
            diagonal_2_initialized_len: 0,
            rows_initialized_len: 0,
            columns_initialized_len: 0,
            debug_columns_initialized_len: 0,
        };
        checkpointer.reset();
        checkpointer
    }
}

impl DpCheckpointer {
    /// Mechanical storage initialization from `Checkpointer::init`.
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        &mut self,
        row_count: usize,
        column_count: usize,
        period_pow2: usize,
        perfect_score: i64,
        is_8_bit: bool,
        triangular: bool,
        local: bool,
        _debug: bool,
    ) {
        assert!(period_pow2 > 0);
        assert!(period_pow2 < u32::BITS as usize);

        self.row_count = row_count;
        self.column_count = column_count;
        self.period_pow2 = period_pow2;
        self.period = 1usize << period_pow2;
        self.low_mask = self.period - 1;
        self.perfect_score = perfect_score;
        self.local = local;
        self.diagonal_pair_count = (column_count + row_count) / self.period;
        self.low_column = usize::MAX;
        self.high_column = 0;
        self.commit_map.clear();
        self.first_commit = true;

        let lanes_per_word = if is_8_bit { 16 } else { 8 };
        self.is_8_bit = is_8_bit;
        self.vector_iterations = row_count.div_ceil(lanes_per_word);

        if triangular {
            let checkpoint_cells = self.diagonal_pair_count * row_count;
            resize_elist(
                &mut self.diagonal_1,
                &mut self.diagonal_1_initialized_len,
                checkpoint_cells,
            );
            resize_elist(
                &mut self.diagonal_2,
                &mut self.diagonal_2_initialized_len,
                checkpoint_cells,
            );
        } else {
            resize_elist(
                &mut self.rows,
                &mut self.rows_initialized_len,
                (row_count / self.period) * column_count,
            );
            resize_elist(
                &mut self.columns,
                &mut self.columns_initialized_len,
                (column_count / self.period) * (self.vector_iterations << 2),
            );
        }

        // The pinned source comments out `debug_ = debug` and forces this on.
        self.debug = true;
        resize_elist(
            &mut self.debug_columns,
            &mut self.debug_columns_initialized_len,
            column_count * (self.vector_iterations << 2),
        );
    }

    /// `Checkpointer::reset` resets scalars only and retains backing storage.
    pub fn reset(&mut self) {
        self.period_pow2 = 0;
        self.period = 0;
        self.low_mask = 0;
        self.row_count = 0;
        self.column_count = 0;
        self.local = false;
        self.vector_iterations = 0;
        self.diagonal_pair_count = 0;
        self.low_column = 0;
        self.high_column = 0;
        self.perfect_score = 0;
        self.first_commit = true;
        self.is_8_bit = false;
        self.debug = false;
    }

    pub const fn is_initialized(&self) -> bool {
        self.row_count > 0
    }

    pub const fn diagonal_1_initialized_len(&self) -> usize {
        self.diagonal_1_initialized_len
    }

    pub const fn diagonal_2_initialized_len(&self) -> usize {
        self.diagonal_2_initialized_len
    }

    pub const fn rows_initialized_len(&self) -> usize {
        self.rows_initialized_len
    }

    pub const fn columns_initialized_len(&self) -> usize {
        self.columns_initialized_len
    }

    pub const fn debug_columns_initialized_len(&self) -> usize {
        self.debug_columns_initialized_len
    }
}

fn resize_elist<T: Copy + Default>(
    values: &mut Vec<T>,
    initialized_len: &mut usize,
    new_len: usize,
) {
    // `initialized_len` tracks the initialized prefix retained behind a
    // smaller active Vec length, corresponding to C++ EList `cur_` plus its
    // untouched allocation contents.
    if *initialized_len < values.len() || *initialized_len > values.capacity() {
        *initialized_len = values.len();
    }

    if new_len <= values.len() {
        values.truncate(new_len);
        return;
    }

    if new_len <= *initialized_len {
        // `T: Copy` has no drop glue. These elements were initialized before
        // the preceding shrink and remain in the retained allocation.
        unsafe {
            values.set_len(new_len);
        }
        return;
    }

    if *initialized_len > values.len() {
        // Re-expose the initialized prefix before Vec growth so a possible
        // reallocation preserves the same active contents C++ would copy.
        unsafe {
            values.set_len(*initialized_len);
        }
    }
    values.resize(new_len, T::default());
    *initialized_len = values.len();
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::{CheckpointQuad, CheckpointSimdBlock, DpCheckpointer};

    #[test]
    fn checkpoint_layout_matches_cpquad_and_m128i() {
        assert_eq!(size_of::<CheckpointQuad>(), 8);
        assert_eq!(align_of::<CheckpointQuad>(), 2);
        assert_eq!(size_of::<CheckpointSimdBlock>(), 16);
        assert_eq!(align_of::<CheckpointSimdBlock>(), 16);

        let mut block = CheckpointSimdBlock::default();
        block.as_i16_mut()[3] = 0x1234;
        assert_eq!(block.as_i16()[3], 0x1234);
        assert_eq!(block.as_u8().as_ptr() as usize % 16, 0);

        block.as_u8_mut().fill(0);
        assert_eq!(block.as_i16(), &[0; 8]);
    }

    #[test]
    fn triangle_and_square_keep_inactive_backing_owners() {
        let mut checkpointer = DpCheckpointer::default();
        checkpointer.init(96, 80, 4, 120, true, true, false, false);

        let diagonal_1 = allocation(&checkpointer.diagonal_1);
        let diagonal_2 = allocation(&checkpointer.diagonal_2);
        let diagonal_1_len = checkpointer.diagonal_1.len();
        let diagonal_2_len = checkpointer.diagonal_2.len();
        assert!(diagonal_1_len > 0);
        assert!(diagonal_2_len > 0);
        assert!(checkpointer.rows.is_empty());
        assert!(checkpointer.columns.is_empty());
        assert!(checkpointer.debug_columns.len() > 0);

        checkpointer.init(64, 64, 4, 90, true, false, true, false);
        let rows = allocation(&checkpointer.rows);
        let columns = allocation(&checkpointer.columns);
        assert_eq!(allocation(&checkpointer.diagonal_1), diagonal_1);
        assert_eq!(allocation(&checkpointer.diagonal_2), diagonal_2);
        assert_eq!(checkpointer.diagonal_1.len(), diagonal_1_len);
        assert_eq!(checkpointer.diagonal_2.len(), diagonal_2_len);
        assert!(checkpointer.rows.len() > 0);
        assert!(checkpointer.columns.len() > 0);

        checkpointer.init(48, 48, 4, 75, true, true, false, false);
        assert_eq!(allocation(&checkpointer.rows), rows);
        assert_eq!(allocation(&checkpointer.columns), columns);
        assert_eq!(allocation(&checkpointer.diagonal_1), diagonal_1);
        assert_eq!(allocation(&checkpointer.diagonal_2), diagonal_2);
    }

    #[test]
    fn u8_i16_switch_reuses_unified_simd_capacity() {
        let mut checkpointer = DpCheckpointer::default();
        checkpointer.init(128, 96, 4, 150, false, false, false, false);

        let columns = allocation(&checkpointer.columns);
        let debug_columns = allocation(&checkpointer.debug_columns);
        let columns_initialized_len = checkpointer.columns_initialized_len();
        let debug_initialized_len = checkpointer.debug_columns_initialized_len();
        assert_eq!(checkpointer.vector_iterations, 16);

        checkpointer.init(128, 96, 4, 150, true, false, true, false);
        assert_eq!(checkpointer.vector_iterations, 8);
        assert_eq!(allocation(&checkpointer.columns), columns);
        assert_eq!(allocation(&checkpointer.debug_columns), debug_columns);
        assert_eq!(
            checkpointer.columns_initialized_len(),
            columns_initialized_len
        );
        assert_eq!(
            checkpointer.debug_columns_initialized_len(),
            debug_initialized_len
        );

        checkpointer.init(128, 96, 4, 150, false, false, false, false);
        assert_eq!(checkpointer.vector_iterations, 16);
        assert_eq!(allocation(&checkpointer.columns), columns);
        assert_eq!(allocation(&checkpointer.debug_columns), debug_columns);
    }

    #[test]
    fn reset_retains_all_backing_storage() {
        let mut checkpointer = DpCheckpointer::default();
        checkpointer.commit_map.extend([1, 2, 3]);
        checkpointer.init(80, 72, 3, 100, false, true, true, false);

        let commit_map = allocation(&checkpointer.commit_map);
        let diagonal_1 = allocation(&checkpointer.diagonal_1);
        let diagonal_2 = allocation(&checkpointer.diagonal_2);
        let debug_columns = allocation(&checkpointer.debug_columns);
        checkpointer.reset();

        assert!(!checkpointer.is_initialized());
        assert_eq!(allocation(&checkpointer.commit_map), commit_map);
        assert_eq!(allocation(&checkpointer.diagonal_1), diagonal_1);
        assert_eq!(allocation(&checkpointer.diagonal_2), diagonal_2);
        assert_eq!(allocation(&checkpointer.debug_columns), debug_columns);
    }

    fn allocation<T>(values: &Vec<T>) -> (*const T, usize) {
        (values.as_ptr(), values.capacity())
    }
}
