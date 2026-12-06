//! Isolated pristine `SwAligner::alignGatherEE16` port.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_swsse_ee_i16.cpp:297-793`: checkpoint fill/gather
//! - `sse_util.h:320-333`: `CpQuad`
//! - `sse_util.h:339-572`: `Checkpointer::init`, getters, and `reset`
//!
//! Tests compare this path directly against a pristine C++ oracle.

use crate::bowtie2_dp::{DpQueryProfileMode, DpReadProfile};
use crate::bowtie2_dp_checkpointer::{CheckpointQuad, CheckpointSimdBlock, DpCheckpointer};
use crate::bowtie2_dp_ee_i16::{
    EE_I16_WORDS_PER_REGISTER, EeI16SseData, build_end_to_end_sse_i16_query_profile_data,
};
use crate::genome_hit::{GenomeHitScoring, Orientation};
use hisat2_cli::bowtie2_dp_candidate::DpCheckpointCandidateScratch;
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const EE_I16_CHECKPOINT_LANES: usize = EE_I16_WORDS_PER_REGISTER;
pub const EE_I16_CHECKPOINT_COLUMN_STRIDE: usize = 4;

const EE_I16_MATRIX_E: usize = 0;
const EE_I16_MATRIX_F: usize = 1;
const EE_I16_MATRIX_H: usize = 2;
const EE_I16_SCORE_OFFSET: i64 = 0x7fff;
const EE_I16_SCORE_OFFSET_I16: i16 = 0x7fff;
const EE_U8_MINIMUM_SELECTED_SCORE: i64 = -254;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type EeI16Vector = [i16; EE_I16_CHECKPOINT_LANES];

/// Reusable two-column workspace corresponding to C++ `SSEData::vecbuf_`.
///
/// C++ retains this allocation on the directional `SSEData` owner, resizes it
/// to exactly two columns for each fill, and zeroes the complete active range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EeI16CheckpointVecbufWorkspace {
    vectors: SimdStorage,
}

impl EeI16CheckpointVecbufWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn reinitialize(&mut self, words_per_column: usize) {
        let active_len = words_per_column
            .checked_mul(2)
            .expect("EE/I16 checkpoint vecbuf length overflow");
        self.vectors.resize_copy(active_len);
        self.vectors.zero_active();
    }

    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    fn columns_mut(&mut self, words_per_column: usize) -> (&mut [EeI16Vector], &mut [EeI16Vector]) {
        debug_assert_eq!(self.vectors.len(), words_per_column * 2);
        self.vectors
            .active_i16_mut()
            .expect("EE/I16 checkpoint vecbuf was zero-initialized")
            .split_at_mut(words_per_column)
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, index: usize) -> core::arch::x86_64::__m128i {
        self.vectors
            .load_m128i(index)
            .expect("EE/I16 checkpoint vecbuf read before zero initialization")
    }

    #[cfg(target_arch = "x86_64")]
    fn store_m128i(&mut self, index: usize, value: core::arch::x86_64::__m128i) {
        self.vectors.store_m128i(index, value);
    }

    #[cfg(target_arch = "x86_64")]
    fn column_vectors(&self, start: usize, words_per_column: usize) -> &[EeI16Vector] {
        self.vectors
            .i16_range(start, words_per_column)
            .expect("EE/I16 checkpoint column was initialized by the packed fill")
    }

    #[cfg(test)]
    pub(crate) fn allocation_address(&self) -> usize {
        self.vectors.as_ptr() as usize
    }

    #[cfg(test)]
    pub(crate) fn allocation_capacity(&self) -> usize {
        self.vectors.capacity()
    }

    #[cfg(test)]
    pub(crate) fn active_vectors(&self) -> &[EeI16Vector] {
        self.vectors
            .active_i16()
            .expect("EE/I16 checkpoint vecbuf was zero-initialized")
    }

    #[cfg(test)]
    pub(crate) fn poison_active(&mut self, value: i16) {
        self.vectors
            .active_i16_mut()
            .expect("EE/I16 checkpoint vecbuf was zero-initialized")
            .fill([value; EE_I16_CHECKPOINT_LANES]);
    }

    #[cfg(test)]
    pub(crate) fn reset_for_test(&mut self, words_per_column: usize) {
        self.reinitialize(words_per_column);
    }
}

pub type EeI16CheckpointQuad = CheckpointQuad;
pub type EeI16Checkpointer = DpCheckpointer;

impl DpCheckpointer {
    pub const fn ee_i16_words_per_column(&self) -> usize {
        self.vector_iterations * EE_I16_CHECKPOINT_COLUMN_STRIDE
    }

    /// `Checkpointer::debugCell` for raw planes E = 0, F = 1, H = 2.
    pub fn debug_cell_ee_i16(&self, row: usize, column: usize, raw_plane: usize) -> i64 {
        assert!(self.debug);
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(raw_plane < 3);

        let vector_index = column * self.ee_i16_words_per_column()
            + (row % self.vector_iterations) * EE_I16_CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        decode_ee_i16_raw_score(self.debug_columns[vector_index].as_i16()[lane])
    }

    pub fn is_checkpointed_ee_i16(&self, row: usize, column: usize) -> bool {
        assert!(row < self.row_count);
        assert!(column >= self.low_column);
        assert!(column <= self.high_column);
        let remainder = (row + column) & self.low_mask;
        assert!(remainder < self.period);
        remainder >= self.period - 2
    }

    /// `Checkpointer::scoreTriangle`; `logical_hef` uses H = 0, E = 1, F = 2.
    pub fn score_triangle_ee_i16(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(logical_hef < 3);
        assert!(self.is_checkpointed_ee_i16(row, column));
        let diagonal_1 = ((row + column) & self.low_mask) == self.period - 2;
        let diagonal_pair = (row + column) >> self.period_pow2;
        let index = diagonal_pair * self.row_count + row;
        let score = if diagonal_1 {
            self.diagonal_1[index].scores[logical_hef]
        } else {
            self.diagonal_2[index].scores[logical_hef]
        };
        decode_stored_score(score)
    }

    /// `Checkpointer::scoreSquare`; `logical_hef` uses H = 0, E = 1, F = 2.
    pub fn score_square_ee_i16(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(logical_hef < 3);

        if (row & self.low_mask) == self.low_mask && logical_hef != 1 {
            let index = (row >> self.period_pow2) * self.column_count + column;
            return decode_stored_score(self.rows[index].scores[logical_hef]);
        }

        let raw_plane = match logical_hef {
            0 => EE_I16_MATRIX_H,
            1 => EE_I16_MATRIX_E,
            2 => EE_I16_MATRIX_F,
            _ => unreachable!(),
        };
        assert_eq!(self.low_mask, column & self.low_mask);
        let vector_index = (column >> self.period_pow2) * self.ee_i16_words_per_column()
            + (row % self.vector_iterations) * EE_I16_CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        decode_ee_i16_raw_score(self.columns[vector_index].as_i16()[lane])
    }

    /// Mechanical port of the EE/I16 commit block at
    /// `aligner_swsse_ee_i16.cpp:625-756`.
    pub fn commit_ee_i16_column(
        &mut self,
        do_triangle: bool,
        column_index: usize,
        column_vectors: &[EeI16Vector],
    ) {
        assert!(self.is_initialized());
        assert!(!self.is_8_bit);
        assert!(!self.local);
        assert!(column_index < self.column_count);
        assert_eq!(column_vectors.len(), self.ee_i16_words_per_column());

        self.low_column = self.low_column.min(column_index);
        self.high_column = self.high_column.max(column_index);

        if do_triangle {
            self.commit_triangle_ee_i16(column_index, column_vectors);
        } else {
            self.commit_square_ee_i16(column_index, column_vectors);
        }

        if self.debug {
            let words_per_column = self.ee_i16_words_per_column();
            let column_offset = column_index * words_per_column;
            copy_i16_vectors(
                &mut self.debug_columns[column_offset..column_offset + words_per_column],
                column_vectors,
            );
        }
    }

    fn commit_triangle_ee_i16(&mut self, column_index: usize, column_vectors: &[EeI16Vector]) {
        let column_remainder = column_index & self.low_mask;
        let mut row = -(column_remainder as i64) - 1;
        let mut row_remainder = row;
        let mut row_quotient = 0usize;
        let mut diagonal_pair = column_index >> self.period_pow2;
        let mut diagonal_row_offset = diagonal_pair * self.row_count;

        loop {
            row += (self.period - 2) as i64;
            row_remainder += (self.period - 2) as i64;
            let mut done = false;
            for diagonal in 0..2 {
                row += 1;
                row_remainder += 1;
                if row >= 0 && (row as usize) < self.row_count {
                    while row_remainder >= self.vector_iterations as i64 {
                        row_remainder -= self.vector_iterations as i64;
                        row_quotient += 1;
                    }
                    assert!(row_remainder >= 0);
                    assert!(row_quotient < EE_I16_CHECKPOINT_LANES);
                    let vector_offset = ((row_remainder as usize) << 5) + row_quotient;
                    let destination = diagonal_row_offset + row as usize;
                    let h_score = column_word(column_vectors, EE_I16_MATRIX_H, vector_offset);
                    let e_score = column_word(column_vectors, EE_I16_MATRIX_E, vector_offset);
                    let f_score = column_word(column_vectors, EE_I16_MATRIX_F, vector_offset);
                    let quad = if diagonal == 0 {
                        &mut self.diagonal_1[destination]
                    } else {
                        &mut self.diagonal_2[destination]
                    };
                    quad.scores[0] = store_ee_i16_score(h_score);
                    quad.scores[1] = store_ee_i16_score(e_score);
                    quad.scores[2] = store_ee_i16_score(f_score);
                } else if row >= 0 && row as usize >= self.row_count {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
            diagonal_pair += 1;
            diagonal_row_offset += self.row_count;
            debug_assert!(diagonal_pair <= self.diagonal_pair_count);
        }
    }

    fn commit_square_ee_i16(&mut self, column_index: usize, column_vectors: &[EeI16Vector]) {
        if column_index == 0 {
            let mut checkpoint_row = self.period - 1;
            let mut row_remainder = self.period - 1;
            let mut row_quotient = 0usize;
            self.commit_map.clear();
            while checkpoint_row < self.row_count {
                while row_remainder >= self.vector_iterations {
                    row_remainder -= self.vector_iterations;
                    row_quotient += 1;
                }
                self.commit_map.push((row_remainder << 5) + row_quotient);
                checkpoint_row += self.period;
                row_remainder += self.period;
            }
        }

        let mut row_offset = 0usize;
        for &vector_offset in &self.commit_map {
            let h_score = column_word(column_vectors, EE_I16_MATRIX_H, vector_offset);
            let e_score = column_word(column_vectors, EE_I16_MATRIX_E, vector_offset);
            let f_score = column_word(column_vectors, EE_I16_MATRIX_F, vector_offset);
            let destination = &mut self.rows[row_offset + column_index];
            destination.scores[0] = store_ee_i16_score(h_score);
            destination.scores[1] = store_ee_i16_score(e_score);
            destination.scores[2] = store_ee_i16_score(f_score);
            row_offset += self.column_count;
        }

        if (column_index & self.low_mask) == self.low_mask {
            assert!(column_index > 0);
            let words_per_column = self.ee_i16_words_per_column();
            let column_offset = (column_index >> self.period_pow2) * words_per_column;
            copy_i16_vectors(
                &mut self.columns[column_offset..column_offset + words_per_column],
                column_vectors,
            );
        }
    }
}

fn copy_i16_vectors(destination: &mut [CheckpointSimdBlock], source: &[EeI16Vector]) {
    assert_eq!(destination.len(), source.len());
    for (destination, source) in destination.iter_mut().zip(source) {
        *destination.as_i16_mut() = *source;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EeI16CheckpointAlignInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub minimum_score: i64,
    pub monotone: bool,
    pub enable8: bool,
    pub checkpoint_min_len: usize,
    pub checkpoint_period_pow2: usize,
    pub triangular_mini_fills: bool,
}

impl<'a> EeI16CheckpointAlignInput<'a> {
    pub const fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        minimum_score: i64,
        checkpoint_min_len: usize,
        checkpoint_period_pow2: usize,
        triangular_mini_fills: bool,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            minimum_score,
            monotone: true,
            enable8: true,
            checkpoint_min_len,
            checkpoint_period_pow2,
            triangular_mini_fills,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeI16CheckpointMetrics {
    pub dp: u64,
    pub dp_saturated: u64,
    pub dp_failed: u64,
    pub dp_succeeded: u64,
    pub columns: u64,
    pub cells: u64,
    pub inner: u64,
    pub lazy_f_fixups: u64,
    pub gathered_solutions: u64,
}

pub type EeI16CheckpointCandidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16CheckpointAlignment {
    pub checkpointer: EeI16Checkpointer,
    pub metrics: EeI16CheckpointMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub profile_built: bool,
    pub last_iter: usize,
    pub last_word: usize,
    pub last_row_scores: Vec<i64>,
    pub candidate_dump_order: Vec<EeI16CheckpointCandidate>,
    pub candidates: Vec<EeI16CheckpointCandidate>,
    pub minimum_h_cells: usize,
}

pub fn end_to_end_sse_i16_checkpoint_selected(input: EeI16CheckpointAlignInput<'_>) -> bool {
    let row_count = input.read_profile.dp_rows();
    let checkpointed = row_count >= input.checkpoint_min_len;
    let u8_selected = input.enable8
        && !input.read_profile.read_sse16
        && input.minimum_score >= EE_U8_MINIMUM_SELECTED_SCORE;
    input.monotone
        && !u8_selected
        && checkpointed
        && row_count > 0
        && !input.reference_masks.is_empty()
        && input.checkpoint_period_pow2 > 0
        && input.checkpoint_period_pow2 < 32
}

pub fn align_gather_end_to_end_sse_i16_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: EeI16CheckpointAlignInput<'_>,
    scoring: &S,
) -> Option<EeI16CheckpointAlignment> {
    if !end_to_end_sse_i16_checkpoint_selected(input) {
        return None;
    }
    let profile = build_end_to_end_sse_i16_query_profile_data(
        input.read_profile,
        input.orientation,
        scoring,
    )?;
    align_gather_end_to_end_sse_i16_checkpoint_with_profile(input, scoring, &profile)
}

pub fn align_gather_end_to_end_sse_i16_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: EeI16CheckpointAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
) -> Option<EeI16CheckpointAlignment> {
    let mut workspace = EeI16CheckpointVecbufWorkspace::default();
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_end_to_end_sse_i16_checkpoint_core(
        input,
        scoring,
        profile,
        &mut workspace,
        EeI16Checkpointer::default(),
        &mut candidate_scratch,
        Vec::new(),
        true,
    )
}

/// Worker-owned production path. Candidates are sorted in place in their
/// sole `Vec`; `candidate_dump_order` is reserved for full-state/oracle calls.
pub fn align_gather_end_to_end_sse_i16_checkpoint_with_profile_and_workspace<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeI16CheckpointAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    workspace: &mut EeI16CheckpointVecbufWorkspace,
) -> Option<EeI16CheckpointAlignment> {
    align_gather_end_to_end_sse_i16_checkpoint_with_profile_workspace_and_checkpointer(
        input,
        scoring,
        profile,
        workspace,
        EeI16Checkpointer::default(),
    )
}

/// Worker-owned production path with a reusable concrete checkpointer owner.
/// The moved checkpointer is reinitialized in place and returned in the
/// alignment for the caller to recover after the checkpoint lifecycle.
pub fn align_gather_end_to_end_sse_i16_checkpoint_with_profile_workspace_and_checkpointer<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeI16CheckpointAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    workspace: &mut EeI16CheckpointVecbufWorkspace,
    checkpointer: EeI16Checkpointer,
) -> Option<EeI16CheckpointAlignment> {
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_end_to_end_sse_i16_checkpoint_with_profile_workspace_checkpointer_and_candidates_production(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        &mut candidate_scratch,
        Vec::new(),
    )
}

/// Worker-owned production path with the C++ `btdiag_` scratch and canonical
/// candidate allocation supplied by the caller and retained across problems.
pub fn align_gather_end_to_end_sse_i16_checkpoint_with_profile_workspace_checkpointer_and_candidates_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeI16CheckpointAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    workspace: &mut EeI16CheckpointVecbufWorkspace,
    checkpointer: EeI16Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    candidates: Vec<EeI16CheckpointCandidate>,
) -> Option<EeI16CheckpointAlignment> {
    align_gather_end_to_end_sse_i16_checkpoint_core(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        candidate_scratch,
        candidates,
        false,
    )
}

fn align_gather_end_to_end_sse_i16_checkpoint_core<S: GenomeHitScoring + ?Sized>(
    input: EeI16CheckpointAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    workspace: &mut EeI16CheckpointVecbufWorkspace,
    mut checkpointer: EeI16Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    mut candidates: Vec<EeI16CheckpointCandidate>,
    capture_candidate_dump_order: bool,
) -> Option<EeI16CheckpointAlignment> {
    if !end_to_end_sse_i16_checkpoint_selected(input)
        || profile.seglen()
            != input
                .read_profile
                .dp_rows()
                .div_ceil(EE_I16_CHECKPOINT_LANES)
        || input
            .read_profile
            .query_profile_slices(input.orientation, DpQueryProfileMode::EndToEnd)
            .is_none()
    {
        return None;
    }

    let row_count = input.read_profile.dp_rows();
    let column_count = input.reference_masks.len();
    let iter = row_count.div_ceil(EE_I16_CHECKPOINT_LANES);
    debug_assert_eq!(iter, profile.seglen());
    debug_assert_eq!(profile.max_bonus, 0);

    let reference_gap_open = checked_i16_penalty(scoring.reference_gap_open());
    let reference_gap_extend = checked_i16_penalty(scoring.reference_gap_extend());
    let read_gap_open = checked_i16_penalty(scoring.read_gap_open());
    let read_gap_extend = checked_i16_penalty(scoring.read_gap_extend());
    debug_assert!(reference_gap_extend <= reference_gap_open);
    debug_assert!(read_gap_extend <= read_gap_open);

    let perfect_score = perfect_score(input.monotone, row_count, scoring.match_bonus());
    checkpointer.init(
        row_count,
        column_count,
        input.checkpoint_period_pow2,
        perfect_score,
        false,
        input.triangular_mini_fills,
        false,
        false,
    );

    candidate_scratch.reinitialize(column_count + row_count - 1);
    candidates.clear();
    let mut last_row_scores = Vec::with_capacity(column_count);
    let words_per_column = EE_I16_CHECKPOINT_COLUMN_STRIDE * iter;
    workspace.reinitialize(words_per_column);

    #[cfg(target_arch = "x86_64")]
    let (lrmax, found, lazy_f_fixups) = unsafe {
        align_gather_end_to_end_sse_i16_checkpoint_kernel_x86_64(
            input.reference_masks,
            input.minimum_score,
            input.triangular_mini_fills,
            row_count,
            profile,
            workspace,
            &mut checkpointer,
            candidate_scratch,
            &mut last_row_scores,
            reference_gap_open,
            reference_gap_extend,
            read_gap_open,
            read_gap_extend,
        )?
    };

    #[cfg(not(target_arch = "x86_64"))]
    let (mut lrmax, mut found, mut lazy_f_fixups) = (i16::MIN, false, 0_u64);

    #[cfg(not(target_arch = "x86_64"))]
    {
        let (mut left, mut right) = workspace.columns_mut(words_per_column);
        let low = [i16::MIN; EE_I16_CHECKPOINT_LANES];
        for segment in 0..iter {
            right[vector_index(segment, EE_I16_MATRIX_E)] = low;
            right[vector_index(segment, EE_I16_MATRIX_H)] = low;
        }

        for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
            std::mem::swap(&mut left, &mut right);
            let reference_character = first_set_5(reference_mask)?;
            let mut vf = low;
            let mut vh = shift_left_one_word(left[vector_index(iter - 1, EE_I16_MATRIX_H)]);
            vh[0] = i16::MAX;

            for segment in 0..iter {
                let query_profile = *profile.query_profile_vector(reference_character, segment)?;
                let gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
                let mut ve = left[vector_index(segment, EE_I16_MATRIX_E)];
                let vhd = left[vector_index(segment, EE_I16_MATRIX_H)];

                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                right[vector_index(segment, EE_I16_MATRIX_F)] = vf;
                vh = saturating_add_vector(vh, query_profile);
                vh = max_vector(vh, vf);

                let mut vhd_for_e = saturating_sub_scalar(vhd, read_gap_open);
                vhd_for_e = saturating_add_vector(vhd_for_e, gap_barrier);
                vhd_for_e = saturating_add_vector(vhd_for_e, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vhd_for_e);
                vh = max_vector(vh, ve);

                right[vector_index(segment, EE_I16_MATRIX_H)] = vh;
                let vtmp = vh;
                vh = vhd;
                right[vector_index(segment, EE_I16_MATRIX_E)] = ve;
                let vtmp = saturating_sub_scalar(vtmp, reference_gap_open);
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = max_vector(vf, vtmp);
            }

            let mut lazy_segment = 0usize;
            let mut vtmp = right[vector_index(lazy_segment, EE_I16_MATRIX_F)];
            let mut vh_lazy = right[vector_index(lazy_segment, EE_I16_MATRIX_H)];
            let mut gap_barrier = *profile.gap_barrier_vector(reference_character, lazy_segment)?;
            vf = shift_left_one_word(vf);
            vf[0] = i16::MIN;
            vf = saturating_add_vector(vf, gap_barrier);
            vf = saturating_add_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);

            let mut any_improvement = any_greater(vf, vtmp);
            while any_improvement {
                right[vector_index(lazy_segment, EE_I16_MATRIX_F)] = vf;
                vh_lazy = max_vector(vh_lazy, vf);
                right[vector_index(lazy_segment, EE_I16_MATRIX_H)] = vh_lazy;
                lazy_segment += 1;
                if lazy_segment == iter {
                    lazy_segment = 0;
                    vtmp = right[vector_index(lazy_segment, EE_I16_MATRIX_F)];
                    vh_lazy = right[vector_index(lazy_segment, EE_I16_MATRIX_H)];
                    vf = shift_left_one_word(vf);
                    vf[0] = i16::MIN;
                } else {
                    vtmp = right[vector_index(lazy_segment, EE_I16_MATRIX_F)];
                    vh_lazy = right[vector_index(lazy_segment, EE_I16_MATRIX_H)];
                }
                gap_barrier = *profile.gap_barrier_vector(reference_character, lazy_segment)?;
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                any_improvement = any_greater(vf, vtmp);
                lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
            }

            let lr = right[vector_index(profile.last_iter, EE_I16_MATRIX_H)][profile.last_word];
            found = true;
            lrmax = lrmax.max(lr);
            let candidate_score = decode_ee_i16_raw_score(lr);
            last_row_scores.push(candidate_score);
            if candidate_score >= input.minimum_score {
                candidate_scratch.add(
                    column,
                    EeI16CheckpointCandidate {
                        row: row_count - 1,
                        column,
                        score: candidate_score,
                        fate: 0,
                    },
                );
            }
            checkpointer.commit_ee_i16_column(input.triangular_mini_fills, column, &right);
        }
    }

    let inner = column_count * iter;
    let mut metrics = EeI16CheckpointMetrics {
        dp: 1,
        columns: column_count as u64,
        cells: (inner * EE_I16_CHECKPOINT_LANES) as u64,
        inner: inner as u64,
        lazy_f_fixups,
        ..EeI16CheckpointMetrics::default()
    };

    let mut flag = 0;
    let mut best_score = i64::MIN;
    if !found {
        flag = -1;
        metrics.dp_failed = metrics.dp_failed.wrapping_add(1);
    } else {
        let score = i64::from(lrmax) - EE_I16_SCORE_OFFSET;
        best_score = score;
        if score < input.minimum_score {
            flag = -1;
            metrics.dp_failed = metrics.dp_failed.wrapping_add(1);
        } else if lrmax == i16::MIN {
            flag = -2;
            best_score = i64::MIN;
            metrics.dp_saturated = metrics.dp_saturated.wrapping_add(1);
        } else {
            metrics.dp_succeeded = metrics.dp_succeeded.wrapping_add(1);
        }
    }

    if flag == 0 {
        candidate_scratch.dump_into(&mut candidates);
    } else {
        candidates.clear();
    }

    let minimum_h_cells = (0..row_count)
        .flat_map(|row| (0..column_count).map(move |column| (row, column)))
        .filter(|&(row, column)| {
            checkpointer.debug_cell_ee_i16(row, column, EE_I16_MATRIX_H) == i64::MIN
        })
        .count();

    let candidate_dump_order = if capture_candidate_dump_order {
        candidates.clone()
    } else {
        Vec::new()
    };
    if !candidates.is_empty() {
        sort_candidates_like_cpp(&mut candidates);
    }
    let sse16_succeeded = flag == 0;
    Some(EeI16CheckpointAlignment {
        checkpointer,
        metrics,
        flag,
        best_score,
        aligned: sse16_succeeded && !candidates.is_empty(),
        sse8_succeeded: false,
        sse16_succeeded,
        profile_built: true,
        last_iter: profile.last_iter,
        last_word: profile.last_word,
        last_row_scores,
        candidate_dump_order,
        candidates,
        minimum_h_cells,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn align_gather_end_to_end_sse_i16_checkpoint_kernel_x86_64(
    reference_masks: &[u8],
    minimum_score: i64,
    triangular_mini_fills: bool,
    row_count: usize,
    profile: &EeI16SseData,
    workspace: &mut EeI16CheckpointVecbufWorkspace,
    checkpointer: &mut EeI16Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    last_row_scores: &mut Vec<i64>,
    reference_gap_open: i16,
    reference_gap_extend: i16,
    read_gap_open: i16,
    read_gap_extend: i16,
) -> Option<(i16, bool, u64)> {
    use core::arch::x86_64::*;

    let broadcast_penalty = |penalty: i16| {
        let value = _mm_insert_epi16::<0>(_mm_setzero_si128(), i32::from(penalty));
        let value = _mm_shufflelo_epi16::<0>(value);
        _mm_shuffle_epi32::<0>(value)
    };
    let reference_gap_open = broadcast_penalty(reference_gap_open);
    let reference_gap_extend = broadcast_penalty(reference_gap_extend);
    let read_gap_open = broadcast_penalty(read_gap_open);
    let read_gap_extend = broadcast_penalty(read_gap_extend);

    let mut low = _mm_cmpeq_epi16(_mm_setzero_si128(), _mm_setzero_si128());
    low = _mm_slli_epi16::<15>(low);
    let mut high = _mm_cmpeq_epi16(_mm_setzero_si128(), _mm_setzero_si128());
    high = _mm_srli_epi16::<1>(high);
    let low_first_lane = _mm_srli_si128::<14>(_mm_shuffle_epi32::<0>(low));
    let high_first_lane = _mm_srli_si128::<14>(_mm_shuffle_epi32::<0>(high));

    let iter = profile.seglen();
    let words_per_column = EE_I16_CHECKPOINT_COLUMN_STRIDE * iter;
    let mut left_start = 0usize;
    let mut right_start = words_per_column;
    for segment in 0..iter {
        workspace.store_m128i(right_start + vector_index(segment, EE_I16_MATRIX_E), low);
        workspace.store_m128i(right_start + vector_index(segment, EE_I16_MATRIX_H), low);
    }

    let load_profile = |reference_character: usize, segment: usize, profile_offset: usize| {
        let vector = if profile_offset == 0 {
            profile.query_profile_vector(reference_character, segment)?
        } else {
            profile.gap_barrier_vector(reference_character, segment)?
        };
        Some(unsafe { _mm_load_si128(vector.as_ptr().cast::<__m128i>()) })
    };

    let mut found = false;
    let mut lrmax = i16::MIN;
    let mut lazy_f_fixups = 0_u64;

    for (column, reference_mask) in reference_masks.iter().copied().enumerate() {
        std::mem::swap(&mut left_start, &mut right_start);
        let reference_character = first_set_5(reference_mask)?;

        let mut pv_e_left = left_start + EE_I16_MATRIX_E;
        let mut pv_e_right = right_start + EE_I16_MATRIX_E;
        let mut pv_f_right = right_start + EE_I16_MATRIX_F;
        let mut pv_h_left = left_start + EE_I16_MATRIX_H;
        let mut pv_h_right = right_start + EE_I16_MATRIX_H;

        let mut vf = _mm_or_si128(low, low_first_lane);
        let mut vh =
            workspace.load_m128i(pv_h_left + words_per_column - EE_I16_CHECKPOINT_COLUMN_STRIDE);
        vh = _mm_slli_si128::<2>(vh);
        vh = _mm_or_si128(vh, high_first_lane);

        for segment in 0..iter {
            let query_profile = load_profile(reference_character, segment, 0)?;
            let gap_barrier = load_profile(reference_character, segment, 1)?;
            let mut ve = workspace.load_m128i(pv_e_left);
            let vhd = workspace.load_m128i(pv_h_left);
            pv_e_left += EE_I16_CHECKPOINT_COLUMN_STRIDE;

            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            workspace.store_m128i(pv_f_right, vf);
            pv_f_right += EE_I16_CHECKPOINT_COLUMN_STRIDE;

            vh = _mm_adds_epi16(vh, query_profile);
            vh = _mm_max_epi16(vh, vf);

            let mut vhd_for_e = _mm_subs_epi16(vhd, read_gap_open);
            vhd_for_e = _mm_adds_epi16(vhd_for_e, gap_barrier);
            vhd_for_e = _mm_adds_epi16(vhd_for_e, gap_barrier);
            ve = _mm_subs_epi16(ve, read_gap_extend);
            ve = _mm_max_epi16(ve, vhd_for_e);
            vh = _mm_max_epi16(vh, ve);

            workspace.store_m128i(pv_h_right, vh);
            pv_h_right += EE_I16_CHECKPOINT_COLUMN_STRIDE;
            let mut vtmp = vh;
            vh = vhd;
            pv_h_left += EE_I16_CHECKPOINT_COLUMN_STRIDE;
            workspace.store_m128i(pv_e_right, ve);
            pv_e_right += EE_I16_CHECKPOINT_COLUMN_STRIDE;

            vtmp = _mm_subs_epi16(vtmp, reference_gap_open);
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_max_epi16(vf, vtmp);
        }

        pv_f_right -= words_per_column;
        let mut vtmp = workspace.load_m128i(pv_f_right);
        pv_h_right -= words_per_column;
        vh = workspace.load_m128i(pv_h_right);
        let mut profile_segment = 0usize;
        let mut gap_barrier = load_profile(reference_character, profile_segment, 1)?;

        vf = _mm_slli_si128::<2>(vf);
        vf = _mm_or_si128(vf, low_first_lane);
        vf = _mm_adds_epi16(vf, gap_barrier);
        vf = _mm_adds_epi16(vf, gap_barrier);
        vf = _mm_max_epi16(vtmp, vf);
        let mut comparison = _mm_cmpgt_epi16(vf, vtmp);
        let mut comparison_mask = _mm_movemask_epi8(comparison);

        while comparison_mask != 0 {
            workspace.store_m128i(pv_f_right, vf);
            pv_f_right += EE_I16_CHECKPOINT_COLUMN_STRIDE;
            vh = _mm_max_epi16(vh, vf);
            workspace.store_m128i(pv_h_right, vh);
            pv_h_right += EE_I16_CHECKPOINT_COLUMN_STRIDE;

            profile_segment += 1;
            if profile_segment == iter {
                pv_f_right -= words_per_column;
                vtmp = workspace.load_m128i(pv_f_right);
                pv_h_right -= words_per_column;
                vh = workspace.load_m128i(pv_h_right);
                profile_segment = 0;
                vf = _mm_slli_si128::<2>(vf);
                vf = _mm_or_si128(vf, low_first_lane);
            } else {
                vtmp = workspace.load_m128i(pv_f_right);
                vh = workspace.load_m128i(pv_h_right);
            }

            gap_barrier = load_profile(reference_character, profile_segment, 1)?;
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_max_epi16(vtmp, vf);
            comparison = _mm_cmpgt_epi16(vf, vtmp);
            comparison_mask = _mm_movemask_epi8(comparison);
            lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
        }

        let final_row =
            workspace.load_m128i(right_start + vector_index(profile.last_iter, EE_I16_MATRIX_H));
        let final_row_lanes: [i16; EE_I16_CHECKPOINT_LANES] =
            unsafe { core::mem::transmute(final_row) };
        let lr = final_row_lanes[profile.last_word];
        found = true;
        if lr > lrmax {
            lrmax = lr;
        }

        let candidate_score = decode_ee_i16_raw_score(lr);
        last_row_scores.push(candidate_score);
        if candidate_score >= minimum_score {
            candidate_scratch.add(
                column,
                EeI16CheckpointCandidate {
                    row: row_count - 1,
                    column,
                    score: candidate_score,
                    fate: 0,
                },
            );
        }

        let right = workspace.column_vectors(right_start, words_per_column);
        checkpointer.commit_ee_i16_column(triangular_mini_fills, column, right);
    }

    Some((lrmax, found, lazy_f_fixups))
}

pub fn sort_candidates_like_cpp(candidates: &mut [EeI16CheckpointCandidate]) {
    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| right.row.cmp(&left.row))
            .then_with(|| right.column.cmp(&left.column))
    });
}

fn vector_index(segment: usize, matrix: usize) -> usize {
    segment * EE_I16_CHECKPOINT_COLUMN_STRIDE + matrix
}

fn first_set_5(reference_mask: u8) -> Option<usize> {
    let first = *FIRST_SET_5.get(reference_mask as usize)?;
    usize::try_from(first).ok()
}

fn checked_i16_penalty(value: i64) -> i16 {
    assert!(value > 0);
    assert!(value <= i64::from(i16::MAX));
    value as i16
}

fn perfect_score(monotone: bool, read_len: usize, match_bonus: i64) -> i64 {
    if monotone {
        0
    } else {
        (read_len as u64).wrapping_mul(match_bonus as u64) as i64
    }
}

fn column_word(column_vectors: &[EeI16Vector], raw_plane: usize, word_offset: usize) -> i16 {
    let absolute_offset = raw_plane * EE_I16_CHECKPOINT_LANES + word_offset;
    column_vectors[absolute_offset / EE_I16_CHECKPOINT_LANES]
        [absolute_offset % EE_I16_CHECKPOINT_LANES]
}

fn store_ee_i16_score(raw_score: i16) -> i16 {
    if raw_score == i16::MIN {
        i16::MIN
    } else {
        raw_score.wrapping_sub(EE_I16_SCORE_OFFSET_I16)
    }
}

fn decode_ee_i16_raw_score(raw_score: i16) -> i64 {
    if raw_score == i16::MIN {
        i64::MIN
    } else {
        i64::from(raw_score) - EE_I16_SCORE_OFFSET
    }
}

fn decode_stored_score(score: i16) -> i64 {
    if score == i16::MIN {
        i64::MIN
    } else {
        i64::from(score)
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn saturating_add_vector(left: EeI16Vector, right: EeI16Vector) -> EeI16Vector {
    std::array::from_fn(|lane| left[lane].saturating_add(right[lane]))
}

#[cfg(not(target_arch = "x86_64"))]
fn saturating_sub_scalar(vector: EeI16Vector, scalar: i16) -> EeI16Vector {
    std::array::from_fn(|lane| vector[lane].saturating_sub(scalar))
}

#[cfg(not(target_arch = "x86_64"))]
fn max_vector(left: EeI16Vector, right: EeI16Vector) -> EeI16Vector {
    std::array::from_fn(|lane| left[lane].max(right[lane]))
}

#[cfg(not(target_arch = "x86_64"))]
fn shift_left_one_word(vector: EeI16Vector) -> EeI16Vector {
    let mut shifted = [0; EE_I16_CHECKPOINT_LANES];
    shifted[1..].copy_from_slice(&vector[..EE_I16_CHECKPOINT_LANES - 1]);
    shifted
}

#[cfg(not(target_arch = "x86_64"))]
fn any_greater(left: EeI16Vector, right: EeI16Vector) -> bool {
    left.into_iter()
        .zip(right)
        .any(|(left, right)| left > right)
}

#[cfg(test)]
mod tests {
    use super::{
        EE_I16_CHECKPOINT_COLUMN_STRIDE, EE_I16_CHECKPOINT_LANES, EeI16CheckpointQuad,
        EeI16CheckpointVecbufWorkspace,
    };

    #[test]
    fn ee_i16_checkpoint_quad_matches_cpp_layout() {
        assert_eq!(std::mem::size_of::<EeI16CheckpointQuad>(), 8);
        assert_eq!(std::mem::align_of::<EeI16CheckpointQuad>(), 2);
    }

    #[test]
    fn checkpoint_vecbuf_is_one_contiguous_two_column_workspace() {
        let iterations = 5;
        let words_per_column = EE_I16_CHECKPOINT_COLUMN_STRIDE * iterations;
        let mut workspace = EeI16CheckpointVecbufWorkspace::new();
        workspace.reinitialize(words_per_column);

        assert_eq!(workspace.active_vectors().len(), words_per_column * 2);
        let base = workspace.active_vectors().as_ptr();
        assert_eq!((base as usize) & 0xf, 0);
        let (left, right) = workspace.columns_mut(words_per_column);
        assert_eq!(left.len(), words_per_column);
        assert_eq!(right.len(), words_per_column);
        assert_eq!(left.as_ptr(), base);
        assert_eq!(right.as_ptr(), unsafe { base.add(words_per_column) });
    }

    #[test]
    fn checkpoint_vecbuf_matches_cpp_resize_and_zero_lifecycle() {
        let large_words_per_column = EE_I16_CHECKPOINT_COLUMN_STRIDE * 7;
        let small_words_per_column = EE_I16_CHECKPOINT_COLUMN_STRIDE * 3;
        let mut workspace = EeI16CheckpointVecbufWorkspace::new();
        workspace.reset_for_test(large_words_per_column);
        let pointer = workspace.allocation_address();
        let capacity = workspace.allocation_capacity();
        assert_eq!(capacity, 64);

        workspace.poison_active(12345);
        workspace.reset_for_test(large_words_per_column);
        assert_eq!(workspace.allocation_address(), pointer);
        assert_eq!(workspace.allocation_capacity(), capacity);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_I16_CHECKPOINT_LANES])
        );

        workspace.poison_active(-23456);
        workspace.reset_for_test(small_words_per_column);
        assert_eq!(workspace.allocation_address(), pointer);
        assert_eq!(workspace.allocation_capacity(), capacity);
        assert_eq!(workspace.active_vectors().len(), small_words_per_column * 2);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_I16_CHECKPOINT_LANES])
        );

        workspace.poison_active(23456);
        workspace.reset_for_test(large_words_per_column);
        assert_eq!(workspace.allocation_address(), pointer);
        assert_eq!(workspace.allocation_capacity(), capacity);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_I16_CHECKPOINT_LANES])
        );

        let over_capacity_words_per_column = capacity / 2 + 1;
        workspace.reset_for_test(over_capacity_words_per_column);
        assert_ne!(workspace.allocation_address(), pointer);
        assert_eq!(workspace.allocation_capacity(), capacity * 2 + 1);
        assert_eq!(
            workspace.active_vectors().len(),
            over_capacity_words_per_column * 2
        );
        assert_eq!(workspace.allocation_address() & 0xf, 0);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_I16_CHECKPOINT_LANES])
        );
    }
}
