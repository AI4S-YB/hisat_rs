//! Isolated pristine `SwAligner::alignGatherEE8` port.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_sw.cpp:477-704`: production EE/U8 checkpoint dispatch and
//!   candidate sorting boundary.
//! - `aligner_swsse_ee_u8.cpp:298-784`: checkpointed EE/U8 two-column fill,
//!   checkpoint commits, candidate gather, flags, best score, and metrics.
//! - `aligner_sw_nuc.h:93-249`: `DpBtCandidate` and `NBest` ordering.
//!
//! This module is intentionally not exported from `lib.rs`; integration tests
//! import it with `#[path]` while the production checkpoint pipeline is still
//! gated.

use crate::bowtie2_dp::DpReadProfile;
use crate::bowtie2_dp_candidate::DpCheckpointCandidateScratch;
use crate::bowtie2_dp_checkpoint::{
    EE_U8_CHECKPOINT_COLUMN_STRIDE, EE_U8_CHECKPOINT_LANES, EeU8Checkpointer,
};
use crate::bowtie2_dp_ee_u8::{
    EE_U8_WORDS_PER_REGISTER, EeU8Candidate, EeU8DenseMetrics, EeU8SseData,
    build_end_to_end_sse_u8_query_profile_data,
};
use crate::genome_hit::{GenomeHitScoring, Orientation};
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

const EE_U8_ROW_STRIDE_2COL: usize = 4;
const EE_U8_MATRIX_E: usize = 0;
const EE_U8_MATRIX_F: usize = 1;
const EE_U8_MATRIX_H: usize = 2;
const CXX_EE_U8_MINIMUM_SELECTED_SCORE: i64 = -254;
const EE_U8_SCORE_OFFSET: i64 = 0xff;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type EeU8Vector = [u8; EE_U8_WORDS_PER_REGISTER];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EeU8CheckpointGatherWorkspace {
    vecbuf: SimdStorage,
    words_per_column: usize,
}

impl EeU8CheckpointGatherWorkspace {
    pub fn reinitialize(&mut self, words_per_column: usize) -> bool {
        let Some(active_len) = words_per_column.checked_mul(2) else {
            return false;
        };
        self.vecbuf.resize_copy(active_len);
        self.vecbuf.zero_active();
        self.words_per_column = words_per_column;
        true
    }

    pub fn active_vectors(&self) -> &[EeU8Vector] {
        self.vecbuf
            .active_u8()
            .expect("EE/U8 checkpoint vecbuf was zero-initialized")
    }

    pub fn active_vectors_mut(&mut self) -> &mut [EeU8Vector] {
        self.vecbuf
            .active_u8_mut()
            .expect("EE/U8 checkpoint vecbuf was zero-initialized")
    }

    pub fn capacity(&self) -> usize {
        self.vecbuf.capacity()
    }

    fn columns_mut(&mut self) -> (&mut [EeU8Vector], &mut [EeU8Vector]) {
        let words_per_column = self.words_per_column;
        self.active_vectors_mut().split_at_mut(words_per_column)
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, index: usize) -> core::arch::x86_64::__m128i {
        self.vecbuf
            .load_m128i(index)
            .expect("EE/U8 checkpoint vecbuf read before zero initialization")
    }

    #[cfg(target_arch = "x86_64")]
    fn store_m128i(&mut self, index: usize, value: core::arch::x86_64::__m128i) {
        self.vecbuf.store_m128i(index, value);
    }

    #[cfg(target_arch = "x86_64")]
    fn column_vectors(&self, start: usize) -> &[EeU8Vector] {
        self.vecbuf
            .u8_range(start, self.words_per_column)
            .expect("EE/U8 checkpoint column was initialized by the packed fill")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EeU8CheckpointGatherInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub minimum_score: i64,
    pub checkpoint_min_len: usize,
    pub period_pow2: usize,
    pub do_triangle: bool,
    pub perfect_score: i64,
    pub monotone: bool,
    pub enable8: bool,
    pub read_sse16: bool,
    pub debug: bool,
}

impl<'a> EeU8CheckpointGatherInput<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        minimum_score: i64,
        checkpoint_min_len: usize,
        period_pow2: usize,
        do_triangle: bool,
        perfect_score: i64,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            minimum_score,
            checkpoint_min_len,
            period_pow2,
            do_triangle,
            perfect_score,
            monotone: true,
            enable8: true,
            read_sse16: read_profile.read_sse16,
            debug: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8CheckpointGatherAlignment {
    pub checkpointer: EeU8Checkpointer,
    pub metrics: EeU8DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub checkpointed: bool,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub profile_built: bool,
    pub last_iter: usize,
    pub last_word: usize,
    pub raw_last_row_scores: Vec<u8>,
    pub last_row_scores: Vec<i64>,
    pub candidate_dump_order: Vec<EeU8Candidate>,
    pub candidates: Vec<EeU8Candidate>,
}

pub fn align_gather_end_to_end_sse_u8_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
) -> Option<EeU8CheckpointGatherAlignment> {
    let mut workspace = EeU8CheckpointGatherWorkspace::default();
    align_gather_end_to_end_sse_u8_checkpoint_with_workspace(input, scoring, &mut workspace)
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_production<S: GenomeHitScoring + ?Sized>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
) -> Option<EeU8CheckpointGatherAlignment> {
    let mut workspace = EeU8CheckpointGatherWorkspace::default();
    align_gather_end_to_end_sse_u8_checkpoint_with_workspace_production(
        input,
        scoring,
        &mut workspace,
    )
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_workspace<S: GenomeHitScoring + ?Sized>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    workspace: &mut EeU8CheckpointGatherWorkspace,
) -> Option<EeU8CheckpointGatherAlignment> {
    if !end_to_end_sse_u8_checkpoint_gather_selected(input) {
        return None;
    }
    let profile =
        build_end_to_end_sse_u8_query_profile_data(input.read_profile, input.orientation, scoring)?;
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_and_workspace(
        input, scoring, &profile, workspace,
    )
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_workspace_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    workspace: &mut EeU8CheckpointGatherWorkspace,
) -> Option<EeU8CheckpointGatherAlignment> {
    if !end_to_end_sse_u8_checkpoint_gather_selected(input) {
        return None;
    }
    let profile =
        build_end_to_end_sse_u8_query_profile_data(input.read_profile, input.orientation, scoring)?;
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_and_workspace_production(
        input, scoring, &profile, workspace,
    )
}

pub fn end_to_end_sse_u8_checkpoint_gather_selected(input: EeU8CheckpointGatherInput<'_>) -> bool {
    let row_count = input.read_profile.dp_rows();
    input.monotone
        && input.enable8
        && !input.read_sse16
        && input.minimum_score >= CXX_EE_U8_MINIMUM_SELECTED_SCORE
        && row_count >= input.checkpoint_min_len
        && row_count > 0
        && !input.reference_masks.is_empty()
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
) -> Option<EeU8CheckpointGatherAlignment> {
    let mut workspace = EeU8CheckpointGatherWorkspace::default();
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_and_workspace(
        input,
        scoring,
        profile,
        &mut workspace,
    )
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_profile_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
) -> Option<EeU8CheckpointGatherAlignment> {
    let mut workspace = EeU8CheckpointGatherWorkspace::default();
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_and_workspace_production(
        input,
        scoring,
        profile,
        &mut workspace,
    )
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_profile_and_workspace<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    workspace: &mut EeU8CheckpointGatherWorkspace,
) -> Option<EeU8CheckpointGatherAlignment> {
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_end_to_end_sse_u8_checkpoint_impl(
        input,
        scoring,
        profile,
        workspace,
        EeU8Checkpointer::default(),
        &mut candidate_scratch,
        Vec::new(),
        CandidateOutput::FullState,
    )
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_profile_and_workspace_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    workspace: &mut EeU8CheckpointGatherWorkspace,
) -> Option<EeU8CheckpointGatherAlignment> {
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_workspace_and_checkpointer_production(
        input,
        scoring,
        profile,
        workspace,
        EeU8Checkpointer::default(),
    )
}

/// Worker-owned production path with the C++ `btdiag_` scratch and canonical
/// candidate allocation supplied by the caller and retained across problems.
pub fn align_gather_end_to_end_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    workspace: &mut EeU8CheckpointGatherWorkspace,
    checkpointer: EeU8Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    canonical_candidates: Vec<EeU8Candidate>,
) -> Option<EeU8CheckpointGatherAlignment> {
    align_gather_end_to_end_sse_u8_checkpoint_impl(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        candidate_scratch,
        canonical_candidates,
        CandidateOutput::Production,
    )
}

pub fn align_gather_end_to_end_sse_u8_checkpoint_with_profile_workspace_and_checkpointer_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    workspace: &mut EeU8CheckpointGatherWorkspace,
    checkpointer: EeU8Checkpointer,
) -> Option<EeU8CheckpointGatherAlignment> {
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        &mut candidate_scratch,
        Vec::new(),
    )
}

#[derive(Clone, Copy)]
enum CandidateOutput {
    FullState,
    Production,
}

fn align_gather_end_to_end_sse_u8_checkpoint_impl<S: GenomeHitScoring + ?Sized>(
    input: EeU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    workspace: &mut EeU8CheckpointGatherWorkspace,
    mut checkpointer: EeU8Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    mut canonical_candidates: Vec<EeU8Candidate>,
    candidate_output: CandidateOutput,
) -> Option<EeU8CheckpointGatherAlignment> {
    if !end_to_end_sse_u8_checkpoint_gather_selected(input) {
        return None;
    }

    let row_count = input.read_profile.dp_rows();
    let column_count = input.reference_masks.len();
    candidate_scratch.reinitialize(column_count + row_count - 1);
    canonical_candidates.clear();
    let iter = row_count.div_ceil(EE_U8_WORDS_PER_REGISTER);
    if profile.seglen() != iter {
        return None;
    }
    debug_assert_eq!(profile.max_bonus, 0);
    debug_assert_eq!(EE_U8_ROW_STRIDE_2COL, EE_U8_CHECKPOINT_COLUMN_STRIDE);
    debug_assert_eq!(EE_U8_WORDS_PER_REGISTER, EE_U8_CHECKPOINT_LANES);

    let reference_gap_open = u8::try_from(scoring.reference_gap_open()).ok()?;
    let reference_gap_extend = u8::try_from(scoring.reference_gap_extend()).ok()?;
    let read_gap_open = u8::try_from(scoring.read_gap_open()).ok()?;
    let read_gap_extend = u8::try_from(scoring.read_gap_extend()).ok()?;
    if reference_gap_open == 0
        || reference_gap_extend == 0
        || reference_gap_extend > reference_gap_open
        || read_gap_open == 0
        || read_gap_extend == 0
        || read_gap_extend > read_gap_open
        || scoring.gap_barrier() < 1
    {
        return None;
    }

    checkpointer.init(
        row_count,
        column_count,
        input.period_pow2,
        input.perfect_score,
        true,
        input.do_triangle,
        false,
        false,
    );

    let words_per_column = iter * EE_U8_ROW_STRIDE_2COL;
    if !workspace.reinitialize(words_per_column) {
        return None;
    }
    let mut found = false;
    let mut lrmax = u8::MIN;
    let mut lazy_f_fixups = 0_u64;
    let mut raw_last_row_scores = Vec::with_capacity(column_count);
    let mut last_row_scores = Vec::with_capacity(column_count);

    #[cfg(target_arch = "x86_64")]
    let (mut left_start, mut right_start) = (0_usize, words_per_column);

    #[cfg(not(target_arch = "x86_64"))]
    let (mut left, mut right) = workspace.columns_mut();

    for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
        #[cfg(target_arch = "x86_64")]
        std::mem::swap(&mut left_start, &mut right_start);

        #[cfg(not(target_arch = "x86_64"))]
        std::mem::swap(&mut left, &mut right);

        let reference_character = first_set_5(reference_mask)?;

        #[cfg(target_arch = "x86_64")]
        let (raw_last_row_score, column_fixups) = unsafe {
            align_gather_ee_u8_column_kernel_x86_64(
                profile,
                workspace,
                left_start,
                right_start,
                reference_character,
                reference_gap_open,
                reference_gap_extend,
                read_gap_open,
                read_gap_extend,
            )?
        };

        #[cfg(not(target_arch = "x86_64"))]
        let (raw_last_row_score, column_fixups) = {
            let mut vf = [0; EE_U8_WORDS_PER_REGISTER];
            let mut vh = left[vector_index(iter - 1, EE_U8_MATRIX_H)];
            vh = shift_left_one_byte(vh);
            vh[0] |= u8::MAX;

            for segment in 0..iter {
                let query_profile = *profile.query_profile_vector(reference_character, segment)?;
                let gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
                let mut ve = left[vector_index(segment, EE_U8_MATRIX_E)];
                let vhd = left[vector_index(segment, EE_U8_MATRIX_H)];

                vf = saturating_sub_vector(vf, gap_barrier);
                right[vector_index(segment, EE_U8_MATRIX_F)] = vf;

                vh = saturating_sub_vector(vh, query_profile);
                vh = max_vector(vh, vf);

                let mut vhd_open = saturating_sub_scalar(vhd, read_gap_open);
                vhd_open = saturating_sub_vector(vhd_open, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vhd_open);
                vh = max_vector(vh, ve);

                right[vector_index(segment, EE_U8_MATRIX_H)] = vh;
                let mut vtmp = vh;
                vh = vhd;

                right[vector_index(segment, EE_U8_MATRIX_E)] = ve;

                vtmp = saturating_sub_scalar(vtmp, reference_gap_open);
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = max_vector(vf, vtmp);
            }

            let mut segment = 0_usize;
            let mut gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
            vf = shift_left_one_byte(vf);

            let mut current_f = right[vector_index(segment, EE_U8_MATRIX_F)];
            let mut current_h = right[vector_index(segment, EE_U8_MATRIX_H)];
            vf = saturating_sub_vector(vf, gap_barrier);
            vf = max_vector(current_f, vf);
            let mut no_improvement = saturating_difference_is_zero(vf, current_f);
            let mut column_fixups = 0_u64;

            while !no_improvement {
                right[vector_index(segment, EE_U8_MATRIX_F)] = vf;

                current_h = max_vector(current_h, vf);
                right[vector_index(segment, EE_U8_MATRIX_H)] = current_h;

                segment += 1;
                if segment == iter {
                    segment = 0;
                    current_f = right[vector_index(segment, EE_U8_MATRIX_F)];
                    current_h = right[vector_index(segment, EE_U8_MATRIX_H)];
                    gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
                    vf = shift_left_one_byte(vf);
                } else {
                    current_f = right[vector_index(segment, EE_U8_MATRIX_F)];
                    current_h = right[vector_index(segment, EE_U8_MATRIX_H)];
                    gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
                }

                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_sub_vector(vf, gap_barrier);
                vf = max_vector(current_f, vf);
                no_improvement = saturating_difference_is_zero(vf, current_f);
                column_fixups = column_fixups.wrapping_add(1);
            }

            (
                right[vector_index(profile.last_iter, EE_U8_MATRIX_H)][profile.last_word],
                column_fixups,
            )
        };

        lazy_f_fixups = lazy_f_fixups.wrapping_add(column_fixups);
        found = true;
        lrmax = lrmax.max(raw_last_row_score);
        raw_last_row_scores.push(raw_last_row_score);
        last_row_scores.push(i64::from(raw_last_row_score) - EE_U8_SCORE_OFFSET);

        let candidate_score = if raw_last_row_score == u8::MIN {
            i64::MIN
        } else {
            i64::from(raw_last_row_score) - EE_U8_SCORE_OFFSET
        };
        if !input.debug && candidate_score >= input.minimum_score {
            candidate_scratch.add(
                column,
                EeU8Candidate {
                    row: row_count - 1,
                    column,
                    score: candidate_score,
                    fate: 0,
                },
            );
        }

        #[cfg(target_arch = "x86_64")]
        let right = workspace.column_vectors(right_start);

        checkpointer.commit_ee_u8_column(input.do_triangle, column, right);
    }

    let inner = column_count * iter;
    let mut metrics = if input.debug {
        EeU8DenseMetrics::default()
    } else {
        EeU8DenseMetrics {
            dp: 1,
            columns: column_count as u64,
            cells: (inner * EE_U8_WORDS_PER_REGISTER) as u64,
            inner: inner as u64,
            lazy_f_fixups,
            ..EeU8DenseMetrics::default()
        }
    };

    let mut flag = 0;
    let mut best_score = i64::MIN;

    if !found {
        flag = -1;
        if !input.debug {
            metrics.dp_failed = metrics.dp_failed.wrapping_add(1);
        }
    } else {
        best_score = i64::from(lrmax) - EE_U8_SCORE_OFFSET;
        if best_score < input.minimum_score {
            flag = -1;
            if !input.debug {
                metrics.dp_failed = metrics.dp_failed.wrapping_add(1);
            }
        } else if lrmax == u8::MIN {
            flag = -2;
            best_score = i64::MIN;
            if !input.debug {
                metrics.dp_saturated = metrics.dp_saturated.wrapping_add(1);
            }
        } else {
            if !input.debug {
                candidate_scratch.dump_into(&mut canonical_candidates);
                debug_assert!(!canonical_candidates.is_empty());
                metrics.dp_succeeded = metrics.dp_succeeded.wrapping_add(1);
            }
        }
    }

    let (candidate_dump_order, candidates) =
        finalize_candidates(canonical_candidates, candidate_output);
    let aligned =
        best_score != i64::MIN && best_score >= input.minimum_score && !candidates.is_empty();

    Some(EeU8CheckpointGatherAlignment {
        checkpointer,
        metrics,
        flag,
        best_score,
        aligned,
        checkpointed: true,
        sse8_succeeded: flag == 0,
        sse16_succeeded: false,
        profile_built: true,
        last_iter: profile.last_iter,
        last_word: profile.last_word,
        raw_last_row_scores,
        last_row_scores,
        candidate_dump_order,
        candidates,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// Direct translation of one two-column SIMD fill iteration in
/// `SwAligner::alignGatherEE8`.
unsafe fn align_gather_ee_u8_column_kernel_x86_64(
    profile: &EeU8SseData,
    workspace: &mut EeU8CheckpointGatherWorkspace,
    left_start: usize,
    right_start: usize,
    reference_character: usize,
    reference_gap_open: u8,
    reference_gap_extend: u8,
    read_gap_open: u8,
    read_gap_extend: u8,
) -> Option<(u8, u64)> {
    use core::arch::x86_64::*;

    let broadcast_penalty = |penalty: u8| {
        let duplicate = (i32::from(penalty) << 8) | i32::from(penalty);
        let value = _mm_insert_epi16::<0>(_mm_setzero_si128(), duplicate);
        let value = _mm_shufflelo_epi16::<0>(value);
        _mm_shuffle_epi32::<0>(value)
    };
    let reference_gap_open = broadcast_penalty(reference_gap_open);
    let reference_gap_extend = broadcast_penalty(reference_gap_extend);
    let read_gap_open = broadcast_penalty(read_gap_open);
    let read_gap_extend = broadcast_penalty(read_gap_extend);

    let zero = _mm_setzero_si128();
    let high = _mm_cmpeq_epi16(zero, zero);
    let high_first_byte = _mm_srli_si128::<15>(_mm_shuffle_epi32::<0>(high));
    let iter = profile.seglen();
    let words_per_column = iter * EE_U8_ROW_STRIDE_2COL;

    let load_profile = |segment: usize, profile_offset: usize| {
        let vector = if profile_offset == 0 {
            profile.query_profile_vector(reference_character, segment)?
        } else {
            profile.gap_barrier_vector(reference_character, segment)?
        };
        Some(unsafe { _mm_load_si128(vector.as_ptr().cast::<__m128i>()) })
    };

    let mut pv_e_left = left_start + EE_U8_MATRIX_E;
    let mut pv_e_right = right_start + EE_U8_MATRIX_E;
    let mut pv_f_right = right_start + EE_U8_MATRIX_F;
    let mut pv_h_left = left_start + EE_U8_MATRIX_H;
    let mut pv_h_right = right_start + EE_U8_MATRIX_H;

    let mut vf = _mm_xor_si128(zero, zero);
    let mut vh = workspace.load_m128i(pv_h_left + words_per_column - EE_U8_ROW_STRIDE_2COL);
    vh = _mm_slli_si128::<1>(vh);
    vh = _mm_or_si128(vh, high_first_byte);

    for segment in 0..iter {
        let query_profile = load_profile(segment, 0)?;
        let gap_barrier = load_profile(segment, 1)?;
        let mut ve = workspace.load_m128i(pv_e_left);
        let vhd = workspace.load_m128i(pv_h_left);
        pv_e_left += EE_U8_ROW_STRIDE_2COL;

        vf = _mm_subs_epu8(vf, gap_barrier);
        workspace.store_m128i(pv_f_right, vf);
        pv_f_right += EE_U8_ROW_STRIDE_2COL;

        vh = _mm_subs_epu8(vh, query_profile);
        vh = _mm_max_epu8(vh, vf);

        let mut vhd_for_e = _mm_subs_epu8(vhd, read_gap_open);
        vhd_for_e = _mm_subs_epu8(vhd_for_e, gap_barrier);
        ve = _mm_subs_epu8(ve, read_gap_extend);
        ve = _mm_max_epu8(ve, vhd_for_e);
        vh = _mm_max_epu8(vh, ve);

        workspace.store_m128i(pv_h_right, vh);
        pv_h_right += EE_U8_ROW_STRIDE_2COL;
        let mut vtmp = vh;
        vh = vhd;
        pv_h_left += EE_U8_ROW_STRIDE_2COL;

        workspace.store_m128i(pv_e_right, ve);
        pv_e_right += EE_U8_ROW_STRIDE_2COL;

        vtmp = _mm_subs_epu8(vtmp, reference_gap_open);
        vf = _mm_subs_epu8(vf, reference_gap_extend);
        vf = _mm_max_epu8(vf, vtmp);
    }

    pv_f_right -= words_per_column;
    let mut vtmp = workspace.load_m128i(pv_f_right);
    pv_h_right -= words_per_column;
    vh = workspace.load_m128i(pv_h_right);
    let mut profile_segment = 0_usize;
    let mut gap_barrier = load_profile(profile_segment, 1)?;

    vf = _mm_slli_si128::<1>(vf);
    vf = _mm_subs_epu8(vf, gap_barrier);
    vf = _mm_max_epu8(vtmp, vf);
    vtmp = _mm_subs_epu8(vf, vtmp);
    vtmp = _mm_cmpeq_epi8(vtmp, zero);
    let mut comparison_mask = _mm_movemask_epi8(vtmp);
    let mut lazy_f_fixups = 0_u64;

    while comparison_mask != 0xffff {
        workspace.store_m128i(pv_f_right, vf);
        pv_f_right += EE_U8_ROW_STRIDE_2COL;

        vh = _mm_max_epu8(vh, vf);
        workspace.store_m128i(pv_h_right, vh);
        pv_h_right += EE_U8_ROW_STRIDE_2COL;

        profile_segment += 1;
        if profile_segment == iter {
            pv_f_right -= words_per_column;
            vtmp = workspace.load_m128i(pv_f_right);
            pv_h_right -= words_per_column;
            vh = workspace.load_m128i(pv_h_right);
            profile_segment = 0;
            vf = _mm_slli_si128::<1>(vf);
        } else {
            vtmp = workspace.load_m128i(pv_f_right);
            vh = workspace.load_m128i(pv_h_right);
        }

        gap_barrier = load_profile(profile_segment, 1)?;
        vf = _mm_subs_epu8(vf, reference_gap_extend);
        vf = _mm_subs_epu8(vf, gap_barrier);
        vf = _mm_max_epu8(vtmp, vf);
        vtmp = _mm_subs_epu8(vf, vtmp);
        vtmp = _mm_cmpeq_epi8(vtmp, zero);
        comparison_mask = _mm_movemask_epi8(vtmp);
        lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
    }

    let final_row =
        workspace.load_m128i(right_start + vector_index(profile.last_iter, EE_U8_MATRIX_H));
    let final_row_lanes: [u8; EE_U8_WORDS_PER_REGISTER] = core::mem::transmute(final_row);
    Some((final_row_lanes[profile.last_word], lazy_f_fixups))
}

fn finalize_candidates(
    mut candidates: Vec<EeU8Candidate>,
    candidate_output: CandidateOutput,
) -> (Vec<EeU8Candidate>, Vec<EeU8Candidate>) {
    let candidate_dump_order = match candidate_output {
        CandidateOutput::FullState => candidates.clone(),
        CandidateOutput::Production => Vec::new(),
    };
    if !candidates.is_empty() {
        sort_candidates_like_cpp(&mut candidates);
    }
    (candidate_dump_order, candidates)
}

pub fn sort_candidates_like_cpp(candidates: &mut [EeU8Candidate]) {
    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| right.row.cmp(&left.row))
            .then_with(|| right.column.cmp(&left.column))
    });
}

fn vector_index(segment: usize, matrix: usize) -> usize {
    segment * EE_U8_ROW_STRIDE_2COL + matrix
}

fn first_set_5(reference_mask: u8) -> Option<usize> {
    let first = *FIRST_SET_5.get(reference_mask as usize)?;
    usize::try_from(first).ok()
}

fn saturating_sub_vector(left: EeU8Vector, right: EeU8Vector) -> EeU8Vector {
    std::array::from_fn(|lane| left[lane].saturating_sub(right[lane]))
}

fn saturating_sub_scalar(vector: EeU8Vector, scalar: u8) -> EeU8Vector {
    std::array::from_fn(|lane| vector[lane].saturating_sub(scalar))
}

fn max_vector(left: EeU8Vector, right: EeU8Vector) -> EeU8Vector {
    std::array::from_fn(|lane| left[lane].max(right[lane]))
}

fn shift_left_one_byte(vector: EeU8Vector) -> EeU8Vector {
    let mut shifted = [0; EE_U8_WORDS_PER_REGISTER];
    shifted[1..].copy_from_slice(&vector[..EE_U8_WORDS_PER_REGISTER - 1]);
    shifted
}

fn saturating_difference_is_zero(left: EeU8Vector, right: EeU8Vector) -> bool {
    saturating_sub_vector(left, right)
        .into_iter()
        .all(|lane| lane == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_vecbuf_is_aligned_contiguous_two_column_storage() {
        let words_per_column = EE_U8_ROW_STRIDE_2COL * 5;
        let mut workspace = EeU8CheckpointGatherWorkspace::default();
        assert!(workspace.reinitialize(words_per_column));

        let base = workspace.active_vectors().as_ptr();
        assert_eq!((base as usize) & 0xf, 0);
        let (left, right) = workspace.columns_mut();
        assert_eq!(left.len(), words_per_column);
        assert_eq!(right.len(), words_per_column);
        assert_eq!(left.as_ptr(), base);
        assert_eq!(right.as_ptr(), unsafe { base.add(words_per_column) });
    }

    #[test]
    fn checkpoint_vecbuf_matches_cpp_resize_and_zero_lifecycle() {
        let large_words_per_column = EE_U8_ROW_STRIDE_2COL * 7;
        let small_words_per_column = EE_U8_ROW_STRIDE_2COL * 3;
        let mut workspace = EeU8CheckpointGatherWorkspace::default();
        assert!(workspace.reinitialize(large_words_per_column));
        let pointer = workspace.active_vectors().as_ptr();
        let capacity = workspace.capacity();
        assert_eq!(capacity, 64);

        workspace
            .active_vectors_mut()
            .fill([123; EE_U8_WORDS_PER_REGISTER]);
        assert!(workspace.reinitialize(small_words_per_column));
        assert_eq!(workspace.active_vectors().as_ptr(), pointer);
        assert_eq!(workspace.capacity(), capacity);
        assert_eq!(workspace.active_vectors().len(), small_words_per_column * 2);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_U8_WORDS_PER_REGISTER])
        );

        workspace
            .active_vectors_mut()
            .fill([231; EE_U8_WORDS_PER_REGISTER]);
        assert!(workspace.reinitialize(large_words_per_column));
        assert_eq!(workspace.active_vectors().as_ptr(), pointer);
        assert_eq!(workspace.capacity(), capacity);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_U8_WORDS_PER_REGISTER])
        );

        let over_capacity_words_per_column = capacity / 2 + 1;
        assert!(workspace.reinitialize(over_capacity_words_per_column));
        assert_ne!(workspace.active_vectors().as_ptr(), pointer);
        assert_eq!(workspace.capacity(), capacity * 2 + 1);
        assert_eq!(
            workspace.active_vectors().len(),
            over_capacity_words_per_column * 2
        );
        assert_eq!((workspace.active_vectors().as_ptr() as usize) & 0xf, 0);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; EE_U8_WORDS_PER_REGISTER])
        );
    }

    fn candidate(row: usize, column: usize, score: i64) -> EeU8Candidate {
        EeU8Candidate {
            row,
            column,
            score,
            fate: 0,
        }
    }

    #[test]
    fn production_final_sort_preserves_the_only_candidate_allocation() {
        let candidates = vec![candidate(4, 1, -2), candidate(4, 3, 0), candidate(4, 2, 0)];
        let pointer = candidates.as_ptr();
        let len = candidates.len();
        let capacity = candidates.capacity();

        let (candidate_dump_order, candidates) =
            finalize_candidates(candidates, CandidateOutput::Production);

        assert!(candidate_dump_order.is_empty());
        assert_eq!(candidate_dump_order.capacity(), 0);
        assert_eq!(candidates.as_ptr(), pointer);
        assert_eq!(candidates.len(), len);
        assert_eq!(candidates.capacity(), capacity);
        assert_eq!(
            candidates,
            vec![candidate(4, 3, 0), candidate(4, 2, 0), candidate(4, 1, -2)]
        );
    }

    #[test]
    fn full_state_final_sort_retains_the_dump_order_snapshot() {
        let dump_order = vec![candidate(4, 1, -2), candidate(4, 2, 0)];

        let (candidate_dump_order, candidates) =
            finalize_candidates(dump_order.clone(), CandidateOutput::FullState);

        assert_eq!(candidate_dump_order, dump_order);
        assert_eq!(candidates, vec![candidate(4, 2, 0), candidate(4, 1, -2)]);
    }
}
