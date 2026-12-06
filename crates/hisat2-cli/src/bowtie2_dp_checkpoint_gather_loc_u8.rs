//! Isolated pristine `SwAligner::alignGatherLoc8` port.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_swsse_loc_u8.cpp:307-964`: Local/U8 checkpoint fill, in-fill
//!   candidate gathering, saturation/fail/success flags, and metrics.
//! - `sse_util.h:339-572`: `Checkpointer::init`, `debugCell`, and square or
//!   triangular checkpoint storage layout.
//! - `aligner_sw_nuc.h:93-263`: `DpBtCandidate` and `NBest<DpBtCandidate>`.
//!
//! This file is deliberately not wired into `SwAligner` ownership or the
//! dispatcher. Differential tests import it with `#[path]`.

use crate::bowtie2_dp::{DpQueryProfileMode, DpReadProfile};
use crate::bowtie2_dp_checkpointer::{CheckpointQuad, DpCheckpointer};
use crate::bowtie2_dp_loc_u8::{
    LocU8Candidate, LocU8DenseMetrics, LocalSseU8QueryProfileData,
    build_local_sse_u8_query_profile_data,
};
use crate::genome_hit::{GenomeHitScoring, Orientation};
use hisat2_cli::bowtie2_dp_candidate::DpCheckpointCandidateScratch;
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const LOC_U8_CHECKPOINT_ROW_STRIDE: usize = 4;
pub const LOC_U8_CHECKPOINT_COLUMN_STRIDE: usize = 4;
pub const LOC_U8_CHECKPOINT_LANES: usize = 16;

const LOC_U8_MATRIX_E: usize = 0;
const LOC_U8_MATRIX_F: usize = 1;
const LOC_U8_MATRIX_H: usize = 2;
const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type LocU8Vector = [u8; LOC_U8_CHECKPOINT_LANES];

/// Reusable `SSEData::vecbuf_` storage for the two active Local/U8 columns.
///
/// The pinned C++ implementation retains one contiguous allocation and zeros
/// both active columns before every problem.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LocU8CheckpointVecbufWorkspace {
    vectors: SimdStorage,
    words_per_column: usize,
}

impl LocU8CheckpointVecbufWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn reinitialize(&mut self, words_per_column: usize) -> Option<()> {
        let active_vectors = words_per_column.checked_mul(2)?;
        self.vectors.resize_copy(active_vectors);
        self.vectors.zero_active();
        self.words_per_column = words_per_column;
        Some(())
    }

    fn columns_mut(&mut self) -> (&mut [LocU8Vector], &mut [LocU8Vector]) {
        let active_vectors = self.words_per_column * 2;
        self.vectors
            .u8_range_mut(0, active_vectors)
            .expect("Local/U8 checkpoint vecbuf was zero-initialized")
            .split_at_mut(self.words_per_column)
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
    pub(crate) fn active_vectors(&self) -> &[LocU8Vector] {
        self.vectors
            .u8_range(0, self.words_per_column * 2)
            .expect("Local/U8 checkpoint vecbuf was zero-initialized")
    }

    #[cfg(test)]
    pub(crate) fn poison_active(&mut self, value: u8) {
        self.vectors
            .u8_range_mut(0, self.words_per_column * 2)
            .expect("Local/U8 checkpoint vecbuf was zero-initialized")
            .fill([value; LOC_U8_CHECKPOINT_LANES]);
    }

    #[cfg(test)]
    pub(crate) fn reset_for_test(&mut self, words_per_column: usize) -> Option<()> {
        self.reinitialize(words_per_column)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LocU8CheckpointGatherInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub minimum_score: i64,
    pub monotone: bool,
    pub enable8: bool,
    pub checkpoint_min_len: usize,
    pub checkpoint_period_pow2: usize,
    pub triangular: bool,
    pub debug: bool,
}

impl<'a> LocU8CheckpointGatherInput<'a> {
    pub const fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        minimum_score: i64,
        checkpoint_min_len: usize,
        checkpoint_period_pow2: usize,
        triangular: bool,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            minimum_score,
            monotone: false,
            enable8: true,
            checkpoint_min_len,
            checkpoint_period_pow2,
            triangular,
            debug: false,
        }
    }
}

pub type LocU8CheckpointQuad = CheckpointQuad;
pub type LocU8Checkpointer = DpCheckpointer;

impl DpCheckpointer {
    fn commit_local_u8_column(
        &mut self,
        do_triangle: bool,
        column_index: usize,
        column_vectors: &[LocU8Vector],
    ) {
        assert!(self.is_initialized());
        assert!(self.is_8_bit);
        assert!(self.local);
        assert!(column_index < self.column_count);
        assert_eq!(column_vectors.len(), loc_u8_words_per_column(self));
        self.low_column = self.low_column.min(column_index);
        self.high_column = self.high_column.max(column_index);
        if do_triangle {
            self.commit_loc_u8_triangle(column_index, column_vectors);
        } else {
            self.commit_loc_u8_square(column_index, column_vectors);
        }
        if self.debug {
            let words_per_column = loc_u8_words_per_column(self);
            let offset = column_index * words_per_column;
            copy_loc_u8_blocks(
                &mut self.debug_columns[offset..offset + words_per_column],
                column_vectors,
            );
        }
    }

    fn commit_loc_u8_triangle(&mut self, column_index: usize, column_vectors: &[LocU8Vector]) {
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
                    let vector_offset = ((row_remainder as usize) << 6) + row_quotient;
                    let destination = diagonal_row_offset + row as usize;
                    let quad = if diagonal == 0 {
                        &mut self.diagonal_1[destination]
                    } else {
                        &mut self.diagonal_2[destination]
                    };
                    quad.scores[0] =
                        i16::from(column_byte(column_vectors, LOC_U8_MATRIX_H, vector_offset));
                    quad.scores[1] =
                        i16::from(column_byte(column_vectors, LOC_U8_MATRIX_E, vector_offset));
                    quad.scores[2] =
                        i16::from(column_byte(column_vectors, LOC_U8_MATRIX_F, vector_offset));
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

    fn commit_loc_u8_square(&mut self, column_index: usize, column_vectors: &[LocU8Vector]) {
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
                self.commit_map.push((row_remainder << 6) + row_quotient);
                checkpoint_row += self.period;
                row_remainder += self.period;
            }
        }

        let mut row_offset = 0usize;
        for &vector_offset in &self.commit_map {
            let destination = &mut self.rows[row_offset + column_index];
            destination.scores[0] =
                i16::from(column_byte(column_vectors, LOC_U8_MATRIX_H, vector_offset));
            destination.scores[2] =
                i16::from(column_byte(column_vectors, LOC_U8_MATRIX_F, vector_offset));
            row_offset += self.column_count;
        }

        if (column_index & self.low_mask) == self.low_mask {
            let words_per_column = loc_u8_words_per_column(self);
            let offset = (column_index >> self.period_pow2) * words_per_column;
            copy_loc_u8_blocks(
                &mut self.columns[offset..offset + words_per_column],
                column_vectors,
            );
        }
    }
}

fn loc_u8_words_per_column(checkpointer: &DpCheckpointer) -> usize {
    checkpointer.vector_iterations * LOC_U8_CHECKPOINT_COLUMN_STRIDE
}

fn copy_loc_u8_blocks(
    destination: &mut [crate::bowtie2_dp_checkpointer::CheckpointSimdBlock],
    source: &[LocU8Vector],
) {
    assert_eq!(destination.len(), source.len());
    for (destination, source) in destination.iter_mut().zip(source) {
        destination.as_u8_mut().copy_from_slice(source);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8CheckpointGatherAlignment {
    pub profile: LocalSseU8QueryProfileData,
    pub checkpointer: LocU8Checkpointer,
    pub metrics: LocU8DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub i16_fallback_required: bool,
    pub gathered_candidates: Vec<LocU8Candidate>,
    pub sorted_candidates: Vec<LocU8Candidate>,
    pub final_left_column: Vec<LocU8Vector>,
    pub final_right_column: Vec<LocU8Vector>,
}

/// Compatibility gather result used by the standalone/full-state oracles.
/// The production worker path returns `LocU8CheckpointGatherProductionOutput`
/// instead, so its orientation-specific query profile remains in the worker's
/// C++ `SSEData` analogue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8CheckpointGatherOutput {
    pub profile: LocalSseU8QueryProfileData,
    pub checkpointer: LocU8Checkpointer,
    pub metrics: LocU8DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub i16_fallback_required: bool,
    pub gathered_candidates: Vec<LocU8Candidate>,
    pub sorted_candidates: Vec<LocU8Candidate>,
}

/// Worker-owned production result. The reusable query profile and two-column
/// workspace remain in their orientation-specific worker slots. Production
/// leaves `gathered_candidates` empty and moves the canonical candidate
/// allocation into `sorted_candidates` after sorting it in place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8CheckpointGatherProductionOutput {
    pub checkpointer: LocU8Checkpointer,
    pub metrics: LocU8DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub i16_fallback_required: bool,
    pub gathered_candidates: Vec<LocU8Candidate>,
    pub sorted_candidates: Vec<LocU8Candidate>,
}

struct LocU8CheckpointGatherCoreOutput {
    output: LocU8CheckpointGatherProductionOutput,
    final_columns: Option<(Vec<LocU8Vector>, Vec<LocU8Vector>)>,
}

impl LocU8CheckpointGatherCoreOutput {
    fn into_full_state(
        self,
        profile: LocalSseU8QueryProfileData,
    ) -> LocU8CheckpointGatherAlignment {
        let (final_left_column, final_right_column) = self
            .final_columns
            .expect("full-state Local/U8 gather requested final vecbuf snapshots");
        LocU8CheckpointGatherAlignment {
            profile,
            checkpointer: self.output.checkpointer,
            metrics: self.output.metrics,
            flag: self.output.flag,
            best_score: self.output.best_score,
            aligned: self.output.aligned,
            sse8_succeeded: self.output.sse8_succeeded,
            i16_fallback_required: self.output.i16_fallback_required,
            gathered_candidates: self.output.gathered_candidates,
            sorted_candidates: self.output.sorted_candidates,
            final_left_column,
            final_right_column,
        }
    }

    fn into_compatibility_output(
        self,
        profile: LocalSseU8QueryProfileData,
    ) -> LocU8CheckpointGatherOutput {
        LocU8CheckpointGatherOutput {
            profile,
            checkpointer: self.output.checkpointer,
            metrics: self.output.metrics,
            flag: self.output.flag,
            best_score: self.output.best_score,
            aligned: self.output.aligned,
            sse8_succeeded: self.output.sse8_succeeded,
            i16_fallback_required: self.output.i16_fallback_required,
            gathered_candidates: self.output.gathered_candidates,
            sorted_candidates: self.output.sorted_candidates,
        }
    }
}

pub fn local_sse_u8_checkpoint_gather_selected(input: LocU8CheckpointGatherInput<'_>) -> bool {
    let row_count = input.read_profile.dp_rows();
    !input.monotone
        && input.enable8
        && !input.read_profile.read_sse16
        && row_count >= input.checkpoint_min_len
        && row_count > 0
        && !input.reference_masks.is_empty()
        && input.minimum_score >= 0
        && input.checkpoint_period_pow2 > 0
        && input.checkpoint_period_pow2 < 32
        && input
            .reference_masks
            .iter()
            .all(|mask| *mask > 0 && usize::from(*mask) < FIRST_SET_5.len())
}

pub fn align_gather_local_sse_u8_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
) -> Option<LocU8CheckpointGatherAlignment> {
    if !local_sse_u8_checkpoint_gather_selected(input) {
        return None;
    }
    let profile =
        build_local_sse_u8_query_profile_data(input.read_profile, input.orientation, scoring)?;
    let mut workspace = LocU8CheckpointVecbufWorkspace::default();
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_local_sse_u8_checkpoint_core(
        input,
        scoring,
        &profile,
        &mut workspace,
        LocU8Checkpointer::default(),
        &mut candidate_scratch,
        Vec::new(),
        true,
    )
    .map(|result| result.into_full_state(profile))
}

pub fn align_gather_local_sse_u8_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
) -> Option<LocU8CheckpointGatherAlignment> {
    let profile_snapshot = profile.clone();
    let mut workspace = LocU8CheckpointVecbufWorkspace::default();
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_local_sse_u8_checkpoint_core(
        input,
        scoring,
        profile,
        &mut workspace,
        LocU8Checkpointer::default(),
        &mut candidate_scratch,
        Vec::new(),
        true,
    )
    .map(|result| result.into_full_state(profile_snapshot))
}

/// Worker-owned production path. Unlike the standalone/full-state API, this
/// does not persist duplicate snapshots of the two active vecbuf columns.
pub fn align_gather_local_sse_u8_checkpoint_with_profile_and_workspace<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    workspace: &mut LocU8CheckpointVecbufWorkspace,
) -> Option<LocU8CheckpointGatherOutput> {
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_local_sse_u8_checkpoint_core(
        input,
        scoring,
        profile,
        workspace,
        LocU8Checkpointer::default(),
        &mut candidate_scratch,
        Vec::new(),
        false,
    )
    .map(|result| result.into_compatibility_output(profile.clone()))
}

/// Compatibility API with a reusable concrete checkpointer owner.
pub fn align_gather_local_sse_u8_checkpoint_with_profile_workspace_and_checkpointer<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    workspace: &mut LocU8CheckpointVecbufWorkspace,
    checkpointer: LocU8Checkpointer,
) -> Option<LocU8CheckpointGatherOutput> {
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_gather_local_sse_u8_checkpoint_core(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        &mut candidate_scratch,
        Vec::new(),
        false,
    )
    .map(|result| result.into_compatibility_output(profile.clone()))
}

/// Worker-owned production path with the C++ `btdiag_` scratch and canonical
/// candidate allocation supplied by the caller and retained across problems.
/// The caller already owns the orientation-specific profile, so this output
/// deliberately does not own or clone it.
pub fn align_gather_local_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    workspace: &mut LocU8CheckpointVecbufWorkspace,
    checkpointer: LocU8Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    canonical_candidates: Vec<LocU8Candidate>,
) -> Option<LocU8CheckpointGatherProductionOutput> {
    align_gather_local_sse_u8_checkpoint_core(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        candidate_scratch,
        canonical_candidates,
        false,
    )
    .map(|result| result.output)
}

fn align_gather_local_sse_u8_checkpoint_core<S: GenomeHitScoring + ?Sized>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    workspace: &mut LocU8CheckpointVecbufWorkspace,
    mut checkpointer: LocU8Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    mut canonical_candidates: Vec<LocU8Candidate>,
    capture_final_columns: bool,
) -> Option<LocU8CheckpointGatherCoreOutput> {
    let row_count = input.read_profile.dp_rows();
    let column_count = input.reference_masks.len();
    let iter = row_count.div_ceil(LOC_U8_CHECKPOINT_LANES);
    if iter == 0 || iter > profile.seglen() || profile.max_bonus == 0 {
        return None;
    }
    input
        .read_profile
        .query_profile_slices(input.orientation, DpQueryProfileMode::Local)?;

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

    let words_per_column = iter.checked_mul(LOC_U8_CHECKPOINT_ROW_STRIDE)?;
    #[cfg(not(target_arch = "x86_64"))]
    let zero = [0; LOC_U8_CHECKPOINT_LANES];
    workspace.reinitialize(words_per_column)?;
    checkpointer.init(
        row_count,
        column_count,
        input.checkpoint_period_pow2,
        (row_count as i64).wrapping_mul(scoring.match_bonus()),
        true,
        input.triangular,
        true,
        false,
    );
    candidate_scratch.reinitialize(column_count.checked_add(row_count)?.checked_sub(1)?);
    canonical_candidates.clear();

    #[cfg(target_arch = "x86_64")]
    return unsafe {
        align_gather_local_sse_u8_checkpoint_kernel_x86_64(
            input,
            scoring,
            profile,
            workspace,
            checkpointer,
            candidate_scratch,
            canonical_candidates,
            capture_final_columns,
            iter,
            words_per_column,
            reference_gap_open,
            reference_gap_extend,
            read_gap_open,
            read_gap_extend,
        )
    };

    #[cfg(not(target_arch = "x86_64"))]
    let (mut left, mut right) = workspace.columns_mut();
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut metrics = LocU8DenseMetrics::default();
        if !input.debug {
            metrics.dp = 1;
        }

        let mut off = usize::MAX;
        let mut lastoff;
        let mut vmax = zero;
        let mut leftmax = i64::MIN;
        let mut lazy_f_fixups = 0_u64;
        let mut bailed = false;
        let match_score = scoring.match_bonus();
        let bias = profile.bias as u8;

        for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
            std::mem::swap(&mut left, &mut right);
            let mut pv_e_left = LOC_U8_MATRIX_E;
            let mut pv_e_right = LOC_U8_MATRIX_E;
            let mut pv_f_right = LOC_U8_MATRIX_F;
            let mut pv_h_left = LOC_U8_MATRIX_H;
            let mut pv_h_right = LOC_U8_MATRIX_H;

            let reference_character = first_set_5(reference_mask)?;
            lastoff = off;
            off = reference_character.checked_mul(iter)?.checked_mul(2)?;

            let mut vh = left[pv_h_left + words_per_column - LOC_U8_CHECKPOINT_ROW_STRIDE];
            let mut vf = zero;
            right[pv_f_right] = vf;
            pv_f_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            vh = shift_left_one_byte(vh);

            let mut ve = left[pv_e_left];
            let mut vhd = left[pv_h_left];
            pv_e_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
            let mut profile_vector_index = off;
            let mut query_profile = raw_profile_vector(profile, profile_vector_index)?;
            let mut gap_barrier = raw_profile_vector(profile, profile_vector_index + 1)?;

            vh = saturating_add_vector(vh, query_profile);
            vh = saturating_sub_scalar(vh, bias);

            let mut vhdtmp = vhd;
            vhd = saturating_sub_scalar(vhd, read_gap_open);
            vhd = saturating_sub_vector(vhd, gap_barrier);
            ve = saturating_sub_scalar(ve, read_gap_extend);
            ve = max_vector(ve, vhd);

            vh = max_vector(vh, ve);
            vf = vh;
            let mut vcolmax = vh;
            right[pv_h_right] = vh;
            vh = vhdtmp;
            pv_h_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            pv_h_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
            right[pv_e_right] = ve;
            pv_e_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            vf = saturating_sub_scalar(vf, reference_gap_open);
            profile_vector_index += 2;

            for _segment in 1..iter {
                ve = left[pv_e_left];
                vhd = left[pv_h_left];
                pv_e_left += LOC_U8_CHECKPOINT_ROW_STRIDE;

                gap_barrier = raw_profile_vector(profile, profile_vector_index + 1)?;
                vf = saturating_sub_vector(vf, gap_barrier);
                right[pv_f_right] = vf;
                pv_f_right += LOC_U8_CHECKPOINT_ROW_STRIDE;

                query_profile = raw_profile_vector(profile, profile_vector_index)?;
                vh = saturating_add_vector(vh, query_profile);
                vh = saturating_sub_scalar(vh, bias);
                vh = max_vector(vh, vf);

                vhdtmp = vhd;
                vhd = saturating_sub_scalar(vhd, read_gap_open);
                vhd = saturating_sub_vector(vhd, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vhd);

                vh = max_vector(vh, ve);
                let mut vtmp = vh;
                vcolmax = max_vector(vcolmax, vh);
                right[pv_h_right] = vh;
                vh = vhdtmp;
                pv_h_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
                pv_h_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
                right[pv_e_right] = ve;
                pv_e_right += LOC_U8_CHECKPOINT_ROW_STRIDE;

                vtmp = saturating_sub_scalar(vtmp, reference_gap_open);
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = max_vector(vf, vtmp);
                profile_vector_index += 2;
            }

            pv_f_right -= words_per_column;
            let mut vtmp = right[pv_f_right];
            pv_h_right -= words_per_column;
            vh = right[pv_h_right];
            profile_vector_index = off + 1;
            gap_barrier = raw_profile_vector(profile, profile_vector_index)?;

            vf = shift_left_one_byte(vf);
            vf = saturating_sub_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);
            vtmp = compare_equal_vector(saturating_sub_vector(vf, vtmp), zero);
            let mut all_equal = movemask_epi8(vtmp) == 0xffff;
            let mut segment = 0usize;

            while !all_equal {
                right[pv_f_right] = vf;
                pv_f_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
                vh = max_vector(vh, vf);
                right[pv_h_right] = vh;
                pv_h_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
                vcolmax = max_vector(vcolmax, vh);
                profile_vector_index += 2;

                segment += 1;
                if segment == iter {
                    pv_f_right -= words_per_column;
                    vtmp = right[pv_f_right];
                    pv_h_right -= words_per_column;
                    vh = right[pv_h_right];
                    profile_vector_index = off + 1;
                    segment = 0;
                    vf = shift_left_one_byte(vf);
                } else {
                    vtmp = right[pv_f_right];
                    vh = right[pv_h_right];
                }

                gap_barrier = raw_profile_vector(profile, profile_vector_index)?;
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_sub_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                vtmp = compare_equal_vector(saturating_sub_vector(vf, vtmp), zero);
                all_equal = movemask_epi8(vtmp) == 0xffff;
                lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
            }

            if !input.debug && leftmax >= input.minimum_score {
                gather_previous_column_candidates(
                    &left,
                    profile,
                    lastoff,
                    profile.bias,
                    row_count,
                    column - 1,
                    input.minimum_score,
                    candidate_scratch,
                )?;
            }

            checkpointer.commit_local_u8_column(input.triangular, column, &right);
            vmax = max_vector(vmax, vcolmax);

            let column_score = vector_max(vcolmax);
            if i32::from(column_score).wrapping_add(profile.bias) >= 255 {
                if !input.debug {
                    metrics.dp_saturated = 1;
                }
                canonical_candidates.clear();
                let final_columns = capture_final_columns.then(|| (left.to_vec(), right.to_vec()));
                return Some(LocU8CheckpointGatherCoreOutput {
                    output: LocU8CheckpointGatherProductionOutput {
                        checkpointer,
                        metrics,
                        flag: -2,
                        best_score: i64::MIN,
                        aligned: false,
                        sse8_succeeded: false,
                        i16_fallback_required: true,
                        gathered_candidates: Vec::new(),
                        sorted_candidates: canonical_candidates,
                    },
                    final_columns,
                });
            }

            if i64::from(column_score) < input.minimum_score {
                let columns_left = column_count - column - 1;
                if i64::from(column_score)
                    .wrapping_add((columns_left as i64).wrapping_mul(match_score))
                    < input.minimum_score
                {
                    bailed = true;
                    break;
                }
            }
            leftmax = i64::from(column_score);
        }

        lastoff = off;
        if !input.debug && !bailed && leftmax >= input.minimum_score {
            gather_previous_column_candidates(
                &right,
                profile,
                lastoff,
                profile.bias,
                row_count,
                column_count - 1,
                input.minimum_score,
                candidate_scratch,
            )?;
        }

        if !input.debug {
            let inner = column_count.checked_mul(iter)?;
            metrics.columns = column_count as u64;
            metrics.cells = inner.checked_mul(LOC_U8_CHECKPOINT_LANES)? as u64;
            metrics.inner = inner as u64;
            metrics.lazy_f_fixups = lazy_f_fixups;
        }

        let score = i64::from(vector_max(vmax));
        let (flag, best_score) = if i32::try_from(score)
            .ok()
            .unwrap_or(i32::MAX)
            .wrapping_add(profile.bias)
            >= 255
        {
            if !input.debug {
                metrics.dp_saturated = 1;
            }
            (-2, i64::MIN)
        } else if score == 0 || score < input.minimum_score {
            if !input.debug {
                metrics.dp_failed = 1;
            }
            (-1, score)
        } else {
            if !input.debug {
                metrics.dp_succeeded = 1;
            }
            (0, score)
        };

        if !input.debug && flag == 0 {
            candidate_scratch.dump_into(&mut canonical_candidates);
        } else {
            canonical_candidates.clear();
        }
        let aligned = flag == 0 && !canonical_candidates.is_empty();
        let (gathered_candidates, sorted_candidates) =
            finalize_candidates(canonical_candidates, capture_final_columns);

        let final_columns = capture_final_columns.then(|| (left.to_vec(), right.to_vec()));
        Some(LocU8CheckpointGatherCoreOutput {
            output: LocU8CheckpointGatherProductionOutput {
                checkpointer,
                metrics,
                flag,
                best_score,
                aligned,
                sse8_succeeded: flag == 0,
                i16_fallback_required: flag == -2,
                gathered_candidates,
                sorted_candidates,
            },
            final_columns,
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn align_gather_local_sse_u8_checkpoint_kernel_x86_64<S: GenomeHitScoring + ?Sized>(
    input: LocU8CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    workspace: &mut LocU8CheckpointVecbufWorkspace,
    mut checkpointer: LocU8Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    mut canonical_candidates: Vec<LocU8Candidate>,
    capture_final_columns: bool,
    iter: usize,
    words_per_column: usize,
    reference_gap_open: u8,
    reference_gap_extend: u8,
    read_gap_open: u8,
    read_gap_extend: u8,
) -> Option<LocU8CheckpointGatherCoreOutput> {
    use core::arch::x86_64::*;

    let broadcast_u8 = |value: u8| {
        let duplicated = i32::from(u16::from(value) | (u16::from(value) << 8));
        let vector = _mm_insert_epi16::<0>(_mm_setzero_si128(), duplicated);
        let vector = _mm_shufflelo_epi16::<0>(vector);
        _mm_shuffle_epi32::<0>(vector)
    };
    let reference_gap_open = broadcast_u8(reference_gap_open);
    let reference_gap_extend = broadcast_u8(reference_gap_extend);
    let read_gap_open = broadcast_u8(read_gap_open);
    let read_gap_extend = broadcast_u8(read_gap_extend);
    let bias = broadcast_u8(profile.bias as u8);
    let bias_minus_one = broadcast_u8(profile.bias.wrapping_sub(1) as u8);
    let zero = _mm_xor_si128(_mm_setzero_si128(), _mm_setzero_si128());

    let load_profile = |vector_index: usize| {
        let bytes = profile.initialized_prefix_bytes();
        let start = vector_index.checked_mul(LOC_U8_CHECKPOINT_LANES)?;
        let vector = bytes.get(start..start.checked_add(LOC_U8_CHECKPOINT_LANES)?)?;
        Some(unsafe { _mm_load_si128(vector.as_ptr().cast::<__m128i>()) })
    };
    let load_vector = |column: &[LocU8Vector], index: usize| unsafe {
        _mm_load_si128(column.as_ptr().add(index).cast::<__m128i>())
    };
    let store_vector = |column: &mut [LocU8Vector], index: usize, value: __m128i| unsafe {
        _mm_store_si128(column.as_mut_ptr().add(index).cast::<__m128i>(), value);
    };
    let reduce_max = |mut value: __m128i| {
        value = _mm_max_epu8(value, _mm_srli_si128::<8>(value));
        value = _mm_max_epu8(value, _mm_srli_si128::<4>(value));
        value = _mm_max_epu8(value, _mm_srli_si128::<2>(value));
        value = _mm_max_epu8(value, _mm_srli_si128::<1>(value));
        (_mm_extract_epi16::<0>(value) & 0x00ff) as u8
    };

    let (mut left, mut right) = workspace.columns_mut();
    let mut metrics = LocU8DenseMetrics::default();
    if !input.debug {
        metrics.dp = 1;
    }
    let mut off = usize::MAX;
    let mut lastoff;
    let mut vmax = zero;
    let mut leftmax = i64::MIN;
    let mut lazy_f_fixups = 0_u64;
    let mut bailed = false;
    let match_score = scoring.match_bonus();

    for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
        std::mem::swap(&mut left, &mut right);
        let reference_character = first_set_5(reference_mask)?;
        lastoff = off;
        off = reference_character.checked_mul(iter)?.checked_mul(2)?;

        let mut pv_e_left = LOC_U8_MATRIX_E;
        let mut pv_e_right = LOC_U8_MATRIX_E;
        let mut pv_f_right = LOC_U8_MATRIX_F;
        let mut pv_h_left = LOC_U8_MATRIX_H;
        let mut pv_h_right = LOC_U8_MATRIX_H;

        let mut vh = load_vector(
            left,
            pv_h_left + words_per_column - LOC_U8_CHECKPOINT_ROW_STRIDE,
        );
        let mut vf = zero;
        store_vector(right, pv_f_right, vf);
        pv_f_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
        vh = _mm_slli_si128::<1>(vh);

        let mut ve = load_vector(left, pv_e_left);
        let mut vhd = load_vector(left, pv_h_left);
        pv_e_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
        let mut profile_vector_index = off;
        let mut query_profile = load_profile(profile_vector_index)?;
        let mut gap_barrier = load_profile(profile_vector_index + 1)?;

        vh = _mm_adds_epu8(vh, query_profile);
        vh = _mm_subs_epu8(vh, bias);
        let mut vhdtmp = vhd;
        vhd = _mm_subs_epu8(vhd, read_gap_open);
        vhd = _mm_subs_epu8(vhd, gap_barrier);
        ve = _mm_subs_epu8(ve, read_gap_extend);
        ve = _mm_max_epu8(ve, vhd);
        vh = _mm_max_epu8(vh, ve);
        vf = vh;
        let mut vcolmax = vh;
        store_vector(right, pv_h_right, vh);
        vh = vhdtmp;
        pv_h_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
        pv_h_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
        store_vector(right, pv_e_right, ve);
        pv_e_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
        vf = _mm_subs_epu8(vf, reference_gap_open);
        profile_vector_index += 2;

        for _segment in 1..iter {
            ve = load_vector(left, pv_e_left);
            vhd = load_vector(left, pv_h_left);
            pv_e_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
            gap_barrier = load_profile(profile_vector_index + 1)?;
            vf = _mm_subs_epu8(vf, gap_barrier);
            store_vector(right, pv_f_right, vf);
            pv_f_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            query_profile = load_profile(profile_vector_index)?;
            vh = _mm_adds_epu8(vh, query_profile);
            vh = _mm_subs_epu8(vh, bias);
            vh = _mm_max_epu8(vh, vf);
            vhdtmp = vhd;
            vhd = _mm_subs_epu8(vhd, read_gap_open);
            vhd = _mm_subs_epu8(vhd, gap_barrier);
            ve = _mm_subs_epu8(ve, read_gap_extend);
            ve = _mm_max_epu8(ve, vhd);
            vh = _mm_max_epu8(vh, ve);
            let mut vtmp = vh;
            vcolmax = _mm_max_epu8(vcolmax, vh);
            store_vector(right, pv_h_right, vh);
            vh = vhdtmp;
            pv_h_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            pv_h_left += LOC_U8_CHECKPOINT_ROW_STRIDE;
            store_vector(right, pv_e_right, ve);
            pv_e_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            vtmp = _mm_subs_epu8(vtmp, reference_gap_open);
            vf = _mm_subs_epu8(vf, reference_gap_extend);
            vf = _mm_max_epu8(vf, vtmp);
            profile_vector_index += 2;
        }

        pv_f_right -= words_per_column;
        let mut vtmp = load_vector(right, pv_f_right);
        pv_h_right -= words_per_column;
        vh = load_vector(right, pv_h_right);
        profile_vector_index = off + 1;
        gap_barrier = load_profile(profile_vector_index)?;
        vf = _mm_slli_si128::<1>(vf);
        vf = _mm_subs_epu8(vf, gap_barrier);
        vf = _mm_max_epu8(vtmp, vf);
        vtmp = _mm_subs_epu8(vf, vtmp);
        vtmp = _mm_cmpeq_epi8(vtmp, zero);
        let mut comparison_mask = _mm_movemask_epi8(vtmp);
        let mut segment = 0usize;

        while comparison_mask != 0xffff {
            store_vector(right, pv_f_right, vf);
            pv_f_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            vh = _mm_max_epu8(vh, vf);
            store_vector(right, pv_h_right, vh);
            pv_h_right += LOC_U8_CHECKPOINT_ROW_STRIDE;
            vcolmax = _mm_max_epu8(vcolmax, vh);
            profile_vector_index += 2;
            segment += 1;
            if segment == iter {
                pv_f_right -= words_per_column;
                vtmp = load_vector(right, pv_f_right);
                pv_h_right -= words_per_column;
                vh = load_vector(right, pv_h_right);
                profile_vector_index = off + 1;
                segment = 0;
                vf = _mm_slli_si128::<1>(vf);
            } else {
                vtmp = load_vector(right, pv_f_right);
                vh = load_vector(right, pv_h_right);
            }
            gap_barrier = load_profile(profile_vector_index)?;
            vf = _mm_subs_epu8(vf, reference_gap_extend);
            vf = _mm_subs_epu8(vf, gap_barrier);
            vf = _mm_max_epu8(vtmp, vf);
            vtmp = _mm_subs_epu8(vf, vtmp);
            vtmp = _mm_cmpeq_epi8(vtmp, zero);
            comparison_mask = _mm_movemask_epi8(vtmp);
            lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
        }

        if !input.debug && leftmax >= input.minimum_score {
            unsafe {
                gather_previous_column_candidates_x86_64(
                    left,
                    profile,
                    lastoff,
                    bias_minus_one,
                    row_count(input),
                    column - 1,
                    input.minimum_score,
                    candidate_scratch,
                )?
            };
        }
        checkpointer.commit_local_u8_column(input.triangular, column, right);
        vmax = _mm_max_epu8(vmax, vcolmax);
        let column_score = reduce_max(vcolmax);
        if i32::from(column_score).wrapping_add(profile.bias) >= 255 {
            if !input.debug {
                metrics.dp_saturated = 1;
            }
            canonical_candidates.clear();
            let final_columns = capture_final_columns.then(|| (left.to_vec(), right.to_vec()));
            return Some(LocU8CheckpointGatherCoreOutput {
                output: LocU8CheckpointGatherProductionOutput {
                    checkpointer,
                    metrics,
                    flag: -2,
                    best_score: i64::MIN,
                    aligned: false,
                    sse8_succeeded: false,
                    i16_fallback_required: true,
                    gathered_candidates: Vec::new(),
                    sorted_candidates: canonical_candidates,
                },
                final_columns,
            });
        }
        if i64::from(column_score) < input.minimum_score {
            let columns_left = input.reference_masks.len() - column - 1;
            if i64::from(column_score).wrapping_add((columns_left as i64).wrapping_mul(match_score))
                < input.minimum_score
            {
                bailed = true;
                break;
            }
        }
        leftmax = i64::from(column_score);
    }

    lastoff = off;
    if !input.debug && !bailed && leftmax >= input.minimum_score {
        unsafe {
            gather_previous_column_candidates_x86_64(
                right,
                profile,
                lastoff,
                bias_minus_one,
                row_count(input),
                input.reference_masks.len() - 1,
                input.minimum_score,
                candidate_scratch,
            )?
        };
    }
    if !input.debug {
        let inner = input.reference_masks.len().checked_mul(iter)?;
        metrics.columns = input.reference_masks.len() as u64;
        metrics.cells = inner.checked_mul(LOC_U8_CHECKPOINT_LANES)? as u64;
        metrics.inner = inner as u64;
        metrics.lazy_f_fixups = lazy_f_fixups;
    }
    let score = i64::from(reduce_max(vmax));
    let (flag, best_score) = if i32::try_from(score).ok().unwrap_or(i32::MAX) + profile.bias >= 255
    {
        if !input.debug {
            metrics.dp_saturated = 1;
        }
        (-2, i64::MIN)
    } else if score == 0 || score < input.minimum_score {
        if !input.debug {
            metrics.dp_failed = 1;
        }
        (-1, score)
    } else {
        if !input.debug {
            metrics.dp_succeeded = 1;
        }
        (0, score)
    };
    if !input.debug && flag == 0 {
        candidate_scratch.dump_into(&mut canonical_candidates);
    } else {
        canonical_candidates.clear();
    }
    let aligned = flag == 0 && !canonical_candidates.is_empty();
    let (gathered_candidates, sorted_candidates) =
        finalize_candidates(canonical_candidates, capture_final_columns);
    let final_columns = capture_final_columns.then(|| (left.to_vec(), right.to_vec()));
    Some(LocU8CheckpointGatherCoreOutput {
        output: LocU8CheckpointGatherProductionOutput {
            checkpointer,
            metrics,
            flag,
            best_score,
            aligned,
            sse8_succeeded: flag == 0,
            i16_fallback_required: flag == -2,
            gathered_candidates,
            sorted_candidates,
        },
        final_columns,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn gather_previous_column_candidates_x86_64(
    column_vectors: &[LocU8Vector],
    profile: &LocalSseU8QueryProfileData,
    profile_offset: usize,
    bias_minus_one: core::arch::x86_64::__m128i,
    row_count: usize,
    column: usize,
    minimum_score: i64,
    candidates: &mut DpCheckpointCandidateScratch,
) -> Option<()> {
    use core::arch::x86_64::*;
    let iter = row_count.div_ceil(LOC_U8_CHECKPOINT_LANES);
    for vector_row in 0..iter {
        let h = column_vectors[vector_row * LOC_U8_CHECKPOINT_ROW_STRIDE + LOC_U8_MATRIX_H];
        let start = (profile_offset + vector_row * 2).checked_mul(LOC_U8_CHECKPOINT_LANES)?;
        let bytes = profile.initialized_prefix_bytes();
        let query_profile = bytes.get(start..start.checked_add(LOC_U8_CHECKPOINT_LANES)?)?;
        let query_profile = unsafe { _mm_load_si128(query_profile.as_ptr().cast::<__m128i>()) };
        let candidate_mask = _mm_cmpgt_epi8(query_profile, bias_minus_one);
        if _mm_movemask_epi8(candidate_mask) != 0xffff {
            let candidate_mask: [u8; LOC_U8_CHECKPOINT_LANES] =
                unsafe { core::mem::transmute(candidate_mask) };
            for lane in 0..LOC_U8_CHECKPOINT_LANES {
                let row = vector_row + lane * iter;
                if row >= row_count {
                    break;
                }
                if candidate_mask[lane] > 0 && i64::from(h[lane]) >= minimum_score {
                    let from_bottom = row_count - row - 1;
                    candidates.add(
                        from_bottom + column,
                        LocU8Candidate {
                            row,
                            column,
                            score: i64::from(h[lane]),
                            fate: 0,
                        },
                    );
                }
            }
        }
    }
    Some(())
}

#[cfg(target_arch = "x86_64")]
fn row_count(input: LocU8CheckpointGatherInput<'_>) -> usize {
    input.read_profile.dp_rows()
}

fn finalize_candidates(
    mut gathered_candidates: Vec<LocU8Candidate>,
    retain_gathered_snapshot: bool,
) -> (Vec<LocU8Candidate>, Vec<LocU8Candidate>) {
    if retain_gathered_snapshot {
        let mut sorted_candidates = gathered_candidates.clone();
        sort_candidates_cpp(&mut sorted_candidates);
        (gathered_candidates, sorted_candidates)
    } else {
        sort_candidates_cpp(&mut gathered_candidates);
        (Vec::new(), gathered_candidates)
    }
}

#[cfg(test)]
mod production_ownership_tests {
    use super::{
        LOC_U8_CHECKPOINT_LANES, LocU8Candidate, LocU8CheckpointGatherProductionOutput,
        LocU8CheckpointVecbufWorkspace, LocU8Checkpointer, finalize_candidates,
    };
    use crate::bowtie2_dp_loc_u8::LocU8DenseMetrics;

    #[test]
    fn production_output_contains_only_worker_results() {
        let output = LocU8CheckpointGatherProductionOutput {
            checkpointer: LocU8Checkpointer::default(),
            metrics: LocU8DenseMetrics::default(),
            flag: -2,
            best_score: i64::MIN,
            aligned: false,
            sse8_succeeded: false,
            i16_fallback_required: true,
            gathered_candidates: Vec::new(),
            sorted_candidates: Vec::new(),
        };

        assert_eq!(output.flag, -2);
        assert!(output.i16_fallback_required);
        assert!(!output.sse8_succeeded);
    }

    #[test]
    fn production_candidate_finalization_sorts_the_gathered_allocation_in_place() {
        let candidates = vec![
            LocU8Candidate::new(3, 4, 20),
            LocU8Candidate::new(5, 2, 30),
            LocU8Candidate::new(7, 1, 20),
        ];
        let address = candidates.as_ptr();
        let length = candidates.len();
        let capacity = candidates.capacity();

        let (gathered_candidates, sorted_candidates) = finalize_candidates(candidates, false);

        assert!(gathered_candidates.is_empty());
        assert_eq!(gathered_candidates.capacity(), 0);
        assert_eq!(sorted_candidates.as_ptr(), address);
        assert_eq!(sorted_candidates.len(), length);
        assert_eq!(sorted_candidates.capacity(), capacity);
        assert_eq!(sorted_candidates[0], LocU8Candidate::new(5, 2, 30));
        assert_eq!(sorted_candidates[1], LocU8Candidate::new(7, 1, 20));
        assert_eq!(sorted_candidates[2], LocU8Candidate::new(3, 4, 20));
    }

    #[test]
    fn checkpoint_vecbuf_matches_cpp_resize_zero_and_alignment_lifecycle() {
        let mut workspace = LocU8CheckpointVecbufWorkspace::new();
        workspace.reset_for_test(28).expect("large workspace");
        let pointer = workspace.allocation_address();
        let capacity = workspace.allocation_capacity();
        assert_eq!(pointer & 0xf, 0);
        assert_eq!(capacity, 64);

        workspace.poison_active(0x5a);
        workspace.reset_for_test(12).expect("small workspace");
        assert_eq!(workspace.allocation_address(), pointer);
        assert_eq!(workspace.allocation_capacity(), capacity);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; LOC_U8_CHECKPOINT_LANES])
        );

        workspace
            .reset_for_test(capacity / 2 + 1)
            .expect("over-capacity workspace");
        assert_ne!(workspace.allocation_address(), pointer);
        assert_eq!(workspace.allocation_capacity(), capacity * 2 + 1);
        assert_eq!(workspace.allocation_address() & 0xf, 0);
        assert!(
            workspace
                .active_vectors()
                .iter()
                .all(|vector| *vector == [0; LOC_U8_CHECKPOINT_LANES])
        );
    }
}

fn gather_previous_column_candidates(
    column_vectors: &[LocU8Vector],
    profile: &LocalSseU8QueryProfileData,
    profile_offset: usize,
    bias: i32,
    row_count: usize,
    column: usize,
    minimum_score: i64,
    candidates: &mut DpCheckpointCandidateScratch,
) -> Option<()> {
    let iter = row_count.div_ceil(LOC_U8_CHECKPOINT_LANES);
    let bias_minus_one = bias.wrapping_sub(1) as u8;
    for vector_row in 0..iter {
        let h = column_vectors[vector_row * LOC_U8_CHECKPOINT_ROW_STRIDE + LOC_U8_MATRIX_H];
        let query_profile = raw_profile_vector(profile, profile_offset + vector_row * 2)?;
        let candidate_mask = compare_greater_i8_vector(query_profile, bias_minus_one);
        if movemask_epi8(candidate_mask) != 0xffff {
            for lane in 0..LOC_U8_CHECKPOINT_LANES {
                let row = vector_row + lane * iter;
                if row >= row_count {
                    break;
                }
                if candidate_mask[lane] > 0 && i64::from(h[lane]) >= minimum_score {
                    let from_bottom = row_count - row - 1;
                    candidates.add(
                        from_bottom + column,
                        LocU8Candidate {
                            row,
                            column,
                            score: i64::from(h[lane]),
                            fate: 0,
                        },
                    );
                }
            }
        }
    }
    Some(())
}

pub fn sort_candidates_cpp(candidates: &mut [LocU8Candidate]) {
    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| right.row.cmp(&left.row))
            .then_with(|| right.column.cmp(&left.column))
    });
}

fn raw_profile_vector(
    profile: &LocalSseU8QueryProfileData,
    vector_index: usize,
) -> Option<LocU8Vector> {
    let start = vector_index.checked_mul(LOC_U8_CHECKPOINT_LANES)?;
    profile
        .initialized_prefix_bytes()
        .get(start..start.checked_add(LOC_U8_CHECKPOINT_LANES)?)?
        .try_into()
        .ok()
}

fn first_set_5(reference_mask: u8) -> Option<usize> {
    usize::try_from(*FIRST_SET_5.get(reference_mask as usize)?).ok()
}

fn column_byte(column_vectors: &[LocU8Vector], raw_plane: usize, byte_offset: usize) -> u8 {
    let absolute_offset = raw_plane * LOC_U8_CHECKPOINT_LANES + byte_offset;
    column_vectors[absolute_offset / LOC_U8_CHECKPOINT_LANES]
        [absolute_offset % LOC_U8_CHECKPOINT_LANES]
}

fn saturating_add_vector(left: LocU8Vector, right: LocU8Vector) -> LocU8Vector {
    std::array::from_fn(|lane| left[lane].saturating_add(right[lane]))
}

fn saturating_sub_vector(left: LocU8Vector, right: LocU8Vector) -> LocU8Vector {
    std::array::from_fn(|lane| left[lane].saturating_sub(right[lane]))
}

fn saturating_sub_scalar(vector: LocU8Vector, scalar: u8) -> LocU8Vector {
    std::array::from_fn(|lane| vector[lane].saturating_sub(scalar))
}

fn max_vector(left: LocU8Vector, right: LocU8Vector) -> LocU8Vector {
    std::array::from_fn(|lane| left[lane].max(right[lane]))
}

fn shift_left_one_byte(vector: LocU8Vector) -> LocU8Vector {
    let mut shifted = [0; LOC_U8_CHECKPOINT_LANES];
    shifted[1..].copy_from_slice(&vector[..LOC_U8_CHECKPOINT_LANES - 1]);
    shifted
}

fn compare_equal_vector(left: LocU8Vector, right: LocU8Vector) -> LocU8Vector {
    std::array::from_fn(|lane| if left[lane] == right[lane] { 0xff } else { 0 })
}

fn compare_greater_i8_vector(left: LocU8Vector, right: u8) -> LocU8Vector {
    let right = right as i8;
    std::array::from_fn(|lane| if (left[lane] as i8) > right { 0xff } else { 0 })
}

fn movemask_epi8(vector: LocU8Vector) -> u32 {
    vector
        .into_iter()
        .enumerate()
        .fold(0_u32, |mask, (lane, byte)| {
            mask | (u32::from(byte & 0x80 != 0) << lane)
        })
}

fn vector_max(vector: LocU8Vector) -> u8 {
    vector.into_iter().max().unwrap_or(0)
}
