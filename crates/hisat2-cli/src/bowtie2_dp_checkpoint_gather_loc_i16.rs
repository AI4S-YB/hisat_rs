//! Pristine checkpoint Local/I16 production fill sequence.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_sw.cpp:545-585,697-700`: Local checkpoint I16 sequence.
//! - `aligner_swsse_loc_i16.cpp:295-966`: `alignGatherLoc16`.
//! - `aligner_swsse_loc_i16.cpp:967-1417`: prepass
//!   `alignNucleotidesLocalSseI16`.
//! - `sse_util.h:320-522`: `CpQuad` and `Checkpointer`.

use crate::bowtie2_dp::DpReadProfile;
use crate::bowtie2_dp_candidate::DpCheckpointCandidateScratch;
use crate::bowtie2_dp_checkpointer::{CheckpointQuad, CheckpointSimdBlock, DpCheckpointer};
use crate::bowtie2_dp_loc_i16::{
    LOC_I16_WORDS_PER_REGISTER, LocI16DenseAlignInput, LocI16DenseFillOnlyOutcome,
    LocI16DenseMatrix, LocalSseI16QueryProfileData,
    align_local_sse_i16_dense_non_checkpoint_with_profile_production,
    align_local_sse_i16_fill_only_with_profile_production, build_local_sse_i16_query_profile_data,
};
use crate::genome_hit::{GenomeHitScoring, Orientation};
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const LOC_I16_CHECKPOINT_LANES: usize = LOC_I16_WORDS_PER_REGISTER;
pub const LOC_I16_CHECKPOINT_COLUMN_STRIDE: usize = 4;

const LOC_I16_CHECKPOINT_PROFILE_SLACK_VECTORS: usize = 64;
const LOC_I16_CHECKPOINT_SCORE_OFFSET: i64 = 0x8000;
const LOC_I16_CHECKPOINT_E: usize = 0;
const LOC_I16_CHECKPOINT_F: usize = 1;
const LOC_I16_CHECKPOINT_H: usize = 2;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type LocI16Vector = [i16; LOC_I16_CHECKPOINT_LANES];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LocI16CheckpointVecbufWorkspace {
    vecbuf: SimdStorage,
}

impl LocI16CheckpointVecbufWorkspace {
    fn prepare(&mut self, vector_iterations: usize) -> Option<usize> {
        let vectors_per_column = vector_iterations.checked_mul(LOC_I16_CHECKPOINT_COLUMN_STRIDE)?;
        let active_vectors = vectors_per_column.checked_mul(2)?;
        self.vecbuf.resize_copy(active_vectors);
        self.vecbuf.zero_active();
        Some(vectors_per_column)
    }

    pub fn storage_ptr(&self) -> *const i16 {
        self.vecbuf.as_ptr().cast()
    }

    pub fn capacity_vectors(&self) -> usize {
        self.vecbuf.capacity()
    }

    pub fn active_vectors(&self) -> usize {
        self.vecbuf.len()
    }

    #[cfg(test)]
    pub(crate) fn reset_for_test(&mut self, vector_iterations: usize) -> Option<usize> {
        self.prepare(vector_iterations)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocI16CheckpointGatherInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub right_guard_mask: u8,
    pub minimum_score: i64,
    pub checkpoint_min_len: usize,
    pub checkpoint_period_pow2: usize,
    pub triangular_mini_fills: bool,
    pub monotone: bool,
}

impl<'a> LocI16CheckpointGatherInput<'a> {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        right_guard_mask: u8,
        minimum_score: i64,
        checkpoint_min_len: usize,
        checkpoint_period_pow2: usize,
        triangular_mini_fills: bool,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            right_guard_mask,
            minimum_score,
            checkpoint_min_len,
            checkpoint_period_pow2,
            triangular_mini_fills,
            monotone: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocI16CheckpointMetrics {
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

impl LocI16CheckpointMetrics {
    fn add(&mut self, other: Self) {
        self.dp = self.dp.wrapping_add(other.dp);
        self.dp_saturated = self.dp_saturated.wrapping_add(other.dp_saturated);
        self.dp_failed = self.dp_failed.wrapping_add(other.dp_failed);
        self.dp_succeeded = self.dp_succeeded.wrapping_add(other.dp_succeeded);
        self.columns = self.columns.wrapping_add(other.columns);
        self.cells = self.cells.wrapping_add(other.cells);
        self.inner = self.inner.wrapping_add(other.inner);
        self.lazy_f_fixups = self.lazy_f_fixups.wrapping_add(other.lazy_f_fixups);
        self.gathered_solutions = self
            .gathered_solutions
            .wrapping_add(other.gathered_solutions);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocI16CheckpointFillObservation {
    pub flag: i32,
    pub best_score: i64,
    pub column_stop: usize,
    pub last_solution_column: usize,
    pub lazy_f_fixups: u64,
}

pub type LocI16CheckpointCandidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

pub type LocI16CheckpointQuad = CheckpointQuad;
pub type LocI16Checkpointer = DpCheckpointer;

impl DpCheckpointer {
    pub fn debug_cell_loc_i16(&self, row: usize, column: usize, raw_plane: usize) -> i64 {
        assert!(self.debug);
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(raw_plane < 3);
        let vector_index = column * self.loc_i16_words_per_column()
            + (row % self.vector_iterations) * LOC_I16_CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        local_score_from_word(self.debug_columns[vector_index].as_i16()[lane])
    }

    pub fn is_checkpointed_loc_i16(&self, row: usize, column: usize) -> bool {
        assert!(row < self.row_count);
        ((row + column) & self.low_mask) >= self.period - 2
    }

    pub fn score_triangle_loc_i16(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(logical_hef < 3);
        assert!(self.is_checkpointed_loc_i16(row, column));
        let diagonal_1 = ((row + column) & self.low_mask) == self.period - 2;
        let diagonal_pair = (row + column) >> self.period_pow2;
        let index = diagonal_pair * self.row_count + row;
        let score = if diagonal_1 {
            self.diagonal_1[index].scores[logical_hef]
        } else {
            self.diagonal_2[index].scores[logical_hef]
        };
        checkpoint_score_to_i64(score)
    }

    pub fn score_square_loc_i16(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(logical_hef < 3);
        if (row & self.low_mask) == self.low_mask && logical_hef != 1 {
            let index = (row >> self.period_pow2) * self.column_count + column;
            return checkpoint_score_to_i64(self.rows[index].scores[logical_hef]);
        }

        let raw_plane = match logical_hef {
            0 => LOC_I16_CHECKPOINT_H,
            1 => LOC_I16_CHECKPOINT_E,
            2 => LOC_I16_CHECKPOINT_F,
            _ => unreachable!(),
        };
        assert_eq!(self.low_mask, column & self.low_mask);
        let vector_index = (column >> self.period_pow2) * self.loc_i16_words_per_column()
            + (row % self.vector_iterations) * LOC_I16_CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        local_score_from_word(self.columns[vector_index].as_i16()[lane])
    }

    fn loc_i16_words_per_column(&self) -> usize {
        self.vector_iterations * LOC_I16_CHECKPOINT_COLUMN_STRIDE
    }

    fn commit_column_loc_i16(
        &mut self,
        triangular: bool,
        column_index: usize,
        vectors: &[LocI16Vector],
    ) {
        assert!(column_index < self.column_count);
        assert_eq!(vectors.len(), self.loc_i16_words_per_column());
        self.low_column = self.low_column.min(column_index);
        self.high_column = self.high_column.max(column_index);

        if triangular {
            self.commit_triangle_loc_i16(column_index, vectors);
        } else {
            self.commit_square_loc_i16(column_index, vectors);
        }

        if self.debug {
            let words_per_column = self.loc_i16_words_per_column();
            let offset = column_index * words_per_column;
            copy_i16_vectors_loc(
                &mut self.debug_columns[offset..offset + words_per_column],
                vectors,
            );
        }
    }

    fn commit_triangle_loc_i16(&mut self, column_index: usize, vectors: &[LocI16Vector]) {
        let column_remainder = column_index & self.low_mask;
        let mut row = -(column_remainder as i64) - 1;
        let mut row_remainder = row;
        let mut row_quotient = 0usize;
        let mut diagonal_row_offset = (column_index >> self.period_pow2) * self.row_count;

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
                    assert!(row_quotient < LOC_I16_CHECKPOINT_LANES);
                    let vector_offset = ((row_remainder as usize) << 5) + row_quotient;
                    let destination = diagonal_row_offset + row as usize;
                    let h_score = checkpoint_store_score(column_word(
                        vectors,
                        LOC_I16_CHECKPOINT_H,
                        vector_offset,
                    ));
                    let e_score = checkpoint_store_score(column_word(
                        vectors,
                        LOC_I16_CHECKPOINT_E,
                        vector_offset,
                    ));
                    let f_score = checkpoint_store_score(column_word(
                        vectors,
                        LOC_I16_CHECKPOINT_F,
                        vector_offset,
                    ));
                    let quad = if diagonal == 0 {
                        &mut self.diagonal_1[destination]
                    } else {
                        &mut self.diagonal_2[destination]
                    };
                    quad.scores[0] = h_score;
                    quad.scores[1] = e_score;
                    quad.scores[2] = f_score;
                } else if row >= 0 && row as usize >= self.row_count {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
            diagonal_row_offset += self.row_count;
        }
    }

    fn commit_square_loc_i16(&mut self, column_index: usize, vectors: &[LocI16Vector]) {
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
            let destination = &mut self.rows[row_offset + column_index];
            destination.scores[0] =
                checkpoint_store_score(column_word(vectors, LOC_I16_CHECKPOINT_H, vector_offset));
            destination.scores[2] =
                checkpoint_store_score(column_word(vectors, LOC_I16_CHECKPOINT_F, vector_offset));
            row_offset += self.column_count;
        }

        if (column_index & self.low_mask) == self.low_mask {
            assert!(column_index > 0);
            let words_per_column = self.loc_i16_words_per_column();
            let column_offset = (column_index >> self.period_pow2) * words_per_column;
            copy_i16_vectors_loc(
                &mut self.columns[column_offset..column_offset + words_per_column],
                vectors,
            );
        }
    }
}

fn copy_i16_vectors_loc(destination: &mut [CheckpointSimdBlock], source: &[LocI16Vector]) {
    assert_eq!(destination.len(), source.len());
    for (destination, source) in destination.iter_mut().zip(source) {
        *destination.as_i16_mut() = *source;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16CheckpointGather {
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub column_stop: usize,
    pub last_solution_column: usize,
    pub metrics: LocI16CheckpointMetrics,
    pub gather_order_candidates: Vec<LocI16CheckpointCandidate>,
    pub sorted_candidates: Vec<LocI16CheckpointCandidate>,
    pub checkpointer: LocI16Checkpointer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16CheckpointSequence {
    pub profile: LocalSseI16QueryProfileData,
    pub prepass: LocI16CheckpointFillObservation,
    pub gather: LocI16CheckpointGather,
    pub metrics: LocI16CheckpointMetrics,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub aligned: bool,
}

/// Worker production result for the pinned C++ Local/I16 checkpoint sequence.
/// The query profile and dense matrix remain owned by the worker `SSEData`
/// analogue and are therefore deliberately absent from this result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16CheckpointProductionSequence {
    pub prepass: LocI16CheckpointFillObservation,
    pub gather: LocI16CheckpointGather,
    pub metrics: LocI16CheckpointMetrics,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub aligned: bool,
}

pub fn align_local_sse_i16_checkpoint_sequence<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
) -> Option<LocI16CheckpointSequence> {
    let mut workspace = LocI16CheckpointVecbufWorkspace::default();
    align_local_sse_i16_checkpoint_sequence_with_workspace(input, scoring, &mut workspace)
}

pub fn align_local_sse_i16_checkpoint_sequence_with_workspace<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
) -> Option<LocI16CheckpointSequence> {
    align_local_sse_i16_checkpoint_sequence_impl(input, scoring, workspace, true)
}

/// Run the production checkpoint Local/I16 gather without retaining the
/// gather-order candidate snapshot used by differential observers.
pub fn align_local_sse_i16_checkpoint_sequence_production<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
) -> Option<LocI16CheckpointSequence> {
    let mut workspace = LocI16CheckpointVecbufWorkspace::default();
    align_local_sse_i16_checkpoint_sequence_with_workspace_production(
        input,
        scoring,
        &mut workspace,
    )
}

/// Workspace-reusing production variant of
/// [`align_local_sse_i16_checkpoint_sequence_production`].
pub fn align_local_sse_i16_checkpoint_sequence_with_workspace_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
) -> Option<LocI16CheckpointSequence> {
    align_local_sse_i16_checkpoint_sequence_impl(input, scoring, workspace, false)
}

/// Run the worker production sequence against the orientation-specific query
/// profile and dense matrix already owned by the aligner.
pub(crate) fn align_local_sse_i16_checkpoint_sequence_with_profile_matrix_and_workspace_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
) -> Option<LocI16CheckpointProductionSequence> {
    align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_and_checkpointer_production(
        input,
        scoring,
        profile,
        matrix,
        workspace,
        LocI16Checkpointer::default(),
    )
}

/// Run the worker production sequence with a reusable concrete checkpointer.
/// The moved checkpointer is reinitialized in place and returned in the
/// production sequence's gather output.
pub(crate) fn align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_and_checkpointer_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
    checkpointer: LocI16Checkpointer,
) -> Option<LocI16CheckpointProductionSequence> {
    let mut candidate_scratch = DpCheckpointCandidateScratch::default();
    align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_checkpointer_and_candidates_production(
        input,
        scoring,
        profile,
        matrix,
        workspace,
        checkpointer,
        &mut candidate_scratch,
        Vec::new(),
    )
}

/// Run the worker production sequence with the C++ `btdiag_` scratch and
/// canonical candidate allocation supplied by the caller.
pub(crate) fn align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_checkpointer_and_candidates_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
    checkpointer: LocI16Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    canonical_candidates: Vec<LocI16CheckpointCandidate>,
) -> Option<LocI16CheckpointProductionSequence> {
    if !local_sse_i16_checkpoint_selected(input) {
        return None;
    }

    let (prepass, mut metrics) =
        align_local_i16_fill_only_prepass(input, scoring, profile, matrix)?;
    let gather = align_gather_loc_i16(
        input,
        scoring,
        profile,
        workspace,
        checkpointer,
        candidate_scratch,
        canonical_candidates,
        false,
    )?;
    metrics.add(gather.metrics);

    Some(LocI16CheckpointProductionSequence {
        prepass,
        sse8_succeeded: false,
        sse16_succeeded: gather.flag == 0,
        aligned: gather.aligned,
        gather,
        metrics,
    })
}

fn align_local_sse_i16_checkpoint_sequence_impl<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
    retain_gather_order_snapshot: bool,
) -> Option<LocI16CheckpointSequence> {
    if !local_sse_i16_checkpoint_selected(input) {
        return None;
    }

    let profile =
        build_local_sse_i16_query_profile_data(input.read_profile, input.orientation, scoring)?;
    let (prepass, mut metrics) = if retain_gather_order_snapshot {
        let prepass = align_local_i16_prepass(input, scoring, &profile)?;
        let metrics = prepass_metrics(input, &prepass)?;
        (prepass, metrics)
    } else {
        let mut matrix =
            LocI16DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len())?;
        align_local_i16_fill_only_prepass(input, scoring, &profile, &mut matrix)?
    };
    let gather = align_gather_loc_i16(
        input,
        scoring,
        &profile,
        workspace,
        LocI16Checkpointer::default(),
        &mut DpCheckpointCandidateScratch::default(),
        Vec::new(),
        retain_gather_order_snapshot,
    )?;
    metrics.add(gather.metrics);

    Some(LocI16CheckpointSequence {
        profile,
        prepass,
        sse8_succeeded: false,
        sse16_succeeded: gather.flag == 0,
        aligned: gather.aligned,
        gather,
        metrics,
    })
}

pub fn local_sse_i16_checkpoint_selected(input: LocI16CheckpointGatherInput<'_>) -> bool {
    let row_count = input.read_profile.dp_rows();
    !input.monotone
        && row_count >= input.checkpoint_min_len
        && row_count > 0
        && !input.reference_masks.is_empty()
        && input.minimum_score > 0
        && input.minimum_score <= i64::from(i16::MAX)
        && input.checkpoint_period_pow2 > 0
        && input.checkpoint_period_pow2 < 32
        && input.right_guard_mask > 0
        && usize::from(input.right_guard_mask) < FIRST_SET_5.len()
        && input
            .reference_masks
            .iter()
            .all(|mask| *mask > 0 && usize::from(*mask) < FIRST_SET_5.len())
}

fn align_local_i16_prepass<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
) -> Option<LocI16CheckpointFillObservation> {
    if profile.max_bonus == 0 {
        return Some(LocI16CheckpointFillObservation {
            flag: -1,
            best_score: i64::MIN,
            column_stop: input.reference_masks.len(),
            last_solution_column: 0,
            lazy_f_fixups: 0,
        });
    }

    let row_count = input.read_profile.dp_rows();
    let dense = align_local_sse_i16_dense_non_checkpoint_with_profile_production(
        LocI16DenseAlignInput::new(
            input.read_profile,
            input.orientation,
            input.reference_masks,
            input.right_guard_mask,
            input.minimum_score,
            row_count.checked_add(1)?,
        ),
        scoring,
        profile,
    )?;

    Some(LocI16CheckpointFillObservation {
        flag: dense.flag,
        best_score: dense.best_score,
        column_stop: dense.column_stop,
        last_solution_column: dense.last_solution_column,
        lazy_f_fixups: dense.metrics.lazy_f_fixups,
    })
}

fn align_local_i16_fill_only_prepass<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
) -> Option<(LocI16CheckpointFillObservation, LocI16CheckpointMetrics)> {
    if profile.max_bonus == 0 {
        let prepass = LocI16CheckpointFillObservation {
            flag: -1,
            best_score: i64::MIN,
            column_stop: input.reference_masks.len(),
            last_solution_column: 0,
            lazy_f_fixups: 0,
        };
        let metrics = prepass_metrics(input, &prepass)?;
        return Some((prepass, metrics));
    }

    let row_count = input.read_profile.dp_rows();
    let fill = align_local_sse_i16_fill_only_with_profile_production(
        LocI16DenseAlignInput::new(
            input.read_profile,
            input.orientation,
            input.reference_masks,
            input.right_guard_mask,
            input.minimum_score,
            row_count.checked_add(1)?,
        ),
        scoring,
        profile,
        matrix,
    )?;
    Some((fill_observation(fill), checkpoint_metrics(fill.metrics)))
}

fn fill_observation(fill: LocI16DenseFillOnlyOutcome) -> LocI16CheckpointFillObservation {
    LocI16CheckpointFillObservation {
        flag: fill.flag,
        best_score: fill.best_score,
        column_stop: fill.column_stop,
        last_solution_column: fill.last_solution_column,
        lazy_f_fixups: fill.metrics.lazy_f_fixups,
    }
}

fn checkpoint_metrics(
    metrics: crate::bowtie2_dp_loc_i16::LocI16DenseMetrics,
) -> LocI16CheckpointMetrics {
    LocI16CheckpointMetrics {
        dp: metrics.dp,
        dp_saturated: metrics.dp_saturated,
        dp_failed: metrics.dp_failed,
        dp_succeeded: metrics.dp_succeeded,
        columns: metrics.columns,
        cells: metrics.cells,
        inner: metrics.inner,
        lazy_f_fixups: metrics.lazy_f_fixups,
        gathered_solutions: metrics.gathered_solutions,
    }
}

fn prepass_metrics(
    input: LocI16CheckpointGatherInput<'_>,
    prepass: &LocI16CheckpointFillObservation,
) -> Option<LocI16CheckpointMetrics> {
    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(LOC_I16_CHECKPOINT_LANES);
    let inner = input.reference_masks.len().checked_mul(iter)?;
    let mut metrics = LocI16CheckpointMetrics {
        dp: 1,
        columns: input.reference_masks.len() as u64,
        cells: inner.checked_mul(LOC_I16_CHECKPOINT_LANES)? as u64,
        inner: inner as u64,
        lazy_f_fixups: prepass.lazy_f_fixups,
        ..LocI16CheckpointMetrics::default()
    };
    match prepass.flag {
        -2 => metrics.dp_saturated = 1,
        -1 => metrics.dp_failed = 1,
        0 => metrics.dp_succeeded = 1,
        _ => return None,
    }
    Some(metrics)
}

fn align_gather_loc_i16<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
    mut checkpointer: LocI16Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    mut canonical_candidates: Vec<LocI16CheckpointCandidate>,
    retain_gather_order_snapshot: bool,
) -> Option<LocI16CheckpointGather> {
    let row_count = input.read_profile.dp_rows();
    let column_count = input.reference_masks.len();
    let iter = row_count.div_ceil(LOC_I16_CHECKPOINT_LANES);
    if iter == 0 || iter > profile.seglen() {
        return None;
    }

    let reference_gap_open = checked_i16_penalty(scoring.reference_gap_open())?;
    let reference_gap_extend = checked_i16_penalty(scoring.reference_gap_extend())?;
    let read_gap_open = checked_i16_penalty(scoring.read_gap_open())?;
    let read_gap_extend = checked_i16_penalty(scoring.read_gap_extend())?;
    if reference_gap_extend > reference_gap_open || read_gap_extend > read_gap_open {
        return None;
    }

    let vectors_per_column = workspace.prepare(iter)?;
    #[cfg(not(target_arch = "x86_64"))]
    let low = [i16::MIN; LOC_I16_CHECKPOINT_LANES];

    let perfect_score = scoring
        .match_bonus()
        .checked_mul(row_count as i64)
        .unwrap_or(i64::MAX);
    checkpointer.init(
        row_count,
        column_count,
        input.checkpoint_period_pow2,
        perfect_score,
        false,
        input.triangular_mini_fills,
        true,
        row_count < 1000,
    );

    candidate_scratch.reinitialize(column_count + row_count - 1);
    canonical_candidates.clear();

    #[cfg(target_arch = "x86_64")]
    return unsafe {
        align_gather_loc_i16_kernel_x86_64(
            input,
            scoring,
            profile,
            workspace,
            checkpointer,
            candidate_scratch,
            canonical_candidates,
            retain_gather_order_snapshot,
            iter,
            vectors_per_column,
            reference_gap_open,
            reference_gap_extend,
            read_gap_open,
            read_gap_extend,
        )
    };

    #[cfg(not(target_arch = "x86_64"))]
    let (mut left, mut right) = workspace
        .vecbuf
        .active_i16_mut()
        .expect("Local/I16 checkpoint vecbuf was zero-initialized")
        .split_at_mut(vectors_per_column);
    #[cfg(not(target_arch = "x86_64"))]
    for segment in 0..iter {
        right[vector_index(segment, LOC_I16_CHECKPOINT_E)] = low;
        right[vector_index(segment, LOC_I16_CHECKPOINT_H)] = low;
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut vmax = low;
        let mut last_profile_reference_character = 0usize;
        let mut have_last_profile = false;
        let mut leftmax = i64::MIN;
        let mut lazy_f_fixups = 0_u64;
        let mut column_stop = column_count;
        let mut last_solution_column = 0usize;
        let mut bailed = false;
        let match_score = scoring.match_bonus();

        for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
            std::mem::swap(&mut left, &mut right);
            let reference_character = first_set_5(reference_mask)?;
            let previous_reference_character = last_profile_reference_character;
            last_profile_reference_character = reference_character;
            let had_previous_profile = have_last_profile;
            have_last_profile = true;

            let mut vh = left[vector_index(iter - 1, LOC_I16_CHECKPOINT_H)];
            let mut vf = low;
            right[vector_index(0, LOC_I16_CHECKPOINT_F)] = vf;
            vh = shift_left_one_word(vh);
            vh[0] = i16::MIN;

            let mut ve = left[vector_index(0, LOC_I16_CHECKPOINT_E)];
            let mut vhd = left[vector_index(0, LOC_I16_CHECKPOINT_H)];
            let mut query_profile = profile_query_vector(profile, reference_character, iter, 0)?;
            let mut gap_barrier = profile_gap_vector(profile, reference_character, iter, 0)?;

            vh = saturating_add_vector(vh, query_profile);
            let mut vhdtmp = vhd;
            vhd = saturating_sub_scalar(vhd, read_gap_open);
            vhd = saturating_add_vector(vhd, gap_barrier);
            vhd = saturating_add_vector(vhd, gap_barrier);
            ve = saturating_sub_scalar(ve, read_gap_extend);
            ve = max_vector(ve, vhd);
            vh = max_vector(vh, ve);
            vf = vh;
            let mut vcolmax = vh;
            right[vector_index(0, LOC_I16_CHECKPOINT_H)] = vh;
            vh = vhdtmp;
            right[vector_index(0, LOC_I16_CHECKPOINT_E)] = ve;
            vf = saturating_sub_scalar(vf, reference_gap_open);

            for segment in 1..iter {
                ve = left[vector_index(segment, LOC_I16_CHECKPOINT_E)];
                vhd = left[vector_index(segment, LOC_I16_CHECKPOINT_H)];
                query_profile = profile_query_vector(profile, reference_character, iter, segment)?;
                gap_barrier = profile_gap_vector(profile, reference_character, iter, segment)?;

                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                right[vector_index(segment, LOC_I16_CHECKPOINT_F)] = vf;

                vh = saturating_add_vector(vh, query_profile);
                vh = max_vector(vh, vf);

                vhdtmp = vhd;
                vhd = saturating_sub_scalar(vhd, read_gap_open);
                vhd = saturating_add_vector(vhd, gap_barrier);
                vhd = saturating_add_vector(vhd, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vhd);

                vh = max_vector(vh, ve);
                let mut vtmp = vh;
                vcolmax = max_vector(vcolmax, vh);
                right[vector_index(segment, LOC_I16_CHECKPOINT_H)] = vh;
                vh = vhdtmp;
                right[vector_index(segment, LOC_I16_CHECKPOINT_E)] = ve;

                vtmp = saturating_sub_scalar(vtmp, reference_gap_open);
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = max_vector(vf, vtmp);
            }

            let mut segment = 0usize;
            let mut vtmp = right[vector_index(segment, LOC_I16_CHECKPOINT_F)];
            vh = right[vector_index(segment, LOC_I16_CHECKPOINT_H)];
            gap_barrier = profile_gap_vector(profile, reference_character, iter, segment)?;
            vf = shift_left_one_word(vf);
            vf[0] = i16::MIN;
            vf = saturating_add_vector(vf, gap_barrier);
            vf = saturating_add_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);
            let mut any_improvement = any_greater(vf, vtmp);

            while any_improvement {
                right[vector_index(segment, LOC_I16_CHECKPOINT_F)] = vf;
                vh = max_vector(vh, vf);
                right[vector_index(segment, LOC_I16_CHECKPOINT_H)] = vh;
                vcolmax = max_vector(vcolmax, vh);

                segment += 1;
                if segment == iter {
                    segment = 0;
                    vtmp = right[vector_index(segment, LOC_I16_CHECKPOINT_F)];
                    vh = right[vector_index(segment, LOC_I16_CHECKPOINT_H)];
                    gap_barrier = profile_gap_vector(profile, reference_character, iter, segment)?;
                    vf = shift_left_one_word(vf);
                    vf[0] = i16::MIN;
                } else {
                    vtmp = right[vector_index(segment, LOC_I16_CHECKPOINT_F)];
                    vh = right[vector_index(segment, LOC_I16_CHECKPOINT_H)];
                    gap_barrier = profile_gap_vector(profile, reference_character, iter, segment)?;
                }

                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                any_improvement = any_greater(vf, vtmp);
                lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
            }

            if leftmax >= input.minimum_score {
                assert!(column > 0);
                assert!(had_previous_profile);
                gather_previous_column_candidates(
                    row_count,
                    input.minimum_score,
                    column - 1,
                    previous_reference_character,
                    profile,
                    &left,
                    candidate_scratch,
                )?;
            }

            checkpointer.commit_column_loc_i16(input.triangular_mini_fills, column, &right);

            vmax = max_vector(vmax, vcolmax);
            let best_word = vector_max(vcolmax);
            let column_score = if best_word == i16::MIN {
                i64::MIN
            } else {
                local_score_from_word(best_word)
            };
            if column_score < input.minimum_score {
                let columns_left = column_count - column - 1;
                let remaining = (columns_left as i64).wrapping_mul(match_score);
                if column_score.max(0).wrapping_add(remaining) < input.minimum_score {
                    bailed = true;
                    column_stop = column + 1;
                    break;
                }
            } else {
                last_solution_column = column;
            }
            leftmax = column_score;
        }

        if !bailed && leftmax >= input.minimum_score {
            assert!(have_last_profile);
            gather_previous_column_candidates(
                row_count,
                input.minimum_score,
                column_count - 1,
                last_profile_reference_character,
                profile,
                &right,
                candidate_scratch,
            )?;
        }

        let best_word = vector_max(vmax);
        let mut metrics = LocI16CheckpointMetrics {
            dp: 1,
            columns: column_count as u64,
            inner: column_count.checked_mul(iter)? as u64,
            lazy_f_fixups,
            ..LocI16CheckpointMetrics::default()
        };
        metrics.cells = metrics.inner.checked_mul(LOC_I16_CHECKPOINT_LANES as u64)?;

        let (flag, best_score) = if best_word == i16::MIN {
            metrics.dp_failed = 1;
            (-1, i64::MIN)
        } else {
            let score = local_score_from_word(best_word);
            if score < input.minimum_score {
                metrics.dp_failed = 1;
                (-1, score)
            } else if best_word == i16::MAX {
                metrics.dp_saturated = 1;
                (-2, i64::MIN)
            } else {
                metrics.dp_succeeded = 1;
                (0, score)
            }
        };

        if flag == 0 {
            candidate_scratch.dump_into(&mut canonical_candidates);
        } else {
            canonical_candidates.clear();
        }
        let gather_order_candidates = if retain_gather_order_snapshot {
            canonical_candidates.clone()
        } else {
            Vec::new()
        };
        sort_candidates_like_cpp(&mut canonical_candidates);
        let aligned = best_score != i64::MIN
            && best_score >= input.minimum_score
            && !canonical_candidates.is_empty();

        Some(LocI16CheckpointGather {
            flag,
            best_score,
            aligned,
            column_stop,
            last_solution_column,
            metrics,
            gather_order_candidates,
            sorted_candidates: canonical_candidates,
            checkpointer,
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn align_gather_loc_i16_kernel_x86_64<S: GenomeHitScoring + ?Sized>(
    input: LocI16CheckpointGatherInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    workspace: &mut LocI16CheckpointVecbufWorkspace,
    mut checkpointer: LocI16Checkpointer,
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    mut canonical_candidates: Vec<LocI16CheckpointCandidate>,
    retain_gather_order_snapshot: bool,
    iter: usize,
    vectors_per_column: usize,
    reference_gap_open: i16,
    reference_gap_extend: i16,
    read_gap_open: i16,
    read_gap_extend: i16,
) -> Option<LocI16CheckpointGather> {
    use core::arch::x86_64::*;

    let broadcast_i16 = |value: i16| {
        let vector = _mm_insert_epi16::<0>(_mm_setzero_si128(), i32::from(value));
        let vector = _mm_shufflelo_epi16::<0>(vector);
        _mm_shuffle_epi32::<0>(vector)
    };
    let reference_gap_open = broadcast_i16(reference_gap_open);
    let reference_gap_extend = broadcast_i16(reference_gap_extend);
    let read_gap_open = broadcast_i16(read_gap_open);
    let read_gap_extend = broadcast_i16(read_gap_extend);
    let mut low = _mm_cmpeq_epi16(_mm_setzero_si128(), _mm_setzero_si128());
    low = _mm_slli_epi16::<15>(low);
    let low_first_lane = _mm_srli_si128::<14>(_mm_shuffle_epi32::<0>(low));

    let load_profile = |reference_character: usize, segment: usize, vector: usize| {
        let vector_index = profile_vector_index(reference_character, iter, segment, vector)?;
        let start = vector_index.checked_mul(LOC_I16_CHECKPOINT_LANES)?;
        let words = profile.initialized_profile_words();
        let lanes = words.get(start..start.checked_add(LOC_I16_CHECKPOINT_LANES)?)?;
        Some(unsafe { _mm_load_si128(lanes.as_ptr().cast::<__m128i>()) })
    };
    let load_vector = |column: &[LocI16Vector], index: usize| unsafe {
        _mm_load_si128(column.as_ptr().add(index).cast::<__m128i>())
    };
    let store_vector = |column: &mut [LocI16Vector], index: usize, value: __m128i| unsafe {
        _mm_store_si128(column.as_mut_ptr().add(index).cast::<__m128i>(), value);
    };
    let reduce_max = |mut value: __m128i| {
        value = _mm_max_epi16(value, _mm_srli_si128::<8>(value));
        value = _mm_max_epi16(value, _mm_srli_si128::<4>(value));
        value = _mm_max_epi16(value, _mm_srli_si128::<2>(value));
        _mm_extract_epi16::<0>(value) as i16
    };

    let (mut left, mut right) = workspace
        .vecbuf
        .active_i16_mut()
        .expect("Local/I16 checkpoint vecbuf was zero-initialized")
        .split_at_mut(vectors_per_column);
    for segment in 0..iter {
        store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_E), low);
        store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_H), low);
    }

    let row_count = input.read_profile.dp_rows();
    let column_count = input.reference_masks.len();
    let mut vmax = low;
    let mut last_profile_reference_character = 0usize;
    let mut have_last_profile = false;
    let mut leftmax = i64::MIN;
    let mut lazy_f_fixups = 0_u64;
    let mut column_stop = column_count;
    let mut last_solution_column = 0usize;
    let mut bailed = false;
    let match_score = scoring.match_bonus();

    for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
        std::mem::swap(&mut left, &mut right);
        let reference_character = first_set_5(reference_mask)?;
        let previous_reference_character = last_profile_reference_character;
        last_profile_reference_character = reference_character;
        let had_previous_profile = have_last_profile;
        have_last_profile = true;

        let mut vh = load_vector(left, vector_index(iter - 1, LOC_I16_CHECKPOINT_H));
        let mut vf = _mm_or_si128(low, low_first_lane);
        store_vector(right, vector_index(0, LOC_I16_CHECKPOINT_F), vf);
        vh = _mm_slli_si128::<2>(vh);
        vh = _mm_or_si128(vh, low_first_lane);

        let mut ve = load_vector(left, vector_index(0, LOC_I16_CHECKPOINT_E));
        let mut vhd = load_vector(left, vector_index(0, LOC_I16_CHECKPOINT_H));
        let mut query_profile = load_profile(reference_character, 0, 0)?;
        let mut gap_barrier = load_profile(reference_character, 0, 1)?;
        vh = _mm_adds_epi16(vh, query_profile);
        let mut vhdtmp = vhd;
        vhd = _mm_subs_epi16(vhd, read_gap_open);
        vhd = _mm_adds_epi16(vhd, gap_barrier);
        vhd = _mm_adds_epi16(vhd, gap_barrier);
        ve = _mm_subs_epi16(ve, read_gap_extend);
        ve = _mm_max_epi16(ve, vhd);
        vh = _mm_max_epi16(vh, ve);
        vf = vh;
        let mut vcolmax = vh;
        store_vector(right, vector_index(0, LOC_I16_CHECKPOINT_H), vh);
        vh = vhdtmp;
        store_vector(right, vector_index(0, LOC_I16_CHECKPOINT_E), ve);
        vf = _mm_subs_epi16(vf, reference_gap_open);

        for segment in 1..iter {
            ve = load_vector(left, vector_index(segment, LOC_I16_CHECKPOINT_E));
            vhd = load_vector(left, vector_index(segment, LOC_I16_CHECKPOINT_H));
            query_profile = load_profile(reference_character, segment, 0)?;
            gap_barrier = load_profile(reference_character, segment, 1)?;
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_F), vf);
            vh = _mm_adds_epi16(vh, query_profile);
            vh = _mm_max_epi16(vh, vf);
            vhdtmp = vhd;
            vhd = _mm_subs_epi16(vhd, read_gap_open);
            vhd = _mm_adds_epi16(vhd, gap_barrier);
            vhd = _mm_adds_epi16(vhd, gap_barrier);
            ve = _mm_subs_epi16(ve, read_gap_extend);
            ve = _mm_max_epi16(ve, vhd);
            vh = _mm_max_epi16(vh, ve);
            let mut vtmp = vh;
            vcolmax = _mm_max_epi16(vcolmax, vh);
            store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_H), vh);
            vh = vhdtmp;
            store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_E), ve);
            vtmp = _mm_subs_epi16(vtmp, reference_gap_open);
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_max_epi16(vf, vtmp);
        }

        let mut segment = 0usize;
        let mut vtmp = load_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_F));
        vh = load_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_H));
        gap_barrier = load_profile(reference_character, segment, 1)?;
        vf = _mm_slli_si128::<2>(vf);
        vf = _mm_or_si128(vf, low_first_lane);
        vf = _mm_adds_epi16(vf, gap_barrier);
        vf = _mm_adds_epi16(vf, gap_barrier);
        vf = _mm_max_epi16(vtmp, vf);
        let mut comparison_mask = _mm_movemask_epi8(_mm_cmpgt_epi16(vf, vtmp));

        while comparison_mask != 0 {
            store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_F), vf);
            vh = _mm_max_epi16(vh, vf);
            store_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_H), vh);
            vcolmax = _mm_max_epi16(vcolmax, vh);
            segment += 1;
            if segment == iter {
                segment = 0;
                vtmp = load_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_F));
                vh = load_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_H));
                gap_barrier = load_profile(reference_character, segment, 1)?;
                vf = _mm_slli_si128::<2>(vf);
                vf = _mm_or_si128(vf, low_first_lane);
            } else {
                vtmp = load_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_F));
                vh = load_vector(right, vector_index(segment, LOC_I16_CHECKPOINT_H));
                gap_barrier = load_profile(reference_character, segment, 1)?;
            }
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_max_epi16(vtmp, vf);
            comparison_mask = _mm_movemask_epi8(_mm_cmpgt_epi16(vf, vtmp));
            lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
        }

        if leftmax >= input.minimum_score {
            debug_assert!(column > 0);
            debug_assert!(had_previous_profile);
            unsafe {
                gather_previous_column_candidates_i16_x86_64(
                    row_count,
                    input.minimum_score,
                    column - 1,
                    previous_reference_character,
                    profile,
                    left,
                    candidate_scratch,
                    iter,
                )?
            };
        }
        checkpointer.commit_column_loc_i16(input.triangular_mini_fills, column, right);
        vmax = _mm_max_epi16(vmax, vcolmax);
        let best_word = reduce_max(vcolmax);
        let column_score = if best_word == i16::MIN {
            i64::MIN
        } else {
            local_score_from_word(best_word)
        };
        if column_score < input.minimum_score {
            let columns_left = column_count - column - 1;
            let remaining = (columns_left as i64).wrapping_mul(match_score);
            if column_score.max(0).wrapping_add(remaining) < input.minimum_score {
                bailed = true;
                column_stop = column + 1;
                break;
            }
        } else {
            last_solution_column = column;
        }
        leftmax = column_score;
    }

    if !bailed && leftmax >= input.minimum_score {
        debug_assert!(have_last_profile);
        unsafe {
            gather_previous_column_candidates_i16_x86_64(
                row_count,
                input.minimum_score,
                column_count - 1,
                last_profile_reference_character,
                profile,
                right,
                candidate_scratch,
                iter,
            )?
        };
    }

    let best_word = reduce_max(vmax);
    let mut metrics = LocI16CheckpointMetrics {
        dp: 1,
        columns: column_count as u64,
        inner: column_count.checked_mul(iter)? as u64,
        lazy_f_fixups,
        ..LocI16CheckpointMetrics::default()
    };
    metrics.cells = metrics.inner.checked_mul(LOC_I16_CHECKPOINT_LANES as u64)?;
    let (flag, best_score) = if best_word == i16::MIN {
        metrics.dp_failed = 1;
        (-1, i64::MIN)
    } else {
        let score = local_score_from_word(best_word);
        if score < input.minimum_score {
            metrics.dp_failed = 1;
            (-1, score)
        } else if best_word == i16::MAX {
            metrics.dp_saturated = 1;
            (-2, i64::MIN)
        } else {
            metrics.dp_succeeded = 1;
            (0, score)
        }
    };
    if flag == 0 {
        candidate_scratch.dump_into(&mut canonical_candidates);
    } else {
        canonical_candidates.clear();
    }
    let gather_order_candidates = if retain_gather_order_snapshot {
        canonical_candidates.clone()
    } else {
        Vec::new()
    };
    sort_candidates_like_cpp(&mut canonical_candidates);
    let aligned = best_score != i64::MIN
        && best_score >= input.minimum_score
        && !canonical_candidates.is_empty();
    Some(LocI16CheckpointGather {
        flag,
        best_score,
        aligned,
        column_stop,
        last_solution_column,
        metrics,
        gather_order_candidates,
        sorted_candidates: canonical_candidates,
        checkpointer,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn gather_previous_column_candidates_i16_x86_64(
    row_count: usize,
    minimum_score: i64,
    column: usize,
    reference_character: usize,
    profile: &LocalSseI16QueryProfileData,
    column_vectors: &[LocI16Vector],
    candidate_scratch: &mut DpCheckpointCandidateScratch,
    iter: usize,
) -> Option<()> {
    use core::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    for segment in 0..iter {
        let h = column_vectors[vector_index(segment, LOC_I16_CHECKPOINT_H)];
        let profile_index = profile_vector_index(reference_character, iter, segment, 0)?;
        let start = profile_index.checked_mul(LOC_I16_CHECKPOINT_LANES)?;
        let words = profile.initialized_profile_words();
        let query_profile = words.get(start..start.checked_add(LOC_I16_CHECKPOINT_LANES)?)?;
        let query_profile = unsafe { _mm_load_si128(query_profile.as_ptr().cast::<__m128i>()) };
        let candidate_mask = _mm_cmpgt_epi16(query_profile, zero);
        if _mm_movemask_epi8(candidate_mask) != 0 {
            let candidate_mask: [i16; LOC_I16_CHECKPOINT_LANES] =
                unsafe { core::mem::transmute(candidate_mask) };
            for lane in 0..LOC_I16_CHECKPOINT_LANES {
                let row = segment + lane * iter;
                if row >= row_count {
                    break;
                }
                let score = local_score_from_word(h[lane]);
                if score >= minimum_score && candidate_mask[lane] != 0 {
                    let from_bottom = row_count - row - 1;
                    let diagonal = from_bottom + column;
                    candidate_scratch
                        .add(diagonal, LocI16CheckpointCandidate::new(row, column, score));
                }
            }
        }
    }
    Some(())
}

fn gather_previous_column_candidates(
    row_count: usize,
    minimum_score: i64,
    column: usize,
    reference_character: usize,
    profile: &LocalSseI16QueryProfileData,
    column_vectors: &[LocI16Vector],
    candidate_scratch: &mut DpCheckpointCandidateScratch,
) -> Option<()> {
    let iter = row_count.div_ceil(LOC_I16_CHECKPOINT_LANES);
    for segment in 0..iter {
        let h = column_vectors[vector_index(segment, LOC_I16_CHECKPOINT_H)];
        let query_profile = profile_query_vector(profile, reference_character, iter, segment)?;
        for lane in 0..LOC_I16_CHECKPOINT_LANES {
            let row = segment + lane * iter;
            if row >= row_count {
                break;
            }
            let score = local_score_from_word(h[lane]);
            if score >= minimum_score && query_profile[lane] > 0 {
                let from_bottom = row_count - row - 1;
                let diagonal = from_bottom + column;
                candidate_scratch.add(diagonal, LocI16CheckpointCandidate::new(row, column, score));
            }
        }
    }
    Some(())
}

pub fn sort_candidates_like_cpp(candidates: &mut [LocI16CheckpointCandidate]) {
    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| right.row.cmp(&left.row))
            .then_with(|| right.column.cmp(&left.column))
    });
}

fn profile_query_vector(
    profile: &LocalSseI16QueryProfileData,
    reference_character: usize,
    iter: usize,
    segment: usize,
) -> Option<LocI16Vector> {
    profile_raw_vector(
        profile,
        profile_vector_index(reference_character, iter, segment, 0)?,
    )
}

fn profile_gap_vector(
    profile: &LocalSseI16QueryProfileData,
    reference_character: usize,
    iter: usize,
    segment: usize,
) -> Option<LocI16Vector> {
    profile_raw_vector(
        profile,
        profile_vector_index(reference_character, iter, segment, 1)?,
    )
}

fn profile_vector_index(
    reference_character: usize,
    iter: usize,
    segment: usize,
    vector: usize,
) -> Option<usize> {
    if reference_character >= 5 || segment >= iter || vector >= 2 {
        return None;
    }
    reference_character
        .checked_mul(iter)?
        .checked_mul(2)?
        .checked_add(segment.checked_mul(2)?)?
        .checked_add(vector)
}

fn profile_raw_vector(
    profile: &LocalSseI16QueryProfileData,
    vector_index: usize,
) -> Option<LocI16Vector> {
    let start = vector_index.checked_mul(LOC_I16_CHECKPOINT_LANES)?;
    profile
        .initialized_profile_words()
        .get(start..start.checked_add(LOC_I16_CHECKPOINT_LANES)?)?
        .try_into()
        .ok()
}

fn checked_i16_penalty(value: i64) -> Option<i16> {
    if value <= 0 || value > i64::from(i16::MAX) {
        return None;
    }
    Some(value as i16)
}

fn first_set_5(reference_mask: u8) -> Option<usize> {
    usize::try_from(*FIRST_SET_5.get(reference_mask as usize)?).ok()
}

fn vector_index(segment: usize, plane: usize) -> usize {
    segment * LOC_I16_CHECKPOINT_COLUMN_STRIDE + plane
}

fn column_word(vectors: &[LocI16Vector], raw_plane: usize, word_offset: usize) -> i16 {
    let absolute = raw_plane * LOC_I16_CHECKPOINT_LANES + word_offset;
    vectors[absolute / LOC_I16_CHECKPOINT_LANES][absolute % LOC_I16_CHECKPOINT_LANES]
}

fn checkpoint_store_score(raw_score: i16) -> i16 {
    raw_score.wrapping_add(i16::MIN)
}

fn checkpoint_score_to_i64(score: i16) -> i64 {
    if score == i16::MIN {
        i64::MIN
    } else {
        i64::from(score)
    }
}

fn saturating_add_vector(left: LocI16Vector, right: LocI16Vector) -> LocI16Vector {
    std::array::from_fn(|lane| left[lane].saturating_add(right[lane]))
}

fn saturating_sub_scalar(vector: LocI16Vector, scalar: i16) -> LocI16Vector {
    std::array::from_fn(|lane| vector[lane].saturating_sub(scalar))
}

fn max_vector(left: LocI16Vector, right: LocI16Vector) -> LocI16Vector {
    std::array::from_fn(|lane| left[lane].max(right[lane]))
}

fn shift_left_one_word(vector: LocI16Vector) -> LocI16Vector {
    let mut shifted = [0; LOC_I16_CHECKPOINT_LANES];
    shifted[1..].copy_from_slice(&vector[..LOC_I16_CHECKPOINT_LANES - 1]);
    shifted
}

fn any_greater(left: LocI16Vector, right: LocI16Vector) -> bool {
    left.into_iter()
        .zip(right)
        .any(|(left, right)| left > right)
}

fn vector_max(vector: LocI16Vector) -> i16 {
    vector.into_iter().max().unwrap_or(i16::MIN)
}

fn local_score_from_word(word: i16) -> i64 {
    i64::from(word).wrapping_add(LOC_I16_CHECKPOINT_SCORE_OFFSET)
}

pub fn serialize_i16_vectors(vectors: &[LocI16Vector]) -> Vec<i16> {
    vectors
        .iter()
        .flat_map(|vector| vector.iter().copied())
        .collect()
}

pub fn initialized_profile_words(profile: &LocalSseI16QueryProfileData) -> &[i16] {
    let initialized_vectors = profile.n128s - LOC_I16_CHECKPOINT_PROFILE_SLACK_VECTORS;
    &profile.initialized_profile_words()[..initialized_vectors * LOC_I16_CHECKPOINT_LANES]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_vecbuf_workspace_reuses_capacity_and_zeros_full_active_range() {
        let mut workspace = LocI16CheckpointVecbufWorkspace::default();
        let vectors_per_column = workspace.prepare(3).expect("valid workspace size");
        assert_eq!(vectors_per_column, 3 * LOC_I16_CHECKPOINT_COLUMN_STRIDE);
        workspace
            .vecbuf
            .active_i16_mut()
            .expect("Local/I16 checkpoint vecbuf was initialized")
            .fill([0x5a5a; LOC_I16_CHECKPOINT_LANES]);
        let ptr = workspace.vecbuf.as_ptr();
        let capacity = workspace.vecbuf.capacity();

        assert_eq!(workspace.prepare(3), Some(vectors_per_column));
        assert_eq!(workspace.vecbuf.as_ptr(), ptr);
        assert_eq!(workspace.vecbuf.capacity(), capacity);
        assert_eq!(workspace.vecbuf.len(), vectors_per_column * 2);
        assert!(
            workspace
                .vecbuf
                .active_i16()
                .expect("Local/I16 checkpoint vecbuf was initialized")
                .iter()
                .all(|vector| *vector == [0; LOC_I16_CHECKPOINT_LANES])
        );

        assert_eq!((workspace.storage_ptr() as usize) & 0xf, 0);

        let over_capacity_iterations = capacity / (LOC_I16_CHECKPOINT_COLUMN_STRIDE * 2) + 1;
        workspace
            .prepare(over_capacity_iterations)
            .expect("over-capacity workspace size");
        assert_ne!(workspace.vecbuf.as_ptr(), ptr);
        assert_eq!(workspace.vecbuf.capacity(), capacity * 2 + 1);
        assert_eq!((workspace.storage_ptr() as usize) & 0xf, 0);
        assert!(
            workspace
                .vecbuf
                .active_i16()
                .expect("Local/I16 checkpoint vecbuf was initialized")
                .iter()
                .all(|vector| *vector == [0; LOC_I16_CHECKPOINT_LANES])
        );
    }
}
