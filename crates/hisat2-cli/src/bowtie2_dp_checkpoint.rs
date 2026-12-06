//! Pristine end-to-end U8 checkpoint storage and column commit path.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `sse_util.h:320-333`: `CpQuad`
//! - `sse_util.h:339-572`: `Checkpointer::init`, getters, and `reset`
//! - `aligner_swsse_ee_u8.cpp:617-738`: production EE/U8 checkpoint commits
//!
//! This module owns and updates checkpoint state plus the checkpoint-specific
//! fill/backtrace dispatch lifecycle. It does not implement a DP recurrence or
//! checkpoint mini-fill/backtrace algorithm.

use std::collections::BTreeSet;

use crate::bowtie2_dp_checkpointer::{CheckpointQuad, DpCheckpointer};

#[path = "bowtie2_dp_checkpoint_square.rs"]
pub mod bowtie2_dp_checkpoint_square;
#[path = "bowtie2_dp_checkpoint_triangle.rs"]
pub mod bowtie2_dp_checkpoint_triangle;

use bowtie2_dp_checkpoint_square::{
    SquareBranch, SquareBranchTracer, SquareCheckpointerView, SquareCpQuad, SquareEdit,
    SquareFillOutcome, SquareFillRequest, SquareProblem,
};
use bowtie2_dp_checkpoint_triangle::{
    TRIANGLE_EDIT_TYPE_MISMATCH, TRIANGLE_EDIT_TYPE_READ_GAP, TRIANGLE_EDIT_TYPE_REF_GAP,
    TriangleCheckpointerView, TriangleEdit, TriangleFillProblem, TriangleFillRequest,
    TriangleFillState, TriangleFillStep,
};

pub const EE_U8_CHECKPOINT_LANES: usize = 16;
pub const EE_U8_CHECKPOINT_COLUMN_STRIDE: usize = 4;

pub type EeU8CheckpointQuad = CheckpointQuad;
pub type EeU8Checkpointer = DpCheckpointer;

impl DpCheckpointer {
    /// Mechanical port of the EE/U8 commit block at
    /// `aligner_swsse_ee_u8.cpp:617-738`.
    ///
    /// `column_vectors` must be the production right-column buffer in its raw
    /// striped order: E, F, H, unused for each vector iteration.
    pub fn commit_ee_u8_column(
        &mut self,
        do_triangle: bool,
        column_index: usize,
        column_vectors: &[[u8; EE_U8_CHECKPOINT_LANES]],
    ) {
        assert!(self.is_initialized());
        assert!(self.is_8_bit);
        assert!(!self.local);
        assert!(column_index < self.column_count);
        let words_per_column = self.vector_iterations * EE_U8_CHECKPOINT_COLUMN_STRIDE;
        assert_eq!(column_vectors.len(), words_per_column);

        self.low_column = self.low_column.min(column_index);
        self.high_column = self.high_column.max(column_index);

        if do_triangle {
            self.commit_ee_u8_triangle(column_index, column_vectors);
        } else {
            self.commit_ee_u8_square(column_index, column_vectors);
        }

        if self.debug {
            let column_offset = column_index * words_per_column;
            copy_u8_blocks(
                &mut self.debug_columns[column_offset..column_offset + words_per_column],
                column_vectors,
            );
        }
    }

    /// `Checkpointer::debugCell` for the source's raw plane numbering:
    /// E = 0, F = 1, H = 2.
    pub fn debug_cell(&self, row: usize, column: usize, raw_plane: usize) -> i64 {
        assert!(self.debug);
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(raw_plane < 3);

        let vector_index = column * (self.vector_iterations * EE_U8_CHECKPOINT_COLUMN_STRIDE)
            + (row % self.vector_iterations) * EE_U8_CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        decode_u8_score(self.local, self.debug_columns[vector_index].as_u8()[lane])
    }

    pub fn is_checkpointed(&self, row: usize, column: usize) -> bool {
        assert!(row < self.row_count);
        assert!(column >= self.low_column);
        assert!(column <= self.high_column);
        let remainder = (row + column) & self.low_mask;
        assert!(remainder < self.period);
        remainder >= self.period - 2
    }

    /// `Checkpointer::scoreTriangle`; `logical_hef` uses H = 0, E = 1,
    /// F = 2.
    pub fn score_triangle(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(logical_hef < 3);
        assert!(self.is_checkpointed(row, column));
        let diagonal_1 = ((row + column) & self.low_mask) == self.period - 2;
        let diagonal_pair = (row + column) >> self.period_pow2;
        let index = diagonal_pair * self.row_count + row;
        let score = if diagonal_1 {
            self.diagonal_1[index].scores[logical_hef]
        } else {
            self.diagonal_2[index].scores[logical_hef]
        };
        decode_checkpoint_score(self.local, score)
    }

    /// `Checkpointer::scoreSquare`; `logical_hef` uses H = 0, E = 1,
    /// F = 2.
    pub fn score_square(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(logical_hef < 3);

        if (row & self.low_mask) == self.low_mask && logical_hef != 1 {
            let index = (row >> self.period_pow2) * self.column_count + column;
            return decode_checkpoint_score(self.local, self.rows[index].scores[logical_hef]);
        }

        let raw_plane = match logical_hef {
            0 => 2,
            1 => 0,
            2 => 1,
            _ => unreachable!(),
        };
        assert_eq!(self.low_mask, column & self.low_mask);
        let vector_index = (column >> self.period_pow2)
            * (self.vector_iterations * EE_U8_CHECKPOINT_COLUMN_STRIDE)
            + (row % self.vector_iterations) * EE_U8_CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        decode_u8_score(self.local, self.columns[vector_index].as_u8()[lane])
    }

    fn commit_ee_u8_triangle(
        &mut self,
        column_index: usize,
        column_vectors: &[[u8; EE_U8_CHECKPOINT_LANES]],
    ) {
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
                    assert!(row_quotient < EE_U8_CHECKPOINT_LANES);
                    let vector_offset = ((row_remainder as usize) << 6) + row_quotient;
                    let destination = diagonal_row_offset + row as usize;
                    let h_score = column_byte(column_vectors, 2, vector_offset);
                    let e_score = column_byte(column_vectors, 0, vector_offset);
                    let f_score = column_byte(column_vectors, 1, vector_offset);
                    let quad = if diagonal == 0 {
                        &mut self.diagonal_1[destination]
                    } else {
                        &mut self.diagonal_2[destination]
                    };
                    quad.scores[0] = store_ee_u8_score(h_score);
                    quad.scores[1] = store_ee_u8_score(e_score);
                    quad.scores[2] = store_ee_u8_score(f_score);
                    debug_assert!(i64::from(quad.scores[0]) <= self.perfect_score);
                    debug_assert!(i64::from(quad.scores[1]) <= self.perfect_score);
                    debug_assert!(i64::from(quad.scores[2]) <= self.perfect_score);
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

    fn commit_ee_u8_square(
        &mut self,
        column_index: usize,
        column_vectors: &[[u8; EE_U8_CHECKPOINT_LANES]],
    ) {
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
            let h_score = column_byte(column_vectors, 2, vector_offset);
            let f_score = column_byte(column_vectors, 1, vector_offset);
            let destination = &mut self.rows[row_offset + column_index];
            destination.scores[0] = store_ee_u8_score(h_score);
            destination.scores[2] = store_ee_u8_score(f_score);
            debug_assert!(i64::from(destination.scores[0]) <= self.perfect_score);
            debug_assert!(i64::from(destination.scores[2]) <= self.perfect_score);
            row_offset += self.column_count;
        }

        if (column_index & self.low_mask) == self.low_mask {
            assert!(column_index > 0);
            let words_per_column = self.vector_iterations * EE_U8_CHECKPOINT_COLUMN_STRIDE;
            let column_offset = (column_index >> self.period_pow2) * words_per_column;
            copy_u8_blocks(
                &mut self.columns[column_offset..column_offset + words_per_column],
                column_vectors,
            );
        }
    }
}

fn copy_u8_blocks(
    destination: &mut [crate::bowtie2_dp_checkpointer::CheckpointSimdBlock],
    source: &[[u8; EE_U8_CHECKPOINT_LANES]],
) {
    assert_eq!(destination.len(), source.len());
    for (destination, source) in destination.iter_mut().zip(source) {
        destination.as_u8_mut().copy_from_slice(source);
    }
}

fn column_byte(
    column_vectors: &[[u8; EE_U8_CHECKPOINT_LANES]],
    raw_plane: usize,
    byte_offset: usize,
) -> u8 {
    let absolute_offset = raw_plane * EE_U8_CHECKPOINT_LANES + byte_offset;
    column_vectors[absolute_offset / EE_U8_CHECKPOINT_LANES]
        [absolute_offset % EE_U8_CHECKPOINT_LANES]
}

fn store_ee_u8_score(raw_score: u8) -> i16 {
    if raw_score == 0 {
        i16::MIN
    } else {
        i16::from(raw_score) - 0xff
    }
}

fn decode_u8_score(local: bool, raw_score: u8) -> i64 {
    if local {
        i64::from(raw_score)
    } else if raw_score == 0 {
        i64::MIN
    } else {
        i64::from(raw_score) - 0xff
    }
}

fn decode_checkpoint_score(local: bool, score: i16) -> i64 {
    if !local && score == i16::MIN {
        i64::MIN
    } else {
        i64::from(score)
    }
}

pub const DP_CHECKPOINT_BT_CAND_FATE_PENDING: i32 = 0;
pub const DP_CHECKPOINT_BT_CAND_FATE_SUCCEEDED: i32 = 1;
pub const DP_CHECKPOINT_BT_CAND_FATE_FAILED: i32 = 2;
pub const DP_CHECKPOINT_BT_CAND_FATE_FILTERED_START: i32 = 3;
pub const DP_CHECKPOINT_BT_CAND_FATE_FILTERED_DOMINATED: i32 = 4;
pub const DP_CHECKPOINT_BT_CAND_FATE_FILTERED_SCORE: i32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointAlignmentMode {
    EndToEnd,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointScoreWidth {
    U8,
    I16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointFillCall {
    GatherEndToEndU8,
    GatherEndToEndI16,
    GatherLocalU8,
    DenseLocalI16Prepass,
    GatherLocalI16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointFillCallOutcome {
    pub flag: i32,
    pub best_score: i64,
}

impl DpCheckpointFillCallOutcome {
    pub const fn new(flag: i32, best_score: i64) -> Self {
        Self { flag, best_score }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointFillDispatchInput {
    pub mode: DpCheckpointAlignmentMode,
    pub enable8: bool,
    pub read_sse16: bool,
    pub minimum_score: i64,
    pub read_len: usize,
    pub checkpoint_min_len: usize,
}

impl DpCheckpointFillDispatchInput {
    pub const fn checkpointed(self) -> bool {
        self.read_len >= self.checkpoint_min_len
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointFillDispatch {
    pub checkpointed: bool,
    pub calls: Vec<DpCheckpointFillCall>,
    pub gathered: bool,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub final_flag: i32,
    pub best_score: i64,
}

/// Checkpointed branch of pristine `SwAligner::align`
/// (`aligner_sw.cpp:477-620`).
///
/// The caller supplies deterministic outcomes for the C++ callouts. This keeps
/// dispatch coverage separate from the fill algorithms those callouts execute.
pub fn dispatch_checkpointed_fill<I>(
    input: DpCheckpointFillDispatchInput,
    mut outcome_for: I,
) -> Option<DpCheckpointFillDispatch>
where
    I: FnMut(DpCheckpointFillCall) -> DpCheckpointFillCallOutcome,
{
    if !input.checkpointed() {
        return None;
    }

    let mut calls = Vec::new();
    let mut gathered = false;
    let mut sse8_succeeded = false;
    let mut sse16_succeeded = false;
    let mut final_flag = 0;
    let mut best_score = i64::MIN;

    match input.mode {
        DpCheckpointAlignmentMode::EndToEnd => {
            if input.enable8 && !input.read_sse16 && input.minimum_score >= -254 {
                let call = DpCheckpointFillCall::GatherEndToEndU8;
                calls.push(call);
                let outcome = outcome_for(call);
                final_flag = outcome.flag;
                best_score = outcome.best_score;
                if final_flag == 0 {
                    gathered = true;
                }
                sse8_succeeded = final_flag == 0;
            } else {
                let call = DpCheckpointFillCall::GatherEndToEndI16;
                calls.push(call);
                let outcome = outcome_for(call);
                final_flag = outcome.flag;
                best_score = outcome.best_score;
                if final_flag == 0 {
                    gathered = true;
                }
                sse16_succeeded = final_flag == 0;
            }
        }
        DpCheckpointAlignmentMode::Local => {
            let mut flag = -2;
            if input.enable8 && !input.read_sse16 {
                let call = DpCheckpointFillCall::GatherLocalU8;
                calls.push(call);
                let outcome = outcome_for(call);
                flag = outcome.flag;
                final_flag = outcome.flag;
                best_score = outcome.best_score;
                if flag == 0 {
                    gathered = true;
                }
            }

            if flag == -2 {
                let prepass = DpCheckpointFillCall::DenseLocalI16Prepass;
                calls.push(prepass);
                let prepass_outcome = outcome_for(prepass);

                let gather = DpCheckpointFillCall::GatherLocalI16;
                calls.push(gather);
                let gather_outcome = outcome_for(gather);
                final_flag = gather_outcome.flag;
                best_score = gather_outcome.best_score;
                if final_flag == 0 {
                    gathered = true;
                }

                // The pristine prepass writes through the same `flag` lvalue,
                // but `alignGatherLoc16` immediately overwrites it. Keep the
                // outcome consumed so tests can assert the call occurred.
                let _ = prepass_outcome;
                sse16_succeeded = final_flag == 0;
            } else {
                sse8_succeeded = final_flag == 0;
            }
        }
    }

    Some(DpCheckpointFillDispatch {
        checkpointed: true,
        calls,
        gathered,
        sse8_succeeded,
        sse16_succeeded,
        final_flag,
        best_score,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointMiniFillShape {
    Triangle,
    Square,
}

pub type DpCheckpointBacktraceCandidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointBacktraceDispatchInput {
    pub mode: DpCheckpointAlignmentMode,
    pub score_width: DpCheckpointScoreWidth,
    pub shape: DpCheckpointMiniFillShape,
    pub dp_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointMiniFillRequest {
    pub candidate_index: usize,
    pub row: usize,
    pub column: usize,
    pub hef: i32,
    pub target_score: i64,
    pub final_target_score: i64,
    pub shape: DpCheckpointMiniFillShape,
    pub random_state_before_fill: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpCheckpointMiniFillOutcome {
    pub returned: bool,
}

pub const DP_CHECKPOINT_BT_NOT_FOUND: i32 = 1;
pub const DP_CHECKPOINT_BT_FOUND: i32 = 2;
pub const DP_CHECKPOINT_BT_REJECTED_N: i32 = 3;
pub const DP_CHECKPOINT_BT_REJECTED_CORE_DIAG: i32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointRectangle {
    pub reference_left: i64,
    pub trim_left: i64,
    pub core_left: usize,
    pub core_right: usize,
}

impl DpCheckpointRectangle {
    pub const fn full(reference_len: usize) -> Self {
        Self {
            reference_left: 0,
            trim_left: 0,
            core_left: 0,
            core_right: reference_len - 1,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct DpCheckpointTriangleBacktraceProblem<
    'a,
    C: TriangleCheckpointerView + ?Sized = bowtie2_dp_checkpoint_triangle::TriangleCheckpointer,
> {
    pub fill: TriangleFillProblem<'a, C>,
    pub rectangle: DpCheckpointRectangle,
    pub total_reference_len: i64,
    pub reference_id: usize,
    pub reference_offset: i64,
    pub forward: bool,
    pub read_id: usize,
    pub n_ceiling: usize,
}

impl<C: TriangleCheckpointerView + ?Sized> Copy for DpCheckpointTriangleBacktraceProblem<'_, C> {}

impl<C: TriangleCheckpointerView + ?Sized> Clone for DpCheckpointTriangleBacktraceProblem<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointSquareBacktraceProblem<
    B = Vec<u8>,
    C = bowtie2_dp_checkpoint_square::SquareCheckpointer,
> {
    pub fill: SquareProblem<B, C>,
    pub rectangle: DpCheckpointRectangle,
    pub total_reference_len: i64,
    pub reference_id: usize,
    pub reference_offset: i64,
    pub forward: bool,
    pub read_id: usize,
    pub n_ceiling: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DpCheckpointResultEditType {
    ReadGap = TRIANGLE_EDIT_TYPE_READ_GAP,
    ReferenceGap = TRIANGLE_EDIT_TYPE_REF_GAP,
    Mismatch = TRIANGLE_EDIT_TYPE_MISMATCH,
}

impl DpCheckpointResultEditType {
    pub const fn from_checkpoint_code(code: u8) -> Self {
        match code {
            TRIANGLE_EDIT_TYPE_READ_GAP => Self::ReadGap,
            TRIANGLE_EDIT_TYPE_REF_GAP => Self::ReferenceGap,
            TRIANGLE_EDIT_TYPE_MISMATCH => Self::Mismatch,
            _ => panic!("checkpoint edit type must be C++ Edit type"),
        }
    }

    pub const fn from_triangle_code(code: u8) -> Self {
        Self::from_checkpoint_code(code)
    }

    pub const fn code(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointResultEdit {
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
    pub edit_type: DpCheckpointResultEditType,
}

impl DpCheckpointResultEdit {
    pub const fn is_mismatch(self) -> bool {
        matches!(self.edit_type, DpCheckpointResultEditType::Mismatch)
    }

    pub const fn is_read_gap(self) -> bool {
        matches!(self.edit_type, DpCheckpointResultEditType::ReadGap)
    }

    pub const fn is_reference_gap(self) -> bool {
        matches!(self.edit_type, DpCheckpointResultEditType::ReferenceGap)
    }

    pub const fn is_gap(self) -> bool {
        self.is_read_gap() || self.is_reference_gap()
    }
}

impl From<TriangleEdit> for DpCheckpointResultEdit {
    fn from(edit: TriangleEdit) -> Self {
        assert!(edit.is_initialized());
        Self {
            position: edit.position,
            reference_character: edit.reference_character,
            read_character: edit.read_character,
            edit_type: DpCheckpointResultEditType::from_triangle_code(edit.edit_type),
        }
    }
}

impl From<SquareEdit> for DpCheckpointResultEdit {
    fn from(edit: SquareEdit) -> Self {
        assert!(edit.initialized);
        Self {
            position: edit.position,
            reference_character: edit.reference_character,
            read_character: edit.read_character,
            edit_type: DpCheckpointResultEditType::from_checkpoint_code(edit.edit_type),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointAlignmentScore {
    pub score: i64,
    pub ns: usize,
    pub gaps: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointReturnedResult {
    pub score: DpCheckpointAlignmentScore,
    pub edits: Vec<DpCheckpointResultEdit>,
    pub reference_id: usize,
    pub reference_offset: i64,
    pub total_reference_len: i64,
    pub forward: bool,
    pub read_len: usize,
    pub read_id: usize,
    pub pretrim_soft: bool,
    pub pretrim_5p: usize,
    pub pretrim_3p: usize,
    pub trim_soft: bool,
    pub trim_5p: usize,
    pub trim_3p: usize,
    pub read_extent: usize,
    pub read_extent_rows: usize,
    pub reference_extent: usize,
    pub reference_ns: usize,
}

impl DpCheckpointReturnedResult {
    /// Pinned C++ `AlnRes::invertEdits()` for checkpoint `nextAlignment()`.
    ///
    /// Checkpoint results contain the ordinary alignment edit list but no
    /// splice edits, so this is the exact `Edit::invertPoss(..., false)`
    /// position transform for mismatch and gap edits.
    pub fn invert_edits(&mut self) {
        self.edits.reverse();
        for edit in &mut self.edits {
            assert!(
                (edit.position as usize) < self.read_extent
                    || (edit.is_read_gap() && edit.position as usize == self.read_extent)
            );
            edit.position = if edit.is_read_gap() {
                (self.read_extent - edit.position as usize) as u32
            } else {
                (self.read_extent - edit.position as usize - 1) as u32
            };
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointTriangleTrySolutionEvent {
    pub solution_id: usize,
    pub return_code: i32,
    pub offset: usize,
    pub rejected_count: usize,
    pub result: Option<DpCheckpointReturnedResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointTriangleNextAlignmentFill {
    pub returned: bool,
    pub offset: usize,
    pub rejected_count: usize,
    pub iterations: usize,
    pub try_solution_events: Vec<DpCheckpointTriangleTrySolutionEvent>,
    pub result: Option<DpCheckpointReturnedResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointTriangleReturnedState {
    pub candidate_index: usize,
    pub start_row: usize,
    pub start_column: usize,
    pub target_score: i64,
    pub fill_steps: Vec<TriangleFillStep>,
    pub fill_done: bool,
    pub fill_abort: bool,
    pub depth_counts: Vec<usize>,
    pub branches: Vec<bowtie2_dp_checkpoint_triangle::TriangleBranch>,
    pub solutions: Vec<usize>,
    pub saw_cells: Vec<(usize, i64)>,
    pub next_alignment: DpCheckpointTriangleNextAlignmentFill,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointSquareTrySolutionEvent {
    pub solution_id: usize,
    pub return_code: i32,
    pub offset: usize,
    pub rejected_count: usize,
    pub result: Option<DpCheckpointReturnedResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointSquareNextAlignmentFill {
    pub returned: bool,
    pub offset: usize,
    pub rejected_count: usize,
    pub iterations: usize,
    pub try_solution_events: Vec<DpCheckpointSquareTrySolutionEvent>,
    pub result: Option<DpCheckpointReturnedResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointSquareReturnedState {
    pub candidate_index: usize,
    pub start_row: usize,
    pub start_column: usize,
    pub target_score: i64,
    pub fill_steps: Vec<SquareFillOutcome>,
    pub fill_done: bool,
    pub fill_abort: bool,
    pub depth_counts: Vec<usize>,
    pub branches: Vec<bowtie2_dp_checkpoint_square::SquareBranch>,
    pub solutions: Vec<usize>,
    pub saw_cells: Vec<(usize, i64)>,
    pub next_alignment: DpCheckpointSquareNextAlignmentFill,
}

struct DpCheckpointProductionMiniFillOutcome {
    returned: bool,
    result: Option<DpCheckpointReturnedResult>,
}

struct DpCheckpointNextAlignmentControl {
    returned: bool,
    offset: usize,
    rejected_count: usize,
    iterations: usize,
    result: Option<DpCheckpointReturnedResult>,
}

struct DpCheckpointFillBacktraceControl {
    fill_done: bool,
    fill_abort: bool,
    next_alignment: DpCheckpointNextAlignmentControl,
}

impl DpCheckpointNextAlignmentControl {
    fn not_returned() -> Self {
        Self {
            returned: false,
            offset: 0,
            rejected_count: 0,
            iterations: 0,
            result: None,
        }
    }
}

struct DpCheckpointTrySolutionControl {
    return_code: i32,
    result: Option<DpCheckpointReturnedResult>,
}

#[derive(Default)]
struct DpCheckpointTriangleLegacyObserver {
    fill_steps: Vec<TriangleFillStep>,
    try_solution_events: Vec<DpCheckpointTriangleTrySolutionEvent>,
}

#[derive(Default)]
struct DpCheckpointSquareLegacyObserver {
    fill_steps: Vec<SquareFillOutcome>,
    try_solution_events: Vec<DpCheckpointSquareTrySolutionEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointTriangleProductionAdapter {
    fill_state: TriangleFillState,
    seen_paths: Vec<Vec<(usize, usize)>>,
    depth_counts: Vec<usize>,
}

impl DpCheckpointTriangleProductionAdapter {
    pub fn new(reference_len: usize) -> Self {
        let mut adapter = Self {
            fill_state: TriangleFillState::new(reference_len),
            seen_paths: Vec::new(),
            depth_counts: Vec::new(),
        };
        adapter.init_reference(reference_len, 0);
        adapter
    }

    pub fn init_reference(&mut self, reference_len: usize, read_len: usize) {
        self.fill_state.clear_reference_state(reference_len);
        let diagonal_count = if reference_len == 0 || read_len == 0 {
            0
        } else {
            reference_len + read_len - 1
        };
        if self.seen_paths.len() < diagonal_count {
            self.seen_paths.resize_with(diagonal_count, Vec::new);
        }
        for intervals in self.seen_paths.iter_mut().take(diagonal_count) {
            intervals.clear();
        }
    }

    pub fn fill_state(&self) -> &TriangleFillState {
        &self.fill_state
    }

    pub fn previsit_cell(&mut self, row: i64, column: i64) {
        self.fill_state.previsit(row, column);
    }

    pub fn seen_path_intervals(&self) -> Vec<(usize, usize, usize)> {
        self.seen_paths
            .iter()
            .enumerate()
            .flat_map(|(diagonal, intervals)| {
                intervals
                    .iter()
                    .map(move |&(low, high)| (diagonal, low, high))
            })
            .collect()
    }

    pub fn run_triangle_fill_backtrace<C: TriangleCheckpointerView + ?Sized>(
        &mut self,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        candidate_index: usize,
        row: usize,
        column: usize,
        target_score: i64,
    ) -> DpCheckpointTriangleReturnedState {
        let substitution_scoring = problem.fill.scoring;
        self.run_triangle_fill_backtrace_with_scoring(
            problem,
            candidate_index,
            row,
            column,
            target_score,
            &substitution_scoring,
        )
    }

    pub fn run_triangle_fill_backtrace_with_scoring<
        S: bowtie2_dp_checkpoint_triangle::DpCheckpointSubstitutionScoring + ?Sized,
        C: TriangleCheckpointerView + ?Sized,
    >(
        &mut self,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        candidate_index: usize,
        row: usize,
        column: usize,
        target_score: i64,
        substitution_scoring: &S,
    ) -> DpCheckpointTriangleReturnedState {
        // The existing integration/trace API explicitly observes the full state.
        let mut observer = DpCheckpointTriangleLegacyObserver::default();
        let control = self.run_triangle_fill_backtrace_control(
            problem,
            row,
            column,
            target_score,
            substitution_scoring,
            Some(&mut observer),
        );

        DpCheckpointTriangleReturnedState {
            candidate_index,
            start_row: row,
            start_column: column,
            target_score,
            fill_steps: observer.fill_steps,
            fill_done: control.fill_done,
            fill_abort: control.fill_abort,
            depth_counts: self.depth_counts.clone(),
            branches: self.fill_state.branches.clone(),
            solutions: self.fill_state.solutions.clone(),
            saw_cells: self.saw_cell_pairs(),
            next_alignment: DpCheckpointTriangleNextAlignmentFill {
                returned: control.next_alignment.returned,
                offset: control.next_alignment.offset,
                rejected_count: control.next_alignment.rejected_count,
                iterations: control.next_alignment.iterations,
                try_solution_events: observer.try_solution_events,
                result: control.next_alignment.result,
            },
        }
    }

    fn run_triangle_fill_backtrace_production_with_scoring<
        S: bowtie2_dp_checkpoint_triangle::DpCheckpointSubstitutionScoring + ?Sized,
        C: TriangleCheckpointerView + ?Sized,
    >(
        &mut self,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        row: usize,
        column: usize,
        target_score: i64,
        substitution_scoring: &S,
    ) -> DpCheckpointProductionMiniFillOutcome {
        let control = self.run_triangle_fill_backtrace_control(
            problem,
            row,
            column,
            target_score,
            substitution_scoring,
            None,
        );
        DpCheckpointProductionMiniFillOutcome {
            returned: control.next_alignment.returned,
            result: control.next_alignment.result,
        }
    }

    fn run_triangle_fill_backtrace_control<
        S: bowtie2_dp_checkpoint_triangle::DpCheckpointSubstitutionScoring + ?Sized,
        C: TriangleCheckpointerView + ?Sized,
    >(
        &mut self,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        row: usize,
        column: usize,
        target_score: i64,
        substitution_scoring: &S,
        mut observer: Option<&mut DpCheckpointTriangleLegacyObserver>,
    ) -> DpCheckpointFillBacktraceControl {
        self.fill_state.begin_backtrace();
        let mut row_current = row as i64;
        let mut column_current = column as i64;
        let mut hef_current = 0_i32;
        let mut target_current = target_score;
        let mut done = false;
        let mut abort = false;
        let mut depth = 0usize;

        while !done && !abort {
            let step = self.fill_state.triangle_fill_with_scoring(
                problem.fill,
                TriangleFillRequest {
                    row: row_current,
                    column: column_current,
                    hef: hef_current,
                    target_score: target_current,
                    final_target_score: target_score,
                },
                substitution_scoring,
            );
            row_current = step.row_new;
            column_current = step.column_new;
            hef_current = step.hef_new;
            target_current = step.target_new;
            done = step.done;
            abort = step.abort;
            if depth >= self.depth_counts.len() {
                self.depth_counts.resize(depth + 1, 0);
            }
            self.depth_counts[depth] = self.depth_counts[depth].wrapping_add(1);
            depth = depth.wrapping_add(1);
            if let Some(observer) = observer.as_mut() {
                observer.fill_steps.push(step);
            }
            assert!((row_current >= 0 && column_current >= 0) || done);
        }

        let next_alignment = if self.fill_state.solutions.is_empty() {
            DpCheckpointNextAlignmentControl::not_returned()
        } else {
            self.next_alignment_fill(
                problem,
                row,
                target_score,
                observer.as_mut().map(|observer| &mut **observer),
            )
        };

        DpCheckpointFillBacktraceControl {
            fill_done: done,
            fill_abort: abort,
            next_alignment,
        }
    }

    fn next_alignment_fill<C: TriangleCheckpointerView + ?Sized>(
        &mut self,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        start_row: usize,
        target_score: i64,
        observer: Option<&mut DpCheckpointTriangleLegacyObserver>,
    ) -> DpCheckpointNextAlignmentControl {
        self.try_solutions(false, problem, start_row, target_score, observer)
    }

    fn try_solutions<C: TriangleCheckpointerView + ?Sized>(
        &mut self,
        look_for_overlap: bool,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        start_row: usize,
        target_score: i64,
        mut observer: Option<&mut DpCheckpointTriangleLegacyObserver>,
    ) -> DpCheckpointNextAlignmentControl {
        if self.fill_state.solutions.is_empty() {
            return DpCheckpointNextAlignmentControl::not_returned();
        }

        let mut rejected_count = 0usize;
        let mut offset = 0usize;
        let solution_count = self.fill_state.solutions.len();
        for solution_index in 0..solution_count {
            let solution_id = self.fill_state.solutions[solution_index];
            let outcome = self.try_solution(
                solution_id,
                look_for_overlap,
                problem,
                start_row,
                target_score,
                &mut offset,
                &mut rejected_count,
            );
            let found = outcome.return_code == DP_CHECKPOINT_BT_FOUND;
            if let Some(observer) = observer.as_mut() {
                observer
                    .try_solution_events
                    .push(DpCheckpointTriangleTrySolutionEvent {
                        solution_id,
                        return_code: outcome.return_code,
                        offset,
                        rejected_count,
                        result: outcome.result.clone(),
                    });
            }
            if found {
                return DpCheckpointNextAlignmentControl {
                    returned: true,
                    offset,
                    rejected_count,
                    iterations: 0,
                    result: outcome.result,
                };
            }
        }

        self.fill_state.solutions.clear();
        DpCheckpointNextAlignmentControl {
            returned: false,
            offset,
            rejected_count,
            iterations: 0,
            result: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_solution<C: TriangleCheckpointerView + ?Sized>(
        &mut self,
        solution_id: usize,
        look_for_overlap: bool,
        problem: DpCheckpointTriangleBacktraceProblem<'_, C>,
        start_row: usize,
        target_score: i64,
        offset: &mut usize,
        rejected_count: &mut usize,
    ) -> DpCheckpointTrySolutionControl {
        let branches = &self.fill_state.branches;
        assert!(solution_id < branches.len());

        let mut edits = Vec::new();
        let mut ns = 0usize;
        let mut reference_ns = 0usize;
        let mut gaps = 0usize;
        let mut current_id = solution_id;
        loop {
            let branch = &branches[current_id];
            if branch.edit.is_initialized() {
                let edit = DpCheckpointResultEdit::from(branch.edit);
                if edit.is_mismatch()
                    && (edit.read_character == b'N' || edit.reference_character == b'N')
                {
                    ns = ns.wrapping_add(1);
                } else if edit.is_gap() {
                    gaps = gaps.wrapping_add(1);
                }
                if edit.reference_character == b'N' {
                    reference_ns = reference_ns.wrapping_add(1);
                }
                edits.push(edit);
            }
            if branch.root {
                break;
            }
            current_id = branch.parent_id;
        }

        if ns > problem.n_ceiling {
            *rejected_count = rejected_count.wrapping_add(1);
            return DpCheckpointTrySolutionControl {
                return_code: DP_CHECKPOINT_BT_REJECTED_N,
                result: None,
            };
        }

        let mut reject_seen = false;
        let mut reject_core = true;
        let mut current_id = solution_id;
        let mut previous_id: Option<usize> = None;
        loop {
            let branch = branches[current_id].clone();
            let row = branch.row;
            let column = branch.column;
            assert!(row >= 0);
            assert!(column >= 0);
            assert!(row < problem.fill.query.len() as i64);
            let from_end = problem.fill.query.len() as i64 - row - 1;
            let seen_diagonal = (from_end + column) as usize;
            assert!(seen_diagonal < self.seen_paths.len());

            let untrimmed_diagonal = column - row + problem.rectangle.trim_left;
            if untrimmed_diagonal >= 0 {
                let diagonal = untrimmed_diagonal as usize;
                if diagonal >= problem.rectangle.core_left
                    && diagonal <= problem.rectangle.core_right
                {
                    reject_core = false;
                }
            }

            if look_for_overlap {
                let previous: Option<&bowtie2_dp_checkpoint_triangle::TriangleBranch> =
                    previous_id.map(|id| &branches[id]);
                let (new_low, new_high) = if branch.len == 0 {
                    if matches!(previous, Some(prev) if prev.len > 0) {
                        (0usize, 0usize)
                    } else {
                        (row as usize, row as usize + 1)
                    }
                } else {
                    ((row - (branch.len as i64 - 1)) as usize, row as usize + 1)
                };

                if new_high > new_low {
                    let intervals = &mut self.seen_paths[seen_diagonal];
                    let mut added = false;
                    for interval in intervals.iter_mut() {
                        let (mut low, mut high) = *interval;
                        let (mut low_small, mut high_small) = (new_low, new_high);
                        if high - low < high_small - low_small {
                            std::mem::swap(&mut low, &mut low_small);
                            std::mem::swap(&mut high, &mut high_small);
                        }
                        if (low <= low_small && high > low_small)
                            || (low < high_small && high >= high_small)
                        {
                            reject_seen = true;
                            interval.0 = low.min(low_small);
                            interval.1 = high.max(high_small);
                            added = true;
                            break;
                        } else if high == low_small || low == high_small {
                            interval.0 = low.min(low_small);
                            interval.1 = high.max(high_small);
                            added = true;
                        }
                    }
                    if !added {
                        intervals.push((new_low, new_high));
                    }
                }
            }

            if branch.root {
                assert_eq!(0, branch.parent_id);
                break;
            }
            previous_id = Some(current_id);
            current_id = branch.parent_id;
        }

        if reject_seen {
            *rejected_count = rejected_count.wrapping_add(1);
            return DpCheckpointTrySolutionControl {
                return_code: DP_CHECKPOINT_BT_NOT_FOUND,
                result: None,
            };
        }
        if reject_core {
            *rejected_count = rejected_count.wrapping_add(1);
            return DpCheckpointTrySolutionControl {
                return_code: DP_CHECKPOINT_BT_REJECTED_CORE_DIAG,
                result: None,
            };
        }

        let solution = &branches[solution_id];
        *offset = solution.leftmost_column();
        let trim_begin = solution.uppermost_row();
        let trim_end = problem.fill.query.len() - start_row - 1;
        let trim_5p = if problem.forward {
            trim_begin
        } else {
            trim_end
        };
        let trim_3p = if problem.forward {
            trim_end
        } else {
            trim_begin
        };
        if trim_5p > 0 {
            for edit in &mut edits {
                assert!(edit.position as usize >= trim_5p);
                edit.position -= trim_5p as u32;
            }
        }

        let read_extent = problem
            .fill
            .query
            .len()
            .checked_sub(trim_5p + trim_3p)
            .expect("checkpoint result trim cannot exceed read length");
        assert!(read_extent > 0);
        let mut reference_extent = read_extent as i64;
        for edit in &edits {
            if edit.is_reference_gap() {
                reference_extent -= 1;
            }
            if edit.is_read_gap() {
                reference_extent += 1;
            }
        }
        assert!(reference_extent > 0);

        let result = DpCheckpointReturnedResult {
            score: DpCheckpointAlignmentScore {
                score: target_score,
                ns,
                gaps,
            },
            edits,
            reference_id: problem.reference_id,
            reference_offset: *offset as i64
                + problem.reference_offset
                + problem.rectangle.reference_left,
            total_reference_len: problem.total_reference_len,
            forward: problem.forward,
            read_len: problem.fill.query.len(),
            read_id: problem.read_id,
            pretrim_soft: true,
            pretrim_5p: 0,
            pretrim_3p: 0,
            trim_soft: true,
            trim_5p,
            trim_3p,
            read_extent,
            read_extent_rows: read_extent,
            reference_extent: reference_extent as usize,
            reference_ns,
        };

        DpCheckpointTrySolutionControl {
            return_code: DP_CHECKPOINT_BT_FOUND,
            result: Some(result),
        }
    }

    fn saw_cell_pairs(&self) -> Vec<(usize, i64)> {
        self.fill_state
            .saw_cells
            .iter()
            .enumerate()
            .flat_map(|(column, rows)| rows.iter().map(move |&row| (column, row)))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointSquareProductionAdapter {
    seen_paths: Vec<Vec<(usize, usize)>>,
    saw_cells: Vec<BTreeSet<i64>>,
    depth_counts: Vec<usize>,
    square: Vec<SquareCpQuad>,
    branches: Vec<SquareBranch>,
    solutions: Vec<usize>,
}

impl DpCheckpointSquareProductionAdapter {
    pub fn new(reference_len: usize) -> Self {
        let mut adapter = Self {
            seen_paths: Vec::new(),
            saw_cells: Vec::new(),
            depth_counts: Vec::new(),
            square: Vec::new(),
            branches: Vec::new(),
            solutions: Vec::new(),
        };
        adapter.init_reference(reference_len, 0);
        adapter
    }

    pub fn init_reference(&mut self, reference_len: usize, read_len: usize) {
        self.ensure_reference_capacity(reference_len, read_len);
        let diagonal_count = if reference_len == 0 || read_len == 0 {
            0
        } else {
            reference_len + read_len - 1
        };
        for intervals in self.seen_paths.iter_mut().take(diagonal_count) {
            intervals.clear();
        }
        for rows in self.saw_cells.iter_mut().take(reference_len) {
            rows.clear();
        }
    }

    pub fn previsit_cell(&mut self, row: i64, column: i64) {
        if row >= 0 && column >= 0 {
            self.saw_cells[column as usize].insert(row);
        }
    }

    pub fn seen_path_intervals(&self) -> Vec<(usize, usize, usize)> {
        self.seen_paths
            .iter()
            .enumerate()
            .flat_map(|(diagonal, intervals)| {
                intervals
                    .iter()
                    .map(move |&(low, high)| (diagonal, low, high))
            })
            .collect()
    }

    pub fn saw_cell_pairs(&self) -> Vec<(usize, i64)> {
        self.saw_cells
            .iter()
            .enumerate()
            .flat_map(|(column, rows)| rows.iter().map(move |&row| (column, row)))
            .collect()
    }

    pub fn run_square_fill_backtrace<B: AsRef<[u8]> + Clone, C: SquareCheckpointerView + Clone>(
        &mut self,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        candidate_index: usize,
        row: usize,
        column: usize,
        target_score: i64,
    ) -> DpCheckpointSquareReturnedState {
        let substitution_scoring = problem.fill.scoring;
        self.run_square_fill_backtrace_with_scoring(
            problem,
            candidate_index,
            row,
            column,
            target_score,
            &substitution_scoring,
        )
    }

    pub fn run_square_fill_backtrace_with_scoring<
        S: bowtie2_dp_checkpoint_square::DpCheckpointSubstitutionScoring + ?Sized,
        B: AsRef<[u8]> + Clone,
        C: SquareCheckpointerView + Clone,
    >(
        &mut self,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        candidate_index: usize,
        row: usize,
        column: usize,
        target_score: i64,
        substitution_scoring: &S,
    ) -> DpCheckpointSquareReturnedState {
        // The existing integration/trace API explicitly observes the full state.
        let mut observer = DpCheckpointSquareLegacyObserver::default();
        let control = self.run_square_fill_backtrace_control(
            problem,
            row,
            column,
            target_score,
            substitution_scoring,
            Some(&mut observer),
        );

        DpCheckpointSquareReturnedState {
            candidate_index,
            start_row: row,
            start_column: column,
            target_score,
            fill_steps: observer.fill_steps,
            fill_done: control.fill_done,
            fill_abort: control.fill_abort,
            depth_counts: self.depth_counts.clone(),
            branches: self.branches.clone(),
            solutions: self.solutions.clone(),
            saw_cells: self.saw_cell_pairs(),
            next_alignment: DpCheckpointSquareNextAlignmentFill {
                returned: control.next_alignment.returned,
                offset: control.next_alignment.offset,
                rejected_count: control.next_alignment.rejected_count,
                iterations: control.next_alignment.iterations,
                try_solution_events: observer.try_solution_events,
                result: control.next_alignment.result,
            },
        }
    }

    fn run_square_fill_backtrace_production_with_scoring<
        S: bowtie2_dp_checkpoint_square::DpCheckpointSubstitutionScoring + ?Sized,
        B: AsRef<[u8]> + Clone,
        C: SquareCheckpointerView + Clone,
    >(
        &mut self,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        row: usize,
        column: usize,
        target_score: i64,
        substitution_scoring: &S,
    ) -> DpCheckpointProductionMiniFillOutcome {
        let control = self.run_square_fill_backtrace_control(
            problem,
            row,
            column,
            target_score,
            substitution_scoring,
            None,
        );
        DpCheckpointProductionMiniFillOutcome {
            returned: control.next_alignment.returned,
            result: control.next_alignment.result,
        }
    }

    fn run_square_fill_backtrace_control<
        S: bowtie2_dp_checkpoint_square::DpCheckpointSubstitutionScoring + ?Sized,
        B: AsRef<[u8]> + Clone,
        C: SquareCheckpointerView + Clone,
    >(
        &mut self,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        row: usize,
        column: usize,
        target_score: i64,
        substitution_scoring: &S,
        mut observer: Option<&mut DpCheckpointSquareLegacyObserver>,
    ) -> DpCheckpointFillBacktraceControl {
        let reference_len = problem.fill.reference_len();
        let read_len = problem.fill.query_len();
        self.ensure_reference_capacity(reference_len, read_len);

        let mut tracer = SquareBranchTracer {
            problem: SquareProblem {
                query: problem.fill.query.clone(),
                qualities: problem.fill.qualities.clone(),
                reference_masks: problem.fill.reference_masks.clone(),
                scoring: problem.fill.scoring,
                checkpointer: problem.fill.checkpointer.clone(),
                target_score: problem.fill.target_score,
            },
            square: std::mem::take(&mut self.square),
            branches: std::mem::take(&mut self.branches),
            solutions: std::mem::take(&mut self.solutions),
            saw_cells: Vec::new(),
        };
        tracer.begin_backtrace(target_score);
        std::mem::swap(&mut tracer.saw_cells, &mut self.saw_cells);

        let mut row_current = row as i64;
        let mut column_current = column as i64;
        let mut hef_current = 0_i32;
        let mut target_current = target_score;
        let mut done = false;
        let mut abort = false;
        let mut depth = 0usize;

        while !done && !abort {
            let outcome = tracer.square_fill_with_scoring(
                SquareFillRequest {
                    row: row_current,
                    column: column_current,
                    hef: hef_current,
                    target_score: target_current,
                    final_target_score: target_score,
                },
                substitution_scoring,
            );
            row_current = outcome.row_new;
            column_current = outcome.column_new;
            hef_current = outcome.hef_new;
            target_current = outcome.target_new;
            done = outcome.done;
            abort = outcome.abort;
            if depth >= self.depth_counts.len() {
                self.depth_counts.resize(depth + 1, 0);
            }
            self.depth_counts[depth] = self.depth_counts[depth].wrapping_add(1);
            depth = depth.wrapping_add(1);
            if let Some(observer) = observer.as_mut() {
                observer.fill_steps.push(outcome);
            }
            debug_assert!((row_current >= 0 && column_current >= 0) || done || abort);
        }

        let next_alignment = if tracer.solutions.is_empty() {
            DpCheckpointNextAlignmentControl::not_returned()
        } else {
            self.next_alignment_fill(
                problem,
                &mut tracer,
                row,
                target_score,
                observer.as_mut().map(|observer| &mut **observer),
            )
        };

        std::mem::swap(&mut tracer.square, &mut self.square);
        std::mem::swap(&mut tracer.branches, &mut self.branches);
        std::mem::swap(&mut tracer.solutions, &mut self.solutions);
        std::mem::swap(&mut tracer.saw_cells, &mut self.saw_cells);

        DpCheckpointFillBacktraceControl {
            fill_done: done,
            fill_abort: abort,
            next_alignment,
        }
    }

    fn ensure_reference_capacity(&mut self, reference_len: usize, read_len: usize) {
        let diagonal_count = if reference_len == 0 || read_len == 0 {
            0
        } else {
            reference_len + read_len - 1
        };
        if self.seen_paths.len() < diagonal_count {
            self.seen_paths.resize_with(diagonal_count, Vec::new);
        }
        if self.saw_cells.len() < reference_len {
            self.saw_cells
                .resize_with(reference_len, BTreeSet::<i64>::new);
        }
    }

    #[cfg(test)]
    fn swap_saw_cells(&mut self, tracer_saw_cells: &mut Vec<BTreeSet<i64>>) {
        std::mem::swap(&mut self.saw_cells, tracer_saw_cells);
    }

    fn next_alignment_fill<B: AsRef<[u8]>, C: SquareCheckpointerView>(
        &mut self,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        tracer: &mut SquareBranchTracer<B, C>,
        start_row: usize,
        target_score: i64,
        observer: Option<&mut DpCheckpointSquareLegacyObserver>,
    ) -> DpCheckpointNextAlignmentControl {
        self.try_solutions(false, problem, tracer, start_row, target_score, observer)
    }

    fn try_solutions<B: AsRef<[u8]>, C: SquareCheckpointerView>(
        &mut self,
        look_for_overlap: bool,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        tracer: &mut SquareBranchTracer<B, C>,
        start_row: usize,
        target_score: i64,
        mut observer: Option<&mut DpCheckpointSquareLegacyObserver>,
    ) -> DpCheckpointNextAlignmentControl {
        if tracer.solutions.is_empty() {
            return DpCheckpointNextAlignmentControl::not_returned();
        }

        let mut rejected_count = 0usize;
        let mut offset = 0usize;
        let solution_count = tracer.solutions.len();
        for solution_index in 0..solution_count {
            let solution_id = tracer.solutions[solution_index];
            let outcome = self.try_solution(
                solution_id,
                look_for_overlap,
                problem,
                tracer,
                start_row,
                target_score,
                &mut offset,
                &mut rejected_count,
            );
            let found = outcome.return_code == DP_CHECKPOINT_BT_FOUND;
            if let Some(observer) = observer.as_mut() {
                observer
                    .try_solution_events
                    .push(DpCheckpointSquareTrySolutionEvent {
                        solution_id,
                        return_code: outcome.return_code,
                        offset,
                        rejected_count,
                        result: outcome.result.clone(),
                    });
            }
            if found {
                return DpCheckpointNextAlignmentControl {
                    returned: true,
                    offset,
                    rejected_count,
                    iterations: 0,
                    result: outcome.result,
                };
            }
        }

        tracer.solutions.clear();
        DpCheckpointNextAlignmentControl {
            returned: false,
            offset,
            rejected_count,
            iterations: 0,
            result: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_solution<B: AsRef<[u8]>, C: SquareCheckpointerView>(
        &mut self,
        solution_id: usize,
        look_for_overlap: bool,
        problem: &DpCheckpointSquareBacktraceProblem<B, C>,
        tracer: &SquareBranchTracer<B, C>,
        start_row: usize,
        target_score: i64,
        offset: &mut usize,
        rejected_count: &mut usize,
    ) -> DpCheckpointTrySolutionControl {
        let branches = &tracer.branches;
        assert!(solution_id < branches.len());

        let mut edits = Vec::new();
        let mut ns = 0usize;
        let mut reference_ns = 0usize;
        let mut gaps = 0usize;
        let mut current_id = solution_id;
        loop {
            let branch = &branches[current_id];
            if branch.edit.initialized {
                let edit = DpCheckpointResultEdit::from(branch.edit);
                if edit.is_mismatch()
                    && (edit.read_character == b'N' || edit.reference_character == b'N')
                {
                    ns = ns.wrapping_add(1);
                } else if edit.is_gap() {
                    gaps = gaps.wrapping_add(1);
                }
                if edit.reference_character == b'N' {
                    reference_ns = reference_ns.wrapping_add(1);
                }
                edits.push(edit);
            }
            if branch.root {
                break;
            }
            current_id = branch.parent_id;
        }

        if ns > problem.n_ceiling {
            *rejected_count = rejected_count.wrapping_add(1);
            return DpCheckpointTrySolutionControl {
                return_code: DP_CHECKPOINT_BT_REJECTED_N,
                result: None,
            };
        }

        let mut reject_seen = false;
        let mut reject_core = true;
        let mut current_id = solution_id;
        let mut previous_id: Option<usize> = None;
        loop {
            let branch = branches[current_id].clone();
            let row = branch.row;
            let column = branch.column;
            assert!(row >= 0);
            assert!(column >= 0);
            assert!(row < problem.fill.query_len() as i64);
            let from_end = problem.fill.query_len() as i64 - row - 1;
            let seen_diagonal = (from_end + column) as usize;
            assert!(seen_diagonal < self.seen_paths.len());

            let untrimmed_diagonal = column - row + problem.rectangle.trim_left;
            if untrimmed_diagonal >= 0 {
                let diagonal = untrimmed_diagonal as usize;
                if diagonal >= problem.rectangle.core_left
                    && diagonal <= problem.rectangle.core_right
                {
                    reject_core = false;
                }
            }

            if look_for_overlap {
                let previous: Option<&bowtie2_dp_checkpoint_square::SquareBranch> =
                    previous_id.map(|id| &branches[id]);
                let (new_low, new_high) = if branch.len == 0 {
                    if matches!(previous, Some(prev) if prev.len > 0) {
                        (0usize, 0usize)
                    } else {
                        (row as usize, row as usize + 1)
                    }
                } else {
                    ((row - (branch.len as i64 - 1)) as usize, row as usize + 1)
                };

                if new_high > new_low {
                    let intervals = &mut self.seen_paths[seen_diagonal];
                    let mut added = false;
                    for interval in intervals.iter_mut() {
                        let (mut low, mut high) = *interval;
                        let (mut low_small, mut high_small) = (new_low, new_high);
                        if high - low < high_small - low_small {
                            std::mem::swap(&mut low, &mut low_small);
                            std::mem::swap(&mut high, &mut high_small);
                        }
                        if (low <= low_small && high > low_small)
                            || (low < high_small && high >= high_small)
                        {
                            reject_seen = true;
                            interval.0 = low.min(low_small);
                            interval.1 = high.max(high_small);
                            added = true;
                            break;
                        } else if high == low_small || low == high_small {
                            interval.0 = low.min(low_small);
                            interval.1 = high.max(high_small);
                            added = true;
                        }
                    }
                    if !added {
                        intervals.push((new_low, new_high));
                    }
                }
            }

            if branch.root {
                assert_eq!(0, branch.parent_id);
                break;
            }
            previous_id = Some(current_id);
            current_id = branch.parent_id;
        }

        if reject_seen {
            *rejected_count = rejected_count.wrapping_add(1);
            return DpCheckpointTrySolutionControl {
                return_code: DP_CHECKPOINT_BT_NOT_FOUND,
                result: None,
            };
        }
        if reject_core {
            *rejected_count = rejected_count.wrapping_add(1);
            return DpCheckpointTrySolutionControl {
                return_code: DP_CHECKPOINT_BT_REJECTED_CORE_DIAG,
                result: None,
            };
        }

        let solution = &branches[solution_id];
        *offset = solution.leftmost_column();
        let trim_begin = solution.uppermost_row();
        let trim_end = problem.fill.query_len() - start_row - 1;
        let trim_5p = if problem.forward {
            trim_begin
        } else {
            trim_end
        };
        let trim_3p = if problem.forward {
            trim_end
        } else {
            trim_begin
        };
        if trim_5p > 0 {
            for edit in &mut edits {
                assert!(edit.position as usize >= trim_5p);
                edit.position -= trim_5p as u32;
            }
        }

        let read_extent = problem
            .fill
            .query_len()
            .checked_sub(trim_5p + trim_3p)
            .expect("checkpoint result trim cannot exceed read length");
        assert!(read_extent > 0);
        let mut reference_extent = read_extent as i64;
        for edit in &edits {
            if edit.is_reference_gap() {
                reference_extent -= 1;
            }
            if edit.is_read_gap() {
                reference_extent += 1;
            }
        }
        assert!(reference_extent > 0);

        let result = DpCheckpointReturnedResult {
            score: DpCheckpointAlignmentScore {
                score: target_score,
                ns,
                gaps,
            },
            edits,
            reference_id: problem.reference_id,
            reference_offset: *offset as i64
                + problem.reference_offset
                + problem.rectangle.reference_left,
            total_reference_len: problem.total_reference_len,
            forward: problem.forward,
            read_len: problem.fill.query_len(),
            read_id: problem.read_id,
            pretrim_soft: true,
            pretrim_5p: 0,
            pretrim_3p: 0,
            trim_soft: true,
            trim_5p,
            trim_3p,
            read_extent,
            read_extent_rows: read_extent,
            reference_extent: reference_extent as usize,
            reference_ns,
        };

        DpCheckpointTrySolutionControl {
            return_code: DP_CHECKPOINT_BT_FOUND,
            result: Some(result),
        }
    }
}

pub struct DpCheckpointTriangleMiniFillAdapter<'a> {
    pub adapter: DpCheckpointTriangleProductionAdapter,
    pub problem: DpCheckpointTriangleBacktraceProblem<'a>,
    pub last_state: Option<DpCheckpointTriangleReturnedState>,
}

impl<'a> DpCheckpointTriangleMiniFillAdapter<'a> {
    pub fn new(problem: DpCheckpointTriangleBacktraceProblem<'a>) -> Self {
        let reference_len = problem.fill.reference.len();
        let read_len = problem.fill.query.len();
        let mut adapter = DpCheckpointTriangleProductionAdapter::new(reference_len);
        adapter.init_reference(reference_len, read_len);
        Self {
            adapter,
            problem,
            last_state: None,
        }
    }
}

impl DpCheckpointMiniFill for DpCheckpointTriangleMiniFillAdapter<'_> {
    fn run(&mut self, request: DpCheckpointMiniFillRequest) -> DpCheckpointMiniFillOutcome {
        assert_eq!(request.shape, DpCheckpointMiniFillShape::Triangle);
        assert_eq!(request.hef, 0);
        assert_eq!(request.target_score, request.final_target_score);
        let state = self.adapter.run_triangle_fill_backtrace(
            self.problem,
            request.candidate_index,
            request.row,
            request.column,
            request.target_score,
        );
        let returned = state.next_alignment.returned;
        self.last_state = Some(state);
        DpCheckpointMiniFillOutcome { returned }
    }
}

pub struct DpCheckpointSquareMiniFillAdapter {
    pub adapter: DpCheckpointSquareProductionAdapter,
    pub problem: DpCheckpointSquareBacktraceProblem,
    pub last_state: Option<DpCheckpointSquareReturnedState>,
}

impl DpCheckpointSquareMiniFillAdapter {
    pub fn new(problem: DpCheckpointSquareBacktraceProblem) -> Self {
        let reference_len = problem.fill.reference_len();
        let read_len = problem.fill.query_len();
        let mut adapter = DpCheckpointSquareProductionAdapter::new(reference_len);
        adapter.init_reference(reference_len, read_len);
        Self {
            adapter,
            problem,
            last_state: None,
        }
    }
}

impl DpCheckpointMiniFill for DpCheckpointSquareMiniFillAdapter {
    fn run(&mut self, request: DpCheckpointMiniFillRequest) -> DpCheckpointMiniFillOutcome {
        assert_eq!(request.shape, DpCheckpointMiniFillShape::Square);
        assert_eq!(request.hef, 0);
        assert_eq!(request.target_score, request.final_target_score);
        let state = self.adapter.run_square_fill_backtrace(
            &self.problem,
            request.candidate_index,
            request.row,
            request.column,
            request.target_score,
        );
        let returned = state.next_alignment.returned;
        self.last_state = Some(state);
        DpCheckpointMiniFillOutcome { returned }
    }
}

pub struct DpCheckpointTriangleScoredMiniFillAdapter<
    'adapter,
    'problem,
    'score,
    S: ?Sized,
    C: TriangleCheckpointerView + ?Sized = bowtie2_dp_checkpoint_triangle::TriangleCheckpointer,
> {
    pub adapter: &'adapter mut DpCheckpointTriangleProductionAdapter,
    pub problem: DpCheckpointTriangleBacktraceProblem<'problem, C>,
    pub substitution_scoring: &'score S,
    pub last_result: Option<DpCheckpointReturnedResult>,
}

impl<
    S: bowtie2_dp_checkpoint_triangle::DpCheckpointSubstitutionScoring + ?Sized,
    C: TriangleCheckpointerView + ?Sized,
> DpCheckpointMiniFill for DpCheckpointTriangleScoredMiniFillAdapter<'_, '_, '_, S, C>
{
    fn run(&mut self, request: DpCheckpointMiniFillRequest) -> DpCheckpointMiniFillOutcome {
        assert_eq!(request.shape, DpCheckpointMiniFillShape::Triangle);
        assert_eq!(request.hef, 0);
        assert_eq!(request.target_score, request.final_target_score);
        let outcome = self
            .adapter
            .run_triangle_fill_backtrace_production_with_scoring(
                self.problem,
                request.row,
                request.column,
                request.target_score,
                self.substitution_scoring,
            );
        self.last_result = outcome.result;
        DpCheckpointMiniFillOutcome {
            returned: outcome.returned,
        }
    }
}

pub struct DpCheckpointSquareScoredMiniFillAdapter<
    'adapter,
    'problem,
    'score,
    S: ?Sized,
    B = Vec<u8>,
    C = bowtie2_dp_checkpoint_square::SquareCheckpointer,
> {
    pub adapter: &'adapter mut DpCheckpointSquareProductionAdapter,
    pub problem: &'problem DpCheckpointSquareBacktraceProblem<B, C>,
    pub substitution_scoring: &'score S,
    pub last_result: Option<DpCheckpointReturnedResult>,
}

impl<
    S: bowtie2_dp_checkpoint_square::DpCheckpointSubstitutionScoring + ?Sized,
    B: AsRef<[u8]> + Clone,
    C: SquareCheckpointerView + Clone,
> DpCheckpointMiniFill for DpCheckpointSquareScoredMiniFillAdapter<'_, '_, '_, S, B, C>
{
    fn run(&mut self, request: DpCheckpointMiniFillRequest) -> DpCheckpointMiniFillOutcome {
        assert_eq!(request.shape, DpCheckpointMiniFillShape::Square);
        assert_eq!(request.hef, 0);
        assert_eq!(request.target_score, request.final_target_score);
        let outcome = self
            .adapter
            .run_square_fill_backtrace_production_with_scoring(
                self.problem,
                request.row,
                request.column,
                request.target_score,
                self.substitution_scoring,
            );
        self.last_result = outcome.result;
        DpCheckpointMiniFillOutcome {
            returned: outcome.returned,
        }
    }
}

pub trait DpCheckpointMiniFill {
    fn run(&mut self, request: DpCheckpointMiniFillRequest) -> DpCheckpointMiniFillOutcome;
}

pub trait DpCheckpointDispatchRandomSource {
    fn next_u32(&mut self) -> u32;
    fn init(&mut self, seed: u32);
    fn current_last(&self) -> u32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointBacktraceAttemptEvent {
    pub candidate_index: usize,
    pub row: usize,
    pub column: usize,
    pub candidate_score: i64,
    pub returned: bool,
    pub random_next_u32: u32,
    pub backtrace_seed: u32,
    pub random_state_before_fill: u32,
    pub random_state_after_fill: u32,
    pub post_backtrace_seed: u32,
    pub random_state_after_reseed: u32,
    pub shape: DpCheckpointMiniFillShape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointCandidateOutcome {
    Succeeded,
    Failed,
    FilteredScore,
    FilteredDominated,
}

impl DpCheckpointCandidateOutcome {
    pub const fn from_fate(fate: i32) -> Option<Self> {
        match fate {
            DP_CHECKPOINT_BT_CAND_FATE_SUCCEEDED => Some(Self::Succeeded),
            DP_CHECKPOINT_BT_CAND_FATE_FAILED => Some(Self::Failed),
            DP_CHECKPOINT_BT_CAND_FATE_FILTERED_SCORE => Some(Self::FilteredScore),
            DP_CHECKPOINT_BT_CAND_FATE_FILTERED_DOMINATED => Some(Self::FilteredDominated),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointCandidateSelectionEvent {
    pub index: usize,
    pub candidate: DpCheckpointBacktraceCandidate,
    pub outcome: DpCheckpointCandidateOutcome,
    pub attempt: Option<DpCheckpointBacktraceAttemptEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointNextAlignmentEvent {
    pub call_index: usize,
    pub returned: bool,
    pub before_cural: usize,
    pub after_cural: usize,
    pub before_done: bool,
    pub after_done: bool,
    pub selections: Vec<DpCheckpointCandidateSelectionEvent>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct DpCheckpointProductionNextAlignmentOutcome {
    pub returned: bool,
    pub result: Option<DpCheckpointReturnedResult>,
}

struct DpCheckpointDispatchNextAlignmentControl {
    call_index: usize,
    returned: bool,
    before_cural: usize,
    after_cural: usize,
    before_done: bool,
    after_done: bool,
}

impl DpCheckpointNextAlignmentEvent {
    pub fn attempt_count(&self) -> usize {
        self.selections
            .iter()
            .filter(|selection| selection.attempt.is_some())
            .count()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointBacktraceDispatchState {
    pub input: DpCheckpointBacktraceDispatchInput,
    pub candidates: Vec<DpCheckpointBacktraceCandidate>,
    pub completed_candidates: Vec<DpCheckpointBacktraceCandidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub current_alignment: usize,
    pub filtered_scores: u64,
    pub filtered_dominated: u64,
    pub calls: usize,
}

impl DpCheckpointBacktraceDispatchState {
    pub fn new(
        input: DpCheckpointBacktraceDispatchInput,
        candidates: Vec<DpCheckpointBacktraceCandidate>,
    ) -> Self {
        Self {
            input,
            candidates,
            completed_candidates: Vec::new(),
            completed_candidate_successes: 0,
            completed_candidate_failures: 0,
            current_alignment: 0,
            filtered_scores: 0,
            filtered_dominated: 0,
            calls: 0,
        }
    }

    /// Transfer the already sorted/projected production candidate allocation
    /// into the canonical checkpoint backtrace owner.
    ///
    /// Pinned C++ `SwAligner` keeps one `btncand_` allocation across gather,
    /// final sorting, and `nextAlignment` (`aligner_sw.cpp:657-709`). The
    /// caller-side vector is therefore emptied without cloning or rebuilding
    /// its elements. Full-state/oracle callers keep using `new` with their own
    /// projected snapshot.
    pub fn from_candidates_production(
        input: DpCheckpointBacktraceDispatchInput,
        candidates: &mut Vec<DpCheckpointBacktraceCandidate>,
    ) -> Self {
        Self::new(input, std::mem::take(candidates))
    }

    pub fn from_candidates_and_completed_production(
        input: DpCheckpointBacktraceDispatchInput,
        candidates: &mut Vec<DpCheckpointBacktraceCandidate>,
        mut completed_candidates: Vec<DpCheckpointBacktraceCandidate>,
    ) -> Self {
        completed_candidates.clear();
        Self {
            input,
            candidates: std::mem::take(candidates),
            completed_candidates,
            completed_candidate_successes: 0,
            completed_candidate_failures: 0,
            current_alignment: 0,
            filtered_scores: 0,
            filtered_dominated: 0,
            calls: 0,
        }
    }

    pub fn done(&self) -> bool {
        self.current_alignment == self.candidates.len()
    }

    pub fn next_alignment<R, F>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
        mini_fill: &mut F,
    ) -> DpCheckpointNextAlignmentEvent
    where
        R: DpCheckpointDispatchRandomSource + ?Sized,
        F: DpCheckpointMiniFill + ?Sized,
    {
        let mut attempts = Vec::new();
        let control =
            self.next_alignment_control(minimum_score, random, mini_fill, Some(&mut attempts));
        let selections = (control.before_cural..control.after_cural)
            .map(|index| {
                let candidate = self.candidates[index];
                DpCheckpointCandidateSelectionEvent {
                    index,
                    candidate,
                    outcome: DpCheckpointCandidateOutcome::from_fate(candidate.fate)
                        .expect("selected checkpoint candidate must have terminal fate"),
                    attempt: attempts
                        .iter()
                        .find(|attempt| attempt.candidate_index == index)
                        .copied(),
                }
            })
            .collect();

        DpCheckpointNextAlignmentEvent {
            call_index: control.call_index,
            returned: control.returned,
            before_cural: control.before_cural,
            after_cural: control.after_cural,
            before_done: control.before_done,
            after_done: control.after_done,
            selections,
        }
    }

    pub fn next_alignment_production<R, F>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
        mini_fill: &mut F,
    ) -> bool
    where
        R: DpCheckpointDispatchRandomSource + ?Sized,
        F: DpCheckpointMiniFill + ?Sized,
    {
        self.next_alignment_control(minimum_score, random, mini_fill, None)
            .returned
    }

    fn next_alignment_control<R, F>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
        mini_fill: &mut F,
        mut attempts: Option<&mut Vec<DpCheckpointBacktraceAttemptEvent>>,
    ) -> DpCheckpointDispatchNextAlignmentControl
    where
        R: DpCheckpointDispatchRandomSource + ?Sized,
        F: DpCheckpointMiniFill + ?Sized,
    {
        let call_index = self.calls;
        self.calls = self.calls.wrapping_add(1);
        let before_cural = self.current_alignment;
        let before_done = self.done();

        if before_done {
            return DpCheckpointDispatchNextAlignmentControl {
                call_index,
                returned: false,
                before_cural,
                after_cural: self.current_alignment,
                before_done,
                after_done: true,
            };
        }

        let candidate_count = self.candidates.len();
        let mut returned = false;

        while self.current_alignment < candidate_count {
            let candidate_index = self.current_alignment;
            let candidate = self.candidates[candidate_index];
            if candidate.score < minimum_score {
                self.candidates[candidate_index].fate = DP_CHECKPOINT_BT_CAND_FATE_FILTERED_SCORE;
                self.filtered_scores = self.filtered_scores.wrapping_add(1);
                self.current_alignment += 1;
                continue;
            }

            if self.input.mode == DpCheckpointAlignmentMode::Local
                && self.completed_candidates.iter().any(|completed| {
                    local_candidate_dominates(
                        *completed,
                        self.candidates[candidate_index],
                        self.input.dp_rows,
                    )
                })
            {
                self.candidates[candidate_index].fate =
                    DP_CHECKPOINT_BT_CAND_FATE_FILTERED_DOMINATED;
                self.filtered_dominated = self.filtered_dominated.wrapping_add(1);
                self.current_alignment += 1;
                continue;
            }

            let random_next_u32 = random.next_u32();
            let backtrace_seed = random_next_u32.wrapping_add(1);
            if self.input.score_width == DpCheckpointScoreWidth::U8 {
                random.init(backtrace_seed);
            }
            let random_state_before_fill = random.current_last();
            let request = DpCheckpointMiniFillRequest {
                candidate_index,
                row: candidate.row,
                column: candidate.column,
                hef: 0,
                target_score: candidate.score,
                final_target_score: candidate.score,
                shape: self.input.shape,
                random_state_before_fill,
            };
            let outcome = mini_fill.run(request);
            let random_state_after_fill = random.current_last();
            let post_backtrace_seed = match self.input.score_width {
                DpCheckpointScoreWidth::U8 => backtrace_seed.wrapping_add(1),
                DpCheckpointScoreWidth::I16 => backtrace_seed,
            };
            random.init(post_backtrace_seed);
            let random_state_after_reseed = random.current_last();

            if let Some(attempts) = attempts.as_deref_mut() {
                attempts.push(DpCheckpointBacktraceAttemptEvent {
                    candidate_index,
                    row: candidate.row,
                    column: candidate.column,
                    candidate_score: candidate.score,
                    returned: outcome.returned,
                    random_next_u32,
                    backtrace_seed,
                    random_state_before_fill,
                    random_state_after_fill,
                    post_backtrace_seed,
                    random_state_after_reseed,
                    shape: self.input.shape,
                });
            }

            if outcome.returned {
                self.candidates[candidate_index].fate = DP_CHECKPOINT_BT_CAND_FATE_SUCCEEDED;
                if self.input.mode == DpCheckpointAlignmentMode::Local {
                    self.completed_candidates
                        .push(self.candidates[candidate_index]);
                    self.completed_candidate_successes =
                        self.completed_candidate_successes.wrapping_add(1);
                }
                returned = true;
                break;
            }

            self.candidates[candidate_index].fate = DP_CHECKPOINT_BT_CAND_FATE_FAILED;
            if self.input.mode == DpCheckpointAlignmentMode::Local {
                self.completed_candidates
                    .push(self.candidates[candidate_index]);
                self.completed_candidate_failures =
                    self.completed_candidate_failures.wrapping_add(1);
            }
            self.current_alignment += 1;
        }

        if returned {
            self.current_alignment += 1;
        }

        DpCheckpointDispatchNextAlignmentControl {
            call_index,
            returned,
            before_cural,
            after_cural: self.current_alignment,
            before_done,
            after_done: self.done(),
        }
    }
}

fn local_candidate_dominates(
    completed: DpCheckpointBacktraceCandidate,
    candidate: DpCheckpointBacktraceCandidate,
    dp_rows: usize,
) -> bool {
    let row_high = completed.row.max(candidate.row);
    let row_low = completed.row.min(candidate.row);
    let column_high = completed.column.max(candidate.column);
    let column_low = completed.column.min(candidate.column);
    let square = local_dominance_square(dp_rows);
    row_high - row_low <= square && column_high - column_low <= square
}

fn local_dominance_square(dp_rows: usize) -> usize {
    let square = dp_rows >> 4;
    if square == 0 { 1 } else { square }
}

#[cfg(test)]
mod tests {
    use super::bowtie2_dp_checkpoint_square;
    use super::{
        DpCheckpointAlignmentMode, DpCheckpointBacktraceCandidate,
        DpCheckpointBacktraceDispatchInput, DpCheckpointBacktraceDispatchState,
        DpCheckpointMiniFillShape, DpCheckpointScoreWidth, DpCheckpointSquareBacktraceProblem,
        DpCheckpointSquareProductionAdapter, EeU8CheckpointQuad,
    };

    #[test]
    fn checkpoint_quad_matches_cp_quad_layout() {
        assert_eq!(std::mem::size_of::<EeU8CheckpointQuad>(), 8);
        assert_eq!(std::mem::align_of::<EeU8CheckpointQuad>(), 2);
    }

    #[test]
    fn production_progress_takes_projected_candidate_allocation() {
        let mut candidates = Vec::with_capacity(19);
        candidates.extend([
            DpCheckpointBacktraceCandidate::new(7, 11, 42),
            DpCheckpointBacktraceCandidate::new(5, 13, 41),
        ]);
        let expected = candidates.clone();
        let pointer = candidates.as_ptr();
        let length = candidates.len();
        let capacity = candidates.capacity();

        let progress = DpCheckpointBacktraceDispatchState::from_candidates_production(
            dispatch_input(),
            &mut candidates,
        );

        assert!(candidates.is_empty());
        assert_eq!(candidates.capacity(), 0);
        assert_eq!(progress.candidates.as_ptr(), pointer);
        assert_eq!(progress.candidates.len(), length);
        assert_eq!(progress.candidates.capacity(), capacity);
        assert_eq!(progress.candidates, expected);
        assert!(progress.completed_candidates.is_empty());
        assert_eq!(progress.current_alignment, 0);
    }

    #[test]
    fn full_state_constructor_keeps_caller_snapshot_independent() {
        let candidates = vec![DpCheckpointBacktraceCandidate::new(7, 11, 42)];
        let snapshot = candidates.clone();

        let progress = DpCheckpointBacktraceDispatchState::new(dispatch_input(), candidates);

        assert_eq!(snapshot, progress.candidates);
    }

    #[test]
    fn square_production_saw_cells_round_trip_preserves_canonical_allocation() {
        let mut adapter = DpCheckpointSquareProductionAdapter::new(3);
        adapter.previsit_cell(4, 1);
        let canonical_pointer = adapter.saw_cells.as_ptr();
        let canonical_capacity = adapter.saw_cells.capacity();
        let mut tracer_saw_cells = vec![std::collections::BTreeSet::new(); 3];
        let temporary_pointer = tracer_saw_cells.as_ptr();

        adapter.swap_saw_cells(&mut tracer_saw_cells);

        assert_eq!(tracer_saw_cells.as_ptr(), canonical_pointer);
        assert_eq!(tracer_saw_cells.capacity(), canonical_capacity);
        assert!(tracer_saw_cells[1].contains(&4));
        tracer_saw_cells[2].insert(7);

        adapter.swap_saw_cells(&mut tracer_saw_cells);

        assert_eq!(adapter.saw_cells.as_ptr(), canonical_pointer);
        assert_eq!(adapter.saw_cells.capacity(), canonical_capacity);
        assert_eq!(adapter.saw_cell_pairs(), vec![(1, 4), (2, 7)]);
        assert_eq!(tracer_saw_cells.as_ptr(), temporary_pointer);
        assert!(tracer_saw_cells.iter().all(|rows| rows.is_empty()));
    }

    #[test]
    fn square_production_reclaims_tracer_high_water_allocations() {
        let problem = DpCheckpointSquareBacktraceProblem {
            fill: square_test_problem(),
            rectangle: super::DpCheckpointRectangle::full(1),
            total_reference_len: 1,
            reference_id: 0,
            reference_offset: 0,
            forward: true,
            read_id: 0,
            n_ceiling: 1,
        };
        let mut adapter = DpCheckpointSquareProductionAdapter::new(1);
        adapter.init_reference(1, 1);
        adapter.run_square_fill_backtrace(&problem, 0, 0, 0, 0);

        let square = (adapter.square.as_ptr(), adapter.square.capacity());
        let branches = (adapter.branches.as_ptr(), adapter.branches.capacity());
        let solutions = (adapter.solutions.as_ptr(), adapter.solutions.capacity());
        let saw_cells = (adapter.saw_cells.as_ptr(), adapter.saw_cells.capacity());
        assert!(square.1 > 0 && branches.1 > 0 && solutions.1 > 0 && saw_cells.1 > 0);

        adapter.init_reference(1, 1);
        adapter.run_square_fill_backtrace(&problem, 1, 0, 0, 0);

        assert_eq!((adapter.square.as_ptr(), adapter.square.capacity()), square);
        assert_eq!(
            (adapter.branches.as_ptr(), adapter.branches.capacity()),
            branches
        );
        assert_eq!(
            (adapter.solutions.as_ptr(), adapter.solutions.capacity()),
            solutions
        );
        assert_eq!(
            (adapter.saw_cells.as_ptr(), adapter.saw_cells.capacity()),
            saw_cells
        );
    }

    fn square_test_problem() -> bowtie2_dp_checkpoint_square::SquareProblem {
        bowtie2_dp_checkpoint_square::SquareProblem {
            query: vec![0],
            qualities: vec![33],
            reference_masks: vec![1],
            scoring: bowtie2_dp_checkpoint_square::SquareScoring {
                mode: bowtie2_dp_checkpoint_square::SquareAlignmentMode::EndToEnd,
                match_bonus: 0,
                mismatch_penalty: 1,
                n_penalty: 1,
                read_gap_constant: 1,
                reference_gap_constant: 1,
                read_gap_linear: 1,
                reference_gap_linear: 1,
                gap_barrier: 0,
            },
            checkpointer: bowtie2_dp_checkpoint_square::SquareCheckpointer {
                score_width: bowtie2_dp_checkpoint_square::SquareScoreWidth::I16,
                period_pow2: 1,
                period: 2,
                low_mask: 1,
                row_count: 1,
                column_count: 1,
                perfect_score: 0,
                local: false,
                low_column: 0,
                high_column: 0,
                vector_iterations: 1,
                rows: Vec::new(),
                column_bytes: Vec::new(),
            },
            target_score: 0,
        }
    }

    fn dispatch_input() -> DpCheckpointBacktraceDispatchInput {
        DpCheckpointBacktraceDispatchInput {
            mode: DpCheckpointAlignmentMode::EndToEnd,
            score_width: DpCheckpointScoreWidth::I16,
            shape: DpCheckpointMiniFillShape::Square,
            dp_rows: 16,
        }
    }
}
