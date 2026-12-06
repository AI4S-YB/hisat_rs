//! Pristine end-to-end I16 dense/non-checkpoint backtrace.
//!
//! This module mechanically ports
//! `SwAligner::backtraceNucleotidesEnd2EndSseI16` and the EE/I16 branch of
//! `SwAligner::nextAlignment`. It consumes the existing dense fill matrix and
//! candidates; it does not contain a second fill recurrence.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_swsse_ee_i16.cpp:1324-1911`: dense I16 backtrace
//! - `aligner_sw.cpp:709-1115`: repeated candidate selection
//! - `aligner_sw.cpp:852-915`: I16-only monotone branch

use std::ops::{Deref, DerefMut};

use crate::bowtie2_dp::{DpReadProfile, DpRect};
use crate::bowtie2_dp_ee_i16::{EeI16Candidate, EeI16DenseAlignment, EeI16DenseMatrix};
use crate::genome_hit::{GenomeHitScoring, GenomeIndex, Orientation};

pub const EE_I16_BT_CAND_FATE_PENDING: i32 = 0;
pub const EE_I16_BT_CAND_FATE_SUCCEEDED: i32 = 1;
pub const EE_I16_BT_CAND_FATE_FAILED: i32 = 2;
pub const EE_I16_BT_CAND_FATE_FILTERED_START: i32 = 3;
pub const EE_I16_BT_CAND_FATE_FILTERED_DOMINATED: i32 = 4;
pub const EE_I16_BT_CAND_FATE_FILTERED_SCORE: i32 = 5;

const EE_I16_SCORE_OFFSET: i64 = 0x7fff;
const H_MASK_SET_BIT: u16 = 1 << 1;
const E_MASK_SET_BIT: u16 = 1 << 7;
const F_MASK_SET_BIT: u16 = 1 << 10;
const REPORTED_THROUGH_BIT: u16 = 1;
const READ_DNA: &[u8; 5] = b"ACGTN";
const MASK_TO_DNA: &[u8; 17] = b"?ACMGRSVTWYHKDBNN";

/// Minimal interface required by pristine `RandomSource` use in the EE/I16
/// candidate loop. The backtrace's compiled `#if 1` tie order itself consumes
/// no random values.
pub trait EeI16BacktraceRandomSource {
    fn next_u32(&mut self) -> u32;
    fn init(&mut self, seed: u32);
    fn current_last(&self) -> u32;
}

pub struct EeI16BacktraceInput<'a, S: GenomeHitScoring + ?Sized> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub rectangle: DpRect,
    pub reference_id: GenomeIndex,
    pub total_reference_len: i64,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub scoring: &'a S,
}

impl<S: GenomeHitScoring + ?Sized> Copy for EeI16BacktraceInput<'_, S> {}

impl<S: GenomeHitScoring + ?Sized> Clone for EeI16BacktraceInput<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S: GenomeHitScoring + ?Sized> EeI16BacktraceInput<'a, S> {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        rectangle: DpRect,
        reference_id: GenomeIndex,
        total_reference_len: i64,
        minimum_score: i64,
        read_gap_limit: usize,
        reference_gap_limit: usize,
        scoring: &'a S,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            rectangle,
            reference_id,
            total_reference_len,
            minimum_score,
            read_gap_limit,
            reference_gap_limit,
            scoring,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EeI16BacktraceCellType {
    E,
    F,
    H,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeI16BacktraceScore {
    pub score: i64,
    pub gaps: usize,
    pub ns: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16BacktraceFrame {
    pub edit_count: usize,
    pub ambiguous_edit_count: usize,
    pub cell_count: usize,
    pub row: usize,
    pub column: usize,
    pub gaps: usize,
    pub read_gaps: usize,
    pub reference_gaps: usize,
    pub score: EeI16BacktraceScore,
    pub cell_type: EeI16BacktraceCellType,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EeI16BacktraceEditType {
    ReadGap = 1,
    ReferenceGap = 2,
    Mismatch = 3,
    Snp = 4,
    Splice = 5,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16BacktraceEdit {
    pub edit_type: EeI16BacktraceEditType,
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16BacktraceResult {
    pub score: i64,
    pub gaps: usize,
    pub ns: usize,
    pub raw_reference_offset: usize,
    pub reference_id: GenomeIndex,
    pub reference_offset: i64,
    pub total_reference_len: i64,
    pub orientation: Orientation,
    pub read_len: usize,
    pub read_extent: usize,
    pub reference_extent: usize,
    pub trim5_soft: usize,
    pub trim3_soft: usize,
    pub trim5_hard: usize,
    pub trim3_hard: usize,
    pub reference_ns: usize,
    pub edits: Vec<EeI16BacktraceEdit>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeI16BacktraceMetrics {
    pub backtraces: u64,
    pub backtrace_cells: u64,
    pub backtrace_successes: u64,
    pub backtrace_failures: u64,
    pub core_rejections: u64,
    pub n_rejections: u64,
}

impl EeI16BacktraceMetrics {
    pub fn merge(&mut self, other: Self) {
        self.backtraces = self.backtraces.wrapping_add(other.backtraces);
        self.backtrace_cells = self.backtrace_cells.wrapping_add(other.backtrace_cells);
        self.backtrace_successes = self
            .backtrace_successes
            .wrapping_add(other.backtrace_successes);
        self.backtrace_failures = self
            .backtrace_failures
            .wrapping_add(other.backtrace_failures);
        self.core_rejections = self.core_rejections.wrapping_add(other.core_rejections);
        self.n_rejections = self.n_rejections.wrapping_add(other.n_rejections);
    }

    pub fn wrapping_difference(self, earlier: Self) -> Self {
        Self {
            backtraces: self.backtraces.wrapping_sub(earlier.backtraces),
            backtrace_cells: self.backtrace_cells.wrapping_sub(earlier.backtrace_cells),
            backtrace_successes: self
                .backtrace_successes
                .wrapping_sub(earlier.backtrace_successes),
            backtrace_failures: self
                .backtrace_failures
                .wrapping_sub(earlier.backtrace_failures),
            core_rejections: self.core_rejections.wrapping_sub(earlier.core_rejections),
            n_rejections: self.n_rejections.wrapping_sub(earlier.n_rejections),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16BacktraceAttemptEvent {
    pub candidate_index: usize,
    pub row: usize,
    pub column: usize,
    pub candidate_score: i64,
    pub returned: bool,
    pub nbts: usize,
    pub off_before: usize,
    pub off_after: usize,
    pub random_next_u32: u32,
    pub backtrace_seed: u32,
    pub post_backtrace_seed: u32,
    pub random_state_before_next: u32,
    pub random_state_before_backtrace: u32,
    pub random_state_after_backtrace: u32,
    pub random_state_after_reseed: u32,
    pub start_reported_before: bool,
    pub start_reported_after: bool,
    pub branch_stack_after: usize,
    pub backtrace_cells_after: usize,
    pub masks_after: Vec<Vec<u16>>,
    pub reset_after: Vec<bool>,
    pub branch_stack_snapshot: Vec<EeI16BacktraceFrame>,
    pub backtrace_cells_snapshot: Vec<(usize, usize)>,
    pub metrics_after: EeI16BacktraceMetrics,
    pub result: Option<EeI16BacktraceResult>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EeI16CandidateOutcome {
    Success,
    Failure,
    FilteredStart,
    FilteredDominated,
    FilteredScore,
}

impl EeI16CandidateOutcome {
    pub const fn from_fate(fate: i32) -> Option<Self> {
        match fate {
            EE_I16_BT_CAND_FATE_SUCCEEDED => Some(Self::Success),
            EE_I16_BT_CAND_FATE_FAILED => Some(Self::Failure),
            EE_I16_BT_CAND_FATE_FILTERED_START => Some(Self::FilteredStart),
            EE_I16_BT_CAND_FATE_FILTERED_DOMINATED => Some(Self::FilteredDominated),
            EE_I16_BT_CAND_FATE_FILTERED_SCORE => Some(Self::FilteredScore),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16CandidateSelectionEvent {
    pub index: usize,
    pub candidate: EeI16Candidate,
    pub outcome: EeI16CandidateOutcome,
    pub attempt: Option<EeI16BacktraceAttemptEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16NextAlignmentEvent {
    pub call_index: usize,
    pub returned: bool,
    pub before_cural: usize,
    pub after_cural: usize,
    pub before_done: bool,
    pub after_done: bool,
    pub reported_before: usize,
    pub reported_after: usize,
    pub selections: Vec<EeI16CandidateSelectionEvent>,
    pub result: Option<EeI16BacktraceResult>,
}

impl EeI16NextAlignmentEvent {
    pub fn attempt_count(&self) -> usize {
        self.selections
            .iter()
            .filter(|selection| selection.attempt.is_some())
            .count()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct EeI16ProductionNextAlignmentOutcome {
    pub returned: bool,
    pub result: Option<EeI16BacktraceResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16BacktraceProgress {
    pub masks: Vec<Vec<u16>>,
    pub reset: Vec<bool>,
    mask_column_count: usize,
    pub branch_stack: Vec<EeI16BacktraceFrame>,
    pub backtrace_cells: Vec<(usize, usize)>,
    pub candidates: Vec<EeI16Candidate>,
    pub completed_candidates: Vec<EeI16Candidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub cural: usize,
    pub filtered_starts: u64,
    pub filtered_scores: u64,
    pub filtered_dominated: u64,
    pub current_result: Option<EeI16BacktraceResult>,
    pub metrics: EeI16BacktraceMetrics,
    pub calls: usize,
}

impl EeI16BacktraceProgress {
    pub fn from_alignment(alignment: &EeI16DenseAlignment) -> Option<Self> {
        if !Self::alignment_candidates_are_valid(alignment) {
            return None;
        }

        Some(Self::from_candidates(
            alignment.matrix.row_count,
            alignment.matrix.column_count,
            alignment.candidates.clone(),
        ))
    }

    /// Move the sorted production candidates into their canonical backtrace
    /// owner, matching C++ `SwAligner::btncand_` without a mirror allocation.
    pub fn from_alignment_mut(alignment: &mut EeI16DenseAlignment) -> Option<Self> {
        if !Self::alignment_candidates_are_valid(alignment) {
            return None;
        }

        let row_count = alignment.matrix.row_count;
        let column_count = alignment.matrix.column_count;
        let candidates = std::mem::take(&mut alignment.candidates);
        Some(Self::from_candidates(row_count, column_count, candidates))
    }

    pub fn from_alignment_production(alignment: &mut EeI16DenseAlignment) -> Option<Self> {
        Self::from_alignment_mut(alignment)
    }

    /// Move the current alignment's candidates into a production progress
    /// owner while retaining the previous problem's backtrace allocations.
    pub fn from_alignment_production_reusing(
        alignment: &mut EeI16DenseAlignment,
        reusable: Option<Self>,
    ) -> Option<Self> {
        if !Self::alignment_candidates_are_valid(alignment) {
            return None;
        }

        let row_count = alignment.matrix.row_count;
        let column_count = alignment.matrix.column_count;
        let candidates = std::mem::take(&mut alignment.candidates);
        let mut progress =
            reusable.unwrap_or_else(|| Self::from_candidates(row_count, column_count, Vec::new()));
        progress.reinitialize(row_count, column_count, candidates);
        Some(progress)
    }

    /// Reset per-problem state without releasing the dense backtrace owners.
    pub fn reinitialize(
        &mut self,
        row_count: usize,
        column_count: usize,
        candidates: Vec<EeI16Candidate>,
    ) {
        if self.masks.len() < row_count {
            self.masks.resize_with(row_count, Vec::new);
        }
        for row in &mut self.masks {
            row.clear();
        }
        self.reset.resize(row_count, false);
        self.reset.fill(false);
        self.mask_column_count = column_count;
        self.branch_stack.clear();
        self.backtrace_cells.clear();
        self.candidates = candidates;
        self.completed_candidates.clear();
        self.completed_candidate_successes = 0;
        self.completed_candidate_failures = 0;
        self.cural = 0;
        self.filtered_starts = 0;
        self.filtered_scores = 0;
        self.filtered_dominated = 0;
        self.current_result = None;
        self.metrics = EeI16BacktraceMetrics::default();
        self.calls = 0;
    }

    fn alignment_candidates_are_valid(alignment: &EeI16DenseAlignment) -> bool {
        alignment.aligned
            && !alignment.sse8_succeeded
            && alignment.sse16_succeeded
            && !alignment.candidates.is_empty()
            && alignment.candidates.iter().all(|candidate| {
                candidate.row < alignment.matrix.row_count
                    && candidate.column < alignment.matrix.column_count
            })
    }

    fn from_candidates(
        row_count: usize,
        column_count: usize,
        candidates: Vec<EeI16Candidate>,
    ) -> Self {
        Self {
            masks: vec![Vec::new(); row_count],
            reset: vec![false; row_count],
            mask_column_count: column_count,
            branch_stack: Vec::new(),
            backtrace_cells: Vec::new(),
            candidates,
            completed_candidates: Vec::new(),
            completed_candidate_successes: 0,
            completed_candidate_failures: 0,
            cural: 0,
            filtered_starts: 0,
            filtered_scores: 0,
            filtered_dominated: 0,
            current_result: None,
            metrics: EeI16BacktraceMetrics::default(),
            calls: 0,
        }
    }

    pub fn done(&self) -> bool {
        self.cural == self.candidates.len()
    }

    pub fn reported_through(&self, row: usize, column: usize) -> bool {
        self.reset[row] && self.masks[row][column] & REPORTED_THROUGH_BIT != 0
    }

    pub fn reported_cell_count(&self) -> usize {
        self.reset
            .iter()
            .enumerate()
            .filter(|(_, reset)| **reset)
            .map(|(row, _)| {
                self.masks[row]
                    .iter()
                    .filter(|mask| **mask & REPORTED_THROUGH_BIT != 0)
                    .count()
            })
            .sum()
    }

    /// Fixture hook matching production `resetRow` plus
    /// `setReportedThrough`; used to exercise the dispatcher start filter.
    pub fn preset_reported_through(&mut self, row: usize, column: usize) -> bool {
        if row >= self.masks.len() || column >= self.mask_column_count {
            return false;
        }
        self.reset_row(row);
        self.masks[row][column] |= REPORTED_THROUGH_BIT;
        true
    }

    fn reset_row(&mut self, row: usize) {
        if self.reset[row] {
            return;
        }
        self.masks[row].resize(self.mask_column_count, 0);
        self.masks[row].fill(0);
        self.reset[row] = true;
    }

    pub fn next_alignment<S, R>(
        &mut self,
        alignment: &EeI16DenseAlignment,
        input: EeI16BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<EeI16NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeI16BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_production(alignment, &input) {
            return None;
        }
        let mut runner = EeI16BacktraceRunner {
            progress: self,
            matrix: &alignment.matrix,
            scoring: input.scoring,
            read_profile: input.read_profile,
            orientation: input.orientation,
            reference_masks: input.reference_masks,
            rectangle: input.rectangle,
            reference_id: input.reference_id,
            total_reference_len: input.total_reference_len,
            read_gap_limit: input.read_gap_limit,
            reference_gap_limit: input.reference_gap_limit,
        };
        Some(runner.next_alignment(minimum_score, random))
    }

    pub fn next_alignment_production<S, R>(
        &mut self,
        alignment: &EeI16DenseAlignment,
        input: EeI16BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<EeI16ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeI16BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_production(alignment, &input) {
            return None;
        }
        let mut runner = EeI16BacktraceRunner {
            progress: self,
            matrix: &alignment.matrix,
            scoring: input.scoring,
            read_profile: input.read_profile,
            orientation: input.orientation,
            reference_masks: input.reference_masks,
            rectangle: input.rectangle,
            reference_id: input.reference_id,
            total_reference_len: input.total_reference_len,
            read_gap_limit: input.read_gap_limit,
            reference_gap_limit: input.reference_gap_limit,
        };
        Some(runner.next_alignment_production(minimum_score, random))
    }

    fn context_is_compatible<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &EeI16DenseAlignment,
        input: &EeI16BacktraceInput<'_, S>,
    ) -> bool {
        self.context_is_compatible_common(alignment, input)
            && self.candidates_match_alignment(alignment)
    }

    fn context_is_compatible_production<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &EeI16DenseAlignment,
        input: &EeI16BacktraceInput<'_, S>,
    ) -> bool {
        self.context_is_compatible_common(alignment, input)
            && (alignment.candidates.is_empty() || self.candidates_match_alignment(alignment))
    }

    fn context_is_compatible_common<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &EeI16DenseAlignment,
        input: &EeI16BacktraceInput<'_, S>,
    ) -> bool {
        let row_count = input.read_profile.dp_rows();
        let oriented = input.read_profile.oriented(input.orientation);
        alignment.aligned
            && !alignment.sse8_succeeded
            && alignment.sse16_succeeded
            && alignment.matrix.row_count == row_count
            && alignment.matrix.column_count == input.reference_masks.len()
            && input.rectangle.matrix_width() == input.reference_masks.len()
            && input.read_profile.rdf <= oriented.read.len()
            && input.read_profile.rdf <= oriented.qualities.len()
            && input
                .reference_masks
                .iter()
                .all(|mask| (1..=16).contains(mask))
            && input.total_reference_len > 0
            && self.masks.len() >= row_count
            && self.mask_column_count == alignment.matrix.column_count
            && self
                .masks
                .iter()
                .take(row_count)
                .zip(&self.reset)
                .all(|(row, reset)| {
                    if *reset {
                        row.len() == alignment.matrix.column_count
                    } else {
                        row.is_empty()
                    }
                })
            && self.reset.len() == row_count
            && self.cural <= self.candidates.len()
    }

    fn candidates_match_alignment(&self, alignment: &EeI16DenseAlignment) -> bool {
        self.candidates.len() == alignment.candidates.len()
            && self
                .candidates
                .iter()
                .zip(&alignment.candidates)
                .all(|(progress, gathered)| {
                    progress.row == gathered.row
                        && progress.column == gathered.column
                        && progress.score == gathered.score
                })
    }
}

/// Borrowing compatibility facade for direct fill/backtrace users. Runtime
/// owners should store `EeI16BacktraceProgress` and pass the current matrix and
/// problem context to each call.
pub struct EeI16BacktraceState<'a, S: GenomeHitScoring + ?Sized> {
    alignment: &'a EeI16DenseAlignment,
    input: EeI16BacktraceInput<'a, S>,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub progress: EeI16BacktraceProgress,
}

impl<'a, S: GenomeHitScoring + ?Sized> EeI16BacktraceState<'a, S> {
    pub fn new(
        alignment: &'a EeI16DenseAlignment,
        input: EeI16BacktraceInput<'a, S>,
    ) -> Option<Self> {
        let progress = EeI16BacktraceProgress::from_alignment(alignment)?;
        if !progress.context_is_compatible(alignment, &input) {
            return None;
        }
        Some(Self {
            alignment,
            minimum_score: input.minimum_score,
            read_gap_limit: input.read_gap_limit,
            reference_gap_limit: input.reference_gap_limit,
            input,
            progress,
        })
    }

    pub fn matrix(&self) -> &EeI16DenseMatrix {
        &self.alignment.matrix
    }

    pub fn next_alignment<R: EeI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeI16NextAlignmentEvent {
        self.progress
            .next_alignment(self.alignment, self.input, minimum_score, random)
            .expect("validated EE/I16 backtrace context remains compatible")
    }

    pub fn next_alignment_production<R: EeI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeI16ProductionNextAlignmentOutcome {
        self.progress
            .next_alignment_production(self.alignment, self.input, minimum_score, random)
            .expect("validated EE/I16 backtrace context remains compatible")
    }
}

impl<S: GenomeHitScoring + ?Sized> Deref for EeI16BacktraceState<'_, S> {
    type Target = EeI16BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        &self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for EeI16BacktraceState<'_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.progress
    }
}

struct EeI16BacktraceRunner<'p, 'a, S: GenomeHitScoring + ?Sized> {
    progress: &'p mut EeI16BacktraceProgress,
    matrix: &'a EeI16DenseMatrix,
    scoring: &'a S,
    read_profile: DpReadProfile<'a>,
    orientation: Orientation,
    reference_masks: &'a [u8],
    rectangle: DpRect,
    reference_id: GenomeIndex,
    total_reference_len: i64,
    read_gap_limit: usize,
    reference_gap_limit: usize,
}

impl<S: GenomeHitScoring + ?Sized> Deref for EeI16BacktraceRunner<'_, '_, S> {
    type Target = EeI16BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for EeI16BacktraceRunner<'_, '_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.progress
    }
}

trait EeI16NextAlignmentMode {
    type Output;
    type Trace;
    type AttemptStart;

    fn begin(
        progress: &EeI16BacktraceProgress,
        call_index: usize,
        before_cural: usize,
        before_done: bool,
    ) -> Self::Trace;

    fn before_attempt<R: EeI16BacktraceRandomSource + ?Sized>(
        trace: &Self::Trace,
        progress: &EeI16BacktraceProgress,
        row: usize,
        column: usize,
        random: &R,
    ) -> Self::AttemptStart;

    fn random_state<R: EeI16BacktraceRandomSource + ?Sized>(random: &R) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn record_attempt(
        trace: &mut Self::Trace,
        progress: &EeI16BacktraceProgress,
        attempt_start: Self::AttemptStart,
        candidate_index: usize,
        candidate: EeI16Candidate,
        random_next_u32: u32,
        backtrace_seed: u32,
        post_backtrace_seed: u32,
        random_state_before_backtrace: u32,
        random_state_after_backtrace: u32,
        random_state_after_reseed: u32,
        run: &BacktraceRun,
    );

    fn finish(
        trace: Self::Trace,
        progress: &mut EeI16BacktraceProgress,
        returned: bool,
        before_cural: usize,
        before_done: bool,
        result: Option<EeI16BacktraceResult>,
    ) -> Self::Output;
}

struct FullStateNextAlignment;

struct FullStateTrace {
    call_index: usize,
    reported_before: usize,
    off: usize,
    attempts: Vec<EeI16BacktraceAttemptEvent>,
}

struct FullStateAttemptStart {
    off_before: usize,
    random_state_before_next: u32,
    start_reported_before: bool,
}

impl EeI16NextAlignmentMode for FullStateNextAlignment {
    type Output = EeI16NextAlignmentEvent;
    type Trace = FullStateTrace;
    type AttemptStart = FullStateAttemptStart;

    fn begin(
        progress: &EeI16BacktraceProgress,
        call_index: usize,
        _before_cural: usize,
        _before_done: bool,
    ) -> Self::Trace {
        FullStateTrace {
            call_index,
            reported_before: progress.reported_cell_count(),
            off: 0,
            attempts: Vec::new(),
        }
    }

    fn before_attempt<R: EeI16BacktraceRandomSource + ?Sized>(
        trace: &Self::Trace,
        progress: &EeI16BacktraceProgress,
        row: usize,
        column: usize,
        random: &R,
    ) -> Self::AttemptStart {
        FullStateAttemptStart {
            off_before: trace.off,
            random_state_before_next: random.current_last(),
            start_reported_before: progress.reported_through(row, column),
        }
    }

    fn random_state<R: EeI16BacktraceRandomSource + ?Sized>(random: &R) -> u32 {
        random.current_last()
    }

    fn record_attempt(
        trace: &mut Self::Trace,
        progress: &EeI16BacktraceProgress,
        attempt_start: Self::AttemptStart,
        candidate_index: usize,
        candidate: EeI16Candidate,
        random_next_u32: u32,
        backtrace_seed: u32,
        post_backtrace_seed: u32,
        random_state_before_backtrace: u32,
        random_state_after_backtrace: u32,
        random_state_after_reseed: u32,
        run: &BacktraceRun,
    ) {
        if let Some(result) = &run.result {
            trace.off = result.raw_reference_offset;
        }
        trace.attempts.push(EeI16BacktraceAttemptEvent {
            candidate_index,
            row: candidate.row,
            column: candidate.column,
            candidate_score: candidate.score,
            returned: run.returned,
            nbts: run.nbts,
            off_before: attempt_start.off_before,
            off_after: trace.off,
            random_next_u32,
            backtrace_seed,
            post_backtrace_seed,
            random_state_before_next: attempt_start.random_state_before_next,
            random_state_before_backtrace,
            random_state_after_backtrace,
            random_state_after_reseed,
            start_reported_before: attempt_start.start_reported_before,
            start_reported_after: progress.reported_through(candidate.row, candidate.column),
            branch_stack_after: progress.branch_stack.len(),
            backtrace_cells_after: progress.backtrace_cells.len(),
            masks_after: progress.masks.clone(),
            reset_after: progress.reset.clone(),
            branch_stack_snapshot: progress.branch_stack.clone(),
            backtrace_cells_snapshot: progress.backtrace_cells.clone(),
            metrics_after: progress.metrics,
            result: run.result.clone(),
        });
    }

    fn finish(
        trace: Self::Trace,
        progress: &mut EeI16BacktraceProgress,
        returned: bool,
        before_cural: usize,
        before_done: bool,
        result: Option<EeI16BacktraceResult>,
    ) -> Self::Output {
        if returned || !trace.attempts.is_empty() {
            progress.current_result = result;
        }
        let after_cural = progress.cural;
        let selections = (before_cural..after_cural)
            .map(|index| {
                let candidate = progress.candidates[index];
                EeI16CandidateSelectionEvent {
                    index,
                    candidate,
                    outcome: EeI16CandidateOutcome::from_fate(candidate.fate)
                        .expect("selected EE/I16 candidate must have a terminal fate"),
                    attempt: trace
                        .attempts
                        .iter()
                        .find(|attempt| attempt.candidate_index == index)
                        .cloned(),
                }
            })
            .collect();
        EeI16NextAlignmentEvent {
            call_index: trace.call_index,
            returned,
            before_cural,
            after_cural,
            before_done,
            after_done: progress.done(),
            reported_before: trace.reported_before,
            reported_after: progress.reported_cell_count(),
            selections,
            result: progress.current_result.clone(),
        }
    }
}

struct ProductionNextAlignment;

impl EeI16NextAlignmentMode for ProductionNextAlignment {
    type Output = EeI16ProductionNextAlignmentOutcome;
    type Trace = ();
    type AttemptStart = ();

    fn begin(
        _progress: &EeI16BacktraceProgress,
        _call_index: usize,
        _before_cural: usize,
        _before_done: bool,
    ) -> Self::Trace {
    }

    fn before_attempt<R: EeI16BacktraceRandomSource + ?Sized>(
        _trace: &Self::Trace,
        _progress: &EeI16BacktraceProgress,
        _row: usize,
        _column: usize,
        _random: &R,
    ) -> Self::AttemptStart {
    }

    fn random_state<R: EeI16BacktraceRandomSource + ?Sized>(_random: &R) -> u32 {
        0
    }

    fn record_attempt(
        _trace: &mut Self::Trace,
        _progress: &EeI16BacktraceProgress,
        _attempt_start: Self::AttemptStart,
        _candidate_index: usize,
        _candidate: EeI16Candidate,
        _random_next_u32: u32,
        _backtrace_seed: u32,
        _post_backtrace_seed: u32,
        _random_state_before_backtrace: u32,
        _random_state_after_backtrace: u32,
        _random_state_after_reseed: u32,
        _run: &BacktraceRun,
    ) {
    }

    fn finish(
        _trace: Self::Trace,
        progress: &mut EeI16BacktraceProgress,
        returned: bool,
        _before_cural: usize,
        _before_done: bool,
        result: Option<EeI16BacktraceResult>,
    ) -> Self::Output {
        progress.current_result = None;
        EeI16ProductionNextAlignmentOutcome { returned, result }
    }
}

impl<S: GenomeHitScoring + ?Sized> EeI16BacktraceRunner<'_, '_, S> {
    pub fn next_alignment<R: EeI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeI16NextAlignmentEvent {
        self.next_alignment_impl::<FullStateNextAlignment, R>(minimum_score, random)
    }

    pub fn next_alignment_production<R: EeI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeI16ProductionNextAlignmentOutcome {
        self.next_alignment_impl::<ProductionNextAlignment, R>(minimum_score, random)
    }

    fn next_alignment_impl<M, R>(&mut self, minimum_score: i64, random: &mut R) -> M::Output
    where
        M: EeI16NextAlignmentMode,
        R: EeI16BacktraceRandomSource + ?Sized,
    {
        let call_index = self.calls;
        self.calls = self.calls.wrapping_add(1);
        let before_cural = self.cural;
        let before_done = self.done();
        let mut trace = M::begin(self, call_index, before_cural, before_done);

        if before_done {
            self.current_result = None;
            return M::finish(trace, self, false, before_cural, before_done, None);
        }

        let candidate_count = self.candidates.len();
        let mut returned = false;
        let mut result = None;

        while self.cural < candidate_count {
            let candidate_index = self.cural;
            let candidate = self.candidates[candidate_index];
            if candidate.score < minimum_score {
                self.candidates[candidate_index].fate = EE_I16_BT_CAND_FATE_FILTERED_SCORE;
                self.filtered_scores = self.filtered_scores.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let row = candidate.row;
            let column = candidate.column;
            if self.reset[row] && self.reported_through(row, column) {
                self.candidates[candidate_index].fate = EE_I16_BT_CAND_FATE_FILTERED_START;
                self.filtered_starts = self.filtered_starts.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let attempt_start = M::before_attempt(&trace, self, row, column, random);
            let random_next_u32 = random.next_u32();
            let backtrace_seed = random_next_u32.wrapping_add(1);
            let random_state_before_backtrace = M::random_state(random);
            self.current_result = None;
            let run = self.backtrace(candidate.score, row, column, random);
            let random_state_after_backtrace = M::random_state(random);
            let post_backtrace_seed = backtrace_seed;
            random.init(post_backtrace_seed);
            let random_state_after_reseed = M::random_state(random);

            M::record_attempt(
                &mut trace,
                self,
                attempt_start,
                candidate_index,
                candidate,
                random_next_u32,
                backtrace_seed,
                post_backtrace_seed,
                random_state_before_backtrace,
                random_state_after_backtrace,
                random_state_after_reseed,
                &run,
            );

            if run.returned {
                self.candidates[candidate_index].fate = EE_I16_BT_CAND_FATE_SUCCEEDED;
                result = run.result;
                returned = true;
                break;
            }

            self.candidates[candidate_index].fate = EE_I16_BT_CAND_FATE_FAILED;
            self.current_result = None;
            self.cural += 1;
        }

        if returned {
            if self.orientation == Orientation::ReverseComplement {
                if let Some(result) = &mut result {
                    invert_edit_positions(&mut result.edits, result.read_extent);
                }
            }
            self.cural += 1;
        }

        M::finish(trace, self, returned, before_cural, before_done, result)
    }

    fn backtrace<R: EeI16BacktraceRandomSource + ?Sized>(
        &mut self,
        expected_score: i64,
        mut row: usize,
        mut column: usize,
        _random: &mut R,
    ) -> BacktraceRun {
        self.metrics.backtraces = self.metrics.backtraces.wrapping_add(1);
        self.branch_stack.clear();
        self.backtrace_cells.clear();

        let oriented = self.read_profile.oriented(self.orientation);
        let row_count = self.matrix.row_count;
        let original_column = column;
        let mut score = EeI16BacktraceScore::default();
        let mut gaps = 0_usize;
        let mut read_gaps = 0_usize;
        let mut reference_gaps = 0_usize;
        let trim_end = row_count - row - 1;
        let trim_begin;
        let mut cell_type = EeI16BacktraceCellType::H;
        let mut edits = Vec::new();
        let mut nbts = 0_usize;

        loop {
            self.metrics.backtrace_cells = self.metrics.backtrace_cells.wrapping_add(1);
            nbts = nbts.wrapping_add(1);
            let analysis_read = oriented.read[self.read_profile.rdi + row];
            let reference_mask = self.reference_masks[column];
            let analysis_quality = oriented.qualities[row];

            if !self.reset[row] {
                self.reset_row(row);
            }

            let reported_through = self.reported_through(row, column);
            let mut can_move_through = !reported_through;
            let mut empty = false;
            let mut branch = false;
            let mut transition = Transition::Diagonal;

            if !reported_through && row > 0 {
                let row_from_end = row_count - row - 1;
                let gap_barrier = self.scoring.gap_barrier() as usize;
                let gaps_allowed = row >= gap_barrier && row_from_end >= gap_barrier;

                match cell_type {
                    EeI16BacktraceCellType::E => {
                        let current_score = self.e_score(row, column);
                        let h_left = self.h_score(row, column - 1);
                        let e_left = self.e_score(row, column - 1);
                        let mut mask = 0_u8;
                        if h_left > i64::MIN
                            && h_left - self.scoring.read_gap_open() == current_score
                        {
                            mask |= 1 << 0;
                        }
                        if e_left > i64::MIN
                            && e_left - self.scoring.read_gap_extend() == current_score
                        {
                            mask |= 1 << 1;
                        }
                        let original_mask = mask;
                        if self.e_mask_is_set(row, column) {
                            mask = ((self.masks[row][column] >> 8) & 3) as u8;
                        }
                        match mask {
                            3 => {
                                transition = Transition::ReadGapOpen;
                                self.set_e_mask(row, column, 2);
                                branch = true;
                            }
                            2 => {
                                transition = Transition::ReadGapExtend;
                                self.set_e_mask(row, column, 0);
                            }
                            1 => {
                                transition = Transition::ReadGapOpen;
                                self.set_e_mask(row, column, 0);
                            }
                            _ => {
                                empty = true;
                                can_move_through = original_mask == 0;
                            }
                        }
                    }
                    EeI16BacktraceCellType::F => {
                        let h_up = self.h_score(row - 1, column);
                        let f_up = self.f_score(row - 1, column);
                        let current_score = self.f_score(row, column);
                        let mut mask = 0_u8;
                        if h_up > i64::MIN
                            && h_up - self.scoring.reference_gap_open() == current_score
                        {
                            mask |= 1 << 0;
                        }
                        if f_up > i64::MIN
                            && f_up - self.scoring.reference_gap_extend() == current_score
                        {
                            mask |= 1 << 1;
                        }
                        let original_mask = mask;
                        if self.f_mask_is_set(row, column) {
                            mask = ((self.masks[row][column] >> 11) & 3) as u8;
                        }
                        match mask {
                            3 => {
                                transition = Transition::ReferenceGapOpen;
                                self.set_f_mask(row, column, 2);
                                branch = true;
                            }
                            2 => {
                                transition = Transition::ReferenceGapExtend;
                                self.set_f_mask(row, column, 0);
                            }
                            1 => {
                                transition = Transition::ReferenceGapOpen;
                                self.set_f_mask(row, column, 0);
                            }
                            _ => {
                                empty = true;
                                can_move_through = original_mask == 0;
                            }
                        }
                    }
                    EeI16BacktraceCellType::H => {
                        let current_score = self.h_score(row, column);
                        let f_up = self.f_score(row - 1, column);
                        let h_up = self.h_score(row - 1, column);
                        let h_left = if column > 0 {
                            self.h_score(row, column - 1)
                        } else {
                            i64::MIN
                        };
                        let e_left = if column > 0 {
                            self.e_score(row, column - 1)
                        } else {
                            i64::MIN
                        };
                        let h_up_left = if column > 0 {
                            self.h_score(row - 1, column - 1)
                        } else {
                            i64::MIN
                        };
                        let diagonal_score = self.scoring.score(
                            analysis_read,
                            reference_mask,
                            analysis_quality.wrapping_sub(33),
                        );
                        let mut mask = 0_u8;
                        if gaps_allowed {
                            if h_up > i64::MIN
                                && current_score == h_up - self.scoring.reference_gap_open()
                            {
                                mask |= 1 << 0;
                            }
                            if h_left > i64::MIN
                                && current_score == h_left - self.scoring.read_gap_open()
                            {
                                mask |= 1 << 1;
                            }
                            if f_up > i64::MIN
                                && current_score == f_up - self.scoring.reference_gap_extend()
                            {
                                mask |= 1 << 2;
                            }
                            if e_left > i64::MIN
                                && current_score == e_left - self.scoring.read_gap_extend()
                            {
                                mask |= 1 << 3;
                            }
                        }
                        if h_up_left > i64::MIN && current_score == h_up_left + diagonal_score {
                            mask |= 1 << 4;
                        }
                        let original_mask = mask;
                        if self.h_mask_is_set(row, column) {
                            mask = ((self.masks[row][column] >> 2) & 31) as u8;
                        }

                        let option_count = mask.count_ones();
                        let selection = if option_count == 1 {
                            let selection = mask.trailing_zeros() as u8;
                            self.set_h_mask(row, column, 0);
                            Some(selection)
                        } else if option_count > 1 {
                            let selection = if mask & 16 != 0 {
                                4
                            } else if mask & 1 != 0 {
                                0
                            } else if mask & 4 != 0 {
                                2
                            } else if mask & 2 != 0 {
                                1
                            } else {
                                3
                            };
                            mask &= !(1 << selection);
                            self.set_h_mask(row, column, mask);
                            branch = true;
                            Some(selection)
                        } else {
                            None
                        };

                        if let Some(selection) = selection {
                            transition = match selection {
                                4 => Transition::Diagonal,
                                0 => Transition::ReferenceGapOpen,
                                1 => Transition::ReadGapOpen,
                                2 => Transition::ReferenceGapExtend,
                                3 => Transition::ReadGapExtend,
                                _ => unreachable!(),
                            };
                        } else {
                            empty = true;
                            can_move_through = original_mask == 0;
                        }
                    }
                }
            }

            self.set_reported_through(row, column);

            if !can_move_through {
                if let Some(frame) = self.branch_stack.pop() {
                    self.backtrace_cells.truncate(frame.cell_count);
                    edits.truncate(frame.edit_count);
                    row = frame.row;
                    column = frame.column;
                    gaps = frame.gaps;
                    read_gaps = frame.read_gaps;
                    reference_gaps = frame.reference_gaps;
                    score = frame.score;
                    cell_type = frame.cell_type;
                    continue;
                }
                self.metrics.backtrace_failures = self.metrics.backtrace_failures.wrapping_add(1);
                return BacktraceRun::failed(nbts);
            }

            if empty || row == 0 {
                self.backtrace_cells.push((row, column));
                trim_begin = row;
                break;
            }

            if branch {
                let edit_count = edits.len();
                let cell_count = self.backtrace_cells.len();
                self.branch_stack.push(EeI16BacktraceFrame {
                    edit_count,
                    ambiguous_edit_count: 0,
                    cell_count,
                    row,
                    column,
                    gaps,
                    read_gaps,
                    reference_gaps,
                    score,
                    cell_type,
                });
            }
            self.backtrace_cells.push((row, column));

            match transition {
                Transition::Diagonal => {
                    let read_character = oriented.read[row];
                    let reference_character_mask = self.reference_masks[column];
                    let matched = matches_ex(read_character, reference_character_mask);
                    cell_type = EeI16BacktraceCellType::H;
                    if matched != 1 {
                        edits.push(EeI16BacktraceEdit {
                            edit_type: EeI16BacktraceEditType::Mismatch,
                            position: row as u32,
                            reference_character: mask_to_dna(reference_character_mask),
                            read_character: read_to_dna(read_character),
                        });
                        let penalty = self
                            .scoring
                            .score(
                                oriented.read[self.read_profile.rdi + row],
                                reference_character_mask,
                                oriented.qualities[self.read_profile.rdi + row].wrapping_sub(33),
                            )
                            .wrapping_neg();
                        score.score = score.score.wrapping_sub(penalty);
                    } else {
                        score.score = score.score.wrapping_add(self.scoring.match_bonus());
                    }
                    if matched == -1 {
                        score.ns = score.ns.wrapping_add(1);
                    }
                    row -= 1;
                    column -= 1;
                }
                Transition::ReferenceGapOpen => {
                    edits.push(EeI16BacktraceEdit {
                        edit_type: EeI16BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = EeI16BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.reference_gap_open());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReferenceGapExtend => {
                    edits.push(EeI16BacktraceEdit {
                        edit_type: EeI16BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = EeI16BacktraceCellType::F;
                    score.score = score
                        .score
                        .wrapping_sub(self.scoring.reference_gap_extend());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReadGapOpen => {
                    edits.push(EeI16BacktraceEdit {
                        edit_type: EeI16BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = EeI16BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.read_gap_open());
                    gaps += 1;
                    read_gaps += 1;
                }
                Transition::ReadGapExtend => {
                    edits.push(EeI16BacktraceEdit {
                        edit_type: EeI16BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = EeI16BacktraceCellType::E;
                    score.score = score.score.wrapping_sub(self.scoring.read_gap_extend());
                    gaps += 1;
                    read_gaps += 1;
                }
            }
        }

        let overlapped_core_diagonal = self.backtrace_cells.iter().any(|&(rw, cl)| {
            let diagonal = (cl.wrapping_sub(rw) as i64 as u64)
                .wrapping_add(self.rectangle.triml as u64) as i64;
            diagonal >= 0
                && (diagonal as usize) >= self.rectangle.corel
                && (diagonal as usize) <= self.rectangle.corer
        });
        if !overlapped_core_diagonal {
            self.metrics.core_rejections = self.metrics.core_rejections.wrapping_add(1);
            return BacktraceRun::failed(nbts);
        }

        let final_read = oriented.read[self.read_profile.rdi + row];
        let final_reference_mask = self.reference_masks[column];
        let final_match = matches_ex(final_read, final_reference_mask);
        if final_match != 1 {
            edits.push(EeI16BacktraceEdit {
                edit_type: EeI16BacktraceEditType::Mismatch,
                position: row as u32,
                reference_character: mask_to_dna(final_reference_mask),
                read_character: read_to_dna(final_read),
            });
            let penalty = self
                .scoring
                .score(
                    final_read,
                    final_reference_mask,
                    oriented.qualities[self.read_profile.rdi + row].wrapping_sub(33),
                )
                .wrapping_neg();
            score.score = score.score.wrapping_sub(penalty);
        } else {
            score.score = score.score.wrapping_add(self.scoring.match_bonus());
        }
        if final_match == -1 {
            score.ns = score.ns.wrapping_add(1);
        }
        if score.ns as i64 > i64::from(self.read_profile.n_ceil) {
            self.metrics.n_rejections = self.metrics.n_rejections.wrapping_add(1);
            return BacktraceRun::failed(nbts);
        }

        edits.reverse();
        score.gaps = gaps;
        debug_assert_eq!(score.score, expected_score);
        debug_assert!(gaps <= self.read_gap_limit.wrapping_add(self.reference_gap_limit));

        let trim5_soft = if self.orientation == Orientation::Forward {
            trim_begin
        } else {
            trim_end
        };
        let trim3_soft = if self.orientation == Orientation::Forward {
            trim_end
        } else {
            trim_begin
        };
        if trim5_soft > 0 {
            for edit in &mut edits {
                edit.position = edit.position.wrapping_sub(trim5_soft as u32);
            }
        }
        let read_len = row_count;
        let read_extent = read_len.wrapping_sub(trim5_soft).wrapping_sub(trim3_soft);
        let reference_extent = read_extent
            .wrapping_sub(reference_gaps)
            .wrapping_add(read_gaps);
        let reference_ns = self.reference_masks[column..=original_column]
            .iter()
            .filter(|mask| **mask > 15)
            .count();
        let reference_offset = self.rectangle.refl.wrapping_add(column as i64);

        let result = EeI16BacktraceResult {
            score: score.score,
            gaps,
            ns: score.ns,
            raw_reference_offset: column,
            reference_id: self.reference_id,
            reference_offset,
            total_reference_len: self.total_reference_len,
            orientation: self.orientation,
            read_len,
            read_extent,
            reference_extent,
            trim5_soft,
            trim3_soft,
            trim5_hard: 0,
            trim3_hard: 0,
            reference_ns,
            edits,
        };
        self.metrics.backtrace_successes = self.metrics.backtrace_successes.wrapping_add(1);
        BacktraceRun {
            returned: true,
            nbts,
            result: Some(result),
        }
    }

    fn e_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.e(row, column)) - EE_I16_SCORE_OFFSET
    }

    fn f_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.f(row, column)) - EE_I16_SCORE_OFFSET
    }

    fn h_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.h(row, column)) - EE_I16_SCORE_OFFSET
    }

    fn set_reported_through(&mut self, row: usize, column: usize) {
        self.masks[row][column] |= REPORTED_THROUGH_BIT;
    }

    fn h_mask_is_set(&self, row: usize, column: usize) -> bool {
        self.masks[row][column] & H_MASK_SET_BIT != 0
    }

    fn set_h_mask(&mut self, row: usize, column: usize, mask: u8) {
        // Preserve pristine `masks_[row][col] &= ~(31 << 1)`, including its
        // source-level bit range.
        self.masks[row][column] &= !(31_u16 << 1);
        self.masks[row][column] |= H_MASK_SET_BIT | (u16::from(mask) << 2);
    }

    fn e_mask_is_set(&self, row: usize, column: usize) -> bool {
        self.masks[row][column] & E_MASK_SET_BIT != 0
    }

    fn set_e_mask(&mut self, row: usize, column: usize, mask: u8) {
        self.masks[row][column] &= !(7_u16 << 7);
        self.masks[row][column] |= E_MASK_SET_BIT | (u16::from(mask) << 8);
    }

    fn f_mask_is_set(&self, row: usize, column: usize) -> bool {
        self.masks[row][column] & F_MASK_SET_BIT != 0
    }

    fn set_f_mask(&mut self, row: usize, column: usize, mask: u8) {
        self.masks[row][column] &= !(7_u16 << 10);
        self.masks[row][column] |= F_MASK_SET_BIT | (u16::from(mask) << 11);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transition {
    Diagonal,
    ReferenceGapOpen,
    ReadGapOpen,
    ReadGapExtend,
    ReferenceGapExtend,
}

struct BacktraceRun {
    returned: bool,
    nbts: usize,
    result: Option<EeI16BacktraceResult>,
}

impl BacktraceRun {
    fn failed(nbts: usize) -> Self {
        Self {
            returned: false,
            nbts,
            result: None,
        }
    }
}

fn matches_ex(read_character: u8, reference_mask: u8) -> i8 {
    if reference_mask >= 16 || read_character > 3 {
        -1
    } else if reference_mask & (1 << read_character) != 0 {
        1
    } else {
        0
    }
}

fn read_to_dna(read_character: u8) -> u8 {
    READ_DNA[usize::from(read_character)]
}

fn mask_to_dna(reference_mask: u8) -> u8 {
    MASK_TO_DNA[usize::from(reference_mask)]
}

fn invert_edit_positions(edits: &mut [EeI16BacktraceEdit], read_extent: usize) {
    edits.reverse();
    for edit in edits {
        edit.position = if edit.edit_type == EeI16BacktraceEditType::ReadGap
            || edit.edit_type == EeI16BacktraceEditType::Splice
        {
            read_extent.wrapping_sub(edit.position as usize) as u32
        } else {
            read_extent
                .wrapping_sub(edit.position as usize)
                .wrapping_sub(1) as u32
        };
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EeI16BacktraceCellType, EeI16BacktraceFrame, EeI16BacktraceMetrics, EeI16BacktraceProgress,
        EeI16BacktraceScore,
    };
    use crate::bowtie2_dp::DpReadProfile;
    use crate::bowtie2_dp_ee_i16::{
        EeI16DenseAlignInput, align_end_to_end_sse_i16_dense_non_checkpoint,
    };
    use crate::genome_hit::{GenomeHitScoring, Orientation};

    struct TestScoring;

    impl GenomeHitScoring for TestScoring {
        fn score(&self, read_base: u8, reference_mask: u8, _phred_quality: u8) -> i64 {
            if reference_mask & (1 << read_base) != 0 {
                0
            } else {
                -6
            }
        }

        fn soft_clip_penalty(&self, _ascii_quality: u8) -> i64 {
            0
        }

        fn match_bonus(&self) -> i64 {
            0
        }

        fn read_gap_open(&self) -> i64 {
            8
        }

        fn read_gap_extend(&self) -> i64 {
            3
        }

        fn reference_gap_open(&self) -> i64 {
            8
        }

        fn reference_gap_extend(&self) -> i64 {
            3
        }

        fn gap_barrier(&self) -> i32 {
            4
        }

        fn canonical_splice_penalty(&self, _intron_len: u32) -> i64 {
            0
        }

        fn noncanonical_splice_penalty(&self, _intron_len: u32) -> i64 {
            0
        }

        fn conflicting_splice_penalty(&self) -> i64 {
            0
        }

        fn max_read_gaps(&self, _minimum_score: i64, _read_len: usize) -> i32 {
            0
        }

        fn max_reference_gaps(&self, _minimum_score: i64, _read_len: usize) -> i32 {
            0
        }
    }

    #[test]
    fn production_progress_moves_canonical_candidates_without_reallocation() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 8];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
        let read_profile = DpReadProfile {
            forward_read: &read,
            reverse_read: &read,
            forward_qualities: &qualities,
            reverse_qualities: &qualities,
            rdi: 0,
            rdf: read.len(),
            n_ceil: read.len() as i32,
            scoring_attached: true,
            read_sse16: false,
            initialized_read: true,
            sse_u8_forward_built: false,
            sse_u8_reverse_built: false,
            sse_i16_forward_built: false,
            sse_i16_reverse_built: false,
        };
        let scoring = TestScoring;
        let mut input = EeI16DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            -30,
            read.len() + 1,
        );
        input.enable8 = false;
        let mut alignment = align_end_to_end_sse_i16_dense_non_checkpoint(input, &scoring)
            .expect("selected EE/I16 fixture");
        assert!(!alignment.candidates.is_empty());

        let expected = alignment.candidates.clone();
        let candidate_ptr = alignment.candidates.as_ptr();
        let candidate_len = alignment.candidates.len();
        let candidate_capacity = alignment.candidates.capacity();

        let progress = EeI16BacktraceProgress::from_alignment_mut(&mut alignment)
            .expect("valid production progress");

        assert!(alignment.candidates.is_empty());
        assert_eq!(progress.candidates.as_ptr(), candidate_ptr);
        assert_eq!(progress.candidates.len(), candidate_len);
        assert_eq!(progress.candidates.capacity(), candidate_capacity);
        assert_eq!(progress.candidates, expected);
    }

    #[test]
    fn production_reinitialize_retains_dense_backtrace_working_allocations() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 8];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
        let read_profile = DpReadProfile {
            forward_read: &read,
            reverse_read: &read,
            forward_qualities: &qualities,
            reverse_qualities: &qualities,
            rdi: 0,
            rdf: read.len(),
            n_ceil: read.len() as i32,
            scoring_attached: true,
            read_sse16: false,
            initialized_read: true,
            sse_u8_forward_built: false,
            sse_u8_reverse_built: false,
            sse_i16_forward_built: false,
            sse_i16_reverse_built: false,
        };
        let scoring = TestScoring;
        let mut input = EeI16DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            -30,
            read.len() + 1,
        );
        input.enable8 = false;
        let mut first_alignment = align_end_to_end_sse_i16_dense_non_checkpoint(input, &scoring)
            .expect("selected first EE/I16 fixture");
        let mut progress = EeI16BacktraceProgress::from_alignment_production(&mut first_alignment)
            .expect("valid first production progress");

        for row in 0..read.len() {
            assert!(progress.preset_reported_through(row, reference_masks.len() - 1));
        }
        progress.branch_stack.reserve(8);
        progress.branch_stack.push(EeI16BacktraceFrame {
            edit_count: 1,
            ambiguous_edit_count: 2,
            cell_count: 3,
            row: 4,
            column: 5,
            gaps: 6,
            read_gaps: 7,
            reference_gaps: 8,
            score: EeI16BacktraceScore {
                score: -9,
                gaps: 10,
                ns: 11,
            },
            cell_type: EeI16BacktraceCellType::H,
        });
        progress.backtrace_cells.reserve(8);
        progress.backtrace_cells.push((3, 4));
        progress.completed_candidates.reserve(8);
        progress.completed_candidates.push(progress.candidates[0]);
        progress.completed_candidate_successes = 1;
        progress.completed_candidate_failures = 2;
        progress.cural = 1;
        progress.filtered_starts = 3;
        progress.filtered_scores = 4;
        progress.filtered_dominated = 5;
        progress.metrics.backtraces = 6;
        progress.calls = 7;

        let masks_allocation = (progress.masks.as_ptr(), progress.masks.capacity());
        let mask_row_allocations: Vec<_> = progress
            .masks
            .iter()
            .map(|row| (row.as_ptr(), row.capacity()))
            .collect();
        let reset_capacity = progress.reset.capacity();
        let branch_allocation = (
            progress.branch_stack.as_ptr(),
            progress.branch_stack.capacity(),
        );
        let cells_allocation = (
            progress.backtrace_cells.as_ptr(),
            progress.backtrace_cells.capacity(),
        );
        let completed_allocation = (
            progress.completed_candidates.as_ptr(),
            progress.completed_candidates.capacity(),
        );
        assert!(
            mask_row_allocations
                .iter()
                .all(|(_, capacity)| *capacity >= reference_masks.len())
        );
        assert!(branch_allocation.1 > 0);
        assert!(cells_allocation.1 > 0);
        assert!(completed_allocation.1 > 0);

        let mut second_alignment = align_end_to_end_sse_i16_dense_non_checkpoint(input, &scoring)
            .expect("selected second EE/I16 fixture");
        let expected_candidates = second_alignment.candidates.clone();
        progress = EeI16BacktraceProgress::from_alignment_production_reusing(
            &mut second_alignment,
            Some(progress),
        )
        .expect("valid reused production progress");

        assert!(second_alignment.candidates.is_empty());
        assert_eq!(progress.candidates, expected_candidates);
        assert_eq!(
            (progress.masks.as_ptr(), progress.masks.capacity()),
            masks_allocation
        );
        assert_eq!(
            progress
                .masks
                .iter()
                .map(|row| (row.as_ptr(), row.capacity()))
                .collect::<Vec<_>>(),
            mask_row_allocations
        );
        assert_eq!(progress.reset.capacity(), reset_capacity);
        assert_eq!(
            (
                progress.branch_stack.as_ptr(),
                progress.branch_stack.capacity()
            ),
            branch_allocation
        );
        assert_eq!(
            (
                progress.backtrace_cells.as_ptr(),
                progress.backtrace_cells.capacity()
            ),
            cells_allocation
        );
        assert_eq!(
            (
                progress.completed_candidates.as_ptr(),
                progress.completed_candidates.capacity()
            ),
            completed_allocation
        );
        assert!(progress.masks.iter().all(Vec::is_empty));
        assert!(progress.reset.iter().all(|reset| !reset));
        assert!(progress.branch_stack.is_empty());
        assert!(progress.backtrace_cells.is_empty());
        assert!(progress.completed_candidates.is_empty());
        assert_eq!(progress.completed_candidate_successes, 0);
        assert_eq!(progress.completed_candidate_failures, 0);
        assert_eq!(progress.cural, 0);
        assert_eq!(progress.filtered_starts, 0);
        assert_eq!(progress.filtered_scores, 0);
        assert_eq!(progress.filtered_dominated, 0);
        assert!(progress.current_result.is_none());
        assert_eq!(progress.metrics, EeI16BacktraceMetrics::default());
        assert_eq!(progress.calls, 0);
    }
}
