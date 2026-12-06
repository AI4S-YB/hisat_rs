//! Pristine end-to-end U8 dense/non-checkpoint backtrace.
//!
//! This module mechanically ports
//! `SwAligner::backtraceNucleotidesEnd2EndSseU8` and the EE/U8 branch of
//! `SwAligner::nextAlignment`. It consumes the existing dense fill matrix and
//! candidates; it does not contain a second fill recurrence.

use std::ops::{Deref, DerefMut};

use crate::bowtie2_dp::{DpReadProfile, DpRect};
use crate::bowtie2_dp_ee_u8::{EeU8Candidate, EeU8DenseAlignment, EeU8DenseMatrix};
use crate::genome_hit::{GenomeHitScoring, GenomeIndex, Orientation};

pub const EE_U8_BT_CAND_FATE_PENDING: i32 = 0;
pub const EE_U8_BT_CAND_FATE_SUCCEEDED: i32 = 1;
pub const EE_U8_BT_CAND_FATE_FAILED: i32 = 2;
pub const EE_U8_BT_CAND_FATE_FILTERED_START: i32 = 3;
pub const EE_U8_BT_CAND_FATE_FILTERED_DOMINATED: i32 = 4;
pub const EE_U8_BT_CAND_FATE_FILTERED_SCORE: i32 = 5;

const EE_U8_SCORE_OFFSET: i64 = 0xff;
const H_MASK_SET_BIT: u16 = 1 << 1;
const E_MASK_SET_BIT: u16 = 1 << 7;
const F_MASK_SET_BIT: u16 = 1 << 10;
const REPORTED_THROUGH_BIT: u16 = 1;
const READ_DNA: &[u8; 5] = b"ACGTN";
const MASK_TO_DNA: &[u8; 17] = b"?ACMGRSVTWYHKDBNN";

/// Minimal interface required by pristine `RandomSource` use in the EE/U8
/// candidate loop. The backtrace's compiled `#if 1` tie order itself consumes
/// no random values.
pub trait EeU8BacktraceRandomSource {
    fn next_u32(&mut self) -> u32;
    fn init(&mut self, seed: u32);
}

pub struct EeU8BacktraceInput<'a, S: GenomeHitScoring + ?Sized> {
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

impl<S: GenomeHitScoring + ?Sized> Copy for EeU8BacktraceInput<'_, S> {}

impl<S: GenomeHitScoring + ?Sized> Clone for EeU8BacktraceInput<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S: GenomeHitScoring + ?Sized> EeU8BacktraceInput<'a, S> {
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
pub enum EeU8BacktraceCellType {
    E,
    F,
    H,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeU8BacktraceScore {
    pub score: i64,
    pub gaps: usize,
    pub ns: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8BacktraceFrame {
    pub edit_count: usize,
    pub ambiguous_edit_count: usize,
    pub cell_count: usize,
    pub row: usize,
    pub column: usize,
    pub gaps: usize,
    pub read_gaps: usize,
    pub reference_gaps: usize,
    pub score: EeU8BacktraceScore,
    pub cell_type: EeU8BacktraceCellType,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EeU8BacktraceEditType {
    ReadGap = 1,
    ReferenceGap = 2,
    Mismatch = 3,
    Snp = 4,
    Splice = 5,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8BacktraceEdit {
    pub edit_type: EeU8BacktraceEditType,
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8BacktraceResult {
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
    pub edits: Vec<EeU8BacktraceEdit>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeU8BacktraceMetrics {
    pub backtraces: u64,
    pub backtrace_cells: u64,
    pub backtrace_successes: u64,
    pub backtrace_failures: u64,
    pub core_rejections: u64,
    pub n_rejections: u64,
}

impl EeU8BacktraceMetrics {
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
pub struct EeU8BacktraceAttemptEvent {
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
    pub start_reported_before: bool,
    pub start_reported_after: bool,
    pub branch_stack_after: usize,
    pub backtrace_cells_after: usize,
    pub result: Option<EeU8BacktraceResult>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EeU8CandidateOutcome {
    Success,
    Failure,
    FilteredStart,
    FilteredDominated,
    FilteredScore,
}

impl EeU8CandidateOutcome {
    pub const fn from_fate(fate: i32) -> Option<Self> {
        match fate {
            EE_U8_BT_CAND_FATE_SUCCEEDED => Some(Self::Success),
            EE_U8_BT_CAND_FATE_FAILED => Some(Self::Failure),
            EE_U8_BT_CAND_FATE_FILTERED_START => Some(Self::FilteredStart),
            EE_U8_BT_CAND_FATE_FILTERED_DOMINATED => Some(Self::FilteredDominated),
            EE_U8_BT_CAND_FATE_FILTERED_SCORE => Some(Self::FilteredScore),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8CandidateSelectionEvent {
    pub index: usize,
    pub candidate: EeU8Candidate,
    pub outcome: EeU8CandidateOutcome,
    pub attempt: Option<EeU8BacktraceAttemptEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8NextAlignmentEvent {
    pub call_index: usize,
    pub returned: bool,
    pub before_cural: usize,
    pub after_cural: usize,
    pub before_done: bool,
    pub after_done: bool,
    pub reported_before: usize,
    pub reported_after: usize,
    pub selections: Vec<EeU8CandidateSelectionEvent>,
    pub result: Option<EeU8BacktraceResult>,
}

impl EeU8NextAlignmentEvent {
    pub fn attempt_count(&self) -> usize {
        self.selections
            .iter()
            .filter(|selection| selection.attempt.is_some())
            .count()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct EeU8ProductionNextAlignmentOutcome {
    pub returned: bool,
    pub result: Option<EeU8BacktraceResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8BacktraceProgress {
    pub masks: Vec<Vec<u16>>,
    pub reset: Vec<bool>,
    pub branch_stack: Vec<EeU8BacktraceFrame>,
    pub backtrace_cells: Vec<(usize, usize)>,
    pub candidates: Vec<EeU8Candidate>,
    pub completed_candidates: Vec<EeU8Candidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub cural: usize,
    pub filtered_starts: u64,
    pub filtered_scores: u64,
    pub filtered_dominated: u64,
    pub current_result: Option<EeU8BacktraceResult>,
    pub metrics: EeU8BacktraceMetrics,
    pub calls: usize,
}

impl EeU8BacktraceProgress {
    pub fn from_alignment(alignment: &EeU8DenseAlignment) -> Option<Self> {
        if !Self::alignment_is_valid(alignment) {
            return None;
        }

        Some(Self::with_candidates(
            alignment,
            alignment.candidates.clone(),
        ))
    }

    pub fn from_alignment_production(alignment: &mut EeU8DenseAlignment) -> Option<Self> {
        if !Self::alignment_is_valid(alignment) {
            return None;
        }

        let candidates = std::mem::take(&mut alignment.candidates);
        Some(Self::with_candidates(alignment, candidates))
    }

    /// Move the current alignment's candidates into a production progress
    /// owner while retaining the previous problem's backtrace allocations.
    pub fn from_alignment_production_reusing(
        alignment: &mut EeU8DenseAlignment,
        reusable: Option<Self>,
    ) -> Option<Self> {
        if !Self::alignment_is_valid(alignment) {
            return None;
        }

        let candidates = std::mem::take(&mut alignment.candidates);
        let mut progress = reusable.unwrap_or_else(|| Self::with_candidates(alignment, Vec::new()));
        progress.reinitialize(
            alignment.matrix.row_count,
            alignment.matrix.column_count,
            candidates,
        );
        Some(progress)
    }

    fn alignment_is_valid(alignment: &EeU8DenseAlignment) -> bool {
        alignment.aligned
            && alignment.sse8_succeeded
            && !alignment.sse16_succeeded
            && !alignment.candidates.is_empty()
            && alignment.candidates.iter().all(|candidate| {
                candidate.row < alignment.matrix.row_count
                    && candidate.column < alignment.matrix.column_count
            })
    }

    fn with_candidates(alignment: &EeU8DenseAlignment, candidates: Vec<EeU8Candidate>) -> Self {
        Self {
            masks: vec![Vec::new(); alignment.matrix.row_count],
            reset: vec![false; alignment.matrix.row_count],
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
            metrics: EeU8BacktraceMetrics::default(),
            calls: 0,
        }
    }

    /// Reset per-problem state without releasing the dense backtrace owners.
    pub fn reinitialize(
        &mut self,
        row_count: usize,
        _column_count: usize,
        candidates: Vec<EeU8Candidate>,
    ) {
        if self.masks.len() < row_count {
            self.masks.resize_with(row_count, Vec::new);
        }
        for masks in self.masks.iter_mut().take(row_count) {
            masks.clear();
        }

        self.reset.resize(row_count, false);
        self.reset.fill(false);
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
        self.metrics = EeU8BacktraceMetrics::default();
        self.calls = 0;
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

    fn reset_row(&mut self, row: usize, column_count: usize) {
        if self.reset[row] {
            return;
        }

        let masks = &mut self.masks[row];
        masks.clear();
        masks.resize(column_count, 0);
        masks.fill(0);
        self.reset[row] = true;
    }

    pub fn next_alignment<S, R>(
        &mut self,
        alignment: &EeU8DenseAlignment,
        input: EeU8BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<EeU8NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeU8BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_after_candidate_move(alignment, &input) {
            return None;
        }
        let mut runner = EeU8BacktraceRunner {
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
        alignment: &EeU8DenseAlignment,
        input: EeU8BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<EeU8ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeU8BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_after_candidate_move(alignment, &input) {
            return None;
        }
        let mut runner = EeU8BacktraceRunner {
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
        alignment: &EeU8DenseAlignment,
        input: &EeU8BacktraceInput<'_, S>,
    ) -> bool {
        self.context_without_candidates_is_compatible(alignment, input)
            && self.candidates.len() == alignment.candidates.len()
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

    fn context_is_compatible_after_candidate_move<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &EeU8DenseAlignment,
        input: &EeU8BacktraceInput<'_, S>,
    ) -> bool {
        self.context_without_candidates_is_compatible(alignment, input)
            && (alignment.candidates.is_empty()
                || (self.candidates.len() == alignment.candidates.len()
                    && self.candidates.iter().zip(&alignment.candidates).all(
                        |(progress, gathered)| {
                            progress.row == gathered.row
                                && progress.column == gathered.column
                                && progress.score == gathered.score
                        },
                    )))
    }

    fn context_without_candidates_is_compatible<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &EeU8DenseAlignment,
        input: &EeU8BacktraceInput<'_, S>,
    ) -> bool {
        let row_count = input.read_profile.dp_rows();
        let oriented = input.read_profile.oriented(input.orientation);
        alignment.aligned
            && alignment.sse8_succeeded
            && !alignment.sse16_succeeded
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
}

/// Borrowing compatibility facade for direct fill/backtrace users. Runtime
/// owners should store `EeU8BacktraceProgress` and pass the current matrix and
/// problem context to each call.
pub struct EeU8BacktraceState<'a, S: GenomeHitScoring + ?Sized> {
    alignment: &'a EeU8DenseAlignment,
    input: EeU8BacktraceInput<'a, S>,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub progress: EeU8BacktraceProgress,
}

impl<'a, S: GenomeHitScoring + ?Sized> EeU8BacktraceState<'a, S> {
    pub fn new(
        alignment: &'a EeU8DenseAlignment,
        input: EeU8BacktraceInput<'a, S>,
    ) -> Option<Self> {
        let progress = EeU8BacktraceProgress::from_alignment(alignment)?;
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

    pub fn matrix(&self) -> &EeU8DenseMatrix {
        &self.alignment.matrix
    }

    pub fn next_alignment<R: EeU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeU8NextAlignmentEvent {
        self.progress
            .next_alignment(self.alignment, self.input, minimum_score, random)
            .expect("validated EE/U8 backtrace context remains compatible")
    }

    pub fn next_alignment_production<R: EeU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeU8ProductionNextAlignmentOutcome {
        self.progress
            .next_alignment_production(self.alignment, self.input, minimum_score, random)
            .expect("validated EE/U8 backtrace context remains compatible")
    }
}

impl<S: GenomeHitScoring + ?Sized> Deref for EeU8BacktraceState<'_, S> {
    type Target = EeU8BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        &self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for EeU8BacktraceState<'_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.progress
    }
}

struct EeU8BacktraceRunner<'p, 'a, S: GenomeHitScoring + ?Sized> {
    progress: &'p mut EeU8BacktraceProgress,
    matrix: &'a EeU8DenseMatrix,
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

struct EeU8NextAlignmentControl {
    call_index: usize,
    returned: bool,
    before_cural: usize,
    after_cural: usize,
    before_done: bool,
    after_done: bool,
    attempted: bool,
    result: Option<EeU8BacktraceResult>,
}

struct EeU8LegacyNextAlignmentObserver {
    reported_before: usize,
    attempts: Vec<EeU8BacktraceAttemptEvent>,
}

impl<S: GenomeHitScoring + ?Sized> Deref for EeU8BacktraceRunner<'_, '_, S> {
    type Target = EeU8BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for EeU8BacktraceRunner<'_, '_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> EeU8BacktraceRunner<'_, '_, S> {
    pub fn next_alignment<R: EeU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeU8NextAlignmentEvent {
        let mut observer = EeU8LegacyNextAlignmentObserver {
            reported_before: self.reported_cell_count(),
            attempts: Vec::new(),
        };
        let control = self.next_alignment_control(minimum_score, random, Some(&mut observer));
        if control.before_done || control.attempted {
            self.current_result = control.result;
        }

        let selections = (control.before_cural..control.after_cural)
            .map(|index| {
                let candidate = self.candidates[index];
                EeU8CandidateSelectionEvent {
                    index,
                    candidate,
                    outcome: EeU8CandidateOutcome::from_fate(candidate.fate)
                        .expect("selected EE/U8 candidate must have a terminal fate"),
                    attempt: observer
                        .attempts
                        .iter()
                        .find(|attempt| attempt.candidate_index == index)
                        .cloned(),
                }
            })
            .collect();

        EeU8NextAlignmentEvent {
            call_index: control.call_index,
            returned: control.returned,
            before_cural: control.before_cural,
            after_cural: control.after_cural,
            before_done: control.before_done,
            after_done: control.after_done,
            reported_before: observer.reported_before,
            reported_after: self.reported_cell_count(),
            selections,
            result: self.current_result.clone(),
        }
    }

    pub fn next_alignment_production<R: EeU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> EeU8ProductionNextAlignmentOutcome {
        self.current_result = None;
        let control = self.next_alignment_control(minimum_score, random, None);
        EeU8ProductionNextAlignmentOutcome {
            returned: control.returned,
            result: control.result,
        }
    }

    fn next_alignment_control<R: EeU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
        mut observer: Option<&mut EeU8LegacyNextAlignmentObserver>,
    ) -> EeU8NextAlignmentControl {
        let call_index = self.calls;
        self.calls = self.calls.wrapping_add(1);
        let before_cural = self.cural;
        let before_done = self.done();

        if before_done {
            return EeU8NextAlignmentControl {
                call_index,
                returned: false,
                before_cural,
                after_cural: self.cural,
                before_done,
                after_done: true,
                attempted: false,
                result: None,
            };
        }

        let candidate_count = self.candidates.len();
        let mut off = 0_usize;
        let mut returned = false;
        let mut attempted = false;
        let mut result = None;

        while self.cural < candidate_count {
            let candidate_index = self.cural;
            let candidate = self.candidates[candidate_index];
            if candidate.score < minimum_score {
                self.candidates[candidate_index].fate = EE_U8_BT_CAND_FATE_FILTERED_SCORE;
                self.filtered_scores = self.filtered_scores.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let row = candidate.row;
            let column = candidate.column;
            if self.reset[row] && self.reported_through(row, column) {
                self.candidates[candidate_index].fate = EE_U8_BT_CAND_FATE_FILTERED_START;
                self.filtered_starts = self.filtered_starts.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let off_before = off;
            let start_reported_before = observer
                .as_ref()
                .map(|_| self.reported_through(row, column));
            let random_next_u32 = random.next_u32();
            let backtrace_seed = random_next_u32.wrapping_add(1);
            random.init(backtrace_seed);
            attempted = true;
            let run = self.backtrace(candidate.score, row, column, random);
            if let Some(result) = &run.result {
                off = result.raw_reference_offset;
            }
            let post_backtrace_seed = backtrace_seed.wrapping_add(1);
            random.init(post_backtrace_seed);

            if let Some(observer) = observer.as_mut() {
                observer.attempts.push(EeU8BacktraceAttemptEvent {
                    candidate_index,
                    row,
                    column,
                    candidate_score: candidate.score,
                    returned: run.returned,
                    nbts: run.nbts,
                    off_before,
                    off_after: off,
                    random_next_u32,
                    backtrace_seed,
                    post_backtrace_seed,
                    start_reported_before: start_reported_before
                        .expect("legacy observer captured start state"),
                    start_reported_after: self.reported_through(row, column),
                    branch_stack_after: self.branch_stack.len(),
                    backtrace_cells_after: self.backtrace_cells.len(),
                    result: run.result.clone(),
                });
            }

            if run.returned {
                self.candidates[candidate_index].fate = EE_U8_BT_CAND_FATE_SUCCEEDED;
                result = run.result;
                returned = true;
                break;
            }

            self.candidates[candidate_index].fate = EE_U8_BT_CAND_FATE_FAILED;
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

        EeU8NextAlignmentControl {
            call_index,
            returned,
            before_cural,
            after_cural: self.cural,
            before_done,
            after_done: self.done(),
            attempted,
            result,
        }
    }

    fn backtrace<R: EeU8BacktraceRandomSource + ?Sized>(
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
        let mut score = EeU8BacktraceScore::default();
        let mut gaps = 0_usize;
        let mut read_gaps = 0_usize;
        let mut reference_gaps = 0_usize;
        let trim_end = row_count - row - 1;
        let trim_begin;
        let mut cell_type = EeU8BacktraceCellType::H;
        let mut edits = Vec::new();
        let mut nbts = 0_usize;

        loop {
            self.metrics.backtrace_cells = self.metrics.backtrace_cells.wrapping_add(1);
            nbts = nbts.wrapping_add(1);
            let analysis_read = oriented.read[self.read_profile.rdi + row];
            let reference_mask = self.reference_masks[column];
            let analysis_quality = oriented.qualities[row];

            let column_count = self.matrix.column_count;
            self.progress.reset_row(row, column_count);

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
                    EeU8BacktraceCellType::E => {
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
                    EeU8BacktraceCellType::F => {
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
                    EeU8BacktraceCellType::H => {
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
                self.branch_stack.push(EeU8BacktraceFrame {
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
                    cell_type = EeU8BacktraceCellType::H;
                    if matched != 1 {
                        edits.push(EeU8BacktraceEdit {
                            edit_type: EeU8BacktraceEditType::Mismatch,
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
                    edits.push(EeU8BacktraceEdit {
                        edit_type: EeU8BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = EeU8BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.reference_gap_open());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReferenceGapExtend => {
                    edits.push(EeU8BacktraceEdit {
                        edit_type: EeU8BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = EeU8BacktraceCellType::F;
                    score.score = score
                        .score
                        .wrapping_sub(self.scoring.reference_gap_extend());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReadGapOpen => {
                    edits.push(EeU8BacktraceEdit {
                        edit_type: EeU8BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = EeU8BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.read_gap_open());
                    gaps += 1;
                    read_gaps += 1;
                }
                Transition::ReadGapExtend => {
                    edits.push(EeU8BacktraceEdit {
                        edit_type: EeU8BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = EeU8BacktraceCellType::E;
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
            edits.push(EeU8BacktraceEdit {
                edit_type: EeU8BacktraceEditType::Mismatch,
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

        let result = EeU8BacktraceResult {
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
        i64::from(self.matrix.e(row, column)) - EE_U8_SCORE_OFFSET
    }

    fn f_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.f(row, column)) - EE_U8_SCORE_OFFSET
    }

    fn h_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.h(row, column)) - EE_U8_SCORE_OFFSET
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
    result: Option<EeU8BacktraceResult>,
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

fn invert_edit_positions(edits: &mut [EeU8BacktraceEdit], read_extent: usize) {
    edits.reverse();
    for edit in edits {
        edit.position = if edit.edit_type == EeU8BacktraceEditType::ReadGap
            || edit.edit_type == EeU8BacktraceEditType::Splice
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
        EeU8BacktraceCellType, EeU8BacktraceFrame, EeU8BacktraceInput, EeU8BacktraceMetrics,
        EeU8BacktraceProgress, EeU8BacktraceRandomSource, EeU8BacktraceScore, EeU8BacktraceState,
    };
    use crate::bowtie2_dp::{DpReadProfile, DpReadProfileInput, DpRect};
    use crate::bowtie2_dp_ee_u8::{
        EeU8DenseAlignInput, align_end_to_end_sse_u8_dense_non_checkpoint,
    };
    use crate::genome_hit::{GenomeHitScoring, Orientation};
    use crate::hisat2_scoring::Hisat2CliScoring;

    #[derive(Clone, Copy)]
    struct TestRandomSource {
        last: u32,
    }

    impl EeU8BacktraceRandomSource for TestRandomSource {
        fn next_u32(&mut self) -> u32 {
            self.last = 1_664_525_u32
                .wrapping_mul(self.last)
                .wrapping_add(1_013_904_223);
            let mut result = self.last >> 16;
            self.last = 1_664_525_u32
                .wrapping_mul(self.last)
                .wrapping_add(1_013_904_223);
            result ^= self.last;
            result
        }

        fn init(&mut self, seed: u32) {
            self.last = seed;
        }
    }

    #[test]
    fn reset_row_rebuilds_and_zeroes_the_full_active_width_once() {
        let mut progress = EeU8BacktraceProgress {
            masks: vec![vec![u16::MAX; 3]],
            reset: vec![false],
            branch_stack: Vec::new(),
            backtrace_cells: Vec::new(),
            candidates: Vec::new(),
            completed_candidates: Vec::new(),
            completed_candidate_successes: 0,
            completed_candidate_failures: 0,
            cural: 0,
            filtered_starts: 0,
            filtered_scores: 0,
            filtered_dominated: 0,
            current_result: None,
            metrics: EeU8BacktraceMetrics::default(),
            calls: 0,
        };

        progress.reset_row(0, 5);
        assert_eq!(progress.masks[0], vec![0; 5]);
        assert!(progress.reset[0]);

        progress.masks[0][2] = 17;
        progress.reset_row(0, 7);
        assert_eq!(progress.masks[0], vec![0, 0, 17, 0, 0]);
    }

    #[test]
    fn production_outcome_matches_full_state_without_retaining_result_mirror() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 8];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
        let read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            read.len() as i32,
        ));
        let scoring = Hisat2CliScoring::default();
        let minimum_score = -30;
        let alignment = align_end_to_end_sse_u8_dense_non_checkpoint(
            EeU8DenseAlignInput::new(
                read_profile,
                Orientation::Forward,
                &reference_masks,
                minimum_score,
                read.len() + 1,
            ),
            &scoring,
        )
        .expect("selected EE/U8 fixture");
        assert!(!alignment.candidates.is_empty());

        let rectangle = DpRect {
            refl: 0,
            refr: reference_masks.len() as i64 - 1,
            refl_pretrim: 0,
            refr_pretrim: reference_masks.len() as i64 - 1,
            triml: 0,
            trimr: 0,
            corel: 0,
            corer: reference_masks.len() - 1,
            maxgap: reference_masks.len(),
        };
        let read_gap_limit = usize::try_from(scoring.max_read_gaps(minimum_score, read.len()))
            .expect("fixture read gap limit");
        let reference_gap_limit =
            usize::try_from(scoring.max_reference_gaps(minimum_score, read.len()))
                .expect("fixture reference gap limit");
        let input = EeU8BacktraceInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            rectangle,
            0,
            reference_masks.len() as i64,
            minimum_score,
            read_gap_limit,
            reference_gap_limit,
            &scoring,
        );
        let mut full_state = EeU8BacktraceState::new(&alignment, input).expect("full state");
        let mut production = EeU8BacktraceState::new(&alignment, input).expect("production state");
        let mut full_random = TestRandomSource { last: 73 };
        let mut production_random = full_random;

        loop {
            let event = full_state.next_alignment(minimum_score, &mut full_random);
            let outcome =
                production.next_alignment_production(minimum_score, &mut production_random);

            assert_eq!(outcome.returned, event.returned);
            if outcome.returned {
                assert_eq!(outcome.result, event.result);
            } else {
                assert!(outcome.result.is_none());
            }
            assert_eq!(production_random.last, full_random.last);
            assert!(production.current_result.is_none());

            let mut expected_progress = full_state.progress.clone();
            expected_progress.current_result = None;
            assert_eq!(production.progress, expected_progress);

            if production.done() {
                let done_event = full_state.next_alignment(minimum_score, &mut full_random);
                let done_outcome =
                    production.next_alignment_production(minimum_score, &mut production_random);
                assert!(!done_event.returned);
                assert_eq!(done_outcome.returned, done_event.returned);
                assert!(done_outcome.result.is_none());
                assert!(production.current_result.is_none());
                break;
            }
        }
    }

    #[test]
    fn production_progress_takes_canonical_candidates_without_reallocation() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 8];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
        let read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            read.len() as i32,
        ));
        let scoring = Hisat2CliScoring::default();
        let mut alignment = align_end_to_end_sse_u8_dense_non_checkpoint(
            EeU8DenseAlignInput::new(
                read_profile,
                Orientation::Forward,
                &reference_masks,
                -30,
                read.len() + 1,
            ),
            &scoring,
        )
        .expect("selected EE/U8 fixture");
        assert!(!alignment.candidates.is_empty());

        let legacy_progress =
            EeU8BacktraceProgress::from_alignment(&alignment).expect("valid legacy progress");
        let expected = alignment.candidates.clone();
        let candidate_ptr = alignment.candidates.as_ptr();
        let candidate_len = alignment.candidates.len();
        let candidate_capacity = alignment.candidates.capacity();

        let progress = EeU8BacktraceProgress::from_alignment_production(&mut alignment)
            .expect("valid production progress");

        assert!(alignment.candidates.is_empty());
        assert_eq!(progress.candidates.as_ptr(), candidate_ptr);
        assert_eq!(progress.candidates.len(), candidate_len);
        assert_eq!(progress.candidates.capacity(), candidate_capacity);
        assert_eq!(progress.candidates, expected);
        assert_eq!(progress, legacy_progress);

        let mut invalid_alignment = alignment.clone();
        invalid_alignment.aligned = false;
        invalid_alignment.candidates = expected;
        let invalid_ptr = invalid_alignment.candidates.as_ptr();
        let invalid_capacity = invalid_alignment.candidates.capacity();
        assert!(EeU8BacktraceProgress::from_alignment_production(&mut invalid_alignment).is_none());
        assert_eq!(invalid_alignment.candidates.as_ptr(), invalid_ptr);
        assert_eq!(invalid_alignment.candidates.len(), candidate_len);
        assert_eq!(invalid_alignment.candidates.capacity(), invalid_capacity);
    }

    #[test]
    fn production_progress_reuses_dense_backtrace_allocations() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 8];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
        let read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            read.len() as i32,
        ));
        let scoring = Hisat2CliScoring::default();
        let input = EeU8DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            -30,
            read.len() + 1,
        );
        let mut first_alignment = align_end_to_end_sse_u8_dense_non_checkpoint(input, &scoring)
            .expect("selected first EE/U8 fixture");
        let mut progress = EeU8BacktraceProgress::from_alignment_production(&mut first_alignment)
            .expect("valid first production progress");

        for row in 0..first_alignment.matrix.row_count {
            progress.reset_row(row, first_alignment.matrix.column_count);
            progress.masks[row][row % first_alignment.matrix.column_count] = u16::MAX;
        }
        progress.branch_stack.reserve(8);
        progress.branch_stack.push(EeU8BacktraceFrame {
            edit_count: 1,
            ambiguous_edit_count: 2,
            cell_count: 3,
            row: 4,
            column: 5,
            gaps: 6,
            read_gaps: 7,
            reference_gaps: 8,
            score: EeU8BacktraceScore {
                score: -9,
                gaps: 10,
                ns: 11,
            },
            cell_type: EeU8BacktraceCellType::H,
        });
        progress.backtrace_cells.reserve(16);
        progress.backtrace_cells.push((2, 3));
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
        let mask_row_allocations = progress
            .masks
            .iter()
            .map(|row| (row.as_ptr(), row.capacity()))
            .collect::<Vec<_>>();
        let reset_allocation = (progress.reset.as_ptr(), progress.reset.capacity());
        let branch_stack_allocation = (
            progress.branch_stack.as_ptr(),
            progress.branch_stack.capacity(),
        );
        let backtrace_cells_allocation = (
            progress.backtrace_cells.as_ptr(),
            progress.backtrace_cells.capacity(),
        );
        let completed_candidates_allocation = (
            progress.completed_candidates.as_ptr(),
            progress.completed_candidates.capacity(),
        );
        assert!(masks_allocation.1 > 0);
        assert!(
            mask_row_allocations
                .iter()
                .all(|allocation| allocation.1 > 0)
        );
        assert!(reset_allocation.1 > 0);
        assert!(branch_stack_allocation.1 > 0);
        assert!(backtrace_cells_allocation.1 > 0);
        assert!(completed_candidates_allocation.1 > 0);

        let smaller_read = [0, 1, 2, 3];
        let smaller_qualities = [b'I'; 4];
        let smaller_reference_masks = [1, 2, 4, 8, 1, 2, 4, 8];
        let smaller_read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &smaller_read,
            &smaller_read,
            &smaller_qualities,
            &smaller_qualities,
            0,
            smaller_read.len(),
            smaller_read.len() as i32,
        ));
        let mut second_alignment = align_end_to_end_sse_u8_dense_non_checkpoint(
            EeU8DenseAlignInput::new(
                smaller_read_profile,
                Orientation::Forward,
                &smaller_reference_masks,
                -30,
                smaller_read.len() + 1,
            ),
            &scoring,
        )
        .expect("selected smaller second EE/U8 fixture");
        let expected_candidates = second_alignment.candidates.clone();
        let candidate_allocation = (
            second_alignment.candidates.as_ptr(),
            second_alignment.candidates.capacity(),
        );
        let progress = EeU8BacktraceProgress::from_alignment_production_reusing(
            &mut second_alignment,
            Some(progress),
        )
        .expect("valid reused production progress");

        assert!(second_alignment.candidates.is_empty());
        assert_eq!(progress.candidates, expected_candidates);
        assert_eq!(
            (progress.candidates.as_ptr(), progress.candidates.capacity()),
            candidate_allocation
        );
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
        assert_eq!(
            (progress.reset.as_ptr(), progress.reset.capacity()),
            reset_allocation
        );
        assert_eq!(
            (
                progress.branch_stack.as_ptr(),
                progress.branch_stack.capacity()
            ),
            branch_stack_allocation
        );
        assert_eq!(
            (
                progress.backtrace_cells.as_ptr(),
                progress.backtrace_cells.capacity()
            ),
            backtrace_cells_allocation
        );
        assert_eq!(
            (
                progress.completed_candidates.as_ptr(),
                progress.completed_candidates.capacity()
            ),
            completed_candidates_allocation
        );
        assert!(
            progress
                .masks
                .iter()
                .take(second_alignment.matrix.row_count)
                .all(Vec::is_empty)
        );
        assert_eq!(progress.reset.len(), second_alignment.matrix.row_count);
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
        assert_eq!(progress.metrics, EeU8BacktraceMetrics::default());
        assert_eq!(progress.calls, 0);
    }
}
