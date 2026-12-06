//! Mechanical framing and minimal runtime lifecycle for Bowtie2 dynamic programming.
//!
//! This module owns rectangle/reference initialization and the exact
//! end-to-end U8 dense/non-checkpoint fill and repeated-backtrace dispatch.
//! Other fill and backtrace variants remain outside this slice.

use std::collections::BTreeSet;

use crate::bowtie2_dp_candidate::DpCheckpointCandidateScratch;
use crate::bowtie2_dp_checkpoint::{
    DpCheckpointAlignmentMode, DpCheckpointBacktraceCandidate, DpCheckpointBacktraceDispatchInput,
    DpCheckpointBacktraceDispatchState, DpCheckpointDispatchRandomSource,
    DpCheckpointMiniFillShape, DpCheckpointNextAlignmentEvent,
    DpCheckpointProductionNextAlignmentOutcome, DpCheckpointRectangle, DpCheckpointReturnedResult,
    DpCheckpointScoreWidth, DpCheckpointSquareProductionAdapter,
    DpCheckpointSquareScoredMiniFillAdapter, DpCheckpointTriangleProductionAdapter,
    DpCheckpointTriangleScoredMiniFillAdapter,
    bowtie2_dp_checkpoint_square::{SquareAlignmentMode, SquareScoring},
    bowtie2_dp_checkpoint_triangle::TriangleScoring,
};
use crate::bowtie2_dp_checkpoint_gather_bridge::DpCheckpointGatherOwnedOutput;
use crate::bowtie2_dp_checkpoint_gather_ee_i16::{
    EeI16CheckpointAlignInput, EeI16CheckpointVecbufWorkspace,
    align_gather_end_to_end_sse_i16_checkpoint_with_profile_workspace_checkpointer_and_candidates_production,
};
use crate::bowtie2_dp_checkpoint_gather_ee_u8::{
    EeU8CheckpointGatherInput, EeU8CheckpointGatherWorkspace,
    align_gather_end_to_end_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production,
};
use crate::bowtie2_dp_checkpoint_gather_loc_i16::{
    LocI16CheckpointGatherInput, LocI16CheckpointMetrics, LocI16CheckpointVecbufWorkspace,
    align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_checkpointer_and_candidates_production,
};
use crate::bowtie2_dp_checkpoint_gather_loc_u8::{
    LocU8CheckpointGatherInput, LocU8CheckpointVecbufWorkspace,
    align_gather_local_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production,
};
use crate::bowtie2_dp_checkpoint_problem_bridge::{
    DpCheckpointBacktraceMetadata, DpCheckpointBorrowedSquareProblemInput,
    DpCheckpointTriangleProblemInputView, build_checkpoint_borrowed_square_problem,
    build_checkpoint_borrowed_triangle_problem,
};
use crate::bowtie2_dp_checkpoint_score_table::DpCheckpointScoreTable;
use crate::bowtie2_dp_ee_i16::{
    EeI16Candidate, EeI16DenseAlignInput, EeI16DenseAlignment, EeI16DenseMetrics, EeI16SseData,
};
use crate::bowtie2_dp_ee_i16_backtrace::{
    EeI16BacktraceInput, EeI16BacktraceMetrics, EeI16BacktraceProgress, EeI16BacktraceRandomSource,
    EeI16BacktraceResult, EeI16NextAlignmentEvent, EeI16ProductionNextAlignmentOutcome,
};
use crate::bowtie2_dp_ee_u8::{
    EeU8Candidate, EeU8DenseAlignInput, EeU8DenseAlignment, EeU8DenseMetrics, EeU8SseData,
};
use crate::bowtie2_dp_ee_u8_backtrace::{
    EeU8BacktraceInput, EeU8BacktraceMetrics, EeU8BacktraceProgress, EeU8BacktraceRandomSource,
    EeU8BacktraceResult, EeU8NextAlignmentEvent, EeU8ProductionNextAlignmentOutcome,
};
use crate::bowtie2_dp_loc_i16::{
    LocI16BacktraceInput, LocI16BacktraceMetrics, LocI16BacktraceProgress,
    LocI16BacktraceRandomSource, LocI16BacktraceResult, LocI16Candidate, LocI16DenseAlignInput,
    LocI16DenseAlignment, LocI16DenseMetrics, LocI16NextAlignmentEvent,
    LocI16ProductionNextAlignmentOutcome, LocalSseI16QueryProfileData,
    ensure_local_sse_i16_dense_matrix_slot,
};
use crate::bowtie2_dp_loc_u8::{
    LocU8BacktraceInput, LocU8BacktraceMetrics, LocU8BacktraceProgress, LocU8BacktraceRandomSource,
    LocU8BacktraceResult, LocU8Candidate, LocU8DenseAlignInput, LocU8DenseAlignment,
    LocU8DenseMetrics, LocU8NextAlignmentEvent, LocU8ProductionNextAlignmentOutcome,
    LocalSseU8QueryProfileData,
};
use crate::genome_hit::{GenomeHitScoring, GenomeIndex, GenomeReference, Orientation};

pub const DP_REFERENCE_N_CODE: u8 = 4;
pub const DP_REFERENCE_N_MASK: u8 = 1 << DP_REFERENCE_N_CODE;
const CXX_EE_U8_MINIMUM_SELECTED_SCORE: i64 = -254;

/// Rust equivalent of pristine `dp_framer.h::DPRect` (lines 59-116).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpRect {
    /// Leftmost reference offset after trimming, inclusive.
    pub refl: i64,
    /// Rightmost reference offset after trimming, inclusive.
    pub refr: i64,
    /// Leftmost reference offset before trimming, inclusive.
    pub refl_pretrim: i64,
    /// Rightmost reference offset before trimming, inclusive.
    pub refr_pretrim: i64,
    /// Number of columns trimmed from the left side.
    pub triml: usize,
    /// Number of columns trimmed from the right side.
    pub trimr: usize,
    /// Leftmost core diagonal relative to the untrimmed rectangle.
    pub corel: usize,
    /// Rightmost core diagonal relative to the untrimmed rectangle, inclusive.
    pub corer: usize,
    /// Width of the read/reference gap bands.
    pub maxgap: usize,
}

impl DpRect {
    /// Equivalent to `DPRect::entirelyTrimmed()` in `dp_framer.h:90-99`.
    pub const fn entirely_trimmed(self) -> bool {
        self.refr < self.refl
    }

    /// Number of reference columns passed to `SwAligner::initRef`.
    pub fn matrix_width(self) -> usize {
        if self.entirely_trimmed() {
            0
        } else {
            cxx_m64_signed_interval_len(self.refl, self.refr)
        }
    }

    /// Reference interval covered by the core diagonals.
    ///
    /// This is `DPRect::initIval()` from `dp_framer.h:108-115`, represented as
    /// an `(offset, length)` pair instead of the C++ `Interval` type.
    pub fn core_interval(self) -> (i64, usize) {
        (
            cxx_m64_add_size_t(self.refl_pretrim, self.corel),
            self.corer.wrapping_sub(self.corel).wrapping_add(1),
        )
    }

    /// Prepare the reference masks and one-character right guard used by
    /// pristine `SwAligner::initRef` (`aligner_sw.cpp:137-253`).
    ///
    /// Returns `None` for a rectangle for which the C++ framer returned false;
    /// C++ never passes such a rectangle to `SwAligner::initRef`.
    pub fn prepare_reference_window<R: GenomeReference + ?Sized>(
        self,
        references: &R,
        input: DpReferenceWindowInput,
    ) -> Option<DpReferenceWindow> {
        let mut window = DpReferenceWindow::default();
        self.prepare_reference_window_reusing(references, input, &mut window)
            .then_some(window)
    }

    fn prepare_reference_window_reusing<R: GenomeReference + ?Sized>(
        self,
        references: &R,
        input: DpReferenceWindowInput,
        window: &mut DpReferenceWindow,
    ) -> bool {
        if self.entirely_trimmed() {
            return false;
        }
        assert!(input.reference_len > 0, "C++ requires reflen > 0");

        // aligner_sw.cpp:153-161. `matrix_end_exclusive + 1` captures the
        // extra character used as the guard for the next column to the right.
        let matrix_start = self.refl;
        let matrix_end_exclusive = self.refr.wrapping_add(1);
        assert!(matrix_end_exclusive > matrix_start);
        let guarded_end_exclusive = matrix_end_exclusive.wrapping_add(1);
        let guarded_len = cxx_m64_half_open_len(matrix_start, guarded_end_exclusive);

        // aligner_sw.cpp:162-171.
        let left_ns = if matrix_start >= 0 {
            0
        } else {
            usize::try_from(matrix_start.unsigned_abs())
                .expect("left reference overhang exceeds C++ size_t")
                .min(guarded_len)
        };
        let right_ns = if guarded_end_exclusive <= input.reference_len {
            0
        } else {
            usize::try_from(
                guarded_end_exclusive
                    .wrapping_sub(input.reference_len)
                    .unsigned_abs(),
            )
            .expect("right reference overhang exceeds C++ size_t")
            .min(guarded_len)
        };
        assert!(guarded_len >= left_ns.saturating_add(right_ns));
        let inner_len = guarded_len - (left_ns + right_ns);

        // aligner_sw.cpp:189-216. `GenomeReference::stretch` returns the same
        // 0..=4 base codes as C++ `BitPairReference::getStretch`.
        if inner_len > 0 {
            let reference_offset = if matrix_start < 0 {
                0
            } else {
                u64::try_from(matrix_start).expect("nonnegative reference offset")
            };
            references.stretch_into(
                input.reference_id,
                reference_offset,
                inner_len,
                &mut window.guarded_codes,
            );
            assert_eq!(
                window.guarded_codes.len(),
                inner_len,
                "GenomeReference::stretch must match BitPairReference::getStretch length"
            );
        } else {
            window.guarded_codes.clear();
        }
        assert!(
            window
                .guarded_codes
                .iter()
                .all(|base| *base <= DP_REFERENCE_N_CODE)
        );
        window
            .guarded_codes
            .resize(guarded_len, DP_REFERENCE_N_CODE);
        if left_ns > 0 {
            window.guarded_codes.copy_within(0..inner_len, left_ns);
            window.guarded_codes[..left_ns].fill(DP_REFERENCE_N_CODE);
        }

        // aligner_sw.cpp:224-237 counts Ns before converting codes to masks.
        // The captured guard participates when `upto` reaches its position.
        let ns_upto = window
            .guarded_codes
            .iter()
            .take(input.upto)
            .filter(|base| **base > 3)
            .count();
        let (&right_guard_code, matrix_codes) = window
            .guarded_codes
            .split_last()
            .expect("a nonempty DP rectangle always has a right guard");
        let right_guard_mask = reference_mask(right_guard_code);
        window.matrix_masks.clear();
        window
            .matrix_masks
            .extend(matrix_codes.iter().copied().map(reference_mask));
        debug_assert_eq!(window.matrix_masks.len(), self.matrix_width());

        window.matrix_reference_start = matrix_start;
        window.matrix_reference_end_exclusive = matrix_end_exclusive;
        window.right_guard_reference_offset = matrix_end_exclusive;
        window.right_guard_mask = right_guard_mask;
        window.ns_upto = ns_upto;
        true
    }
}

/// Inputs to pristine `DynProgFramer::frameSeedExtensionRect`.
///
/// Field names retain their C++ spellings so call sites can be checked against
/// `dp_framer.cpp:81-90` without a translation layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedExtensionFrameInput {
    pub off: i64,
    pub rdlen: usize,
    pub reflen: i64,
    pub maxrdgap: usize,
    pub maxrfgap: usize,
    pub maxns: i64,
    pub maxhalf: usize,
}

impl SeedExtensionFrameInput {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        off: i64,
        rdlen: usize,
        reflen: i64,
        maxrdgap: usize,
        maxrfgap: usize,
        maxns: i64,
        maxhalf: usize,
    ) -> Self {
        Self {
            off,
            rdlen,
            reflen,
            maxrdgap,
            maxrfgap,
            maxns,
            maxhalf,
        }
    }
}

pub type DpSeedExtensionInput = SeedExtensionFrameInput;

/// The C++ boolean return value together with its output `DPRect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedExtensionFrameResult {
    pub framed: bool,
    pub rect: DpRect,
}

impl SeedExtensionFrameResult {
    pub const fn is_framed(self) -> bool {
        self.framed
    }

    pub fn prepare_reference_window<R: GenomeReference + ?Sized>(
        self,
        references: &R,
        input: DpReferenceWindowInput,
    ) -> Option<DpReferenceWindow> {
        if !self.framed {
            return None;
        }
        self.rect.prepare_reference_window(references, input)
    }
}

pub type DpSeedExtensionResult = SeedExtensionFrameResult;

/// Mechanical equivalent of pristine `DynProgFramer` for seed extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpFramer {
    trim_to_ref: bool,
}

impl DpFramer {
    pub const fn new(trim_to_ref: bool) -> Self {
        Self { trim_to_ref }
    }

    pub const fn trim_to_ref(self) -> bool {
        self.trim_to_ref
    }

    /// Port of `DynProgFramer::frameSeedExtensionRect`
    /// (`dp_framer.cpp:81-129`).
    pub fn frame_seed_extension_rect(
        self,
        input: SeedExtensionFrameInput,
    ) -> SeedExtensionFrameResult {
        assert!(input.rdlen > 0, "C++ requires rdlen > 0");
        assert!(input.reflen > 0, "C++ requires reflen > 0");

        // dp_framer.cpp:94-101. The authority is built with `-m64`; these
        // helpers retain GCC's size_t/i64 mixed-arithmetic bit pattern.
        let maxgap = input.maxrdgap.max(input.maxrfgap).min(input.maxhalf);
        let twice_maxgap = maxgap.wrapping_mul(2);
        let refl = cxx_m64_sub_size_t(input.off, twice_maxgap);
        let refr = cxx_m64_add_size_t(
            cxx_m64_add_size_t(input.off, input.rdlen.wrapping_sub(1)),
            twice_maxgap,
        );

        // dp_framer.cpp:102-116.
        let mut maxns = input.maxns;
        if self.trim_to_ref {
            maxns = 0;
        } else if maxns == input.rdlen as i64 {
            maxns = maxns.wrapping_sub(1);
        }

        let mut triml = 0usize;
        let mut trimr = 0usize;
        let right_limit = input.reflen.wrapping_add(maxns);
        if refr >= right_limit {
            trimr = usize::try_from(refr.wrapping_sub(right_limit.wrapping_sub(1)) as u64)
                .expect("right trim exceeds C++ size_t");
        }
        if refl < maxns.wrapping_neg() {
            triml = usize::try_from((refl.wrapping_neg() as u64).wrapping_sub(maxns as u64))
                .expect("left trim exceeds C++ size_t");
        }

        // dp_framer.cpp:117-127.
        let rect = DpRect {
            refl: cxx_m64_add_size_t(refl, triml),
            refr: cxx_m64_sub_size_t(refr, trimr),
            refl_pretrim: refl,
            refr_pretrim: refr,
            triml,
            trimr,
            corel: maxgap,
            corer: maxgap.wrapping_add(twice_maxgap),
            maxgap,
        };
        debug_assert!(rect.corer >= rect.corel);

        SeedExtensionFrameResult {
            framed: !rect.entirely_trimmed(),
            rect,
        }
    }

    pub fn frame_seed_extension(self, input: SeedExtensionFrameInput) -> SeedExtensionFrameResult {
        self.frame_seed_extension_rect(input)
    }
}

/// Inputs corresponding to the reference-specific arguments of
/// `SwAligner::initRef` in `aligner_sw.h:280-294`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpReferenceWindowInput {
    pub reference_id: GenomeIndex,
    pub reference_len: i64,
    pub upto: usize,
}

impl DpReferenceWindowInput {
    pub const fn new(reference_id: GenomeIndex, reference_len: i64, upto: usize) -> Self {
        Self {
            reference_id,
            reference_len,
            upto,
        }
    }
}

/// Reference codes and masks consumed by the exact `SwAligner` port.
///
/// `guarded_codes` is the caller-owned equivalent of C++ `rfwbuf_` after its
/// byte offset has been applied and includes the extra character to the right.
/// `matrix_masks` excludes the extra right guard, matching C++ `rff_ - rfi_`;
/// `right_guard_mask` is the captured `rf_[rff_]` value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DpReferenceWindow {
    pub matrix_reference_start: i64,
    pub matrix_reference_end_exclusive: i64,
    pub guarded_codes: Vec<u8>,
    pub matrix_masks: Vec<u8>,
    pub right_guard_reference_offset: i64,
    pub right_guard_mask: u8,
    pub ns_upto: usize,
}

impl DpReferenceWindow {
    pub fn matrix_width(&self) -> usize {
        self.matrix_masks.len()
    }
}

pub const DP_SW_STATE_INITED: i32 = 1;
pub const DP_SW_STATE_ALIGNED: i32 = 2;

/// Query-profile mode selected by pristine `Scoring::monotone`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpQueryProfileMode {
    /// `sc.monotone == true`: end-to-end builders use `dpRows()`.
    EndToEnd,
    /// `sc.monotone == false`: local builders use the full selected read.
    Local,
}

impl DpQueryProfileMode {
    pub const fn from_scoring_monotone(monotone: bool) -> Self {
        if monotone {
            Self::EndToEnd
        } else {
            Self::Local
        }
    }
}

/// Score-independent inputs written by pristine `SwAligner::initRead`.
///
/// `n_ceil` is the already evaluated result of
/// `sc.nCeil.f<int>(rdfw.length())`. Keeping that scoring result explicit
/// prevents this framing module from acquiring a second scoring algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpReadProfileInput<'a> {
    pub forward_read: &'a [u8],
    pub reverse_read: &'a [u8],
    pub forward_qualities: &'a [u8],
    pub reverse_qualities: &'a [u8],
    pub rdi: usize,
    pub rdf: usize,
    pub n_ceil: i32,
}

impl<'a> DpReadProfileInput<'a> {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        forward_read: &'a [u8],
        reverse_read: &'a [u8],
        forward_qualities: &'a [u8],
        reverse_qualities: &'a [u8],
        rdi: usize,
        rdf: usize,
        n_ceil: i32,
    ) -> Self {
        Self {
            forward_read,
            reverse_read,
            forward_qualities,
            reverse_qualities,
            rdi,
            rdf,
            n_ceil,
        }
    }
}

/// Exact score-independent state established by `SwAligner::initRead`
/// (`aligner_sw.cpp:34-61`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpReadProfile<'a> {
    pub forward_read: &'a [u8],
    pub reverse_read: &'a [u8],
    pub forward_qualities: &'a [u8],
    pub reverse_qualities: &'a [u8],
    pub rdi: usize,
    pub rdf: usize,
    pub n_ceil: i32,
    pub scoring_attached: bool,
    pub read_sse16: bool,
    pub initialized_read: bool,
    pub sse_u8_forward_built: bool,
    pub sse_u8_reverse_built: bool,
    pub sse_i16_forward_built: bool,
    pub sse_i16_reverse_built: bool,
}

impl<'a> DpReadProfile<'a> {
    pub const fn initialize(input: DpReadProfileInput<'a>) -> Self {
        Self {
            forward_read: input.forward_read,
            reverse_read: input.reverse_read,
            forward_qualities: input.forward_qualities,
            reverse_qualities: input.reverse_qualities,
            rdi: input.rdi,
            rdf: input.rdf,
            n_ceil: input.n_ceil,
            scoring_attached: true,
            read_sse16: false,
            initialized_read: true,
            sse_u8_forward_built: false,
            sse_u8_reverse_built: false,
            sse_i16_forward_built: false,
            sse_i16_reverse_built: false,
        }
    }

    /// Re-run pristine `SwAligner::initRead` on the same aligner object.
    pub fn reinitialize(&mut self, input: DpReadProfileInput<'a>) {
        *self = Self::initialize(input);
    }

    /// `dpRows()` and the backtracer receive unsigned `rdf_ - rdi_`.
    /// The release authority therefore wraps instead of rejecting reversed
    /// bounds after its debug-only assertion is compiled out.
    pub const fn dp_rows(self) -> usize {
        self.rdf.wrapping_sub(self.rdi)
    }

    pub const fn oriented(self, orientation: Orientation) -> DpOrientedRead<'a> {
        match orientation {
            Orientation::Forward => DpOrientedRead {
                read: self.forward_read,
                qualities: self.forward_qualities,
            },
            Orientation::ReverseComplement => DpOrientedRead {
                read: self.reverse_read,
                qualities: self.reverse_qualities,
            },
        }
    }

    /// Return the exact read and quality spans consumed by the pristine SSE
    /// query-profile builders. Both modes start at buffer index 0 rather than
    /// offsetting by `rdi_`; end-to-end uses `dpRows()`, while local uses the
    /// full selected read length.
    pub fn query_profile_slices(
        self,
        orientation: Orientation,
        mode: DpQueryProfileMode,
    ) -> Option<DpOrientedRead<'a>> {
        let oriented = self.oriented(orientation);
        let len = match mode {
            DpQueryProfileMode::EndToEnd => self.dp_rows(),
            DpQueryProfileMode::Local => oriented.read.len(),
        };
        Some(DpOrientedRead {
            read: oriented.read.get(..len)?,
            qualities: oriented.qualities.get(..len)?,
        })
    }

    /// Mechanical composition of the high- and low-level `initRef` overloads
    /// in `aligner_sw.cpp:66-126,137-253`.
    pub fn initialize_reference<R: GenomeReference + ?Sized>(
        self,
        references: &R,
        rect: DpRect,
        input: DpReferenceInitInput,
    ) -> Option<DpSwAlignerInitState<'a>> {
        let reference_window = rect.prepare_reference_window(
            references,
            DpReferenceWindowInput::new(input.reference_id, input.reference_len, input.upto),
        )?;
        let oriented = self.oriented(input.orientation);
        let reference_width = reference_window.matrix_width();
        let query_len = self.dp_rows();

        // aligner_bt.h:647-680. Pointers and lengths remain independent so
        // release-only wrapped lengths are representable without dereferencing
        // outside a Rust slice.
        let mut backtrace = DpBacktraceInitState {
            query: oriented.read,
            qualities: oriented.qualities,
            query_len,
            reference_start_index: 0,
            reference_len: reference_width,
            problem_reference_len: reference_width as i64,
            total_reference_len: input.reference_len,
            reference_id: input.reference_id,
            reference_offset: 0,
            orientation: input.orientation,
            rect,
            rect_attached: true,
            checkpointer_attached: true,
            scoring_attached: true,
            n_ceil: self.n_ceil as usize,
            seen_paths: Vec::new(),
            saw_cells: Vec::new(),
        };
        backtrace.reinitialize_containers();

        Some(DpSwAlignerInitState {
            read_profile: self,
            state: DP_SW_STATE_INITED,
            orientation: input.orientation,
            selected_read: oriented.read,
            selected_qualities: oriented.qualities,
            reference_id: input.reference_id,
            reference_start: 0,
            reference_end: reference_width as i64,
            reference_len: input.reference_len,
            rect,
            minimum_score: input.minimum_score,
            read_gap_limit: input.max_read_gaps as usize,
            reference_gap_limit: input.max_reference_gaps as usize,
            current_alignment: 0,
            best_score: i64::MIN,
            sse8_succeeded: false,
            sse16_succeeded: false,
            sse_u8_forward_profile: None,
            sse_u8_reverse_profile: None,
            sse_u8_forward_alignment: None,
            sse_u8_reverse_alignment: None,
            sse_u8_forward_checkpoint_workspace: EeU8CheckpointGatherWorkspace::default(),
            sse_u8_reverse_checkpoint_workspace: EeU8CheckpointGatherWorkspace::default(),
            sse_u8_backtrace_progress: None,
            sse_u8_extend_metrics: EeU8DenseMetrics::default(),
            sse_u8_mate_metrics: EeU8DenseMetrics::default(),
            sse_u8_extend_backtrace_metrics: EeU8BacktraceMetrics::default(),
            sse_u8_mate_backtrace_metrics: EeU8BacktraceMetrics::default(),
            loc_u8_forward_profile: None,
            loc_u8_reverse_profile: None,
            loc_u8_forward_alignment: None,
            loc_u8_reverse_alignment: None,
            loc_u8_forward_checkpoint_workspace: LocU8CheckpointVecbufWorkspace::default(),
            loc_u8_reverse_checkpoint_workspace: LocU8CheckpointVecbufWorkspace::default(),
            loc_u8_backtrace_progress: None,
            loc_u8_extend_metrics: LocU8DenseMetrics::default(),
            loc_u8_mate_metrics: LocU8DenseMetrics::default(),
            loc_u8_extend_backtrace_metrics: LocU8BacktraceMetrics::default(),
            loc_u8_mate_backtrace_metrics: LocU8BacktraceMetrics::default(),
            loc_u8_candidates: Vec::new(),
            loc_u8_completed_candidates: Vec::new(),
            loc_u8_completed_candidate_successes: 0,
            loc_u8_completed_candidate_failures: 0,
            loc_u8_current_result: None,
            checkpoint_gather_output: None,
            checkpoint_candidate_scratch: DpCheckpointCandidateScratch::default(),
            checkpoint_candidates: Vec::new(),
            checkpoint_completed_candidates: Vec::new(),
            checkpoint_completed_candidate_successes: 0,
            checkpoint_completed_candidate_failures: 0,
            checkpoint_branch: None,
            checkpoint_backtrace_progress: None,
            checkpoint_score_table: None,
            checkpoint_triangle_adapter: None,
            checkpoint_square_adapter: None,
            checkpoint_current_result: None,
            sse_i16_forward_profile: None,
            sse_i16_reverse_profile: None,
            sse_i16_forward_alignment: None,
            sse_i16_reverse_alignment: None,
            sse_i16_forward_checkpoint_workspace: EeI16CheckpointVecbufWorkspace::default(),
            sse_i16_reverse_checkpoint_workspace: EeI16CheckpointVecbufWorkspace::default(),
            sse_i16_backtrace_progress: None,
            sse_i16_extend_metrics: EeI16DenseMetrics::default(),
            sse_i16_mate_metrics: EeI16DenseMetrics::default(),
            sse_i16_extend_backtrace_metrics: EeI16BacktraceMetrics::default(),
            sse_i16_mate_backtrace_metrics: EeI16BacktraceMetrics::default(),
            i16_candidates: Vec::new(),
            i16_completed_candidates: Vec::new(),
            i16_completed_candidate_successes: 0,
            i16_completed_candidate_failures: 0,
            i16_current_result: None,
            loc_i16_forward_profile: None,
            loc_i16_reverse_profile: None,
            loc_i16_forward_alignment: None,
            loc_i16_reverse_alignment: None,
            loc_i16_forward_checkpoint_workspace: LocI16CheckpointVecbufWorkspace::default(),
            loc_i16_reverse_checkpoint_workspace: LocI16CheckpointVecbufWorkspace::default(),
            loc_i16_backtrace_progress: None,
            loc_i16_extend_metrics: LocI16DenseMetrics::default(),
            loc_i16_mate_metrics: LocI16DenseMetrics::default(),
            loc_i16_extend_backtrace_metrics: LocI16BacktraceMetrics::default(),
            loc_i16_mate_backtrace_metrics: LocI16BacktraceMetrics::default(),
            loc_i16_candidates: Vec::new(),
            loc_i16_completed_candidates: Vec::new(),
            loc_i16_completed_candidate_successes: 0,
            loc_i16_completed_candidate_failures: 0,
            loc_i16_current_result: None,
            backtrace_filtered_starts: 0,
            backtrace_filtered_scores: 0,
            backtrace_filtered_dominated: 0,
            candidates: Vec::new(),
            completed_candidates: Vec::new(),
            completed_candidate_successes: 0,
            completed_candidate_failures: 0,
            current_result: None,
            initialized_reference: true,
            enable8: input.enable8,
            extend: input.extend,
            checkpoint_min_len: input.checkpoint_min_len,
            checkpoint_period_pow2: input.checkpoint_period_pow2,
            checkpoint_ef: true,
            checkpoint_triangular: input.triangular_mini_fills,
            checkpointer: DpCheckpointerInitState::default(),
            reference_window,
            backtrace,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpOrientedRead<'a> {
    pub read: &'a [u8],
    pub qualities: &'a [u8],
}

/// Score-derived limits and score-independent configuration consumed by
/// pristine `SwAligner::initRef`.
///
/// `max_read_gaps` and `max_reference_gaps` are the signed `int` results from
/// `Scoring`; `initRef` converts them to `size_t`, including the release-only
/// `-1 -> SIZE_MAX` case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpReferenceInitInput {
    pub orientation: Orientation,
    pub reference_id: GenomeIndex,
    pub reference_len: i64,
    pub minimum_score: i64,
    pub max_read_gaps: i32,
    pub max_reference_gaps: i32,
    pub enable8: bool,
    pub checkpoint_min_len: usize,
    pub checkpoint_period_pow2: usize,
    pub triangular_mini_fills: bool,
    pub extend: bool,
    pub upto: usize,
}

impl DpReferenceInitInput {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        orientation: Orientation,
        reference_id: GenomeIndex,
        reference_len: i64,
        minimum_score: i64,
        max_read_gaps: i32,
        max_reference_gaps: i32,
        enable8: bool,
        checkpoint_min_len: usize,
        checkpoint_period_pow2: usize,
        triangular_mini_fills: bool,
        extend: bool,
        upto: usize,
    ) -> Self {
        Self {
            orientation,
            reference_id,
            reference_len,
            minimum_score,
            max_read_gaps,
            max_reference_gaps,
            enable8,
            checkpoint_min_len,
            checkpoint_period_pow2,
            triangular_mini_fills,
            extend,
            upto,
        }
    }
}

/// The pointer-and-length state passed to `BtBranchTracer::initRef`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpBacktraceInitState<'a> {
    pub query: &'a [u8],
    pub qualities: &'a [u8],
    pub query_len: usize,
    pub reference_start_index: usize,
    pub reference_len: usize,
    pub problem_reference_len: i64,
    pub total_reference_len: i64,
    pub reference_id: GenomeIndex,
    pub reference_offset: i64,
    pub orientation: Orientation,
    pub rect: DpRect,
    pub rect_attached: bool,
    pub checkpointer_attached: bool,
    pub scoring_attached: bool,
    pub n_ceil: usize,
    /// `BtBranchTracer::seenPaths_`: one insertion-ordered path list per
    /// read/reference anti-diagonal.
    pub seen_paths: Vec<Vec<(usize, usize)>>,
    /// `BtBranchTracer::sawcell_`: one ordered set per reference column.
    pub saw_cells: Vec<BTreeSet<usize>>,
}

impl<'a> DpBacktraceInitState<'a> {
    pub fn query_prefix(&self) -> Option<&'a [u8]> {
        self.query.get(..self.query_len)
    }

    pub fn quality_prefix(&self) -> Option<&'a [u8]> {
        self.qualities.get(..self.query_len)
    }

    pub fn seen_path_diagonal_count(&self) -> usize {
        self.seen_paths.len()
    }

    pub fn saw_cell_column_count(&self) -> usize {
        self.saw_cells.len()
    }

    /// Port of `BtBranchTracer::initRef` container handling
    /// (`aligner_bt.h:663-679`).
    fn reinitialize_containers(&mut self) {
        let diagonal_count = self
            .reference_len
            .wrapping_add(self.query_len)
            .wrapping_sub(1);
        self.seen_paths.resize_with(diagonal_count, Vec::new);
        for paths in &mut self.seen_paths {
            paths.clear();
        }

        if self.saw_cells.len() < self.reference_len {
            self.saw_cells
                .resize_with(self.reference_len, BTreeSet::new);
        }
        for cells in &mut self.saw_cells[..self.reference_len] {
            cells.clear();
        }
    }
}

/// Rust storage corresponding to pristine `CpQuad` in `sse_util.h:327-333`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpCheckpointQuad {
    pub scores: [i16; 4],
}

/// State owned by pristine `SwAligner::cper_`.
///
/// `SwAligner::initRef` only passes this object to `BtBranchTracer`; it does
/// not call `Checkpointer::init` or `Checkpointer::reset`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointerInitState {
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
    pub diagonal_1: Vec<DpCheckpointQuad>,
    pub diagonal_2: Vec<DpCheckpointQuad>,
    pub rows: Vec<DpCheckpointQuad>,
    pub is_8_bit: bool,
    pub vector_iterations: usize,
    pub columns: Vec<[u8; 16]>,
    pub debug: bool,
    pub debug_columns: Vec<[u8; 16]>,
}

impl Default for DpCheckpointerInitState {
    /// Port of `Checkpointer::reset` (`sse_util.h:515-522`) on a newly
    /// constructed object. The containers start empty and are not touched by
    /// subsequent reference initialization.
    fn default() -> Self {
        Self {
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
        }
    }
}

/// Checkpointed `SwAligner::align` production fill branch selected by the
/// pristine dispatcher before checkpoint mini-fill/backtrace begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpSwAlignerCheckpointBranch {
    EndToEndSseU8,
    EndToEndSseI16,
    LocalSseU8,
    LocalSseI16Direct,
    LocalSseI16AfterU8Saturation,
}

impl DpSwAlignerCheckpointBranch {
    pub const fn score_width(self) -> DpSwAlignerCheckpointScoreWidth {
        match self {
            Self::EndToEndSseU8 | Self::LocalSseU8 => DpSwAlignerCheckpointScoreWidth::U8,
            Self::EndToEndSseI16 | Self::LocalSseI16Direct | Self::LocalSseI16AfterU8Saturation => {
                DpSwAlignerCheckpointScoreWidth::I16
            }
        }
    }

    pub const fn local(self) -> bool {
        matches!(
            self,
            Self::LocalSseU8 | Self::LocalSseI16Direct | Self::LocalSseI16AfterU8Saturation
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpSwAlignerCheckpointScoreWidth {
    U8,
    I16,
}

enum DpCheckpointNextDispatchOutcome {
    FullState(DpCheckpointNextAlignmentEvent),
    Production(DpCheckpointProductionNextAlignmentOutcome),
}

/// Owned portions of pristine `SwAligner` that survive `initRead`/`initRef`
/// calls and therefore belong to the worker lifetime rather than a borrowed
/// read lifetime.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DpSwAlignerReusableState {
    pub sse_u8_forward_profile: Option<EeU8SseData>,
    pub sse_u8_reverse_profile: Option<EeU8SseData>,
    pub sse_u8_forward_alignment: Option<EeU8DenseAlignment>,
    pub sse_u8_reverse_alignment: Option<EeU8DenseAlignment>,
    pub sse_u8_forward_checkpoint_workspace: EeU8CheckpointGatherWorkspace,
    pub sse_u8_reverse_checkpoint_workspace: EeU8CheckpointGatherWorkspace,
    pub sse_u8_backtrace_progress: Option<EeU8BacktraceProgress>,
    pub sse_u8_extend_metrics: EeU8DenseMetrics,
    pub sse_u8_mate_metrics: EeU8DenseMetrics,
    pub sse_u8_extend_backtrace_metrics: EeU8BacktraceMetrics,
    pub sse_u8_mate_backtrace_metrics: EeU8BacktraceMetrics,
    pub loc_u8_forward_profile: Option<LocalSseU8QueryProfileData>,
    pub loc_u8_reverse_profile: Option<LocalSseU8QueryProfileData>,
    pub loc_u8_forward_alignment: Option<LocU8DenseAlignment>,
    pub loc_u8_reverse_alignment: Option<LocU8DenseAlignment>,
    pub loc_u8_forward_checkpoint_workspace: LocU8CheckpointVecbufWorkspace,
    pub loc_u8_reverse_checkpoint_workspace: LocU8CheckpointVecbufWorkspace,
    pub loc_u8_backtrace_progress: Option<LocU8BacktraceProgress>,
    pub loc_u8_extend_metrics: LocU8DenseMetrics,
    pub loc_u8_mate_metrics: LocU8DenseMetrics,
    pub loc_u8_extend_backtrace_metrics: LocU8BacktraceMetrics,
    pub loc_u8_mate_backtrace_metrics: LocU8BacktraceMetrics,
    pub loc_u8_candidates: Vec<LocU8Candidate>,
    pub loc_u8_completed_candidates: Vec<LocU8Candidate>,
    pub loc_u8_completed_candidate_successes: usize,
    pub loc_u8_completed_candidate_failures: usize,
    pub loc_u8_current_result: Option<LocU8BacktraceResult>,
    pub sse_i16_forward_profile: Option<EeI16SseData>,
    pub sse_i16_reverse_profile: Option<EeI16SseData>,
    pub sse_i16_forward_alignment: Option<EeI16DenseAlignment>,
    pub sse_i16_reverse_alignment: Option<EeI16DenseAlignment>,
    pub sse_i16_forward_checkpoint_workspace: EeI16CheckpointVecbufWorkspace,
    pub sse_i16_reverse_checkpoint_workspace: EeI16CheckpointVecbufWorkspace,
    pub sse_i16_backtrace_progress: Option<EeI16BacktraceProgress>,
    pub sse_i16_extend_metrics: EeI16DenseMetrics,
    pub sse_i16_mate_metrics: EeI16DenseMetrics,
    pub sse_i16_extend_backtrace_metrics: EeI16BacktraceMetrics,
    pub sse_i16_mate_backtrace_metrics: EeI16BacktraceMetrics,
    pub i16_candidates: Vec<EeI16Candidate>,
    pub i16_completed_candidates: Vec<EeI16Candidate>,
    pub i16_completed_candidate_successes: usize,
    pub i16_completed_candidate_failures: usize,
    pub i16_current_result: Option<EeI16BacktraceResult>,
    pub loc_i16_forward_profile: Option<LocalSseI16QueryProfileData>,
    pub loc_i16_reverse_profile: Option<LocalSseI16QueryProfileData>,
    pub loc_i16_forward_alignment: Option<LocI16DenseAlignment>,
    pub loc_i16_reverse_alignment: Option<LocI16DenseAlignment>,
    pub loc_i16_forward_checkpoint_workspace: LocI16CheckpointVecbufWorkspace,
    pub loc_i16_reverse_checkpoint_workspace: LocI16CheckpointVecbufWorkspace,
    pub loc_i16_backtrace_progress: Option<LocI16BacktraceProgress>,
    pub loc_i16_extend_metrics: LocI16DenseMetrics,
    pub loc_i16_mate_metrics: LocI16DenseMetrics,
    pub loc_i16_extend_backtrace_metrics: LocI16BacktraceMetrics,
    pub loc_i16_mate_backtrace_metrics: LocI16BacktraceMetrics,
    pub loc_i16_candidates: Vec<LocI16Candidate>,
    pub loc_i16_completed_candidates: Vec<LocI16Candidate>,
    pub loc_i16_completed_candidate_successes: usize,
    pub loc_i16_completed_candidate_failures: usize,
    pub loc_i16_current_result: Option<LocI16BacktraceResult>,
    pub backtrace_filtered_starts: u64,
    pub backtrace_filtered_scores: u64,
    pub backtrace_filtered_dominated: u64,
    pub candidates: Vec<EeU8Candidate>,
    pub completed_candidates: Vec<EeU8Candidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub current_result: Option<EeU8BacktraceResult>,
    pub checkpointer: DpCheckpointerInitState,
    pub checkpoint_gather_output: Option<DpCheckpointGatherOwnedOutput>,
    pub checkpoint_candidate_scratch: DpCheckpointCandidateScratch,
    pub checkpoint_candidates: Vec<DpCheckpointBacktraceCandidate>,
    pub checkpoint_completed_candidates: Vec<DpCheckpointBacktraceCandidate>,
    pub checkpoint_completed_candidate_successes: usize,
    pub checkpoint_completed_candidate_failures: usize,
    pub checkpoint_branch: Option<DpSwAlignerCheckpointBranch>,
    pub checkpoint_backtrace_progress: Option<DpCheckpointBacktraceDispatchState>,
    pub checkpoint_score_table: Option<DpCheckpointScoreTable>,
    pub checkpoint_triangle_adapter: Option<DpCheckpointTriangleProductionAdapter>,
    pub checkpoint_square_adapter: Option<DpCheckpointSquareProductionAdapter>,
    pub checkpoint_current_result: Option<DpCheckpointReturnedResult>,
}

/// Exact initialized, pre-fill state of pristine `SwAligner`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpSwAlignerInitState<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub state: i32,
    pub orientation: Orientation,
    pub selected_read: &'a [u8],
    pub selected_qualities: &'a [u8],
    pub reference_id: GenomeIndex,
    pub reference_start: i64,
    pub reference_end: i64,
    pub reference_len: i64,
    pub rect: DpRect,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub current_alignment: usize,
    pub best_score: i64,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub sse_u8_forward_profile: Option<EeU8SseData>,
    pub sse_u8_reverse_profile: Option<EeU8SseData>,
    pub sse_u8_forward_alignment: Option<EeU8DenseAlignment>,
    pub sse_u8_reverse_alignment: Option<EeU8DenseAlignment>,
    pub sse_u8_forward_checkpoint_workspace: EeU8CheckpointGatherWorkspace,
    pub sse_u8_reverse_checkpoint_workspace: EeU8CheckpointGatherWorkspace,
    pub sse_u8_backtrace_progress: Option<EeU8BacktraceProgress>,
    pub sse_u8_extend_metrics: EeU8DenseMetrics,
    pub sse_u8_mate_metrics: EeU8DenseMetrics,
    pub sse_u8_extend_backtrace_metrics: EeU8BacktraceMetrics,
    pub sse_u8_mate_backtrace_metrics: EeU8BacktraceMetrics,
    pub loc_u8_forward_profile: Option<LocalSseU8QueryProfileData>,
    pub loc_u8_reverse_profile: Option<LocalSseU8QueryProfileData>,
    pub loc_u8_forward_alignment: Option<LocU8DenseAlignment>,
    pub loc_u8_reverse_alignment: Option<LocU8DenseAlignment>,
    pub loc_u8_forward_checkpoint_workspace: LocU8CheckpointVecbufWorkspace,
    pub loc_u8_reverse_checkpoint_workspace: LocU8CheckpointVecbufWorkspace,
    pub loc_u8_backtrace_progress: Option<LocU8BacktraceProgress>,
    pub loc_u8_extend_metrics: LocU8DenseMetrics,
    pub loc_u8_mate_metrics: LocU8DenseMetrics,
    pub loc_u8_extend_backtrace_metrics: LocU8BacktraceMetrics,
    pub loc_u8_mate_backtrace_metrics: LocU8BacktraceMetrics,
    pub loc_u8_candidates: Vec<LocU8Candidate>,
    pub loc_u8_completed_candidates: Vec<LocU8Candidate>,
    pub loc_u8_completed_candidate_successes: usize,
    pub loc_u8_completed_candidate_failures: usize,
    pub loc_u8_current_result: Option<LocU8BacktraceResult>,
    pub sse_i16_forward_profile: Option<EeI16SseData>,
    pub sse_i16_reverse_profile: Option<EeI16SseData>,
    pub sse_i16_forward_alignment: Option<EeI16DenseAlignment>,
    pub sse_i16_reverse_alignment: Option<EeI16DenseAlignment>,
    pub sse_i16_forward_checkpoint_workspace: EeI16CheckpointVecbufWorkspace,
    pub sse_i16_reverse_checkpoint_workspace: EeI16CheckpointVecbufWorkspace,
    pub sse_i16_backtrace_progress: Option<EeI16BacktraceProgress>,
    pub sse_i16_extend_metrics: EeI16DenseMetrics,
    pub sse_i16_mate_metrics: EeI16DenseMetrics,
    pub sse_i16_extend_backtrace_metrics: EeI16BacktraceMetrics,
    pub sse_i16_mate_backtrace_metrics: EeI16BacktraceMetrics,
    pub i16_candidates: Vec<EeI16Candidate>,
    pub i16_completed_candidates: Vec<EeI16Candidate>,
    pub i16_completed_candidate_successes: usize,
    pub i16_completed_candidate_failures: usize,
    pub i16_current_result: Option<EeI16BacktraceResult>,
    pub loc_i16_forward_profile: Option<LocalSseI16QueryProfileData>,
    pub loc_i16_reverse_profile: Option<LocalSseI16QueryProfileData>,
    pub loc_i16_forward_alignment: Option<LocI16DenseAlignment>,
    pub loc_i16_reverse_alignment: Option<LocI16DenseAlignment>,
    pub loc_i16_forward_checkpoint_workspace: LocI16CheckpointVecbufWorkspace,
    pub loc_i16_reverse_checkpoint_workspace: LocI16CheckpointVecbufWorkspace,
    pub loc_i16_backtrace_progress: Option<LocI16BacktraceProgress>,
    pub loc_i16_extend_metrics: LocI16DenseMetrics,
    pub loc_i16_mate_metrics: LocI16DenseMetrics,
    pub loc_i16_extend_backtrace_metrics: LocI16BacktraceMetrics,
    pub loc_i16_mate_backtrace_metrics: LocI16BacktraceMetrics,
    pub loc_i16_candidates: Vec<LocI16Candidate>,
    pub loc_i16_completed_candidates: Vec<LocI16Candidate>,
    pub loc_i16_completed_candidate_successes: usize,
    pub loc_i16_completed_candidate_failures: usize,
    pub loc_i16_current_result: Option<LocI16BacktraceResult>,
    pub backtrace_filtered_starts: u64,
    pub backtrace_filtered_scores: u64,
    pub backtrace_filtered_dominated: u64,
    pub candidates: Vec<EeU8Candidate>,
    pub completed_candidates: Vec<EeU8Candidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub current_result: Option<EeU8BacktraceResult>,
    pub initialized_reference: bool,
    pub enable8: bool,
    pub extend: bool,
    pub checkpoint_min_len: usize,
    pub checkpoint_period_pow2: usize,
    pub checkpoint_ef: bool,
    pub checkpoint_triangular: bool,
    pub checkpointer: DpCheckpointerInitState,
    pub checkpoint_gather_output: Option<DpCheckpointGatherOwnedOutput>,
    pub checkpoint_candidate_scratch: DpCheckpointCandidateScratch,
    pub checkpoint_candidates: Vec<DpCheckpointBacktraceCandidate>,
    pub checkpoint_completed_candidates: Vec<DpCheckpointBacktraceCandidate>,
    pub checkpoint_completed_candidate_successes: usize,
    pub checkpoint_completed_candidate_failures: usize,
    pub checkpoint_branch: Option<DpSwAlignerCheckpointBranch>,
    pub checkpoint_backtrace_progress: Option<DpCheckpointBacktraceDispatchState>,
    pub checkpoint_score_table: Option<DpCheckpointScoreTable>,
    pub checkpoint_triangle_adapter: Option<DpCheckpointTriangleProductionAdapter>,
    pub checkpoint_square_adapter: Option<DpCheckpointSquareProductionAdapter>,
    pub checkpoint_current_result: Option<DpCheckpointReturnedResult>,
    pub reference_window: DpReferenceWindow,
    pub backtrace: DpBacktraceInitState<'a>,
}

impl<'a> DpSwAlignerInitState<'a> {
    /// Exchange every owned reusable field with worker-owned storage. Borrowed
    /// read/reference views remain attached to this short-lived initialized
    /// state.
    pub fn swap_reusable_state(&mut self, reusable: &mut DpSwAlignerReusableState) {
        std::mem::swap(
            &mut self.sse_u8_forward_profile,
            &mut reusable.sse_u8_forward_profile,
        );
        std::mem::swap(
            &mut self.sse_u8_reverse_profile,
            &mut reusable.sse_u8_reverse_profile,
        );
        std::mem::swap(
            &mut self.sse_u8_forward_alignment,
            &mut reusable.sse_u8_forward_alignment,
        );
        std::mem::swap(
            &mut self.sse_u8_reverse_alignment,
            &mut reusable.sse_u8_reverse_alignment,
        );
        std::mem::swap(
            &mut self.sse_u8_forward_checkpoint_workspace,
            &mut reusable.sse_u8_forward_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.sse_u8_reverse_checkpoint_workspace,
            &mut reusable.sse_u8_reverse_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.sse_u8_backtrace_progress,
            &mut reusable.sse_u8_backtrace_progress,
        );
        std::mem::swap(
            &mut self.sse_u8_extend_metrics,
            &mut reusable.sse_u8_extend_metrics,
        );
        std::mem::swap(
            &mut self.sse_u8_mate_metrics,
            &mut reusable.sse_u8_mate_metrics,
        );
        std::mem::swap(
            &mut self.sse_u8_extend_backtrace_metrics,
            &mut reusable.sse_u8_extend_backtrace_metrics,
        );
        std::mem::swap(
            &mut self.sse_u8_mate_backtrace_metrics,
            &mut reusable.sse_u8_mate_backtrace_metrics,
        );
        std::mem::swap(
            &mut self.loc_u8_forward_profile,
            &mut reusable.loc_u8_forward_profile,
        );
        std::mem::swap(
            &mut self.loc_u8_reverse_profile,
            &mut reusable.loc_u8_reverse_profile,
        );
        std::mem::swap(
            &mut self.loc_u8_forward_alignment,
            &mut reusable.loc_u8_forward_alignment,
        );
        std::mem::swap(
            &mut self.loc_u8_reverse_alignment,
            &mut reusable.loc_u8_reverse_alignment,
        );
        std::mem::swap(
            &mut self.loc_u8_forward_checkpoint_workspace,
            &mut reusable.loc_u8_forward_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.loc_u8_reverse_checkpoint_workspace,
            &mut reusable.loc_u8_reverse_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.loc_u8_backtrace_progress,
            &mut reusable.loc_u8_backtrace_progress,
        );
        std::mem::swap(
            &mut self.loc_u8_extend_metrics,
            &mut reusable.loc_u8_extend_metrics,
        );
        std::mem::swap(
            &mut self.loc_u8_mate_metrics,
            &mut reusable.loc_u8_mate_metrics,
        );
        std::mem::swap(
            &mut self.loc_u8_extend_backtrace_metrics,
            &mut reusable.loc_u8_extend_backtrace_metrics,
        );
        std::mem::swap(
            &mut self.loc_u8_mate_backtrace_metrics,
            &mut reusable.loc_u8_mate_backtrace_metrics,
        );
        std::mem::swap(&mut self.loc_u8_candidates, &mut reusable.loc_u8_candidates);
        std::mem::swap(
            &mut self.loc_u8_completed_candidates,
            &mut reusable.loc_u8_completed_candidates,
        );
        std::mem::swap(
            &mut self.loc_u8_completed_candidate_successes,
            &mut reusable.loc_u8_completed_candidate_successes,
        );
        std::mem::swap(
            &mut self.loc_u8_completed_candidate_failures,
            &mut reusable.loc_u8_completed_candidate_failures,
        );
        std::mem::swap(
            &mut self.loc_u8_current_result,
            &mut reusable.loc_u8_current_result,
        );
        std::mem::swap(
            &mut self.sse_i16_forward_profile,
            &mut reusable.sse_i16_forward_profile,
        );
        std::mem::swap(
            &mut self.sse_i16_reverse_profile,
            &mut reusable.sse_i16_reverse_profile,
        );
        std::mem::swap(
            &mut self.sse_i16_forward_alignment,
            &mut reusable.sse_i16_forward_alignment,
        );
        std::mem::swap(
            &mut self.sse_i16_reverse_alignment,
            &mut reusable.sse_i16_reverse_alignment,
        );
        std::mem::swap(
            &mut self.sse_i16_forward_checkpoint_workspace,
            &mut reusable.sse_i16_forward_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.sse_i16_reverse_checkpoint_workspace,
            &mut reusable.sse_i16_reverse_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.sse_i16_backtrace_progress,
            &mut reusable.sse_i16_backtrace_progress,
        );
        std::mem::swap(
            &mut self.sse_i16_extend_metrics,
            &mut reusable.sse_i16_extend_metrics,
        );
        std::mem::swap(
            &mut self.sse_i16_mate_metrics,
            &mut reusable.sse_i16_mate_metrics,
        );
        std::mem::swap(
            &mut self.sse_i16_extend_backtrace_metrics,
            &mut reusable.sse_i16_extend_backtrace_metrics,
        );
        std::mem::swap(
            &mut self.sse_i16_mate_backtrace_metrics,
            &mut reusable.sse_i16_mate_backtrace_metrics,
        );
        std::mem::swap(&mut self.i16_candidates, &mut reusable.i16_candidates);
        std::mem::swap(
            &mut self.i16_completed_candidates,
            &mut reusable.i16_completed_candidates,
        );
        std::mem::swap(
            &mut self.i16_completed_candidate_successes,
            &mut reusable.i16_completed_candidate_successes,
        );
        std::mem::swap(
            &mut self.i16_completed_candidate_failures,
            &mut reusable.i16_completed_candidate_failures,
        );
        std::mem::swap(
            &mut self.i16_current_result,
            &mut reusable.i16_current_result,
        );
        std::mem::swap(
            &mut self.loc_i16_forward_profile,
            &mut reusable.loc_i16_forward_profile,
        );
        std::mem::swap(
            &mut self.loc_i16_reverse_profile,
            &mut reusable.loc_i16_reverse_profile,
        );
        std::mem::swap(
            &mut self.loc_i16_forward_alignment,
            &mut reusable.loc_i16_forward_alignment,
        );
        std::mem::swap(
            &mut self.loc_i16_reverse_alignment,
            &mut reusable.loc_i16_reverse_alignment,
        );
        std::mem::swap(
            &mut self.loc_i16_forward_checkpoint_workspace,
            &mut reusable.loc_i16_forward_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.loc_i16_reverse_checkpoint_workspace,
            &mut reusable.loc_i16_reverse_checkpoint_workspace,
        );
        std::mem::swap(
            &mut self.loc_i16_backtrace_progress,
            &mut reusable.loc_i16_backtrace_progress,
        );
        std::mem::swap(
            &mut self.loc_i16_extend_metrics,
            &mut reusable.loc_i16_extend_metrics,
        );
        std::mem::swap(
            &mut self.loc_i16_mate_metrics,
            &mut reusable.loc_i16_mate_metrics,
        );
        std::mem::swap(
            &mut self.loc_i16_extend_backtrace_metrics,
            &mut reusable.loc_i16_extend_backtrace_metrics,
        );
        std::mem::swap(
            &mut self.loc_i16_mate_backtrace_metrics,
            &mut reusable.loc_i16_mate_backtrace_metrics,
        );
        std::mem::swap(
            &mut self.loc_i16_candidates,
            &mut reusable.loc_i16_candidates,
        );
        std::mem::swap(
            &mut self.loc_i16_completed_candidates,
            &mut reusable.loc_i16_completed_candidates,
        );
        std::mem::swap(
            &mut self.loc_i16_completed_candidate_successes,
            &mut reusable.loc_i16_completed_candidate_successes,
        );
        std::mem::swap(
            &mut self.loc_i16_completed_candidate_failures,
            &mut reusable.loc_i16_completed_candidate_failures,
        );
        std::mem::swap(
            &mut self.loc_i16_current_result,
            &mut reusable.loc_i16_current_result,
        );
        std::mem::swap(
            &mut self.backtrace_filtered_starts,
            &mut reusable.backtrace_filtered_starts,
        );
        std::mem::swap(
            &mut self.backtrace_filtered_scores,
            &mut reusable.backtrace_filtered_scores,
        );
        std::mem::swap(
            &mut self.backtrace_filtered_dominated,
            &mut reusable.backtrace_filtered_dominated,
        );
        std::mem::swap(&mut self.candidates, &mut reusable.candidates);
        std::mem::swap(
            &mut self.completed_candidates,
            &mut reusable.completed_candidates,
        );
        std::mem::swap(
            &mut self.completed_candidate_successes,
            &mut reusable.completed_candidate_successes,
        );
        std::mem::swap(
            &mut self.completed_candidate_failures,
            &mut reusable.completed_candidate_failures,
        );
        std::mem::swap(&mut self.current_result, &mut reusable.current_result);
        std::mem::swap(&mut self.checkpointer, &mut reusable.checkpointer);
        std::mem::swap(
            &mut self.checkpoint_gather_output,
            &mut reusable.checkpoint_gather_output,
        );
        std::mem::swap(
            &mut self.checkpoint_candidate_scratch,
            &mut reusable.checkpoint_candidate_scratch,
        );
        std::mem::swap(
            &mut self.checkpoint_candidates,
            &mut reusable.checkpoint_candidates,
        );
        std::mem::swap(
            &mut self.checkpoint_completed_candidates,
            &mut reusable.checkpoint_completed_candidates,
        );
        std::mem::swap(
            &mut self.checkpoint_completed_candidate_successes,
            &mut reusable.checkpoint_completed_candidate_successes,
        );
        std::mem::swap(
            &mut self.checkpoint_completed_candidate_failures,
            &mut reusable.checkpoint_completed_candidate_failures,
        );
        std::mem::swap(&mut self.checkpoint_branch, &mut reusable.checkpoint_branch);
        std::mem::swap(
            &mut self.checkpoint_backtrace_progress,
            &mut reusable.checkpoint_backtrace_progress,
        );
        std::mem::swap(
            &mut self.checkpoint_score_table,
            &mut reusable.checkpoint_score_table,
        );
        std::mem::swap(
            &mut self.checkpoint_triangle_adapter,
            &mut reusable.checkpoint_triangle_adapter,
        );
        std::mem::swap(
            &mut self.checkpoint_square_adapter,
            &mut reusable.checkpoint_square_adapter,
        );
        std::mem::swap(
            &mut self.checkpoint_current_result,
            &mut reusable.checkpoint_current_result,
        );
    }

    /// Re-run pristine `SwAligner::initRead` on this same object. Reference,
    /// backtracer, and checkpointer state are intentionally left untouched.
    pub fn reinitialize_read(&mut self, input: DpReadProfileInput<'a>) {
        self.read_profile.reinitialize(input);
    }

    pub fn checkpointed(&self) -> bool {
        self.read_profile.dp_rows() >= self.checkpoint_min_len
    }

    pub const fn checkpoint_mini_fill_shape(&self) -> DpCheckpointMiniFillShape {
        if self.checkpoint_triangular {
            DpCheckpointMiniFillShape::Triangle
        } else {
            DpCheckpointMiniFillShape::Square
        }
    }

    /// Pristine checkpoint branch gate from `SwAligner::align`
    /// (`aligner_sw.cpp:477-620`) before any Local U8 saturation fallback is
    /// observed.
    pub fn selected_checkpoint_initial_branch<S: GenomeHitScoring + ?Sized>(
        &self,
        scoring: &S,
    ) -> Option<DpSwAlignerCheckpointBranch> {
        if self.state != DP_SW_STATE_INITED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || self.read_profile.dp_rows() == 0
            || self.reference_window.matrix_masks.is_empty()
            || !self.checkpointed()
        {
            return None;
        }

        if scoring.match_bonus() == 0 {
            if self.enable8
                && !self.read_profile.read_sse16
                && self.minimum_score >= CXX_EE_U8_MINIMUM_SELECTED_SCORE
            {
                Some(DpSwAlignerCheckpointBranch::EndToEndSseU8)
            } else {
                Some(DpSwAlignerCheckpointBranch::EndToEndSseI16)
            }
        } else if self.enable8 && !self.read_profile.read_sse16 {
            Some(DpSwAlignerCheckpointBranch::LocalSseU8)
        } else {
            Some(DpSwAlignerCheckpointBranch::LocalSseI16Direct)
        }
    }

    /// Local checkpoint branch after the exact U8 `flag` lvalue is known. C++
    /// falls through to I16 only for `flag == -2`.
    pub fn selected_checkpoint_local_branch_after_u8(
        &self,
        local_u8_flag: i32,
    ) -> Option<DpSwAlignerCheckpointBranch> {
        if !self.checkpointed() {
            return None;
        }
        if local_u8_flag == -2 {
            Some(DpSwAlignerCheckpointBranch::LocalSseI16AfterU8Saturation)
        } else {
            Some(DpSwAlignerCheckpointBranch::LocalSseU8)
        }
    }

    fn ensure_local_sse_i16_profile<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<()> {
        let profile_built = match self.orientation {
            Orientation::Forward => self.read_profile.sse_i16_forward_built,
            Orientation::ReverseComplement => self.read_profile.sse_i16_reverse_built,
        };
        let profile_present = match self.orientation {
            Orientation::Forward => self.loc_i16_forward_profile.is_some(),
            Orientation::ReverseComplement => self.loc_i16_reverse_profile.is_some(),
        };
        if profile_built && profile_present {
            return Some(());
        }

        match self.orientation {
            Orientation::Forward => {
                if let Some(profile) = self.loc_i16_forward_profile.as_mut() {
                    crate::bowtie2_dp_loc_i16::rebuild_local_sse_i16_query_profile_data(
                        profile,
                        self.read_profile,
                        self.orientation,
                        scoring,
                    )?;
                } else {
                    self.loc_i16_forward_profile = Some(
                        crate::bowtie2_dp_loc_i16::build_local_sse_i16_query_profile_data(
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?,
                    );
                }
                self.read_profile.sse_i16_forward_built = true;
            }
            Orientation::ReverseComplement => {
                if let Some(profile) = self.loc_i16_reverse_profile.as_mut() {
                    crate::bowtie2_dp_loc_i16::rebuild_local_sse_i16_query_profile_data(
                        profile,
                        self.read_profile,
                        self.orientation,
                        scoring,
                    )?;
                } else {
                    self.loc_i16_reverse_profile = Some(
                        crate::bowtie2_dp_loc_i16::build_local_sse_i16_query_profile_data(
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?,
                    );
                }
                self.read_profile.sse_i16_reverse_built = true;
            }
        }
        Some(())
    }

    /// Pristine checkpointed fill dispatcher from `SwAligner::align`
    /// (`aligner_sw.cpp:481-585`). This owns the exact gather output but does
    /// not claim `nextAlignment` completion.
    pub fn align_checkpointed<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<bool> {
        let initial_branch = self.selected_checkpoint_initial_branch(scoring)?;

        self.state = DP_SW_STATE_ALIGNED;
        self.current_alignment = 0;
        self.best_score = i64::MIN;
        self.sse8_succeeded = false;
        self.sse16_succeeded = false;
        let mut previous_checkpointer = self
            .checkpoint_gather_output
            .take()
            .map(DpCheckpointGatherOwnedOutput::into_checkpointer);
        self.checkpoint_branch = None;
        if let Some(mut progress) = self.checkpoint_backtrace_progress.take() {
            std::mem::swap(&mut progress.candidates, &mut self.checkpoint_candidates);
            std::mem::swap(
                &mut progress.completed_candidates,
                &mut self.checkpoint_completed_candidates,
            );
        }
        if let Some(score_table) = self.checkpoint_score_table.as_mut() {
            score_table.reinitialize_from_scoring(scoring);
        } else {
            self.checkpoint_score_table = Some(DpCheckpointScoreTable::from_scoring(scoring));
        }
        if let Some(adapter) = self.checkpoint_triangle_adapter.as_mut() {
            adapter.init_reference(
                self.reference_window.matrix_masks.len(),
                self.read_profile.dp_rows(),
            );
        }
        if let Some(adapter) = self.checkpoint_square_adapter.as_mut() {
            adapter.init_reference(
                self.reference_window.matrix_masks.len(),
                self.read_profile.dp_rows(),
            );
        }
        self.checkpoint_current_result = None;
        self.checkpoint_candidates.clear();
        self.checkpoint_completed_candidates.clear();
        self.checkpoint_completed_candidate_successes = 0;
        self.checkpoint_completed_candidate_failures = 0;
        self.completed_candidate_successes = 0;
        self.completed_candidate_failures = 0;

        let mut output = match initial_branch {
            DpSwAlignerCheckpointBranch::EndToEndSseU8 => {
                let mut input = EeU8CheckpointGatherInput::new(
                    self.read_profile,
                    self.orientation,
                    &self.reference_window.matrix_masks,
                    self.minimum_score,
                    self.checkpoint_min_len,
                    self.checkpoint_period_pow2,
                    self.checkpoint_triangular,
                    scoring
                        .match_bonus()
                        .wrapping_mul(self.read_profile.dp_rows() as i64),
                );
                input.enable8 = self.enable8;
                input.read_sse16 = self.read_profile.read_sse16;
                let profile_built = match self.orientation {
                    Orientation::Forward => self.read_profile.sse_u8_forward_built,
                    Orientation::ReverseComplement => self.read_profile.sse_u8_reverse_built,
                };
                let profile_present = match self.orientation {
                    Orientation::Forward => self.sse_u8_forward_profile.is_some(),
                    Orientation::ReverseComplement => self.sse_u8_reverse_profile.is_some(),
                };
                if !profile_built || !profile_present {
                    match self.orientation {
                        Orientation::Forward => {
                            if let Some(profile) = self.sse_u8_forward_profile.as_mut() {
                                crate::bowtie2_dp_ee_u8::rebuild_end_to_end_sse_u8_query_profile_data(
                                    profile,
                                    self.read_profile,
                                    self.orientation,
                                    scoring,
                                )?;
                            } else {
                                self.sse_u8_forward_profile = Some(
                                    crate::bowtie2_dp_ee_u8::build_end_to_end_sse_u8_query_profile_data(
                                        self.read_profile,
                                        self.orientation,
                                        scoring,
                                    )?,
                                );
                            }
                            self.read_profile.sse_u8_forward_built = true;
                        }
                        Orientation::ReverseComplement => {
                            if let Some(profile) = self.sse_u8_reverse_profile.as_mut() {
                                crate::bowtie2_dp_ee_u8::rebuild_end_to_end_sse_u8_query_profile_data(
                                    profile,
                                    self.read_profile,
                                    self.orientation,
                                    scoring,
                                )?;
                            } else {
                                self.sse_u8_reverse_profile = Some(
                                    crate::bowtie2_dp_ee_u8::build_end_to_end_sse_u8_query_profile_data(
                                        self.read_profile,
                                        self.orientation,
                                        scoring,
                                    )?,
                                );
                            }
                            self.read_profile.sse_u8_reverse_built = true;
                        }
                    }
                }
                let profile = match self.orientation {
                    Orientation::Forward => self.sse_u8_forward_profile.as_ref(),
                    Orientation::ReverseComplement => self.sse_u8_reverse_profile.as_ref(),
                }
                .expect("selected checkpoint EE/U8 profile was built before fill");
                let workspace = match self.orientation {
                    Orientation::Forward => &mut self.sse_u8_forward_checkpoint_workspace,
                    Orientation::ReverseComplement => &mut self.sse_u8_reverse_checkpoint_workspace,
                };
                let checkpointer = previous_checkpointer.take().unwrap_or_default();
                let candidates = std::mem::take(&mut self.checkpoint_candidates);
                let gathered = align_gather_end_to_end_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production(
                    input,
                    scoring,
                    profile,
                    workspace,
                    checkpointer,
                    &mut self.checkpoint_candidate_scratch,
                    candidates,
                )?;
                DpCheckpointGatherOwnedOutput::EndToEndSseU8(gathered)
            }
            DpSwAlignerCheckpointBranch::EndToEndSseI16 => {
                let mut input = EeI16CheckpointAlignInput::new(
                    self.read_profile,
                    self.orientation,
                    &self.reference_window.matrix_masks,
                    self.minimum_score,
                    self.checkpoint_min_len,
                    self.checkpoint_period_pow2,
                    self.checkpoint_triangular,
                );
                input.enable8 = self.enable8;
                let profile_built = match self.orientation {
                    Orientation::Forward => self.read_profile.sse_i16_forward_built,
                    Orientation::ReverseComplement => self.read_profile.sse_i16_reverse_built,
                };
                if !profile_built {
                    match self.orientation {
                        Orientation::Forward => {
                            if let Some(profile) = self.sse_i16_forward_profile.as_mut() {
                                crate::bowtie2_dp_ee_i16::rebuild_end_to_end_sse_i16_query_profile_data(
                                    profile,
                                    self.read_profile,
                                    self.orientation,
                                    scoring,
                                )?;
                            } else {
                                self.sse_i16_forward_profile = Some(
                                    crate::bowtie2_dp_ee_i16::build_end_to_end_sse_i16_query_profile_data(
                                        self.read_profile,
                                        self.orientation,
                                        scoring,
                                    )?,
                                );
                            }
                            self.read_profile.sse_i16_forward_built = true;
                        }
                        Orientation::ReverseComplement => {
                            if let Some(profile) = self.sse_i16_reverse_profile.as_mut() {
                                crate::bowtie2_dp_ee_i16::rebuild_end_to_end_sse_i16_query_profile_data(
                                    profile,
                                    self.read_profile,
                                    self.orientation,
                                    scoring,
                                )?;
                            } else {
                                self.sse_i16_reverse_profile = Some(
                                    crate::bowtie2_dp_ee_i16::build_end_to_end_sse_i16_query_profile_data(
                                        self.read_profile,
                                        self.orientation,
                                        scoring,
                                    )?,
                                );
                            }
                            self.read_profile.sse_i16_reverse_built = true;
                        }
                    }
                }
                let profile = match self.orientation {
                    Orientation::Forward => self.sse_i16_forward_profile.as_ref(),
                    Orientation::ReverseComplement => self.sse_i16_reverse_profile.as_ref(),
                }
                .expect("selected checkpoint EE/I16 profile was built before fill");
                let workspace = match self.orientation {
                    Orientation::Forward => &mut self.sse_i16_forward_checkpoint_workspace,
                    Orientation::ReverseComplement => {
                        &mut self.sse_i16_reverse_checkpoint_workspace
                    }
                };
                let checkpointer = previous_checkpointer.take().unwrap_or_default();
                let candidates = std::mem::take(&mut self.checkpoint_candidates);
                let gathered = align_gather_end_to_end_sse_i16_checkpoint_with_profile_workspace_checkpointer_and_candidates_production(
                    input,
                    scoring,
                    profile,
                    workspace,
                    checkpointer,
                    &mut self.checkpoint_candidate_scratch,
                    candidates,
                )?;
                DpCheckpointGatherOwnedOutput::EndToEndSseI16(gathered)
            }
            DpSwAlignerCheckpointBranch::LocalSseU8 => {
                let mut input = LocU8CheckpointGatherInput::new(
                    self.read_profile,
                    self.orientation,
                    &self.reference_window.matrix_masks,
                    self.minimum_score,
                    self.checkpoint_min_len,
                    self.checkpoint_period_pow2,
                    self.checkpoint_triangular,
                );
                input.enable8 = self.enable8;
                let profile_built = match self.orientation {
                    Orientation::Forward => self.read_profile.sse_u8_forward_built,
                    Orientation::ReverseComplement => self.read_profile.sse_u8_reverse_built,
                };
                let profile_present = match self.orientation {
                    Orientation::Forward => self.loc_u8_forward_profile.is_some(),
                    Orientation::ReverseComplement => self.loc_u8_reverse_profile.is_some(),
                };
                if !profile_built || !profile_present {
                    match self.orientation {
                        Orientation::Forward => {
                            if let Some(profile) = self.loc_u8_forward_profile.as_mut() {
                                crate::bowtie2_dp_loc_u8::rebuild_local_sse_u8_query_profile_data(
                                    profile,
                                    self.read_profile,
                                    self.orientation,
                                    scoring,
                                )?;
                            } else {
                                self.loc_u8_forward_profile = Some(
                                    crate::bowtie2_dp_loc_u8::build_local_sse_u8_query_profile_data(
                                        self.read_profile,
                                        self.orientation,
                                        scoring,
                                    )?,
                                );
                            }
                            self.read_profile.sse_u8_forward_built = true;
                        }
                        Orientation::ReverseComplement => {
                            if let Some(profile) = self.loc_u8_reverse_profile.as_mut() {
                                crate::bowtie2_dp_loc_u8::rebuild_local_sse_u8_query_profile_data(
                                    profile,
                                    self.read_profile,
                                    self.orientation,
                                    scoring,
                                )?;
                            } else {
                                self.loc_u8_reverse_profile = Some(
                                    crate::bowtie2_dp_loc_u8::build_local_sse_u8_query_profile_data(
                                        self.read_profile,
                                        self.orientation,
                                        scoring,
                                    )?,
                                );
                            }
                            self.read_profile.sse_u8_reverse_built = true;
                        }
                    }
                }
                let profile = match self.orientation {
                    Orientation::Forward => self.loc_u8_forward_profile.as_ref(),
                    Orientation::ReverseComplement => self.loc_u8_reverse_profile.as_ref(),
                }
                .expect("selected checkpoint Local/U8 profile was built before fill");
                let workspace = match self.orientation {
                    Orientation::Forward => &mut self.loc_u8_forward_checkpoint_workspace,
                    Orientation::ReverseComplement => &mut self.loc_u8_reverse_checkpoint_workspace,
                };
                let checkpointer = previous_checkpointer.take().unwrap_or_default();
                let candidates = std::mem::take(&mut self.checkpoint_candidates);
                let gathered = align_gather_local_sse_u8_checkpoint_with_profile_workspace_checkpointer_and_candidates_production(
                    input,
                    scoring,
                    profile,
                    workspace,
                    checkpointer,
                    &mut self.checkpoint_candidate_scratch,
                    candidates,
                )?;
                if self.extend {
                    merge_loc_u8_dense_metrics(&mut self.loc_u8_extend_metrics, gathered.metrics);
                } else {
                    merge_loc_u8_dense_metrics(&mut self.loc_u8_mate_metrics, gathered.metrics);
                }
                if gathered.flag != -2 {
                    DpCheckpointGatherOwnedOutput::LocalSseU8(gathered)
                } else {
                    let checkpointer = gathered.checkpointer;
                    self.checkpoint_candidates = gathered.sorted_candidates;
                    self.ensure_local_sse_i16_profile(scoring)?;
                    let input = LocI16CheckpointGatherInput::new(
                        self.read_profile,
                        self.orientation,
                        &self.reference_window.matrix_masks,
                        self.reference_window.right_guard_mask,
                        self.minimum_score,
                        self.checkpoint_min_len,
                        self.checkpoint_period_pow2,
                        self.checkpoint_triangular,
                    );
                    let row_count = self.read_profile.dp_rows();
                    let column_count = self.reference_window.matrix_masks.len();
                    let (profile, alignment, workspace) = match self.orientation {
                        Orientation::Forward => (
                            self.loc_i16_forward_profile.as_ref()?,
                            &mut self.loc_i16_forward_alignment,
                            &mut self.loc_i16_forward_checkpoint_workspace,
                        ),
                        Orientation::ReverseComplement => (
                            self.loc_i16_reverse_profile.as_ref()?,
                            &mut self.loc_i16_reverse_alignment,
                            &mut self.loc_i16_reverse_checkpoint_workspace,
                        ),
                    };
                    let matrix =
                        ensure_local_sse_i16_dense_matrix_slot(row_count, column_count, alignment)?;
                    let candidates = std::mem::take(&mut self.checkpoint_candidates);
                    let gathered = align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_checkpointer_and_candidates_production(
                        input,
                        scoring,
                        profile,
                        matrix,
                        workspace,
                        checkpointer,
                        &mut self.checkpoint_candidate_scratch,
                        candidates,
                    )?;
                    DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(gathered)
                }
            }
            DpSwAlignerCheckpointBranch::LocalSseI16Direct => {
                self.ensure_local_sse_i16_profile(scoring)?;
                let input = LocI16CheckpointGatherInput::new(
                    self.read_profile,
                    self.orientation,
                    &self.reference_window.matrix_masks,
                    self.reference_window.right_guard_mask,
                    self.minimum_score,
                    self.checkpoint_min_len,
                    self.checkpoint_period_pow2,
                    self.checkpoint_triangular,
                );
                let row_count = self.read_profile.dp_rows();
                let column_count = self.reference_window.matrix_masks.len();
                let (profile, alignment, workspace) = match self.orientation {
                    Orientation::Forward => (
                        self.loc_i16_forward_profile.as_ref()?,
                        &mut self.loc_i16_forward_alignment,
                        &mut self.loc_i16_forward_checkpoint_workspace,
                    ),
                    Orientation::ReverseComplement => (
                        self.loc_i16_reverse_profile.as_ref()?,
                        &mut self.loc_i16_reverse_alignment,
                        &mut self.loc_i16_reverse_checkpoint_workspace,
                    ),
                };
                let matrix =
                    ensure_local_sse_i16_dense_matrix_slot(row_count, column_count, alignment)?;
                let checkpointer = previous_checkpointer.take().unwrap_or_default();
                let candidates = std::mem::take(&mut self.checkpoint_candidates);
                let gathered = align_local_sse_i16_checkpoint_sequence_with_profile_matrix_workspace_checkpointer_and_candidates_production(
                    input,
                    scoring,
                    profile,
                    matrix,
                    workspace,
                    checkpointer,
                    &mut self.checkpoint_candidate_scratch,
                    candidates,
                )?;
                DpCheckpointGatherOwnedOutput::LocalSseI16Direct(gathered)
            }
            DpSwAlignerCheckpointBranch::LocalSseI16AfterU8Saturation => return None,
        };

        match &output {
            DpCheckpointGatherOwnedOutput::LocalSseI16Direct(sequence)
            | DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(sequence) => {
                if self.extend {
                    merge_loc_i16_checkpoint_metrics(
                        &mut self.loc_i16_extend_metrics,
                        sequence.metrics,
                    );
                } else {
                    merge_loc_i16_checkpoint_metrics(
                        &mut self.loc_i16_mate_metrics,
                        sequence.metrics,
                    );
                }
            }
            _ => {}
        }

        self.checkpoint_branch = Some(output.branch());
        self.best_score = output.best_score();
        match output.score_width() {
            DpSwAlignerCheckpointScoreWidth::U8 => self.sse8_succeeded = output.flag() == 0,
            DpSwAlignerCheckpointScoreWidth::I16 => self.sse16_succeeded = output.flag() == 0,
        }
        let mode = if output.branch().local() {
            DpCheckpointAlignmentMode::Local
        } else {
            DpCheckpointAlignmentMode::EndToEnd
        };
        let score_width = match output.score_width() {
            DpSwAlignerCheckpointScoreWidth::U8 => DpCheckpointScoreWidth::U8,
            DpSwAlignerCheckpointScoreWidth::I16 => DpCheckpointScoreWidth::I16,
        };
        let dispatch_input = DpCheckpointBacktraceDispatchInput {
            mode,
            score_width,
            shape: self.checkpoint_mini_fill_shape(),
            dp_rows: self.read_profile.dp_rows(),
        };
        let completed_candidates = std::mem::take(&mut self.checkpoint_completed_candidates);
        let progress = DpCheckpointBacktraceDispatchState::from_gather_and_completed_production(
            dispatch_input,
            &mut output,
            completed_candidates,
        );
        let aligned = self.best_score != i64::MIN
            && self.best_score >= self.minimum_score
            && !progress.candidates.is_empty();
        self.checkpoint_backtrace_progress = Some(progress);
        self.checkpoint_gather_output = Some(output);
        Some(aligned)
    }

    pub fn next_alignment_checkpointed<
        S: GenomeHitScoring + ?Sized,
        R: DpCheckpointDispatchRandomSource + ?Sized,
    >(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<DpCheckpointNextAlignmentEvent> {
        match self.next_alignment_checkpointed_impl(minimum_score, scoring, random, false)? {
            DpCheckpointNextDispatchOutcome::FullState(event) => Some(event),
            DpCheckpointNextDispatchOutcome::Production(_) => unreachable!(),
        }
    }

    pub fn next_alignment_checkpointed_production<
        S: GenomeHitScoring + ?Sized,
        R: DpCheckpointDispatchRandomSource + ?Sized,
    >(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<DpCheckpointProductionNextAlignmentOutcome> {
        match self.next_alignment_checkpointed_impl(minimum_score, scoring, random, true)? {
            DpCheckpointNextDispatchOutcome::Production(outcome) => Some(outcome),
            DpCheckpointNextDispatchOutcome::FullState(_) => unreachable!(),
        }
    }

    fn next_alignment_checkpointed_impl<
        S: GenomeHitScoring + ?Sized,
        R: DpCheckpointDispatchRandomSource + ?Sized,
    >(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
        production: bool,
    ) -> Option<DpCheckpointNextDispatchOutcome> {
        if self.state != DP_SW_STATE_ALIGNED || !self.checkpointed() {
            return None;
        }

        let output = self.checkpoint_gather_output.as_ref()?;
        let mode = if output.branch().local() {
            DpCheckpointAlignmentMode::Local
        } else {
            DpCheckpointAlignmentMode::EndToEnd
        };
        let score_width = match output.score_width() {
            DpSwAlignerCheckpointScoreWidth::U8 => DpCheckpointScoreWidth::U8,
            DpSwAlignerCheckpointScoreWidth::I16 => DpCheckpointScoreWidth::I16,
        };
        let dispatch_input = DpCheckpointBacktraceDispatchInput {
            mode,
            score_width,
            shape: self.checkpoint_mini_fill_shape(),
            dp_rows: self.read_profile.dp_rows(),
        };
        let checkpointer = output.checkpointer();

        let query_len = self.read_profile.dp_rows();
        let query = self
            .selected_read
            .get(..query_len)
            .expect("C++ checkpoint query spans dpRows");
        let qualities = self
            .selected_qualities
            .get(..query_len)
            .expect("C++ checkpoint qualities span dpRows");
        let metadata = DpCheckpointBacktraceMetadata {
            rectangle: DpCheckpointRectangle {
                reference_left: self.rect.refl,
                trim_left: self.rect.triml as i64,
                core_left: self.rect.corel,
                core_right: self.rect.corer,
            },
            total_reference_len: self.reference_len,
            reference_id: self.reference_id as usize,
            reference_offset: self.backtrace.reference_offset,
            forward: self.orientation == Orientation::Forward,
            // Pristine BtBranchTracer::trySolution passes literal 0 to setShape.
            read_id: 0,
            n_ceiling: self.backtrace.n_ceil,
        };
        let triangle_scoring = TriangleScoring {
            match_bonus: scoring.match_bonus() as i16,
            mismatch_penalty: 0,
            n_penalty: 0,
            read_gap_open: scoring.read_gap_open() as i16,
            read_gap_extend: scoring.read_gap_extend() as i16,
            reference_gap_open: scoring.reference_gap_open() as i16,
            reference_gap_extend: scoring.reference_gap_extend() as i16,
            gap_barrier: i64::from(scoring.gap_barrier()),
            monotone: mode == DpCheckpointAlignmentMode::EndToEnd,
        };
        let square_scoring = SquareScoring {
            mode: if mode == DpCheckpointAlignmentMode::EndToEnd {
                SquareAlignmentMode::EndToEnd
            } else {
                SquareAlignmentMode::Local
            },
            match_bonus: triangle_scoring.match_bonus,
            mismatch_penalty: 0,
            n_penalty: 0,
            read_gap_constant: triangle_scoring
                .read_gap_open
                .wrapping_sub(triangle_scoring.read_gap_extend),
            reference_gap_constant: triangle_scoring
                .reference_gap_open
                .wrapping_sub(triangle_scoring.reference_gap_extend),
            read_gap_linear: triangle_scoring.read_gap_extend,
            reference_gap_linear: triangle_scoring.reference_gap_extend,
            gap_barrier: scoring.gap_barrier() as usize,
        };

        let mut progress = self.checkpoint_backtrace_progress.take()?;
        assert_eq!(progress.input, dispatch_input);
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        self.checkpoint_current_result = None;

        let (dispatch, mut result) = if self.checkpoint_triangular {
            let problem =
                build_checkpoint_borrowed_triangle_problem(DpCheckpointTriangleProblemInputView {
                    query,
                    qualities,
                    reference_masks: &self.reference_window.matrix_masks,
                    scoring: triangle_scoring,
                    checkpointer: &checkpointer,
                    metadata,
                })
                .expect("production checkpoint triangle dimensions match gather output");
            let mut adapter = self.checkpoint_triangle_adapter.take().unwrap_or_else(|| {
                let mut adapter = DpCheckpointTriangleProductionAdapter::new(
                    self.reference_window.matrix_masks.len(),
                );
                adapter.init_reference(self.reference_window.matrix_masks.len(), query_len);
                adapter
            });
            let score_table = self
                .checkpoint_score_table
                .as_ref()
                .expect("checkpoint align owns one complete score table");
            let mut mini_fill = DpCheckpointTriangleScoredMiniFillAdapter {
                adapter: &mut adapter,
                problem,
                substitution_scoring: score_table,
                last_result: None,
            };
            let dispatch = if production {
                DpCheckpointNextDispatchOutcome::Production(
                    DpCheckpointProductionNextAlignmentOutcome {
                        returned: progress.next_alignment_production(
                            minimum_score,
                            random,
                            &mut mini_fill,
                        ),
                        result: None,
                    },
                )
            } else {
                DpCheckpointNextDispatchOutcome::FullState(progress.next_alignment(
                    minimum_score,
                    random,
                    &mut mini_fill,
                ))
            };
            let result = mini_fill.last_result;
            self.checkpoint_triangle_adapter = Some(adapter);
            (dispatch, result)
        } else {
            let target_score = progress
                .candidates
                .get(progress.current_alignment)
                .map_or(minimum_score, |candidate| candidate.score);
            let problem =
                build_checkpoint_borrowed_square_problem(DpCheckpointBorrowedSquareProblemInput {
                    query,
                    qualities,
                    reference_masks: &self.reference_window.matrix_masks,
                    scoring: square_scoring,
                    checkpointer: &checkpointer,
                    target_score,
                    metadata,
                })
                .expect("production checkpoint square dimensions match gather output");
            let mut adapter = self.checkpoint_square_adapter.take().unwrap_or_else(|| {
                let mut adapter = DpCheckpointSquareProductionAdapter::new(
                    self.reference_window.matrix_masks.len(),
                );
                adapter.init_reference(self.reference_window.matrix_masks.len(), query_len);
                adapter
            });
            let score_table = self
                .checkpoint_score_table
                .as_ref()
                .expect("checkpoint align owns one complete score table");
            let mut mini_fill = DpCheckpointSquareScoredMiniFillAdapter {
                adapter: &mut adapter,
                problem: &problem,
                substitution_scoring: score_table,
                last_result: None,
            };
            let dispatch = if production {
                DpCheckpointNextDispatchOutcome::Production(
                    DpCheckpointProductionNextAlignmentOutcome {
                        returned: progress.next_alignment_production(
                            minimum_score,
                            random,
                            &mut mini_fill,
                        ),
                        result: None,
                    },
                )
            } else {
                DpCheckpointNextDispatchOutcome::FullState(progress.next_alignment(
                    minimum_score,
                    random,
                    &mut mini_fill,
                ))
            };
            let result = mini_fill.last_result;
            self.checkpoint_square_adapter = Some(adapter);
            (dispatch, result)
        };

        if self.orientation == Orientation::ReverseComplement {
            if let Some(result) = &mut result {
                result.invert_edits();
            }
        }

        self.current_alignment = progress.current_alignment;
        self.checkpoint_completed_candidate_successes = progress.completed_candidate_successes;
        self.checkpoint_completed_candidate_failures = progress.completed_candidate_failures;
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        self.checkpoint_backtrace_progress = Some(progress);
        Some(match dispatch {
            DpCheckpointNextDispatchOutcome::FullState(event) => {
                self.checkpoint_current_result = result;
                DpCheckpointNextDispatchOutcome::FullState(event)
            }
            DpCheckpointNextDispatchOutcome::Production(mut outcome) => {
                outcome.result = result;
                DpCheckpointNextDispatchOutcome::Production(outcome)
            }
        })
    }

    /// Minimal production dispatch for pristine `SwAligner::align`
    /// (`aligner_sw.cpp:477-512,657-700`) selecting only the end-to-end U8
    /// dense/non-checkpoint block. `None` means another unimplemented C++
    /// dispatch branch owns this problem.
    pub fn align_end_to_end_sse_u8_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<bool> {
        if self.state != DP_SW_STATE_INITED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
        {
            return None;
        }

        let selected = {
            let mut input = EeU8DenseAlignInput::new(
                self.read_profile,
                self.orientation,
                &self.reference_window.matrix_masks,
                self.minimum_score,
                self.checkpoint_min_len,
            );
            input.monotone = scoring.match_bonus() == 0;
            input.enable8 = self.enable8;
            crate::bowtie2_dp_ee_u8::end_to_end_sse_u8_dense_non_checkpoint_selected(input)
        };
        if !selected
            || self
                .read_profile
                .query_profile_slices(self.orientation, DpQueryProfileMode::EndToEnd)
                .is_none()
        {
            return None;
        }

        // aligner_sw.cpp:483-490.
        self.state = DP_SW_STATE_ALIGNED;
        self.candidates.clear();
        self.completed_candidates.clear();
        self.completed_candidate_successes = 0;
        self.completed_candidate_failures = 0;
        self.current_result = None;
        let mut reusable_backtrace_progress = self.sse_u8_backtrace_progress.take();
        self.best_score = i64::MIN;
        self.sse8_succeeded = false;
        self.sse16_succeeded = false;

        let profile_built = match self.orientation {
            Orientation::Forward => self.read_profile.sse_u8_forward_built,
            Orientation::ReverseComplement => self.read_profile.sse_u8_reverse_built,
        };
        if !profile_built {
            match self.orientation {
                Orientation::Forward => {
                    if let Some(profile) = self.sse_u8_forward_profile.as_mut() {
                        crate::bowtie2_dp_ee_u8::rebuild_end_to_end_sse_u8_query_profile_data(
                            profile,
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?;
                    } else {
                        self.sse_u8_forward_profile = Some(
                            crate::bowtie2_dp_ee_u8::build_end_to_end_sse_u8_query_profile_data(
                                self.read_profile,
                                self.orientation,
                                scoring,
                            )?,
                        );
                    }
                    self.read_profile.sse_u8_forward_built = true;
                }
                Orientation::ReverseComplement => {
                    if let Some(profile) = self.sse_u8_reverse_profile.as_mut() {
                        crate::bowtie2_dp_ee_u8::rebuild_end_to_end_sse_u8_query_profile_data(
                            profile,
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?;
                    } else {
                        self.sse_u8_reverse_profile = Some(
                            crate::bowtie2_dp_ee_u8::build_end_to_end_sse_u8_query_profile_data(
                                self.read_profile,
                                self.orientation,
                                scoring,
                            )?,
                        );
                    }
                    self.read_profile.sse_u8_reverse_built = true;
                }
            }
        }

        let profile = match self.orientation {
            Orientation::Forward => self.sse_u8_forward_profile.as_ref(),
            Orientation::ReverseComplement => self.sse_u8_reverse_profile.as_ref(),
        }
        .expect("selected EE U8 profile was built before fill");
        let mut input = EeU8DenseAlignInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.minimum_score,
            self.checkpoint_min_len,
        );
        input.monotone = scoring.match_bonus() == 0;
        input.enable8 = self.enable8;
        let alignment_slot = match self.orientation {
            Orientation::Forward => &mut self.sse_u8_forward_alignment,
            Orientation::ReverseComplement => &mut self.sse_u8_reverse_alignment,
        };
        let candidates = reusable_backtrace_progress
            .as_mut()
            .map(|progress| std::mem::take(&mut progress.candidates))
            .or_else(|| {
                alignment_slot
                    .as_mut()
                    .map(|alignment| std::mem::take(&mut alignment.candidates))
            })
            .unwrap_or_default();
        crate::bowtie2_dp_ee_u8::reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            scoring,
            profile,
            alignment_slot,
            candidates,
        )?;
        let alignment = alignment_slot
            .as_mut()
            .expect("selected EE/U8 fill initialized its worker matrix slot");

        // aligner_sw.cpp:512,658-700 and aligner_swsse_ee_u8.cpp:1202-1233.
        self.sse8_succeeded = alignment.sse8_succeeded;
        self.sse16_succeeded = alignment.sse16_succeeded;
        self.best_score = alignment.best_score;
        self.current_alignment = 0;
        if self.extend {
            self.sse_u8_extend_metrics.merge(alignment.metrics);
        } else {
            self.sse_u8_mate_metrics.merge(alignment.metrics);
        }
        let aligned = !alignment.candidates.is_empty();
        let backtrace_progress = match (aligned, reusable_backtrace_progress) {
            (true, Some(progress)) => Some(
                EeU8BacktraceProgress::from_alignment_production_reusing(alignment, Some(progress))
                    .expect("gathered EE/U8 candidates initialize backtrace progress"),
            ),
            (true, None) => Some(
                EeU8BacktraceProgress::from_alignment_production_reusing(alignment, None)
                    .expect("gathered EE/U8 candidates initialize backtrace progress"),
            ),
            (false, Some(mut progress)) => {
                let mut candidates = std::mem::take(&mut alignment.candidates);
                candidates.clear();
                progress.reinitialize(
                    alignment.matrix.row_count,
                    alignment.matrix.column_count,
                    candidates,
                );
                Some(progress)
            }
            (false, None) => None,
        };
        self.sse_u8_backtrace_progress = backtrace_progress;
        Some(aligned)
    }

    /// State-checked EE/U8 dense/non-checkpoint branch of pristine
    /// `SwAligner::nextAlignment` (`aligner_sw.cpp:709-1115`). The selected
    /// fill matrix remains owned by this aligner; only the owned backtrace
    /// progress advances between calls.
    pub fn next_alignment_end_to_end_sse_u8_dense_non_checkpoint<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<EeU8NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeU8BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() != 0
            || !self.enable8
            || self.read_profile.read_sse16
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || !self.sse8_succeeded
            || self.sse16_succeeded
        {
            return None;
        }

        let input = EeU8BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.sse_u8_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.sse_u8_reverse_alignment.as_ref(),
        }?;
        let progress = self.sse_u8_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let event = progress.next_alignment(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);
        let filtered_starts_delta = progress
            .filtered_starts
            .wrapping_sub(filtered_starts_before);
        let filtered_scores_delta = progress
            .filtered_scores
            .wrapping_sub(filtered_scores_before);
        let filtered_dominated_delta = progress
            .filtered_dominated
            .wrapping_sub(filtered_dominated_before);

        self.current_alignment = progress.cural;
        self.completed_candidate_successes = progress.completed_candidate_successes;
        self.completed_candidate_failures = progress.completed_candidate_failures;
        self.current_result.clone_from(&progress.current_result);
        if self.extend {
            self.sse_u8_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.sse_u8_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self
            .backtrace_filtered_starts
            .wrapping_add(filtered_starts_delta);
        self.backtrace_filtered_scores = self
            .backtrace_filtered_scores
            .wrapping_add(filtered_scores_delta);
        self.backtrace_filtered_dominated = self
            .backtrace_filtered_dominated
            .wrapping_add(filtered_dominated_delta);
        Some(event)
    }

    pub fn next_alignment_end_to_end_sse_u8_dense_non_checkpoint_production<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<EeU8ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeU8BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() != 0
            || !self.enable8
            || self.read_profile.read_sse16
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || !self.sse8_succeeded
            || self.sse16_succeeded
        {
            return None;
        }

        let input = EeU8BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.sse_u8_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.sse_u8_reverse_alignment.as_ref(),
        }?;
        let progress = self.sse_u8_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let outcome =
            progress.next_alignment_production(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.completed_candidate_successes = progress.completed_candidate_successes;
        self.completed_candidate_failures = progress.completed_candidate_failures;
        if self.extend {
            self.sse_u8_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.sse_u8_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(outcome)
    }

    /// Local U8 dense/non-checkpoint phase of pristine `SwAligner::align`
    /// (`aligner_sw.cpp:545-585`). This returns the U8 phase result directly;
    /// callers that model the full local dispatcher must inspect the retained
    /// U8 alignment's `flag == -2` outcome before falling through to Local/I16.
    pub fn align_local_sse_u8_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<bool> {
        if self.state != DP_SW_STATE_INITED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
        {
            return None;
        }

        let selected = {
            let mut input = LocU8DenseAlignInput::new(
                self.read_profile,
                self.orientation,
                &self.reference_window.matrix_masks,
                self.reference_window.right_guard_mask,
                self.minimum_score,
                self.checkpoint_min_len,
            );
            input.monotone = scoring.match_bonus() == 0;
            input.enable8 = self.enable8;
            crate::bowtie2_dp_loc_u8::local_sse_u8_dense_non_checkpoint_selected(input)
        };
        if !selected
            || self
                .read_profile
                .query_profile_slices(self.orientation, DpQueryProfileMode::Local)
                .is_none()
        {
            return None;
        }

        self.state = DP_SW_STATE_ALIGNED;
        self.loc_u8_candidates.clear();
        self.loc_u8_completed_candidates.clear();
        self.loc_u8_completed_candidate_successes = 0;
        self.loc_u8_completed_candidate_failures = 0;
        self.loc_u8_current_result = None;
        let mut reusable_backtrace_progress = self.loc_u8_backtrace_progress.take();
        self.best_score = i64::MIN;
        self.sse8_succeeded = false;
        self.sse16_succeeded = false;

        let profile_built = match self.orientation {
            Orientation::Forward => self.read_profile.sse_u8_forward_built,
            Orientation::ReverseComplement => self.read_profile.sse_u8_reverse_built,
        };
        let profile_present = match self.orientation {
            Orientation::Forward => self.loc_u8_forward_profile.is_some(),
            Orientation::ReverseComplement => self.loc_u8_reverse_profile.is_some(),
        };
        if !profile_built || !profile_present {
            match self.orientation {
                Orientation::Forward => {
                    if let Some(profile) = self.loc_u8_forward_profile.as_mut() {
                        crate::bowtie2_dp_loc_u8::rebuild_local_sse_u8_query_profile_data(
                            profile,
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?;
                    } else {
                        self.loc_u8_forward_profile = Some(
                            crate::bowtie2_dp_loc_u8::build_local_sse_u8_query_profile_data(
                                self.read_profile,
                                self.orientation,
                                scoring,
                            )?,
                        );
                    }
                    self.read_profile.sse_u8_forward_built = true;
                }
                Orientation::ReverseComplement => {
                    if let Some(profile) = self.loc_u8_reverse_profile.as_mut() {
                        crate::bowtie2_dp_loc_u8::rebuild_local_sse_u8_query_profile_data(
                            profile,
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?;
                    } else {
                        self.loc_u8_reverse_profile = Some(
                            crate::bowtie2_dp_loc_u8::build_local_sse_u8_query_profile_data(
                                self.read_profile,
                                self.orientation,
                                scoring,
                            )?,
                        );
                    }
                    self.read_profile.sse_u8_reverse_built = true;
                }
            }
        }

        let profile = match self.orientation {
            Orientation::Forward => self.loc_u8_forward_profile.as_ref(),
            Orientation::ReverseComplement => self.loc_u8_reverse_profile.as_ref(),
        }
        .expect("selected Local U8 profile was built before fill");
        let mut input = LocU8DenseAlignInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.reference_window.right_guard_mask,
            self.minimum_score,
            self.checkpoint_min_len,
        );
        input.monotone = scoring.match_bonus() == 0;
        input.enable8 = self.enable8;
        let alignment_slot = match self.orientation {
            Orientation::Forward => &mut self.loc_u8_forward_alignment,
            Orientation::ReverseComplement => &mut self.loc_u8_reverse_alignment,
        };
        let candidates = reusable_backtrace_progress
            .as_mut()
            .map(|progress| std::mem::take(&mut progress.candidates))
            .or_else(|| {
                alignment_slot
                    .as_mut()
                    .map(|alignment| std::mem::take(&mut alignment.candidates))
            })
            .unwrap_or_default();
        crate::bowtie2_dp_loc_u8::reinitialize_local_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            scoring,
            profile,
            alignment_slot,
            candidates,
        )?;
        let alignment = alignment_slot
            .as_mut()
            .expect("selected Local/U8 fill initialized its worker matrix slot");

        self.sse8_succeeded = alignment.sse8_succeeded;
        self.sse16_succeeded = false;
        self.best_score = alignment.best_score;
        self.current_alignment = 0;
        if self.extend {
            merge_loc_u8_dense_metrics(&mut self.loc_u8_extend_metrics, alignment.metrics);
        } else {
            merge_loc_u8_dense_metrics(&mut self.loc_u8_mate_metrics, alignment.metrics);
        }
        let aligned = !alignment.candidates.is_empty();
        let backtrace_progress = match (aligned, reusable_backtrace_progress) {
            (true, Some(progress)) => Some(
                LocU8BacktraceProgress::from_alignment_production_reusing(
                    alignment,
                    Some(progress),
                )
                .expect("gathered Local/U8 candidates initialize backtrace progress"),
            ),
            (true, None) => Some(
                LocU8BacktraceProgress::from_alignment_production_reusing(alignment, None)
                    .expect("gathered Local/U8 candidates initialize backtrace progress"),
            ),
            (false, Some(mut progress)) => {
                let mut candidates = std::mem::take(&mut alignment.candidates);
                candidates.clear();
                progress.reinitialize(alignment.matrix.row_count, candidates);
                Some(progress)
            }
            (false, None) => None,
        };
        self.loc_u8_backtrace_progress = backtrace_progress;
        Some(aligned)
    }

    /// Full dense/non-checkpoint local production dispatcher from
    /// `aligner_sw.cpp:545-585`. C++ initializes `flag = -2`, runs U8 only
    /// when enabled for the read, then enters I16 whenever `flag` remains -2.
    pub fn align_local_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<bool> {
        if self.enable8 && !self.read_profile.read_sse16 {
            let aligned = self.align_local_sse_u8_dense_non_checkpoint(scoring)?;
            let fallback_required = match self.orientation {
                Orientation::Forward => self.loc_u8_forward_alignment.as_ref(),
                Orientation::ReverseComplement => self.loc_u8_reverse_alignment.as_ref(),
            }
            .is_some_and(|alignment| alignment.i16_fallback_required);
            if fallback_required {
                self.state = DP_SW_STATE_INITED;
                self.align_local_sse_i16_dense_non_checkpoint(scoring)
            } else {
                Some(aligned)
            }
        } else {
            self.align_local_sse_i16_dense_non_checkpoint(scoring)
        }
    }

    /// Local U8 dense/non-checkpoint branch of pristine
    /// `SwAligner::nextAlignment` (`aligner_sw.cpp:917-1115`).
    pub fn next_alignment_local_sse_u8_dense_non_checkpoint<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<LocU8NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocU8BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() == 0
            || !self.enable8
            || self.read_profile.read_sse16
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || !self.sse8_succeeded
            || self.sse16_succeeded
        {
            return None;
        }

        let input = LocU8BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.loc_u8_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.loc_u8_reverse_alignment.as_ref(),
        }?;
        let progress = self.loc_u8_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let event = progress.next_alignment(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.loc_u8_completed_candidate_successes = progress.completed_candidate_successes;
        self.loc_u8_completed_candidate_failures = progress.completed_candidate_failures;
        self.loc_u8_current_result
            .clone_from(&progress.current_result);
        if self.extend {
            self.loc_u8_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.loc_u8_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(event)
    }

    pub fn next_alignment_local_sse_u8_dense_non_checkpoint_production<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<LocU8ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocU8BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() == 0
            || !self.enable8
            || self.read_profile.read_sse16
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || !self.sse8_succeeded
            || self.sse16_succeeded
        {
            return None;
        }

        let input = LocU8BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.loc_u8_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.loc_u8_reverse_alignment.as_ref(),
        }?;
        let progress = self.loc_u8_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let outcome =
            progress.next_alignment_production(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.loc_u8_completed_candidate_successes = progress.completed_candidate_successes;
        self.loc_u8_completed_candidate_failures = progress.completed_candidate_failures;
        if self.extend {
            self.loc_u8_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.loc_u8_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(outcome)
    }

    /// End-to-end I16 dense/non-checkpoint branch of pristine
    /// `SwAligner::align` (`aligner_sw.cpp:489-693`).
    pub fn align_end_to_end_sse_i16_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<bool> {
        if self.state != DP_SW_STATE_INITED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
        {
            return None;
        }

        let selected = {
            let mut input = EeI16DenseAlignInput::new(
                self.read_profile,
                self.orientation,
                &self.reference_window.matrix_masks,
                self.minimum_score,
                self.checkpoint_min_len,
            );
            input.monotone = scoring.match_bonus() == 0;
            input.enable8 = self.enable8;
            crate::bowtie2_dp_ee_i16::end_to_end_sse_i16_dense_non_checkpoint_selected(input)
        };
        if !selected
            || self
                .read_profile
                .query_profile_slices(self.orientation, DpQueryProfileMode::EndToEnd)
                .is_none()
        {
            return None;
        }

        self.state = DP_SW_STATE_ALIGNED;
        self.i16_candidates.clear();
        self.i16_completed_candidates.clear();
        self.i16_completed_candidate_successes = 0;
        self.i16_completed_candidate_failures = 0;
        self.i16_current_result = None;
        let mut reusable_backtrace_progress = self.sse_i16_backtrace_progress.take();
        self.best_score = i64::MIN;
        self.sse8_succeeded = false;
        self.sse16_succeeded = false;

        let profile_built = match self.orientation {
            Orientation::Forward => self.read_profile.sse_i16_forward_built,
            Orientation::ReverseComplement => self.read_profile.sse_i16_reverse_built,
        };
        if !profile_built {
            match self.orientation {
                Orientation::Forward => {
                    if let Some(profile) = self.sse_i16_forward_profile.as_mut() {
                        crate::bowtie2_dp_ee_i16::rebuild_end_to_end_sse_i16_query_profile_data(
                            profile,
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?;
                    } else {
                        self.sse_i16_forward_profile = Some(
                            crate::bowtie2_dp_ee_i16::build_end_to_end_sse_i16_query_profile_data(
                                self.read_profile,
                                self.orientation,
                                scoring,
                            )?,
                        );
                    }
                    self.read_profile.sse_i16_forward_built = true;
                }
                Orientation::ReverseComplement => {
                    if let Some(profile) = self.sse_i16_reverse_profile.as_mut() {
                        crate::bowtie2_dp_ee_i16::rebuild_end_to_end_sse_i16_query_profile_data(
                            profile,
                            self.read_profile,
                            self.orientation,
                            scoring,
                        )?;
                    } else {
                        self.sse_i16_reverse_profile = Some(
                            crate::bowtie2_dp_ee_i16::build_end_to_end_sse_i16_query_profile_data(
                                self.read_profile,
                                self.orientation,
                                scoring,
                            )?,
                        );
                    }
                    self.read_profile.sse_i16_reverse_built = true;
                }
            }
        }

        let profile = match self.orientation {
            Orientation::Forward => self.sse_i16_forward_profile.as_ref(),
            Orientation::ReverseComplement => self.sse_i16_reverse_profile.as_ref(),
        }
        .expect("selected EE I16 profile was built before fill");
        let mut input = EeI16DenseAlignInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.minimum_score,
            self.checkpoint_min_len,
        );
        input.monotone = scoring.match_bonus() == 0;
        input.enable8 = self.enable8;
        let alignment_slot = match self.orientation {
            Orientation::Forward => &mut self.sse_i16_forward_alignment,
            Orientation::ReverseComplement => &mut self.sse_i16_reverse_alignment,
        };
        let candidates = reusable_backtrace_progress
            .as_mut()
            .map(|progress| std::mem::take(&mut progress.candidates))
            .or_else(|| {
                alignment_slot
                    .as_mut()
                    .map(|alignment| std::mem::take(&mut alignment.candidates))
            })
            .unwrap_or_default();
        crate::bowtie2_dp_ee_i16::reinitialize_end_to_end_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            scoring,
            profile,
            alignment_slot,
            candidates,
        )?;
        let alignment = alignment_slot
            .as_mut()
            .expect("selected EE/I16 fill initialized its worker matrix slot");

        self.sse8_succeeded = alignment.sse8_succeeded;
        self.sse16_succeeded = alignment.sse16_succeeded;
        self.best_score = alignment.best_score;
        self.current_alignment = 0;
        if self.extend {
            self.sse_i16_extend_metrics.merge(alignment.metrics);
        } else {
            self.sse_i16_mate_metrics.merge(alignment.metrics);
        }
        let aligned = !alignment.candidates.is_empty();
        let backtrace_progress = match (aligned, reusable_backtrace_progress) {
            (true, Some(progress)) => Some(
                EeI16BacktraceProgress::from_alignment_production_reusing(
                    alignment,
                    Some(progress),
                )
                .expect("gathered EE/I16 candidates initialize backtrace progress"),
            ),
            (true, None) => Some(
                EeI16BacktraceProgress::from_alignment_production_reusing(alignment, None)
                    .expect("gathered EE/I16 candidates initialize backtrace progress"),
            ),
            (false, Some(mut progress)) => {
                let mut candidates = std::mem::take(&mut alignment.candidates);
                candidates.clear();
                progress.reinitialize(
                    alignment.matrix.row_count,
                    alignment.matrix.column_count,
                    candidates,
                );
                Some(progress)
            }
            (false, None) => None,
        };
        self.sse_i16_backtrace_progress = backtrace_progress;
        Some(aligned)
    }

    /// EE/I16 dense/non-checkpoint branch of pristine
    /// `SwAligner::nextAlignment` (`aligner_sw.cpp:709-1115`).
    pub fn next_alignment_end_to_end_sse_i16_dense_non_checkpoint<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<EeI16NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeI16BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() != 0
            || (self.enable8 && !self.read_profile.read_sse16 && self.minimum_score >= -254)
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || self.sse8_succeeded
            || !self.sse16_succeeded
        {
            return None;
        }

        let input = EeI16BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.sse_i16_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.sse_i16_reverse_alignment.as_ref(),
        }?;
        let progress = self.sse_i16_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let event = progress.next_alignment(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.i16_completed_candidate_successes = progress.completed_candidate_successes;
        self.i16_completed_candidate_failures = progress.completed_candidate_failures;
        self.i16_current_result.clone_from(&progress.current_result);
        if self.extend {
            self.sse_i16_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.sse_i16_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(event)
    }

    pub fn next_alignment_end_to_end_sse_i16_dense_non_checkpoint_production<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<EeI16ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: EeI16BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() != 0
            || (self.enable8 && !self.read_profile.read_sse16 && self.minimum_score >= -254)
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || self.sse8_succeeded
            || !self.sse16_succeeded
        {
            return None;
        }

        let input = EeI16BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.sse_i16_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.sse_i16_reverse_alignment.as_ref(),
        }?;
        let progress = self.sse_i16_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let outcome =
            progress.next_alignment_production(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.i16_completed_candidate_successes = progress.completed_candidate_successes;
        self.i16_completed_candidate_failures = progress.completed_candidate_failures;
        if self.extend {
            self.sse_i16_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.sse_i16_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(outcome)
    }

    /// Local I16 dense/non-checkpoint branch of pristine `SwAligner::align`
    /// (`aligner_sw.cpp:545-693`). Selection and fill remain owned by the
    /// direct-C++-verified Local/I16 module.
    pub fn align_local_sse_i16_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
        &mut self,
        scoring: &S,
    ) -> Option<bool> {
        if self.state != DP_SW_STATE_INITED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
        {
            return None;
        }

        let mut input = LocI16DenseAlignInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.reference_window.right_guard_mask,
            self.minimum_score,
            self.checkpoint_min_len,
        );
        input.monotone = scoring.match_bonus() == 0;
        let selected =
            crate::bowtie2_dp_loc_i16::local_sse_i16_dense_non_checkpoint_selected(input);
        if !selected
            || self
                .read_profile
                .query_profile_slices(self.orientation, DpQueryProfileMode::Local)
                .is_none()
        {
            return None;
        }

        self.state = DP_SW_STATE_ALIGNED;
        self.loc_i16_candidates.clear();
        self.loc_i16_completed_candidates.clear();
        self.loc_i16_completed_candidate_successes = 0;
        self.loc_i16_completed_candidate_failures = 0;
        self.loc_i16_current_result = None;
        let mut reusable_backtrace_progress = self.loc_i16_backtrace_progress.take();
        self.best_score = i64::MIN;
        self.sse8_succeeded = false;
        self.sse16_succeeded = false;

        self.ensure_local_sse_i16_profile(scoring)?;

        let profile = match self.orientation {
            Orientation::Forward => self.loc_i16_forward_profile.as_ref(),
            Orientation::ReverseComplement => self.loc_i16_reverse_profile.as_ref(),
        }
        .expect("selected Local I16 profile was built before fill");
        let mut input = LocI16DenseAlignInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.reference_window.right_guard_mask,
            self.minimum_score,
            self.checkpoint_min_len,
        );
        input.monotone = scoring.match_bonus() == 0;
        let alignment_slot = match self.orientation {
            Orientation::Forward => &mut self.loc_i16_forward_alignment,
            Orientation::ReverseComplement => &mut self.loc_i16_reverse_alignment,
        };
        let candidates = reusable_backtrace_progress
            .as_mut()
            .map(|progress| std::mem::take(&mut progress.candidates))
            .or_else(|| {
                alignment_slot
                    .as_mut()
                    .map(|alignment| std::mem::take(&mut alignment.candidates))
            })
            .unwrap_or_default();
        crate::bowtie2_dp_loc_i16::reinitialize_local_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            scoring,
            profile,
            alignment_slot,
            candidates,
        )?;
        let alignment = alignment_slot
            .as_mut()
            .expect("selected Local/I16 fill initialized its worker matrix slot");

        self.sse8_succeeded = false;
        self.sse16_succeeded = alignment.sse16_succeeded;
        self.best_score = alignment.best_score;
        self.current_alignment = 0;
        if self.extend {
            merge_loc_i16_dense_metrics(&mut self.loc_i16_extend_metrics, alignment.metrics);
        } else {
            merge_loc_i16_dense_metrics(&mut self.loc_i16_mate_metrics, alignment.metrics);
        }
        let aligned = !alignment.candidates.is_empty();
        let backtrace_progress = match (aligned, reusable_backtrace_progress) {
            (true, Some(progress)) => Some(
                LocI16BacktraceProgress::from_alignment_production_reusing(
                    alignment,
                    Some(progress),
                )
                .expect("gathered Local/I16 candidates initialize backtrace progress"),
            ),
            (true, None) => Some(
                LocI16BacktraceProgress::from_alignment_production_reusing(alignment, None)
                    .expect("gathered Local/I16 candidates initialize backtrace progress"),
            ),
            (false, Some(mut progress)) => {
                let mut candidates = std::mem::take(&mut alignment.candidates);
                candidates.clear();
                progress.reinitialize(alignment.matrix.row_count, candidates);
                Some(progress)
            }
            (false, None) => None,
        };
        self.loc_i16_backtrace_progress = backtrace_progress;
        Some(aligned)
    }

    /// Local I16 dense/non-checkpoint branch of pristine
    /// `SwAligner::nextAlignment` (`aligner_sw.cpp:917-1115`).
    pub fn next_alignment_local_sse_i16_dense_non_checkpoint<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<LocI16NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocI16BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() == 0
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || self.sse8_succeeded
            || !self.sse16_succeeded
        {
            return None;
        }

        let input = LocI16BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.loc_i16_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.loc_i16_reverse_alignment.as_ref(),
        }?;
        let progress = self.loc_i16_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let event = progress.next_alignment(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.loc_i16_completed_candidate_successes = progress.completed_candidate_successes;
        self.loc_i16_completed_candidate_failures = progress.completed_candidate_failures;
        self.loc_i16_current_result
            .clone_from(&progress.current_result);
        if self.extend {
            self.loc_i16_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.loc_i16_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(event)
    }

    pub fn next_alignment_local_sse_i16_dense_non_checkpoint_production<S, R>(
        &mut self,
        minimum_score: i64,
        scoring: &S,
        random: &mut R,
    ) -> Option<LocI16ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocI16BacktraceRandomSource + ?Sized,
    {
        if self.state != DP_SW_STATE_ALIGNED
            || !self.read_profile.initialized_read
            || !self.initialized_reference
            || scoring.match_bonus() == 0
            || self.read_profile.dp_rows() >= self.checkpoint_min_len
            || self.sse8_succeeded
            || !self.sse16_succeeded
        {
            return None;
        }

        let input = LocI16BacktraceInput::new(
            self.read_profile,
            self.orientation,
            &self.reference_window.matrix_masks,
            self.rect,
            self.reference_id,
            self.reference_len,
            self.minimum_score,
            self.read_gap_limit,
            self.reference_gap_limit,
            scoring,
        );
        let alignment = match self.orientation {
            Orientation::Forward => self.loc_i16_forward_alignment.as_ref(),
            Orientation::ReverseComplement => self.loc_i16_reverse_alignment.as_ref(),
        }?;
        let progress = self.loc_i16_backtrace_progress.as_mut()?;
        let metrics_before = progress.metrics;
        let filtered_starts_before = progress.filtered_starts;
        let filtered_scores_before = progress.filtered_scores;
        let filtered_dominated_before = progress.filtered_dominated;
        let outcome =
            progress.next_alignment_production(alignment, input, minimum_score, random)?;
        let metrics_delta = progress.metrics.wrapping_difference(metrics_before);

        self.current_alignment = progress.cural;
        self.loc_i16_completed_candidate_successes = progress.completed_candidate_successes;
        self.loc_i16_completed_candidate_failures = progress.completed_candidate_failures;
        if self.extend {
            self.loc_i16_extend_backtrace_metrics.merge(metrics_delta);
        } else {
            self.loc_i16_mate_backtrace_metrics.merge(metrics_delta);
        }
        self.backtrace_filtered_starts = self.backtrace_filtered_starts.wrapping_add(
            progress
                .filtered_starts
                .wrapping_sub(filtered_starts_before),
        );
        self.backtrace_filtered_scores = self.backtrace_filtered_scores.wrapping_add(
            progress
                .filtered_scores
                .wrapping_sub(filtered_scores_before),
        );
        self.backtrace_filtered_dominated = self.backtrace_filtered_dominated.wrapping_add(
            progress
                .filtered_dominated
                .wrapping_sub(filtered_dominated_before),
        );
        Some(outcome)
    }

    /// Re-run the two pristine `SwAligner::initRef` overloads on this same
    /// object (`aligner_sw.cpp:66-126,137-253`).
    pub fn reinitialize_reference<R: GenomeReference + ?Sized>(
        &mut self,
        references: &R,
        rect: DpRect,
        input: DpReferenceInitInput,
    ) -> bool {
        if !rect.prepare_reference_window_reusing(
            references,
            DpReferenceWindowInput::new(input.reference_id, input.reference_len, input.upto),
            &mut self.reference_window,
        ) {
            return false;
        }
        let oriented = self.read_profile.oriented(input.orientation);
        let reference_width = self.reference_window.matrix_width();

        self.state = DP_SW_STATE_INITED;
        self.orientation = input.orientation;
        self.selected_read = oriented.read;
        self.selected_qualities = oriented.qualities;
        self.reference_id = input.reference_id;
        self.reference_start = 0;
        self.reference_end = reference_width as i64;
        self.reference_len = input.reference_len;
        self.rect = rect;
        self.minimum_score = input.minimum_score;
        self.read_gap_limit = input.max_read_gaps as usize;
        self.reference_gap_limit = input.max_reference_gaps as usize;
        self.current_alignment = 0;
        if let Some(progress) = self.sse_u8_backtrace_progress.as_mut() {
            progress.cural = 0;
        }
        if let Some(progress) = self.loc_i16_backtrace_progress.as_mut() {
            progress.cural = 0;
        }
        self.initialized_reference = true;
        self.enable8 = input.enable8;
        self.extend = input.extend;
        self.checkpoint_min_len = input.checkpoint_min_len;
        self.checkpoint_period_pow2 = input.checkpoint_period_pow2;
        self.checkpoint_ef = true;
        self.checkpoint_triangular = input.triangular_mini_fills;
        self.backtrace.query = oriented.read;
        self.backtrace.qualities = oriented.qualities;
        self.backtrace.query_len = self.read_profile.dp_rows();
        self.backtrace.reference_start_index = 0;
        self.backtrace.reference_len = reference_width;
        self.backtrace.problem_reference_len = reference_width as i64;
        self.backtrace.total_reference_len = input.reference_len;
        self.backtrace.reference_id = input.reference_id;
        self.backtrace.reference_offset = 0;
        self.backtrace.orientation = input.orientation;
        self.backtrace.rect = rect;
        self.backtrace.rect_attached = true;
        self.backtrace.checkpointer_attached = true;
        self.backtrace.scoring_attached = true;
        self.backtrace.n_ceil = self.read_profile.n_ceil as usize;
        self.backtrace.reinitialize_containers();
        true
    }
}

fn merge_loc_i16_dense_metrics(target: &mut LocI16DenseMetrics, other: LocI16DenseMetrics) {
    target.dp = target.dp.wrapping_add(other.dp);
    target.dp_saturated = target.dp_saturated.wrapping_add(other.dp_saturated);
    target.dp_failed = target.dp_failed.wrapping_add(other.dp_failed);
    target.dp_succeeded = target.dp_succeeded.wrapping_add(other.dp_succeeded);
    target.columns = target.columns.wrapping_add(other.columns);
    target.cells = target.cells.wrapping_add(other.cells);
    target.inner = target.inner.wrapping_add(other.inner);
    target.lazy_f_fixups = target.lazy_f_fixups.wrapping_add(other.lazy_f_fixups);
    target.gathered_solutions = target
        .gathered_solutions
        .wrapping_add(other.gathered_solutions);
}

fn merge_loc_i16_checkpoint_metrics(
    target: &mut LocI16DenseMetrics,
    other: LocI16CheckpointMetrics,
) {
    target.dp = target.dp.wrapping_add(other.dp);
    target.dp_saturated = target.dp_saturated.wrapping_add(other.dp_saturated);
    target.dp_failed = target.dp_failed.wrapping_add(other.dp_failed);
    target.dp_succeeded = target.dp_succeeded.wrapping_add(other.dp_succeeded);
    target.columns = target.columns.wrapping_add(other.columns);
    target.cells = target.cells.wrapping_add(other.cells);
    target.inner = target.inner.wrapping_add(other.inner);
    target.lazy_f_fixups = target.lazy_f_fixups.wrapping_add(other.lazy_f_fixups);
    target.gathered_solutions = target
        .gathered_solutions
        .wrapping_add(other.gathered_solutions);
}

fn merge_loc_u8_dense_metrics(target: &mut LocU8DenseMetrics, other: LocU8DenseMetrics) {
    target.dp = target.dp.wrapping_add(other.dp);
    target.dp_saturated = target.dp_saturated.wrapping_add(other.dp_saturated);
    target.dp_failed = target.dp_failed.wrapping_add(other.dp_failed);
    target.dp_succeeded = target.dp_succeeded.wrapping_add(other.dp_succeeded);
    target.columns = target.columns.wrapping_add(other.columns);
    target.cells = target.cells.wrapping_add(other.cells);
    target.inner = target.inner.wrapping_add(other.inner);
    target.lazy_f_fixups = target.lazy_f_fixups.wrapping_add(other.lazy_f_fixups);
    target.gathered_solutions = target
        .gathered_solutions
        .wrapping_add(other.gathered_solutions);
}

fn reference_mask(code: u8) -> u8 {
    assert!(code <= DP_REFERENCE_N_CODE);
    1_u8 << code
}

fn cxx_m64_add_size_t(value: i64, addend: usize) -> i64 {
    (value as u64).wrapping_add(addend as u64) as i64
}

fn cxx_m64_sub_size_t(value: i64, subtrahend: usize) -> i64 {
    (value as u64).wrapping_sub(subtrahend as u64) as i64
}

fn cxx_m64_signed_interval_len(first: i64, last: i64) -> usize {
    (last as u64).wrapping_sub(first as u64).wrapping_add(1) as usize
}

fn cxx_m64_half_open_len(first: i64, end: i64) -> usize {
    (end as u64).wrapping_sub(first as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_input(off: i64) -> SeedExtensionFrameInput {
        SeedExtensionFrameInput::new(off, 80, 500, 10, 10, 0, 100)
    }

    #[test]
    fn seed_extension_edges_match_pristine_oracle() {
        let framer = DpFramer::new(true);

        let left = framer.frame_seed_extension_rect(oracle_input(0));
        assert!(left.framed);
        assert_eq!(
            left.rect,
            DpRect {
                refl: 0,
                refr: 99,
                refl_pretrim: -20,
                refr_pretrim: 99,
                triml: 20,
                trimr: 0,
                corel: 10,
                corer: 30,
                maxgap: 10,
            }
        );

        let interior = framer.frame_seed_extension_rect(oracle_input(100));
        assert!(interior.framed);
        assert_eq!(interior.rect.refl_pretrim, 80);
        assert_eq!(interior.rect.refr_pretrim, 199);
        assert_eq!(interior.rect.refl, 80);
        assert_eq!(interior.rect.refr, 199);
        assert_eq!(interior.rect.matrix_width(), 120);

        let right = framer.frame_seed_extension_rect(oracle_input(490));
        assert!(right.framed);
        assert_eq!(right.rect.refl_pretrim, 470);
        assert_eq!(right.rect.refr_pretrim, 589);
        assert_eq!(right.rect.refl, 470);
        assert_eq!(right.rect.refr, 499);
        assert_eq!(right.rect.trimr, 90);
        assert_eq!(right.rect.matrix_width(), 30);
    }

    #[test]
    fn maxhalf_caps_the_seed_gap_band() {
        let result = DpFramer::new(true)
            .frame_seed_extension_rect(SeedExtensionFrameInput::new(100, 20, 500, 15, 10, 0, 4));
        assert_eq!(result.rect.maxgap, 4);
        assert_eq!(result.rect.refl_pretrim, 92);
        assert_eq!(result.rect.refr_pretrim, 127);
        assert_eq!((result.rect.corel, result.rect.corer), (4, 12));
        assert_eq!(result.rect.core_interval(), (96, 9));
    }

    #[test]
    fn reusable_aligner_state_roundtrips_across_borrowed_init_states() {
        let read = vec![0; 8];
        let qualities = vec![b'I'; 8];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read, &read, &qualities, &qualities, 0, 8, 1,
        ));
        let reference = TestReference::new(vec![0; 100]);
        let rect = DpFramer::new(false)
            .frame_seed_extension_rect(SeedExtensionFrameInput::new(20, 8, 100, 2, 2, 0, 2))
            .rect;
        let mut aligner = profile
            .initialize_reference(
                &reference,
                rect,
                DpReferenceInitInput::new(
                    Orientation::Forward,
                    0,
                    100,
                    -8,
                    2,
                    2,
                    true,
                    2000,
                    4,
                    false,
                    true,
                    10,
                ),
            )
            .expect("test reference initialization");
        let candidate = EeU8Candidate {
            row: 3,
            column: 7,
            score: -4,
            fate: 0,
        };
        let local_i16_candidate = LocI16Candidate {
            row: 2,
            column: 5,
            score: 6,
            fate: 0,
        };
        let mut reusable = DpSwAlignerReusableState {
            backtrace_filtered_starts: 7,
            candidates: vec![candidate],
            loc_i16_candidates: vec![local_i16_candidate],
            ..DpSwAlignerReusableState::default()
        };
        assert!(reusable.sse_u8_forward_checkpoint_workspace.reinitialize(8));
        assert!(
            reusable
                .sse_u8_reverse_checkpoint_workspace
                .reinitialize(12)
        );
        reusable
            .loc_u8_forward_checkpoint_workspace
            .reset_for_test(16)
            .expect("Local/U8 forward workspace");
        reusable
            .loc_u8_reverse_checkpoint_workspace
            .reset_for_test(20)
            .expect("Local/U8 reverse workspace");
        reusable
            .sse_i16_forward_checkpoint_workspace
            .reset_for_test(24);
        reusable
            .sse_i16_reverse_checkpoint_workspace
            .reset_for_test(28);
        reusable
            .loc_i16_forward_checkpoint_workspace
            .reset_for_test(4)
            .expect("Local/I16 forward workspace");
        reusable
            .loc_i16_reverse_checkpoint_workspace
            .reset_for_test(5)
            .expect("Local/I16 reverse workspace");
        let checkpoint_allocations = checkpoint_workspace_allocations(&reusable);

        aligner.swap_reusable_state(&mut reusable);
        assert_eq!(aligner.backtrace_filtered_starts, 7);
        assert_eq!(aligner.candidates, vec![candidate]);
        assert_eq!(aligner.loc_i16_candidates, vec![local_i16_candidate]);
        assert_eq!(reusable.backtrace_filtered_starts, 0);
        assert!(reusable.candidates.is_empty());
        assert!(reusable.loc_i16_candidates.is_empty());
        assert_eq!(
            checkpoint_workspace_allocations_from_aligner(&aligner),
            checkpoint_allocations
        );

        aligner.backtrace_filtered_starts = 11;
        aligner.candidates[0].fate = 2;
        aligner.loc_i16_candidates[0].fate = 4;
        aligner.swap_reusable_state(&mut reusable);
        assert_eq!(reusable.backtrace_filtered_starts, 11);
        assert_eq!(reusable.candidates[0].fate, 2);
        assert_eq!(reusable.loc_i16_candidates[0].fate, 4);
        assert_eq!(
            checkpoint_workspace_allocations(&reusable),
            checkpoint_allocations
        );
    }

    fn checkpoint_workspace_allocations(
        reusable: &DpSwAlignerReusableState,
    ) -> [(usize, usize); 8] {
        [
            (
                reusable
                    .sse_u8_forward_checkpoint_workspace
                    .active_vectors()
                    .as_ptr() as usize,
                reusable.sse_u8_forward_checkpoint_workspace.capacity(),
            ),
            (
                reusable
                    .sse_u8_reverse_checkpoint_workspace
                    .active_vectors()
                    .as_ptr() as usize,
                reusable.sse_u8_reverse_checkpoint_workspace.capacity(),
            ),
            (
                reusable
                    .loc_u8_forward_checkpoint_workspace
                    .allocation_address(),
                reusable
                    .loc_u8_forward_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                reusable
                    .loc_u8_reverse_checkpoint_workspace
                    .allocation_address(),
                reusable
                    .loc_u8_reverse_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                reusable
                    .sse_i16_forward_checkpoint_workspace
                    .allocation_address(),
                reusable
                    .sse_i16_forward_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                reusable
                    .sse_i16_reverse_checkpoint_workspace
                    .allocation_address(),
                reusable
                    .sse_i16_reverse_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                reusable.loc_i16_forward_checkpoint_workspace.storage_ptr() as usize,
                reusable
                    .loc_i16_forward_checkpoint_workspace
                    .capacity_vectors(),
            ),
            (
                reusable.loc_i16_reverse_checkpoint_workspace.storage_ptr() as usize,
                reusable
                    .loc_i16_reverse_checkpoint_workspace
                    .capacity_vectors(),
            ),
        ]
    }

    fn checkpoint_workspace_allocations_from_aligner(
        aligner: &DpSwAlignerInitState<'_>,
    ) -> [(usize, usize); 8] {
        [
            (
                aligner
                    .sse_u8_forward_checkpoint_workspace
                    .active_vectors()
                    .as_ptr() as usize,
                aligner.sse_u8_forward_checkpoint_workspace.capacity(),
            ),
            (
                aligner
                    .sse_u8_reverse_checkpoint_workspace
                    .active_vectors()
                    .as_ptr() as usize,
                aligner.sse_u8_reverse_checkpoint_workspace.capacity(),
            ),
            (
                aligner
                    .loc_u8_forward_checkpoint_workspace
                    .allocation_address(),
                aligner
                    .loc_u8_forward_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                aligner
                    .loc_u8_reverse_checkpoint_workspace
                    .allocation_address(),
                aligner
                    .loc_u8_reverse_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                aligner
                    .sse_i16_forward_checkpoint_workspace
                    .allocation_address(),
                aligner
                    .sse_i16_forward_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                aligner
                    .sse_i16_reverse_checkpoint_workspace
                    .allocation_address(),
                aligner
                    .sse_i16_reverse_checkpoint_workspace
                    .allocation_capacity(),
            ),
            (
                aligner.loc_i16_forward_checkpoint_workspace.storage_ptr() as usize,
                aligner
                    .loc_i16_forward_checkpoint_workspace
                    .capacity_vectors(),
            ),
            (
                aligner.loc_i16_reverse_checkpoint_workspace.storage_ptr() as usize,
                aligner
                    .loc_i16_reverse_checkpoint_workspace
                    .capacity_vectors(),
            ),
        ]
    }

    #[test]
    fn maxns_equal_to_read_length_loses_one_column_of_leeway() {
        let framer = DpFramer::new(false);
        let untrimmed = framer
            .frame_seed_extension_rect(SeedExtensionFrameInput::new(-9, 10, 100, 0, 0, 10, 100));
        assert_eq!(untrimmed.rect.refl, -9);
        assert_eq!(untrimmed.rect.triml, 0);

        let trimmed = framer
            .frame_seed_extension_rect(SeedExtensionFrameInput::new(-10, 10, 100, 0, 0, 10, 100));
        assert_eq!(trimmed.rect.refl_pretrim, -10);
        assert_eq!(trimmed.rect.refl, -9);
        assert_eq!(trimmed.rect.triml, 1);
    }

    #[test]
    fn entirely_trimmed_result_retains_the_cxx_output_rectangle() {
        let result = DpFramer::new(true)
            .frame_seed_extension_rect(SeedExtensionFrameInput::new(-100, 10, 50, 0, 0, 0, 100));
        assert!(!result.framed);
        assert!(result.rect.entirely_trimmed());
        assert_eq!(result.rect.refl_pretrim, -100);
        assert_eq!(result.rect.refr_pretrim, -91);
        assert_eq!(result.rect.refl, 0);
        assert_eq!(result.rect.refr, -91);
        assert_eq!(result.rect.triml, 100);
        assert_eq!(result.rect.matrix_width(), 0);
    }

    #[test]
    fn reference_window_matches_interior_and_right_guard_oracle() {
        let reference = TestReference::new(vec![0; 500]);
        let framer = DpFramer::new(true);

        let interior = framer
            .frame_seed_extension_rect(oracle_input(100))
            .prepare_reference_window(&reference, DpReferenceWindowInput::new(0, 500, 0))
            .expect("interior rectangle");
        assert_eq!(interior.matrix_reference_start, 80);
        assert_eq!(interior.matrix_reference_end_exclusive, 200);
        assert_eq!(interior.matrix_width(), 120);
        assert!(interior.matrix_masks.iter().all(|mask| *mask == 1));
        assert_eq!(interior.right_guard_reference_offset, 200);
        assert_eq!(interior.right_guard_mask, 1);
        assert_eq!(interior.ns_upto, 0);

        let right = framer
            .frame_seed_extension_rect(oracle_input(490))
            .prepare_reference_window(&reference, DpReferenceWindowInput::new(0, 500, 0))
            .expect("right-edge rectangle");
        assert_eq!(right.matrix_reference_start, 470);
        assert_eq!(right.matrix_reference_end_exclusive, 500);
        assert_eq!(right.matrix_width(), 30);
        assert_eq!(right.right_guard_reference_offset, 500);
        assert_eq!(right.right_guard_mask, DP_REFERENCE_N_MASK);
        assert_eq!(right.ns_upto, 0);
    }

    #[test]
    fn reference_window_counts_the_guard_n_when_upto_reaches_it() {
        let reference = TestReference::new(vec![0; 500]);
        let frame = DpFramer::new(true).frame_seed_extension_rect(oracle_input(490));
        let matrix_width = frame.rect.matrix_width();
        let window = frame
            .prepare_reference_window(
                &reference,
                DpReferenceWindowInput::new(0, 500, matrix_width + 1),
            )
            .expect("right-edge rectangle");
        assert_eq!(window.ns_upto, 1);
    }

    #[test]
    fn reference_window_preserves_allowed_left_overhang_as_n_masks() {
        let reference = TestReference::new(vec![0, 1, 2, 3, 0]);
        let frame = DpFramer::new(false)
            .frame_seed_extension_rect(SeedExtensionFrameInput::new(-2, 4, 5, 0, 0, 2, 100));
        assert_eq!((frame.rect.refl, frame.rect.refr), (-2, 1));

        let window = frame
            .prepare_reference_window(&reference, DpReferenceWindowInput::new(0, 5, 5))
            .expect("left-overhanging rectangle");
        assert_eq!(
            window.matrix_masks,
            vec![DP_REFERENCE_N_MASK, DP_REFERENCE_N_MASK, 1, 2]
        );
        assert_eq!(window.right_guard_reference_offset, 2);
        assert_eq!(window.right_guard_mask, 4);
        assert_eq!(window.ns_upto, 2);
    }

    #[test]
    fn init_read_models_mode_specific_unoffset_query_profile_spans() {
        let forward = [0, 1, 2, 3, 4];
        let reverse = [4, 3, 2, 1, 0];
        let forward_qualities = [33, 34, 35, 36, 37];
        let reverse_qualities = [37, 36, 35, 34, 33];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &forward,
            &reverse,
            &forward_qualities,
            &reverse_qualities,
            2,
            5,
            7,
        ));

        assert_eq!(profile.forward_read, forward);
        assert_eq!(profile.reverse_read, reverse);
        assert_eq!(profile.rdi, 2);
        assert_eq!(profile.rdf, 5);
        assert_eq!(profile.dp_rows(), 3);

        let end_to_end = profile
            .query_profile_slices(
                Orientation::Forward,
                DpQueryProfileMode::from_scoring_monotone(true),
            )
            .unwrap();
        assert_eq!(end_to_end.read, &forward[..3]);
        assert_eq!(end_to_end.qualities, &forward_qualities[..3]);
        assert_ne!(end_to_end.read, &forward[2..5]);

        let local = profile
            .query_profile_slices(
                Orientation::Forward,
                DpQueryProfileMode::from_scoring_monotone(false),
            )
            .unwrap();
        assert_eq!(local.read, forward);
        assert_eq!(local.qualities, forward_qualities);

        assert_eq!(
            profile
                .query_profile_slices(Orientation::ReverseComplement, DpQueryProfileMode::Local,),
            Some(DpOrientedRead {
                read: &reverse,
                qualities: &reverse_qualities,
            })
        );
        assert!(profile.initialized_read);
        assert!(profile.scoring_attached);
        assert!(!profile.read_sse16);
        assert!(!profile.sse_u8_forward_built);
        assert!(!profile.sse_u8_reverse_built);
        assert!(!profile.sse_i16_forward_built);
        assert!(!profile.sse_i16_reverse_built);
    }

    #[test]
    fn init_read_preserves_release_wrapping_for_reversed_bounds() {
        let forward = [0, 1, 2, 3, 4];
        let reverse = [4, 3, 2, 1, 0];
        let qualities = [33, 34, 35, 36, 37];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &forward, &reverse, &qualities, &qualities, 4, 1, -1,
        ));

        assert_eq!(profile.dp_rows(), 1usize.wrapping_sub(4));
        assert_eq!(
            profile.query_profile_slices(Orientation::Forward, DpQueryProfileMode::EndToEnd,),
            None
        );
        assert_eq!(profile.n_ceil as usize, usize::MAX);
    }

    #[test]
    fn init_ref_matches_orientation_guard_gap_and_backtrace_state() {
        let reference = TestReference::new(vec![0, 1, 4, 3, 2]);
        let forward = [0, 1, 2, 3, 4];
        let reverse = [4, 3, 2, 1, 0];
        let forward_qualities = [33, 34, 35, 36, 37];
        let reverse_qualities = [53, 52, 51, 50, 49];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &forward,
            &reverse,
            &forward_qualities,
            &reverse_qualities,
            1,
            4,
            -2,
        ));
        let rect = DpRect {
            refl: -1,
            refr: 3,
            refl_pretrim: -1,
            refr_pretrim: 3,
            triml: 0,
            trimr: 0,
            corel: 1,
            corer: 3,
            maxgap: 1,
        };
        let state = profile
            .initialize_reference(
                &reference,
                rect,
                DpReferenceInitInput::new(
                    Orientation::ReverseComplement,
                    0,
                    5,
                    -17,
                    -1,
                    7,
                    false,
                    19,
                    5,
                    true,
                    false,
                    6,
                ),
            )
            .expect("nonempty reference rectangle");

        assert_eq!(state.state, DP_SW_STATE_INITED);
        assert_eq!(state.orientation, Orientation::ReverseComplement);
        assert_eq!(state.selected_read, reverse);
        assert_eq!(state.selected_qualities, reverse_qualities);
        assert_eq!((state.reference_start, state.reference_end), (0, 5));
        assert_eq!(state.reference_len, 5);
        assert_eq!(state.rect, rect);
        assert_eq!(state.minimum_score, -17);
        assert_eq!(state.read_gap_limit, usize::MAX);
        assert_eq!(state.reference_gap_limit, 7);
        assert_eq!(state.current_alignment, 0);
        assert!(state.initialized_reference);
        assert!(!state.enable8);
        assert!(!state.extend);
        assert_eq!(state.checkpoint_min_len, 19);
        assert_eq!(state.checkpoint_period_pow2, 5);
        assert!(state.checkpoint_ef);
        assert!(state.checkpoint_triangular);
        assert_eq!(state.reference_window.matrix_masks, vec![16, 1, 2, 16, 8]);
        assert_eq!(state.reference_window.right_guard_mask, 4);
        assert_eq!(state.reference_window.ns_upto, 2);

        assert_eq!(state.backtrace.query, reverse);
        assert_eq!(state.backtrace.qualities, reverse_qualities);
        assert_eq!(state.backtrace.query_len, 3);
        assert_eq!(state.backtrace.query_prefix(), Some(&reverse[..3]));
        assert_eq!(
            state.backtrace.quality_prefix(),
            Some(&reverse_qualities[..3])
        );
        assert_eq!(state.backtrace.reference_start_index, 0);
        assert_eq!(state.backtrace.reference_len, 5);
        assert_eq!(state.backtrace.problem_reference_len, 5);
        assert_eq!(state.backtrace.total_reference_len, 5);
        assert_eq!(state.backtrace.reference_offset, 0);
        assert_eq!(state.backtrace.orientation, Orientation::ReverseComplement);
        assert_eq!(state.backtrace.rect, rect);
        assert!(state.backtrace.rect_attached);
        assert!(state.backtrace.checkpointer_attached);
        assert!(state.backtrace.scoring_attached);
        assert_eq!(state.backtrace.n_ceil, usize::MAX - 1);
        assert_eq!(state.backtrace.seen_path_diagonal_count(), 7);
        assert_eq!(state.backtrace.saw_cell_column_count(), 5);
    }

    #[test]
    fn init_ref_preserves_release_zero_row_backtrace_dimensions() {
        let reference = TestReference::new(vec![0, 1]);
        let read = [0, 1, 2];
        let qualities = [33, 34, 35];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read, &read, &qualities, &qualities, 2, 2, 0,
        ));
        let rect = DpRect {
            refl: 0,
            refr: 0,
            refl_pretrim: 0,
            refr_pretrim: 0,
            triml: 0,
            trimr: 0,
            corel: 0,
            corer: 0,
            maxgap: 0,
        };
        let state = profile
            .initialize_reference(
                &reference,
                rect,
                DpReferenceInitInput::new(
                    Orientation::Forward,
                    0,
                    2,
                    0,
                    0,
                    0,
                    true,
                    0,
                    0,
                    false,
                    true,
                    0,
                ),
            )
            .expect("one-column rectangle");

        assert_eq!(state.backtrace.query_len, 0);
        assert_eq!(state.backtrace.query_prefix(), Some(&read[..0]));
        assert_eq!(state.backtrace.reference_len, 1);
        assert_eq!(state.backtrace.seen_path_diagonal_count(), 0);
        assert_eq!(state.backtrace.saw_cell_column_count(), 1);
    }

    #[test]
    fn init_ref_reuses_reference_window_allocations_at_warm_capacity() {
        let reference =
            TestReference::new((0..128).map(|index| (index % 5) as u8).collect::<Vec<_>>());
        let read = [0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 8];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            8,
        ));
        let input = |upto| {
            DpReferenceInitInput::new(
                Orientation::Forward,
                0,
                128,
                -32,
                4,
                4,
                true,
                2000,
                4,
                false,
                true,
                upto,
            )
        };
        let cold_rect = DpRect {
            refl: -8,
            refr: 111,
            refl_pretrim: -8,
            refr_pretrim: 111,
            triml: 0,
            trimr: 0,
            corel: 0,
            corer: 119,
            maxgap: 8,
        };
        let expected_cold = cold_rect
            .prepare_reference_window(
                &reference,
                DpReferenceWindowInput::new(0, 128, cold_rect.matrix_width() + 1),
            )
            .expect("cold reference window");
        let mut aligner = profile
            .initialize_reference(&reference, cold_rect, input(cold_rect.matrix_width() + 1))
            .expect("cold initRef");
        assert_eq!(aligner.reference_window, expected_cold);
        let guarded_pointer = aligner.reference_window.guarded_codes.as_ptr();
        let guarded_capacity = aligner.reference_window.guarded_codes.capacity();
        let masks_pointer = aligner.reference_window.matrix_masks.as_ptr();
        let masks_capacity = aligner.reference_window.matrix_masks.capacity();
        assert!(guarded_capacity >= cold_rect.matrix_width() + 1);
        assert!(masks_capacity >= cold_rect.matrix_width());

        assert!(aligner.reinitialize_reference(
            &reference,
            cold_rect,
            input(cold_rect.matrix_width() + 1),
        ));
        assert_eq!(aligner.reference_window, expected_cold);
        assert_eq!(
            aligner.reference_window.guarded_codes.as_ptr(),
            guarded_pointer
        );
        assert_eq!(
            aligner.reference_window.guarded_codes.capacity(),
            guarded_capacity
        );
        assert_eq!(
            aligner.reference_window.matrix_masks.as_ptr(),
            masks_pointer
        );
        assert_eq!(
            aligner.reference_window.matrix_masks.capacity(),
            masks_capacity
        );

        let warm_rect = DpRect {
            refl: -2,
            refr: 31,
            refl_pretrim: -2,
            refr_pretrim: 31,
            triml: 0,
            trimr: 0,
            corel: 0,
            corer: 33,
            maxgap: 2,
        };
        let expected_warm = warm_rect
            .prepare_reference_window(
                &reference,
                DpReferenceWindowInput::new(0, 128, warm_rect.matrix_width() + 1),
            )
            .expect("warm reference window");
        assert!(aligner.reinitialize_reference(
            &reference,
            warm_rect,
            input(warm_rect.matrix_width() + 1),
        ));
        assert_eq!(aligner.reference_window, expected_warm);
        assert_eq!(
            aligner.reference_window.guarded_codes.as_ptr(),
            guarded_pointer
        );
        assert_eq!(
            aligner.reference_window.guarded_codes.capacity(),
            guarded_capacity
        );
        assert_eq!(
            aligner.reference_window.matrix_masks.as_ptr(),
            masks_pointer
        );
        assert_eq!(
            aligner.reference_window.matrix_masks.capacity(),
            masks_capacity
        );
        assert_eq!(
            aligner.reference_window.guarded_codes.len(),
            warm_rect.matrix_width() + 1
        );
        assert_eq!(
            aligner.reference_window.matrix_masks.len(),
            warm_rect.matrix_width()
        );
    }

    #[test]
    fn checkpoint_ee_i16_profiles_reuse_worker_storage_across_references_and_init_read() {
        use crate::hisat2_scoring::Hisat2CliScoring;

        for orientation in [Orientation::Forward, Orientation::ReverseComplement] {
            let first_forward = (0..64).map(|index| (index % 4) as u8).collect::<Vec<_>>();
            let first_reverse = first_forward.iter().copied().rev().collect::<Vec<_>>();
            let first_forward_qualities = vec![b'I'; first_forward.len()];
            let first_reverse_qualities = vec![b'H'; first_reverse.len()];
            let second_forward = first_forward[..32].to_vec();
            let second_reverse = first_reverse[..32].to_vec();
            let second_forward_qualities = vec![b'G'; second_forward.len()];
            let second_reverse_qualities = vec![b'F'; second_reverse.len()];
            let reference =
                TestReference::new((0..320).map(|index| ((index * 3 + 1) % 4) as u8).collect());
            let scoring = Hisat2CliScoring::new(1).with_match_bonus(0);
            let first_profile = DpReadProfile::initialize(DpReadProfileInput::new(
                &first_forward,
                &first_reverse,
                &first_forward_qualities,
                &first_reverse_qualities,
                0,
                first_forward.len(),
                first_forward.len() as i32,
            ));
            let first_rect = DpFramer::new(false)
                .frame_seed_extension_rect(SeedExtensionFrameInput::new(
                    40,
                    first_forward.len(),
                    320,
                    4,
                    4,
                    0,
                    4,
                ))
                .rect;
            let mut aligner = first_profile
                .initialize_reference(
                    &reference,
                    first_rect,
                    checkpoint_profile_reference_input(orientation, first_forward.len(), 40),
                )
                .expect("first checkpoint EE/I16 reference initialization");

            aligner
                .align_checkpointed(&scoring)
                .expect("first checkpoint EE/I16 fill");
            let first = selected_checkpoint_i16_profile(&aligner, orientation);
            let first_pointer = checkpoint_i16_profile_pointer(first);
            let first_n128s = first.n128s;
            assert_selected_checkpoint_i16_built(&aligner, orientation, true);

            let second_rect = DpFramer::new(false)
                .frame_seed_extension_rect(SeedExtensionFrameInput::new(
                    160,
                    first_forward.len(),
                    320,
                    4,
                    4,
                    0,
                    4,
                ))
                .rect;
            assert!(aligner.reinitialize_reference(
                &reference,
                second_rect,
                checkpoint_profile_reference_input(orientation, first_forward.len(), 160),
            ));
            assert_selected_checkpoint_i16_built(&aligner, orientation, true);
            aligner
                .align_checkpointed(&scoring)
                .expect("second-reference checkpoint EE/I16 fill");
            let second_reference = selected_checkpoint_i16_profile(&aligner, orientation);
            assert_eq!(
                checkpoint_i16_profile_pointer(second_reference),
                first_pointer
            );
            assert_eq!(second_reference.n128s, first_n128s);

            aligner.reinitialize_read(DpReadProfileInput::new(
                &second_forward,
                &second_reverse,
                &second_forward_qualities,
                &second_reverse_qualities,
                0,
                second_forward.len(),
                second_forward.len() as i32,
            ));
            assert!(!aligner.read_profile.sse_i16_forward_built);
            assert!(!aligner.read_profile.sse_i16_reverse_built);
            let retained = selected_checkpoint_i16_profile(&aligner, orientation);
            assert_eq!(checkpoint_i16_profile_pointer(retained), first_pointer);
            assert_eq!(retained.n128s, first_n128s);

            let third_rect = DpFramer::new(false)
                .frame_seed_extension_rect(SeedExtensionFrameInput::new(
                    220,
                    second_forward.len(),
                    320,
                    4,
                    4,
                    0,
                    4,
                ))
                .rect;
            assert!(aligner.reinitialize_reference(
                &reference,
                third_rect,
                checkpoint_profile_reference_input(orientation, second_forward.len(), 220),
            ));
            aligner
                .align_checkpointed(&scoring)
                .expect("post-initRead checkpoint EE/I16 fill");
            assert_selected_checkpoint_i16_built(&aligner, orientation, true);
            let rebuilt = selected_checkpoint_i16_profile(&aligner, orientation);
            assert_eq!(checkpoint_i16_profile_pointer(rebuilt), first_pointer);
            assert!(rebuilt.n128s < first_n128s);
        }
    }

    fn checkpoint_profile_reference_input(
        orientation: Orientation,
        read_len: usize,
        upto: usize,
    ) -> DpReferenceInitInput {
        DpReferenceInitInput::new(
            orientation,
            0,
            320,
            -255,
            4,
            4,
            false,
            1,
            4,
            false,
            true,
            upto.min(read_len),
        )
    }

    fn selected_checkpoint_i16_profile<'state>(
        aligner: &'state DpSwAlignerInitState<'_>,
        orientation: Orientation,
    ) -> &'state EeI16SseData {
        match orientation {
            Orientation::Forward => aligner.sse_i16_forward_profile.as_ref(),
            Orientation::ReverseComplement => aligner.sse_i16_reverse_profile.as_ref(),
        }
        .expect("selected checkpoint EE/I16 profile")
    }

    fn checkpoint_i16_profile_pointer(profile: &EeI16SseData) -> usize {
        profile
            .query_profile_vector(0, 0)
            .expect("checkpoint EE/I16 profile has one segment")
            .as_ptr() as usize
    }

    fn assert_selected_checkpoint_i16_built(
        aligner: &DpSwAlignerInitState<'_>,
        orientation: Orientation,
        expected: bool,
    ) {
        let observed = match orientation {
            Orientation::Forward => aligner.read_profile.sse_i16_forward_built,
            Orientation::ReverseComplement => aligner.read_profile.sse_i16_reverse_built,
        };
        assert_eq!(observed, expected);
    }

    #[derive(Debug)]
    struct TestReference {
        sequences: Vec<Vec<u8>>,
    }

    impl TestReference {
        fn new(sequence: Vec<u8>) -> Self {
            Self {
                sequences: vec![sequence],
            }
        }
    }

    impl GenomeReference for TestReference {
        fn reference_count(&self) -> GenomeIndex {
            self.sequences.len() as GenomeIndex
        }

        fn approximate_len(&self, reference_id: GenomeIndex) -> GenomeIndex {
            self.sequences[reference_id as usize].len() as GenomeIndex
        }

        fn stretch(
            &self,
            reference_id: GenomeIndex,
            reference_offset: GenomeIndex,
            len: usize,
        ) -> Vec<u8> {
            let sequence = &self.sequences[reference_id as usize];
            let start = reference_offset as usize;
            sequence[start..start + len].to_vec()
        }

        fn base(&self, reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8 {
            self.sequences[reference_id as usize][reference_offset as usize]
        }
    }
}
