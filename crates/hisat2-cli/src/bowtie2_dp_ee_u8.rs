//! Pristine end-to-end U8 SSE query-profile and dense fill.
//!
//! This module mechanically ports `SwAligner::buildQueryProfileEnd2EndSseU8`
//! and the dense/non-checkpoint `alignNucleotidesEnd2EndSseU8` path. It does
//! not implement checkpoint fill, I16/local modes, or backtrace.

use crate::bowtie2_dp::{DpQueryProfileMode, DpReadProfile};
use crate::genome_hit::{GenomeHitScoring, Orientation};
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const EE_U8_ALPHA_SIZE: usize = 5;
pub const EE_U8_WORDS_PER_REGISTER: usize = 16;
pub const EE_U8_PROFILE_SLACK_128S: usize = 64;

/// Query-profile fields from pristine `SSEData` plus its exact allocation
/// length. Only the profile prefix is initialized; the 64-vector C++ slack is
/// deliberately not exposed as bytes.
pub struct EeU8SseData {
    profbuf: SimdStorage,
    pub n128s: usize,
    seglen: usize,
    pub qprof_stride: usize,
    pub gbar_stride: usize,
    pub max_pen: usize,
    pub max_bonus: usize,
    pub last_iter: usize,
    pub last_word: usize,
    pub bias: i32,
}

impl Clone for EeU8SseData {
    fn clone(&self) -> Self {
        let mut profbuf = SimdStorage::new();
        profbuf.resize_no_copy(self.n128s);
        for index in 0..self.initialized_profile_vector_count() {
            profbuf.write_u8(
                index,
                *self
                    .profbuf
                    .get_u8(index)
                    .expect("EE/U8 profile prefix must be initialized"),
            );
        }
        Self {
            profbuf,
            n128s: self.n128s,
            seglen: self.seglen,
            qprof_stride: self.qprof_stride,
            gbar_stride: self.gbar_stride,
            max_pen: self.max_pen,
            max_bonus: self.max_bonus,
            last_iter: self.last_iter,
            last_word: self.last_word,
            bias: self.bias,
        }
    }
}

impl std::fmt::Debug for EeU8SseData {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EeU8SseData")
            .field("n128s", &self.n128s)
            .field("seglen", &self.seglen)
            .field("qprof_stride", &self.qprof_stride)
            .field("gbar_stride", &self.gbar_stride)
            .field("max_pen", &self.max_pen)
            .field("max_bonus", &self.max_bonus)
            .field("last_iter", &self.last_iter)
            .field("last_word", &self.last_word)
            .field("bias", &self.bias)
            .finish()
    }
}

impl PartialEq for EeU8SseData {
    fn eq(&self, other: &Self) -> bool {
        self.n128s == other.n128s
            && self.seglen == other.seglen
            && self.qprof_stride == other.qprof_stride
            && self.gbar_stride == other.gbar_stride
            && self.max_pen == other.max_pen
            && self.max_bonus == other.max_bonus
            && self.last_iter == other.last_iter
            && self.last_word == other.last_word
            && self.bias == other.bias
            && self.initialized_profile_vector_count() == other.initialized_profile_vector_count()
            && (0..self.initialized_profile_vector_count()).all(|index| {
                self.profbuf
                    .get_u8(index)
                    .expect("EE/U8 profile prefix must be initialized")
                    == other
                        .profbuf
                        .get_u8(index)
                        .expect("EE/U8 profile prefix must be initialized")
            })
    }
}

impl Eq for EeU8SseData {}

impl EeU8SseData {
    pub fn seglen(&self) -> usize {
        self.seglen
    }

    pub fn initialized_profile_vector_count(&self) -> usize {
        self.seglen * EE_U8_ALPHA_SIZE * 2
    }

    pub fn query_profile_vector(
        &self,
        reference_character: usize,
        segment: usize,
    ) -> Option<&[u8; EE_U8_WORDS_PER_REGISTER]> {
        self.profile_vector(reference_character, segment, 0)
    }

    pub fn gap_barrier_vector(
        &self,
        reference_character: usize,
        segment: usize,
    ) -> Option<&[u8; EE_U8_WORDS_PER_REGISTER]> {
        self.profile_vector(reference_character, segment, 1)
    }

    #[cfg(target_arch = "x86_64")]
    fn load_profile_m128i(
        &self,
        reference_character: usize,
        segment: usize,
        profile_offset: usize,
    ) -> Option<core::arch::x86_64::__m128i> {
        if reference_character >= EE_U8_ALPHA_SIZE || segment >= self.seglen || profile_offset >= 2
        {
            return None;
        }
        let index = reference_character * self.seglen * 2 + segment * 2 + profile_offset;
        self.profbuf.load_m128i(index)
    }

    fn profile_vector(
        &self,
        reference_character: usize,
        segment: usize,
        interleave_offset: usize,
    ) -> Option<&[u8; EE_U8_WORDS_PER_REGISTER]> {
        if reference_character >= EE_U8_ALPHA_SIZE || segment >= self.seglen {
            return None;
        }
        let index = reference_character * self.seglen * 2 + segment * 2 + interleave_offset;
        debug_assert!(index < self.initialized_profile_vector_count());

        // Every vector in the profile prefix is written exactly once by the
        // builder. Indices in the uninitialized 64-vector slack cannot reach
        // this accessor.
        Some(
            self.profbuf
                .get_u8(index)
                .expect("EE/U8 profile prefix must be initialized"),
        )
    }
}

/// Pure data builder for pristine `SwAligner::buildQueryProfileEnd2EndSseU8`.
///
/// `DpReadProfile::query_profile_slices` selects the forward or reverse buffer
/// at index 0 and limits it to `dpRows()`, matching the authority's use of
/// `rd[j]`/`qu[j]` rather than `rd[rdi + j]`/`qu[rdi + j]`.
///
/// This function does not own or mutate the future `SwAligner` cache flags
/// corresponding to `sseU8fwBuilt_` and `sseU8rcBuilt_`. That one-time cache
/// transition belongs at the future aligner integration call site.
pub fn build_end_to_end_sse_u8_query_profile_data<S: GenomeHitScoring + ?Sized>(
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<EeU8SseData> {
    let selected = read_profile.query_profile_slices(orientation, DpQueryProfileMode::EndToEnd)?;
    let len = read_profile.dp_rows();
    debug_assert_eq!(selected.read.len(), len);
    debug_assert_eq!(selected.qualities.len(), len);

    let seglen = (len + (EE_U8_WORDS_PER_REGISTER - 1)) / EE_U8_WORDS_PER_REGISTER;
    let n128s = EE_U8_PROFILE_SLACK_128S + seglen * EE_U8_ALPHA_SIZE * 2;
    let mut profbuf = SimdStorage::new();
    profbuf.resize_no_copy(n128s);
    let mut data = EeU8SseData {
        profbuf,
        n128s,
        seglen,
        qprof_stride: 2,
        gbar_stride: 2,
        max_pen: 0,
        max_bonus: 0,
        last_iter: 0,
        last_word: 0,
        bias: 0,
    };
    populate_end_to_end_sse_u8_query_profile_data(
        &mut data,
        selected.read,
        selected.qualities,
        scoring,
    );
    Some(data)
}

/// Rebuild pristine `SSEData::profbuf_` after `initRead` reset only its built
/// flag. `SimdStorage::resize_no_copy` preserves the existing allocation when
/// the new profile fits and discards it with C++ geometry when it does not.
pub(crate) fn rebuild_end_to_end_sse_u8_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut EeU8SseData,
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<()> {
    let selected = read_profile.query_profile_slices(orientation, DpQueryProfileMode::EndToEnd)?;
    let len = read_profile.dp_rows();
    debug_assert_eq!(selected.read.len(), len);
    debug_assert_eq!(selected.qualities.len(), len);

    let seglen = (len + (EE_U8_WORDS_PER_REGISTER - 1)) / EE_U8_WORDS_PER_REGISTER;
    let n128s = EE_U8_PROFILE_SLACK_128S + seglen * EE_U8_ALPHA_SIZE * 2;
    data.profbuf.resize_no_copy(n128s);
    data.n128s = n128s;
    data.seglen = seglen;
    data.qprof_stride = 2;
    data.gbar_stride = 2;
    data.max_pen = 0;
    data.max_bonus = 0;
    data.last_iter = 0;
    data.last_word = 0;
    data.bias = 0;
    populate_end_to_end_sse_u8_query_profile_data(data, selected.read, selected.qualities, scoring);
    Some(())
}

fn populate_end_to_end_sse_u8_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut EeU8SseData,
    read: &[u8],
    qualities: &[u8],
    scoring: &S,
) {
    let len = read.len();
    let seglen = data.seglen;
    let gap_barrier = scoring.gap_barrier() as usize;

    for reference_character in 0..EE_U8_ALPHA_SIZE {
        for segment in 0..seglen {
            let mut query_profile = [0_u8; EE_U8_WORDS_PER_REGISTER];
            let mut gap_barriers = [0_u8; EE_U8_WORDS_PER_REGISTER];
            let mut query_row = segment;

            for lane in 0..EE_U8_WORDS_PER_REGISTER {
                let mut penalty = 0_i64;
                if query_row < len {
                    let ascii_quality = qualities[query_row];
                    let phred_quality = ascii_quality.wrapping_sub(33);
                    let score =
                        scoring.score(read[query_row], 1_u8 << reference_character, phred_quality)
                            as i32;
                    penalty = i64::from(score.wrapping_neg());

                    let query_row_from_end = len - query_row - 1;
                    if query_row < gap_barrier || query_row_from_end < gap_barrier {
                        gap_barriers[lane] = u8::MAX;
                    }
                }
                if reference_character == 0 && query_row == len.wrapping_sub(1) {
                    data.last_iter = segment;
                    data.last_word = lane;
                }
                data.max_pen = data.max_pen.max(penalty as usize);
                query_profile[lane] = penalty as u8;
                query_row += seglen;
            }

            let query_profile_index = reference_character * seglen * 2 + segment * 2;
            data.profbuf.write_u8(query_profile_index, query_profile);
            data.profbuf.write_u8(query_profile_index + 1, gap_barriers);
        }
    }
}

const EE_U8_ROW_STRIDE: usize = 4;
const EE_U8_MATRIX_E: usize = 0;
const EE_U8_MATRIX_F: usize = 1;
const EE_U8_MATRIX_H: usize = 2;
const EE_U8_MATRIX_TMP: usize = 3;
const EE_U8_MINIMUM_SELECTED_SCORE: i64 = -254;
const EE_U8_SCORE_OFFSET: i64 = 0xff;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type EeU8Vector = [u8; EE_U8_WORDS_PER_REGISTER];

/// Inputs whose gate corresponds to `SwAligner::align` selecting the pristine
/// end-to-end U8 dense/non-checkpoint path.
#[derive(Clone, Copy, Debug)]
pub struct EeU8DenseAlignInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub minimum_score: i64,
    pub monotone: bool,
    pub enable8: bool,
    pub checkpoint_min_len: usize,
}

impl<'a> EeU8DenseAlignInput<'a> {
    pub const fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        minimum_score: i64,
        checkpoint_min_len: usize,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            minimum_score,
            monotone: true,
            enable8: true,
            checkpoint_min_len,
        }
    }
}

/// Logical and striped storage from pristine `SSEMatrix::init`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8DenseMatrix {
    pub row_count: usize,
    pub column_count: usize,
    pub vector_rows: usize,
    pub words_per_vector: usize,
    pub column_stride: usize,
    pub row_stride: usize,
    vectors: SimdStorage,
}

impl EeU8DenseMatrix {
    fn new(row_count: usize, column_count: usize) -> Self {
        let mut matrix = Self {
            row_count: 0,
            column_count: 0,
            vector_rows: 0,
            words_per_vector: EE_U8_WORDS_PER_REGISTER,
            column_stride: 0,
            row_stride: EE_U8_ROW_STRIDE,
            vectors: SimdStorage::new(),
        };
        matrix.reinitialize(row_count, column_count);
        matrix
    }

    /// `SSEMatrix::init`: update the active shape while retaining `matbuf_`
    /// capacity. Existing active vectors are deliberately not cleared.
    fn reinitialize(&mut self, row_count: usize, column_count: usize) {
        let vector_rows = row_count.div_ceil(EE_U8_WORDS_PER_REGISTER);
        let column_stride = vector_rows * EE_U8_ROW_STRIDE;
        let vector_count = (column_count + 1) * column_stride;
        self.row_count = row_count;
        self.column_count = column_count;
        self.vector_rows = vector_rows;
        self.words_per_vector = EE_U8_WORDS_PER_REGISTER;
        self.column_stride = column_stride;
        self.row_stride = EE_U8_ROW_STRIDE;
        self.vectors.resize_no_copy(vector_count);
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
    fn active_vector_count(&self) -> usize {
        self.vectors.len()
    }

    fn vector_index(&self, vector_row: usize, column: usize, matrix: usize) -> usize {
        vector_row * self.row_stride + column * self.column_stride + matrix
    }

    fn e_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_U8_MATRIX_E)
    }

    fn f_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_U8_MATRIX_F)
    }

    fn h_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_U8_MATRIX_H)
    }

    fn tmp_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_U8_MATRIX_TMP)
    }

    fn load_vector(&self, index: usize) -> EeU8Vector {
        *self
            .vectors
            .get_u8(index)
            .expect("initialized EE/U8 matrix vector")
    }

    fn store_vector(&mut self, index: usize, vector: EeU8Vector) {
        self.vectors.write_u8(index, vector);
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, index: usize) -> core::arch::x86_64::__m128i {
        self.vectors
            .load_m128i(index)
            .expect("initialized EE/U8 matrix vector")
    }

    #[cfg(target_arch = "x86_64")]
    fn store_m128i(&mut self, index: usize, vector: core::arch::x86_64::__m128i) {
        self.vectors.store_m128i(index, vector);
    }

    fn element(&self, row: usize, column: usize, matrix: usize) -> u8 {
        let lane = row / self.vector_rows;
        let vector_row = row % self.vector_rows;
        let vector = self.vector_index(vector_row, column, matrix);
        self.vectors
            .get_u8(vector)
            .expect("initialized EE/U8 matrix vector")[lane]
    }

    pub fn e(&self, row: usize, column: usize) -> u8 {
        self.element(row, column, EE_U8_MATRIX_E)
    }

    pub fn f(&self, row: usize, column: usize) -> u8 {
        self.element(row, column, EE_U8_MATRIX_F)
    }

    pub fn h(&self, row: usize, column: usize) -> u8 {
        self.element(row, column, EE_U8_MATRIX_H)
    }

    /// Row-major logical E/F/H bytes, matching the fill oracle's `matrix_hex`.
    pub fn logical_efh_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.row_count * self.column_count * 3);
        for row in 0..self.row_count {
            for column in 0..self.column_count {
                bytes.push(self.e(row, column));
                bytes.push(self.f(row, column));
                bytes.push(self.h(row, column));
            }
        }
        bytes
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeU8DenseMetrics {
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

impl EeU8DenseMetrics {
    /// `SSEMetrics::merge` accumulation for one completed production fill.
    pub fn merge(&mut self, other: Self) {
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

pub type EeU8Candidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeU8DenseAlignment {
    pub matrix: EeU8DenseMatrix,
    pub metrics: EeU8DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub profile_built: bool,
    pub last_iter: usize,
    pub last_word: usize,
    pub last_row_scores: Vec<i64>,
    pub candidates: Vec<EeU8Candidate>,
    pub zero_h_cells: usize,
}

#[derive(Debug)]
struct EeU8DenseFillOutcome {
    metrics: EeU8DenseMetrics,
    flag: i32,
    best_score: i64,
    sse8_succeeded: bool,
    last_iter: usize,
    last_word: usize,
    last_row_scores: Vec<i64>,
    candidates: Vec<EeU8Candidate>,
    zero_h_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EeU8DenseFillMode {
    Production,
    FullState,
}

impl EeU8DenseFillOutcome {
    fn into_alignment(self, matrix: EeU8DenseMatrix) -> EeU8DenseAlignment {
        EeU8DenseAlignment {
            matrix,
            metrics: self.metrics,
            flag: self.flag,
            best_score: self.best_score,
            aligned: !self.candidates.is_empty(),
            sse8_succeeded: self.sse8_succeeded,
            sse16_succeeded: false,
            profile_built: true,
            last_iter: self.last_iter,
            last_word: self.last_word,
            last_row_scores: self.last_row_scores,
            candidates: self.candidates,
            zero_h_cells: self.zero_h_cells,
        }
    }

    fn replace_alignment(self, alignment: &mut EeU8DenseAlignment) {
        alignment.metrics = self.metrics;
        alignment.flag = self.flag;
        alignment.best_score = self.best_score;
        alignment.aligned = !self.candidates.is_empty();
        alignment.sse8_succeeded = self.sse8_succeeded;
        alignment.sse16_succeeded = false;
        alignment.profile_built = true;
        alignment.last_iter = self.last_iter;
        alignment.last_word = self.last_word;
        alignment.last_row_scores = self.last_row_scores;
        alignment.candidates = self.candidates;
        alignment.zero_h_cells = self.zero_h_cells;
    }
}

/// Mechanical production closure for `aligner_sw.cpp:480-680` selecting
/// `aligner_swsse_ee_u8.cpp:791-1174`, followed by its pristine EE U8 gather.
///
/// `None` means the exact C++ dispatch gate did not select this block, or the
/// supplied slices cannot satisfy the authority's pointer/length preconditions.
pub fn align_end_to_end_sse_u8_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: EeU8DenseAlignInput<'_>,
    scoring: &S,
) -> Option<EeU8DenseAlignment> {
    if !end_to_end_sse_u8_dense_non_checkpoint_selected(input) {
        return None;
    }
    let profile =
        build_end_to_end_sse_u8_query_profile_data(input.read_profile, input.orientation, scoring)?;
    align_end_to_end_sse_u8_dense_non_checkpoint_with_profile(input, scoring, &profile)
}

pub(crate) fn end_to_end_sse_u8_dense_non_checkpoint_selected(
    input: EeU8DenseAlignInput<'_>,
) -> bool {
    let row_count = input.read_profile.dp_rows();
    let checkpointed = row_count >= input.checkpoint_min_len;
    input.monotone
        && input.enable8
        && !input.read_profile.read_sse16
        && input.minimum_score >= EE_U8_MINIMUM_SELECTED_SCORE
        && !checkpointed
        && row_count > 0
        && !input.reference_masks.is_empty()
}

pub(crate) fn align_end_to_end_sse_u8_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
) -> Option<EeU8DenseAlignment> {
    let mut matrix =
        EeU8DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len());
    let outcome = fill_end_to_end_sse_u8_dense_non_checkpoint_with_profile(
        input,
        scoring,
        profile,
        &mut matrix,
        EeU8DenseFillMode::FullState,
        Vec::new(),
    )?;
    Some(outcome.into_alignment(matrix))
}

/// Production `SSEData::mat_` path. The alignment slot remains the worker
/// owner; repeated problems only reinitialize its active matrix shape.
pub(crate) fn reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    alignment: &mut Option<EeU8DenseAlignment>,
) -> Option<()> {
    reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates(
        input,
        scoring,
        profile,
        alignment,
        Vec::new(),
    )
}

pub(crate) fn reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    alignment: &mut Option<EeU8DenseAlignment>,
    candidates: Vec<EeU8Candidate>,
) -> Option<()> {
    if let Some(alignment) = alignment.as_mut() {
        alignment
            .matrix
            .reinitialize(input.read_profile.dp_rows(), input.reference_masks.len());
        let outcome = fill_end_to_end_sse_u8_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut alignment.matrix,
            EeU8DenseFillMode::Production,
            candidates,
        )?;
        outcome.replace_alignment(alignment);
    } else {
        let mut matrix =
            EeU8DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len());
        let outcome = fill_end_to_end_sse_u8_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut matrix,
            EeU8DenseFillMode::Production,
            candidates,
        )?;
        *alignment = Some(outcome.into_alignment(matrix));
    }
    Some(())
}

fn fill_end_to_end_sse_u8_dense_non_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: EeU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeU8SseData,
    matrix: &mut EeU8DenseMatrix,
    mode: EeU8DenseFillMode,
    mut candidates: Vec<EeU8Candidate>,
) -> Option<EeU8DenseFillOutcome> {
    if !end_to_end_sse_u8_dense_non_checkpoint_selected(input)
        || profile.seglen()
            != input
                .read_profile
                .dp_rows()
                .div_ceil(EE_U8_WORDS_PER_REGISTER)
    {
        return None;
    }

    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(EE_U8_WORDS_PER_REGISTER);
    debug_assert_eq!(iter, profile.seglen());
    debug_assert_eq!(profile.max_bonus, 0);

    let reference_gap_open = scoring.reference_gap_open() as u8;
    let reference_gap_extend = scoring.reference_gap_extend() as u8;
    let read_gap_open = scoring.read_gap_open() as u8;
    let read_gap_extend = scoring.read_gap_extend() as u8;
    debug_assert!(reference_gap_open > 0);
    debug_assert!(reference_gap_extend > 0);
    debug_assert!(reference_gap_extend <= reference_gap_open);
    debug_assert!(read_gap_open > 0);
    debug_assert!(read_gap_extend > 0);
    debug_assert!(read_gap_extend <= read_gap_open);

    #[cfg(target_arch = "x86_64")]
    let (lrmax, found, lazy_f_fixups) = unsafe {
        fill_end_to_end_sse_u8_dense_kernel_x86_64(
            input.reference_masks,
            profile,
            matrix,
            reference_gap_open,
            reference_gap_extend,
            read_gap_open,
            read_gap_extend,
        )?
    };

    #[cfg(not(target_arch = "x86_64"))]
    let (lrmax, found, lazy_f_fixups) = {
        let column_stride = matrix.column_stride;
        debug_assert_eq!(EE_U8_ROW_STRIDE, column_stride / iter);

        let zero = [0; EE_U8_WORDS_PER_REGISTER];
        for vector_row in 0..iter {
            matrix.store_vector(matrix.e_vector_index(vector_row, 0), zero);
            matrix.store_vector(matrix.tmp_vector_index(vector_row, 0), zero);
        }

        let mut pv_h_store = matrix.h_vector_index(0, 0);
        let mut pv_h_load = matrix.tmp_vector_index(0, 0);
        let mut pv_e_load = matrix.e_vector_index(0, 0);
        let mut pv_e_store = matrix.e_vector_index(0, 1);
        let mut pv_f_store = matrix.f_vector_index(0, 0);
        let mut lrmax = u8::MIN;
        let mut found = false;
        let mut lazy_f_fixups = 0_u64;

        for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
            debug_assert_eq!(pv_f_store, matrix.f_vector_index(0, column));
            debug_assert_eq!(pv_h_store, matrix.h_vector_index(0, column));
            let reference_character = first_set_5(reference_mask)?;

            let mut vf = zero;
            let mut vh = matrix.load_vector(pv_h_load + column_stride - EE_U8_ROW_STRIDE);
            vh = shift_left_one_byte(vh);
            vh[0] |= u8::MAX;

            for segment in 0..iter {
                let query_profile = *profile.query_profile_vector(reference_character, segment)?;
                let gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
                let mut ve = matrix.load_vector(pv_e_load);
                pv_e_load += EE_U8_ROW_STRIDE;

                vf = saturating_sub_vector(vf, gap_barrier);
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += EE_U8_ROW_STRIDE;

                vh = saturating_sub_vector(vh, query_profile);
                vh = max_vector(vh, ve);
                vh = max_vector(vh, vf);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += EE_U8_ROW_STRIDE;

                let mut vtmp = vh;
                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_sub_vector(vh, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vh);

                vh = matrix.load_vector(pv_h_load);
                pv_h_load += EE_U8_ROW_STRIDE;
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += EE_U8_ROW_STRIDE;

                vtmp = saturating_sub_scalar(vtmp, reference_gap_open);
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = max_vector(vf, vtmp);
            }

            let pv_f_tmp = pv_f_store;
            pv_f_store -= column_stride;
            let mut vtmp = matrix.load_vector(pv_f_store);

            pv_h_store -= column_stride;
            vh = matrix.load_vector(pv_h_store);

            pv_e_store -= column_stride;
            let mut ve = matrix.load_vector(pv_e_store);

            pv_h_load = pv_h_store;
            let mut profile_segment = 0_usize;
            let mut gap_barrier =
                *profile.gap_barrier_vector(reference_character, profile_segment)?;

            vf = shift_left_one_byte(vf);
            vf = saturating_sub_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);
            let mut no_improvement = saturating_difference_is_zero(vf, vtmp);

            let mut segment = 0_usize;
            while !no_improvement {
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += EE_U8_ROW_STRIDE;

                vh = max_vector(vh, vf);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += EE_U8_ROW_STRIDE;

                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_sub_vector(vh, gap_barrier);
                ve = max_vector(ve, vh);
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += EE_U8_ROW_STRIDE;

                profile_segment += 1;
                segment += 1;
                if segment == iter {
                    pv_f_store -= column_stride;
                    vtmp = matrix.load_vector(pv_f_store);
                    pv_h_store -= column_stride;
                    vh = matrix.load_vector(pv_h_store);
                    pv_e_store -= column_stride;
                    ve = matrix.load_vector(pv_e_store);
                    profile_segment = 0;
                    segment = 0;
                    vf = shift_left_one_byte(vf);
                } else {
                    vtmp = matrix.load_vector(pv_f_store);
                    vh = matrix.load_vector(pv_h_store);
                    ve = matrix.load_vector(pv_e_store);
                }

                gap_barrier = *profile.gap_barrier_vector(reference_character, profile_segment)?;
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_sub_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                no_improvement = saturating_difference_is_zero(vf, vtmp);
                lazy_f_fixups += 1;
            }

            let final_row_vector =
                matrix.load_vector(matrix.h_vector_index(profile.last_iter, column));
            let final_row_score = final_row_vector[profile.last_word];
            found = true;
            lrmax = lrmax.max(final_row_score);

            pv_h_store = pv_h_load + column_stride;
            pv_e_store = pv_e_load + column_stride;
            pv_f_store = pv_f_tmp;
        }

        (lrmax, found, lazy_f_fixups)
    };

    let inner = input.reference_masks.len() * iter;
    let mut metrics = EeU8DenseMetrics {
        dp: 1,
        columns: input.reference_masks.len() as u64,
        cells: (inner * EE_U8_WORDS_PER_REGISTER) as u64,
        inner: inner as u64,
        lazy_f_fixups,
        ..EeU8DenseMetrics::default()
    };
    let mut flag = 0;
    let mut best_score = i64::MIN;
    if !found {
        flag = -1;
        metrics.dp_failed += 1;
    } else {
        best_score = i64::from(lrmax) - EE_U8_SCORE_OFFSET;
        if best_score < input.minimum_score {
            flag = -1;
            metrics.dp_failed += 1;
        } else if lrmax == u8::MIN {
            flag = -2;
            best_score = i64::MIN;
            metrics.dp_saturated += 1;
        } else {
            metrics.dp_succeeded += 1;
        }
    }

    let sse8_succeeded = flag == 0;
    candidates.clear();
    if best_score != i64::MIN && best_score >= input.minimum_score && sse8_succeeded {
        for column in 0..matrix.column_count {
            let score = i64::from(matrix.h(row_count - 1, column)) - EE_U8_SCORE_OFFSET;
            if score >= input.minimum_score {
                metrics.gathered_solutions += 1;
                candidates.push(EeU8Candidate {
                    row: row_count - 1,
                    column,
                    score,
                    fate: 0,
                });
            }
        }
        candidates.sort_by(|left, right| {
            right
                .score
                .cmp(&left.score)
                .then_with(|| right.row.cmp(&left.row))
                .then_with(|| right.column.cmp(&left.column))
        });
    }

    let (last_row_scores, zero_h_cells) = match mode {
        EeU8DenseFillMode::Production => (Vec::new(), 0),
        EeU8DenseFillMode::FullState => {
            let last_row_scores = (0..matrix.column_count)
                .map(|column| i64::from(matrix.h(row_count - 1, column)) - EE_U8_SCORE_OFFSET)
                .collect();
            let zero_h_cells = (0..matrix.row_count)
                .flat_map(|row| (0..matrix.column_count).map(move |column| (row, column)))
                .filter(|&(row, column)| matrix.h(row, column) == 0)
                .count();
            (last_row_scores, zero_h_cells)
        }
    };

    Some(EeU8DenseFillOutcome {
        metrics,
        flag,
        best_score,
        sse8_succeeded,
        last_iter: profile.last_iter,
        last_word: profile.last_word,
        last_row_scores,
        candidates,
        zero_h_cells,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// Direct translation of the SIMD fill portion of
/// `SwAligner::alignNucleotidesEnd2EndSseU8`.
unsafe fn fill_end_to_end_sse_u8_dense_kernel_x86_64(
    reference_masks: &[u8],
    profile: &EeU8SseData,
    matrix: &mut EeU8DenseMatrix,
    reference_gap_open: u8,
    reference_gap_extend: u8,
    read_gap_open: u8,
    read_gap_extend: u8,
) -> Option<(u8, bool, u64)> {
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

    let iter = matrix.vector_rows;
    let column_stride = matrix.column_stride;
    debug_assert_eq!(EE_U8_ROW_STRIDE, column_stride / iter);
    for vector_row in 0..iter {
        matrix.store_m128i(matrix.e_vector_index(vector_row, 0), zero);
        matrix.store_m128i(matrix.tmp_vector_index(vector_row, 0), zero);
    }

    let mut pv_h_store = matrix.h_vector_index(0, 0);
    let mut pv_h_load = matrix.tmp_vector_index(0, 0);
    let mut pv_e_load = matrix.e_vector_index(0, 0);
    let mut pv_e_store = matrix.e_vector_index(0, 1);
    let mut pv_f_store = matrix.f_vector_index(0, 0);
    let mut lrmax = u8::MIN;
    let mut found = false;
    let mut lazy_f_fixups = 0_u64;

    for (column, reference_mask) in reference_masks.iter().copied().enumerate() {
        debug_assert_eq!(pv_f_store, matrix.f_vector_index(0, column));
        debug_assert_eq!(pv_h_store, matrix.h_vector_index(0, column));
        let reference_character = first_set_5(reference_mask)?;

        let mut vf = _mm_xor_si128(zero, zero);
        let mut vh = matrix.load_m128i(pv_h_load + column_stride - EE_U8_ROW_STRIDE);
        vh = _mm_slli_si128::<1>(vh);
        vh = _mm_or_si128(vh, high_first_byte);

        for segment in 0..iter {
            let query_profile = profile.load_profile_m128i(reference_character, segment, 0)?;
            let gap_barrier = profile.load_profile_m128i(reference_character, segment, 1)?;
            let mut ve = matrix.load_m128i(pv_e_load);
            pv_e_load += EE_U8_ROW_STRIDE;

            vf = _mm_subs_epu8(vf, gap_barrier);
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += EE_U8_ROW_STRIDE;

            vh = _mm_subs_epu8(vh, query_profile);
            vh = _mm_max_epu8(vh, ve);
            vh = _mm_max_epu8(vh, vf);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += EE_U8_ROW_STRIDE;

            let mut vtmp = vh;
            vh = _mm_subs_epu8(vh, read_gap_open);
            vh = _mm_subs_epu8(vh, gap_barrier);
            ve = _mm_subs_epu8(ve, read_gap_extend);
            ve = _mm_max_epu8(ve, vh);

            vh = matrix.load_m128i(pv_h_load);
            pv_h_load += EE_U8_ROW_STRIDE;
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += EE_U8_ROW_STRIDE;

            vtmp = _mm_subs_epu8(vtmp, reference_gap_open);
            vf = _mm_subs_epu8(vf, reference_gap_extend);
            vf = _mm_max_epu8(vf, vtmp);
        }

        let pv_f_tmp = pv_f_store;
        pv_f_store -= column_stride;
        let mut vtmp = matrix.load_m128i(pv_f_store);
        pv_h_store -= column_stride;
        vh = matrix.load_m128i(pv_h_store);
        pv_e_store -= column_stride;
        let mut ve = matrix.load_m128i(pv_e_store);
        pv_h_load = pv_h_store;
        let mut profile_segment = 0_usize;
        let mut gap_barrier =
            profile.load_profile_m128i(reference_character, profile_segment, 1)?;

        vf = _mm_slli_si128::<1>(vf);
        vf = _mm_subs_epu8(vf, gap_barrier);
        vf = _mm_max_epu8(vtmp, vf);
        vtmp = _mm_subs_epu8(vf, vtmp);
        vtmp = _mm_cmpeq_epi8(vtmp, zero);
        let mut comparison_mask = _mm_movemask_epi8(vtmp);

        let mut segment = 0_usize;
        while comparison_mask != 0xffff {
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += EE_U8_ROW_STRIDE;

            vh = _mm_max_epu8(vh, vf);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += EE_U8_ROW_STRIDE;

            vh = _mm_subs_epu8(vh, read_gap_open);
            vh = _mm_subs_epu8(vh, gap_barrier);
            ve = _mm_max_epu8(ve, vh);
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += EE_U8_ROW_STRIDE;

            profile_segment += 1;
            segment += 1;
            if segment == iter {
                pv_f_store -= column_stride;
                vtmp = matrix.load_m128i(pv_f_store);
                pv_h_store -= column_stride;
                vh = matrix.load_m128i(pv_h_store);
                pv_e_store -= column_stride;
                ve = matrix.load_m128i(pv_e_store);
                profile_segment = 0;
                segment = 0;
                vf = _mm_slli_si128::<1>(vf);
            } else {
                vtmp = matrix.load_m128i(pv_f_store);
                vh = matrix.load_m128i(pv_h_store);
                ve = matrix.load_m128i(pv_e_store);
            }

            gap_barrier = profile.load_profile_m128i(reference_character, profile_segment, 1)?;
            vf = _mm_subs_epu8(vf, reference_gap_extend);
            vf = _mm_subs_epu8(vf, gap_barrier);
            vf = _mm_max_epu8(vtmp, vf);
            vtmp = _mm_subs_epu8(vf, vtmp);
            vtmp = _mm_cmpeq_epi8(vtmp, zero);
            comparison_mask = _mm_movemask_epi8(vtmp);
            lazy_f_fixups += 1;
        }

        let final_row = matrix.load_m128i(matrix.h_vector_index(profile.last_iter, column));
        let final_row_lanes: [u8; EE_U8_WORDS_PER_REGISTER] = core::mem::transmute(final_row);
        let final_row_score = final_row_lanes[profile.last_word];
        found = true;
        if final_row_score > lrmax {
            lrmax = final_row_score;
        }

        pv_h_store = pv_h_load + column_stride;
        pv_e_store = pv_e_load + column_stride;
        pv_f_store = pv_f_tmp;
    }

    Some((lrmax, found, lazy_f_fixups))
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
    use crate::bowtie2_dp::DpReadProfileInput;
    use crate::hisat2_scoring::{HISAT2_DEFAULT_GAP_BARRIER, Hisat2CliScoring, Hisat2PenaltyModel};

    fn read_profile<'a>(
        forward_read: &'a [u8],
        reverse_read: &'a [u8],
        forward_qualities: &'a [u8],
        reverse_qualities: &'a [u8],
        rdi: usize,
        rdf: usize,
    ) -> DpReadProfile<'a> {
        DpReadProfile::initialize(DpReadProfileInput::new(
            forward_read,
            reverse_read,
            forward_qualities,
            reverse_qualities,
            rdi,
            rdf,
            0,
        ))
    }

    #[test]
    fn query_profile_storage_is_16_byte_aligned() {
        let read = [0, 1, 2, 3];
        let qualities = [b'I'; 4];
        let profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());
        let data = build_end_to_end_sse_u8_query_profile_data(
            profile,
            Orientation::Forward,
            &Hisat2CliScoring::default(),
        )
        .expect("EE/U8 profile");

        assert_eq!((data.profbuf.as_ptr() as usize) & 0xf, 0);
        assert_eq!(data.profbuf.len(), data.n128s);
        assert!(
            (0..data.initialized_profile_vector_count())
                .all(|index| data.profbuf.is_initialized(index))
        );
        assert!(
            (data.initialized_profile_vector_count()..data.n128s)
                .all(|index| !data.profbuf.is_initialized(index))
        );
    }

    #[test]
    fn query_profile_clone_and_equality_observe_only_initialized_prefix() {
        let read = [0, 1, 2, 3];
        let qualities = [b'I'; 4];
        let profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());
        let mut data = build_end_to_end_sse_u8_query_profile_data(
            profile,
            Orientation::Forward,
            &Hisat2CliScoring::default(),
        )
        .expect("EE/U8 profile");
        let first_slack = data.initialized_profile_vector_count();
        data.profbuf.write_u8(first_slack, [0xa5; 16]);

        let cloned = data.clone();

        assert_eq!(cloned, data);
        assert!(!cloned.profbuf.is_initialized(first_slack));
        assert!((0..first_slack).all(|index| cloned.profbuf.is_initialized(index)));
    }

    #[test]
    fn query_profile_warm_shrink_and_grow_reuses_cpp_allocation() {
        let large_read: Vec<u8> = (0..257).map(|index| (index % 4) as u8).collect();
        let large_qualities = vec![b'I'; large_read.len()];
        let large_profile = read_profile(
            &large_read,
            &large_read,
            &large_qualities,
            &large_qualities,
            0,
            large_read.len(),
        );
        let scoring = Hisat2CliScoring::default();
        let mut data = build_end_to_end_sse_u8_query_profile_data(
            large_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("large EE/U8 profile");
        let allocation = data.profbuf.as_ptr();
        let capacity = data.profbuf.capacity();
        assert_eq!(data.n128s, 234);
        assert_eq!(capacity, 256);

        let small_read = [0_u8];
        let small_qualities = [b'I'];
        let small_profile = read_profile(
            &small_read,
            &small_read,
            &small_qualities,
            &small_qualities,
            0,
            small_read.len(),
        );
        rebuild_end_to_end_sse_u8_query_profile_data(
            &mut data,
            small_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("small EE/U8 rebuild");
        assert_eq!(data.n128s, 74);
        assert_eq!(data.profbuf.as_ptr(), allocation);
        assert_eq!(data.profbuf.capacity(), capacity);

        rebuild_end_to_end_sse_u8_query_profile_data(
            &mut data,
            large_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("large EE/U8 rebuild");
        assert_eq!(data.n128s, 234);
        assert_eq!(data.profbuf.as_ptr(), allocation);
        assert_eq!(data.profbuf.capacity(), capacity);
        assert!(
            (0..data.initialized_profile_vector_count())
                .all(|index| data.profbuf.is_initialized(index))
        );
        assert!(
            (data.initialized_profile_vector_count()..data.n128s)
                .all(|index| !data.profbuf.is_initialized(index))
        );
    }

    #[test]
    fn query_profile_over_capacity_rebuild_uses_cpp_no_copy_geometry() {
        let small_read = [0_u8];
        let small_qualities = [b'I'];
        let small_profile = read_profile(
            &small_read,
            &small_read,
            &small_qualities,
            &small_qualities,
            0,
            small_read.len(),
        );
        let scoring = Hisat2CliScoring::default();
        let mut data = build_end_to_end_sse_u8_query_profile_data(
            small_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("small EE/U8 profile");
        assert_eq!(data.profbuf.capacity(), 128);
        data.profbuf.write_u8(73, [0xa5; 16]);

        let large_read: Vec<u8> = (0..97).map(|index| (index % 4) as u8).collect();
        let large_qualities = vec![b'I'; large_read.len()];
        let large_profile = read_profile(
            &large_read,
            &large_read,
            &large_qualities,
            &large_qualities,
            0,
            large_read.len(),
        );
        rebuild_end_to_end_sse_u8_query_profile_data(
            &mut data,
            large_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("large EE/U8 rebuild");

        assert_eq!(data.n128s, 134);
        assert_eq!(data.profbuf.capacity(), 257);
        assert_eq!((data.profbuf.as_ptr() as usize) & 0xf, 0);
        assert_eq!(data.initialized_profile_vector_count(), 70);
        assert!((0..70).all(|index| data.profbuf.is_initialized(index)));
        assert!((70..data.n128s).all(|index| !data.profbuf.is_initialized(index)));
    }

    #[test]
    fn dense_matrix_storage_is_aligned_and_warm_reinitialize_retains_contents() {
        let mut matrix = EeU8DenseMatrix::new(17, 1);
        let allocation = matrix.allocation_address();
        let capacity = matrix.allocation_capacity();
        assert_eq!(allocation & 0xf, 0);
        assert_eq!(matrix.active_vector_count(), 16);
        assert_eq!(capacity, 16);
        matrix.store_vector(15, [123; EE_U8_WORDS_PER_REGISTER]);

        matrix.reinitialize(1, 0);
        assert_eq!(matrix.active_vector_count(), 4);
        assert_eq!(matrix.allocation_address(), allocation);
        assert_eq!(matrix.allocation_capacity(), capacity);

        matrix.reinitialize(17, 1);
        assert_eq!(matrix.active_vector_count(), 16);
        assert_eq!(matrix.allocation_address(), allocation);
        assert_eq!(matrix.allocation_capacity(), capacity);
        assert_eq!(matrix.load_vector(15), [123; EE_U8_WORDS_PER_REGISTER]);
    }

    #[test]
    fn dense_matrix_over_capacity_reinitialize_uses_cpp_no_copy_geometry() {
        let mut matrix = EeU8DenseMatrix::new(17, 1);
        matrix.store_vector(0, [123; EE_U8_WORDS_PER_REGISTER]);

        matrix.reinitialize(17, 2);

        assert_eq!(matrix.active_vector_count(), 24);
        assert_eq!(matrix.allocation_capacity(), 33);
        assert_eq!(matrix.allocation_address() & 0xf, 0);
        assert!(
            (0..matrix.active_vector_count()).all(|index| !matrix.vectors.is_initialized(index))
        );
    }

    #[test]
    fn production_dense_fill_skips_diagnostics_and_reuses_warm_matrix_allocation() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0];
        let qualities = [b'I'; 17];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1];
        let read_profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());
        let scoring = Hisat2CliScoring::default();
        let profile = build_end_to_end_sse_u8_query_profile_data(
            read_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("selected EE/U8 profile");
        let input = EeU8DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            0,
            read.len() + 1,
        );
        let full_state =
            align_end_to_end_sse_u8_dense_non_checkpoint_with_profile(input, &scoring, &profile)
                .expect("full-state EE/U8 fill");
        assert_eq!(full_state.last_row_scores.len(), reference_masks.len());

        let mut expected_production = full_state.clone();
        expected_production.last_row_scores.clear();
        expected_production.zero_h_cells = 0;
        let mut alignment = None;

        reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile(
            input,
            &scoring,
            &profile,
            &mut alignment,
        )
        .expect("cold EE/U8 fill");
        let cold = alignment.as_ref().expect("cold alignment");
        let allocation = cold.matrix.allocation_address();
        let capacity = cold.matrix.allocation_capacity();
        assert_eq!(cold, &expected_production);

        reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile(
            input,
            &scoring,
            &profile,
            &mut alignment,
        )
        .expect("warm EE/U8 fill");
        let warm = alignment.as_ref().expect("warm alignment");

        assert_eq!(warm.matrix.allocation_address(), allocation);
        assert_eq!(warm.matrix.allocation_capacity(), capacity);
        assert_eq!(warm, &expected_production);
    }

    #[test]
    fn production_dense_fill_reuses_caller_candidate_allocation() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0];
        let qualities = [b'I'; 17];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1];
        let read_profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());
        let scoring = Hisat2CliScoring::default();
        let profile = build_end_to_end_sse_u8_query_profile_data(
            read_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("selected EE/U8 profile");
        let input = EeU8DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            0,
            read.len() + 1,
        );
        let expected =
            align_end_to_end_sse_u8_dense_non_checkpoint_with_profile(input, &scoring, &profile)
                .expect("legacy EE/U8 fill")
                .candidates;
        let candidates = Vec::with_capacity(128);
        let address = candidates.as_ptr();
        let capacity = candidates.capacity();
        let mut alignment = None;

        reinitialize_end_to_end_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            &scoring,
            &profile,
            &mut alignment,
            candidates,
        )
        .expect("production EE/U8 fill");
        let actual = &alignment.expect("production alignment").candidates;
        assert_eq!(actual, &expected);
        assert_eq!(actual.as_ptr(), address);
        assert_eq!(actual.capacity(), capacity);
    }

    fn authority_last_row(len: usize, seglen: usize) -> (usize, usize) {
        if len == 0 {
            return (0, 0);
        }
        for segment in 0..seglen {
            for lane in 0..EE_U8_WORDS_PER_REGISTER {
                if segment + lane * seglen == len - 1 {
                    return (segment, lane);
                }
            }
        }
        panic!("striped authority layout must contain the final query row")
    }

    fn authority_penalty(
        scoring: &Hisat2CliScoring,
        read_base: u8,
        reference_character: usize,
        ascii_quality: u8,
    ) -> u8 {
        let score = scoring.score(read_base, 1_u8 << reference_character, ascii_quality - 33);
        u8::try_from(-score).expect("test scoring must fit the authority U8 profile")
    }

    #[test]
    fn authority_metadata_and_striped_layout_cover_boundary_lengths() {
        assert_eq!(
            std::mem::size_of::<hisat2_cli::bowtie2_dp_simd_storage::SimdBlock>(),
            16
        );
        assert_eq!(
            std::mem::align_of::<hisat2_cli::bowtie2_dp_simd_storage::SimdBlock>(),
            16
        );

        for len in [0_usize, 1, 15, 16, 17, 31, 32, 33] {
            let selected_len = len + 3;
            let forward_read = (0..selected_len)
                .map(|row| (row % EE_U8_ALPHA_SIZE) as u8)
                .collect::<Vec<_>>();
            let reverse_read = forward_read.iter().copied().rev().collect::<Vec<_>>();
            let forward_qualities = (0..selected_len)
                .map(|row| 33 + (row % 41) as u8)
                .collect::<Vec<_>>();
            let reverse_qualities = forward_qualities.iter().copied().rev().collect::<Vec<_>>();
            let profile = read_profile(
                &forward_read,
                &reverse_read,
                &forward_qualities,
                &reverse_qualities,
                3,
                3 + len,
            );
            let scoring = Hisat2CliScoring::default();
            let data =
                build_end_to_end_sse_u8_query_profile_data(profile, Orientation::Forward, &scoring)
                    .expect("selected buffers cover dpRows");

            let seglen = (len + 15) / 16;
            assert_eq!(data.seglen(), seglen);
            assert_eq!(data.n128s, 64 + seglen * EE_U8_ALPHA_SIZE * 2);
            assert_eq!(data.initialized_profile_vector_count(), seglen * 5 * 2);
            assert_eq!(data.qprof_stride, 2);
            assert_eq!(data.gbar_stride, 2);
            assert_eq!(
                (data.last_iter, data.last_word),
                authority_last_row(len, seglen)
            );
            assert_eq!(data.max_bonus, 0);
            assert_eq!(data.bias, 0);

            let mut expected_max_pen = 0_usize;
            for reference_character in 0..EE_U8_ALPHA_SIZE {
                for segment in 0..seglen {
                    let query_profile = data
                        .query_profile_vector(reference_character, segment)
                        .expect("authority profile vector");
                    let gap_barriers = data
                        .gap_barrier_vector(reference_character, segment)
                        .expect("authority gap-barrier vector");
                    for lane in 0..EE_U8_WORDS_PER_REGISTER {
                        let query_row = segment + lane * seglen;
                        let (expected_penalty, expected_gap_barrier) = if query_row < len {
                            let penalty = authority_penalty(
                                &scoring,
                                forward_read[query_row],
                                reference_character,
                                forward_qualities[query_row],
                            );
                            let row_from_end = len - query_row - 1;
                            let barrier = if query_row < HISAT2_DEFAULT_GAP_BARRIER as usize
                                || row_from_end < HISAT2_DEFAULT_GAP_BARRIER as usize
                            {
                                u8::MAX
                            } else {
                                0
                            };
                            (penalty, barrier)
                        } else {
                            (0, 0)
                        };
                        expected_max_pen = expected_max_pen.max(expected_penalty as usize);
                        assert_eq!(query_profile[lane], expected_penalty);
                        assert_eq!(gap_barriers[lane], expected_gap_barrier);
                    }
                }
            }
            assert_eq!(data.max_pen, expected_max_pen);
            assert_eq!(data.query_profile_vector(EE_U8_ALPHA_SIZE, 0), None);
            assert_eq!(data.gap_barrier_vector(0, seglen), None);
        }
    }

    #[test]
    fn selected_forward_and_reverse_buffers_start_at_index_zero() {
        let forward_read = [0, 1, 2, 3, 4, 4, 4];
        let reverse_read = [4, 3, 2, 1, 0, 0, 0];
        let forward_qualities = [33, 34, 35, 36, 37, 73, 73];
        let reverse_qualities = [73, 72, 71, 70, 69, 33, 33];
        let profile = read_profile(
            &forward_read,
            &reverse_read,
            &forward_qualities,
            &reverse_qualities,
            2,
            7,
        );
        let scoring = Hisat2CliScoring::default();

        for (orientation, selected_read, selected_qualities) in [
            (
                Orientation::Forward,
                &forward_read[..],
                &forward_qualities[..],
            ),
            (
                Orientation::ReverseComplement,
                &reverse_read[..],
                &reverse_qualities[..],
            ),
        ] {
            let data =
                build_end_to_end_sse_u8_query_profile_data(profile, orientation, &scoring).unwrap();
            assert_eq!(data.seglen(), 1);
            for reference_character in 0..EE_U8_ALPHA_SIZE {
                let query_profile = data.query_profile_vector(reference_character, 0).unwrap();
                for query_row in 0..5 {
                    assert_eq!(
                        query_profile[query_row],
                        authority_penalty(
                            &scoring,
                            selected_read[query_row],
                            reference_character,
                            selected_qualities[query_row],
                        )
                    );
                }
                assert_eq!(&query_profile[5..], &[0; 11]);
            }
        }
    }

    #[test]
    fn quality_and_penalty_boundaries_match_scoring_fields() {
        let read = [0, 0, 4];
        let qualities = [33, 73, 126];
        let profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());
        let scoring = Hisat2CliScoring::default()
            .with_mismatch_penalties(Hisat2PenaltyModel::Quality, 255, 1)
            .with_n_penalty(Hisat2PenaltyModel::Constant, 255)
            .with_gap_barrier(1);
        let data =
            build_end_to_end_sse_u8_query_profile_data(profile, Orientation::Forward, &scoring)
                .unwrap();

        assert_eq!(&data.query_profile_vector(0, 0).unwrap()[..3], &[0, 0, 255]);
        assert_eq!(
            &data.query_profile_vector(1, 0).unwrap()[..3],
            &[1, 255, 255]
        );
        assert_eq!(data.max_pen, 255);
    }

    #[test]
    fn release_cast_keeps_pre_u8_penalty_in_max_pen() {
        let read = [0, 4];
        let qualities = [33, 33];
        let profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());
        let scoring = Hisat2CliScoring::default()
            .with_mismatch_penalties(Hisat2PenaltyModel::Constant, 300, 300)
            .with_n_penalty(Hisat2PenaltyModel::Constant, 511);
        let data =
            build_end_to_end_sse_u8_query_profile_data(profile, Orientation::Forward, &scoring)
                .unwrap();

        assert_eq!(&data.query_profile_vector(0, 0).unwrap()[..2], &[0, 255]);
        assert_eq!(&data.query_profile_vector(1, 0).unwrap()[..2], &[44, 255]);
        assert_eq!(data.max_pen, 511);
    }

    #[test]
    fn gap_barrier_lanes_follow_exact_top_and_bottom_comparisons() {
        let read = [0; 10];
        let qualities = [33; 10];
        let profile = read_profile(&read, &read, &qualities, &qualities, 0, read.len());

        assert_eq!(Hisat2CliScoring::default().gap_barrier(), 4);
        for (gap_barrier, expected) in [
            (1, [255, 0, 0, 0, 0, 0, 0, 0, 0, 255]),
            (4, [255, 255, 255, 255, 0, 0, 255, 255, 255, 255]),
            (11, [255; 10]),
        ] {
            let scoring = Hisat2CliScoring::default().with_gap_barrier(gap_barrier);
            let data =
                build_end_to_end_sse_u8_query_profile_data(profile, Orientation::Forward, &scoring)
                    .unwrap();
            assert_eq!(
                &data.gap_barrier_vector(0, 0).unwrap()[..read.len()],
                &expected
            );
        }
    }
}
