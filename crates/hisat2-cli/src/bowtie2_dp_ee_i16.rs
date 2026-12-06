//! Pristine end-to-end I16 SSE query-profile, dense fill, and gather.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_swsse_ee_i16.cpp:76-151`: query profile
//! - `aligner_swsse_ee_i16.cpp:793-1214`: dense/non-checkpoint fill
//! - `aligner_swsse_ee_i16.cpp:1217-1321`: candidate gather
//! - `aligner_sw.cpp:489-693`: dispatcher and gather call
//!
//! On x86_64, the dense fill is a direct SSE2 intrinsic translation. Other
//! architectures retain the pre-existing scalar representation of the same
//! signed lane operations. This module does not implement checkpoint fill,
//! local alignment, or backtrace.

use crate::bowtie2_dp::{DpQueryProfileMode, DpReadProfile};
use crate::genome_hit::{GenomeHitScoring, Orientation};
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const EE_I16_ALPHA_SIZE: usize = 5;
pub const EE_I16_WORDS_PER_REGISTER: usize = 8;
pub const EE_I16_PROFILE_SLACK_128S: usize = 64;

/// Query-profile fields from pristine `SSEData` plus its exact allocation
/// length. Only the initialized profile prefix is exposed.
pub struct EeI16SseData {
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

impl Clone for EeI16SseData {
    fn clone(&self) -> Self {
        Self {
            profbuf: self.profbuf.clone(),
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

impl std::fmt::Debug for EeI16SseData {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EeI16SseData")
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

impl PartialEq for EeI16SseData {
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
            && (0..self.initialized_profile_vector_count())
                .all(|index| self.profbuf.get_i16(index) == other.profbuf.get_i16(index))
    }
}

impl Eq for EeI16SseData {}

impl EeI16SseData {
    pub fn seglen(&self) -> usize {
        self.seglen
    }

    pub fn initialized_profile_vector_count(&self) -> usize {
        self.seglen * EE_I16_ALPHA_SIZE * 2
    }

    pub fn query_profile_vector(
        &self,
        reference_character: usize,
        segment: usize,
    ) -> Option<&[i16; EE_I16_WORDS_PER_REGISTER]> {
        self.profile_vector(reference_character, segment, 0)
    }

    pub fn gap_barrier_vector(
        &self,
        reference_character: usize,
        segment: usize,
    ) -> Option<&[i16; EE_I16_WORDS_PER_REGISTER]> {
        self.profile_vector(reference_character, segment, 1)
    }

    #[cfg(target_arch = "x86_64")]
    fn load_profile_m128i(
        &self,
        reference_character: usize,
        segment: usize,
        profile_offset: usize,
    ) -> Option<core::arch::x86_64::__m128i> {
        let index = self.profile_vector_index(reference_character, segment, profile_offset)?;
        self.profbuf.load_m128i(index)
    }

    pub fn initialized_profile_words(&self) -> Vec<i16> {
        let mut words =
            Vec::with_capacity(self.initialized_profile_vector_count() * EE_I16_WORDS_PER_REGISTER);
        for index in 0..self.initialized_profile_vector_count() {
            words.extend_from_slice(
                self.profbuf
                    .get_i16(index)
                    .expect("EE/I16 query profile prefix must be initialized"),
            );
        }
        words
    }

    fn profile_vector(
        &self,
        reference_character: usize,
        segment: usize,
        interleave_offset: usize,
    ) -> Option<&[i16; EE_I16_WORDS_PER_REGISTER]> {
        let index = self.profile_vector_index(reference_character, segment, interleave_offset)?;
        self.profbuf.get_i16(index)
    }

    fn profile_vector_index(
        &self,
        reference_character: usize,
        segment: usize,
        interleave_offset: usize,
    ) -> Option<usize> {
        if reference_character >= EE_I16_ALPHA_SIZE || segment >= self.seglen {
            return None;
        }
        Some(reference_character * self.seglen * 2 + segment * 2 + interleave_offset)
    }
}

/// Mechanical translation of `SwAligner::buildQueryProfileEnd2EndSseI16`.
pub fn build_end_to_end_sse_i16_query_profile_data<S: GenomeHitScoring + ?Sized>(
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<EeI16SseData> {
    let selected = read_profile.query_profile_slices(orientation, DpQueryProfileMode::EndToEnd)?;
    let len = read_profile.dp_rows();
    debug_assert_eq!(selected.read.len(), len);
    debug_assert_eq!(selected.qualities.len(), len);

    let seglen = len.div_ceil(EE_I16_WORDS_PER_REGISTER);
    let n128s = EE_I16_PROFILE_SLACK_128S + seglen * EE_I16_ALPHA_SIZE * 2;
    let mut profbuf = SimdStorage::new();
    profbuf.resize_no_copy(n128s);
    let mut data = EeI16SseData {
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

    populate_end_to_end_sse_i16_query_profile_data(
        &mut data,
        selected.read,
        selected.qualities,
        scoring,
    );
    Some(data)
}

/// Rebuild pristine `SSEData::profbuf_` after `initRead` reset only its built
/// flag. `EList_m128i::resizeNoCopy` retains warm capacity and discards the
/// old allocation without copying on over-capacity growth.
pub(crate) fn rebuild_end_to_end_sse_i16_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut EeI16SseData,
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<()> {
    let selected = read_profile.query_profile_slices(orientation, DpQueryProfileMode::EndToEnd)?;
    let len = read_profile.dp_rows();
    debug_assert_eq!(selected.read.len(), len);
    debug_assert_eq!(selected.qualities.len(), len);

    let seglen = len.div_ceil(EE_I16_WORDS_PER_REGISTER);
    let n128s = EE_I16_PROFILE_SLACK_128S + seglen * EE_I16_ALPHA_SIZE * 2;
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
    populate_end_to_end_sse_i16_query_profile_data(
        data,
        selected.read,
        selected.qualities,
        scoring,
    );
    Some(())
}

fn populate_end_to_end_sse_i16_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut EeI16SseData,
    read: &[u8],
    qualities: &[u8],
    scoring: &S,
) {
    let len = read.len();
    let seglen = data.seglen;
    let gap_barrier_value = scoring.gap_barrier();
    debug_assert!(gap_barrier_value >= 1);
    let gap_barrier = gap_barrier_value as usize;
    for reference_character in 0..EE_I16_ALPHA_SIZE {
        for segment in 0..seglen {
            let mut query_profile = [0_i16; EE_I16_WORDS_PER_REGISTER];
            let mut gap_barriers = [0_i16; EE_I16_WORDS_PER_REGISTER];
            let mut query_row = segment;

            for lane in 0..EE_I16_WORDS_PER_REGISTER {
                let mut score = 0_i64;
                if query_row < len {
                    let read_character = read[query_row];
                    let read_quality = qualities[query_row];
                    score = scoring.score(
                        read_character,
                        1_u8 << reference_character,
                        read_quality.wrapping_sub(33),
                    );
                    let query_row_from_end = len - query_row - 1;
                    if query_row < gap_barrier || query_row_from_end < gap_barrier {
                        gap_barriers[lane] = i16::MIN;
                    }
                }
                if reference_character == 0 && query_row == len.wrapping_sub(1) {
                    data.last_iter = segment;
                    data.last_word = lane;
                }
                if score < 0 {
                    data.max_pen = data.max_pen.max(score.wrapping_neg() as usize);
                } else {
                    data.max_bonus = data.max_bonus.max(score as usize);
                }
                query_profile[lane] = score as i16;
                query_row += seglen;
            }

            let query_profile_index = reference_character * seglen * 2 + segment * 2;
            data.profbuf.write_i16(query_profile_index, query_profile);
            data.profbuf
                .write_i16(query_profile_index + 1, gap_barriers);
        }
    }
}

const EE_I16_ROW_STRIDE: usize = 4;
const EE_I16_MATRIX_E: usize = 0;
const EE_I16_MATRIX_F: usize = 1;
const EE_I16_MATRIX_H: usize = 2;
const EE_I16_MATRIX_TMP: usize = 3;
const EE_U8_MINIMUM_SELECTED_SCORE: i64 = -254;
const EE_I16_SCORE_OFFSET: i64 = 0x7fff;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type EeI16Vector = [i16; EE_I16_WORDS_PER_REGISTER];

/// Inputs whose gate corresponds to `SwAligner::align` selecting the pristine
/// end-to-end I16 dense/non-checkpoint path.
#[derive(Clone, Copy, Debug)]
pub struct EeI16DenseAlignInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub minimum_score: i64,
    pub monotone: bool,
    pub enable8: bool,
    pub checkpoint_min_len: usize,
}

impl<'a> EeI16DenseAlignInput<'a> {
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

/// Logical and striped storage from pristine `SSEMatrix::init` with eight
/// signed 16-bit words per vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16DenseMatrix {
    pub row_count: usize,
    pub column_count: usize,
    pub vector_rows: usize,
    pub words_per_vector: usize,
    pub column_stride: usize,
    pub row_stride: usize,
    vectors: SimdStorage,
}

impl EeI16DenseMatrix {
    fn new(row_count: usize, column_count: usize) -> Self {
        let mut matrix = Self {
            row_count: 0,
            column_count: 0,
            vector_rows: 0,
            words_per_vector: EE_I16_WORDS_PER_REGISTER,
            column_stride: 0,
            row_stride: EE_I16_ROW_STRIDE,
            vectors: SimdStorage::new(),
        };
        matrix.reinitialize(row_count, column_count);
        matrix
    }

    /// `SSEMatrix::init`: update the active shape while retaining `matbuf_`
    /// capacity. Existing active vectors are deliberately not cleared.
    fn reinitialize(&mut self, row_count: usize, column_count: usize) {
        let vector_rows = row_count.div_ceil(EE_I16_WORDS_PER_REGISTER);
        let column_stride = vector_rows * EE_I16_ROW_STRIDE;
        let vector_count = (column_count + 1) * column_stride;
        self.row_count = row_count;
        self.column_count = column_count;
        self.vector_rows = vector_rows;
        self.words_per_vector = EE_I16_WORDS_PER_REGISTER;
        self.column_stride = column_stride;
        self.row_stride = EE_I16_ROW_STRIDE;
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

    fn vector_index(&self, vector_row: usize, column: usize, matrix: usize) -> usize {
        vector_row * self.row_stride + column * self.column_stride + matrix
    }

    fn e_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_I16_MATRIX_E)
    }

    fn f_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_I16_MATRIX_F)
    }

    fn h_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_I16_MATRIX_H)
    }

    fn tmp_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, EE_I16_MATRIX_TMP)
    }

    fn load_vector(&self, index: usize) -> EeI16Vector {
        *self
            .vectors
            .get_i16(index)
            .expect("EE/I16 matrix vector read before initialization")
    }

    fn store_vector(&mut self, index: usize, vector: EeI16Vector) {
        self.vectors.write_i16(index, vector);
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, index: usize) -> core::arch::x86_64::__m128i {
        self.vectors
            .load_m128i(index)
            .expect("EE/I16 matrix vector read before initialization")
    }

    #[cfg(target_arch = "x86_64")]
    fn store_m128i(&mut self, index: usize, vector: core::arch::x86_64::__m128i) {
        self.vectors.store_m128i(index, vector);
    }

    fn element(&self, row: usize, column: usize, matrix: usize) -> i16 {
        let lane = row / self.vector_rows;
        let vector_row = row % self.vector_rows;
        let vector = self.vector_index(vector_row, column, matrix);
        self.vectors
            .get_i16(vector)
            .expect("EE/I16 matrix element read before initialization")[lane]
    }

    pub fn e(&self, row: usize, column: usize) -> i16 {
        self.element(row, column, EE_I16_MATRIX_E)
    }

    pub fn f(&self, row: usize, column: usize) -> i16 {
        self.element(row, column, EE_I16_MATRIX_F)
    }

    pub fn h(&self, row: usize, column: usize) -> i16 {
        self.element(row, column, EE_I16_MATRIX_H)
    }

    /// Row-major logical E/F/H words, matching the production oracle.
    pub fn logical_efh_words(&self) -> Vec<i16> {
        let mut words = Vec::with_capacity(self.row_count * self.column_count * 3);
        for row in 0..self.row_count {
            for column in 0..self.column_count {
                words.push(self.e(row, column));
                words.push(self.f(row, column));
                words.push(self.h(row, column));
            }
        }
        words
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EeI16DenseMetrics {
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

impl EeI16DenseMetrics {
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

pub type EeI16Candidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EeI16DenseAlignment {
    pub matrix: EeI16DenseMatrix,
    pub metrics: EeI16DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub sse16_succeeded: bool,
    pub profile_built: bool,
    pub last_iter: usize,
    pub last_word: usize,
    pub last_row_scores: Vec<i64>,
    pub candidates: Vec<EeI16Candidate>,
    pub minimum_h_cells: usize,
}

#[derive(Debug)]
struct EeI16DenseFillOutcome {
    metrics: EeI16DenseMetrics,
    flag: i32,
    best_score: i64,
    sse16_succeeded: bool,
    last_iter: usize,
    last_word: usize,
    last_row_scores: Vec<i64>,
    candidates: Vec<EeI16Candidate>,
    minimum_h_cells: usize,
}

impl EeI16DenseFillOutcome {
    fn into_alignment(self, matrix: EeI16DenseMatrix) -> EeI16DenseAlignment {
        EeI16DenseAlignment {
            matrix,
            metrics: self.metrics,
            flag: self.flag,
            best_score: self.best_score,
            aligned: !self.candidates.is_empty(),
            sse8_succeeded: false,
            sse16_succeeded: self.sse16_succeeded,
            profile_built: true,
            last_iter: self.last_iter,
            last_word: self.last_word,
            last_row_scores: self.last_row_scores,
            candidates: self.candidates,
            minimum_h_cells: self.minimum_h_cells,
        }
    }

    fn replace_alignment(self, alignment: &mut EeI16DenseAlignment) {
        alignment.metrics = self.metrics;
        alignment.flag = self.flag;
        alignment.best_score = self.best_score;
        alignment.aligned = !self.candidates.is_empty();
        alignment.sse8_succeeded = false;
        alignment.sse16_succeeded = self.sse16_succeeded;
        alignment.profile_built = true;
        alignment.last_iter = self.last_iter;
        alignment.last_word = self.last_word;
        alignment.last_row_scores = self.last_row_scores;
        alignment.candidates = self.candidates;
        alignment.minimum_h_cells = self.minimum_h_cells;
    }
}

/// Mechanical production closure for the end-to-end I16 dense fill and
/// candidate gather selected by `aligner_sw.cpp:489-693`.
pub fn align_end_to_end_sse_i16_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: EeI16DenseAlignInput<'_>,
    scoring: &S,
) -> Option<EeI16DenseAlignment> {
    if !end_to_end_sse_i16_dense_non_checkpoint_selected(input) {
        return None;
    }
    let profile = build_end_to_end_sse_i16_query_profile_data(
        input.read_profile,
        input.orientation,
        scoring,
    )?;
    align_end_to_end_sse_i16_dense_non_checkpoint_with_profile(input, scoring, &profile)
}

pub(crate) fn end_to_end_sse_i16_dense_non_checkpoint_selected(
    input: EeI16DenseAlignInput<'_>,
) -> bool {
    let row_count = input.read_profile.dp_rows();
    let checkpointed = row_count >= input.checkpoint_min_len;
    let u8_selected = input.enable8
        && !input.read_profile.read_sse16
        && input.minimum_score >= EE_U8_MINIMUM_SELECTED_SCORE;
    input.monotone
        && !u8_selected
        && !checkpointed
        && row_count > 0
        && !input.reference_masks.is_empty()
}

pub(crate) fn align_end_to_end_sse_i16_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
) -> Option<EeI16DenseAlignment> {
    let mut matrix =
        EeI16DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len());
    let outcome = fill_end_to_end_sse_i16_dense_non_checkpoint_with_profile(
        input,
        scoring,
        profile,
        &mut matrix,
        true,
        Vec::new(),
    )?;
    Some(outcome.into_alignment(matrix))
}

/// Production `SSEData::mat_` path. The alignment slot remains the worker
/// owner; repeated problems only reinitialize its active matrix shape.
pub(crate) fn reinitialize_end_to_end_sse_i16_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    alignment: &mut Option<EeI16DenseAlignment>,
) -> Option<()> {
    reinitialize_end_to_end_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates(
        input,
        scoring,
        profile,
        alignment,
        Vec::new(),
    )
}

pub(crate) fn reinitialize_end_to_end_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates<
    S: GenomeHitScoring + ?Sized,
>(
    input: EeI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    alignment: &mut Option<EeI16DenseAlignment>,
    candidates: Vec<EeI16Candidate>,
) -> Option<()> {
    if let Some(alignment) = alignment.as_mut() {
        alignment
            .matrix
            .reinitialize(input.read_profile.dp_rows(), input.reference_masks.len());
        let outcome = fill_end_to_end_sse_i16_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut alignment.matrix,
            false,
            candidates,
        )?;
        outcome.replace_alignment(alignment);
    } else {
        let mut matrix =
            EeI16DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len());
        let outcome = fill_end_to_end_sse_i16_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut matrix,
            false,
            candidates,
        )?;
        *alignment = Some(outcome.into_alignment(matrix));
    }
    Some(())
}

fn fill_end_to_end_sse_i16_dense_non_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: EeI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &EeI16SseData,
    matrix: &mut EeI16DenseMatrix,
    collect_full_state_diagnostics: bool,
    mut candidates: Vec<EeI16Candidate>,
) -> Option<EeI16DenseFillOutcome> {
    if !end_to_end_sse_i16_dense_non_checkpoint_selected(input)
        || profile.seglen()
            != input
                .read_profile
                .dp_rows()
                .div_ceil(EE_I16_WORDS_PER_REGISTER)
    {
        return None;
    }

    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(EE_I16_WORDS_PER_REGISTER);
    debug_assert_eq!(iter, profile.seglen());
    debug_assert_eq!(profile.max_bonus, 0);

    let reference_gap_open_value = scoring.reference_gap_open();
    let reference_gap_extend_value = scoring.reference_gap_extend();
    let read_gap_open_value = scoring.read_gap_open();
    let read_gap_extend_value = scoring.read_gap_extend();
    debug_assert!(reference_gap_open_value > 0);
    debug_assert!(reference_gap_open_value <= i64::from(i16::MAX));
    debug_assert!(reference_gap_extend_value > 0);
    debug_assert!(reference_gap_extend_value <= i64::from(i16::MAX));
    debug_assert!(reference_gap_extend_value <= reference_gap_open_value);
    debug_assert!(read_gap_open_value > 0);
    debug_assert!(read_gap_open_value <= i64::from(i16::MAX));
    debug_assert!(read_gap_extend_value > 0);
    debug_assert!(read_gap_extend_value <= i64::from(i16::MAX));
    debug_assert!(read_gap_extend_value <= read_gap_open_value);
    let reference_gap_open = reference_gap_open_value as i16;
    let reference_gap_extend = reference_gap_extend_value as i16;
    let read_gap_open = read_gap_open_value as i16;
    let read_gap_extend = read_gap_extend_value as i16;

    #[cfg(target_arch = "x86_64")]
    let (lrmax, found, lazy_f_fixups) = unsafe {
        fill_end_to_end_sse_i16_dense_kernel_x86_64(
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
        debug_assert_eq!(EE_I16_ROW_STRIDE, column_stride / iter);

        let low = [i16::MIN; EE_I16_WORDS_PER_REGISTER];
        for vector_row in 0..iter {
            matrix.store_vector(matrix.e_vector_index(vector_row, 0), low);
            matrix.store_vector(matrix.tmp_vector_index(vector_row, 0), low);
        }

        let mut pv_h_store = matrix.h_vector_index(0, 0);
        let mut pv_h_load = matrix.tmp_vector_index(0, 0);
        let mut pv_e_load = matrix.e_vector_index(0, 0);
        let mut pv_e_store = matrix.e_vector_index(0, 1);
        let mut pv_f_store = matrix.f_vector_index(0, 0);
        let mut lrmax = i16::MIN;
        let mut found = false;
        let mut lazy_f_fixups = 0_u64;

        for (column, reference_mask) in input.reference_masks.iter().copied().enumerate() {
            debug_assert_eq!(pv_f_store, matrix.f_vector_index(0, column));
            debug_assert_eq!(pv_h_store, matrix.h_vector_index(0, column));
            let reference_character = first_set_5(reference_mask)?;

            let mut vf = low;
            let mut vh = matrix.load_vector(pv_h_load + column_stride - EE_I16_ROW_STRIDE);
            vh = shift_left_one_word(vh);
            vh[0] = i16::MAX;

            for segment in 0..iter {
                let query_profile = *profile.query_profile_vector(reference_character, segment)?;
                let gap_barrier = *profile.gap_barrier_vector(reference_character, segment)?;
                let mut ve = matrix.load_vector(pv_e_load);
                pv_e_load += EE_I16_ROW_STRIDE;

                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += EE_I16_ROW_STRIDE;

                vh = saturating_add_vector(vh, query_profile);
                vh = max_vector(vh, ve);
                vh = max_vector(vh, vf);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += EE_I16_ROW_STRIDE;

                let mut vtmp = vh;
                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_add_vector(vh, gap_barrier);
                vh = saturating_add_vector(vh, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vh);

                vh = matrix.load_vector(pv_h_load);
                pv_h_load += EE_I16_ROW_STRIDE;
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += EE_I16_ROW_STRIDE;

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

            vf = shift_left_one_word(vf);
            vf[0] = i16::MIN;
            vf = saturating_add_vector(vf, gap_barrier);
            vf = saturating_add_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);
            let mut any_improvement = any_greater(vf, vtmp);

            let mut segment = 0_usize;
            while any_improvement {
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += EE_I16_ROW_STRIDE;

                vh = max_vector(vh, vf);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += EE_I16_ROW_STRIDE;

                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_add_vector(vh, gap_barrier);
                vh = saturating_add_vector(vh, gap_barrier);
                ve = max_vector(ve, vh);
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += EE_I16_ROW_STRIDE;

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
                    vf = shift_left_one_word(vf);
                    vf[0] = i16::MIN;
                } else {
                    vtmp = matrix.load_vector(pv_f_store);
                    vh = matrix.load_vector(pv_h_store);
                    ve = matrix.load_vector(pv_e_store);
                }

                gap_barrier = *profile.gap_barrier_vector(reference_character, profile_segment)?;
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                any_improvement = any_greater(vf, vtmp);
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
    let mut metrics = EeI16DenseMetrics {
        dp: 1,
        columns: input.reference_masks.len() as u64,
        cells: (inner * EE_I16_WORDS_PER_REGISTER) as u64,
        inner: inner as u64,
        lazy_f_fixups,
        ..EeI16DenseMetrics::default()
    };
    let mut flag = 0;
    let mut best_score = i64::MIN;
    if !found {
        flag = -1;
        metrics.dp_failed += 1;
    } else {
        best_score = i64::from(lrmax) - EE_I16_SCORE_OFFSET;
        if best_score < input.minimum_score {
            flag = -1;
            metrics.dp_failed += 1;
        } else if lrmax == i16::MIN {
            flag = -2;
            best_score = i64::MIN;
            metrics.dp_saturated += 1;
        } else {
            metrics.dp_succeeded += 1;
        }
    }

    let sse16_succeeded = flag == 0;
    candidates.clear();
    if best_score != i64::MIN && best_score >= input.minimum_score && sse16_succeeded {
        for column in 0..matrix.column_count {
            let score = i64::from(matrix.h(row_count - 1, column)) - EE_I16_SCORE_OFFSET;
            if score >= input.minimum_score {
                metrics.gathered_solutions += 1;
                candidates.push(EeI16Candidate {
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

    let (last_row_scores, minimum_h_cells) = if collect_full_state_diagnostics {
        let last_row_scores = (0..matrix.column_count)
            .map(|column| i64::from(matrix.h(row_count - 1, column)) - EE_I16_SCORE_OFFSET)
            .collect();
        let minimum_h_cells = (0..matrix.row_count)
            .flat_map(|row| (0..matrix.column_count).map(move |column| (row, column)))
            .filter(|&(row, column)| matrix.h(row, column) == i16::MIN)
            .count();
        (last_row_scores, minimum_h_cells)
    } else {
        (Vec::new(), 0)
    };

    Some(EeI16DenseFillOutcome {
        metrics,
        flag,
        best_score,
        sse16_succeeded,
        last_iter: profile.last_iter,
        last_word: profile.last_word,
        last_row_scores,
        candidates,
        minimum_h_cells,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// Direct translation of the SIMD fill portion of
/// `SwAligner::alignNucleotidesEnd2EndSseI16`.
unsafe fn fill_end_to_end_sse_i16_dense_kernel_x86_64(
    reference_masks: &[u8],
    profile: &EeI16SseData,
    matrix: &mut EeI16DenseMatrix,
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

    let iter = matrix.vector_rows;
    let column_stride = matrix.column_stride;
    debug_assert_eq!(EE_I16_ROW_STRIDE, column_stride / iter);
    for vector_row in 0..iter {
        matrix.store_m128i(matrix.e_vector_index(vector_row, 0), low);
        matrix.store_m128i(matrix.tmp_vector_index(vector_row, 0), low);
    }

    let mut pv_h_store = matrix.h_vector_index(0, 0);
    let mut pv_h_load = matrix.tmp_vector_index(0, 0);
    let mut pv_e_load = matrix.e_vector_index(0, 0);
    let mut pv_e_store = matrix.e_vector_index(0, 1);
    let mut pv_f_store = matrix.f_vector_index(0, 0);
    let mut lrmax = i16::MIN;
    let mut found = false;
    let mut lazy_f_fixups = 0_u64;

    for (column, reference_mask) in reference_masks.iter().copied().enumerate() {
        debug_assert_eq!(pv_f_store, matrix.f_vector_index(0, column));
        debug_assert_eq!(pv_h_store, matrix.h_vector_index(0, column));
        let reference_character = first_set_5(reference_mask)?;

        let mut vf = _mm_or_si128(low, low_first_lane);
        let mut vh = matrix.load_m128i(pv_h_load + column_stride - EE_I16_ROW_STRIDE);
        vh = _mm_slli_si128::<2>(vh);
        vh = _mm_or_si128(vh, high_first_lane);

        for segment in 0..iter {
            let query_profile = profile.load_profile_m128i(reference_character, segment, 0)?;
            let gap_barrier = profile.load_profile_m128i(reference_character, segment, 1)?;
            let mut ve = matrix.load_m128i(pv_e_load);
            pv_e_load += EE_I16_ROW_STRIDE;

            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += EE_I16_ROW_STRIDE;

            vh = _mm_adds_epi16(vh, query_profile);
            vh = _mm_max_epi16(vh, ve);
            vh = _mm_max_epi16(vh, vf);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += EE_I16_ROW_STRIDE;

            let mut vtmp = vh;
            vh = _mm_subs_epi16(vh, read_gap_open);
            vh = _mm_adds_epi16(vh, gap_barrier);
            vh = _mm_adds_epi16(vh, gap_barrier);
            ve = _mm_subs_epi16(ve, read_gap_extend);
            ve = _mm_max_epi16(ve, vh);

            vh = matrix.load_m128i(pv_h_load);
            pv_h_load += EE_I16_ROW_STRIDE;
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += EE_I16_ROW_STRIDE;

            vtmp = _mm_subs_epi16(vtmp, reference_gap_open);
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_max_epi16(vf, vtmp);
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

        vf = _mm_slli_si128::<2>(vf);
        vf = _mm_or_si128(vf, low_first_lane);
        vf = _mm_adds_epi16(vf, gap_barrier);
        vf = _mm_adds_epi16(vf, gap_barrier);
        vf = _mm_max_epi16(vtmp, vf);
        let mut comparison = _mm_cmpgt_epi16(vf, vtmp);
        let mut comparison_mask = _mm_movemask_epi8(comparison);

        let mut segment = 0_usize;
        while comparison_mask != 0 {
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += EE_I16_ROW_STRIDE;

            vh = _mm_max_epi16(vh, vf);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += EE_I16_ROW_STRIDE;

            vh = _mm_subs_epi16(vh, read_gap_open);
            vh = _mm_adds_epi16(vh, gap_barrier);
            vh = _mm_adds_epi16(vh, gap_barrier);
            ve = _mm_max_epi16(ve, vh);
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += EE_I16_ROW_STRIDE;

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
                vf = _mm_slli_si128::<2>(vf);
                vf = _mm_or_si128(vf, low_first_lane);
            } else {
                vtmp = matrix.load_m128i(pv_f_store);
                vh = matrix.load_m128i(pv_h_store);
                ve = matrix.load_m128i(pv_e_store);
            }

            gap_barrier = profile.load_profile_m128i(reference_character, profile_segment, 1)?;
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_max_epi16(vtmp, vf);
            comparison = _mm_cmpgt_epi16(vf, vtmp);
            comparison_mask = _mm_movemask_epi8(comparison);
            lazy_f_fixups += 1;
        }

        let final_row = matrix.load_m128i(matrix.h_vector_index(profile.last_iter, column));
        let final_row_lanes: [i16; EE_I16_WORDS_PER_REGISTER] = core::mem::transmute(final_row);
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

fn saturating_add_vector(left: EeI16Vector, right: EeI16Vector) -> EeI16Vector {
    std::array::from_fn(|lane| left[lane].saturating_add(right[lane]))
}

fn saturating_sub_scalar(vector: EeI16Vector, scalar: i16) -> EeI16Vector {
    std::array::from_fn(|lane| vector[lane].saturating_sub(scalar))
}

fn max_vector(left: EeI16Vector, right: EeI16Vector) -> EeI16Vector {
    std::array::from_fn(|lane| left[lane].max(right[lane]))
}

fn shift_left_one_word(vector: EeI16Vector) -> EeI16Vector {
    let mut shifted = [0; EE_I16_WORDS_PER_REGISTER];
    shifted[1..].copy_from_slice(&vector[..EE_I16_WORDS_PER_REGISTER - 1]);
    shifted
}

fn any_greater(left: EeI16Vector, right: EeI16Vector) -> bool {
    left.into_iter()
        .zip(right)
        .any(|(left, right)| left > right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bowtie2_dp::DpReadProfileInput;
    use crate::hisat2_scoring::Hisat2CliScoring;

    #[test]
    fn query_profile_storage_is_16_byte_aligned() {
        let read = [0, 1, 2, 3];
        let qualities = [b'I'; 4];
        let profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            0,
        ));
        let data = build_end_to_end_sse_i16_query_profile_data(
            profile,
            Orientation::Forward,
            &Hisat2CliScoring::default(),
        )
        .expect("EE/I16 profile");

        assert_eq!((data.profbuf.as_ptr() as usize) & 0xf, 0);
    }

    #[test]
    fn query_profile_matches_cpp_resize_no_copy_lifecycle() {
        let read16 = [0; 16];
        let qualities16 = [b'I'; 16];
        let profile16 = DpReadProfile::initialize(DpReadProfileInput::new(
            &read16,
            &read16,
            &qualities16,
            &qualities16,
            0,
            read16.len(),
            0,
        ));
        let scoring = Hisat2CliScoring::default();
        let mut data =
            build_end_to_end_sse_i16_query_profile_data(profile16, Orientation::Forward, &scoring)
                .expect("initial EE/I16 profile");
        let pointer = data.profbuf.as_ptr();
        let capacity = data.profbuf.capacity();
        assert_eq!(capacity, 128);
        data.profbuf
            .write_i16(data.n128s - 1, [123; EE_I16_WORDS_PER_REGISTER]);

        let read8 = [0; 8];
        let qualities8 = [b'I'; 8];
        let profile8 = DpReadProfile::initialize(DpReadProfileInput::new(
            &read8,
            &read8,
            &qualities8,
            &qualities8,
            0,
            read8.len(),
            0,
        ));
        rebuild_end_to_end_sse_i16_query_profile_data(
            &mut data,
            profile8,
            Orientation::Forward,
            &scoring,
        )
        .expect("shrunk EE/I16 profile");
        rebuild_end_to_end_sse_i16_query_profile_data(
            &mut data,
            profile16,
            Orientation::Forward,
            &scoring,
        )
        .expect("warm-grown EE/I16 profile");
        assert_eq!(data.profbuf.as_ptr(), pointer);
        assert_eq!(data.profbuf.capacity(), capacity);
        assert_eq!(
            data.profbuf.get_i16(data.n128s - 1),
            Some(&[123; EE_I16_WORDS_PER_REGISTER])
        );

        let read56 = [0; 56];
        let qualities56 = [b'I'; 56];
        let profile56 = DpReadProfile::initialize(DpReadProfileInput::new(
            &read56,
            &read56,
            &qualities56,
            &qualities56,
            0,
            read56.len(),
            0,
        ));
        rebuild_end_to_end_sse_i16_query_profile_data(
            &mut data,
            profile56,
            Orientation::Forward,
            &scoring,
        )
        .expect("over-capacity EE/I16 profile");
        assert_ne!(data.profbuf.as_ptr(), pointer);
        assert_eq!(data.profbuf.capacity(), 257);
        assert_eq!((data.profbuf.as_ptr() as usize) & 0xf, 0);
        assert!(!data.profbuf.is_initialized(data.n128s - 1));
    }

    #[test]
    fn dense_matrix_reinitialize_retains_capacity_without_clearing_active_vectors() {
        let mut matrix = EeI16DenseMatrix::new(17, 31);
        let allocation = matrix.allocation_address();
        let capacity = matrix.allocation_capacity();
        matrix.store_vector(0, [123; EE_I16_WORDS_PER_REGISTER]);

        matrix.reinitialize(8, 7);
        matrix.reinitialize(17, 31);

        assert_eq!(matrix.allocation_address(), allocation);
        assert_eq!(matrix.allocation_capacity(), capacity);
        assert_eq!(matrix.load_vector(0), [123; EE_I16_WORDS_PER_REGISTER]);
    }

    #[test]
    fn dense_matrix_storage_is_16_byte_aligned() {
        let matrix = EeI16DenseMatrix::new(17, 31);

        assert_eq!(matrix.allocation_address() & 0xf, 0);
    }

    #[test]
    fn dense_matrix_over_capacity_growth_matches_cpp_resize_no_copy() {
        let mut matrix = EeI16DenseMatrix::new(1, 0);
        assert_eq!(matrix.vectors.len(), 4);
        assert_eq!(matrix.allocation_capacity(), 4);
        matrix.store_vector(0, [123; EE_I16_WORDS_PER_REGISTER]);

        matrix.reinitialize(1, 1);

        assert_eq!(matrix.vectors.len(), 8);
        assert_eq!(matrix.allocation_capacity(), 9);
        assert!((0..matrix.vectors.len()).all(|index| !matrix.vectors.is_initialized(index)));
    }

    #[test]
    fn production_dense_fill_reuses_caller_candidate_allocation() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0];
        let qualities = [b'I'; 17];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1];
        let read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            0,
        ));
        let scoring = Hisat2CliScoring::default();
        let profile = build_end_to_end_sse_i16_query_profile_data(
            read_profile,
            Orientation::Forward,
            &scoring,
        )
        .expect("selected EE/I16 profile");
        let mut input = EeI16DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            0,
            read.len() + 1,
        );
        input.enable8 = false;
        let expected =
            align_end_to_end_sse_i16_dense_non_checkpoint_with_profile(input, &scoring, &profile)
                .expect("legacy EE/I16 fill")
                .candidates;
        let candidates = Vec::with_capacity(128);
        let address = candidates.as_ptr();
        let capacity = candidates.capacity();
        let mut alignment = None;

        reinitialize_end_to_end_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            &scoring,
            &profile,
            &mut alignment,
            candidates,
        )
        .expect("production EE/I16 fill");
        let actual = &alignment.expect("production alignment").candidates;
        assert_eq!(actual, &expected);
        assert_eq!(actual.as_ptr(), address);
        assert_eq!(actual.capacity(), capacity);
    }
}
