use std::ops::{Deref, DerefMut};

use crate::bowtie2_dp::{DpQueryProfileMode, DpReadProfile, DpRect};
use crate::genome_hit::{GenomeHitScoring, GenomeIndex, Orientation};
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const LOC_I16_ALPHA_SIZE: usize = 5;
pub const LOC_I16_WORDS_PER_REGISTER: usize = 8;

const LOC_I16_PROFILE_SLACK_VECTORS: usize = 64;
const LOC_I16_INTERLEAVED_VECTORS: usize = 2;

/// Exact byte layout and metadata produced by
/// `SwAligner::buildQueryProfileLocalSseI16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalSseI16QueryProfileData {
    pub n128s: usize,
    pub qprof_stride: usize,
    pub gbar_stride: usize,
    pub max_pen: usize,
    pub max_bonus: usize,
    pub last_iter: usize,
    pub last_word: usize,
    pub bias: i32,
    seglen: usize,
    words: SimdStorage,
}

impl LocalSseI16QueryProfileData {
    pub const fn seglen(&self) -> usize {
        self.seglen
    }

    pub fn query_profile_vector(
        &self,
        reference_character: usize,
        segment: usize,
    ) -> Option<&[i16]> {
        self.interleaved_vector(reference_character, segment, 0)
    }

    pub fn gap_barrier_vector(&self, reference_character: usize, segment: usize) -> Option<&[i16]> {
        self.interleaved_vector(reference_character, segment, 1)
    }

    pub fn initialized_profile_words(&self) -> &[i16] {
        let initialized_vectors = self.n128s - LOC_I16_PROFILE_SLACK_VECTORS;
        let vectors = self
            .words
            .i16_range(0, initialized_vectors)
            .expect("Local/I16 profile vectors are initialized");
        // `SimdBlock` stores adjacent native-endian i16 lanes with no padding.
        unsafe {
            std::slice::from_raw_parts(
                vectors.as_ptr().cast(),
                initialized_vectors * LOC_I16_WORDS_PER_REGISTER,
            )
        }
    }

    fn raw_vector(&self, vector_index: usize) -> Option<LocI16Vector> {
        self.words.get_i16(vector_index).copied()
    }

    #[cfg(target_arch = "x86_64")]
    fn load_raw_m128i(&self, vector_index: usize) -> Option<core::arch::x86_64::__m128i> {
        self.words.load_m128i(vector_index)
    }

    fn interleaved_vector(
        &self,
        reference_character: usize,
        segment: usize,
        vector: usize,
    ) -> Option<&[i16]> {
        if reference_character >= LOC_I16_ALPHA_SIZE
            || segment >= self.seglen
            || vector >= LOC_I16_INTERLEAVED_VECTORS
        {
            return None;
        }
        let vector_index = reference_character
            .checked_mul(self.seglen)?
            .checked_mul(LOC_I16_INTERLEAVED_VECTORS)?
            .checked_add(segment.checked_mul(LOC_I16_INTERLEAVED_VECTORS)?)?
            .checked_add(vector)?;
        self.words.get_i16(vector_index).map(<[i16; 8]>::as_slice)
    }
}

/// Mechanical port of `aligner_swsse_loc_i16.cpp:76-160` at authority commit
/// `99583d7536b9ee017ac07de8834017a3bf99a2fe`.
pub fn build_local_sse_i16_query_profile_data<S: GenomeHitScoring + ?Sized>(
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<LocalSseI16QueryProfileData> {
    let oriented = read_profile.query_profile_slices(orientation, DpQueryProfileMode::Local)?;
    if oriented.read.len() != oriented.qualities.len() {
        return None;
    }

    let len = oriented.read.len();
    let seglen = len
        .checked_add(LOC_I16_WORDS_PER_REGISTER - 1)?
        .checked_div(LOC_I16_WORDS_PER_REGISTER)?;
    let profile_vectors = seglen
        .checked_mul(LOC_I16_ALPHA_SIZE)?
        .checked_mul(LOC_I16_INTERLEAVED_VECTORS)?;
    let n128s = LOC_I16_PROFILE_SLACK_VECTORS.checked_add(profile_vectors)?;
    let mut words = SimdStorage::new();
    words.resize_no_copy(n128s);
    let mut data = LocalSseI16QueryProfileData {
        n128s,
        qprof_stride: 2,
        gbar_stride: 2,
        max_pen: 0,
        max_bonus: 0,
        last_iter: 0,
        last_word: 0,
        bias: 0,
        seglen,
        words,
    };

    populate_local_sse_i16_query_profile_data(
        &mut data,
        oriented.read,
        oriented.qualities,
        scoring,
    )?;
    Some(data)
}

/// Rebuild pristine `SSEData::profbuf_` after `SwAligner::initRead` reset only
/// its built flag. `EList_m128i::resizeNoCopy` preserves the existing
/// allocation when the new profile fits and discards it on expansion.
pub(crate) fn rebuild_local_sse_i16_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut LocalSseI16QueryProfileData,
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<()> {
    let oriented = read_profile.query_profile_slices(orientation, DpQueryProfileMode::Local)?;
    if oriented.read.len() != oriented.qualities.len() {
        return None;
    }

    let len = oriented.read.len();
    let seglen = len
        .checked_add(LOC_I16_WORDS_PER_REGISTER - 1)?
        .checked_div(LOC_I16_WORDS_PER_REGISTER)?;
    let profile_vectors = seglen
        .checked_mul(LOC_I16_ALPHA_SIZE)?
        .checked_mul(LOC_I16_INTERLEAVED_VECTORS)?;
    let n128s = LOC_I16_PROFILE_SLACK_VECTORS.checked_add(profile_vectors)?;
    data.n128s = n128s;
    data.qprof_stride = 2;
    data.gbar_stride = 2;
    data.max_pen = 0;
    data.max_bonus = 0;
    data.last_iter = 0;
    data.last_word = 0;
    data.bias = 0;
    data.seglen = seglen;
    data.words.resize_no_copy(n128s);
    populate_local_sse_i16_query_profile_data(data, oriented.read, oriented.qualities, scoring)
}

fn populate_local_sse_i16_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut LocalSseI16QueryProfileData,
    read: &[u8],
    qualities: &[u8],
    scoring: &S,
) -> Option<()> {
    debug_assert_eq!(read.len(), qualities.len());
    let len = read.len();
    let gap_barrier = scoring.gap_barrier() as usize;
    for reference_character in 0..LOC_I16_ALPHA_SIZE {
        for segment in 0..data.seglen {
            let vector_index = reference_character
                .checked_mul(data.seglen)?
                .checked_mul(LOC_I16_INTERLEAVED_VECTORS)?
                .checked_add(segment.checked_mul(LOC_I16_INTERLEAVED_VECTORS)?)?;
            data.words
                .write_i16(vector_index, [0; LOC_I16_WORDS_PER_REGISTER]);
            data.words.write_i16(
                vector_index.checked_add(1)?,
                [0; LOC_I16_WORDS_PER_REGISTER],
            );
            let mut read_index = segment;

            for lane in 0..LOC_I16_WORDS_PER_REGISTER {
                let mut score = 0_i64;
                if read_index < len {
                    let read_character = read[read_index];
                    let read_quality = qualities[read_index].checked_sub(33)?;
                    score =
                        scoring.score(read_character, 1_u8 << reference_character, read_quality);
                    let read_index_from_end = len - read_index - 1;
                    if read_index < gap_barrier || read_index_from_end < gap_barrier {
                        data.words.get_i16_mut(vector_index + 1)?[lane] = i16::MIN;
                    }
                }
                if reference_character == 0 && read_index == len.wrapping_sub(1) {
                    data.last_iter = segment;
                    data.last_word = lane;
                }
                if score < 0 {
                    data.max_pen = data.max_pen.max(score.wrapping_neg() as usize);
                } else {
                    data.max_bonus = data.max_bonus.max(score as usize);
                }
                data.words.get_i16_mut(vector_index)?[lane] = score as i16;
                read_index = read_index.wrapping_add(data.seglen);
            }
        }
    }
    Some(())
}

const LOC_I16_ROW_STRIDE: usize = 4;
const LOC_I16_MATRIX_E: usize = 0;
const LOC_I16_MATRIX_F: usize = 1;
const LOC_I16_MATRIX_H: usize = 2;
const LOC_I16_MATRIX_TMP: usize = 3;
const LOC_I16_SCORE_OFFSET: i64 = 0x8000;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type LocI16Vector = [i16; LOC_I16_WORDS_PER_REGISTER];

#[derive(Clone, Copy, Debug)]
pub struct LocI16DenseAlignInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub right_guard_mask: u8,
    pub minimum_score: i64,
    pub monotone: bool,
    pub checkpoint_min_len: usize,
}

impl<'a> LocI16DenseAlignInput<'a> {
    pub const fn new(
        read_profile: DpReadProfile<'a>,
        orientation: Orientation,
        reference_masks: &'a [u8],
        right_guard_mask: u8,
        minimum_score: i64,
        checkpoint_min_len: usize,
    ) -> Self {
        Self {
            read_profile,
            orientation,
            reference_masks,
            right_guard_mask,
            minimum_score,
            monotone: false,
            checkpoint_min_len,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16DenseMatrix {
    pub row_count: usize,
    pub column_count: usize,
    pub vector_rows: usize,
    pub words_per_vector: usize,
    pub column_stride: usize,
    pub row_stride: usize,
    vectors: SimdStorage,
}

impl LocI16DenseMatrix {
    pub(crate) fn new(row_count: usize, column_count: usize) -> Option<Self> {
        let mut matrix = Self {
            row_count: 0,
            column_count: 0,
            vector_rows: 0,
            words_per_vector: LOC_I16_WORDS_PER_REGISTER,
            column_stride: 0,
            row_stride: LOC_I16_ROW_STRIDE,
            vectors: SimdStorage::new(),
        };
        matrix.reinitialize(row_count, column_count)?;
        Some(matrix)
    }

    /// `SSEMatrix::init`: update the active shape while retaining `matbuf_`
    /// capacity. Existing active vectors are deliberately not cleared.
    fn reinitialize(&mut self, row_count: usize, column_count: usize) -> Option<()> {
        let vector_rows = row_count.div_ceil(LOC_I16_WORDS_PER_REGISTER);
        let column_stride = vector_rows.checked_mul(LOC_I16_ROW_STRIDE)?;
        let vector_count = column_count.checked_add(1)?.checked_mul(column_stride)?;
        self.row_count = row_count;
        self.column_count = column_count;
        self.vector_rows = vector_rows;
        self.words_per_vector = LOC_I16_WORDS_PER_REGISTER;
        self.column_stride = column_stride;
        self.row_stride = LOC_I16_ROW_STRIDE;
        self.vectors.resize_no_copy(vector_count);
        Some(())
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
        self.vector_index(vector_row, column, LOC_I16_MATRIX_E)
    }

    fn f_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, LOC_I16_MATRIX_F)
    }

    fn h_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, LOC_I16_MATRIX_H)
    }

    fn tmp_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, LOC_I16_MATRIX_TMP)
    }

    fn load_vector(&self, index: usize) -> LocI16Vector {
        *self
            .vectors
            .get_i16(index)
            .expect("Local/I16 matrix vector is initialized before load")
    }

    fn store_vector(&mut self, index: usize, vector: LocI16Vector) {
        self.vectors.write_i16(index, vector);
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, index: usize) -> core::arch::x86_64::__m128i {
        self.vectors
            .load_m128i(index)
            .expect("Local/I16 matrix vector is initialized before load")
    }

    #[cfg(target_arch = "x86_64")]
    fn store_m128i(&mut self, index: usize, vector: core::arch::x86_64::__m128i) {
        self.vectors.store_m128i(index, vector);
    }

    fn element(&self, row: usize, column: usize, matrix: usize) -> i16 {
        let lane = row / self.vector_rows;
        let vector_row = row % self.vector_rows;
        self.vectors
            .get_i16(self.vector_index(vector_row, column, matrix))
            .expect("Local/I16 matrix vector is initialized before element access")[lane]
    }

    pub fn e(&self, row: usize, column: usize) -> i16 {
        self.element(row, column, LOC_I16_MATRIX_E)
    }

    pub fn f(&self, row: usize, column: usize) -> i16 {
        self.element(row, column, LOC_I16_MATRIX_F)
    }

    pub fn h(&self, row: usize, column: usize) -> i16 {
        self.element(row, column, LOC_I16_MATRIX_H)
    }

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
pub struct LocI16DenseMetrics {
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

pub type LocI16Candidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16DenseAlignment {
    /// Standalone/full-state oracle snapshot. Worker production owns the
    /// canonical query profile separately, like C++ `SSEData::profbuf_`.
    pub profile: Option<LocalSseI16QueryProfileData>,
    pub matrix: LocI16DenseMatrix,
    pub metrics: LocI16DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse16_succeeded: bool,
    pub column_stop: usize,
    pub last_solution_column: usize,
    pub candidates: Vec<LocI16Candidate>,
    pub masks_initialized: bool,
    pub minimum_h_cells: usize,
}

#[derive(Debug)]
struct LocI16DenseFillOutcome {
    metrics: LocI16DenseMetrics,
    flag: i32,
    best_score: i64,
    sse16_succeeded: bool,
    column_stop: usize,
    last_solution_column: usize,
    candidates: Vec<LocI16Candidate>,
    masks_initialized: bool,
    minimum_h_cells: usize,
}

/// Production result of the Local/I16 dense fill performed before checkpoint
/// gathering. This is the observable state returned by pinned C++
/// `alignNucleotidesLocalSseI16`; it deliberately carries no profile or
/// candidate snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LocI16DenseFillOnlyOutcome {
    pub flag: i32,
    pub best_score: i64,
    pub column_stop: usize,
    pub last_solution_column: usize,
    pub metrics: LocI16DenseMetrics,
}

#[derive(Clone, Copy, Debug)]
struct LocI16DenseMatrixFillState {
    vmax: LocI16Vector,
    saturated: bool,
    lazy_f_fixups: u64,
    column_stop: usize,
    last_solution_column: usize,
    iter: usize,
}

impl LocI16DenseFillOutcome {
    fn into_alignment(
        self,
        profile: LocalSseI16QueryProfileData,
        matrix: LocI16DenseMatrix,
    ) -> LocI16DenseAlignment {
        LocI16DenseAlignment {
            profile: Some(profile),
            matrix,
            metrics: self.metrics,
            flag: self.flag,
            best_score: self.best_score,
            aligned: !self.candidates.is_empty(),
            sse16_succeeded: self.sse16_succeeded,
            column_stop: self.column_stop,
            last_solution_column: self.last_solution_column,
            candidates: self.candidates,
            masks_initialized: self.masks_initialized,
            minimum_h_cells: self.minimum_h_cells,
        }
    }

    fn replace_alignment(
        self,
        profile: LocalSseI16QueryProfileData,
        alignment: &mut LocI16DenseAlignment,
    ) {
        alignment.profile = Some(profile);
        alignment.metrics = self.metrics;
        alignment.flag = self.flag;
        alignment.best_score = self.best_score;
        alignment.aligned = !self.candidates.is_empty();
        alignment.sse16_succeeded = self.sse16_succeeded;
        alignment.column_stop = self.column_stop;
        alignment.last_solution_column = self.last_solution_column;
        alignment.candidates = self.candidates;
        alignment.masks_initialized = self.masks_initialized;
        alignment.minimum_h_cells = self.minimum_h_cells;
    }
}

/// Mechanical production closure for `aligner_sw.cpp:545-585,657-700`,
/// `aligner_swsse_loc_i16.cpp:973-1417`, and the gather at lines 1471-1590.
pub fn align_local_sse_i16_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
) -> Option<LocI16DenseAlignment> {
    if !local_sse_i16_dense_non_checkpoint_selected(input) {
        return None;
    }
    let profile =
        build_local_sse_i16_query_profile_data(input.read_profile, input.orientation, scoring)?;
    align_local_sse_i16_dense_non_checkpoint_with_profile_mode(input, scoring, &profile, true)
}

pub(crate) fn local_sse_i16_dense_non_checkpoint_selected(
    input: LocI16DenseAlignInput<'_>,
) -> bool {
    let row_count = input.read_profile.dp_rows();
    !input.monotone
        && row_count < input.checkpoint_min_len
        && row_count > 0
        && !input.reference_masks.is_empty()
        && input.minimum_score >= 0
        && input.right_guard_mask > 0
        && usize::from(input.right_guard_mask) < FIRST_SET_5.len()
        && input
            .reference_masks
            .iter()
            .all(|mask| *mask > 0 && usize::from(*mask) < FIRST_SET_5.len())
}

pub(crate) fn align_local_sse_i16_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
) -> Option<LocI16DenseAlignment> {
    align_local_sse_i16_dense_non_checkpoint_with_profile_mode(input, scoring, profile, true)
}

pub(crate) fn align_local_sse_i16_dense_non_checkpoint_with_profile_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
) -> Option<LocI16DenseAlignment> {
    align_local_sse_i16_dense_non_checkpoint_with_profile_mode(input, scoring, profile, false)
}

/// Mechanical production path for pinned C++
/// `SwAligner::alignNucleotidesLocalSseI16`. The caller supplies the existing
/// query profile and worker-owned dense matrix. The matrix active shape is
/// reinitialized in place, then only the fill and its flag/score/metrics
/// closure run; candidate gathering and sorting are not part of this API.
pub(crate) fn align_local_sse_i16_fill_only_with_profile_production<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
) -> Option<LocI16DenseFillOnlyOutcome> {
    matrix.reinitialize(input.read_profile.dp_rows(), input.reference_masks.len())?;
    let fill = fill_local_sse_i16_dense_matrix_with_profile(input, scoring, profile, matrix)?;
    finish_local_i16_fill_only(input, fill)
}

fn align_local_sse_i16_dense_non_checkpoint_with_profile_mode<S: GenomeHitScoring + ?Sized>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    collect_full_state_diagnostics: bool,
) -> Option<LocI16DenseAlignment> {
    let mut matrix =
        LocI16DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len())?;
    let outcome = fill_local_sse_i16_dense_non_checkpoint_with_profile(
        input,
        scoring,
        profile,
        &mut matrix,
        collect_full_state_diagnostics,
        Vec::new(),
    )?;
    Some(outcome.into_alignment(profile.clone(), matrix))
}

/// Production `SSEData::mat_` path. The alignment slot remains the worker
/// owner; repeated problems only reinitialize its active matrix shape.
pub(crate) fn reinitialize_local_sse_i16_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    alignment: &mut Option<LocI16DenseAlignment>,
) -> Option<()> {
    reinitialize_local_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates(
        input,
        scoring,
        profile,
        alignment,
        Vec::new(),
    )
}

pub(crate) fn reinitialize_local_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    alignment: &mut Option<LocI16DenseAlignment>,
    candidates: Vec<LocI16Candidate>,
) -> Option<()> {
    if let Some(alignment) = alignment.as_mut() {
        alignment
            .matrix
            .reinitialize(input.read_profile.dp_rows(), input.reference_masks.len())?;
        let outcome = fill_local_sse_i16_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut alignment.matrix,
            false,
            candidates,
        )?;
        outcome.replace_alignment(profile.clone(), alignment);
    } else {
        let mut matrix =
            LocI16DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len())?;
        let outcome = fill_local_sse_i16_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut matrix,
            false,
            candidates,
        )?;
        *alignment = Some(outcome.into_alignment(profile.clone(), matrix));
    }
    Some(())
}

/// Ensure the worker's orientation-specific Local/I16 matrix owner exists
/// without running a dense fill or gathering candidates. The fill-only
/// checkpoint path reinitializes the active matrix shape itself.
pub(crate) fn ensure_local_sse_i16_dense_matrix_slot<'a>(
    row_count: usize,
    column_count: usize,
    alignment: &'a mut Option<LocI16DenseAlignment>,
) -> Option<&'a mut LocI16DenseMatrix> {
    if alignment.is_none() {
        *alignment = Some(LocI16DenseAlignment {
            profile: None,
            matrix: LocI16DenseMatrix::new(row_count, column_count)?,
            metrics: LocI16DenseMetrics::default(),
            flag: -1,
            best_score: i64::MIN,
            aligned: false,
            sse16_succeeded: false,
            column_stop: column_count,
            last_solution_column: 0,
            candidates: Vec::new(),
            masks_initialized: false,
            minimum_h_cells: 0,
        });
    }
    Some(&mut alignment.as_mut()?.matrix)
}

fn fill_local_sse_i16_dense_non_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
    collect_full_state_diagnostics: bool,
    candidates: Vec<LocI16Candidate>,
) -> Option<LocI16DenseFillOutcome> {
    let fill = fill_local_sse_i16_dense_matrix_with_profile(input, scoring, profile, matrix)?;
    finish_local_i16_alignment(
        input,
        scoring,
        matrix,
        fill,
        collect_full_state_diagnostics,
        candidates,
    )
}

fn fill_local_sse_i16_dense_matrix_with_profile<S: GenomeHitScoring + ?Sized>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
) -> Option<LocI16DenseMatrixFillState> {
    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(LOC_I16_WORDS_PER_REGISTER);
    if iter == 0 || iter > profile.seglen() || profile.max_bonus == 0 {
        return None;
    }

    let reference_gap_open_value = scoring.reference_gap_open();
    let reference_gap_extend_value = scoring.reference_gap_extend();
    let read_gap_open_value = scoring.read_gap_open();
    let read_gap_extend_value = scoring.read_gap_extend();
    if reference_gap_open_value <= 0
        || reference_gap_open_value > i64::from(i16::MAX)
        || reference_gap_extend_value <= 0
        || reference_gap_extend_value > i64::from(i16::MAX)
        || reference_gap_extend_value > reference_gap_open_value
        || read_gap_open_value <= 0
        || read_gap_open_value > i64::from(i16::MAX)
        || read_gap_extend_value <= 0
        || read_gap_extend_value > i64::from(i16::MAX)
        || read_gap_extend_value > read_gap_open_value
    {
        return None;
    }
    let reference_gap_open = reference_gap_open_value as i16;
    let reference_gap_extend = reference_gap_extend_value as i16;
    let read_gap_open = read_gap_open_value as i16;
    let read_gap_extend = read_gap_extend_value as i16;

    #[cfg(target_arch = "x86_64")]
    unsafe {
        return fill_local_sse_i16_dense_kernel_x86_64(
            input.reference_masks,
            input.minimum_score,
            scoring.match_bonus(),
            profile,
            matrix,
            reference_gap_open,
            reference_gap_extend,
            read_gap_open,
            read_gap_extend,
        );
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let column_stride = matrix.column_stride;
        if LOC_I16_ROW_STRIDE != column_stride / iter {
            return None;
        }

        let low = [i16::MIN; LOC_I16_WORDS_PER_REGISTER];
        for vector_row in 0..iter {
            let e = matrix.e_vector_index(vector_row, 0);
            let tmp = matrix.tmp_vector_index(vector_row, 0);
            matrix.store_vector(e, low);
            matrix.store_vector(tmp, low);
        }

        let mut pv_h_store = matrix.h_vector_index(0, 0);
        let mut pv_h_load = matrix.tmp_vector_index(0, 0);
        let mut pv_e_load = matrix.e_vector_index(0, 0);
        let mut pv_e_store = matrix.e_vector_index(0, 1);
        let mut pv_f_store = matrix.f_vector_index(0, 0);
        let mut vmax = low;
        let mut lazy_f_fixups = 0_u64;
        let mut column_stop = input.reference_masks.len();
        let mut last_solution_column = 0_usize;
        let match_score = scoring.match_bonus();
        let saturated = false;

        'columns: for (column, reference_mask) in input.reference_masks.iter().copied().enumerate()
        {
            let reference_character = first_set_5(reference_mask)?;
            // Authority intentionally uses fill `iter`, not profile `seglen`.
            let profile_offset = reference_character.checked_mul(iter)?.checked_mul(2)?;

            let mut vh = matrix.load_vector(pv_h_load + column_stride - LOC_I16_ROW_STRIDE);
            let mut vf = low;
            matrix.store_vector(pv_f_store, vf);
            pv_f_store += LOC_I16_ROW_STRIDE;
            vh = shift_left_one_word(vh);
            vh[0] = i16::MIN;

            let mut profile_vector_index = profile_offset;
            let mut ve = matrix.load_vector(pv_e_load);
            pv_e_load += LOC_I16_ROW_STRIDE;

            let mut query_profile = profile.raw_vector(profile_vector_index)?;
            let mut gap_barrier = profile.raw_vector(profile_vector_index + 1)?;
            vh = saturating_add_vector(vh, query_profile);
            vh = max_vector(vh, ve);
            vh = max_vector(vh, vf);
            let mut vcolmax = max_vector(low, vh);
            matrix.store_vector(pv_h_store, vh);
            pv_h_store += LOC_I16_ROW_STRIDE;

            vf = vh;
            vh = saturating_sub_scalar(vh, read_gap_open);
            vh = saturating_add_vector(vh, gap_barrier);
            vh = saturating_add_vector(vh, gap_barrier);
            ve = saturating_sub_scalar(ve, read_gap_extend);
            ve = max_vector(ve, vh);

            vh = matrix.load_vector(pv_h_load);
            pv_h_load += LOC_I16_ROW_STRIDE;
            matrix.store_vector(pv_e_store, ve);
            pv_e_store += LOC_I16_ROW_STRIDE;
            vf = saturating_sub_scalar(vf, reference_gap_open);
            profile_vector_index += 2;

            for _segment in 1..iter {
                ve = matrix.load_vector(pv_e_load);
                pv_e_load += LOC_I16_ROW_STRIDE;

                gap_barrier = profile.raw_vector(profile_vector_index + 1)?;
                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += LOC_I16_ROW_STRIDE;

                query_profile = profile.raw_vector(profile_vector_index)?;
                vh = saturating_add_vector(vh, query_profile);
                vh = max_vector(vh, ve);
                vh = max_vector(vh, vf);
                vcolmax = max_vector(vcolmax, vh);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += LOC_I16_ROW_STRIDE;

                let mut vtmp = vh;
                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_add_vector(vh, gap_barrier);
                vh = saturating_add_vector(vh, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vh);

                vh = matrix.load_vector(pv_h_load);
                pv_h_load += LOC_I16_ROW_STRIDE;
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += LOC_I16_ROW_STRIDE;

                vtmp = saturating_sub_scalar(vtmp, reference_gap_open);
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = max_vector(vf, vtmp);
                profile_vector_index += 2;
            }

            let pv_f_tmp = pv_f_store;
            pv_f_store -= column_stride;
            let mut vtmp = matrix.load_vector(pv_f_store);

            pv_h_store -= column_stride;
            vh = matrix.load_vector(pv_h_store);

            pv_e_store -= column_stride;
            ve = matrix.load_vector(pv_e_store);

            pv_h_load = pv_h_store;
            profile_vector_index = profile_offset + 1;
            gap_barrier = profile.raw_vector(profile_vector_index)?;

            vf = shift_left_one_word(vf);
            vf[0] = i16::MIN;
            vf = saturating_add_vector(vf, gap_barrier);
            vf = saturating_add_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);
            let mut any_improvement = any_greater(vf, vtmp);
            let mut segment = 0_usize;

            while any_improvement {
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += LOC_I16_ROW_STRIDE;

                vh = max_vector(vh, vf);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += LOC_I16_ROW_STRIDE;
                vcolmax = max_vector(vcolmax, vh);

                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_add_vector(vh, gap_barrier);
                vh = saturating_add_vector(vh, gap_barrier);
                ve = max_vector(ve, vh);
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += LOC_I16_ROW_STRIDE;
                profile_vector_index += 2;

                segment += 1;
                if segment == iter {
                    pv_f_store -= column_stride;
                    vtmp = matrix.load_vector(pv_f_store);
                    pv_h_store -= column_stride;
                    vh = matrix.load_vector(pv_h_store);
                    pv_e_store -= column_stride;
                    ve = matrix.load_vector(pv_e_store);
                    profile_vector_index = profile_offset + 1;
                    segment = 0;
                    vf = shift_left_one_word(vf);
                    vf[0] = i16::MIN;
                } else {
                    vtmp = matrix.load_vector(pv_f_store);
                    vh = matrix.load_vector(pv_h_store);
                    ve = matrix.load_vector(pv_e_store);
                }

                gap_barrier = profile.raw_vector(profile_vector_index)?;
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = saturating_add_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                any_improvement = any_greater(vf, vtmp);
                lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
            }

            vmax = max_vector(vmax, vcolmax);
            let tmp = matrix.tmp_vector_index(0, column);
            matrix.store_vector(tmp, vcolmax);

            let column_score = local_score_from_word(vector_max(vcolmax));
            if column_score < input.minimum_score {
                let columns_left = input.reference_masks.len() - column - 1;
                let maximum_remaining = (columns_left as i64).wrapping_mul(match_score);
                if column_score.wrapping_add(maximum_remaining) < input.minimum_score {
                    column_stop = column + 1;
                    break 'columns;
                }
            } else {
                last_solution_column = column;
            }

            pv_h_store = pv_h_load + column_stride;
            pv_e_store = pv_e_load + column_stride;
            pv_f_store = pv_f_tmp;
        }

        Some(LocI16DenseMatrixFillState {
            vmax,
            saturated,
            lazy_f_fixups,
            column_stop,
            last_solution_column,
            iter,
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// Direct translation of the SIMD fill portion of
/// `SwAligner::alignNucleotidesLocalSseI16`.
unsafe fn fill_local_sse_i16_dense_kernel_x86_64(
    reference_masks: &[u8],
    minimum_score: i64,
    match_score: i64,
    profile: &LocalSseI16QueryProfileData,
    matrix: &mut LocI16DenseMatrix,
    reference_gap_open: i16,
    reference_gap_extend: i16,
    read_gap_open: i16,
    read_gap_extend: i16,
) -> Option<LocI16DenseMatrixFillState> {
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
    let low_first_lane = _mm_srli_si128::<14>(_mm_shuffle_epi32::<0>(low));

    let iter = matrix.vector_rows;
    let column_stride = matrix.column_stride;
    if LOC_I16_ROW_STRIDE != column_stride / iter {
        return None;
    }
    for vector_row in 0..iter {
        matrix.store_m128i(matrix.e_vector_index(vector_row, 0), low);
        matrix.store_m128i(matrix.tmp_vector_index(vector_row, 0), low);
    }

    let mut pv_h_store = matrix.h_vector_index(0, 0);
    let mut pv_h_load = matrix.tmp_vector_index(0, 0);
    let mut pv_e_load = matrix.e_vector_index(0, 0);
    let mut pv_e_store = matrix.e_vector_index(0, 1);
    let mut pv_f_store = matrix.f_vector_index(0, 0);
    let mut vmax = low;
    let mut lazy_f_fixups = 0_u64;
    let mut column_stop = reference_masks.len();
    let mut last_solution_column = 0_usize;

    'columns: for (column, reference_mask) in reference_masks.iter().copied().enumerate() {
        debug_assert_eq!(pv_f_store, matrix.f_vector_index(0, column));
        debug_assert_eq!(pv_h_store, matrix.h_vector_index(0, column));
        let reference_character = first_set_5(reference_mask)?;
        let profile_offset = reference_character.checked_mul(iter)?.checked_mul(2)?;

        let mut vh = matrix.load_m128i(pv_h_load + column_stride - LOC_I16_ROW_STRIDE);
        let mut vf = _mm_or_si128(low, low_first_lane);
        matrix.store_m128i(pv_f_store, vf);
        pv_f_store += LOC_I16_ROW_STRIDE;
        vh = _mm_slli_si128::<2>(vh);
        vh = _mm_or_si128(vh, low_first_lane);

        let mut profile_vector_index = profile_offset;
        let mut ve = matrix.load_m128i(pv_e_load);
        pv_e_load += LOC_I16_ROW_STRIDE;

        let mut query_profile = profile.load_raw_m128i(profile_vector_index)?;
        let mut gap_barrier = profile.load_raw_m128i(profile_vector_index + 1)?;
        vh = _mm_adds_epi16(vh, query_profile);
        vh = _mm_max_epi16(vh, ve);
        let mut vcolmax = _mm_max_epi16(low, vh);
        matrix.store_m128i(pv_h_store, vh);
        pv_h_store += LOC_I16_ROW_STRIDE;

        vf = vh;
        vh = _mm_subs_epi16(vh, read_gap_open);
        vh = _mm_adds_epi16(vh, gap_barrier);
        vh = _mm_adds_epi16(vh, gap_barrier);
        ve = _mm_subs_epi16(ve, read_gap_extend);
        ve = _mm_max_epi16(ve, vh);

        vh = matrix.load_m128i(pv_h_load);
        pv_h_load += LOC_I16_ROW_STRIDE;
        matrix.store_m128i(pv_e_store, ve);
        pv_e_store += LOC_I16_ROW_STRIDE;
        vf = _mm_subs_epi16(vf, reference_gap_open);
        profile_vector_index += 2;

        for _segment in 1..iter {
            ve = matrix.load_m128i(pv_e_load);
            pv_e_load += LOC_I16_ROW_STRIDE;

            gap_barrier = profile.load_raw_m128i(profile_vector_index + 1)?;
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += LOC_I16_ROW_STRIDE;

            query_profile = profile.load_raw_m128i(profile_vector_index)?;
            vh = _mm_adds_epi16(vh, query_profile);
            vh = _mm_max_epi16(vh, ve);
            vh = _mm_max_epi16(vh, vf);
            vcolmax = _mm_max_epi16(vcolmax, vh);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += LOC_I16_ROW_STRIDE;

            let mut vtmp = vh;
            vh = _mm_subs_epi16(vh, read_gap_open);
            vh = _mm_adds_epi16(vh, gap_barrier);
            vh = _mm_adds_epi16(vh, gap_barrier);
            ve = _mm_subs_epi16(ve, read_gap_extend);
            ve = _mm_max_epi16(ve, vh);

            vh = matrix.load_m128i(pv_h_load);
            pv_h_load += LOC_I16_ROW_STRIDE;
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += LOC_I16_ROW_STRIDE;

            vtmp = _mm_subs_epi16(vtmp, reference_gap_open);
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_max_epi16(vf, vtmp);
            profile_vector_index += 2;
        }

        let pv_f_tmp = pv_f_store;
        pv_f_store -= column_stride;
        let mut vtmp = matrix.load_m128i(pv_f_store);
        pv_h_store -= column_stride;
        vh = matrix.load_m128i(pv_h_store);
        pv_e_store -= column_stride;
        ve = matrix.load_m128i(pv_e_store);
        pv_h_load = pv_h_store;
        profile_vector_index = profile_offset + 1;
        gap_barrier = profile.load_raw_m128i(profile_vector_index)?;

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
            pv_f_store += LOC_I16_ROW_STRIDE;

            vh = _mm_max_epi16(vh, vf);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += LOC_I16_ROW_STRIDE;
            vcolmax = _mm_max_epi16(vcolmax, vh);

            vh = _mm_subs_epi16(vh, read_gap_open);
            vh = _mm_adds_epi16(vh, gap_barrier);
            vh = _mm_adds_epi16(vh, gap_barrier);
            ve = _mm_max_epi16(ve, vh);
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += LOC_I16_ROW_STRIDE;
            profile_vector_index += 2;

            segment += 1;
            if segment == iter {
                pv_f_store -= column_stride;
                vtmp = matrix.load_m128i(pv_f_store);
                pv_h_store -= column_stride;
                vh = matrix.load_m128i(pv_h_store);
                pv_e_store -= column_stride;
                ve = matrix.load_m128i(pv_e_store);
                profile_vector_index = profile_offset + 1;
                segment = 0;
                vf = _mm_slli_si128::<2>(vf);
                vf = _mm_or_si128(vf, low_first_lane);
            } else {
                vtmp = matrix.load_m128i(pv_f_store);
                vh = matrix.load_m128i(pv_h_store);
                ve = matrix.load_m128i(pv_e_store);
            }

            gap_barrier = profile.load_raw_m128i(profile_vector_index)?;
            vf = _mm_subs_epi16(vf, reference_gap_extend);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_adds_epi16(vf, gap_barrier);
            vf = _mm_max_epi16(vtmp, vf);
            comparison = _mm_cmpgt_epi16(vf, vtmp);
            comparison_mask = _mm_movemask_epi8(comparison);
            lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
        }

        vmax = _mm_max_epi16(vmax, vcolmax);
        matrix.store_m128i(matrix.tmp_vector_index(0, column), vcolmax);

        let mut column_max = vcolmax;
        let mut reduction = _mm_srli_si128::<8>(column_max);
        column_max = _mm_max_epi16(column_max, reduction);
        reduction = _mm_srli_si128::<4>(column_max);
        column_max = _mm_max_epi16(column_max, reduction);
        reduction = _mm_srli_si128::<2>(column_max);
        column_max = _mm_max_epi16(column_max, reduction);
        let column_word = _mm_extract_epi16::<0>(column_max) as u16 as i16;
        let column_score = local_score_from_word(column_word);
        if column_score < minimum_score {
            let columns_left = reference_masks.len() - column - 1;
            let maximum_remaining = (columns_left as i64).wrapping_mul(match_score);
            if column_score.wrapping_add(maximum_remaining) < minimum_score {
                column_stop = column + 1;
                break 'columns;
            }
        } else {
            last_solution_column = column;
        }

        pv_h_store = pv_h_load + column_stride;
        pv_e_store = pv_e_load + column_stride;
        pv_f_store = pv_f_tmp;
    }

    Some(LocI16DenseMatrixFillState {
        vmax: core::mem::transmute(vmax),
        saturated: false,
        lazy_f_fixups,
        column_stop,
        last_solution_column,
        iter,
    })
}

fn finish_local_i16_fill_only(
    input: LocI16DenseAlignInput<'_>,
    fill: LocI16DenseMatrixFillState,
) -> Option<LocI16DenseFillOnlyOutcome> {
    let mut metrics = LocI16DenseMetrics {
        dp: 1,
        ..LocI16DenseMetrics::default()
    };

    let (flag, best_score) = if fill.saturated {
        metrics.dp_saturated = 1;
        (-2, i64::MIN)
    } else {
        let inner = input.reference_masks.len().checked_mul(fill.iter)?;
        metrics.columns = input.reference_masks.len() as u64;
        metrics.cells = inner.checked_mul(LOC_I16_WORDS_PER_REGISTER)? as u64;
        metrics.inner = inner as u64;
        metrics.lazy_f_fixups = fill.lazy_f_fixups;

        let best_word = vector_max(fill.vmax);
        let score = local_score_from_word(best_word);
        if best_word == i16::MIN {
            metrics.dp_failed = 1;
            (-1, i64::MIN)
        } else if score < input.minimum_score {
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

    Some(LocI16DenseFillOnlyOutcome {
        flag,
        best_score,
        column_stop: fill.column_stop,
        last_solution_column: fill.last_solution_column,
        metrics,
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_local_i16_alignment<S: GenomeHitScoring + ?Sized>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    matrix: &LocI16DenseMatrix,
    fill: LocI16DenseMatrixFillState,
    collect_full_state_diagnostics: bool,
    mut candidates: Vec<LocI16Candidate>,
) -> Option<LocI16DenseFillOutcome> {
    let fill_only = finish_local_i16_fill_only(input, fill)?;
    let mut metrics = fill_only.metrics;
    candidates.clear();
    if fill_only.flag == 0 {
        gather_local_i16_candidates(
            input,
            scoring,
            matrix,
            fill_only.last_solution_column,
            &mut metrics,
            &mut candidates,
        )?;
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| right.row.cmp(&left.row))
            .then_with(|| right.column.cmp(&left.column))
    });
    let minimum_h_cells = if collect_full_state_diagnostics {
        count_minimum_h_cells(matrix)
    } else {
        0
    };
    let masks_initialized = fill_only.flag == 0 && !candidates.is_empty();

    Some(LocI16DenseFillOutcome {
        metrics,
        flag: fill_only.flag,
        best_score: fill_only.best_score,
        sse16_succeeded: fill_only.flag == 0,
        column_stop: fill_only.column_stop,
        last_solution_column: fill_only.last_solution_column,
        candidates,
        masks_initialized,
        minimum_h_cells,
    })
}

fn gather_local_i16_candidates<S: GenomeHitScoring + ?Sized>(
    input: LocI16DenseAlignInput<'_>,
    scoring: &S,
    matrix: &LocI16DenseMatrix,
    last_solution_column: usize,
    metrics: &mut LocI16DenseMetrics,
    candidates: &mut Vec<LocI16Candidate>,
) -> Option<()> {
    let bonus = scoring.match_bonus() as usize;
    let column_count = last_solution_column.checked_add(1)?;
    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(LOC_I16_WORDS_PER_REGISTER);
    let minrow = (input.minimum_score as usize)
        .checked_add(bonus.checked_sub(1)?)?
        .checked_div(bonus)?
        .wrapping_sub(1);
    let oriented = input.read_profile.oriented(input.orientation);

    for column in 0..column_count {
        let column_score = local_score_from_word(vector_max(
            matrix.load_vector(matrix.tmp_vector_index(0, column)),
        ));
        if column_score < input.minimum_score {
            continue;
        }

        for vector_row in 0..iter {
            let h = matrix.load_vector(matrix.h_vector_index(vector_row, column));
            let mut read_offset = vector_row;
            for lane in 0..LOC_I16_WORDS_PER_REGISTER {
                if read_offset >= row_count {
                    break;
                }
                if read_offset >= minrow {
                    let score = local_score_from_word(h[lane]);
                    if score >= input.minimum_score {
                        let read_character = *oriented.read.get(read_offset)?;
                        let reference_mask = *input.reference_masks.get(column)?;
                        let matches = reference_mask & (1_u8 << read_character) != 0;
                        let mut successor_matches = false;
                        if read_offset < row_count - 1 {
                            let successor_read = *oriented.read.get(read_offset + 1)?;
                            let successor_reference = if column + 1 < input.reference_masks.len() {
                                input.reference_masks[column + 1]
                            } else {
                                input.right_guard_mask
                            };
                            successor_matches = successor_reference & (1_u8 << successor_read) != 0;
                        }
                        if matches && !successor_matches {
                            metrics.gathered_solutions = metrics.gathered_solutions.wrapping_add(1);
                            candidates.push(LocI16Candidate {
                                row: read_offset,
                                column,
                                score,
                                fate: 0,
                            });
                        }
                    }
                }
                read_offset = read_offset.wrapping_add(iter);
            }
        }
    }
    Some(())
}

fn first_set_5(reference_mask: u8) -> Option<usize> {
    usize::try_from(*FIRST_SET_5.get(reference_mask as usize)?).ok()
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
    let mut shifted = [0; LOC_I16_WORDS_PER_REGISTER];
    shifted[1..].copy_from_slice(&vector[..LOC_I16_WORDS_PER_REGISTER - 1]);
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
    i64::from(word).wrapping_add(LOC_I16_SCORE_OFFSET)
}

fn count_minimum_h_cells(matrix: &LocI16DenseMatrix) -> usize {
    let mut count = 0;
    for row in 0..matrix.row_count {
        for column in 0..matrix.column_count {
            count += usize::from(matrix.h(row, column) == i16::MIN);
        }
    }
    count
}
pub const LOC_I16_BT_CAND_FATE_PENDING: i32 = 0;
pub const LOC_I16_BT_CAND_FATE_SUCCEEDED: i32 = 1;
pub const LOC_I16_BT_CAND_FATE_FAILED: i32 = 2;
pub const LOC_I16_BT_CAND_FATE_FILTERED_START: i32 = 3;
pub const LOC_I16_BT_CAND_FATE_FILTERED_DOMINATED: i32 = 4;
pub const LOC_I16_BT_CAND_FATE_FILTERED_SCORE: i32 = 5;

const LOC_I16_SCORE_FLOOR: i64 = 0;
const H_MASK_SET_BIT: u16 = 1 << 1;
const E_MASK_SET_BIT: u16 = 1 << 7;
const F_MASK_SET_BIT: u16 = 1 << 10;
const REPORTED_THROUGH_BIT: u16 = 1;
const READ_DNA: &[u8; 5] = b"ACGTN";
const MASK_TO_DNA: &[u8; 17] = b"?ACMGRSVTWYHKDBNN";

/// Minimal interface required by pristine `RandomSource` use in the Local I16
/// candidate loop. The backtrace's compiled `#if 1` tie order itself consumes
/// no random values.
pub trait LocI16BacktraceRandomSource {
    fn next_u32(&mut self) -> u32;
    fn init(&mut self, seed: u32);
}

pub struct LocI16BacktraceInput<'a, S: GenomeHitScoring + ?Sized> {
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

impl<S: GenomeHitScoring + ?Sized> Copy for LocI16BacktraceInput<'_, S> {}

impl<S: GenomeHitScoring + ?Sized> Clone for LocI16BacktraceInput<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S: GenomeHitScoring + ?Sized> LocI16BacktraceInput<'a, S> {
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
pub enum LocI16BacktraceCellType {
    E,
    F,
    H,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocI16BacktraceScore {
    pub score: i64,
    pub gaps: usize,
    pub ns: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16BacktraceFrame {
    pub edit_count: usize,
    pub ambiguous_edit_count: usize,
    pub cell_count: usize,
    pub row: usize,
    pub column: usize,
    pub gaps: usize,
    pub read_gaps: usize,
    pub reference_gaps: usize,
    pub score: LocI16BacktraceScore,
    pub cell_type: LocI16BacktraceCellType,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocI16BacktraceEditType {
    ReadGap = 1,
    ReferenceGap = 2,
    Mismatch = 3,
    Snp = 4,
    Splice = 5,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16BacktraceEdit {
    pub edit_type: LocI16BacktraceEditType,
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16BacktraceResult {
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
    pub edits: Vec<LocI16BacktraceEdit>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocI16BacktraceMetrics {
    pub backtraces: u64,
    pub backtrace_cells: u64,
    pub backtrace_successes: u64,
    pub backtrace_failures: u64,
    pub core_rejections: u64,
    pub n_rejections: u64,
}

impl LocI16BacktraceMetrics {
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
pub struct LocI16BacktraceAttemptEvent {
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
    pub result: Option<LocI16BacktraceResult>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocI16CandidateOutcome {
    Success,
    Failure,
    FilteredStart,
    FilteredDominated,
    FilteredScore,
}

impl LocI16CandidateOutcome {
    pub const fn from_fate(fate: i32) -> Option<Self> {
        match fate {
            LOC_I16_BT_CAND_FATE_SUCCEEDED => Some(Self::Success),
            LOC_I16_BT_CAND_FATE_FAILED => Some(Self::Failure),
            LOC_I16_BT_CAND_FATE_FILTERED_START => Some(Self::FilteredStart),
            LOC_I16_BT_CAND_FATE_FILTERED_DOMINATED => Some(Self::FilteredDominated),
            LOC_I16_BT_CAND_FATE_FILTERED_SCORE => Some(Self::FilteredScore),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16CandidateSelectionEvent {
    pub index: usize,
    pub candidate: LocI16Candidate,
    pub outcome: LocI16CandidateOutcome,
    pub attempt: Option<LocI16BacktraceAttemptEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16NextAlignmentEvent {
    pub call_index: usize,
    pub returned: bool,
    pub before_cural: usize,
    pub after_cural: usize,
    pub before_done: bool,
    pub after_done: bool,
    pub reported_before: usize,
    pub reported_after: usize,
    pub selections: Vec<LocI16CandidateSelectionEvent>,
    pub result: Option<LocI16BacktraceResult>,
}

impl LocI16NextAlignmentEvent {
    pub fn attempt_count(&self) -> usize {
        self.selections
            .iter()
            .filter(|selection| selection.attempt.is_some())
            .count()
    }
}

/// Release-production projection of `SwAligner::nextAlignment`: control flow
/// plus the single caller-owned result.
#[derive(Debug, PartialEq, Eq)]
pub struct LocI16ProductionNextAlignmentOutcome {
    pub returned: bool,
    pub result: Option<LocI16BacktraceResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocI16BacktraceProgress {
    pub masks: Vec<Vec<u16>>,
    pub reset: Vec<bool>,
    pub branch_stack: Vec<LocI16BacktraceFrame>,
    pub backtrace_cells: Vec<(usize, usize)>,
    pub candidates: Vec<LocI16Candidate>,
    pub completed_candidates: Vec<LocI16Candidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub cural: usize,
    pub filtered_starts: u64,
    pub filtered_scores: u64,
    pub filtered_dominated: u64,
    pub current_result: Option<LocI16BacktraceResult>,
    pub metrics: LocI16BacktraceMetrics,
    pub calls: usize,
}

impl LocI16BacktraceProgress {
    pub fn from_alignment(alignment: &LocI16DenseAlignment) -> Option<Self> {
        if !Self::alignment_candidates_are_valid(alignment) {
            return None;
        }

        Some(Self::from_candidates(
            alignment.matrix.row_count,
            alignment.candidates.clone(),
        ))
    }

    /// Move the gathered production candidates into their canonical backtrace
    /// owner. The dense alignment retains the score matrix while the candidate
    /// allocation follows C++ `SwAligner::btncand_` without a mirror copy.
    pub fn from_alignment_production(alignment: &mut LocI16DenseAlignment) -> Option<Self> {
        if !Self::alignment_candidates_are_valid(alignment) {
            return None;
        }

        let row_count = alignment.matrix.row_count;
        let candidates = std::mem::take(&mut alignment.candidates);
        Some(Self::from_candidates(row_count, candidates))
    }

    /// Move the current alignment's candidates into a production progress
    /// owner while retaining the previous problem's backtrace allocations.
    pub fn from_alignment_production_reusing(
        alignment: &mut LocI16DenseAlignment,
        reusable: Option<Self>,
    ) -> Option<Self> {
        if !Self::alignment_candidates_are_valid(alignment) {
            return None;
        }

        let row_count = alignment.matrix.row_count;
        let candidates = std::mem::take(&mut alignment.candidates);
        let mut progress = reusable.unwrap_or_else(|| Self::from_candidates(row_count, Vec::new()));
        progress.reinitialize(row_count, candidates);
        Some(progress)
    }

    fn alignment_candidates_are_valid(alignment: &LocI16DenseAlignment) -> bool {
        alignment.aligned
            && alignment.sse16_succeeded
            && !alignment.candidates.is_empty()
            && alignment.candidates.iter().all(|candidate| {
                candidate.row < alignment.matrix.row_count
                    && candidate.column < alignment.matrix.column_count
            })
    }

    fn from_candidates(row_count: usize, candidates: Vec<LocI16Candidate>) -> Self {
        Self {
            masks: (0..row_count).map(|_| Vec::new()).collect(),
            reset: vec![false; row_count],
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
            metrics: LocI16BacktraceMetrics::default(),
            calls: 0,
        }
    }

    /// Reset per-problem state without releasing the dense backtrace owners.
    pub fn reinitialize(&mut self, row_count: usize, candidates: Vec<LocI16Candidate>) {
        if self.masks.len() < row_count {
            self.masks.resize_with(row_count, Vec::new);
        }
        for masks in &mut self.masks {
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
        self.metrics = LocI16BacktraceMetrics::default();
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

    pub fn next_alignment<S, R>(
        &mut self,
        alignment: &LocI16DenseAlignment,
        input: LocI16BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<LocI16NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocI16BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_production(alignment, &input) {
            return None;
        }
        let mut runner = LocI16BacktraceRunner {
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
        alignment: &LocI16DenseAlignment,
        input: LocI16BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<LocI16ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocI16BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_production(alignment, &input) {
            return None;
        }
        let mut runner = LocI16BacktraceRunner {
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
        alignment: &LocI16DenseAlignment,
        input: &LocI16BacktraceInput<'_, S>,
    ) -> bool {
        self.context_is_compatible_common(alignment, input)
            && self.candidates_match_alignment(alignment)
    }

    fn context_is_compatible_production<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &LocI16DenseAlignment,
        input: &LocI16BacktraceInput<'_, S>,
    ) -> bool {
        self.context_is_compatible_common(alignment, input)
            && (alignment.candidates.is_empty() || self.candidates_match_alignment(alignment))
    }

    fn context_is_compatible_common<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &LocI16DenseAlignment,
        input: &LocI16BacktraceInput<'_, S>,
    ) -> bool {
        let row_count = input.read_profile.dp_rows();
        let oriented = input.read_profile.oriented(input.orientation);
        alignment.aligned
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

    fn candidates_match_alignment(&self, alignment: &LocI16DenseAlignment) -> bool {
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
/// owners should store `LocI16BacktraceProgress` and pass the current matrix and
/// problem context to each call.
pub struct LocI16BacktraceState<'a, S: GenomeHitScoring + ?Sized> {
    alignment: &'a LocI16DenseAlignment,
    input: LocI16BacktraceInput<'a, S>,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub progress: LocI16BacktraceProgress,
}

impl<'a, S: GenomeHitScoring + ?Sized> LocI16BacktraceState<'a, S> {
    pub fn new(
        alignment: &'a LocI16DenseAlignment,
        input: LocI16BacktraceInput<'a, S>,
    ) -> Option<Self> {
        let progress = LocI16BacktraceProgress::from_alignment(alignment)?;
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

    pub fn matrix(&self) -> &LocI16DenseMatrix {
        &self.alignment.matrix
    }

    pub fn next_alignment<R: LocI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocI16NextAlignmentEvent {
        self.progress
            .next_alignment(self.alignment, self.input, minimum_score, random)
            .expect("validated Local I16 backtrace context remains compatible")
    }

    pub fn next_alignment_production<R: LocI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocI16ProductionNextAlignmentOutcome {
        self.progress
            .next_alignment_production(self.alignment, self.input, minimum_score, random)
            .expect("validated Local I16 backtrace context remains compatible")
    }
}

impl<S: GenomeHitScoring + ?Sized> Deref for LocI16BacktraceState<'_, S> {
    type Target = LocI16BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        &self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for LocI16BacktraceState<'_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.progress
    }
}

struct LocI16BacktraceRunner<'p, 'a, S: GenomeHitScoring + ?Sized> {
    progress: &'p mut LocI16BacktraceProgress,
    matrix: &'a LocI16DenseMatrix,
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

impl<S: GenomeHitScoring + ?Sized> Deref for LocI16BacktraceRunner<'_, '_, S> {
    type Target = LocI16BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for LocI16BacktraceRunner<'_, '_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> LocI16BacktraceRunner<'_, '_, S> {
    pub fn next_alignment_production<R: LocI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocI16ProductionNextAlignmentOutcome {
        self.calls = self.calls.wrapping_add(1);
        self.current_result = None;
        let outcome = self.next_alignment_core(minimum_score, random, None);
        LocI16ProductionNextAlignmentOutcome {
            returned: outcome.returned,
            result: outcome.result,
        }
    }

    pub fn next_alignment<R: LocI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocI16NextAlignmentEvent {
        let call_index = self.calls;
        self.calls = self.calls.wrapping_add(1);
        let before_cural = self.cural;
        let before_done = self.done();
        let reported_before = self.reported_cell_count();

        if before_done {
            self.current_result = None;
            return LocI16NextAlignmentEvent {
                call_index,
                returned: false,
                before_cural,
                after_cural: self.cural,
                before_done,
                after_done: true,
                reported_before,
                reported_after: reported_before,
                selections: Vec::new(),
                result: None,
            };
        }

        let mut attempts = Vec::new();
        let outcome = self.next_alignment_core(minimum_score, random, Some(&mut attempts));
        let returned = outcome.returned;
        if returned {
            self.current_result = outcome.result;
        }

        let after_cural = self.cural;
        let mut attempts = attempts.into_iter().peekable();
        let selections = (before_cural..after_cural)
            .map(|index| {
                let candidate = self.candidates[index];
                let attempt = if attempts
                    .peek()
                    .is_some_and(|attempt| attempt.candidate_index == index)
                {
                    attempts.next()
                } else {
                    None
                };
                LocI16CandidateSelectionEvent {
                    index,
                    candidate,
                    outcome: LocI16CandidateOutcome::from_fate(candidate.fate)
                        .expect("selected Local I16 candidate must have a terminal fate"),
                    attempt,
                }
            })
            .collect();

        LocI16NextAlignmentEvent {
            call_index,
            returned,
            before_cural,
            after_cural,
            before_done,
            after_done: self.done(),
            reported_before,
            reported_after: self.reported_cell_count(),
            selections,
            result: self.current_result.clone(),
        }
    }

    fn next_alignment_core<R: LocI16BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
        mut attempts: Option<&mut Vec<LocI16BacktraceAttemptEvent>>,
    ) -> LocI16NextAlignmentCoreOutcome {
        if self.done() {
            return LocI16NextAlignmentCoreOutcome {
                returned: false,
                result: None,
            };
        }

        let candidate_count = self.candidates.len();
        let domination_square = (self.matrix.row_count >> 4).max(1);
        let mut off = 0_usize;

        while self.cural < candidate_count {
            let candidate_index = self.cural;
            let candidate = self.candidates[candidate_index];
            if candidate.score < minimum_score {
                self.candidates[candidate_index].fate = LOC_I16_BT_CAND_FATE_FILTERED_SCORE;
                self.filtered_scores = self.filtered_scores.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let row = candidate.row;
            let column = candidate.column;
            if self.reset[row] && self.reported_through(row, column) {
                self.candidates[candidate_index].fate = LOC_I16_BT_CAND_FATE_FILTERED_START;
                self.filtered_starts = self.filtered_starts.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let dominated = self.completed_candidates.iter().any(|completed| {
                completed.row.abs_diff(row) <= domination_square
                    && completed.column.abs_diff(column) <= domination_square
            });
            if dominated {
                self.candidates[candidate_index].fate = LOC_I16_BT_CAND_FATE_FILTERED_DOMINATED;
                self.filtered_dominated = self.filtered_dominated.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let collect_full_state = attempts.is_some();
            let off_before = off;
            let start_reported_before =
                collect_full_state.then(|| self.reported_through(row, column));
            let random_next_u32 = random.next_u32();
            let backtrace_seed = random_next_u32.wrapping_add(1);
            self.current_result = None;
            let mut run = self.backtrace(candidate.score, row, column, random);
            random.init(backtrace_seed);
            if collect_full_state {
                if let Some(result) = &run.result {
                    off = result.raw_reference_offset;
                }
                attempts
                    .as_deref_mut()
                    .expect("full-state attempt sink remains available")
                    .push(LocI16BacktraceAttemptEvent {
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
                        post_backtrace_seed: backtrace_seed,
                        start_reported_before: start_reported_before
                            .expect("full-state start observation was collected"),
                        start_reported_after: self.reported_through(row, column),
                        branch_stack_after: self.branch_stack.len(),
                        backtrace_cells_after: self.backtrace_cells.len(),
                        result: run.result.clone(),
                    });
            }

            if run.returned {
                self.candidates[candidate_index].fate = LOC_I16_BT_CAND_FATE_SUCCEEDED;
                let completed_candidate = self.candidates[candidate_index];
                self.completed_candidates.push(completed_candidate);
                self.completed_candidate_successes += 1;
                let mut result = run
                    .result
                    .take()
                    .expect("successful Local I16 backtrace returns a result");
                if self.orientation == Orientation::ReverseComplement {
                    invert_edit_positions(&mut result.edits, result.read_extent);
                }
                self.cural += 1;
                return LocI16NextAlignmentCoreOutcome {
                    returned: true,
                    result: Some(result),
                };
            }

            self.candidates[candidate_index].fate = LOC_I16_BT_CAND_FATE_FAILED;
            let completed_candidate = self.candidates[candidate_index];
            self.completed_candidates.push(completed_candidate);
            self.completed_candidate_failures += 1;
            self.cural += 1;
        }

        LocI16NextAlignmentCoreOutcome {
            returned: false,
            result: None,
        }
    }

    fn backtrace<R: LocI16BacktraceRandomSource + ?Sized>(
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
        let mut score = LocI16BacktraceScore::default();
        let mut gaps = 0_usize;
        let mut read_gaps = 0_usize;
        let mut reference_gaps = 0_usize;
        let trim_end = row_count - row - 1;
        let trim_begin;
        let mut cell_type = LocI16BacktraceCellType::H;
        let mut edits = Vec::new();
        let mut nbts = 0_usize;

        loop {
            self.metrics.backtrace_cells = self.metrics.backtrace_cells.wrapping_add(1);
            nbts = nbts.wrapping_add(1);
            let analysis_read = oriented.read[self.read_profile.rdi + row];
            let reference_mask = self.reference_masks[column];
            let analysis_quality = oriented.qualities[row];

            if !self.reset[row] {
                let column_count = self.matrix.column_count;
                self.masks[row].resize(column_count, 0);
                self.masks[row].fill(0);
                self.reset[row] = true;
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
                    LocI16BacktraceCellType::E => {
                        let current_score = self.e_score(row, column);
                        let h_left = self.h_score(row, column - 1);
                        let e_left = self.e_score(row, column - 1);
                        let mut mask = 0_u8;
                        if h_left > LOC_I16_SCORE_FLOOR
                            && h_left - self.scoring.read_gap_open() == current_score
                        {
                            mask |= 1 << 0;
                        }
                        if e_left > LOC_I16_SCORE_FLOOR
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
                    LocI16BacktraceCellType::F => {
                        let h_up = self.h_score(row - 1, column);
                        let f_up = self.f_score(row - 1, column);
                        let current_score = self.f_score(row, column);
                        let mut mask = 0_u8;
                        if h_up > LOC_I16_SCORE_FLOOR
                            && h_up - self.scoring.reference_gap_open() == current_score
                        {
                            mask |= 1 << 0;
                        }
                        if f_up > LOC_I16_SCORE_FLOOR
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
                    LocI16BacktraceCellType::H => {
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
                            if h_up > LOC_I16_SCORE_FLOOR
                                && current_score == h_up - self.scoring.reference_gap_open()
                            {
                                mask |= 1 << 0;
                            }
                            if h_left > LOC_I16_SCORE_FLOOR
                                && current_score == h_left - self.scoring.read_gap_open()
                            {
                                mask |= 1 << 1;
                            }
                            if f_up > LOC_I16_SCORE_FLOOR
                                && current_score == f_up - self.scoring.reference_gap_extend()
                            {
                                mask |= 1 << 2;
                            }
                            if e_left > LOC_I16_SCORE_FLOOR
                                && current_score == e_left - self.scoring.read_gap_extend()
                            {
                                mask |= 1 << 3;
                            }
                        }
                        if h_up_left > LOC_I16_SCORE_FLOOR
                            && current_score == h_up_left + diagonal_score
                        {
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
                self.branch_stack.push(LocI16BacktraceFrame {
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
                    cell_type = LocI16BacktraceCellType::H;
                    if matched != 1 {
                        edits.push(LocI16BacktraceEdit {
                            edit_type: LocI16BacktraceEditType::Mismatch,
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
                    edits.push(LocI16BacktraceEdit {
                        edit_type: LocI16BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = LocI16BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.reference_gap_open());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReferenceGapExtend => {
                    edits.push(LocI16BacktraceEdit {
                        edit_type: LocI16BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = LocI16BacktraceCellType::F;
                    score.score = score
                        .score
                        .wrapping_sub(self.scoring.reference_gap_extend());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReadGapOpen => {
                    edits.push(LocI16BacktraceEdit {
                        edit_type: LocI16BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = LocI16BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.read_gap_open());
                    gaps += 1;
                    read_gaps += 1;
                }
                Transition::ReadGapExtend => {
                    edits.push(LocI16BacktraceEdit {
                        edit_type: LocI16BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = LocI16BacktraceCellType::E;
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
            edits.push(LocI16BacktraceEdit {
                edit_type: LocI16BacktraceEditType::Mismatch,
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

        let result = LocI16BacktraceResult {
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
        local_score_from_word(self.matrix.e(row, column))
    }

    fn f_score(&self, row: usize, column: usize) -> i64 {
        local_score_from_word(self.matrix.f(row, column))
    }

    fn h_score(&self, row: usize, column: usize) -> i64 {
        local_score_from_word(self.matrix.h(row, column))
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
    result: Option<LocI16BacktraceResult>,
}

struct LocI16NextAlignmentCoreOutcome {
    returned: bool,
    result: Option<LocI16BacktraceResult>,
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

fn invert_edit_positions(edits: &mut [LocI16BacktraceEdit], read_extent: usize) {
    edits.reverse();
    for edit in edits {
        edit.position = if edit.edit_type == LocI16BacktraceEditType::ReadGap
            || edit.edit_type == LocI16BacktraceEditType::Splice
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
    use super::*;

    use crate::bowtie2_dp::DpReadProfileInput;

    #[derive(Clone, Copy)]
    struct FillOnlyTestScoring;

    impl GenomeHitScoring for FillOnlyTestScoring {
        fn score(&self, read_base: u8, reference_mask: u8, _phred_quality: u8) -> i64 {
            if read_base <= 3 && reference_mask & (1_u8 << read_base) != 0 {
                2
            } else {
                -4
            }
        }

        fn soft_clip_penalty(&self, _ascii_quality: u8) -> i64 {
            2
        }

        fn match_bonus(&self) -> i64 {
            2
        }

        fn read_gap_open(&self) -> i64 {
            5
        }

        fn read_gap_extend(&self) -> i64 {
            3
        }

        fn reference_gap_open(&self) -> i64 {
            5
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

    fn fill_only_fixture() -> (
        DpReadProfile<'static>,
        &'static [u8],
        LocalSseI16QueryProfileData,
    ) {
        const FORWARD_READ: &[u8] = &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        const REVERSE_READ: &[u8] = &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        const QUALITIES: &[u8] = b"IIIIIIIIIIIIIIII";
        const REFERENCE_MASKS: &[u8] = &[1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];

        let read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            FORWARD_READ,
            REVERSE_READ,
            QUALITIES,
            QUALITIES,
            0,
            FORWARD_READ.len(),
            FORWARD_READ.len() as i32,
        ));
        let profile = build_local_sse_i16_query_profile_data(
            read_profile,
            Orientation::Forward,
            &FillOnlyTestScoring,
        )
        .expect("Local/I16 profile builds");
        (read_profile, REFERENCE_MASKS, profile)
    }

    fn move_api_alignment(candidates: Vec<LocI16Candidate>) -> LocI16DenseAlignment {
        let mut words = SimdStorage::new();
        words.resize_no_copy(LOC_I16_PROFILE_SLACK_VECTORS);
        LocI16DenseAlignment {
            profile: Some(LocalSseI16QueryProfileData {
                n128s: LOC_I16_PROFILE_SLACK_VECTORS,
                qprof_stride: 2,
                gbar_stride: 2,
                max_pen: 0,
                max_bonus: 0,
                last_iter: 0,
                last_word: 0,
                bias: 0,
                seglen: 0,
                words,
            }),
            matrix: LocI16DenseMatrix::new(3, 5).expect("matrix shape is valid"),
            metrics: LocI16DenseMetrics::default(),
            flag: 0,
            best_score: 42,
            aligned: true,
            sse16_succeeded: true,
            column_stop: 5,
            last_solution_column: 4,
            candidates,
            masks_initialized: true,
            minimum_h_cells: 0,
        }
    }

    #[test]
    fn dense_matrix_reinitialize_retains_capacity_without_clearing_active_vectors() {
        let mut matrix = LocI16DenseMatrix::new(17, 31).expect("matrix shape is valid");
        let allocation = matrix.allocation_address();
        let capacity = matrix.allocation_capacity();
        assert_eq!(allocation & 0xf, 0);
        matrix
            .vectors
            .write_i16(0, [123; LOC_I16_WORDS_PER_REGISTER]);

        matrix
            .reinitialize(8, 3)
            .expect("smaller matrix shape remains valid");
        assert_eq!(matrix.allocation_address(), allocation);
        assert_eq!(matrix.allocation_capacity(), capacity);

        matrix
            .reinitialize(17, 20)
            .expect("warm-grown matrix shape remains valid");

        assert_eq!(matrix.allocation_address(), allocation);
        assert_eq!(matrix.allocation_capacity(), capacity);
        assert_eq!(
            matrix.vectors.get_i16(0),
            Some(&[123; LOC_I16_WORDS_PER_REGISTER])
        );

        matrix
            .reinitialize(17, 50)
            .expect("over-capacity matrix shape remains valid");
        assert_ne!(matrix.allocation_address(), allocation);
        assert_eq!(matrix.allocation_address() & 0xf, 0);
        assert_eq!(matrix.allocation_capacity(), capacity * 2 + 1);
        assert!(!matrix.vectors.is_initialized(0));
    }

    #[test]
    fn query_profile_storage_is_aligned_and_matches_resize_no_copy_lifecycle() {
        const SHORT_READ: &[u8] = &[0; 8];
        const SHORT_QUALITIES: &[u8] = &[b'I'; 8];
        const LONG_READ: &[u8] = &[0; 56];
        const LONG_QUALITIES: &[u8] = &[b'I'; 56];

        let (read_profile, _, mut profile) = fill_only_fixture();
        let allocation = profile.words.as_ptr();
        let capacity = profile.words.capacity();
        assert_eq!((allocation as usize) & 0xf, 0);
        assert_eq!(capacity, 128);
        profile
            .words
            .write_i16(profile.n128s - 1, [123; LOC_I16_WORDS_PER_REGISTER]);

        let short_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            SHORT_READ,
            SHORT_READ,
            SHORT_QUALITIES,
            SHORT_QUALITIES,
            0,
            SHORT_READ.len(),
            SHORT_READ.len() as i32,
        ));
        rebuild_local_sse_i16_query_profile_data(
            &mut profile,
            short_profile,
            Orientation::Forward,
            &FillOnlyTestScoring,
        )
        .expect("short Local/I16 profile rebuilds");
        assert_eq!(profile.words.as_ptr(), allocation);
        assert_eq!(profile.words.capacity(), capacity);

        rebuild_local_sse_i16_query_profile_data(
            &mut profile,
            read_profile,
            Orientation::Forward,
            &FillOnlyTestScoring,
        )
        .expect("warm-grown Local/I16 profile rebuilds");
        assert_eq!(profile.words.as_ptr(), allocation);
        assert_eq!(profile.words.capacity(), capacity);
        assert_eq!(
            profile.words.get_i16(profile.n128s - 1),
            Some(&[123; LOC_I16_WORDS_PER_REGISTER])
        );

        let long_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            LONG_READ,
            LONG_READ,
            LONG_QUALITIES,
            LONG_QUALITIES,
            0,
            LONG_READ.len(),
            LONG_READ.len() as i32,
        ));
        rebuild_local_sse_i16_query_profile_data(
            &mut profile,
            long_profile,
            Orientation::Forward,
            &FillOnlyTestScoring,
        )
        .expect("over-capacity Local/I16 profile rebuilds");
        assert_ne!(profile.words.as_ptr(), allocation);
        assert_eq!((profile.words.as_ptr() as usize) & 0xf, 0);
        assert_eq!(profile.words.capacity(), capacity * 2 + 1);
        assert!(!profile.words.is_initialized(83));
        assert_eq!(
            profile.initialized_profile_words().len(),
            70 * LOC_I16_WORDS_PER_REGISTER
        );
    }

    #[test]
    fn fill_only_prepass_reuses_profile_and_matrix_without_gathering_candidates() {
        let (read_profile, reference_masks, profile) = fill_only_fixture();
        let input = LocI16DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            reference_masks,
            16,
            8,
            read_profile.dp_rows() + 1,
        );
        let profile_allocation = profile.words.as_ptr();
        let mut matrix = LocI16DenseMatrix::new(32, 64).expect("oversized matrix is valid");
        let matrix_allocation = matrix.allocation_address();
        let matrix_capacity = matrix.allocation_capacity();

        let fill_only = align_local_sse_i16_fill_only_with_profile_production(
            input,
            &FillOnlyTestScoring,
            &profile,
            &mut matrix,
        )
        .expect("fill-only Local/I16 prepass succeeds");

        assert_eq!(profile.words.as_ptr(), profile_allocation);
        assert_eq!(matrix.allocation_address(), matrix_allocation);
        assert_eq!(matrix.allocation_capacity(), matrix_capacity);
        assert_eq!(matrix.row_count, read_profile.dp_rows());
        assert_eq!(matrix.column_count, reference_masks.len());
        assert_eq!(fill_only.flag, 0);
        assert_eq!(fill_only.metrics.dp, 1);
        assert_eq!(fill_only.metrics.dp_succeeded, 1);
        assert_eq!(fill_only.metrics.gathered_solutions, 0);

        let full = align_local_sse_i16_dense_non_checkpoint_with_profile(
            input,
            &FillOnlyTestScoring,
            &profile,
        )
        .expect("full Local/I16 dense path succeeds");
        assert!(!full.candidates.is_empty());
        assert!(full.metrics.gathered_solutions > 0);
        assert_eq!(fill_only.flag, full.flag);
        assert_eq!(fill_only.best_score, full.best_score);
        assert_eq!(fill_only.column_stop, full.column_stop);
        assert_eq!(fill_only.last_solution_column, full.last_solution_column);
        assert_eq!(fill_only.metrics.dp, full.metrics.dp);
        assert_eq!(fill_only.metrics.dp_saturated, full.metrics.dp_saturated);
        assert_eq!(fill_only.metrics.dp_failed, full.metrics.dp_failed);
        assert_eq!(fill_only.metrics.dp_succeeded, full.metrics.dp_succeeded);
        assert_eq!(fill_only.metrics.columns, full.metrics.columns);
        assert_eq!(fill_only.metrics.cells, full.metrics.cells);
        assert_eq!(fill_only.metrics.inner, full.metrics.inner);
        assert_eq!(fill_only.metrics.lazy_f_fixups, full.metrics.lazy_f_fixups);
        assert_eq!(matrix.logical_efh_words(), full.matrix.logical_efh_words());
    }

    #[test]
    fn production_dense_fill_reuses_caller_candidate_allocation() {
        let (read_profile, reference_masks, profile) = fill_only_fixture();
        let input = LocI16DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            reference_masks,
            8,
            16,
            read_profile.dp_rows() + 1,
        );
        let expected = align_local_sse_i16_dense_non_checkpoint_with_profile(
            input,
            &FillOnlyTestScoring,
            &profile,
        )
        .expect("legacy Local/I16 fill")
        .candidates;
        let candidates = Vec::with_capacity(128);
        let address = candidates.as_ptr();
        let capacity = candidates.capacity();
        let mut alignment = None;

        reinitialize_local_sse_i16_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            &FillOnlyTestScoring,
            &profile,
            &mut alignment,
            candidates,
        )
        .expect("production Local/I16 fill");
        let actual = &alignment.expect("production alignment").candidates;
        assert_eq!(actual, &expected);
        assert_eq!(actual.as_ptr(), address);
        assert_eq!(actual.capacity(), capacity);
    }

    #[test]
    fn production_progress_takes_canonical_candidate_allocation() {
        let expected = [
            LocI16Candidate {
                row: 2,
                column: 4,
                score: 42,
                fate: 0,
            },
            LocI16Candidate {
                row: 1,
                column: 3,
                score: 37,
                fate: 0,
            },
        ];
        let mut candidates = Vec::with_capacity(17);
        candidates.extend(expected);
        let address = candidates.as_ptr();
        let capacity = candidates.capacity();
        let mut alignment = move_api_alignment(candidates);

        let progress = LocI16BacktraceProgress::from_alignment_production(&mut alignment)
            .expect("valid production alignment moves candidates into progress");

        assert!(alignment.candidates.is_empty());
        assert_eq!(progress.candidates, expected);
        assert_eq!(progress.candidates.as_ptr(), address);
        assert_eq!(progress.candidates.capacity(), capacity);
    }

    #[test]
    fn production_progress_reinitialize_retains_backtrace_allocations() {
        let mut initial_candidates = Vec::with_capacity(11);
        initial_candidates.push(LocI16Candidate {
            row: 2,
            column: 4,
            score: 42,
            fate: 0,
        });
        let mut initial_alignment = move_api_alignment(initial_candidates);
        let mut progress =
            LocI16BacktraceProgress::from_alignment_production(&mut initial_alignment)
                .expect("valid initial production progress");

        for (row, masks) in progress.masks.iter_mut().enumerate() {
            masks.reserve(23 + row);
            masks.resize(5, REPORTED_THROUGH_BIT);
        }
        progress.reset.fill(true);
        progress.branch_stack.reserve(13);
        progress.branch_stack.push(LocI16BacktraceFrame {
            edit_count: 1,
            ambiguous_edit_count: 2,
            cell_count: 3,
            row: 2,
            column: 4,
            gaps: 5,
            read_gaps: 6,
            reference_gaps: 7,
            score: LocI16BacktraceScore {
                score: 42,
                gaps: 5,
                ns: 1,
            },
            cell_type: LocI16BacktraceCellType::H,
        });
        progress.backtrace_cells.reserve(17);
        progress.backtrace_cells.push((2, 4));
        progress.completed_candidates.reserve(19);
        progress.completed_candidates.push(progress.candidates[0]);
        progress.completed_candidate_successes = 1;
        progress.completed_candidate_failures = 2;
        progress.cural = 1;
        progress.filtered_starts = 3;
        progress.filtered_scores = 4;
        progress.filtered_dominated = 5;
        progress.current_result = Some(LocI16BacktraceResult {
            score: 42,
            gaps: 0,
            ns: 0,
            raw_reference_offset: 0,
            reference_id: 0,
            reference_offset: 0,
            total_reference_len: 5,
            orientation: Orientation::Forward,
            read_len: 3,
            read_extent: 3,
            reference_extent: 3,
            trim5_soft: 0,
            trim3_soft: 0,
            trim5_hard: 0,
            trim3_hard: 0,
            reference_ns: 0,
            edits: Vec::new(),
        });
        progress.metrics = LocI16BacktraceMetrics {
            backtraces: 6,
            backtrace_cells: 7,
            backtrace_successes: 8,
            backtrace_failures: 9,
            core_rejections: 10,
            n_rejections: 11,
        };
        progress.calls = 12;

        let masks_address = progress.masks.as_ptr();
        let masks_capacity = progress.masks.capacity();
        let mask_allocations: Vec<_> = progress
            .masks
            .iter()
            .map(|masks| (masks.as_ptr(), masks.capacity()))
            .collect();
        let reset_address = progress.reset.as_ptr();
        let reset_capacity = progress.reset.capacity();
        let branch_stack_address = progress.branch_stack.as_ptr();
        let branch_stack_capacity = progress.branch_stack.capacity();
        let backtrace_cells_address = progress.backtrace_cells.as_ptr();
        let backtrace_cells_capacity = progress.backtrace_cells.capacity();
        let completed_candidates_address = progress.completed_candidates.as_ptr();
        let completed_candidates_capacity = progress.completed_candidates.capacity();

        let expected = [
            LocI16Candidate {
                row: 1,
                column: 3,
                score: 37,
                fate: 0,
            },
            LocI16Candidate {
                row: 2,
                column: 4,
                score: 35,
                fate: 0,
            },
        ];
        let mut candidates = Vec::with_capacity(29);
        candidates.extend(expected);
        let candidates_address = candidates.as_ptr();
        let candidates_capacity = candidates.capacity();
        let mut alignment = move_api_alignment(candidates);

        let progress = LocI16BacktraceProgress::from_alignment_production_reusing(
            &mut alignment,
            Some(progress),
        )
        .expect("valid production alignment reuses progress");

        assert!(alignment.candidates.is_empty());
        assert_eq!(progress.candidates, expected);
        assert_eq!(progress.candidates.as_ptr(), candidates_address);
        assert_eq!(progress.candidates.capacity(), candidates_capacity);
        assert_eq!(progress.masks.as_ptr(), masks_address);
        assert_eq!(progress.masks.capacity(), masks_capacity);
        assert_eq!(progress.masks.len(), 3);
        for (masks, (address, capacity)) in progress.masks.iter().zip(mask_allocations) {
            assert!(masks.is_empty());
            assert_eq!(masks.as_ptr(), address);
            assert_eq!(masks.capacity(), capacity);
        }
        assert_eq!(progress.reset.as_ptr(), reset_address);
        assert_eq!(progress.reset.capacity(), reset_capacity);
        assert_eq!(progress.reset, [false; 3]);
        assert_eq!(progress.branch_stack.as_ptr(), branch_stack_address);
        assert_eq!(progress.branch_stack.capacity(), branch_stack_capacity);
        assert!(progress.branch_stack.is_empty());
        assert_eq!(progress.backtrace_cells.as_ptr(), backtrace_cells_address);
        assert_eq!(
            progress.backtrace_cells.capacity(),
            backtrace_cells_capacity
        );
        assert!(progress.backtrace_cells.is_empty());
        assert_eq!(
            progress.completed_candidates.as_ptr(),
            completed_candidates_address
        );
        assert_eq!(
            progress.completed_candidates.capacity(),
            completed_candidates_capacity
        );
        assert!(progress.completed_candidates.is_empty());
        assert_eq!(progress.completed_candidate_successes, 0);
        assert_eq!(progress.completed_candidate_failures, 0);
        assert_eq!(progress.cural, 0);
        assert_eq!(progress.filtered_starts, 0);
        assert_eq!(progress.filtered_scores, 0);
        assert_eq!(progress.filtered_dominated, 0);
        assert!(progress.current_result.is_none());
        assert_eq!(progress.metrics, LocI16BacktraceMetrics::default());
        assert_eq!(progress.calls, 0);
    }

    #[test]
    fn legacy_progress_keeps_alignment_candidate_owner() {
        let mut candidates = Vec::with_capacity(17);
        candidates.push(LocI16Candidate {
            row: 2,
            column: 4,
            score: 42,
            fate: 0,
        });
        let alignment = move_api_alignment(candidates);
        let address = alignment.candidates.as_ptr();
        let capacity = alignment.candidates.capacity();

        let progress = LocI16BacktraceProgress::from_alignment(&alignment)
            .expect("valid legacy alignment clones candidates into progress");

        assert_eq!(alignment.candidates.as_ptr(), address);
        assert_eq!(alignment.candidates.capacity(), capacity);
        assert_eq!(alignment.candidates.len(), 1);
        assert_ne!(progress.candidates.as_ptr(), address);
        assert_eq!(progress.candidates, alignment.candidates);
    }
}
