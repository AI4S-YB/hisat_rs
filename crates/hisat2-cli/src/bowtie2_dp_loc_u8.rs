use std::ops::{Deref, DerefMut};

use crate::bowtie2_dp::{DpQueryProfileMode, DpReadProfile, DpRect};
use crate::genome_hit::{GenomeHitScoring, GenomeIndex, Orientation};
use hisat2_cli::bowtie2_dp_simd_storage::SimdStorage;

pub const LOC_U8_ALPHA_SIZE: usize = 5;
pub const LOC_U8_WORDS_PER_REGISTER: usize = 16;

const LOC_U8_PROFILE_SLACK_VECTORS: usize = 64;
const LOC_U8_INTERLEAVED_VECTORS: usize = 2;
const LOC_U8_BYTES_PER_VECTOR: usize = 16;

/// Exact byte layout and metadata produced by
/// `SwAligner::buildQueryProfileLocalSseU8`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalSseU8QueryProfileData {
    pub n128s: usize,
    pub qprof_stride: usize,
    pub gbar_stride: usize,
    pub max_pen: usize,
    pub max_bonus: usize,
    pub last_iter: usize,
    pub last_word: usize,
    pub bias: i32,
    seglen: usize,
    vectors: SimdStorage,
}

impl LocalSseU8QueryProfileData {
    pub const fn seglen(&self) -> usize {
        self.seglen
    }

    pub fn query_profile_vector(
        &self,
        reference_character: usize,
        segment: usize,
    ) -> Option<&[u8]> {
        self.interleaved_vector(reference_character, segment, 0)
    }

    pub fn gap_barrier_vector(&self, reference_character: usize, segment: usize) -> Option<&[u8]> {
        self.interleaved_vector(reference_character, segment, 1)
    }

    pub fn initialized_prefix_bytes(&self) -> &[u8] {
        let initialized_vectors = self.n128s - LOC_U8_PROFILE_SLACK_VECTORS;
        let vectors = self
            .vectors
            .u8_range(0, initialized_vectors)
            .expect("Local/U8 query profile prefix must be initialized");
        unsafe {
            std::slice::from_raw_parts(
                vectors.as_ptr().cast(),
                initialized_vectors * LOC_U8_BYTES_PER_VECTOR,
            )
        }
    }

    fn raw_vector(&self, vector_index: usize) -> Option<LocU8Vector> {
        self.vectors.get_u8(vector_index).copied()
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, vector_index: usize) -> Option<core::arch::x86_64::__m128i> {
        self.vectors.load_m128i(vector_index)
    }

    fn interleaved_vector(
        &self,
        reference_character: usize,
        segment: usize,
        vector: usize,
    ) -> Option<&[u8]> {
        if reference_character >= LOC_U8_ALPHA_SIZE
            || segment >= self.seglen
            || vector >= LOC_U8_INTERLEAVED_VECTORS
        {
            return None;
        }
        let vector_index = reference_character
            .checked_mul(self.seglen)?
            .checked_mul(LOC_U8_INTERLEAVED_VECTORS)?
            .checked_add(segment.checked_mul(LOC_U8_INTERLEAVED_VECTORS)?)?
            .checked_add(vector)?;
        self.vectors
            .get_u8(vector_index)
            .map(|vector| vector.as_slice())
    }

    #[cfg(test)]
    fn allocation_address(&self) -> usize {
        self.vectors.as_ptr() as usize
    }

    #[cfg(test)]
    fn allocation_capacity(&self) -> usize {
        self.vectors.capacity()
    }
}

/// Mechanical port of `aligner_swsse_loc_u8.cpp:76-160` at authority commit
/// `99583d7536b9ee017ac07de8834017a3bf99a2fe`.
pub fn build_local_sse_u8_query_profile_data<S: GenomeHitScoring + ?Sized>(
    read_profile: DpReadProfile<'_>,
    orientation: Orientation,
    scoring: &S,
) -> Option<LocalSseU8QueryProfileData> {
    let oriented = read_profile.query_profile_slices(orientation, DpQueryProfileMode::Local)?;
    if oriented.read.len() != oriented.qualities.len() {
        return None;
    }

    let len = oriented.read.len();
    let seglen = len
        .checked_add(LOC_U8_WORDS_PER_REGISTER - 1)?
        .checked_div(LOC_U8_WORDS_PER_REGISTER)?;
    let profile_vectors = seglen
        .checked_mul(LOC_U8_ALPHA_SIZE)?
        .checked_mul(LOC_U8_INTERLEAVED_VECTORS)?;
    let n128s = LOC_U8_PROFILE_SLACK_VECTORS.checked_add(profile_vectors)?;
    let mut vectors = SimdStorage::new();
    vectors.resize_no_copy(n128s);
    let mut data = LocalSseU8QueryProfileData {
        n128s,
        qprof_stride: 2,
        gbar_stride: 2,
        max_pen: 0,
        max_bonus: 0,
        last_iter: 0,
        last_word: 0,
        bias: 0,
        seglen,
        vectors,
    };

    populate_local_sse_u8_query_profile_data(
        &mut data,
        oriented.read,
        oriented.qualities,
        scoring,
    )?;
    Some(data)
}

/// Rebuild pristine `SSEData::profbuf_` after `SwAligner::initRead` reset only
/// its built flag. `EList_m128i::resizeNoCopy` retains the existing allocation
/// when the new profile fits and discards it on over-capacity growth.
pub(crate) fn rebuild_local_sse_u8_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut LocalSseU8QueryProfileData,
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
        .checked_add(LOC_U8_WORDS_PER_REGISTER - 1)?
        .checked_div(LOC_U8_WORDS_PER_REGISTER)?;
    let profile_vectors = seglen
        .checked_mul(LOC_U8_ALPHA_SIZE)?
        .checked_mul(LOC_U8_INTERLEAVED_VECTORS)?;
    let n128s = LOC_U8_PROFILE_SLACK_VECTORS.checked_add(profile_vectors)?;
    data.n128s = n128s;
    data.qprof_stride = 2;
    data.gbar_stride = 2;
    data.max_pen = 0;
    data.max_bonus = 0;
    data.last_iter = 0;
    data.last_word = 0;
    data.bias = 0;
    data.seglen = seglen;
    data.vectors.resize_no_copy(n128s);
    populate_local_sse_u8_query_profile_data(data, oriented.read, oriented.qualities, scoring)
}

fn populate_local_sse_u8_query_profile_data<S: GenomeHitScoring + ?Sized>(
    data: &mut LocalSseU8QueryProfileData,
    read: &[u8],
    qualities: &[u8],
    scoring: &S,
) -> Option<()> {
    let len = read.len();
    for reference_character in 0..LOC_U8_ALPHA_SIZE {
        for index in 0..len {
            let read_character = *read.get(index)?;
            let read_quality = qualities.get(index)?.checked_sub(33)?;
            let score =
                scoring.score(read_character, 1_u8 << reference_character, read_quality) as i32;
            if score < 0 && score < data.bias {
                data.bias = score;
            }
        }
    }
    data.bias = data.bias.wrapping_neg();

    let gap_barrier_length = scoring.gap_barrier() as usize;
    for reference_character in 0..LOC_U8_ALPHA_SIZE {
        for segment in 0..data.seglen {
            let vector_index = reference_character
                .checked_mul(data.seglen)?
                .checked_mul(LOC_U8_INTERLEAVED_VECTORS)?
                .checked_add(segment.checked_mul(LOC_U8_INTERLEAVED_VECTORS)?)?;
            let mut query_profile = [0; LOC_U8_WORDS_PER_REGISTER];
            let mut gap_barrier = [0; LOC_U8_WORDS_PER_REGISTER];
            let mut read_index = segment;

            for lane in 0..LOC_U8_WORDS_PER_REGISTER {
                let mut score = 0_i32;
                if read_index < len {
                    let read_character = read[read_index];
                    let read_quality = qualities[read_index].checked_sub(33)?;
                    score = scoring.score(read_character, 1_u8 << reference_character, read_quality)
                        as i32;
                    let read_index_from_end = len - read_index - 1;
                    if read_index < gap_barrier_length || read_index_from_end < gap_barrier_length {
                        gap_barrier[lane] = u8::MAX;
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
                query_profile[lane] = score.wrapping_add(data.bias) as u8;
                read_index = read_index.wrapping_add(data.seglen);
            }
            data.vectors.write_u8(vector_index, query_profile);
            data.vectors.write_u8(vector_index + 1, gap_barrier);
        }
    }
    Some(())
}

const LOC_U8_ROW_STRIDE: usize = 4;
const LOC_U8_MATRIX_E: usize = 0;
const LOC_U8_MATRIX_F: usize = 1;
const LOC_U8_MATRIX_H: usize = 2;
const LOC_U8_MATRIX_TMP: usize = 3;

const FIRST_SET_5: [i8; 32] = [
    -1, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
];

type LocU8Vector = [u8; LOC_U8_WORDS_PER_REGISTER];

#[derive(Clone, Copy, Debug)]
pub struct LocU8DenseAlignInput<'a> {
    pub read_profile: DpReadProfile<'a>,
    pub orientation: Orientation,
    pub reference_masks: &'a [u8],
    pub right_guard_mask: u8,
    pub minimum_score: i64,
    pub monotone: bool,
    pub enable8: bool,
    pub checkpoint_min_len: usize,
}

impl<'a> LocU8DenseAlignInput<'a> {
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
            enable8: true,
            checkpoint_min_len,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8DenseMatrix {
    pub row_count: usize,
    pub column_count: usize,
    pub vector_rows: usize,
    pub words_per_vector: usize,
    pub column_stride: usize,
    pub row_stride: usize,
    vectors: SimdStorage,
}

impl LocU8DenseMatrix {
    fn new(row_count: usize, column_count: usize) -> Option<Self> {
        let mut matrix = Self {
            row_count: 0,
            column_count: 0,
            vector_rows: 0,
            words_per_vector: LOC_U8_WORDS_PER_REGISTER,
            column_stride: 0,
            row_stride: LOC_U8_ROW_STRIDE,
            vectors: SimdStorage::new(),
        };
        matrix.reinitialize(row_count, column_count)?;
        Some(matrix)
    }

    /// `SSEMatrix::init`: update the active shape while retaining `matbuf_`
    /// capacity. Existing active vectors are deliberately not cleared.
    fn reinitialize(&mut self, row_count: usize, column_count: usize) -> Option<()> {
        let vector_rows = row_count.div_ceil(LOC_U8_WORDS_PER_REGISTER);
        let column_stride = vector_rows.checked_mul(LOC_U8_ROW_STRIDE)?;
        let vector_count = column_count.checked_add(1)?.checked_mul(column_stride)?;
        self.row_count = row_count;
        self.column_count = column_count;
        self.vector_rows = vector_rows;
        self.words_per_vector = LOC_U8_WORDS_PER_REGISTER;
        self.column_stride = column_stride;
        self.row_stride = LOC_U8_ROW_STRIDE;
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
        self.vector_index(vector_row, column, LOC_U8_MATRIX_E)
    }

    fn f_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, LOC_U8_MATRIX_F)
    }

    fn h_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, LOC_U8_MATRIX_H)
    }

    fn tmp_vector_index(&self, vector_row: usize, column: usize) -> usize {
        self.vector_index(vector_row, column, LOC_U8_MATRIX_TMP)
    }

    fn load_vector(&self, index: usize) -> LocU8Vector {
        *self
            .vectors
            .get_u8(index)
            .expect("Local/U8 dense vector read before initialization")
    }

    fn store_vector(&mut self, index: usize, vector: LocU8Vector) {
        self.vectors.write_u8(index, vector);
    }

    #[cfg(target_arch = "x86_64")]
    fn load_m128i(&self, index: usize) -> core::arch::x86_64::__m128i {
        self.vectors
            .load_m128i(index)
            .expect("Local/U8 dense vector read before initialization")
    }

    #[cfg(target_arch = "x86_64")]
    fn store_m128i(&mut self, index: usize, vector: core::arch::x86_64::__m128i) {
        self.vectors.store_m128i(index, vector);
    }

    fn element(&self, row: usize, column: usize, matrix: usize) -> u8 {
        let lane = row / self.vector_rows;
        let vector_row = row % self.vector_rows;
        self.vectors
            .get_u8(self.vector_index(vector_row, column, matrix))
            .expect("Local/U8 dense element read before initialization")[lane]
    }

    fn snapshot_element(&self, row: usize, column: usize, matrix: usize) -> u8 {
        let lane = row / self.vector_rows;
        let vector_row = row % self.vector_rows;
        self.vectors
            .get_u8(self.vector_index(vector_row, column, matrix))
            .map_or(0, |vector| vector[lane])
    }

    pub fn e(&self, row: usize, column: usize) -> u8 {
        self.element(row, column, LOC_U8_MATRIX_E)
    }

    pub fn f(&self, row: usize, column: usize) -> u8 {
        self.element(row, column, LOC_U8_MATRIX_F)
    }

    pub fn h(&self, row: usize, column: usize) -> u8 {
        self.element(row, column, LOC_U8_MATRIX_H)
    }

    pub fn logical_efh_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.row_count * self.column_count * 3);
        for row in 0..self.row_count {
            for column in 0..self.column_count {
                bytes.push(self.snapshot_element(row, column, LOC_U8_MATRIX_E));
                bytes.push(self.snapshot_element(row, column, LOC_U8_MATRIX_F));
                bytes.push(self.snapshot_element(row, column, LOC_U8_MATRIX_H));
            }
        }
        bytes
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocU8DenseMetrics {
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

pub type LocU8Candidate = hisat2_cli::bowtie2_dp_candidate::DpBtCandidate;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8DenseAlignment {
    pub profile: LocalSseU8QueryProfileData,
    pub matrix: LocU8DenseMatrix,
    pub metrics: LocU8DenseMetrics,
    pub flag: i32,
    pub best_score: i64,
    pub aligned: bool,
    pub sse8_succeeded: bool,
    pub i16_fallback_required: bool,
    pub column_stop: usize,
    pub last_solution_column: usize,
    pub candidates: Vec<LocU8Candidate>,
    pub masks_initialized: bool,
    pub zero_h_cells: usize,
}

#[derive(Debug)]
struct LocU8DenseFillOutcome {
    profile: LocalSseU8QueryProfileData,
    metrics: LocU8DenseMetrics,
    flag: i32,
    best_score: i64,
    sse8_succeeded: bool,
    i16_fallback_required: bool,
    column_stop: usize,
    last_solution_column: usize,
    candidates: Vec<LocU8Candidate>,
    masks_initialized: bool,
    zero_h_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocU8DenseFillMode {
    Production,
    FullState,
}

impl LocU8DenseFillOutcome {
    fn into_alignment(self, matrix: LocU8DenseMatrix) -> LocU8DenseAlignment {
        LocU8DenseAlignment {
            profile: self.profile,
            matrix,
            metrics: self.metrics,
            flag: self.flag,
            best_score: self.best_score,
            aligned: !self.candidates.is_empty(),
            sse8_succeeded: self.sse8_succeeded,
            i16_fallback_required: self.i16_fallback_required,
            column_stop: self.column_stop,
            last_solution_column: self.last_solution_column,
            candidates: self.candidates,
            masks_initialized: self.masks_initialized,
            zero_h_cells: self.zero_h_cells,
        }
    }

    fn replace_alignment(self, alignment: &mut LocU8DenseAlignment) {
        alignment.profile = self.profile;
        alignment.metrics = self.metrics;
        alignment.flag = self.flag;
        alignment.best_score = self.best_score;
        alignment.aligned = !self.candidates.is_empty();
        alignment.sse8_succeeded = self.sse8_succeeded;
        alignment.i16_fallback_required = self.i16_fallback_required;
        alignment.column_stop = self.column_stop;
        alignment.last_solution_column = self.last_solution_column;
        alignment.candidates = self.candidates;
        alignment.masks_initialized = self.masks_initialized;
        alignment.zero_h_cells = self.zero_h_cells;
    }
}

/// Mechanical production closure for `aligner_sw.cpp:545-585,657-700`,
/// `aligner_swsse_loc_u8.cpp:973-1417`, and the gather at lines 1471-1590.
pub fn align_local_sse_u8_dense_non_checkpoint<S: GenomeHitScoring + ?Sized>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
) -> Option<LocU8DenseAlignment> {
    if !local_sse_u8_dense_non_checkpoint_selected(input) {
        return None;
    }
    let profile =
        build_local_sse_u8_query_profile_data(input.read_profile, input.orientation, scoring)?;
    align_local_sse_u8_dense_non_checkpoint_with_profile(input, scoring, &profile)
}

pub(crate) fn local_sse_u8_dense_non_checkpoint_selected(input: LocU8DenseAlignInput<'_>) -> bool {
    let row_count = input.read_profile.dp_rows();
    !input.monotone
        && input.enable8
        && !input.read_profile.read_sse16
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

pub(crate) fn align_local_sse_u8_dense_non_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
) -> Option<LocU8DenseAlignment> {
    let mut matrix =
        LocU8DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len())?;
    let outcome = fill_local_sse_u8_dense_non_checkpoint_with_profile(
        input,
        scoring,
        profile,
        &mut matrix,
        LocU8DenseFillMode::FullState,
        Vec::new(),
    )?;
    Some(outcome.into_alignment(matrix))
}

/// Production `SSEData::mat_` path. The alignment slot remains the worker
/// owner; repeated problems only reinitialize its active matrix shape.
pub(crate) fn reinitialize_local_sse_u8_dense_non_checkpoint_with_profile<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    alignment: &mut Option<LocU8DenseAlignment>,
) -> Option<()> {
    reinitialize_local_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates(
        input,
        scoring,
        profile,
        alignment,
        Vec::new(),
    )
}

pub(crate) fn reinitialize_local_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates<
    S: GenomeHitScoring + ?Sized,
>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    alignment: &mut Option<LocU8DenseAlignment>,
    candidates: Vec<LocU8Candidate>,
) -> Option<()> {
    if let Some(alignment) = alignment.as_mut() {
        alignment
            .matrix
            .reinitialize(input.read_profile.dp_rows(), input.reference_masks.len())?;
        let outcome = fill_local_sse_u8_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut alignment.matrix,
            LocU8DenseFillMode::Production,
            candidates,
        )?;
        outcome.replace_alignment(alignment);
    } else {
        let mut matrix =
            LocU8DenseMatrix::new(input.read_profile.dp_rows(), input.reference_masks.len())?;
        let outcome = fill_local_sse_u8_dense_non_checkpoint_with_profile(
            input,
            scoring,
            profile,
            &mut matrix,
            LocU8DenseFillMode::Production,
            candidates,
        )?;
        *alignment = Some(outcome.into_alignment(matrix));
    }
    Some(())
}

fn fill_local_sse_u8_dense_non_checkpoint_with_profile<S: GenomeHitScoring + ?Sized>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
    profile: &LocalSseU8QueryProfileData,
    matrix: &mut LocU8DenseMatrix,
    mode: LocU8DenseFillMode,
    candidates: Vec<LocU8Candidate>,
) -> Option<LocU8DenseFillOutcome> {
    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(LOC_U8_WORDS_PER_REGISTER);
    if iter == 0 || iter > profile.seglen() || profile.max_bonus == 0 {
        return None;
    }

    let reference_gap_open = scoring.reference_gap_open() as u8;
    let reference_gap_extend = scoring.reference_gap_extend() as u8;
    let read_gap_open = scoring.read_gap_open() as u8;
    let read_gap_extend = scoring.read_gap_extend() as u8;
    if reference_gap_open == 0
        || reference_gap_extend == 0
        || reference_gap_extend > reference_gap_open
        || read_gap_open == 0
        || read_gap_extend == 0
        || read_gap_extend > read_gap_open
    {
        return None;
    }

    let match_score = scoring.match_bonus();
    let bias = profile.bias as u8;

    #[cfg(target_arch = "x86_64")]
    let (vmax, saturated, lazy_f_fixups, column_stop, last_solution_column) = unsafe {
        fill_local_sse_u8_dense_kernel_x86_64(
            input.reference_masks,
            input.minimum_score,
            profile,
            matrix,
            reference_gap_open,
            reference_gap_extend,
            read_gap_open,
            read_gap_extend,
            match_score,
            bias,
        )?
    };

    #[cfg(not(target_arch = "x86_64"))]
    let (vmax, saturated, lazy_f_fixups, column_stop, last_solution_column) = {
        let column_stride = matrix.column_stride;
        if LOC_U8_ROW_STRIDE != column_stride / iter {
            return None;
        }

        let zero = [0; LOC_U8_WORDS_PER_REGISTER];
        for vector_row in 0..iter {
            let e = matrix.e_vector_index(vector_row, 0);
            let tmp = matrix.tmp_vector_index(vector_row, 0);
            matrix.store_vector(e, zero);
            matrix.store_vector(tmp, zero);
        }

        let mut pv_h_store = matrix.h_vector_index(0, 0);
        let mut pv_h_load = matrix.tmp_vector_index(0, 0);
        let mut pv_e_load = matrix.e_vector_index(0, 0);
        let mut pv_e_store = matrix.e_vector_index(0, 1);
        let mut pv_f_store = matrix.f_vector_index(0, 0);
        let mut vmax = zero;
        let mut lazy_f_fixups = 0_u64;
        let mut column_stop = input.reference_masks.len();
        let mut last_solution_column = 0_usize;
        let mut saturated = false;

        'columns: for (column, reference_mask) in input.reference_masks.iter().copied().enumerate()
        {
            let reference_character = first_set_5(reference_mask)?;
            // Authority intentionally uses fill `iter`, not profile `seglen`.
            let profile_offset = reference_character.checked_mul(iter)?.checked_mul(2)?;

            let mut vh = matrix.load_vector(pv_h_load + column_stride - LOC_U8_ROW_STRIDE);
            let mut vf = zero;
            matrix.store_vector(pv_f_store, vf);
            pv_f_store += LOC_U8_ROW_STRIDE;
            vh = shift_left_one_byte(vh);

            let mut profile_vector_index = profile_offset;
            let mut ve = matrix.load_vector(pv_e_load);
            pv_e_load += LOC_U8_ROW_STRIDE;

            let mut query_profile = profile.raw_vector(profile_vector_index)?;
            let mut gap_barrier = profile.raw_vector(profile_vector_index + 1)?;
            vh = saturating_add_vector(vh, query_profile);
            vh = saturating_sub_scalar(vh, bias);
            vh = max_vector(vh, ve);
            vh = max_vector(vh, vf);
            let mut vcolmax = max_vector(zero, vh);
            matrix.store_vector(pv_h_store, vh);
            pv_h_store += LOC_U8_ROW_STRIDE;

            vf = vh;
            vh = saturating_sub_scalar(vh, read_gap_open);
            vh = saturating_sub_vector(vh, gap_barrier);
            ve = saturating_sub_scalar(ve, read_gap_extend);
            ve = max_vector(ve, vh);

            vh = matrix.load_vector(pv_h_load);
            pv_h_load += LOC_U8_ROW_STRIDE;
            matrix.store_vector(pv_e_store, ve);
            pv_e_store += LOC_U8_ROW_STRIDE;
            vf = saturating_sub_scalar(vf, reference_gap_open);
            profile_vector_index += 2;

            for _segment in 1..iter {
                ve = matrix.load_vector(pv_e_load);
                pv_e_load += LOC_U8_ROW_STRIDE;

                gap_barrier = profile.raw_vector(profile_vector_index + 1)?;
                vf = saturating_sub_vector(vf, gap_barrier);
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += LOC_U8_ROW_STRIDE;

                query_profile = profile.raw_vector(profile_vector_index)?;
                vh = saturating_add_vector(vh, query_profile);
                vh = saturating_sub_scalar(vh, bias);
                vh = max_vector(vh, ve);
                vh = max_vector(vh, vf);
                vcolmax = max_vector(vcolmax, vh);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += LOC_U8_ROW_STRIDE;

                let mut vtmp = vh;
                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_sub_vector(vh, gap_barrier);
                ve = saturating_sub_scalar(ve, read_gap_extend);
                ve = max_vector(ve, vh);

                vh = matrix.load_vector(pv_h_load);
                pv_h_load += LOC_U8_ROW_STRIDE;
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += LOC_U8_ROW_STRIDE;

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

            vf = shift_left_one_byte(vf);
            vf = saturating_sub_vector(vf, gap_barrier);
            vf = max_vector(vtmp, vf);
            let mut no_improvement = saturating_difference_is_zero(vf, vtmp);
            let mut segment = 0_usize;

            while !no_improvement {
                matrix.store_vector(pv_f_store, vf);
                pv_f_store += LOC_U8_ROW_STRIDE;

                vh = max_vector(vh, vf);
                matrix.store_vector(pv_h_store, vh);
                pv_h_store += LOC_U8_ROW_STRIDE;
                vcolmax = max_vector(vcolmax, vh);

                vh = saturating_sub_scalar(vh, read_gap_open);
                vh = saturating_sub_vector(vh, gap_barrier);
                ve = max_vector(ve, vh);
                matrix.store_vector(pv_e_store, ve);
                pv_e_store += LOC_U8_ROW_STRIDE;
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
                    vf = shift_left_one_byte(vf);
                } else {
                    vtmp = matrix.load_vector(pv_f_store);
                    vh = matrix.load_vector(pv_h_store);
                    ve = matrix.load_vector(pv_e_store);
                }

                gap_barrier = profile.raw_vector(profile_vector_index)?;
                vf = saturating_sub_scalar(vf, reference_gap_extend);
                vf = saturating_sub_vector(vf, gap_barrier);
                vf = max_vector(vtmp, vf);
                no_improvement = saturating_difference_is_zero(vf, vtmp);
                lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
            }

            vmax = max_vector(vmax, vcolmax);
            let tmp = matrix.tmp_vector_index(0, column);
            matrix.store_vector(tmp, vcolmax);

            let column_score = vector_max(vcolmax);
            if i32::from(column_score).wrapping_add(profile.bias) >= 255 {
                saturated = true;
                break 'columns;
            }
            if i64::from(column_score) < input.minimum_score {
                let columns_left = input.reference_masks.len() - column - 1;
                let maximum_remaining = (columns_left as i64).wrapping_mul(match_score);
                if i64::from(column_score).wrapping_add(maximum_remaining) < input.minimum_score {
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

        (
            vmax,
            saturated,
            lazy_f_fixups,
            column_stop,
            last_solution_column,
        )
    };

    finish_local_u8_alignment(
        input,
        scoring,
        profile.clone(),
        matrix,
        vmax,
        saturated,
        lazy_f_fixups,
        column_stop,
        last_solution_column,
        iter,
        mode,
        candidates,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
/// Direct translation of the SIMD fill portion of
/// `SwAligner::alignNucleotidesLocalSseU8`.
unsafe fn fill_local_sse_u8_dense_kernel_x86_64(
    reference_masks: &[u8],
    minimum_score: i64,
    profile: &LocalSseU8QueryProfileData,
    matrix: &mut LocU8DenseMatrix,
    reference_gap_open: u8,
    reference_gap_extend: u8,
    read_gap_open: u8,
    read_gap_extend: u8,
    match_score: i64,
    bias: u8,
) -> Option<(LocU8Vector, bool, u64, usize, usize)> {
    use core::arch::x86_64::*;

    let broadcast_byte = |value: u8| {
        let duplicate = i32::from(u16::from(value) << 8 | u16::from(value));
        let vector = _mm_insert_epi16::<0>(_mm_setzero_si128(), duplicate);
        let vector = _mm_shufflelo_epi16::<0>(vector);
        _mm_shuffle_epi32::<0>(vector)
    };
    let reference_gap_open = broadcast_byte(reference_gap_open);
    let reference_gap_extend = broadcast_byte(reference_gap_extend);
    let read_gap_open = broadcast_byte(read_gap_open);
    let read_gap_extend = broadcast_byte(read_gap_extend);
    let bias_vector = broadcast_byte(bias);
    let zero = _mm_setzero_si128();

    let iter = matrix.vector_rows;
    let column_stride = matrix.column_stride;
    if LOC_U8_ROW_STRIDE != column_stride / iter {
        return None;
    }
    for vector_row in 0..iter {
        matrix.store_m128i(matrix.e_vector_index(vector_row, 0), zero);
        matrix.store_m128i(matrix.tmp_vector_index(vector_row, 0), zero);
    }

    let mut pv_h_store = matrix.h_vector_index(0, 0);
    let mut pv_h_load = matrix.tmp_vector_index(0, 0);
    let mut pv_e_load = matrix.e_vector_index(0, 0);
    let mut pv_e_store = matrix.e_vector_index(0, 1);
    let mut pv_f_store = matrix.f_vector_index(0, 0);
    let mut vmax = zero;
    let mut lazy_f_fixups = 0_u64;
    let mut column_stop = reference_masks.len();
    let mut last_solution_column = 0_usize;
    let mut saturated = false;

    'columns: for (column, reference_mask) in reference_masks.iter().copied().enumerate() {
        debug_assert_eq!(pv_f_store, matrix.f_vector_index(0, column));
        debug_assert_eq!(pv_h_store, matrix.h_vector_index(0, column));
        let reference_character = first_set_5(reference_mask)?;
        // The authority indexes each character block with fill `iter`.
        let profile_offset = reference_character.checked_mul(iter)?.checked_mul(2)?;

        let mut vh = matrix.load_m128i(pv_h_load + column_stride - LOC_U8_ROW_STRIDE);
        let mut vf = zero;
        matrix.store_m128i(pv_f_store, vf);
        pv_f_store += LOC_U8_ROW_STRIDE;
        vh = _mm_slli_si128::<1>(vh);

        // The first segment is deliberately separate in the authority.
        let mut profile_vector_index = profile_offset;
        let mut ve = matrix.load_m128i(pv_e_load);
        pv_e_load += LOC_U8_ROW_STRIDE;

        let mut query_profile = profile.load_m128i(profile_vector_index)?;
        let mut gap_barrier = profile.load_m128i(profile_vector_index + 1)?;
        vh = _mm_adds_epu8(vh, query_profile);
        vh = _mm_subs_epu8(vh, bias_vector);
        vh = _mm_max_epu8(vh, ve);
        vh = _mm_max_epu8(vh, vf);
        let mut vcolmax = _mm_max_epu8(zero, vh);
        matrix.store_m128i(pv_h_store, vh);
        pv_h_store += LOC_U8_ROW_STRIDE;

        vf = vh;
        vh = _mm_subs_epu8(vh, read_gap_open);
        vh = _mm_subs_epu8(vh, gap_barrier);
        ve = _mm_subs_epu8(ve, read_gap_extend);
        ve = _mm_max_epu8(ve, vh);

        vh = matrix.load_m128i(pv_h_load);
        pv_h_load += LOC_U8_ROW_STRIDE;
        matrix.store_m128i(pv_e_store, ve);
        pv_e_store += LOC_U8_ROW_STRIDE;
        vf = _mm_subs_epu8(vf, reference_gap_open);
        profile_vector_index += 2;

        for _segment in 1..iter {
            ve = matrix.load_m128i(pv_e_load);
            pv_e_load += LOC_U8_ROW_STRIDE;

            gap_barrier = profile.load_m128i(profile_vector_index + 1)?;
            vf = _mm_subs_epu8(vf, gap_barrier);
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += LOC_U8_ROW_STRIDE;

            query_profile = profile.load_m128i(profile_vector_index)?;
            vh = _mm_adds_epu8(vh, query_profile);
            vh = _mm_subs_epu8(vh, bias_vector);
            vh = _mm_max_epu8(vh, ve);
            vh = _mm_max_epu8(vh, vf);
            vcolmax = _mm_max_epu8(vcolmax, vh);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += LOC_U8_ROW_STRIDE;

            let mut vtmp = vh;
            vh = _mm_subs_epu8(vh, read_gap_open);
            vh = _mm_subs_epu8(vh, gap_barrier);
            ve = _mm_subs_epu8(ve, read_gap_extend);
            ve = _mm_max_epu8(ve, vh);

            vh = matrix.load_m128i(pv_h_load);
            pv_h_load += LOC_U8_ROW_STRIDE;
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += LOC_U8_ROW_STRIDE;

            vtmp = _mm_subs_epu8(vtmp, reference_gap_open);
            vf = _mm_subs_epu8(vf, reference_gap_extend);
            vf = _mm_max_epu8(vf, vtmp);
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
        gap_barrier = profile.load_m128i(profile_vector_index)?;

        vf = _mm_slli_si128::<1>(vf);
        vf = _mm_subs_epu8(vf, gap_barrier);
        vf = _mm_max_epu8(vtmp, vf);
        vtmp = _mm_subs_epu8(vf, vtmp);
        vtmp = _mm_cmpeq_epi8(vtmp, zero);
        let mut comparison_mask = _mm_movemask_epi8(vtmp);
        let mut segment = 0_usize;

        while comparison_mask != 0xffff {
            matrix.store_m128i(pv_f_store, vf);
            pv_f_store += LOC_U8_ROW_STRIDE;

            vh = _mm_max_epu8(vh, vf);
            matrix.store_m128i(pv_h_store, vh);
            pv_h_store += LOC_U8_ROW_STRIDE;
            vcolmax = _mm_max_epu8(vcolmax, vh);

            vh = _mm_subs_epu8(vh, read_gap_open);
            vh = _mm_subs_epu8(vh, gap_barrier);
            ve = _mm_max_epu8(ve, vh);
            matrix.store_m128i(pv_e_store, ve);
            pv_e_store += LOC_U8_ROW_STRIDE;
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
                vf = _mm_slli_si128::<1>(vf);
            } else {
                vtmp = matrix.load_m128i(pv_f_store);
                vh = matrix.load_m128i(pv_h_store);
                ve = matrix.load_m128i(pv_e_store);
            }

            gap_barrier = profile.load_m128i(profile_vector_index)?;
            vf = _mm_subs_epu8(vf, reference_gap_extend);
            vf = _mm_subs_epu8(vf, gap_barrier);
            vf = _mm_max_epu8(vtmp, vf);
            vtmp = _mm_subs_epu8(vf, vtmp);
            vtmp = _mm_cmpeq_epi8(vtmp, zero);
            comparison_mask = _mm_movemask_epi8(vtmp);
            lazy_f_fixups = lazy_f_fixups.wrapping_add(1);
        }

        vmax = _mm_max_epu8(vmax, vcolmax);
        matrix.store_m128i(matrix.tmp_vector_index(0, column), vcolmax);

        let mut column_max = vcolmax;
        let mut shifted = _mm_srli_si128::<8>(column_max);
        column_max = _mm_max_epu8(column_max, shifted);
        shifted = _mm_srli_si128::<4>(column_max);
        column_max = _mm_max_epu8(column_max, shifted);
        shifted = _mm_srli_si128::<2>(column_max);
        column_max = _mm_max_epu8(column_max, shifted);
        shifted = _mm_srli_si128::<1>(column_max);
        column_max = _mm_max_epu8(column_max, shifted);
        let column_score = (_mm_extract_epi16::<0>(column_max) & 0x00ff) as u8;

        if i32::from(column_score).wrapping_add(profile.bias) >= 255 {
            saturated = true;
            break 'columns;
        }
        if i64::from(column_score) < minimum_score {
            let columns_left = reference_masks.len() - column - 1;
            let maximum_remaining = (columns_left as i64).wrapping_mul(match_score);
            if i64::from(column_score).wrapping_add(maximum_remaining) < minimum_score {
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

    if !saturated {
        let mut shifted = _mm_srli_si128::<8>(vmax);
        vmax = _mm_max_epu8(vmax, shifted);
        shifted = _mm_srli_si128::<4>(vmax);
        vmax = _mm_max_epu8(vmax, shifted);
        shifted = _mm_srli_si128::<2>(vmax);
        vmax = _mm_max_epu8(vmax, shifted);
        shifted = _mm_srli_si128::<1>(vmax);
        vmax = _mm_max_epu8(vmax, shifted);
    }

    Some((
        core::mem::transmute(vmax),
        saturated,
        lazy_f_fixups,
        column_stop,
        last_solution_column,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish_local_u8_alignment<S: GenomeHitScoring + ?Sized>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
    profile: LocalSseU8QueryProfileData,
    matrix: &LocU8DenseMatrix,
    vmax: LocU8Vector,
    saturated: bool,
    lazy_f_fixups: u64,
    column_stop: usize,
    last_solution_column: usize,
    iter: usize,
    mode: LocU8DenseFillMode,
    mut candidates: Vec<LocU8Candidate>,
) -> Option<LocU8DenseFillOutcome> {
    let mut metrics = LocU8DenseMetrics {
        dp: 1,
        ..LocU8DenseMetrics::default()
    };
    candidates.clear();

    let (flag, best_score, masks_initialized) = if saturated {
        metrics.dp_saturated = 1;
        (-2, i64::MIN, false)
    } else {
        let inner = input.reference_masks.len().checked_mul(iter)?;
        metrics.columns = input.reference_masks.len() as u64;
        metrics.cells = inner.checked_mul(LOC_U8_WORDS_PER_REGISTER)? as u64;
        metrics.inner = inner as u64;
        metrics.lazy_f_fixups = lazy_f_fixups;

        let score = i64::from(vector_max(vmax));
        if score == 0 || score < input.minimum_score {
            metrics.dp_failed = 1;
            (-1, score, false)
        } else {
            metrics.dp_succeeded = 1;
            gather_local_u8_candidates(
                input,
                scoring,
                &matrix,
                last_solution_column,
                &mut metrics,
                &mut candidates,
            )?;
            (0, score, !candidates.is_empty())
        }
    };

    candidates.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| right.row.cmp(&left.row))
            .then_with(|| right.column.cmp(&left.column))
    });
    let zero_h_cells = match mode {
        LocU8DenseFillMode::Production => 0,
        LocU8DenseFillMode::FullState => count_zero_h_cells(matrix),
    };

    Some(LocU8DenseFillOutcome {
        profile,
        metrics,
        flag,
        best_score,
        sse8_succeeded: flag == 0,
        i16_fallback_required: flag == -2,
        column_stop,
        last_solution_column,
        candidates,
        masks_initialized,
        zero_h_cells,
    })
}

fn gather_local_u8_candidates<S: GenomeHitScoring + ?Sized>(
    input: LocU8DenseAlignInput<'_>,
    scoring: &S,
    matrix: &LocU8DenseMatrix,
    last_solution_column: usize,
    metrics: &mut LocU8DenseMetrics,
    candidates: &mut Vec<LocU8Candidate>,
) -> Option<()> {
    let bonus = scoring.match_bonus() as usize;
    let column_count = last_solution_column.checked_add(1)?;
    let row_count = input.read_profile.dp_rows();
    let iter = row_count.div_ceil(LOC_U8_WORDS_PER_REGISTER);
    let minrow = (input.minimum_score as usize)
        .checked_add(bonus.checked_sub(1)?)?
        .checked_div(bonus)?
        .wrapping_sub(1);
    let oriented = input.read_profile.oriented(input.orientation);

    for column in 0..column_count {
        let column_score = vector_max(matrix.load_vector(matrix.tmp_vector_index(0, column)));
        if i64::from(column_score) < input.minimum_score {
            continue;
        }

        for vector_row in 0..iter {
            let h = matrix.load_vector(matrix.h_vector_index(vector_row, column));
            let mut read_offset = vector_row;
            for lane in 0..LOC_U8_WORDS_PER_REGISTER {
                if read_offset >= row_count {
                    break;
                }
                if read_offset >= minrow {
                    let score = h[lane];
                    if i64::from(score) >= input.minimum_score {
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
                            candidates.push(LocU8Candidate {
                                row: read_offset,
                                column,
                                score: i64::from(score),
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
    let mut shifted = [0; LOC_U8_WORDS_PER_REGISTER];
    shifted[1..].copy_from_slice(&vector[..LOC_U8_WORDS_PER_REGISTER - 1]);
    shifted
}

fn saturating_difference_is_zero(left: LocU8Vector, right: LocU8Vector) -> bool {
    saturating_sub_vector(left, right)
        .into_iter()
        .all(|lane| lane == 0)
}

fn vector_max(vector: LocU8Vector) -> u8 {
    vector.into_iter().max().unwrap_or(0)
}

fn count_zero_h_cells(matrix: &LocU8DenseMatrix) -> usize {
    let mut count = 0;
    for row in 0..matrix.row_count {
        for column in 0..matrix.column_count {
            count += usize::from(matrix.snapshot_element(row, column, LOC_U8_MATRIX_H) == 0);
        }
    }
    count
}
pub const LOC_U8_BT_CAND_FATE_PENDING: i32 = 0;
pub const LOC_U8_BT_CAND_FATE_SUCCEEDED: i32 = 1;
pub const LOC_U8_BT_CAND_FATE_FAILED: i32 = 2;
pub const LOC_U8_BT_CAND_FATE_FILTERED_START: i32 = 3;
pub const LOC_U8_BT_CAND_FATE_FILTERED_DOMINATED: i32 = 4;
pub const LOC_U8_BT_CAND_FATE_FILTERED_SCORE: i32 = 5;

const LOC_U8_SCORE_FLOOR: i64 = 0;
const H_MASK_SET_BIT: u16 = 1 << 1;
const E_MASK_SET_BIT: u16 = 1 << 7;
const F_MASK_SET_BIT: u16 = 1 << 10;
const REPORTED_THROUGH_BIT: u16 = 1;
const READ_DNA: &[u8; 5] = b"ACGTN";
const MASK_TO_DNA: &[u8; 17] = b"?ACMGRSVTWYHKDBNN";

/// Minimal interface required by pristine `RandomSource` use in the Local U8
/// candidate loop. The backtrace's compiled `#if 1` tie order itself consumes
/// no random values.
pub trait LocU8BacktraceRandomSource {
    fn next_u32(&mut self) -> u32;
    fn init(&mut self, seed: u32);
}

pub struct LocU8BacktraceInput<'a, S: GenomeHitScoring + ?Sized> {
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

impl<S: GenomeHitScoring + ?Sized> Copy for LocU8BacktraceInput<'_, S> {}

impl<S: GenomeHitScoring + ?Sized> Clone for LocU8BacktraceInput<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S: GenomeHitScoring + ?Sized> LocU8BacktraceInput<'a, S> {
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
pub enum LocU8BacktraceCellType {
    E,
    F,
    H,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocU8BacktraceScore {
    pub score: i64,
    pub gaps: usize,
    pub ns: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8BacktraceFrame {
    pub edit_count: usize,
    pub ambiguous_edit_count: usize,
    pub cell_count: usize,
    pub row: usize,
    pub column: usize,
    pub gaps: usize,
    pub read_gaps: usize,
    pub reference_gaps: usize,
    pub score: LocU8BacktraceScore,
    pub cell_type: LocU8BacktraceCellType,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocU8BacktraceEditType {
    ReadGap = 1,
    ReferenceGap = 2,
    Mismatch = 3,
    Snp = 4,
    Splice = 5,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8BacktraceEdit {
    pub edit_type: LocU8BacktraceEditType,
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8BacktraceResult {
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
    pub edits: Vec<LocU8BacktraceEdit>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocU8BacktraceMetrics {
    pub backtraces: u64,
    pub backtrace_cells: u64,
    pub backtrace_successes: u64,
    pub backtrace_failures: u64,
    pub core_rejections: u64,
    pub n_rejections: u64,
}

impl LocU8BacktraceMetrics {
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
pub struct LocU8BacktraceAttemptEvent {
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
    pub result: Option<LocU8BacktraceResult>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocU8CandidateOutcome {
    Success,
    Failure,
    FilteredStart,
    FilteredDominated,
    FilteredScore,
}

impl LocU8CandidateOutcome {
    pub const fn from_fate(fate: i32) -> Option<Self> {
        match fate {
            LOC_U8_BT_CAND_FATE_SUCCEEDED => Some(Self::Success),
            LOC_U8_BT_CAND_FATE_FAILED => Some(Self::Failure),
            LOC_U8_BT_CAND_FATE_FILTERED_START => Some(Self::FilteredStart),
            LOC_U8_BT_CAND_FATE_FILTERED_DOMINATED => Some(Self::FilteredDominated),
            LOC_U8_BT_CAND_FATE_FILTERED_SCORE => Some(Self::FilteredScore),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8CandidateSelectionEvent {
    pub index: usize,
    pub candidate: LocU8Candidate,
    pub outcome: LocU8CandidateOutcome,
    pub attempt: Option<LocU8BacktraceAttemptEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8NextAlignmentEvent {
    pub call_index: usize,
    pub returned: bool,
    pub before_cural: usize,
    pub after_cural: usize,
    pub before_done: bool,
    pub after_done: bool,
    pub reported_before: usize,
    pub reported_after: usize,
    pub selections: Vec<LocU8CandidateSelectionEvent>,
    pub result: Option<LocU8BacktraceResult>,
}

impl LocU8NextAlignmentEvent {
    pub fn attempt_count(&self) -> usize {
        self.selections
            .iter()
            .filter(|selection| selection.attempt.is_some())
            .count()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct LocU8ProductionNextAlignmentOutcome {
    pub returned: bool,
    pub result: Option<LocU8BacktraceResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocU8BacktraceProgress {
    pub masks: Vec<Vec<u16>>,
    pub reset: Vec<bool>,
    pub branch_stack: Vec<LocU8BacktraceFrame>,
    pub backtrace_cells: Vec<(usize, usize)>,
    pub candidates: Vec<LocU8Candidate>,
    pub completed_candidates: Vec<LocU8Candidate>,
    pub completed_candidate_successes: usize,
    pub completed_candidate_failures: usize,
    pub cural: usize,
    pub filtered_starts: u64,
    pub filtered_scores: u64,
    pub filtered_dominated: u64,
    pub current_result: Option<LocU8BacktraceResult>,
    pub metrics: LocU8BacktraceMetrics,
    pub calls: usize,
}

impl LocU8BacktraceProgress {
    pub fn from_alignment(alignment: &LocU8DenseAlignment) -> Option<Self> {
        if !Self::alignment_can_initialize_progress(alignment) {
            return None;
        }

        Some(Self::from_candidates(
            alignment.matrix.row_count,
            alignment.candidates.clone(),
        ))
    }

    /// Production ownership transfer matching `SwAligner::btncand_`: the
    /// gathered candidate allocation becomes the progress allocation without
    /// retaining an alignment-side mirror. Full-state callers use
    /// `from_alignment` and keep their candidate snapshot.
    pub fn from_alignment_production(alignment: &mut LocU8DenseAlignment) -> Option<Self> {
        if !Self::alignment_can_initialize_progress(alignment) {
            return None;
        }

        let candidates = std::mem::take(&mut alignment.candidates);
        Some(Self::from_candidates(
            alignment.matrix.row_count,
            candidates,
        ))
    }

    /// Move the current alignment's candidates into a production progress
    /// owner while retaining the previous problem's backtrace allocations.
    pub fn from_alignment_production_reusing(
        alignment: &mut LocU8DenseAlignment,
        reusable: Option<Self>,
    ) -> Option<Self> {
        if !Self::alignment_can_initialize_progress(alignment) {
            return None;
        }

        let row_count = alignment.matrix.row_count;
        let candidates = std::mem::take(&mut alignment.candidates);
        let mut progress = reusable.unwrap_or_else(|| Self::from_candidates(row_count, Vec::new()));
        progress.reinitialize(row_count, candidates);
        Some(progress)
    }

    fn alignment_can_initialize_progress(alignment: &LocU8DenseAlignment) -> bool {
        alignment.aligned
            && alignment.sse8_succeeded
            && !alignment.i16_fallback_required
            && !alignment.candidates.is_empty()
            && alignment.candidates.iter().all(|candidate| {
                candidate.row < alignment.matrix.row_count
                    && candidate.column < alignment.matrix.column_count
            })
    }

    fn from_candidates(row_count: usize, candidates: Vec<LocU8Candidate>) -> Self {
        Self {
            masks: vec![Vec::new(); row_count],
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
            metrics: LocU8BacktraceMetrics::default(),
            calls: 0,
        }
    }

    /// Reset per-problem state without releasing the dense backtrace owners.
    pub fn reinitialize(&mut self, row_count: usize, candidates: Vec<LocU8Candidate>) {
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
        self.metrics = LocU8BacktraceMetrics::default();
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
        alignment: &LocU8DenseAlignment,
        input: LocU8BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<LocU8NextAlignmentEvent>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocU8BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_production(alignment, &input) {
            return None;
        }
        let mut runner = LocU8BacktraceRunner {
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
        alignment: &LocU8DenseAlignment,
        input: LocU8BacktraceInput<'_, S>,
        minimum_score: i64,
        random: &mut R,
    ) -> Option<LocU8ProductionNextAlignmentOutcome>
    where
        S: GenomeHitScoring + ?Sized,
        R: LocU8BacktraceRandomSource + ?Sized,
    {
        if !self.context_is_compatible_production(alignment, &input) {
            return None;
        }
        let mut runner = LocU8BacktraceRunner {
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
        alignment: &LocU8DenseAlignment,
        input: &LocU8BacktraceInput<'_, S>,
    ) -> bool {
        self.context_is_compatible_common(alignment, input)
            && self.candidates_match_alignment(alignment)
    }

    fn context_is_compatible_production<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &LocU8DenseAlignment,
        input: &LocU8BacktraceInput<'_, S>,
    ) -> bool {
        self.context_is_compatible_common(alignment, input)
            && (alignment.candidates.is_empty() || self.candidates_match_alignment(alignment))
    }

    fn context_is_compatible_common<S: GenomeHitScoring + ?Sized>(
        &self,
        alignment: &LocU8DenseAlignment,
        input: &LocU8BacktraceInput<'_, S>,
    ) -> bool {
        let row_count = input.read_profile.dp_rows();
        let oriented = input.read_profile.oriented(input.orientation);
        alignment.aligned
            && alignment.sse8_succeeded
            && !alignment.i16_fallback_required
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

    fn candidates_match_alignment(&self, alignment: &LocU8DenseAlignment) -> bool {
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
/// owners should store `LocU8BacktraceProgress` and pass the current matrix and
/// problem context to each call.
pub struct LocU8BacktraceState<'a, S: GenomeHitScoring + ?Sized> {
    alignment: &'a LocU8DenseAlignment,
    input: LocU8BacktraceInput<'a, S>,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub progress: LocU8BacktraceProgress,
}

impl<'a, S: GenomeHitScoring + ?Sized> LocU8BacktraceState<'a, S> {
    pub fn new(
        alignment: &'a LocU8DenseAlignment,
        input: LocU8BacktraceInput<'a, S>,
    ) -> Option<Self> {
        let progress = LocU8BacktraceProgress::from_alignment(alignment)?;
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

    pub fn matrix(&self) -> &LocU8DenseMatrix {
        &self.alignment.matrix
    }

    pub fn next_alignment<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocU8NextAlignmentEvent {
        self.progress
            .next_alignment(self.alignment, self.input, minimum_score, random)
            .expect("validated Local U8 backtrace context remains compatible")
    }

    pub fn next_alignment_production<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocU8ProductionNextAlignmentOutcome {
        self.progress
            .next_alignment_production(self.alignment, self.input, minimum_score, random)
            .expect("validated Local U8 backtrace context remains compatible")
    }
}

impl<S: GenomeHitScoring + ?Sized> Deref for LocU8BacktraceState<'_, S> {
    type Target = LocU8BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        &self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for LocU8BacktraceState<'_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.progress
    }
}

/// Owned compatibility facade for runtime paths that keep the selected Local
/// U8 fill matrix alive across repeated `nextAlignment` calls.
pub struct LocU8OwnedBacktraceState<'a, S: GenomeHitScoring + ?Sized> {
    alignment: LocU8DenseAlignment,
    input: LocU8BacktraceInput<'a, S>,
    pub minimum_score: i64,
    pub read_gap_limit: usize,
    pub reference_gap_limit: usize,
    pub progress: LocU8BacktraceProgress,
}

impl<'a, S: GenomeHitScoring + ?Sized> LocU8OwnedBacktraceState<'a, S> {
    pub fn new(alignment: LocU8DenseAlignment, input: LocU8BacktraceInput<'a, S>) -> Option<Self> {
        let progress = LocU8BacktraceProgress::from_alignment(&alignment)?;
        if !progress.context_is_compatible(&alignment, &input) {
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

    pub fn matrix(&self) -> &LocU8DenseMatrix {
        &self.alignment.matrix
    }

    pub fn next_alignment<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocU8NextAlignmentEvent {
        self.progress
            .next_alignment(&self.alignment, self.input, minimum_score, random)
            .expect("validated Local U8 owned backtrace context remains compatible")
    }

    pub fn next_alignment_production<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocU8ProductionNextAlignmentOutcome {
        self.progress
            .next_alignment_production(&self.alignment, self.input, minimum_score, random)
            .expect("validated Local U8 owned backtrace context remains compatible")
    }
}

impl<S: GenomeHitScoring + ?Sized> Deref for LocU8OwnedBacktraceState<'_, S> {
    type Target = LocU8BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        &self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for LocU8OwnedBacktraceState<'_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.progress
    }
}

struct LocU8BacktraceRunner<'p, 'a, S: GenomeHitScoring + ?Sized> {
    progress: &'p mut LocU8BacktraceProgress,
    matrix: &'a LocU8DenseMatrix,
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

impl<S: GenomeHitScoring + ?Sized> Deref for LocU8BacktraceRunner<'_, '_, S> {
    type Target = LocU8BacktraceProgress;

    fn deref(&self) -> &Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> DerefMut for LocU8BacktraceRunner<'_, '_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.progress
    }
}

impl<S: GenomeHitScoring + ?Sized> LocU8BacktraceRunner<'_, '_, S> {
    pub fn next_alignment<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocU8NextAlignmentEvent {
        let call_index = self.calls;
        let before_cural = self.cural;
        let before_done = self.done();
        let reported_before = self.reported_cell_count();

        let mut attempts = Vec::new();
        let outcome = self.next_alignment_impl(minimum_score, random, Some(&mut attempts));
        let after_cural = self.cural;
        let selections = (before_cural..after_cural)
            .map(|index| {
                let candidate = self.candidates[index];
                LocU8CandidateSelectionEvent {
                    index,
                    candidate,
                    outcome: LocU8CandidateOutcome::from_fate(candidate.fate)
                        .expect("selected Local U8 candidate must have a terminal fate"),
                    attempt: attempts
                        .iter()
                        .find(|attempt| attempt.candidate_index == index)
                        .cloned(),
                }
            })
            .collect();

        if outcome.returned {
            self.current_result.clone_from(&outcome.result);
        } else if before_done || !attempts.is_empty() {
            self.current_result = None;
        }
        let result = if outcome.returned {
            outcome.result
        } else {
            self.current_result.clone()
        };

        LocU8NextAlignmentEvent {
            call_index,
            returned: outcome.returned,
            before_cural,
            after_cural,
            before_done,
            after_done: self.done(),
            reported_before,
            reported_after: self.reported_cell_count(),
            selections,
            result,
        }
    }

    pub fn next_alignment_production<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
    ) -> LocU8ProductionNextAlignmentOutcome {
        self.current_result = None;
        self.next_alignment_impl(minimum_score, random, None)
    }

    fn next_alignment_impl<R: LocU8BacktraceRandomSource + ?Sized>(
        &mut self,
        minimum_score: i64,
        random: &mut R,
        mut attempts: Option<&mut Vec<LocU8BacktraceAttemptEvent>>,
    ) -> LocU8ProductionNextAlignmentOutcome {
        self.calls = self.calls.wrapping_add(1);

        if self.done() {
            self.current_result = None;
            return LocU8ProductionNextAlignmentOutcome {
                returned: false,
                result: None,
            };
        }

        let candidate_count = self.candidates.len();
        let domination_square = (self.matrix.row_count >> 4).max(1);
        let mut off = 0_usize;
        let mut returned = false;
        let mut result = None;

        while self.cural < candidate_count {
            let candidate_index = self.cural;
            let candidate = self.candidates[candidate_index];
            if candidate.score < minimum_score {
                self.candidates[candidate_index].fate = LOC_U8_BT_CAND_FATE_FILTERED_SCORE;
                self.filtered_scores = self.filtered_scores.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let row = candidate.row;
            let column = candidate.column;
            if self.reset[row] && self.reported_through(row, column) {
                self.candidates[candidate_index].fate = LOC_U8_BT_CAND_FATE_FILTERED_START;
                self.filtered_starts = self.filtered_starts.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let dominated = self.completed_candidates.iter().any(|completed| {
                completed.row.abs_diff(row) <= domination_square
                    && completed.column.abs_diff(column) <= domination_square
            });
            if dominated {
                self.candidates[candidate_index].fate = LOC_U8_BT_CAND_FATE_FILTERED_DOMINATED;
                self.filtered_dominated = self.filtered_dominated.wrapping_add(1);
                self.cural += 1;
                continue;
            }

            let off_before = off;
            let start_reported_before = attempts
                .as_ref()
                .is_some_and(|_| self.reported_through(row, column));
            let random_next_u32 = random.next_u32();
            let backtrace_seed = random_next_u32.wrapping_add(1);
            random.init(backtrace_seed);
            self.current_result = None;
            let run = self.backtrace(candidate.score, row, column, random);
            let post_backtrace_seed = backtrace_seed.wrapping_add(1);
            random.init(post_backtrace_seed);

            if let Some(attempts) = attempts.as_deref_mut() {
                if let Some(result) = &run.result {
                    off = result.raw_reference_offset;
                }
                attempts.push(LocU8BacktraceAttemptEvent {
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
                    start_reported_before,
                    start_reported_after: self.reported_through(row, column),
                    branch_stack_after: self.branch_stack.len(),
                    backtrace_cells_after: self.backtrace_cells.len(),
                    result: run.result.clone(),
                });
            }

            if run.returned {
                self.candidates[candidate_index].fate = LOC_U8_BT_CAND_FATE_SUCCEEDED;
                let completed_candidate = self.candidates[candidate_index];
                self.completed_candidates.push(completed_candidate);
                self.completed_candidate_successes += 1;
                result = run.result;
                returned = true;
                break;
            }

            self.candidates[candidate_index].fate = LOC_U8_BT_CAND_FATE_FAILED;
            let completed_candidate = self.candidates[candidate_index];
            self.completed_candidates.push(completed_candidate);
            self.completed_candidate_failures += 1;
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

        LocU8ProductionNextAlignmentOutcome { returned, result }
    }

    fn backtrace<R: LocU8BacktraceRandomSource + ?Sized>(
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
        let mut score = LocU8BacktraceScore::default();
        let mut gaps = 0_usize;
        let mut read_gaps = 0_usize;
        let mut reference_gaps = 0_usize;
        let trim_end = row_count - row - 1;
        let trim_begin;
        let mut cell_type = LocU8BacktraceCellType::H;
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
                    LocU8BacktraceCellType::E => {
                        let current_score = self.e_score(row, column);
                        let h_left = self.h_score(row, column - 1);
                        let e_left = self.e_score(row, column - 1);
                        let mut mask = 0_u8;
                        if h_left > LOC_U8_SCORE_FLOOR
                            && h_left - self.scoring.read_gap_open() == current_score
                        {
                            mask |= 1 << 0;
                        }
                        if e_left > LOC_U8_SCORE_FLOOR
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
                    LocU8BacktraceCellType::F => {
                        let h_up = self.h_score(row - 1, column);
                        let f_up = self.f_score(row - 1, column);
                        let current_score = self.f_score(row, column);
                        let mut mask = 0_u8;
                        if h_up > LOC_U8_SCORE_FLOOR
                            && h_up - self.scoring.reference_gap_open() == current_score
                        {
                            mask |= 1 << 0;
                        }
                        if f_up > LOC_U8_SCORE_FLOOR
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
                    LocU8BacktraceCellType::H => {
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
                            if h_up > LOC_U8_SCORE_FLOOR
                                && current_score == h_up - self.scoring.reference_gap_open()
                            {
                                mask |= 1 << 0;
                            }
                            if h_left > LOC_U8_SCORE_FLOOR
                                && current_score == h_left - self.scoring.read_gap_open()
                            {
                                mask |= 1 << 1;
                            }
                            if f_up > LOC_U8_SCORE_FLOOR
                                && current_score == f_up - self.scoring.reference_gap_extend()
                            {
                                mask |= 1 << 2;
                            }
                            if e_left > LOC_U8_SCORE_FLOOR
                                && current_score == e_left - self.scoring.read_gap_extend()
                            {
                                mask |= 1 << 3;
                            }
                        }
                        if h_up_left > LOC_U8_SCORE_FLOOR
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
                self.branch_stack.push(LocU8BacktraceFrame {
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
                    cell_type = LocU8BacktraceCellType::H;
                    if matched != 1 {
                        edits.push(LocU8BacktraceEdit {
                            edit_type: LocU8BacktraceEditType::Mismatch,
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
                    edits.push(LocU8BacktraceEdit {
                        edit_type: LocU8BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = LocU8BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.reference_gap_open());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReferenceGapExtend => {
                    edits.push(LocU8BacktraceEdit {
                        edit_type: LocU8BacktraceEditType::ReferenceGap,
                        position: row as u32,
                        reference_character: b'-',
                        read_character: read_to_dna(oriented.read[row]),
                    });
                    row -= 1;
                    cell_type = LocU8BacktraceCellType::F;
                    score.score = score
                        .score
                        .wrapping_sub(self.scoring.reference_gap_extend());
                    gaps += 1;
                    reference_gaps += 1;
                }
                Transition::ReadGapOpen => {
                    edits.push(LocU8BacktraceEdit {
                        edit_type: LocU8BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = LocU8BacktraceCellType::H;
                    score.score = score.score.wrapping_sub(self.scoring.read_gap_open());
                    gaps += 1;
                    read_gaps += 1;
                }
                Transition::ReadGapExtend => {
                    edits.push(LocU8BacktraceEdit {
                        edit_type: LocU8BacktraceEditType::ReadGap,
                        position: row.wrapping_add(1) as u32,
                        reference_character: mask_to_dna(self.reference_masks[column]),
                        read_character: b'-',
                    });
                    column -= 1;
                    cell_type = LocU8BacktraceCellType::E;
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
            edits.push(LocU8BacktraceEdit {
                edit_type: LocU8BacktraceEditType::Mismatch,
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

        let result = LocU8BacktraceResult {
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
        i64::from(self.matrix.e(row, column))
    }

    fn f_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.f(row, column))
    }

    fn h_score(&self, row: usize, column: usize) -> i64 {
        i64::from(self.matrix.h(row, column))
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
    result: Option<LocU8BacktraceResult>,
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

fn invert_edit_positions(edits: &mut [LocU8BacktraceEdit], read_extent: usize) {
    edits.reverse();
    for edit in edits {
        edit.position = if edit.edit_type == LocU8BacktraceEditType::ReadGap
            || edit.edit_type == LocU8BacktraceEditType::Splice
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
    use crate::hisat2_scoring::Hisat2CliScoring;

    fn read_profile<'a>(read: &'a [u8], qualities: &'a [u8]) -> DpReadProfile<'a> {
        DpReadProfile::initialize(DpReadProfileInput::new(
            read,
            read,
            qualities,
            qualities,
            0,
            read.len(),
            read.len() as i32,
        ))
    }

    #[test]
    fn query_profile_storage_is_aligned_and_follows_resize_no_copy_lifecycle() {
        let scoring = Hisat2CliScoring::for_local(true);
        let short_read = [0_u8; 80];
        let short_qualities = [b'I'; 80];
        let mut profile = build_local_sse_u8_query_profile_data(
            read_profile(&short_read, &short_qualities),
            Orientation::Forward,
            &scoring,
        )
        .expect("short Local/U8 profile");

        assert_eq!(profile.allocation_address() & 0xf, 0);
        assert_eq!(profile.n128s, 114);
        assert_eq!(profile.allocation_capacity(), 128);
        assert!(
            (0..profile.n128s - LOC_U8_PROFILE_SLACK_VECTORS)
                .all(|index| profile.vectors.is_initialized(index))
        );
        assert!(
            (profile.n128s - LOC_U8_PROFILE_SLACK_VECTORS..profile.n128s)
                .all(|index| !profile.vectors.is_initialized(index))
        );

        let initial_address = profile.allocation_address();
        let initial_capacity = profile.allocation_capacity();
        let tiny_read = [0_u8; 1];
        let tiny_qualities = [b'I'; 1];
        rebuild_local_sse_u8_query_profile_data(
            &mut profile,
            read_profile(&tiny_read, &tiny_qualities),
            Orientation::Forward,
            &scoring,
        )
        .expect("shrunk Local/U8 profile");
        assert_eq!(profile.allocation_address(), initial_address);
        assert_eq!(profile.allocation_capacity(), initial_capacity);

        let warm_read = [0_u8; 80];
        let warm_qualities = [b'I'; 80];
        rebuild_local_sse_u8_query_profile_data(
            &mut profile,
            read_profile(&warm_read, &warm_qualities),
            Orientation::Forward,
            &scoring,
        )
        .expect("warm-grown Local/U8 profile");
        assert_eq!(profile.n128s, 114);
        assert_eq!(profile.allocation_address(), initial_address);
        assert_eq!(profile.allocation_capacity(), initial_capacity);

        let large_read = [0_u8; 112];
        let large_qualities = [b'I'; 112];
        rebuild_local_sse_u8_query_profile_data(
            &mut profile,
            read_profile(&large_read, &large_qualities),
            Orientation::Forward,
            &scoring,
        )
        .expect("over-capacity Local/U8 profile");
        assert_eq!(profile.n128s, 134);
        assert_eq!(profile.allocation_address() & 0xf, 0);
        assert_eq!(profile.allocation_capacity(), 257);
        assert!(
            (0..profile.n128s - LOC_U8_PROFILE_SLACK_VECTORS)
                .all(|index| profile.vectors.is_initialized(index))
        );
        assert!(
            (profile.n128s - LOC_U8_PROFILE_SLACK_VECTORS..profile.n128s)
                .all(|index| !profile.vectors.is_initialized(index))
        );
    }

    #[test]
    fn dense_matrix_storage_is_aligned_and_follows_resize_no_copy_lifecycle() {
        let mut matrix = LocU8DenseMatrix::new(16, 3).expect("initial Local/U8 matrix");
        assert_eq!(matrix.allocation_address() & 0xf, 0);
        assert_eq!(matrix.vectors.len(), 16);
        assert_eq!(matrix.allocation_capacity(), 16);
        assert!((0..matrix.vectors.len()).all(|index| !matrix.vectors.is_initialized(index)));

        matrix.store_vector(0, [7; LOC_U8_WORDS_PER_REGISTER]);
        let initial_address = matrix.allocation_address();
        let initial_capacity = matrix.allocation_capacity();

        matrix.reinitialize(16, 1).expect("shrunk Local/U8 matrix");
        assert_eq!(matrix.allocation_address(), initial_address);
        assert_eq!(matrix.allocation_capacity(), initial_capacity);
        assert_eq!(matrix.load_vector(0), [7; LOC_U8_WORDS_PER_REGISTER]);

        matrix
            .reinitialize(16, 2)
            .expect("warm-grown Local/U8 matrix");
        assert_eq!(matrix.allocation_address(), initial_address);
        assert_eq!(matrix.allocation_capacity(), initial_capacity);

        matrix
            .reinitialize(32, 4)
            .expect("over-capacity Local/U8 matrix");
        assert_eq!(matrix.allocation_address() & 0xf, 0);
        assert_eq!(matrix.vectors.len(), 40);
        assert_eq!(matrix.allocation_capacity(), 66);
        assert!((0..matrix.vectors.len()).all(|index| !matrix.vectors.is_initialized(index)));
    }

    #[test]
    fn production_dense_fill_reuses_caller_candidate_allocation() {
        let read = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let qualities = [b'I'; 16];
        let reference_masks = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];
        let read_profile = DpReadProfile::initialize(DpReadProfileInput::new(
            &read,
            &read,
            &qualities,
            &qualities,
            0,
            read.len(),
            read.len() as i32,
        ));
        let scoring = Hisat2CliScoring::for_local(true);
        let profile =
            build_local_sse_u8_query_profile_data(read_profile, Orientation::Forward, &scoring)
                .expect("selected Local/U8 profile");
        let input = LocU8DenseAlignInput::new(
            read_profile,
            Orientation::Forward,
            &reference_masks,
            1,
            2,
            read.len() + 1,
        );
        let expected =
            align_local_sse_u8_dense_non_checkpoint_with_profile(input, &scoring, &profile)
                .expect("legacy Local/U8 fill")
                .candidates;
        let candidates = Vec::with_capacity(128);
        let address = candidates.as_ptr();
        let capacity = candidates.capacity();
        let mut alignment = None;

        reinitialize_local_sse_u8_dense_non_checkpoint_with_profile_reusing_candidates(
            input,
            &scoring,
            &profile,
            &mut alignment,
            candidates,
        )
        .expect("production Local/U8 fill");
        let actual = &alignment.expect("production alignment").candidates;
        assert_eq!(actual, &expected);
        assert_eq!(actual.as_ptr(), address);
        assert_eq!(actual.capacity(), capacity);
    }

    fn test_alignment(candidates: Vec<LocU8Candidate>) -> LocU8DenseAlignment {
        LocU8DenseAlignment {
            profile: LocalSseU8QueryProfileData {
                n128s: 0,
                qprof_stride: 0,
                gbar_stride: 0,
                max_pen: 0,
                max_bonus: 0,
                last_iter: 0,
                last_word: 0,
                bias: 0,
                seglen: 0,
                vectors: SimdStorage::new(),
            },
            matrix: LocU8DenseMatrix::new(4, 5).expect("test matrix shape is valid"),
            metrics: LocU8DenseMetrics::default(),
            flag: 0,
            best_score: 41,
            aligned: true,
            sse8_succeeded: true,
            i16_fallback_required: false,
            column_stop: 5,
            last_solution_column: 3,
            candidates,
            masks_initialized: true,
            zero_h_cells: 0,
        }
    }

    #[test]
    fn production_progress_takes_canonical_candidate_allocation() {
        let mut candidates = Vec::with_capacity(8);
        candidates.extend([
            LocU8Candidate {
                row: 2,
                column: 3,
                score: 41,
                fate: 0,
            },
            LocU8Candidate {
                row: 1,
                column: 2,
                score: 37,
                fate: 0,
            },
        ]);
        let expected_candidates = candidates.clone();
        let candidate_address = candidates.as_ptr();
        let candidate_capacity = candidates.capacity();
        let mut alignment = test_alignment(candidates);

        let progress = LocU8BacktraceProgress::from_alignment_production(&mut alignment)
            .expect("valid production alignment initializes progress");

        assert!(alignment.candidates.is_empty());
        assert_eq!(progress.candidates, expected_candidates);
        assert_eq!(progress.candidates.as_ptr(), candidate_address);
        assert_eq!(progress.candidates.capacity(), candidate_capacity);
        assert!(progress.completed_candidates.is_empty());
        assert_eq!(progress.completed_candidate_successes, 0);
        assert_eq!(progress.completed_candidate_failures, 0);
        assert_eq!(progress.cural, 0);
    }

    #[test]
    fn production_progress_reuses_warm_backtrace_allocations() {
        let first_candidates = vec![LocU8Candidate {
            row: 2,
            column: 3,
            score: 41,
            fate: 0,
        }];
        let mut first_alignment = test_alignment(first_candidates);
        let mut progress = LocU8BacktraceProgress::from_alignment_production(&mut first_alignment)
            .expect("valid first alignment initializes progress");

        for masks in &mut progress.masks {
            masks.reserve(8);
            masks.resize(5, u16::MAX);
        }
        progress.reset.fill(true);
        progress.branch_stack.reserve(8);
        progress.branch_stack.push(LocU8BacktraceFrame {
            edit_count: 1,
            ambiguous_edit_count: 2,
            cell_count: 3,
            row: 2,
            column: 3,
            gaps: 4,
            read_gaps: 5,
            reference_gaps: 6,
            score: LocU8BacktraceScore {
                score: 41,
                gaps: 4,
                ns: 1,
            },
            cell_type: LocU8BacktraceCellType::H,
        });
        progress.backtrace_cells.reserve(8);
        progress.backtrace_cells.push((2, 3));
        progress.completed_candidates.reserve(8);
        progress.completed_candidates.push(progress.candidates[0]);
        progress.completed_candidate_successes = 1;
        progress.completed_candidate_failures = 2;
        progress.cural = 1;
        progress.filtered_starts = 3;
        progress.filtered_scores = 4;
        progress.filtered_dominated = 5;
        progress.current_result = Some(LocU8BacktraceResult {
            score: 41,
            gaps: 1,
            ns: 2,
            raw_reference_offset: 3,
            reference_id: 0,
            reference_offset: 4,
            total_reference_len: 5,
            orientation: Orientation::Forward,
            read_len: 6,
            read_extent: 7,
            reference_extent: 8,
            trim5_soft: 9,
            trim3_soft: 10,
            trim5_hard: 11,
            trim3_hard: 12,
            reference_ns: 13,
            edits: Vec::new(),
        });
        progress.metrics = LocU8BacktraceMetrics {
            backtraces: 6,
            backtrace_cells: 7,
            backtrace_successes: 8,
            backtrace_failures: 9,
            core_rejections: 10,
            n_rejections: 11,
        };
        progress.calls = 12;

        let masks_ptr = progress.masks.as_ptr();
        let masks_capacity = progress.masks.capacity();
        let mask_rows = progress
            .masks
            .iter()
            .map(|row| (row.as_ptr(), row.capacity()))
            .collect::<Vec<_>>();
        let reset_ptr = progress.reset.as_ptr();
        let reset_capacity = progress.reset.capacity();
        let branch_stack_ptr = progress.branch_stack.as_ptr();
        let branch_stack_capacity = progress.branch_stack.capacity();
        let backtrace_cells_ptr = progress.backtrace_cells.as_ptr();
        let backtrace_cells_capacity = progress.backtrace_cells.capacity();
        let completed_candidates_ptr = progress.completed_candidates.as_ptr();
        let completed_candidates_capacity = progress.completed_candidates.capacity();

        let mut next_candidates = Vec::with_capacity(8);
        next_candidates.extend([
            LocU8Candidate {
                row: 1,
                column: 2,
                score: 37,
                fate: 0,
            },
            LocU8Candidate {
                row: 3,
                column: 4,
                score: 35,
                fate: 0,
            },
        ]);
        let expected_candidates = next_candidates.clone();
        let candidates_ptr = next_candidates.as_ptr();
        let candidates_capacity = next_candidates.capacity();
        let mut next_alignment = test_alignment(next_candidates);

        let progress = LocU8BacktraceProgress::from_alignment_production_reusing(
            &mut next_alignment,
            Some(progress),
        )
        .expect("valid warm alignment reinitializes progress");

        assert!(next_alignment.candidates.is_empty());
        assert_eq!(progress.candidates, expected_candidates);
        assert_eq!(progress.candidates.as_ptr(), candidates_ptr);
        assert_eq!(progress.candidates.capacity(), candidates_capacity);
        assert_eq!(progress.masks.as_ptr(), masks_ptr);
        assert_eq!(progress.masks.capacity(), masks_capacity);
        for (row, (row_ptr, row_capacity)) in progress.masks.iter().zip(mask_rows) {
            assert!(row.is_empty());
            assert_eq!(row.as_ptr(), row_ptr);
            assert_eq!(row.capacity(), row_capacity);
        }
        assert_eq!(progress.reset.as_ptr(), reset_ptr);
        assert_eq!(progress.reset.capacity(), reset_capacity);
        assert_eq!(progress.reset, vec![false; 4]);
        assert_eq!(progress.branch_stack.as_ptr(), branch_stack_ptr);
        assert_eq!(progress.branch_stack.capacity(), branch_stack_capacity);
        assert!(progress.branch_stack.is_empty());
        assert_eq!(progress.backtrace_cells.as_ptr(), backtrace_cells_ptr);
        assert_eq!(
            progress.backtrace_cells.capacity(),
            backtrace_cells_capacity
        );
        assert!(progress.backtrace_cells.is_empty());
        assert_eq!(
            progress.completed_candidates.as_ptr(),
            completed_candidates_ptr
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
        assert_eq!(progress.metrics, LocU8BacktraceMetrics::default());
        assert_eq!(progress.calls, 0);
    }
}
