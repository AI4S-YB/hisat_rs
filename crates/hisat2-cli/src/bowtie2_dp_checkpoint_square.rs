//! Isolated pristine `BtBranchTracer::squareFill` port.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_bt.cpp:589-1118`: `BtBranchTracer::squareFill`
//! - `aligner_bt.cpp:1136-1205`: `BtBranch::init`
//! - `sse_util.h:466-505`: `Checkpointer::scoreSquare`
//!
//! Production adapters and tests feed it pristine C++ checkpoint snapshots.

#[cfg(not(test))]
pub use crate::bowtie2_dp_checkpoint_score_table::DpCheckpointSubstitutionScoring;
#[cfg(not(test))]
use crate::bowtie2_dp_checkpoint_score_table::cxx_i16_from_wide;
use std::collections::BTreeSet;

#[cfg(test)]
pub trait DpCheckpointSubstitutionScoring {
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64;
}

#[cfg(test)]
const fn cxx_i16_from_wide(value: i64) -> i16 {
    value as i16
}

pub const SQUARE_MIN_I16: i16 = i16::MIN;
pub const SQUARE_MIN_I64: i64 = i64::MIN;
pub const SQUARE_SENTINEL_I64: i64 = -9_223_372_036_854_775_000;
pub const SQUARE_SENTINEL_I32: i32 = -2_000_000_000;

const CHECKPOINT_COLUMN_STRIDE: usize = 4;
const U8_LANES: usize = 16;
const I16_LANES: usize = 8;
const READ_DNA: &[u8; 5] = b"ACGTN";
const MASK_TO_DNA: &[u8; 17] = b"?ACMGRSVTWYHKDBNN";

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SquareCpQuad {
    pub scores: [i16; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquareScoreWidth {
    U8,
    I16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquareAlignmentMode {
    EndToEnd,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareScoring {
    pub mode: SquareAlignmentMode,
    pub match_bonus: i16,
    pub mismatch_penalty: i16,
    pub n_penalty: i16,
    pub read_gap_constant: i16,
    pub reference_gap_constant: i16,
    pub read_gap_linear: i16,
    pub reference_gap_linear: i16,
    pub gap_barrier: usize,
}

impl SquareScoring {
    pub const fn read_gap_open(self) -> i16 {
        self.read_gap_constant + self.read_gap_linear
    }

    pub const fn read_gap_extend(self) -> i16 {
        self.read_gap_linear
    }

    pub const fn reference_gap_open(self) -> i16 {
        self.reference_gap_constant + self.reference_gap_linear
    }

    pub const fn reference_gap_extend(self) -> i16 {
        self.reference_gap_linear
    }

    pub const fn monotone(self) -> bool {
        matches!(self.mode, SquareAlignmentMode::EndToEnd)
    }

    pub const fn local(self) -> bool {
        matches!(self.mode, SquareAlignmentMode::Local)
    }

    pub fn score(self, read_base: u8, reference_mask: u8, _quality: u8) -> i16 {
        assert!(reference_mask <= 16);
        if read_base > 3 || reference_mask > 15 {
            -self.n_penalty
        } else if (reference_mask & (1u8 << read_base)) != 0 {
            self.match_bonus
        } else {
            -self.mismatch_penalty
        }
    }
}

impl DpCheckpointSubstitutionScoring for SquareScoring {
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        i64::from(self.score(read_code, reference_mask, phred_quality))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquareCheckpointer {
    pub score_width: SquareScoreWidth,
    pub period_pow2: usize,
    pub period: usize,
    pub low_mask: usize,
    pub row_count: usize,
    pub column_count: usize,
    pub perfect_score: i64,
    pub local: bool,
    pub low_column: usize,
    pub high_column: usize,
    pub vector_iterations: usize,
    pub rows: Vec<SquareCpQuad>,
    pub column_bytes: Vec<u8>,
}

impl SquareCheckpointer {
    pub fn score_square(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        assert!(row < self.row_count);
        assert!(column < self.column_count);
        assert!(logical_hef < 3);

        if (row & self.low_mask) == self.low_mask && logical_hef != 1 {
            let index = (row >> self.period_pow2) * self.column_count + column;
            return decode_stored_i16(self.rows[index].scores[logical_hef]);
        }

        let raw_plane = match logical_hef {
            0 => 2,
            1 => 0,
            2 => 1,
            _ => unreachable!(),
        };
        assert_eq!(self.low_mask, column & self.low_mask);
        self.decode_checkpoint_column(column >> self.period_pow2, row, raw_plane)
    }

    fn previous_column_pair(&self, xdiv: usize, row: usize) -> (i16, i16) {
        assert!(xdiv > 0);
        match (self.score_width, self.local) {
            (SquareScoreWidth::U8, false) => {
                let e = self.raw_u8_checkpoint_column(xdiv - 1, row, 0);
                let h = self.raw_u8_checkpoint_column(xdiv - 1, row, 2);
                (decode_ee_u8_to_i16(h), decode_ee_u8_to_i16(e))
            }
            (SquareScoreWidth::U8, true) => {
                let e = self.raw_u8_checkpoint_column(xdiv - 1, row, 0);
                let h = self.raw_u8_checkpoint_column(xdiv - 1, row, 2);
                (i16::from(h), i16::from(e))
            }
            (SquareScoreWidth::I16, false) => {
                let e = self.raw_i16_checkpoint_column(xdiv - 1, row, 0);
                let h = self.raw_i16_checkpoint_column(xdiv - 1, row, 2);
                (decode_ee_i16_to_i16(h), decode_ee_i16_to_i16(e))
            }
            (SquareScoreWidth::I16, true) => {
                let e = self.raw_i16_checkpoint_column(xdiv - 1, row, 0);
                let h = self.raw_i16_checkpoint_column(xdiv - 1, row, 2);
                (decode_local_i16_to_i16(h), decode_local_i16_to_i16(e))
            }
        }
    }

    fn decode_checkpoint_column(&self, column_div: usize, row: usize, raw_plane: usize) -> i64 {
        match (self.score_width, self.local) {
            (SquareScoreWidth::U8, false) => {
                decode_ee_u8_to_i64(self.raw_u8_checkpoint_column(column_div, row, raw_plane))
            }
            (SquareScoreWidth::U8, true) => {
                i64::from(self.raw_u8_checkpoint_column(column_div, row, raw_plane))
            }
            (SquareScoreWidth::I16, false) => {
                decode_ee_i16_to_i64(self.raw_i16_checkpoint_column(column_div, row, raw_plane))
            }
            (SquareScoreWidth::I16, true) => {
                i64::from(self.raw_i16_checkpoint_column(column_div, row, raw_plane)) + 0x8000
            }
        }
    }

    fn raw_u8_checkpoint_column(&self, column_div: usize, row: usize, raw_plane: usize) -> u8 {
        let word_index = column_div * self.words_per_column()
            + (row % self.vector_iterations) * CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        assert!(lane < U8_LANES);
        self.column_bytes[word_index * U8_LANES + lane]
    }

    fn raw_i16_checkpoint_column(&self, column_div: usize, row: usize, raw_plane: usize) -> i16 {
        let word_index = column_div * self.words_per_column()
            + (row % self.vector_iterations) * CHECKPOINT_COLUMN_STRIDE
            + raw_plane;
        let lane = row / self.vector_iterations;
        assert!(lane < I16_LANES);
        let byte_index = word_index * U8_LANES + lane * 2;
        i16::from_le_bytes([
            self.column_bytes[byte_index],
            self.column_bytes[byte_index + 1],
        ])
    }

    pub const fn words_per_column(&self) -> usize {
        self.vector_iterations * CHECKPOINT_COLUMN_STRIDE
    }
}

/// Read-only subset of C++ `Checkpointer` used by `BtBranchTracer::squareFill`.
///
/// Production gather outputs implement this view directly so square backtrace
/// can borrow their native checkpoint storage without converting or cloning it.
pub trait SquareCheckpointerView {
    fn period_pow2(&self) -> usize;
    fn period(&self) -> usize;
    fn low_mask(&self) -> usize;
    fn row_count(&self) -> usize;
    fn column_count(&self) -> usize;
    fn low_column(&self) -> usize;
    fn high_column(&self) -> usize;
    fn row_quad(&self, index: usize) -> SquareCpQuad;
    fn previous_column_pair(&self, column_div: usize, row: usize) -> (i16, i16);
    fn score_square(&self, row: usize, column: usize, logical_hef: usize) -> i64;
}

impl SquareCheckpointerView for SquareCheckpointer {
    fn period_pow2(&self) -> usize {
        self.period_pow2
    }

    fn period(&self) -> usize {
        self.period
    }

    fn low_mask(&self) -> usize {
        self.low_mask
    }

    fn row_count(&self) -> usize {
        self.row_count
    }

    fn column_count(&self) -> usize {
        self.column_count
    }

    fn low_column(&self) -> usize {
        self.low_column
    }

    fn high_column(&self) -> usize {
        self.high_column
    }

    fn row_quad(&self, index: usize) -> SquareCpQuad {
        self.rows[index]
    }

    fn previous_column_pair(&self, column_div: usize, row: usize) -> (i16, i16) {
        SquareCheckpointer::previous_column_pair(self, column_div, row)
    }

    fn score_square(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        SquareCheckpointer::score_square(self, row, column, logical_hef)
    }
}

impl<T: SquareCheckpointerView + ?Sized> SquareCheckpointerView for &T {
    fn period_pow2(&self) -> usize {
        (**self).period_pow2()
    }

    fn period(&self) -> usize {
        (**self).period()
    }

    fn low_mask(&self) -> usize {
        (**self).low_mask()
    }

    fn row_count(&self) -> usize {
        (**self).row_count()
    }

    fn column_count(&self) -> usize {
        (**self).column_count()
    }

    fn low_column(&self) -> usize {
        (**self).low_column()
    }

    fn high_column(&self) -> usize {
        (**self).high_column()
    }

    fn row_quad(&self, index: usize) -> SquareCpQuad {
        (**self).row_quad(index)
    }

    fn previous_column_pair(&self, column_div: usize, row: usize) -> (i16, i16) {
        (**self).previous_column_pair(column_div, row)
    }

    fn score_square(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        (**self).score_square(row, column, logical_hef)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareProblem<B = Vec<u8>, C = SquareCheckpointer> {
    pub query: B,
    pub qualities: B,
    pub reference_masks: B,
    pub scoring: SquareScoring,
    pub checkpointer: C,
    pub target_score: i64,
}

impl<B: AsRef<[u8]>, C> SquareProblem<B, C> {
    pub fn query_len(&self) -> usize {
        self.query.as_ref().len()
    }

    pub fn reference_len(&self) -> usize {
        self.reference_masks.as_ref().len()
    }
}

impl<'a, C: SquareCheckpointerView + ?Sized> SquareProblem<&'a [u8], &'a C> {
    pub const fn borrowed(
        query: &'a [u8],
        qualities: &'a [u8],
        reference_masks: &'a [u8],
        scoring: SquareScoring,
        checkpointer: &'a C,
        target_score: i64,
    ) -> Self {
        Self {
            query,
            qualities,
            reference_masks,
            scoring,
            checkpointer,
            target_score,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareFillRequest {
    pub row: i64,
    pub column: i64,
    pub hef: i32,
    pub target_score: i64,
    pub final_target_score: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareFillOutcome {
    pub row_new: i64,
    pub column_new: i64,
    pub hef_new: i32,
    pub target_new: i64,
    pub done: bool,
    pub abort: bool,
}

impl Default for SquareFillOutcome {
    fn default() -> Self {
        Self {
            row_new: SQUARE_SENTINEL_I64,
            column_new: SQUARE_SENTINEL_I64,
            hef_new: SQUARE_SENTINEL_I32,
            target_new: SQUARE_SENTINEL_I64,
            done: false,
            abort: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquareEditType {
    ReadGap = 1,
    ReferenceGap = 2,
    Mismatch = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareEdit {
    pub initialized: bool,
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
    pub edit_type: u8,
}

impl SquareEdit {
    pub const fn uninitialized() -> Self {
        Self {
            initialized: false,
            position: u32::MAX,
            reference_character: 0,
            read_character: 0,
            edit_type: 0,
        }
    }

    pub const fn new(
        position: u32,
        reference_character: u8,
        read_character: u8,
        edit_type: SquareEditType,
    ) -> Self {
        Self {
            initialized: true,
            position,
            reference_character,
            read_character,
            edit_type: edit_type as u8,
        }
    }

    pub const fn is_mismatch(self) -> bool {
        self.initialized && self.edit_type == SquareEditType::Mismatch as u8
    }

    pub const fn is_read_gap(self) -> bool {
        self.initialized && self.edit_type == SquareEditType::ReadGap as u8
    }

    pub const fn is_reference_gap(self) -> bool {
        self.initialized && self.edit_type == SquareEditType::ReferenceGap as u8
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquareBranch {
    pub parent_id: usize,
    pub penalty: i64,
    pub score_start: i64,
    pub score_end: i64,
    pub len: usize,
    pub row: i64,
    pub column: i64,
    pub edit: SquareEdit,
    pub root: bool,
    pub curtailed: bool,
}

impl Default for SquareBranch {
    fn default() -> Self {
        Self {
            parent_id: 0,
            penalty: 0,
            score_start: 0,
            score_end: 0,
            len: 0,
            row: 0,
            column: 0,
            edit: SquareEdit::uninitialized(),
            root: false,
            curtailed: false,
        }
    }
}

impl SquareBranch {
    #[allow(clippy::too_many_arguments)]
    fn init<B: AsRef<[u8]>, C: SquareCheckpointerView>(
        &mut self,
        problem: &SquareProblem<B, C>,
        parent_id: usize,
        penalty: i64,
        score_end: i64,
        row: i64,
        column: i64,
        edit: SquareEdit,
        hef: i32,
        root: bool,
        extend: bool,
    ) {
        self.score_end = score_end;
        self.penalty = penalty;
        self.score_start = self.score_end;
        self.row = row;
        self.column = column;
        self.parent_id = parent_id;
        self.edit = edit;
        self.root = root;
        self.curtailed = false;
        assert!(!self.root || parent_id == 0);
        assert!(row < problem.query_len() as i64);
        assert!(column < problem.reference_len() as i64);

        let mut rowc = row;
        let mut colc = column;
        self.len = 0;
        if edit.is_mismatch() {
            rowc -= 1;
            colc -= 1;
            self.len = 1;
        }

        if extend {
            let match_score = i64::from(problem.scoring.match_bonus);
            while rowc >= 0 && colc >= 0 {
                let reference_mask = problem.reference_masks.as_ref()[colc as usize];
                assert!(reference_mask <= 16);
                let read_base = problem.query.as_ref()[rowc as usize];
                let matches = (reference_mask & (1u8 << read_base)) != 0;
                if !matches {
                    break;
                }
                self.score_start += match_score;
                if rowc - 1 >= 0
                    && colc - 1 >= 0
                    && square_is_triangle_checkpointed(
                        &problem.checkpointer,
                        (rowc - 1) as usize,
                        (colc - 1) as usize,
                    )
                {
                    let checkpoint_score = problem.checkpointer.score_square(
                        (rowc - 1) as usize,
                        (colc - 1) as usize,
                        hef as usize,
                    );
                    if checkpoint_score + self.score_start < problem.target_score {
                        self.curtailed = true;
                        break;
                    }
                }
                rowc -= 1;
                colc -= 1;
            }
        }

        self.len = usize::try_from(row - rowc).expect("branch length is nonnegative");
        assert!(self.len as i64 <= self.row + 1);
        assert!(self.len as i64 <= self.column + 1);
    }

    pub fn is_solution<B: AsRef<[u8]>, C: SquareCheckpointerView>(
        &self,
        problem: &SquareProblem<B, C>,
    ) -> bool {
        self.score_start == problem.target_score
            && (!problem.scoring.monotone() || self.ends_in_first_row())
    }

    pub fn ends_in_first_row(&self) -> bool {
        self.len as i64 == self.row + 1
    }

    pub fn uppermost_row(&self) -> usize {
        assert!(self.row + 1 >= self.len as i64);
        (self.row + 1 - self.len as i64) as usize
    }

    pub fn leftmost_column(&self) -> usize {
        assert!(self.column + 1 >= self.len as i64);
        (self.column + 1 - self.len as i64) as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquareBranchTracer<B = Vec<u8>, C = SquareCheckpointer> {
    pub problem: SquareProblem<B, C>,
    pub square: Vec<SquareCpQuad>,
    pub branches: Vec<SquareBranch>,
    pub solutions: Vec<usize>,
    pub saw_cells: Vec<BTreeSet<i64>>,
}

impl<B: AsRef<[u8]>, C: SquareCheckpointerView> SquareBranchTracer<B, C> {
    pub fn new(problem: SquareProblem<B, C>) -> Self {
        let reference_len = problem.reference_len();
        Self {
            problem,
            square: Vec::new(),
            branches: Vec::new(),
            solutions: Vec::new(),
            saw_cells: vec![BTreeSet::new(); reference_len],
        }
    }

    pub fn begin_backtrace(&mut self, target_score: i64) {
        self.problem.target_score = target_score;
        self.branches.clear();
        self.solutions.clear();
        for column in &mut self.saw_cells {
            column.clear();
        }
    }

    pub fn square_fill(&mut self, request: SquareFillRequest) -> SquareFillOutcome {
        let scoring = self.problem.scoring;
        self.square_fill_with_scoring(request, &scoring)
    }

    pub fn square_fill_with_scoring<S>(
        &mut self,
        request: SquareFillRequest,
        substitution_scoring: &S,
    ) -> SquareFillOutcome
    where
        S: DpCheckpointSubstitutionScoring + ?Sized,
    {
        assert!(request.row >= 0);
        assert!(request.column >= 0);
        assert!((0..=2).contains(&request.hef));
        assert!(request.row < self.problem.query_len() as i64);
        assert!(request.column < self.problem.reference_len() as i64);

        let mut outcome = SquareFillOutcome::default();
        let row = request.row;
        let column = request.column;
        let checkpointer = &self.problem.checkpointer;
        assert!(self.problem.reference_len() <= self.saw_cells.len());
        assert!(column <= checkpointer.high_column() as i64);
        assert!(column >= checkpointer.low_column() as i64);
        assert!(checkpointer.period() >= 2);

        let mut xmod = (column as usize) & checkpointer.low_mask();
        let mut ymod = (row as usize) & checkpointer.low_mask();
        let xdiv = (column as usize) >> checkpointer.period_pow2();
        let ydiv = (row as usize) >> checkpointer.period_pow2();
        let square_columns = xmod + 1;
        let square_rows = ymod + 1;
        self.square
            .resize(square_columns * square_rows, SquareCpQuad::default());

        let upper = ydiv == 0;
        let scoring = self.problem.scoring;
        let local = scoring.local();
        let period = checkpointer.period();
        let row_count = checkpointer.row_count();
        let column_count = checkpointer.column_count();
        assert_eq!(self.problem.query_len(), row_count);
        assert_eq!(self.problem.reference_len(), column_count);

        let xedge = xdiv * period;
        let yedge = ydiv * period;
        let mut yi = yedge;
        let mut square_index = 0usize;
        let mut h_diag_last_row = SQUARE_MIN_I16;

        for i in 0..=ymod {
            assert!(yi < row_count);
            let mut xi = xedge;
            let from_end = self.problem.query_len() - yi - 1;
            let allow_gaps = from_end >= scoring.gap_barrier && yi >= scoring.gap_barrier;
            let query_character = self.problem.query.as_ref()[yi];
            let query_quality = self.problem.qualities.as_ref()[yi];
            assert!(query_quality >= 33);
            let mut h_left_last = SQUARE_MIN_I16;
            let mut e_left_last = SQUARE_MIN_I16;

            for j in 0..=xmod {
                assert!(xi < column_count);
                let reference_character = self.problem.reference_masks.as_ref()[xi];
                assert!(reference_character <= 16);
                let diagonal_score = cxx_i16_from_wide(substitution_scoring.score_wide(
                    query_character,
                    reference_character,
                    query_quality - 33,
                ));

                let mut h_left = SQUARE_MIN_I16;
                let mut e_left = SQUARE_MIN_I16;
                let mut h_diag = SQUARE_MIN_I16;
                let mut h_up_candidate = SQUARE_MIN_I16;
                let mut f_up_candidate = SQUARE_MIN_I16;
                let mut h_left_candidate = SQUARE_MIN_I16;
                let mut e_left_candidate = SQUARE_MIN_I16;
                let mut h_diag_candidate = SQUARE_MIN_I16;

                if yi == 0 {
                    h_diag = 0;
                } else if xi == 0 {
                    if local {
                        h_diag = 0;
                    }
                } else if i == 0 && j == 0 {
                    let row_base = (ydiv - 1) * column_count + xdiv * period;
                    h_diag = checkpointer.row_quad(row_base - 1).scores[0];
                } else if j == 0 {
                    h_diag = h_diag_last_row;
                } else {
                    h_diag = self
                        .up_quad(i, j - 1, square_columns, upper, ydiv, xdiv, period)
                        .scores[0];
                }

                if j == 0 && xi > 0 {
                    let (decoded_h_left, decoded_e_left) =
                        checkpointer.previous_column_pair(xdiv, yi);
                    h_left = decoded_h_left;
                    e_left = decoded_e_left;
                    h_diag_last_row = h_left;
                }

                if allow_gaps {
                    if j == 0 && xi > 0 {
                        h_left_candidate = h_left;
                        e_left_candidate = e_left;
                        if h_left_candidate != SQUARE_MIN_I16 {
                            h_left_candidate =
                                cpp_i16_sub(h_left_candidate, scoring.read_gap_open());
                        }
                        if e_left_candidate != SQUARE_MIN_I16 {
                            e_left_candidate =
                                cpp_i16_sub(e_left_candidate, scoring.read_gap_extend());
                        }
                    } else if xi > 0 {
                        if h_left_last != SQUARE_MIN_I16 {
                            h_left = h_left_last;
                            h_left_candidate = cpp_i16_sub(h_left, scoring.read_gap_open());
                        }
                        if e_left_last != SQUARE_MIN_I16 {
                            e_left = e_left_last;
                            e_left_candidate = cpp_i16_sub(e_left, scoring.read_gap_extend());
                        }
                    }

                    if yi > 0 {
                        let up = self.up_quad(i, j, square_columns, upper, ydiv, xdiv, period);
                        if up.scores[0] > SQUARE_MIN_I16 {
                            let h_up = up.scores[0];
                            h_up_candidate = cpp_i16_sub(h_up, scoring.reference_gap_open());
                        }
                        if up.scores[2] > SQUARE_MIN_I16 {
                            let f_up = up.scores[2];
                            f_up_candidate = cpp_i16_sub(f_up, scoring.reference_gap_extend());
                        }
                    }

                    if local {
                        h_up_candidate = h_up_candidate.max(0);
                        f_up_candidate = f_up_candidate.max(0);
                        h_left_candidate = h_left_candidate.max(0);
                        e_left_candidate = e_left_candidate.max(0);
                    }
                }

                if h_diag > SQUARE_MIN_I16 {
                    h_diag_candidate = cpp_i16_add(h_diag, diagonal_score);
                }
                if local {
                    h_diag_candidate = h_diag_candidate.max(0);
                }

                let mut mask = 0i16;
                let mut best_score = h_diag_candidate;
                if i64::from(h_diag_candidate) > SQUARE_MIN_I64 {
                    mask = 1;
                }
                if xi > 0
                    && h_left_candidate >= best_score
                    && i64::from(h_left_candidate) > SQUARE_MIN_I64
                {
                    if h_left_candidate > best_score {
                        mask = 0;
                    }
                    mask |= 2;
                    best_score = h_left_candidate;
                }
                if xi > 0
                    && e_left_candidate >= best_score
                    && i64::from(e_left_candidate) > SQUARE_MIN_I64
                {
                    if e_left_candidate > best_score {
                        mask = 0;
                    }
                    mask |= 4;
                    best_score = e_left_candidate;
                }
                if yi > 0
                    && h_up_candidate >= best_score
                    && i64::from(h_up_candidate) > SQUARE_MIN_I64
                {
                    if h_up_candidate > best_score {
                        mask = 0;
                    }
                    mask |= 8;
                    best_score = h_up_candidate;
                }
                if yi > 0
                    && f_up_candidate >= best_score
                    && i64::from(f_up_candidate) > SQUARE_MIN_I64
                {
                    if f_up_candidate > best_score {
                        mask = 0;
                    }
                    mask |= 16;
                    best_score = f_up_candidate;
                }

                let mut e_best = h_left_candidate;
                if xi > 0 {
                    if h_left_candidate >= e_left_candidate
                        && i64::from(h_left_candidate) > SQUARE_MIN_I64
                    {
                        if h_left_candidate == e_left_candidate {
                            mask |= 64;
                        }
                        mask |= 32;
                    } else if i64::from(e_left_candidate) > SQUARE_MIN_I64 {
                        e_best = e_left_candidate;
                        mask |= 64;
                    }
                }
                if e_best > best_score {
                    best_score = e_best;
                    mask &= !31;
                }

                let mut f_best = h_up_candidate;
                if yi > 0 {
                    if h_up_candidate >= f_up_candidate
                        && i64::from(h_up_candidate) > SQUARE_MIN_I64
                    {
                        if h_up_candidate == f_up_candidate {
                            mask |= 256;
                        }
                        mask |= 128;
                    } else if i64::from(f_up_candidate) > SQUARE_MIN_I64 {
                        f_best = f_up_candidate;
                        mask |= 256;
                    }
                }
                if f_best > best_score {
                    best_score = f_best;
                    mask &= !127;
                }

                let destination = square_index + j;
                self.square[destination].scores[0] = best_score;
                self.square[destination].scores[1] = e_best;
                self.square[destination].scores[2] = f_best;
                self.square[destination].scores[3] = mask;
                h_left_last = best_score;
                e_left_last = e_best;
                xi += 1;
            }

            square_index += square_columns;
            yi += 1;
        }

        assert_eq!(
            request.target_score,
            i64::from(self.square[ymod * square_columns + xmod].scores[request.hef as usize])
        );

        let mut rowc = row;
        let mut colc = column;
        let mut hefc = request.hef;
        let curid;
        if self.branches.is_empty() {
            if !self.check_row_col(rowc, colc, &mut outcome.abort) {
                return outcome;
            }
            curid = self.alloc_branch();
            assert_eq!(curid, 0);
            let edit = SquareEdit::uninitialized();
            self.init_branch(curid, 0, 0, 0, rowc, colc, edit, 0, true, false);
            self.branches[curid].len = 0;
        } else {
            curid = self.branches.len() - 1;
        }
        let mut curid = curid;
        let mut ymod_times_columns = ymod * square_columns;

        loop {
            let current = ymod_times_columns + xmod;
            let mask = i32::from(self.square[current].scores[3]);
            assert!(mask > 0);
            let mut selection = -1;
            if hefc == 0 {
                if (mask & 1) != 0 {
                    selection = 0;
                } else if (mask & 8) != 0 {
                    selection = 3;
                } else if (mask & 16) != 0 {
                    selection = 4;
                } else if (mask & 2) != 0 {
                    selection = 1;
                } else if (mask & 4) != 0 {
                    selection = 2;
                }
            } else if hefc == 1 {
                if (mask & 32) != 0 {
                    selection = 5;
                } else if (mask & 64) != 0 {
                    selection = 6;
                }
            } else {
                assert_eq!(hefc, 2);
                if (mask & 128) != 0 {
                    selection = 7;
                } else if (mask & 256) != 0 {
                    selection = 8;
                }
            }
            assert!(selection >= 0);

            let query_character = self.problem.query.as_ref()[rowc as usize];
            let query_quality = self.problem.qualities.as_ref()[rowc as usize];
            let reference_character = self.problem.reference_masks.as_ref()[colc as usize];
            assert!(reference_character <= 16);
            let mut xexit = false;
            let mut yexit = false;

            if selection == 0 {
                let diagonal_score = cxx_i16_from_wide(substitution_scoring.score_wide(
                    query_character,
                    reference_character,
                    query_quality - 33,
                ));
                if (reference_character & (1u8 << query_character)) == 0 {
                    let mut branch_id = curid;
                    let empty = self.branches[curid].len == 0 && curid == 0;
                    if !empty {
                        branch_id = self.alloc_branch();
                    }
                    let edit = SquareEdit::new(
                        rowc as u32,
                        MASK_TO_DNA[reference_character as usize],
                        READ_DNA[query_character as usize],
                        SquareEditType::Mismatch,
                    );
                    assert!(diagonal_score < 0);
                    let score_end = self.branches[curid].score_start + i64::from(diagonal_score);
                    self.init_branch(
                        branch_id,
                        curid,
                        -i64::from(diagonal_score),
                        score_end,
                        rowc,
                        colc,
                        edit,
                        hefc,
                        empty,
                        false,
                    );
                    curid = branch_id;
                } else {
                    self.branches[curid].score_start += i64::from(diagonal_score);
                    self.branches[curid].len += 1;
                    assert!(self.branches[curid].len as i64 <= self.branches[curid].row + 1);
                }
                if xmod == 0 {
                    xexit = true;
                }
                if ymod == 0 {
                    yexit = true;
                }
                rowc -= 1;
                ymod = ymod.wrapping_sub(1);
                ymod_times_columns = ymod_times_columns.wrapping_sub(square_columns);
                colc -= 1;
                xmod = xmod.wrapping_sub(1);
                hefc = 0;
            } else if (1..=2).contains(&selection) || (5..=6).contains(&selection) {
                assert!(colc > 0);
                let branch_id = self.alloc_branch();
                let edit = SquareEdit::new(
                    (rowc + 1) as u32,
                    MASK_TO_DNA[reference_character as usize],
                    b'-',
                    SquareEditType::ReadGap,
                );
                let mut gap_penalty = i64::from(self.problem.scoring.read_gap_open());
                if self.branches[curid].len == 0 && self.branches[curid].edit.is_read_gap() {
                    gap_penalty = i64::from(self.problem.scoring.read_gap_extend());
                }
                let score_end = self.branches[curid].score_start - gap_penalty;
                self.init_branch(
                    branch_id,
                    curid,
                    gap_penalty,
                    score_end,
                    rowc,
                    colc - 1,
                    edit,
                    hefc,
                    false,
                    false,
                );
                if xmod == 0 {
                    xexit = true;
                }
                colc -= 1;
                xmod = xmod.wrapping_sub(1);
                curid = branch_id;
                if selection == 1 || selection == 5 {
                    hefc = 0;
                } else {
                    hefc = 1;
                }
            } else {
                assert!(rowc > 0);
                let branch_id = self.alloc_branch();
                let edit = SquareEdit::new(
                    rowc as u32,
                    b'-',
                    READ_DNA[query_character as usize],
                    SquareEditType::ReferenceGap,
                );
                let mut gap_penalty = i64::from(self.problem.scoring.reference_gap_open());
                if self.branches[curid].len == 0 && self.branches[curid].edit.is_reference_gap() {
                    gap_penalty = i64::from(self.problem.scoring.reference_gap_extend());
                }
                let score_end = self.branches[curid].score_start - gap_penalty;
                self.init_branch(
                    branch_id,
                    curid,
                    gap_penalty,
                    score_end,
                    rowc - 1,
                    colc,
                    edit,
                    hefc,
                    false,
                    false,
                );
                if ymod == 0 {
                    yexit = true;
                }
                rowc -= 1;
                ymod = ymod.wrapping_sub(1);
                ymod_times_columns = ymod_times_columns.wrapping_sub(square_columns);
                curid = branch_id;
                if selection == 3 || selection == 7 {
                    hefc = 0;
                } else {
                    hefc = 2;
                }
            }

            if !self.check_row_col(rowc, colc, &mut outcome.abort) {
                return outcome;
            }

            let current_new = if !xexit && !yexit {
                Some(ymod_times_columns + xmod)
            } else {
                None
            };
            if colc < 0
                || rowc < 0
                || current_new
                    .map(|index| local && self.square[index].scores[0] == 0)
                    .unwrap_or(false)
            {
                outcome.done = true;
                assert!(self.branches[curid].is_solution(&self.problem));
                self.add_solution(curid);
                return outcome;
            }

            assert!(!xexit || hefc == 0 || hefc == 1);
            assert!(!yexit || hefc == 0 || hefc == 2);
            if xexit || yexit {
                outcome.row_new = rowc;
                outcome.column_new = colc;
                outcome.hef_new = hefc;
                outcome.done = false;
                if rowc < 0 || colc < 0 {
                    assert!(local);
                    outcome.target_new = 0;
                } else {
                    outcome.target_new = self.problem.checkpointer.score_square(
                        rowc as usize,
                        colc as usize,
                        hefc as usize,
                    );
                    assert!(local || outcome.target_new >= request.target_score);
                    assert!(local || outcome.target_new >= request.final_target_score);
                }
                if local && outcome.target_new == 0 {
                    assert_eq!(hefc, 0);
                    outcome.done = true;
                    assert!(self.branches[curid].is_solution(&self.problem));
                    self.add_solution(curid);
                }
                assert!((outcome.row_new >= 0 && outcome.column_new >= 0) || outcome.done);
                return outcome;
            }
        }
    }

    fn up_quad(
        &self,
        square_row: usize,
        square_column: usize,
        square_columns: usize,
        upper: bool,
        ydiv: usize,
        xdiv: usize,
        period: usize,
    ) -> SquareCpQuad {
        if square_row == 0 {
            assert!(!upper);
            let row_base = (ydiv - 1) * self.problem.checkpointer.column_count() + xdiv * period;
            self.problem.checkpointer.row_quad(row_base + square_column)
        } else {
            self.square[(square_row - 1) * square_columns + square_column]
        }
    }

    fn alloc_branch(&mut self) -> usize {
        self.branches.push(SquareBranch::default());
        self.branches.len() - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn init_branch(
        &mut self,
        branch_id: usize,
        parent_id: usize,
        penalty: i64,
        score_end: i64,
        row: i64,
        column: i64,
        edit: SquareEdit,
        hef: i32,
        root: bool,
        extend: bool,
    ) {
        self.branches[branch_id].init(
            &self.problem,
            parent_id,
            penalty,
            score_end,
            row,
            column,
            edit,
            hef,
            root,
            extend,
        );
    }

    fn check_row_col(&mut self, row: i64, column: i64, abort: &mut bool) -> bool {
        if row >= 0 && column >= 0 {
            let column_index = column as usize;
            if !self.saw_cells[column_index].insert(row) {
                *abort = true;
                return false;
            }
        }
        true
    }

    fn add_solution(&mut self, branch_id: usize) {
        assert!(self.branches[branch_id].is_solution(&self.problem));
        self.solutions.push(branch_id);
    }

    pub fn saw_cell_pairs(&self) -> Vec<(usize, i64)> {
        let mut pairs = Vec::new();
        for (column, rows) in self.saw_cells.iter().enumerate() {
            for row in rows {
                pairs.push((column, *row));
            }
        }
        pairs
    }
}

fn cpp_i16_add(left: i16, right: i16) -> i16 {
    (i64::from(left) + i64::from(right)) as i16
}

fn cpp_i16_sub(left: i16, right: i16) -> i16 {
    (i64::from(left) - i64::from(right)) as i16
}

fn decode_ee_u8_to_i16(raw: u8) -> i16 {
    if raw == 0 {
        SQUARE_MIN_I16
    } else {
        i16::from(raw) - 0xff
    }
}

fn decode_ee_u8_to_i64(raw: u8) -> i64 {
    if raw == 0 {
        SQUARE_MIN_I64
    } else {
        i64::from(raw) - 0xff
    }
}

fn decode_ee_i16_to_i16(raw: i16) -> i16 {
    if raw == SQUARE_MIN_I16 {
        SQUARE_MIN_I16
    } else {
        raw - 0x7fff
    }
}

fn decode_ee_i16_to_i64(raw: i16) -> i64 {
    if raw == SQUARE_MIN_I16 {
        SQUARE_MIN_I64
    } else {
        i64::from(raw) - 0x7fff
    }
}

fn decode_local_i16_to_i16(raw: i16) -> i16 {
    (i64::from(raw) + 0x8000) as i16
}

fn decode_stored_i16(score: i16) -> i64 {
    if score == SQUARE_MIN_I16 {
        SQUARE_MIN_I64
    } else {
        i64::from(score)
    }
}

fn square_is_triangle_checkpointed(
    checkpointer: &(impl SquareCheckpointerView + ?Sized),
    row: usize,
    column: usize,
) -> bool {
    let remainder = (row + column) & checkpointer.low_mask();
    remainder >= checkpointer.period() - 2
}

#[cfg(test)]
mod tests {
    use super::{
        SquareAlignmentMode, SquareBranchTracer, SquareCheckpointer, SquareCpQuad, SquareProblem,
        SquareScoreWidth, SquareScoring,
    };

    #[test]
    fn square_cp_quad_matches_cpp_layout() {
        assert_eq!(std::mem::size_of::<SquareCpQuad>(), 8);
        assert_eq!(std::mem::align_of::<SquareCpQuad>(), 2);
    }

    #[test]
    fn borrowed_problem_and_tracer_retain_source_backing_addresses() {
        let query = vec![0_u8, 1];
        let qualities = vec![33_u8, 34];
        let reference_masks = vec![1_u8, 2];
        let checkpointer = SquareCheckpointer {
            score_width: SquareScoreWidth::U8,
            period_pow2: 1,
            period: 2,
            low_mask: 1,
            row_count: query.len(),
            column_count: reference_masks.len(),
            perfect_score: 0,
            local: false,
            low_column: 0,
            high_column: reference_masks.len() - 1,
            vector_iterations: 1,
            rows: Vec::new(),
            column_bytes: Vec::new(),
        };
        let scoring = SquareScoring {
            mode: SquareAlignmentMode::EndToEnd,
            match_bonus: 0,
            mismatch_penalty: 2,
            n_penalty: 1,
            read_gap_constant: 3,
            reference_gap_constant: 3,
            read_gap_linear: 1,
            reference_gap_linear: 1,
            gap_barrier: 0,
        };

        let problem = SquareProblem::borrowed(
            &query,
            &qualities,
            &reference_masks,
            scoring,
            &checkpointer,
            0,
        );
        let copied_problem = problem;
        let tracer = SquareBranchTracer::new(copied_problem);

        assert_eq!(tracer.problem.query.as_ptr(), query.as_ptr());
        assert_eq!(tracer.problem.qualities.as_ptr(), qualities.as_ptr());
        assert_eq!(
            tracer.problem.reference_masks.as_ptr(),
            reference_masks.as_ptr()
        );
        assert!(std::ptr::eq(tracer.problem.checkpointer, &checkpointer));
    }
}
