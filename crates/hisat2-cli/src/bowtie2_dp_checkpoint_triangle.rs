//! Pristine `BtBranchTracer::triangleFill` core.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_bt.cpp:39-586`: `BtBranchTracer::triangleFill`
//! - `aligner_bt.cpp:1120-1185`: `BtBranch::init`
//! - `aligner_bt.h:339-531`: `BtBranch` state and `isSolution`
//! - `sse_util.h:433-459`: triangular checkpoint lookup
//!
//! This module is deliberately disjoint from the production DP dispatch files.
//! It models the state that `triangleFill` reads and mutates, including the
//! branch factory, solution list, visited cells, and the per-call triangle
//! scratch space.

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

pub const TRIANGLE_EDIT_TYPE_READ_GAP: u8 = 1;
pub const TRIANGLE_EDIT_TYPE_REF_GAP: u8 = 2;
pub const TRIANGLE_EDIT_TYPE_MISMATCH: u8 = 3;

const READ_DNA: &[u8; 5] = b"ACGTN";
const MASK_TO_DNA: &[u8; 17] = b"?ACMGRSVTWYHKDBNN";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TriangleCpQuad {
    pub scores: [i16; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriangleCheckpointer {
    pub period_pow2: usize,
    pub period: usize,
    pub low_mask: usize,
    pub row_count: usize,
    pub column_count: usize,
    pub low_column: usize,
    pub high_column: usize,
    pub diagonal_1: Vec<TriangleCpQuad>,
    pub diagonal_2: Vec<TriangleCpQuad>,
}

impl TriangleCheckpointer {
    pub fn score_triangle_i16(&self, row: usize, column: usize, logical_hef: usize) -> i16 {
        assert!(logical_hef < 3);
        assert!(self.is_checkpointed(row, column));
        let diagonal_1 = ((row + column) & self.low_mask) == self.period - 2;
        let diagonal_pair = (row + column) >> self.period_pow2;
        let index = diagonal_pair * self.row_count + row;
        if diagonal_1 {
            self.diagonal_1[index].scores[logical_hef]
        } else {
            self.diagonal_2[index].scores[logical_hef]
        }
    }

    pub fn score_triangle(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        decode_checkpoint_score(self.score_triangle_i16(row, column, logical_hef))
    }

    pub fn is_checkpointed(&self, row: usize, column: usize) -> bool {
        assert!(column <= self.high_column);
        assert!(column >= self.low_column);
        let remainder = (row + column) & self.low_mask;
        assert!(remainder < self.period);
        remainder >= self.period - 2
    }
}

/// Read-only checkpoint access required by pristine `triangleFill`.
///
/// Implementations retain their concrete checkpoint layout. Returning one
/// quad by value mirrors the C++ `CpQuad` cell read without copying either
/// checkpoint diagonal.
pub trait TriangleCheckpointerView {
    fn period_pow2(&self) -> usize;
    fn period(&self) -> usize;
    fn low_mask(&self) -> usize;
    fn row_count(&self) -> usize;
    fn column_count(&self) -> usize;
    fn low_column(&self) -> usize;
    fn high_column(&self) -> usize;
    fn is_checkpointed(&self, row: usize, column: usize) -> bool;
    fn score_triangle(&self, row: usize, column: usize, logical_hef: usize) -> i64;
    fn diagonal_1_quad(&self, index: usize) -> TriangleCpQuad;
    fn diagonal_2_quad(&self, index: usize) -> TriangleCpQuad;
}

impl TriangleCheckpointerView for TriangleCheckpointer {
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

    fn is_checkpointed(&self, row: usize, column: usize) -> bool {
        TriangleCheckpointer::is_checkpointed(self, row, column)
    }

    fn score_triangle(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        TriangleCheckpointer::score_triangle(self, row, column, logical_hef)
    }

    fn diagonal_1_quad(&self, index: usize) -> TriangleCpQuad {
        self.diagonal_1[index]
    }

    fn diagonal_2_quad(&self, index: usize) -> TriangleCpQuad {
        self.diagonal_2[index]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriangleScoring {
    pub match_bonus: i16,
    pub mismatch_penalty: i16,
    pub n_penalty: i16,
    pub read_gap_open: i16,
    pub read_gap_extend: i16,
    pub reference_gap_open: i16,
    pub reference_gap_extend: i16,
    pub gap_barrier: i64,
    pub monotone: bool,
}

impl TriangleScoring {
    pub fn score(self, read_code: u8, reference_mask: u8, _phred_quality: u8) -> i16 {
        if read_code > 3 || reference_mask > 15 {
            -self.n_penalty
        } else if (reference_mask & (1_u8 << read_code)) != 0 {
            self.match_bonus
        } else {
            -self.mismatch_penalty
        }
    }
}

impl DpCheckpointSubstitutionScoring for TriangleScoring {
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        i64::from(self.score(read_code, reference_mask, phred_quality))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct TriangleFillProblem<'a, C: TriangleCheckpointerView + ?Sized = TriangleCheckpointer> {
    pub query: &'a [u8],
    pub qualities: &'a [u8],
    pub reference: &'a [u8],
    pub checkpointer: &'a C,
    pub scoring: TriangleScoring,
}

impl<C: TriangleCheckpointerView + ?Sized> Copy for TriangleFillProblem<'_, C> {}

impl<C: TriangleCheckpointerView + ?Sized> Clone for TriangleFillProblem<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriangleFillRequest {
    pub row: i64,
    pub column: i64,
    pub hef: i32,
    pub target_score: i64,
    pub final_target_score: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriangleFillStep {
    pub row_new: i64,
    pub column_new: i64,
    pub hef_new: i32,
    pub target_new: i64,
    pub done: bool,
    pub abort: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriangleEdit {
    pub position: u32,
    pub reference_character: u8,
    pub read_character: u8,
    pub edit_type: u8,
}

impl Default for TriangleEdit {
    fn default() -> Self {
        Self {
            position: u32::MAX,
            reference_character: 0,
            read_character: 0,
            edit_type: 0,
        }
    }
}

impl TriangleEdit {
    pub fn is_initialized(self) -> bool {
        self.position != u32::MAX
    }

    pub fn is_mismatch(self) -> bool {
        assert!(self.is_initialized());
        self.edit_type == TRIANGLE_EDIT_TYPE_MISMATCH
    }

    pub fn is_read_gap(self) -> bool {
        assert!(self.is_initialized());
        self.edit_type == TRIANGLE_EDIT_TYPE_READ_GAP
    }

    pub fn is_ref_gap(self) -> bool {
        assert!(self.is_initialized());
        self.edit_type == TRIANGLE_EDIT_TYPE_REF_GAP
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriangleBranch {
    pub parent_id: usize,
    pub penalty: i64,
    pub score_start: i64,
    pub score_end: i64,
    pub len: usize,
    pub row: i64,
    pub column: i64,
    pub edit: TriangleEdit,
    pub root: bool,
    pub curtailed: bool,
}

impl Default for TriangleBranch {
    fn default() -> Self {
        Self {
            parent_id: 0,
            penalty: 0,
            score_start: 0,
            score_end: 0,
            len: 0,
            row: 0,
            column: 0,
            edit: TriangleEdit::default(),
            root: false,
            curtailed: false,
        }
    }
}

impl TriangleBranch {
    #[allow(clippy::too_many_arguments)]
    fn init<C: TriangleCheckpointerView + ?Sized>(
        &mut self,
        problem: TriangleFillProblem<'_, C>,
        final_target_score: i64,
        parent_id: usize,
        penalty: i64,
        score_end: i64,
        row: i64,
        column: i64,
        edit: TriangleEdit,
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

        let mut rowc = row;
        let mut colc = column;
        self.len = 0;
        if edit.is_initialized() && edit.is_mismatch() {
            rowc -= 1;
            colc -= 1;
            self.len = 1;
        }

        if extend {
            let match_bonus = i64::from(problem.scoring.match_bonus);
            while rowc >= 0 && colc >= 0 {
                let reference_mask = problem.reference[colc as usize];
                let read_code = problem.query[rowc as usize];
                let matches = (reference_mask & (1_u8 << read_code)) != 0;
                if !matches {
                    break;
                }
                self.score_start += match_bonus;
                if rowc - 1 >= 0
                    && colc - 1 >= 0
                    && problem
                        .checkpointer
                        .is_checkpointed((rowc - 1) as usize, (colc - 1) as usize)
                {
                    let checkpoint_score = problem.checkpointer.score_triangle(
                        (rowc - 1) as usize,
                        (colc - 1) as usize,
                        hef as usize,
                    );
                    if checkpoint_score + self.score_start < final_target_score {
                        self.curtailed = true;
                        break;
                    }
                }
                rowc -= 1;
                colc -= 1;
            }
        }

        self.len = (row - rowc) as usize;
    }

    pub fn ends_in_first_row(&self) -> bool {
        self.len as i64 == self.row + 1
    }

    pub fn is_solution(&self, monotone: bool, target_score: i64) -> bool {
        self.score_start == target_score && (!monotone || self.ends_in_first_row())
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
pub struct TriangleFillState {
    pub branches: Vec<TriangleBranch>,
    pub solutions: Vec<usize>,
    pub saw_cells: Vec<BTreeSet<i64>>,
    pub triangle: Vec<Vec<TriangleCpQuad>>,
    triangle_spare: Vec<Vec<TriangleCpQuad>>,
}

impl TriangleFillState {
    pub fn new(reference_len: usize) -> Self {
        Self {
            branches: Vec::new(),
            solutions: Vec::new(),
            saw_cells: (0..reference_len).map(|_| BTreeSet::new()).collect(),
            triangle: Vec::new(),
            triangle_spare: Vec::new(),
        }
    }

    pub fn previsit(&mut self, row: i64, column: i64) {
        if row >= 0 && column >= 0 {
            self.saw_cells[column as usize].insert(row);
        }
    }

    pub fn clear_reference_state(&mut self, reference_len: usize) {
        self.branches.clear();
        self.solutions.clear();
        self.retain_triangle_capacity(0);
        if self.saw_cells.len() < reference_len {
            self.saw_cells
                .resize_with(reference_len, BTreeSet::<i64>::new);
        }
        for rows in self.saw_cells.iter_mut().take(reference_len) {
            rows.clear();
        }
    }

    pub fn begin_backtrace(&mut self) {
        self.branches.clear();
        self.solutions.clear();
        self.retain_triangle_capacity(0);
    }

    pub fn triangle_fill<C: TriangleCheckpointerView + ?Sized>(
        &mut self,
        problem: TriangleFillProblem<'_, C>,
        request: TriangleFillRequest,
    ) -> TriangleFillStep {
        let scoring = problem.scoring;
        self.triangle_fill_with_scoring(problem, request, &scoring)
    }

    pub fn triangle_fill_with_scoring<
        C: TriangleCheckpointerView + ?Sized,
        S: DpCheckpointSubstitutionScoring + ?Sized,
    >(
        &mut self,
        problem: TriangleFillProblem<'_, C>,
        request: TriangleFillRequest,
        substitution_scoring: &S,
    ) -> TriangleFillStep {
        assert!(request.row >= 0);
        assert!(request.column >= 0);
        assert!((0..=2).contains(&request.hef));
        assert!((request.row as usize) < problem.query.len());
        assert!((request.column as usize) < problem.reference.len());

        let mut step = TriangleFillStep {
            row_new: request.row,
            column_new: request.column,
            hef_new: request.hef,
            target_new: request.target_score,
            done: false,
            abort: false,
        };

        let row = request.row;
        let column = request.column;
        let rowmax = problem.query.len() as i64 - 1;
        let colmax = problem.reference.len() as i64 - 1;
        assert!(problem.reference.len() <= self.saw_cells.len());
        assert!(column <= problem.checkpointer.high_column() as i64);
        assert!(column >= problem.checkpointer.low_column() as i64);
        assert!(problem.checkpointer.period() >= 2);

        let initial_mod = cxx_masked_sum(row, column, problem.checkpointer.low_mask());
        assert!(initial_mod < problem.checkpointer.period());
        let depth = initial_mod + 1;
        assert!(depth <= problem.checkpointer.period());
        self.retain_triangle_capacity(depth);
        let mut breadth = depth;
        for i in 0..depth {
            self.triangle[i].resize(breadth - i, TriangleCpQuad::default());
        }

        let mut upperleft = false;
        let mut checkpoint_pair = ((row + column) as usize) >> problem.checkpointer.period_pow2();
        if checkpoint_pair == 0 {
            upperleft = true;
        } else {
            checkpoint_pair -= 1;
        }

        let local = !problem.scoring.monotone;
        let row_lo = row - initial_mod as i64;
        let mut prev2 = if upperleft {
            None
        } else {
            Some(PrevDiag::CheckpointDiagonal1 {
                base: checkpoint_pair as i64 * problem.checkpointer.row_count() as i64 + row_lo - 1,
            })
        };
        let mut prev1 = if upperleft {
            None
        } else {
            Some(PrevDiag::CheckpointDiagonal2 {
                base: checkpoint_pair as i64 * problem.checkpointer.row_count() as i64 + row_lo - 1,
            })
        };

        breadth = depth;
        for i in 0..depth {
            let doff = initial_mod - i;
            let mut rowc = row - doff as i64;
            let mut colc = column;
            let mut neval = 0usize;
            let mut last = None;

            for j in 0..breadth {
                if rowc >= 0 && rowc <= rowmax && colc >= 0 && colc <= colmax {
                    neval += 1;
                    let fromend = problem.query.len() as i64 - rowc - 1;
                    let allow_gaps = fromend >= problem.scoring.gap_barrier
                        && rowc >= problem.scoring.gap_barrier;
                    let query_code = problem.query[rowc as usize];
                    let quality = problem.qualities[rowc as usize];
                    assert!(quality >= 33);
                    let reference_mask = problem.reference[colc as usize];
                    assert!(reference_mask <= 16);
                    let sc_diag = cxx_i16_from_wide(substitution_scoring.score_wide(
                        query_code,
                        reference_mask,
                        quality - 33,
                    ));
                    let mut sc_h_up = i16::MIN;
                    let mut sc_f_up = i16::MIN;
                    let mut sc_h_lf = i16::MIN;
                    let mut sc_e_lf = i16::MIN;

                    if allow_gaps {
                        if rowc > 0 {
                            let up = get_prev_quad(&self.triangle, problem.checkpointer, prev1, j);
                            if up.scores[0] > i16::MIN {
                                sc_h_up = cxx_i16(
                                    i64::from(up.scores[0])
                                        - i64::from(problem.scoring.reference_gap_open),
                                );
                                if local {
                                    sc_h_up = sc_h_up.max(0);
                                }
                            }
                            if up.scores[2] > i16::MIN {
                                sc_f_up = cxx_i16(
                                    i64::from(up.scores[2])
                                        - i64::from(problem.scoring.reference_gap_extend),
                                );
                                if local {
                                    sc_f_up = sc_f_up.max(0);
                                }
                            }
                        }
                        if colc > 0 {
                            let left =
                                get_prev_quad(&self.triangle, problem.checkpointer, prev1, j + 1);
                            if left.scores[0] > i16::MIN {
                                sc_h_lf = cxx_i16(
                                    i64::from(left.scores[0])
                                        - i64::from(problem.scoring.read_gap_open),
                                );
                                if local {
                                    sc_h_lf = sc_h_lf.max(0);
                                }
                            }
                            if left.scores[1] > i16::MIN {
                                sc_e_lf = cxx_i16(
                                    i64::from(left.scores[1])
                                        - i64::from(problem.scoring.read_gap_extend),
                                );
                                if local {
                                    sc_e_lf = sc_e_lf.max(0);
                                }
                            }
                        }
                    }

                    let mut sc_h_dg = if rowc > 0 && colc > 0 {
                        get_prev_quad(&self.triangle, problem.checkpointer, prev2, j).scores[0]
                    } else {
                        0
                    };
                    if colc == 0 && rowc > 0 && !local {
                        sc_h_dg = i16::MIN;
                    }
                    if sc_h_dg > i16::MIN {
                        sc_h_dg = cxx_i16(i64::from(sc_h_dg) + i64::from(sc_diag));
                    }
                    if local {
                        sc_h_dg = sc_h_dg.max(0);
                    }

                    let mut mask = 0_i16;
                    let mut sc_best = sc_h_dg;
                    if cxx_i16_gt_min_i64(sc_h_dg) {
                        mask = 1;
                    }
                    if colc > 0 && sc_h_lf >= sc_best && cxx_i16_gt_min_i64(sc_h_lf) {
                        if sc_h_lf > sc_best {
                            mask = 0;
                        }
                        mask |= 2;
                        sc_best = sc_h_lf;
                    }
                    if colc > 0 && sc_e_lf >= sc_best && cxx_i16_gt_min_i64(sc_e_lf) {
                        if sc_e_lf > sc_best {
                            mask = 0;
                        }
                        mask |= 4;
                        sc_best = sc_e_lf;
                    }
                    if rowc > 0 && sc_h_up >= sc_best && cxx_i16_gt_min_i64(sc_h_up) {
                        if sc_h_up > sc_best {
                            mask = 0;
                        }
                        mask |= 8;
                        sc_best = sc_h_up;
                    }
                    if rowc > 0 && sc_f_up >= sc_best && cxx_i16_gt_min_i64(sc_f_up) {
                        if sc_f_up > sc_best {
                            mask = 0;
                        }
                        mask |= 16;
                        sc_best = sc_f_up;
                    }

                    let mut sc_e_best = sc_h_lf;
                    if colc > 0 {
                        if sc_h_lf >= sc_e_lf && cxx_i16_gt_min_i64(sc_h_lf) {
                            if sc_h_lf == sc_e_lf {
                                mask |= 64;
                            }
                            mask |= 32;
                        } else if cxx_i16_gt_min_i64(sc_e_lf) {
                            sc_e_best = sc_e_lf;
                            mask |= 64;
                        }
                    }
                    if sc_e_best > sc_best {
                        sc_best = sc_e_best;
                        mask &= !31;
                    }

                    let mut sc_f_best = sc_h_up;
                    if rowc > 0 {
                        if sc_h_up >= sc_f_up && cxx_i16_gt_min_i64(sc_h_up) {
                            if sc_h_up == sc_f_up {
                                mask |= 256;
                            }
                            mask |= 128;
                        } else if cxx_i16_gt_min_i64(sc_f_up) {
                            sc_f_best = sc_f_up;
                            mask |= 256;
                        }
                    }
                    if sc_f_best > sc_best {
                        sc_best = sc_f_best;
                        mask &= !127;
                    }

                    self.triangle[i][j].scores[0] = sc_best;
                    self.triangle[i][j].scores[1] = sc_e_best;
                    self.triangle[i][j].scores[2] = sc_f_best;
                    self.triangle[i][j].scores[3] = mask;
                    last = Some(self.triangle[i][j]);
                }
                rowc += 1;
                colc -= 1;
            }

            if i == depth - 1 {
                assert_eq!(neval, 1);
                let final_cell = last.expect("final triangle diagonal must evaluate one cell");
                assert_ne!(final_cell.scores[3], 0);
                assert_eq!(
                    request.target_score,
                    i64::from(final_cell.scores[request.hef as usize])
                );
            } else {
                breadth -= 1;
                prev2 = prev1.map(|source| source.offset(1));
                prev1 = Some(PrevDiag::Triangle {
                    diagonal_index: i,
                    base: 0,
                });
            }
        }

        let mut rowc = row;
        let mut colc = column;
        let mut hefc = request.hef;
        let mut curid;
        if self.branches.is_empty() {
            if !self.check_row_col(rowc, colc, &mut step) {
                return step;
            }
            curid = self.alloc_branch();
            assert_eq!(curid, 0);
            let mut branch = TriangleBranch::default();
            branch.init(
                problem,
                request.final_target_score,
                0,
                0,
                0,
                rowc,
                colc,
                TriangleEdit {
                    position: u32::MAX,
                    reference_character: 0,
                    read_character: 0,
                    edit_type: 0,
                },
                0,
                true,
                false,
            );
            branch.len = 0;
            self.branches[curid] = branch;
        } else {
            curid = self.branches.len() - 1;
        }

        let idx_orig = ((row + column) as usize) >> problem.checkpointer.period_pow2();
        loop {
            let current_mod = cxx_masked_sum(rowc, colc, problem.checkpointer.low_mask());
            assert!(current_mod < problem.checkpointer.period());
            let row_offset = rowc - row_lo - current_mod as i64;
            assert!(row_offset >= 0);
            let cell = self.triangle[current_mod][row_offset as usize];
            let mask = i32::from(cell.scores[3]);
            assert!(mask > 0);

            let mut selected = -1;
            if hefc == 0 {
                if (mask & 1) != 0 {
                    selected = 0;
                } else if (mask & 8) != 0 {
                    selected = 3;
                } else if (mask & 16) != 0 {
                    selected = 4;
                } else if (mask & 2) != 0 {
                    selected = 1;
                } else if (mask & 4) != 0 {
                    selected = 2;
                }
            } else if hefc == 1 {
                if (mask & 32) != 0 {
                    selected = 5;
                } else if (mask & 64) != 0 {
                    selected = 6;
                }
            } else {
                assert_eq!(hefc, 2);
                if (mask & 128) != 0 {
                    selected = 7;
                } else if (mask & 256) != 0 {
                    selected = 8;
                }
            }
            assert!(selected >= 0);

            let query_code = problem.query[rowc as usize];
            let quality = problem.qualities[rowc as usize];
            let reference_mask = problem.reference[colc as usize];
            assert!(reference_mask <= 16);

            if selected == 0 {
                let sc_diag = cxx_i16_from_wide(substitution_scoring.score_wide(
                    query_code,
                    reference_mask,
                    quality - 33,
                ));
                if (reference_mask & (1_u8 << query_code)) == 0 {
                    let mut id = curid;
                    let empty = self.branches[curid].len == 0 && curid == 0;
                    if !empty {
                        id = self.alloc_branch();
                    }
                    let edit = TriangleEdit {
                        position: rowc as u32,
                        reference_character: MASK_TO_DNA[reference_mask as usize],
                        read_character: READ_DNA[query_code as usize],
                        edit_type: TRIANGLE_EDIT_TYPE_MISMATCH,
                    };
                    let score_end = self.branches[curid].score_start + i64::from(sc_diag);
                    let mut branch = TriangleBranch::default();
                    branch.init(
                        problem,
                        request.final_target_score,
                        curid,
                        -i64::from(sc_diag),
                        score_end,
                        rowc,
                        colc,
                        edit,
                        hefc,
                        empty,
                        false,
                    );
                    self.branches[id] = branch;
                    curid = id;
                } else {
                    self.branches[curid].score_start += i64::from(sc_diag);
                    self.branches[curid].len += 1;
                    assert!(self.branches[curid].len as i64 <= self.branches[curid].row + 1);
                }
                rowc -= 1;
                colc -= 1;
                hefc = 0;
            } else if (1..=2).contains(&selected) || (5..=6).contains(&selected) {
                assert!(colc > 0);
                let id = self.alloc_branch();
                let edit = TriangleEdit {
                    position: (rowc + 1) as u32,
                    reference_character: MASK_TO_DNA[reference_mask as usize],
                    read_character: b'-',
                    edit_type: TRIANGLE_EDIT_TYPE_READ_GAP,
                };
                let mut gap_penalty = i64::from(problem.scoring.read_gap_open);
                if self.branches[curid].len == 0
                    && self.branches[curid].edit.is_initialized()
                    && self.branches[curid].edit.is_read_gap()
                {
                    gap_penalty = i64::from(problem.scoring.read_gap_extend);
                }
                let score_end = self.branches[curid].score_start - gap_penalty;
                let mut branch = TriangleBranch::default();
                branch.init(
                    problem,
                    request.final_target_score,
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
                self.branches[id] = branch;
                colc -= 1;
                curid = id;
                if selected == 1 || selected == 5 {
                    hefc = 0;
                } else {
                    hefc = 1;
                }
            } else {
                assert!(rowc > 0);
                let id = self.alloc_branch();
                let edit = TriangleEdit {
                    position: rowc as u32,
                    reference_character: b'-',
                    read_character: READ_DNA[query_code as usize],
                    edit_type: TRIANGLE_EDIT_TYPE_REF_GAP,
                };
                let mut gap_penalty = i64::from(problem.scoring.reference_gap_open);
                if self.branches[curid].len == 0
                    && self.branches[curid].edit.is_initialized()
                    && self.branches[curid].edit.is_ref_gap()
                {
                    gap_penalty = i64::from(problem.scoring.reference_gap_extend);
                }
                let score_end = self.branches[curid].score_start - gap_penalty;
                let mut branch = TriangleBranch::default();
                branch.init(
                    problem,
                    request.final_target_score,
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
                self.branches[id] = branch;
                rowc -= 1;
                curid = id;
                if selected == 3 || selected == 7 {
                    hefc = 0;
                } else {
                    hefc = 2;
                }
            }

            if !self.check_row_col(rowc, colc, &mut step) {
                return step;
            }

            let new_mod = cxx_masked_sum(rowc, colc, problem.checkpointer.low_mask());
            assert!(new_mod < problem.checkpointer.period());
            let sum = rowc + colc;
            let idx = if sum >= 0 {
                (sum as usize) >> problem.checkpointer.period_pow2()
            } else {
                usize::MAX
            };
            let row_offset_new = rowc - row_lo - new_mod as i64;
            let current_new = if colc >= 0 && rowc >= 0 && idx == idx_orig {
                Some(self.triangle[new_mod][row_offset_new as usize])
            } else {
                None
            };
            let hit_new_tri = idx < idx_orig && colc >= 0 && rowc >= 0;

            if colc < 0 || rowc < 0 || current_new.is_some_and(|cell| local && cell.scores[0] == 0)
            {
                step.done = true;
                assert!(
                    self.branches[curid]
                        .is_solution(problem.scoring.monotone, request.final_target_score)
                );
                self.solutions.push(curid);
                return step;
            }

            if hit_new_tri {
                step.row_new = rowc;
                step.column_new = colc;
                step.hef_new = hefc;
                step.done = false;
                if rowc < 0 || colc < 0 {
                    assert!(local);
                    step.target_new = 0;
                } else {
                    step.target_new = problem.checkpointer.score_triangle(
                        rowc as usize,
                        colc as usize,
                        hefc as usize,
                    );
                }
                if local && step.target_new == 0 {
                    step.done = true;
                    assert!(
                        self.branches[curid]
                            .is_solution(problem.scoring.monotone, request.final_target_score)
                    );
                    self.solutions.push(curid);
                }
                assert!((step.row_new >= 0 && step.column_new >= 0) || step.done);
                return step;
            }
        }
    }

    fn retain_triangle_capacity(&mut self, depth: usize) {
        while self.triangle.len() > depth {
            self.triangle_spare
                .push(self.triangle.pop().expect("triangle depth is nonempty"));
        }
        while self.triangle.len() < depth {
            self.triangle
                .push(self.triangle_spare.pop().unwrap_or_default());
        }
    }

    fn alloc_branch(&mut self) -> usize {
        self.branches.push(TriangleBranch::default());
        self.branches.len() - 1
    }

    fn check_row_col(&mut self, row: i64, column: i64, step: &mut TriangleFillStep) -> bool {
        if row >= 0 && column >= 0 {
            let inserted = self.saw_cells[column as usize].insert(row);
            if !inserted {
                step.abort = true;
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug)]
enum PrevDiag {
    CheckpointDiagonal1 { base: i64 },
    CheckpointDiagonal2 { base: i64 },
    Triangle { diagonal_index: usize, base: i64 },
}

impl PrevDiag {
    fn offset(self, amount: i64) -> Self {
        match self {
            Self::CheckpointDiagonal1 { base } => Self::CheckpointDiagonal1 {
                base: base + amount,
            },
            Self::CheckpointDiagonal2 { base } => Self::CheckpointDiagonal2 {
                base: base + amount,
            },
            Self::Triangle {
                diagonal_index,
                base,
            } => Self::Triangle {
                diagonal_index,
                base: base + amount,
            },
        }
    }
}

fn get_prev_quad<C: TriangleCheckpointerView + ?Sized>(
    triangle: &[Vec<TriangleCpQuad>],
    checkpointer: &C,
    source: Option<PrevDiag>,
    offset: usize,
) -> TriangleCpQuad {
    let source = source.expect("C++ triangleFill previous diagonal access must be valid");
    match source {
        PrevDiag::CheckpointDiagonal1 { base } => {
            let index = base + offset as i64;
            assert!(index >= 0);
            checkpointer.diagonal_1_quad(index as usize)
        }
        PrevDiag::CheckpointDiagonal2 { base } => {
            let index = base + offset as i64;
            assert!(index >= 0);
            checkpointer.diagonal_2_quad(index as usize)
        }
        PrevDiag::Triangle {
            diagonal_index,
            base,
        } => {
            let index = base + offset as i64;
            assert!(index >= 0);
            triangle[diagonal_index][index as usize]
        }
    }
}

fn cxx_masked_sum(row: i64, column: i64, low_mask: usize) -> usize {
    ((row + column) as usize) & low_mask
}

fn cxx_i16(value: i64) -> i16 {
    value as i16
}

fn cxx_i16_gt_min_i64(value: i16) -> bool {
    i64::from(value) > i64::MIN
}

fn decode_checkpoint_score(score: i16) -> i64 {
    if score == i16::MIN {
        i64::MIN
    } else {
        i64::from(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BorrowedTriangleCheckpointer<'a> {
        source: &'a TriangleCheckpointer,
        diagonal_1: &'a [TriangleCpQuad],
        diagonal_2: &'a [TriangleCpQuad],
    }

    impl TriangleCheckpointerView for BorrowedTriangleCheckpointer<'_> {
        fn period_pow2(&self) -> usize {
            self.source.period_pow2
        }

        fn period(&self) -> usize {
            self.source.period
        }

        fn low_mask(&self) -> usize {
            self.source.low_mask
        }

        fn row_count(&self) -> usize {
            self.source.row_count
        }

        fn column_count(&self) -> usize {
            self.source.column_count
        }

        fn low_column(&self) -> usize {
            self.source.low_column
        }

        fn high_column(&self) -> usize {
            self.source.high_column
        }

        fn is_checkpointed(&self, row: usize, column: usize) -> bool {
            self.source.is_checkpointed(row, column)
        }

        fn score_triangle(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
            self.source.score_triangle(row, column, logical_hef)
        }

        fn diagonal_1_quad(&self, index: usize) -> TriangleCpQuad {
            self.diagonal_1[index]
        }

        fn diagonal_2_quad(&self, index: usize) -> TriangleCpQuad {
            self.diagonal_2[index]
        }
    }

    #[test]
    fn triangle_problem_accepts_borrowed_checkpointer_storage() {
        let source = TriangleCheckpointer {
            period_pow2: 2,
            period: 4,
            low_mask: 3,
            row_count: 2,
            column_count: 4,
            low_column: 0,
            high_column: 3,
            diagonal_1: vec![
                TriangleCpQuad {
                    scores: [11, 12, 13, 14],
                },
                TriangleCpQuad {
                    scores: [21, 22, 23, 24],
                },
            ],
            diagonal_2: vec![
                TriangleCpQuad {
                    scores: [31, 32, 33, 34],
                },
                TriangleCpQuad {
                    scores: [41, 42, 43, 44],
                },
            ],
        };
        let borrowed = BorrowedTriangleCheckpointer {
            source: &source,
            diagonal_1: &source.diagonal_1,
            diagonal_2: &source.diagonal_2,
        };
        let problem = TriangleFillProblem {
            query: &[0, 1],
            qualities: &[33, 33],
            reference: &[1, 2, 4, 8],
            checkpointer: &borrowed,
            scoring: TriangleScoring {
                match_bonus: 0,
                mismatch_penalty: 1,
                n_penalty: 1,
                read_gap_open: 2,
                read_gap_extend: 1,
                reference_gap_open: 2,
                reference_gap_extend: 1,
                gap_barrier: 0,
                monotone: true,
            },
        };

        let copied_problem = problem;
        assert!(std::ptr::eq(
            problem.checkpointer,
            copied_problem.checkpointer
        ));
        assert_eq!(problem.checkpointer.period_pow2(), 2);
        assert_eq!(problem.checkpointer.low_mask(), 3);
        assert_eq!(problem.checkpointer.row_count(), 2);
        assert_eq!(problem.checkpointer.low_column(), 0);
        assert_eq!(problem.checkpointer.high_column(), 3);
        assert!(problem.checkpointer.is_checkpointed(0, 2));
        assert_eq!(problem.checkpointer.score_triangle(0, 2, 1), 12);
        assert_eq!(
            get_prev_quad(
                &[],
                problem.checkpointer,
                Some(PrevDiag::CheckpointDiagonal1 { base: 0 }),
                1,
            ),
            source.diagonal_1[1],
        );
        assert_eq!(borrowed.diagonal_1.as_ptr(), source.diagonal_1.as_ptr());
        assert_eq!(borrowed.diagonal_2.as_ptr(), source.diagonal_2.as_ptr());
    }

    #[test]
    fn triangle_minifill_retains_outer_and_diagonal_high_water_allocations() {
        let query = [0_u8];
        let qualities = [33_u8];
        let reference = [1_u8; 8];
        let checkpointer = TriangleCheckpointer {
            period_pow2: 3,
            period: 8,
            low_mask: 7,
            row_count: 1,
            column_count: 8,
            low_column: 0,
            high_column: 7,
            diagonal_1: Vec::new(),
            diagonal_2: Vec::new(),
        };
        let problem = TriangleFillProblem {
            query: &query,
            qualities: &qualities,
            reference: &reference,
            checkpointer: &checkpointer,
            scoring: TriangleScoring {
                match_bonus: 0,
                mismatch_penalty: 1,
                n_penalty: 1,
                read_gap_open: 2,
                read_gap_extend: 1,
                reference_gap_open: 2,
                reference_gap_extend: 1,
                gap_barrier: 0,
                monotone: true,
            },
        };
        let mut state = TriangleFillState::new(reference.len());
        let fill = |state: &mut TriangleFillState, column| {
            state.begin_backtrace();
            state.triangle_fill(
                problem,
                TriangleFillRequest {
                    row: 0,
                    column,
                    hef: 0,
                    target_score: 0,
                    final_target_score: 0,
                },
            )
        };
        fill(&mut state, 7);

        let outer_pointer = state.triangle.as_ptr();
        let outer_capacity = state.triangle.capacity();
        let diagonal_allocations = state
            .triangle
            .iter()
            .map(|diagonal| (diagonal.as_ptr(), diagonal.capacity()))
            .collect::<Vec<_>>();
        assert!(outer_capacity >= 8);
        assert!(
            diagonal_allocations
                .iter()
                .all(|(_, capacity)| *capacity > 0)
        );

        state.clear_reference_state(reference.len());
        fill(&mut state, 1);
        state.clear_reference_state(reference.len());
        fill(&mut state, 7);

        assert_eq!(state.triangle.as_ptr(), outer_pointer);
        assert_eq!(state.triangle.capacity(), outer_capacity);
        let warm_allocations = state
            .triangle
            .iter()
            .map(|diagonal| (diagonal.as_ptr(), diagonal.capacity()))
            .collect::<Vec<_>>();
        assert_eq!(warm_allocations, diagonal_allocations);
    }
}
