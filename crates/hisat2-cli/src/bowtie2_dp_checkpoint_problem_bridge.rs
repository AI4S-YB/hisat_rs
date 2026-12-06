//! Mechanical construction of checkpoint backtrace problems.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_bt.h:182-236`: `BtBranchProblem::initRef` metadata.
//! - `aligner_sw.cpp:709-1116`: checkpoint `nextAlignment` call sites.
//!
//! This module does not derive scoring, coordinates, orientation, or policy.
//! Callers must provide every value copied into the existing triangle and
//! square problem types.

use crate::bowtie2_dp_checkpoint::{
    DpCheckpointRectangle, DpCheckpointSquareBacktraceProblem,
    DpCheckpointTriangleBacktraceProblem,
    bowtie2_dp_checkpoint_square::{
        SquareCheckpointer, SquareCheckpointerView, SquareProblem, SquareScoring,
    },
    bowtie2_dp_checkpoint_triangle::{
        TriangleCheckpointer, TriangleCheckpointerView, TriangleFillProblem, TriangleScoring,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointBacktraceMetadata {
    pub rectangle: DpCheckpointRectangle,
    pub total_reference_len: i64,
    pub reference_id: usize,
    pub reference_offset: i64,
    pub forward: bool,
    pub read_id: usize,
    pub n_ceiling: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpCheckpointTriangleProblemInput<'a> {
    pub query: &'a [u8],
    pub qualities: &'a [u8],
    pub reference_masks: &'a [u8],
    pub scoring: TriangleScoring,
    pub checkpointer: &'a TriangleCheckpointer,
    pub metadata: DpCheckpointBacktraceMetadata,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointSquareProblemInput {
    pub query: Vec<u8>,
    pub qualities: Vec<u8>,
    pub reference_masks: Vec<u8>,
    pub scoring: SquareScoring,
    pub checkpointer: SquareCheckpointer,
    pub target_score: i64,
    pub metadata: DpCheckpointBacktraceMetadata,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointProblemBuildError {
    QueryQualityLengthMismatch {
        query_len: usize,
        quality_len: usize,
    },
    CheckpointerRowCountMismatch {
        query_len: usize,
        checkpoint_row_count: usize,
    },
    CheckpointerColumnCountMismatch {
        reference_len: usize,
        checkpoint_column_count: usize,
    },
}

pub fn build_checkpoint_triangle_problem<'a>(
    input: DpCheckpointTriangleProblemInput<'a>,
) -> Result<DpCheckpointTriangleBacktraceProblem<'a>, DpCheckpointProblemBuildError> {
    validate_dimensions(
        input.query.len(),
        input.qualities.len(),
        input.reference_masks.len(),
        input.checkpointer.row_count,
        input.checkpointer.column_count,
    )?;

    Ok(DpCheckpointTriangleBacktraceProblem {
        fill: TriangleFillProblem {
            query: input.query,
            qualities: input.qualities,
            reference: input.reference_masks,
            checkpointer: input.checkpointer,
            scoring: input.scoring,
        },
        rectangle: input.metadata.rectangle,
        total_reference_len: input.metadata.total_reference_len,
        reference_id: input.metadata.reference_id,
        reference_offset: input.metadata.reference_offset,
        forward: input.metadata.forward,
        read_id: input.metadata.read_id,
        n_ceiling: input.metadata.n_ceiling,
    })
}

pub fn build_checkpoint_square_problem(
    input: DpCheckpointSquareProblemInput,
) -> Result<DpCheckpointSquareBacktraceProblem, DpCheckpointProblemBuildError> {
    validate_dimensions(
        input.query.len(),
        input.qualities.len(),
        input.reference_masks.len(),
        input.checkpointer.row_count,
        input.checkpointer.column_count,
    )?;

    Ok(DpCheckpointSquareBacktraceProblem {
        fill: SquareProblem {
            query: input.query,
            qualities: input.qualities,
            reference_masks: input.reference_masks,
            scoring: input.scoring,
            checkpointer: input.checkpointer,
            target_score: input.target_score,
        },
        rectangle: input.metadata.rectangle,
        total_reference_len: input.metadata.total_reference_len,
        reference_id: input.metadata.reference_id,
        reference_offset: input.metadata.reference_offset,
        forward: input.metadata.forward,
        read_id: input.metadata.read_id,
        n_ceiling: input.metadata.n_ceiling,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct DpCheckpointBorrowedSquareProblemInput<'a, C: SquareCheckpointerView + ?Sized> {
    pub query: &'a [u8],
    pub qualities: &'a [u8],
    pub reference_masks: &'a [u8],
    pub scoring: SquareScoring,
    pub checkpointer: &'a C,
    pub target_score: i64,
    pub metadata: DpCheckpointBacktraceMetadata,
}

pub fn build_checkpoint_borrowed_triangle_problem<'a, C: TriangleCheckpointerView + ?Sized>(
    input: DpCheckpointTriangleProblemInputView<'a, C>,
) -> Result<DpCheckpointTriangleBacktraceProblem<'a, C>, DpCheckpointProblemBuildError> {
    validate_dimensions(
        input.query.len(),
        input.qualities.len(),
        input.reference_masks.len(),
        input.checkpointer.row_count(),
        input.checkpointer.column_count(),
    )?;
    Ok(DpCheckpointTriangleBacktraceProblem {
        fill: TriangleFillProblem {
            query: input.query,
            qualities: input.qualities,
            reference: input.reference_masks,
            checkpointer: input.checkpointer,
            scoring: input.scoring,
        },
        rectangle: input.metadata.rectangle,
        total_reference_len: input.metadata.total_reference_len,
        reference_id: input.metadata.reference_id,
        reference_offset: input.metadata.reference_offset,
        forward: input.metadata.forward,
        read_id: input.metadata.read_id,
        n_ceiling: input.metadata.n_ceiling,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct DpCheckpointTriangleProblemInputView<'a, C: TriangleCheckpointerView + ?Sized> {
    pub query: &'a [u8],
    pub qualities: &'a [u8],
    pub reference_masks: &'a [u8],
    pub scoring: TriangleScoring,
    pub checkpointer: &'a C,
    pub metadata: DpCheckpointBacktraceMetadata,
}

pub fn build_checkpoint_borrowed_square_problem<'a, C: SquareCheckpointerView + ?Sized>(
    input: DpCheckpointBorrowedSquareProblemInput<'a, C>,
) -> Result<DpCheckpointSquareBacktraceProblem<&'a [u8], &'a C>, DpCheckpointProblemBuildError> {
    validate_dimensions(
        input.query.len(),
        input.qualities.len(),
        input.reference_masks.len(),
        input.checkpointer.row_count(),
        input.checkpointer.column_count(),
    )?;
    Ok(DpCheckpointSquareBacktraceProblem {
        fill: SquareProblem::borrowed(
            input.query,
            input.qualities,
            input.reference_masks,
            input.scoring,
            input.checkpointer,
            input.target_score,
        ),
        rectangle: input.metadata.rectangle,
        total_reference_len: input.metadata.total_reference_len,
        reference_id: input.metadata.reference_id,
        reference_offset: input.metadata.reference_offset,
        forward: input.metadata.forward,
        read_id: input.metadata.read_id,
        n_ceiling: input.metadata.n_ceiling,
    })
}

fn validate_dimensions(
    query_len: usize,
    quality_len: usize,
    reference_len: usize,
    checkpoint_row_count: usize,
    checkpoint_column_count: usize,
) -> Result<(), DpCheckpointProblemBuildError> {
    if query_len != quality_len {
        return Err(DpCheckpointProblemBuildError::QueryQualityLengthMismatch {
            query_len,
            quality_len,
        });
    }
    if query_len != checkpoint_row_count {
        return Err(
            DpCheckpointProblemBuildError::CheckpointerRowCountMismatch {
                query_len,
                checkpoint_row_count,
            },
        );
    }
    if reference_len != checkpoint_column_count {
        return Err(
            DpCheckpointProblemBuildError::CheckpointerColumnCountMismatch {
                reference_len,
                checkpoint_column_count,
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bowtie2_dp_checkpoint::bowtie2_dp_checkpoint_square::{
        SquareAlignmentMode, SquareScoreWidth,
    };

    fn metadata() -> DpCheckpointBacktraceMetadata {
        DpCheckpointBacktraceMetadata {
            rectangle: DpCheckpointRectangle {
                reference_left: -7,
                trim_left: 2,
                core_left: 1,
                core_right: 2,
            },
            total_reference_len: 101,
            reference_id: 3,
            reference_offset: 17,
            forward: false,
            read_id: 5,
            n_ceiling: 1,
        }
    }

    fn triangle_checkpointer() -> TriangleCheckpointer {
        TriangleCheckpointer {
            period_pow2: 2,
            period: 4,
            low_mask: 3,
            row_count: 3,
            column_count: 4,
            low_column: 0,
            high_column: 3,
            diagonal_1: Vec::new(),
            diagonal_2: Vec::new(),
        }
    }

    fn square_checkpointer() -> SquareCheckpointer {
        SquareCheckpointer {
            score_width: SquareScoreWidth::I16,
            period_pow2: 2,
            period: 4,
            low_mask: 3,
            row_count: 3,
            column_count: 4,
            perfect_score: 6,
            local: true,
            low_column: 0,
            high_column: 3,
            vector_iterations: 1,
            rows: Vec::new(),
            column_bytes: Vec::new(),
        }
    }

    #[test]
    fn triangle_builder_copies_integration_metadata_without_derivation() {
        let query = [0, 1, 2];
        let qualities = [40, 39, 38];
        let reference = [1, 2, 4, 8];
        let checkpointer = triangle_checkpointer();
        let scoring = TriangleScoring {
            match_bonus: 2,
            mismatch_penalty: 4,
            n_penalty: 1,
            read_gap_open: 5,
            read_gap_extend: 3,
            reference_gap_open: 6,
            reference_gap_extend: 2,
            gap_barrier: 1,
            monotone: false,
        };

        let problem = build_checkpoint_triangle_problem(DpCheckpointTriangleProblemInput {
            query: &query,
            qualities: &qualities,
            reference_masks: &reference,
            scoring,
            checkpointer: &checkpointer,
            metadata: metadata(),
        })
        .unwrap();

        assert_eq!(problem.fill.query, query);
        assert_eq!(problem.fill.qualities, qualities);
        assert_eq!(problem.fill.reference, reference);
        assert!(std::ptr::eq(problem.fill.checkpointer, &checkpointer));
        assert_eq!(problem.fill.scoring, scoring);
        assert_eq!(problem.rectangle, metadata().rectangle);
        assert_eq!(problem.total_reference_len, 101);
        assert_eq!(problem.reference_id, 3);
        assert_eq!(problem.reference_offset, 17);
        assert!(!problem.forward);
        assert_eq!(problem.read_id, 5);
        assert_eq!(problem.n_ceiling, 1);
    }

    #[test]
    fn square_builder_moves_integration_fields_without_derivation() {
        let scoring = SquareScoring {
            mode: SquareAlignmentMode::Local,
            match_bonus: 2,
            mismatch_penalty: 4,
            n_penalty: 1,
            read_gap_constant: 5,
            reference_gap_constant: 6,
            read_gap_linear: 3,
            reference_gap_linear: 2,
            gap_barrier: 1,
        };
        let checkpointer = square_checkpointer();

        let problem = build_checkpoint_square_problem(DpCheckpointSquareProblemInput {
            query: vec![0, 1, 2],
            qualities: vec![40, 39, 38],
            reference_masks: vec![1, 2, 4, 8],
            scoring,
            checkpointer: checkpointer.clone(),
            target_score: 9,
            metadata: metadata(),
        })
        .unwrap();

        assert_eq!(problem.fill.query, [0, 1, 2]);
        assert_eq!(problem.fill.qualities, [40, 39, 38]);
        assert_eq!(problem.fill.reference_masks, [1, 2, 4, 8]);
        assert_eq!(problem.fill.scoring, scoring);
        assert_eq!(problem.fill.checkpointer, checkpointer);
        assert_eq!(problem.fill.target_score, 9);
        assert_eq!(problem.rectangle, metadata().rectangle);
        assert_eq!(problem.total_reference_len, 101);
        assert_eq!(problem.reference_id, 3);
        assert_eq!(problem.reference_offset, 17);
        assert!(!problem.forward);
        assert_eq!(problem.read_id, 5);
        assert_eq!(problem.n_ceiling, 1);
    }

    #[test]
    fn builders_report_missing_structural_inputs_instead_of_defaulting() {
        let checkpointer = triangle_checkpointer();
        let error = build_checkpoint_triangle_problem(DpCheckpointTriangleProblemInput {
            query: &[0, 1, 2],
            qualities: &[40, 39],
            reference_masks: &[1, 2, 4, 8],
            scoring: TriangleScoring {
                match_bonus: 0,
                mismatch_penalty: 4,
                n_penalty: 1,
                read_gap_open: 5,
                read_gap_extend: 3,
                reference_gap_open: 6,
                reference_gap_extend: 2,
                gap_barrier: 1,
                monotone: true,
            },
            checkpointer: &checkpointer,
            metadata: metadata(),
        })
        .unwrap_err();

        assert_eq!(
            error,
            DpCheckpointProblemBuildError::QueryQualityLengthMismatch {
                query_len: 3,
                quality_len: 2,
            }
        );
    }
}
