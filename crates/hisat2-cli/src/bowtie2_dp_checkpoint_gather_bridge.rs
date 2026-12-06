//! Lossless ownership bridge for pristine checkpoint gather outputs.
//!
//! Authority at HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`:
//! - `aligner_sw.cpp:493-585`: checkpoint gather branch dispatch.
//! - `aligner_sw.cpp:657-700`: candidate acceptance and final ordering.
//! - `aligner_sw_nuc.h:93-163`: `DpBtCandidate` fields and comparison.
//!
//! The bridge owns each gather output unchanged. Full-state observation clones
//! the already ordered candidates; production moves that same allocation into
//! the backtrace owner without sorting, filtering, deduplicating, or altering
//! candidate fate.

use crate::bowtie2_dp::{DpSwAlignerCheckpointBranch, DpSwAlignerCheckpointScoreWidth};
use crate::bowtie2_dp_checkpoint::{
    DpCheckpointBacktraceCandidate, DpCheckpointBacktraceDispatchInput,
    DpCheckpointBacktraceDispatchState, EeU8Checkpointer,
    bowtie2_dp_checkpoint_square::{
        SQUARE_MIN_I16, SquareCheckpointer, SquareCheckpointerView, SquareCpQuad, SquareScoreWidth,
    },
    bowtie2_dp_checkpoint_triangle::{
        TriangleCheckpointer, TriangleCheckpointerView, TriangleCpQuad,
    },
};
use crate::bowtie2_dp_checkpoint_gather_ee_i16::{
    EeI16CheckpointAlignment, EeI16CheckpointMetrics, EeI16Checkpointer,
};
use crate::bowtie2_dp_checkpoint_gather_ee_u8::EeU8CheckpointGatherAlignment;
use crate::bowtie2_dp_checkpoint_gather_loc_i16::{
    LocI16CheckpointMetrics, LocI16CheckpointProductionSequence, LocI16Checkpointer,
};
use crate::bowtie2_dp_checkpoint_gather_loc_u8::{
    LocU8CheckpointGatherProductionOutput, LocU8Checkpointer,
};
use crate::bowtie2_dp_checkpointer::{CheckpointSimdBlock, DpCheckpointer};
use crate::bowtie2_dp_ee_u8::EeU8DenseMetrics;
use crate::bowtie2_dp_loc_u8::LocU8DenseMetrics;

/// Complete ownership of the checkpoint gather result selected by pristine
/// `SwAligner::align`.
///
/// Local/I16 has two variants because the C++ dispatcher can reach the same
/// gather implementation either directly or after an actual Local/U8
/// saturation (`flag == -2`). The gather output alone cannot recover that
/// dispatch history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DpCheckpointGatherOwnedOutput {
    EndToEndSseU8(EeU8CheckpointGatherAlignment),
    EndToEndSseI16(EeI16CheckpointAlignment),
    LocalSseU8(LocU8CheckpointGatherProductionOutput),
    LocalSseI16Direct(LocI16CheckpointProductionSequence),
    LocalSseI16AfterU8Saturation(LocI16CheckpointProductionSequence),
}

/// Worker-lifetime checkpoint storage extracted from a gather output.
/// Pristine C++ uses one `Checkpointer` owner across all specializations.
pub type DpCheckpointGatherOwnedCheckpointer = DpCheckpointer;

/// Borrowed access to the concrete checkpoint storage without erasing its
/// score-width-specific layout.
#[derive(Clone, Copy, Debug)]
pub enum DpCheckpointGatherCheckpointerRef<'a> {
    EndToEndSseU8(&'a EeU8Checkpointer),
    EndToEndSseI16(&'a EeI16Checkpointer),
    LocalSseU8(&'a LocU8Checkpointer),
    LocalSseI16(&'a LocI16Checkpointer),
}

/// Borrowed access to the exact metrics type emitted by the selected gather.
#[derive(Clone, Copy, Debug)]
pub enum DpCheckpointGatherMetricsRef<'a> {
    EndToEndSseU8(&'a EeU8DenseMetrics),
    EndToEndSseI16(&'a EeI16CheckpointMetrics),
    LocalSseU8(&'a LocU8DenseMetrics),
    LocalSseI16(&'a LocI16CheckpointMetrics),
}

impl DpCheckpointGatherOwnedOutput {
    pub const fn branch(&self) -> DpSwAlignerCheckpointBranch {
        match self {
            Self::EndToEndSseU8(_) => DpSwAlignerCheckpointBranch::EndToEndSseU8,
            Self::EndToEndSseI16(_) => DpSwAlignerCheckpointBranch::EndToEndSseI16,
            Self::LocalSseU8(_) => DpSwAlignerCheckpointBranch::LocalSseU8,
            Self::LocalSseI16Direct(_) => DpSwAlignerCheckpointBranch::LocalSseI16Direct,
            Self::LocalSseI16AfterU8Saturation(_) => {
                DpSwAlignerCheckpointBranch::LocalSseI16AfterU8Saturation
            }
        }
    }

    pub const fn score_width(&self) -> DpSwAlignerCheckpointScoreWidth {
        self.branch().score_width()
    }

    pub const fn flag(&self) -> i32 {
        match self {
            Self::EndToEndSseU8(output) => output.flag,
            Self::EndToEndSseI16(output) => output.flag,
            Self::LocalSseU8(output) => output.flag,
            Self::LocalSseI16Direct(output) | Self::LocalSseI16AfterU8Saturation(output) => {
                output.gather.flag
            }
        }
    }

    pub const fn best_score(&self) -> i64 {
        match self {
            Self::EndToEndSseU8(output) => output.best_score,
            Self::EndToEndSseI16(output) => output.best_score,
            Self::LocalSseU8(output) => output.best_score,
            Self::LocalSseI16Direct(output) | Self::LocalSseI16AfterU8Saturation(output) => {
                output.gather.best_score
            }
        }
    }

    pub const fn checkpointer(&self) -> DpCheckpointGatherCheckpointerRef<'_> {
        match self {
            Self::EndToEndSseU8(output) => {
                DpCheckpointGatherCheckpointerRef::EndToEndSseU8(&output.checkpointer)
            }
            Self::EndToEndSseI16(output) => {
                DpCheckpointGatherCheckpointerRef::EndToEndSseI16(&output.checkpointer)
            }
            Self::LocalSseU8(output) => {
                DpCheckpointGatherCheckpointerRef::LocalSseU8(&output.checkpointer)
            }
            Self::LocalSseI16Direct(output) | Self::LocalSseI16AfterU8Saturation(output) => {
                DpCheckpointGatherCheckpointerRef::LocalSseI16(&output.gather.checkpointer)
            }
        }
    }

    pub fn triangle_checkpointer(&self) -> TriangleCheckpointer {
        self.checkpointer().triangle_checkpointer()
    }

    pub fn square_checkpointer(&self) -> SquareCheckpointer {
        self.checkpointer().square_checkpointer()
    }

    pub const fn metrics(&self) -> DpCheckpointGatherMetricsRef<'_> {
        match self {
            Self::EndToEndSseU8(output) => {
                DpCheckpointGatherMetricsRef::EndToEndSseU8(&output.metrics)
            }
            Self::EndToEndSseI16(output) => {
                DpCheckpointGatherMetricsRef::EndToEndSseI16(&output.metrics)
            }
            Self::LocalSseU8(output) => DpCheckpointGatherMetricsRef::LocalSseU8(&output.metrics),
            Self::LocalSseI16Direct(output) | Self::LocalSseI16AfterU8Saturation(output) => {
                DpCheckpointGatherMetricsRef::LocalSseI16(&output.metrics)
            }
        }
    }

    /// Consume the complete output and retain its concrete checkpointer.
    pub fn into_checkpointer(self) -> DpCheckpointGatherOwnedCheckpointer {
        match self {
            Self::EndToEndSseU8(output) => output.checkpointer,
            Self::EndToEndSseI16(output) => output.checkpointer,
            Self::LocalSseU8(output) => output.checkpointer,
            Self::LocalSseI16Direct(output) | Self::LocalSseI16AfterU8Saturation(output) => {
                output.gather.checkpointer
            }
        }
    }

    /// Project the candidates already selected and ordered by the gather
    /// implementation. This method does not reproduce or modify C++ ordering.
    pub fn backtrace_candidates(&self) -> Vec<DpCheckpointBacktraceCandidate> {
        match self {
            Self::EndToEndSseU8(output) => output.candidates.clone(),
            Self::EndToEndSseI16(output) => output.candidates.clone(),
            Self::LocalSseU8(output) => output.sorted_candidates.clone(),
            Self::LocalSseI16Direct(output) | Self::LocalSseI16AfterU8Saturation(output) => {
                output.gather.sorted_candidates.clone()
            }
        }
    }
}

impl DpCheckpointBacktraceDispatchState {
    /// Move the C++-ordered gather candidates into their production backtrace
    /// owner. Full-state/oracle callers keep using `backtrace_candidates()` and
    /// retain both gather and sorted observations.
    pub fn from_gather_production(
        input: DpCheckpointBacktraceDispatchInput,
        output: &mut DpCheckpointGatherOwnedOutput,
    ) -> Self {
        Self::from_gather_and_completed_production(input, output, Vec::new())
    }

    pub fn from_gather_and_completed_production(
        input: DpCheckpointBacktraceDispatchInput,
        output: &mut DpCheckpointGatherOwnedOutput,
        completed_candidates: Vec<DpCheckpointBacktraceCandidate>,
    ) -> Self {
        let mut candidates = match output {
            DpCheckpointGatherOwnedOutput::EndToEndSseU8(output) => {
                drop(std::mem::take(&mut output.candidate_dump_order));
                std::mem::take(&mut output.candidates)
            }
            DpCheckpointGatherOwnedOutput::EndToEndSseI16(output) => {
                drop(std::mem::take(&mut output.candidate_dump_order));
                std::mem::take(&mut output.candidates)
            }
            DpCheckpointGatherOwnedOutput::LocalSseU8(output) => {
                drop(std::mem::take(&mut output.gathered_candidates));
                std::mem::take(&mut output.sorted_candidates)
            }
            DpCheckpointGatherOwnedOutput::LocalSseI16Direct(output)
            | DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(output) => {
                drop(std::mem::take(&mut output.gather.gather_order_candidates));
                std::mem::take(&mut output.gather.sorted_candidates)
            }
        };
        Self::from_candidates_and_completed_production(input, &mut candidates, completed_candidates)
    }
}

impl DpCheckpointGatherCheckpointerRef<'_> {
    pub fn triangle_checkpointer(self) -> TriangleCheckpointer {
        match self {
            Self::EndToEndSseU8(source) => TriangleCheckpointer {
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                low_column: source.low_column,
                high_column: source.high_column,
                diagonal_1: source
                    .diagonal_1
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                diagonal_2: source
                    .diagonal_2
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
            },
            Self::EndToEndSseI16(source) => TriangleCheckpointer {
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                low_column: source.low_column,
                high_column: source.high_column,
                diagonal_1: source
                    .diagonal_1
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                diagonal_2: source
                    .diagonal_2
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
            },
            Self::LocalSseU8(source) => TriangleCheckpointer {
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                low_column: source.low_column,
                high_column: source.high_column,
                diagonal_1: source
                    .diagonal_1
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                diagonal_2: source
                    .diagonal_2
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
            },
            Self::LocalSseI16(source) => TriangleCheckpointer {
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                low_column: source.low_column,
                high_column: source.high_column,
                diagonal_1: source
                    .diagonal_1
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                diagonal_2: source
                    .diagonal_2
                    .iter()
                    .map(|quad| TriangleCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
            },
        }
    }

    pub fn square_checkpointer(self) -> SquareCheckpointer {
        match self {
            Self::EndToEndSseU8(source) => SquareCheckpointer {
                score_width: SquareScoreWidth::U8,
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                perfect_score: source.perfect_score,
                local: source.local,
                low_column: source.low_column,
                high_column: source.high_column,
                vector_iterations: source.vector_iterations,
                rows: source
                    .rows
                    .iter()
                    .map(|quad| SquareCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                column_bytes: flatten_u8_columns(&source.columns),
            },
            Self::EndToEndSseI16(source) => SquareCheckpointer {
                score_width: SquareScoreWidth::I16,
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                perfect_score: source.perfect_score,
                local: source.local,
                low_column: source.low_column,
                high_column: source.high_column,
                vector_iterations: source.vector_iterations,
                rows: source
                    .rows
                    .iter()
                    .map(|quad| SquareCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                column_bytes: flatten_i16_columns_le(&source.columns),
            },
            Self::LocalSseU8(source) => SquareCheckpointer {
                score_width: SquareScoreWidth::U8,
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                perfect_score: source.perfect_score,
                local: source.local,
                low_column: source.low_column,
                high_column: source.high_column,
                vector_iterations: source.vector_iterations,
                rows: source
                    .rows
                    .iter()
                    .map(|quad| SquareCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                column_bytes: flatten_u8_columns(&source.columns),
            },
            Self::LocalSseI16(source) => SquareCheckpointer {
                score_width: SquareScoreWidth::I16,
                period_pow2: source.period_pow2,
                period: source.period,
                low_mask: source.low_mask,
                row_count: source.row_count,
                column_count: source.column_count,
                perfect_score: source.perfect_score,
                local: source.local,
                low_column: source.low_column,
                high_column: source.high_column,
                vector_iterations: source.vector_iterations,
                rows: source
                    .rows
                    .iter()
                    .map(|quad| SquareCpQuad {
                        scores: quad.scores,
                    })
                    .collect(),
                column_bytes: flatten_i16_columns_le(&source.columns),
            },
        }
    }
}

impl TriangleCheckpointerView for DpCheckpointGatherCheckpointerRef<'_> {
    fn period_pow2(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.period_pow2,
            Self::EndToEndSseI16(source) => source.period_pow2,
            Self::LocalSseU8(source) => source.period_pow2,
            Self::LocalSseI16(source) => source.period_pow2,
        }
    }

    fn period(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.period,
            Self::EndToEndSseI16(source) => source.period,
            Self::LocalSseU8(source) => source.period,
            Self::LocalSseI16(source) => source.period,
        }
    }

    fn low_mask(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.low_mask,
            Self::EndToEndSseI16(source) => source.low_mask,
            Self::LocalSseU8(source) => source.low_mask,
            Self::LocalSseI16(source) => source.low_mask,
        }
    }

    fn row_count(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.row_count,
            Self::EndToEndSseI16(source) => source.row_count,
            Self::LocalSseU8(source) => source.row_count,
            Self::LocalSseI16(source) => source.row_count,
        }
    }

    fn column_count(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.column_count,
            Self::EndToEndSseI16(source) => source.column_count,
            Self::LocalSseU8(source) => source.column_count,
            Self::LocalSseI16(source) => source.column_count,
        }
    }

    fn low_column(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.low_column,
            Self::EndToEndSseI16(source) => source.low_column,
            Self::LocalSseU8(source) => source.low_column,
            Self::LocalSseI16(source) => source.low_column,
        }
    }

    fn high_column(&self) -> usize {
        match self {
            Self::EndToEndSseU8(source) => source.high_column,
            Self::EndToEndSseI16(source) => source.high_column,
            Self::LocalSseU8(source) => source.high_column,
            Self::LocalSseI16(source) => source.high_column,
        }
    }

    fn is_checkpointed(&self, row: usize, column: usize) -> bool {
        match self {
            Self::EndToEndSseU8(source) => source.is_checkpointed(row, column),
            Self::EndToEndSseI16(source) => source.is_checkpointed_ee_i16(row, column),
            Self::LocalSseU8(source) => source.is_checkpointed(row, column),
            Self::LocalSseI16(source) => source.is_checkpointed_loc_i16(row, column),
        }
    }

    fn score_triangle(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        match self {
            Self::EndToEndSseU8(source) => source.score_triangle(row, column, logical_hef),
            Self::EndToEndSseI16(source) => source.score_triangle_ee_i16(row, column, logical_hef),
            Self::LocalSseU8(source) => source.score_triangle(row, column, logical_hef),
            Self::LocalSseI16(source) => source.score_triangle_loc_i16(row, column, logical_hef),
        }
    }

    fn diagonal_1_quad(&self, index: usize) -> TriangleCpQuad {
        TriangleCpQuad {
            scores: match self {
                Self::EndToEndSseU8(source) => source.diagonal_1[index].scores,
                Self::EndToEndSseI16(source) => source.diagonal_1[index].scores,
                Self::LocalSseU8(source) => source.diagonal_1[index].scores,
                Self::LocalSseI16(source) => source.diagonal_1[index].scores,
            },
        }
    }

    fn diagonal_2_quad(&self, index: usize) -> TriangleCpQuad {
        TriangleCpQuad {
            scores: match self {
                Self::EndToEndSseU8(source) => source.diagonal_2[index].scores,
                Self::EndToEndSseI16(source) => source.diagonal_2[index].scores,
                Self::LocalSseU8(source) => source.diagonal_2[index].scores,
                Self::LocalSseI16(source) => source.diagonal_2[index].scores,
            },
        }
    }
}

impl SquareCheckpointerView for DpCheckpointGatherCheckpointerRef<'_> {
    fn period_pow2(&self) -> usize {
        TriangleCheckpointerView::period_pow2(self)
    }

    fn period(&self) -> usize {
        TriangleCheckpointerView::period(self)
    }

    fn low_mask(&self) -> usize {
        TriangleCheckpointerView::low_mask(self)
    }

    fn row_count(&self) -> usize {
        TriangleCheckpointerView::row_count(self)
    }

    fn column_count(&self) -> usize {
        TriangleCheckpointerView::column_count(self)
    }

    fn low_column(&self) -> usize {
        TriangleCheckpointerView::low_column(self)
    }

    fn high_column(&self) -> usize {
        TriangleCheckpointerView::high_column(self)
    }

    fn row_quad(&self, index: usize) -> SquareCpQuad {
        SquareCpQuad {
            scores: match self {
                Self::EndToEndSseU8(source) => source.rows[index].scores,
                Self::EndToEndSseI16(source) => source.rows[index].scores,
                Self::LocalSseU8(source) => source.rows[index].scores,
                Self::LocalSseI16(source) => source.rows[index].scores,
            },
        }
    }

    fn previous_column_pair(&self, column_div: usize, row: usize) -> (i16, i16) {
        assert!(column_div > 0);
        let raw_plane_e = 0;
        let raw_plane_h = 2;
        match self {
            Self::EndToEndSseU8(source) => {
                let e = raw_u8_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_e,
                );
                let h = raw_u8_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_h,
                );
                (decode_ee_u8_to_i16(h), decode_ee_u8_to_i16(e))
            }
            Self::EndToEndSseI16(source) => {
                let e = raw_i16_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_e,
                );
                let h = raw_i16_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_h,
                );
                (decode_ee_i16_to_i16(h), decode_ee_i16_to_i16(e))
            }
            Self::LocalSseU8(source) => {
                let e = raw_u8_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_e,
                );
                let h = raw_u8_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_h,
                );
                (i16::from(h), i16::from(e))
            }
            Self::LocalSseI16(source) => {
                let e = raw_i16_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_e,
                );
                let h = raw_i16_column(
                    &source.columns,
                    source.vector_iterations,
                    column_div - 1,
                    row,
                    raw_plane_h,
                );
                (decode_local_i16_to_i16(h), decode_local_i16_to_i16(e))
            }
        }
    }

    fn score_square(&self, row: usize, column: usize, logical_hef: usize) -> i64 {
        match self {
            Self::EndToEndSseU8(source) => source.score_square(row, column, logical_hef),
            Self::EndToEndSseI16(source) => source.score_square_ee_i16(row, column, logical_hef),
            Self::LocalSseU8(source) => source.score_square(row, column, logical_hef),
            Self::LocalSseI16(source) => source.score_square_loc_i16(row, column, logical_hef),
        }
    }
}

fn raw_u8_column(
    columns: &[CheckpointSimdBlock],
    vector_iterations: usize,
    column_div: usize,
    row: usize,
    raw_plane: usize,
) -> u8 {
    let vector_index =
        column_div * vector_iterations * 4 + (row % vector_iterations) * 4 + raw_plane;
    columns[vector_index].as_u8()[row / vector_iterations]
}

fn raw_i16_column(
    columns: &[CheckpointSimdBlock],
    vector_iterations: usize,
    column_div: usize,
    row: usize,
    raw_plane: usize,
) -> i16 {
    let vector_index =
        column_div * vector_iterations * 4 + (row % vector_iterations) * 4 + raw_plane;
    columns[vector_index].as_i16()[row / vector_iterations]
}

fn decode_ee_u8_to_i16(raw: u8) -> i16 {
    if raw == 0 {
        SQUARE_MIN_I16
    } else {
        i16::from(raw) - 0xff
    }
}

fn decode_ee_i16_to_i16(raw: i16) -> i16 {
    if raw == SQUARE_MIN_I16 {
        SQUARE_MIN_I16
    } else {
        raw - 0x7fff
    }
}

fn decode_local_i16_to_i16(raw: i16) -> i16 {
    (i64::from(raw) + 0x8000) as i16
}

fn flatten_u8_columns(columns: &[CheckpointSimdBlock]) -> Vec<u8> {
    columns
        .iter()
        .flat_map(|column| column.as_u8().iter().copied())
        .collect()
}

fn flatten_i16_columns_le(columns: &[CheckpointSimdBlock]) -> Vec<u8> {
    columns
        .iter()
        .flat_map(|column| column.as_i16().iter())
        .flat_map(|lane| lane.to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bowtie2_dp_checkpoint::{
        DpCheckpointAlignmentMode, DpCheckpointMiniFillShape, DpCheckpointScoreWidth,
        EeU8CheckpointQuad,
    };
    use crate::bowtie2_dp_checkpoint_gather_ee_i16::{
        EeI16CheckpointCandidate, EeI16CheckpointQuad,
    };
    use crate::bowtie2_dp_checkpoint_gather_loc_i16::{
        LocI16CheckpointCandidate, LocI16CheckpointFillObservation, LocI16CheckpointGather,
        LocI16CheckpointQuad,
    };
    use crate::bowtie2_dp_checkpoint_gather_loc_u8::LocU8CheckpointQuad;
    use crate::bowtie2_dp_ee_u8::EeU8Candidate;
    use crate::bowtie2_dp_loc_u8::LocU8Candidate;

    #[test]
    fn candidate_aliases_preserve_every_field() {
        let expected = DpCheckpointBacktraceCandidate {
            row: 17,
            column: 29,
            score: -41,
            fate: 3,
        };

        assert_eq!(
            DpCheckpointBacktraceCandidate::from(EeU8Candidate {
                row: 17,
                column: 29,
                score: -41,
                fate: 3,
            }),
            expected
        );
        assert_eq!(
            DpCheckpointBacktraceCandidate::from(EeI16CheckpointCandidate {
                row: 17,
                column: 29,
                score: -41,
                fate: 3,
            }),
            expected
        );
        assert_eq!(
            DpCheckpointBacktraceCandidate::from(LocU8Candidate {
                row: 17,
                column: 29,
                score: -41,
                fate: 3,
            }),
            expected
        );
        assert_eq!(
            DpCheckpointBacktraceCandidate::from(LocI16CheckpointCandidate {
                row: 17,
                column: 29,
                score: -41,
                fate: 3,
            }),
            expected
        );
    }

    fn dispatch_input(
        mode: DpCheckpointAlignmentMode,
        score_width: DpCheckpointScoreWidth,
    ) -> DpCheckpointBacktraceDispatchInput {
        DpCheckpointBacktraceDispatchInput {
            mode,
            score_width,
            shape: DpCheckpointMiniFillShape::Triangle,
            dp_rows: 31,
        }
    }

    fn expected_candidates() -> Vec<DpCheckpointBacktraceCandidate> {
        vec![
            DpCheckpointBacktraceCandidate {
                row: 17,
                column: 29,
                score: 41,
                fate: 0,
            },
            DpCheckpointBacktraceCandidate {
                row: 13,
                column: 23,
                score: 37,
                fate: 0,
            },
        ]
    }

    #[test]
    fn production_progress_moves_only_sorted_checkpoint_candidates() {
        let expected = expected_candidates();
        let ee_u8_candidates = expected
            .iter()
            .copied()
            .map(|candidate| EeU8Candidate {
                row: candidate.row,
                column: candidate.column,
                score: candidate.score,
                fate: candidate.fate,
            })
            .collect::<Vec<_>>();
        let ee_i16_candidates = expected
            .iter()
            .copied()
            .map(|candidate| EeI16CheckpointCandidate {
                row: candidate.row,
                column: candidate.column,
                score: candidate.score,
                fate: candidate.fate,
            })
            .collect::<Vec<_>>();
        let loc_u8_candidates = expected
            .iter()
            .copied()
            .map(|candidate| LocU8Candidate {
                row: candidate.row,
                column: candidate.column,
                score: candidate.score,
                fate: candidate.fate,
            })
            .collect::<Vec<_>>();
        let loc_i16_candidates = expected
            .iter()
            .copied()
            .map(|candidate| LocI16CheckpointCandidate {
                row: candidate.row,
                column: candidate.column,
                score: candidate.score,
                fate: candidate.fate,
            })
            .collect::<Vec<_>>();
        let loc_i16_gather = LocI16CheckpointGather {
            flag: 0,
            best_score: 41,
            aligned: true,
            column_stop: 0,
            last_solution_column: 0,
            metrics: LocI16CheckpointMetrics::default(),
            gather_order_candidates: loc_i16_candidates.clone(),
            sorted_candidates: loc_i16_candidates,
            checkpointer: LocI16Checkpointer::default(),
        };
        let mut outputs = [
            DpCheckpointGatherOwnedOutput::EndToEndSseU8(EeU8CheckpointGatherAlignment {
                checkpointer: EeU8Checkpointer::default(),
                metrics: EeU8DenseMetrics::default(),
                flag: 0,
                best_score: 41,
                aligned: true,
                checkpointed: true,
                sse8_succeeded: true,
                sse16_succeeded: false,
                profile_built: true,
                last_iter: 0,
                last_word: 0,
                raw_last_row_scores: Vec::new(),
                last_row_scores: Vec::new(),
                candidate_dump_order: ee_u8_candidates.clone(),
                candidates: ee_u8_candidates,
            }),
            DpCheckpointGatherOwnedOutput::EndToEndSseI16(EeI16CheckpointAlignment {
                checkpointer: EeI16Checkpointer::default(),
                metrics: EeI16CheckpointMetrics::default(),
                flag: 0,
                best_score: 41,
                aligned: true,
                sse8_succeeded: false,
                sse16_succeeded: true,
                profile_built: true,
                last_iter: 0,
                last_word: 0,
                last_row_scores: Vec::new(),
                candidate_dump_order: ee_i16_candidates.clone(),
                candidates: ee_i16_candidates,
                minimum_h_cells: 0,
            }),
            DpCheckpointGatherOwnedOutput::LocalSseU8(LocU8CheckpointGatherProductionOutput {
                checkpointer: LocU8Checkpointer::default(),
                metrics: LocU8DenseMetrics::default(),
                flag: 0,
                best_score: 41,
                aligned: true,
                sse8_succeeded: true,
                i16_fallback_required: false,
                gathered_candidates: loc_u8_candidates.clone(),
                sorted_candidates: loc_u8_candidates,
            }),
            DpCheckpointGatherOwnedOutput::LocalSseI16Direct(LocI16CheckpointProductionSequence {
                prepass: LocI16CheckpointFillObservation {
                    flag: 0,
                    best_score: 41,
                    column_stop: 0,
                    last_solution_column: 0,
                    lazy_f_fixups: 0,
                },
                gather: loc_i16_gather.clone(),
                metrics: LocI16CheckpointMetrics::default(),
                sse8_succeeded: false,
                sse16_succeeded: true,
                aligned: true,
            }),
            DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(
                LocI16CheckpointProductionSequence {
                    prepass: LocI16CheckpointFillObservation {
                        flag: 0,
                        best_score: 41,
                        column_stop: 0,
                        last_solution_column: 0,
                        lazy_f_fixups: 0,
                    },
                    gather: loc_i16_gather,
                    metrics: LocI16CheckpointMetrics::default(),
                    sse8_succeeded: false,
                    sse16_succeeded: true,
                    aligned: true,
                },
            ),
        ];

        for output in &mut outputs {
            let oracle_snapshot = output.clone();
            let expected_checkpointer = match &oracle_snapshot {
                DpCheckpointGatherOwnedOutput::EndToEndSseU8(output) => output.checkpointer.clone(),
                DpCheckpointGatherOwnedOutput::EndToEndSseI16(output) => {
                    output.checkpointer.clone()
                }
                DpCheckpointGatherOwnedOutput::LocalSseU8(output) => output.checkpointer.clone(),
                DpCheckpointGatherOwnedOutput::LocalSseI16Direct(output)
                | DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(output) => {
                    output.gather.checkpointer.clone()
                }
            };
            assert_eq!(
                oracle_snapshot.clone().into_checkpointer(),
                expected_checkpointer
            );
            assert_eq!(output.backtrace_candidates(), expected);
            assert_eq!(*output, oracle_snapshot);
            let (candidate_pointer, candidate_length, candidate_capacity) = match output {
                DpCheckpointGatherOwnedOutput::EndToEndSseU8(output) => (
                    output.candidates.as_ptr(),
                    output.candidates.len(),
                    output.candidates.capacity(),
                ),
                DpCheckpointGatherOwnedOutput::EndToEndSseI16(output) => (
                    output.candidates.as_ptr(),
                    output.candidates.len(),
                    output.candidates.capacity(),
                ),
                DpCheckpointGatherOwnedOutput::LocalSseU8(output) => (
                    output.sorted_candidates.as_ptr(),
                    output.sorted_candidates.len(),
                    output.sorted_candidates.capacity(),
                ),
                DpCheckpointGatherOwnedOutput::LocalSseI16Direct(output)
                | DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(output) => (
                    output.gather.sorted_candidates.as_ptr(),
                    output.gather.sorted_candidates.len(),
                    output.gather.sorted_candidates.capacity(),
                ),
            };
            let mode = if output.branch().local() {
                DpCheckpointAlignmentMode::Local
            } else {
                DpCheckpointAlignmentMode::EndToEnd
            };
            let score_width = match output.score_width() {
                DpSwAlignerCheckpointScoreWidth::U8 => DpCheckpointScoreWidth::U8,
                DpSwAlignerCheckpointScoreWidth::I16 => DpCheckpointScoreWidth::I16,
            };
            let progress = DpCheckpointBacktraceDispatchState::from_gather_production(
                dispatch_input(mode, score_width),
                output,
            );

            assert_eq!(progress.candidates, expected);
            assert_eq!(progress.candidates.as_ptr(), candidate_pointer);
            assert_eq!(progress.candidates.len(), candidate_length);
            assert_eq!(progress.candidates.capacity(), candidate_capacity);
            assert!(progress.completed_candidates.is_empty());
            assert_eq!(progress.current_alignment, 0);
            assert!(output.backtrace_candidates().is_empty());
            match output {
                DpCheckpointGatherOwnedOutput::EndToEndSseU8(output) => {
                    assert!(output.candidate_dump_order.is_empty());
                    assert_eq!(output.candidate_dump_order.capacity(), 0);
                    assert!(output.candidates.is_empty());
                    assert_eq!(output.candidates.capacity(), 0);
                }
                DpCheckpointGatherOwnedOutput::EndToEndSseI16(output) => {
                    assert!(output.candidate_dump_order.is_empty());
                    assert_eq!(output.candidate_dump_order.capacity(), 0);
                    assert!(output.candidates.is_empty());
                    assert_eq!(output.candidates.capacity(), 0);
                }
                DpCheckpointGatherOwnedOutput::LocalSseU8(output) => {
                    assert!(output.gathered_candidates.is_empty());
                    assert_eq!(output.gathered_candidates.capacity(), 0);
                    assert!(output.sorted_candidates.is_empty());
                    assert_eq!(output.sorted_candidates.capacity(), 0);
                }
                DpCheckpointGatherOwnedOutput::LocalSseI16Direct(output)
                | DpCheckpointGatherOwnedOutput::LocalSseI16AfterU8Saturation(output) => {
                    assert!(output.gather.gather_order_candidates.is_empty());
                    assert_eq!(output.gather.gather_order_candidates.capacity(), 0);
                    assert!(output.gather.sorted_candidates.is_empty());
                    assert_eq!(output.gather.sorted_candidates.capacity(), 0);
                }
            }
        }
    }

    fn assert_triangle_fields(checkpointer: &TriangleCheckpointer) {
        assert_eq!(checkpointer.period_pow2, 2);
        assert_eq!(checkpointer.period, 4);
        assert_eq!(checkpointer.low_mask, 3);
        assert_eq!(checkpointer.row_count, 5);
        assert_eq!(checkpointer.column_count, 7);
        assert_eq!(checkpointer.low_column, 1);
        assert_eq!(checkpointer.high_column, 6);
        assert_eq!(
            checkpointer.diagonal_1[0].scores,
            [i16::MIN, -255, 0, 32767]
        );
        assert_eq!(checkpointer.diagonal_2[0].scores, [-32767, -1, 255, 1234]);
    }

    fn assert_borrowed_view_matches_legacy_conversion(
        source_ref: DpCheckpointGatherCheckpointerRef<'_>,
    ) {
        let triangle = source_ref.triangle_checkpointer();
        let square = source_ref.square_checkpointer();
        assert_eq!(
            TriangleCheckpointerView::period_pow2(&source_ref),
            triangle.period_pow2
        );
        assert_eq!(
            TriangleCheckpointerView::period(&source_ref),
            triangle.period
        );
        assert_eq!(
            TriangleCheckpointerView::low_mask(&source_ref),
            triangle.low_mask
        );
        assert_eq!(
            TriangleCheckpointerView::row_count(&source_ref),
            triangle.row_count
        );
        assert_eq!(
            TriangleCheckpointerView::column_count(&source_ref),
            triangle.column_count
        );
        assert_eq!(
            TriangleCheckpointerView::diagonal_1_quad(&source_ref, 0),
            triangle.diagonal_1[0]
        );
        assert_eq!(
            TriangleCheckpointerView::diagonal_2_quad(&source_ref, 0),
            triangle.diagonal_2[0]
        );
        for logical_hef in 0..3 {
            let concrete_triangle_score = match source_ref {
                DpCheckpointGatherCheckpointerRef::EndToEndSseU8(source) => {
                    source.score_triangle(0, 2, logical_hef)
                }
                DpCheckpointGatherCheckpointerRef::EndToEndSseI16(source) => {
                    source.score_triangle(0, 2, logical_hef)
                }
                DpCheckpointGatherCheckpointerRef::LocalSseU8(source) => {
                    source.score_triangle(0, 2, logical_hef)
                }
                DpCheckpointGatherCheckpointerRef::LocalSseI16(source) => {
                    source.score_triangle_loc_i16(0, 2, logical_hef)
                }
            };
            assert_eq!(
                TriangleCheckpointerView::score_triangle(&source_ref, 0, 2, logical_hef),
                concrete_triangle_score
            );
        }
        for logical_hef in [0, 2] {
            let concrete_square_score = match source_ref {
                DpCheckpointGatherCheckpointerRef::EndToEndSseU8(source) => {
                    source.score_square(3, 0, logical_hef)
                }
                DpCheckpointGatherCheckpointerRef::EndToEndSseI16(source) => {
                    source.score_square(3, 0, logical_hef)
                }
                DpCheckpointGatherCheckpointerRef::LocalSseU8(source) => {
                    source.score_square(3, 0, logical_hef)
                }
                DpCheckpointGatherCheckpointerRef::LocalSseI16(source) => {
                    source.score_square_loc_i16(3, 0, logical_hef)
                }
            };
            assert_eq!(
                SquareCheckpointerView::score_square(&source_ref, 3, 0, logical_hef),
                concrete_square_score
            );
        }
        assert_eq!(
            SquareCheckpointerView::row_quad(&source_ref, 0),
            square.rows[0]
        );
    }

    fn set_ee_u8_common(source: &mut EeU8Checkpointer) {
        source.period_pow2 = 2;
        source.period = 4;
        source.low_mask = 3;
        source.row_count = 5;
        source.column_count = 7;
        source.perfect_score = 11;
        source.local = false;
        source.low_column = 1;
        source.high_column = 6;
        source.vector_iterations = 1;
        source.diagonal_1 = vec![EeU8CheckpointQuad {
            scores: [i16::MIN, -255, 0, 32767],
        }];
        source.diagonal_2 = vec![EeU8CheckpointQuad {
            scores: [-32767, -1, 255, 1234],
        }];
        source.rows = vec![EeU8CheckpointQuad {
            scores: [i16::MIN, -17, 23, 99],
        }];
        source.columns = vec![CheckpointSimdBlock::from_bytes([
            0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ])];
    }

    #[test]
    fn ee_u8_triangle_and_square_conversion_are_lossless() {
        let mut source = EeU8Checkpointer::default();
        set_ee_u8_common(&mut source);
        let source_ref = DpCheckpointGatherCheckpointerRef::EndToEndSseU8(&source);

        assert_borrowed_view_matches_legacy_conversion(source_ref);
        assert_triangle_fields(&source_ref.triangle_checkpointer());
        let square = source_ref.square_checkpointer();
        assert_eq!(square.score_width, SquareScoreWidth::U8);
        assert!(!square.local);
        assert_eq!(square.perfect_score, 11);
        assert_eq!(square.rows[0].scores, [i16::MIN, -17, 23, 99]);
        assert_eq!(square.column_bytes.as_slice(), source.columns[0].as_u8());
    }

    #[test]
    fn ee_i16_triangle_and_square_conversion_are_lossless_little_endian() {
        let mut source = EeI16Checkpointer::default();
        source.period_pow2 = 2;
        source.period = 4;
        source.low_mask = 3;
        source.row_count = 5;
        source.column_count = 7;
        source.perfect_score = -3;
        source.local = false;
        source.low_column = 1;
        source.high_column = 6;
        source.vector_iterations = 1;
        source.diagonal_1 = vec![EeI16CheckpointQuad {
            scores: [i16::MIN, -255, 0, 32767],
        }];
        source.diagonal_2 = vec![EeI16CheckpointQuad {
            scores: [-32767, -1, 255, 1234],
        }];
        source.rows = vec![EeI16CheckpointQuad {
            scores: [i16::MIN, -17, 23, 99],
        }];
        source.columns = vec![CheckpointSimdBlock::from_bytes([
            0x00, 0x80, 0x01, 0x80, 0x00, 0xff, 0xff, 0xff, 0x00, 0x00, 0x01, 0x00, 0x34, 0x12,
            0xff, 0x7f,
        ])];
        let source_ref = DpCheckpointGatherCheckpointerRef::EndToEndSseI16(&source);

        assert_borrowed_view_matches_legacy_conversion(source_ref);
        assert_triangle_fields(&source_ref.triangle_checkpointer());
        let square = source_ref.square_checkpointer();
        assert_eq!(square.score_width, SquareScoreWidth::I16);
        assert!(!square.local);
        assert_eq!(square.perfect_score, -3);
        assert_eq!(square.rows[0].scores, [i16::MIN, -17, 23, 99]);
        assert_eq!(
            square.column_bytes,
            source.columns[0]
                .as_i16()
                .iter()
                .flat_map(|lane| lane.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn local_u8_triangle_and_square_conversion_are_lossless() {
        let mut source = LocU8Checkpointer::default();
        source.period_pow2 = 2;
        source.period = 4;
        source.low_mask = 3;
        source.row_count = 5;
        source.column_count = 7;
        source.perfect_score = 10;
        source.local = true;
        source.low_column = 1;
        source.high_column = 6;
        source.vector_iterations = 1;
        source.diagonal_1 = vec![LocU8CheckpointQuad {
            scores: [i16::MIN, -255, 0, 32767],
        }];
        source.diagonal_2 = vec![LocU8CheckpointQuad {
            scores: [-32767, -1, 255, 1234],
        }];
        source.rows = vec![LocU8CheckpointQuad {
            scores: [0, 1, 254, 255],
        }];
        source.columns = vec![CheckpointSimdBlock::from_bytes([
            0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ])];
        let source_ref = DpCheckpointGatherCheckpointerRef::LocalSseU8(&source);

        assert_borrowed_view_matches_legacy_conversion(source_ref);
        assert_triangle_fields(&source_ref.triangle_checkpointer());
        let square = source_ref.square_checkpointer();
        assert_eq!(square.score_width, SquareScoreWidth::U8);
        assert!(square.local);
        assert_eq!(square.rows[0].scores, [0, 1, 254, 255]);
        assert_eq!(square.column_bytes.as_slice(), source.columns[0].as_u8());
    }

    #[test]
    fn local_i16_triangle_and_square_conversion_are_lossless_little_endian() {
        let mut source = LocI16Checkpointer::default();
        source.period_pow2 = 2;
        source.period = 4;
        source.low_mask = 3;
        source.row_count = 5;
        source.column_count = 7;
        source.perfect_score = 10;
        source.local = true;
        source.low_column = 1;
        source.high_column = 6;
        source.vector_iterations = 1;
        source.diagonal_1 = vec![LocI16CheckpointQuad {
            scores: [i16::MIN, -255, 0, 32767],
        }];
        source.diagonal_2 = vec![LocI16CheckpointQuad {
            scores: [-32767, -1, 255, 1234],
        }];
        source.rows = vec![LocI16CheckpointQuad {
            scores: [i16::MIN, -17, 23, 99],
        }];
        source.columns = vec![CheckpointSimdBlock::from_bytes([
            0x00, 0x80, 0x01, 0x80, 0x00, 0xff, 0xff, 0xff, 0x00, 0x00, 0x01, 0x00, 0x34, 0x12,
            0xff, 0x7f,
        ])];
        let source_ref = DpCheckpointGatherCheckpointerRef::LocalSseI16(&source);

        assert_borrowed_view_matches_legacy_conversion(source_ref);
        assert_triangle_fields(&source_ref.triangle_checkpointer());
        let square = source_ref.square_checkpointer();
        assert_eq!(square.score_width, SquareScoreWidth::I16);
        assert!(square.local);
        assert_eq!(square.rows[0].scores, [i16::MIN, -17, 23, 99]);
        assert_eq!(
            square.column_bytes,
            source.columns[0]
                .as_i16()
                .iter()
                .flat_map(|lane| lane.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
}
