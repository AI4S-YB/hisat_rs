use crate::genome_hit::GenomeHitScoring;
use std::fmt;

pub trait DpCheckpointSubstitutionScoring {
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64;
}

/// Current pristine build target conversion from C++ `int` to `int16_t`.
/// GCC/x86 preserves the low 16 bits and interprets them as two's complement.
pub const fn cxx_i16_from_wide(value: i64) -> i16 {
    value as i16
}

pub const DP_CHECKPOINT_READ_CODE_COUNT: usize = 5;
pub const DP_CHECKPOINT_REFERENCE_MASK_COUNT: usize = 17;
pub const DP_CHECKPOINT_QUALITY_COUNT: usize = 256;
pub const DP_CHECKPOINT_SCORE_COUNT: usize = DP_CHECKPOINT_READ_CODE_COUNT
    * DP_CHECKPOINT_REFERENCE_MASK_COUNT
    * DP_CHECKPOINT_QUALITY_COUNT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpCheckpointScoreTableDomainError {
    ReadCode(u8),
    ReferenceMask(u8),
}

impl fmt::Display for DpCheckpointScoreTableDomainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadCode(read_code) => write!(
                formatter,
                "checkpoint read code {read_code} is outside 0..={}",
                DP_CHECKPOINT_READ_CODE_COUNT - 1
            ),
            Self::ReferenceMask(reference_mask) => write!(
                formatter,
                "checkpoint reference mask {reference_mask} is outside 0..={}",
                DP_CHECKPOINT_REFERENCE_MASK_COUNT - 1
            ),
        }
    }
}

impl std::error::Error for DpCheckpointScoreTableDomainError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpCheckpointScoreTable {
    scores: Vec<i64>,
}

impl DpCheckpointScoreTable {
    pub fn from_scoring<S: GenomeHitScoring + ?Sized>(scoring: &S) -> Self {
        let mut table = Self {
            scores: Vec::with_capacity(DP_CHECKPOINT_SCORE_COUNT),
        };
        table.reinitialize_from_scoring(scoring);
        table
    }

    pub fn reinitialize_from_scoring<S: GenomeHitScoring + ?Sized>(&mut self, scoring: &S) {
        self.scores.clear();
        for read_code in 0..DP_CHECKPOINT_READ_CODE_COUNT as u8 {
            for reference_mask in 0..DP_CHECKPOINT_REFERENCE_MASK_COUNT as u8 {
                for quality in 0..DP_CHECKPOINT_QUALITY_COUNT {
                    self.scores
                        .push(scoring.score(read_code, reference_mask, quality as u8));
                }
            }
        }
        debug_assert_eq!(self.scores.len(), DP_CHECKPOINT_SCORE_COUNT);
    }

    pub fn index(
        read_code: u8,
        reference_mask: u8,
        quality: u8,
    ) -> Result<usize, DpCheckpointScoreTableDomainError> {
        if usize::from(read_code) >= DP_CHECKPOINT_READ_CODE_COUNT {
            return Err(DpCheckpointScoreTableDomainError::ReadCode(read_code));
        }
        if usize::from(reference_mask) >= DP_CHECKPOINT_REFERENCE_MASK_COUNT {
            return Err(DpCheckpointScoreTableDomainError::ReferenceMask(
                reference_mask,
            ));
        }
        Ok(Self::index_in_domain(read_code, reference_mask, quality))
    }

    pub const fn index_in_domain(read_code: u8, reference_mask: u8, quality: u8) -> usize {
        ((read_code as usize * DP_CHECKPOINT_REFERENCE_MASK_COUNT) + reference_mask as usize)
            * DP_CHECKPOINT_QUALITY_COUNT
            + quality as usize
    }

    pub fn coordinates(index: usize) -> Option<(u8, u8, u8)> {
        if index >= DP_CHECKPOINT_SCORE_COUNT {
            return None;
        }
        let quality = (index % DP_CHECKPOINT_QUALITY_COUNT) as u8;
        let pair_index = index / DP_CHECKPOINT_QUALITY_COUNT;
        let reference_mask = (pair_index % DP_CHECKPOINT_REFERENCE_MASK_COUNT) as u8;
        let read_code = (pair_index / DP_CHECKPOINT_REFERENCE_MASK_COUNT) as u8;
        Some((read_code, reference_mask, quality))
    }

    pub fn score(
        &self,
        read_code: u8,
        reference_mask: u8,
        quality: u8,
    ) -> Result<i64, DpCheckpointScoreTableDomainError> {
        let index = Self::index(read_code, reference_mask, quality)?;
        Ok(self.scores[index])
    }

    pub fn scores(&self) -> &[i64] {
        &self.scores
    }

    pub fn allocation(&self) -> (usize, usize) {
        (self.scores.as_ptr() as usize, self.scores.capacity())
    }
}

impl DpCheckpointSubstitutionScoring for DpCheckpointScoreTable {
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        self.score(read_code, reference_mask, phred_quality)
            .expect("checkpoint substitution coordinates must be in the C++ domain")
    }
}

#[cfg(test)]
impl crate::bowtie2_dp_checkpoint::bowtie2_dp_checkpoint_triangle::DpCheckpointSubstitutionScoring
    for DpCheckpointScoreTable
{
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        DpCheckpointSubstitutionScoring::score_wide(self, read_code, reference_mask, phred_quality)
    }
}

#[cfg(test)]
impl crate::bowtie2_dp_checkpoint::bowtie2_dp_checkpoint_square::DpCheckpointSubstitutionScoring
    for DpCheckpointScoreTable
{
    fn score_wide(&self, read_code: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        DpCheckpointSubstitutionScoring::score_wide(self, read_code, reference_mask, phred_quality)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct QualityDependentScoring;

    impl GenomeHitScoring for QualityDependentScoring {
        fn score(&self, read_base: u8, reference_mask: u8, phred_quality: u8) -> i64 {
            i64::from(read_base) * 1_000_000
                + i64::from(reference_mask) * 10_000
                + i64::from(phred_quality) * 17
                - 40_000
        }

        fn soft_clip_penalty(&self, _ascii_quality: u8) -> i64 {
            0
        }
        fn match_bonus(&self) -> i64 {
            0
        }
        fn read_gap_open(&self) -> i64 {
            0
        }
        fn read_gap_extend(&self) -> i64 {
            0
        }
        fn reference_gap_open(&self) -> i64 {
            0
        }
        fn reference_gap_extend(&self) -> i64 {
            0
        }
        fn gap_barrier(&self) -> i32 {
            0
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

    #[test]
    fn snapshot_matches_scoring_over_the_full_domain() {
        let scoring = QualityDependentScoring;
        let table = DpCheckpointScoreTable::from_scoring(&scoring);

        assert_eq!(table.scores().len(), DP_CHECKPOINT_SCORE_COUNT);
        for read_code in 0..DP_CHECKPOINT_READ_CODE_COUNT as u8 {
            for reference_mask in 0..DP_CHECKPOINT_REFERENCE_MASK_COUNT as u8 {
                for quality in 0..=u8::MAX {
                    assert_eq!(
                        table.score(read_code, reference_mask, quality),
                        Ok(scoring.score(read_code, reference_mask, quality))
                    );
                }
            }
        }
    }

    #[test]
    fn warm_reinitialize_retains_score_table_allocation() {
        let mut table = DpCheckpointScoreTable::from_scoring(&QualityDependentScoring);
        let allocation = table.allocation();
        table.reinitialize_from_scoring(&QualityDependentScoring);
        assert_eq!(table.allocation(), allocation);
    }

    #[test]
    fn index_order_and_inverse_cover_boundaries() {
        assert_eq!(DpCheckpointScoreTable::index(0, 0, 0), Ok(0));
        assert_eq!(DpCheckpointScoreTable::index(0, 0, 255), Ok(255));
        assert_eq!(DpCheckpointScoreTable::index(0, 1, 0), Ok(256));
        assert_eq!(
            DpCheckpointScoreTable::index(4, 16, 255),
            Ok(DP_CHECKPOINT_SCORE_COUNT - 1)
        );

        for index in 0..DP_CHECKPOINT_SCORE_COUNT {
            let coordinates = DpCheckpointScoreTable::coordinates(index).unwrap();
            assert_eq!(
                DpCheckpointScoreTable::index(coordinates.0, coordinates.1, coordinates.2),
                Ok(index)
            );
        }
        assert_eq!(
            DpCheckpointScoreTable::coordinates(DP_CHECKPOINT_SCORE_COUNT),
            None
        );
    }

    #[test]
    fn checked_access_rejects_values_outside_the_cpp_domain() {
        let table = DpCheckpointScoreTable::from_scoring(&QualityDependentScoring);

        assert_eq!(
            DpCheckpointScoreTable::index(5, 0, 0),
            Err(DpCheckpointScoreTableDomainError::ReadCode(5))
        );
        assert_eq!(
            DpCheckpointScoreTable::index(0, 17, 0),
            Err(DpCheckpointScoreTableDomainError::ReferenceMask(17))
        );
        assert_eq!(
            table.score(u8::MAX, 0, u8::MAX),
            Err(DpCheckpointScoreTableDomainError::ReadCode(u8::MAX))
        );
        assert_eq!(
            table.score(0, u8::MAX, u8::MAX),
            Err(DpCheckpointScoreTableDomainError::ReferenceMask(u8::MAX))
        );
    }

    #[test]
    fn target_i16_conversion_preserves_low_bits_without_saturation() {
        assert_eq!(cxx_i16_from_wide(32_767), 32_767);
        assert_eq!(cxx_i16_from_wide(32_768), i16::MIN);
        assert_eq!(cxx_i16_from_wide(65_535), -1);
        assert_eq!(cxx_i16_from_wide(-32_769), i16::MAX);
    }
}
