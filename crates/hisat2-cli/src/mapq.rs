//! Mechanical ports of the C++ MAPQ calculators in `unique.h`/`unique.cpp`.

const UNP_NOSEC_PERF: u8 = 44;
const UNP_NOSEC: [u8; 11] = [43, 42, 41, 36, 32, 27, 20, 11, 4, 1, 0];
const UNP_SEC_PERF: [u8; 11] = [2, 16, 23, 30, 31, 32, 34, 36, 38, 40, 42];
const UNP_SEC: [[u8; 11]; 11] = [
    [2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0],
    [20, 14, 7, 3, 2, 1, 0, 0, 0, 0, 0],
    [20, 16, 10, 6, 3, 1, 0, 0, 0, 0, 0],
    [20, 17, 13, 9, 3, 1, 1, 0, 0, 0, 0],
    [21, 19, 15, 9, 5, 2, 2, 0, 0, 0, 0],
    [22, 21, 16, 11, 10, 5, 0, 0, 0, 0, 0],
    [23, 22, 19, 16, 11, 0, 0, 0, 0, 0, 0],
    [24, 25, 21, 30, 0, 0, 0, 0, 0, 0, 0],
    [30, 26, 29, 0, 0, 0, 0, 0, 0, 0, 0],
    [30, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];
const PAIR_NOSEC_PERF: u8 = 44;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapqCalculator {
    BowtieMapq,
    BowtieMapq2,
    BowtieMapq3,
}

/// Mechanical equivalent of C++ `new_mapq`: version 3 selects v3, version 2
/// selects v2, and every other integer selects v1 (`BowtieMapq`).
pub const fn new_mapq(version: i32) -> MapqCalculator {
    if version == 3 {
        MapqCalculator::BowtieMapq3
    } else if version == 2 {
        MapqCalculator::BowtieMapq2
    } else {
        MapqCalculator::BowtieMapq
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowtieMapqScoreInput {
    pub perfect_score: i64,
    pub minimum_score: i64,
    pub best_score: i64,
    pub second_best_score: Option<i64>,
    pub equal_second_best: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowtieMapqInput {
    pub can_max: bool,
    pub exhausted: bool,
    pub monotone: bool,
    pub paired: bool,
    pub mate_scores: Option<BowtieMapqScoreInput>,
    pub paired_scores: Option<BowtieMapqScoreInput>,
}

impl MapqCalculator {
    pub fn mapq(self, input: BowtieMapqInput) -> Option<u8> {
        match self {
            // C++ BowtieMapq always reads best(mate1)/secbest(mate1), even
            // when AlnSetSumm::paired() is true.
            Self::BowtieMapq => match input.mate_scores {
                Some(scores) => Some(bowtie_mapq_v1(BowtieMapq1Input {
                    can_max: input.can_max,
                    exhausted: input.exhausted,
                    perfect_score: scores.perfect_score,
                    minimum_score: scores.minimum_score,
                    best_score: scores.best_score,
                    second_best_score: scores.second_best_score,
                })),
                // C++ tests secbest(mate) and returns here before reading the
                // invalid best(mate), including paired summaries with empty
                // rs1u/rs2u buckets.
                None if !input.can_max && !input.exhausted => Some(255),
                None => None,
            },
            // C++ BowtieMapq2 switches to bestPaired()/secbestPaired() only
            // when AlnSetSumm::paired() is true.
            Self::BowtieMapq2 => {
                let scores = if input.paired {
                    input.paired_scores
                } else {
                    input.mate_scores
                }?;
                Some(bowtie_mapq_v2(BowtieMapq2Input {
                    can_max: input.can_max,
                    exhausted: input.exhausted,
                    monotone: input.monotone,
                    perfect_score: scores.perfect_score,
                    minimum_score: scores.minimum_score,
                    best_score: scores.best_score,
                    second_best_score: scores.second_best_score,
                    equal_second_best: scores.equal_second_best,
                }))
            }
            // C++ BowtieMapq3 returns pair_nosec_perf before reading any
            // mate score whenever AlnSetSumm::paired() is true.
            Self::BowtieMapq3 if input.paired => Some(PAIR_NOSEC_PERF),
            Self::BowtieMapq3 => match input.mate_scores {
                Some(scores) => Some(bowtie_mapq_v3(BowtieMapq3Input {
                    can_max: input.can_max,
                    exhausted: input.exhausted,
                    perfect_score: scores.perfect_score,
                    minimum_score: scores.minimum_score,
                    best_score: scores.best_score,
                    second_best_score: scores.second_best_score,
                })),
                // BowtieMapq3 performs the same no-secondary early return
                // before reading an invalid best(mate).
                None if !input.can_max && !input.exhausted => Some(255),
                None => None,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowtieMapq1Input {
    pub can_max: bool,
    pub exhausted: bool,
    pub perfect_score: i64,
    pub minimum_score: i64,
    pub best_score: i64,
    pub second_best_score: Option<i64>,
}

pub fn bowtie_mapq_v1(input: BowtieMapq1Input) -> u8 {
    let has_second_best = input.second_best_score.is_some();
    if !input.can_max && !input.exhausted && !has_second_best {
        return 255;
    }

    debug_assert!(input.perfect_score >= input.minimum_score);
    let score_range = input.perfect_score - input.minimum_score;
    let sixth_2 =
        (input.perfect_score as f64 - score_range as f64 * f64::from(0.1666_f32) * 2.0) as f32;
    let sixth_3 =
        (input.perfect_score as f64 - score_range as f64 * f64::from(0.1666_f32) * 3.0) as f32;

    let Some(second_best) = input.second_best_score else {
        return if input.best_score as f32 >= sixth_2 {
            37
        } else if input.best_score as f32 >= sixth_3 {
            25
        } else {
            10
        };
    };

    let best_diff = score_abs_diff(input.best_score, second_best) as f64;
    let score_range = score_range as f64;
    if best_diff >= score_range * 0.1666 * 5.0 {
        6
    } else if best_diff >= score_range * 0.1666 * 4.0 {
        5
    } else if best_diff >= score_range * 0.1666 * 3.0 {
        4
    } else if best_diff >= score_range * 0.1666 * 2.0 {
        3
    } else if best_diff >= score_range * 0.1666 {
        2
    } else {
        1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowtieMapq3Input {
    pub can_max: bool,
    pub exhausted: bool,
    pub perfect_score: i64,
    pub minimum_score: i64,
    pub best_score: i64,
    pub second_best_score: Option<i64>,
}

pub fn bowtie_mapq_v3(input: BowtieMapq3Input) -> u8 {
    let has_second_best = input.second_best_score.is_some();
    if !input.can_max && !input.exhausted && !has_second_best {
        return 255;
    }

    debug_assert!(input.perfect_score >= input.minimum_score);
    let score_range = input.perfect_score - input.minimum_score;
    debug_assert!(score_range > 0);
    let best = input.perfect_score - input.best_score;
    let best_bin = ((best as f64) * (10.0 / score_range as f64) + 0.5) as usize;
    debug_assert!(best_bin < 11);

    if let Some(second_best) = input.second_best_score {
        debug_assert!(input.best_score >= second_best);
        let diff = input.best_score - second_best;
        let diff_bin = ((diff as f64) * (10.0 / score_range as f64) + 0.5) as usize;
        debug_assert!(diff_bin < 11);
        if best == input.perfect_score {
            UNP_SEC_PERF[best_bin]
        } else {
            UNP_SEC[diff_bin][best_bin]
        }
    } else if best == input.perfect_score {
        UNP_NOSEC_PERF
    } else {
        UNP_NOSEC[best_bin]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BowtieMapq2Input {
    pub can_max: bool,
    pub exhausted: bool,
    pub monotone: bool,
    pub perfect_score: i64,
    pub minimum_score: i64,
    pub best_score: i64,
    pub second_best_score: Option<i64>,
    pub equal_second_best: bool,
}

pub fn bowtie_mapq_v2(input: BowtieMapq2Input) -> u8 {
    let has_second_best = input.second_best_score.is_some();
    let equal_second_best = has_second_best && input.equal_second_best;
    if !input.can_max && !input.exhausted && (!has_second_best || !equal_second_best) {
        return 60;
    }

    debug_assert!(input.perfect_score >= input.minimum_score);
    let score_range = input.perfect_score - input.minimum_score;
    let best_over = input.best_score - input.minimum_score;

    let mapq = if input.monotone {
        end_to_end_mapq(input, score_range, best_over)
    } else {
        local_mapq(input, score_range, best_over)
    };
    u8::try_from(mapq).expect("C++ BowtieMapq2 result fits u8")
}

fn end_to_end_mapq(input: BowtieMapq2Input, score_range: i64, best_over: i64) -> i64 {
    let Some(second_best) = input.second_best_score else {
        return if ge_fraction(best_over, score_range, 0.8) {
            42
        } else if ge_fraction(best_over, score_range, 0.7) {
            40
        } else if ge_fraction(best_over, score_range, 0.6) {
            24
        } else if ge_fraction(best_over, score_range, 0.5) {
            23
        } else if ge_fraction(best_over, score_range, 0.4) {
            8
        } else if ge_fraction(best_over, score_range, 0.3) {
            3
        } else {
            0
        };
    };

    let best_diff = score_abs_diff(input.best_score, second_best);
    if ge_fraction_u64(best_diff, score_range, 0.9) {
        if best_over == score_range { 39 } else { 33 }
    } else if ge_fraction_u64(best_diff, score_range, 0.8) {
        if best_over == score_range { 38 } else { 27 }
    } else if ge_fraction_u64(best_diff, score_range, 0.7) {
        if best_over == score_range { 37 } else { 26 }
    } else if ge_fraction_u64(best_diff, score_range, 0.6) {
        if best_over == score_range { 36 } else { 22 }
    } else if ge_fraction_u64(best_diff, score_range, 0.5) {
        if best_over == score_range {
            35
        } else if ge_fraction(best_over, score_range, 0.84) {
            25
        } else if ge_fraction(best_over, score_range, 0.68) {
            16
        } else {
            5
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.4) {
        if best_over == score_range {
            34
        } else if ge_fraction(best_over, score_range, 0.84) {
            21
        } else if ge_fraction(best_over, score_range, 0.68) {
            14
        } else {
            4
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.3) {
        if best_over == score_range {
            32
        } else if ge_fraction(best_over, score_range, 0.88) {
            18
        } else if ge_fraction(best_over, score_range, 0.67) {
            15
        } else {
            3
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.2) {
        if best_over == score_range {
            31
        } else if ge_fraction(best_over, score_range, 0.88) {
            17
        } else if ge_fraction(best_over, score_range, 0.67) {
            11
        } else {
            0
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.1) {
        if best_over == score_range {
            30
        } else if ge_fraction(best_over, score_range, 0.88) {
            12
        } else if ge_fraction(best_over, score_range, 0.67) {
            7
        } else {
            0
        }
    } else if best_diff > 0 {
        if ge_fraction(best_over, score_range, 0.67) {
            6
        } else {
            2
        }
    } else if ge_fraction(best_over, score_range, 0.67) {
        1
    } else {
        0
    }
}

fn local_mapq(input: BowtieMapq2Input, score_range: i64, best_over: i64) -> i64 {
    let Some(second_best) = input.second_best_score else {
        return if ge_fraction(best_over, score_range, 0.8) {
            44
        } else if ge_fraction(best_over, score_range, 0.7) {
            42
        } else if ge_fraction(best_over, score_range, 0.6) {
            41
        } else if ge_fraction(best_over, score_range, 0.5) {
            36
        } else if ge_fraction(best_over, score_range, 0.4) {
            28
        } else if ge_fraction(best_over, score_range, 0.3) {
            24
        } else {
            22
        };
    };

    let best_diff = score_abs_diff(input.best_score, second_best);
    if ge_fraction_u64(best_diff, score_range, 0.9) {
        40
    } else if ge_fraction_u64(best_diff, score_range, 0.8) {
        39
    } else if ge_fraction_u64(best_diff, score_range, 0.7) {
        38
    } else if ge_fraction_u64(best_diff, score_range, 0.6) {
        37
    } else if ge_fraction_u64(best_diff, score_range, 0.5) {
        if best_over == score_range {
            35
        } else if ge_fraction(best_over, score_range, 0.5) {
            25
        } else {
            20
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.4) {
        if best_over == score_range {
            34
        } else if ge_fraction(best_over, score_range, 0.5) {
            21
        } else {
            19
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.3) {
        if best_over == score_range {
            33
        } else if ge_fraction(best_over, score_range, 0.5) {
            18
        } else {
            16
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.2) {
        if best_over == score_range {
            32
        } else if ge_fraction(best_over, score_range, 0.5) {
            17
        } else {
            12
        }
    } else if ge_fraction_u64(best_diff, score_range, 0.1) {
        if best_over == score_range {
            31
        } else if ge_fraction(best_over, score_range, 0.5) {
            14
        } else {
            9
        }
    } else if best_diff > 0 {
        if ge_fraction(best_over, score_range, 0.5) {
            11
        } else {
            2
        }
    } else if ge_fraction(best_over, score_range, 0.5) {
        1
    } else {
        0
    }
}

fn score_abs_diff(lhs: i64, rhs: i64) -> u64 {
    lhs.unsigned_abs().abs_diff(rhs.unsigned_abs())
}

fn ge_fraction(value: i64, range: i64, fraction: f32) -> bool {
    (value as f64) >= (range as f64) * f64::from(fraction)
}

fn ge_fraction_u64(value: u64, range: i64, fraction: f32) -> bool {
    (value as f64) >= (range as f64) * f64::from(fraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score_input(
        minimum_score: i64,
        best_score: i64,
        second_best_score: Option<i64>,
    ) -> BowtieMapqScoreInput {
        BowtieMapqScoreInput {
            perfect_score: 0,
            minimum_score,
            best_score,
            second_best_score,
            equal_second_best: second_best_score == Some(best_score),
        }
    }

    fn unpaired_dispatch_input(scores: BowtieMapqScoreInput) -> BowtieMapqInput {
        BowtieMapqInput {
            can_max: false,
            exhausted: false,
            monotone: true,
            paired: false,
            mate_scores: Some(scores),
            paired_scores: None,
        }
    }

    fn input(second_best_score: Option<i64>) -> BowtieMapq2Input {
        BowtieMapq2Input {
            can_max: false,
            exhausted: false,
            monotone: true,
            perfect_score: 0,
            minimum_score: -24,
            best_score: 0,
            second_best_score,
            equal_second_best: second_best_score == Some(0),
        }
    }

    #[test]
    fn unexplored_non_equal_secondary_uses_cxx_early_60() {
        assert_eq!(bowtie_mapq_v2(input(None)), 60);
        assert_eq!(bowtie_mapq_v2(input(Some(-1))), 60);
    }

    #[test]
    fn equal_perfect_paired_secondary_uses_cxx_mapq_1() {
        assert_eq!(bowtie_mapq_v2(input(Some(0))), 1);
    }

    #[test]
    fn equal_raw_score_with_distinct_hisat2_rank_uses_cxx_early_60() {
        let mut value = input(Some(0));
        value.equal_second_best = false;
        assert_eq!(bowtie_mapq_v2(value), 60);
    }

    #[test]
    fn exhaustive_perfect_end_to_end_without_secondary_uses_42() {
        let mut value = input(None);
        value.exhausted = true;
        assert_eq!(bowtie_mapq_v2(value), 42);
    }

    #[test]
    fn local_equal_secondary_uses_local_thresholds() {
        let mut value = input(Some(0));
        value.monotone = false;
        assert_eq!(bowtie_mapq_v2(value), 1);
    }

    #[test]
    fn maxable_perfect_pair_uses_second_best_score_gap() {
        let mut value = input(Some(-12));
        value.can_max = true;
        assert_eq!(bowtie_mapq_v2(value), 35);
    }

    #[test]
    fn new_mapq_matches_cxx_three_two_else_dispatch() {
        assert_eq!(new_mapq(3), MapqCalculator::BowtieMapq3);
        assert_eq!(new_mapq(2), MapqCalculator::BowtieMapq2);
        for version in [i32::MIN, -1, 0, 1, 4, i32::MAX] {
            assert_eq!(new_mapq(version), MapqCalculator::BowtieMapq);
        }
    }

    #[test]
    fn reachable_unpaired_end_to_end_matrix_matches_cxx() {
        let unique = unpaired_dispatch_input(score_input(-30, 0, None));
        let unequal = unpaired_dispatch_input(score_input(-30, -8, Some(-12)));
        let equal = unpaired_dispatch_input(score_input(-30, 0, Some(0)));

        assert_eq!(new_mapq(1).mapq(unique), Some(255));
        assert_eq!(new_mapq(2).mapq(unique), Some(60));
        assert_eq!(new_mapq(3).mapq(unique), Some(255));

        assert_eq!(new_mapq(1).mapq(unequal), Some(1));
        assert_eq!(new_mapq(2).mapq(unequal), Some(60));
        assert_eq!(new_mapq(3).mapq(unequal), Some(3));

        assert_eq!(new_mapq(1).mapq(equal), Some(1));
        assert_eq!(new_mapq(2).mapq(equal), Some(1));
        assert_eq!(new_mapq(3).mapq(equal), Some(2));
    }

    #[test]
    fn paired_dispatch_uses_cxx_version_specific_score_source() {
        let input = BowtieMapqInput {
            can_max: false,
            exhausted: false,
            monotone: true,
            paired: true,
            mate_scores: Some(score_input(-30, 0, Some(0))),
            paired_scores: Some(score_input(-60, 0, None)),
        };

        assert_eq!(new_mapq(1).mapq(input), Some(1));
        assert_eq!(new_mapq(2).mapq(input), Some(60));
        assert_eq!(new_mapq(3).mapq(input), Some(44));
    }

    #[test]
    fn paired_v1_without_mate_bucket_takes_cxx_early_255() {
        let input = BowtieMapqInput {
            can_max: false,
            exhausted: false,
            monotone: true,
            paired: true,
            mate_scores: None,
            paired_scores: Some(score_input(-60, 0, Some(0))),
        };

        assert_eq!(new_mapq(1).mapq(input), Some(255));
        assert_eq!(new_mapq(2).mapq(input), Some(1));
        assert_eq!(new_mapq(3).mapq(input), Some(44));
    }

    #[test]
    fn unpaired_v3_without_mate_bucket_takes_cxx_early_255() {
        let input = BowtieMapqInput {
            can_max: false,
            exhausted: false,
            monotone: true,
            paired: false,
            mate_scores: None,
            paired_scores: None,
        };

        assert_eq!(new_mapq(1).mapq(input), Some(255));
        assert_eq!(new_mapq(2).mapq(input), None);
        assert_eq!(new_mapq(3).mapq(input), Some(255));
    }
}
