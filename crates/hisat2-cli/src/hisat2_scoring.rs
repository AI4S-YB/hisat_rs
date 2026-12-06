use std::error::Error;
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use crate::genome_hit::{GenomeHitPolicy, GenomeHitScoring, SpliceProbability};
use crate::simple_func::{SimpleFunc, SimpleFuncType};

pub const HISAT2_DEFAULT_SCORE_MIN_SPEC: &str = "L,0,-0.2";
pub const HISAT2_LOCAL_SCORE_MIN_SPEC: &str = "G,0,10";
pub const HISAT2_RELAXED_SCORE_MIN_SPEC: &str = "L,-300,0";
pub const HISAT2_DEFAULT_N_CEIL_SPEC: &str = "L,0,0.15";
pub const HISAT2_DEFAULT_SCORE_MIN_COEFFICIENT: f64 = -0.2_f32 as f64;
pub const HISAT2_DEFAULT_N_CEIL_COEFFICIENT: f64 = 0.15_f32 as f64;
pub const HISAT2_DEFAULT_N_PENALTY: i32 = 1;
pub const HISAT2_DEFAULT_MATCH_BONUS: i32 = 0;
pub const HISAT2_LOCAL_MATCH_BONUS: i32 = 2;
pub const HISAT2_BWA_SW_LIKE_MATCH_BONUS: i32 = 1;
pub const HISAT2_DEFAULT_MISMATCH_PENALTY_MAX: i32 = 6;
pub const HISAT2_DEFAULT_MISMATCH_PENALTY_MIN: i32 = 2;
pub const HISAT2_DEFAULT_SOFT_CLIP_PENALTY_MAX: i32 = 2;
pub const HISAT2_DEFAULT_SOFT_CLIP_PENALTY_MIN: i32 = 1;
pub const HISAT2_DEFAULT_READ_GAP_CONSTANT: i32 = 5;
pub const HISAT2_DEFAULT_READ_GAP_LINEAR: i32 = 3;
pub const HISAT2_DEFAULT_REFERENCE_GAP_CONSTANT: i32 = 5;
pub const HISAT2_DEFAULT_REFERENCE_GAP_LINEAR: i32 = 3;
pub const HISAT2_454_READ_GAP_CONSTANT: i32 = 3;
pub const HISAT2_454_READ_GAP_LINEAR: i32 = 1;
pub const HISAT2_454_REFERENCE_GAP_CONSTANT: i32 = 3;
pub const HISAT2_454_REFERENCE_GAP_LINEAR: i32 = 1;
pub const HISAT2_DEFAULT_GAP_BARRIER: i32 = 4;
pub const HISAT2_DEFAULT_CANONICAL_SPLICE_PENALTY: i32 = 0;
pub const HISAT2_DEFAULT_NONCANONICAL_SPLICE_PENALTY: i32 = 12;
pub const HISAT2_DEFAULT_CONFLICTING_SPLICE_PENALTY: i32 = 1_000_000;
pub const HISAT2_BWA_SW_LIKE_C: f32 = 5.5_f32;
pub const HISAT2_BWA_SW_LIKE_T: f32 = 30.0_f32;

const HISAT2_DEFAULT_CANONICAL_INTRON_PENALTY: SimpleFunc =
    SimpleFunc::new(SimpleFuncType::Log, -f64::MAX, f64::MAX, -8.0, 1.0);
const HISAT2_DEFAULT_NONCANONICAL_INTRON_PENALTY: SimpleFunc =
    HISAT2_DEFAULT_CANONICAL_INTRON_PENALTY;
const HISAT2_DTA_NONCANONICAL_INTRON_PENALTY: SimpleFunc =
    SimpleFunc::new(SimpleFuncType::Log, -f64::MAX, f64::MAX, -8.0, 2.0);

pub const HISAT2_CLI_GENOME_HIT_POLICY: GenomeHitPolicy = GenomeHitPolicy {
    min_k_local: 8,
    min_intron_len: 20,
    max_intron_len: 500_000,
    min_anchor_len: 7,
    min_anchor_len_noncanonical: 14,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hisat2AlignmentMode {
    EndToEnd,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hisat2PenaltyModel {
    RoundedQuality,
    Quality,
    Constant,
}

#[derive(Clone, Copy, Debug)]
pub struct Hisat2BwaSwLike {
    c: f32,
    threshold: f32,
}

impl Hisat2BwaSwLike {
    pub const DEFAULT: Self = Self::new(HISAT2_BWA_SW_LIKE_C, HISAT2_BWA_SW_LIKE_T);

    pub const fn new(c: f32, threshold: f32) -> Self {
        Self { c, threshold }
    }

    pub const fn c(self) -> f32 {
        self.c
    }

    pub const fn threshold(self) -> f32 {
        self.threshold
    }
}

impl PartialEq for Hisat2BwaSwLike {
    fn eq(&self, other: &Self) -> bool {
        self.c.to_bits() == other.c.to_bits()
            && self.threshold.to_bits() == other.threshold.to_bits()
    }
}

impl Eq for Hisat2BwaSwLike {}

#[derive(Clone, Copy, Debug)]
pub struct Hisat2CliScoring {
    alignment_mode: Hisat2AlignmentMode,
    match_bonus: i32,
    mismatch_model: Hisat2PenaltyModel,
    mismatch_penalty_max: i32,
    mismatch_penalty_min: i32,
    soft_clip_penalty_max: i32,
    soft_clip_penalty_min: i32,
    n_penalty_model: Hisat2PenaltyModel,
    n_penalty: i32,
    read_gap_constant: i32,
    read_gap_linear: i32,
    reference_gap_constant: i32,
    reference_gap_linear: i32,
    gap_barrier: i32,
    score_min: Hisat2ScoreMin,
    n_ceil: Hisat2NCeil,
    bwa_sw_like: Option<Hisat2BwaSwLike>,
    canonical_splice_penalty: i32,
    noncanonical_splice_penalty: i32,
    conflicting_splice_penalty: i32,
    canonical_intron_penalty: SimpleFunc,
    noncanonical_intron_penalty: SimpleFunc,
}

impl Hisat2CliScoring {
    pub const fn new(n_penalty: i32) -> Self {
        Self {
            alignment_mode: Hisat2AlignmentMode::EndToEnd,
            match_bonus: HISAT2_DEFAULT_MATCH_BONUS,
            mismatch_model: Hisat2PenaltyModel::Quality,
            mismatch_penalty_max: HISAT2_DEFAULT_MISMATCH_PENALTY_MAX,
            mismatch_penalty_min: HISAT2_DEFAULT_MISMATCH_PENALTY_MIN,
            soft_clip_penalty_max: HISAT2_DEFAULT_SOFT_CLIP_PENALTY_MAX,
            soft_clip_penalty_min: HISAT2_DEFAULT_SOFT_CLIP_PENALTY_MIN,
            n_penalty_model: Hisat2PenaltyModel::Constant,
            n_penalty,
            read_gap_constant: HISAT2_DEFAULT_READ_GAP_CONSTANT,
            read_gap_linear: HISAT2_DEFAULT_READ_GAP_LINEAR,
            reference_gap_constant: HISAT2_DEFAULT_REFERENCE_GAP_CONSTANT,
            reference_gap_linear: HISAT2_DEFAULT_REFERENCE_GAP_LINEAR,
            gap_barrier: HISAT2_DEFAULT_GAP_BARRIER,
            score_min: Hisat2ScoreMin::END_TO_END_DEFAULT,
            n_ceil: Hisat2NCeil::DEFAULT,
            bwa_sw_like: None,
            canonical_splice_penalty: HISAT2_DEFAULT_CANONICAL_SPLICE_PENALTY,
            noncanonical_splice_penalty: HISAT2_DEFAULT_NONCANONICAL_SPLICE_PENALTY,
            conflicting_splice_penalty: HISAT2_DEFAULT_CONFLICTING_SPLICE_PENALTY,
            canonical_intron_penalty: HISAT2_DEFAULT_CANONICAL_INTRON_PENALTY,
            noncanonical_intron_penalty: HISAT2_DEFAULT_NONCANONICAL_INTRON_PENALTY,
        }
    }

    pub const fn for_local(local: bool) -> Self {
        let mut scoring = Self::new(HISAT2_DEFAULT_N_PENALTY);
        if local {
            scoring.alignment_mode = Hisat2AlignmentMode::Local;
            scoring.match_bonus = HISAT2_LOCAL_MATCH_BONUS;
            scoring.score_min = Hisat2ScoreMin::LOCAL_DEFAULT;
        }
        scoring
    }

    pub const fn bwa_sw_like() -> Self {
        Self::for_local(true)
            .with_match_bonus(HISAT2_BWA_SW_LIKE_MATCH_BONUS)
            .with_mismatch_penalties(Hisat2PenaltyModel::Constant, 3, 3)
            .with_read_gap_penalties(5, 2)
            .with_reference_gap_penalties(5, 2)
            .with_bwa_sw_like(Some(Hisat2BwaSwLike::DEFAULT))
    }

    pub const fn with_match_bonus(mut self, match_bonus: i32) -> Self {
        self.match_bonus = match_bonus;
        self
    }

    pub const fn with_alignment_mode(mut self, alignment_mode: Hisat2AlignmentMode) -> Self {
        self.alignment_mode = alignment_mode;
        self
    }

    pub const fn with_mismatch_penalties(
        mut self,
        model: Hisat2PenaltyModel,
        maximum: i32,
        minimum: i32,
    ) -> Self {
        self.mismatch_model = model;
        self.mismatch_penalty_max = maximum;
        self.mismatch_penalty_min = minimum;
        self
    }

    pub const fn with_soft_clip_penalties(mut self, maximum: i32, minimum: i32) -> Self {
        self.soft_clip_penalty_max = maximum;
        self.soft_clip_penalty_min = minimum;
        self
    }

    pub const fn with_soft_clipping_disabled(self) -> Self {
        self.with_soft_clip_penalties(i32::MAX, i32::MAX)
    }

    pub const fn with_n_penalty(mut self, model: Hisat2PenaltyModel, penalty: i32) -> Self {
        self.n_penalty_model = model;
        self.n_penalty = penalty;
        self
    }

    pub const fn with_read_gap_penalties(mut self, constant: i32, linear: i32) -> Self {
        self.read_gap_constant = constant;
        self.read_gap_linear = linear;
        self
    }

    pub const fn with_reference_gap_penalties(mut self, constant: i32, linear: i32) -> Self {
        self.reference_gap_constant = constant;
        self.reference_gap_linear = linear;
        self
    }

    pub const fn with_gap_barrier(mut self, gap_barrier: i32) -> Self {
        self.gap_barrier = gap_barrier;
        self
    }

    pub const fn with_score_min(mut self, score_min: Hisat2ScoreMin) -> Self {
        self.score_min = score_min;
        self
    }

    pub const fn with_n_ceil(mut self, n_ceil: Hisat2NCeil) -> Self {
        self.n_ceil = n_ceil;
        self
    }

    pub const fn with_bwa_sw_like(mut self, bwa_sw_like: Option<Hisat2BwaSwLike>) -> Self {
        self.bwa_sw_like = bwa_sw_like;
        self
    }

    pub const fn with_splice_penalties(
        mut self,
        canonical: i32,
        noncanonical: i32,
        conflicting: i32,
    ) -> Self {
        self.canonical_splice_penalty = canonical;
        self.noncanonical_splice_penalty = noncanonical;
        self.conflicting_splice_penalty = conflicting;
        self
    }

    pub const fn with_intron_penalties(
        mut self,
        canonical: SimpleFunc,
        noncanonical: SimpleFunc,
    ) -> Self {
        self.canonical_intron_penalty = canonical;
        self.noncanonical_intron_penalty = noncanonical;
        self
    }

    pub const fn with_dta_noncanonical_intron_penalty(mut self) -> Self {
        self.noncanonical_intron_penalty = HISAT2_DTA_NONCANONICAL_INTRON_PENALTY;
        self
    }

    pub const fn alignment_mode(self) -> Hisat2AlignmentMode {
        self.alignment_mode
    }

    pub const fn match_bonus_value(self) -> i32 {
        self.match_bonus
    }

    pub const fn mismatch_model(self) -> Hisat2PenaltyModel {
        self.mismatch_model
    }

    pub const fn mismatch_penalty_max(self) -> i32 {
        self.mismatch_penalty_max
    }

    pub const fn mismatch_penalty_min(self) -> i32 {
        self.mismatch_penalty_min
    }

    pub const fn soft_clip_penalty_max(self) -> i32 {
        self.soft_clip_penalty_max
    }

    pub const fn soft_clip_penalty_min(self) -> i32 {
        self.soft_clip_penalty_min
    }

    pub const fn n_penalty_model(self) -> Hisat2PenaltyModel {
        self.n_penalty_model
    }

    pub const fn n_penalty(self) -> i32 {
        self.n_penalty
    }

    pub const fn read_gap_constant(self) -> i32 {
        self.read_gap_constant
    }

    pub const fn read_gap_linear(self) -> i32 {
        self.read_gap_linear
    }

    pub const fn reference_gap_constant(self) -> i32 {
        self.reference_gap_constant
    }

    pub const fn reference_gap_linear(self) -> i32 {
        self.reference_gap_linear
    }

    pub const fn gap_barrier(self) -> i32 {
        self.gap_barrier
    }

    pub const fn score_min(self) -> Hisat2ScoreMin {
        self.score_min
    }

    pub const fn n_ceil(self) -> Hisat2NCeil {
        self.n_ceil
    }

    pub const fn bwa_sw_like_config(self) -> Option<Hisat2BwaSwLike> {
        self.bwa_sw_like
    }

    pub const fn canonical_splice_penalty_value(self) -> i32 {
        self.canonical_splice_penalty
    }

    pub const fn noncanonical_splice_penalty_value(self) -> i32 {
        self.noncanonical_splice_penalty
    }

    pub const fn conflicting_splice_penalty_value(self) -> i32 {
        self.conflicting_splice_penalty
    }

    pub const fn canonical_intron_penalty(self) -> SimpleFunc {
        self.canonical_intron_penalty
    }

    pub const fn noncanonical_intron_penalty(self) -> SimpleFunc {
        self.noncanonical_intron_penalty
    }

    pub const fn monotone(self) -> bool {
        self.match_bonus == 0
    }

    pub fn perfect_score(self, read_len: usize) -> i64 {
        if self.monotone() {
            0
        } else {
            cxx_size_t_wrapping_mul_i64(read_len, self.match_bonus_for_quality(30))
        }
    }

    pub fn match_score(self, _phred_quality: u8) -> i32 {
        cxx_f32_to_i32(self.match_bonus as f32)
    }

    pub fn match_bonus_for_quality(self, _phred_quality: u8) -> i64 {
        (self.match_bonus as f32 + 0.5_f32) as i64
    }

    pub fn mismatch_penalty(self, phred_quality: u8) -> i32 {
        quality_penalty(
            self.mismatch_model,
            self.mismatch_penalty_min,
            self.mismatch_penalty_max,
            phred_quality,
        )
    }

    pub fn n_penalty_for_quality(self, phred_quality: u8) -> i32 {
        quality_penalty(
            self.n_penalty_model,
            self.n_penalty,
            self.n_penalty,
            phred_quality,
        )
    }

    pub fn soft_clip_penalty_for_quality(self, ascii_quality: u8) -> i32 {
        if ascii_quality <= 33 {
            return self.soft_clip_penalty_min;
        }
        let phred_quality = ascii_quality.saturating_sub(33).min(40);
        let penalty = (f32::from(phred_quality) / 40.0_f32)
            * (self.soft_clip_penalty_max - self.soft_clip_penalty_min) as f32
            + self.soft_clip_penalty_min as f32;
        if penalty.is_finite() && penalty >= -2_147_483_648.0_f32 && penalty < 2_147_483_648.0_f32 {
            penalty as i32
        } else {
            cxx_f32_to_i32(penalty)
        }
    }

    pub fn read_gap_penalty(self, length: usize) -> i64 {
        if length == 0 {
            0
        } else {
            i64::from(self.read_gap_constant)
                + i64::try_from(length).expect("C++ read gap length exceeds int64_t")
                    * i64::from(self.read_gap_linear)
        }
    }

    pub fn reference_gap_penalty(self, length: usize) -> i64 {
        if length == 0 {
            0
        } else {
            i64::from(self.reference_gap_constant)
                + i64::try_from(length).expect("C++ reference gap length exceeds int64_t")
                    * i64::from(self.reference_gap_linear)
        }
    }

    pub fn minimum_score(self, read_len: usize) -> i64 {
        if let Some(bwa) = self.bwa_sw_like {
            let match_bonus = self.match_bonus_for_quality(30) as f32;
            let threshold = match_bonus * bwa.threshold;
            let logarithmic = (f64::from(match_bonus * bwa.c) * (read_len as f64).ln()) as f32;
            return cxx_f32_to_i64(threshold.max(logarithmic));
        }

        let score = self.score_min.evaluate(read_len);
        match self.alignment_mode {
            Hisat2AlignmentMode::EndToEnd => score.min(0),
            Hisat2AlignmentMode::Local => score.max(0),
        }
    }

    pub fn n_ceiling(self, read_len: usize) -> usize {
        self.n_ceil.evaluate(read_len)
    }

    /// `SwAligner::initRead` evaluates `Scoring::nCeil` as an `int`, not as
    /// the `size_t` used by the read-level N filter.
    pub fn n_ceiling_i32(self, read_len: usize) -> i32 {
        self.n_ceil.evaluate_i32(read_len)
    }

    pub fn canonical_splice_penalty_with_context(
        self,
        intron_len: u32,
        minimum_anchor: i32,
        probability_score: f32,
    ) -> i64 {
        let intron_penalty = intron_penalty(self.canonical_intron_penalty, intron_len);
        if minimum_anchor < 10 && probability_score < -24.0_f32 + (10 - minimum_anchor) as f32 {
            return i64::from(i32::MAX);
        }
        i64::from(intron_penalty) + i64::from(self.canonical_splice_penalty)
    }

    pub fn noncanonical_splice_penalty_with_context(
        self,
        intron_len: u32,
        minimum_anchor: i32,
    ) -> i64 {
        if minimum_anchor < 14 {
            return i64::from(i32::MAX);
        }
        i64::from(intron_penalty(self.noncanonical_intron_penalty, intron_len))
            + i64::from(self.noncanonical_splice_penalty)
    }
}

#[derive(Debug)]
pub struct Hisat2ResolvedScoring {
    policy: Hisat2CliScoring,
    match_bonuses: [f32; 256],
    mismatch_penalties: [i32; 256],
    n_penalties: [i32; 256],
}

impl Hisat2ResolvedScoring {
    pub fn new(policy: Hisat2CliScoring) -> Self {
        let mismatch_penalties = initialize_penalty_table(
            policy.mismatch_model,
            policy.mismatch_penalty_min,
            policy.mismatch_penalty_max,
        );
        let n_penalties =
            initialize_penalty_table(policy.n_penalty_model, policy.n_penalty, policy.n_penalty);
        Self {
            policy,
            match_bonuses: [policy.match_bonus as f32; 256],
            mismatch_penalties,
            n_penalties,
        }
    }

    pub const fn policy(&self) -> &Hisat2CliScoring {
        &self.policy
    }

    pub const fn match_bonuses(&self) -> &[f32; 256] {
        &self.match_bonuses
    }

    pub const fn mismatch_penalties(&self) -> &[i32; 256] {
        &self.mismatch_penalties
    }

    pub const fn n_penalties(&self) -> &[i32; 256] {
        &self.n_penalties
    }

    pub fn set_match_bonus(&mut self, match_bonus: i32) {
        self.policy.match_bonus = match_bonus;
        self.match_bonuses = [match_bonus as f32; 256];
    }

    pub fn set_mismatch_penalties(
        &mut self,
        model: Hisat2PenaltyModel,
        maximum: i32,
        minimum: i32,
    ) {
        self.policy.mismatch_model = model;
        self.policy.mismatch_penalty_max = maximum;
        self.policy.mismatch_penalty_min = minimum;
        self.mismatch_penalties = initialize_penalty_table(model, minimum, maximum);
    }

    pub fn set_n_penalty(&mut self, model: Hisat2PenaltyModel, penalty: i32) {
        self.policy.n_penalty_model = model;
        self.policy.n_penalty = penalty;
        self.n_penalties = initialize_penalty_table(model, penalty, penalty);
    }

    pub fn match_score(&self, phred_quality: u8) -> i32 {
        self.match_bonuses[usize::from(phred_quality)] as i32
    }

    pub fn match_bonus_for_quality(&self, phred_quality: u8) -> i64 {
        (self.match_bonuses[usize::from(phred_quality)] + 0.5_f32) as i64
    }

    pub fn mismatch_penalty(&self, phred_quality: u8) -> i32 {
        self.mismatch_penalties[usize::from(phred_quality)]
    }

    pub fn n_penalty_for_quality(&self, phred_quality: u8) -> i32 {
        self.n_penalties[usize::from(phred_quality)]
    }
}

impl std::ops::Deref for Hisat2ResolvedScoring {
    type Target = Hisat2CliScoring;

    fn deref(&self) -> &Self::Target {
        &self.policy
    }
}

impl GenomeHitScoring for Hisat2ResolvedScoring {
    fn score(&self, read_base: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        if read_base > 3 || reference_mask > 15 {
            return -i64::from(self.n_penalty_for_quality(phred_quality));
        }
        if reference_mask & (1_u8 << read_base) != 0 {
            return i64::from(self.match_score(phred_quality));
        }
        -i64::from(self.mismatch_penalty(phred_quality))
    }

    fn soft_clip_penalty(&self, ascii_quality: u8) -> i64 {
        self.policy.soft_clip_penalty(ascii_quality)
    }

    fn match_bonus(&self) -> i64 {
        self.policy.match_bonus()
    }

    fn read_gap_open(&self) -> i64 {
        self.policy.read_gap_open()
    }

    fn read_gap_extend(&self) -> i64 {
        self.policy.read_gap_extend()
    }

    fn reference_gap_open(&self) -> i64 {
        self.policy.reference_gap_open()
    }

    fn reference_gap_extend(&self) -> i64 {
        self.policy.reference_gap_extend()
    }

    fn gap_barrier(&self) -> i32 {
        self.policy.gap_barrier()
    }

    fn canonical_splice_penalty(&self, intron_len: u32) -> i64 {
        self.policy.canonical_splice_penalty(intron_len)
    }

    fn noncanonical_splice_penalty(&self, intron_len: u32) -> i64 {
        self.policy.noncanonical_splice_penalty(intron_len)
    }

    fn conflicting_splice_penalty(&self) -> i64 {
        self.policy.conflicting_splice_penalty()
    }

    fn max_read_gaps(&self, minimum_score: i64, read_len: usize) -> i32 {
        self.policy.max_read_gaps(minimum_score, read_len)
    }

    fn max_reference_gaps(&self, minimum_score: i64, read_len: usize) -> i32 {
        self.policy.max_reference_gaps(minimum_score, read_len)
    }
}

impl GenomeHitScoring for &Hisat2ResolvedScoring {
    fn score(&self, read_base: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        (**self).score(read_base, reference_mask, phred_quality)
    }

    fn soft_clip_penalty(&self, ascii_quality: u8) -> i64 {
        (**self).soft_clip_penalty(ascii_quality)
    }

    fn match_bonus(&self) -> i64 {
        (**self).match_bonus()
    }

    fn read_gap_open(&self) -> i64 {
        (**self).read_gap_open()
    }

    fn read_gap_extend(&self) -> i64 {
        (**self).read_gap_extend()
    }

    fn reference_gap_open(&self) -> i64 {
        (**self).reference_gap_open()
    }

    fn reference_gap_extend(&self) -> i64 {
        (**self).reference_gap_extend()
    }

    fn gap_barrier(&self) -> i32 {
        (**self).gap_barrier()
    }

    fn canonical_splice_penalty(&self, intron_len: u32) -> i64 {
        (**self).canonical_splice_penalty(intron_len)
    }

    fn noncanonical_splice_penalty(&self, intron_len: u32) -> i64 {
        (**self).noncanonical_splice_penalty(intron_len)
    }

    fn conflicting_splice_penalty(&self) -> i64 {
        (**self).conflicting_splice_penalty()
    }

    fn max_read_gaps(&self, minimum_score: i64, read_len: usize) -> i32 {
        (**self).max_read_gaps(minimum_score, read_len)
    }

    fn max_reference_gaps(&self, minimum_score: i64, read_len: usize) -> i32 {
        (**self).max_reference_gaps(minimum_score, read_len)
    }
}

impl PartialEq for Hisat2CliScoring {
    fn eq(&self, other: &Self) -> bool {
        self.alignment_mode == other.alignment_mode
            && self.match_bonus == other.match_bonus
            && self.mismatch_model == other.mismatch_model
            && self.mismatch_penalty_max == other.mismatch_penalty_max
            && self.mismatch_penalty_min == other.mismatch_penalty_min
            && self.soft_clip_penalty_max == other.soft_clip_penalty_max
            && self.soft_clip_penalty_min == other.soft_clip_penalty_min
            && self.n_penalty_model == other.n_penalty_model
            && self.n_penalty == other.n_penalty
            && self.read_gap_constant == other.read_gap_constant
            && self.read_gap_linear == other.read_gap_linear
            && self.reference_gap_constant == other.reference_gap_constant
            && self.reference_gap_linear == other.reference_gap_linear
            && self.gap_barrier == other.gap_barrier
            && self.score_min == other.score_min
            && simple_func_eq(self.n_ceil.function(), other.n_ceil.function())
            && self.bwa_sw_like == other.bwa_sw_like
            && self.canonical_splice_penalty == other.canonical_splice_penalty
            && self.noncanonical_splice_penalty == other.noncanonical_splice_penalty
            && self.conflicting_splice_penalty == other.conflicting_splice_penalty
            && simple_func_eq(
                self.canonical_intron_penalty,
                other.canonical_intron_penalty,
            )
            && simple_func_eq(
                self.noncanonical_intron_penalty,
                other.noncanonical_intron_penalty,
            )
    }
}

impl Eq for Hisat2CliScoring {}

impl Default for Hisat2CliScoring {
    fn default() -> Self {
        Self::new(HISAT2_DEFAULT_N_PENALTY)
    }
}

impl GenomeHitScoring for Hisat2CliScoring {
    fn score(&self, read_base: u8, reference_mask: u8, phred_quality: u8) -> i64 {
        if read_base > 3 || reference_mask > 15 {
            return -i64::from(self.n_penalty_for_quality(phred_quality));
        }
        if reference_mask & (1_u8 << read_base) != 0 {
            return i64::from(self.match_score(phred_quality));
        }
        -i64::from(self.mismatch_penalty(phred_quality))
    }

    fn soft_clip_penalty(&self, ascii_quality: u8) -> i64 {
        i64::from(self.soft_clip_penalty_for_quality(ascii_quality))
    }

    fn match_bonus(&self) -> i64 {
        self.match_bonus_for_quality(30)
    }

    fn read_gap_open(&self) -> i64 {
        self.read_gap_penalty(1)
    }

    fn read_gap_extend(&self) -> i64 {
        i64::from(self.read_gap_linear)
    }

    fn reference_gap_open(&self) -> i64 {
        self.reference_gap_penalty(1)
    }

    fn reference_gap_extend(&self) -> i64 {
        i64::from(self.reference_gap_linear)
    }

    fn gap_barrier(&self) -> i32 {
        self.gap_barrier
    }

    fn canonical_splice_penalty(&self, intron_len: u32) -> i64 {
        self.canonical_splice_penalty_with_context(intron_len, 100, 0.0)
    }

    fn noncanonical_splice_penalty(&self, intron_len: u32) -> i64 {
        self.noncanonical_splice_penalty_with_context(intron_len, 100)
    }

    fn conflicting_splice_penalty(&self) -> i64 {
        i64::from(self.conflicting_splice_penalty)
    }

    fn max_read_gaps(&self, minimum_score: i64, read_len: usize) -> i32 {
        let mut score = cxx_size_t_wrapping_mul_i64(read_len, self.match_bonus());

        let mut first = true;
        let mut number = 0_i32;
        while score >= minimum_score {
            if first {
                first = false;
                score -= self.read_gap_open();
            } else {
                score -= self.read_gap_extend();
            }
            number += 1;
        }
        number - 1
    }

    fn max_reference_gaps(&self, minimum_score: i64, read_len: usize) -> i32 {
        let mut score = cxx_size_t_wrapping_mul_i64(read_len, self.match_bonus());

        let mut first = true;
        let mut number = 0_i32;
        while score >= minimum_score {
            score -= self.match_bonus();
            if first {
                first = false;
                score -= self.reference_gap_open();
            } else {
                score -= self.reference_gap_extend();
            }
            number += 1;
        }
        number - 1
    }
}

fn quality_penalty(
    model: Hisat2PenaltyModel,
    minimum: i32,
    maximum: i32,
    phred_quality: u8,
) -> i32 {
    match model {
        Hisat2PenaltyModel::RoundedQuality => match phred_quality {
            0..=4 => 0,
            5..=14 => 10,
            15..=24 => 20,
            _ => 30,
        },
        Hisat2PenaltyModel::Quality => {
            let quality = f32::from(phred_quality.min(40));
            minimum + cxx_f32_to_i32(quality / 40.0_f32 * (maximum - minimum) as f32)
        }
        Hisat2PenaltyModel::Constant => maximum,
    }
}

fn initialize_penalty_table(model: Hisat2PenaltyModel, minimum: i32, maximum: i32) -> [i32; 256] {
    let mut penalties = [0_i32; 256];
    for (quality, penalty) in penalties.iter_mut().enumerate() {
        *penalty = quality_penalty(model, minimum, maximum, quality as u8);
    }
    penalties
}

fn intron_penalty(function: SimpleFunc, intron_len: u32) -> i32 {
    let signed_intron_len = intron_len as i32;
    if signed_intron_len <= 0 {
        return 0;
    }
    evaluate_simple_func_i32(function, f64::from(signed_intron_len)).max(0)
}

fn evaluate_simple_func_i32(function: SimpleFunc, value: f64) -> i32 {
    let result = function.evaluate(value);
    if result == f64::MAX {
        i32::MAX
    } else if result == f64::MIN_POSITIVE {
        i32::MIN
    } else {
        cxx_f64_to_i32(result)
    }
}

fn evaluate_simple_func_i64(function: SimpleFunc, value: f64) -> i64 {
    let result = function.evaluate(value);
    if result == f64::MAX {
        i64::MAX
    } else if result == f64::MIN_POSITIVE {
        i64::MIN
    } else {
        cxx_f64_to_i64(result)
    }
}

fn evaluate_simple_func_usize(function: SimpleFunc, value: f64) -> usize {
    let result = function.evaluate(value);
    if result == f64::MAX {
        usize::MAX
    } else if result == f64::MIN_POSITIVE {
        usize::MIN
    } else {
        cxx_nonnegative_f64_to_usize(result)
    }
}

fn cxx_size_t_wrapping_mul_i64(left: usize, right: i64) -> i64 {
    left.wrapping_mul(right as usize) as i64
}

fn cxx_f32_to_i32(value: f32) -> i32 {
    if !value.is_finite() || value >= 2_147_483_648.0_f32 || value < -2_147_483_648.0_f32 {
        i32::MIN
    } else {
        value.trunc() as i32
    }
}

fn cxx_f64_to_i32(value: f64) -> i32 {
    // The pinned authority is built by GCC with -O3 -m64. Its runtime
    // double-to-int conversion returns INT_MIN for non-finite or out-of-range
    // operands (the x86-64 CVTTSD2SI invalid result).
    const UPPER_EXCLUSIVE: f64 = 2_147_483_648.0;
    const LOWER_INCLUSIVE: f64 = -2_147_483_648.0;
    if !value.is_finite() || value >= UPPER_EXCLUSIVE || value < LOWER_INCLUSIVE {
        i32::MIN
    } else {
        value.trunc() as i32
    }
}

fn cxx_f32_to_i64(value: f32) -> i64 {
    if !value.is_finite()
        || value >= 9_223_372_036_854_775_808.0_f32
        || value < -9_223_372_036_854_775_808.0_f32
    {
        i64::MIN
    } else {
        value.trunc() as i64
    }
}

fn cxx_f64_to_i64(value: f64) -> i64 {
    if !value.is_finite()
        || value >= 9_223_372_036_854_775_808.0
        || value < -9_223_372_036_854_775_808.0
    {
        i64::MIN
    } else {
        value.trunc() as i64
    }
}

fn cxx_nonnegative_f64_to_usize(value: f64) -> usize {
    debug_assert!(value.is_finite());
    debug_assert!(value >= 0.0);

    let upper_exclusive = 2.0_f64.powi(usize::BITS as i32);
    if value >= upper_exclusive {
        0
    } else {
        value.trunc() as usize
    }
}

fn simple_func_eq(left: SimpleFunc, right: SimpleFunc) -> bool {
    left.function_type() == right.function_type()
        && left.minimum().to_bits() == right.minimum().to_bits()
        && left.maximum().to_bits() == right.maximum().to_bits()
        && left.constant().to_bits() == right.constant().to_bits()
        && left.coefficient().to_bits() == right.coefficient().to_bits()
}

#[derive(Clone, Copy, Debug)]
pub struct Hisat2ScoreMin {
    function: SimpleFunc,
}

impl Hisat2ScoreMin {
    pub const END_TO_END_DEFAULT: Self = Self::new(
        SimpleFuncType::Linear,
        0.0_f32 as f64,
        HISAT2_DEFAULT_SCORE_MIN_COEFFICIENT,
    );
    pub const LOCAL_DEFAULT: Self = Self::new(SimpleFuncType::Log, 0.0_f32 as f64, 10.0_f32 as f64);
    pub const RELAXED: Self = Self::new(SimpleFuncType::Linear, -300.0, 0.0);

    #[allow(non_upper_case_globals)]
    pub const Default: Self = Self::END_TO_END_DEFAULT;
    #[allow(non_upper_case_globals)]
    pub const LocalDefault: Self = Self::LOCAL_DEFAULT;
    #[allow(non_upper_case_globals)]
    pub const Relaxed: Self = Self::RELAXED;

    const fn new(function_type: SimpleFuncType, constant: f64, coefficient: f64) -> Self {
        Self {
            function: SimpleFunc::new(function_type, -f64::MAX, f64::MAX, constant, coefficient),
        }
    }

    pub const fn for_local(local_align: bool) -> Self {
        if local_align {
            Self::LOCAL_DEFAULT
        } else {
            Self::END_TO_END_DEFAULT
        }
    }

    pub fn from_cli_value(value: Option<&str>) -> Result<Self, UnsupportedHisat2ScoreMin> {
        value.map_or(Ok(Self::END_TO_END_DEFAULT), Self::from_str)
    }

    pub const fn function(self) -> SimpleFunc {
        self.function
    }

    pub(crate) const fn from_function(function: SimpleFunc) -> Self {
        Self { function }
    }

    pub fn apply_cli_value(self, value: &str) -> Result<Self, UnsupportedHisat2ScoreMin> {
        let tokens = cxx_score_min_tokens(value);
        let function_type = tokens
            .first()
            .ok_or_else(|| UnsupportedHisat2ScoreMin::new(value, "missing function type"))?;
        let function_type = function_type.parse().map_err(|error| {
            UnsupportedHisat2ScoreMin::new(value, format!("invalid function type: {error}"))
        })?;
        let constant = tokens
            .get(1)
            .map_or(Ok(self.function.constant()), |token| {
                parse_score_min_number(value, "constant", token)
            })?;
        let coefficient = tokens
            .get(2)
            .map_or(Ok(self.function.coefficient()), |token| {
                parse_score_min_number(value, "coefficient", token)
            })?;

        Ok(Self::new(function_type, constant, coefficient))
    }

    pub fn evaluate(self, read_len: usize) -> i64 {
        evaluate_simple_func_i64(self.function, read_len as f64)
    }

    pub fn to_cli_value(self) -> String {
        let function_type = match self.function.function_type() {
            SimpleFuncType::Constant => "C",
            SimpleFuncType::Linear => "L",
            SimpleFuncType::Sqrt => "S",
            SimpleFuncType::Log => "G",
        };
        format!(
            "{function_type},{},{}",
            self.function.constant(),
            self.function.coefficient()
        )
    }
}

impl Default for Hisat2ScoreMin {
    fn default() -> Self {
        Self::END_TO_END_DEFAULT
    }
}

impl PartialEq for Hisat2ScoreMin {
    fn eq(&self, other: &Self) -> bool {
        self.function.function_type() == other.function.function_type()
            && self.function.minimum().to_bits() == other.function.minimum().to_bits()
            && self.function.maximum().to_bits() == other.function.maximum().to_bits()
            && self.function.constant().to_bits() == other.function.constant().to_bits()
            && self.function.coefficient().to_bits() == other.function.coefficient().to_bits()
    }
}

impl Eq for Hisat2ScoreMin {}

impl FromStr for Hisat2ScoreMin {
    type Err = UnsupportedHisat2ScoreMin;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::END_TO_END_DEFAULT.apply_cli_value(value)
    }
}

impl TryFrom<&str> for Hisat2ScoreMin {
    type Error = UnsupportedHisat2ScoreMin;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnsupportedHisat2ScoreMin {
    value: String,
    reason: String,
}

impl UnsupportedHisat2ScoreMin {
    fn new(value: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            reason: reason.into(),
        }
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Display for UnsupportedHisat2ScoreMin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid HISAT2 score-min specification '{}': {}",
            self.value, self.reason
        )
    }
}

impl Error for UnsupportedHisat2ScoreMin {}

fn cxx_score_min_tokens(value: &str) -> Vec<&str> {
    value
        .split(',')
        .enumerate()
        .filter_map(|(index, token)| (index == 0 || !token.is_empty()).then_some(token))
        .take(3)
        .collect()
}

fn parse_score_min_number(
    value: &str,
    field: &str,
    token: &str,
) -> Result<f64, UnsupportedHisat2ScoreMin> {
    token.trim().parse::<f64>().map_err(|_| {
        UnsupportedHisat2ScoreMin::new(value, format!("{field} token '{token}' is not a double"))
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hisat2NCeil {
    function: SimpleFunc,
}

impl Hisat2NCeil {
    pub const DEFAULT: Self = Self {
        function: SimpleFunc::new(
            SimpleFuncType::Linear,
            0.0,
            f64::MAX,
            0.0,
            HISAT2_DEFAULT_N_CEIL_COEFFICIENT,
        ),
    };

    pub fn from_cli_value(value: Option<&str>) -> Result<Self, InvalidHisat2NCeil> {
        value.map_or(Ok(Self::default()), Self::from_str)
    }

    pub const fn function(self) -> SimpleFunc {
        self.function
    }

    pub(crate) const fn from_function(function: SimpleFunc) -> Self {
        Self { function }
    }

    pub fn evaluate(self, read_len: usize) -> usize {
        evaluate_simple_func_usize(self.function, read_len as f64)
    }

    fn evaluate_i32(self, read_len: usize) -> i32 {
        evaluate_simple_func_i32(self.function, read_len as f64)
    }
}

impl Default for Hisat2NCeil {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl FromStr for Hisat2NCeil {
    type Err = InvalidHisat2NCeil;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let tokens = cxx_n_ceil_tokens(value);
        if tokens.len() > 3 {
            return Err(InvalidHisat2NCeil::new(
                value,
                format!(
                    "expected 3 or fewer comma-separated arguments, got {}",
                    tokens.len()
                ),
            ));
        }

        let (function_type, constant, coefficient) = match tokens.as_slice() {
            [constant] => (
                SimpleFuncType::Constant,
                if constant.is_empty() {
                    0.0
                } else {
                    parse_n_ceil_number(value, "constant", constant)?
                },
                HISAT2_DEFAULT_N_CEIL_COEFFICIENT,
            ),
            [function_type, constant] => (
                parse_n_ceil_type(value, function_type)?,
                parse_n_ceil_number(value, "constant", constant)?,
                HISAT2_DEFAULT_N_CEIL_COEFFICIENT,
            ),
            [function_type, constant, coefficient] => (
                parse_n_ceil_type(value, function_type)?,
                parse_n_ceil_number(value, "constant", constant)?,
                parse_n_ceil_number(value, "coefficient", coefficient)?,
            ),
            [] => unreachable!("C++ tokenization always yields at least one token"),
            _ => unreachable!("token count was checked above"),
        };

        Ok(Self {
            function: SimpleFunc::new(function_type, 0.0, f64::MAX, constant, coefficient),
        })
    }
}

impl TryFrom<&str> for Hisat2NCeil {
    type Error = InvalidHisat2NCeil;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidHisat2NCeil {
    value: String,
    reason: String,
}

impl InvalidHisat2NCeil {
    fn new(value: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            reason: reason.into(),
        }
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Display for InvalidHisat2NCeil {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid HISAT2 n-ceil specification '{}': {}",
            self.value, self.reason
        )
    }
}

impl Error for InvalidHisat2NCeil {}

fn cxx_n_ceil_tokens(value: &str) -> Vec<&str> {
    value
        .split(',')
        .enumerate()
        .filter_map(|(index, token)| (index == 0 || !token.is_empty()).then_some(token))
        .collect()
}

fn parse_n_ceil_type(
    value: &str,
    function_type: &str,
) -> Result<SimpleFuncType, InvalidHisat2NCeil> {
    function_type.parse().map_err(|error| {
        InvalidHisat2NCeil::new(
            value,
            format!("bad function type '{}': {error}", function_type),
        )
    })
}

fn parse_n_ceil_number(value: &str, field: &str, token: &str) -> Result<f64, InvalidHisat2NCeil> {
    token.trim().parse::<f64>().map_err(|_| {
        InvalidHisat2NCeil::new(value, format!("{field} token '{token}' is not a double"))
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hisat2SpliceProbability;

impl SpliceProbability for Hisat2SpliceProbability {
    fn probability_score(&self, donor_sequence: i64, acceptor_sequence: i64) -> f32 {
        assert!(
            (0..DONOR_SEQUENCE_COUNT as i64).contains(&donor_sequence),
            "donor sequence exceeds the legacy HISAT2 table"
        );
        assert!(
            (0..ACCEPTOR_SEQUENCE_COUNT as i64).contains(&acceptor_sequence),
            "acceptor sequence exceeds the legacy HISAT2 table"
        );

        let tables = LEGACY_SPLICE_PROBABILITY_TABLES.get_or_init(build_legacy_tables);
        let mut probability = tables.donor[donor_sequence as usize];

        let acceptor_sequence1 = (acceptor_sequence as usize) >> (ACCEPTOR_LEN2 << 1);
        probability *= tables.acceptor1[acceptor_sequence1];

        let acceptor_sequence2 = (acceptor_sequence as usize) % ACCEPTOR_SEQUENCE2_COUNT;
        probability *= tables.acceptor2[acceptor_sequence2];

        1.0_f32 / (1.0_f32 + probability)
    }
}

const DONOR_LEN: usize = 9;
const ACCEPTOR_LEN: usize = 15;
const ACCEPTOR_LEN1: usize = ACCEPTOR_LEN / 2;
const ACCEPTOR_LEN2: usize = ACCEPTOR_LEN - ACCEPTOR_LEN1;

const DONOR_SEQUENCE_COUNT: usize = 1 << (DONOR_LEN << 1);
const ACCEPTOR_SEQUENCE1_COUNT: usize = 1 << (ACCEPTOR_LEN1 << 1);
const ACCEPTOR_SEQUENCE2_COUNT: usize = 1 << (ACCEPTOR_LEN2 << 1);
const ACCEPTOR_SEQUENCE_COUNT: usize = 1 << (ACCEPTOR_LEN << 1);

const BACKGROUND_PROBABILITY: [f32; 4] = [0.27, 0.23, 0.23, 0.27];

const DONOR_PROBABILITY: [[f32; DONOR_LEN]; 4] = [
    [
        0.340, 0.604, 0.092, 0.001, 0.001, 0.526, 0.713, 0.071, 0.160,
    ],
    [
        0.363, 0.129, 0.033, 0.001, 0.001, 0.028, 0.076, 0.055, 0.165,
    ],
    [
        0.183, 0.125, 0.803, 1.000, 0.001, 0.419, 0.118, 0.814, 0.209,
    ],
    [
        0.114, 0.142, 0.073, 0.001, 1.000, 0.025, 0.093, 0.059, 0.462,
    ],
];

const ACCEPTOR_PROBABILITY: [[f32; ACCEPTOR_LEN]; 4] = [
    [
        0.090, 0.084, 0.075, 0.068, 0.076, 0.080, 0.097, 0.092, 0.076, 0.078, 0.237, 0.042, 1.000,
        0.001, 0.239,
    ],
    [
        0.310, 0.310, 0.307, 0.293, 0.326, 0.330, 0.373, 0.385, 0.410, 0.352, 0.309, 0.708, 0.001,
        0.001, 0.138,
    ],
    [
        0.125, 0.115, 0.106, 0.104, 0.110, 0.113, 0.113, 0.085, 0.066, 0.064, 0.212, 0.003, 0.001,
        1.000, 0.520,
    ],
    [
        0.463, 0.440, 0.470, 0.494, 0.471, 0.463, 0.408, 0.429, 0.445, 0.504, 0.240, 0.246, 0.001,
        0.001, 0.104,
    ],
];

struct LegacySpliceProbabilityTables {
    donor: Box<[f32]>,
    acceptor1: Box<[f32]>,
    acceptor2: Box<[f32]>,
}

static LEGACY_SPLICE_PROBABILITY_TABLES: OnceLock<LegacySpliceProbabilityTables> = OnceLock::new();

fn build_legacy_tables() -> LegacySpliceProbabilityTables {
    let mut donor_probability = DONOR_PROBABILITY;
    convert_to_log_odds(&mut donor_probability);

    let mut acceptor_probability = ACCEPTOR_PROBABILITY;
    convert_to_log_odds(&mut acceptor_probability);

    let mut donor = vec![0.0_f32; DONOR_SEQUENCE_COUNT];
    for (sequence, probability) in donor.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for position in 0..DONOR_LEN {
            let base = (sequence >> (position << 1)) & 0x3;
            sum += donor_probability[base][DONOR_LEN - position - 1];
        }
        *probability = (-sum).exp();
    }

    let mut acceptor1 = vec![0.0_f32; ACCEPTOR_SEQUENCE1_COUNT];
    for (sequence, probability) in acceptor1.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for position in 0..ACCEPTOR_LEN1 {
            let base = (sequence >> (position << 1)) & 0x3;
            sum += acceptor_probability[base][ACCEPTOR_LEN1 - position - 1];
        }
        *probability = (-sum).exp();
    }

    let mut acceptor2 = vec![0.0_f32; ACCEPTOR_SEQUENCE2_COUNT];
    for (sequence, probability) in acceptor2.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for position in 0..ACCEPTOR_LEN2 {
            let base = (sequence >> (position << 1)) & 0x3;
            sum += acceptor_probability[base][ACCEPTOR_LEN - position - 1];
        }
        *probability = (-sum).exp();
    }

    LegacySpliceProbabilityTables {
        donor: donor.into_boxed_slice(),
        acceptor1: acceptor1.into_boxed_slice(),
        acceptor2: acceptor2.into_boxed_slice(),
    }
}

fn convert_to_log_odds<const LEN: usize>(probabilities: &mut [[f32; LEN]; 4]) {
    for position in 0..LEN {
        let mut sum = 0.0_f32;
        for base in 0..4 {
            let probability = probabilities[base][position];
            debug_assert!(probability > 0.0);
            sum += probability;
            probabilities[base][position] = (probability / BACKGROUND_PROBABILITY[base]).ln();
        }
        debug_assert!((0.9..=1.05).contains(&sum));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCORING: Hisat2CliScoring = Hisat2CliScoring::new(HISAT2_DEFAULT_N_PENALTY);

    #[test]
    fn score_matches_fixed_cli_penalties() {
        assert_eq!(SCORING.score(4, 0b1111, 40), -1);
        assert_eq!(SCORING.score(0, 0b1_0000, 40), -1);
        assert_eq!(SCORING.score(0, 0b0001, 0), 0);
        assert_eq!(SCORING.score(3, 0b1000, u8::MAX), 0);

        for (quality, expected) in [
            (0, -2),
            (9, -2),
            (10, -3),
            (19, -3),
            (20, -4),
            (29, -4),
            (30, -5),
            (39, -5),
            (40, -6),
            (u8::MAX, -6),
        ] {
            assert_eq!(SCORING.score(0, 0b0010, quality), expected);
        }
    }

    #[test]
    fn n_penalty_matches_cxx_default_and_runtime_override() {
        assert_eq!(Hisat2CliScoring::default().n_penalty(), 1);

        let scoring = Hisat2CliScoring::new(7);
        assert_eq!(scoring.n_penalty(), 7);
        assert_eq!(scoring.score(4, 0b1111, 0), -7);
        assert_eq!(scoring.score(0, 0b1_0000, u8::MAX), -7);
        assert_eq!(scoring.score(0, 0b0001, 0), 0);
    }

    #[test]
    fn fixed_penalty_accessors_match_current_cli_defaults() {
        assert_eq!(SCORING.soft_clip_penalty(33), 1);
        assert_eq!(SCORING.soft_clip_penalty(72), 1);
        assert_eq!(SCORING.soft_clip_penalty(73), 2);
        assert_eq!(SCORING.soft_clip_penalty(u8::MAX), 2);
        assert_eq!(SCORING.match_bonus(), 0);
        assert_eq!(SCORING.read_gap_open(), 8);
        assert_eq!(SCORING.read_gap_extend(), 3);
        assert_eq!(SCORING.reference_gap_open(), 8);
        assert_eq!(SCORING.reference_gap_extend(), 3);
        assert_eq!(SCORING.conflicting_splice_penalty(), 1_000_000);
    }

    #[test]
    fn resolved_defaults_freeze_parse_string_and_scoring_cpp_authority() {
        let scoring = Hisat2ResolvedScoring::new(Hisat2CliScoring::default());

        assert_eq!(scoring.alignment_mode(), Hisat2AlignmentMode::EndToEnd);
        assert_eq!(scoring.match_bonus_value(), 0);
        assert_eq!(scoring.mismatch_model(), Hisat2PenaltyModel::Quality);
        assert_eq!(
            (
                scoring.mismatch_penalty_max(),
                scoring.mismatch_penalty_min()
            ),
            (6, 2)
        );
        assert_eq!(
            (
                scoring.soft_clip_penalty_max(),
                scoring.soft_clip_penalty_min()
            ),
            (2, 1)
        );
        assert_eq!(scoring.n_penalty_model(), Hisat2PenaltyModel::Constant);
        assert_eq!(
            (scoring.read_gap_constant(), scoring.read_gap_linear()),
            (5, 3)
        );
        assert_eq!(
            (
                scoring.reference_gap_constant(),
                scoring.reference_gap_linear(),
            ),
            (5, 3)
        );
        assert_eq!(scoring.score_min(), Hisat2ScoreMin::END_TO_END_DEFAULT);
        assert_eq!(scoring.n_ceil(), Hisat2NCeil::DEFAULT);
        assert_eq!(scoring.bwa_sw_like_config(), None);
        assert_eq!(scoring.canonical_splice_penalty_value(), 0);
        assert_eq!(scoring.noncanonical_splice_penalty_value(), 12);
        assert_eq!(scoring.conflicting_splice_penalty_value(), 1_000_000);
        assert_eq!(scoring.canonical_intron_penalty().constant(), -8.0);
        assert_eq!(scoring.canonical_intron_penalty().coefficient(), 1.0);
        assert_eq!(scoring.noncanonical_intron_penalty().constant(), -8.0);
        assert_eq!(scoring.noncanonical_intron_penalty().coefficient(), 1.0);
    }

    #[test]
    fn penalty_models_and_softclips_match_scoring_cpp_tables_and_casts() {
        let quality = SCORING.with_mismatch_penalties(Hisat2PenaltyModel::Quality, 8, 2);
        for (phred, expected) in [(0, 2), (10, 3), (20, 5), (39, 7), (40, 8), (255, 8)] {
            assert_eq!(quality.mismatch_penalty(phred), expected);
        }

        let constant = SCORING.with_mismatch_penalties(Hisat2PenaltyModel::Constant, 3, 3);
        assert_eq!(constant.mismatch_penalty(0), 3);
        assert_eq!(constant.mismatch_penalty(u8::MAX), 3);

        let rounded = SCORING.with_mismatch_penalties(Hisat2PenaltyModel::RoundedQuality, 6, 2);
        for (phred, expected) in [
            (0, 0),
            (4, 0),
            (5, 10),
            (14, 10),
            (15, 20),
            (24, 20),
            (25, 30),
            (255, 30),
        ] {
            assert_eq!(rounded.mismatch_penalty(phred), expected);
        }
        let rounded_n = SCORING.with_n_penalty(Hisat2PenaltyModel::RoundedQuality, 7);
        assert_eq!(rounded_n.score(4, 0b1111, 15), -20);

        let constant_softclip = SCORING.with_soft_clip_penalties(3, 3);
        assert_eq!(constant_softclip.soft_clip_penalty_for_quality(33), 3);
        assert_eq!(constant_softclip.soft_clip_penalty_for_quality(255), 3);

        let disabled = SCORING.with_soft_clipping_disabled();
        assert_eq!(disabled.soft_clip_penalty_for_quality(33), i32::MAX);
        assert_eq!(disabled.soft_clip_penalty_for_quality(34), i32::MIN);
    }

    #[test]
    fn gap_score_min_nceil_and_bwa_accessors_match_cxx_boundaries() {
        assert_eq!(SCORING.read_gap_penalty(0), 0);
        assert_eq!(SCORING.read_gap_penalty(1), 8);
        assert_eq!(SCORING.read_gap_penalty(2), 11);
        assert_eq!(SCORING.reference_gap_penalty(1), 8);
        assert_eq!(SCORING.reference_gap_penalty(2), 11);

        assert_eq!(SCORING.minimum_score(151), -30);
        assert_eq!(Hisat2CliScoring::for_local(true).minimum_score(151), 50);
        assert_eq!(SCORING.n_ceiling(151), 22);

        let positive_end_to_end =
            SCORING.with_score_min(Hisat2ScoreMin::try_from("C,5,0").unwrap());
        assert_eq!(positive_end_to_end.minimum_score(151), 0);
        let negative_local = Hisat2CliScoring::for_local(true)
            .with_score_min(Hisat2ScoreMin::try_from("C,-5,0").unwrap());
        assert_eq!(negative_local.minimum_score(151), 0);

        let bwa = Hisat2CliScoring::bwa_sw_like();
        assert_eq!(bwa.alignment_mode(), Hisat2AlignmentMode::Local);
        assert_eq!(bwa.bwa_sw_like_config(), Some(Hisat2BwaSwLike::DEFAULT));
        assert_eq!(bwa.mismatch_model(), Hisat2PenaltyModel::Constant);
        assert_eq!(bwa.read_gap_penalty(1), 7);
        assert_eq!(bwa.read_gap_penalty(2), 9);
        for (read_len, expected) in [(1, 30), (151, 30), (280, 30), (281, 31), (1_000, 37)] {
            assert_eq!(bwa.minimum_score(read_len), expected);
        }
    }

    #[test]
    fn simple_func_sentinel_uses_positive_cxx_dbl_min() {
        let function = SimpleFunc::new(
            SimpleFuncType::Constant,
            -f64::MAX,
            f64::MAX,
            f64::MIN_POSITIVE,
            0.0,
        );

        assert_eq!(evaluate_simple_func_i32(function, 1.0), i32::MIN);
        assert_eq!(evaluate_simple_func_i64(function, 1.0), i64::MIN);
        assert_eq!(evaluate_simple_func_usize(function, 1.0), usize::MIN);
    }

    #[test]
    fn n_ceil_out_of_range_double_matches_pristine_gcc_size_t_cast() {
        assert_eq!(Hisat2NCeil::try_from("C,1e20").unwrap().evaluate(1), 0);
        assert_eq!(
            Hisat2NCeil::try_from("C,1.7976931348623157e308")
                .unwrap()
                .evaluate(1),
            usize::MAX
        );
    }

    #[test]
    fn sw_n_ceil_uses_pristine_gcc_i32_cast() {
        let scoring =
            Hisat2CliScoring::new(1).with_n_ceil(Hisat2NCeil::try_from("C,1e20").unwrap());
        assert_eq!(scoring.n_ceiling_i32(1), i32::MIN);

        let scoring = Hisat2CliScoring::new(1)
            .with_n_ceil(Hisat2NCeil::try_from("C,1.7976931348623157e308").unwrap());
        assert_eq!(scoring.n_ceiling_i32(1), i32::MAX);
    }

    #[test]
    fn gap_limits_preserve_pristine_release_underflow() {
        let scoring = Hisat2CliScoring::new(1)
            .with_match_bonus(0)
            .with_read_gap_penalties(7, 2)
            .with_reference_gap_penalties(6, 2);

        assert_eq!(scoring.max_read_gaps(1, 17), -1);
        assert_eq!(scoring.max_reference_gaps(1, 17), -1);
    }

    #[test]
    fn perfect_score_and_gap_limits_wrap_the_cxx_size_t_product() {
        let scoring = SCORING.with_match_bonus(2);
        let read_len = usize::MAX / 2 + 1;

        assert_eq!(read_len.wrapping_mul(2), 0);
        assert_eq!(scoring.perfect_score(read_len), 0);
        assert_eq!(scoring.max_read_gaps(0, read_len), 0);
        assert_eq!(scoring.max_reference_gaps(0, read_len), 0);
    }

    #[test]
    fn match_bonus_drives_matches_monotonicity_and_perfect_score_like_cxx() {
        assert!(SCORING.monotone());
        assert_eq!(SCORING.perfect_score(151), 0);

        let local = SCORING.with_match_bonus(HISAT2_LOCAL_MATCH_BONUS);
        assert_eq!(local.match_bonus(), 2);
        assert_eq!(local.score(0, 0b0001, 30), 2);
        assert!(!local.monotone());
        assert_eq!(local.perfect_score(151), 302);

        let bwa_sw_like = SCORING.with_match_bonus(HISAT2_BWA_SW_LIKE_MATCH_BONUS);
        assert_eq!(bwa_sw_like.match_bonus(), 1);
        assert_eq!(bwa_sw_like.score(3, 0b1000, 30), 1);
        assert!(!bwa_sw_like.monotone());
        assert_eq!(bwa_sw_like.perfect_score(151), 151);

        let negative = SCORING.with_match_bonus(-1);
        assert_eq!(negative.match_score(30), -1);
        assert_eq!(negative.match_bonus_for_quality(30), 0);
        assert_eq!(negative.score(0, 0b0001, 30), -1);
        assert!(!negative.monotone());
        assert_eq!(negative.perfect_score(151), 0);
    }

    #[test]
    fn splice_penalties_preserve_simple_func_truncation() {
        assert_eq!(SCORING.canonical_splice_penalty(0), 0);
        assert_eq!(SCORING.canonical_splice_penalty(1), 0);
        assert_eq!(SCORING.canonical_splice_penalty(8_103), 0);
        assert_eq!(SCORING.canonical_splice_penalty(8_104), 1);
        assert_eq!(SCORING.canonical_splice_penalty(i32::MAX as u32), 13);
        assert_eq!(SCORING.canonical_splice_penalty(i32::MAX as u32 + 1), 0);
        assert_eq!(SCORING.canonical_splice_penalty(u32::MAX), 0);

        assert_eq!(SCORING.noncanonical_splice_penalty(0), 12);
        assert_eq!(SCORING.noncanonical_splice_penalty(8_104), 13);
        assert_eq!(SCORING.noncanonical_splice_penalty(u32::MAX), 12);

        assert_eq!(
            SCORING.canonical_splice_penalty_with_context(8_104, 9, -26.0),
            i64::from(i32::MAX)
        );
        assert_eq!(
            SCORING.noncanonical_splice_penalty_with_context(8_104, 13),
            i64::from(i32::MAX)
        );

        let dta = SCORING.with_dta_noncanonical_intron_penalty();
        assert_eq!(dta.noncanonical_splice_penalty(8_104), 22);
    }

    #[test]
    fn max_gap_loops_match_scoring_cpp_boundaries() {
        for (minimum_score, expected) in [(0, 0), (-7, 0), (-8, 1), (-10, 1), (-11, 2)] {
            assert_eq!(SCORING.max_read_gaps(minimum_score, 151), expected);
            assert_eq!(SCORING.max_reference_gaps(minimum_score, 151), expected);
        }
    }

    #[test]
    fn score_min_preserves_cxx_mode_defaults_and_cli_function_fields() {
        assert_eq!(
            Hisat2ScoreMin::from_cli_value(None),
            Ok(Hisat2ScoreMin::Default)
        );
        assert_eq!(
            Hisat2ScoreMin::for_local(true),
            Hisat2ScoreMin::LocalDefault
        );
        assert_eq!(
            Hisat2ScoreMin::try_from(HISAT2_RELAXED_SCORE_MIN_SPEC),
            Ok(Hisat2ScoreMin::Relaxed)
        );

        for (spec, function_type, constant, coefficient) in [
            ("C,-3,99", SimpleFuncType::Constant, -3.0, 99.0),
            ("L,1,-0.5", SimpleFuncType::Linear, 1.0, -0.5),
            ("S,2,0.25", SimpleFuncType::Sqrt, 2.0, 0.25),
            ("G,0,10", SimpleFuncType::Log, 0.0, 10.0),
        ] {
            let score_min = Hisat2ScoreMin::try_from(spec).unwrap().function();
            assert_eq!(score_min.function_type(), function_type);
            assert_eq!(score_min.constant(), constant);
            assert_eq!(score_min.coefficient(), coefficient);
            assert_eq!(score_min.minimum(), -f64::MAX);
            assert_eq!(score_min.maximum(), f64::MAX);
        }
    }

    #[test]
    fn score_min_distinguishes_cxx_f32_defaults_from_explicit_doubles() {
        let explicit = Hisat2ScoreMin::try_from(HISAT2_DEFAULT_SCORE_MIN_SPEC).unwrap();
        assert_ne!(explicit, Hisat2ScoreMin::Default);
        assert_eq!(
            Hisat2ScoreMin::Default.function().coefficient().to_bits(),
            HISAT2_DEFAULT_SCORE_MIN_COEFFICIENT.to_bits()
        );
        assert_eq!(
            explicit.function().coefficient().to_bits(),
            (-0.2_f64).to_bits()
        );

        assert_eq!(Hisat2ScoreMin::Default.evaluate(0), 0);
        assert_eq!(Hisat2ScoreMin::Default.evaluate(4), 0);
        assert_eq!(Hisat2ScoreMin::Default.evaluate(5), -1);
        assert_eq!(Hisat2ScoreMin::Default.evaluate(151), -30);
        assert_eq!(Hisat2ScoreMin::Default.evaluate(335_544_320), -67_108_865);
        assert_eq!(explicit.evaluate(335_544_320), -67_108_864);
        assert_eq!(Hisat2ScoreMin::Relaxed.evaluate(0), -300);
        assert_eq!(Hisat2ScoreMin::Relaxed.evaluate(usize::MAX), -300);
    }

    #[test]
    fn score_min_policy_updates_retain_omitted_cxx_fields_in_order() {
        let local_partial = Hisat2ScoreMin::LocalDefault.apply_cli_value("L,3").unwrap();
        assert_eq!(
            local_partial.function().function_type(),
            SimpleFuncType::Linear
        );
        assert_eq!(local_partial.function().constant(), 3.0);
        assert_eq!(local_partial.function().coefficient(), 10.0);

        let repeated = Hisat2ScoreMin::Default
            .apply_cli_value("L,1,2")
            .unwrap()
            .apply_cli_value("G,3")
            .unwrap();
        assert_eq!(repeated.function().function_type(), SimpleFuncType::Log);
        assert_eq!(repeated.function().constant(), 3.0);
        assert_eq!(repeated.function().coefficient(), 2.0);
        assert_eq!(repeated.to_cli_value(), "G,3,2");
        assert_eq!(
            Hisat2ScoreMin::try_from(repeated.to_cli_value().as_str()),
            Ok(repeated)
        );
    }

    #[test]
    fn score_min_uses_cxx_option_tokenization_and_ignores_fields_after_three() {
        let collapsed = Hisat2ScoreMin::Default.apply_cli_value("L,,0.5").unwrap();
        assert_eq!(collapsed.function().constant(), 0.5);
        assert_eq!(
            collapsed.function().coefficient().to_bits(),
            HISAT2_DEFAULT_SCORE_MIN_COEFFICIENT.to_bits()
        );

        let trailing = Hisat2ScoreMin::Default.apply_cli_value("L,2,").unwrap();
        assert_eq!(trailing.function().constant(), 2.0);
        assert_eq!(
            trailing.function().coefficient().to_bits(),
            HISAT2_DEFAULT_SCORE_MIN_COEFFICIENT.to_bits()
        );

        let extra = Hisat2ScoreMin::Default
            .apply_cli_value("S,1,2,ignored")
            .unwrap();
        assert_eq!(extra.function().function_type(), SimpleFuncType::Sqrt);
        assert_eq!(extra.function().constant(), 1.0);
        assert_eq!(extra.function().coefficient(), 2.0);
    }

    #[test]
    fn score_min_rejects_invalid_cxx_function_fields() {
        for value in ["", "Q,0,1", "L,nope,1", "L,0,nope"] {
            let error = Hisat2ScoreMin::try_from(value).unwrap_err();
            assert_eq!(error.value(), value);
            assert!(!error.reason().is_empty());
        }
    }

    #[test]
    fn n_ceil_preserves_cxx_one_two_and_three_token_semantics() {
        let constant = Hisat2NCeil::try_from("2.9").unwrap();
        assert_eq!(
            constant.function().function_type(),
            SimpleFuncType::Constant
        );
        assert_eq!(constant.evaluate(0), 2);
        assert_eq!(constant.evaluate(100), 2);

        let two_tokens = Hisat2NCeil::try_from("L,2").unwrap();
        assert_eq!(two_tokens.function().constant(), 2.0);
        assert_eq!(
            two_tokens.function().coefficient().to_bits(),
            HISAT2_DEFAULT_N_CEIL_COEFFICIENT.to_bits()
        );

        let three_tokens = Hisat2NCeil::try_from("L,2,0.15").unwrap();
        assert_eq!(three_tokens.function().constant(), 2.0);
        assert_eq!(
            three_tokens.function().coefficient().to_bits(),
            0.15_f64.to_bits()
        );
        assert_ne!(
            three_tokens.function().coefficient().to_bits(),
            HISAT2_DEFAULT_N_CEIL_COEFFICIENT.to_bits()
        );
    }

    #[test]
    fn n_ceil_default_promotes_f32_while_explicit_values_stay_f64() {
        let default = Hisat2NCeil::default();
        let explicit = Hisat2NCeil::try_from(HISAT2_DEFAULT_N_CEIL_SPEC).unwrap();
        let read_len = 335_544_320;

        assert_eq!(default.evaluate(read_len), 50_331_650);
        assert_eq!(explicit.evaluate(read_len), 50_331_648);
    }

    #[test]
    fn n_ceil_supports_cxx_types_clamp_and_truncation() {
        for (spec, read_len, expected) in [
            ("C,3.9", 16, 3),
            ("L,2,0.5", 16, 10),
            ("S,2,0.5", 16, 4),
            ("G,2,0.5", 1, 2),
            ("L,-2,0", 16, 0),
        ] {
            assert_eq!(
                Hisat2NCeil::try_from(spec).unwrap().evaluate(read_len),
                expected
            );
        }
    }

    #[test]
    fn n_ceil_uses_cxx_option_tokenization() {
        let collapsed = Hisat2NCeil::try_from("L,,0.5").unwrap();
        assert_eq!(collapsed.function().constant(), 0.5);
        assert_eq!(
            collapsed.function().coefficient().to_bits(),
            HISAT2_DEFAULT_N_CEIL_COEFFICIENT.to_bits()
        );

        let trailing = Hisat2NCeil::try_from("L,2,").unwrap();
        assert_eq!(trailing.function().constant(), 2.0);
        assert_eq!(
            trailing.function().coefficient().to_bits(),
            HISAT2_DEFAULT_N_CEIL_COEFFICIENT.to_bits()
        );
    }

    #[test]
    fn n_ceil_rejects_invalid_type_number_and_token_count() {
        for value in ["Q,0,1", "L,nope,1", "L,0,nope", "L,0,1,2"] {
            let error = Hisat2NCeil::try_from(value).unwrap_err();
            assert_eq!(error.value(), value);
        }
    }

    #[test]
    fn genome_hit_policy_matches_current_cli_defaults() {
        assert_eq!(
            HISAT2_CLI_GENOME_HIT_POLICY,
            GenomeHitPolicy {
                min_k_local: 8,
                min_intron_len: 20,
                max_intron_len: 500_000,
                min_anchor_len: 7,
                min_anchor_len_noncanonical: 14,
            }
        );
    }

    #[test]
    fn legacy_splice_probability_matches_splice_site_cpp_f32_results() {
        let scoring = Hisat2SpliceProbability;
        for (donor, acceptor, expected_bits) in [
            (0, 0, 0x29ed_5d38),
            (1, 1, 0x29c2_c645),
            (0x12345, 0x1234567, 0x30cf_c188),
            ((1 << 18) - 1, (1 << 30) - 1, 0x320d_fe76),
        ] {
            assert_eq!(
                scoring.probability_score(donor, acceptor).to_bits(),
                expected_bits
            );
        }
    }
}
