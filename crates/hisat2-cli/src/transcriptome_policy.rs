use std::error::Error;
use std::fmt;
use std::str::FromStr;

pub const DEFAULT_MIN_ANCHOR_LEN: u32 = 7;
pub const DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL: u32 = 14;
pub const ASSEMBLY_MIN_ANCHOR_LEN: u32 = 15;
pub const ASSEMBLY_MIN_ANCHOR_LEN_NONCANONICAL: u32 = 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RnaStrandness {
    #[default]
    Unknown = 0,
    F,
    R,
    FR,
    RF,
}

impl FromStr for RnaStrandness {
    type Err = ParseRnaStrandnessError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "F" => Ok(Self::F),
            "R" => Ok(Self::R),
            "FR" => Ok(Self::FR),
            "RF" => Ok(Self::RF),
            _ => Err(ParseRnaStrandnessError {
                value: value.to_owned(),
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseRnaStrandnessError {
    value: String,
}

impl ParseRnaStrandnessError {
    pub fn value(&self) -> &str {
        &self.value
    }
}

impl fmt::Display for ParseRnaStrandnessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid RNA strandness '{}'; expected F, R, FR, or RF",
            self.value
        )
    }
}

impl Error for ParseRnaStrandnessError {}

/// Rust model of pristine `tp.h::TranscriptomePolicy`.
///
/// Fields intentionally follow the C++ declaration and constructor order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranscriptomePolicy {
    min_intron_len: usize,
    max_intron_len: usize,
    min_anchor_len: u32,
    min_anchor_len_noncanonical: u32,
    no_spliced_alignment: bool,
    transcriptome_mapping_only: bool,
    transcriptome_assembly: bool,
    xs_only: bool,
    avoid_pseudogene: bool,
}

impl Default for TranscriptomePolicy {
    fn default() -> Self {
        // TranscriptomePolicy::reset() calls init(false, false, false), so the
        // explicit third argument overrides minAnchorLen's default with zero.
        Self::from_fields(
            0,
            0,
            0,
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL,
            false,
            false,
            false,
            false,
            false,
        )
    }
}

impl TranscriptomePolicy {
    pub const fn new(min_intron_len: usize, max_intron_len: usize) -> Self {
        Self::from_fields(
            min_intron_len,
            max_intron_len,
            DEFAULT_MIN_ANCHOR_LEN,
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL,
            false,
            false,
            false,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn from_fields(
        min_intron_len: usize,
        max_intron_len: usize,
        min_anchor_len: u32,
        min_anchor_len_noncanonical: u32,
        no_spliced_alignment: bool,
        transcriptome_mapping_only: bool,
        transcriptome_assembly: bool,
        xs_only: bool,
        avoid_pseudogene: bool,
    ) -> Self {
        Self {
            min_intron_len,
            max_intron_len,
            min_anchor_len,
            min_anchor_len_noncanonical,
            no_spliced_alignment,
            transcriptome_mapping_only,
            transcriptome_assembly,
            xs_only,
            avoid_pseudogene,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub const fn min_intron_len(self) -> usize {
        self.min_intron_len
    }

    pub const fn max_intron_len(self) -> usize {
        self.max_intron_len
    }

    pub const fn min_anchor_len(self) -> u32 {
        self.min_anchor_len
    }

    pub const fn min_anchor_len_noncanonical(self) -> u32 {
        self.min_anchor_len_noncanonical
    }

    pub const fn no_spliced_alignment(self) -> bool {
        self.no_spliced_alignment
    }

    pub const fn transcriptome_mapping_only(self) -> bool {
        self.transcriptome_mapping_only
    }

    pub const fn transcriptome_assembly(self) -> bool {
        self.transcriptome_assembly
    }

    pub const fn xs_only(self) -> bool {
        self.xs_only
    }

    pub const fn avoid_pseudogene(self) -> bool {
        self.avoid_pseudogene
    }

    pub fn enable_transcriptome_mapping_only(&mut self) {
        self.transcriptome_mapping_only = true;
    }

    pub fn enable_transcriptome_assembly(&mut self) {
        self.transcriptome_assembly = true;
    }

    pub fn enable_xs_only(&mut self) {
        self.xs_only = true;
    }

    pub fn enable_avoid_pseudogene(&mut self) {
        self.avoid_pseudogene = true;
    }

    /// Apply the anchor arguments used by pristine `hisat2.cpp` when it
    /// constructs `TranscriptomePolicy` after command-line parsing.
    pub const fn finalized(mut self) -> Self {
        if self.transcriptome_assembly {
            self.min_anchor_len = ASSEMBLY_MIN_ANCHOR_LEN;
            self.min_anchor_len_noncanonical = ASSEMBLY_MIN_ANCHOR_LEN_NONCANONICAL;
        } else {
            self.min_anchor_len = DEFAULT_MIN_ANCHOR_LEN;
            self.min_anchor_len_noncanonical = DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL;
        }
        self
    }

    pub const fn finalized_min_anchor_len(self) -> u32 {
        if self.transcriptome_assembly {
            ASSEMBLY_MIN_ANCHOR_LEN
        } else {
            DEFAULT_MIN_ANCHOR_LEN
        }
    }

    pub const fn finalized_min_anchor_len_noncanonical(self) -> u32 {
        if self.transcriptome_assembly {
            ASSEMBLY_MIN_ANCHOR_LEN_NONCANONICAL
        } else {
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL
        }
    }

    /// Reproduce the `xs_only` then transcriptome-mapping-only rejection order
    /// in pristine `HI_Aligner::reportHit`.
    pub const fn selection_rejection(
        self,
        actually_spliced: bool,
        splicing_direction: ReportSplicingDirection,
        known_transcript: bool,
    ) -> Option<TranscriptomeSelectionRejection> {
        if self.xs_only
            && actually_spliced
            && matches!(splicing_direction, ReportSplicingDirection::Unknown)
        {
            return Some(TranscriptomeSelectionRejection::XsOnlyUnknownDirection);
        }
        if self.transcriptome_mapping_only && !known_transcript {
            return Some(TranscriptomeSelectionRejection::TranscriptomeMappingOnly);
        }
        None
    }

    pub const fn accepts_alignment(
        self,
        actually_spliced: bool,
        splicing_direction: ReportSplicingDirection,
        known_transcript: bool,
    ) -> bool {
        self.selection_rejection(actually_spliced, splicing_direction, known_transcript)
            .is_none()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportSplicingDirection {
    Unknown,
    Forward,
    Reverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscriptomeSelectionRejection {
    XsOnlyUnknownDirection,
    TranscriptomeMappingOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMate {
    Mate1OrUnpaired,
    Mate2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignmentOrientation {
    Forward,
    ReverseComplement,
}

/// Compute the `XS:A` character for non-unknown `--rna-strandness` exactly as
/// pristine `SamConfig` does. Mate 2 with F/R returns the release-build initial
/// value `+`; pristine debug builds assert before reaching that result.
pub const fn xs_for_specified_strandness(
    strandness: RnaStrandness,
    mate: ReadMate,
    orientation: AlignmentOrientation,
) -> Option<char> {
    if matches!(strandness, RnaStrandness::Unknown) {
        return None;
    }

    let reverse = match mate {
        ReadMate::Mate1OrUnpaired => match orientation {
            AlignmentOrientation::Forward => {
                matches!(strandness, RnaStrandness::R | RnaStrandness::RF)
            }
            AlignmentOrientation::ReverseComplement => {
                matches!(strandness, RnaStrandness::F | RnaStrandness::FR)
            }
        },
        ReadMate::Mate2 => match orientation {
            AlignmentOrientation::Forward => matches!(strandness, RnaStrandness::FR),
            AlignmentOrientation::ReverseComplement => matches!(strandness, RnaStrandness::RF),
        },
    };
    Some(if reverse { '-' } else { '+' })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rna_strandness_parser_accepts_only_pristine_cli_values() {
        for (value, expected) in [
            ("F", RnaStrandness::F),
            ("R", RnaStrandness::R),
            ("FR", RnaStrandness::FR),
            ("RF", RnaStrandness::RF),
        ] {
            assert_eq!(value.parse(), Ok(expected));
        }
        for value in ["", "Unknown", "UNKNOWN", "f", "fr", "F,R"] {
            assert_eq!(value.parse::<RnaStrandness>().unwrap_err().value(), value);
        }
    }

    #[test]
    fn default_and_explicit_construction_match_pristine_tp_h() {
        let reset = TranscriptomePolicy::default();
        assert_eq!(reset.min_intron_len(), 0);
        assert_eq!(reset.max_intron_len(), 0);
        assert_eq!(reset.min_anchor_len(), 0);
        assert_eq!(
            reset.min_anchor_len_noncanonical(),
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL
        );
        assert!(!reset.no_spliced_alignment());
        assert!(!reset.transcriptome_mapping_only());
        assert!(!reset.transcriptome_assembly());
        assert!(!reset.xs_only());
        assert!(!reset.avoid_pseudogene());

        let explicit = TranscriptomePolicy::new(20, 500_000);
        assert_eq!(explicit.min_intron_len(), 20);
        assert_eq!(explicit.max_intron_len(), 500_000);
        assert_eq!(explicit.min_anchor_len(), DEFAULT_MIN_ANCHOR_LEN);
        assert_eq!(
            explicit.min_anchor_len_noncanonical(),
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL
        );
    }

    #[test]
    fn fields_follow_pristine_constructor_order() {
        let policy = TranscriptomePolicy::from_fields(1, 2, 3, 4, true, false, true, false, true);
        assert_eq!(policy.min_intron_len(), 1);
        assert_eq!(policy.max_intron_len(), 2);
        assert_eq!(policy.min_anchor_len(), 3);
        assert_eq!(policy.min_anchor_len_noncanonical(), 4);
        assert!(policy.no_spliced_alignment());
        assert!(!policy.transcriptome_mapping_only());
        assert!(policy.transcriptome_assembly());
        assert!(!policy.xs_only());
        assert!(policy.avoid_pseudogene());
    }

    #[test]
    fn sticky_flags_and_finalized_anchors_match_hisat2_cpp() {
        let mut policy = TranscriptomePolicy::new(20, 500_000);
        policy.enable_transcriptome_mapping_only();
        policy.enable_transcriptome_mapping_only();
        policy.enable_transcriptome_assembly();
        policy.enable_transcriptome_assembly();
        policy.enable_xs_only();
        policy.enable_avoid_pseudogene();

        assert!(policy.transcriptome_mapping_only());
        assert!(policy.transcriptome_assembly());
        assert!(policy.xs_only());
        assert!(policy.avoid_pseudogene());
        assert_eq!(policy.finalized_min_anchor_len(), ASSEMBLY_MIN_ANCHOR_LEN);
        assert_eq!(
            policy.finalized_min_anchor_len_noncanonical(),
            ASSEMBLY_MIN_ANCHOR_LEN_NONCANONICAL
        );

        let finalized = policy.finalized();
        assert_eq!(finalized.min_anchor_len(), ASSEMBLY_MIN_ANCHOR_LEN);
        assert_eq!(
            finalized.min_anchor_len_noncanonical(),
            ASSEMBLY_MIN_ANCHOR_LEN_NONCANONICAL
        );
        assert_eq!(
            TranscriptomePolicy::new(20, 500_000).finalized_min_anchor_len(),
            DEFAULT_MIN_ANCHOR_LEN
        );
    }

    #[test]
    fn selection_predicate_preserves_xs_only_then_tmo_order() {
        let mut policy = TranscriptomePolicy::new(20, 500_000);
        policy.enable_xs_only();
        policy.enable_transcriptome_mapping_only();

        assert_eq!(
            policy.selection_rejection(true, ReportSplicingDirection::Unknown, false),
            Some(TranscriptomeSelectionRejection::XsOnlyUnknownDirection)
        );
        assert_eq!(
            policy.selection_rejection(false, ReportSplicingDirection::Unknown, false),
            Some(TranscriptomeSelectionRejection::TranscriptomeMappingOnly)
        );
        assert!(policy.accepts_alignment(true, ReportSplicingDirection::Forward, true));
        assert!(policy.accepts_alignment(true, ReportSplicingDirection::Reverse, true));

        let mut xs_only = TranscriptomePolicy::new(20, 500_000);
        xs_only.enable_xs_only();
        assert!(xs_only.accepts_alignment(false, ReportSplicingDirection::Unknown, false));
    }

    #[test]
    fn specified_strandness_xs_matches_pristine_sam_config_matrix() {
        use AlignmentOrientation::{Forward, ReverseComplement};
        use ReadMate::{Mate1OrUnpaired, Mate2};

        let cases = [
            (RnaStrandness::F, Mate1OrUnpaired, Forward, '+'),
            (RnaStrandness::F, Mate1OrUnpaired, ReverseComplement, '-'),
            (RnaStrandness::R, Mate1OrUnpaired, Forward, '-'),
            (RnaStrandness::R, Mate1OrUnpaired, ReverseComplement, '+'),
            (RnaStrandness::FR, Mate1OrUnpaired, Forward, '+'),
            (RnaStrandness::FR, Mate1OrUnpaired, ReverseComplement, '-'),
            (RnaStrandness::RF, Mate1OrUnpaired, Forward, '-'),
            (RnaStrandness::RF, Mate1OrUnpaired, ReverseComplement, '+'),
            (RnaStrandness::FR, Mate2, Forward, '-'),
            (RnaStrandness::FR, Mate2, ReverseComplement, '+'),
            (RnaStrandness::RF, Mate2, Forward, '+'),
            (RnaStrandness::RF, Mate2, ReverseComplement, '-'),
            // C++ release behavior after the paired F/R debug assertion.
            (RnaStrandness::F, Mate2, Forward, '+'),
            (RnaStrandness::F, Mate2, ReverseComplement, '+'),
            (RnaStrandness::R, Mate2, Forward, '+'),
            (RnaStrandness::R, Mate2, ReverseComplement, '+'),
        ];

        for (strandness, mate, orientation, expected) in cases {
            assert_eq!(
                xs_for_specified_strandness(strandness, mate, orientation),
                Some(expected)
            );
        }
        assert_eq!(
            xs_for_specified_strandness(RnaStrandness::Unknown, Mate1OrUnpaired, Forward),
            None
        );
    }
}
