use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::sync::Arc;

use crate::alt::IndexWord;
use crate::alt::RuntimeAltDb;
use crate::cli::{AlignOptions, ChromosomeNameTransform, ParsedAlignOptions, PatternSourceFormat};
use crate::edit::{Edit, EditKind, SpliceDirection};
use crate::genome_hit::{
    GenomeHit, GenomeHitRead, GenomeIndex, Orientation, cxx_quality_len_is_valid,
};
use crate::index::{IndexInfo, LoadedRepeatIndex};
#[cfg(test)]
use crate::input::PatternSourceId;
use crate::input::{NormalizedInput, NormalizedPair, NormalizedRead, OccurrenceKey};
use crate::metrics::PerReadMetrics;
#[cfg(test)]
use crate::output_queue::{OutputQueue, OutputQueueMark};
use crate::read_name::{ReadNameBytes, sam_qname_bytes};
use crate::setup::{
    AlignmentSetup, MateSetup, RuntimeReportEventId, RuntimeReportedHit, RuntimeReportingReport,
    RuntimeSelectedAlignmentKind, SelectedSamProjectionResult, normalized_pair_by_occurrence_key,
    reverse_complement,
};
#[cfg(test)]
use crate::setup::{SeedFullReportResult, alignment_setup_by_occurrence_key};
use crate::transcriptome_policy::{
    AlignmentOrientation as TranscriptAlignmentOrientation, ReadMate, RnaStrandness,
    xs_for_specified_strandness,
};

const HISAT2_VERSION: &str = "2.2.2";
#[cfg(test)]
const SAM_OUTPUT_THREAD_ID: usize = 1;

/// Resolved pristine `SamConfig` fields that affect aligned SAM records.
#[derive(Clone, Debug, Default)]
pub struct SamOutputConfig {
    rna_strandness: RnaStrandness,
    omit_sec_seq: bool,
    chromosome_name_transform: ChromosomeNameTransform,
    read_group_tag: Option<Arc<str>>,
    read_passthrough: bool,
    pattern_source_format: PatternSourceFormat,
    read_times: bool,
    test_25: bool,
    mapq_extra: bool,
    mapq_print_inputs: bool,
    per_read_metrics: Option<PerReadMetrics>,
}

impl SamOutputConfig {
    pub const fn new(rna_strandness: RnaStrandness, omit_sec_seq: bool) -> Self {
        Self {
            rna_strandness,
            omit_sec_seq,
            chromosome_name_transform: ChromosomeNameTransform::None,
            read_group_tag: None,
            read_passthrough: false,
            pattern_source_format: PatternSourceFormat::Fastq,
            read_times: false,
            test_25: false,
            mapq_extra: false,
            mapq_print_inputs: false,
            per_read_metrics: None,
        }
    }

    pub fn with_sam_controls(mut self, options: &ParsedAlignOptions) -> Self {
        self.chromosome_name_transform = options.chromosome_name_transform;
        self.read_group_tag = options.sam_rg_id.clone().map(Arc::from);
        self.read_passthrough = options.read_passthrough;
        self.pattern_source_format = options.pattern_source.format;
        self.read_times = options.core_diagnostics.read_times;
        self.test_25 = options.core_diagnostics.test_25;
        self.mapq_extra = options.group_a.mapq_extra;
        self.mapq_print_inputs = options.group_a.mapq_print_inputs;
        self
    }

    pub fn with_per_read_metrics(mut self, metrics: PerReadMetrics) -> Self {
        self.per_read_metrics = Some(metrics);
        self
    }

    pub const fn rna_strandness(&self) -> RnaStrandness {
        self.rna_strandness
    }

    pub const fn omit_sec_seq(&self) -> bool {
        self.omit_sec_seq
    }

    pub const fn read_times(&self) -> bool {
        self.read_times
    }
}

fn append_mapq_score_bounds(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    output_config: &SamOutputConfig,
) {
    // All pinned `Mapq::mapq()` implementations leave the input buffer empty:
    // the source statements that populate it are commented out.
    if output_config.mapq_print_inputs {
        // Deliberately no YI tag when the authoritative buffer is empty.
    }
    if !output_config.mapq_extra {
        return;
    }
    out.push_str("\tYN:i:");
    out.push_str(&projection.min_score.to_string());
    out.push_str("\tYn:i:");
    out.push_str(&projection.perfect_score.to_string());
}

fn append_mapq_extra_details(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    output_config: &SamOutputConfig,
) {
    if !output_config.mapq_extra {
        return;
    }
    if projection.paired {
        out.push_str("\tZP:Z:");
        if let Some(score) = projection.best_paired_score {
            out.push_str(&score.to_string());
        } else {
            out.push_str("NA");
        }
        out.push_str("\tZp:Z:");
        if let Some(score) = projection.second_paired_score {
            out.push_str(&score.to_string());
        } else {
            out.push_str("NA");
        }
    }
    out.push_str("\tZU:i:");
    out.push_str(&projection.best_mate_score.to_string());
    out.push_str("\tZu:i:");
    if let Some(score) = projection.second_mate_score {
        out.push_str(&score.to_string());
    } else {
        out.push_str("NA");
    }
    // SeedAlSumm is empty in the current HISAT2 production worker; the C++
    // renderer therefore emits five zero values on this surface.
    out.push_str("\tXP:B:I,0,0,0,0,0");
}

trait SamBytesExt {
    fn push_str(&mut self, value: &str);
    fn push_bytes(&mut self, value: &[u8]);
}

impl SamBytesExt for Vec<u8> {
    fn push_str(&mut self, value: &str) {
        self.extend_from_slice(value.as_bytes());
    }

    fn push_bytes(&mut self, value: &[u8]) {
        self.extend_from_slice(value);
    }
}

fn append_cxx_zbuf(out: &mut Vec<u8>, value: &[u8]) {
    let len = value
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(value.len());
    out.extend_from_slice(&value[..len]);
}

fn sam_bytes_to_string(bytes: Vec<u8>) -> Result<String, SamOutputError> {
    String::from_utf8(bytes).map_err(|_| SamOutputError::NonUtf8StringRenderer)
}

#[derive(Debug)]
pub enum SamOutputError {
    MissingReferenceLength {
        ref_id: usize,
    },
    GenomeHitProjection {
        read_name: ReadNameBytes,
        source: GenomeHitSamProjectionError,
    },
    RuntimeReportEventInvariant {
        event_id: RuntimeReportEventId,
        reason: &'static str,
    },
    InconsistentSelectedProjection {
        rdid: usize,
        reason: &'static str,
    },
    NonUtf8StringRenderer,
}

impl fmt::Display for SamOutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingReferenceLength { ref_id } => {
                write!(f, "missing reference length for ref id {ref_id}")
            }
            Self::GenomeHitProjection { read_name, source } => {
                write!(f, "cannot project runtime GenomeHit for ")?;
                for byte in read_name.as_bytes() {
                    for escaped in std::ascii::escape_default(*byte) {
                        write!(f, "{}", char::from(escaped))?;
                    }
                }
                write!(f, ": {source}")
            }
            Self::RuntimeReportEventInvariant { event_id, reason } => {
                write!(f, "runtime report event {event_id:?}: {reason}")
            }
            Self::InconsistentSelectedProjection { rdid, reason } => {
                write!(f, "selected SAM projections for read {rdid}: {reason}")
            }
            Self::NonUtf8StringRenderer => write!(
                f,
                "SAM contains non-UTF-8 quality bytes; use the byte-output production path"
            ),
        }
    }
}

impl Error for SamOutputError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::GenomeHitProjection { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenomeHitSamProjection {
    pub cigar: String,
    pub md: String,
    pub nm: usize,
    pub xm: usize,
    pub xo: usize,
    pub xg: usize,
    pub xs: Option<char>,
    pub zs: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenomeHitSamProjectionError {
    ReadSequenceQualityLengthMismatch {
        sequence_len: usize,
        quality_len: usize,
    },
    GenomeHitReadBufferLengthMismatch,
    IncompleteReadCoverage {
        read_len: usize,
        read_offset: u64,
        aligned_len: u64,
        trim5: u64,
        trim3: u64,
    },
    MissingReference {
        ref_id: u64,
    },
    ReferenceOutOfBounds {
        ref_id: GenomeIndex,
        offset: u64,
    },
    UnorderedEdits {
        edit_index: usize,
    },
    InvalidEditPosition {
        edit_index: usize,
        position: u32,
        aligned_len: usize,
    },
    QueryPositionRegression {
        edit_index: usize,
        position: u32,
        query_position: usize,
    },
    UnsupportedSnpEdit {
        edit_index: usize,
    },
    InvalidQueryBase {
        edit_index: usize,
        position: usize,
        expected: u8,
        actual: u8,
    },
    InvalidReferenceBase {
        edit_index: Option<usize>,
        offset: u64,
        expected: u8,
        actual: u8,
    },
    ZeroLengthSplice {
        edit_index: usize,
    },
    InvalidAltId {
        edit_index: usize,
        alt_id: u32,
        alt_count: usize,
    },
    InvalidAltName {
        alt_id: u32,
    },
    UnsupportedAltType {
        alt_id: u32,
    },
    AltPositionUnderflow {
        edit_index: usize,
    },
    ArithmeticOverflow {
        context: &'static str,
    },
}

impl fmt::Display for GenomeHitSamProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadSequenceQualityLengthMismatch {
                sequence_len,
                quality_len,
            } => write!(
                f,
                "normalized read quality length {quality_len} is neither sequence length {sequence_len} nor the C++-accepted sequence length plus one"
            ),
            Self::GenomeHitReadBufferLengthMismatch => {
                f.write_str("GenomeHitRead oriented buffers have different lengths")
            }
            Self::IncompleteReadCoverage {
                read_len,
                read_offset,
                aligned_len,
                trim5,
                trim3,
            } => write!(
                f,
                "GenomeHit does not cover the reportable read: read_len={read_len}, read_offset={read_offset}, aligned_len={aligned_len}, trim5={trim5}, trim3={trim3}"
            ),
            Self::MissingReference { ref_id } => {
                write!(
                    f,
                    "index has no loaded reference sequence for ref id {ref_id}"
                )
            }
            Self::ReferenceOutOfBounds { ref_id, offset } => {
                write!(f, "reference offset {offset} is outside ref id {ref_id}")
            }
            Self::UnorderedEdits { edit_index } => write!(
                f,
                "GenomeHit edits regress in C++ positional order at edit index {edit_index}"
            ),
            Self::InvalidEditPosition {
                edit_index,
                position,
                aligned_len,
            } => write!(
                f,
                "edit {edit_index} position {position} is outside aligned read length {aligned_len}"
            ),
            Self::QueryPositionRegression {
                edit_index,
                position,
                query_position,
            } => write!(
                f,
                "edit {edit_index} position {position} precedes consumed query position {query_position}"
            ),
            Self::UnsupportedSnpEdit { edit_index } => write!(
                f,
                "edit {edit_index} uses EDIT_TYPE_SNP; C++ reporting requires an ALT-owned mismatch edit"
            ),
            Self::InvalidQueryBase {
                edit_index,
                position,
                expected,
                actual,
            } => write!(
                f,
                "edit {edit_index} expects query base {} at position {position}, found {}",
                char::from(*expected),
                char::from(*actual)
            ),
            Self::InvalidReferenceBase {
                edit_index,
                offset,
                expected,
                actual,
            } => write!(
                f,
                "{} expects reference base {} at offset {offset}, found {}",
                edit_index
                    .map(|index| format!("edit {index}"))
                    .unwrap_or_else(|| "match column".to_string()),
                char::from(*expected),
                char::from(*actual)
            ),
            Self::ZeroLengthSplice { edit_index } => {
                write!(f, "splice edit {edit_index} has zero length")
            }
            Self::InvalidAltId {
                edit_index,
                alt_id,
                alt_count,
            } => write!(
                f,
                "edit {edit_index} references ALT id {alt_id}, but the runtime ALT database has {alt_count} entries"
            ),
            Self::InvalidAltName { alt_id } => {
                write!(f, "ALT id {alt_id} has no valid UTF-8 SAM name")
            }
            Self::UnsupportedAltType { alt_id } => {
                write!(f, "ALT id {alt_id} is not a SNP, insertion, or deletion")
            }
            Self::AltPositionUnderflow { edit_index } => write!(
                f,
                "ALT-relative Zs position underflows at edit index {edit_index}"
            ),
            Self::ArithmeticOverflow { context } => {
                write!(f, "arithmetic overflow while projecting {context}")
            }
        }
    }
}

impl Error for GenomeHitSamProjectionError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackRelation {
    Match,
    Mismatch,
    Insertion,
    Deletion,
    Splice,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StackColumn {
    reference: u8,
    relation: StackRelation,
    read: u8,
    alt_owned: bool,
    splice_len: u32,
}

#[derive(Debug, Default)]
pub(crate) struct SamProjectionStackWorkspace {
    stack_reference: Vec<u8>,
    stack_relation: Vec<StackRelation>,
    stack_alt_owned: Vec<u8>,
    stack_read: Vec<u8>,
    stack_skip: Vec<u32>,
    cigar_ops: Vec<u8>,
    cigar_runs: Vec<usize>,
    md_ops: Vec<u8>,
    md_chars: Vec<u8>,
    md_runs: Vec<usize>,
}

impl SamProjectionStackWorkspace {
    fn reset(&mut self) {
        self.stack_reference.clear();
        self.stack_relation.clear();
        self.stack_alt_owned.clear();
        self.stack_read.clear();
        self.stack_skip.clear();
        self.cigar_ops.clear();
        self.cigar_runs.clear();
        self.md_ops.clear();
        self.md_chars.clear();
        self.md_runs.clear();
    }

    fn push_stack(&mut self, reference: u8, relation: StackRelation, read: u8, alt_owned: bool) {
        self.stack_reference.push(reference);
        self.stack_relation.push(relation);
        self.stack_alt_owned.push(u8::from(alt_owned));
        self.stack_read.push(read);
    }

    fn stack_len(&self) -> usize {
        debug_assert_eq!(self.stack_reference.len(), self.stack_relation.len());
        debug_assert_eq!(self.stack_reference.len(), self.stack_alt_owned.len());
        debug_assert_eq!(self.stack_reference.len(), self.stack_read.len());
        self.stack_reference.len()
    }
}

/// Project the reportable SAM edit fields from a complete `GenomeHit`.
///
/// This is intentionally independent of the fixture renderers below. Setup can
/// integrate it once it retains the selected `GenomeHit` and runtime ALT DB.
pub fn project_genome_hit_sam<I: IndexWord>(
    hit: &GenomeHit,
    read: &NormalizedRead,
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
) -> Result<GenomeHitSamProjection, GenomeHitSamProjectionError> {
    if !cxx_quality_len_is_valid(read.sequence.len(), read.qualities.len()) {
        return Err(
            GenomeHitSamProjectionError::ReadSequenceQualityLengthMismatch {
                sequence_len: read.sequence.len(),
                quality_len: read.qualities.len(),
            },
        );
    }
    let owned_read = read.genome_hit_read();
    let mut workspace = SamProjectionStackWorkspace::default();
    project_genome_hit_sam_from_read_with_workspace(
        hit,
        owned_read.view(),
        index,
        alt_db,
        &mut workspace,
    )
}

/// Replace DTO-derived edit fields only when a selected record identifies one
/// real C++ `reportHit` event without ambiguity.
pub fn apply_runtime_genome_hit_sam_projections<I: IndexWord>(
    projections: &mut [SelectedSamProjectionResult],
    reported_hits: &[RuntimeReportedHit],
    normalized: &NormalizedInput,
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
) -> Result<(), SamOutputError> {
    apply_runtime_genome_hit_sam_projections_with_repeat_index(
        projections,
        reported_hits,
        normalized,
        index,
        alt_db,
        None,
    )
}

pub fn apply_runtime_genome_hit_sam_projections_with_repeat_index<I: IndexWord>(
    projections: &mut [SelectedSamProjectionResult],
    reported_hits: &[RuntimeReportedHit],
    normalized: &NormalizedInput,
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
    repeat_index: Option<&LoadedRepeatIndex<I>>,
) -> Result<(), SamOutputError> {
    let mut workspace = SamProjectionStackWorkspace::default();
    apply_runtime_genome_hit_sam_projections_impl(
        projections,
        reported_hits,
        normalized,
        None,
        index,
        alt_db,
        repeat_index,
        &mut workspace,
    )
}

pub(crate) fn apply_runtime_genome_hit_sam_projections_with_repeat_index_and_reads<I: IndexWord>(
    projections: &mut [SelectedSamProjectionResult],
    reported_hits: &[RuntimeReportedHit],
    normalized: &NormalizedInput,
    read_views: [GenomeHitRead<'_>; 2],
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
    repeat_index: Option<&LoadedRepeatIndex<I>>,
) -> Result<(), SamOutputError> {
    let mut workspace = SamProjectionStackWorkspace::default();
    apply_runtime_genome_hit_sam_projections_with_repeat_index_and_reads_and_workspace(
        projections,
        reported_hits,
        normalized,
        read_views,
        index,
        alt_db,
        repeat_index,
        &mut workspace,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_runtime_genome_hit_sam_projections_with_repeat_index_and_reads_and_workspace<
    I: IndexWord,
>(
    projections: &mut [SelectedSamProjectionResult],
    reported_hits: &[RuntimeReportedHit],
    normalized: &NormalizedInput,
    read_views: [GenomeHitRead<'_>; 2],
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
    repeat_index: Option<&LoadedRepeatIndex<I>>,
    workspace: &mut SamProjectionStackWorkspace,
) -> Result<(), SamOutputError> {
    apply_runtime_genome_hit_sam_projections_impl(
        projections,
        reported_hits,
        normalized,
        Some(read_views),
        index,
        alt_db,
        repeat_index,
        workspace,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_runtime_genome_hit_sam_projections_impl<I: IndexWord>(
    projections: &mut [SelectedSamProjectionResult],
    reported_hits: &[RuntimeReportedHit],
    normalized: &NormalizedInput,
    read_views: Option<[GenomeHitRead<'_>; 2]>,
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
    repeat_index: Option<&LoadedRepeatIndex<I>>,
    workspace: &mut SamProjectionStackWorkspace,
) -> Result<(), SamOutputError> {
    let mut reported_by_id = HashMap::with_capacity(reported_hits.len());
    for reported in reported_hits {
        if reported.report.runtime_event_id != Some(reported.event_id) {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id: reported.event_id,
                reason: "report and RuntimeReportedHit IDs differ",
            });
        }
        if reported_by_id.insert(reported.event_id, reported).is_some() {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id: reported.event_id,
                reason: "duplicate RuntimeReportedHit ID",
            });
        }
    }
    for projection in projections {
        let event_id =
            projection
                .runtime_event_id
                .ok_or(SamOutputError::InconsistentSelectedProjection {
                    rdid: projection.rdid,
                    reason: "authoritative runtime record has no event ID",
                })?;
        if event_id.occurrence_key != projection.occurrence_key {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "selected SAM record belongs to a different read",
            });
        }
        let Some(reported) = reported_by_id.get(&event_id) else {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "selected SAM record has no RuntimeReportedHit",
            });
        };
        if reported.report.occurrence_key != projection.occurrence_key
            || reported.report.mate != projection.mate
        {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "selected SAM record and RuntimeReportedHit provenance differ",
            });
        }
        let selected_sam =
            projection
                .runtime_selected_sam
                .ok_or(SamOutputError::RuntimeReportEventInvariant {
                    event_id,
                    reason: "selected runtime occurrence has no finish-time SAM state",
                })?;
        if selected_sam.mate_event_id != projection.mate_runtime_event_id {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "selected SAM record and finish-time mate event differ",
            });
        }
        if selected_sam.paired != projection.paired || selected_sam.primary != projection.primary {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "selected SAM record and finish-time flags differ",
            });
        }
        let expected_yt = selected_sam.kind.yt(selected_sam.paired);
        if projection.yt != expected_yt {
            return Err(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "selected SAM record and finish-time alignment kind differ",
            });
        }
        let mate_reported = match selected_sam.mate_event_id {
            Some(mate_event_id) => {
                if mate_event_id.occurrence_key != event_id.occurrence_key {
                    return Err(SamOutputError::RuntimeReportEventInvariant {
                        event_id,
                        reason: "finish-time mate event belongs to a different read",
                    });
                }
                let Some(mate_reported) = reported_by_id.get(&mate_event_id).copied() else {
                    return Err(SamOutputError::RuntimeReportEventInvariant {
                        event_id,
                        reason: "finish-time mate event has no RuntimeReportedHit",
                    });
                };
                if mate_reported.report.occurrence_key != projection.occurrence_key
                    || mate_reported.report.mate == projection.mate
                {
                    return Err(SamOutputError::RuntimeReportEventInvariant {
                        event_id,
                        reason: "finish-time mate event provenance differs",
                    });
                }
                Some(mate_reported)
            }
            None => None,
        };
        let Some(pair) = normalized_pair_by_occurrence_key(normalized, projection.occurrence_key)
        else {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: projection.rdid,
                reason: "normalized input has no selected read pair",
            });
        };
        let read = match projection.mate {
            1 => &pair.mate1,
            2 => pair
                .mate2
                .as_ref()
                .ok_or(SamOutputError::InconsistentSelectedProjection {
                    rdid: projection.rdid,
                    reason: "normalized input has no selected mate",
                })?,
            _ => {
                return Err(SamOutputError::InconsistentSelectedProjection {
                    rdid: projection.rdid,
                    reason: "selected record has an invalid mate number",
                });
            }
        };
        let ref_id = i64::try_from(reported.terminal_hit.reference.id).map_err(|_| {
            SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "runtime reference id does not fit SAM type",
            }
        })?;
        let ref_off = i64::try_from(reported.terminal_hit.reference.offset).map_err(|_| {
            SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "runtime reference offset does not fit SAM type",
            }
        })?;
        let pos = ref_off
            .checked_add(1)
            .ok_or(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "runtime SAM position overflows",
            })?;
        let repeat_projection_index = if reported.terminal_hit.repeat {
            let Some(repeat_index) = repeat_index else {
                return Err(SamOutputError::RuntimeReportEventInvariant {
                    event_id,
                    reason: "repeat report has no loaded repeat index",
                });
            };
            let group_id = usize::try_from(ref_id).map_err(|_| {
                SamOutputError::RuntimeReportEventInvariant {
                    event_id,
                    reason: "repeat reference id does not fit usize",
                }
            })?;
            let Some(group) = repeat_index.rfm.groups.get(group_id) else {
                return Err(SamOutputError::RuntimeReportEventInvariant {
                    event_id,
                    reason: "repeat report references a missing RFM group",
                });
            };
            let mut repeat_projection_index = group.index.clone();
            repeat_projection_index.reference = Some(repeat_index.reference.clone());
            Some(repeat_projection_index)
        } else {
            None
        };
        let projection_index = repeat_projection_index.as_ref().unwrap_or(index);
        let exact = match read_views {
            Some(read_views) => project_genome_hit_sam_from_read_with_workspace(
                &reported.terminal_hit,
                read_views[projection.mate - 1],
                projection_index,
                alt_db,
                workspace,
            ),
            None => {
                if !cxx_quality_len_is_valid(read.sequence.len(), read.qualities.len()) {
                    return Err(SamOutputError::GenomeHitProjection {
                        read_name: projection.read_name.clone(),
                        source: GenomeHitSamProjectionError::ReadSequenceQualityLengthMismatch {
                            sequence_len: read.sequence.len(),
                            quality_len: read.qualities.len(),
                        },
                    });
                }
                let owned_read = read.genome_hit_read();
                project_genome_hit_sam_from_read_with_workspace(
                    &reported.terminal_hit,
                    owned_read.view(),
                    projection_index,
                    alt_db,
                    workspace,
                )
            }
        }
        .map_err(|source| SamOutputError::GenomeHitProjection {
            read_name: projection.read_name.clone(),
            source,
        })?;
        let fw = reported.terminal_hit.orientation.cxx_forward();
        let mate_runtime_fields = mate_reported
            .map(|mate| {
                let mate_event_id = mate.event_id;
                let mate_ref_id = i64::try_from(mate.terminal_hit.reference.id).map_err(|_| {
                    SamOutputError::RuntimeReportEventInvariant {
                        event_id: mate_event_id,
                        reason: "runtime mate reference id does not fit SAM type",
                    }
                })?;
                let mate_ref_off =
                    i64::try_from(mate.terminal_hit.reference.offset).map_err(|_| {
                        SamOutputError::RuntimeReportEventInvariant {
                            event_id: mate_event_id,
                            reason: "runtime mate reference offset does not fit SAM type",
                        }
                    })?;
                let mate_pos = mate_ref_off.checked_add(1).ok_or(
                    SamOutputError::RuntimeReportEventInvariant {
                        event_id: mate_event_id,
                        reason: "runtime mate SAM position overflows",
                    },
                )?;
                Ok::<_, SamOutputError>((
                    mate_ref_id,
                    mate.terminal_hit.repeat,
                    mate_pos,
                    mate.terminal_hit.orientation.cxx_forward(),
                ))
            })
            .transpose()?;

        projection.paired = selected_sam.paired;
        projection.primary = selected_sam.primary;
        projection.fw = fw;
        projection.flag = runtime_selected_sam_flag(
            selected_sam.kind,
            selected_sam.paired,
            selected_sam.primary,
            projection.mate,
            fw,
            mate_runtime_fields.map(|(_, _, _, mate_fw)| mate_fw),
        );
        projection.ref_id = ref_id;
        projection.hit_repeat = reported.terminal_hit.repeat;
        projection.rname = runtime_sam_reference_name(
            index,
            repeat_index,
            projection.hit_repeat,
            projection.ref_id,
            event_id,
        )?;
        projection.ref_off = ref_off;
        projection.pos = pos;
        projection.cigar = exact.cigar;
        match mate_runtime_fields {
            Some((mate_ref_id, mate_hit_repeat, mate_pos, _)) => {
                projection.rnext = if projection.hit_repeat == mate_hit_repeat
                    && projection.ref_id == mate_ref_id
                {
                    "=".to_string()
                } else {
                    runtime_sam_reference_name(
                        index,
                        repeat_index,
                        mate_hit_repeat,
                        mate_ref_id,
                        event_id,
                    )?
                };
                projection.mate_ref_id = Some(mate_ref_id);
                projection.mate_hit_repeat = mate_hit_repeat;
                projection.pnext = mate_pos;
            }
            None if selected_sam.paired => {
                projection.rnext = "=".to_string();
                projection.mate_ref_id = None;
                projection.mate_hit_repeat = false;
                projection.pnext = pos;
            }
            None => {
                projection.rnext = "*".to_string();
                projection.mate_ref_id = None;
                projection.mate_hit_repeat = false;
                projection.pnext = 0;
            }
        }
        projection.tlen = selected_sam.fragment_length;
        projection.seq = if fw {
            read.sequence.clone()
        } else {
            reverse_complement(&read.sequence)
        };
        projection.qual = if fw {
            read.qualities.clone()
        } else {
            read.qualities
                .iter()
                .rev()
                .copied()
                .collect::<Vec<_>>()
                .into()
        };
        projection.as_score = reported.terminal_hit.score.alignment;
        projection.md = exact.md;
        projection.nm = exact.nm;
        projection.xm = exact.xm;
        projection.xo = exact.xo;
        projection.xg = exact.xg;
        projection.xn = 0;
        projection.xs_a = exact
            .xs
            .map_or_else(String::new, |strand| strand.to_string());
        projection.zs_tag = exact.zs;
        projection.runtime_projected = true;
        projection.filter_result = "runtime_genome_hit_projected";
    }
    Ok(())
}

fn runtime_selected_sam_flag(
    kind: RuntimeSelectedAlignmentKind,
    paired: bool,
    primary: bool,
    mate: usize,
    fw: bool,
    mate_fw: Option<bool>,
) -> u16 {
    let mut flag = 0u16;
    if paired {
        flag |= 0x1;
        if kind == RuntimeSelectedAlignmentKind::Concordant {
            flag |= 0x2;
        }
        if mate_fw.is_none() {
            flag |= 0x8;
        }
        if mate_fw == Some(false) {
            flag |= 0x20;
        }
        flag |= if mate == 1 { 0x40 } else { 0x80 };
    }
    if !primary {
        flag |= 0x100;
    }
    if !fw {
        flag |= 0x10;
    }
    flag
}

fn cxx_sam_reference_name(name: &str) -> &str {
    name.split_whitespace().next().unwrap_or(name)
}

fn transformed_sam_reference_name(name: &str, transform: ChromosomeNameTransform) -> String {
    let name = cxx_sam_reference_name(name);
    match transform {
        ChromosomeNameTransform::RemoveChr => name.strip_prefix("chr").unwrap_or(name).to_string(),
        ChromosomeNameTransform::AddChr if !name.starts_with("chr") => format!("chr{name}"),
        _ => name.to_string(),
    }
}

fn runtime_sam_reference_name<I: IndexWord>(
    index: &IndexInfo<I>,
    repeat_index: Option<&LoadedRepeatIndex<I>>,
    repeat: bool,
    ref_id: i64,
    event_id: RuntimeReportEventId,
) -> Result<String, SamOutputError> {
    let ref_slot =
        usize::try_from(ref_id).map_err(|_| SamOutputError::RuntimeReportEventInvariant {
            event_id,
            reason: "runtime SAM reference id does not fit usize",
        })?;
    let name = if repeat {
        let repeat_index = repeat_index.ok_or(SamOutputError::RuntimeReportEventInvariant {
            event_id,
            reason: "repeat SAM reference has no loaded repeat index",
        })?;
        repeat_index
            .rfm
            .groups
            .get(ref_slot)
            .and_then(|group| group.index.refnames.first())
            .ok_or(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "repeat SAM reference id has no name",
            })?
    } else {
        index
            .refnames
            .get(ref_slot)
            .ok_or(SamOutputError::RuntimeReportEventInvariant {
                event_id,
                reason: "runtime SAM reference id has no name",
            })?
    };
    Ok(cxx_sam_reference_name(name).to_string())
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MissingTestReferenceName {
    repeat: bool,
    ref_id: i64,
}

#[cfg(test)]
fn apply_repeat_reference_names(
    projections: &mut [SelectedSamProjectionResult],
    index: &IndexInfo,
    repeat_references: &[(&str, usize)],
) -> Result<(), MissingTestReferenceName> {
    let reference_name = |repeat: bool, ref_id: i64| {
        let ref_slot =
            usize::try_from(ref_id).map_err(|_| MissingTestReferenceName { repeat, ref_id })?;
        if repeat {
            repeat_references
                .get(ref_slot)
                .map(|(name, _)| cxx_sam_reference_name(name).to_string())
                .ok_or(MissingTestReferenceName { repeat, ref_id })
        } else {
            index
                .refnames
                .get(ref_slot)
                .map(|name| cxx_sam_reference_name(name).to_string())
                .ok_or(MissingTestReferenceName { repeat, ref_id })
        }
    };

    for projection in projections {
        projection.rname = reference_name(projection.hit_repeat, projection.ref_id)?;
        let Some(mate_ref_id) = projection.mate_ref_id else {
            continue;
        };
        projection.rnext = if projection.hit_repeat == projection.mate_hit_repeat
            && projection.ref_id == mate_ref_id
        {
            "=".to_string()
        } else {
            reference_name(projection.mate_hit_repeat, mate_ref_id)?
        };
    }
    Ok(())
}

pub(crate) fn project_genome_hit_sam_from_read<I: IndexWord>(
    hit: &GenomeHit,
    read: GenomeHitRead<'_>,
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
) -> Result<GenomeHitSamProjection, GenomeHitSamProjectionError> {
    let mut workspace = SamProjectionStackWorkspace::default();
    project_genome_hit_sam_from_read_with_workspace(hit, read, index, alt_db, &mut workspace)
}

pub(crate) fn project_genome_hit_sam_from_read_with_workspace<I: IndexWord>(
    hit: &GenomeHit,
    read: GenomeHitRead<'_>,
    index: &IndexInfo<I>,
    alt_db: &RuntimeAltDb<I>,
    workspace: &mut SamProjectionStackWorkspace,
) -> Result<GenomeHitSamProjection, GenomeHitSamProjectionError> {
    let read_len = read.forward.len();
    if read.reverse_complement.len() != read_len
        || !cxx_quality_len_is_valid(read_len, read.qualities.len())
        || read.reverse_qualities.len() != read.qualities.len()
    {
        return Err(GenomeHitSamProjectionError::GenomeHitReadBufferLengthMismatch);
    }
    let oriented_read = match hit.orientation {
        Orientation::Forward => read.forward,
        Orientation::ReverseComplement => read.reverse_complement,
    };

    let covered_len = hit
        .trims
        .five_prime
        .checked_add(hit.read_span.len)
        .and_then(|length| length.checked_add(hit.trims.three_prime))
        .ok_or(GenomeHitSamProjectionError::ArithmeticOverflow {
            context: "read coverage",
        })?;
    if hit.read_span.offset != hit.trims.five_prime || covered_len != read_len as u64 {
        return Err(GenomeHitSamProjectionError::IncompleteReadCoverage {
            read_len,
            read_offset: hit.read_span.offset,
            aligned_len: hit.read_span.len,
            trim5: hit.trims.five_prime,
            trim3: hit.trims.three_prime,
        });
    }
    let aligned_len = usize::try_from(hit.read_span.len).map_err(|_| {
        GenomeHitSamProjectionError::ArithmeticOverflow {
            context: "aligned read length",
        }
    })?;
    if aligned_len == 0 {
        return Err(GenomeHitSamProjectionError::IncompleteReadCoverage {
            read_len,
            read_offset: hit.read_span.offset,
            aligned_len: hit.read_span.len,
            trim5: hit.trims.five_prime,
            trim3: hit.trims.three_prime,
        });
    }
    let trim5 = usize::try_from(hit.trims.five_prime)
        .map_err(|_| GenomeHitSamProjectionError::ArithmeticOverflow { context: "5' trim" })?;
    let trim3 = usize::try_from(hit.trims.three_prime)
        .map_err(|_| GenomeHitSamProjectionError::ArithmeticOverflow { context: "3' trim" })?;

    if let Some(edit_index) = hit
        .edits
        .windows(2)
        .position(|pair| pair[0].pos > pair[1].pos)
    {
        return Err(GenomeHitSamProjectionError::UnorderedEdits {
            edit_index: edit_index + 1,
        });
    }
    validate_projection_alt_ids(&hit.edits, alt_db)?;

    let reference_len = index.reference_len_genome(hit.reference.id).ok_or(
        GenomeHitSamProjectionError::MissingReference {
            ref_id: hit.reference.id,
        },
    )?;
    build_projection_stack_into(
        workspace,
        hit,
        oriented_read,
        trim5,
        aligned_len,
        hit.reference.id,
        reference_len,
    )?;
    left_align_projection_stack(workspace);

    let (xm, xo, xg, nm) = projection_edit_counts(&hit.edits, alt_db.alts.len());
    Ok(GenomeHitSamProjection {
        cigar: projection_cigar(workspace, trim5, trim3),
        md: projection_md(workspace),
        nm,
        xm,
        xo,
        xg,
        xs: projection_splice_strand(&hit.edits),
        zs: projection_alt_tag(&hit.edits, hit.trims.five_prime, alt_db)?,
    })
}

fn validate_projection_alt_ids<I: IndexWord>(
    edits: &[Edit],
    alt_db: &RuntimeAltDb<I>,
) -> Result<(), GenomeHitSamProjectionError> {
    for (edit_index, edit) in edits.iter().enumerate() {
        let Some(alt_id) = edit.alt_id else {
            continue;
        };
        let alt_index = alt_id as usize;
        if alt_index >= alt_db.alts.len() || alt_index >= alt_db.altnames.len() {
            return Err(GenomeHitSamProjectionError::InvalidAltId {
                edit_index,
                alt_id,
                alt_count: alt_db.alts.len(),
            });
        }
        if std::str::from_utf8(&alt_db.altnames[alt_index]).is_err() {
            return Err(GenomeHitSamProjectionError::InvalidAltName { alt_id });
        }
    }
    Ok(())
}

fn build_projection_stack_into(
    workspace: &mut SamProjectionStackWorkspace,
    hit: &GenomeHit,
    oriented_read: &[u8],
    trim5: usize,
    aligned_len: usize,
    ref_id: GenomeIndex,
    reference_len: GenomeIndex,
) -> Result<(), GenomeHitSamProjectionError> {
    workspace.reset();
    let mut query_position = 0usize;
    let mut reference_offset = hit.reference.offset;

    for (edit_index, edit) in hit.edits.iter().enumerate() {
        let position = edit.pos as usize;
        if position >= aligned_len {
            return Err(GenomeHitSamProjectionError::InvalidEditPosition {
                edit_index,
                position: edit.pos,
                aligned_len,
            });
        }
        if position < query_position {
            return Err(GenomeHitSamProjectionError::QueryPositionRegression {
                edit_index,
                position: edit.pos,
                query_position,
            });
        }
        while query_position < position {
            push_projection_match(
                workspace,
                oriented_read,
                trim5,
                query_position,
                ref_id,
                reference_len,
                reference_offset,
            )?;
            query_position += 1;
            reference_offset = reference_offset.checked_add(1).ok_or(
                GenomeHitSamProjectionError::ArithmeticOverflow {
                    context: "reference match offset",
                },
            )?;
        }

        let read_base = b"ACGTN"[oriented_read[trim5 + query_position] as usize];
        let alt_owned = edit.alt_id.is_some();
        match edit.kind {
            EditKind::Mismatch => {
                validate_query_edit_base(edit_index, query_position, edit.qchr, read_base)?;
                validate_projection_reference_offset(ref_id, reference_len, reference_offset)?;
                workspace.push_stack(edit.chr, StackRelation::Mismatch, read_base, alt_owned);
                query_position += 1;
                reference_offset = reference_offset.checked_add(1).ok_or(
                    GenomeHitSamProjectionError::ArithmeticOverflow {
                        context: "mismatch reference offset",
                    },
                )?;
            }
            EditKind::ReferenceGap => {
                validate_query_edit_base(edit_index, query_position, edit.qchr, read_base)?;
                workspace.push_stack(b'-', StackRelation::Insertion, read_base, alt_owned);
                query_position += 1;
            }
            EditKind::ReadGap => {
                validate_projection_reference_offset(ref_id, reference_len, reference_offset)?;
                workspace.push_stack(edit.chr, StackRelation::Deletion, b'-', alt_owned);
                reference_offset = reference_offset.checked_add(1).ok_or(
                    GenomeHitSamProjectionError::ArithmeticOverflow {
                        context: "deletion reference offset",
                    },
                )?;
            }
            EditKind::Splice => {
                if edit.splice_len == 0 {
                    return Err(GenomeHitSamProjectionError::ZeroLengthSplice { edit_index });
                }
                let splice_end = reference_offset
                    .checked_add(u64::from(edit.splice_len))
                    .ok_or(GenomeHitSamProjectionError::ArithmeticOverflow {
                        context: "splice reference offset",
                    })?;
                if splice_end > reference_len {
                    return Err(GenomeHitSamProjectionError::ReferenceOutOfBounds {
                        ref_id,
                        offset: splice_end,
                    });
                }
                workspace.push_stack(b'N', StackRelation::Splice, b'N', false);
                workspace.stack_skip.push(edit.splice_len);
                reference_offset = splice_end;
            }
            EditKind::Snp => {
                return Err(GenomeHitSamProjectionError::UnsupportedSnpEdit { edit_index });
            }
        }
    }

    while query_position < aligned_len {
        push_projection_match(
            workspace,
            oriented_read,
            trim5,
            query_position,
            ref_id,
            reference_len,
            reference_offset,
        )?;
        query_position += 1;
        reference_offset = reference_offset.checked_add(1).ok_or(
            GenomeHitSamProjectionError::ArithmeticOverflow {
                context: "terminal reference match offset",
            },
        )?;
    }

    Ok(())
}

fn push_projection_match(
    workspace: &mut SamProjectionStackWorkspace,
    oriented_read: &[u8],
    trim5: usize,
    query_position: usize,
    ref_id: GenomeIndex,
    reference_len: GenomeIndex,
    reference_offset: GenomeIndex,
) -> Result<(), GenomeHitSamProjectionError> {
    let read_base = b"ACGTN"[oriented_read[trim5 + query_position] as usize];
    validate_projection_reference_offset(ref_id, reference_len, reference_offset)?;
    workspace.push_stack(read_base, StackRelation::Match, read_base, false);
    Ok(())
}

fn validate_query_edit_base(
    edit_index: usize,
    position: usize,
    expected: u8,
    actual: u8,
) -> Result<(), GenomeHitSamProjectionError> {
    if expected.to_ascii_uppercase() != actual {
        return Err(GenomeHitSamProjectionError::InvalidQueryBase {
            edit_index,
            position,
            expected,
            actual,
        });
    }
    Ok(())
}

fn validate_projection_reference_offset(
    ref_id: GenomeIndex,
    reference_len: GenomeIndex,
    offset: GenomeIndex,
) -> Result<(), GenomeHitSamProjectionError> {
    if offset >= reference_len {
        return Err(GenomeHitSamProjectionError::ReferenceOutOfBounds { ref_id, offset });
    }
    Ok(())
}

fn left_align_projection_stack(workspace: &mut SamProjectionStackWorkspace) {
    let mut index = 0usize;
    let stack_len = workspace.stack_len();
    while index < stack_len {
        let relation = workspace.stack_relation[index];
        if !matches!(relation, StackRelation::Insertion | StackRelation::Deletion) {
            index += 1;
            continue;
        }
        if workspace.stack_alt_owned[index] != 0 {
            index += 1;
            continue;
        }

        let mut gap_len = 1usize;
        while index + gap_len < stack_len && workspace.stack_relation[index + gap_len] == relation {
            gap_len += 1;
        }
        if index > 0 {
            let mut left = index - 1;
            let mut right = left + gap_len;
            while left > 0 {
                let same_opposite_base = match relation {
                    StackRelation::Insertion => {
                        workspace.stack_read[left] == workspace.stack_read[right]
                    }
                    StackRelation::Deletion => {
                        workspace.stack_reference[left] == workspace.stack_reference[right]
                    }
                    _ => unreachable!(),
                };
                if !same_opposite_base
                    || matches!(
                        workspace.stack_relation[left],
                        StackRelation::Insertion | StackRelation::Deletion
                    )
                    || matches!(
                        workspace.stack_relation[left],
                        StackRelation::Mismatch | StackRelation::Splice
                    )
                {
                    break;
                }

                match relation {
                    StackRelation::Insertion => {
                        workspace.stack_reference.swap(left, right);
                    }
                    StackRelation::Deletion => {
                        workspace.stack_read.swap(left, right);
                    }
                    _ => unreachable!(),
                }
                workspace.stack_relation.swap(left, right);
                left -= 1;
                right -= 1;
            }
        }
        index += gap_len;
    }
}

fn projection_cigar(
    workspace: &mut SamProjectionStackWorkspace,
    trim5: usize,
    trim3: usize,
) -> String {
    workspace.cigar_ops.clear();
    workspace.cigar_runs.clear();
    if trim5 > 0 {
        workspace.cigar_ops.push(b'S');
        workspace.cigar_runs.push(trim5);
    }

    let stack_len = workspace.stack_len();
    let mut index = 0usize;
    let mut skip_index = 0usize;
    while index < stack_len {
        let op = match workspace.stack_relation[index] {
            StackRelation::Match | StackRelation::Mismatch => b'M',
            StackRelation::Insertion => b'I',
            StackRelation::Deletion => b'D',
            StackRelation::Splice => b'N',
        };
        let run = if op == b'N' {
            let run = workspace.stack_skip[skip_index] as usize;
            skip_index += 1;
            run
        } else {
            let mut run = 1usize;
            while index + run < stack_len {
                let next = match workspace.stack_relation[index + run] {
                    StackRelation::Match | StackRelation::Mismatch => b'M',
                    StackRelation::Insertion => b'I',
                    StackRelation::Deletion => b'D',
                    StackRelation::Splice => b'N',
                };
                if next != op {
                    break;
                }
                run += 1;
            }
            index += run - 1;
            run
        };
        workspace.cigar_ops.push(op);
        workspace.cigar_runs.push(run);
        index += 1;
    }
    debug_assert_eq!(skip_index, workspace.stack_skip.len());
    if trim3 > 0 {
        workspace.cigar_ops.push(b'S');
        workspace.cigar_runs.push(trim3);
    }

    let mut cigar = String::new();
    for (&op, &len) in workspace.cigar_ops.iter().zip(workspace.cigar_runs.iter()) {
        cigar.push_str(&len.to_string());
        cigar.push(char::from(op));
    }
    cigar
}

fn projection_md(workspace: &mut SamProjectionStackWorkspace) -> String {
    workspace.md_ops.clear();
    workspace.md_chars.clear();
    workspace.md_runs.clear();

    let stack_len = workspace.stack_len();
    let mut index = 0usize;
    while index < stack_len {
        match workspace.stack_relation[index] {
            StackRelation::Match => {
                let mut run = 1usize;
                let mut insertions = 0usize;
                let mut skips = 0usize;
                while index + run < stack_len {
                    match workspace.stack_relation[index + run] {
                        StackRelation::Match => {}
                        StackRelation::Insertion => insertions += 1,
                        StackRelation::Splice => skips += 1,
                        StackRelation::Mismatch | StackRelation::Deletion => break,
                    }
                    run += 1;
                }
                index += run - 1;
                workspace.md_ops.push(b'=');
                workspace.md_chars.push(b'-');
                workspace.md_runs.push(run - insertions - skips);
            }
            StackRelation::Mismatch => {
                workspace.md_ops.push(b'X');
                workspace.md_chars.push(workspace.stack_reference[index]);
                workspace.md_runs.push(1);
            }
            StackRelation::Deletion => {
                workspace.md_ops.push(b'G');
                workspace.md_chars.push(workspace.stack_reference[index]);
                workspace.md_runs.push(1);
            }
            StackRelation::Insertion | StackRelation::Splice => {}
        }
        index += 1;
    }

    let mut md = String::new();
    let mut mismatch_last = false;
    let mut deletion_last = false;
    let mut first = true;
    for ((&op, &base), &run) in workspace
        .md_ops
        .iter()
        .zip(workspace.md_chars.iter())
        .zip(workspace.md_runs.iter())
    {
        if run == 0 {
            continue;
        }
        match op {
            b'=' => {
                md.push_str(&run.to_string());
                first = false;
                mismatch_last = false;
                deletion_last = false;
            }
            b'X' => {
                if deletion_last || mismatch_last || first {
                    md.push('0');
                }
                md.push(char::from(base));
                first = false;
                mismatch_last = true;
                deletion_last = false;
            }
            b'G' => {
                if mismatch_last || first {
                    md.push('0');
                }
                if !deletion_last {
                    md.push('^');
                }
                md.push(char::from(base));
                first = false;
                mismatch_last = false;
                deletion_last = true;
            }
            _ => unreachable!(),
        }
    }
    if mismatch_last || deletion_last {
        md.push('0');
    }
    md
}

fn projection_edit_counts(edits: &[Edit], alt_count: usize) -> (usize, usize, usize, usize) {
    let mut mismatches = 0usize;
    let mut gap_opens = 0usize;
    let mut gap_extensions = 0usize;
    let mut index = 0usize;
    while index < edits.len() {
        let edit = edits[index];
        if edit.kind == EditKind::Mismatch {
            if !projection_edit_is_alt_owned(edit, alt_count) {
                mismatches += 1;
            }
        } else if edit.kind == EditKind::ReadGap {
            if !projection_edit_is_alt_owned(edit, alt_count) {
                gap_opens += 1;
                gap_extensions += 1;
            }
            while index + 1 < edits.len()
                && edits[index + 1].kind == EditKind::ReadGap
                && edits[index + 1].pos == edit.pos
            {
                index += 1;
                if !projection_edit_is_alt_owned(edits[index], alt_count) {
                    gap_extensions += 1;
                }
            }
        } else if edit.kind == EditKind::ReferenceGap {
            if !projection_edit_is_alt_owned(edit, alt_count) {
                gap_opens += 1;
                gap_extensions += 1;
            }
            while index + 1 < edits.len()
                && edits[index + 1].kind == EditKind::ReferenceGap
                && edits[index + 1].pos == edits[index].pos.wrapping_add(1)
            {
                index += 1;
                if !projection_edit_is_alt_owned(edits[index], alt_count) {
                    gap_extensions += 1;
                }
            }
        }
        index += 1;
    }

    let edit_distance = edits
        .iter()
        .filter(|edit| {
            edit.kind != EditKind::Splice && !projection_edit_is_alt_owned(**edit, alt_count)
        })
        .count();
    (mismatches, gap_opens, gap_extensions, edit_distance)
}

fn projection_edit_is_alt_owned(edit: Edit, alt_count: usize) -> bool {
    edit.alt_id
        .is_some_and(|alt_id| (alt_id as usize) < alt_count)
}

fn projection_splice_strand(edits: &[Edit]) -> Option<char> {
    let mut sense = SpliceDirection::Unknown;
    for edit in edits.iter().filter(|edit| edit.kind == EditKind::Splice) {
        if sense == SpliceDirection::Unknown {
            sense = edit.splice_direction;
        } else if edit.splice_direction != SpliceDirection::Unknown
            && !sense.same_sense(edit.splice_direction)
        {
            sense = SpliceDirection::Unknown;
            break;
        }
    }
    if sense.is_forward_sense() {
        Some('+')
    } else if sense.is_reverse_sense() {
        Some('-')
    } else {
        None
    }
}

fn projection_alt_tag<I: IndexWord>(
    edits: &[Edit],
    trim5: u64,
    alt_db: &RuntimeAltDb<I>,
) -> Result<Option<String>, GenomeHitSamProjectionError> {
    let mut fields = Vec::new();
    let mut previous_alt_id = None;
    for (edit_index, edit) in edits.iter().enumerate() {
        let Some(alt_id) = edit.alt_id else {
            continue;
        };
        if previous_alt_id == Some(alt_id) {
            continue;
        }
        let alt = &alt_db.alts[alt_id as usize];
        let mut position = u64::from(edit.pos);
        if let Some(previous_edit) = edits[..edit_index]
            .iter()
            .rev()
            .find(|previous| previous.alt_id.is_some())
        {
            let previous_id = previous_edit.alt_id.expect("filtered ALT edit has an id");
            let previous_alt = &alt_db.alts[previous_id as usize];
            let adjustment = if previous_alt.is_mismatch() {
                u64::from(previous_edit.pos) + 1
            } else if previous_alt.is_deletion() {
                u64::from(previous_edit.pos)
            } else if previous_alt.is_insertion() {
                u64::from(previous_edit.pos) + alt.len.into_u64()
            } else {
                return Err(GenomeHitSamProjectionError::UnsupportedAltType {
                    alt_id: previous_id,
                });
            };
            position = position
                .checked_sub(adjustment)
                .ok_or(GenomeHitSamProjectionError::AltPositionUnderflow { edit_index })?;
        } else {
            // C++ reportHit shifts every edit by trim5; sam.h retains that
            // absolute offset only for the first lower-case Zs field.
            position = position.checked_add(trim5).ok_or(
                GenomeHitSamProjectionError::ArithmeticOverflow {
                    context: "first ALT position",
                },
            )?;
        }
        let kind = if alt.is_mismatch() {
            'S'
        } else if alt.is_deletion() {
            'D'
        } else if alt.is_insertion() {
            'I'
        } else {
            return Err(GenomeHitSamProjectionError::UnsupportedAltType { alt_id });
        };
        let name = std::str::from_utf8(&alt_db.altnames[alt_id as usize])
            .map_err(|_| GenomeHitSamProjectionError::InvalidAltName { alt_id })?;
        fields.push(format!("{position}|{kind}|{name}"));
        previous_alt_id = Some(alt_id);
    }
    Ok((!fields.is_empty()).then(|| fields.join(",")))
}

#[cfg(test)]
pub(crate) fn render_sam_output(
    args: &[String],
    index: &IndexInfo,
    projections: &[SelectedSamProjectionResult],
) -> Result<String, SamOutputError> {
    let mut out = Vec::new();
    render_header(&mut out, args, index, &[])?;

    for projection in projections {
        render_alignment_record(&mut out, projection);
    }
    sam_bytes_to_string(out)
}

pub fn render_sam_header<I: IndexWord>(
    args: &[String],
    index: &IndexInfo<I>,
) -> Result<String, SamOutputError> {
    render_sam_header_with_extra_references(args, index, &[])
}

pub fn render_sam_header_with_extra_references<I: IndexWord>(
    args: &[String],
    index: &IndexInfo<I>,
    extra_references: &[(&str, usize)],
) -> Result<String, SamOutputError> {
    let mut out = Vec::new();
    render_header(&mut out, args, index, extra_references)?;
    sam_bytes_to_string(out)
}

pub fn render_configured_sam_header_with_extra_references<I: IndexWord>(
    args: &[String],
    options: &ParsedAlignOptions,
    index: &IndexInfo<I>,
    extra_references: &[(&str, usize)],
) -> Result<String, SamOutputError> {
    let mut out = Vec::new();
    if !options.sam_no_head {
        out.push_str("@HD\tVN:1.0\tSO:unsorted\n");
        if !options.sam_no_sq {
            for (idx, name) in index.refnames.iter().enumerate() {
                out.push_str("@SQ\tSN:");
                out.push_str(&transformed_sam_reference_name(
                    name,
                    options.chromosome_name_transform,
                ));
                out.push_str("\tLN:");
                out.push_str(&ref_len(index, idx)?.into_u64().to_string());
                out.push(b'\n');
            }
            for &(name, len) in extra_references {
                out.push_str("@SQ\tSN:");
                out.push_str(&transformed_sam_reference_name(
                    name,
                    options.chromosome_name_transform,
                ));
                out.push_str("\tLN:");
                out.push_str(&len.to_string());
                out.push(b'\n');
            }
        }
        if let Some(id) = options.sam_rg_id.as_deref() {
            out.push_str("@RG\tID:");
            out.push_str(id);
            for field in &options.sam_rg_fields {
                out.push(b'\t');
                out.push_str(field);
            }
            out.push(b'\n');
        }
        out.push_str("@PG\tID:hisat2\tPN:hisat2\tVN:");
        out.push_str(HISAT2_VERSION);
        out.push_str("\tCL:\"");
        out.push_str(&args.join(" "));
        out.push_str("\"\n");
    }
    sam_bytes_to_string(out)
}

pub fn render_empty_seed_summary_record_group(out: &mut Vec<u8>, pair: &NormalizedPair) {
    append_empty_seed_summary(out, &pair.mate1);
    if let Some(mate2) = pair.mate2.as_ref() {
        append_empty_seed_summary(out, mate2);
    }
}

fn append_empty_seed_summary(out: &mut Vec<u8>, read: &NormalizedRead) {
    let name = read.name.as_bytes();
    let name_len = name
        .iter()
        .position(|byte| matches!(*byte, 0 | b' ' | b'\t'))
        .unwrap_or(name.len());
    out.push_bytes(&name[..name_len]);
    out.push_str("\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\n");
}

#[cfg(test)]
pub(crate) fn render_unmapped_sam_output(
    args: &[String],
    index: &IndexInfo,
    read: &NormalizedRead,
) -> Result<String, SamOutputError> {
    let mut out = Vec::new();
    render_header(&mut out, args, index, &[])?;
    render_unmapped_record(&mut out, read, None, true, &SamOutputConfig::default());
    sam_bytes_to_string(out)
}

#[cfg(test)]
pub(crate) fn render_supported_ordered_sam_output(
    options: &AlignOptions,
    args: &[String],
    index: &IndexInfo,
    normalized: &NormalizedInput,
    _full_reports: &[SeedFullReportResult],
    projections: &[SelectedSamProjectionResult],
) -> Result<Option<(String, String)>, SamOutputError> {
    render_supported_ordered_sam_output_with_extra_references(
        options,
        args,
        index,
        normalized,
        &[],
        _full_reports,
        projections,
        &[],
    )
}

#[cfg(test)]
pub(crate) fn render_supported_ordered_sam_output_with_no_unal(
    options: &AlignOptions,
    args: &[String],
    index: &IndexInfo,
    normalized: &NormalizedInput,
    full_reports: &[SeedFullReportResult],
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
) -> Result<Option<(String, String)>, SamOutputError> {
    render_supported_ordered_sam_output_with_extra_references_and_no_unal(
        options,
        args,
        index,
        normalized,
        &[],
        full_reports,
        projections,
        &[],
        no_unal,
    )
}

#[cfg(test)]
fn render_supported_ordered_sam_output_with_extra_references(
    options: &AlignOptions,
    args: &[String],
    index: &IndexInfo,
    normalized: &NormalizedInput,
    setups: &[AlignmentSetup],
    _full_reports: &[SeedFullReportResult],
    projections: &[SelectedSamProjectionResult],
    extra_references: &[(&str, usize)],
) -> Result<Option<(String, String)>, SamOutputError> {
    render_supported_ordered_sam_output_with_extra_references_and_no_unal(
        options,
        args,
        index,
        normalized,
        setups,
        _full_reports,
        projections,
        extra_references,
        false,
    )
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SamReportingCounts {
    unpaired_reads: usize,
    unpaired_aligned_exactly_one: usize,
    unpaired_aligned_more_than_one: usize,
    pairs: usize,
    concordant_exactly_one: usize,
    concordant_more_than_one: usize,
    discordant_one: usize,
    unpaired_mates_exactly_one: usize,
    unpaired_mates_more_than_one: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamReportingMetrics {
    counts: SamReportingCounts,
    perf_counts: PerfReportingCounts,
    report_discordant: bool,
    report_mixed: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerfReportingCounts {
    pub nread: u64,
    pub npaired: u64,
    pub nunpaired: u64,
    pub nconcord_uni: u64,
    pub nconcord_uni1: u64,
    pub nconcord_uni2: u64,
    pub nconcord_rep: u64,
    pub nconcord_0: u64,
    pub ndiscord: u64,
    pub nunp_0_uni: u64,
    pub nunp_0_uni1: u64,
    pub nunp_0_uni2: u64,
    pub nunp_0_rep: u64,
    pub nunp_0_0: u64,
    pub nunp_rep_uni: u64,
    pub nunp_rep_uni1: u64,
    pub nunp_rep_uni2: u64,
    pub nunp_rep_rep: u64,
    pub nunp_rep_0: u64,
    pub nunp_uni: u64,
    pub nunp_uni1: u64,
    pub nunp_uni2: u64,
    pub nunp_rep: u64,
    pub nunp_0: u64,
    pub sum_best1: u64,
    pub sum_best2: u64,
    pub sum_best: u64,
}

impl SamReportingMetrics {
    pub fn perf_reporting_counts(&self) -> PerfReportingCounts {
        self.perf_counts
    }

    pub fn take_reset(&mut self) -> Self {
        Self {
            counts: std::mem::take(&mut self.counts),
            perf_counts: std::mem::take(&mut self.perf_counts),
            report_discordant: self.report_discordant,
            report_mixed: self.report_mixed,
        }
    }

    pub fn unpaired() -> Self {
        Self {
            counts: SamReportingCounts::default(),
            perf_counts: PerfReportingCounts::default(),
            report_discordant: false,
            report_mixed: false,
        }
    }

    pub fn paired(options: &AlignOptions) -> Self {
        Self {
            counts: SamReportingCounts::default(),
            perf_counts: PerfReportingCounts::default(),
            report_discordant: options.report_discordant,
            report_mixed: options.report_mixed,
        }
    }

    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.counts.unpaired_reads += other.counts.unpaired_reads;
        self.counts.unpaired_aligned_exactly_one += other.counts.unpaired_aligned_exactly_one;
        self.counts.unpaired_aligned_more_than_one += other.counts.unpaired_aligned_more_than_one;
        self.counts.pairs += other.counts.pairs;
        self.counts.concordant_exactly_one += other.counts.concordant_exactly_one;
        self.counts.concordant_more_than_one += other.counts.concordant_more_than_one;
        self.counts.discordant_one += other.counts.discordant_one;
        self.counts.unpaired_mates_exactly_one += other.counts.unpaired_mates_exactly_one;
        self.counts.unpaired_mates_more_than_one += other.counts.unpaired_mates_more_than_one;
        self.perf_counts.merge_from(other.perf_counts);
    }

    pub fn completed_read_groups(&self) -> usize {
        self.counts.pairs + self.counts.unpaired_reads
    }

    pub fn render_summary(&self) -> String {
        render_reporting_summary_with_counts(self.counts, self.report_discordant, self.report_mixed)
    }

    pub fn render_summary_with_style(&self, new_summary: bool) -> String {
        if !new_summary {
            return self.render_summary();
        }
        render_new_reporting_summary_with_counts(self.counts)
    }

    pub fn render_summary_with_style_and_hadoop(
        &self,
        new_summary: bool,
        hadoop_output: bool,
    ) -> String {
        let summary = self.render_summary_with_style(new_summary);
        if !hadoop_output {
            return summary;
        }

        let mut rendered = format!(
            "reporter:counter:HISAT2,Reads processed,{}\n",
            self.completed_read_groups()
        );
        if new_summary || self.counts.unpaired_reads == 0 {
            rendered.push_str(&summary);
            return rendered;
        }

        let marker = format!(
            "    {} (",
            self.counts.unpaired_reads
                - self.counts.unpaired_aligned_exactly_one
                - self.counts.unpaired_aligned_more_than_one
        );
        if let Some(offset) = summary.find(&marker) {
            let line_end = summary[offset..]
                .find('\n')
                .map_or(summary.len(), |relative| offset + relative + 1);
            rendered.push_str(&summary[..line_end]);
            rendered.push_str(&format!(
                "reporter:counter:HISAT 2,Unpaired reads with 0 alignments,{}\n",
                self.counts.unpaired_reads
            ));
            rendered.push_str(&summary[line_end..]);
        } else {
            rendered.push_str(&summary);
        }
        rendered
    }

    pub fn record_runtime_finish(
        &mut self,
        pair: &NormalizedPair,
        report: RuntimeReportingReport,
    ) -> Result<(), SamOutputError> {
        let inconsistent = |reason| SamOutputError::InconsistentSelectedProjection {
            rdid: pair.rdid,
            reason,
        };
        if pair.mate2.is_none() {
            if report.nconcord != 0
                || report.ndiscord != 0
                || report.nunpair2 != 0
                || report.pair_max
                || report.unpair2_max
                || report.selected2 != 0
            {
                return Err(inconsistent(
                    "unpaired runtime finish report contains paired or mate-2 state",
                ));
            }
            if report.nunpair1 > 0 && report.selected1 == 0 {
                return Err(inconsistent(
                    "unpaired runtime finish report selected no reported alignment",
                ));
            }

            self.perf_counts.nread += 1;
            self.perf_counts.nunpaired += 1;
            self.counts.unpaired_reads += 1;
            if report.unpair1_max {
                self.perf_counts.nunp_rep += 1;
                self.counts.unpaired_aligned_more_than_one += 1;
            } else if report.nunpair1 > 0 {
                self.perf_counts.nunp_uni += 1;
                if report.selected1 == 1 {
                    self.perf_counts.nunp_uni1 += 1;
                    self.counts.unpaired_aligned_exactly_one += 1;
                } else {
                    self.perf_counts.nunp_uni2 += 1;
                    self.counts.unpaired_aligned_more_than_one += 1;
                }
            } else {
                self.perf_counts.nunp_0 += 1;
            }
        } else {
            if report.nconcord > 0 {
                if report.selected1 == 0 {
                    return Err(inconsistent(
                        "concordant runtime finish report selected no paired alignment",
                    ));
                }
                self.perf_counts.nread += 1;
                self.perf_counts.npaired += 1;
                if report.pair_max || report.selected1 > 1 {
                    self.counts.concordant_more_than_one += 1;
                } else {
                    self.counts.concordant_exactly_one += 1;
                }
                if report.pair_max {
                    self.perf_counts.nconcord_rep += 1;
                } else {
                    self.perf_counts.nconcord_uni += 1;
                    if report.selected1 == 1 {
                        self.perf_counts.nconcord_uni1 += 1;
                    } else {
                        self.perf_counts.nconcord_uni2 += 1;
                    }
                }
            } else if report.ndiscord > 0 {
                if report.ndiscord != 1 || report.pair_max || report.selected1 != 1 {
                    return Err(inconsistent(
                        "discordant runtime finish report contains incompatible selection state",
                    ));
                }
                self.perf_counts.nread += 1;
                self.perf_counts.npaired += 1;
                self.perf_counts.nconcord_0 += 1;
                self.perf_counts.ndiscord += 1;
                self.counts.discordant_one += 1;
            } else {
                for (reported, selected) in [
                    (report.nunpair1, report.selected1),
                    (report.nunpair2, report.selected2),
                ] {
                    if reported > 0 && selected == 0 {
                        return Err(inconsistent(
                            "runtime finish report selected no reported unpaired alignment",
                        ));
                    }
                }
                self.perf_counts.nread += 1;
                self.perf_counts.npaired += 1;
                self.perf_counts.nconcord_0 += 1;
                for (reported, selected, maxed) in [
                    (report.nunpair1, report.selected1, report.unpair1_max),
                    (report.nunpair2, report.selected2, report.unpair2_max),
                ] {
                    if maxed {
                        self.perf_counts.nunp_0_rep += 1;
                        self.counts.unpaired_mates_more_than_one += 1;
                    } else if reported > 0 {
                        self.perf_counts.nunp_0_uni += 1;
                        if selected == 1 {
                            self.perf_counts.nunp_0_uni1 += 1;
                            self.counts.unpaired_mates_exactly_one += 1;
                        } else {
                            self.perf_counts.nunp_0_uni2 += 1;
                            self.counts.unpaired_mates_more_than_one += 1;
                        }
                    } else {
                        self.perf_counts.nunp_0_0 += 1;
                    }
                }
            }
            self.counts.pairs += 1;
        }
        Ok(())
    }
}

impl PerfReportingCounts {
    fn merge_from(&mut self, other: Self) {
        macro_rules! merge_fields {
            ($($field:ident),+ $(,)?) => {
                $(self.$field = self.$field.wrapping_add(other.$field);)+
            };
        }
        merge_fields!(
            nread,
            npaired,
            nunpaired,
            nconcord_uni,
            nconcord_uni1,
            nconcord_uni2,
            nconcord_rep,
            nconcord_0,
            ndiscord,
            nunp_0_uni,
            nunp_0_uni1,
            nunp_0_uni2,
            nunp_0_rep,
            nunp_0_0,
            nunp_rep_uni,
            nunp_rep_uni1,
            nunp_rep_uni2,
            nunp_rep_rep,
            nunp_rep_0,
            nunp_uni,
            nunp_uni1,
            nunp_uni2,
            nunp_rep,
            nunp_0,
            sum_best1,
            sum_best2,
            sum_best,
        );
    }
}

#[cfg(test)]
fn test_projection_reporting_report(
    pair: &NormalizedPair,
    projections: &[SelectedSamProjectionResult],
) -> RuntimeReportingReport {
    let has_selected = projections
        .iter()
        .any(|projection| projection.occurrence_key == pair.occurrence_key);
    RuntimeReportingReport {
        nconcord: 0,
        ndiscord: 0,
        nunpair1: 0,
        nunpair2: 0,
        nunpair_repeat1: 0,
        nunpair_repeat2: 0,
        pair_max: false,
        unpair1_max: false,
        unpair2_max: false,
        selected1: usize::from(has_selected),
        selected2: 0,
    }
}

#[cfg(test)]
fn render_supported_sam_record_group(
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    metrics: &mut SamReportingMetrics,
) -> Result<Vec<u8>, SamOutputError> {
    render_supported_sam_record_group_with_qname_policy(
        pair,
        setup,
        projections,
        no_unal,
        true,
        metrics,
    )
}

#[cfg(test)]
fn render_supported_sam_record_group_with_qname_policy(
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    sam_trunc_qname: bool,
    metrics: &mut SamReportingMetrics,
) -> Result<Vec<u8>, SamOutputError> {
    let mut record_group = Vec::new();
    let reporting_report = test_projection_reporting_report(pair, projections);
    render_supported_sam_record_group_into_with_qname_policy(
        &mut record_group,
        pair,
        setup,
        reporting_report,
        projections,
        no_unal,
        sam_trunc_qname,
        metrics,
    )?;
    Ok(record_group)
}

#[cfg(test)]
fn render_supported_sam_record_group_into(
    record_group: &mut Vec<u8>,
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    metrics: &mut SamReportingMetrics,
) -> Result<(), SamOutputError> {
    let reporting_report = test_projection_reporting_report(pair, projections);
    render_supported_sam_record_group_into_with_qname_policy(
        record_group,
        pair,
        setup,
        reporting_report,
        projections,
        no_unal,
        true,
        metrics,
    )
}

#[cfg(test)]
fn render_supported_sam_record_group_into_with_qname_policy(
    record_group: &mut Vec<u8>,
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    reporting_report: RuntimeReportingReport,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    sam_trunc_qname: bool,
    metrics: &mut SamReportingMetrics,
) -> Result<(), SamOutputError> {
    render_supported_sam_record_group_into_with_event_hook_and_qname_policy(
        record_group,
        pair,
        setup,
        reporting_report,
        projections,
        no_unal,
        sam_trunc_qname,
        metrics,
        |_| {},
    )
}

#[cfg(test)]
fn render_supported_sam_record_group_into_with_event_hook<F>(
    record_group: &mut Vec<u8>,
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    metrics: &mut SamReportingMetrics,
    event_appended: F,
) -> Result<(), SamOutputError>
where
    F: FnMut(RuntimeReportEventId),
{
    let reporting_report = test_projection_reporting_report(pair, projections);
    render_supported_sam_record_group_into_with_event_hook_and_qname_policy(
        record_group,
        pair,
        setup,
        reporting_report,
        projections,
        no_unal,
        true,
        metrics,
        event_appended,
    )
}

pub(crate) fn render_supported_sam_record_group_into_with_event_hook_and_qname_policy<F>(
    record_group: &mut Vec<u8>,
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    reporting_report: RuntimeReportingReport,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    sam_trunc_qname: bool,
    metrics: &mut SamReportingMetrics,
    event_appended: F,
) -> Result<(), SamOutputError>
where
    F: FnMut(RuntimeReportEventId),
{
    render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy(
        record_group,
        pair,
        setup,
        reporting_report,
        projections,
        no_unal,
        sam_trunc_qname,
        &SamOutputConfig::default(),
        metrics,
        event_appended,
    )
}

pub(crate) fn render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy<
    F,
>(
    record_group: &mut Vec<u8>,
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    reporting_report: RuntimeReportingReport,
    projections: &[SelectedSamProjectionResult],
    no_unal: bool,
    sam_trunc_qname: bool,
    output_config: &SamOutputConfig,
    metrics: &mut SamReportingMetrics,
    mut event_appended: F,
) -> Result<(), SamOutputError>
where
    F: FnMut(RuntimeReportEventId),
{
    let record_group_start = record_group.len();
    let authoritative_selection_empty =
        reporting_report.selected1 == 0 && reporting_report.selected2 == 0;
    if pair.mate2.is_none() {
        let selected_projections = SelectedProjectionGroup::new(projections, pair.occurrence_key);
        if selected_projections
            .iter()
            .any(|projection| projection.mate != 1)
        {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: pair.rdid,
                reason: "unpaired projection has an invalid mate number",
            });
        }
        if selected_projections
            .iter()
            .any(|projection| projection.paired)
        {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: pair.rdid,
                reason: "unpaired projection is marked paired",
            });
        }
        if selected_projections
            .iter()
            .any(|projection| projection.yt != "UU")
        {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: pair.rdid,
                reason: "invalid unpaired projection classification",
            });
        }
        if selected_projections.first().is_some_and(|first| {
            selected_projections
                .iter()
                .any(|projection| projection.qname != first.qname)
        }) {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: pair.rdid,
                reason: "unpaired projections have different query names",
            });
        }
        if selected_projections.is_empty() != authoritative_selection_empty {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: pair.rdid,
                reason: "unpaired projections disagree with the runtime finish selection",
            });
        }

        if authoritative_selection_empty {
            if !no_unal {
                render_unmapped_record(
                    record_group,
                    &pair.mate1,
                    setup.map(|setup| &setup.mate1),
                    sam_trunc_qname,
                    output_config,
                );
            }
        } else {
            for projection in selected_projections.iter() {
                render_alignment_record_with_config(record_group, projection, output_config);
                if let Some(event_id) = projection.runtime_event_id {
                    event_appended(event_id);
                }
            }
            match selected_projections.len() {
                1 => metrics.counts.unpaired_aligned_exactly_one += 1,
                _ => metrics.counts.unpaired_aligned_more_than_one += 1,
            }
        }
        metrics.counts.unpaired_reads += 1;
    } else {
        let Some(mate2) = pair.mate2.as_ref() else {
            unreachable!("paired branch requires mate 2");
        };

        let selected_projections = SelectedProjectionGroup::new(projections, pair.occurrence_key);
        if selected_projections.is_empty() != authoritative_selection_empty {
            return Err(SamOutputError::InconsistentSelectedProjection {
                rdid: pair.rdid,
                reason: "paired projections disagree with the runtime finish selection",
            });
        }
        if authoritative_selection_empty {
            if !no_unal {
                render_paired_unmapped_records(
                    record_group,
                    pair,
                    setup,
                    sam_trunc_qname,
                    output_config,
                );
            }
        } else {
            let kind = render_selected_paired_projections(
                record_group,
                pair,
                mate2,
                setup,
                &selected_projections,
                no_unal,
                sam_trunc_qname,
                output_config,
                &mut event_appended,
            )?;
            count_selected_paired_projection(
                kind,
                &mut metrics.counts.concordant_exactly_one,
                &mut metrics.counts.concordant_more_than_one,
                &mut metrics.counts.discordant_one,
                &mut metrics.counts.unpaired_mates_exactly_one,
                &mut metrics.counts.unpaired_mates_more_than_one,
            );
        }
        metrics.counts.pairs += 1;
    }
    if let Some(id) = output_config.read_group_tag.as_deref() {
        let tag = format!("\tRG:Z:{id}");
        let mut insertions = Vec::new();
        let mut line_start = record_group_start;
        while let Some(relative_end) = record_group[line_start..]
            .iter()
            .position(|byte| *byte == b'\n')
        {
            let line_end = line_start + relative_end;
            let insertion = record_group[line_start..line_end]
                .windows(b"\tNH:i:".len())
                .position(|bytes| bytes == b"\tNH:i:")
                .map_or(line_end, |offset| line_start + offset);
            insertions.push(insertion);
            line_start = line_end + 1;
        }
        for insertion in insertions.into_iter().rev() {
            record_group.splice(insertion..insertion, tag.bytes());
        }
    }
    if output_config.read_passthrough {
        append_read_passthrough_records(
            record_group,
            record_group_start,
            pair,
            output_config.pattern_source_format,
        );
    }
    Ok(())
}

fn append_read_passthrough_records(
    record_group: &mut Vec<u8>,
    record_group_start: usize,
    pair: &NormalizedPair,
    format: PatternSourceFormat,
) {
    let sam = record_group[record_group_start..].to_vec();
    record_group.truncate(record_group_start);
    for line in sam.split_inclusive(|byte| *byte == b'\n') {
        if line.is_empty() {
            continue;
        }
        record_group.extend_from_slice(line);
        if line.first() == Some(&b'@') {
            continue;
        }
        let flag = line
            .split(|byte| *byte == b'\t')
            .nth(1)
            .and_then(|value| std::str::from_utf8(value).ok())
            .and_then(|value| value.parse::<u16>().ok())
            .unwrap_or(0);
        let read = if flag & 128 != 0 {
            pair.mate2.as_ref().unwrap_or(&pair.mate1)
        } else {
            &pair.mate1
        };
        append_percent_escaped_original_read(record_group, read, format);
        record_group.push(b'\n');
    }
}

fn append_percent_escaped_original_read(
    out: &mut Vec<u8>,
    read: &NormalizedRead,
    format: PatternSourceFormat,
) {
    let mut synthesized = Vec::new();
    let original = if read.qualities.original_record().is_empty() {
        match format {
            PatternSourceFormat::Fasta | PatternSourceFormat::FastaContinuous => {
                synthesized.push(b'>');
                synthesized.extend_from_slice(read.name.as_bytes());
                synthesized.push(b'\n');
                synthesized.extend_from_slice(read.sequence.as_bytes());
                synthesized.push(b'\n');
            }
            PatternSourceFormat::Raw | PatternSourceFormat::CommandLine => {
                synthesized.extend_from_slice(read.sequence.as_bytes());
                synthesized.push(b'\n');
            }
            PatternSourceFormat::Fastq => {
                synthesized.push(b'@');
                synthesized.extend_from_slice(read.name.as_bytes());
                synthesized.push(b'\n');
                synthesized.extend_from_slice(read.sequence.as_bytes());
                synthesized.extend_from_slice(b"\n+\n");
                synthesized.extend_from_slice(read.qualities.as_bytes());
                synthesized.push(b'\n');
            }
            PatternSourceFormat::Qseq
            | PatternSourceFormat::TabMate5
            | PatternSourceFormat::TabMate6 => {
                synthesized.extend_from_slice(read.sequence.as_bytes());
                synthesized.push(b'\n');
            }
        }
        synthesized.as_slice()
    } else {
        read.qualities.original_record()
    };
    for &byte in original {
        if byte == b'%' || byte == b'\n' || byte == b'\r' {
            out.extend_from_slice(format!("%{byte:02X}").as_bytes());
        } else {
            out.push(byte);
        }
    }
}

#[cfg(test)]
fn render_supported_ordered_sam_output_with_extra_references_and_no_unal(
    options: &AlignOptions,
    args: &[String],
    index: &IndexInfo,
    normalized: &NormalizedInput,
    setups: &[AlignmentSetup],
    _full_reports: &[SeedFullReportResult],
    projections: &[SelectedSamProjectionResult],
    extra_references: &[(&str, usize)],
    no_unal: bool,
) -> Result<Option<(String, String)>, SamOutputError> {
    if !normalized
        .pairs
        .iter()
        .any(|pair| is_reportable_pair(options, pair))
    {
        let mut out = Vec::new();
        render_header(&mut out, args, index, extra_references)?;
        let summary = "0 reads\n0.00% overall alignment rate\n".to_string();
        return Ok(Some((sam_bytes_to_string(out)?, summary)));
    }
    if normalized
        .pairs
        .iter()
        .filter(|pair| is_reportable_pair(options, pair))
        .all(|pair| pair.mate2.is_some())
    {
        return render_supported_paired_ordered_output(
            options,
            args,
            index,
            normalized,
            setups,
            projections,
            extra_references,
            no_unal,
        )
        .map(Some);
    }
    let mut out = Vec::new();
    render_header(&mut out, args, index, extra_references)?;
    let mut output_queue = sam_output_queue(options);
    let mut metrics = SamReportingMetrics::paired(options);
    for pair in normalized
        .pairs
        .iter()
        .filter(|pair| is_reportable_pair(options, pair))
    {
        let mut mark = OutputQueueMark::new(&mut output_queue, pair.rdid, SAM_OUTPUT_THREAD_ID);
        let record_group = render_supported_sam_record_group_with_qname_policy(
            pair,
            alignment_setup_by_occurrence_key(setups, pair.occurrence_key),
            projections,
            no_unal,
            true,
            &mut metrics,
        )?;
        mark.record_group().extend_from_slice(&record_group);
        mark.finish();
    }
    append_output_queue(&mut out, &mut output_queue);
    let summary = metrics.render_summary();
    Ok(Some((sam_bytes_to_string(out)?, summary)))
}

#[cfg(test)]
fn sam_output_queue(options: &AlignOptions) -> OutputQueue {
    OutputQueue::new(output_reordering_enabled(options), 0)
}

#[cfg(test)]
fn output_reordering_enabled(options: &AlignOptions) -> bool {
    options.reorder && options.threads > 1
}

#[cfg(test)]
fn append_output_queue(out: &mut Vec<u8>, output_queue: &mut OutputQueue) {
    output_queue.flush(true);
    debug_assert_eq!(output_queue.num_started(), output_queue.num_finished());
    debug_assert_eq!(output_queue.num_started(), output_queue.num_flushed());
    out.extend_from_slice(output_queue.output());
}

pub fn render_unpaired_single_read_summary(reads: usize, aligned: usize) -> String {
    render_unpaired_summary(reads, aligned, 0)
}

fn render_unpaired_summary(
    reads: usize,
    aligned_exactly_one: usize,
    aligned_more_than_one: usize,
) -> String {
    render_reporting_summary_with_counts(
        SamReportingCounts {
            unpaired_reads: reads,
            unpaired_aligned_exactly_one: aligned_exactly_one,
            unpaired_aligned_more_than_one: aligned_more_than_one,
            ..SamReportingCounts::default()
        },
        false,
        false,
    )
}

fn render_new_unpaired_summary(
    reads: usize,
    aligned_exactly_one: usize,
    aligned_more_than_one: usize,
) -> String {
    render_new_reporting_summary_with_counts(SamReportingCounts {
        unpaired_reads: reads,
        unpaired_aligned_exactly_one: aligned_exactly_one,
        unpaired_aligned_more_than_one: aligned_more_than_one,
        ..SamReportingCounts::default()
    })
}

pub fn render_paired_no_hit_summary(pairs: usize) -> String {
    render_paired_summary(pairs, 0, 0)
}

pub fn render_paired_concordant_exactly_one_summary(pairs: usize) -> String {
    render_paired_summary(pairs, pairs, 0)
}

pub fn render_paired_discordant_exactly_one_summary(pairs: usize) -> String {
    render_paired_summary(pairs, 0, pairs)
}

pub fn render_paired_summary(
    pairs: usize,
    concordant_exactly_one: usize,
    discordant_one: usize,
) -> String {
    render_paired_summary_with_unpaired_mates(pairs, concordant_exactly_one, discordant_one, 0)
}

fn render_paired_summary_with_unpaired_mates(
    pairs: usize,
    concordant_exactly_one: usize,
    discordant_one: usize,
    unpaired_mates_exactly_one: usize,
) -> String {
    render_paired_summary_with_counts(
        pairs,
        concordant_exactly_one,
        0,
        discordant_one,
        unpaired_mates_exactly_one,
        0,
        true,
        true,
    )
}

fn render_paired_summary_with_counts(
    pairs: usize,
    concordant_exactly_one: usize,
    concordant_more_than_one: usize,
    discordant_one: usize,
    unpaired_mates_exactly_one: usize,
    unpaired_mates_more_than_one: usize,
    report_discordant: bool,
    report_mixed: bool,
) -> String {
    render_reporting_summary_with_counts(
        SamReportingCounts {
            pairs,
            concordant_exactly_one,
            concordant_more_than_one,
            discordant_one,
            unpaired_mates_exactly_one,
            unpaired_mates_more_than_one,
            ..SamReportingCounts::default()
        },
        report_discordant,
        report_mixed,
    )
}

fn render_new_paired_summary(
    pairs: usize,
    concordant_exactly_one: usize,
    concordant_more_than_one: usize,
    discordant_one: usize,
    unpaired_mates_exactly_one: usize,
    unpaired_mates_more_than_one: usize,
) -> String {
    render_new_reporting_summary_with_counts(SamReportingCounts {
        pairs,
        concordant_exactly_one,
        concordant_more_than_one,
        discordant_one,
        unpaired_mates_exactly_one,
        unpaired_mates_more_than_one,
        ..SamReportingCounts::default()
    })
}

fn render_reporting_summary_with_counts(
    counts: SamReportingCounts,
    report_discordant: bool,
    report_mixed: bool,
) -> String {
    let total_read_groups = counts.pairs + counts.unpaired_reads;
    if total_read_groups == 0 {
        return "0 reads\n0.00% overall alignment rate\n".to_string();
    }

    let concordant_zero = counts
        .pairs
        .saturating_sub(counts.concordant_exactly_one + counts.concordant_more_than_one);
    let zero_concordant_or_discordant = concordant_zero.saturating_sub(counts.discordant_one);
    let unpaired_mates = zero_concordant_or_discordant * 2;
    let unaligned_mates = unpaired_mates
        .saturating_sub(counts.unpaired_mates_exactly_one + counts.unpaired_mates_more_than_one);
    let unpaired_unaligned = counts.unpaired_reads.saturating_sub(
        counts.unpaired_aligned_exactly_one + counts.unpaired_aligned_more_than_one,
    );
    let total_alignment_candidates = counts.pairs * 2 + counts.unpaired_reads;
    let total_aligned = (counts.concordant_exactly_one + counts.concordant_more_than_one) * 2
        + counts.discordant_one * 2
        + counts.unpaired_mates_exactly_one
        + counts.unpaired_mates_more_than_one
        + counts.unpaired_aligned_exactly_one
        + counts.unpaired_aligned_more_than_one;

    let mut summary = format!("{total_read_groups} reads; of these:\n");
    if counts.pairs > 0 {
        summary.push_str(&format!(
            "  {} ({:.2}%) were paired; of these:\n    {concordant_zero} ({:.2}%) aligned concordantly 0 times\n    {} ({:.2}%) aligned concordantly exactly 1 time\n    {} ({:.2}%) aligned concordantly >1 times\n",
            counts.pairs,
            pct(counts.pairs, total_read_groups),
            pct(concordant_zero, counts.pairs),
            counts.concordant_exactly_one,
            pct(counts.concordant_exactly_one, counts.pairs),
            counts.concordant_more_than_one,
            pct(counts.concordant_more_than_one, counts.pairs),
        ));
        if report_discordant {
            summary.push_str(&format!(
                "    ----\n    {concordant_zero} pairs aligned concordantly 0 times; of these:\n      {} ({:.2}%) aligned discordantly 1 time\n",
                counts.discordant_one,
                pct(counts.discordant_one, concordant_zero),
            ));
        }
        if report_mixed {
            summary.push_str(&format!(
                "    ----\n    {zero_concordant_or_discordant} pairs aligned 0 times concordantly or discordantly; of these:\n      {unpaired_mates} mates make up the pairs; of these:\n        {unaligned_mates} ({:.2}%) aligned 0 times\n        {} ({:.2}%) aligned exactly 1 time\n        {} ({:.2}%) aligned >1 times\n",
                pct(unaligned_mates, unpaired_mates),
                counts.unpaired_mates_exactly_one,
                pct(counts.unpaired_mates_exactly_one, unpaired_mates),
                counts.unpaired_mates_more_than_one,
                pct(counts.unpaired_mates_more_than_one, unpaired_mates),
            ));
        }
    }
    if counts.unpaired_reads > 0 {
        summary.push_str(&format!(
            "  {} ({:.2}%) were unpaired; of these:\n    {unpaired_unaligned} ({:.2}%) aligned 0 times\n    {} ({:.2}%) aligned exactly 1 time\n    {} ({:.2}%) aligned >1 times\n",
            counts.unpaired_reads,
            pct(counts.unpaired_reads, total_read_groups),
            pct(unpaired_unaligned, counts.unpaired_reads),
            counts.unpaired_aligned_exactly_one,
            pct(
                counts.unpaired_aligned_exactly_one,
                counts.unpaired_reads
            ),
            counts.unpaired_aligned_more_than_one,
            pct(
                counts.unpaired_aligned_more_than_one,
                counts.unpaired_reads
            ),
        ));
    }
    summary.push_str(&format!(
        "{:.2}% overall alignment rate\n",
        pct(total_aligned, total_alignment_candidates)
    ));
    summary
}

fn render_new_reporting_summary_with_counts(counts: SamReportingCounts) -> String {
    let total_alignment_candidates = counts.pairs * 2 + counts.unpaired_reads;
    let total_aligned = (counts.concordant_exactly_one + counts.concordant_more_than_one) * 2
        + counts.discordant_one * 2
        + counts.unpaired_mates_exactly_one
        + counts.unpaired_mates_more_than_one
        + counts.unpaired_aligned_exactly_one
        + counts.unpaired_aligned_more_than_one;

    if counts.pairs > 0 {
        let concordant_zero =
            counts.pairs - counts.concordant_exactly_one - counts.concordant_more_than_one;
        let zero_concordant_or_discordant = concordant_zero - counts.discordant_one;
        let unpaired_mates = zero_concordant_or_discordant * 2;
        let unaligned_mates = unpaired_mates
            - counts.unpaired_mates_exactly_one
            - counts.unpaired_mates_more_than_one;
        format!(
            "HISAT2 summary stats:\n\tTotal pairs: {}\n\t\tAligned concordantly or discordantly 0 time: {zero_concordant_or_discordant} ({:.2}%)\n\t\tAligned concordantly 1 time: {} ({:.2}%)\n\t\tAligned concordantly >1 times: {} ({:.2}%)\n\t\tAligned discordantly 1 time: {} ({:.2}%)\n\tTotal unpaired reads: {unpaired_mates}\n\t\tAligned 0 time: {unaligned_mates} ({:.2}%)\n\t\tAligned 1 time: {} ({:.2}%)\n\t\tAligned >1 times: {} ({:.2}%)\n\tOverall alignment rate: {:.2}%\n",
            counts.pairs,
            pct(zero_concordant_or_discordant, counts.pairs),
            counts.concordant_exactly_one,
            pct(counts.concordant_exactly_one, counts.pairs),
            counts.concordant_more_than_one,
            pct(counts.concordant_more_than_one, counts.pairs),
            counts.discordant_one,
            pct(counts.discordant_one, counts.pairs),
            pct(unaligned_mates, unpaired_mates),
            counts.unpaired_mates_exactly_one,
            pct(counts.unpaired_mates_exactly_one, unpaired_mates),
            counts.unpaired_mates_more_than_one,
            pct(counts.unpaired_mates_more_than_one, unpaired_mates),
            pct(total_aligned, total_alignment_candidates),
        )
    } else {
        let unaligned = counts.unpaired_reads
            - counts.unpaired_aligned_exactly_one
            - counts.unpaired_aligned_more_than_one;
        format!(
            "HISAT2 summary stats:\n\tTotal reads: {}\n\t\tAligned 0 time: {unaligned} ({:.2}%)\n\t\tAligned 1 time: {} ({:.2}%)\n\t\tAligned >1 times: {} ({:.2}%)\n\tOverall alignment rate: {:.2}%\n",
            counts.unpaired_reads,
            pct(unaligned, counts.unpaired_reads),
            counts.unpaired_aligned_exactly_one,
            pct(counts.unpaired_aligned_exactly_one, counts.unpaired_reads),
            counts.unpaired_aligned_more_than_one,
            pct(counts.unpaired_aligned_more_than_one, counts.unpaired_reads),
            pct(total_aligned, total_alignment_candidates),
        )
    }
}

fn pct(count: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (count as f64) * 100.0 / (total as f64)
    }
}

fn ref_len<I: IndexWord>(index: &IndexInfo<I>, ref_id: usize) -> Result<I, SamOutputError> {
    index
        .ftab
        .as_ref()
        .and_then(|ftab| ftab.plen.get(ref_id))
        .copied()
        .ok_or(SamOutputError::MissingReferenceLength { ref_id })
}

fn render_header<I: IndexWord>(
    out: &mut Vec<u8>,
    args: &[String],
    index: &IndexInfo<I>,
    extra_references: &[(&str, usize)],
) -> Result<(), SamOutputError> {
    out.push_str("@HD\tVN:1.0\tSO:unsorted\n");
    for (idx, name) in index.refnames.iter().enumerate() {
        let len = ref_len(index, idx)?;
        out.push_str("@SQ\tSN:");
        out.push_str(cxx_sam_reference_name(name));
        out.push_str("\tLN:");
        out.push_str(&len.into_u64().to_string());
        out.push(b'\n');
    }
    for &(name, len) in extra_references {
        out.push_str("@SQ\tSN:");
        out.push_str(cxx_sam_reference_name(name));
        out.push_str("\tLN:");
        out.push_str(&len.to_string());
        out.push(b'\n');
    }
    out.push_str("@PG\tID:hisat2\tPN:hisat2\tVN:");
    out.push_str(HISAT2_VERSION);
    out.push_str("\tCL:\"");
    out.push_str(&args.join(" "));
    out.push_str("\"\n");
    Ok(())
}

#[cfg(test)]
fn render_alignment_record(out: &mut Vec<u8>, projection: &SelectedSamProjectionResult) {
    render_alignment_record_with_config(out, projection, &SamOutputConfig::default());
}

fn render_alignment_record_with_config(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    output_config: &SamOutputConfig,
) {
    out.push_bytes(&projection.qname);
    out.push(b'\t');
    out.push_str(&projection.flag.to_string());
    out.push(b'\t');
    out.push_str(&transformed_sam_reference_name(
        &projection.rname,
        output_config.chromosome_name_transform,
    ));
    out.push(b'\t');
    out.push_str(&projection.pos.to_string());
    out.push(b'\t');
    out.push_str(&projection.mapq.to_string());
    out.push(b'\t');
    out.push_str(&projection.cigar);
    out.push(b'\t');
    if projection.rnext == "=" || projection.rnext == "*" {
        out.push_str(&projection.rnext);
    } else {
        out.push_str(&transformed_sam_reference_name(
            &projection.rnext,
            output_config.chromosome_name_transform,
        ));
    }
    out.push(b'\t');
    out.push_str(&projection.pnext.to_string());
    out.push(b'\t');
    out.push_str(&projection.tlen.to_string());
    out.push(b'\t');
    append_aligned_sequence_and_quality(out, projection, output_config);
    if projection.cigar == "*" {
        append_shown_random_seed(out, projection.show_rand_seed, projection.random_seed);
        out.push_str("\tYT:Z:");
        out.push_str(projection.yt);
        out.push(b'\n');
        return;
    }
    out.push_str("\tAS:i:");
    out.push_str(&projection.as_score.to_string());
    if projection.zs_valid {
        out.push_str("\tZS:i:");
        out.push_str(&projection.zs_score.to_string());
    }
    out.push_str("\tXN:i:");
    out.push_str(&projection.xn.to_string());
    out.push_str("\tXM:i:");
    out.push_str(&projection.xm.to_string());
    out.push_str("\tXO:i:");
    out.push_str(&projection.xo.to_string());
    out.push_str("\tXG:i:");
    out.push_str(&projection.xg.to_string());
    out.push_str("\tNM:i:");
    out.push_str(&projection.nm.to_string());
    out.push_str("\tMD:Z:");
    out.push_str(&projection.md);
    append_shown_random_seed(out, projection.show_rand_seed, projection.random_seed);
    append_mapq_score_bounds(out, projection, output_config);
    out.push_str("\tYT:Z:");
    out.push_str(projection.yt);
    append_mapq_extra_details(out, projection, output_config);
    append_per_read_metrics(out, output_config);
    append_alignment_xs(out, projection, output_config);
    out.push_str("\tNH:i:");
    out.push_str(&projection.nh.to_string());
    if let Some(zs) = projection.zs_tag.as_deref() {
        out.push_str("\tZs:Z:");
        out.push_str(zs);
    }
    out.push(b'\n');
}

#[cfg(test)]
fn render_paired_alignment_record(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    mate_score: i64,
) {
    render_paired_alignment_record_with_config(
        out,
        projection,
        mate_score,
        &SamOutputConfig::default(),
    );
}

fn render_paired_alignment_record_with_config(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    mate_score: i64,
    output_config: &SamOutputConfig,
) {
    out.push_bytes(&projection.qname);
    out.push(b'\t');
    out.push_str(&projection.flag.to_string());
    out.push(b'\t');
    out.push_str(&transformed_sam_reference_name(
        &projection.rname,
        output_config.chromosome_name_transform,
    ));
    out.push(b'\t');
    out.push_str(&projection.pos.to_string());
    out.push(b'\t');
    out.push_str(&projection.mapq.to_string());
    out.push(b'\t');
    out.push_str(&projection.cigar);
    out.push(b'\t');
    if projection.rnext == "=" || projection.rnext == "*" {
        out.push_str(&projection.rnext);
    } else {
        out.push_str(&transformed_sam_reference_name(
            &projection.rnext,
            output_config.chromosome_name_transform,
        ));
    }
    out.push(b'\t');
    out.push_str(&projection.pnext.to_string());
    out.push(b'\t');
    out.push_str(&projection.tlen.to_string());
    out.push(b'\t');
    append_aligned_sequence_and_quality(out, projection, output_config);
    out.push_str("\tAS:i:");
    out.push_str(&projection.as_score.to_string());
    if projection.zs_valid {
        out.push_str("\tZS:i:");
        out.push_str(&projection.zs_score.to_string());
    }
    out.push_str("\tXN:i:");
    out.push_str(&projection.xn.to_string());
    out.push_str("\tXM:i:");
    out.push_str(&projection.xm.to_string());
    out.push_str("\tXO:i:");
    out.push_str(&projection.xo.to_string());
    out.push_str("\tXG:i:");
    out.push_str(&projection.xg.to_string());
    out.push_str("\tNM:i:");
    out.push_str(&projection.nm.to_string());
    out.push_str("\tMD:Z:");
    out.push_str(&projection.md);
    out.push_str("\tYS:i:");
    out.push_str(&mate_score.to_string());
    append_shown_random_seed(out, projection.show_rand_seed, projection.random_seed);
    append_mapq_score_bounds(out, projection, output_config);
    out.push_str("\tYT:Z:");
    out.push_str(projection.yt);
    append_mapq_extra_details(out, projection, output_config);
    append_per_read_metrics(out, output_config);
    append_alignment_xs(out, projection, output_config);
    out.push_str("\tNH:i:");
    out.push_str(&projection.nh.to_string());
    if let Some(zs) = projection.zs_tag.as_deref() {
        out.push_str("\tZs:Z:");
        out.push_str(zs);
    }
    out.push(b'\n');
}

fn append_per_read_metrics(out: &mut Vec<u8>, output_config: &SamOutputConfig) {
    if !output_config.read_times {
        return;
    }
    let Some(metrics) = output_config.per_read_metrics.as_ref() else {
        return;
    };
    let elapsed = metrics.started_at.elapsed().as_micros();
    out.push_str("\tXT:i:");
    out.push_str(&elapsed.to_string());
    out.push_str("\tXD:i:");
    out.push_str(&metrics.extend_dps.to_string());
    out.push_str("\tXd:i:");
    out.push_str(&metrics.mate_dps.to_string());
    out.push_str("\tXU:i:");
    out.push_str(&metrics.extend_ungapped.to_string());
    out.push_str("\tXu:i:");
    out.push_str(&metrics.mate_ungapped.to_string());
    out.push_str("\tYE:i:");
    out.push_str(&metrics.dp_fail.to_string());
    out.push_str("\tYe:i:");
    out.push_str(&metrics.ungapped_fail.to_string());
    out.push_str("\tYL:i:");
    out.push_str(&metrics.dp_fail_streak.to_string());
    out.push_str("\tYl:i:");
    out.push_str(&metrics.ungapped_fail_streak.to_string());
    out.push_str("\tYU:i:");
    out.push_str(&metrics.dp_last_success.to_string());
    out.push_str("\tYu:i:");
    out.push_str(&metrics.ungapped_last_success.to_string());
    out.push_str("\tYR:i:");
    out.push_str(&metrics.redundant_seed_hits.to_string());
    out.push_str("\tZB:i:");
    out.push_str(&metrics.ftab_lookups.to_string());
    out.push_str("\tZR:Z:");
    out.push_str(&metrics.redundant_path_skip.to_string());
    out.push(b',');
    out.push_str(&metrics.redundant_path_fail.to_string());
    out.push(b',');
    out.push_str(&metrics.redundant_path_insert.to_string());
    out.push_str("\tZF:i:");
    out.push_str(&metrics.seed_fm_ops.to_string());
    out.push_str("\tZf:i:");
    out.push_str(&metrics.extend_fm_ops.to_string());
    if output_config.test_25 {
        out.push_str("\tZM:Z:");
        out.push_bytes(&metrics.fm_string);
    }
    out.push_str("\tZI:i:");
    out.push_str(&metrics.extend_iterations.to_string());
}

fn append_aligned_sequence_and_quality(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    output_config: &SamOutputConfig,
) {
    // `aln_sink.h` keys omission off `AlnFlags::isPrimary()`, represented by
    // the projection's authoritative primary state rather than the SAM bit.
    if output_config.omit_sec_seq() && !projection.primary {
        out.push_str("*\t*");
        return;
    }

    out.push_str(&projection.seq);
    out.push(b'\t');
    append_cxx_zbuf(out, projection.qual.as_bytes());
}

fn append_alignment_xs(
    out: &mut Vec<u8>,
    projection: &SelectedSamProjectionResult,
    output_config: &SamOutputConfig,
) {
    let mate = if projection.mate == 2 {
        ReadMate::Mate2
    } else {
        ReadMate::Mate1OrUnpaired
    };
    let orientation = if projection.fw {
        TranscriptAlignmentOrientation::Forward
    } else {
        TranscriptAlignmentOrientation::ReverseComplement
    };

    if let Some(xs) = xs_for_specified_strandness(output_config.rna_strandness(), mate, orientation)
    {
        out.push_str("\tXS:A:");
        out.push(xs as u8);
    } else if !projection.xs_a.is_empty() {
        out.push_str("\tXS:A:");
        out.push_str(&projection.xs_a);
    }
}

fn append_shown_random_seed(out: &mut Vec<u8>, show_rand_seed: bool, random_seed: u32) {
    if show_rand_seed {
        out.push_str("\tZS:i:");
        out.push_str(&random_seed.to_string());
    }
}

#[cfg(test)]
fn render_spliced_alignment_record(out: &mut Vec<u8>, read: &NormalizedRead) {
    out.push_bytes(sam_qname(&read.name, false, true));
    out.push_str("\t0\tchrSplice\t1\t60\t30M100N30M\t*\t0\t0\t");
    out.push_str(&read.sequence);
    out.push(b'\t');
    append_cxx_zbuf(out, read.qualities.as_bytes());
    out.push_str(
        "\tAS:i:0\tXN:i:0\tXM:i:0\tXO:i:0\tXG:i:0\tNM:i:0\tMD:Z:60\tYT:Z:UU\tXS:A:+\tNH:i:1\n",
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectedPairedProjectionKind {
    Concordant {
        alignments: usize,
    },
    Discordant,
    Unpaired {
        mate1_alignments: usize,
        mate2_alignments: usize,
    },
}

struct SelectedProjectionGroup<'a> {
    contiguous: &'a [SelectedSamProjectionResult],
    filtered: Vec<&'a SelectedSamProjectionResult>,
}

impl<'a> SelectedProjectionGroup<'a> {
    fn new(projections: &'a [SelectedSamProjectionResult], occurrence_key: OccurrenceKey) -> Self {
        if projections
            .iter()
            .all(|projection| projection.occurrence_key == occurrence_key)
        {
            Self {
                contiguous: projections,
                filtered: Vec::new(),
            }
        } else {
            Self {
                contiguous: &[],
                filtered: projections
                    .iter()
                    .filter(|projection| projection.occurrence_key == occurrence_key)
                    .collect(),
            }
        }
    }

    fn len(&self) -> usize {
        self.contiguous.len() + self.filtered.len()
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn first(&self) -> Option<&'a SelectedSamProjectionResult> {
        self.contiguous
            .first()
            .or_else(|| self.filtered.first().copied())
    }

    fn get(&self, index: usize) -> Option<&'a SelectedSamProjectionResult> {
        self.contiguous
            .get(index)
            .or_else(|| self.filtered.get(index).copied())
    }

    fn iter(&self) -> impl DoubleEndedIterator<Item = &'a SelectedSamProjectionResult> + '_ {
        self.contiguous.iter().chain(self.filtered.iter().copied())
    }
}

fn paired_unpaired_projections_follow_cxx_append_order(
    projections: &SelectedProjectionGroup<'_>,
) -> bool {
    let mate1_alignments = projections
        .iter()
        .filter(|projection| projection.mate == 1)
        .count();
    let mate2_alignments = projections.len() - mate1_alignments;
    let mut ordered = projections.iter();

    if mate1_alignments > 0
        && !ordered
            .next()
            .is_some_and(|projection| projection.mate == 1 && projection.primary)
    {
        return false;
    }
    if mate2_alignments > 0
        && !ordered
            .next()
            .is_some_and(|projection| projection.mate == 2 && projection.primary)
    {
        return false;
    }
    for _ in 1..mate1_alignments {
        if !ordered
            .next()
            .is_some_and(|projection| projection.mate == 1 && !projection.primary)
        {
            return false;
        }
    }
    for _ in 1..mate2_alignments {
        if !ordered
            .next()
            .is_some_and(|projection| projection.mate == 2 && !projection.primary)
        {
            return false;
        }
    }
    ordered.next().is_none()
}

fn render_selected_paired_projections<F>(
    out: &mut Vec<u8>,
    pair: &NormalizedPair,
    mate2: &NormalizedRead,
    setup: Option<&AlignmentSetup>,
    projections: &SelectedProjectionGroup<'_>,
    no_unal: bool,
    sam_trunc_qname: bool,
    output_config: &SamOutputConfig,
    event_appended: &mut F,
) -> Result<SelectedPairedProjectionKind, SamOutputError>
where
    F: FnMut(RuntimeReportEventId),
{
    let inconsistent = |reason| SamOutputError::InconsistentSelectedProjection {
        rdid: pair.rdid,
        reason,
    };
    if projections.is_empty() {
        return Err(inconsistent("empty paired projection group"));
    }
    if projections.iter().all(|projection| projection.yt == "UP") {
        if projections.iter().any(|projection| {
            !projection.paired
                || projection.occurrence_key != pair.occurrence_key
                || (projection.mate != 1 && projection.mate != 2)
        }) {
            return Err(inconsistent("invalid unpaired-mate projection relation"));
        }
        if projections
            .iter()
            .any(|projection| projection.qname != projections.first().unwrap().qname)
        {
            return Err(inconsistent(
                "paired projections have different query names",
            ));
        }
        if !paired_unpaired_projections_follow_cxx_append_order(projections) {
            return Err(inconsistent(
                "unpaired-mate projection order differs from C++ append order",
            ));
        }
        let mut first_mate1 = None;
        let mut first_mate2 = None;
        let mut mate1_alignments = 0;
        let mut mate2_alignments = 0;
        for projection in projections.iter() {
            if projection.mate == 1 && first_mate1.is_none() {
                first_mate1 = Some(projection);
            } else if projection.mate == 2 && first_mate2.is_none() {
                first_mate2 = Some(projection);
            }
            match projection.mate {
                1 => mate1_alignments += 1,
                2 => mate2_alignments += 1,
                _ => unreachable!("paired projection mate validated above"),
            }
            render_alignment_record_with_config(out, projection, output_config);
            if let Some(event_id) = projection.runtime_event_id {
                event_appended(event_id);
            }
        }
        match (first_mate1, first_mate2) {
            (Some(mapped_mate), None) if !no_unal => {
                render_paired_unmapped_mate_record(
                    out,
                    mate2,
                    133,
                    mapped_mate,
                    setup.and_then(|setup| setup.mate2.as_ref()),
                    sam_trunc_qname,
                    output_config,
                );
            }
            (None, Some(mapped_mate)) if !no_unal => {
                render_paired_unmapped_mate_record(
                    out,
                    &pair.mate1,
                    69,
                    mapped_mate,
                    setup.map(|setup| &setup.mate1),
                    sam_trunc_qname,
                    output_config,
                );
            }
            _ => {}
        }
        return Ok(SelectedPairedProjectionKind::Unpaired {
            mate1_alignments,
            mate2_alignments,
        });
    }
    if projections.iter().any(|projection| projection.yt == "UP") {
        return Err(inconsistent(
            "mixed paired and unpaired projection relations",
        ));
    }

    if projections.len() % 2 != 0 {
        return Err(inconsistent(
            "paired projection group has an odd record count",
        ));
    }
    if projections.len() != 2 && projections.iter().all(|projection| projection.yt == "DP") {
        return Err(inconsistent(
            "discordant projection group must contain exactly one pair",
        ));
    }
    let mut selected_kind = None;
    for pair_index in 0..projections.len() / 2 {
        let mate1_projection = projections.get(pair_index * 2).unwrap();
        let mate2_projection = projections.get(pair_index * 2 + 1).unwrap();
        let Some(yt) = paired_alignment_contract(mate1_projection, mate2_projection) else {
            return Err(inconsistent("invalid paired projection relation"));
        };
        let kind = match yt {
            "CP" => SelectedPairedProjectionKind::Concordant { alignments: 0 },
            "DP" => SelectedPairedProjectionKind::Discordant,
            _ => return Err(inconsistent("invalid paired projection classification")),
        };
        if selected_kind.is_some_and(|selected| selected != kind) {
            return Err(inconsistent("mixed paired projection classifications"));
        }
        selected_kind = Some(kind);
        render_paired_alignment_record_with_config(
            out,
            mate1_projection,
            mate2_projection.as_score,
            output_config,
        );
        if let Some(event_id) = mate1_projection.runtime_event_id {
            event_appended(event_id);
        }
        render_paired_alignment_record_with_config(
            out,
            mate2_projection,
            mate1_projection.as_score,
            output_config,
        );
        if let Some(event_id) = mate2_projection.runtime_event_id {
            event_appended(event_id);
        }
    }
    selected_kind
        .map(|kind| match kind {
            SelectedPairedProjectionKind::Concordant { .. } => {
                SelectedPairedProjectionKind::Concordant {
                    alignments: projections.len() / 2,
                }
            }
            other => other,
        })
        .ok_or_else(|| inconsistent("empty paired projection group"))
}

fn count_selected_paired_projection(
    kind: SelectedPairedProjectionKind,
    concordant_exactly_one: &mut usize,
    concordant_more_than_one: &mut usize,
    discordant_one: &mut usize,
    unpaired_mates_exactly_one: &mut usize,
    unpaired_mates_more_than_one: &mut usize,
) {
    match kind {
        SelectedPairedProjectionKind::Concordant { alignments: 1 } => *concordant_exactly_one += 1,
        SelectedPairedProjectionKind::Concordant { .. } => *concordant_more_than_one += 1,
        SelectedPairedProjectionKind::Discordant => *discordant_one += 1,
        SelectedPairedProjectionKind::Unpaired {
            mate1_alignments,
            mate2_alignments,
        } => {
            for alignments in [mate1_alignments, mate2_alignments] {
                match alignments {
                    0 => {}
                    1 => *unpaired_mates_exactly_one += 1,
                    _ => *unpaired_mates_more_than_one += 1,
                }
            }
        }
    }
}

#[cfg(test)]
fn render_supported_paired_ordered_output(
    options: &AlignOptions,
    args: &[String],
    index: &IndexInfo,
    normalized: &NormalizedInput,
    setups: &[AlignmentSetup],
    projections: &[SelectedSamProjectionResult],
    extra_references: &[(&str, usize)],
    no_unal: bool,
) -> Result<(String, String), SamOutputError> {
    let mut out = Vec::new();
    render_header(&mut out, args, index, extra_references)?;
    let mut output_queue = sam_output_queue(options);
    let mut metrics = SamReportingMetrics::paired(options);
    for pair in normalized
        .pairs
        .iter()
        .filter(|pair| is_reportable_pair(options, pair))
    {
        let mut mark = OutputQueueMark::new(&mut output_queue, pair.rdid, SAM_OUTPUT_THREAD_ID);
        let record_group = render_supported_sam_record_group_with_qname_policy(
            pair,
            alignment_setup_by_occurrence_key(setups, pair.occurrence_key),
            projections,
            no_unal,
            true,
            &mut metrics,
        )?;
        mark.record_group().extend_from_slice(&record_group);
        mark.finish();
    }
    append_output_queue(&mut out, &mut output_queue);
    let summary = metrics.render_summary();
    Ok((sam_bytes_to_string(out)?, summary))
}

#[cfg(test)]
fn is_reportable_pair(options: &AlignOptions, pair: &NormalizedPair) -> bool {
    options.upto.is_none_or(|upto| pair.rdid < upto as usize)
}

fn paired_alignment_contract(
    mate1_projection: &SelectedSamProjectionResult,
    mate2_projection: &SelectedSamProjectionResult,
) -> Option<&'static str> {
    if !mate1_projection.paired
        || !mate2_projection.paired
        || mate1_projection.occurrence_key != mate2_projection.occurrence_key
        || mate1_projection.mate != 1
        || mate2_projection.mate != 2
        || mate1_projection.qname != mate2_projection.qname
    {
        return None;
    }
    if mate1_projection.yt != mate2_projection.yt {
        return None;
    }
    let runtime_event_ids_are_reciprocal = match (
        mate1_projection.runtime_event_id,
        mate1_projection.mate_runtime_event_id,
        mate2_projection.runtime_event_id,
        mate2_projection.mate_runtime_event_id,
    ) {
        (None, None, None, None) => true,
        (
            Some(mate1_event_id),
            Some(mate1_mate_event_id),
            Some(mate2_event_id),
            Some(mate2_mate_event_id),
        ) => {
            mate1_event_id != mate2_event_id
                && mate1_event_id.occurrence_key == mate1_projection.occurrence_key
                && mate2_event_id.occurrence_key == mate2_projection.occurrence_key
                && mate1_mate_event_id == mate2_event_id
                && mate2_mate_event_id == mate1_event_id
        }
        _ => false,
    };
    if !runtime_event_ids_are_reciprocal {
        return None;
    }
    matches!(mate1_projection.yt, "CP" | "DP").then_some(mate1_projection.yt)
}

fn sam_filter_reason(setup: &MateSetup) -> Option<&'static str> {
    if !setup.len_filter {
        Some("LN")
    } else if !setup.n_filter {
        Some("NS")
    } else if !setup.score_filter {
        Some("SC")
    } else if !setup.qc_filter {
        Some("QC")
    } else {
        None
    }
}

fn finish_synthetic_unmapped_record(out: &mut Vec<u8>, setup: Option<&MateSetup>) {
    if let Some(reason) = setup.and_then(sam_filter_reason) {
        out.push_str("\tYF:Z:");
        out.push_str(reason);
    }
    out.push(b'\n');
}

fn render_unmapped_record(
    out: &mut Vec<u8>,
    read: &NormalizedRead,
    setup: Option<&MateSetup>,
    sam_trunc_qname: bool,
    output_config: &SamOutputConfig,
) {
    out.push_bytes(sam_qname(&read.name, false, sam_trunc_qname));
    out.push_str("\t4\t*\t0\t0\t*\t*\t0\t0\t");
    append_sam_sequence_and_quality(out, read);
    if let Some(setup) = setup {
        append_shown_random_seed(out, setup.show_rand_seed, setup.random_seed);
    }
    out.push_str("\tYT:Z:UU");
    append_per_read_metrics(out, output_config);
    finish_synthetic_unmapped_record(out, setup);
}

fn render_paired_unmapped_records(
    out: &mut Vec<u8>,
    pair: &NormalizedPair,
    setup: Option<&AlignmentSetup>,
    sam_trunc_qname: bool,
    output_config: &SamOutputConfig,
) {
    let Some(mate2) = pair.mate2.as_ref() else {
        return;
    };
    render_paired_unmapped_record(
        out,
        &pair.mate1,
        77,
        setup.map(|setup| &setup.mate1),
        sam_trunc_qname,
        output_config,
    );
    render_paired_unmapped_record(
        out,
        mate2,
        141,
        setup.and_then(|setup| setup.mate2.as_ref()),
        sam_trunc_qname,
        output_config,
    );
}

fn render_paired_unmapped_record(
    out: &mut Vec<u8>,
    read: &NormalizedRead,
    flag: u16,
    setup: Option<&MateSetup>,
    sam_trunc_qname: bool,
    output_config: &SamOutputConfig,
) {
    out.push_bytes(sam_qname(&read.name, true, sam_trunc_qname));
    out.push(b'\t');
    out.push_str(&flag.to_string());
    out.push_str("\t*\t0\t0\t*\t*\t0\t0\t");
    append_sam_sequence_and_quality(out, read);
    if let Some(setup) = setup {
        append_shown_random_seed(out, setup.show_rand_seed, setup.random_seed);
    }
    out.push_str("\tYT:Z:UP");
    append_per_read_metrics(out, output_config);
    finish_synthetic_unmapped_record(out, setup);
}

fn render_paired_unmapped_mate_record(
    out: &mut Vec<u8>,
    read: &NormalizedRead,
    flag: u16,
    mapped_mate: &SelectedSamProjectionResult,
    setup: Option<&MateSetup>,
    sam_trunc_qname: bool,
    output_config: &SamOutputConfig,
) {
    out.push_bytes(sam_qname(&read.name, true, sam_trunc_qname));
    out.push(b'\t');
    out.push_str(&flag.to_string());
    out.push(b'\t');
    out.push_str(&transformed_sam_reference_name(
        &mapped_mate.rname,
        output_config.chromosome_name_transform,
    ));
    out.push(b'\t');
    out.push_str(&mapped_mate.pos.to_string());
    out.push_str("\t0\t*\t=\t");
    out.push_str(&mapped_mate.pos.to_string());
    out.push_str("\t0\t");
    append_sam_sequence_and_quality(out, read);
    if let Some(setup) = setup {
        append_shown_random_seed(out, setup.show_rand_seed, setup.random_seed);
    }
    out.push_str("\tYT:Z:UP");
    append_per_read_metrics(out, output_config);
    finish_synthetic_unmapped_record(out, setup);
}

fn append_sam_sequence_and_quality(out: &mut Vec<u8>, read: &NormalizedRead) {
    if read.sequence.is_empty() {
        out.push(b'*');
    } else {
        out.push_str(&read.sequence);
    }
    out.push(b'\t');
    if read.qualities.is_empty() {
        out.push(b'*');
    } else {
        append_cxx_zbuf(out, read.qualities.as_bytes());
    }
}

fn sam_qname(read_name: &ReadNameBytes, paired: bool, sam_trunc_qname: bool) -> &[u8] {
    sam_qname_bytes(read_name.as_bytes(), paired, sam_trunc_qname)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::alt::{
        Alt, AltDb, AltType, RuntimeAltDb, RuntimeAltLoadPolicy, build_runtime_alt_db,
    };
    use crate::edit::{Edit, EditKind, SpliceDirection};
    use crate::genome_hit::{GenomeHit, Orientation, ReadSpan, ReferencePosition, Trims};
    use crate::index::{IndexFtab, IndexInfo, IndexMetadata, ReferenceInfo};
    use crate::input::{NormalizedPair, NormalizedRead};
    use crate::setup::{
        AlignmentSetup, MateSetup, RuntimeSelectedSamState, SelectedSamProjectionResult,
    };

    use super::*;

    const TEST_OCCURRENCE_KEY: OccurrenceKey = OccurrenceKey(0);
    const TEST_SOURCE_ID: PatternSourceId = PatternSourceId(0);

    fn projection_read(sequence: &str) -> NormalizedRead {
        NormalizedRead {
            name: "projection".into(),
            sequence: sequence.to_string(),
            qualities: "I".repeat(sequence.len()).into(),
            source: PathBuf::from("projection.fq"),
            mate: 1,
            filter: '?',
        }
    }

    fn projection_index(reference: &str) -> IndexInfo {
        IndexInfo {
            basename: PathBuf::from("projection/index"),
            extension: "ht2",
            files: Vec::new(),
            metadata: IndexMetadata {
                len: reference.len() as u32,
                gbwt_len: reference.len() as u32 + 1,
                num_nodes: 0,
                line_rate: 6,
                off_rate: 4,
                ftab_chars: 1,
                eftab_len: 0,
                linear_fm: true,
                n_pat: 1,
                n_frag: 1,
            },
            refnames: vec!["ref".to_string()],
            ftab: Some(IndexFtab {
                plen: vec![reference.len() as u32],
                rstarts: Vec::new(),
                gbwt: Vec::new(),
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs: Vec::new(),
            }),
            reference: Some(ReferenceInfo::from_sequences(vec![
                reference.as_bytes().to_vec(),
            ])),
            local_indexes: None,
        }
    }

    fn high_projection_index(reference_len: u64) -> IndexInfo<u64> {
        IndexInfo {
            basename: PathBuf::from("projection/high-index"),
            extension: "ht2",
            files: Vec::new(),
            metadata: IndexMetadata {
                len: reference_len,
                gbwt_len: reference_len.checked_add(1).unwrap(),
                num_nodes: 0,
                line_rate: 6,
                off_rate: 4,
                ftab_chars: 1,
                eftab_len: 0,
                linear_fm: true,
                n_pat: 1,
                n_frag: 1,
            },
            refnames: vec!["ref".to_string()],
            ftab: None,
            reference: Some(ReferenceInfo::ambiguous(vec![reference_len])),
            local_indexes: None,
        }
    }

    fn projection_alt_db<I: IndexWord>(names: &[&str]) -> RuntimeAltDb<I> {
        let alts = names
            .iter()
            .enumerate()
            .map(|(index, _)| Alt {
                pos: I::from_u64(index as u64).expect("test ALT position fits index word"),
                alt_type: AltType::SnpSingle,
                len: I::from_u64(1).expect("test ALT length fits index word"),
                seq: 0,
            })
            .collect();
        build_runtime_alt_db(
            AltDb {
                alts,
                altnames: names.iter().map(|name| name.as_bytes().to_vec()).collect(),
                haplotypes: None,
            },
            RuntimeAltLoadPolicy::default(),
        )
        .unwrap()
    }

    fn projection_hit(
        orientation: Orientation,
        trim5: u64,
        aligned_len: u64,
        trim3: u64,
        edits: Vec<Edit>,
    ) -> GenomeHit {
        GenomeHit::new(
            orientation,
            ReadSpan::new(trim5, aligned_len),
            Trims {
                five_prime: trim5,
                three_prime: trim3,
            },
            ReferencePosition::new(0, 0, 0),
            edits,
        )
    }

    struct SamStack01aCase {
        name: &'static str,
        read: &'static str,
        reference: &'static str,
        trim5: usize,
        aligned_len: usize,
        trim3: usize,
        edits: Vec<Edit>,
        built_stack: Vec<StackColumn>,
        aligned_stack: Vec<StackColumn>,
        cigar: &'static str,
        md: &'static str,
    }

    fn sam_stack_01a_column(reference: u8, relation: StackRelation, read: u8) -> StackColumn {
        StackColumn {
            reference,
            relation,
            read,
            alt_owned: false,
            splice_len: 0,
        }
    }

    fn sam_stack_01a_alt_column(reference: u8, relation: StackRelation, read: u8) -> StackColumn {
        StackColumn {
            alt_owned: true,
            ..sam_stack_01a_column(reference, relation, read)
        }
    }

    fn sam_stack_01a_splice_column(splice_len: u32) -> StackColumn {
        StackColumn {
            reference: b'N',
            relation: StackRelation::Splice,
            read: b'N',
            alt_owned: false,
            splice_len,
        }
    }

    fn sam_stack_01a_cases() -> Vec<SamStack01aCase> {
        use StackRelation::{Deletion, Insertion, Match, Mismatch};

        let exact_stack = vec![
            sam_stack_01a_column(b'A', Match, b'A'),
            sam_stack_01a_column(b'C', Match, b'C'),
            sam_stack_01a_column(b'G', Match, b'G'),
            sam_stack_01a_column(b'T', Match, b'T'),
        ];
        let insertion_built = vec![
            sam_stack_01a_column(b'A', Match, b'A'),
            sam_stack_01a_column(b'A', Match, b'A'),
            sam_stack_01a_column(b'-', Insertion, b'A'),
            sam_stack_01a_column(b'A', Match, b'A'),
        ];

        vec![
            SamStack01aCase {
                name: "exact",
                read: "ACGT",
                reference: "ACGT",
                trim5: 0,
                aligned_len: 4,
                trim3: 0,
                edits: Vec::new(),
                built_stack: exact_stack.clone(),
                aligned_stack: exact_stack.clone(),
                cigar: "4M",
                md: "4",
            },
            SamStack01aCase {
                name: "softclip",
                read: "NNACGTN",
                reference: "ACGT",
                trim5: 2,
                aligned_len: 4,
                trim3: 1,
                edits: Vec::new(),
                built_stack: exact_stack.clone(),
                aligned_stack: exact_stack,
                cigar: "2S4M1S",
                md: "4",
            },
            SamStack01aCase {
                name: "mismatch",
                read: "ATGT",
                reference: "ACGT",
                trim5: 0,
                aligned_len: 4,
                trim3: 0,
                edits: vec![Edit::new(EditKind::Mismatch, 1, b'C', b'T')],
                built_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'C', Mismatch, b'T'),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                aligned_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'C', Mismatch, b'T'),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                cigar: "4M",
                md: "1C2",
            },
            SamStack01aCase {
                name: "insertion-left-aligned",
                read: "AAAA",
                reference: "AAA",
                trim5: 0,
                aligned_len: 4,
                trim3: 0,
                edits: vec![Edit::new(EditKind::ReferenceGap, 2, b'-', b'A')],
                built_stack: insertion_built.clone(),
                aligned_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'-', Insertion, b'A'),
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'A', Match, b'A'),
                ],
                cigar: "1M1I2M",
                md: "3",
            },
            SamStack01aCase {
                name: "deletion",
                read: "ACT",
                reference: "ACGT",
                trim5: 0,
                aligned_len: 3,
                trim3: 0,
                edits: vec![Edit::new(EditKind::ReadGap, 2, b'G', b'-')],
                built_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'C', Match, b'C'),
                    sam_stack_01a_column(b'G', Deletion, b'-'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                aligned_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'C', Match, b'C'),
                    sam_stack_01a_column(b'G', Deletion, b'-'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                cigar: "2M1D1M",
                md: "2^G1",
            },
            SamStack01aCase {
                name: "splice",
                read: "ACGT",
                reference: "ACTTTTTGT",
                trim5: 0,
                aligned_len: 4,
                trim3: 0,
                edits: vec![Edit::splice(2, 5, SpliceDirection::Forward, false)],
                built_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'C', Match, b'C'),
                    sam_stack_01a_splice_column(5),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                aligned_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'C', Match, b'C'),
                    sam_stack_01a_splice_column(5),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                cigar: "2M5N2M",
                md: "4",
            },
            SamStack01aCase {
                name: "alt-owned-gap-not-left-aligned",
                read: "AAAA",
                reference: "AAA",
                trim5: 0,
                aligned_len: 4,
                trim3: 0,
                edits: vec![Edit::new(EditKind::ReferenceGap, 2, b'-', b'A').with_alt_id(Some(0))],
                built_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_alt_column(b'-', Insertion, b'A'),
                    sam_stack_01a_column(b'A', Match, b'A'),
                ],
                aligned_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_alt_column(b'-', Insertion, b'A'),
                    sam_stack_01a_column(b'A', Match, b'A'),
                ],
                cigar: "2M1I1M",
                md: "3",
            },
            SamStack01aCase {
                name: "mixed-ordered-edits",
                read: "ACGTACGT",
                reference: "ATGAGCTTTTGT",
                trim5: 0,
                aligned_len: 8,
                trim3: 0,
                edits: vec![
                    Edit::new(EditKind::Mismatch, 1, b'T', b'C'),
                    Edit::new(EditKind::Mismatch, 3, b'A', b'T').with_alt_id(Some(0)),
                    Edit::new(EditKind::ReferenceGap, 4, b'-', b'A'),
                    Edit::new(EditKind::ReadGap, 5, b'G', b'-'),
                    Edit::splice(6, 4, SpliceDirection::Forward, true),
                ],
                built_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'T', Mismatch, b'C'),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_alt_column(b'A', Mismatch, b'T'),
                    sam_stack_01a_column(b'-', Insertion, b'A'),
                    sam_stack_01a_column(b'G', Deletion, b'-'),
                    sam_stack_01a_column(b'C', Match, b'C'),
                    sam_stack_01a_splice_column(4),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                aligned_stack: vec![
                    sam_stack_01a_column(b'A', Match, b'A'),
                    sam_stack_01a_column(b'T', Mismatch, b'C'),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_alt_column(b'A', Mismatch, b'T'),
                    sam_stack_01a_column(b'-', Insertion, b'A'),
                    sam_stack_01a_column(b'G', Deletion, b'-'),
                    sam_stack_01a_column(b'C', Match, b'C'),
                    sam_stack_01a_splice_column(4),
                    sam_stack_01a_column(b'G', Match, b'G'),
                    sam_stack_01a_column(b'T', Match, b'T'),
                ],
                cigar: "4M1I1D1M4N2M",
                md: "1T1A0^G3",
            },
        ]
    }

    fn sam_stack_01a_columns(workspace: &SamProjectionStackWorkspace) -> Vec<StackColumn> {
        let mut skip_index = 0usize;
        workspace
            .stack_relation
            .iter()
            .enumerate()
            .map(|(index, &relation)| {
                let splice_len = if relation == StackRelation::Splice {
                    let splice_len = workspace.stack_skip[skip_index];
                    skip_index += 1;
                    splice_len
                } else {
                    0
                };
                StackColumn {
                    reference: workspace.stack_reference[index],
                    relation,
                    read: workspace.stack_read[index],
                    alt_owned: workspace.stack_alt_owned[index] != 0,
                    splice_len,
                }
            })
            .collect()
    }

    fn sam_stack_01a_run_case(
        workspace: &mut SamProjectionStackWorkspace,
        case: &SamStack01aCase,
    ) -> Vec<StackColumn> {
        let hit = projection_hit(
            Orientation::Forward,
            case.trim5 as u64,
            case.aligned_len as u64,
            case.trim3 as u64,
            case.edits.clone(),
        );
        let read = projection_read(case.read);
        let owned_read = read.genome_hit_read();
        let oriented_read = owned_read.view().forward;
        let reference_len = case.reference.len() as u64;
        build_projection_stack_into(
            workspace,
            &hit,
            oriented_read,
            case.trim5,
            case.aligned_len,
            0,
            reference_len,
        )
        .unwrap_or_else(|error| panic!("SAM-STACK-01A case {} failed: {error}", case.name));

        assert_eq!(
            sam_stack_01a_columns(workspace),
            case.built_stack,
            "case {} build stack",
            case.name
        );
        left_align_projection_stack(workspace);
        assert_eq!(
            sam_stack_01a_columns(workspace),
            case.aligned_stack,
            "case {} left-aligned stack",
            case.name
        );
        assert_eq!(
            projection_cigar(workspace, case.trim5, case.trim3),
            case.cigar,
            "case {} CIGAR",
            case.name
        );
        assert_eq!(projection_md(workspace), case.md, "case {} MD", case.name);
        sam_stack_01a_columns(workspace)
    }

    #[test]
    fn sam_stack_01a_table_driven_stack_cigar_and_md_are_locked() {
        let mut workspace = SamProjectionStackWorkspace::default();
        for case in sam_stack_01a_cases() {
            sam_stack_01a_run_case(&mut workspace, &case);
        }
    }

    #[test]
    fn sam_stack_01a_consecutive_cases_do_not_leak_stack_state() {
        let cases = sam_stack_01a_cases();
        let order = [0usize, 7, 3, 6, 5, 4, 2, 1, 0];
        let mut workspace = SamProjectionStackWorkspace::default();
        let stacks: Vec<_> = order
            .into_iter()
            .map(|case_index| sam_stack_01a_run_case(&mut workspace, &cases[case_index]))
            .collect();

        assert_eq!(stacks.first(), stacks.last());
    }

    fn sam_stack_01b_allocations(workspace: &SamProjectionStackWorkspace) -> Vec<(usize, usize)> {
        vec![
            (
                workspace.stack_reference.as_ptr() as usize,
                workspace.stack_reference.capacity(),
            ),
            (
                workspace.stack_relation.as_ptr() as usize,
                workspace.stack_relation.capacity(),
            ),
            (
                workspace.stack_alt_owned.as_ptr() as usize,
                workspace.stack_alt_owned.capacity(),
            ),
            (
                workspace.stack_read.as_ptr() as usize,
                workspace.stack_read.capacity(),
            ),
            (
                workspace.stack_skip.as_ptr() as usize,
                workspace.stack_skip.capacity(),
            ),
            (
                workspace.cigar_ops.as_ptr() as usize,
                workspace.cigar_ops.capacity(),
            ),
            (
                workspace.cigar_runs.as_ptr() as usize,
                workspace.cigar_runs.capacity(),
            ),
            (
                workspace.md_ops.as_ptr() as usize,
                workspace.md_ops.capacity(),
            ),
            (
                workspace.md_chars.as_ptr() as usize,
                workspace.md_chars.capacity(),
            ),
            (
                workspace.md_runs.as_ptr() as usize,
                workspace.md_runs.capacity(),
            ),
        ]
    }

    #[test]
    fn sam_stack_01b_retained_parallel_owner_reuses_high_water_allocations() {
        let cases = sam_stack_01a_cases();
        let mut workspace = SamProjectionStackWorkspace::default();
        sam_stack_01a_run_case(&mut workspace, &cases[7]);
        let warm_allocations = sam_stack_01b_allocations(&workspace);

        sam_stack_01a_run_case(&mut workspace, &cases[0]);
        assert_eq!(sam_stack_01b_allocations(&workspace), warm_allocations);
        assert_eq!(workspace.stack_len(), 4);
        assert!(workspace.stack_skip.is_empty());
        assert_eq!(workspace.cigar_ops.as_slice(), b"M");
        assert_eq!(workspace.cigar_runs.as_slice(), &[4]);
        assert_eq!(workspace.md_ops.as_slice(), b"=");
        assert_eq!(workspace.md_chars.as_slice(), b"-");
        assert_eq!(workspace.md_runs.as_slice(), &[4]);
    }

    #[test]
    fn sam_stack_01b_exact_match_stack_does_not_require_reference_payload() {
        let hit = projection_hit(Orientation::Forward, 0, 4, 0, Vec::new());
        let read = projection_read("ACGT");
        let owned_read = read.genome_hit_read();
        let mut workspace = SamProjectionStackWorkspace::default();

        build_projection_stack_into(&mut workspace, &hit, owned_read.view().forward, 0, 4, 0, 4)
            .unwrap();

        assert_eq!(workspace.stack_reference.as_slice(), b"ACGT");
        assert_eq!(workspace.stack_read.as_slice(), b"ACGT");
        assert_eq!(
            workspace.stack_relation.as_slice(),
            &[
                StackRelation::Match,
                StackRelation::Match,
                StackRelation::Match,
                StackRelation::Match,
            ]
        );
    }

    #[test]
    fn projects_exact_genome_hit() {
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 4, 0, Vec::new()),
            &projection_read("ACGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(
            projection,
            GenomeHitSamProjection {
                cigar: "4M".to_string(),
                md: "4".to_string(),
                nm: 0,
                xm: 0,
                xo: 0,
                xg: 0,
                xs: None,
                zs: None,
            }
        );
    }

    #[test]
    fn projects_cigar_and_md_above_u32_max_reference_offset() {
        let reference_offset = u64::from(u32::MAX) + 33;
        let mut hit = projection_hit(Orientation::Forward, 0, 4, 0, Vec::new());
        hit.reference.offset = reference_offset;

        let projection = project_genome_hit_sam(
            &hit,
            &projection_read("NNNN"),
            &high_projection_index(reference_offset + 4),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "4M");
        assert_eq!(projection.md, "4");
    }

    #[test]
    fn projects_and_emits_the_cpp_accepted_one_extra_quality_without_normalizing_it() {
        let mut read = projection_read("ACGT");
        read.qualities = "IJKLM".into();

        project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 4, 0, Vec::new()),
            &read,
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        let mut sam = Vec::new();
        render_unmapped_record(&mut sam, &read, None, true, &SamOutputConfig::default());
        assert_eq!(
            sam,
            b"projection\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\tIJKLM\tYT:Z:UU\n"
        );
    }

    #[test]
    fn projection_rejects_more_than_the_cpp_accepted_one_extra_quality() {
        let mut read = projection_read("ACGT");
        read.qualities = "IJKLMN".into();

        assert_eq!(
            project_genome_hit_sam(
                &projection_hit(Orientation::Forward, 0, 4, 0, Vec::new()),
                &read,
                &projection_index("ACGT"),
                &projection_alt_db(&[]),
            ),
            Err(
                GenomeHitSamProjectionError::ReadSequenceQualityLengthMismatch {
                    sequence_len: 4,
                    quality_len: 6,
                }
            )
        );
    }

    #[test]
    fn projects_alt_snp_without_counting_it_as_xm_or_nm() {
        let edit = Edit::new(EditKind::Mismatch, 1, b'C', b'T').with_alt_id(Some(0));
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 4, 0, vec![edit]),
            &projection_read("ATGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&["rs1"]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "4M");
        assert_eq!(projection.md, "1C2");
        assert_eq!((projection.xm, projection.nm), (0, 0));
        assert_eq!((projection.xo, projection.xg), (0, 0));
        assert_eq!(projection.zs.as_deref(), Some("1|S|rs1"));
    }

    #[test]
    fn projects_first_alt_position_after_forward_five_prime_soft_clip() {
        let edit = Edit::new(EditKind::Mismatch, 1, b'C', b'T').with_alt_id(Some(0));
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 5, 4, 0, vec![edit]),
            &projection_read("NNNNNATGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&["rsTrimmed"]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "5S4M");
        assert_eq!(projection.zs.as_deref(), Some("6|S|rsTrimmed"));
    }

    #[test]
    fn projects_ordinary_mismatch() {
        let edit = Edit::new(EditKind::Mismatch, 1, b'C', b'T');
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 4, 0, vec![edit]),
            &projection_read("ATGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "4M");
        assert_eq!(projection.md, "1C2");
        assert_eq!((projection.xm, projection.nm), (1, 1));
        assert_eq!((projection.xo, projection.xg), (0, 0));
        assert_eq!(projection.zs, None);
    }

    #[test]
    fn projects_read_insertion() {
        let edit = Edit::new(EditKind::ReferenceGap, 2, b'-', b'G');
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 5, 0, vec![edit]),
            &projection_read("ACGGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "2M1I2M");
        assert_eq!(projection.md, "4");
        assert_eq!((projection.xm, projection.nm), (0, 1));
        assert_eq!((projection.xo, projection.xg), (1, 1));
    }

    #[test]
    fn projects_read_deletion() {
        let edit = Edit::new(EditKind::ReadGap, 2, b'G', b'-');
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 3, 0, vec![edit]),
            &projection_read("ACT"),
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "2M1D1M");
        assert_eq!(projection.md, "2^G1");
        assert_eq!((projection.xm, projection.nm), (0, 1));
        assert_eq!((projection.xo, projection.xg), (1, 1));
    }

    #[test]
    fn projects_splice_and_transcript_strand() {
        let edit = Edit::splice(2, 5, SpliceDirection::Forward, false);
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 4, 0, vec![edit]),
            &projection_read("ACGT"),
            &projection_index("ACTTTTTGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "2M5N2M");
        assert_eq!(projection.md, "4");
        assert_eq!((projection.xm, projection.nm), (0, 0));
        assert_eq!((projection.xo, projection.xg), (0, 0));
        assert_eq!(projection.xs, Some('+'));
    }

    #[test]
    fn projects_cxx_combine_splice_then_mismatch_at_the_same_position() {
        let edits = vec![
            Edit::splice(2, 3, SpliceDirection::Forward, false),
            Edit::new(EditKind::Mismatch, 2, b'C', b'T'),
        ];
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 4, 0, edits),
            &projection_read("AATG"),
            &projection_index("AAAAACG"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "2M3N2M");
        assert_eq!(projection.md, "2C1");
        assert_eq!((projection.xm, projection.nm), (1, 1));
        assert_eq!(projection.xs, Some('+'));
    }

    #[test]
    fn projects_reverse_orientation_with_oriented_trims() {
        let edit = Edit::new(EditKind::Mismatch, 1, b'A', b'G');
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::ReverseComplement, 1, 5, 2, vec![edit]),
            &projection_read("AAGTCCGA"),
            &projection_index("CAGAC"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "1S5M2S");
        assert_eq!(projection.md, "1A3");
        assert_eq!((projection.xm, projection.nm), (1, 1));
    }

    #[test]
    fn projects_reverse_alt_with_oriented_trim_without_normalizing_edits() {
        let edit = Edit::new(EditKind::Mismatch, 1, b'A', b'G').with_alt_id(Some(0));
        let hit = projection_hit(Orientation::ReverseComplement, 1, 5, 2, vec![edit]);
        let original_edits = hit.edits.clone();

        let projection = project_genome_hit_sam(
            &hit,
            &projection_read("AAGTCCGA"),
            &projection_index("CAGAC"),
            &projection_alt_db(&["rsReverse"]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "1S5M2S");
        assert_eq!(projection.md, "1A3");
        assert_eq!(projection.zs.as_deref(), Some("2|S|rsReverse"));
        assert_eq!(hit.edits, original_edits);
    }

    #[test]
    fn projects_mixed_ordered_edits() {
        let edits = vec![
            Edit::new(EditKind::Mismatch, 1, b'T', b'C'),
            Edit::new(EditKind::Mismatch, 3, b'A', b'T').with_alt_id(Some(0)),
            Edit::new(EditKind::ReferenceGap, 4, b'-', b'A'),
            Edit::new(EditKind::ReadGap, 5, b'G', b'-'),
            Edit::splice(6, 4, SpliceDirection::Forward, true),
        ];
        let projection = project_genome_hit_sam(
            &projection_hit(Orientation::Forward, 0, 8, 0, edits),
            &projection_read("ACGTACGT"),
            &projection_index("ATGAGCTTTTGT"),
            &projection_alt_db(&["rsMixed"]),
        )
        .unwrap();

        assert_eq!(projection.cigar, "4M1I1D1M4N2M");
        assert_eq!(projection.md, "1T1A0^G3");
        assert_eq!((projection.xm, projection.nm), (1, 3));
        assert_eq!((projection.xo, projection.xg), (2, 2));
        assert_eq!(projection.xs, Some('+'));
        assert_eq!(projection.zs.as_deref(), Some("3|S|rsMixed"));
    }

    fn selected_projection(
        mate: usize,
        fw: bool,
        flag: u16,
        yt: &'static str,
    ) -> SelectedSamProjectionResult {
        SelectedSamProjectionResult {
            runtime_event_id: None,
            mate_runtime_event_id: None,
            runtime_selected_sam: None,
            occurrence_key: TEST_OCCURRENCE_KEY,
            rdid: 0,
            mate,
            read_name: "rf_dp".into(),
            qname: b"rf_dp".to_vec(),
            paired: yt != "UU",
            primary: true,
            fw,
            flag,
            ref_id: 0,
            hit_repeat: false,
            rname: "ref".to_string(),
            ref_off: 9,
            pos: 10,
            mapq: 60,
            min_score: -1,
            perfect_score: 0,
            best_mate_score: 0,
            second_mate_score: None,
            best_paired_score: Some(0),
            second_paired_score: None,
            cigar: "4M".to_string(),
            rnext: "=".to_string(),
            mate_ref_id: Some(0),
            mate_hit_repeat: false,
            pnext: 20,
            tlen: if mate == 1 { 14 } else { -14 },
            seq: "ACGT".to_string(),
            qual: "IIII".into(),
            as_score: 0,
            xn: 0,
            xm: 0,
            xo: 0,
            xg: 0,
            nm: 0,
            md: "4".to_string(),
            yt,
            nh: 1,
            zs_valid: false,
            zs_score: 0,
            xs_a: String::new(),
            zs_tag: None,
            runtime_projected: false,
            num_alns1: 1,
            num_alns2: 1,
            num_alns_paired: 0,
            filter_result: "sam_projected",
            random_seed: 0,
            show_rand_seed: false,
        }
    }

    fn selected_projection_input(paired: bool) -> NormalizedInput {
        let mate1 = NormalizedRead {
            name: "rf_dp".into(),
            sequence: "ACGT".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate1.fq"),
            mate: 1,
            filter: '?',
        };
        let mate2 = paired.then(|| NormalizedRead {
            name: "rf_dp".into(),
            sequence: "TGCA".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate2.fq"),
            mate: 2,
            filter: '?',
        });
        NormalizedInput {
            read_format: crate::cli::ReadFormat::Fastq,
            pairs: vec![NormalizedPair {
                occurrence_key: TEST_OCCURRENCE_KEY,
                source_id: TEST_SOURCE_ID,
                rdid: 0,
                endid: 0,
                mate1,
                mate2,
            }],
        }
    }

    fn assert_record_group_error_preserves_metrics(
        pair: &NormalizedPair,
        projections: &[SelectedSamProjectionResult],
        metrics: &mut SamReportingMetrics,
        expected_reason: &'static str,
    ) {
        let before = metrics.clone();
        let error = render_supported_sam_record_group(pair, None, projections, false, metrics)
            .expect_err("invalid projection group must fail");

        assert!(matches!(
            error,
            SamOutputError::InconsistentSelectedProjection {
                rdid: 0,
                reason,
            } if reason == expected_reason
        ));
        assert_eq!(metrics, &before);
    }

    #[test]
    fn output_reordering_requires_the_option_and_multiple_threads() {
        let reordered_single_thread = crate::cli::parse_align_args([
            "hisat2-rs",
            "--reorder",
            "-p",
            "1",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();
        let unordered_multiple_threads =
            crate::cli::parse_align_args(["hisat2-rs", "-p", "2", "-x", "idx", "-U", "reads.fq"])
                .unwrap();
        let reordered_multiple_threads = crate::cli::parse_align_args([
            "hisat2-rs",
            "--reorder",
            "-p",
            "2",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert!(!output_reordering_enabled(&reordered_single_thread.align));
        assert!(!output_reordering_enabled(
            &unordered_multiple_threads.align
        ));
        assert!(output_reordering_enabled(&reordered_multiple_threads.align));
    }

    fn passing_mate_setup(name: &[u8]) -> MateSetup {
        MateSetup {
            name: name.into(),
            len: 4,
            min_score: -12,
            nceil: 0,
            ns: 0,
            n_filter: true,
            score_filter: true,
            len_filter: true,
            qc_filter: true,
            filter: true,
            random_seed: 0,
            show_rand_seed: false,
            perfect_score: 0,
            nofw: false,
            norc: false,
            interval: 1,
            streak: 15,
            rounds: 2,
            max_dp: 300,
            max_ug: 300,
            max_iter: 400,
        }
    }

    #[test]
    fn shown_random_seed_appends_without_deduplicating_existing_zs() {
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.zs_valid = true;
        projection.zs_score = -7;
        projection.random_seed = 3_825_399_715;
        projection.show_rand_seed = true;
        let mut sam = Vec::new();
        render_alignment_record(&mut sam, &projection);
        let sam = String::from_utf8(sam).unwrap();

        assert_eq!(sam.matches("\tZS:i:").count(), 2);
        assert!(sam.contains("\tZS:i:-7\t"));
        assert!(sam.contains("\tZS:i:3825399715\tYT:Z:UU"));
    }

    #[test]
    fn shown_random_seed_is_present_on_synthetic_unmapped_records() {
        let input = selected_projection_input(false);
        let mut setup = passing_mate_setup(b"rf_dp");
        setup.random_seed = 3_825_399_715;
        setup.show_rand_seed = true;
        let mut sam = Vec::new();
        render_unmapped_record(
            &mut sam,
            &input.pairs[0].mate1,
            Some(&setup),
            true,
            &SamOutputConfig::default(),
        );
        let sam = String::from_utf8(sam).unwrap();

        assert!(sam.contains("\tZS:i:3825399715\tYT:Z:UU"));
    }

    #[test]
    fn empty_seed_summary_emits_one_zero_record_per_mate() {
        let mut input = selected_projection_input(true);
        input.pairs[0].mate1.name = ReadNameBytes::from(b"name one".to_vec());
        input.pairs[0].mate2.as_mut().unwrap().name =
            ReadNameBytes::from(vec![b'n', b'a', b'm', b'e', b'2', 0, b'x']);
        let mut summary = Vec::new();
        render_empty_seed_summary_record_group(&mut summary, &input.pairs[0]);

        assert_eq!(
            summary,
            b"name\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\nname2\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\n"
        );
    }

    fn selected_projection_setup(paired: bool) -> AlignmentSetup {
        AlignmentSetup {
            paired,
            occurrence_key: TEST_OCCURRENCE_KEY,
            rdid: 0,
            mate1: passing_mate_setup(b"rf_dp"),
            mate2: paired.then(|| passing_mate_setup(b"rf_dp")),
            report_secondary: false,
            sort_by_score: true,
            report_repeat: false,
            report_discordant: true,
            report_mixed: true,
            all_hits: false,
            khits: 5,
            max_seeds: 5,
            seed_mms: 0,
            seed_len: 22,
            local_align: false,
            bowtie2_dp: 0,
            anchor_stop: true,
            mapq_version: 2,
            no_spliced_alignment: false,
            min_intron_len: 20,
            max_intron_len: 500_000,
            paired_end_policy: Default::default(),
            scoring: Default::default(),
            transcriptome_policy: Default::default(),
        }
    }

    #[test]
    fn sam_filter_reason_follows_cpp_priority() {
        let mut setup = passing_mate_setup(b"filtered");
        assert_eq!(sam_filter_reason(&setup), None);

        setup.len_filter = false;
        setup.n_filter = false;
        setup.score_filter = false;
        setup.qc_filter = false;
        setup.filter = false;
        assert_eq!(sam_filter_reason(&setup), Some("LN"));

        setup.len_filter = true;
        assert_eq!(sam_filter_reason(&setup), Some("NS"));

        setup.n_filter = true;
        assert_eq!(sam_filter_reason(&setup), Some("SC"));

        setup.score_filter = true;
        assert_eq!(sam_filter_reason(&setup), Some("QC"));
    }

    #[test]
    fn qname_suffix_stripping_depends_only_on_paired_state() {
        let spaced = ReadNameBytes::from("qseq_name/1 note");
        let mate2 = ReadNameBytes::from("qseq_name/2");
        let mate3 = ReadNameBytes::from("qseq_name/3");
        assert_eq!(sam_qname(&spaced, false, true), b"qseq_name/1");
        assert_eq!(sam_qname(&spaced, true, true), b"qseq_name/1");
        assert_eq!(sam_qname(&mate2, true, true), b"qseq_name");
        assert_eq!(sam_qname(&mate3, true, true), b"qseq_name");

        let read = NormalizedRead {
            name: "M_1_2_3_4_5_0/1".into(),
            sequence: "ACGT".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("reads.qseq"),
            mate: 0,
            filter: '0',
        };
        let mut qc_filtered = passing_mate_setup(read.name.as_bytes());
        qc_filtered.qc_filter = false;
        qc_filtered.filter = false;

        let mut mapped = Vec::new();
        render_spliced_alignment_record(&mut mapped, &read);
        let mapped = std::str::from_utf8(&mapped).unwrap();
        let mapped_fields: Vec<_> = mapped.trim_end().split('\t').collect();
        assert_eq!(mapped_fields[0], "M_1_2_3_4_5_0/1");
        assert_eq!(mapped_fields[1].parse::<u16>().unwrap() & 0x200, 0);

        let mut unpaired = Vec::new();
        render_unmapped_record(
            &mut unpaired,
            &read,
            Some(&qc_filtered),
            true,
            &SamOutputConfig::default(),
        );
        let unpaired = std::str::from_utf8(&unpaired).unwrap();
        let unpaired_fields: Vec<_> = unpaired.trim_end().split('\t').collect();
        assert_eq!(unpaired_fields[0], "M_1_2_3_4_5_0/1");
        assert_eq!(unpaired_fields[1], "4");
        assert_eq!(unpaired_fields[1].parse::<u16>().unwrap() & 0x200, 0);
        assert!(unpaired.ends_with("\tYF:Z:QC\n"));

        let mut paired = Vec::new();
        render_paired_unmapped_record(
            &mut paired,
            &read,
            77,
            Some(&qc_filtered),
            true,
            &SamOutputConfig::default(),
        );
        let paired = std::str::from_utf8(&paired).unwrap();
        let paired_fields: Vec<_> = paired.trim_end().split('\t').collect();
        assert_eq!(paired_fields[0], "M_1_2_3_4_5_0");
        assert_eq!(paired_fields[1], "77");
        assert_eq!(paired_fields[1].parse::<u16>().unwrap() & 0x200, 0);
        assert!(paired.ends_with("\tYF:Z:QC\n"));
    }

    #[test]
    fn repeat_reference_namespace_distinguishes_equal_numeric_reference_ids() {
        let mut index = projection_index("ACGT");
        index.refnames[0] = "ref description".to_string();
        let mut projection = selected_projection(1, true, 0, "UP");
        projection.hit_repeat = true;
        projection.mate_ref_id = Some(0);
        projection.mate_hit_repeat = false;

        let mut projected = vec![projection];
        apply_repeat_reference_names(&mut projected, &index, &[("rep1 description", 4)]).unwrap();

        assert_eq!(projected[0].rname, "rep1");
        assert_eq!(projected[0].rnext, "ref");

        projected[0].mate_hit_repeat = true;
        apply_repeat_reference_names(&mut projected, &index, &[("rep1 description", 4)]).unwrap();
        assert_eq!(projected[0].rnext, "=");

        projected[0].ref_id = 1;
        assert_eq!(
            apply_repeat_reference_names(&mut projected, &index, &[("rep1 description", 4)])
                .unwrap_err(),
            MissingTestReferenceName {
                repeat: true,
                ref_id: 1,
            }
        );
    }

    fn positioned_selected_projection(
        mate: usize,
        fw: bool,
        flag: u16,
        yt: &'static str,
        primary: bool,
        pos: i64,
    ) -> SelectedSamProjectionResult {
        let mut projection = selected_projection(mate, fw, flag, yt);
        projection.primary = primary;
        projection.ref_off = pos - 1;
        projection.pos = pos;
        projection
    }

    fn render_record_group_with_output_config(
        input: &NormalizedInput,
        projections: &[SelectedSamProjectionResult],
        output_config: SamOutputConfig,
    ) -> String {
        let pair = &input.pairs[0];
        let mut record_group = Vec::new();
        let mut metrics = SamReportingMetrics::unpaired();
        render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy(
            &mut record_group,
            pair,
            None,
            test_projection_reporting_report(pair, projections),
            projections,
            false,
            true,
            &output_config,
            &mut metrics,
            |_| {},
        )
        .unwrap();
        String::from_utf8(record_group).unwrap()
    }

    #[test]
    fn resolved_single_end_strandness_emits_xs_for_every_nonspliced_alignment() {
        let input = selected_projection_input(false);
        let mut projection = positioned_selected_projection(1, true, 0, "UU", true, 10);
        projection.paired = false;
        projection.rnext = "*".to_string();
        projection.pnext = 0;
        projection.tlen = 0;
        projection.xs_a.clear();

        for (strandness, fw, expected) in [
            (RnaStrandness::F, true, "+"),
            (RnaStrandness::F, false, "-"),
            (RnaStrandness::R, true, "-"),
            (RnaStrandness::R, false, "+"),
            (RnaStrandness::FR, true, "+"),
            (RnaStrandness::FR, false, "-"),
            (RnaStrandness::RF, true, "-"),
            (RnaStrandness::RF, false, "+"),
        ] {
            projection.fw = fw;
            projection.flag = if fw { 0 } else { 0x10 };
            let sam = render_record_group_with_output_config(
                &input,
                std::slice::from_ref(&projection),
                SamOutputConfig::new(strandness, false),
            );
            let xs = sam
                .trim_end()
                .split('\t')
                .filter_map(|field| field.strip_prefix("XS:A:"))
                .collect::<Vec<_>>();

            assert_eq!(xs, [expected], "strandness={strandness:?}, fw={fw}");
        }

        projection.fw = true;
        projection.flag = 0;
        projection.xs_a = "+".to_string();
        let sam = render_record_group_with_output_config(
            &input,
            &[projection],
            SamOutputConfig::new(RnaStrandness::R, false),
        );
        assert_eq!(sam.matches("\tXS:A:").count(), 1);
        assert!(sam.contains("\tXS:A:-\tNH:i:1\n"));
    }

    #[test]
    fn resolved_paired_strandness_and_omit_sec_seq_apply_to_every_aligned_record() {
        let input = selected_projection_input(true);
        let projections = [
            positioned_selected_projection(1, true, 99, "CP", true, 10),
            positioned_selected_projection(2, false, 147, "CP", true, 20),
            positioned_selected_projection(1, false, 83 | 0x100, "CP", false, 30),
            positioned_selected_projection(2, true, 163 | 0x100, "CP", false, 40),
        ];

        let sam = render_record_group_with_output_config(
            &input,
            &projections,
            SamOutputConfig::new(RnaStrandness::FR, true),
        );
        let records = sam
            .lines()
            .map(|record| record.split('\t').collect::<Vec<_>>())
            .collect::<Vec<_>>();

        assert_eq!(records.len(), 4);
        for (record, expected_xs) in records.iter().zip(["+", "+", "-", "-"]) {
            assert_eq!(
                record
                    .iter()
                    .filter_map(|field| field.strip_prefix("XS:A:"))
                    .collect::<Vec<_>>(),
                [expected_xs]
            );
            assert!(record.iter().any(|field| field.starts_with("AS:i:")));
            assert!(record.iter().any(|field| field.starts_with("YS:i:")));
            assert!(record.iter().any(|field| field.starts_with("NH:i:")));
        }
        assert_eq!((records[0][9], records[0][10]), ("ACGT", "IIII"));
        assert_eq!((records[1][9], records[1][10]), ("ACGT", "IIII"));
        assert_eq!((records[2][9], records[2][10]), ("*", "*"));
        assert_eq!((records[3][9], records[3][10]), ("*", "*"));
    }

    #[test]
    fn omit_sec_seq_changes_only_secondary_unpaired_sequence_and_quality() {
        let input = selected_projection_input(false);
        let mut primary = positioned_selected_projection(1, true, 0, "UU", true, 10);
        primary.paired = false;
        primary.rnext = "*".to_string();
        primary.pnext = 0;
        primary.tlen = 0;
        let mut secondary = positioned_selected_projection(1, false, 0x110, "UU", false, 30);
        secondary.paired = false;
        secondary.rnext = "*".to_string();
        secondary.pnext = 0;
        secondary.tlen = 0;
        secondary.seq = "TGCA".to_string();
        secondary.qual = "JKLM".into();
        secondary.xs_a = "+".to_string();
        secondary.zs_tag = Some("2|S|rsSecondary".to_string());
        let projections = [primary, secondary];

        let baseline = render_record_group_with_output_config(
            &input,
            &projections,
            SamOutputConfig::default(),
        );
        let omitted = render_record_group_with_output_config(
            &input,
            &projections,
            SamOutputConfig::new(RnaStrandness::Unknown, true),
        );
        let baseline_records = baseline
            .lines()
            .map(|record| record.split('\t').collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let omitted_records = omitted
            .lines()
            .map(|record| record.split('\t').collect::<Vec<_>>())
            .collect::<Vec<_>>();

        assert_eq!(omitted_records[0], baseline_records[0]);
        assert_eq!(omitted_records[1][9], "*");
        assert_eq!(omitted_records[1][10], "*");
        assert_eq!(omitted_records[1][..9], baseline_records[1][..9]);
        assert_eq!(omitted_records[1][11..], baseline_records[1][11..]);
    }

    #[test]
    fn configured_sam_output_preserves_unaligned_sequence_quality_and_tags() {
        let input = selected_projection_input(false);
        let sam = render_record_group_with_output_config(
            &input,
            &[],
            SamOutputConfig::new(RnaStrandness::RF, true),
        );
        let fields = sam.trim_end().split('\t').collect::<Vec<_>>();

        assert_eq!(fields[1], "4");
        assert_eq!((fields[9], fields[10]), ("ACGT", "IIII"));
        assert_eq!(fields[11], "YT:Z:UU");
        assert!(!sam.contains("\tXS:A:"));
    }

    #[test]
    fn renders_all_selected_single_end_projections_in_input_order() {
        let options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let normalized = selected_projection_input(false);
        let mut primary = positioned_selected_projection(1, true, 0, "UU", true, 10);
        primary.paired = false;
        primary.rnext = "*".to_string();
        primary.pnext = 0;
        primary.tlen = 0;
        let mut secondary = positioned_selected_projection(1, true, 0x100, "UU", false, 30);
        secondary.paired = false;
        secondary.rnext = "*".to_string();
        secondary.pnext = 0;
        secondary.tlen = 0;

        let (sam, summary) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &[primary, secondary],
        )
        .unwrap()
        .expect("supported single-end projection output");
        let records = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| {
                let fields = line.split('\t').collect::<Vec<_>>();
                (
                    fields[1].parse::<u16>().unwrap(),
                    fields[3].parse::<u32>().unwrap(),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(records, vec![(0, 10), (0x100, 30)]);
        assert!(summary.contains("1 (100.00%) aligned >1 times"));
    }

    #[test]
    fn unpaired_atomic_record_group_recomposes_full_ordered_output() {
        let options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let normalized = selected_projection_input(false);
        let mut primary = positioned_selected_projection(1, true, 0, "UU", true, 10);
        primary.paired = false;
        primary.rnext = "*".to_string();
        primary.pnext = 0;
        primary.tlen = 0;
        let mut secondary = positioned_selected_projection(1, false, 0x110, "UU", false, 30);
        secondary.paired = false;
        secondary.rnext = "*".to_string();
        secondary.pnext = 0;
        secondary.tlen = 0;
        let projections = [primary, secondary];
        let args = ["hisat2-rs".to_string()];
        let index = projection_index(&"A".repeat(100));

        let full = render_supported_ordered_sam_output(
            &options.align,
            &args,
            &index,
            &normalized,
            &[],
            &projections,
        )
        .unwrap()
        .expect("supported single-end projection output");
        let mut metrics = SamReportingMetrics::unpaired();
        let record_group = render_supported_sam_record_group(
            &normalized.pairs[0],
            None,
            &projections,
            false,
            &mut metrics,
        )
        .unwrap();
        let mut recomposed = render_sam_header(&args, &index).unwrap();
        recomposed.push_str(std::str::from_utf8(&record_group).unwrap());

        assert_eq!(full, (recomposed, metrics.render_summary()));
    }

    #[test]
    fn unpaired_record_group_rejects_mate2_without_changing_metrics() {
        let normalized = selected_projection_input(false);
        let projection = selected_projection(2, true, 0, "UU");
        let mut metrics = SamReportingMetrics::unpaired();

        assert_record_group_error_preserves_metrics(
            &normalized.pairs[0],
            &[projection],
            &mut metrics,
            "unpaired projection has an invalid mate number",
        );
    }

    #[test]
    fn unpaired_record_group_rejects_paired_projection_without_changing_metrics() {
        let normalized = selected_projection_input(false);
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.paired = true;
        let mut metrics = SamReportingMetrics::unpaired();

        assert_record_group_error_preserves_metrics(
            &normalized.pairs[0],
            &[projection],
            &mut metrics,
            "unpaired projection is marked paired",
        );
    }

    #[test]
    fn unpaired_record_group_rejects_non_uu_projection_without_changing_metrics() {
        let normalized = selected_projection_input(false);
        let mut projection = selected_projection(1, true, 0, "UP");
        projection.paired = false;
        let mut metrics = SamReportingMetrics::unpaired();

        assert_record_group_error_preserves_metrics(
            &normalized.pairs[0],
            &[projection],
            &mut metrics,
            "invalid unpaired projection classification",
        );
    }

    #[test]
    fn unpaired_record_group_rejects_inconsistent_qname_without_changing_metrics() {
        let normalized = selected_projection_input(false);
        let first = selected_projection(1, true, 0, "UU");
        let mut second = selected_projection(1, true, 0x100, "UU");
        second.qname = b"different_qname".to_vec();
        let mut metrics = SamReportingMetrics::unpaired();

        assert_record_group_error_preserves_metrics(
            &normalized.pairs[0],
            &[first, second],
            &mut metrics,
            "unpaired projections have different query names",
        );
    }

    #[test]
    fn renders_four_selected_paired_projections_in_cxx_append_order() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let mut projections = [
            positioned_selected_projection(1, true, 99, "CP", true, 10),
            positioned_selected_projection(2, true, 147, "CP", true, 20),
            positioned_selected_projection(1, false, 99 | 0x100, "CP", false, 30),
            positioned_selected_projection(2, false, 147 | 0x100, "CP", false, 40),
        ];
        let (primary_pair, secondary_pair) = projections.split_at_mut(2);
        let (primary_mate1, primary_mate2) = primary_pair.split_at_mut(1);
        set_reciprocal_runtime_event_ids(&mut primary_mate1[0], &mut primary_mate2[0], 10, 11);
        let (secondary_mate1, secondary_mate2) = secondary_pair.split_at_mut(1);
        set_reciprocal_runtime_event_ids(&mut secondary_mate1[0], &mut secondary_mate2[0], 2, 3);
        projections[0].rnext = "primary_mate2".to_string();
        projections[0].pnext = 201;
        projections[0].tlen = 301;
        projections[1].rnext = "primary_mate1".to_string();
        projections[1].pnext = 202;
        projections[1].tlen = -301;
        projections[2].rnext = "secondary_mate2".to_string();
        projections[2].pnext = 203;
        projections[2].tlen = 302;
        projections[3].rnext = "secondary_mate1".to_string();
        projections[3].pnext = 204;
        projections[3].tlen = -302;

        let (sam, summary) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &projections,
        )
        .unwrap()
        .expect("supported paired projection output");
        let records = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| {
                let fields = line.split('\t').collect::<Vec<_>>();
                (
                    fields[1].parse::<u16>().unwrap(),
                    fields[3].parse::<u32>().unwrap(),
                    fields[6].to_string(),
                    fields[7].parse::<i64>().unwrap(),
                    fields[8].parse::<i64>().unwrap(),
                    fields
                        .iter()
                        .find_map(|field| field.strip_prefix("YT:Z:"))
                        .unwrap()
                        .to_string(),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(
            records,
            vec![
                (
                    99,
                    10,
                    "primary_mate2".to_string(),
                    201,
                    301,
                    "CP".to_string()
                ),
                (
                    147,
                    20,
                    "primary_mate1".to_string(),
                    202,
                    -301,
                    "CP".to_string()
                ),
                (
                    355,
                    30,
                    "secondary_mate2".to_string(),
                    203,
                    302,
                    "CP".to_string(),
                ),
                (
                    403,
                    40,
                    "secondary_mate1".to_string(),
                    204,
                    -302,
                    "CP".to_string(),
                ),
            ]
        );
        assert!(summary.contains("1 (100.00%) aligned concordantly >1 times"));
    }

    #[test]
    fn paired_atomic_record_group_recomposes_full_ordered_output() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let projections = [
            positioned_selected_projection(1, true, 99, "CP", true, 10),
            positioned_selected_projection(2, false, 147, "CP", true, 20),
            positioned_selected_projection(1, false, 99 | 0x100, "CP", false, 30),
            positioned_selected_projection(2, true, 147 | 0x100, "CP", false, 40),
        ];
        let args = ["hisat2-rs".to_string()];
        let index = projection_index(&"A".repeat(100));

        let full = render_supported_ordered_sam_output(
            &options.align,
            &args,
            &index,
            &normalized,
            &[],
            &projections,
        )
        .unwrap()
        .expect("supported paired projection output");
        let mut metrics = SamReportingMetrics::paired(&options.align);
        let record_group = render_supported_sam_record_group(
            &normalized.pairs[0],
            None,
            &projections,
            false,
            &mut metrics,
        )
        .unwrap();
        let mut recomposed = render_sam_header(&args, &index).unwrap();
        recomposed.push_str(std::str::from_utf8(&record_group).unwrap());

        assert_eq!(full, (recomposed, metrics.render_summary()));
    }

    #[test]
    fn paired_record_group_rejects_multiple_discordant_pairs_without_changing_metrics() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let projections = [
            selected_projection(1, true, 97, "DP"),
            selected_projection(2, false, 145, "DP"),
            selected_projection(1, false, 97 | 0x100, "DP"),
            selected_projection(2, true, 145 | 0x100, "DP"),
        ];
        let mut metrics = SamReportingMetrics::paired(&options.align);

        assert_record_group_error_preserves_metrics(
            &normalized.pairs[0],
            &projections,
            &mut metrics,
            "discordant projection group must contain exactly one pair",
        );
    }

    #[test]
    fn renders_cross_reference_pair_from_materialized_projection_fields() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let mut index = projection_index(&"A".repeat(100));
        index.refnames = vec!["ref1".to_string(), "ref2".to_string()];
        index.ftab.as_mut().unwrap().plen = vec![100, 100];

        let mut mate1 = positioned_selected_projection(1, true, 97, "DP", true, 10);
        mate1.ref_id = 0;
        mate1.rname = "ref1".to_string();
        mate1.rnext = "ref2".to_string();
        mate1.pnext = 70;
        mate1.tlen = 0;
        let mut mate2 = positioned_selected_projection(2, false, 145, "DP", true, 70);
        mate2.ref_id = 1;
        mate2.rname = "ref2".to_string();
        mate2.rnext = "ref1".to_string();
        mate2.pnext = 10;
        mate2.tlen = 0;

        let (sam, _) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &index,
            &normalized,
            &[],
            &[mate1, mate2],
        )
        .unwrap()
        .expect("cross-reference paired projection output");
        let records = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| {
                let fields = line.split('\t').collect::<Vec<_>>();
                (
                    fields[1].parse::<u16>().unwrap(),
                    fields[2].to_string(),
                    fields[3].parse::<u32>().unwrap(),
                    fields[6].to_string(),
                    fields[7].parse::<i64>().unwrap(),
                    fields[8].parse::<i64>().unwrap(),
                    fields
                        .iter()
                        .find_map(|field| field.strip_prefix("YT:Z:"))
                        .unwrap()
                        .to_string(),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(
            records,
            vec![
                (
                    97,
                    "ref1".to_string(),
                    10,
                    "ref2".to_string(),
                    70,
                    0,
                    "DP".to_string()
                ),
                (
                    145,
                    "ref2".to_string(),
                    70,
                    "ref1".to_string(),
                    10,
                    0,
                    "DP".to_string()
                ),
            ]
        );
    }

    #[test]
    fn renders_arbitrary_unpaired_projection_from_authoritative_fields() {
        let options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let mut normalized = selected_projection_input(false);
        normalized.pairs[0].mate1.name = "arbitrary/1 extra".into();
        normalized.pairs[0].mate1.sequence = "GATTACA".to_string();
        normalized.pairs[0].mate1.qualities = "ABCDEFG".into();

        let mut projection = positioned_selected_projection(1, false, 16, "UU", true, 47);
        projection.read_name = "arbitrary/1 extra".into();
        projection.qname = b"arbitrary".to_vec();
        projection.paired = false;
        projection.cigar = "7M".to_string();
        projection.rnext = "*".to_string();
        projection.pnext = 0;
        projection.tlen = 0;
        projection.seq = "TGTAATC".to_string();
        projection.qual = "GFEDCBA".into();
        projection.md = "7".to_string();

        let (sam, summary) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &[projection],
        )
        .unwrap()
        .expect("reportable input must produce SAM output");
        let record = sam.lines().find(|line| !line.starts_with('@')).unwrap();
        let fields = record.split('\t').collect::<Vec<_>>();

        assert_eq!(
            &fields[..11],
            &[
                "arbitrary",
                "16",
                "ref",
                "47",
                "60",
                "7M",
                "*",
                "0",
                "0",
                "TGTAATC",
                "GFEDCBA"
            ]
        );
        assert!(summary.contains("1 (100.00%) aligned exactly 1 time"));
    }

    #[test]
    fn duplicate_local_rdids_and_sequences_are_dispatched_by_occurrence() {
        let options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let mut normalized = selected_projection_input(false);
        normalized.pairs[0].mate1.sequence = "ACACACAC".to_string();
        normalized.pairs[0].mate1.qualities = "IIIIIIII".into();
        let mut second = normalized.pairs[0].clone();
        second.occurrence_key = OccurrenceKey(1);
        normalized.pairs.push(second);

        let mut first = positioned_selected_projection(1, true, 0, "UU", true, 11);
        first.paired = false;
        first.cigar = "8M".to_string();
        first.rnext = "*".to_string();
        first.seq = "ACACACAC".to_string();
        first.qual = "IIIIIIII".into();
        first.md = "8".to_string();
        let mut second = first.clone();
        second.occurrence_key = OccurrenceKey(1);
        second.ref_off = 72;
        second.pos = 73;

        let (sam, _) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &[first, second],
        )
        .unwrap()
        .expect("duplicate-sequence reads must produce SAM output");
        let positions = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| line.split('\t').nth(3).unwrap().parse::<u32>().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(positions, vec![11, 73]);
    }

    #[test]
    fn renders_arbitrary_paired_projection_without_fixture_acceptance() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let mut normalized = selected_projection_input(true);
        normalized.pairs[0].mate1.sequence = "AACCGGT".to_string();
        normalized.pairs[0].mate1.qualities = "1234567".into();
        let mate2 = normalized.pairs[0].mate2.as_mut().unwrap();
        mate2.sequence = "TTGCAAC".to_string();
        mate2.qualities = "7654321".into();

        let mut mate1 = positioned_selected_projection(1, true, 99, "CP", true, 17);
        mate1.cigar = "7M".to_string();
        mate1.pnext = 61;
        mate1.tlen = 51;
        mate1.seq = "AACCGGT".to_string();
        mate1.qual = "1234567".into();
        mate1.md = "7".to_string();
        let mut mate2 = positioned_selected_projection(2, false, 147, "CP", true, 61);
        mate2.cigar = "7M".to_string();
        mate2.pnext = 17;
        mate2.tlen = -51;
        mate2.seq = "GTTGCAA".to_string();
        mate2.qual = "1234567".into();
        mate2.md = "7".to_string();

        let (sam, summary) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &[mate1, mate2],
        )
        .unwrap()
        .expect("reportable paired input must produce SAM output");
        let records = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| {
                let fields = line.split('\t').collect::<Vec<_>>();
                (
                    fields[1].to_string(),
                    fields[3].to_string(),
                    fields[9].to_string(),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(
            records,
            vec![
                ("99".to_string(), "17".to_string(), "AACCGGT".to_string()),
                ("147".to_string(), "61".to_string(), "GTTGCAA".to_string())
            ]
        );
        assert!(summary.contains("1 (100.00%) aligned concordantly exactly 1 time"));
    }

    #[test]
    fn reportable_input_without_projections_renders_unmapped_records() {
        let unpaired_options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let unpaired = selected_projection_input(false);
        let (single_sam, single_summary) = render_supported_ordered_sam_output(
            &unpaired_options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &unpaired,
            &[],
            &[],
        )
        .unwrap()
        .expect("nonempty unpaired input must not yield successful empty SAM");
        assert_eq!(
            single_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .count(),
            1
        );
        assert!(single_sam.contains("\t4\t*\t0\t0\t*\t*\t0\t0\t"));
        assert!(single_summary.contains("1 (100.00%) aligned 0 times"));

        let paired_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let paired = selected_projection_input(true);
        let (paired_sam, paired_summary) = render_supported_ordered_sam_output(
            &paired_options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &paired,
            &[],
            &[],
        )
        .unwrap()
        .expect("nonempty paired input must not yield successful empty SAM");
        let flags = paired_sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| line.split('\t').nth(1).unwrap().parse::<u16>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(flags, vec![77, 141]);
        assert!(paired_summary.contains("2 (100.00%) aligned 0 times"));
    }

    #[test]
    fn authoritative_no_hit_finish_advances_reporting_metrics() {
        let unpaired = selected_projection_input(false);
        let mut unpaired_metrics = SamReportingMetrics::unpaired();
        let no_hit = RuntimeReportingReport {
            nconcord: 0,
            ndiscord: 0,
            nunpair1: 0,
            nunpair2: 0,
            nunpair_repeat1: 0,
            nunpair_repeat2: 0,
            pair_max: false,
            unpair1_max: false,
            unpair2_max: false,
            selected1: 0,
            selected2: 0,
        };
        unpaired_metrics
            .record_runtime_finish(&unpaired.pairs[0], no_hit)
            .unwrap();

        assert_eq!(unpaired_metrics.completed_read_groups(), 1);
        assert_eq!(
            unpaired_metrics.render_summary(),
            render_unpaired_single_read_summary(1, 0)
        );

        let paired_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let paired = selected_projection_input(true);
        let mut paired_metrics = SamReportingMetrics::paired(&paired_options.align);
        paired_metrics
            .record_runtime_finish(&paired.pairs[0], no_hit)
            .unwrap();

        assert_eq!(paired_metrics.completed_read_groups(), 1);
        assert_eq!(
            paired_metrics.render_summary(),
            render_paired_no_hit_summary(1)
        );
    }

    #[test]
    fn no_unal_suppresses_no_hit_records_without_changing_summaries() {
        let index = projection_index(&"A".repeat(100));
        let args = ["hisat2-rs".to_string()];

        let unpaired_options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let unpaired_no_unal_options =
            crate::cli::parse_align_args(["hisat2-rs", "--no-unal", "-x", "idx", "-U", "reads.fq"])
                .unwrap();
        let reordered_unpaired_no_unal_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "--no-unal",
            "--reorder",
            "-p",
            "2",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();
        let unpaired = selected_projection_input(false);
        let (default_single_sam, default_single_summary) = render_supported_ordered_sam_output(
            &unpaired_options.align,
            &args,
            &index,
            &unpaired,
            &[],
            &[],
        )
        .unwrap()
        .expect("default single-end no-hit output");
        let (suppressed_single_sam, suppressed_single_summary) =
            render_supported_ordered_sam_output_with_no_unal(
                &unpaired_no_unal_options.align,
                &args,
                &index,
                &unpaired,
                &[],
                &[],
                unpaired_no_unal_options.no_unal,
            )
            .unwrap()
            .expect("suppressed single-end no-hit output");
        let (reordered_single_sam, reordered_single_summary) =
            render_supported_ordered_sam_output_with_no_unal(
                &reordered_unpaired_no_unal_options.align,
                &args,
                &index,
                &unpaired,
                &[],
                &[],
                reordered_unpaired_no_unal_options.no_unal,
            )
            .unwrap()
            .expect("reordered suppressed single-end no-hit output");

        assert_eq!(default_single_summary, suppressed_single_summary);
        assert_eq!(reordered_single_summary, suppressed_single_summary);
        assert_eq!(reordered_single_sam, suppressed_single_sam);
        assert_eq!(
            default_single_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .count(),
            1
        );
        assert_eq!(
            suppressed_single_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .count(),
            0
        );

        let paired_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let paired_no_unal_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "--no-unal",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let reordered_paired_no_unal_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "--no-unal",
            "--reorder",
            "-p",
            "2",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let paired = selected_projection_input(true);
        let (default_paired_sam, default_paired_summary) = render_supported_ordered_sam_output(
            &paired_options.align,
            &args,
            &index,
            &paired,
            &[],
            &[],
        )
        .unwrap()
        .expect("default paired no-hit output");
        let (suppressed_paired_sam, suppressed_paired_summary) =
            render_supported_ordered_sam_output_with_no_unal(
                &paired_no_unal_options.align,
                &args,
                &index,
                &paired,
                &[],
                &[],
                paired_no_unal_options.no_unal,
            )
            .unwrap()
            .expect("suppressed paired no-hit output");
        let (reordered_paired_sam, reordered_paired_summary) =
            render_supported_ordered_sam_output_with_no_unal(
                &reordered_paired_no_unal_options.align,
                &args,
                &index,
                &paired,
                &[],
                &[],
                reordered_paired_no_unal_options.no_unal,
            )
            .unwrap()
            .expect("reordered suppressed paired no-hit output");

        assert_eq!(default_paired_summary, suppressed_paired_summary);
        assert_eq!(reordered_paired_summary, suppressed_paired_summary);
        assert_eq!(reordered_paired_sam, suppressed_paired_sam);
        assert_eq!(
            default_paired_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .count(),
            2
        );
        assert_eq!(
            suppressed_paired_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .count(),
            0
        );
    }

    #[test]
    fn no_unal_keeps_mapped_mate_records_and_pair_fields_unchanged() {
        let default_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let no_unal_options = crate::cli::parse_align_args([
            "hisat2-rs",
            "--no-unal",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let index = projection_index(&"A".repeat(100));
        let args = ["hisat2-rs".to_string()];

        for projection in [
            positioned_selected_projection(1, true, 73, "UP", true, 10),
            positioned_selected_projection(2, false, 137, "UP", true, 20),
        ] {
            let (default_sam, default_summary) = render_supported_ordered_sam_output(
                &default_options.align,
                &args,
                &index,
                &normalized,
                &[],
                std::slice::from_ref(&projection),
            )
            .unwrap()
            .expect("default one-mapped-mate output");
            let (suppressed_sam, suppressed_summary) =
                render_supported_ordered_sam_output_with_no_unal(
                    &no_unal_options.align,
                    &args,
                    &index,
                    &normalized,
                    &[],
                    std::slice::from_ref(&projection),
                    no_unal_options.no_unal,
                )
                .unwrap()
                .expect("suppressed one-mapped-mate output");
            let default_records = default_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let suppressed_records = suppressed_sam
                .lines()
                .filter(|line| !line.starts_with('@'))
                .map(str::to_owned)
                .collect::<Vec<_>>();

            assert_eq!(default_summary, suppressed_summary);
            assert_eq!(default_records.len(), 2);
            assert_eq!(suppressed_records, default_records[..1]);
            assert_eq!(
                suppressed_records[0]
                    .split('\t')
                    .nth(1)
                    .unwrap()
                    .parse::<u16>()
                    .unwrap(),
                projection.flag
            );
        }
    }

    #[test]
    fn synthetic_single_end_unmapped_record_uses_only_mate_setup_filter_state() {
        let options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let normalized = selected_projection_input(false);
        let mut filtered_setup = selected_projection_setup(false);
        filtered_setup.mate1.score_filter = false;
        filtered_setup.mate1.filter = false;

        let (filtered_sam, _) = render_supported_ordered_sam_output_with_extra_references(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            std::slice::from_ref(&filtered_setup),
            &[],
            &[],
            &[],
        )
        .unwrap()
        .expect("filtered single-end read output");
        let filtered_record = filtered_sam
            .lines()
            .find(|line| !line.starts_with('@'))
            .unwrap();
        assert!(filtered_record.ends_with("\tYT:Z:UU\tYF:Z:SC"));
        assert_eq!(filtered_record.matches("YF:Z:").count(), 1);

        let passing_setup = selected_projection_setup(false);
        let (passing_sam, _) = render_supported_ordered_sam_output_with_extra_references(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            std::slice::from_ref(&passing_setup),
            &[],
            &[],
            &[],
        )
        .unwrap()
        .expect("passing single-end read without an alignment");
        let passing_record = passing_sam
            .lines()
            .find(|line| !line.starts_with('@'))
            .unwrap();
        assert!(passing_record.ends_with("\tYT:Z:UU"));
        assert!(!passing_record.contains("\tYF:Z:"));
    }

    #[test]
    fn synthetic_paired_no_hit_records_use_each_mate_setup() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let mut setup = selected_projection_setup(true);
        setup.mate1.n_filter = false;
        setup.mate1.filter = false;
        let mate2 = setup.mate2.as_mut().unwrap();
        mate2.score_filter = false;
        mate2.filter = false;

        let (sam, _) = render_supported_ordered_sam_output_with_extra_references(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            std::slice::from_ref(&setup),
            &[],
            &[],
            &[],
        )
        .unwrap()
        .expect("filtered paired no-hit output");
        let records = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .collect::<Vec<_>>();

        assert_eq!(records.len(), 2);
        assert!(records[0].starts_with("rf_dp\t77\t"));
        assert!(records[0].ends_with("\tYT:Z:UP\tYF:Z:NS"));
        assert!(records[1].starts_with("rf_dp\t141\t"));
        assert!(records[1].ends_with("\tYT:Z:UP\tYF:Z:SC"));
    }

    #[test]
    fn synthetic_unmapped_mate_uses_its_own_setup_when_one_mate_survives() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let mut setup = selected_projection_setup(true);
        setup.mate1.n_filter = false;
        setup.mate1.filter = false;
        let mate2_setup = setup.mate2.as_mut().unwrap();
        mate2_setup.qc_filter = false;
        mate2_setup.filter = false;
        let index = projection_index(&"A".repeat(100));

        let mate1_projection = positioned_selected_projection(1, true, 73, "UP", true, 10);
        let (mate1_sam, _) = render_supported_ordered_sam_output_with_extra_references(
            &options.align,
            &["hisat2-rs".to_string()],
            &index,
            &normalized,
            std::slice::from_ref(&setup),
            &[],
            &[mate1_projection],
            &[],
        )
        .unwrap()
        .expect("mate 1 survivor output");
        let mate1_records = mate1_sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .collect::<Vec<_>>();
        assert_eq!(mate1_records.len(), 2);
        assert!(!mate1_records[0].contains("\tYF:Z:"));
        assert!(mate1_records[1].starts_with("rf_dp\t133\t"));
        assert!(mate1_records[1].ends_with("\tYT:Z:UP\tYF:Z:QC"));

        let mate2_projection = positioned_selected_projection(2, false, 137, "UP", true, 20);
        let (mate2_sam, _) = render_supported_ordered_sam_output_with_extra_references(
            &options.align,
            &["hisat2-rs".to_string()],
            &index,
            &normalized,
            std::slice::from_ref(&setup),
            &[],
            &[mate2_projection],
            &[],
        )
        .unwrap()
        .expect("mate 2 survivor output");
        let mate2_records = mate2_sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .collect::<Vec<_>>();
        assert_eq!(mate2_records.len(), 2);
        assert!(!mate2_records[0].contains("\tYF:Z:"));
        assert!(mate2_records[1].starts_with("rf_dp\t69\t"));
        assert!(mate2_records[1].ends_with("\tYT:Z:UP\tYF:Z:NS"));
    }

    #[test]
    fn reverse_mapped_unpaired_selection_keeps_cpp_unmapped_mate_flag() {
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let normalized = selected_projection_input(true);
        let primary = positioned_selected_projection(1, false, 89, "UP", true, 10);
        let secondary = positioned_selected_projection(1, false, 89 | 0x100, "UP", false, 30);

        let (sam, summary) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &[primary, secondary],
        )
        .unwrap()
        .expect("paired projection output");
        let flags = sam
            .lines()
            .filter(|line| !line.starts_with('@'))
            .map(|line| line.split('\t').nth(1).unwrap().parse::<u16>().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(flags, vec![89, 89 | 0x100, 133]);
        assert!(summary.contains("1 (50.00%) aligned 0 times"));
        assert!(summary.contains("1 (50.00%) aligned >1 times"));
    }

    #[test]
    fn empty_input_still_renders_header_and_zero_read_summary() {
        let options =
            crate::cli::parse_align_args(["hisat2-rs", "-x", "idx", "-U", "reads.fq"]).unwrap();
        let normalized = NormalizedInput {
            read_format: crate::cli::ReadFormat::Fastq,
            pairs: Vec::new(),
        };

        let (sam, summary) = render_supported_ordered_sam_output(
            &options.align,
            &["hisat2-rs".to_string()],
            &projection_index(&"A".repeat(100)),
            &normalized,
            &[],
            &[],
        )
        .unwrap()
        .expect("empty input still emits the C++ header and summary");

        assert!(sam.starts_with("@HD\tVN:1.0\tSO:unsorted\n"));
        assert_eq!(summary, "0 reads\n0.00% overall alignment rate\n");
    }

    #[test]
    fn repeat_references_follow_genome_references_in_the_sam_header() {
        let mut index = projection_index(&"A".repeat(100));
        index.refnames[0] = "ref description".to_string();
        let header = render_sam_header_with_extra_references(
            &["hisat2-rs".to_string(), "--repeat".to_string()],
            &index,
            &[("rep1 description", 240), ("rep2 description", 360)],
        )
        .unwrap();

        let sequence_lines = header
            .lines()
            .filter(|line| line.starts_with("@SQ"))
            .collect::<Vec<_>>();
        assert_eq!(
            sequence_lines,
            [
                "@SQ\tSN:ref\tLN:100",
                "@SQ\tSN:rep1\tLN:240",
                "@SQ\tSN:rep2\tLN:360",
            ]
        );
    }

    #[test]
    fn sam_header_preserves_u64_reference_length_above_u32() {
        let reference_len = u64::from(u32::MAX) + 0x1000;
        let index = IndexInfo::<u64> {
            basename: PathBuf::from("projection/index"),
            extension: "ht2l",
            files: Vec::new(),
            metadata: IndexMetadata {
                len: reference_len,
                gbwt_len: reference_len + 1,
                num_nodes: 0,
                line_rate: 6,
                off_rate: 4,
                ftab_chars: 1,
                eftab_len: 0,
                linear_fm: true,
                n_pat: 1,
                n_frag: 1,
            },
            refnames: vec!["large_ref description".to_string()],
            ftab: Some(IndexFtab {
                plen: vec![reference_len],
                rstarts: Vec::new(),
                gbwt: Vec::new(),
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs: Vec::new(),
            }),
            reference: None,
            local_indexes: None,
        };

        let header = render_sam_header(&["hisat2-rs".to_string()], &index).unwrap();

        assert!(header.contains(&format!("@SQ\tSN:large_ref\tLN:{reference_len}\n")));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sam_header_preserves_usize_repeat_reference_length_above_u32() {
        let index = projection_index(&"A".repeat(100));
        let repeat_len = usize::try_from(u64::from(u32::MAX) + 0x1000).unwrap();

        let header = render_sam_header_with_extra_references(
            &["hisat2-rs".to_string(), "--repeat".to_string()],
            &index,
            &[("large_repeat description", repeat_len)],
        )
        .unwrap();

        assert!(header.contains(&format!("@SQ\tSN:large_repeat\tLN:{repeat_len}\n")));
    }

    fn runtime_projection_input(sequence: &str) -> NormalizedInput {
        let mut mate1 = projection_read(sequence);
        mate1.name = "rf_dp".into();
        NormalizedInput {
            read_format: crate::cli::ReadFormat::Fastq,
            pairs: vec![NormalizedPair {
                occurrence_key: TEST_OCCURRENCE_KEY,
                source_id: TEST_SOURCE_ID,
                rdid: 0,
                endid: 0,
                mate1,
                mate2: None,
            }],
        }
    }

    fn runtime_projection_pair_input(sequence: &str) -> NormalizedInput {
        let mut input = runtime_projection_input(sequence);
        let mut mate2 = projection_read(sequence);
        mate2.name = "rf_dp".into();
        mate2.mate = 2;
        mate2.source = PathBuf::from("mate2.fq");
        input.pairs[0].mate2 = Some(mate2);
        input
    }

    fn runtime_reported_hit(terminal_hit: GenomeHit) -> RuntimeReportedHit {
        let aln_edits = terminal_hit.edits.to_vec();
        let event_id = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 0,
        };
        RuntimeReportedHit {
            event_id,
            report: SeedFullReportResult {
                runtime_event_id: Some(event_id),
                occurrence_key: TEST_OCCURRENCE_KEY,
                rdid: 0,
                mate: 1,
                read_name: "rf_dp".into(),
                fw: true,
                read_len: 4,
                dep: 0,
                align_mate: false,
                candidate_index: 0,
                anchors_added: 0,
                hitoff: 0,
                hitlen: 4,
                full_alignment: true,
                ssdb_empty: false,
                redundant: false,
                report_done: false,
                hit_rdoff: 0,
                hit_len: 4,
                hit_trim5: 0,
                hit_trim3: 0,
                hit_ref: 0,
                hit_refoff: 9,
                hit_right_off: 13,
                hit_joined_off: 9,
                hit_score: 0,
                hit_local_score: 0,
                hit_splice_score: 0,
                hit_repeat: false,
                hit_hitcount: 1,
                hit_edit_count: aln_edits.len(),
                hit_gap: None,
                alignment_meta: crate::setup::ReportAlignmentMeta::default(),
                min_score: -30,
                min_intron_len: 20,
                max_intron_len: 500_000,
                sink_unp1_before: 0,
                sink_unp2_before: 0,
                sink_pair_before: 0,
                sink_best_unp1_before: i64::MIN,
                sink_best_unp2_before: i64::MIN,
                sink_best_pair_before: i64::MIN,
                sink_unp1_after: 1,
                sink_unp2_after: 0,
                sink_pair_after: 0,
                sink_best_unp1_after: 0,
                sink_best_unp2_after: i64::MIN,
                sink_best_pair_after: i64::MIN,
                filter_result: "report_recorded",
            },
            terminal_hit,
            aln_edits: Arc::from(aln_edits),
            known_transcripts: false,
            near_splice_sites: false,
        }
    }

    #[test]
    fn runtime_terminal_offset_at_u32_max_renders_pos_4294967296() {
        let reference_offset = u64::from(u32::MAX);
        let mut hit = projection_hit(Orientation::Forward, 0, 4, 0, Vec::new());
        hit.reference.offset = reference_offset;
        let reported = runtime_reported_hit(hit);
        let event_id = reported.event_id;
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.runtime_event_id = Some(event_id);
        projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: None,
            kind: RuntimeSelectedAlignmentKind::Unpaired,
            paired: false,
            primary: true,
            fragment_length: 0,
        });

        apply_runtime_genome_hit_sam_projections(
            std::slice::from_mut(&mut projection),
            &[reported],
            &runtime_projection_input("NNNN"),
            &high_projection_index(reference_offset + 4),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.ref_off, 4_294_967_295);
        assert_eq!(projection.pos, 4_294_967_296);
        let mut sam = Vec::new();
        render_alignment_record(&mut sam, &projection);
        let fields = std::str::from_utf8(&sam)
            .unwrap()
            .split('\t')
            .collect::<Vec<_>>();
        assert_eq!(fields[3], "4294967296");
    }

    #[test]
    fn runtime_high_coordinate_pair_preserves_pnext_and_tlen() {
        let mate1_offset = u64::from(u32::MAX) + 33;
        let mate2_offset = mate1_offset + 100;
        let mate1_id = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 0,
        };
        let mate2_id = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 1,
        };

        let mut mate1_hit = projection_hit(Orientation::Forward, 0, 4, 0, Vec::new());
        mate1_hit.reference.offset = mate1_offset;
        let mut mate2_hit = projection_hit(Orientation::ReverseComplement, 0, 4, 0, Vec::new());
        mate2_hit.reference.offset = mate2_offset;

        let mut mate1_reported = runtime_reported_hit(mate1_hit);
        mate1_reported.event_id = mate1_id;
        mate1_reported.report.runtime_event_id = Some(mate1_id);
        mate1_reported.report.mate = 1;
        let mut mate2_reported = runtime_reported_hit(mate2_hit);
        mate2_reported.event_id = mate2_id;
        mate2_reported.report.runtime_event_id = Some(mate2_id);
        mate2_reported.report.mate = 2;

        let mut mate1_projection = selected_projection(1, true, 99, "CP");
        mate1_projection.runtime_event_id = Some(mate1_id);
        mate1_projection.mate_runtime_event_id = Some(mate2_id);
        mate1_projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: Some(mate2_id),
            kind: RuntimeSelectedAlignmentKind::Concordant,
            paired: true,
            primary: true,
            fragment_length: 104,
        });
        let mut mate2_projection = selected_projection(2, false, 147, "CP");
        mate2_projection.runtime_event_id = Some(mate2_id);
        mate2_projection.mate_runtime_event_id = Some(mate1_id);
        mate2_projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: Some(mate1_id),
            kind: RuntimeSelectedAlignmentKind::Concordant,
            paired: true,
            primary: true,
            fragment_length: -104,
        });
        let mut projections = vec![mate1_projection, mate2_projection];

        apply_runtime_genome_hit_sam_projections(
            &mut projections,
            &[mate1_reported, mate2_reported],
            &runtime_projection_pair_input("NNNN"),
            &high_projection_index(mate2_offset + 4),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projections[0].pos, i64::try_from(mate1_offset + 1).unwrap());
        assert_eq!(
            projections[0].pnext,
            i64::try_from(mate2_offset + 1).unwrap()
        );
        assert_eq!(projections[0].tlen, 104);
        assert_eq!(projections[1].pos, i64::try_from(mate2_offset + 1).unwrap());
        assert_eq!(
            projections[1].pnext,
            i64::try_from(mate1_offset + 1).unwrap()
        );
        assert_eq!(projections[1].tlen, -104);

        let mut sam = Vec::new();
        render_paired_alignment_record(&mut sam, &projections[0], 0);
        render_paired_alignment_record(&mut sam, &projections[1], 0);
        let records = std::str::from_utf8(&sam)
            .unwrap()
            .lines()
            .collect::<Vec<_>>();
        let mate1_fields = records[0].split('\t').collect::<Vec<_>>();
        let mate2_fields = records[1].split('\t').collect::<Vec<_>>();
        assert_eq!(mate1_fields[3], (mate1_offset + 1).to_string());
        assert_eq!(mate1_fields[7], (mate2_offset + 1).to_string());
        assert_eq!(mate1_fields[8], "104");
        assert_eq!(mate2_fields[3], (mate2_offset + 1).to_string());
        assert_eq!(mate2_fields[7], (mate1_offset + 1).to_string());
        assert_eq!(mate2_fields[8], "-104");
    }

    #[test]
    fn applies_unique_runtime_report_hit_projection() {
        let edit = Edit::new(EditKind::Mismatch, 1, b'C', b'T');
        let reported =
            runtime_reported_hit(projection_hit(Orientation::Forward, 0, 4, 0, vec![edit]));
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.runtime_event_id = Some(reported.event_id);
        projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: None,
            kind: RuntimeSelectedAlignmentKind::Unpaired,
            paired: false,
            primary: true,
            fragment_length: 0,
        });
        projection.cigar = "stale".to_string();
        projection.md = "stale".to_string();

        apply_runtime_genome_hit_sam_projections(
            std::slice::from_mut(&mut projection),
            &[reported],
            &runtime_projection_input("ATGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert!(projection.runtime_projected);
        assert_eq!(projection.filter_result, "runtime_genome_hit_projected");
        assert_eq!(projection.cigar, "4M");
        assert_eq!(projection.md, "1C2");
        assert_eq!((projection.xm, projection.nm), (1, 1));
    }

    #[test]
    fn runtime_core_sam_fields_ignore_poisoned_projection_dto() {
        let current_id = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 0,
        };
        let mate_id = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 1,
        };
        let mut current_hit = projection_hit(Orientation::ReverseComplement, 0, 4, 0, Vec::new());
        current_hit.score.alignment = -7;
        let mut mate_hit = projection_hit(Orientation::Forward, 0, 4, 0, Vec::new());
        mate_hit.reference.offset = 4;
        mate_hit.reference.joined_offset = 4;
        mate_hit.score.alignment = -3;
        let current = runtime_reported_hit(current_hit);
        let mut mate = runtime_reported_hit(mate_hit);
        mate.event_id = mate_id;
        mate.report.runtime_event_id = Some(mate_id);
        mate.report.mate = 2;
        let normalized = NormalizedInput {
            read_format: crate::cli::ReadFormat::Fastq,
            pairs: vec![NormalizedPair {
                occurrence_key: TEST_OCCURRENCE_KEY,
                source_id: TEST_SOURCE_ID,
                rdid: 0,
                endid: 0,
                mate1: NormalizedRead {
                    name: "rf_dp".into(),
                    sequence: "AAGC".to_string(),
                    qualities: "ABCD".into(),
                    source: PathBuf::from("mate1.fq"),
                    mate: 1,
                    filter: '?',
                },
                mate2: Some(NormalizedRead {
                    name: "rf_dp".into(),
                    sequence: "TGCA".to_string(),
                    qualities: "EFGH".into(),
                    source: PathBuf::from("mate2.fq"),
                    mate: 2,
                    filter: '?',
                }),
            }],
        };
        let mut projection = selected_projection(1, true, 0, "CP");
        projection.runtime_event_id = Some(current_id);
        projection.mate_runtime_event_id = Some(mate_id);
        projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: Some(mate_id),
            kind: RuntimeSelectedAlignmentKind::Concordant,
            paired: true,
            primary: true,
            fragment_length: -8,
        });
        projection.fw = true;
        projection.flag = 0;
        projection.ref_id = 99;
        projection.hit_repeat = true;
        projection.rname = "poison".to_string();
        projection.ref_off = 999;
        projection.pos = 1_000;
        projection.rnext = "poison-mate".to_string();
        projection.mate_ref_id = Some(88);
        projection.mate_hit_repeat = true;
        projection.pnext = 777;
        projection.tlen = 666;
        projection.seq = "POISON".to_string();
        projection.qual = "POISON".into();
        projection.as_score = 555;
        projection.cigar = "POISON".to_string();
        projection.md = "POISON".to_string();
        projection.xn = 111;
        projection.xm = 222;
        projection.xo = 333;
        projection.xg = 444;
        projection.nm = 555;
        projection.xs_a = "POISON".to_string();
        projection.zs_tag = Some("POISON".to_string());

        apply_runtime_genome_hit_sam_projections(
            std::slice::from_mut(&mut projection),
            &[current, mate],
            &normalized,
            &projection_index("GCTTTGCA"),
            &projection_alt_db(&[]),
        )
        .unwrap();

        assert_eq!(projection.fw, false);
        assert_eq!(projection.flag, 0x53);
        assert_eq!(
            (projection.ref_id, projection.ref_off, projection.pos),
            (0, 0, 1)
        );
        assert!(!projection.hit_repeat);
        assert_eq!(projection.rname, "ref");
        assert_eq!(projection.rnext, "=");
        assert_eq!(projection.mate_ref_id, Some(0));
        assert!(!projection.mate_hit_repeat);
        assert_eq!(projection.pnext, 5);
        assert_eq!(projection.tlen, -8);
        assert_eq!(projection.seq, "GCTT");
        assert_eq!(projection.qual, "DCBA");
        assert_eq!(projection.as_score, -7);
        assert_eq!(projection.cigar, "4M");
        assert_eq!(projection.md, "4");
        assert_eq!(projection.xn, 0);
        assert_eq!(projection.xm, 0);
        assert_eq!(projection.xo, 0);
        assert_eq!(projection.xg, 0);
        assert_eq!(projection.nm, 0);
        assert_eq!(projection.xs_a, "");
        assert_eq!(projection.zs_tag, None);
    }

    #[test]
    fn selected_runtime_projection_without_event_id_is_error() {
        let reported =
            runtime_reported_hit(projection_hit(Orientation::Forward, 0, 4, 0, Vec::new()));
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: None,
            kind: RuntimeSelectedAlignmentKind::Unpaired,
            paired: false,
            primary: true,
            fragment_length: 0,
        });
        projection.cigar = "compat-fallback".to_string();
        projection.md = "compat-fallback".to_string();

        let error = apply_runtime_genome_hit_sam_projections(
            std::slice::from_mut(&mut projection),
            &[reported],
            &runtime_projection_input("ACGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&[]),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            SamOutputError::InconsistentSelectedProjection {
                rdid: 0,
                reason: "authoritative runtime record has no event ID",
            }
        ));
        assert!(!projection.runtime_projected);
        assert_eq!(projection.cigar, "compat-fallback");
        assert_eq!(projection.md, "compat-fallback");
    }

    #[test]
    fn selects_runtime_report_by_event_id_with_distinct_terminal_edits() {
        let mismatch = Edit::new(EditKind::Mismatch, 1, b'C', b'T');
        let alt_mismatch = mismatch.clone().with_alt_id(Some(0));
        let mut reported_hits = [
            runtime_reported_hit(projection_hit(
                Orientation::Forward,
                0,
                4,
                0,
                vec![mismatch],
            )),
            runtime_reported_hit(projection_hit(
                Orientation::Forward,
                0,
                4,
                0,
                vec![alt_mismatch],
            )),
        ];
        reported_hits[1].event_id.ordinal = 1;
        reported_hits[1].report.runtime_event_id = Some(reported_hits[1].event_id);
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.runtime_event_id = Some(reported_hits[1].event_id);
        projection.runtime_selected_sam = Some(RuntimeSelectedSamState {
            mate_event_id: None,
            kind: RuntimeSelectedAlignmentKind::Unpaired,
            paired: false,
            primary: true,
            fragment_length: 0,
        });
        projection.cigar = "stale".to_string();
        projection.md = "stale".to_string();

        apply_runtime_genome_hit_sam_projections(
            std::slice::from_mut(&mut projection),
            &reported_hits,
            &runtime_projection_input("ATGT"),
            &projection_index("ACGT"),
            &projection_alt_db(&["rs1"]),
        )
        .unwrap();

        assert!(projection.runtime_projected);
        assert_eq!(projection.filter_result, "runtime_genome_hit_projected");
        assert_eq!(projection.cigar, "4M");
        assert_eq!(projection.md, "1C2");
        assert_eq!(projection.zs_tag.as_deref(), Some("1|S|rs1"));
    }

    #[test]
    fn paired_contract_preserves_projected_reverse_forward_discordant_pair() {
        let mate1 = NormalizedRead {
            name: "rf_dp".into(),
            sequence: "ACGT".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate1.fq"),
            mate: 1,
            filter: '?',
        };
        let mate2 = NormalizedRead {
            name: "rf_dp".into(),
            sequence: "TGCA".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate2.fq"),
            mate: 2,
            filter: '?',
        };
        let _pair = NormalizedPair {
            occurrence_key: TEST_OCCURRENCE_KEY,
            source_id: TEST_SOURCE_ID,
            rdid: 0,
            endid: 0,
            mate1,
            mate2: Some(mate2.clone()),
        };
        let mate1_projection = selected_projection(1, false, 81, "DP");
        let mate2_projection = selected_projection(2, true, 161, "DP");

        assert_eq!(
            paired_alignment_contract(&mate1_projection, &mate2_projection),
            Some("DP")
        );
    }

    fn set_reciprocal_runtime_event_ids(
        mate1_projection: &mut SelectedSamProjectionResult,
        mate2_projection: &mut SelectedSamProjectionResult,
        mate1_ordinal: usize,
        mate2_ordinal: usize,
    ) {
        let mate1_event_id = runtime_event_id(mate1_projection.occurrence_key, mate1_ordinal);
        let mate2_event_id = runtime_event_id(mate2_projection.occurrence_key, mate2_ordinal);
        mate1_projection.runtime_event_id = Some(mate1_event_id);
        mate1_projection.mate_runtime_event_id = Some(mate2_event_id);
        mate2_projection.runtime_event_id = Some(mate2_event_id);
        mate2_projection.mate_runtime_event_id = Some(mate1_event_id);
    }

    fn runtime_event_id(occurrence_key: OccurrenceKey, ordinal: usize) -> RuntimeReportEventId {
        RuntimeReportEventId {
            occurrence_key,
            ordinal,
        }
    }

    fn render_paired_record_group_with_event_hook(
        projections: &[SelectedSamProjectionResult],
    ) -> (String, Vec<RuntimeReportEventId>) {
        let input = selected_projection_input(true);
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let mut record_group = Vec::new();
        let mut metrics = SamReportingMetrics::paired(&options.align);
        let mut appended = Vec::new();

        render_supported_sam_record_group_into_with_event_hook(
            &mut record_group,
            &input.pairs[0],
            None,
            projections,
            false,
            &mut metrics,
            |event_id| appended.push(event_id),
        )
        .unwrap();

        (String::from_utf8(record_group).unwrap(), appended)
    }

    fn sam_record_flags(record_group: &str) -> Vec<u16> {
        record_group
            .lines()
            .map(|record| record.split('\t').nth(1).unwrap().parse().unwrap())
            .collect()
    }

    #[test]
    fn paired_contract_accepts_reciprocal_runtime_event_ids_for_cp() {
        let mut mate1_projection = selected_projection(1, true, 99, "CP");
        let mut mate2_projection = selected_projection(2, false, 147, "CP");
        set_reciprocal_runtime_event_ids(&mut mate1_projection, &mut mate2_projection, 10, 3);

        assert_eq!(
            paired_alignment_contract(&mate1_projection, &mate2_projection),
            Some("CP")
        );
    }

    #[test]
    fn paired_contract_accepts_reciprocal_runtime_event_ids_for_dp() {
        let mut mate1_projection = selected_projection(1, false, 81, "DP");
        let mut mate2_projection = selected_projection(2, true, 161, "DP");
        set_reciprocal_runtime_event_ids(&mut mate1_projection, &mut mate2_projection, 8, 1);

        assert_eq!(
            paired_alignment_contract(&mate1_projection, &mate2_projection),
            Some("DP")
        );
    }

    #[test]
    fn paired_contract_rejects_mixed_one_way_and_crossed_runtime_event_ids() {
        let event0 = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 0,
        };
        let event1 = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 1,
        };
        let event2 = RuntimeReportEventId {
            occurrence_key: TEST_OCCURRENCE_KEY,
            ordinal: 2,
        };

        let mut mixed_mate1 = selected_projection(1, true, 99, "CP");
        let mixed_mate2 = selected_projection(2, false, 147, "CP");
        mixed_mate1.runtime_event_id = Some(event0);
        assert_eq!(paired_alignment_contract(&mixed_mate1, &mixed_mate2), None);

        let mut one_way_mate1 = selected_projection(1, false, 81, "DP");
        let mut one_way_mate2 = selected_projection(2, true, 161, "DP");
        one_way_mate1.runtime_event_id = Some(event0);
        one_way_mate1.mate_runtime_event_id = Some(event1);
        one_way_mate2.runtime_event_id = Some(event1);
        assert_eq!(
            paired_alignment_contract(&one_way_mate1, &one_way_mate2),
            None
        );

        let mut crossed_mate1 = selected_projection(1, true, 99, "CP");
        let mut crossed_mate2 = selected_projection(2, false, 147, "CP");
        crossed_mate1.runtime_event_id = Some(event0);
        crossed_mate1.mate_runtime_event_id = Some(event2);
        crossed_mate2.runtime_event_id = Some(event1);
        crossed_mate2.mate_runtime_event_id = Some(event0);
        assert_eq!(
            paired_alignment_contract(&crossed_mate1, &crossed_mate2),
            None
        );

        let same_local_rdid_mate1 = selected_projection(1, true, 99, "CP");
        let mut different_occurrence_mate2 = selected_projection(2, false, 147, "CP");
        different_occurrence_mate2.occurrence_key = OccurrenceKey(1);
        assert_eq!(
            paired_alignment_contract(&same_local_rdid_mate1, &different_occurrence_mate2),
            None
        );
    }

    #[test]
    fn paired_contract_accepts_projected_read_gap_alignment() {
        let mate1 = NormalizedRead {
            name: "gapped_cp".into(),
            sequence: "ACGT".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate1.fq"),
            mate: 1,
            filter: '?',
        };
        let mate2 = NormalizedRead {
            name: "gapped_cp".into(),
            sequence: "TGCA".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate2.fq"),
            mate: 2,
            filter: '?',
        };
        let _pair = NormalizedPair {
            occurrence_key: TEST_OCCURRENCE_KEY,
            source_id: TEST_SOURCE_ID,
            rdid: 0,
            endid: 0,
            mate1,
            mate2: Some(mate2.clone()),
        };
        let mut mate1_projection = selected_projection(1, false, 83, "CP");
        mate1_projection.qname = b"gapped_cp".to_vec();
        mate1_projection.xo = 1;
        mate1_projection.xg = 1;
        mate1_projection.nm = 2;
        let mut mate2_projection = selected_projection(2, true, 163, "CP");
        mate2_projection.qname = b"gapped_cp".to_vec();

        assert_eq!(
            paired_alignment_contract(&mate1_projection, &mate2_projection),
            Some("CP")
        );
    }

    #[test]
    fn paired_contract_accepts_source_metadata_nh_greater_than_one() {
        let mate1 = NormalizedRead {
            name: "source_nh".into(),
            sequence: "ACGT".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate1.fq"),
            mate: 1,
            filter: '?',
        };
        let mate2 = NormalizedRead {
            name: "source_nh".into(),
            sequence: "TGCA".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("mate2.fq"),
            mate: 2,
            filter: '?',
        };
        let _pair = NormalizedPair {
            occurrence_key: TEST_OCCURRENCE_KEY,
            source_id: TEST_SOURCE_ID,
            rdid: 0,
            endid: 0,
            mate1,
            mate2: Some(mate2.clone()),
        };
        let mut mate1_projection = selected_projection(1, true, 99, "CP");
        mate1_projection.qname = b"source_nh".to_vec();
        mate1_projection.nh = 2;
        let mut mate2_projection = selected_projection(2, false, 147, "CP");
        mate2_projection.qname = b"source_nh".to_vec();
        mate2_projection.nh = 2;

        assert_eq!(
            paired_alignment_contract(&mate1_projection, &mate2_projection),
            Some("CP")
        );
    }

    #[test]
    fn renders_supported_single_end_sam_output() {
        let index = IndexInfo {
            basename: PathBuf::from("example/index/22_20-21M_snp"),
            extension: "ht2",
            files: Vec::new(),
            metadata: IndexMetadata {
                len: 900_000,
                gbwt_len: 900_001,
                num_nodes: 0,
                line_rate: 6,
                off_rate: 4,
                ftab_chars: 10,
                eftab_len: 0,
                linear_fm: false,
                n_pat: 1,
                n_frag: 1,
            },
            refnames: vec!["22:20000001-21000000".to_string()],
            reference: None,
            ftab: Some(IndexFtab {
                plen: vec![1_000_000],
                rstarts: Vec::new(),
                gbwt: Vec::new(),
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs: Vec::new(),
            }),
            local_indexes: None,
        };
        let projection = SelectedSamProjectionResult {
            runtime_event_id: None,
            mate_runtime_event_id: None,
            runtime_selected_sam: None,
            occurrence_key: TEST_OCCURRENCE_KEY,
            rdid: 0,
            mate: 1,
            read_name: "r20".into(),
            qname: b"r20".to_vec(),
            paired: false,
            primary: true,
            fw: true,
            flag: 0,
            ref_id: 0,
            hit_repeat: false,
            rname: "22:20000001-21000000".to_string(),
            ref_off: 0,
            pos: 1,
            mapq: 60,
            min_score: -4,
            perfect_score: 0,
            best_mate_score: 0,
            second_mate_score: None,
            best_paired_score: None,
            second_paired_score: None,
            cigar: "20M".to_string(),
            rnext: "*".to_string(),
            mate_ref_id: None,
            mate_hit_repeat: false,
            pnext: 0,
            tlen: 0,
            seq: "TGGGAAGGTGGGGAGGTGCT".to_string(),
            qual: "IIIIIIIIIIIIIIIIIIII".into(),
            as_score: 0,
            xn: 0,
            xm: 0,
            xo: 0,
            xg: 0,
            nm: 0,
            md: "20".to_string(),
            yt: "UU",
            nh: 1,
            zs_valid: false,
            zs_score: 0,
            xs_a: String::new(),
            zs_tag: None,
            runtime_projected: false,
            num_alns1: 1,
            num_alns2: 0,
            num_alns_paired: 0,
            filter_result: "sam_projected",
            random_seed: 0,
            show_rand_seed: false,
        };

        let sam = render_sam_output(
            &[
                "./hisat2-align-s".to_string(),
                "--wrapper".to_string(),
                "basic-0".to_string(),
            ],
            &index,
            &[projection],
        )
        .unwrap();

        assert!(sam.contains("@HD\tVN:1.0\tSO:unsorted\n"));
        assert!(sam.contains("@SQ\tSN:22:20000001-21000000\tLN:1000000\n"));
        assert!(sam.contains(
            "@PG\tID:hisat2\tPN:hisat2\tVN:2.2.2\tCL:\"./hisat2-align-s --wrapper basic-0\"\n"
        ));
        assert!(sam.contains("r20\t0\t22:20000001-21000000\t1\t60\t20M\t*\t0\t0\tTGGGAAGGTGGGGAGGTGCT\tIIIIIIIIIIIIIIIIIIII\tAS:i:0\tXN:i:0\tXM:i:0\tXO:i:0\tXG:i:0\tNM:i:0\tMD:Z:20\tYT:Z:UU\tNH:i:1\n"));
    }

    #[test]
    fn renders_spliced_projection_strand_tag() {
        let index = IndexInfo {
            basename: PathBuf::from("example/index/22_20-21M_snp"),
            extension: "ht2",
            files: Vec::new(),
            metadata: IndexMetadata {
                len: 900_000,
                gbwt_len: 900_001,
                num_nodes: 0,
                line_rate: 6,
                off_rate: 4,
                ftab_chars: 10,
                eftab_len: 0,
                linear_fm: false,
                n_pat: 1,
                n_frag: 1,
            },
            refnames: vec!["22:20000001-21000000".to_string()],
            reference: None,
            ftab: Some(IndexFtab {
                plen: vec![1_000_000],
                rstarts: Vec::new(),
                gbwt: Vec::new(),
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs: Vec::new(),
            }),
            local_indexes: None,
        };
        let mut projection = selected_projection(1, true, 0, "UU");
        projection.paired = false;
        projection.rname = "22:20000001-21000000".to_string();
        projection.ref_off = 0;
        projection.pos = 1;
        projection.cigar = "12M80N12M".to_string();
        projection.rnext = "*".to_string();
        projection.pnext = 0;
        projection.tlen = 0;
        projection.seq = "ACGTACGTACGTACGTACGTACGT".to_string();
        projection.qual = "IIIIIIIIIIIIIIIIIIIIIIII".into();
        projection.md = "24".to_string();
        projection.xs_a = "+".to_string();

        let sam = render_sam_output(&["hisat2-rs".to_string()], &index, &[projection]).unwrap();

        assert!(sam.contains("\tYT:Z:UU\tXS:A:+\tNH:i:1\n"));
    }

    #[test]
    fn renders_supported_unmapped_single_end_sam_output() {
        let index = IndexInfo {
            basename: PathBuf::from("example/index/22_20-21M_snp"),
            extension: "ht2",
            files: Vec::new(),
            metadata: IndexMetadata {
                len: 900_000,
                gbwt_len: 900_001,
                num_nodes: 0,
                line_rate: 6,
                off_rate: 4,
                ftab_chars: 10,
                eftab_len: 0,
                linear_fm: false,
                n_pat: 1,
                n_frag: 1,
            },
            refnames: vec!["22:20000001-21000000".to_string()],
            reference: None,
            ftab: Some(IndexFtab {
                plen: vec![1_000_000],
                rstarts: Vec::new(),
                gbwt: Vec::new(),
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs: Vec::new(),
            }),
            local_indexes: None,
        };
        let read = NormalizedRead {
            name: "r1".into(),
            sequence: "ACGTACGTACGT".to_string(),
            qualities: "IIIIIIIIIIII".into(),
            source: PathBuf::from("reads.fq"),
            mate: 1,
            filter: '?',
        };

        let sam = render_unmapped_sam_output(
            &[
                "./hisat2-align-s".to_string(),
                "--wrapper".to_string(),
                "basic-0".to_string(),
            ],
            &index,
            &read,
        )
        .unwrap();

        assert!(sam.contains("@HD\tVN:1.0\tSO:unsorted\n"));
        assert!(sam.contains("@SQ\tSN:22:20000001-21000000\tLN:1000000\n"));
        assert!(sam.contains(
            "@PG\tID:hisat2\tPN:hisat2\tVN:2.2.2\tCL:\"./hisat2-align-s --wrapper basic-0\"\n"
        ));
        assert!(sam.contains("r1\t4\t*\t0\t0\t*\t*\t0\t0\tACGTACGTACGT\tIIIIIIIIIIII\tYT:Z:UU\n"));
        assert_eq!(
            render_unpaired_single_read_summary(1, 0),
            "1 reads; of these:\n  1 (100.00%) were unpaired; of these:\n    1 (100.00%) aligned 0 times\n    0 (0.00%) aligned exactly 1 time\n    0 (0.00%) aligned >1 times\n0.00% overall alignment rate\n"
        );
    }

    #[test]
    fn paired_summary_reports_discordant_and_mixed_sections() {
        assert_eq!(
            render_paired_summary_with_counts(4, 1, 1, 1, 1, 0, true, true),
            "4 reads; of these:\n  4 (100.00%) were paired; of these:\n    2 (50.00%) aligned concordantly 0 times\n    1 (25.00%) aligned concordantly exactly 1 time\n    1 (25.00%) aligned concordantly >1 times\n    ----\n    2 pairs aligned concordantly 0 times; of these:\n      1 (50.00%) aligned discordantly 1 time\n    ----\n    1 pairs aligned 0 times concordantly or discordantly; of these:\n      2 mates make up the pairs; of these:\n        1 (50.00%) aligned 0 times\n        1 (50.00%) aligned exactly 1 time\n        0 (0.00%) aligned >1 times\n87.50% overall alignment rate\n"
        );
    }

    #[test]
    fn paired_summary_reports_only_discordant_section() {
        assert_eq!(
            render_paired_summary_with_counts(4, 1, 1, 1, 1, 0, true, false),
            "4 reads; of these:\n  4 (100.00%) were paired; of these:\n    2 (50.00%) aligned concordantly 0 times\n    1 (25.00%) aligned concordantly exactly 1 time\n    1 (25.00%) aligned concordantly >1 times\n    ----\n    2 pairs aligned concordantly 0 times; of these:\n      1 (50.00%) aligned discordantly 1 time\n87.50% overall alignment rate\n"
        );
    }

    #[test]
    fn paired_summary_reports_only_mixed_section() {
        assert_eq!(
            render_paired_summary_with_counts(4, 1, 1, 1, 1, 0, false, true),
            "4 reads; of these:\n  4 (100.00%) were paired; of these:\n    2 (50.00%) aligned concordantly 0 times\n    1 (25.00%) aligned concordantly exactly 1 time\n    1 (25.00%) aligned concordantly >1 times\n    ----\n    1 pairs aligned 0 times concordantly or discordantly; of these:\n      2 mates make up the pairs; of these:\n        1 (50.00%) aligned 0 times\n        1 (50.00%) aligned exactly 1 time\n        0 (0.00%) aligned >1 times\n87.50% overall alignment rate\n"
        );
    }

    #[test]
    fn paired_summary_omits_discordant_and_mixed_sections() {
        assert_eq!(
            render_paired_summary_with_counts(4, 1, 1, 1, 1, 0, false, false),
            "4 reads; of these:\n  4 (100.00%) were paired; of these:\n    2 (50.00%) aligned concordantly 0 times\n    1 (25.00%) aligned concordantly exactly 1 time\n    1 (25.00%) aligned concordantly >1 times\n87.50% overall alignment rate\n"
        );
    }

    #[test]
    fn mixed_summary_matches_cpp_reporting_metrics_format() {
        let metrics = SamReportingMetrics {
            counts: SamReportingCounts {
                unpaired_reads: 2,
                unpaired_aligned_exactly_one: 1,
                unpaired_aligned_more_than_one: 0,
                pairs: 4,
                concordant_exactly_one: 1,
                concordant_more_than_one: 1,
                discordant_one: 1,
                unpaired_mates_exactly_one: 1,
                unpaired_mates_more_than_one: 0,
            },
            perf_counts: PerfReportingCounts::default(),
            report_discordant: true,
            report_mixed: true,
        };

        assert_eq!(
            metrics.render_summary(),
            "6 reads; of these:\n  4 (66.67%) were paired; of these:\n    2 (50.00%) aligned concordantly 0 times\n    1 (25.00%) aligned concordantly exactly 1 time\n    1 (25.00%) aligned concordantly >1 times\n    ----\n    2 pairs aligned concordantly 0 times; of these:\n      1 (50.00%) aligned discordantly 1 time\n    ----\n    1 pairs aligned 0 times concordantly or discordantly; of these:\n      2 mates make up the pairs; of these:\n        1 (50.00%) aligned 0 times\n        1 (50.00%) aligned exactly 1 time\n        0 (0.00%) aligned >1 times\n  2 (33.33%) were unpaired; of these:\n    1 (50.00%) aligned 0 times\n    1 (50.00%) aligned exactly 1 time\n    0 (0.00%) aligned >1 times\n80.00% overall alignment rate\n"
        );
    }

    #[test]
    fn new_unpaired_summary_matches_cpp_format() {
        assert_eq!(
            render_new_unpaired_summary(4, 1, 2),
            "HISAT2 summary stats:\n\tTotal reads: 4\n\t\tAligned 0 time: 1 (25.00%)\n\t\tAligned 1 time: 1 (25.00%)\n\t\tAligned >1 times: 2 (50.00%)\n\tOverall alignment rate: 75.00%\n"
        );
        assert_eq!(
            SamReportingMetrics::unpaired().render_summary_with_style(true),
            "HISAT2 summary stats:\n\tTotal reads: 0\n\t\tAligned 0 time: 0 (0.00%)\n\t\tAligned 1 time: 0 (0.00%)\n\t\tAligned >1 times: 0 (0.00%)\n\tOverall alignment rate: 0.00%\n"
        );
    }

    #[test]
    fn new_paired_summary_matches_cpp_format() {
        assert_eq!(
            render_new_paired_summary(4, 1, 1, 1, 1, 0),
            "HISAT2 summary stats:\n\tTotal pairs: 4\n\t\tAligned concordantly or discordantly 0 time: 1 (25.00%)\n\t\tAligned concordantly 1 time: 1 (25.00%)\n\t\tAligned concordantly >1 times: 1 (25.00%)\n\t\tAligned discordantly 1 time: 1 (25.00%)\n\tTotal unpaired reads: 2\n\t\tAligned 0 time: 1 (50.00%)\n\t\tAligned 1 time: 1 (50.00%)\n\t\tAligned >1 times: 0 (0.00%)\n\tOverall alignment rate: 87.50%\n"
        );
    }

    #[test]
    fn new_mixed_summary_uses_cpp_pair_layout_and_combined_overall_rate() {
        let metrics = SamReportingMetrics {
            counts: SamReportingCounts {
                unpaired_reads: 2,
                unpaired_aligned_exactly_one: 1,
                unpaired_aligned_more_than_one: 0,
                pairs: 4,
                concordant_exactly_one: 1,
                concordant_more_than_one: 1,
                discordant_one: 1,
                unpaired_mates_exactly_one: 1,
                unpaired_mates_more_than_one: 0,
            },
            perf_counts: PerfReportingCounts::default(),
            report_discordant: true,
            report_mixed: true,
        };

        assert_eq!(
            metrics.render_summary_with_style(true),
            "HISAT2 summary stats:\n\tTotal pairs: 4\n\t\tAligned concordantly or discordantly 0 time: 1 (25.00%)\n\t\tAligned concordantly 1 time: 1 (25.00%)\n\t\tAligned concordantly >1 times: 1 (25.00%)\n\t\tAligned discordantly 1 time: 1 (25.00%)\n\tTotal unpaired reads: 2\n\t\tAligned 0 time: 1 (50.00%)\n\t\tAligned 1 time: 1 (50.00%)\n\t\tAligned >1 times: 0 (0.00%)\n\tOverall alignment rate: 80.00%\n"
        );
    }

    #[test]
    fn runtime_metrics_count_maxed_unpaired_selection_as_more_than_one() {
        let input = selected_projection_input(false);
        let mut metrics = SamReportingMetrics::unpaired();

        metrics
            .record_runtime_finish(
                &input.pairs[0],
                RuntimeReportingReport {
                    nconcord: 0,
                    ndiscord: 0,
                    nunpair1: 1,
                    nunpair2: 0,
                    nunpair_repeat1: 0,
                    nunpair_repeat2: 0,
                    pair_max: false,
                    unpair1_max: true,
                    unpair2_max: false,
                    selected1: 1,
                    selected2: 0,
                },
            )
            .unwrap();

        let summary = metrics.render_summary();
        assert!(summary.contains("0 (0.00%) aligned exactly 1 time"));
        assert!(summary.contains("1 (100.00%) aligned >1 times"));
    }

    #[test]
    fn runtime_metrics_count_maxed_concordant_selection_as_more_than_one() {
        let input = selected_projection_input(true);
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let mut metrics = SamReportingMetrics::paired(&options.align);

        metrics
            .record_runtime_finish(
                &input.pairs[0],
                RuntimeReportingReport {
                    nconcord: 1,
                    ndiscord: 0,
                    nunpair1: 0,
                    nunpair2: 0,
                    nunpair_repeat1: 0,
                    nunpair_repeat2: 0,
                    pair_max: true,
                    unpair1_max: false,
                    unpair2_max: false,
                    selected1: 1,
                    selected2: 0,
                },
            )
            .unwrap();

        let summary = metrics.render_summary();
        assert!(summary.contains("0 (0.00%) aligned concordantly exactly 1 time"));
        assert!(summary.contains("1 (100.00%) aligned concordantly >1 times"));
    }

    #[test]
    fn runtime_metrics_accept_paired_and_unpaired_finishes_in_one_object() {
        let paired_input = selected_projection_input(true);
        let unpaired_input = selected_projection_input(false);
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let mut metrics = SamReportingMetrics::paired(&options.align);

        metrics
            .record_runtime_finish(
                &paired_input.pairs[0],
                RuntimeReportingReport {
                    nconcord: 0,
                    ndiscord: 0,
                    nunpair1: 0,
                    nunpair2: 0,
                    nunpair_repeat1: 0,
                    nunpair_repeat2: 0,
                    pair_max: false,
                    unpair1_max: false,
                    unpair2_max: false,
                    selected1: 0,
                    selected2: 0,
                },
            )
            .unwrap();
        metrics
            .record_runtime_finish(
                &unpaired_input.pairs[0],
                RuntimeReportingReport {
                    nconcord: 0,
                    ndiscord: 0,
                    nunpair1: 1,
                    nunpair2: 0,
                    nunpair_repeat1: 0,
                    nunpair_repeat2: 0,
                    pair_max: false,
                    unpair1_max: false,
                    unpair2_max: false,
                    selected1: 1,
                    selected2: 0,
                },
            )
            .unwrap();

        assert_eq!(metrics.completed_read_groups(), 2);
        assert_eq!(
            metrics.render_summary(),
            "2 reads; of these:\n  1 (50.00%) were paired; of these:\n    1 (100.00%) aligned concordantly 0 times\n    0 (0.00%) aligned concordantly exactly 1 time\n    0 (0.00%) aligned concordantly >1 times\n    ----\n    1 pairs aligned concordantly 0 times; of these:\n      0 (0.00%) aligned discordantly 1 time\n    ----\n    1 pairs aligned 0 times concordantly or discordantly; of these:\n      2 mates make up the pairs; of these:\n        2 (100.00%) aligned 0 times\n        0 (0.00%) aligned exactly 1 time\n        0 (0.00%) aligned >1 times\n  1 (50.00%) were unpaired; of these:\n    0 (0.00%) aligned 0 times\n    1 (100.00%) aligned exactly 1 time\n    0 (0.00%) aligned >1 times\n33.33% overall alignment rate\n"
        );
    }

    #[test]
    fn runtime_perf_reporting_counts_follow_cpp_finish_read_branches() {
        let paired_input = selected_projection_input(true);
        let unpaired_input = selected_projection_input(false);
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();
        let mut metrics = SamReportingMetrics::paired(&options.align);

        for report in [
            RuntimeReportingReport {
                nconcord: 1,
                ndiscord: 0,
                nunpair1: 0,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 1,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 2,
                ndiscord: 0,
                nunpair1: 0,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 2,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 1,
                ndiscord: 0,
                nunpair1: 0,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: true,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 1,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 1,
                nunpair1: 0,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 1,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 0,
                nunpair1: 1,
                nunpair2: 1,
                nunpair_repeat1: 17,
                nunpair_repeat2: 19,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: true,
                selected1: 1,
                selected2: 1,
            },
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 0,
                nunpair1: 0,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 0,
                selected2: 0,
            },
        ] {
            metrics
                .record_runtime_finish(&paired_input.pairs[0], report)
                .unwrap();
        }

        for report in [
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 0,
                nunpair1: 1,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 1,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 0,
                nunpair1: 2,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 2,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 0,
                nunpair1: 1,
                nunpair2: 0,
                nunpair_repeat1: 23,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: true,
                unpair2_max: false,
                selected1: 1,
                selected2: 0,
            },
            RuntimeReportingReport {
                nconcord: 0,
                ndiscord: 0,
                nunpair1: 0,
                nunpair2: 0,
                nunpair_repeat1: 0,
                nunpair_repeat2: 0,
                pair_max: false,
                unpair1_max: false,
                unpair2_max: false,
                selected1: 0,
                selected2: 0,
            },
        ] {
            metrics
                .record_runtime_finish(&unpaired_input.pairs[0], report)
                .unwrap();
        }

        assert_eq!(
            metrics.perf_reporting_counts(),
            PerfReportingCounts {
                nread: 10,
                npaired: 6,
                nunpaired: 4,
                nconcord_uni: 2,
                nconcord_uni1: 1,
                nconcord_uni2: 1,
                nconcord_rep: 1,
                nconcord_0: 3,
                ndiscord: 1,
                nunp_0_uni: 1,
                nunp_0_uni1: 1,
                nunp_0_uni2: 0,
                nunp_0_rep: 1,
                nunp_0_0: 2,
                nunp_uni: 2,
                nunp_uni1: 1,
                nunp_uni2: 1,
                nunp_rep: 1,
                nunp_0: 1,
                ..PerfReportingCounts::default()
            }
        );
    }

    #[test]
    fn take_reset_returns_one_snapshot_and_preserves_report_flags() {
        let input = selected_projection_input(false);
        let mut metrics = SamReportingMetrics {
            counts: SamReportingCounts::default(),
            perf_counts: PerfReportingCounts::default(),
            report_discordant: true,
            report_mixed: false,
        };
        metrics
            .record_runtime_finish(
                &input.pairs[0],
                RuntimeReportingReport {
                    nconcord: 0,
                    ndiscord: 0,
                    nunpair1: 1,
                    nunpair2: 0,
                    nunpair_repeat1: 0,
                    nunpair_repeat2: 0,
                    pair_max: false,
                    unpair1_max: false,
                    unpair2_max: false,
                    selected1: 1,
                    selected2: 0,
                },
            )
            .unwrap();

        let snapshot = metrics.take_reset();
        assert_eq!(snapshot.completed_read_groups(), 1);
        assert_eq!(snapshot.perf_reporting_counts().nunp_uni1, 1);
        assert!(snapshot.report_discordant);
        assert!(!snapshot.report_mixed);
        assert_eq!(metrics.completed_read_groups(), 0);
        assert_eq!(
            metrics.perf_reporting_counts(),
            PerfReportingCounts::default()
        );
        assert!(metrics.report_discordant);
        assert!(!metrics.report_mixed);
    }

    #[test]
    fn reporting_metrics_merge_adds_paired_and_unpaired_thread_local_counters() {
        let mut metrics = SamReportingMetrics {
            counts: SamReportingCounts {
                unpaired_reads: 2,
                unpaired_aligned_exactly_one: 1,
                pairs: 2,
                concordant_exactly_one: 1,
                discordant_one: 1,
                ..SamReportingCounts::default()
            },
            perf_counts: PerfReportingCounts::default(),
            report_discordant: true,
            report_mixed: false,
        };
        let other = SamReportingMetrics {
            counts: SamReportingCounts {
                unpaired_reads: 3,
                unpaired_aligned_exactly_one: 1,
                unpaired_aligned_more_than_one: 2,
                pairs: 3,
                concordant_more_than_one: 1,
                unpaired_mates_exactly_one: 2,
                unpaired_mates_more_than_one: 1,
                ..SamReportingCounts::default()
            },
            perf_counts: PerfReportingCounts::default(),
            report_discordant: false,
            report_mixed: true,
        };

        metrics.merge_from(&other);

        assert_eq!(
            metrics.counts,
            SamReportingCounts {
                unpaired_reads: 5,
                unpaired_aligned_exactly_one: 2,
                unpaired_aligned_more_than_one: 2,
                pairs: 5,
                concordant_exactly_one: 1,
                concordant_more_than_one: 1,
                discordant_one: 1,
                unpaired_mates_exactly_one: 2,
                unpaired_mates_more_than_one: 1,
            }
        );
        assert!(metrics.report_discordant);
        assert!(!metrics.report_mixed);
    }

    #[test]
    fn concordant_multi_hit_event_hook_follows_cxx_append_order() {
        let mut projections = [
            positioned_selected_projection(1, true, 99, "CP", true, 10),
            positioned_selected_projection(2, false, 147, "CP", true, 20),
            positioned_selected_projection(1, false, 99 | 0x100, "CP", false, 30),
            positioned_selected_projection(2, true, 147 | 0x100, "CP", false, 40),
        ];
        let (primary, secondary) = projections.split_at_mut(2);
        let (primary_mate1, primary_mate2) = primary.split_at_mut(1);
        set_reciprocal_runtime_event_ids(&mut primary_mate1[0], &mut primary_mate2[0], 7, 8);
        let (secondary_mate1, secondary_mate2) = secondary.split_at_mut(1);
        set_reciprocal_runtime_event_ids(&mut secondary_mate1[0], &mut secondary_mate2[0], 3, 4);
        let expected = projections
            .iter()
            .map(|projection| projection.runtime_event_id.unwrap())
            .collect::<Vec<_>>();

        let (_, appended) = render_paired_record_group_with_event_hook(&projections);

        assert_eq!(appended, expected);
    }

    #[test]
    fn discordant_event_hook_follows_cxx_mate_append_order() {
        let mut mate1 = positioned_selected_projection(1, false, 81, "DP", true, 10);
        let mut mate2 = positioned_selected_projection(2, true, 161, "DP", true, 20);
        set_reciprocal_runtime_event_ids(&mut mate1, &mut mate2, 12, 5);
        let expected = vec![
            mate1.runtime_event_id.unwrap(),
            mate2.runtime_event_id.unwrap(),
        ];

        let (_, appended) = render_paired_record_group_with_event_hook(&[mate1, mate2]);

        assert_eq!(appended, expected);
    }

    #[test]
    fn paired_up_event_hook_follows_cxx_primary_then_per_mate_append_order() {
        let mut projections = [
            positioned_selected_projection(1, true, 65, "UP", true, 10),
            positioned_selected_projection(2, false, 129, "UP", true, 20),
            positioned_selected_projection(1, false, 65 | 0x100, "UP", false, 30),
            positioned_selected_projection(1, true, 65 | 0x100, "UP", false, 40),
            positioned_selected_projection(2, true, 129 | 0x100, "UP", false, 50),
        ];
        for (ordinal, projection) in projections.iter_mut().enumerate() {
            projection.runtime_event_id = Some(runtime_event_id(TEST_OCCURRENCE_KEY, ordinal + 20));
        }
        let expected = projections
            .iter()
            .map(|projection| projection.runtime_event_id.unwrap())
            .collect::<Vec<_>>();

        let (record_group, appended) = render_paired_record_group_with_event_hook(&projections);

        assert_eq!(appended, expected);
        assert_eq!(sam_record_flags(&record_group), [65, 129, 321, 321, 385]);
    }

    #[test]
    fn paired_up_record_group_rejects_non_cxx_projection_order() {
        let mate1_primary = positioned_selected_projection(1, true, 65, "UP", true, 10);
        let mate2_primary = positioned_selected_projection(2, false, 129, "UP", true, 20);
        let mate1_secondary = positioned_selected_projection(1, false, 65 | 0x100, "UP", false, 30);
        let mate2_secondary = positioned_selected_projection(2, true, 129 | 0x100, "UP", false, 40);
        let invalid_orders = [
            vec![
                mate2_primary.clone(),
                mate1_primary.clone(),
                mate1_secondary.clone(),
                mate2_secondary.clone(),
            ],
            vec![
                mate1_primary.clone(),
                mate1_secondary.clone(),
                mate2_primary.clone(),
                mate2_secondary.clone(),
            ],
            vec![
                mate1_primary,
                mate2_primary,
                mate2_secondary,
                mate1_secondary,
            ],
        ];
        let input = selected_projection_input(true);
        let options = crate::cli::parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "mate1.fq",
            "-2",
            "mate2.fq",
        ])
        .unwrap();

        for projections in invalid_orders {
            let mut metrics = SamReportingMetrics::paired(&options.align);
            assert_record_group_error_preserves_metrics(
                &input.pairs[0],
                &projections,
                &mut metrics,
                "unpaired-mate projection order differs from C++ append order",
            );
        }
    }

    #[test]
    fn single_mapped_mate_event_hook_precedes_the_unmapped_mate_record() {
        for (mate, primary_flag, unmapped_flag) in [(1, 73, 133), (2, 137, 69)] {
            let mut primary =
                positioned_selected_projection(mate, true, primary_flag, "UP", true, 10);
            primary.runtime_event_id = Some(runtime_event_id(TEST_OCCURRENCE_KEY, mate * 10));
            let mut secondary =
                positioned_selected_projection(mate, false, primary_flag | 0x100, "UP", false, 30);
            secondary.runtime_event_id = Some(runtime_event_id(TEST_OCCURRENCE_KEY, mate * 10 + 1));
            let expected = vec![
                primary.runtime_event_id.unwrap(),
                secondary.runtime_event_id.unwrap(),
            ];

            let (record_group, appended) =
                render_paired_record_group_with_event_hook(&[primary, secondary]);

            assert_eq!(appended, expected);
            assert_eq!(
                sam_record_flags(&record_group),
                [primary_flag, primary_flag | 0x100, unmapped_flag]
            );
        }
    }

    #[test]
    fn paired_unmapped_helper_renders_both_mates() {
        let input = selected_projection_input(true);
        let mut record_group = Vec::new();
        render_paired_unmapped_records(
            &mut record_group,
            &input.pairs[0],
            None,
            true,
            &SamOutputConfig::default(),
        );
        let record_group = String::from_utf8(record_group).unwrap();

        assert_eq!(sam_record_flags(&record_group), [77, 141]);
    }
}
