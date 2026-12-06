//! Rust-native construction of bounded HISAT2 reference, linear GFM, and
//! global graph GFM images.
//!
//! Reference records follow `RefRecord::write`, while `.4` base packing follows
//! `BitpairOutFileBuf`. Linear `.1`/`.2` serialization follows
//! `GFM::buildToDisk` from a validated suffix-row stream. Linear no-ALT local
//! `.5`/`.6` serialization additionally follows `HGFM` window planning and
//! fixed `uint16_t local_index_t` bodies. Both the bounded naive scaffold plus
//! the single- and multi-thread on-demand Karkkainen blockwise sources can feed
//! consumers from unpacked or source-shaped 2-bit joined storage. Top-level
//! allocation/retry policy is source-shaped independently. Raw `.7`/`.8`
//! serialization covers modern empty ALT data plus bounded SNP, explicit
//! haplotype, splice-site, and exon inputs. Bounded RefGraph construction,
//! including scoped multi-worker fragmented `.rf` worker files and parent
//! stitching, single-thread PathGraph, and global/local graph GFM serialization
//! are also included. A bounded graph-family library orchestration shares one
//! parsed ALT database across consumers and provides pristine-shaped all-part
//! rollback. The public `hisat2-build-rs` binary exposes the bounded default
//! linear/no-ALT and parent-only graph subsets over file-backed inputs.

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::thread;

use crate::alt::{Alt, AltCodecError, AltDb, AltType, Endian, Haplotype, IndexWord, encode_alt_db};
use crate::index::IndexFormat;
use crate::repeat::{Repeat, RepeatAllele, RepeatCoord};
use crate::repeat_kmer::{
    DEFAULT_K as REPEAT_KMER_K, DEFAULT_W as REPEAT_KMER_W, RB_KmerTable, RepeatKmerError,
};
use crate::suffix_array::{
    BlockwiseAllocationPolicyOptions, BlockwiseAllocationTerminal, BlockwiseMembershipOptions,
    DnaText, KarkkainenBlockwiseSuffixArray, LinearBuildHooks, LinearBuildPoint, PackedDnaString,
    SuffixArrayBuildError, ThreadedKarkkainenBlockwiseSuffixArray, compare_cpp_suffixes,
    probe_blockwise_allocations, run_blockwise_allocation_policy, try_reserve_vec,
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReferenceBuildOptions {
    pub format: IndexFormat,
    pub endian: Endian,
}

impl Default for ReferenceBuildOptions {
    fn default() -> Self {
        Self {
            format: IndexFormat::Small,
            endian: Endian::Little,
        }
    }
}

/// Source-shaped FASTA read parameters that alter the reference sequence
/// before record and packed-string construction.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct ReferenceReadOptions {
    /// Mirror pristine `--ntoa`: IUPAC/unmatchable reference symbols become A
    /// instead of splitting unambiguous records.
    pub ns_to_as: bool,
}

/// Global linear SA bucket selection; embedded local indexes keep their
/// source-defined settings.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum LinearSaBucketSize {
    Absolute(u64),
    Divisor(u32),
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct LinearSaBuildOptions {
    pub bucket_size: LinearSaBucketSize,
    pub dcv: u32,
    pub automatic_memory: bool,
}

impl Default for LinearSaBuildOptions {
    fn default() -> Self {
        Self {
            bucket_size: LinearSaBucketSize::Divisor(4),
            dcv: 1024,
            automatic_memory: true,
        }
    }
}

impl LinearSaBuildOptions {
    pub(crate) fn validate(
        mut self,
        format: IndexFormat,
        thread_count: usize,
    ) -> Result<Self, ReferenceBuildError> {
        let word_max = match format {
            IndexFormat::Small => u64::from(u32::MAX),
            IndexFormat::Large => u64::MAX,
        };
        let valid_bucket = match self.bucket_size {
            LinearSaBucketSize::Absolute(value) => value > 0 && value < word_max,
            LinearSaBucketSize::Divisor(value) => {
                value > 0
                    && u64::from(value) < word_max
                    && u64::try_from(thread_count)
                        .ok()
                        .and_then(|threads| u64::from(value).checked_mul(threads))
                        .is_some_and(|product| product > 0 && product <= word_max)
            }
        };
        if thread_count == 0 || !valid_bucket {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "linear SA bucket size or divisor/thread product is out of range",
            ));
        }
        self.dcv = self.dcv.min(4096);
        if self.dcv < 4 || !self.dcv.is_power_of_two() {
            return Err(ReferenceBuildError::SuffixArrayBuild(
                SuffixArrayBuildError::InvalidDifferenceCoverPeriod,
            ));
        }
        Ok(self)
    }
}

/// Source-shaped suffix-array settings for each embedded repeat `LocalRFM`.
/// Pinned `RFM::build_worker` fixes the bucket to `text.len() + 1` and the
/// difference-cover period to 1024; only the shared driver thread count and
/// seed remain caller-controlled here.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RepeatLocalRfmBuildOptions {
    pub thread_count: usize,
    pub seed: u32,
}

impl RepeatLocalRfmBuildOptions {
    pub const fn hisat2_defaults(thread_count: usize) -> Self {
        Self {
            thread_count,
            seed: 0,
        }
    }
}

#[derive(Debug, Copy, Clone, Default)]
pub struct AltBuildInputs<'a> {
    pub snps: Option<&'a [u8]>,
    pub haplotypes: Option<&'a [u8]>,
    pub splice_sites: Option<&'a [u8]>,
    pub exons: Option<&'a [u8]>,
}

/// File-backed counterpart to [`AltBuildInputs`]. Each configured text input
/// is tokenized through a bounded read buffer rather than loaded as a complete
/// byte image.
#[derive(Debug, Copy, Clone, Default)]
pub struct AltBuildPathInputs<'a> {
    pub snps: Option<&'a Path>,
    pub haplotypes: Option<&'a Path>,
    pub splice_sites: Option<&'a Path>,
    pub exons: Option<&'a Path>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReferenceBuildRecord {
    pub off: u64,
    pub len: u64,
    pub first: bool,
}

pub const LOCAL_GFM_SIZE: u64 = (1 << 16) - (1 << 13);
pub const LOCAL_GFM_OVERLAP: u64 = 1024;
pub const LOCAL_GFM_INTERVAL: u64 = LOCAL_GFM_SIZE - LOCAL_GFM_OVERLAP;
pub const LOCAL_GFM_LINE_RATE: i32 = 6;
pub const LOCAL_GRAPH_GFM_LINE_RATE: i32 = 7;
pub const LOCAL_GFM_OFF_RATE: i32 = 3;
pub const LOCAL_GFM_FTAB_CHARS: i32 = 6;
pub const LOCAL_GFM_DCV: u32 = 1024;
pub const LOCAL_MAX_GBWT: u64 = (1 << 16) - (1 << 11);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalGfmWindow {
    pub reference_id: u64,
    pub local_offset: u64,
    pub joined_offset: u64,
    /// Reference-coordinate span supplied as pristine `local_size`.
    pub index_size: u64,
    /// Window-relative ambiguous/unambiguous records supplied to `LocalGFM`.
    pub records: Vec<ReferenceBuildRecord>,
    /// Full unambiguous text length stored by this overlapping local index.
    pub unambiguous_len: u64,
    /// Non-overlap-prefix contribution used to advance global joined offset.
    pub interval_unambiguous_len: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalGfmWindowPlan {
    pub reference_lengths: Vec<u64>,
    pub windows: Vec<LocalGfmWindow>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalGfmIndexPair {
    pub primary: Vec<u8>,
    pub secondary: Vec<u8>,
}

impl LocalGfmIndexPair {
    pub fn write(
        &self,
        basename: impl AsRef<Path>,
        format: IndexFormat,
    ) -> Result<(), ReferenceBuildError> {
        let basename = basename.as_ref();
        for (part, bytes) in [(5, &self.primary), (6, &self.secondary)] {
            let path = reference_path(basename, part, format);
            fs::write(&path, bytes).map_err(|source| ReferenceBuildError::Io { path, source })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AltIndexPair {
    pub seven: Vec<u8>,
    pub eight: Vec<u8>,
}

/// Independently serializable output from the repeat driver's reference and
/// RepeatDB stages. Pristine repeat loading requires `.rep.1/.2/.3/.4/.7/.8`;
/// this retained auxiliary-only boundary intentionally covers just
/// `.rep.3/.4/.7/.8`. Use [`RepeatIndexImage`] for the complete bounded family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatAuxIndexImage {
    pub format: IndexFormat,
    pub reference_primary: Vec<u8>,
    pub reference_secondary: Vec<u8>,
    pub alt: AltIndexPair,
}

impl RepeatAuxIndexImage {
    pub fn write(&self, repeat_basename: impl AsRef<Path>) -> Result<(), ReferenceBuildError> {
        let repeat_basename = repeat_basename.as_ref();
        for (part, bytes) in [
            (3, &self.reference_primary),
            (4, &self.reference_secondary),
            (7, &self.alt.seven),
            (8, &self.alt.eight),
        ] {
            let path = reference_path(repeat_basename, part, self.format);
            fs::write(&path, bytes).map_err(|source| ReferenceBuildError::Io { path, source })?;
        }
        Ok(())
    }
}

/// The `.rep.1/.2` RFM container. Each source repeat reference contributes
/// one full-width linear `LocalRFM` payload without a nested endian/version
/// prefix; the outer header stores absolute end offsets for both streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatRfmIndexPair {
    pub primary: Vec<u8>,
    pub secondary: Vec<u8>,
}

/// Complete repeat-index family consumed by pinned HISAT2. Repeat families
/// contain parts `.1/.2/.3/.4/.7/.8`; pristine does not create `.rep.5/.6`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatIndexImage {
    pub format: IndexFormat,
    pub rfm: RepeatRfmIndexPair,
    pub reference_primary: Vec<u8>,
    pub reference_secondary: Vec<u8>,
    pub alt: AltIndexPair,
}

impl RepeatIndexImage {
    pub fn write(&self, repeat_basename: impl AsRef<Path>) -> Result<(), ReferenceBuildError> {
        let repeat_basename = repeat_basename.as_ref();
        let parts = [1, 2, 3, 4, 7, 8];
        let paths = parts.map(|part| reference_path(repeat_basename, part, self.format));
        let mut rollback = IndexFamilyRollback {
            paths: &paths,
            committed: false,
        };
        for (part, bytes) in [
            (3, &self.reference_primary),
            (4, &self.reference_secondary),
            (7, &self.alt.seven),
            (8, &self.alt.eight),
            (1, &self.rfm.primary),
            (2, &self.rfm.secondary),
        ] {
            let path = reference_path(repeat_basename, part, self.format);
            write_graph_index_family_part(&path, bytes)?;
        }
        rollback.committed = true;
        Ok(())
    }
}

/// Compatibility name for callers that specifically construct the modern
/// empty ALT section.
pub type NoAltIndexPair = AltIndexPair;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReferenceGraphNode<I> {
    pub label: u8,
    pub value: I,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReferenceGraphEdge<I> {
    pub from: I,
    pub to: I,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceGraph<I> {
    pub nodes: Vec<ReferenceGraphNode<I>>,
    pub edges: Vec<ReferenceGraphEdge<I>>,
    pub nodes_allocated_capacity_len: usize,
    pub edges_allocated_capacity_len: usize,
    pub last_node: I,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedReferenceGraph {
    Small(ReferenceGraph<u32>),
    Large(ReferenceGraph<u64>),
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReferencePathGraphNode<I> {
    pub from: I,
    pub to: I,
    pub key: (I, I),
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReferencePathGraphEdge<I> {
    pub from: I,
    pub to: I,
    pub label: u8,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReferencePathGraphRow<I> {
    pub gbwt_char: u8,
    pub f: bool,
    pub m: bool,
    pub position: I,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferencePathGraph<I> {
    pub nodes: Vec<ReferencePathGraphNode<I>>,
    pub edges: Vec<ReferencePathGraphEdge<I>>,
    pub nodes_allocated_capacity_len: usize,
    pub edges_allocated_capacity_len: usize,
    pub past_nodes_allocated_capacity_len: usize,
    pub from_table_allocated_capacity_len: usize,
    pub generation: I,
    pub ranks: I,
    pub max_from: I,
    pub temp_nodes: I,
    report_node_index: usize,
    report_edge_range: (usize, usize),
    report_m: (usize, usize),
    report_f_node_index: usize,
    report_f_location: u64,
}

impl<I: IndexWord> ReferencePathGraph<I> {
    pub fn next_row(&mut self) -> Result<Option<ReferencePathGraphRow<I>>, ReferenceBuildError> {
        if self.report_node_index >= self.nodes.len() {
            return Ok(None);
        }
        let mut first_out_edge = false;
        if self.report_edge_range.0 >= self.report_edge_range.1 {
            self.report_edge_range = self.edge_range(self.report_node_index)?;
            first_out_edge = true;
            if self.report_node_index == 0 {
                self.report_m = (0, 0);
            }
        }
        let edge = *self
            .edges
            .get(self.report_edge_range.0)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        self.report_edge_range.0 += 1;
        if self.report_edge_range.0 >= self.report_edge_range.1 {
            self.report_node_index += 1;
        }

        let m_node = self
            .nodes
            .get(self.report_m.0)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let position = m_node.to;
        let m = self.report_m.1 == 0;
        self.report_m.1 += 1;
        let outdegree = usize::try_from(m_node.key.0.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        if self.report_m.1 >= outdegree {
            self.report_m.0 += 1;
            self.report_m.1 = 0;
        }
        Ok(Some(ReferencePathGraphRow {
            gbwt_char: edge.label,
            f: first_out_edge,
            m,
            position,
        }))
    }

    pub fn next_f_location(&mut self) -> Result<Option<I>, ReferenceBuildError> {
        if self.report_f_node_index >= self.nodes.len() {
            return Ok(None);
        }
        let location = graph_index_word::<I>(
            self.report_f_location,
            "path-graph F location",
            match I::WIDTH {
                4 => IndexFormat::Small,
                8 => IndexFormat::Large,
                _ => return Err(ReferenceBuildError::InvalidRecordLayout),
            },
        )?;
        let range = self.edge_range(self.report_f_node_index)?;
        self.report_f_node_index += 1;
        self.report_f_location = self
            .report_f_location
            .checked_add((range.1 - range.0) as u64)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        Ok(Some(location))
    }

    fn edge_range(&self, node: usize) -> Result<(usize, usize), ReferenceBuildError> {
        let end = usize::try_from(
            self.nodes
                .get(node)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64(),
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        if end == 0 {
            return Ok((0, 0));
        }
        let begin = if node == 0 {
            0
        } else {
            usize::try_from(self.nodes[node - 1].key.1.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?
        };
        if begin >= end || end > self.edges.len() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        Ok((begin, end))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedReferencePathGraph {
    Small(ReferencePathGraph<u32>),
    Large(ReferencePathGraph<u64>),
}

impl AltIndexPair {
    pub fn write(
        &self,
        basename: impl AsRef<Path>,
        format: IndexFormat,
    ) -> Result<(), ReferenceBuildError> {
        let basename = basename.as_ref();
        for (part, bytes) in [(7, &self.seven), (8, &self.eight)] {
            let path = reference_path(basename, part, format);
            fs::write(&path, bytes).map_err(|source| ReferenceBuildError::Io { path, source })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceIndexImage<T = Vec<u8>> {
    pub options: ReferenceBuildOptions,
    pub records: Vec<ReferenceBuildRecord>,
    pub packed: Vec<u8>,
    /// Unambiguous A/C/G/T codes in the exact joined-string order consumed by
    /// the suffix-array/GFM builder.
    pub joined: T,
    /// Reference names retained by `fastaRefReadAppend`; empty names are
    /// replaced with their zero-based accepted-reference number.
    pub reference_names: Vec<Vec<u8>>,
    pub unambiguous_len: u64,
    pub reference_len: u64,
}

impl<T: DnaText> ReferenceIndexImage<T> {
    /// Serialize the modern empty `.7`/`.8` section emitted when no SNP,
    /// splice-site, exon, haplotype, or repeat input is supplied.
    pub fn no_alt_index_pair(&self) -> Result<NoAltIndexPair, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => self.no_alt_index_pair_with_word::<u32>(),
            IndexFormat::Large => self.no_alt_index_pair_with_word::<u64>(),
        }
    }

    fn no_alt_index_pair_with_word<I: IndexWord>(
        &self,
    ) -> Result<NoAltIndexPair, ReferenceBuildError> {
        let options = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        let mut seven = Vec::new();
        let mut eight = Vec::new();
        encode_i32(1, options.endian, &mut seven);
        encode_i32(1, options.endian, &mut eight);
        encode_build_word::<I>(0, "ALT count", options, &mut seven)?;
        encode_build_word::<I>(0, "ALT-name count", options, &mut eight)?;
        encode_build_word::<I>(0, "haplotype count", options, &mut seven)?;
        Ok(AltIndexPair { seven, eight })
    }

    /// Parse pristine `--snp` text and serialize the nonempty raw ALT and
    /// automatically generated single-ALT haplotype sections in `.7`/`.8`.
    /// Graph GFM construction remains a separate boundary.
    pub fn snp_alt_index_pair(&self, input: &[u8]) -> Result<AltIndexPair, ReferenceBuildError> {
        self.alt_index_pair(AltBuildInputs {
            snps: Some(input),
            ..AltBuildInputs::default()
        })
    }

    /// Parse pristine `--snp` plus explicit `--haplotype` text and serialize
    /// their raw `.7`/`.8` sections. Graph GFM construction remains separate.
    pub fn snp_haplotype_alt_index_pair(
        &self,
        snp_input: &[u8],
        haplotype_input: &[u8],
    ) -> Result<AltIndexPair, ReferenceBuildError> {
        self.alt_index_pair(AltBuildInputs {
            snps: Some(snp_input),
            haplotypes: Some(haplotype_input),
            ..AltBuildInputs::default()
        })
    }

    /// Parse the source-ordered raw ALT inputs used by pristine builder
    /// construction and serialize their `.7`/`.8` sections. Graph GFM
    /// construction remains a separate boundary.
    pub fn alt_index_pair(
        &self,
        inputs: AltBuildInputs<'_>,
    ) -> Result<AltIndexPair, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => self.alt_index_pair_with_word::<u32>(inputs),
            IndexFormat::Large => self.alt_index_pair_with_word::<u64>(inputs),
        }
    }

    /// Parse the second driver's repeat ALT and repeat-info inputs and append
    /// the source-shaped repeat-length, RepeatDB, and minimizer-table tail to
    /// `.rep.7`; `.rep.8` remains the ordinary repeat ALT-name stream.
    pub fn repeat_alt_index_pair<P: DnaText>(
        &self,
        parent: &ReferenceIndexImage<P>,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
    ) -> Result<AltIndexPair, ReferenceBuildError> {
        let parent_layout = repeat_parent_reference_layout(parent)?;
        self.repeat_alt_index_pair_from_parent_layout(&parent_layout, inputs, repeat_info)
    }

    fn repeat_alt_index_pair_from_parent_layout(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
    ) -> Result<AltIndexPair, ReferenceBuildError> {
        if self.options.format != parent.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "parent and repeat index widths must match",
            ));
        }
        match self.options.format {
            IndexFormat::Small => {
                self.repeat_alt_index_pair_with_word::<u32>(parent, inputs, repeat_info)
            }
            IndexFormat::Large => {
                self.repeat_alt_index_pair_with_word::<u64>(parent, inputs, repeat_info)
            }
        }
    }

    /// Assemble the independently byte-authorized `.rep.3/.4/.7/.8` image.
    pub fn bounded_repeat_aux_index<P: DnaText>(
        &self,
        parent: &ReferenceIndexImage<P>,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
    ) -> Result<RepeatAuxIndexImage, ReferenceBuildError> {
        let parent_layout = repeat_parent_reference_layout(parent)?;
        self.bounded_repeat_aux_index_from_parent_layout(&parent_layout, inputs, repeat_info)
    }

    fn bounded_repeat_aux_index_from_parent_layout(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
    ) -> Result<RepeatAuxIndexImage, ReferenceBuildError> {
        Ok(RepeatAuxIndexImage {
            format: self.options.format,
            reference_primary: self.record_bytes()?,
            reference_secondary: self.packed.clone(),
            alt: self.repeat_alt_index_pair_from_parent_layout(parent, inputs, repeat_info)?,
        })
    }

    /// Assemble the complete repeat family accepted by the existing Rust and
    /// pinned HISAT2 loaders. This remains a bounded library API rather than a
    /// public builder CLI or a genome-scale resource claim.
    pub fn bounded_repeat_index<P: DnaText>(
        &self,
        parent: &ReferenceIndexImage<P>,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
        rfm_options: GfmBuildOptions,
    ) -> Result<RepeatIndexImage, ReferenceBuildError> {
        let parent_layout = repeat_parent_reference_layout(parent)?;
        self.bounded_repeat_index_from_parent_layout(
            &parent_layout,
            inputs,
            repeat_info,
            rfm_options,
        )
    }

    fn bounded_repeat_index_from_parent_layout(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
        rfm_options: GfmBuildOptions,
    ) -> Result<RepeatIndexImage, ReferenceBuildError> {
        if self.options.format != parent.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "parent and repeat index widths must match",
            ));
        }
        let (alt, repeat_lens) = match self.options.format {
            IndexFormat::Small => {
                self.repeat_alt_index_pair_and_lens_with_word::<u32>(parent, inputs, repeat_info)?
            }
            IndexFormat::Large => {
                self.repeat_alt_index_pair_and_lens_with_word::<u64>(parent, inputs, repeat_info)?
            }
        };
        Ok(RepeatIndexImage {
            format: self.options.format,
            rfm: self.repeat_rfm_index_pair(&repeat_lens, rfm_options)?,
            reference_primary: self.record_bytes()?,
            reference_secondary: self.packed.clone(),
            alt,
        })
    }

    /// Assemble the complete repeat family with pinned `RFM::build_worker`'s
    /// LocalRFM suffix-array strategy: one full-size Karkkainen block per
    /// repeat reference, fixed difference-cover period 1024, and the shared
    /// driver thread count. Threaded numbered `.sa` files live in a private
    /// temporary directory and are removed before this method returns.
    pub fn bounded_repeat_index_source_blockwise<P: DnaText>(
        &self,
        parent: &ReferenceIndexImage<P>,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
        rfm_options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
    ) -> Result<RepeatIndexImage, ReferenceBuildError> {
        let parent_layout = repeat_parent_reference_layout(parent)?;
        self.bounded_repeat_index_source_blockwise_from_parent_layout(
            &parent_layout,
            inputs,
            repeat_info,
            rfm_options,
            build_options,
        )
    }

    fn bounded_repeat_index_source_blockwise_from_parent_layout(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
        rfm_options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
    ) -> Result<RepeatIndexImage, ReferenceBuildError> {
        if self.options.format != parent.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "parent and repeat index widths must match",
            ));
        }
        let (alt, repeat_lens) = match self.options.format {
            IndexFormat::Small => {
                self.repeat_alt_index_pair_and_lens_with_word::<u32>(parent, inputs, repeat_info)?
            }
            IndexFormat::Large => {
                self.repeat_alt_index_pair_and_lens_with_word::<u64>(parent, inputs, repeat_info)?
            }
        };
        Ok(RepeatIndexImage {
            format: self.options.format,
            rfm: self.repeat_rfm_index_pair_source_blockwise(
                &repeat_lens,
                rfm_options,
                build_options,
            )?,
            reference_primary: self.record_bytes()?,
            reference_secondary: self.packed.clone(),
            alt,
        })
    }

    /// Build and write the repeat-family tail after `.3/.4` have already been
    /// emitted by the source-shaped FASTA pass. The packed joined words remain
    /// live, but no serialized `.4` copy or aggregate `RepeatIndexImage` is
    /// retained while `.7/.8` and `.1/.2` are constructed.
    fn build_and_write_repeat_index_tail_source_blockwise_from_parent_layout(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
        rfm_options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
        repeat_basename: &Path,
    ) -> Result<(), ReferenceBuildError> {
        if self.options.format != parent.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "parent and repeat index widths must match",
            ));
        }
        if build_options.thread_count == 0 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "repeat LocalRFM thread count must be positive",
            ));
        }

        let (alt, repeat_lens) = match self.options.format {
            IndexFormat::Small => {
                self.repeat_alt_index_pair_and_lens_with_word::<u32>(parent, inputs, repeat_info)?
            }
            IndexFormat::Large => {
                self.repeat_alt_index_pair_and_lens_with_word::<u64>(parent, inputs, repeat_info)?
            }
        };
        write_graph_index_family_part(
            &reference_path(repeat_basename, 7, self.options.format),
            &alt.seven,
        )?;
        write_graph_index_family_part(
            &reference_path(repeat_basename, 8, self.options.format),
            &alt.eight,
        )?;
        drop(alt);

        self.build_and_write_repeat_rfm_index_pair_source_blockwise(
            &repeat_lens,
            rfm_options,
            build_options,
            repeat_basename,
        )
        .map(|_| ())
    }

    fn build_and_write_repeat_index_tail_source_blockwise_from_all_paths(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildPathInputs<'_>,
        repeat_info_path: &Path,
        rfm_options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
        repeat_basename: &Path,
    ) -> Result<(), ReferenceBuildError> {
        if self.options.format != parent.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "parent and repeat index widths must match",
            ));
        }
        if build_options.thread_count == 0 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "repeat LocalRFM thread count must be positive",
            ));
        }

        let repeat_info_file =
            fs::File::open(repeat_info_path).map_err(|source| ReferenceBuildError::InputIo {
                path: repeat_info_path.to_path_buf(),
                source,
            })?;
        let mut repeat_info = FileAltTokenScanner::new(repeat_info_file, repeat_info_path);
        let (alt, repeat_lens) = match self.options.format {
            IndexFormat::Small => self.repeat_alt_index_pair_and_lens_from_paths_with_word::<u32>(
                parent,
                inputs,
                &mut repeat_info,
            )?,
            IndexFormat::Large => self.repeat_alt_index_pair_and_lens_from_paths_with_word::<u64>(
                parent,
                inputs,
                &mut repeat_info,
            )?,
        };
        write_graph_index_family_part(
            &reference_path(repeat_basename, 7, self.options.format),
            &alt.seven,
        )?;
        write_graph_index_family_part(
            &reference_path(repeat_basename, 8, self.options.format),
            &alt.eight,
        )?;
        drop(alt);

        self.build_and_write_repeat_rfm_index_pair_source_blockwise(
            &repeat_lens,
            rfm_options,
            build_options,
            repeat_basename,
        )
        .map(|_| ())
    }

    fn repeat_alt_index_pair_with_word<I: IndexWord>(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
    ) -> Result<AltIndexPair, ReferenceBuildError> {
        Ok(self
            .repeat_alt_index_pair_and_lens_with_word::<I>(parent, inputs, repeat_info)?
            .0)
    }

    fn repeat_alt_index_pair_and_lens_with_word<I: IndexWord>(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildInputs<'_>,
        repeat_info: &[u8],
    ) -> Result<(AltIndexPair, Vec<(u64, u64)>), ReferenceBuildError> {
        let alt_db = parse_alt_db::<I, T>(self, inputs)?;
        let (mut seven, eight) =
            encode_alt_db(&alt_db, native_endian()).map_err(ReferenceBuildError::AltCodec)?;
        let repeat_lens =
            append_repeat_tail::<I, T>(self, parent, &alt_db, repeat_info, &mut seven)?;
        Ok((AltIndexPair { seven, eight }, repeat_lens))
    }

    fn repeat_alt_index_pair_and_lens_from_paths_with_word<I: IndexWord>(
        &self,
        parent: &RepeatParentReferenceLayout,
        inputs: AltBuildPathInputs<'_>,
        repeat_info: &mut dyn AltTokenSource,
    ) -> Result<(AltIndexPair, Vec<(u64, u64)>), ReferenceBuildError> {
        let alt_db = parse_alt_db_from_paths::<I, T>(self, inputs)?;
        let (mut seven, eight) =
            encode_alt_db(&alt_db, native_endian()).map_err(ReferenceBuildError::AltCodec)?;
        let repeat_lens = append_repeat_tail_from_token_source::<I, T>(
            self,
            parent,
            &alt_db,
            repeat_info,
            &mut seven,
        )?;
        Ok((AltIndexPair { seven, eight }, repeat_lens))
    }

    fn repeat_rfm_index_pair(
        &self,
        repeat_lens: &[(u64, u64)],
        options: GfmBuildOptions,
    ) -> Result<RepeatRfmIndexPair, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => {
                self.repeat_rfm_index_pair_with_word::<u32>(repeat_lens, options, None)
            }
            IndexFormat::Large => {
                self.repeat_rfm_index_pair_with_word::<u64>(repeat_lens, options, None)
            }
        }
    }

    fn repeat_rfm_index_pair_source_blockwise(
        &self,
        repeat_lens: &[(u64, u64)],
        options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
    ) -> Result<RepeatRfmIndexPair, ReferenceBuildError> {
        if build_options.thread_count == 0 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "repeat LocalRFM thread count must be positive",
            ));
        }
        match self.options.format {
            IndexFormat::Small => self.repeat_rfm_index_pair_with_word::<u32>(
                repeat_lens,
                options,
                Some(build_options),
            ),
            IndexFormat::Large => self.repeat_rfm_index_pair_with_word::<u64>(
                repeat_lens,
                options,
                Some(build_options),
            ),
        }
    }

    fn build_and_write_repeat_rfm_index_pair_source_blockwise(
        &self,
        repeat_lens: &[(u64, u64)],
        options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
        repeat_basename: &Path,
    ) -> Result<Vec<LinearGfmStreamStats>, ReferenceBuildError> {
        if build_options.thread_count == 0 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "repeat LocalRFM thread count must be positive",
            ));
        }
        match self.options.format {
            IndexFormat::Small => self
                .build_and_write_repeat_rfm_index_pair_source_blockwise_with_word::<u32>(
                    repeat_lens,
                    options,
                    build_options,
                    repeat_basename,
                ),
            IndexFormat::Large => self
                .build_and_write_repeat_rfm_index_pair_source_blockwise_with_word::<u64>(
                    repeat_lens,
                    options,
                    build_options,
                    repeat_basename,
                ),
        }
    }

    fn build_and_write_repeat_rfm_index_pair_source_blockwise_with_word<I: IndexWord>(
        &self,
        repeat_lens: &[(u64, u64)],
        options: GfmBuildOptions,
        build_options: RepeatLocalRfmBuildOptions,
        repeat_basename: &Path,
    ) -> Result<Vec<LinearGfmStreamStats>, ReferenceBuildError> {
        let references = repeat_reference_descriptors(self, true)?;
        if references.len() != repeat_lens.len() || references.is_empty() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let build_format = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        let path1 = reference_path(repeat_basename, 1, self.options.format);
        let path2 = reference_path(repeat_basename, 2, self.options.format);
        let output1 = fs::File::create(&path1).map_err(|source| ReferenceBuildError::Io {
            path: path1.clone(),
            source,
        })?;
        let output2 = fs::File::create(&path2).map_err(|source| ReferenceBuildError::Io {
            path: path2.clone(),
            source,
        })?;
        let mut output1 = BufWriter::with_capacity(1 << 20, output1);
        let mut output2 = BufWriter::with_capacity(1 << 20, output2);

        let mut primary_header = Vec::new();
        encode_i32(1, build_format.endian, &mut primary_header);
        encode_i32(
            options.version as i32,
            build_format.endian,
            &mut primary_header,
        );
        encode_build_word::<I>(
            references.len() as u64,
            "repeat RFM group count",
            build_format,
            &mut primary_header,
        )?;
        for &(minimum, maximum) in repeat_lens {
            encode_build_word::<I>(
                minimum,
                "repeat RFM minimum length",
                build_format,
                &mut primary_header,
            )?;
            encode_build_word::<I>(
                maximum,
                "repeat RFM maximum length",
                build_format,
                &mut primary_header,
            )?;
        }
        let positions_start = primary_header.len() as u64;
        for _ in &references {
            encode_u64(0, build_format.endian, &mut primary_header);
            encode_u64(0, build_format.endian, &mut primary_header);
        }
        let (primary_sentinel, primary_rest) = primary_header
            .split_at_checked(4)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        output1
            .write_all(primary_sentinel)
            .map_err(|source| ReferenceBuildError::Io {
                path: path1.clone(),
                source,
            })?;
        output2
            .write_all(&encode_i32_bytes(1, build_format.endian))
            .map_err(|source| ReferenceBuildError::Io {
                path: path2.clone(),
                source,
            })?;
        output1
            .write_all(primary_rest)
            .map_err(|source| ReferenceBuildError::Io {
                path: path1.clone(),
                source,
            })?;

        let suffix_temp = (build_options.thread_count > 1)
            .then(RepeatSuffixArrayTempDir::new)
            .transpose()?;
        let mut positions = Vec::with_capacity(references.len());
        let mut stream_stats = Vec::with_capacity(references.len());
        for (group, reference) in references.iter().enumerate() {
            let stats = self.write_repeat_local_rfm_for_reference::<I>(
                reference,
                group,
                options,
                Some(build_options),
                suffix_temp.as_ref(),
                &mut output1,
                &path1,
                &mut output2,
                &path2,
            )?;
            stream_stats.push(stats);
            let primary_end =
                output1
                    .stream_position()
                    .map_err(|source| ReferenceBuildError::Io {
                        path: path1.clone(),
                        source,
                    })?;
            let secondary_end =
                output2
                    .stream_position()
                    .map_err(|source| ReferenceBuildError::Io {
                        path: path2.clone(),
                        source,
                    })?;
            positions.push((primary_end, secondary_end));
        }

        let primary_end = output1
            .stream_position()
            .map_err(|source| ReferenceBuildError::Io {
                path: path1.clone(),
                source,
            })?;
        output1
            .seek(SeekFrom::Start(positions_start))
            .map_err(|source| ReferenceBuildError::Io {
                path: path1.clone(),
                source,
            })?;
        for (group_primary_end, group_secondary_end) in positions {
            let mut encoded = Vec::with_capacity(16);
            encode_u64(group_primary_end, build_format.endian, &mut encoded);
            encode_u64(group_secondary_end, build_format.endian, &mut encoded);
            output1
                .write_all(&encoded)
                .map_err(|source| ReferenceBuildError::Io {
                    path: path1.clone(),
                    source,
                })?;
        }
        output1
            .seek(SeekFrom::Start(primary_end))
            .and_then(|_| output1.write_all(&[0]))
            .and_then(|_| output1.flush())
            .map_err(|source| ReferenceBuildError::Io {
                path: path1,
                source,
            })?;
        output2.flush().map_err(|source| ReferenceBuildError::Io {
            path: path2,
            source,
        })?;
        Ok(stream_stats)
    }

    fn repeat_rfm_index_pair_with_word<I: IndexWord>(
        &self,
        repeat_lens: &[(u64, u64)],
        options: GfmBuildOptions,
        source_blockwise: Option<RepeatLocalRfmBuildOptions>,
    ) -> Result<RepeatRfmIndexPair, ReferenceBuildError> {
        let references = repeat_reference_descriptors(self, true)?;
        if references.len() != repeat_lens.len() || references.is_empty() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let build_options = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        let mut primary = Vec::new();
        let mut secondary = Vec::new();
        encode_i32(1, build_options.endian, &mut primary);
        encode_i32(1, build_options.endian, &mut secondary);
        encode_i32(options.version as i32, build_options.endian, &mut primary);
        encode_build_word::<I>(
            references.len() as u64,
            "repeat RFM group count",
            build_options,
            &mut primary,
        )?;
        for &(minimum, maximum) in repeat_lens {
            encode_build_word::<I>(
                minimum,
                "repeat RFM minimum length",
                build_options,
                &mut primary,
            )?;
            encode_build_word::<I>(
                maximum,
                "repeat RFM maximum length",
                build_options,
                &mut primary,
            )?;
        }
        let positions_start = primary.len();
        for _ in &references {
            encode_u64(0, build_options.endian, &mut primary);
            encode_u64(0, build_options.endian, &mut primary);
        }

        let suffix_temp = match source_blockwise {
            Some(build) if build.thread_count > 1 => Some(RepeatSuffixArrayTempDir::new()?),
            _ => None,
        };
        let mut positions = Vec::with_capacity(references.len());
        for (group, reference) in references.iter().enumerate() {
            let mut pair = self.repeat_local_rfm_pair_for_reference::<I>(
                reference,
                group,
                options,
                source_blockwise,
                suffix_temp.as_ref(),
            )?;
            local_rfm_adjust_primary::<I>(&mut pair.primary)?;
            primary.extend_from_slice(
                pair.primary
                    .get(8..)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
            );
            secondary.extend_from_slice(
                pair.secondary
                    .get(4..)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
            );
            positions.push((primary.len() as u64, secondary.len() as u64));
        }
        for (index, &(primary_end, secondary_end)) in positions.iter().enumerate() {
            let offset = positions_start
                .checked_add(
                    index
                        .checked_mul(16)
                        .ok_or(ReferenceBuildError::AllocationOverflow)?,
                )
                .ok_or(ReferenceBuildError::AllocationOverflow)?;
            write_u64_at(
                primary_end,
                build_options.endian,
                &mut primary[offset..offset + 8],
            );
            write_u64_at(
                secondary_end,
                build_options.endian,
                &mut primary[offset + 8..offset + 16],
            );
        }
        primary.push(0);
        Ok(RepeatRfmIndexPair { primary, secondary })
    }

    fn repeat_local_rfm_pair_for_reference<I: IndexWord>(
        &self,
        reference: &RepeatReferenceDescriptor,
        group: usize,
        options: GfmBuildOptions,
        source_blockwise: Option<RepeatLocalRfmBuildOptions>,
        suffix_temp: Option<&RepeatSuffixArrayTempDir>,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError> {
        self.with_repeat_local_rfm_suffix_stream(
            reference,
            group,
            source_blockwise,
            suffix_temp,
            |image, next_suffix| {
                image.linear_gfm_index_pair_with_word::<I, _>(&image.joined, options, next_suffix)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_repeat_local_rfm_for_reference<I: IndexWord>(
        &self,
        reference: &RepeatReferenceDescriptor,
        group: usize,
        options: GfmBuildOptions,
        source_blockwise: Option<RepeatLocalRfmBuildOptions>,
        suffix_temp: Option<&RepeatSuffixArrayTempDir>,
        primary: &mut BufWriter<fs::File>,
        primary_path: &Path,
        secondary: &mut BufWriter<fs::File>,
        secondary_path: &Path,
    ) -> Result<LinearGfmStreamStats, ReferenceBuildError> {
        self.with_repeat_local_rfm_suffix_stream(
            reference,
            group,
            source_blockwise,
            suffix_temp,
            |image, next_suffix| {
                image.write_embedded_local_rfm_with_word::<I, _>(
                    options,
                    next_suffix,
                    primary,
                    primary_path,
                    secondary,
                    secondary_path,
                )
            },
        )
    }

    fn with_repeat_local_rfm_suffix_stream<R>(
        &self,
        reference: &RepeatReferenceDescriptor,
        group: usize,
        source_blockwise: Option<RepeatLocalRfmBuildOptions>,
        suffix_temp: Option<&RepeatSuffixArrayTempDir>,
        consume: impl FnOnce(
            &ReferenceIndexImage<Vec<u8>>,
            &mut dyn FnMut() -> Result<Option<u64>, ReferenceBuildError>,
        ) -> Result<R, ReferenceBuildError>,
    ) -> Result<R, ReferenceBuildError> {
        let image = repeat_reference_subimage(self, reference, group)?;
        match source_blockwise {
            None => {
                let suffix_array = image.naive_linear_suffix_array()?;
                suffix_array.validate(&image.joined)?;
                let mut position = 0usize;
                let mut next_suffix = || {
                    let suffix = suffix_array.rows.get(position).copied();
                    position = position
                        .checked_add(usize::from(suffix.is_some()))
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                    Ok(suffix)
                };
                consume(&image, &mut next_suffix)
            }
            Some(build) => {
                let bucket_size = u64::try_from(image.joined.len())
                    .map_err(|_| ReferenceBuildError::LengthOverflow)?
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let suffix_options = BlockwiseMembershipOptions {
                    format: self.options.format,
                    bucket_size,
                    period: 1024,
                    seed: build.seed,
                };
                if build.thread_count == 1 {
                    let mut suffix_array =
                        KarkkainenBlockwiseSuffixArray::new(&image.joined, suffix_options)
                            .map_err(ReferenceBuildError::SuffixArrayBuild)?;
                    let mut next_suffix = || match suffix_array.next_suffix() {
                        Ok(suffix) => Ok(Some(suffix)),
                        Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
                        Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
                    };
                    consume(&image, &mut next_suffix)
                } else {
                    let text: std::sync::Arc<dyn DnaText> =
                        std::sync::Arc::new(image.joined.clone());
                    let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new_with_text(
                        text,
                        suffix_options,
                        build.thread_count,
                        suffix_temp
                            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                            .base_filename
                            .clone(),
                    )
                    .map_err(ReferenceBuildError::SuffixArrayBuild)?;
                    let mut next_suffix = || match suffix_array.next_suffix() {
                        Ok(suffix) => Ok(Some(suffix)),
                        Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
                        Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
                    };
                    consume(&image, &mut next_suffix)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_embedded_local_rfm_with_word<I: IndexWord, F>(
        &self,
        options: GfmBuildOptions,
        next_suffix: &mut F,
        primary: &mut BufWriter<fs::File>,
        primary_path: &Path,
        secondary: &mut BufWriter<fs::File>,
        secondary_path: &Path,
    ) -> Result<LinearGfmStreamStats, ReferenceBuildError>
    where
        F: FnMut() -> Result<Option<u64>, ReferenceBuildError> + ?Sized,
    {
        if self.reference_names.len() != 1 {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let header = self.gfm_header(options)?;
        let build_options = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        let mut scratch = Vec::with_capacity(I::WIDTH);

        write_build_word_to::<I, _>(
            header.len,
            "GFM joined length",
            build_options,
            primary,
            primary_path,
            &mut scratch,
        )?;
        let header_position = stream_position_build_output(primary, primary_path)?;
        for field in ["GFM GBWT length", "GFM node count"] {
            write_build_word_to::<I, _>(
                0,
                field,
                build_options,
                primary,
                primary_path,
                &mut scratch,
            )?;
        }
        for value in [header.line_rate, 0, header.off_rate, header.ftab_chars] {
            write_build_output(
                primary,
                primary_path,
                &encode_i32_bytes(value, native_endian()),
            )?;
        }
        write_build_word_to::<I, _>(
            0,
            "GFM eftab length",
            build_options,
            primary,
            primary_path,
            &mut scratch,
        )?;
        write_build_output(primary, primary_path, &encode_i32_bytes(0, native_endian()))?;
        write_build_output(primary, primary_path, &self.join_metadata()?.bytes()?)?;

        let body_position = stream_position_build_output(primary, primary_path)?;
        seek_build_output(primary, primary_path, header_position)?;
        for (value, field) in [
            (header.gbwt_len, "GFM GBWT length"),
            (header.num_nodes, "GFM node count"),
        ] {
            write_build_word_to::<I, _>(
                value,
                field,
                build_options,
                primary,
                primary_path,
                &mut scratch,
            )?;
        }
        seek_build_output(primary, primary_path, body_position)?;

        let stats = self.write_linear_gfm_body_with_word::<I, _, _, _>(
            &self.joined,
            options,
            next_suffix,
            primary,
            primary_path,
            secondary,
            secondary_path,
            &LinearBuildHooks::default(),
        )?;

        let primary_end = stream_position_build_output(primary, primary_path)?;
        let eftab_position = header_position
            .checked_add(
                u64::try_from(
                    I::WIDTH
                        .checked_mul(2)
                        .and_then(|value| value.checked_add(16))
                        .ok_or(ReferenceBuildError::AllocationOverflow)?,
                )
                .map_err(|_| ReferenceBuildError::LengthOverflow)?,
            )
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        seek_build_output(primary, primary_path, eftab_position)?;
        write_build_word_to::<I, _>(
            header.eftab_len,
            "GFM eftab length",
            build_options,
            primary,
            primary_path,
            &mut scratch,
        )?;
        seek_build_output(primary, primary_path, primary_end)?;

        let name = self
            .reference_names
            .first()
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let name_end = name
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(name.len());
        write_build_output(primary, primary_path, &name[..name_end])?;
        write_build_output(primary, primary_path, &[0])?;
        Ok(stats)
    }

    /// Construct the bounded single-worker pristine `RefGraph` dependency,
    /// including fragmented `.rf` worker-file serialization, parent stitching,
    /// and source-shaped reverse determinization when required, from the same
    /// source-ordered ALT inputs. `PathGraph`/GBWT construction remains a
    /// separate boundary.
    pub fn reference_graph(
        &self,
        inputs: AltBuildInputs<'_>,
    ) -> Result<TypedReferenceGraph, ReferenceBuildError> {
        self.reference_graph_with_threads(inputs, 1)
    }

    /// Construct the bounded pristine `RefGraph` using the requested source
    /// worker count. Non-fragmented graphs remain single-threaded, matching
    /// pristine; fragmented graphs clamp the count to their chunk count and
    /// stream per-chunk worker state through source-shaped `.rf` files.
    pub fn reference_graph_with_threads(
        &self,
        inputs: AltBuildInputs<'_>,
        thread_count: usize,
    ) -> Result<TypedReferenceGraph, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => Ok(TypedReferenceGraph::Small(
                build_reference_graph_with_threads::<u32, T>(
                    self,
                    &parse_alt_db::<u32, T>(self, inputs)?,
                    thread_count,
                )?,
            )),
            IndexFormat::Large => Ok(TypedReferenceGraph::Large(
                build_reference_graph_with_threads::<u64, T>(
                    self,
                    &parse_alt_db::<u64, T>(self, inputs)?,
                    thread_count,
                )?,
            )),
        }
    }

    /// Construct the single-thread pristine `PathGraph` dependency over the
    /// bounded single-worker `RefGraph`, including fragmented file-backed graph
    /// stitching, prefix generations, pruning, final path edges, and GBWT
    /// row/F-location iterators.
    pub fn path_graph(
        &self,
        inputs: AltBuildInputs<'_>,
    ) -> Result<TypedReferencePathGraph, ReferenceBuildError> {
        self.path_graph_with_threads(inputs, 1)
    }

    /// Construct the pristine `PathGraph` over a `RefGraph` built with the
    /// requested fragmented worker count.
    pub fn path_graph_with_threads(
        &self,
        inputs: AltBuildInputs<'_>,
        thread_count: usize,
    ) -> Result<TypedReferencePathGraph, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => {
                let alt_db = parse_alt_db::<u32, T>(self, inputs)?;
                let graph =
                    build_reference_graph_with_threads::<u32, T>(self, &alt_db, thread_count)?;
                Ok(TypedReferencePathGraph::Small(build_reference_path_graph(
                    graph,
                    u32::MAX as u64,
                    self.options.format,
                    thread_count,
                )?))
            }
            IndexFormat::Large => {
                let alt_db = parse_alt_db::<u64, T>(self, inputs)?;
                let graph =
                    build_reference_graph_with_threads::<u64, T>(self, &alt_db, thread_count)?;
                Ok(TypedReferencePathGraph::Large(build_reference_path_graph(
                    graph,
                    u64::MAX,
                    self.options.format,
                    thread_count,
                )?))
            }
        }
    }

    /// Serialize the bounded single-thread global graph GFM `.1`/`.2` pair.
    ///
    /// The graph row count, node count, and dynamic graph `eftab` length are
    /// derived from the same bounded file-backed `RefGraph`/`PathGraph`
    /// boundary as [`Self::path_graph`]. No graph builder path is exposed as a
    /// CLI.
    pub fn graph_gfm_index_pair(
        &self,
        inputs: AltBuildInputs<'_>,
        options: GfmBuildOptions,
    ) -> Result<GraphGfmIndexPair, ReferenceBuildError> {
        self.graph_gfm_index_pair_with_threads(inputs, options, 1)
    }

    /// Serialize the global graph GFM over a `RefGraph` built with the
    /// requested fragmented worker count.
    pub fn graph_gfm_index_pair_with_threads(
        &self,
        inputs: AltBuildInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
    ) -> Result<GraphGfmIndexPair, ReferenceBuildError> {
        if options.entire_reverse {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "entire-reverse graph input must be constructed before graph GFM serialization",
            ));
        }
        match self.options.format {
            IndexFormat::Small => {
                let alt_db = parse_alt_db::<u32, T>(self, inputs)?;
                self.graph_gfm_index_pair_with_alt_db::<u32>(&alt_db, options, thread_count)
            }
            IndexFormat::Large => {
                let alt_db = parse_alt_db::<u64, T>(self, inputs)?;
                self.graph_gfm_index_pair_with_alt_db::<u64>(&alt_db, options, thread_count)
            }
        }
    }

    fn graph_gfm_index_pair_with_alt_db<I: IndexWord + Send + Sync>(
        &self,
        alt_db: &AltDb<I>,
        options: GfmBuildOptions,
        thread_count: usize,
    ) -> Result<GraphGfmIndexPair, ReferenceBuildError> {
        let graph = build_reference_graph_with_threads::<I, T>(self, alt_db, thread_count)?;
        let max_nodes = match I::WIDTH {
            4 => u32::MAX as u64,
            8 => u64::MAX,
            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
        };
        let path_graph =
            build_reference_path_graph(graph, max_nodes, self.options.format, thread_count)?;
        self.graph_gfm_index_pair_with_word::<I>(path_graph, options)
    }

    /// Assemble the currently authority-covered bounded graph `.1`-`.8`
    /// family from one parsed ALT database. This is library orchestration only;
    /// it does not expose a general `hisat2-build` CLI or unsupported options.
    pub fn bounded_graph_index_family(
        &self,
        inputs: AltBuildInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
    ) -> Result<GraphIndexFamily, ReferenceBuildError> {
        if options.entire_reverse {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "entire-reverse graph input must be constructed before graph GFM serialization",
            ));
        }
        if inputs.snps.is_none() && inputs.splice_sites.is_none() && inputs.exons.is_none() {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "graph family requires SNP, splice-site, or exon input presence",
            ));
        }
        let reference_primary = self.record_bytes()?;
        let reference_secondary = self.packed.clone();
        match self.options.format {
            IndexFormat::Small => self.bounded_graph_index_family_with_word::<u32>(
                inputs,
                options,
                thread_count,
                reference_primary,
                reference_secondary,
            ),
            IndexFormat::Large => self.bounded_graph_index_family_with_word::<u64>(
                inputs,
                options,
                thread_count,
                reference_primary,
                reference_secondary,
            ),
        }
    }

    fn bounded_graph_index_family_with_word<I: IndexWord + Send + Sync>(
        &self,
        inputs: AltBuildInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
        reference_primary: Vec<u8>,
        reference_secondary: Vec<u8>,
    ) -> Result<GraphIndexFamily, ReferenceBuildError> {
        let alt_db = parse_alt_db::<I, T>(self, inputs)?;
        let (seven, eight) =
            encode_alt_db(&alt_db, native_endian()).map_err(ReferenceBuildError::AltCodec)?;
        let global = self.graph_gfm_index_pair_with_alt_db::<I>(&alt_db, options, thread_count)?;
        let local =
            self.local_gfm_index_pair_with_word(Some(&alt_db), LOCAL_GRAPH_GFM_LINE_RATE)?;
        Ok(GraphIndexFamily {
            format: self.options.format,
            global,
            reference_primary,
            reference_secondary,
            local,
            alt: AltIndexPair { seven, eight },
        })
    }

    /// Build and write the graph-family tail after `.3/.4` have already been
    /// emitted by the source-shaped FASTA pass. One semantic ALT database is
    /// shared by raw, global, and local consumers. Encoded ALT buffers are
    /// released before global construction; global sides and offsets stream
    /// through the already-open `.1/.2` files, then local windows stream
    /// through `.5/.6`. No serialized `.4` copy, aggregate GFM pair, or
    /// aggregate `GraphIndexFamily` remains live.
    fn build_and_write_graph_index_tail(
        &self,
        inputs: AltBuildInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
    ) -> Result<(), ReferenceBuildError> {
        if options.entire_reverse {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "entire-reverse graph input must be constructed before graph GFM serialization",
            ));
        }
        if inputs.snps.is_none() && inputs.splice_sites.is_none() && inputs.exons.is_none() {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "graph family requires SNP, splice-site, or exon input presence",
            ));
        }
        match self.options.format {
            IndexFormat::Small => self.build_and_write_graph_index_tail_with_word::<u32>(
                inputs,
                options,
                thread_count,
                basename,
            ),
            IndexFormat::Large => self.build_and_write_graph_index_tail_with_word::<u64>(
                inputs,
                options,
                thread_count,
                basename,
            ),
        }
    }

    fn build_and_write_graph_index_tail_with_word<I: IndexWord + Send + Sync>(
        &self,
        inputs: AltBuildInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
    ) -> Result<(), ReferenceBuildError> {
        // Pristine opens global streams before parsing/writing ALT data.
        let primary_path = reference_path(basename, 1, self.options.format);
        let secondary_path = reference_path(basename, 2, self.options.format);
        let primary =
            fs::File::create(&primary_path).map_err(|source| ReferenceBuildError::Io {
                path: primary_path.clone(),
                source,
            })?;
        let secondary =
            fs::File::create(&secondary_path).map_err(|source| ReferenceBuildError::Io {
                path: secondary_path.clone(),
                source,
            })?;
        let primary = BufWriter::with_capacity(1 << 20, primary);
        let secondary = BufWriter::with_capacity(1 << 20, secondary);

        let alt_db = parse_alt_db::<I, T>(self, inputs)?;
        self.build_and_write_graph_index_tail_from_alt_db::<I>(
            &alt_db,
            options,
            thread_count,
            basename,
            primary,
            primary_path,
            secondary,
            secondary_path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_and_write_graph_index_tail_from_alt_db<I: IndexWord + Send + Sync>(
        &self,
        alt_db: &AltDb<I>,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
        mut primary: BufWriter<fs::File>,
        primary_path: PathBuf,
        mut secondary: BufWriter<fs::File>,
        secondary_path: PathBuf,
    ) -> Result<(), ReferenceBuildError> {
        let (seven, eight) =
            encode_alt_db(&alt_db, native_endian()).map_err(ReferenceBuildError::AltCodec)?;
        write_graph_index_family_part(&reference_path(basename, 7, self.options.format), &seven)?;
        write_graph_index_family_part(&reference_path(basename, 8, self.options.format), &eight)?;
        drop(seven);
        drop(eight);

        self.write_graph_gfm_index_pair_with_alt_db::<I, _, _>(
            alt_db,
            options,
            thread_count,
            &mut primary,
            &primary_path,
            &mut secondary,
            &secondary_path,
        )?;
        primary.flush().map_err(|source| ReferenceBuildError::Io {
            path: primary_path,
            source,
        })?;
        secondary
            .flush()
            .map_err(|source| ReferenceBuildError::Io {
                path: secondary_path,
                source,
            })?;
        drop(primary);
        drop(secondary);

        // Pristine `HGFM` opens `.5` then `.6` before writing either header.
        let local_primary_path = reference_path(basename, 5, self.options.format);
        let local_secondary_path = reference_path(basename, 6, self.options.format);
        let local_primary =
            fs::File::create(&local_primary_path).map_err(|source| ReferenceBuildError::Io {
                path: local_primary_path.clone(),
                source,
            })?;
        let local_secondary =
            fs::File::create(&local_secondary_path).map_err(|source| ReferenceBuildError::Io {
                path: local_secondary_path.clone(),
                source,
            })?;
        let mut local_primary = BufWriter::with_capacity(1 << 20, local_primary);
        let mut local_secondary = BufWriter::with_capacity(1 << 20, local_secondary);
        self.write_local_gfm_index_pair_with_word_and_threads::<I, _, _>(
            Some(&alt_db),
            LOCAL_GRAPH_GFM_LINE_RATE,
            thread_count,
            &mut local_primary,
            &local_primary_path,
            &mut local_secondary,
            &local_secondary_path,
        )?;
        local_primary
            .flush()
            .map_err(|source| ReferenceBuildError::Io {
                path: local_primary_path,
                source,
            })?;
        local_secondary
            .flush()
            .map_err(|source| ReferenceBuildError::Io {
                path: local_secondary_path,
                source,
            })?;
        Ok(())
    }
}

impl ReferenceIndexImage<PackedDnaString> {
    fn build_and_write_packed_index_tail_from_paths(
        &self,
        inputs: AltBuildPathInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
        repeat_parent: bool,
    ) -> Result<(), ReferenceBuildError> {
        if options.entire_reverse {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "entire-reverse graph input must be constructed before graph GFM serialization",
            ));
        }
        if inputs.snps.is_none() && inputs.splice_sites.is_none() && inputs.exons.is_none() {
            if repeat_parent && inputs.haplotypes.is_none() {
                return self.build_and_write_linear_index_tail(
                    options,
                    thread_count,
                    basename,
                    LinearSaBuildOptions::default(),
                    &LinearBuildHooks::default(),
                );
            }
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "graph family requires SNP, splice-site, or exon input presence",
            ));
        }
        match self.options.format {
            IndexFormat::Small => self
                .build_and_write_packed_index_tail_from_paths_with_word::<u32>(
                    inputs,
                    options,
                    thread_count,
                    basename,
                    repeat_parent,
                ),
            IndexFormat::Large => self
                .build_and_write_packed_index_tail_from_paths_with_word::<u64>(
                    inputs,
                    options,
                    thread_count,
                    basename,
                    repeat_parent,
                ),
        }
    }

    fn build_and_write_packed_index_tail_from_paths_with_word<I: IndexWord + Send + Sync>(
        &self,
        inputs: AltBuildPathInputs<'_>,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
        repeat_parent: bool,
    ) -> Result<(), ReferenceBuildError> {
        // Pristine opens global streams before parsing/writing ALT data.
        let primary_path = reference_path(basename, 1, self.options.format);
        let secondary_path = reference_path(basename, 2, self.options.format);
        let primary =
            fs::File::create(&primary_path).map_err(|source| ReferenceBuildError::Io {
                path: primary_path.clone(),
                source,
            })?;
        let secondary =
            fs::File::create(&secondary_path).map_err(|source| ReferenceBuildError::Io {
                path: secondary_path.clone(),
                source,
            })?;
        let primary = BufWriter::with_capacity(1 << 20, primary);
        let secondary = BufWriter::with_capacity(1 << 20, secondary);
        let alt_db = parse_alt_db_from_paths::<I, _>(self, inputs)?;
        if repeat_parent && alt_db.alts.is_empty() {
            // Named annotations select graph line rates even when parsing yields no ALTs.
            // The linear writer opens its own streams for each SA allocation attempt.
            drop(primary);
            drop(secondary);
            let (seven, eight) =
                encode_alt_db(&alt_db, native_endian()).map_err(ReferenceBuildError::AltCodec)?;
            return self.build_and_write_linear_index_tail_with_word::<I>(
                options,
                thread_count,
                basename,
                LinearSaBuildOptions::default(),
                &LinearBuildHooks::default(),
                AltIndexPair { seven, eight },
                LOCAL_GRAPH_GFM_LINE_RATE,
            );
        }
        self.build_and_write_graph_index_tail_from_alt_db::<I>(
            &alt_db,
            options,
            thread_count,
            basename,
            primary,
            primary_path,
            secondary,
            secondary_path,
        )
    }

    fn build_and_write_linear_index_tail(
        &self,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
        sa_options: LinearSaBuildOptions,
        hooks: &LinearBuildHooks,
    ) -> Result<(), ReferenceBuildError> {
        if options.entire_reverse {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "entire-reverse input must be constructed before linear GFM serialization",
            ));
        }
        match self.options.format {
            IndexFormat::Small => self.build_and_write_linear_index_tail_with_word::<u32>(
                options,
                thread_count,
                basename,
                sa_options,
                hooks,
                self.no_alt_index_pair()?,
                LOCAL_GFM_LINE_RATE,
            ),
            IndexFormat::Large => self.build_and_write_linear_index_tail_with_word::<u64>(
                options,
                thread_count,
                basename,
                sa_options,
                hooks,
                self.no_alt_index_pair()?,
                LOCAL_GFM_LINE_RATE,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_and_write_linear_index_tail_with_word<I: IndexWord + Send + Sync>(
        &self,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
        sa_options: LinearSaBuildOptions,
        hooks: &LinearBuildHooks,
        encoded_alt: AltIndexPair,
        local_line_rate: i32,
    ) -> Result<(), ReferenceBuildError> {
        let sa_options = sa_options.validate(self.options.format, thread_count)?;
        let ftab_chars = u32::try_from(options.ftab_chars)
            .ok()
            .filter(|value| (1..=16).contains(value))
            .ok_or(ReferenceBuildError::UnsupportedGfmLayout(
                "linear GFM ftabChars must be in 1..=16",
            ))?;
        let line_rate = u32::try_from(options.line_rate)
            .ok()
            .filter(|value| (4..32).contains(value))
            .ok_or(ReferenceBuildError::UnsupportedGfmLayout(
                "lineRate must be in 4..32",
            ))?;
        let (bmax, bmax_divisor) = match sa_options.bucket_size {
            LinearSaBucketSize::Absolute(value) => (Some(value), None),
            LinearSaBucketSize::Divisor(value) => (None, Some(u64::from(value))),
        };
        let allocation_options = BlockwiseAllocationPolicyOptions {
            format: self.options.format,
            joined_length: self.joined.len() as u64,
            thread_count,
            bmax,
            bmax_sqrt_multiplier: None,
            bmax_divisor,
            dcv: sa_options.dcv,
            ftab_length: (1u64 << (ftab_chars * 2)) + 1,
            side_size: 1u64 << line_rate,
            automatic_memory: sa_options.automatic_memory,
            packed: true,
        };
        write_graph_index_family_part(
            &reference_path(basename, 7, self.options.format),
            &encoded_alt.seven,
        )?;
        write_graph_index_family_part(
            &reference_path(basename, 8, self.options.format),
            &encoded_alt.eight,
        )?;
        drop(encoded_alt);

        let plan = run_blockwise_allocation_policy(allocation_options, |attempt| {
            hooks.record_attempt(attempt);
            if attempt.ordinal > 0 {
                eprintln!(
                    "linear SA retry: attempt={} bmax={} dcv={}",
                    attempt.ordinal + 1,
                    attempt.bmax,
                    attempt.dcv
                );
            }
            let result = (|| {
                probe_blockwise_allocations(attempt, allocation_options, hooks)?;
                self.write_linear_global_attempt::<I>(
                    options,
                    thread_count,
                    basename,
                    BlockwiseMembershipOptions {
                        format: self.options.format,
                        bucket_size: attempt.bmax,
                        period: attempt.dcv,
                        seed: 0,
                    },
                    hooks,
                )
            })();
            match result {
                Ok(()) => Ok(true),
                Err(error) if error.is_allocation_failure() => {
                    eprintln!(
                        "linear SA allocation failure: attempt={} bmax={} dcv={}",
                        attempt.ordinal + 1,
                        attempt.bmax,
                        attempt.dcv
                    );
                    Ok(false)
                }
                Err(error) => Err(error),
            }
        })?;
        if plan.terminal != BlockwiseAllocationTerminal::Success {
            return Err(ReferenceBuildError::AllocationFailed);
        }

        let local_primary_path = reference_path(basename, 5, self.options.format);
        let local_secondary_path = reference_path(basename, 6, self.options.format);
        let local_primary =
            fs::File::create(&local_primary_path).map_err(|source| ReferenceBuildError::Io {
                path: local_primary_path.clone(),
                source,
            })?;
        let local_secondary =
            fs::File::create(&local_secondary_path).map_err(|source| ReferenceBuildError::Io {
                path: local_secondary_path.clone(),
                source,
            })?;
        let mut local_primary = BufWriter::with_capacity(1 << 20, local_primary);
        let mut local_secondary = BufWriter::with_capacity(1 << 20, local_secondary);
        self.write_local_gfm_index_pair_with_word_and_threads::<I, _, _>(
            None,
            local_line_rate,
            thread_count,
            &mut local_primary,
            &local_primary_path,
            &mut local_secondary,
            &local_secondary_path,
        )?;
        local_primary
            .flush()
            .map_err(|source| ReferenceBuildError::Io {
                path: local_primary_path,
                source,
            })?;
        local_secondary
            .flush()
            .map_err(|source| ReferenceBuildError::Io {
                path: local_secondary_path,
                source,
            })?;
        Ok(())
    }

    fn write_linear_global_attempt<I: IndexWord + Send + Sync>(
        &self,
        options: GfmBuildOptions,
        thread_count: usize,
        basename: &Path,
        suffix_options: BlockwiseMembershipOptions,
        hooks: &LinearBuildHooks,
    ) -> Result<(), ReferenceBuildError> {
        let primary_path = reference_path(basename, 1, self.options.format);
        let secondary_path = reference_path(basename, 2, self.options.format);
        let primary =
            fs::File::create(&primary_path).map_err(|source| ReferenceBuildError::Io {
                path: primary_path.clone(),
                source,
            })?;
        let secondary =
            fs::File::create(&secondary_path).map_err(|source| ReferenceBuildError::Io {
                path: secondary_path.clone(),
                source,
            })?;
        let mut primary = BufWriter::with_capacity(hooks.output_buffer_capacity(), primary);
        let mut secondary = BufWriter::with_capacity(hooks.output_buffer_capacity(), secondary);
        let result = (|| {
            write_build_output(
                &mut primary,
                &primary_path,
                &self.gfm_primary_prefix_bytes(options)?,
            )?;
            write_build_output(
                &mut secondary,
                &secondary_path,
                &self.gfm_secondary_prefix_bytes(),
            )?;
            if thread_count == 1 {
                let mut suffix_array = KarkkainenBlockwiseSuffixArray::new_packed_with_hooks(
                    &self.joined,
                    suffix_options,
                    hooks,
                )?;
                let mut next_suffix =
                    linear_suffix_source(|| suffix_array.next_suffix(), hooks, &primary_path);
                self.write_linear_gfm_body_with_word::<I, _, _, _>(
                    &self.joined,
                    options,
                    &mut next_suffix,
                    &mut primary,
                    &primary_path,
                    &mut secondary,
                    &secondary_path,
                    hooks,
                )?;
            } else {
                let suffix_temp = LinearSuffixArrayTempDir::new()?;
                hooks.record_temp_path(&suffix_temp.path);
                let text = std::sync::Arc::new(self.joined.try_clone()?);
                let mut suffix_array =
                    ThreadedKarkkainenBlockwiseSuffixArray::new_packed_with_hooks(
                        text,
                        suffix_options,
                        thread_count,
                        suffix_temp.base_filename.clone(),
                        hooks.clone(),
                    )?;
                let mut next_suffix =
                    linear_suffix_source(|| suffix_array.next_suffix(), hooks, &primary_path);
                let write_result = self.write_linear_gfm_body_with_word::<I, _, _, _>(
                    &self.joined,
                    options,
                    &mut next_suffix,
                    &mut primary,
                    &primary_path,
                    &mut secondary,
                    &secondary_path,
                    hooks,
                );
                drop(next_suffix);
                let worker_result = if write_result.is_ok() {
                    suffix_array.finish()
                } else {
                    suffix_array.cancel_and_finish()
                };
                if let Some((path, source)) = suffix_array.take_io_error() {
                    return Err(ReferenceBuildError::Io { path, source });
                }
                // Join before deciding whether to retry. A later I/O failure
                // must not be hidden by an earlier allocation failure.
                if let Err(error) = worker_result {
                    if write_result
                        .as_ref()
                        .err()
                        .is_none_or(|error| error.is_allocation_failure())
                    {
                        return Err(error.into());
                    }
                }
                write_result?;
            }
            for name in &self.reference_names {
                let end = name
                    .iter()
                    .position(|&byte| byte == 0)
                    .unwrap_or(name.len());
                write_build_output(&mut primary, &primary_path, &name[..end])?;
                write_build_output(&mut primary, &primary_path, b"\n")?;
            }
            write_build_output(&mut primary, &primary_path, &[0])?;
            primary.flush().map_err(|source| ReferenceBuildError::Io {
                path: primary_path.clone(),
                source,
            })?;
            secondary
                .flush()
                .map_err(|source| ReferenceBuildError::Io {
                    path: secondary_path.clone(),
                    source,
                })?;
            Ok(())
        })();
        // BufWriter::drop otherwise flushes a failed attempt. into_parts drops
        // pending bytes without writing and closes both files before retry.
        drop(primary.into_parts());
        drop(secondary.into_parts());
        result
    }
}

impl<T: DnaText> ReferenceIndexImage<T> {
    fn graph_gfm_index_pair_with_word<I: IndexWord>(
        &self,
        path_graph: ReferencePathGraph<I>,
        options: GfmBuildOptions,
    ) -> Result<GraphGfmIndexPair, ReferenceBuildError> {
        let mut primary = io::Cursor::new(Vec::new());
        let mut secondary = Vec::new();
        self.write_graph_gfm_index_pair_with_word::<I, _, _>(
            path_graph,
            options,
            &mut primary,
            Path::new("<memory-graph-gfm-primary>"),
            &mut secondary,
            Path::new("<memory-graph-gfm-secondary>"),
        )?;
        Ok(GraphGfmIndexPair {
            primary: primary.into_inner(),
            secondary,
        })
    }

    fn write_graph_gfm_index_pair_with_alt_db<
        I: IndexWord + Send + Sync,
        W1: Write + Seek + ?Sized,
        W2: Write + ?Sized,
    >(
        &self,
        alt_db: &AltDb<I>,
        options: GfmBuildOptions,
        thread_count: usize,
        primary: &mut W1,
        primary_path: &Path,
        secondary: &mut W2,
        secondary_path: &Path,
    ) -> Result<GfmBodyStreamStats, ReferenceBuildError> {
        let graph = build_reference_graph_with_threads::<I, T>(self, alt_db, thread_count)?;
        let max_nodes = match I::WIDTH {
            4 => u32::MAX as u64,
            8 => u64::MAX,
            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
        };
        let path_graph =
            build_reference_path_graph(graph, max_nodes, self.options.format, thread_count)?;
        self.write_graph_gfm_index_pair_with_word::<I, _, _>(
            path_graph,
            options,
            primary,
            primary_path,
            secondary,
            secondary_path,
        )
    }

    fn write_graph_gfm_index_pair_with_word<
        I: IndexWord,
        W1: Write + Seek + ?Sized,
        W2: Write + ?Sized,
    >(
        &self,
        path_graph: ReferencePathGraph<I>,
        mut options: GfmBuildOptions,
        primary: &mut W1,
        primary_path: &Path,
        secondary: &mut W2,
        secondary_path: &Path,
    ) -> Result<GfmBodyStreamStats, ReferenceBuildError> {
        let requested = (options.gbwt_len, options.num_nodes, options.eftab_len);
        options.gbwt_len = Some(0);
        options.num_nodes = Some(0);
        options.eftab_len = Some(0);
        write_build_output(
            primary,
            primary_path,
            &self.gfm_primary_prefix_bytes(options)?,
        )?;
        write_build_output(
            secondary,
            secondary_path,
            &self.gfm_secondary_prefix_bytes(),
        )?;
        let stats = write_graph_gfm_body_with_word::<I, I, _, _>(
            path_graph,
            options,
            self.options.format,
            primary,
            primary_path,
            secondary,
            secondary_path,
        )?;
        let joined_len =
            u64::try_from(self.joined.len()).map_err(|_| ReferenceBuildError::LengthOverflow)?;
        if joined_len >= stats.gbwt_len {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        for (requested, actual, field) in [
            (requested.0, stats.gbwt_len, "graph GFM GBWT length"),
            (requested.1, stats.num_nodes, "graph GFM node count"),
            (requested.2, stats.eftab_len, "graph GFM eftab length"),
        ] {
            if requested.is_some_and(|requested| requested != actual) {
                return Err(ReferenceBuildError::UnsupportedGfmLayout(field));
            }
        }
        options.gbwt_len = Some(stats.gbwt_len);
        options.num_nodes = Some(stats.num_nodes);
        options.eftab_len = Some(stats.eftab_len);

        let body_end = stream_position_build_output(primary, primary_path)?;
        seek_build_output(primary, primary_path, 0)?;
        write_build_output(
            primary,
            primary_path,
            &self.gfm_primary_prefix_bytes(options)?,
        )?;
        seek_build_output(primary, primary_path, body_end)?;
        write_build_output(primary, primary_path, &self.reference_names_bytes())?;
        Ok(stats)
    }

    fn alt_index_pair_with_word<I: IndexWord>(
        &self,
        inputs: AltBuildInputs<'_>,
    ) -> Result<AltIndexPair, ReferenceBuildError> {
        let value = parse_alt_db::<I, T>(self, inputs)?;
        let (seven, eight) =
            encode_alt_db(&value, native_endian()).map_err(ReferenceBuildError::AltCodec)?;
        Ok(AltIndexPair { seven, eight })
    }

    /// Port the `HGFM` reference-window partition and joined-coordinate
    /// advancement performed before local `.5/.6` serialization.
    pub fn local_gfm_window_plan(&self) -> Result<LocalGfmWindowPlan, ReferenceBuildError> {
        let mut reference_lengths = Vec::new();
        let mut windows_by_reference = Vec::<Vec<Vec<ReferenceBuildRecord>>>::new();
        let mut cumulative_length = 0u64;

        for (record_index, record) in self.records.iter().enumerate() {
            if record.first {
                if !windows_by_reference.is_empty() {
                    reference_lengths.push(cumulative_length);
                }
                cumulative_length = 0;
                windows_by_reference.push(Vec::new());
            } else if record_index == 0 {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            let windows = windows_by_reference
                .last_mut()
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            let next_cumulative = cumulative_length
                .checked_add(record.off)
                .and_then(|value| value.checked_add(record.len))
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let mut local_offset = cumulative_length / LOCAL_GFM_INTERVAL * LOCAL_GFM_INTERVAL;
            if local_offset >= LOCAL_GFM_INTERVAL {
                local_offset -= LOCAL_GFM_INTERVAL;
            }
            while local_offset < next_cumulative {
                if local_offset
                    .checked_add(LOCAL_GFM_SIZE)
                    .ok_or(ReferenceBuildError::LengthOverflow)?
                    <= cumulative_length
                {
                    local_offset = local_offset
                        .checked_add(LOCAL_GFM_INTERVAL)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                    continue;
                }
                let local_index = usize::try_from(local_offset / LOCAL_GFM_INTERVAL)
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                if local_index == windows.len() {
                    windows.push(Vec::new());
                } else if local_index > windows.len() {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                let window = &mut windows[local_index];
                let local_end = local_offset
                    .checked_add(LOCAL_GFM_SIZE)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let ambiguous_end = cumulative_length
                    .checked_add(record.off)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let (off, len) = if local_end < ambiguous_end {
                    (
                        local_end
                            .checked_sub(local_offset.max(cumulative_length))
                            .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
                        0,
                    )
                } else {
                    let off = if local_offset < ambiguous_end {
                        record.off.checked_sub(
                            local_offset
                                .checked_sub(cumulative_length)
                                .unwrap_or_default(),
                        )
                    } else {
                        Some(0)
                    }
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                    let len = next_cumulative
                        .min(local_end)
                        .checked_sub(local_offset.max(ambiguous_end))
                        .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                    (off, len)
                };
                window.push(ReferenceBuildRecord {
                    off,
                    len,
                    first: window.is_empty(),
                });
                local_offset = local_offset
                    .checked_add(LOCAL_GFM_INTERVAL)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
            }
            cumulative_length = next_cumulative;
        }
        if windows_by_reference.is_empty() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        reference_lengths.push(cumulative_length);

        let expected_references = windows_by_reference.len();
        if reference_lengths.len() != expected_references {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let mut windows = Vec::new();
        let mut joined_offset = 0u64;
        for (reference_id, reference_windows) in windows_by_reference.into_iter().enumerate() {
            let reference_length = reference_lengths[reference_id];
            let expected_windows = reference_length
                .checked_add(LOCAL_GFM_INTERVAL - 1)
                .ok_or(ReferenceBuildError::LengthOverflow)?
                / LOCAL_GFM_INTERVAL;
            if reference_windows.len() as u64 != expected_windows {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            for (window_index, records) in reference_windows.into_iter().enumerate() {
                let local_offset = (window_index as u64)
                    .checked_mul(LOCAL_GFM_INTERVAL)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let index_size = reference_length
                    .checked_sub(local_offset)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                    .min(LOCAL_GFM_SIZE);
                let mut local_length = 0u64;
                let mut unambiguous_len = 0u64;
                let mut interval_unambiguous_len = 0u64;
                for record in &records {
                    if record.off == 0 && record.len == 0 {
                        return Err(ReferenceBuildError::InvalidRecordLayout);
                    }
                    local_length = local_length
                        .checked_add(record.off)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                    if local_length < LOCAL_GFM_INTERVAL && record.len > 0 {
                        interval_unambiguous_len = interval_unambiguous_len
                            .checked_add(record.len.min(LOCAL_GFM_INTERVAL - local_length))
                            .ok_or(ReferenceBuildError::LengthOverflow)?;
                    }
                    unambiguous_len = unambiguous_len
                        .checked_add(record.len)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                    local_length = local_length
                        .checked_add(record.len)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                }
                if local_length != index_size {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                windows.push(LocalGfmWindow {
                    reference_id: reference_id as u64,
                    local_offset,
                    joined_offset,
                    index_size,
                    records,
                    unambiguous_len,
                    interval_unambiguous_len,
                });
                joined_offset = joined_offset
                    .checked_add(interval_unambiguous_len)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
            }
        }
        if joined_offset != self.unambiguous_len {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        Ok(LocalGfmWindowPlan {
            reference_lengths,
            windows,
        })
    }

    /// Serialize the complete linear hierarchical `.5`/`.6` pair.
    ///
    /// Pristine `HGFM::gbwt_worker` constructs each nonempty local suffix
    /// array as a single Karkkainen block with the configured difference-cover
    /// period. Local coordinates retain the outer index width, while every
    /// GFM word in the entry body is the fixed `uint16_t local_index_t`.
    pub fn linear_local_gfm_index_pair(&self) -> Result<LocalGfmIndexPair, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => {
                self.local_gfm_index_pair_with_word::<u32>(None, LOCAL_GFM_LINE_RATE)
            }
            IndexFormat::Large => {
                self.local_gfm_index_pair_with_word::<u64>(None, LOCAL_GFM_LINE_RATE)
            }
        }
    }

    /// Serialize the bounded non-exploding hierarchical graph `.5`/`.6` pair.
    ///
    /// Pristine chooses the graph local line rate when a SNP, splice-site, or
    /// exon file is present, even when a particular window has no usable graph
    /// ALT and therefore falls back to a linear local body.
    pub fn graph_local_gfm_index_pair(
        &self,
        inputs: AltBuildInputs<'_>,
    ) -> Result<LocalGfmIndexPair, ReferenceBuildError> {
        if inputs.snps.is_none() && inputs.splice_sites.is_none() && inputs.exons.is_none() {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "local graph GFM requires SNP, splice-site, or exon input presence",
            ));
        }
        match self.options.format {
            IndexFormat::Small => {
                let alt_db = parse_alt_db::<u32, T>(self, inputs)?;
                self.local_gfm_index_pair_with_word(Some(&alt_db), LOCAL_GRAPH_GFM_LINE_RATE)
            }
            IndexFormat::Large => {
                let alt_db = parse_alt_db::<u64, T>(self, inputs)?;
                self.local_gfm_index_pair_with_word(Some(&alt_db), LOCAL_GRAPH_GFM_LINE_RATE)
            }
        }
    }

    fn local_gfm_index_pair_with_word<I: IndexWord + Send + Sync>(
        &self,
        alt_db: Option<&AltDb<I>>,
        line_rate: i32,
    ) -> Result<LocalGfmIndexPair, ReferenceBuildError> {
        let mut primary = io::Cursor::new(Vec::new());
        let mut secondary = Vec::new();
        self.write_local_gfm_index_pair_with_word::<I, _, _>(
            alt_db,
            line_rate,
            &mut primary,
            Path::new("<memory-local-gfm-primary>"),
            &mut secondary,
            Path::new("<memory-local-gfm-secondary>"),
        )?;
        Ok(LocalGfmIndexPair {
            primary: primary.into_inner(),
            secondary,
        })
    }

    fn write_local_gfm_index_pair_with_word<
        I: IndexWord + Send + Sync,
        W1: Write + Seek + ?Sized,
        W2: Write + ?Sized,
    >(
        &self,
        alt_db: Option<&AltDb<I>>,
        line_rate: i32,
        primary: &mut W1,
        primary_path: &Path,
        secondary: &mut W2,
        secondary_path: &Path,
    ) -> Result<Vec<LocalGfmWindowStreamStats>, ReferenceBuildError> {
        self.write_local_gfm_index_pair_with_word_and_threads::<I, _, _>(
            alt_db,
            line_rate,
            1,
            primary,
            primary_path,
            secondary,
            secondary_path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_local_gfm_index_pair_with_word_and_threads<
        I: IndexWord + Send + Sync,
        W1: Write + Seek + ?Sized,
        W2: Write + ?Sized,
    >(
        &self,
        alt_db: Option<&AltDb<I>>,
        line_rate: i32,
        thread_count: usize,
        primary: &mut W1,
        primary_path: &Path,
        secondary: &mut W2,
        secondary_path: &Path,
    ) -> Result<Vec<LocalGfmWindowStreamStats>, ReferenceBuildError> {
        if thread_count == 0 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "local GFM thread count must be positive",
            ));
        }
        let plan = self.local_gfm_window_plan()?;
        let build_options = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        let mut encoded_word = Vec::with_capacity(I::WIDTH.max(4));
        write_build_output(
            primary,
            primary_path,
            &encode_i32_bytes(1, build_options.endian),
        )?;
        write_build_output(
            secondary,
            secondary_path,
            &encode_i32_bytes(1, build_options.endian),
        )?;
        let window_count =
            u64::try_from(plan.windows.len()).map_err(|_| ReferenceBuildError::LengthOverflow)?;
        write_build_word_to::<I, _>(
            window_count,
            "local GFM count",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
        for value in [line_rate, 2, LOCAL_GFM_OFF_RATE, LOCAL_GFM_FTAB_CHARS, -1] {
            write_build_output(
                primary,
                primary_path,
                &encode_i32_bytes(value, build_options.endian),
            )?;
        }

        let mut stream_stats = Vec::new();
        stream_stats
            .try_reserve_exact(plan.windows.len())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        if thread_count > 1 {
            self.write_local_gfm_windows_parallel::<I, _, _>(
                alt_db,
                line_rate,
                thread_count,
                &plan.windows,
                primary,
                primary_path,
                secondary,
                secondary_path,
                &mut stream_stats,
            )?;
            write_build_output(primary, primary_path, &[0])?;
            return Ok(stream_stats);
        }
        for window in &plan.windows {
            for (value, field) in [
                (window.reference_id, "local GFM reference id"),
                (window.local_offset, "local GFM reference offset"),
                (window.joined_offset, "local GFM joined offset"),
            ] {
                write_build_word_to::<I, _>(
                    value,
                    field,
                    build_options,
                    primary,
                    primary_path,
                    &mut encoded_word,
                )?;
            }
            if window.unambiguous_len == 0 {
                for _ in 0..4 {
                    write_build_word_to::<u16, _>(
                        0,
                        "empty local GFM header field",
                        build_options,
                        primary,
                        primary_path,
                        &mut encoded_word,
                    )?;
                }
                continue;
            }

            write_build_word_to::<u16, _>(
                window.unambiguous_len,
                "local GFM joined length",
                build_options,
                primary,
                primary_path,
                &mut encoded_word,
            )?;
            let dimensions_position = stream_position_build_output(primary, primary_path)?;
            for _ in 0..3 {
                write_build_word_to::<u16, _>(
                    0,
                    "local GFM dimension placeholder",
                    build_options,
                    primary,
                    primary_path,
                    &mut encoded_word,
                )?;
            }
            write_build_output(
                primary,
                primary_path,
                &local_join_metadata_bytes(window, build_options)?,
            )?;

            let joined_offset = usize::try_from(window.joined_offset)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let unambiguous_len = usize::try_from(window.unambiguous_len)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let text = DnaTextWindow::new(&self.joined, joined_offset, unambiguous_len)?;
            let local_alt_db = alt_db
                .map(|alt_db| extract_local_alt_db(alt_db, window, self.options.format))
                .transpose()?;
            let graph_stats = if let Some(mut local_alt_db) = local_alt_db {
                loop {
                    if local_alt_db.alts.is_empty() {
                        break None;
                    }
                    let graph = match build_reference_graph_from_text(
                        &text,
                        self.options.format,
                        &local_alt_db,
                    ) {
                        Ok(graph) => graph,
                        Err(ReferenceBuildError::NonGraphReference) => break None,
                        Err(error) => return Err(error),
                    };
                    let path_graph = match build_reference_path_graph(
                        graph,
                        LOCAL_MAX_GBWT,
                        self.options.format,
                        1,
                    ) {
                        Ok(path_graph) => path_graph,
                        Err(ReferenceBuildError::PathGraphExplosion) => {
                            thin_local_alt_db_after_explosion(
                                &mut local_alt_db,
                                self.options.format,
                            )?;
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    if path_graph.edges.len() as u64 > LOCAL_MAX_GBWT {
                        thin_local_alt_db_after_explosion(&mut local_alt_db, self.options.format)?;
                        continue;
                    }
                    let options = GfmBuildOptions {
                        version: PINNED_HISAT2_INDEX_VERSION,
                        line_rate,
                        off_rate: LOCAL_GFM_OFF_RATE,
                        ftab_chars: LOCAL_GFM_FTAB_CHARS,
                        entire_reverse: false,
                        gbwt_len: None,
                        num_nodes: None,
                        eftab_len: None,
                    };
                    break Some(write_graph_gfm_body_with_word::<I, u16, _, _>(
                        path_graph,
                        options,
                        self.options.format,
                        primary,
                        primary_path,
                        secondary,
                        secondary_path,
                    )?);
                }
            } else {
                None
            };
            let (stats, graph) = if let Some(stats) = graph_stats {
                (stats, true)
            } else {
                let bucket_size = window
                    .unambiguous_len
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let mut suffix_array = KarkkainenBlockwiseSuffixArray::new(
                    &text,
                    BlockwiseMembershipOptions {
                        format: self.options.format,
                        bucket_size,
                        period: LOCAL_GFM_DCV,
                        seed: 0,
                    },
                )
                .map_err(ReferenceBuildError::SuffixArrayBuild)?;
                let mut next_suffix = || match suffix_array.next_suffix() {
                    Ok(suffix) => Ok(Some(suffix)),
                    Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
                    Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
                };
                let stats = write_local_linear_gfm_body_with_word::<u16, _, _, _>(
                    &text,
                    line_rate,
                    LOCAL_GFM_OFF_RATE,
                    LOCAL_GFM_FTAB_CHARS,
                    build_options,
                    &mut next_suffix,
                    primary,
                    primary_path,
                    secondary,
                    secondary_path,
                )?;
                (stats, false)
            };

            let body_end = stream_position_build_output(primary, primary_path)?;
            seek_build_output(primary, primary_path, dimensions_position)?;
            for (value, field) in [
                (stats.gbwt_len, "local GFM GBWT length"),
                (stats.num_nodes, "local GFM node count"),
                (stats.eftab_len, "local GFM eftab length"),
            ] {
                write_build_word_to::<u16, _>(
                    value,
                    field,
                    build_options,
                    primary,
                    primary_path,
                    &mut encoded_word,
                )?;
            }
            seek_build_output(primary, primary_path, body_end)?;
            stream_stats.push(LocalGfmWindowStreamStats { graph, body: stats });
        }
        write_build_output(primary, primary_path, &[0])?;
        Ok(stream_stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_local_gfm_windows_parallel<
        I: IndexWord + Send + Sync,
        W1: Write + ?Sized,
        W2: Write + ?Sized,
    >(
        &self,
        alt_db: Option<&AltDb<I>>,
        line_rate: i32,
        thread_count: usize,
        windows: &[LocalGfmWindow],
        primary: &mut W1,
        primary_path: &Path,
        secondary: &mut W2,
        secondary_path: &Path,
        stream_stats: &mut Vec<LocalGfmWindowStreamStats>,
    ) -> Result<(), ReferenceBuildError> {
        let mut reference_start = 0usize;
        while reference_start < windows.len() {
            let reference_id = windows[reference_start].reference_id;
            let mut reference_end = reference_start + 1;
            while reference_end < windows.len()
                && windows[reference_end].reference_id == reference_id
            {
                reference_end += 1;
            }
            for batch in windows[reference_start..reference_end].chunks(thread_count) {
                let artifacts = thread::scope(|scope| {
                    let mut workers = Vec::with_capacity(batch.len());
                    for window in batch {
                        workers.push(scope.spawn(move || {
                            self.build_local_gfm_window_artifact::<I>(alt_db, line_rate, window)
                        }));
                    }
                    let mut artifacts = Vec::with_capacity(workers.len());
                    for worker in workers {
                        artifacts.push(
                            worker
                                .join()
                                .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??,
                        );
                    }
                    Ok::<_, ReferenceBuildError>(artifacts)
                })?;
                for artifact in artifacts {
                    write_build_output(primary, primary_path, &artifact.primary)?;
                    write_build_output(secondary, secondary_path, &artifact.secondary)?;
                    if let Some(stats) = artifact.stats {
                        stream_stats.push(stats);
                    }
                }
            }
            reference_start = reference_end;
        }
        Ok(())
    }

    fn build_local_gfm_window_artifact<I: IndexWord + Send + Sync>(
        &self,
        alt_db: Option<&AltDb<I>>,
        line_rate: i32,
        window: &LocalGfmWindow,
    ) -> Result<LocalGfmWindowArtifact, ReferenceBuildError> {
        let build_options = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        let primary_path = Path::new("<memory-local-gfm-window-primary>");
        let secondary_path = Path::new("<memory-local-gfm-window-secondary>");
        let mut primary = io::Cursor::new(Vec::new());
        let mut secondary = Vec::new();
        let mut encoded_word = Vec::with_capacity(I::WIDTH.max(4));
        for (value, field) in [
            (window.reference_id, "local GFM reference id"),
            (window.local_offset, "local GFM reference offset"),
            (window.joined_offset, "local GFM joined offset"),
        ] {
            write_build_word_to::<I, _>(
                value,
                field,
                build_options,
                &mut primary,
                primary_path,
                &mut encoded_word,
            )?;
        }
        if window.unambiguous_len == 0 {
            for _ in 0..4 {
                write_build_word_to::<u16, _>(
                    0,
                    "empty local GFM header field",
                    build_options,
                    &mut primary,
                    primary_path,
                    &mut encoded_word,
                )?;
            }
            return Ok(LocalGfmWindowArtifact {
                primary: primary.into_inner(),
                secondary,
                stats: None,
            });
        }

        write_build_word_to::<u16, _>(
            window.unambiguous_len,
            "local GFM joined length",
            build_options,
            &mut primary,
            primary_path,
            &mut encoded_word,
        )?;
        let dimensions_position = stream_position_build_output(&mut primary, primary_path)?;
        for _ in 0..3 {
            write_build_word_to::<u16, _>(
                0,
                "local GFM dimension placeholder",
                build_options,
                &mut primary,
                primary_path,
                &mut encoded_word,
            )?;
        }
        write_build_output(
            &mut primary,
            primary_path,
            &local_join_metadata_bytes(window, build_options)?,
        )?;

        let joined_offset = usize::try_from(window.joined_offset)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let unambiguous_len = usize::try_from(window.unambiguous_len)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let text = DnaTextWindow::new(&self.joined, joined_offset, unambiguous_len)?;
        let local_alt_db = alt_db
            .map(|alt_db| extract_local_alt_db(alt_db, window, self.options.format))
            .transpose()?;
        let graph_stats = if let Some(mut local_alt_db) = local_alt_db {
            loop {
                if local_alt_db.alts.is_empty() {
                    break None;
                }
                let graph = match build_reference_graph_from_text(
                    &text,
                    self.options.format,
                    &local_alt_db,
                ) {
                    Ok(graph) => graph,
                    Err(ReferenceBuildError::NonGraphReference) => break None,
                    Err(error) => return Err(error),
                };
                let path_graph =
                    match build_reference_path_graph(graph, LOCAL_MAX_GBWT, self.options.format, 1)
                    {
                        Ok(path_graph) => path_graph,
                        Err(ReferenceBuildError::PathGraphExplosion) => {
                            thin_local_alt_db_after_explosion(
                                &mut local_alt_db,
                                self.options.format,
                            )?;
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                if path_graph.edges.len() as u64 > LOCAL_MAX_GBWT {
                    thin_local_alt_db_after_explosion(&mut local_alt_db, self.options.format)?;
                    continue;
                }
                let options = GfmBuildOptions {
                    version: PINNED_HISAT2_INDEX_VERSION,
                    line_rate,
                    off_rate: LOCAL_GFM_OFF_RATE,
                    ftab_chars: LOCAL_GFM_FTAB_CHARS,
                    entire_reverse: false,
                    gbwt_len: None,
                    num_nodes: None,
                    eftab_len: None,
                };
                break Some(write_graph_gfm_body_with_word::<I, u16, _, _>(
                    path_graph,
                    options,
                    self.options.format,
                    &mut primary,
                    primary_path,
                    &mut secondary,
                    secondary_path,
                )?);
            }
        } else {
            None
        };
        let (stats, graph) = if let Some(stats) = graph_stats {
            (stats, true)
        } else {
            let bucket_size = window
                .unambiguous_len
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let mut suffix_array = KarkkainenBlockwiseSuffixArray::new(
                &text,
                BlockwiseMembershipOptions {
                    format: self.options.format,
                    bucket_size,
                    period: LOCAL_GFM_DCV,
                    seed: 0,
                },
            )
            .map_err(ReferenceBuildError::SuffixArrayBuild)?;
            let mut next_suffix = || match suffix_array.next_suffix() {
                Ok(suffix) => Ok(Some(suffix)),
                Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
                Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
            };
            let stats = write_local_linear_gfm_body_with_word::<u16, _, _, _>(
                &text,
                line_rate,
                LOCAL_GFM_OFF_RATE,
                LOCAL_GFM_FTAB_CHARS,
                build_options,
                &mut next_suffix,
                &mut primary,
                primary_path,
                &mut secondary,
                secondary_path,
            )?;
            (stats, false)
        };

        let body_end = stream_position_build_output(&mut primary, primary_path)?;
        seek_build_output(&mut primary, primary_path, dimensions_position)?;
        for (value, field) in [
            (stats.gbwt_len, "local GFM GBWT length"),
            (stats.num_nodes, "local GFM node count"),
            (stats.eftab_len, "local GFM eftab length"),
        ] {
            write_build_word_to::<u16, _>(
                value,
                field,
                build_options,
                &mut primary,
                primary_path,
                &mut encoded_word,
            )?;
        }
        seek_build_output(&mut primary, primary_path, body_end)?;
        Ok(LocalGfmWindowArtifact {
            primary: primary.into_inner(),
            secondary,
            stats: Some(LocalGfmWindowStreamStats { graph, body: stats }),
        })
    }

    pub fn join_metadata(&self) -> Result<ReferenceJoinMetadata, ReferenceBuildError> {
        let mut pattern_lengths = Vec::<u64>::new();
        try_reserve_vec(
            &mut pattern_lengths,
            self.records
                .iter()
                .filter(|record| record.first && record.len != 0)
                .count(),
        )?;
        for record in &self.records {
            let contribution = record
                .off
                .checked_add(record.len)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            if record.first && record.len != 0 {
                pattern_lengths.push(contribution);
            } else {
                let pattern = pattern_lengths
                    .last_mut()
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                *pattern = pattern
                    .checked_add(contribution)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
            }
        }

        let mut fragments = Vec::new();
        try_reserve_vec(
            &mut fragments,
            self.records.iter().filter(|record| record.len != 0).count(),
        )?;
        let mut reference_id = 0u64;
        let mut next_reference_id = 0u64;
        let mut reference_offset = 0u64;
        let mut joined_offset = 0u64;
        for record in &self.records {
            if record.len == 0 {
                continue;
            }
            if record.first {
                reference_offset = 0;
            }
            reference_offset = reference_offset
                .checked_add(record.off)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            if record.first {
                reference_id = next_reference_id;
                next_reference_id = next_reference_id
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
            }
            fragments.push(ReferenceFragmentStart {
                joined_offset,
                reference_id,
                reference_offset,
            });
            joined_offset = joined_offset
                .checked_add(record.len)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            reference_offset = reference_offset
                .checked_add(record.len)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        if joined_offset != self.unambiguous_len {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }

        Ok(ReferenceJoinMetadata {
            // The C++ GFM constructor initializes `_toBigEndian` from the
            // host, not from hisat2-build's `--big` flag.  That flag governs
            // the separately written `.3` records, while `.1/.2` remain in
            // native word order.
            options: ReferenceBuildOptions {
                format: self.options.format,
                endian: native_endian(),
            },
            pattern_lengths,
            fragments,
        })
    }

    pub fn record_bytes(&self) -> Result<Vec<u8>, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => self.record_bytes_with_word::<u32>(),
            IndexFormat::Large => self.record_bytes_with_word::<u64>(),
        }
    }

    pub fn gfm_header(
        &self,
        options: GfmBuildOptions,
    ) -> Result<GfmHeaderImage, ReferenceBuildError> {
        let linear_size = self
            .unambiguous_len
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let linear_eftab_len = u64::try_from(options.ftab_chars)
            .ok()
            .and_then(|value| value.checked_mul(2))
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        Ok(GfmHeaderImage {
            format: self.options.format,
            endian: native_endian(),
            version: options.version,
            len: self.unambiguous_len,
            // `writeFromMemory(justHeader=true)` first writes zero dummies,
            // then `buildToDisk` patches these exact slots in the final file.
            gbwt_len: options.gbwt_len.unwrap_or(linear_size),
            num_nodes: options.num_nodes.unwrap_or(linear_size),
            line_rate: options.line_rate,
            lines_per_side: 2,
            off_rate: options.off_rate,
            ftab_chars: options.ftab_chars,
            // The initial header contains a zero dummy. Linear `buildToDisk`
            // later patches the final on-disk value to `ftabChars * 2`.
            eftab_len: options.eftab_len.unwrap_or(linear_eftab_len),
            flags: -(1 | if options.entire_reverse { 4 } else { 0 }),
        })
    }

    /// Encode the fixed GFM header followed by `nPat/plen/nFrag/rstarts`, the
    /// exact prefix written before the GBWT body of `.1`.
    pub fn gfm_primary_prefix_bytes(
        &self,
        options: GfmBuildOptions,
    ) -> Result<Vec<u8>, ReferenceBuildError> {
        let mut output = self.gfm_header(options)?.primary_bytes()?;
        let metadata = self.join_metadata()?.bytes()?;
        try_reserve_vec(&mut output, metadata.len())?;
        output.extend_from_slice(&metadata);
        Ok(output)
    }

    /// Encode the initial `.2` endian sentinel written with the fixed header.
    pub fn gfm_secondary_prefix_bytes(&self) -> Vec<u8> {
        encode_i32_bytes(1, native_endian()).to_vec()
    }

    /// Build a bounded, correctness-first suffix array for the joined string.
    ///
    /// This defines the row contract consumed by linear `GFM::buildToDisk` and
    /// is suitable for small authority fixtures.  It is intentionally not the
    /// scalable Karkkainen/difference-cover producer required by a complete
    /// genome-scale `hisat2-build`.
    pub fn naive_linear_suffix_array(&self) -> Result<LinearSuffixArray, ReferenceBuildError>
    where
        T: AsRef<[u8]>,
    {
        LinearSuffixArray::from_joined_naive(self.joined.as_ref())
    }

    /// Materialize the source-shaped `S2bDnaString` representation of the
    /// joined unambiguous reference. Consumers read bases directly from the
    /// 2-bit words and do not create an unpacked shadow string.
    pub fn packed_joined_string(&self) -> Result<PackedDnaString, ReferenceBuildError>
    where
        T: AsRef<[u8]>,
    {
        PackedDnaString::from_bases(self.joined.as_ref())
            .map_err(ReferenceBuildError::SuffixArrayBuild)
    }

    /// Serialize the complete global linear GFM `.1`/`.2` pair from a
    /// validated suffix-array row stream.
    pub fn linear_gfm_index_pair(
        &self,
        options: GfmBuildOptions,
        suffix_array: &LinearSuffixArray,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError>
    where
        T: AsRef<[u8]>,
    {
        suffix_array.validate(self.joined.as_ref())?;
        let mut position = 0usize;
        let mut next_suffix = || {
            let suffix = suffix_array.rows.get(position).copied();
            position = position
                .checked_add(usize::from(suffix.is_some()))
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            Ok(suffix)
        };
        match self.options.format {
            IndexFormat::Small => self.linear_gfm_index_pair_with_word::<u32, _>(
                &self.joined,
                options,
                &mut next_suffix,
            ),
            IndexFormat::Large => self.linear_gfm_index_pair_with_word::<u64, _>(
                &self.joined,
                options,
                &mut next_suffix,
            ),
        }
    }

    /// Serialize the complete global linear GFM directly from the on-demand
    /// single-thread Karkkainen blockwise iterator.
    pub fn linear_gfm_index_pair_blockwise(
        &self,
        options: GfmBuildOptions,
        suffix_options: BlockwiseMembershipOptions,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError> {
        if suffix_options.format != self.options.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "suffix-array and reference index widths must match",
            ));
        }
        let mut suffix_array = KarkkainenBlockwiseSuffixArray::new(&self.joined, suffix_options)
            .map_err(ReferenceBuildError::SuffixArrayBuild)?;
        let mut next_suffix = || match suffix_array.next_suffix() {
            Ok(suffix) => Ok(Some(suffix)),
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
            Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
        };
        match self.options.format {
            IndexFormat::Small => self.linear_gfm_index_pair_with_word::<u32, _>(
                &self.joined,
                options,
                &mut next_suffix,
            ),
            IndexFormat::Large => self.linear_gfm_index_pair_with_word::<u64, _>(
                &self.joined,
                options,
                &mut next_suffix,
            ),
        }
    }

    /// Serialize the bounded global GFM while the full suffix-array path reads
    /// the joined reference directly from pristine-shaped 2-bit words.
    pub fn linear_gfm_index_pair_blockwise_packed(
        &self,
        options: GfmBuildOptions,
        suffix_options: BlockwiseMembershipOptions,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError>
    where
        T: AsRef<[u8]>,
    {
        if suffix_options.format != self.options.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "suffix-array and reference index widths must match",
            ));
        }
        let packed = self.packed_joined_string()?;
        let mut suffix_array = KarkkainenBlockwiseSuffixArray::new(&packed, suffix_options)
            .map_err(ReferenceBuildError::SuffixArrayBuild)?;
        let mut next_suffix = || match suffix_array.next_suffix() {
            Ok(suffix) => Ok(Some(suffix)),
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
            Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
        };
        match self.options.format {
            IndexFormat::Small => {
                self.linear_gfm_index_pair_with_word::<u32, _>(&packed, options, &mut next_suffix)
            }
            IndexFormat::Large => {
                self.linear_gfm_index_pair_with_word::<u64, _>(&packed, options, &mut next_suffix)
            }
        }
    }

    /// Serialize the complete global linear GFM from pristine-shaped threaded
    /// numbered block files. The temporary files are read and removed in block
    /// order by the suffix iterator before this method returns.
    pub fn linear_gfm_index_pair_threaded_blockwise(
        &self,
        options: GfmBuildOptions,
        suffix_options: BlockwiseMembershipOptions,
        thread_count: usize,
        block_file_base: impl Into<PathBuf>,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError>
    where
        T: Clone + 'static,
    {
        if suffix_options.format != self.options.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "suffix-array and reference index widths must match",
            ));
        }
        let text: std::sync::Arc<dyn DnaText> = std::sync::Arc::new(self.joined.clone());
        let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new_with_text(
            text,
            suffix_options,
            thread_count,
            block_file_base,
        )
        .map_err(ReferenceBuildError::SuffixArrayBuild)?;
        let mut next_suffix = || match suffix_array.next_suffix() {
            Ok(suffix) => Ok(Some(suffix)),
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
            Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
        };
        match self.options.format {
            IndexFormat::Small => self.linear_gfm_index_pair_with_word::<u32, _>(
                &self.joined,
                options,
                &mut next_suffix,
            ),
            IndexFormat::Large => self.linear_gfm_index_pair_with_word::<u64, _>(
                &self.joined,
                options,
                &mut next_suffix,
            ),
        }
    }

    /// Threaded numbered-block producer plus global GFM consumer over the
    /// packed joined-reference storage.
    pub fn linear_gfm_index_pair_threaded_blockwise_packed(
        &self,
        options: GfmBuildOptions,
        suffix_options: BlockwiseMembershipOptions,
        thread_count: usize,
        block_file_base: impl Into<PathBuf>,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError>
    where
        T: AsRef<[u8]>,
    {
        if suffix_options.format != self.options.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "suffix-array and reference index widths must match",
            ));
        }
        let packed = std::sync::Arc::new(self.packed_joined_string()?);
        let text: std::sync::Arc<dyn DnaText> = packed.clone();
        let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new_with_text(
            text,
            suffix_options,
            thread_count,
            block_file_base,
        )
        .map_err(ReferenceBuildError::SuffixArrayBuild)?;
        let mut next_suffix = || match suffix_array.next_suffix() {
            Ok(suffix) => Ok(Some(suffix)),
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
            Err(error) => Err(ReferenceBuildError::SuffixArrayBuild(error)),
        };
        match self.options.format {
            IndexFormat::Small => self.linear_gfm_index_pair_with_word::<u32, _>(
                packed.as_ref(),
                options,
                &mut next_suffix,
            ),
            IndexFormat::Large => self.linear_gfm_index_pair_with_word::<u64, _>(
                packed.as_ref(),
                options,
                &mut next_suffix,
            ),
        }
    }

    fn linear_gfm_index_pair_with_word<I: IndexWord, F>(
        &self,
        text: &(impl DnaText + ?Sized),
        options: GfmBuildOptions,
        next_suffix: &mut F,
    ) -> Result<LinearGfmIndexPair, ReferenceBuildError>
    where
        F: FnMut() -> Result<Option<u64>, ReferenceBuildError> + ?Sized,
    {
        let mut primary = self.gfm_primary_prefix_bytes(options)?;
        let mut secondary = self.gfm_secondary_prefix_bytes();
        self.write_linear_gfm_body_with_word::<I, _, _, _>(
            text,
            options,
            next_suffix,
            &mut primary,
            Path::new("<memory-gfm-primary>"),
            &mut secondary,
            Path::new("<memory-gfm-secondary>"),
            &LinearBuildHooks::default(),
        )?;
        primary.extend_from_slice(&self.reference_names_bytes());
        Ok(LinearGfmIndexPair { primary, secondary })
    }

    fn write_linear_gfm_body_with_word<I: IndexWord, F, W1: Write, W2: Write>(
        &self,
        text: &(impl DnaText + ?Sized),
        options: GfmBuildOptions,
        next_suffix: &mut F,
        primary: &mut W1,
        primary_path: &Path,
        secondary: &mut W2,
        secondary_path: &Path,
        hooks: &LinearBuildHooks,
    ) -> Result<LinearGfmStreamStats, ReferenceBuildError>
    where
        F: FnMut() -> Result<Option<u64>, ReferenceBuildError> + ?Sized,
    {
        if options.entire_reverse {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "entire-reverse input must be constructed before linear GFM serialization",
            ));
        }
        let header = self.gfm_header(options)?;
        let joined_len = text.len();
        if joined_len != self.joined.len() {
            return Err(ReferenceBuildError::InvalidSuffixArray);
        }
        let linear_len = joined_len
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if header.gbwt_len != linear_len as u64 || header.num_nodes != linear_len as u64 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "linear GFM requires gbwtLen and numNodes to equal joinedLen + 1",
            ));
        }
        let ftab_chars = usize::try_from(options.ftab_chars)
            .map_err(|_| ReferenceBuildError::UnsupportedGfmLayout("ftabChars must be positive"))?;
        if ftab_chars == 0 || ftab_chars > 16 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "linear GFM ftabChars must be in 1..=16",
            ));
        }
        let expected_eftab_len = ftab_chars
            .checked_mul(2)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if header.eftab_len != expected_eftab_len as u64 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "linear GFM eftabLen must equal 2 * ftabChars",
            ));
        }
        let line_rate = u32::try_from(options.line_rate).map_err(|_| {
            ReferenceBuildError::UnsupportedGfmLayout("lineRate must be greater than 3")
        })?;
        if !(4..32).contains(&line_rate) {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "lineRate must be in 4..32",
            ));
        }
        let off_rate = u32::try_from(options.off_rate).map_err(|_| {
            ReferenceBuildError::UnsupportedGfmLayout("offRate must be non-negative")
        })?;
        if off_rate >= usize::BITS {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "offRate exceeds the host address width",
            ));
        }

        let line_size = 1usize
            .checked_shl(line_rate)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let counter_size = I::WIDTH
            .checked_mul(4)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let side_gbwt_size = line_size.checked_sub(counter_size).ok_or(
            ReferenceBuildError::UnsupportedGfmLayout(
                "line size is too small for four occurrence counters",
            ),
        )?;
        if side_gbwt_size == 0 {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "line size leaves no bytes for the GBWT side image",
            ));
        }
        let gbwt_size = linear_len
            .checked_div(4)
            .and_then(|value| value.checked_add(1))
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let num_sides = gbwt_size
            .checked_add(side_gbwt_size - 1)
            .and_then(|value| value.checked_div(side_gbwt_size))
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let gbwt_total_len = num_sides
            .checked_mul(line_size)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let ftab_shift = u32::try_from(
            ftab_chars
                .checked_mul(2)
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let ftab_len = 1usize
            .checked_shl(ftab_shift)
            .and_then(|value| value.checked_add(1))
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let sample_interval = 1usize
            .checked_shl(off_rate)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let expected_offs_len = linear_len
            .checked_add(sample_interval - 1)
            .and_then(|value| value.checked_div(sample_interval))
            .ok_or(ReferenceBuildError::LengthOverflow)?;

        let ftab_allocated_capacity_len = pristine_elist_resize_capacity(ftab_len)?;
        let absorb_ftab_allocated_capacity_len = pristine_elist_resize_capacity(ftab_len)?;
        let side_buffer_allocated_capacity_len = pristine_elist_resize_capacity(line_size)?;
        let mut ftab = zeroed_index_word_elist_vec::<I>(
            ftab_len,
            ftab_allocated_capacity_len,
            "linear GFM ftab word",
            self.options.format,
        )?;
        hooks.check(LinearBuildPoint::GlobalArrays)?;
        let mut absorb_ftab = zeroed_elist_vec::<u8>(ftab_len, absorb_ftab_allocated_capacity_len)?;
        // Pinned linear `buildToDisk` allocates ftab/absorbFtab before its
        // reusable side buffer; retain that allocation/failure order.
        let mut side_buffer =
            zeroed_elist_vec::<u8>(line_size, side_buffer_allocated_capacity_len)?;
        let mut sampled_offsets_written = 0usize;
        let mut encoded_word = Vec::with_capacity(I::WIDTH);
        let mut occurrence = [0u64; 4];
        let mut base_counts = [0u64; 4];
        let mut z_offsets = Vec::new();
        let mut z_offsets_allocated_capacity_len = 0usize;
        let mut absorb_count = 0u8;
        #[cfg(debug_assertions)]
        let mut last_suffix_prefix = 0usize;

        for side_index in 0..num_sides {
            side_buffer.fill(0);
            let occurrence_before_side = occurrence;
            for side_byte in 0..side_gbwt_size {
                let mut packed = 0u8;
                for bit_pair in 0..4usize {
                    let row = side_index
                        .checked_mul(side_gbwt_size)
                        .and_then(|value| value.checked_add(side_byte))
                        .and_then(|value| value.checked_mul(4))
                        .and_then(|value| value.checked_add(bit_pair))
                        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                    let mut bwt_char = 0usize;
                    let mut count = true;
                    if row < linear_len {
                        let suffix = next_suffix()?
                            .ok_or_else(|| ReferenceBuildError::InvalidSuffixArray)?;
                        let suffix = usize::try_from(suffix)
                            .map_err(|_| ReferenceBuildError::InvalidSuffixArray)?;
                        if suffix >= linear_len {
                            return Err(ReferenceBuildError::InvalidSuffixArray);
                        }
                        if suffix == 0 {
                            count = false;
                            let offset = I::from_u64(row as u64).ok_or(
                                ReferenceBuildError::IndexWordOverflow {
                                    field: "linear GFM zero offset",
                                    value: row as u64,
                                    format: self.options.format,
                                },
                            )?;
                            push_elist(
                                &mut z_offsets,
                                &mut z_offsets_allocated_capacity_len,
                                offset,
                            )?;
                            if z_offsets.len() != 1 {
                                return Err(ReferenceBuildError::InvalidSuffixArray);
                            }
                        } else {
                            bwt_char = text.base(suffix - 1) as usize;
                            base_counts[bwt_char] = base_counts[bwt_char]
                                .checked_add(1)
                                .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                        }

                        let suffix_len = joined_len - suffix;
                        if suffix_len >= ftab_chars {
                            let suffix_prefix = match keyed_leading_bases(text, suffix, ftab_chars)
                            {
                                Some(suffix_prefix) => suffix_prefix,
                                None => {
                                    let mut suffix_prefix = 0usize;
                                    for offset in 0..ftab_chars {
                                        let base = text.base(suffix + offset);
                                        suffix_prefix = suffix_prefix
                                            .checked_shl(2)
                                            .and_then(|value| value.checked_add(base as usize))
                                            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                                    }
                                    suffix_prefix
                                }
                            };
                            #[cfg(debug_assertions)]
                            {
                                if last_suffix_prefix > 0 {
                                    debug_assert!(suffix_prefix >= last_suffix_prefix);
                                }
                                last_suffix_prefix = suffix_prefix;
                            }
                            let entry = suffix_prefix
                                .checked_add(1)
                                .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                            let count = ftab[entry]
                                .into_u64()
                                .checked_add(1)
                                .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                            ftab[entry] = I::from_u64(count).ok_or_else(|| {
                                ReferenceBuildError::IndexWordOverflow {
                                    field: "linear GFM ftab count",
                                    value: count,
                                    format: self.options.format,
                                }
                            })?;
                            if absorb_count != 0 {
                                absorb_ftab[suffix_prefix] = absorb_count;
                                absorb_count = 0;
                            }
                        } else {
                            absorb_count = absorb_count.checked_add(1).ok_or(
                                ReferenceBuildError::UnsupportedGfmLayout(
                                    "more than 255 adjacent short suffixes require absorption",
                                ),
                            )?;
                        }

                        if row % sample_interval == 0 {
                            write_build_word_to::<I, _>(
                                suffix as u64,
                                "sampled suffix-array offset",
                                ReferenceBuildOptions {
                                    format: self.options.format,
                                    endian: native_endian(),
                                },
                                secondary,
                                secondary_path,
                                &mut encoded_word,
                            )?;
                            sampled_offsets_written = sampled_offsets_written
                                .checked_add(1)
                                .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                        }
                    }
                    if count {
                        occurrence[bwt_char] = occurrence[bwt_char]
                            .checked_add(1)
                            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                    }
                    packed |= (bwt_char as u8) << (bit_pair * 2);
                }
                side_buffer[side_byte] = packed;
            }
            let counters_start = side_gbwt_size;
            for (counter_index, &value) in occurrence_before_side.iter().enumerate() {
                write_build_word_at::<I>(
                    value,
                    "GFM side occurrence count",
                    ReferenceBuildOptions {
                        format: self.options.format,
                        endian: native_endian(),
                    },
                    &mut side_buffer[counters_start + counter_index * I::WIDTH
                        ..counters_start + (counter_index + 1) * I::WIDTH],
                )?;
            }
            write_build_output(primary, primary_path, &side_buffer)?;
        }
        if next_suffix()?.is_some() {
            return Err(ReferenceBuildError::InvalidSuffixArray);
        }
        if absorb_count != 0 {
            absorb_ftab[ftab_len - 1] = absorb_count;
        }
        if sampled_offsets_written != expected_offs_len {
            return Err(ReferenceBuildError::InvalidSuffixArray);
        }
        let z_offset = z_offsets
            .first()
            .ok_or(ReferenceBuildError::InvalidSuffixArray)?
            .into_u64();
        let side_buffer_len = side_buffer.len();
        drop(side_buffer);

        let mut fchr = [0u64; 5];
        for index in 1..4 {
            base_counts[index] = base_counts[index]
                .checked_add(base_counts[index - 1])
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        fchr[1..5].copy_from_slice(&base_counts);

        let eftab_allocated_capacity_len = pristine_elist_resize_capacity(expected_eftab_len)?;
        let mut eftab = zeroed_index_word_elist_vec::<I>(
            expected_eftab_len,
            eftab_allocated_capacity_len,
            "linear GFM eftab word",
            self.options.format,
        )?;
        let word_max = match self.options.format {
            IndexFormat::Small => u32::MAX as u64,
            IndexFormat::Large => u64::MAX,
        };
        let mut eftab_cursor = 0usize;
        let mut previous_high = ftab[0];
        for index in 1..ftab_len {
            let low_value = ftab[index]
                .into_u64()
                .checked_add(previous_high.into_u64())
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let low = I::from_u64(low_value).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "linear GFM ftab prefix",
                value: low_value,
                format: self.options.format,
            })?;
            if absorb_ftab[index] != 0 {
                let high_value = low_value
                    .checked_add(absorb_ftab[index] as u64)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let high =
                    I::from_u64(high_value).ok_or(ReferenceBuildError::IndexWordOverflow {
                        field: "linear GFM absorbed ftab high",
                        value: high_value,
                        format: self.options.format,
                    })?;
                let eftab_index = eftab_cursor
                    .checked_mul(2)
                    .ok_or(ReferenceBuildError::AllocationOverflow)?;
                let eftab_next = eftab_index
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::AllocationOverflow)?;
                if eftab_next >= eftab.len() {
                    return Err(ReferenceBuildError::UnsupportedGfmLayout(
                        "short-suffix absorption exceeds eftab capacity",
                    ));
                }
                eftab[eftab_index] = low;
                eftab[eftab_next] = high;
                let pointer = word_max ^ eftab_cursor as u64;
                ftab[index] =
                    I::from_u64(pointer).ok_or(ReferenceBuildError::IndexWordOverflow {
                        field: "linear GFM eftab pointer",
                        value: pointer,
                        format: self.options.format,
                    })?;
                eftab_cursor += 1;
                previous_high = high;
            } else {
                ftab[index] = low;
                previous_high = low;
            }
        }
        if previous_high.into_u64() != linear_len as u64 {
            return Err(ReferenceBuildError::InvalidSuffixArray);
        }

        let build_options = ReferenceBuildOptions {
            format: self.options.format,
            endian: native_endian(),
        };
        write_build_word_to::<I, _>(
            1,
            "GFM zero-offset count",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
        write_build_word_to::<I, _>(
            z_offset,
            "GFM zero offset",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
        for &value in &fchr {
            write_build_word_to::<I, _>(
                value,
                "GFM fchr entry",
                build_options,
                primary,
                primary_path,
                &mut encoded_word,
            )?;
        }
        for &value in &ftab {
            write_build_word_to::<I, _>(
                value.into_u64(),
                "GFM ftab entry",
                build_options,
                primary,
                primary_path,
                &mut encoded_word,
            )?;
        }
        for &value in &eftab {
            write_build_word_to::<I, _>(
                value.into_u64(),
                "GFM eftab entry",
                build_options,
                primary,
                primary_path,
                &mut encoded_word,
            )?;
        }
        Ok(LinearGfmStreamStats {
            gbwt_total_len,
            side_buffer_len,
            ftab_word_width: I::WIDTH,
            ftab_preallocated_len: ftab.len(),
            side_buffer_allocated_capacity_len,
            ftab_allocated_capacity_len,
            absorb_ftab_allocated_capacity_len,
            eftab_allocated_capacity_len,
            source_allocation_category: GFM_ELIST_ALLOCATION_CATEGORY,
            z_offsets_len: z_offsets.len(),
            z_offsets_allocated_capacity_len,
            z_offsets_allocation_category: 0,
            suffix_validation_bitmap_len: 0,
            sampled_offsets_written,
        })
    }

    /// Encode the newline-separated reference-name block and final NUL byte
    /// appended after the complete GFM body.
    pub fn reference_names_bytes(&self) -> Vec<u8> {
        let body_len = self.reference_names.iter().fold(1usize, |total, name| {
            total.saturating_add(name.len()).saturating_add(1)
        });
        let mut output = Vec::with_capacity(body_len);
        for name in &self.reference_names {
            // C++ streams `std::string::c_str()`, so an embedded NUL truncates
            // the serialized name even though the in-memory string can hold it.
            output.extend(name.iter().copied().take_while(|&byte| byte != 0));
            output.push(b'\n');
        }
        output.push(0);
        output
    }

    pub fn write(&self, basename: impl AsRef<Path>) -> Result<(), ReferenceBuildError> {
        let basename = basename.as_ref();
        let path3 = reference_path(basename, 3, self.options.format);
        let path4 = reference_path(basename, 4, self.options.format);
        let records = self.record_bytes()?;
        fs::write(&path3, records).map_err(|source| ReferenceBuildError::Io {
            path: path3,
            source,
        })?;
        fs::write(&path4, &self.packed).map_err(|source| ReferenceBuildError::Io {
            path: path4,
            source,
        })?;
        Ok(())
    }

    fn record_bytes_with_word<I: IndexWord>(&self) -> Result<Vec<u8>, ReferenceBuildError> {
        let count = I::from_u64(self.records.len() as u64).ok_or(
            ReferenceBuildError::IndexWordOverflow {
                field: "reference record count",
                value: self.records.len() as u64,
                format: self.options.format,
            },
        )?;
        let capacity = 4usize
            .checked_add(I::WIDTH)
            .and_then(|value| {
                (I::WIDTH * 2 + 1)
                    .checked_mul(self.records.len())
                    .and_then(|records| value.checked_add(records))
            })
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let mut output = Vec::with_capacity(capacity);
        encode_i32(1, self.options.endian, &mut output);
        count.encode(self.options.endian, &mut output);
        for record in &self.records {
            let off = I::from_u64(record.off).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "reference record offset",
                value: record.off,
                format: self.options.format,
            })?;
            let len = I::from_u64(record.len).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "reference record length",
                value: record.len,
                format: self.options.format,
            })?;
            off.encode(self.options.endian, &mut output);
            len.encode(self.options.endian, &mut output);
            output.push(u8::from(record.first));
        }
        Ok(output)
    }
}

pub const PINNED_HISAT2_INDEX_VERSION: u32 = hisat2_index_version(2, 2, 0);

/// Mirror `GFM::getIndexVersion`: the leading byte identifies HISAT2, followed
/// by the program major/minor bytes and the alpha/beta discriminator.
pub const fn hisat2_index_version(major: u8, minor: u8, extra: u8) -> u32 {
    (2u32 << 24) | ((major as u32) << 16) | ((minor as u32) << 8) | extra as u32
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GfmBuildOptions {
    pub version: u32,
    pub line_rate: i32,
    pub off_rate: i32,
    pub ftab_chars: i32,
    pub entire_reverse: bool,
    /// `None` selects the linear-FM value `joined_len + 1`.
    pub gbwt_len: Option<u64>,
    /// `None` selects the linear-FM value `joined_len + 1`.
    pub num_nodes: Option<u64>,
    /// `None` selects the linear-FM value `ftab_chars * 2`.
    pub eftab_len: Option<u64>,
}

impl GfmBuildOptions {
    /// Defaults selected by pristine when no SNP/splice/exon graph input is
    /// present (`default_lineRate_fm`).
    pub const fn hisat2_defaults(format: IndexFormat) -> Self {
        Self {
            version: PINNED_HISAT2_INDEX_VERSION,
            line_rate: match format {
                IndexFormat::Small => 6,
                IndexFormat::Large => 7,
            },
            // `hisat2_build.cpp::resetOptions` is authoritative here; its
            // usage text still says 5, but the actual builder initializes 4.
            off_rate: 4,
            ftab_chars: 10,
            entire_reverse: false,
            gbwt_len: None,
            num_nodes: None,
            eftab_len: None,
        }
    }

    /// Defaults selected by pristine when SNP/splice/exon graph input is
    /// present (`default_lineRate_gfm`).
    pub const fn hisat2_graph_defaults(format: IndexFormat) -> Self {
        Self {
            version: PINNED_HISAT2_INDEX_VERSION,
            line_rate: match format {
                IndexFormat::Small => 7,
                IndexFormat::Large => 8,
            },
            off_rate: 4,
            ftab_chars: 10,
            entire_reverse: false,
            gbwt_len: None,
            num_nodes: None,
            eftab_len: None,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GfmHeaderImage {
    pub format: IndexFormat,
    pub endian: Endian,
    pub version: u32,
    pub len: u64,
    pub gbwt_len: u64,
    pub num_nodes: u64,
    pub line_rate: i32,
    pub lines_per_side: i32,
    pub off_rate: i32,
    pub ftab_chars: i32,
    pub eftab_len: u64,
    pub flags: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearSuffixArray {
    pub rows: Vec<u64>,
}

impl LinearSuffixArray {
    pub fn from_joined_naive(joined: &[u8]) -> Result<Self, ReferenceBuildError> {
        if joined.iter().any(|&base| base >= 4) {
            return Err(ReferenceBuildError::InvalidSuffixArray);
        }
        let row_count = joined
            .len()
            .checked_add(1)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(row_count)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for row in 0..row_count {
            rows.push(u64::try_from(row).map_err(|_| ReferenceBuildError::LengthOverflow)?);
        }
        rows.sort_unstable_by(|left, right| {
            compare_cpp_suffixes(joined, *left as usize, *right as usize)
        });
        Ok(Self { rows })
    }

    fn validate(&self, joined: &[u8]) -> Result<(), ReferenceBuildError> {
        let expected = joined
            .len()
            .checked_add(1)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        if self.rows.len() != expected || joined.iter().any(|&base| base >= 4) {
            return Err(ReferenceBuildError::InvalidSuffixArray);
        }
        let mut seen = zeroed_vec::<bool>(expected)?;
        for &row in &self.rows {
            let row = usize::try_from(row).map_err(|_| ReferenceBuildError::InvalidSuffixArray)?;
            if row >= expected || seen[row] {
                return Err(ReferenceBuildError::InvalidSuffixArray);
            }
            seen[row] = true;
        }
        for rows in self.rows.windows(2) {
            let left =
                usize::try_from(rows[0]).map_err(|_| ReferenceBuildError::InvalidSuffixArray)?;
            let right =
                usize::try_from(rows[1]).map_err(|_| ReferenceBuildError::InvalidSuffixArray)?;
            if compare_cpp_suffixes(joined, left, right) != std::cmp::Ordering::Less {
                return Err(ReferenceBuildError::InvalidSuffixArray);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearGfmIndexPair {
    pub primary: Vec<u8>,
    pub secondary: Vec<u8>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct LinearGfmStreamStats {
    gbwt_total_len: usize,
    side_buffer_len: usize,
    ftab_word_width: usize,
    ftab_preallocated_len: usize,
    side_buffer_allocated_capacity_len: usize,
    ftab_allocated_capacity_len: usize,
    absorb_ftab_allocated_capacity_len: usize,
    eftab_allocated_capacity_len: usize,
    source_allocation_category: usize,
    z_offsets_len: usize,
    z_offsets_allocated_capacity_len: usize,
    z_offsets_allocation_category: usize,
    suffix_validation_bitmap_len: usize,
    sampled_offsets_written: usize,
}

/// Complete global graph GFM image. The byte-level container and `.1`/`.2`
/// write contract are identical to [`LinearGfmIndexPair`].
pub type GraphGfmIndexPair = LinearGfmIndexPair;

/// Complete bounded graph index family assembled by the Rust library without
/// exposing an incomplete builder CLI. All graph consumers are derived from a
/// single parsed ALT database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphIndexFamily {
    pub format: IndexFormat,
    pub global: GraphGfmIndexPair,
    pub reference_primary: Vec<u8>,
    pub reference_secondary: Vec<u8>,
    pub local: LocalGfmIndexPair,
    pub alt: AltIndexPair,
}

impl GraphIndexFamily {
    /// Write a complete `.1`-`.8` family using pristine's observable build
    /// stages: reference `.3/.4`, opened global `.1/.2`, raw ALT `.7/.8`,
    /// completed global `.1/.2`, then local `.5/.6`. Any I/O error removes all
    /// family paths registered for this basename, matching `hisat2-build`'s
    /// `filesWritten`/`std::remove` rollback boundary.
    pub fn write(&self, basename: impl AsRef<Path>) -> Result<(), ReferenceBuildError> {
        let basename = basename.as_ref();
        let paths = (1..=8)
            .map(|part| reference_path(basename, part, self.format))
            .collect::<Vec<_>>();
        let mut rollback = IndexFamilyRollback {
            paths: &paths,
            committed: false,
        };

        write_graph_index_family_part(&paths[2], &self.reference_primary)?;
        write_graph_index_family_part(&paths[3], &self.reference_secondary)?;

        // Pristine opens the global streams before parsing/writing ALT data.
        write_graph_index_family_part(&paths[0], &[])?;
        write_graph_index_family_part(&paths[1], &[])?;
        write_graph_index_family_part(&paths[6], &self.alt.seven)?;
        write_graph_index_family_part(&paths[7], &self.alt.eight)?;
        write_graph_index_family_part(&paths[0], &self.global.primary)?;
        write_graph_index_family_part(&paths[1], &self.global.secondary)?;
        write_graph_index_family_part(&paths[4], &self.local.primary)?;
        write_graph_index_family_part(&paths[5], &self.local.secondary)?;

        rollback.committed = true;
        Ok(())
    }
}

/// Bounded parent graph family plus the repeat family produced by pristine's
/// immediately following second `driver` call. Construction shares the FASTA
/// read options and global GFM settings used by both source drivers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphRepeatIndexFamily {
    pub parent: GraphIndexFamily,
    pub repeat: RepeatIndexImage,
}

impl GraphRepeatIndexFamily {
    /// Write the parent basename first, then `<basename>.rep`, matching the
    /// source driver order. A parent-stage failure only rolls back parent
    /// paths. Once the repeat stage starts, any failure also rolls back the
    /// completed parent and all repeat paths registered by pristine, including
    /// the normally absent `.rep.5/.6` paths.
    pub fn write(&self, basename: impl AsRef<Path>) -> Result<(), ReferenceBuildError> {
        if self.parent.format != self.repeat.format {
            return Err(ReferenceBuildError::UnsupportedGfmLayout(
                "parent and repeat family widths must match",
            ));
        }
        let basename = basename.as_ref();
        let parent_paths = (1..=8)
            .map(|part| reference_path(basename, part, self.parent.format))
            .collect::<Vec<_>>();
        let mut parent_rollback = IndexFamilyRollback {
            paths: &parent_paths,
            committed: false,
        };
        self.parent.write(basename)?;

        let repeat_basename = repeat_family_basename(basename);
        let repeat_paths = (1..=8)
            .map(|part| reference_path(&repeat_basename, part, self.repeat.format))
            .collect::<Vec<_>>();
        let mut repeat_rollback = IndexFamilyRollback {
            paths: &repeat_paths,
            committed: false,
        };
        self.repeat.write(&repeat_basename)?;

        repeat_rollback.committed = true;
        parent_rollback.committed = true;
        Ok(())
    }
}

fn repeat_family_basename(basename: &Path) -> PathBuf {
    let mut repeat = basename.as_os_str().to_os_string();
    repeat.push(".rep");
    PathBuf::from(repeat)
}

struct IndexFamilyRollback<'a> {
    paths: &'a [PathBuf],
    committed: bool,
}

impl Drop for IndexFamilyRollback<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for path in self.paths {
            if fs::remove_file(path).is_err() {
                // POSIX `std::remove`, used by pristine `deleteIdxFiles`, also
                // removes empty directories. A non-empty directory remains.
                let _ = fs::remove_dir(path);
            }
        }
    }
}

fn write_graph_index_family_part(path: &Path, bytes: &[u8]) -> Result<(), ReferenceBuildError> {
    fs::write(path, bytes).map_err(|source| ReferenceBuildError::Io {
        path: path.to_path_buf(),
        source,
    })
}

impl LinearGfmIndexPair {
    pub fn write(
        &self,
        basename: impl AsRef<Path>,
        format: IndexFormat,
    ) -> Result<(), ReferenceBuildError> {
        let basename = basename.as_ref();
        for (part, bytes) in [(1, &self.primary), (2, &self.secondary)] {
            let path = reference_path(basename, part, format);
            fs::write(&path, bytes).map_err(|source| ReferenceBuildError::Io { path, source })?;
        }
        Ok(())
    }
}

impl GfmHeaderImage {
    pub fn primary_bytes(&self) -> Result<Vec<u8>, ReferenceBuildError> {
        match self.format {
            IndexFormat::Small => self.primary_bytes_with_word::<u32>(),
            IndexFormat::Large => self.primary_bytes_with_word::<u64>(),
        }
    }

    fn primary_bytes_with_word<I: IndexWord>(&self) -> Result<Vec<u8>, ReferenceBuildError> {
        let mut output = Vec::with_capacity(28 + I::WIDTH * 4);
        encode_i32(1, self.endian, &mut output);
        encode_u32(self.version, self.endian, &mut output);
        let options = ReferenceBuildOptions {
            format: self.format,
            endian: self.endian,
        };
        for (value, field) in [
            (self.len, "GFM joined length"),
            (self.gbwt_len, "GFM GBWT length"),
            (self.num_nodes, "GFM node count"),
        ] {
            encode_build_word::<I>(value, field, options, &mut output)?;
        }
        for value in [
            self.line_rate,
            self.lines_per_side,
            self.off_rate,
            self.ftab_chars,
        ] {
            encode_i32(value, self.endian, &mut output);
        }
        encode_build_word::<I>(self.eftab_len, "GFM eftab length", options, &mut output)?;
        encode_i32(self.flags, self.endian, &mut output);
        Ok(output)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReferenceFragmentStart {
    pub joined_offset: u64,
    pub reference_id: u64,
    pub reference_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceJoinMetadata {
    pub options: ReferenceBuildOptions,
    pub pattern_lengths: Vec<u64>,
    pub fragments: Vec<ReferenceFragmentStart>,
}

impl ReferenceJoinMetadata {
    /// Encode the exact `nPat`, `plen`, `nFrag`, and `rstarts` segment that
    /// follows the fixed GFM header in the primary `.1` file.
    pub fn bytes(&self) -> Result<Vec<u8>, ReferenceBuildError> {
        match self.options.format {
            IndexFormat::Small => self.bytes_with_word::<u32>(),
            IndexFormat::Large => self.bytes_with_word::<u64>(),
        }
    }

    fn bytes_with_word<I: IndexWord>(&self) -> Result<Vec<u8>, ReferenceBuildError> {
        let word_count = 2usize
            .checked_add(self.pattern_lengths.len())
            .and_then(|value| {
                self.fragments
                    .len()
                    .checked_mul(3)
                    .and_then(|fragments| value.checked_add(fragments))
            })
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let capacity = word_count
            .checked_mul(I::WIDTH)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let mut output = Vec::new();
        try_reserve_vec(&mut output, capacity)?;
        encode_build_word::<I>(
            self.pattern_lengths.len() as u64,
            "reference pattern count",
            self.options,
            &mut output,
        )?;
        for &length in &self.pattern_lengths {
            encode_build_word::<I>(
                length,
                "reference pattern length",
                self.options,
                &mut output,
            )?;
        }
        encode_build_word::<I>(
            self.fragments.len() as u64,
            "reference fragment count",
            self.options,
            &mut output,
        )?;
        for fragment in &self.fragments {
            for (value, field) in [
                (fragment.joined_offset, "joined fragment offset"),
                (fragment.reference_id, "fragment reference id"),
                (fragment.reference_offset, "fragment reference offset"),
            ] {
                encode_build_word::<I>(value, field, self.options, &mut output)?;
            }
        }
        Ok(output)
    }
}

#[derive(Debug)]
pub enum ReferenceBuildError {
    NoInput,
    InvalidFasta {
        input: usize,
    },
    NoUnambiguousBases,
    InvalidSnpInput {
        record: usize,
        reason: &'static str,
    },
    InvalidHaplotypeInput {
        record: usize,
        reason: &'static str,
    },
    InvalidSpliceSiteInput {
        record: usize,
        reason: &'static str,
    },
    InvalidExonInput {
        record: usize,
        reason: &'static str,
    },
    InvalidRepeatInput {
        record: usize,
        reason: &'static str,
    },
    NonGraphReference,
    PathGraphExplosion,
    UnknownSnpType {
        record: usize,
        value: Vec<u8>,
    },
    LengthOverflow,
    AllocationOverflow,
    AllocationFailed,
    InvalidRecordLayout,
    InvalidSuffixArray,
    AltCodec(AltCodecError),
    RepeatKmer(RepeatKmerError),
    SuffixArrayBuild(SuffixArrayBuildError),
    UnsupportedGfmLayout(&'static str),
    IndexWordOverflow {
        field: &'static str,
        value: u64,
        format: IndexFormat,
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
    InputIo {
        path: PathBuf,
        source: io::Error,
    },
}

impl From<SuffixArrayBuildError> for ReferenceBuildError {
    fn from(error: SuffixArrayBuildError) -> Self {
        match error {
            SuffixArrayBuildError::AllocationFailed => Self::AllocationFailed,
            SuffixArrayBuildError::AllocationOverflow => Self::AllocationOverflow,
            error => Self::SuffixArrayBuild(error),
        }
    }
}

impl ReferenceBuildError {
    fn is_allocation_failure(&self) -> bool {
        matches!(
            self,
            Self::AllocationFailed
                | Self::SuffixArrayBuild(SuffixArrayBuildError::AllocationFailed)
        )
    }
}

impl fmt::Display for ReferenceBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoInput => f.write_str("no non-empty FASTA input was provided"),
            Self::InvalidFasta { input } => {
                write!(f, "FASTA input {input} does not begin with a '>' record")
            }
            Self::NoUnambiguousBases => {
                f.write_str("no unambiguous A/C/G/T stretch exists in the FASTA input")
            }
            Self::InvalidSnpInput { record, reason } => {
                write!(f, "invalid SNP input record {record}: {reason}")
            }
            Self::InvalidHaplotypeInput { record, reason } => {
                write!(f, "invalid haplotype input record {record}: {reason}")
            }
            Self::InvalidSpliceSiteInput { record, reason } => {
                write!(f, "invalid splice-site input record {record}: {reason}")
            }
            Self::InvalidExonInput { record, reason } => {
                write!(f, "invalid exon input record {record}: {reason}")
            }
            Self::InvalidRepeatInput { record, reason } => {
                write!(f, "invalid repeat-info record {record}: {reason}")
            }
            Self::NonGraphReference => {
                f.write_str("reference graph contains no variants or splice sites")
            }
            Self::PathGraphExplosion => f.write_str("path graph exceeded its node limit"),
            Self::UnknownSnpType { record, value } => write!(
                f,
                "unknown SNP type in record {record}: {}",
                String::from_utf8_lossy(value)
            ),
            Self::LengthOverflow => f.write_str("reference length overflow"),
            Self::AllocationOverflow => f.write_str("reference index allocation size overflow"),
            Self::AllocationFailed => f.write_str("reference index memory allocation failed"),
            Self::InvalidRecordLayout => f.write_str("invalid reference record layout"),
            Self::InvalidSuffixArray => f.write_str("invalid linear suffix-array row stream"),
            Self::AltCodec(error) => write!(f, "ALT serialization failed: {error}"),
            Self::RepeatKmer(error) => write!(f, "repeat minimizer-table build failed: {error}"),
            Self::SuffixArrayBuild(error) => write!(f, "suffix-array construction failed: {error}"),
            Self::UnsupportedGfmLayout(reason) => {
                write!(f, "unsupported GFM layout: {reason}")
            }
            Self::IndexWordOverflow {
                field,
                value,
                format,
            } => write!(
                f,
                "{field} value {value} does not fit the {:?} index word",
                format
            ),
            Self::Io { path, source } => write!(f, "failed to write {}: {source}", path.display()),
            Self::InputIo { path, source } => {
                write!(f, "failed to read {}: {source}", path.display())
            }
        }
    }
}

impl Error for ReferenceBuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::InputIo { source, .. } => Some(source),
            Self::AltCodec(source) => Some(source),
            Self::RepeatKmer(source) => Some(source),
            Self::SuffixArrayBuild(source) => Some(source),
            _ => None,
        }
    }
}

/// Parse FASTA byte images and build the exact `.3` records and `.4` packed
/// bases emitted by the default nucleotide-space `hisat2-build --justref`.
/// Empty input files and empty/all-ambiguous FASTA records are omitted, as in
/// `fastaRefReadSizes`.
pub fn build_reference_index(
    inputs: &[&[u8]],
    options: ReferenceBuildOptions,
) -> Result<ReferenceIndexImage, ReferenceBuildError> {
    build_reference_index_with_read_options(inputs, options, ReferenceReadOptions::default())
}

/// Build a reference image with explicit source-shaped FASTA read options.
pub fn build_reference_index_with_read_options(
    inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
) -> Result<ReferenceIndexImage, ReferenceBuildError> {
    build_reference_index_with_storage::<Vec<u8>>(inputs, options, read_options)
}

/// Parse FASTA directly into pristine-shaped 2-bit joined storage. Unlike
/// `ReferenceIndexImage::packed_joined_string`, this path never owns a full
/// byte-per-base joined reference.
pub fn build_packed_reference_index(
    inputs: &[&[u8]],
    options: ReferenceBuildOptions,
) -> Result<ReferenceIndexImage<PackedDnaString>, ReferenceBuildError> {
    build_packed_reference_index_with_read_options(inputs, options, ReferenceReadOptions::default())
}

/// Build a direct-packed reference image with explicit source-shaped FASTA
/// read options.
pub fn build_packed_reference_index_with_read_options(
    inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
) -> Result<ReferenceIndexImage<PackedDnaString>, ReferenceBuildError> {
    build_reference_index_with_storage::<PackedDnaString>(inputs, options, read_options)
}

/// Mirror `BitPairReference::szsFromFasta`: open `.3` before `.4`, write the
/// `.3` endian sentinel, stream each completed packed byte to `.4` while FASTA
/// is parsed, then append the record table to `.3`. The returned private-stage
/// image retains only source-shaped packed joined words; `packed` is empty
/// because no serialized `.4` shadow is materialized.
fn build_and_write_packed_reference_pair_with_read_options(
    inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    basename: &Path,
) -> Result<ReferenceIndexImage<PackedDnaString>, ReferenceBuildError> {
    build_and_write_packed_reference_pair_with_parser(options, basename, |packed| {
        parse_reference_inputs(inputs, read_options, packed)
    })
}

fn build_and_write_packed_reference_pair_from_paths_with_read_options<P: AsRef<Path>>(
    input_paths: &[P],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    basename: &Path,
) -> Result<ReferenceIndexImage<PackedDnaString>, ReferenceBuildError> {
    build_and_write_packed_reference_pair_with_parser(options, basename, |packed| {
        parse_reference_path_inputs(input_paths, read_options, packed)
    })
}

fn build_and_write_packed_reference_pair_with_parser<F>(
    options: ReferenceBuildOptions,
    basename: &Path,
    parse: F,
) -> Result<ReferenceIndexImage<PackedDnaString>, ReferenceBuildError>
where
    F: FnOnce(
        &mut StreamingBitPairBuffer<PackedDnaString>,
    ) -> Result<(Vec<ReferenceBuildRecord>, Vec<Vec<u8>>, u64), ReferenceBuildError>,
{
    let path3 = reference_path(basename, 3, options.format);
    let path4 = reference_path(basename, 4, options.format);
    let mut output3 = fs::File::create(&path3).map_err(|source| ReferenceBuildError::Io {
        path: path3.clone(),
        source,
    })?;
    output3
        .write_all(&encode_i32_bytes(1, options.endian))
        .map_err(|source| ReferenceBuildError::Io {
            path: path3.clone(),
            source,
        })?;

    let mut packed = StreamingBitPairBuffer::<PackedDnaString>::create(path4)?;
    let (records, reference_names, reference_len) = parse(&mut packed)?;
    let (joined, unambiguous_len) = packed.finish()?;
    let image = ReferenceIndexImage {
        options,
        records,
        packed: Vec::new(),
        joined,
        reference_names,
        unambiguous_len,
        reference_len,
    };
    let record_bytes = image.record_bytes()?;
    output3
        .write_all(&record_bytes[4..])
        .and_then(|()| output3.flush())
        .map_err(|source| ReferenceBuildError::Io {
            path: path3,
            source,
        })?;
    Ok(image)
}

/// Build the repeat driver's independently serializable reference/RepeatDB
/// auxiliary image without constructing the RFM container.
pub fn build_bounded_repeat_aux_index(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
) -> Result<RepeatAuxIndexImage, ReferenceBuildError> {
    build_bounded_repeat_aux_index_with_read_options(
        parent_fasta_inputs,
        repeat_fasta_inputs,
        options,
        ReferenceReadOptions::default(),
        repeat_alt_inputs,
        repeat_info,
    )
}

/// Build the bounded repeat auxiliary image with the same source read options
/// applied to both the parent and second repeat driver.
pub fn build_bounded_repeat_aux_index_with_read_options(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
) -> Result<RepeatAuxIndexImage, ReferenceBuildError> {
    let parent =
        build_packed_reference_index_with_read_options(parent_fasta_inputs, options, read_options)?;
    let parent_layout = repeat_parent_reference_layout(&parent)?;
    drop(parent);
    let repeat =
        build_packed_reference_index_with_read_options(repeat_fasta_inputs, options, read_options)?;
    repeat.bounded_repeat_aux_index_from_parent_layout(
        &parent_layout,
        repeat_alt_inputs,
        repeat_info,
    )
}

/// Build the complete pinned repeat family `.rep.1/.2/.3/.4/.7/.8` through a
/// bounded library API. `rfm_options` must match the outer builder's global
/// line/off/ftab settings because pristine forwards those settings to every
/// embedded `LocalRFM`.
pub fn build_bounded_repeat_index(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    rfm_options: GfmBuildOptions,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
) -> Result<RepeatIndexImage, ReferenceBuildError> {
    build_bounded_repeat_index_with_read_options(
        parent_fasta_inputs,
        repeat_fasta_inputs,
        options,
        ReferenceReadOptions::default(),
        rfm_options,
        repeat_alt_inputs,
        repeat_info,
    )
}

/// Complete repeat-family construction with the same FASTA read options
/// applied to the parent and second repeat drivers.
pub fn build_bounded_repeat_index_with_read_options(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    rfm_options: GfmBuildOptions,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
) -> Result<RepeatIndexImage, ReferenceBuildError> {
    let parent =
        build_packed_reference_index_with_read_options(parent_fasta_inputs, options, read_options)?;
    let parent_layout = repeat_parent_reference_layout(&parent)?;
    drop(parent);
    let repeat =
        build_packed_reference_index_with_read_options(repeat_fasta_inputs, options, read_options)?;
    repeat.bounded_repeat_index_from_parent_layout(
        &parent_layout,
        repeat_alt_inputs,
        repeat_info,
        rfm_options,
    )
}

/// Build the complete repeat family using pinned `RFM::build_worker`'s
/// full-size blockwise LocalRFM suffix-array strategy.
pub fn build_bounded_repeat_index_source_blockwise(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    rfm_options: GfmBuildOptions,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
    build_options: RepeatLocalRfmBuildOptions,
) -> Result<RepeatIndexImage, ReferenceBuildError> {
    build_bounded_repeat_index_source_blockwise_with_read_options(
        parent_fasta_inputs,
        repeat_fasta_inputs,
        options,
        ReferenceReadOptions::default(),
        rfm_options,
        repeat_alt_inputs,
        repeat_info,
        build_options,
    )
}

/// Source-blockwise repeat construction with explicit shared FASTA read
/// options, including `--ntoa` conversion.
pub fn build_bounded_repeat_index_source_blockwise_with_read_options(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    rfm_options: GfmBuildOptions,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
    build_options: RepeatLocalRfmBuildOptions,
) -> Result<RepeatIndexImage, ReferenceBuildError> {
    let parent =
        build_packed_reference_index_with_read_options(parent_fasta_inputs, options, read_options)?;
    let parent_layout = repeat_parent_reference_layout(&parent)?;
    drop(parent);
    let repeat =
        build_packed_reference_index_with_read_options(repeat_fasta_inputs, options, read_options)?;
    repeat.bounded_repeat_index_source_blockwise_from_parent_layout(
        &parent_layout,
        repeat_alt_inputs,
        repeat_info,
        rfm_options,
        build_options,
    )
}

/// Exact parent state returned by pinned parent `driver()` to the repeat
/// `driver()`: `RefRecord` layout plus no-space reference names. It
/// intentionally excludes packed bases and all graph/GFM family images.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RepeatParentReferenceLayout {
    format: IndexFormat,
    records: Vec<ReferenceBuildRecord>,
    reference_names: Vec<Vec<u8>>,
    unambiguous_len: u64,
}

fn repeat_parent_reference_layout<T: DnaText>(
    image: &ReferenceIndexImage<T>,
) -> Result<RepeatParentReferenceLayout, ReferenceBuildError> {
    let references = repeat_reference_descriptors(image, false)?;
    Ok(RepeatParentReferenceLayout {
        format: image.options.format,
        records: image.records.clone(),
        reference_names: references
            .into_iter()
            .map(|reference| reference.name)
            .collect(),
        unambiguous_len: image.unambiguous_len,
    })
}

#[derive(Debug, Clone)]
struct RepeatReferenceDescriptor {
    name: Vec<u8>,
    joined_start: u64,
    record_start: usize,
    joined_len: u64,
}

#[derive(Debug, Clone)]
struct BuiltRepeat<I: IndexWord> {
    name: Vec<u8>,
    value: Repeat<I>,
}

fn repeat_reference_subimage<T: DnaText>(
    image: &ReferenceIndexImage<T>,
    reference: &RepeatReferenceDescriptor,
    reference_id: usize,
) -> Result<ReferenceIndexImage<Vec<u8>>, ReferenceBuildError> {
    let record = *image
        .records
        .get(reference.record_start)
        .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
    if !record.first || record.len != reference.joined_len {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    if image
        .records
        .get(reference.record_start + 1)
        .is_some_and(|next| !next.first)
    {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let begin = usize::try_from(reference.joined_start)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    let length = usize::try_from(reference.joined_len)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    let end = begin
        .checked_add(length)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    if end > image.joined.len() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let mut joined = Vec::new();
    joined
        .try_reserve_exact(length)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    for position in begin..end {
        joined.push(image.joined.base(position));
    }
    let reference_name = image
        .reference_names
        .get(reference_id)
        .ok_or(ReferenceBuildError::InvalidRecordLayout)?
        .clone();
    Ok(ReferenceIndexImage {
        options: image.options,
        records: vec![record],
        packed: Vec::new(),
        joined,
        reference_names: vec![reference_name],
        unambiguous_len: record.len,
        reference_len: record
            .off
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?,
    })
}

fn local_rfm_adjust_primary<I: IndexWord>(
    primary: &mut Vec<u8>,
) -> Result<(), ReferenceBuildError> {
    let lines_per_side_offset = 8usize
        .checked_add(
            I::WIDTH
                .checked_mul(3)
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        )
        .and_then(|value| value.checked_add(4))
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let lines_per_side_end = lines_per_side_offset
        .checked_add(4)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let encoded_zero = encode_i32_bytes(0, native_endian());
    primary
        .get_mut(lines_per_side_offset..lines_per_side_end)
        .ok_or(ReferenceBuildError::InvalidRecordLayout)?
        .copy_from_slice(&encoded_zero);

    let flags_offset = 8usize
        .checked_add(
            I::WIDTH
                .checked_mul(4)
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        )
        .and_then(|value| value.checked_add(16))
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let flags_end = flags_offset
        .checked_add(4)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    primary
        .get_mut(flags_offset..flags_end)
        .ok_or(ReferenceBuildError::InvalidRecordLayout)?
        .copy_from_slice(&encoded_zero);

    if primary.len() < 2
        || primary.last() != Some(&0)
        || primary.get(primary.len() - 2) != Some(&b'\n')
    {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    primary.remove(primary.len() - 2);
    Ok(())
}

static REPEAT_SUFFIX_ARRAY_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static REPEAT_SUFFIX_ARRAY_TEMP_SESSION: OnceLock<u64> = OnceLock::new();
static LINEAR_SUFFIX_ARRAY_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
std::thread_local! {
    static REPEAT_SUFFIX_ARRAY_TEST_PATHS: std::cell::RefCell<Vec<PathBuf>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn repeat_suffix_array_temp_session() -> u64 {
    *REPEAT_SUFFIX_ARRAY_TEMP_SESSION.get_or_init(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64
    })
}

fn repeat_suffix_array_temp_prefix() -> String {
    format!(
        "hisat2-rs-repeat-sa-{}-{}-",
        std::process::id(),
        repeat_suffix_array_temp_session()
    )
}

struct RepeatSuffixArrayTempDir {
    path: PathBuf,
    base_filename: PathBuf,
}

impl RepeatSuffixArrayTempDir {
    fn new() -> Result<Self, ReferenceBuildError> {
        loop {
            let counter = REPEAT_SUFFIX_ARRAY_TEMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("{}{counter}", repeat_suffix_array_temp_prefix()));
            match fs::create_dir(&path) {
                Ok(()) => {
                    #[cfg(test)]
                    REPEAT_SUFFIX_ARRAY_TEST_PATHS
                        .with(|paths| paths.borrow_mut().push(path.clone()));
                    return Ok(Self {
                        base_filename: path.join("repeat"),
                        path,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source) => return Err(ReferenceBuildError::Io { path, source }),
            }
        }
    }
}

#[cfg(test)]
fn take_repeat_suffix_array_test_paths() -> Vec<PathBuf> {
    REPEAT_SUFFIX_ARRAY_TEST_PATHS.with(|paths| std::mem::take(&mut *paths.borrow_mut()))
}

impl Drop for RepeatSuffixArrayTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct LinearSuffixArrayTempDir {
    path: PathBuf,
    base_filename: PathBuf,
}

fn linear_suffix_source<'a>(
    mut next: impl FnMut() -> Result<u64, SuffixArrayBuildError> + 'a,
    hooks: &'a LinearBuildHooks,
    primary_path: &'a Path,
) -> impl FnMut() -> Result<Option<u64>, ReferenceBuildError> + 'a {
    #[cfg(test)]
    let mut rows = 0;
    move || {
        #[cfg(test)]
        {
            if rows == 1024 {
                if let Some(state) = &hooks.state {
                    state.partial_bytes.store(
                        fs::metadata(primary_path).unwrap().len(),
                        AtomicOrdering::Relaxed,
                    );
                }
                hooks.check(LinearBuildPoint::PartialOutput)?;
            }
            rows += 1;
        }
        let _ = (hooks, primary_path);
        match next() {
            Ok(suffix) => Ok(Some(suffix)),
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

impl LinearSuffixArrayTempDir {
    fn new() -> Result<Self, ReferenceBuildError> {
        loop {
            let counter = LINEAR_SUFFIX_ARRAY_TEMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "hisat2-rs-linear-sa-{}-{}-{counter}",
                std::process::id(),
                repeat_suffix_array_temp_session()
            ));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self {
                        base_filename: path.join("linear"),
                        path,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source) => return Err(ReferenceBuildError::Io { path, source }),
            }
        }
    }
}

impl Drop for LinearSuffixArrayTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn append_repeat_tail<I: IndexWord, T: DnaText>(
    repeat_image: &ReferenceIndexImage<T>,
    parent_layout: &RepeatParentReferenceLayout,
    alt_db: &AltDb<I>,
    repeat_info: &[u8],
    seven: &mut Vec<u8>,
) -> Result<Vec<(u64, u64)>, ReferenceBuildError> {
    let mut scanner = SliceAltTokenScanner::new(repeat_info);
    append_repeat_tail_from_token_source::<I, T>(
        repeat_image,
        parent_layout,
        alt_db,
        &mut scanner,
        seven,
    )
}

fn append_repeat_tail_from_token_source<I: IndexWord, T: DnaText>(
    repeat_image: &ReferenceIndexImage<T>,
    parent_layout: &RepeatParentReferenceLayout,
    alt_db: &AltDb<I>,
    scanner: &mut dyn AltTokenSource,
    seven: &mut Vec<u8>,
) -> Result<Vec<(u64, u64)>, ReferenceBuildError> {
    let repeat_references = repeat_reference_descriptors(repeat_image, true)?;
    let parent_references = repeat_parent_reference_descriptors(parent_layout)?;
    if repeat_references.is_empty() || parent_references.is_empty() {
        return Err(ReferenceBuildError::InvalidRepeatInput {
            record: 0,
            reason: "repeat and parent references must be nonempty",
        });
    }

    let mut repeats = Vec::<BuiltRepeat<I>>::new();
    let mut record = 0usize;
    while let Some(allele_token) = scanner.next_owned_token()? {
        record = record
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if allele_token.first() != Some(&b'>') || allele_token.len() == 1 {
            return Err(ReferenceBuildError::InvalidRepeatInput {
                record,
                reason: "repeat allele name must begin with '>'",
            });
        }
        let allele_name = &allele_token[1..];
        let (repeat_name, allele_id) =
            if let Some(star) = allele_name.iter().position(|&b| b == b'*') {
                let id = parse_snp_u64(&allele_name[star + 1..]).ok_or(
                    ReferenceBuildError::InvalidRepeatInput {
                        record,
                        reason: "invalid repeat allele ID",
                    },
                )?;
                (&allele_name[..star], id)
            } else {
                (allele_name, 0)
            };
        let repeat_reference_name =
            required_repeat_token_from_source(scanner, record, "missing repeat reference name")?;
        let repeat_position = parse_repeat_u64(
            &required_repeat_token_from_source(scanner, record, "missing repeat position")?,
            record,
            "invalid repeat position",
        )?;
        let repeat_length = parse_repeat_u64(
            &required_repeat_token_from_source(scanner, record, "missing repeat length")?,
            record,
            "invalid repeat length",
        )?;
        let coordinate_count = parse_repeat_usize(
            &required_repeat_token_from_source(scanner, record, "missing repeat coordinate count")?,
            record,
            "invalid repeat coordinate count",
        )?;
        let alt_count = parse_repeat_usize(
            &required_repeat_token_from_source(scanner, record, "missing repeat ALT count")?,
            record,
            "invalid repeat ALT count",
        )?;
        let repeat_id = repeat_references
            .iter()
            .position(|reference| reference.name.as_slice() == repeat_reference_name.as_slice())
            .ok_or(ReferenceBuildError::InvalidRepeatInput {
                record,
                reason: "repeat reference name is not present in repeat FASTA",
            })?;

        let same_repeat = repeats.last().is_some_and(|previous| {
            previous.value.rep_id.into_u64() == repeat_id as u64
                && previous.name.as_slice() == repeat_name
        });
        if !same_repeat {
            if let Some(previous) = repeats.last_mut() {
                previous.value.positions.sort_unstable();
            }
            let value = Repeat {
                rep_name: String::from_utf8_lossy(repeat_name).into_owned(),
                rep_id: repeat_index_word::<I>(
                    repeat_id as u64,
                    "repeat reference ID",
                    repeat_image.options.format,
                )?,
                rep_pos: repeat_index_word::<I>(
                    repeat_position,
                    "repeat position",
                    repeat_image.options.format,
                )?,
                rep_len: repeat_index_word::<I>(
                    repeat_length,
                    "repeat length",
                    repeat_image.options.format,
                )?,
                alleles: Vec::new(),
                positions: Vec::new(),
            };
            repeats.push(BuiltRepeat {
                name: repeat_name.to_vec(),
                value,
            });
        } else {
            let current = &mut repeats
                .last_mut()
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .value;
            let old_start = current.rep_pos.into_u64();
            let old_end = old_start
                .checked_add(current.rep_len.into_u64())
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let new_end = repeat_position
                .checked_add(repeat_length)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let start = old_start.min(repeat_position);
            let end = old_end.max(new_end);
            current.rep_pos = repeat_index_word::<I>(
                start,
                "expanded repeat position",
                repeat_image.options.format,
            )?;
            current.rep_len = repeat_index_word::<I>(
                end - start,
                "expanded repeat length",
                repeat_image.options.format,
            )?;
        }

        let base_offset = repeats
            .len()
            .checked_sub(2)
            .and_then(|index| repeats.get(index))
            .filter(|previous| previous.value.rep_id.into_u64() == repeat_id as u64)
            .map(|previous| {
                previous
                    .value
                    .rep_pos
                    .into_u64()
                    .checked_add(previous.value.rep_len.into_u64())
                    .ok_or(ReferenceBuildError::LengthOverflow)
            })
            .transpose()?
            .unwrap_or(0);
        if repeat_position < base_offset {
            return Err(ReferenceBuildError::InvalidRepeatInput {
                record,
                reason: "repeat allele position precedes its group base offset",
            });
        }

        if alt_count > 0 {
            let alt_list =
                required_repeat_token_from_source(scanner, record, "missing repeat ALT-name list")?;
            let names = alt_list
                .split(|&byte| byte == b',')
                .filter(|name| !name.is_empty())
                .collect::<Vec<_>>();
            if names.len() != alt_count {
                return Err(ReferenceBuildError::InvalidRepeatInput {
                    record,
                    reason: "repeat ALT-name count does not match declared count",
                });
            }
            if names.iter().any(|name| {
                !alt_db
                    .altnames
                    .iter()
                    .any(|known| known.as_slice() == *name)
            }) {
                return Err(ReferenceBuildError::InvalidRepeatInput {
                    record,
                    reason: "repeat ALT name is not present in repeat SNP input",
                });
            }
        }

        let allele_id_word =
            repeat_index_word::<I>(allele_id, "repeat allele ID", repeat_image.options.format)?;
        let current = &mut repeats
            .last_mut()
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .value;
        current
            .positions
            .try_reserve(coordinate_count)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for _ in 0..coordinate_count {
            let coordinate = required_repeat_token_from_source(
                scanner,
                record,
                "missing parent repeat coordinate",
            )?;
            let parsed = parse_repeat_coordinate(&coordinate, record)?;
            let parent_id = parent_references
                .iter()
                .position(|reference| reference.name.as_slice() == parsed.0)
                .ok_or(ReferenceBuildError::InvalidRepeatInput {
                    record,
                    reason: "parent reference name is not present in parent FASTA",
                })?;
            let joined_off = translate_repeat_parent_position(
                parent_layout,
                &parent_references[parent_id],
                parsed.1,
                record,
            )?;
            current.positions.push(RepeatCoord {
                tid: repeat_index_word::<I>(
                    parent_id as u64,
                    "repeat parent reference ID",
                    repeat_image.options.format,
                )?,
                toff: repeat_index_word::<I>(
                    parsed.1,
                    "repeat parent coordinate",
                    repeat_image.options.format,
                )?,
                joined_off: repeat_index_word::<I>(
                    joined_off,
                    "repeat parent joined offset",
                    repeat_image.options.format,
                )?,
                fw: parsed.2,
                allele_id: allele_id_word,
            });
        }
        current.alleles.push(RepeatAllele {
            allele_pos: ((repeat_position - base_offset) & u64::from(u16::MAX)) as u16,
            allele_len: (repeat_length & u64::from(u16::MAX)) as u16,
        });
    }

    let Some(last) = repeats.last_mut() else {
        return Err(ReferenceBuildError::InvalidRepeatInput {
            record: 0,
            reason: "repeat-info contains no repeat alleles",
        });
    };
    last.value.positions.sort_unstable();
    validate_built_repeats(&repeats, repeat_references.len(), repeat_image, record)?;
    encode_repeat_tail::<I, T>(repeat_image, &repeat_references, &repeats, seven)
}

fn repeat_reference_descriptors<T: DnaText>(
    image: &ReferenceIndexImage<T>,
    require_one_record_per_reference: bool,
) -> Result<Vec<RepeatReferenceDescriptor>, ReferenceBuildError> {
    repeat_reference_descriptors_from_layout(
        &image.records,
        &image.reference_names,
        image.unambiguous_len,
        require_one_record_per_reference,
    )
}

fn repeat_parent_reference_descriptors(
    layout: &RepeatParentReferenceLayout,
) -> Result<Vec<RepeatReferenceDescriptor>, ReferenceBuildError> {
    repeat_reference_descriptors_from_layout(
        &layout.records,
        &layout.reference_names,
        layout.unambiguous_len,
        false,
    )
}

fn repeat_reference_descriptors_from_layout(
    records: &[ReferenceBuildRecord],
    reference_names: &[Vec<u8>],
    unambiguous_len: u64,
    require_one_record_per_reference: bool,
) -> Result<Vec<RepeatReferenceDescriptor>, ReferenceBuildError> {
    let mut references = Vec::new();
    let mut joined_start = 0u64;
    for (record_index, record) in records.iter().enumerate() {
        if record.first {
            let name = reference_names
                .get(references.len())
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            references.push(RepeatReferenceDescriptor {
                name: name
                    .iter()
                    .copied()
                    .take_while(|&byte| byte != b' ')
                    .collect(),
                joined_start,
                record_start: record_index,
                joined_len: 0,
            });
        } else if require_one_record_per_reference {
            return Err(ReferenceBuildError::InvalidRepeatInput {
                record: 0,
                reason: "repeat RFM input requires one unambiguous record per reference",
            });
        }
        let reference = references
            .last_mut()
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        reference.joined_len = reference
            .joined_len
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        joined_start = joined_start
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    if references.len() != reference_names.len() || joined_start != unambiguous_len {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    Ok(references)
}

fn required_repeat_token_from_source(
    scanner: &mut dyn AltTokenSource,
    record: usize,
    reason: &'static str,
) -> Result<Vec<u8>, ReferenceBuildError> {
    scanner
        .next_owned_token()?
        .ok_or(ReferenceBuildError::InvalidRepeatInput { record, reason })
}

fn parse_repeat_u64(
    token: &[u8],
    record: usize,
    reason: &'static str,
) -> Result<u64, ReferenceBuildError> {
    parse_snp_u64(token).ok_or(ReferenceBuildError::InvalidRepeatInput { record, reason })
}

fn parse_repeat_usize(
    token: &[u8],
    record: usize,
    reason: &'static str,
) -> Result<usize, ReferenceBuildError> {
    usize::try_from(parse_repeat_u64(token, record, reason)?)
        .map_err(|_| ReferenceBuildError::InvalidRepeatInput { record, reason })
}

fn parse_repeat_coordinate(
    token: &[u8],
    record: usize,
) -> Result<(&[u8], u64, bool), ReferenceBuildError> {
    let colon = token.iter().position(|&byte| byte == b':').ok_or(
        ReferenceBuildError::InvalidRepeatInput {
            record,
            reason: "parent repeat coordinate has no ':' separator",
        },
    )?;
    if colon + 3 > token.len() {
        return Err(ReferenceBuildError::InvalidRepeatInput {
            record,
            reason: "parent repeat coordinate is truncated",
        });
    }
    let position_end = token.len() - 2;
    if position_end < colon + 1 {
        return Err(ReferenceBuildError::InvalidRepeatInput {
            record,
            reason: "parent repeat coordinate position is missing",
        });
    }
    let position = parse_repeat_u64(
        &token[colon + 1..position_end],
        record,
        "invalid parent repeat coordinate position",
    )?;
    Ok((&token[..colon], position, token.last() == Some(&b'+')))
}

fn translate_repeat_parent_position(
    parent: &RepeatParentReferenceLayout,
    reference: &RepeatReferenceDescriptor,
    mut position: u64,
    record: usize,
) -> Result<u64, ReferenceBuildError> {
    let mut added = 0u64;
    for (offset, fragment) in parent.records[reference.record_start..].iter().enumerate() {
        if offset != 0 && fragment.first {
            break;
        }
        if position < fragment.off {
            return Err(ReferenceBuildError::InvalidRepeatInput {
                record,
                reason: "parent repeat coordinate falls in an ambiguous stretch",
            });
        }
        position -= fragment.off;
        if position < fragment.len {
            return reference
                .joined_start
                .checked_add(added)
                .and_then(|value| value.checked_add(position))
                .ok_or(ReferenceBuildError::LengthOverflow);
        }
        position -= fragment.len;
        added = added
            .checked_add(fragment.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    Err(ReferenceBuildError::InvalidRepeatInput {
        record,
        reason: "parent repeat coordinate lies beyond its reference",
    })
}

fn validate_built_repeats<I: IndexWord, T: DnaText>(
    repeats: &[BuiltRepeat<I>],
    reference_count: usize,
    repeat_image: &ReferenceIndexImage<T>,
    record: usize,
) -> Result<(), ReferenceBuildError> {
    let mut expected_group = 0usize;
    let mut total_length = 0u64;
    for (index, repeat) in repeats.iter().enumerate() {
        let group = usize::try_from(repeat.value.rep_id.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        if group != expected_group {
            return Err(ReferenceBuildError::InvalidRepeatInput {
                record,
                reason: "repeat groups must be contiguous and ordered by repeat FASTA",
            });
        }
        for position in &repeat.value.positions {
            if position.allele_id.into_u64() >= repeat.value.alleles.len() as u64 {
                return Err(ReferenceBuildError::InvalidRepeatInput {
                    record,
                    reason: "repeat coordinate allele ID exceeds the allele count",
                });
            }
        }
        let is_group_end = repeats
            .get(index + 1)
            .is_none_or(|next| next.value.rep_id != repeat.value.rep_id);
        if is_group_end {
            total_length = total_length
                .checked_add(
                    repeat
                        .value
                        .rep_pos
                        .into_u64()
                        .checked_add(repeat.value.rep_len.into_u64())
                        .ok_or(ReferenceBuildError::LengthOverflow)?,
                )
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            expected_group += 1;
        }
    }
    if expected_group != reference_count || total_length != repeat_image.joined.len() as u64 {
        return Err(ReferenceBuildError::InvalidRepeatInput {
            record,
            reason: "repeat group terminal lengths do not match repeat FASTA length",
        });
    }
    Ok(())
}

fn encode_repeat_tail<I: IndexWord, T: DnaText>(
    repeat_image: &ReferenceIndexImage<T>,
    references: &[RepeatReferenceDescriptor],
    repeats: &[BuiltRepeat<I>],
    output: &mut Vec<u8>,
) -> Result<Vec<(u64, u64)>, ReferenceBuildError> {
    let options = ReferenceBuildOptions {
        format: repeat_image.options.format,
        endian: native_endian(),
    };
    let maximum = match I::WIDTH {
        4 => u64::from(u32::MAX),
        8 => u64::MAX,
        _ => return Err(ReferenceBuildError::InvalidRecordLayout),
    };
    let mut repeat_lens = vec![(maximum, 0u64); references.len()];
    for repeat in repeats {
        let group = usize::try_from(repeat.value.rep_id.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let lengths = repeat_lens
            .get_mut(group)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        lengths.0 = lengths.0.min(repeat.value.rep_len.into_u64());
        lengths.1 = lengths.1.max(repeat.value.rep_len.into_u64());
    }
    encode_build_word::<I>(
        repeat_lens.len() as u64,
        "repeat length count",
        options,
        output,
    )?;
    for &(minimum, maximum) in &repeat_lens {
        encode_build_word::<I>(minimum, "minimum repeat length", options, output)?;
        encode_build_word::<I>(maximum, "maximum repeat length", options, output)?;
    }

    encode_build_word::<I>(
        references.len() as u64,
        "repeat group count",
        options,
        output,
    )?;
    let group_offsets_start = output.len();
    output
        .try_reserve(
            references
                .len()
                .checked_mul(8)
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    for _ in references {
        encode_u64(0, options.endian, output);
    }
    let mut group_ends = Vec::with_capacity(references.len());
    for group in 0..references.len() {
        let group_repeats = repeats
            .iter()
            .filter(|repeat| repeat.value.rep_id.into_u64() == group as u64)
            .collect::<Vec<_>>();
        encode_build_word::<I>(
            group_repeats.len() as u64,
            "repeat count in group",
            options,
            output,
        )?;
        for repeat in group_repeats {
            encode_repeat_record::<I>(&repeat.value, options, output)?;
        }
        group_ends.push(output.len() as u64);
    }
    for (index, &end) in group_ends.iter().enumerate() {
        write_u64_at(
            end,
            options.endian,
            &mut output[group_offsets_start + index * 8..][..8],
        );
    }

    encode_build_word::<I>(
        references.len() as u64,
        "repeat k-mer table count",
        options,
        output,
    )?;
    let table_offsets_start = output.len();
    output
        .try_reserve(
            references
                .len()
                .checked_mul(8)
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    for _ in references {
        encode_u64(0, options.endian, output);
    }
    let mut table_ends = Vec::with_capacity(references.len());
    for (group, reference) in references.iter().enumerate() {
        let mut sequences = Vec::<Vec<u8>>::new();
        for repeat in repeats
            .iter()
            .filter(|repeat| repeat.value.rep_id.into_u64() == group as u64)
        {
            let begin = reference
                .joined_start
                .checked_add(repeat.value.rep_pos.into_u64())
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let end = begin
                .checked_add(repeat.value.rep_len.into_u64())
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let reference_end = reference
                .joined_start
                .checked_add(reference.joined_len)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            if end > reference_end || end > repeat_image.joined.len() as u64 {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            let mut sequence = Vec::new();
            sequence
                .try_reserve_exact((end - begin) as usize)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            for position in begin..end {
                sequence.push(repeat_image.joined.base(position as usize));
            }
            sequences.push(sequence);
        }
        let mut table = RB_KmerTable::<I>::new();
        table
            .build(&sequences, REPEAT_KMER_W, REPEAT_KMER_K)
            .map_err(ReferenceBuildError::RepeatKmer)?;
        table
            .write(output, matches!(options.endian, Endian::Big))
            .map_err(ReferenceBuildError::RepeatKmer)?;
        table_ends.push(output.len() as u64);
    }
    for (index, &end) in table_ends.iter().enumerate() {
        write_u64_at(
            end,
            options.endian,
            &mut output[table_offsets_start + index * 8..][..8],
        );
    }
    Ok(repeat_lens)
}

fn encode_repeat_record<I: IndexWord>(
    repeat: &Repeat<I>,
    options: ReferenceBuildOptions,
    output: &mut Vec<u8>,
) -> Result<(), ReferenceBuildError> {
    for (value, field) in [
        (repeat.rep_id.into_u64(), "repeat ID"),
        (repeat.rep_pos.into_u64(), "repeat position"),
        (repeat.rep_len.into_u64(), "repeat length"),
        (repeat.alleles.len() as u64, "repeat allele count"),
    ] {
        encode_build_word::<I>(value, field, options, output)?;
    }
    for allele in &repeat.alleles {
        encode_u16(allele.allele_pos, options.endian, output);
        encode_u16(allele.allele_len, options.endian, output);
    }
    encode_build_word::<I>(
        repeat.positions.len() as u64,
        "repeat position count",
        options,
        output,
    )?;
    for position in &repeat.positions {
        encode_build_word::<I>(
            position.joined_off.into_u64(),
            "repeat joined position",
            options,
            output,
        )?;
        output.push(u8::from(position.fw));
        encode_build_word::<I>(
            position.allele_id.into_u64(),
            "repeat position allele ID",
            options,
            output,
        )?;
    }
    Ok(())
}

fn repeat_index_word<I: IndexWord>(
    value: u64,
    field: &'static str,
    format: IndexFormat,
) -> Result<I, ReferenceBuildError> {
    snp_index_word::<I>(value, field, format)
}

/// Build the currently authority-covered bounded graph `.1`-`.8` family in
/// memory from one packed reference image and one parsed ALT database.
///
/// This is a library-only convenience boundary. It does not expose a general
/// `hisat2-build` CLI, unsupported graph options, or a genome-scale resource
/// guarantee. Call [`GraphIndexFamily::write`] to serialize the completed
/// family with all-part rollback on I/O failure.
pub fn build_bounded_graph_index_family(
    fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    alt_inputs: AltBuildInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
) -> Result<GraphIndexFamily, ReferenceBuildError> {
    build_bounded_graph_index_family_with_read_options(
        fasta_inputs,
        reference_options,
        ReferenceReadOptions::default(),
        alt_inputs,
        global_options,
        thread_count,
    )
}

/// Build the bounded graph family with explicit source-shaped FASTA read
/// options, including pristine `--ntoa` conversion.
pub fn build_bounded_graph_index_family_with_read_options(
    fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    alt_inputs: AltBuildInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
) -> Result<GraphIndexFamily, ReferenceBuildError> {
    build_packed_reference_index_with_read_options(fasta_inputs, reference_options, read_options)?
        .bounded_graph_index_family(alt_inputs, global_options, thread_count)
}

/// Build and write the authority-covered parent graph family in pristine
/// stage order without first retaining an aggregate [`GraphIndexFamily`].
///
/// The reference pair is streamed during FASTA parsing, then the raw ALT,
/// global graph GFM, and hierarchical local GFM stages write directly to the
/// registered family paths. Any construction or I/O failure removes all eight
/// paths. This remains a bounded library boundary rather than a public
/// `hisat2-build` CLI or a genome-scale resource guarantee.
pub fn build_and_write_bounded_graph_index_family(
    fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    alt_inputs: AltBuildInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_graph_index_family_with_read_options(
        fasta_inputs,
        reference_options,
        ReferenceReadOptions::default(),
        alt_inputs,
        global_options,
        thread_count,
        basename,
    )
}

/// Source-staged parent-only graph-family write with explicit FASTA read
/// options, including pristine `--ntoa` conversion.
pub fn build_and_write_bounded_graph_index_family_with_read_options(
    fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    alt_inputs: AltBuildInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    let basename = basename.as_ref();
    let paths = (1..=8)
        .map(|part| reference_path(basename, part, reference_options.format))
        .collect::<Vec<_>>();
    let mut rollback = IndexFamilyRollback {
        paths: &paths,
        committed: false,
    };
    let image = build_and_write_packed_reference_pair_with_read_options(
        fasta_inputs,
        reference_options,
        read_options,
        basename,
    )?;
    image.build_and_write_graph_index_tail(alt_inputs, global_options, thread_count, basename)?;
    rollback.committed = true;
    Ok(())
}

/// File-backed counterpart to [`build_and_write_bounded_graph_index_family`].
/// FASTA bytes are consumed through bounded read buffers and are never loaded
/// as complete file images before `.3/.4` construction.
pub fn build_and_write_bounded_graph_index_family_from_paths<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    alt_inputs: AltBuildInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_graph_index_family_from_paths_with_read_options(
        fasta_paths,
        reference_options,
        ReferenceReadOptions::default(),
        alt_inputs,
        global_options,
        thread_count,
        basename,
    )
}

/// File-backed parent-only staged graph-family writer with explicit reference
/// conversion options, including pristine `--ntoa` behavior.
pub fn build_and_write_bounded_graph_index_family_from_paths_with_read_options<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    alt_inputs: AltBuildInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    let basename = basename.as_ref();
    let paths = (1..=8)
        .map(|part| reference_path(basename, part, reference_options.format))
        .collect::<Vec<_>>();
    let mut rollback = IndexFamilyRollback {
        paths: &paths,
        committed: false,
    };
    let image = build_and_write_packed_reference_pair_from_paths_with_read_options(
        fasta_paths,
        reference_options,
        read_options,
        basename,
    )?;
    image.build_and_write_graph_index_tail(alt_inputs, global_options, thread_count, basename)?;
    rollback.committed = true;
    Ok(())
}

/// Fully file-backed parent-only staged graph-family writer. Both FASTA and
/// configured SNP/haplotype/splice-site/exon inputs are consumed through
/// bounded read buffers rather than complete caller-owned file images.
pub fn build_and_write_bounded_graph_index_family_from_all_paths<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    alt_paths: AltBuildPathInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_graph_index_family_from_all_paths_with_read_options(
        fasta_paths,
        reference_options,
        ReferenceReadOptions::default(),
        alt_paths,
        global_options,
        thread_count,
        basename,
    )
}

/// Fully file-backed parent-only staged writer with explicit FASTA conversion
/// options, including pristine `--ntoa` behavior.
pub fn build_and_write_bounded_graph_index_family_from_all_paths_with_read_options<
    P: AsRef<Path>,
>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    alt_paths: AltBuildPathInputs<'_>,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    let basename = basename.as_ref();
    let paths = (1..=8)
        .map(|part| reference_path(basename, part, reference_options.format))
        .collect::<Vec<_>>();
    let mut rollback = IndexFamilyRollback {
        paths: &paths,
        committed: false,
    };
    let image = build_and_write_packed_reference_pair_from_paths_with_read_options(
        fasta_paths,
        reference_options,
        read_options,
        basename,
    )?;
    image.build_and_write_packed_index_tail_from_paths(
        alt_paths,
        global_options,
        thread_count,
        basename,
        false,
    )?;
    rollback.committed = true;
    Ok(())
}

/// Build and write a complete default linear/no-ALT `.1`-`.8` family from
/// file-backed FASTA inputs. The reference pair is streamed during parsing;
/// global and local GFM bodies are written directly to their final files.
pub fn build_and_write_bounded_linear_index_family_from_paths<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_linear_index_family_from_paths_with_read_options(
        fasta_paths,
        reference_options,
        ReferenceReadOptions::default(),
        global_options,
        thread_count,
        basename,
    )
}

/// File-backed default linear/no-ALT family writer with explicit FASTA read
/// conversion options, including pristine `--ntoa` behavior.
pub fn build_and_write_bounded_linear_index_family_from_paths_with_read_options<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_linear_index_family_from_paths_with_options(
        fasta_paths,
        reference_options,
        read_options,
        global_options,
        thread_count,
        LinearSaBuildOptions::default(),
        basename,
    )
}

/// File-backed linear family with explicit global SA memory/bucket settings.
/// Local GFM settings and the existing library rollback contract are unchanged.
pub fn build_and_write_bounded_linear_index_family_from_paths_with_options<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    global_options: GfmBuildOptions,
    thread_count: usize,
    sa_options: LinearSaBuildOptions,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_linear_family_with_hooks(
        fasta_paths,
        reference_options,
        read_options,
        global_options,
        thread_count,
        sa_options,
        basename.as_ref(),
        &LinearBuildHooks::default(),
    )
}

fn build_linear_family_with_hooks<P: AsRef<Path>>(
    fasta_paths: &[P],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    global_options: GfmBuildOptions,
    thread_count: usize,
    sa_options: LinearSaBuildOptions,
    basename: &Path,
    hooks: &LinearBuildHooks,
) -> Result<(), ReferenceBuildError> {
    let sa_options = sa_options.validate(reference_options.format, thread_count)?;
    let paths = (1..=8)
        .map(|part| reference_path(basename, part, reference_options.format))
        .collect::<Vec<_>>();
    let mut rollback = IndexFamilyRollback {
        paths: &paths,
        committed: false,
    };
    let image = build_and_write_packed_reference_pair_from_paths_with_read_options(
        fasta_paths,
        reference_options,
        read_options,
        basename,
    )?;
    image.build_and_write_linear_index_tail(
        global_options,
        thread_count,
        basename,
        sa_options,
        hooks,
    )?;
    rollback.committed = true;
    Ok(())
}

/// Build the bounded parent graph and repeat families in pristine driver
/// order. The same reference-read and global GFM settings are applied to both
/// drivers; repeat SNP/haplotype inputs remain distinct from parent ALT input.
pub fn build_bounded_graph_repeat_index_family(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    parent_alt_inputs: AltBuildInputs<'_>,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
    global_options: GfmBuildOptions,
    thread_count: usize,
) -> Result<GraphRepeatIndexFamily, ReferenceBuildError> {
    build_bounded_graph_repeat_index_family_with_read_options(
        parent_fasta_inputs,
        repeat_fasta_inputs,
        reference_options,
        ReferenceReadOptions::default(),
        parent_alt_inputs,
        repeat_alt_inputs,
        repeat_info,
        global_options,
        thread_count,
    )
}

/// Parent+repeat construction with the same source-shaped FASTA conversion
/// options used by both pristine driver calls.
pub fn build_bounded_graph_repeat_index_family_with_read_options(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    parent_alt_inputs: AltBuildInputs<'_>,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
    global_options: GfmBuildOptions,
    thread_count: usize,
) -> Result<GraphRepeatIndexFamily, ReferenceBuildError> {
    let parent = build_packed_reference_index_with_read_options(
        parent_fasta_inputs,
        reference_options,
        read_options,
    )?;
    let parent_family =
        parent.bounded_graph_index_family(parent_alt_inputs, global_options, thread_count)?;
    let parent_layout = repeat_parent_reference_layout(&parent)?;
    drop(parent);
    let repeat = build_packed_reference_index_with_read_options(
        repeat_fasta_inputs,
        reference_options,
        read_options,
    )?;
    let repeat_family = repeat.bounded_repeat_index_source_blockwise_from_parent_layout(
        &parent_layout,
        repeat_alt_inputs,
        repeat_info,
        global_options,
        RepeatLocalRfmBuildOptions::hisat2_defaults(thread_count),
    )?;
    Ok(GraphRepeatIndexFamily {
        parent: parent_family,
        repeat: repeat_family,
    })
}

/// Build and write the bounded parent+repeat sequence in pinned driver order
/// without retaining both complete family images at once.
///
/// Parent `.3/.4` are emitted directly during the FASTA pass, so no serialized
/// `.4` shadow survives beside the packed joined words used by later graph
/// stages. `.7/.8`, `.1/.2`, and `.5/.6` are then constructed and written in
/// stages before repeat FASTA construction begins. Once the repeat stage
/// starts, any construction or I/O error removes parent `.1`-`.8` and repeat
/// `.rep.1`-`.rep.8`. Only the source-shaped parent `RefRecord`/no-space-
/// refname layout remains for repeat coordinate translation. The repeat half
/// likewise streams `.3/.4` during FASTA parsing, then writes `.7/.8` and
/// `.1/.2` in separate construction stages. Parent global graph `.1/.2` sides
/// and sampled offsets write directly to file sinks, but packed joined words,
/// PathGraph/row-prefix/ftab state, the outer local pair, and the active
/// ALT/RFM stage remain memory-resident, so this is not a general streaming or
/// genome-scale resource guarantee.
pub fn build_and_write_bounded_graph_repeat_index_family(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    parent_alt_inputs: AltBuildInputs<'_>,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_graph_repeat_index_family_with_read_options(
        parent_fasta_inputs,
        repeat_fasta_inputs,
        reference_options,
        ReferenceReadOptions::default(),
        parent_alt_inputs,
        repeat_alt_inputs,
        repeat_info,
        global_options,
        thread_count,
        basename,
    )
}

/// Source-staged parent+repeat build/write with explicit shared FASTA read
/// options, including pristine `--ntoa` conversion.
pub fn build_and_write_bounded_graph_repeat_index_family_with_read_options(
    parent_fasta_inputs: &[&[u8]],
    repeat_fasta_inputs: &[&[u8]],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    parent_alt_inputs: AltBuildInputs<'_>,
    repeat_alt_inputs: AltBuildInputs<'_>,
    repeat_info: &[u8],
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    let basename = basename.as_ref();
    let repeat_basename = repeat_family_basename(basename);
    let parent_paths = (1..=8)
        .map(|part| reference_path(basename, part, reference_options.format))
        .collect::<Vec<_>>();
    let repeat_paths = (1..=8)
        .map(|part| reference_path(&repeat_basename, part, reference_options.format))
        .collect::<Vec<_>>();

    let mut parent_rollback = IndexFamilyRollback {
        paths: &parent_paths,
        committed: false,
    };
    let parent = build_and_write_packed_reference_pair_with_read_options(
        parent_fasta_inputs,
        reference_options,
        read_options,
        basename,
    )?;
    let parent_layout = repeat_parent_reference_layout(&parent)?;
    parent.build_and_write_graph_index_tail(
        parent_alt_inputs,
        global_options,
        thread_count,
        basename,
    )?;
    drop(parent);

    let mut repeat_rollback = IndexFamilyRollback {
        paths: &repeat_paths,
        committed: false,
    };
    let repeat = build_and_write_packed_reference_pair_with_read_options(
        repeat_fasta_inputs,
        reference_options,
        read_options,
        &repeat_basename,
    )?;
    repeat.build_and_write_repeat_index_tail_source_blockwise_from_parent_layout(
        &parent_layout,
        repeat_alt_inputs,
        repeat_info,
        global_options,
        RepeatLocalRfmBuildOptions::hisat2_defaults(thread_count),
        &repeat_basename,
    )?;

    repeat_rollback.committed = true;
    parent_rollback.committed = true;
    Ok(())
}

/// Fully file-backed parent-graph plus repeat-family writer. Parent/repeat
/// FASTA, both ALT groups, and repeat-info are consumed through bounded input
/// buffers while the existing 16-path rollback remains active.
#[allow(clippy::too_many_arguments)]
pub fn build_and_write_bounded_graph_repeat_index_family_from_all_paths<
    P: AsRef<Path>,
    Q: AsRef<Path>,
>(
    parent_fasta_paths: &[P],
    repeat_fasta_paths: &[Q],
    reference_options: ReferenceBuildOptions,
    parent_alt_paths: AltBuildPathInputs<'_>,
    repeat_alt_paths: AltBuildPathInputs<'_>,
    repeat_info_path: &Path,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    build_and_write_bounded_graph_repeat_index_family_from_all_paths_with_read_options(
        parent_fasta_paths,
        repeat_fasta_paths,
        reference_options,
        ReferenceReadOptions::default(),
        parent_alt_paths,
        repeat_alt_paths,
        repeat_info_path,
        global_options,
        thread_count,
        basename,
    )
}

/// Fully file-backed parent+repeat staged writer with shared reference
/// conversion options, including pristine `--ntoa` behavior.
#[allow(clippy::too_many_arguments)]
pub fn build_and_write_bounded_graph_repeat_index_family_from_all_paths_with_read_options<
    P: AsRef<Path>,
    Q: AsRef<Path>,
>(
    parent_fasta_paths: &[P],
    repeat_fasta_paths: &[Q],
    reference_options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
    parent_alt_paths: AltBuildPathInputs<'_>,
    repeat_alt_paths: AltBuildPathInputs<'_>,
    repeat_info_path: &Path,
    global_options: GfmBuildOptions,
    thread_count: usize,
    basename: impl AsRef<Path>,
) -> Result<(), ReferenceBuildError> {
    let basename = basename.as_ref();
    let repeat_basename = repeat_family_basename(basename);
    let parent_paths = (1..=8)
        .map(|part| reference_path(basename, part, reference_options.format))
        .collect::<Vec<_>>();
    let repeat_paths = (1..=8)
        .map(|part| reference_path(&repeat_basename, part, reference_options.format))
        .collect::<Vec<_>>();

    let mut parent_rollback = IndexFamilyRollback {
        paths: &parent_paths,
        committed: false,
    };
    let parent = build_and_write_packed_reference_pair_from_paths_with_read_options(
        parent_fasta_paths,
        reference_options,
        read_options,
        basename,
    )?;
    let parent_layout = repeat_parent_reference_layout(&parent)?;
    parent.build_and_write_packed_index_tail_from_paths(
        parent_alt_paths,
        global_options,
        thread_count,
        basename,
        true,
    )?;
    drop(parent);

    let mut repeat_rollback = IndexFamilyRollback {
        paths: &repeat_paths,
        committed: false,
    };
    let repeat = build_and_write_packed_reference_pair_from_paths_with_read_options(
        repeat_fasta_paths,
        reference_options,
        read_options,
        &repeat_basename,
    )?;
    repeat.build_and_write_repeat_index_tail_source_blockwise_from_all_paths(
        &parent_layout,
        repeat_alt_paths,
        repeat_info_path,
        global_options,
        RepeatLocalRfmBuildOptions::hisat2_defaults(thread_count),
        &repeat_basename,
    )?;

    repeat_rollback.committed = true;
    parent_rollback.committed = true;
    Ok(())
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum SnpInputType {
    Single,
    Insertion,
    Deletion,
    Unknown,
}

fn parse_alt_db<I: IndexWord, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    inputs: AltBuildInputs<'_>,
) -> Result<AltDb<I>, ReferenceBuildError> {
    let mut snps = SliceAltTokenScanner::new(inputs.snps.unwrap_or_default());
    let mut haplotypes = inputs.haplotypes.map(SliceAltTokenScanner::new);
    let mut splice_sites = inputs.splice_sites.map(SliceAltTokenScanner::new);
    let mut exons = inputs.exons.map(SliceAltTokenScanner::new);
    parse_alt_db_from_token_sources::<I, T>(
        image,
        &mut snps,
        haplotypes
            .as_mut()
            .map(|scanner| scanner as &mut dyn AltTokenSource),
        splice_sites
            .as_mut()
            .map(|scanner| scanner as &mut dyn AltTokenSource),
        exons
            .as_mut()
            .map(|scanner| scanner as &mut dyn AltTokenSource),
    )
}

fn parse_alt_db_from_paths<I: IndexWord, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    inputs: AltBuildPathInputs<'_>,
) -> Result<AltDb<I>, ReferenceBuildError> {
    fn open(path: &Path) -> Result<FileAltTokenScanner<fs::File>, ReferenceBuildError> {
        let input = fs::File::open(path).map_err(|source| ReferenceBuildError::InputIo {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(FileAltTokenScanner::new(input, path))
    }

    let mut empty_snps = SliceAltTokenScanner::new(&[]);
    let mut snps = inputs.snps.map(open).transpose()?;
    let mut haplotypes = inputs.haplotypes.map(open).transpose()?;
    let mut splice_sites = inputs.splice_sites.map(open).transpose()?;
    let mut exons = inputs.exons.map(open).transpose()?;
    let snps: &mut dyn AltTokenSource = match snps.as_mut() {
        Some(scanner) => scanner,
        None => &mut empty_snps,
    };
    parse_alt_db_from_token_sources::<I, T>(
        image,
        snps,
        haplotypes
            .as_mut()
            .map(|scanner| scanner as &mut dyn AltTokenSource),
        splice_sites
            .as_mut()
            .map(|scanner| scanner as &mut dyn AltTokenSource),
        exons
            .as_mut()
            .map(|scanner| scanner as &mut dyn AltTokenSource),
    )
}

fn parse_alt_db_from_token_sources<I: IndexWord, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    scanner: &mut dyn AltTokenSource,
    mut haplotype_scanner: Option<&mut dyn AltTokenSource>,
    mut splice_site_scanner: Option<&mut dyn AltTokenSource>,
    mut exon_scanner: Option<&mut dyn AltTokenSource>,
) -> Result<AltDb<I>, ReferenceBuildError> {
    let mut references = Vec::<(Vec<u8>, u64, usize)>::new();
    let mut joined_so_far = 0u64;
    for (record_index, record) in image.records.iter().enumerate() {
        if record.first {
            let name = image
                .reference_names
                .get(references.len())
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            references.push((
                name.iter()
                    .copied()
                    .take_while(|&byte| byte != b' ')
                    .collect(),
                joined_so_far,
                record_index,
            ));
        }
        joined_so_far = joined_so_far
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    if references.len() != image.reference_names.len() || joined_so_far != image.unambiguous_len {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }

    let mut parsed = Vec::<(usize, Alt<I>, Vec<u8>)>::new();
    let mut input_record = 0usize;
    while let Some(snp_id) = scanner.next_owned_token()? {
        if snp_id.first() == Some(&b'#') {
            scanner.skip_line()?;
            continue;
        }
        input_record = input_record
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let type_token = scanner.required_snp_token(input_record, "missing SNP type")?;
        let chromosome = scanner.required_snp_token(input_record, "missing SNP chromosome")?;
        let genome_position = scanner.required_snp_token(input_record, "missing SNP position")?;
        let genome_position =
            parse_snp_u64(&genome_position).ok_or(ReferenceBuildError::InvalidSnpInput {
                record: input_record,
                reason: "invalid SNP position",
            })?;
        let input_type = match type_token.as_slice() {
            b"single" => SnpInputType::Single,
            b"insertion" => SnpInputType::Insertion,
            b"deletion" => SnpInputType::Deletion,
            _ => SnpInputType::Unknown,
        };
        let payload = if input_type == SnpInputType::Unknown {
            None
        } else {
            Some(scanner.required_snp_token(input_record, "missing SNP payload")?)
        };

        let Some(reference_index) = references
            .iter()
            .position(|(name, _, _)| name.as_slice() == chromosome.as_slice())
        else {
            continue;
        };
        let (_, joined_reference_start, record_start) = &references[reference_index];
        let Some(position) = translate_snp_position(
            image,
            *record_start,
            *joined_reference_start,
            references
                .get(reference_index + 1)
                .map(|(_, joined_start, _)| *joined_start),
            genome_position,
            input_type,
        )?
        else {
            continue;
        };

        let (alt_type, length, sequence) = match input_type {
            SnpInputType::Single => {
                let payload = payload.as_deref().expect("known SNP type has a payload");
                if payload.len() != 1 {
                    continue;
                }
                let Some(base) = alt_base_code(payload[0]) else {
                    continue;
                };
                let position_usize = usize::try_from(position)
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                if image.joined.base(position_usize) == base {
                    continue;
                }
                (AltType::SnpSingle, 1, u64::from(base))
            }
            SnpInputType::Insertion => {
                let payload = payload.as_deref().expect("known SNP type has a payload");
                if payload.is_empty() || payload.len() > 32 {
                    continue;
                }
                let mut sequence = 0u64;
                let mut valid = true;
                for &byte in payload {
                    let Some(base) = alt_base_code(byte) else {
                        valid = false;
                        break;
                    };
                    sequence = (sequence << 2) | u64::from(base);
                }
                if !valid {
                    continue;
                }
                (AltType::SnpInsertion, payload.len() as u64, sequence)
            }
            SnpInputType::Deletion => {
                let payload = payload.as_deref().expect("known SNP type has a payload");
                let Some(length) = parse_snp_u64(payload).filter(|&value| value != 0) else {
                    continue;
                };
                (AltType::SnpDeletion, length, 0)
            }
            SnpInputType::Unknown => {
                return Err(ReferenceBuildError::UnknownSnpType {
                    record: input_record,
                    value: type_token,
                });
            }
        };
        let alt = Alt {
            pos: snp_index_word::<I>(position, "ALT position", image.options.format)?,
            alt_type,
            len: snp_index_word::<I>(length, "ALT length", image.options.format)?,
            seq: sequence,
        };
        parsed.push((parsed.len(), alt, snp_id));
    }

    let mut haplotypes = if let Some(haplotype_scanner) = haplotype_scanner.as_deref_mut() {
        if parsed.is_empty() {
            Vec::new()
        } else {
            parse_explicit_haplotypes::<I, T>(image, &references, &parsed, haplotype_scanner)?
        }
    } else {
        automatic_snp_haplotypes::<I>(&parsed, image.options.format)?
    };

    if let Some(splice_site_scanner) = splice_site_scanner.as_deref_mut() {
        parse_splice_sites::<I, T>(image, &references, &mut parsed, splice_site_scanner)?;
    }
    if let Some(exon_scanner) = exon_scanner.as_deref_mut() {
        parse_exons::<I, T>(image, &references, &mut parsed, exon_scanner)?;
    }

    parsed.sort_by(|left, right| {
        builder_alt_cmp(&left.1, &right.1).then_with(|| left.0.cmp(&right.0))
    });
    let mut original_to_sorted = zeroed_vec::<usize>(parsed.len())?;
    for (sorted, (original, _, _)) in parsed.iter().enumerate() {
        original_to_sorted[*original] = sorted;
    }
    for haplotype in &mut haplotypes {
        for alt in &mut haplotype.alts {
            let original = usize::try_from(alt.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let sorted = *original_to_sorted
                .get(original)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            *alt = snp_index_word::<I>(sorted as u64, "haplotype ALT index", image.options.format)?;
        }
    }

    Ok(AltDb {
        alts: parsed.iter().map(|(_, alt, _)| *alt).collect(),
        altnames: parsed.into_iter().map(|(_, _, name)| name).collect(),
        haplotypes: Some(haplotypes),
    })
}

fn extract_local_alt_db<I: IndexWord>(
    global: &AltDb<I>,
    window: &LocalGfmWindow,
    format: IndexFormat,
) -> Result<AltDb<I>, ReferenceBuildError> {
    let start = window.joined_offset;
    let end = start
        .checked_add(window.unambiguous_len)
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let mut global_to_local = BTreeMap::<usize, usize>::new();
    let mut alts = Vec::new();
    let mut altnames = Vec::new();
    for (global_index, alt) in global.alts.iter().enumerate() {
        if alt.is_snp() {
            let position = alt.pos.into_u64();
            if position < start {
                continue;
            }
            let outside = if alt.is_mismatch() {
                end <= position
            } else if alt.is_insertion() {
                end < position
            } else if alt.is_deletion() {
                end < position
                    .checked_add(alt.len.into_u64())
                    .ok_or(ReferenceBuildError::LengthOverflow)?
            } else {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            };
            if outside {
                break;
            }
            let mut local = *alt;
            local.pos = snp_index_word::<I>(
                position
                    .checked_sub(start)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
                "local ALT position",
                format,
            )?;
            global_to_local.insert(global_index, alts.len());
            alts.push(local);
            altnames.push(
                global
                    .altnames
                    .get(global_index)
                    .cloned()
                    .unwrap_or_default(),
            );
        } else if alt.is_splice_site() {
            if alt_flag_excluded(alt.seq) {
                continue;
            }
            let left = alt.pos.into_u64();
            let right = alt.len.into_u64();
            if end
                <= right
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?
                || left < start
            {
                continue;
            }
            let mut local = *alt;
            local.pos = snp_index_word::<I>(left - start, "local splice left", format)?;
            local.len = snp_index_word::<I>(right - start, "local splice right", format)?;
            global_to_local.insert(global_index, alts.len());
            alts.push(local);
            altnames.push(
                global
                    .altnames
                    .get(global_index)
                    .cloned()
                    .unwrap_or_default(),
            );
        } else if !alt.is_exon() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
    }

    let mut haplotypes = Vec::new();
    for haplotype in global.haplotypes.as_deref().unwrap_or_default() {
        let left = haplotype.left.into_u64();
        let right = haplotype.right.into_u64();
        if left < start || end <= right {
            continue;
        }
        let mut local = Haplotype {
            left: snp_index_word::<I>(left - start, "local haplotype left", format)?,
            right: snp_index_word::<I>(right - start, "local haplotype right", format)?,
            alts: Vec::new(),
        };
        let mut complete = true;
        for &global_alt in &haplotype.alts {
            let global_alt = usize::try_from(global_alt.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let Some(&local_alt) = global_to_local.get(&global_alt) else {
                complete = false;
                break;
            };
            local.alts.push(snp_index_word::<I>(
                local_alt as u64,
                "local haplotype ALT index",
                format,
            )?);
        }
        if complete {
            haplotypes.push(local);
        }
    }
    Ok(AltDb {
        alts,
        altnames,
        haplotypes: Some(haplotypes),
    })
}

fn thin_local_alt_db_after_explosion<I: IndexWord>(
    value: &mut AltDb<I>,
    format: IndexFormat,
) -> Result<(), ReferenceBuildError> {
    if value.alts.len() <= 1 {
        value.alts.clear();
        value.altnames.clear();
        value.haplotypes = Some(Vec::new());
        return Ok(());
    }
    let retained = value.alts.len() >> 1;
    let mut alts = Vec::new();
    let mut altnames = Vec::new();
    alts.try_reserve_exact(retained)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    altnames
        .try_reserve_exact(retained)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    for index in (0..retained * 2).step_by(2) {
        alts.push(value.alts[index]);
        altnames.push(value.altnames.get(index).cloned().unwrap_or_default());
    }
    let mut haplotypes = Vec::new();
    for (index, alt) in alts.iter().enumerate() {
        if !alt.is_snp() {
            continue;
        }
        let position = alt.pos.into_u64();
        let right = if alt.is_deletion() {
            position
                .checked_add(alt.len.into_u64())
                .and_then(|value| value.checked_sub(1))
                .ok_or(ReferenceBuildError::LengthOverflow)?
        } else {
            position
        };
        haplotypes.push(Haplotype {
            left: alt.pos,
            right: snp_index_word::<I>(right, "thinned local haplotype right", format)?,
            alts: vec![snp_index_word::<I>(
                index as u64,
                "thinned local haplotype ALT index",
                format,
            )?],
        });
    }
    value.alts = alts;
    value.altnames = altnames;
    value.haplotypes = Some(haplotypes);
    Ok(())
}

fn build_reference_graph_with_threads<I: IndexWord + Send + Sync, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    alt_db: &AltDb<I>,
    thread_count: usize,
) -> Result<ReferenceGraph<I>, ReferenceBuildError> {
    if thread_count == 0 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    if image.joined.len() >= (1 << 16) {
        build_fragmented_reference_graph(
            &image.joined,
            &image.records,
            image.options.format,
            alt_db,
            thread_count,
        )
    } else {
        build_reference_graph_from_text(&image.joined, image.options.format, alt_db)
    }
}

fn build_reference_graph_from_text<I: IndexWord>(
    text: &(impl DnaText + ?Sized),
    format: IndexFormat,
    alt_db: &AltDb<I>,
) -> Result<ReferenceGraph<I>, ReferenceBuildError> {
    let joined_len = text.len() as u64;
    if joined_len >= (1 << 16) {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "fragmented reference graph requires full reference records",
        ));
    }
    let graph = build_reference_graph_chunk(
        text,
        0,
        joined_len,
        format,
        alt_db,
        alt_db.haplotypes.as_deref().unwrap_or_default(),
        &alt_db.alts,
    )?;
    if graph.nodes.len() == joined_len as usize + 2 && graph.nodes.len() == graph.edges.len() + 1 {
        return Err(ReferenceBuildError::NonGraphReference);
    }
    Ok(graph)
}

#[derive(Debug)]
struct FragmentedReferenceGraphWorker {
    path: PathBuf,
    num_nodes: u64,
    num_edges: u64,
    last_node: Option<u64>,
    multiple_head_nodes: bool,
}

static FRAGMENTED_REFERENCE_GRAPH_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct FragmentedReferenceGraphTempDir {
    path: PathBuf,
    base_filename: PathBuf,
}

impl FragmentedReferenceGraphTempDir {
    fn new() -> Result<Self, ReferenceBuildError> {
        loop {
            let counter =
                FRAGMENTED_REFERENCE_GRAPH_TEMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "hisat2-rs-refgraph-{}-{counter}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self {
                        base_filename: path.join("graph"),
                        path,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source) => return Err(ReferenceBuildError::Io { path, source }),
            }
        }
    }
}

impl Drop for FragmentedReferenceGraphTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fragmented_reference_graph_worker_path(base_filename: &Path, worker_id: usize) -> PathBuf {
    let mut filename = base_filename.as_os_str().to_os_string();
    filename.push(format!(".{worker_id}.rf"));
    PathBuf::from(filename)
}

fn build_fragmented_reference_graph<I: IndexWord + Send + Sync>(
    text: &(impl DnaText + ?Sized),
    records: &[ReferenceBuildRecord],
    format: IndexFormat,
    alt_db: &AltDb<I>,
    thread_count: usize,
) -> Result<ReferenceGraph<I>, ReferenceBuildError> {
    let temp = FragmentedReferenceGraphTempDir::new()?;
    build_fragmented_reference_graph_at(
        text,
        records,
        format,
        alt_db,
        thread_count,
        &temp.base_filename,
        true,
    )
}

fn build_fragmented_reference_graph_at<I: IndexWord + Send + Sync>(
    text: &(impl DnaText + ?Sized),
    records: &[ReferenceBuildRecord],
    format: IndexFormat,
    alt_db: &AltDb<I>,
    thread_count: usize,
    base_filename: &Path,
    remove_after_read: bool,
) -> Result<ReferenceGraph<I>, ReferenceBuildError> {
    let joined_len = text.len() as u64;
    let worker_results = write_fragmented_reference_graph_worker_files(
        text,
        records,
        format,
        alt_db,
        thread_count,
        base_filename,
    )?;
    merge_fragmented_reference_graph_worker_files(
        worker_results,
        joined_len,
        format,
        remove_after_read,
    )
}

fn write_fragmented_reference_graph_worker_files<I: IndexWord + Send + Sync>(
    text: &(impl DnaText + ?Sized),
    records: &[ReferenceBuildRecord],
    format: IndexFormat,
    alt_db: &AltDb<I>,
    thread_count: usize,
    base_filename: &Path,
) -> Result<Vec<FragmentedReferenceGraphWorker>, ReferenceBuildError> {
    let joined_len = text.len() as u64;
    if joined_len < (1 << 16) || joined_len == 0 || thread_count == 0 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let chunk_lengths = fragmented_reference_graph_chunk_lengths(records, alt_db, joined_len)?;
    let worker_count = thread_count.min(chunk_lengths.len());
    if worker_count == 0 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let mut chunk_positions = Vec::<u64>::new();
    chunk_positions
        .try_reserve_exact(chunk_lengths.len() + 1)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    chunk_positions.push(0);
    for &length in &chunk_lengths {
        let position = chunk_positions
            .last()
            .copied()
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .checked_add(length)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        chunk_positions.push(position);
    }
    if chunk_positions.last().copied() != Some(joined_len) {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }

    let haplotypes = alt_db.haplotypes.as_deref().unwrap_or_default();
    let chunks_per_worker = chunk_lengths.len() / worker_count;
    let worker_results = if worker_count == 1 {
        vec![build_fragmented_reference_graph_worker(
            text,
            &chunk_lengths,
            0,
            joined_len,
            format,
            alt_db,
            haplotypes,
            0,
            worker_count,
            fragmented_reference_graph_worker_path(base_filename, 0),
        )?]
    } else {
        thread::scope(
            |scope| -> Result<Vec<FragmentedReferenceGraphWorker>, ReferenceBuildError> {
                let mut handles = Vec::new();
                handles
                    .try_reserve_exact(worker_count)
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                for worker_id in 0..worker_count {
                    let chunk_begin = chunks_per_worker * worker_id;
                    let chunk_end = if worker_id + 1 == worker_count {
                        chunk_lengths.len()
                    } else {
                        chunks_per_worker * (worker_id + 1)
                    };
                    let worker_chunks = &chunk_lengths[chunk_begin..chunk_end];
                    let worker_position = chunk_positions[chunk_begin];
                    let worker_path =
                        fragmented_reference_graph_worker_path(base_filename, worker_id);
                    handles.push(scope.spawn(move || {
                        build_fragmented_reference_graph_worker(
                            text,
                            worker_chunks,
                            worker_position,
                            joined_len,
                            format,
                            alt_db,
                            haplotypes,
                            worker_id,
                            worker_count,
                            worker_path,
                        )
                    }));
                }
                let mut results = Vec::new();
                results
                    .try_reserve_exact(worker_count)
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                for handle in handles {
                    results.push(
                        handle
                            .join()
                            .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??,
                    );
                }
                Ok(results)
            },
        )?
    };

    Ok(worker_results)
}

fn merge_fragmented_reference_graph_worker_files<I: IndexWord>(
    worker_results: Vec<FragmentedReferenceGraphWorker>,
    joined_len: u64,
    format: IndexFormat,
    remove_after_read: bool,
) -> Result<ReferenceGraph<I>, ReferenceBuildError> {
    if worker_results.is_empty() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let worker_count = worker_results.len();
    let expected_nodes = worker_results.iter().try_fold(0usize, |sum, worker| {
        let count = usize::try_from(worker.num_nodes)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        sum.checked_add(count)
            .ok_or(ReferenceBuildError::AllocationOverflow)
    })?;
    let expected_edges = worker_results.iter().try_fold(0usize, |sum, worker| {
        let count = usize::try_from(worker.num_edges)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        sum.checked_add(count)
            .ok_or(ReferenceBuildError::AllocationOverflow)
    })?;
    let expected_edges = expected_edges
        .checked_add(
            16usize
                .checked_mul(worker_count.checked_sub(1).unwrap_or_default())
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        )
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let mut nodes = Vec::<ReferenceGraphNode<I>>::new();
    let mut edges = Vec::<ReferenceGraphEdge<I>>::new();
    nodes
        .try_reserve_exact(expected_nodes)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    edges
        .try_reserve_exact(expected_edges)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    let mut tail_nodes = Vec::<u64>::new();
    let mut multiple_head_nodes = false;
    let mut last_node = None;
    for (worker_id, worker) in worker_results.into_iter().enumerate() {
        let node_base = nodes.len() as u64;
        multiple_head_nodes |= worker.multiple_head_nodes;
        let file = fs::File::open(&worker.path).map_err(|source| ReferenceBuildError::Io {
            path: worker.path.clone(),
            source,
        })?;
        let mut file = BufReader::with_capacity(1 << 20, file);
        let read_result = (|| -> Result<Option<u64>, ReferenceBuildError> {
            if worker_id > 0 {
                if tail_nodes.is_empty() {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                let num_head_nodes =
                    read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?.into_u64();
                if num_head_nodes == 0 {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                for _ in 0..num_head_nodes {
                    let head_node =
                        read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?
                            .into_u64();
                    let to = node_base
                        .checked_add(head_node)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                    for &tail_node in &tail_nodes {
                        edges.push(ReferenceGraphEdge {
                            from: graph_index_word::<I>(
                                tail_node,
                                "fragmented reference-graph worker spanning edge",
                                format,
                            )?,
                            to: graph_index_word::<I>(
                                to,
                                "fragmented reference-graph worker spanning edge",
                                format,
                            )?,
                        });
                    }
                }
            }

            let mut read_nodes = 0u64;
            let mut read_edges = 0u64;
            while read_nodes < worker.num_nodes {
                let chunk_nodes =
                    read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?.into_u64();
                if chunk_nodes == 0
                    || read_nodes
                        .checked_add(chunk_nodes)
                        .is_none_or(|count| count > worker.num_nodes)
                {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                for _ in 0..chunk_nodes {
                    let value = read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?;
                    let label = read_fragmented_reference_graph_u16(&mut file, &worker.path)?;
                    nodes.push(ReferenceGraphNode {
                        label: label as u8,
                        value,
                    });
                }
                read_nodes += chunk_nodes;

                let chunk_edges =
                    read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?.into_u64();
                read_edges = read_edges
                    .checked_add(chunk_edges)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                if read_edges > worker.num_edges {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                for _ in 0..chunk_edges {
                    let from = read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?
                        .into_u64();
                    let to = read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?
                        .into_u64();
                    edges.push(ReferenceGraphEdge {
                        from: graph_index_word::<I>(
                            node_base
                                .checked_add(from)
                                .ok_or(ReferenceBuildError::LengthOverflow)?,
                            "fragmented reference-graph worker edge",
                            format,
                        )?,
                        to: graph_index_word::<I>(
                            node_base
                                .checked_add(to)
                                .ok_or(ReferenceBuildError::LengthOverflow)?,
                            "fragmented reference-graph worker edge",
                            format,
                        )?,
                    });
                }
            }
            if read_nodes != worker.num_nodes || read_edges != worker.num_edges {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }

            tail_nodes.clear();
            if worker_id + 1 < worker_count {
                let num_tail_nodes =
                    read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?.into_u64();
                if num_tail_nodes == 0 {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                for _ in 0..num_tail_nodes {
                    let tail_node =
                        read_fragmented_reference_graph_word::<I>(&mut file, &worker.path)?
                            .into_u64();
                    tail_nodes.push(
                        node_base
                            .checked_add(tail_node)
                            .ok_or(ReferenceBuildError::LengthOverflow)?,
                    );
                }
            }

            worker
                .last_node
                .map(|worker_last_node| {
                    node_base
                        .checked_add(worker_last_node)
                        .ok_or(ReferenceBuildError::LengthOverflow)
                })
                .transpose()
        })();
        drop(file);
        let worker_last_node = read_result?;
        if remove_after_read {
            let _ = fs::remove_file(&worker.path);
        }
        if worker_last_node.is_some() {
            last_node = worker_last_node;
        }
    }

    if nodes.len() == joined_len as usize + 2 && nodes.len() == edges.len() + 1 {
        return Err(ReferenceBuildError::NonGraphReference);
    }
    let mut last_node = usize::try_from(last_node.ok_or(ReferenceBuildError::InvalidRecordLayout)?)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    let reverse_determinized =
        multiple_head_nodes && !reference_graph_is_reverse_deterministic(&nodes, &mut edges)?;
    if reverse_determinized {
        reference_graph_reverse_determinize(&mut nodes, &mut edges, &mut last_node, format)?;
    }
    let nodes_allocated_capacity_len = if reverse_determinized {
        expected_nodes.max(nodes.len())
    } else {
        expected_nodes
    };
    let edges_allocated_capacity_len = if reverse_determinized {
        expected_edges.max(edges.len())
    } else {
        expected_edges
    };
    Ok(ReferenceGraph {
        nodes,
        edges,
        nodes_allocated_capacity_len,
        edges_allocated_capacity_len,
        last_node: graph_index_word::<I>(last_node as u64, "reference-graph tail", format)?,
    })
}

fn write_fragmented_reference_graph_word<I: IndexWord>(
    output: &mut impl Write,
    path: &Path,
    value: I,
) -> Result<(), ReferenceBuildError> {
    let bytes = value.into_u64().to_le_bytes();
    output
        .write_all(&bytes[..I::WIDTH])
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn write_fragmented_reference_graph_u16(
    output: &mut impl Write,
    path: &Path,
    value: u16,
) -> Result<(), ReferenceBuildError> {
    output
        .write_all(&value.to_le_bytes())
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn read_fragmented_reference_graph_word<I: IndexWord>(
    input: &mut impl Read,
    path: &Path,
) -> Result<I, ReferenceBuildError> {
    let mut bytes = [0u8; 8];
    input
        .read_exact(&mut bytes[..I::WIDTH])
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    I::from_u64(u64::from_le_bytes(bytes)).ok_or(ReferenceBuildError::LengthOverflow)
}

fn read_fragmented_reference_graph_u16(
    input: &mut impl Read,
    path: &Path,
) -> Result<u16, ReferenceBuildError> {
    let mut bytes = [0u8; 2];
    input
        .read_exact(&mut bytes)
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(u16::from_le_bytes(bytes))
}

fn build_fragmented_reference_graph_worker<I: IndexWord>(
    text: &(impl DnaText + ?Sized),
    chunk_lengths: &[u64],
    mut position: u64,
    joined_len: u64,
    format: IndexFormat,
    alt_db: &AltDb<I>,
    haplotypes: &[Haplotype<I>],
    worker_id: usize,
    worker_count: usize,
    path: PathBuf,
) -> Result<FragmentedReferenceGraphWorker, ReferenceBuildError> {
    if chunk_lengths.is_empty() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let output = fs::File::create(&path).map_err(|source| ReferenceBuildError::Io {
        path: path.clone(),
        source,
    })?;
    let mut output = BufWriter::with_capacity(1 << 20, output);
    let mut haplotype_cursor = 0usize;
    let mut alt_cursor = 0usize;
    let mut previous_tail_nodes = Vec::<u64>::new();
    let mut multiple_head_nodes = false;
    let mut last_node = None;
    let mut num_nodes = 0u64;
    let mut num_edges = 0u64;
    let mut head_prefix_written = worker_id == 0;
    let invalid = graph_max_index_word::<I>(format)?;
    let invalid_u64 = invalid.into_u64();

    for &chunk_length in chunk_lengths {
        let end = position
            .checked_add(chunk_length)
            .ok_or(ReferenceBuildError::LengthOverflow)?;

        while haplotype_cursor < haplotypes.len()
            && haplotypes[haplotype_cursor].left.into_u64() < position
        {
            haplotype_cursor += 1;
        }
        let haplotype_start = haplotype_cursor;
        while haplotype_cursor < haplotypes.len() {
            if haplotypes[haplotype_cursor].right.into_u64() >= end {
                break;
            }
            haplotype_cursor += 1;
        }

        while alt_cursor < alt_db.alts.len() && alt_db.alts[alt_cursor].pos.into_u64() < position {
            alt_cursor += 1;
        }
        let alt_start = alt_cursor;
        while alt_cursor < alt_db.alts.len() && alt_db.alts[alt_cursor].pos.into_u64() < end {
            alt_cursor += 1;
        }

        let chunk = build_reference_graph_chunk(
            text,
            position,
            chunk_length,
            format,
            alt_db,
            &haplotypes[haplotype_start..haplotype_cursor],
            &alt_db.alts[alt_start..alt_cursor],
        )?;
        let chunk_last = usize::try_from(chunk.last_node.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let head_node = chunk
            .nodes
            .iter()
            .position(|node| node.label == b'Y')
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let tail_node = chunk_last;
        let head_off = position > 0;
        let tail_off = end < joined_len;
        let node_base = num_nodes;
        let original_edge_count = chunk.edges.len();
        let mut adjusted_edges = Vec::new();
        adjusted_edges
            .try_reserve_exact(original_edge_count)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;

        for edge in &chunk.edges {
            let local_from = edge.from.into_u64();
            let local_to = edge.to.into_u64();
            let from = if head_off && local_from == head_node as u64 {
                invalid_u64
            } else {
                node_base
                    .checked_add(local_from)
                    .and_then(|value| {
                        value.checked_sub(u64::from(head_off && local_from > head_node as u64))
                    })
                    .and_then(|value| {
                        value.checked_sub(u64::from(tail_off && local_from > tail_node as u64))
                    })
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            };
            let to = if tail_off && local_to == tail_node as u64 {
                invalid_u64
            } else {
                node_base
                    .checked_add(local_to)
                    .and_then(|value| {
                        value.checked_sub(u64::from(head_off && local_to > head_node as u64))
                    })
                    .and_then(|value| {
                        value.checked_sub(u64::from(tail_off && local_to > tail_node as u64))
                    })
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            };
            adjusted_edges.push(ReferenceGraphEdge {
                from: if from == invalid_u64 {
                    invalid
                } else {
                    graph_index_word::<I>(from, "fragmented reference-graph edge", format)?
                },
                to: if to == invalid_u64 {
                    invalid
                } else {
                    graph_index_word::<I>(to, "fragmented reference-graph edge", format)?
                },
            });
        }

        let mut spanning_edges = Vec::<ReferenceGraphEdge<I>>::new();
        let mut external_head_nodes = Vec::<u64>::new();
        let mut head_count = 0usize;
        if head_off {
            for edge in adjusted_edges.iter().take(original_edge_count) {
                if edge.from.into_u64() != invalid_u64 {
                    continue;
                }
                head_count += 1;
                if previous_tail_nodes.is_empty() {
                    external_head_nodes.push(edge.to.into_u64());
                } else {
                    for &previous_tail in &previous_tail_nodes {
                        spanning_edges.push(ReferenceGraphEdge {
                            from: graph_index_word::<I>(
                                previous_tail,
                                "fragmented reference-graph spanning edge",
                                format,
                            )?,
                            to: edge.to,
                        });
                    }
                }
            }
        }
        if head_count > 1 {
            multiple_head_nodes = true;
        }
        if !external_head_nodes.is_empty() {
            if head_prefix_written || worker_id == 0 {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            write_fragmented_reference_graph_word::<I>(
                &mut output,
                &path,
                graph_index_word::<I>(
                    external_head_nodes.len() as u64,
                    "fragmented reference-graph worker head count",
                    format,
                )?,
            )?;
            for head_node in external_head_nodes {
                write_fragmented_reference_graph_word::<I>(
                    &mut output,
                    &path,
                    graph_index_word::<I>(
                        head_node,
                        "fragmented reference-graph worker head",
                        format,
                    )?,
                )?;
            }
            head_prefix_written = true;
        }

        previous_tail_nodes.clear();
        if tail_off {
            for edge in adjusted_edges.iter().take(original_edge_count) {
                if edge.to.into_u64() == invalid_u64 {
                    previous_tail_nodes.push(edge.from.into_u64());
                }
            }
        }

        let chunk_node_count = chunk
            .nodes
            .len()
            .checked_sub(usize::from(head_off))
            .and_then(|count| count.checked_sub(usize::from(tail_off)))
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        write_fragmented_reference_graph_word::<I>(
            &mut output,
            &path,
            graph_index_word::<I>(
                chunk_node_count as u64,
                "fragmented reference-graph worker node count",
                format,
            )?,
        )?;
        for node in &chunk.nodes {
            if (head_off && node.label == b'Y') || (tail_off && node.label == b'Z') {
                continue;
            }
            write_fragmented_reference_graph_word::<I>(&mut output, &path, node.value)?;
            write_fragmented_reference_graph_u16(&mut output, &path, u16::from(node.label))?;
        }

        let chunk_edge_count = adjusted_edges
            .len()
            .checked_add(spanning_edges.len())
            .and_then(|count| count.checked_sub(if head_off { head_count } else { 0 }))
            .and_then(|count| {
                count.checked_sub(if tail_off {
                    previous_tail_nodes.len()
                } else {
                    0
                })
            })
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        write_fragmented_reference_graph_word::<I>(
            &mut output,
            &path,
            graph_index_word::<I>(
                chunk_edge_count as u64,
                "fragmented reference-graph worker edge count",
                format,
            )?,
        )?;
        let mut written_edges = 0usize;
        for edge in adjusted_edges.into_iter().chain(spanning_edges) {
            if (head_off && edge.from.into_u64() == invalid_u64)
                || (tail_off && edge.to.into_u64() == invalid_u64)
            {
                continue;
            }
            write_fragmented_reference_graph_word::<I>(&mut output, &path, edge.from)?;
            write_fragmented_reference_graph_word::<I>(&mut output, &path, edge.to)?;
            written_edges += 1;
        }
        if written_edges != chunk_edge_count {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }

        if !tail_off {
            let adjusted_last = node_base
                .checked_add(chunk_last as u64)
                .and_then(|value| value.checked_sub(u64::from(head_off)))
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            last_node = Some(adjusted_last);
        }
        num_nodes = num_nodes
            .checked_add(chunk_node_count as u64)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        num_edges = num_edges
            .checked_add(chunk_edge_count as u64)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        position = end;
    }

    if !head_prefix_written {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    if worker_count > 1 && worker_id + 1 < worker_count && !previous_tail_nodes.is_empty() {
        write_fragmented_reference_graph_word::<I>(
            &mut output,
            &path,
            graph_index_word::<I>(
                previous_tail_nodes.len() as u64,
                "fragmented reference-graph worker tail count",
                format,
            )?,
        )?;
        for tail_node in previous_tail_nodes {
            write_fragmented_reference_graph_word::<I>(
                &mut output,
                &path,
                graph_index_word::<I>(tail_node, "fragmented reference-graph worker tail", format)?,
            )?;
        }
    }
    output.flush().map_err(|source| ReferenceBuildError::Io {
        path: path.clone(),
        source,
    })?;

    Ok(FragmentedReferenceGraphWorker {
        path,
        num_nodes,
        num_edges,
        last_node,
        multiple_head_nodes,
    })
}

fn fragmented_reference_graph_chunk_lengths<I: IndexWord>(
    records: &[ReferenceBuildRecord],
    alt_db: &AltDb<I>,
    joined_len: u64,
) -> Result<Vec<u64>, ReferenceBuildError> {
    const CHUNK_SIZE: u64 = 1 << 20;
    let mut alt_ranges = Vec::<(u64, u64)>::new();
    for alt in &alt_db.alts {
        if alt.alt_type == AltType::Exon {
            continue;
        }
        let position = alt.pos.into_u64();
        let first = position.saturating_sub(129);
        let second = match alt.alt_type {
            AltType::SnpSingle => position
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?,
            AltType::SnpDeletion => position
                .checked_add(alt.len.into_u64())
                .ok_or(ReferenceBuildError::LengthOverflow)?,
            AltType::SnpInsertion => position,
            AltType::SpliceSite => alt
                .len
                .into_u64()
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?,
            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
        }
        .checked_add(128)
        .ok_or(ReferenceBuildError::LengthOverflow)?;
        if let Some(last) = alt_ranges.last_mut() {
            if last
                .1
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?
                >= first
            {
                if last.1 < second {
                    last.1 = second;
                }
                continue;
            }
        }
        alt_ranges.push((first, second));
    }

    let mut chunks = Vec::<u64>::new();
    let mut position = 0u64;
    let mut range_index = 0usize;
    for record in records {
        let length = record.len;
        if length == 0 {
            continue;
        }
        if length <= CHUNK_SIZE {
            chunks.push(length);
            position = position
                .checked_add(length)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            continue;
        }
        let chunk_count = length
            .checked_add(CHUNK_SIZE - 1)
            .ok_or(ReferenceBuildError::LengthOverflow)?
            / CHUNK_SIZE;
        let modified_chunk_size = length / chunk_count;
        let after = position
            .checked_add(length)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        while position < after {
            let mut target = position
                .checked_add(modified_chunk_size)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            if target < after {
                while range_index < alt_ranges.len() && target >= alt_ranges[range_index].0 {
                    range_index += 1;
                }
                let mut free_start = if range_index == 0 {
                    0
                } else {
                    alt_ranges[range_index - 1]
                        .1
                        .checked_add(1)
                        .ok_or(ReferenceBuildError::LengthOverflow)?
                };
                if free_start >= joined_len {
                    free_start = joined_len - 1;
                }
                if target < free_start {
                    target = free_start;
                }
                if target > after {
                    target = after;
                }
            } else {
                target = after;
            }
            if target <= position {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            chunks.push(target - position);
            position = target;
        }
    }
    if position != joined_len || chunks.is_empty() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    Ok(chunks)
}

fn build_reference_graph_chunk<I: IndexWord>(
    text: &(impl DnaText + ?Sized),
    start: u64,
    length: u64,
    format: IndexFormat,
    alt_db: &AltDb<I>,
    haplotypes: &[Haplotype<I>],
    splice_alts: &[Alt<I>],
) -> Result<ReferenceGraph<I>, ReferenceBuildError> {
    let joined_len = text.len() as u64;
    let end = start
        .checked_add(length)
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    if length == 0 || end > joined_len {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let mut nodes = Vec::<ReferenceGraphNode<I>>::new();
    let mut edges = Vec::<ReferenceGraphEdge<I>>::new();
    nodes.push(ReferenceGraphNode {
        label: b'Y',
        value: graph_index_word::<I>(0, "reference-graph head value", format)?,
    });
    for position in start..end {
        let position_usize =
            usize::try_from(position).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let base = text.base(position_usize);
        let label = *b"ACGT"
            .get(usize::from(base))
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        nodes.push(ReferenceGraphNode {
            label,
            value: graph_index_word::<I>(position, "reference-graph node value", format)?,
        });
        let to = nodes.len() - 1;
        edges.push(ReferenceGraphEdge {
            from: graph_index_word::<I>((to - 1) as u64, "reference-graph edge", format)?,
            to: graph_index_word::<I>(to as u64, "reference-graph edge", format)?,
        });
    }
    nodes.push(ReferenceGraphNode {
        label: b'Z',
        value: graph_index_word::<I>(joined_len, "reference-graph tail value", format)?,
    });
    let mut last_node = nodes.len() - 1;
    edges.push(ReferenceGraphEdge {
        from: graph_index_word::<I>((last_node - 1) as u64, "reference-graph edge", format)?,
        to: graph_index_word::<I>(last_node as u64, "reference-graph edge", format)?,
    });

    for haplotype in haplotypes {
        if haplotype.alts.is_empty() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let left = haplotype.left.into_u64();
        let right = haplotype.right.into_u64();
        if left > right || left < start || right >= end {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let mut alt_ids = Vec::new();
        alt_ids
            .try_reserve_exact(haplotype.alts.len())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for &alt_id in &haplotype.alts {
            let alt_id = usize::try_from(alt_id.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let alt = alt_db
                .alts
                .get(alt_id)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            if !alt.alt_type.is_snp() {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            alt_ids.push(alt_id);
        }
        if !reference_graph_haplotype_is_compatible(&alt_db.alts, &alt_ids)? {
            continue;
        }

        let mut previous = AltType::None;
        let mut alt_cursor = 0usize;
        let mut position = left;
        while position <= right {
            if previous == AltType::SnpInsertion {
                position = position
                    .checked_sub(1)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            }
            let alt = alt_ids.get(alt_cursor).map(|&alt_id| &alt_db.alts[alt_id]);
            if alt.is_some_and(|alt| alt.pos.into_u64() < position) {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            if let Some(alt) = alt.filter(|alt| alt.pos.into_u64() == position) {
                match alt.alt_type {
                    AltType::SnpSingle => {
                        if alt.len.into_u64() != 1 || alt.seq >= 4 {
                            return Err(ReferenceBuildError::InvalidRecordLayout);
                        }
                        let label = b"ACGT"[alt.seq as usize];
                        let position_usize = usize::try_from(position)
                            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                        if text.base(position_usize) == alt.seq as u8 {
                            return Err(ReferenceBuildError::InvalidRecordLayout);
                        }
                        nodes.push(ReferenceGraphNode {
                            label,
                            value: graph_index_word::<I>(
                                position,
                                "reference-graph SNP value",
                                format,
                            )?,
                        });
                        let new_node = nodes.len() - 1;
                        if previous != AltType::SnpDeletion {
                            let from = if position == left {
                                position
                                    .checked_sub(start)
                                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                            } else {
                                (new_node - 1) as u64
                            };
                            push_reference_graph_edge::<I>(
                                &mut edges,
                                from,
                                new_node as u64,
                                format,
                            )?;
                        }
                        if position == right {
                            push_reference_graph_edge::<I>(
                                &mut edges,
                                new_node as u64,
                                position
                                    .checked_sub(start)
                                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                                    .checked_add(2)
                                    .ok_or(ReferenceBuildError::LengthOverflow)?,
                                format,
                            )?;
                        }
                    }
                    AltType::SnpDeletion => {
                        let length = alt.len.into_u64();
                        if length == 0
                            || position
                                .checked_add(length)
                                .is_none_or(|end| end > joined_len)
                        {
                            return Err(ReferenceBuildError::InvalidRecordLayout);
                        }
                        let from = if position == left {
                            position
                                .checked_sub(start)
                                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                        } else {
                            (nodes.len() - 1) as u64
                        };
                        position = position
                            .checked_add(length - 1)
                            .ok_or(ReferenceBuildError::LengthOverflow)?;
                        if position > right {
                            return Err(ReferenceBuildError::InvalidRecordLayout);
                        }
                        let to = if position == right {
                            alt.pos
                                .into_u64()
                                .checked_sub(start)
                                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                                .checked_add(length)
                                .and_then(|value| value.checked_add(1))
                                .ok_or(ReferenceBuildError::LengthOverflow)?
                        } else {
                            nodes.len() as u64
                        };
                        push_reference_graph_edge::<I>(&mut edges, from, to, format)?;
                    }
                    AltType::SnpInsertion => {
                        let length = alt.len.into_u64();
                        if length == 0 || length > 32 {
                            return Err(ReferenceBuildError::InvalidRecordLayout);
                        }
                        for offset in 0..length {
                            let shift = (length - offset - 1) << 1;
                            let base = ((alt.seq >> shift) & 0x3) as usize;
                            nodes.push(ReferenceGraphNode {
                                label: b"ACGT"[base],
                                value: graph_max_index_word::<I>(format)?,
                            });
                            let new_node = nodes.len() - 1;
                            if previous == AltType::SnpDeletion && offset == 0 {
                                continue;
                            }
                            let from = if offset == 0 && position == left {
                                alt.pos
                                    .into_u64()
                                    .checked_sub(start)
                                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                            } else {
                                (new_node - 1) as u64
                            };
                            push_reference_graph_edge::<I>(
                                &mut edges,
                                from,
                                new_node as u64,
                                format,
                            )?;
                        }
                        if position == right {
                            push_reference_graph_edge::<I>(
                                &mut edges,
                                (nodes.len() - 1) as u64,
                                alt.pos
                                    .into_u64()
                                    .checked_sub(start)
                                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                                    .checked_add(1)
                                    .ok_or(ReferenceBuildError::LengthOverflow)?,
                                format,
                            )?;
                        }
                    }
                    _ => return Err(ReferenceBuildError::InvalidRecordLayout),
                }
                alt_cursor += 1;
                previous = alt.alt_type;
            } else {
                let position_usize = usize::try_from(position)
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                let label = b"ACGT"[usize::from(text.base(position_usize))];
                nodes.push(ReferenceGraphNode {
                    label,
                    value: graph_index_word::<I>(position, "reference-graph path value", format)?,
                });
                let new_node = nodes.len() - 1;
                if previous != AltType::SnpDeletion {
                    let from = if position == left && previous == AltType::None {
                        position
                            .checked_sub(start)
                            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                    } else {
                        (new_node - 1) as u64
                    };
                    push_reference_graph_edge::<I>(&mut edges, from, new_node as u64, format)?;
                }
                if position == right {
                    push_reference_graph_edge::<I>(
                        &mut edges,
                        new_node as u64,
                        position
                            .checked_sub(start)
                            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                            .checked_add(2)
                            .ok_or(ReferenceBuildError::LengthOverflow)?,
                        format,
                    )?;
                }
                previous = AltType::SnpSingle;
            }
            position = position
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
    }

    for alt in splice_alts {
        if alt.alt_type != AltType::SpliceSite || alt_flag_excluded(alt.seq) {
            continue;
        }
        let left = alt.pos.into_u64();
        let right = alt.len.into_u64();
        if left >= right || left < start || right >= end {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        push_reference_graph_edge::<I>(
            &mut edges,
            left.checked_sub(start)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
            right
                .checked_sub(start)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .checked_add(2)
                .ok_or(ReferenceBuildError::LengthOverflow)?,
            format,
        )?;
    }

    let pre_reverse_node_len = nodes.len();
    let pre_reverse_edge_len = edges.len();
    let reverse_determinized = !reference_graph_is_reverse_deterministic(&nodes, &mut edges)?;
    if reverse_determinized {
        reference_graph_reverse_determinize(&mut nodes, &mut edges, &mut last_node, format)?;
    }
    let initial_capacity = reference_graph_predicted_capacity(length)?;
    let pre_reverse_node_capacity =
        pristine_elist_capacity_after_pushes(initial_capacity, pre_reverse_node_len)?;
    let pre_reverse_edge_capacity =
        pristine_elist_capacity_after_pushes(initial_capacity, pre_reverse_edge_len)?;
    let nodes_allocated_capacity_len = if reverse_determinized {
        pre_reverse_node_capacity.max(nodes.len())
    } else {
        pre_reverse_node_capacity
    };
    let edges_allocated_capacity_len = if reverse_determinized {
        pre_reverse_edge_capacity.max(edges.len())
    } else {
        pre_reverse_edge_capacity
    };
    Ok(ReferenceGraph {
        nodes,
        edges,
        nodes_allocated_capacity_len,
        edges_allocated_capacity_len,
        last_node: graph_index_word::<I>(last_node as u64, "reference-graph tail", format)?,
    })
}

fn reference_graph_haplotype_is_compatible<I: IndexWord>(
    alts: &[Alt<I>],
    alt_ids: &[usize],
) -> Result<bool, ReferenceBuildError> {
    for pair in alt_ids.windows(2) {
        let left = alts
            .get(pair[0])
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let right = alts
            .get(pair[1])
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let left_pos = left.pos.into_u64();
        let right_pos = right.pos.into_u64();
        let incompatible = match left.alt_type {
            AltType::SnpInsertion => left_pos > right_pos,
            AltType::SnpDeletion => {
                let end = left_pos
                    .checked_add(left.len.into_u64())
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                if right.alt_type == AltType::SnpDeletion {
                    end >= right_pos
                } else {
                    end.checked_sub(1)
                        .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                        >= right_pos
                }
            }
            AltType::SnpSingle => left_pos >= right_pos,
            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
        };
        if incompatible {
            return Ok(false);
        }
    }
    Ok(true)
}

fn push_reference_graph_edge<I: IndexWord>(
    edges: &mut Vec<ReferenceGraphEdge<I>>,
    from: u64,
    to: u64,
    format: IndexFormat,
) -> Result<(), ReferenceBuildError> {
    edges.push(ReferenceGraphEdge {
        from: graph_index_word::<I>(from, "reference-graph edge", format)?,
        to: graph_index_word::<I>(to, "reference-graph edge", format)?,
    });
    Ok(())
}

fn reference_graph_is_reverse_deterministic<I: IndexWord>(
    nodes: &[ReferenceGraphNode<I>],
    edges: &mut [ReferenceGraphEdge<I>],
) -> Result<bool, ReferenceBuildError> {
    cpp_std_sort_reference_graph_edges_to(edges);
    let mut current_to = None;
    let mut seen = [false; 5];
    for edge in edges {
        let from = usize::try_from(edge.from.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let label = nodes
            .get(from)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .label;
        let base = match label {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            b'Y' => 4,
            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
        };
        let to = edge.to.into_u64();
        if current_to != Some(to) {
            current_to = Some(to);
            seen = [false; 5];
        } else if seen[base] {
            return Ok(false);
        }
        seen[base] = true;
    }
    Ok(true)
}

#[derive(Debug, Clone)]
struct ReferenceGraphCompositeNode<I> {
    nodes: Vec<usize>,
    id: usize,
    label: u8,
    value: I,
}

#[derive(Debug, Copy, Clone)]
struct ReferenceGraphCompositeEdge {
    from: usize,
    to: usize,
}

fn reference_graph_reverse_determinize<I: IndexWord>(
    nodes: &mut Vec<ReferenceGraphNode<I>>,
    edges: &mut Vec<ReferenceGraphEdge<I>>,
    last_node: &mut usize,
    format: IndexFormat,
) -> Result<(), ReferenceBuildError> {
    let tail = *nodes
        .get(*last_node)
        .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
    let mut composite_nodes = vec![ReferenceGraphCompositeNode {
        nodes: vec![*last_node],
        id: 0,
        label: tail.label,
        value: tail.value,
    }];
    let mut composite_node_map = BTreeMap::<Vec<usize>, usize>::new();
    composite_node_map.insert(vec![*last_node], 0);
    let mut active = VecDeque::from([0usize]);
    let mut composite_edges = Vec::<ReferenceGraphCompositeEdge>::new();
    cpp_std_sort_reference_graph_edges_to(edges);

    let mut first_node = 0usize;
    let max_value = graph_max_index_word::<I>(format)?;
    while let Some(composite_node_id) = active.pop_front() {
        let node_ids = composite_nodes
            .get(composite_node_id)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .nodes
            .clone();
        let mut predecessors = Vec::<usize>::new();
        for node_id in node_ids {
            let node_id_u64 = node_id as u64;
            let begin = edges.partition_point(|edge| edge.to.into_u64() < node_id_u64);
            let end = edges.partition_point(|edge| edge.to.into_u64() <= node_id_u64);
            for edge in &edges[begin..end] {
                predecessors.push(
                    usize::try_from(edge.from.into_u64())
                        .map_err(|_| ReferenceBuildError::AllocationOverflow)?,
                );
            }
        }

        if predecessors.len() >= 2 {
            predecessors.sort_unstable();
            predecessors.dedup();
            predecessors
                .sort_by_key(|&node_id| nodes.get(node_id).map(|node| node.label).unwrap_or(0));
        }

        let mut cursor = 0usize;
        while cursor < predecessors.len() {
            let node_id = predecessors[cursor];
            let node = *nodes
                .get(node_id)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            cursor += 1;
            let mut composite = ReferenceGraphCompositeNode {
                nodes: vec![node_id],
                id: 0,
                label: node.label,
                value: node.value,
            };
            if node.label == b'Y' && first_node == 0 {
                first_node = composite_nodes.len();
            }

            while cursor < predecessors.len() {
                let next_node_id = predecessors[cursor];
                let next_node = *nodes
                    .get(next_node_id)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                if next_node.label != node.label {
                    break;
                }
                composite.nodes.push(next_node_id);
                if next_node.value != max_value {
                    if composite.value == max_value {
                        composite.value = next_node.value;
                    } else if next_node.value.into_u64() > composite.value.into_u64() {
                        composite.value = next_node.value;
                    }
                }
                cursor += 1;
            }

            let predecessor_composite_id =
                if let Some(&existing) = composite_node_map.get(&composite.nodes) {
                    existing
                } else {
                    let new_id = composite_nodes.len();
                    composite_node_map.insert(composite.nodes.clone(), new_id);
                    composite_nodes.push(composite);
                    active.push_back(new_id);
                    new_id
                };
            composite_edges.push(ReferenceGraphCompositeEdge {
                from: predecessor_composite_id,
                to: composite_node_id,
            });
            composite_nodes
                .get_mut(composite_node_id)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .id += 1;
        }
    }

    for edge in &mut composite_edges {
        std::mem::swap(&mut edge.from, &mut edge.to);
    }
    cpp_std_sort_by(&mut composite_edges, |left, right| left.from < right.from);
    active.push_back(0);
    while let Some(composite_node_id) = active.pop_front() {
        let value = composite_nodes
            .get(composite_node_id)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .value
            .into_u64();
        let begin = composite_edges.partition_point(|edge| edge.from < composite_node_id);
        let end = composite_edges.partition_point(|edge| edge.from <= composite_node_id);
        for edge in &composite_edges[begin..end] {
            let predecessor = composite_nodes
                .get(edge.to)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            if predecessor
                .value
                .into_u64()
                .checked_add(1)
                .is_some_and(|next| value == next)
            {
                active.push_back(edge.to);
                break;
            }
        }
    }
    for edge in &mut composite_edges {
        std::mem::swap(&mut edge.from, &mut edge.to);
    }

    if first_node == 0 || first_node >= composite_nodes.len() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    nodes.clear();
    composite_nodes[first_node].id = 0;
    nodes.push(ReferenceGraphNode {
        label: composite_nodes[first_node].label,
        value: composite_nodes[first_node].value,
    });
    *last_node = 0;
    active.push_back(first_node);
    cpp_std_sort_by(&mut composite_edges, |left, right| left.from < right.from);
    while let Some(composite_node_id) = active.pop_front() {
        let begin = composite_edges.partition_point(|edge| edge.from < composite_node_id);
        let end = composite_edges.partition_point(|edge| edge.from <= composite_node_id);
        for edge in &composite_edges[begin..end] {
            let successor = composite_nodes
                .get_mut(edge.to)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            if successor.id == 0 {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            successor.id -= 1;
            if successor.id == 0 {
                active.push_back(edge.to);
                successor.id = nodes.len();
                nodes.push(ReferenceGraphNode {
                    label: successor.label,
                    value: successor.value,
                });
                if successor.label == b'Z' {
                    if *last_node != 0 || nodes.len() <= 1 {
                        return Err(ReferenceBuildError::InvalidRecordLayout);
                    }
                    *last_node = nodes.len() - 1;
                }
            }
        }
    }
    if *last_node == 0 || nodes.len() != composite_nodes.len() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }

    edges.clear();
    edges
        .try_reserve_exact(composite_edges.len())
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    for edge in composite_edges {
        let from = composite_nodes
            .get(edge.from)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .id as u64;
        let to = composite_nodes
            .get(edge.to)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .id as u64;
        push_reference_graph_edge::<I>(edges, from, to, format)?;
    }
    cpp_std_sort_by(edges, |left, right| {
        left.from.into_u64() < right.from.into_u64()
    });
    Ok(())
}

type WorkingPathNode<I> = ReferencePathGraphNode<I>;
type WorkingPathEdge<I> = ReferencePathGraphEdge<I>;

struct WorkingPathGraph<I> {
    from_table: Vec<WorkingPathNode<I>>,
    past_nodes: Vec<WorkingPathNode<I>>,
    nodes: Vec<WorkingPathNode<I>>,
    edges: Vec<WorkingPathEdge<I>>,
    from_table_was_allocated: bool,
    ranks: u64,
    max_from: u64,
    temp_nodes: u64,
    generation: u64,
    sorted: bool,
    max_num_nodes: u64,
    thread_count: usize,
    word_max: u64,
    format: IndexFormat,
}

impl<I: IndexWord + Default + Ord + Send + Sync> WorkingPathGraph<I> {
    fn new(
        base: &ReferenceGraph<I>,
        max_num_nodes: u64,
        format: IndexFormat,
        thread_count: usize,
    ) -> Result<Self, ReferenceBuildError> {
        if thread_count == 0 {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let word_max = match I::WIDTH {
            4 => u64::from(u32::MAX),
            8 => u64::MAX,
            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
        };
        let mut graph = Self {
            from_table: Vec::new(),
            past_nodes: Vec::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            from_table_was_allocated: false,
            ranks: 0,
            max_from: 0,
            temp_nodes: 0,
            generation: 0,
            sorted: false,
            max_num_nodes,
            thread_count,
            word_max,
            format,
        };
        graph.make_from_ref(base)?;
        graph.diagnostic("after make_from_ref");
        graph.generation_one()?;
        graph.diagnostic("after generation_one");
        while graph.generation < 3 {
            graph.early_generation()?;
            graph.diagnostic("after early_generation");
        }
        graph.first_prune_generation()?;
        graph.diagnostic("after first_prune_generation");
        while !graph.sorted {
            graph.late_generation()?;
            graph.diagnostic("after late_generation");
        }
        let mut sorted = std::mem::take(&mut graph.nodes);
        parallel_radix_sort_copy_by(
            &graph.past_nodes,
            &mut sorted,
            |node| node.from.into_u64(),
            |left, right| left.from < right.from,
            graph.max_from,
            graph.thread_count,
        )?;
        graph.nodes = sorted;
        // Pinned `PathGraph` nullifies both transient owners after the final
        // from-sort; unlike `clear`, assignment releases their allocations.
        graph.past_nodes = Vec::new();
        graph.from_table = Vec::new();
        Ok(graph)
    }

    fn diagnostic(&self, stage: &str) {
        if std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some() {
            eprintln!(
                "path-graph {stage} generation={} nodes={}/{} past={}/{} from={}/{} edges={}/{} ranks={} temp_nodes={} sorted={}",
                self.generation,
                self.nodes.len(),
                self.nodes.capacity(),
                self.past_nodes.len(),
                self.past_nodes.capacity(),
                self.from_table.len(),
                self.from_table.capacity(),
                self.edges.len(),
                self.edges.capacity(),
                self.ranks,
                self.temp_nodes,
                self.sorted
            );
        }
    }

    fn make_from_ref(&mut self, base: &ReferenceGraph<I>) -> Result<(), ReferenceBuildError> {
        self.temp_nodes = (base.edges.len() as u64)
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        self.nodes
            .try_reserve_exact(
                base.edges
                    .len()
                    .checked_add(2)
                    .ok_or(ReferenceBuildError::AllocationOverflow)?,
            )
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for edge in &base.edges {
            let from = edge.from.into_u64();
            let to = edge.to.into_u64();
            let from_index =
                usize::try_from(from).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let label = base
                .nodes
                .get(from_index)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .label;
            let key = match label {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                b'Y' => 4,
                _ => return Err(ReferenceBuildError::InvalidRecordLayout),
            };
            self.max_from = self.max_from.max(from);
            self.nodes.push(WorkingPathNode {
                from: self.word(from)?,
                to: self.word(to)?,
                key: (self.word(key)?, I::default()),
            });
        }
        let last_node = base.last_node.into_u64();
        let last_index =
            usize::try_from(last_node).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        if base
            .nodes
            .get(last_index)
            .is_none_or(|node| node.label != b'Z')
        {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        self.max_from = self.max_from.max(last_node);
        self.nodes.push(WorkingPathNode {
            from: self.word(last_node)?,
            to: self.word(last_node)?,
            key: (self.word(5)?, I::default()),
        });
        Ok(())
    }

    fn generation_one(&mut self) -> Result<(), ReferenceBuildError> {
        self.generation += 1;
        for index in 0..self.nodes.len() {
            let from = self.usize(self.nodes[index].from)?;
            let counter = self
                .nodes
                .get_mut(from)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            counter.key.1 = I::from_u64(counter.key.1.into_u64().wrapping_add(1) & self.word_max)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        let required = usize::try_from(
            self.max_from
                .checked_add(2)
                .ok_or(ReferenceBuildError::LengthOverflow)?,
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        if required > self.nodes.len() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let mut total = self.nodes[0].key.1.into_u64();
        self.nodes[0].key.1 = I::default();
        for index in 1..required {
            let current = self.nodes[index].key.1.into_u64();
            total = self.wrap(total.wrapping_add(current));
            self.nodes[index].key.1 = self.word(self.wrap(total.wrapping_sub(current)))?;
        }
        self.past_nodes = Vec::with_capacity(
            self.nodes
                .len()
                .checked_add(1)
                .ok_or(ReferenceBuildError::AllocationOverflow)?,
        );
        self.past_nodes
            .resize(self.nodes.len(), WorkingPathNode::default());
        for index in 0..self.nodes.len() {
            let node = self.nodes[index];
            let from = self.usize(node.from)?;
            let destination = self.usize(self.nodes[from].key.1)?;
            *self
                .past_nodes
                .get_mut(destination)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)? = node;
            self.nodes[from].key.1 =
                self.word(self.wrap(self.nodes[from].key.1.into_u64().wrapping_add(1)))?;
        }
        for index in (1..=usize::try_from(self.max_from + 1)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?)
            .rev()
        {
            self.past_nodes[index].key.1 = self.nodes[index - 1].key.1;
        }
        self.past_nodes[0].key.1 = I::default();
        self.create_new_nodes()?;
        std::mem::swap(&mut self.past_nodes, &mut self.nodes);
        Ok(())
    }

    fn early_generation(&mut self) -> Result<(), ReferenceBuildError> {
        self.generation += 1;
        self.build_embedded_from_index()?;
        self.create_new_nodes()?;
        std::mem::swap(&mut self.past_nodes, &mut self.nodes);
        Ok(())
    }

    fn first_prune_generation(&mut self) -> Result<(), ReferenceBuildError> {
        self.generation += 1;
        self.build_embedded_from_index()?;
        self.create_new_nodes()?;
        let mut sorted = std::mem::take(&mut self.past_nodes);
        parallel_radix_sort_copy_by(
            &self.nodes,
            &mut sorted,
            |node| node.key.0.into_u64(),
            |left, right| left.key < right.key,
            11_983_725,
            self.thread_count,
        )?;
        std::mem::swap(&mut self.nodes, &mut sorted);
        self.past_nodes = sorted;
        self.merge_update_rank()?;
        std::mem::swap(&mut self.past_nodes, &mut self.nodes);
        Ok(())
    }

    fn late_generation(&mut self) -> Result<(), ReferenceBuildError> {
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if self.past_nodes.len() as u64 == self.ranks {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        self.from_table_was_allocated = true;
        self.diagnostic("before late from_table clone");
        let from_table_capacity = self
            .past_nodes
            .len()
            .checked_add(1)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        if self.from_table.capacity() < from_table_capacity {
            // `Vec::clone_from` otherwise uses geometric growth. Release the
            // undersized prior generation first and restore EList's exact
            // source-sized assignment capacity.
            self.from_table = Vec::new();
            self.from_table
                .try_reserve_exact(from_table_capacity)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        }
        self.diagnostic("before late from_table sort");
        parallel_radix_sort_copy_by(
            &self.past_nodes,
            &mut self.from_table,
            |node| node.from.into_u64(),
            |left, right| left.from < right.from,
            self.max_from,
            self.thread_count,
        )?;
        self.diagnostic("after late from_table sort");
        let original_len = self.from_table.len();
        for index in 0..original_len {
            let slot = usize::try_from(
                self.from_table[index]
                    .from
                    .into_u64()
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?,
            )
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            if slot >= self.from_table.len() {
                self.from_table.resize(slot + 1, WorkingPathNode::default());
            }
            self.from_table[slot].key.1 = self.word((index + 1) as u64)?;
        }
        self.create_new_nodes()?;
        self.diagnostic("after late create_new_nodes");
        self.merge_update_rank()?;
        self.diagnostic("after late merge_update_rank");
        self.from_table.truncate(original_len);
        if self.ranks >= self.max_num_nodes {
            return Err(ReferenceBuildError::PathGraphExplosion);
        }
        std::mem::swap(&mut self.past_nodes, &mut self.nodes);
        Ok(())
    }

    fn build_embedded_from_index(&mut self) -> Result<(), ReferenceBuildError> {
        for index in 0..self.past_nodes.len() {
            let slot = usize::try_from(
                self.past_nodes[index]
                    .from
                    .into_u64()
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?,
            )
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            self.past_nodes
                .get_mut(slot)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1 = self.word((index + 1) as u64)?;
        }
        Ok(())
    }

    fn create_new_nodes(&mut self) -> Result<(), ReferenceBuildError> {
        if self.thread_count > 1 {
            return self.create_new_nodes_parallel();
        }
        let mut count = 0u64;
        for node in &self.past_nodes {
            let add = if self.generation > 4 && node.to.into_u64() == self.word_max {
                1
            } else {
                let table = if self.generation > 4 {
                    &self.from_table
                } else {
                    &self.past_nodes
                };
                let to = self.usize(node.to)?;
                let begin = table
                    .get(to)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                    .key
                    .1;
                let end = table
                    .get(to + 1)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                    .key
                    .1;
                end.into_u64()
                    .checked_sub(begin.into_u64())
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            };
            count = count
                .checked_add(add)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        if count > self.word_max {
            return Err(ReferenceBuildError::IndexWordOverflow {
                field: "path-graph temporary node count",
                value: count,
                format: self.format,
            });
        }
        self.temp_nodes = count;
        let capacity =
            usize::try_from(count).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let allocation_capacity = capacity
            .checked_add(1)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let mut next = std::mem::take(&mut self.nodes);
        next.clear();
        if std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some() {
            eprintln!(
                "path-graph create_new_nodes generation={} count={} requested_capacity={} spare_capacity={} past_len={} from_len={}",
                self.generation,
                count,
                allocation_capacity,
                next.capacity(),
                self.past_nodes.len(),
                self.from_table.len()
            );
        }
        if next.capacity() < allocation_capacity {
            // Release an undersized generation buffer before allocating its
            // replacement; `EList` does not retain both capacities here.
            next = Vec::new();
            if std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some() {
                eprintln!(
                    "path-graph create_new_nodes allocate generation={} capacity={}",
                    self.generation, allocation_capacity
                );
            }
            next.try_reserve_exact(allocation_capacity)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        }
        for node in &self.past_nodes {
            if self.generation > 4 && node.to.into_u64() == self.word_max {
                next.push(*node);
                continue;
            }
            let table = if self.generation > 4 {
                &self.from_table
            } else {
                &self.past_nodes
            };
            let to = self.usize(node.to)?;
            let begin = self.usize(table[to].key.1)?;
            let end = self.usize(table[to + 1].key.1)?;
            for joined in &table[begin..end] {
                let key = if self.generation > 4 || self.generation == 4 {
                    (node.key.0, joined.key.0)
                } else {
                    let shift = 3u32
                        .checked_mul(
                            1u32.checked_shl((self.generation - 1) as u32)
                                .ok_or(ReferenceBuildError::LengthOverflow)?,
                        )
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                    let combined = self.wrap(
                        node.key
                            .0
                            .into_u64()
                            .wrapping_shl(shift)
                            .wrapping_add(joined.key.0.into_u64()),
                    );
                    (self.word(combined)?, I::default())
                };
                next.push(WorkingPathNode {
                    from: node.from,
                    to: joined.to,
                    key,
                });
            }
        }
        if next.len() != capacity {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        self.nodes = next;
        Ok(())
    }

    fn create_new_nodes_parallel(&mut self) -> Result<(), ReferenceBuildError> {
        let generation = self.generation;
        let word_max = self.word_max;
        let past_nodes = self.past_nodes.as_slice();
        let ranges = path_graph_worker_ranges(past_nodes.len(), self.thread_count);
        let table = if generation > 4 {
            self.from_table.as_slice()
        } else {
            past_nodes
        };
        let counts = thread::scope(|scope| {
            let mut workers = Vec::with_capacity(ranges.len());
            for &(start, end) in &ranges {
                let nodes = &past_nodes[start..end];
                workers.push(
                    scope.spawn(move || count_new_path_nodes(nodes, table, generation, word_max)),
                );
            }
            let mut counts = Vec::with_capacity(workers.len());
            for worker in workers {
                counts.push(
                    worker
                        .join()
                        .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??,
                );
            }
            Ok::<_, ReferenceBuildError>(counts)
        })?;
        let capacity = counts.iter().try_fold(0usize, |total, &count| {
            total
                .checked_add(count)
                .ok_or(ReferenceBuildError::LengthOverflow)
        })?;
        if capacity as u64 > self.word_max {
            return Err(ReferenceBuildError::IndexWordOverflow {
                field: "path-graph temporary node count",
                value: capacity as u64,
                format: self.format,
            });
        }
        self.temp_nodes = capacity as u64;
        let allocation_capacity = capacity
            .checked_add(1)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let mut next = std::mem::take(&mut self.nodes);
        next.clear();
        if next.capacity() < allocation_capacity {
            next = Vec::new();
            next.try_reserve_exact(allocation_capacity)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        }
        next.resize(capacity, WorkingPathNode::default());
        thread::scope(|scope| {
            let mut workers = Vec::with_capacity(ranges.len());
            let mut output = next.as_mut_slice();
            for (&(start, end), &count) in ranges.iter().zip(&counts) {
                let (worker_output, remaining) = output.split_at_mut(count);
                output = remaining;
                let nodes = &past_nodes[start..end];
                workers.push(scope.spawn(move || {
                    make_new_path_nodes(nodes, table, generation, word_max, worker_output)
                }));
            }
            for worker in workers {
                worker
                    .join()
                    .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??;
            }
            Ok::<_, ReferenceBuildError>(())
        })?;
        self.nodes = next;
        Ok(())
    }

    fn merge_update_rank(&mut self) -> Result<(), ReferenceBuildError> {
        if self.nodes.is_empty() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        if self.generation == 4 {
            let selected_capacity = self
                .nodes
                .len()
                .checked_add(1)
                .ok_or(ReferenceBuildError::AllocationOverflow)?;
            let mut selected = std::mem::take(&mut self.past_nodes);
            selected.clear();
            if selected.capacity() < selected_capacity {
                selected = Vec::new();
                selected
                    .try_reserve_exact(selected_capacity)
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            }
            let mut range = (0usize, 0usize);
            loop {
                range = self.next_maximal_set(range);
                if range.0 >= range.1 {
                    break;
                }
                selected.push(self.nodes[range.0]);
            }
            std::mem::swap(&mut self.nodes, &mut selected);
            self.past_nodes = selected;

            let mut candidate = Some(0usize);
            let mut key = self.nodes[0].key;
            self.ranks = 1;
            for index in 1..self.nodes.len() {
                if self.nodes[index].key != key {
                    if let Some(candidate) = candidate {
                        self.nodes[candidate].to = self.word(self.word_max)?;
                    }
                    candidate = Some(index);
                    key = self.nodes[index].key;
                    self.ranks += 1;
                } else {
                    candidate = None;
                }
            }
            if let Some(candidate) = candidate {
                self.nodes[candidate].to = self.word(self.word_max)?;
            }
            self.ranks = 0;
            key = self.nodes[0].key;
            for node in &mut self.nodes {
                if node.key != key {
                    key = node.key;
                    self.ranks += 1;
                }
                node.key = (
                    I::from_u64(self.ranks).ok_or(ReferenceBuildError::LengthOverflow)?,
                    I::default(),
                );
            }
            self.ranks += 1;
        } else {
            self.merge_update_rank_late()?;
        }
        if self.ranks == self.nodes.len() as u64 {
            self.sorted = true;
        }
        Ok(())
    }

    fn merge_update_rank_late(&mut self) -> Result<(), ReferenceBuildError> {
        let output_capacity = self.nodes.len();
        let allocation_capacity = output_capacity
            .checked_add(1)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let mut output = std::mem::take(&mut self.past_nodes);
        output.clear();
        if std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some() {
            eprintln!(
                "path-graph merge_late generation={} output_capacity={} requested_capacity={} input_len={} input_capacity={}",
                self.generation,
                output.capacity(),
                allocation_capacity,
                self.nodes.len(),
                self.nodes.capacity()
            );
        }
        if output.capacity() < allocation_capacity {
            output = Vec::new();
            if std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some() {
                eprintln!(
                    "path-graph merge_late allocate generation={} capacity={}",
                    self.generation, allocation_capacity
                );
            }
            output
                .try_reserve_exact(allocation_capacity)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        }
        let mut block_start = 0usize;
        self.ranks = 0;
        while block_start < self.nodes.len() {
            let block_key = self.nodes[block_start].key.0;
            let mut block_end = block_start + 1;
            while block_end < self.nodes.len() && self.nodes[block_end].key.0 == block_key {
                block_end += 1;
            }
            if block_end - block_start == 1 {
                let mut node = self.nodes[block_start];
                node.key.0 = self.word(self.ranks)?;
                self.ranks += 1;
                output.push(node);
            } else {
                cpp_std_sort_by(&mut self.nodes[block_start..block_end], |left, right| {
                    left.key.1 < right.key.1
                });
                let mut group_start = block_start;
                while group_start < block_end {
                    let mut group_end = group_start + 1;
                    while group_end < block_end
                        && self.nodes[group_end].key == self.nodes[group_start].key
                    {
                        group_end += 1;
                    }
                    let merge = self.nodes[group_start..group_end]
                        .iter()
                        .all(|node| node.from == self.nodes[group_start].from);
                    if !merge {
                        for mut node in self.nodes[group_start..group_end].iter().copied() {
                            node.key.0 = self.word(self.ranks)?;
                            output.push(node);
                        }
                        self.ranks += 1;
                    } else if output.last().is_none_or(|previous| {
                        previous.to.into_u64() != self.word_max
                            || previous.from != self.nodes[group_start].from
                    }) {
                        let mut node = self.nodes[group_start];
                        node.to = self.word(self.word_max)?;
                        node.key.0 = self.word(self.ranks)?;
                        self.ranks += 1;
                        output.push(node);
                    }
                    group_start = group_end;
                }

                if block_end == self.nodes.len() {
                    break;
                }
                if block_end + 1 == self.nodes.len() {
                    if output.last().is_some_and(|previous| {
                        previous.to.into_u64() == self.word_max
                            && self.nodes[block_end].from == previous.from
                    }) {
                        break;
                    }
                } else if self.nodes[block_end].key.0 != self.nodes[block_end + 1].key.0
                    && output.last().is_some_and(|previous| {
                        previous.to.into_u64() == self.word_max
                            && self.nodes[block_end].from == previous.from
                    })
                {
                    block_end += 1;
                }
            }
            block_start = block_end;
        }
        std::mem::swap(&mut self.nodes, &mut output);
        self.past_nodes = output;
        Ok(())
    }

    fn next_maximal_set(&self, range: (usize, usize)) -> (usize, usize) {
        if range.1 >= self.nodes.len() {
            return (0, 0);
        }
        let first = range.1;
        let mut second = first + 1;
        if first > 0 && self.nodes[first - 1].key == self.nodes[first].key {
            return (first, second);
        }
        for index in second..self.nodes.len() {
            if self.nodes[index - 1].key != self.nodes[index].key {
                second = index;
            }
            if self.nodes[index].from != self.nodes[first].from {
                return (first, second);
            }
        }
        (first, self.nodes.len())
    }

    fn generate_edges(&mut self, base: &mut ReferenceGraph<I>) -> Result<(), ReferenceBuildError> {
        if !self.sorted {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let diagnostics = std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some();
        if diagnostics {
            eprintln!(
                "path-graph generate_edges start nodes_len={} nodes_capacity={} base_nodes={} base_edges={} max_from={}",
                self.nodes.len(),
                self.nodes.capacity(),
                base.nodes.len(),
                base.edges.len(),
                self.max_from
            );
        }
        for node in &mut self.nodes {
            let from = usize::try_from(node.from.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            node.to = base
                .nodes
                .get(from)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .value;
        }
        let node_size = self.nodes.len();
        let mut reported_resize = false;
        for index in 0..node_size {
            let slot = usize::try_from(
                self.nodes[index]
                    .from
                    .into_u64()
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?,
            )
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            if slot >= self.nodes.len() {
                if diagnostics && !reported_resize {
                    eprintln!(
                        "path-graph generate_edges resize slot={} len={} capacity={}",
                        slot,
                        self.nodes.len(),
                        self.nodes.capacity()
                    );
                    reported_resize = true;
                }
                self.nodes.resize(slot + 1, WorkingPathNode::default());
            }
            self.nodes[slot].key.1 = self.word((index + 1) as u64)?;
        }

        let (edges, cursors) =
            make_path_edges(&base.edges, &base.nodes, &self.nodes, self.thread_count)?;
        if diagnostics {
            eprintln!(
                "path-graph generate_edges allocate edges total={} edge_size={} nodes_len={} nodes_capacity={}",
                edges.len(),
                std::mem::size_of::<WorkingPathEdge<I>>(),
                self.nodes.len(),
                self.nodes.capacity()
            );
        }
        self.edges = edges;
        // Pinned PathGraph::generateEdges nullifies the parent RefGraph as
        // soon as the path edges have been materialized.  Restore that
        // lifetime boundary before allocating the radix-copy workspaces.
        base.nodes = Vec::new();
        base.edges = Vec::new();
        self.nodes.truncate(node_size);

        let mut temp_edges = vec![WorkingPathEdge::default(); self.edges.len()];
        let mut segment_start = 0usize;
        for (segment, &segment_end) in cursors.iter().enumerate() {
            if segment_end > segment_start {
                if segment < 4 {
                    parallel_radix_sort_copy_into_by(
                        &self.edges[segment_start..segment_end],
                        &mut temp_edges[segment_start..segment_end],
                        |edge| edge.to.into_u64(),
                        |left, right| left.to < right.to,
                        self.nodes.len() as u64,
                        self.thread_count,
                    )?;
                } else {
                    temp_edges[segment_start..segment_end]
                        .copy_from_slice(&self.edges[segment_start..segment_end]);
                    cpp_std_sort_by(
                        &mut temp_edges[segment_start..segment_end],
                        |left, right| {
                            left.label < right.label
                                || (left.label == right.label && left.to < right.to)
                        },
                    );
                }
            }
            segment_start = segment_end;
        }
        std::mem::swap(&mut self.edges, &mut temp_edges);

        parallel_radix_sort_copy_by(
            &self.nodes,
            &mut self.past_nodes,
            |node| node.key.0.into_u64(),
            |left, right| left.key < right.key,
            self.ranks,
            self.thread_count,
        )?;
        std::mem::swap(&mut self.nodes, &mut self.past_nodes);
        self.past_nodes = Vec::new();

        let mut node_index = 0usize;
        if self.nodes.is_empty() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        self.nodes[0].key.0 = I::default();
        for edge in &mut self.edges {
            while node_index < self.nodes.len() && edge.from != self.nodes[node_index].from {
                node_index += 1;
                if let Some(node) = self.nodes.get_mut(node_index) {
                    node.key.0 = I::default();
                }
            }
            let node = self
                .nodes
                .get_mut(node_index)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            edge.from =
                I::from_u64(node_index as u64).ok_or(ReferenceBuildError::LengthOverflow)?;
            node.key.0 = I::from_u64(
                node.key
                    .0
                    .into_u64()
                    .checked_add(1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?,
            )
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        }

        if self.nodes.len() <= 2 {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let mut last = *self
            .nodes
            .last()
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let replacement = self.nodes.len() - 2;
        last.key.0 = self.nodes[replacement].key.0;
        self.nodes[replacement] = last;
        self.nodes.pop();
        for edge in &mut self.edges {
            if edge.label == b'Y' {
                edge.label = b'Z';
            } else if edge.to.into_u64() >= self.nodes.len() as u64 {
                if edge.to.into_u64() != self.nodes.len() as u64 {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                edge.to = I::from_u64(edge.to.into_u64() - 1)
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
            }
        }
        parallel_radix_sort_copy_into_by(
            &self.edges,
            &mut temp_edges,
            |edge| edge.to.into_u64(),
            |left, right| (left.to, left.from) < (right.to, right.from),
            self.nodes.len() as u64,
            self.thread_count,
        )?;
        std::mem::swap(&mut self.edges, &mut temp_edges);
        for (index, edge) in self.edges.iter().enumerate() {
            let to = usize::try_from(edge.to.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            self.nodes
                .get_mut(to)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1 = I::from_u64((index + 1) as u64).ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        Ok(())
    }

    fn wrap(&self, value: u64) -> u64 {
        value & self.word_max
    }

    fn word(&self, value: u64) -> Result<I, ReferenceBuildError> {
        I::from_u64(value).ok_or(ReferenceBuildError::LengthOverflow)
    }

    fn usize(&self, value: I) -> Result<usize, ReferenceBuildError> {
        usize::try_from(value.into_u64()).map_err(|_| ReferenceBuildError::AllocationOverflow)
    }
}

fn count_path_edges<I: IndexWord>(
    edges: &[ReferenceGraphEdge<I>],
    reference_nodes: &[ReferenceGraphNode<I>],
    path_nodes: &[WorkingPathNode<I>],
) -> Result<[usize; 6], ReferenceBuildError> {
    let mut counts = [0usize; 6];
    for edge in edges {
        let from = usize::try_from(edge.from.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let label_index = path_graph_label_index(
            reference_nodes
                .get(from)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .label,
        )?;
        let to = usize::try_from(edge.to.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let begin = path_nodes
            .get(to)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .key
            .1
            .into_u64();
        let end = path_nodes
            .get(to + 1)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .key
            .1
            .into_u64();
        let add = usize::try_from(
            end.checked_sub(begin)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        counts[label_index] = counts[label_index]
            .checked_add(add)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    Ok(counts)
}

fn fill_path_edges<I: IndexWord>(
    edges: &[ReferenceGraphEdge<I>],
    reference_nodes: &[ReferenceGraphNode<I>],
    path_nodes: &[WorkingPathNode<I>],
    mut outputs: Vec<&mut [WorkingPathEdge<I>]>,
) -> Result<(), ReferenceBuildError> {
    if outputs.len() != 6 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let mut cursors = [0usize; 6];
    for edge in edges {
        let graph_from = edge.from;
        let from = usize::try_from(graph_from.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let label = reference_nodes
            .get(from)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .label;
        let label_index = path_graph_label_index(label)?;
        let to = usize::try_from(edge.to.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let begin = usize::try_from(
            path_nodes
                .get(to)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64(),
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let end = usize::try_from(
            path_nodes
                .get(to + 1)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64(),
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for node in path_nodes
            .get(begin..end)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
        {
            let cursor = cursors[label_index];
            *outputs[label_index]
                .get_mut(cursor)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)? = WorkingPathEdge {
                from: graph_from,
                to: node.key.0,
                label,
            };
            cursors[label_index] += 1;
        }
    }
    if outputs
        .iter()
        .zip(cursors)
        .any(|(output, cursor)| output.len() != cursor)
    {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    Ok(())
}

fn make_path_edges<I: IndexWord + Send + Sync>(
    reference_edges: &[ReferenceGraphEdge<I>],
    reference_nodes: &[ReferenceGraphNode<I>],
    path_nodes: &[WorkingPathNode<I>],
    thread_count: usize,
) -> Result<(Vec<WorkingPathEdge<I>>, [usize; 6]), ReferenceBuildError> {
    let ranges = path_graph_worker_ranges(reference_edges.len(), thread_count);
    let counts = if ranges.len() == 1 {
        vec![count_path_edges(
            reference_edges,
            reference_nodes,
            path_nodes,
        )?]
    } else {
        thread::scope(|scope| {
            let mut workers = Vec::with_capacity(ranges.len());
            for &(start, end) in &ranges {
                let edges = &reference_edges[start..end];
                workers.push(
                    scope.spawn(move || count_path_edges(edges, reference_nodes, path_nodes)),
                );
            }
            let mut counts = Vec::with_capacity(workers.len());
            for worker in workers {
                counts.push(
                    worker
                        .join()
                        .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??,
                );
            }
            Ok::<_, ReferenceBuildError>(counts)
        })?
    };
    let mut segment_ends = [0usize; 6];
    let mut total = 0usize;
    for label in 0..6 {
        for worker_counts in &counts {
            total = total
                .checked_add(worker_counts[label])
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        segment_ends[label] = total;
    }
    let mut output = vec![WorkingPathEdge::default(); total];
    let mut worker_outputs = (0..ranges.len())
        .map(|_| Vec::with_capacity(6))
        .collect::<Vec<_>>();
    let mut remaining = output.as_mut_slice();
    for label in 0..6 {
        for worker in 0..ranges.len() {
            let (worker_output, rest) = remaining.split_at_mut(counts[worker][label]);
            worker_outputs[worker].push(worker_output);
            remaining = rest;
        }
    }
    if !remaining.is_empty() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    if ranges.len() == 1 {
        fill_path_edges(
            reference_edges,
            reference_nodes,
            path_nodes,
            worker_outputs.pop().unwrap_or_default(),
        )?;
    } else {
        thread::scope(|scope| {
            let mut workers = Vec::with_capacity(ranges.len());
            for ((start, end), outputs) in ranges.iter().copied().zip(worker_outputs) {
                let edges = &reference_edges[start..end];
                workers.push(
                    scope.spawn(move || {
                        fill_path_edges(edges, reference_nodes, path_nodes, outputs)
                    }),
                );
            }
            for worker in workers {
                worker
                    .join()
                    .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??;
            }
            Ok::<_, ReferenceBuildError>(())
        })?;
    }
    Ok((output, segment_ends))
}

fn path_graph_worker_ranges(len: usize, thread_count: usize) -> Vec<(usize, usize)> {
    let worker_count = thread_count.min(len.max(1));
    let chunk_len = len / worker_count;
    let mut ranges = Vec::with_capacity(worker_count);
    let mut start = 0usize;
    for worker in 0..worker_count {
        let end = if worker + 1 == worker_count {
            len
        } else {
            start + chunk_len
        };
        ranges.push((start, end));
        start = end;
    }
    ranges
}

fn count_new_path_nodes<I: IndexWord>(
    nodes: &[WorkingPathNode<I>],
    table: &[WorkingPathNode<I>],
    generation: u64,
    word_max: u64,
) -> Result<usize, ReferenceBuildError> {
    nodes.iter().try_fold(0usize, |count, node| {
        let add = if generation > 4 && node.to.into_u64() == word_max {
            1
        } else {
            let to = usize::try_from(node.to.into_u64())
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            let begin = table
                .get(to)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64();
            let end = table
                .get(to + 1)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64();
            usize::try_from(
                end.checked_sub(begin)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?,
            )
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?
        };
        count
            .checked_add(add)
            .ok_or(ReferenceBuildError::LengthOverflow)
    })
}

fn make_new_path_nodes<I: IndexWord>(
    nodes: &[WorkingPathNode<I>],
    table: &[WorkingPathNode<I>],
    generation: u64,
    word_max: u64,
    output: &mut [WorkingPathNode<I>],
) -> Result<(), ReferenceBuildError> {
    let mut output_index = 0usize;
    for node in nodes {
        if generation > 4 && node.to.into_u64() == word_max {
            *output
                .get_mut(output_index)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)? = *node;
            output_index += 1;
            continue;
        }
        let to = usize::try_from(node.to.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let begin = usize::try_from(
            table
                .get(to)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64(),
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let end = usize::try_from(
            table
                .get(to + 1)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                .key
                .1
                .into_u64(),
        )
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for joined in table
            .get(begin..end)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
        {
            let key = if generation >= 4 {
                (node.key.0, joined.key.0)
            } else {
                let shift = 3u32
                    .checked_mul(
                        1u32.checked_shl((generation - 1) as u32)
                            .ok_or(ReferenceBuildError::LengthOverflow)?,
                    )
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let combined = node
                    .key
                    .0
                    .into_u64()
                    .wrapping_shl(shift)
                    .wrapping_add(joined.key.0.into_u64())
                    & word_max;
                (
                    I::from_u64(combined).ok_or(ReferenceBuildError::LengthOverflow)?,
                    I::default(),
                )
            };
            *output
                .get_mut(output_index)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)? = WorkingPathNode {
                from: node.from,
                to: joined.to,
                key,
            };
            output_index += 1;
        }
    }
    if output_index != output.len() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    Ok(())
}

fn path_graph_label_index(label: u8) -> Result<usize, ReferenceBuildError> {
    match label {
        b'A' => Ok(0),
        b'C' => Ok(1),
        b'G' => Ok(2),
        b'T' => Ok(3),
        b'Y' => Ok(4),
        b'Z' => Ok(5),
        _ => Err(ReferenceBuildError::InvalidRecordLayout),
    }
}

fn build_reference_path_graph<I: IndexWord + Default + Ord + Send + Sync>(
    mut base: ReferenceGraph<I>,
    max_num_nodes: u64,
    format: IndexFormat,
    thread_count: usize,
) -> Result<ReferencePathGraph<I>, ReferenceBuildError> {
    let mut working = WorkingPathGraph::new(&base, max_num_nodes, format, thread_count)?;
    if std::env::var_os("HISAT2_RS_BUILDER_DIAGNOSTICS").is_some() {
        eprintln!(
            "path-graph constructed nodes_len={} nodes_capacity={} past_capacity={} from_capacity={} base_nodes={} base_edges={} generation={} ranks={} max_from={}",
            working.nodes.len(),
            working.nodes.capacity(),
            working.past_nodes.capacity(),
            working.from_table.capacity(),
            base.nodes.len(),
            base.edges.len(),
            working.generation,
            working.ranks,
            working.max_from
        );
    }
    working.generate_edges(&mut base)?;
    let nodes = working.nodes;
    let edges = working.edges;
    let nodes_allocated_capacity_len = nodes
        .len()
        .checked_add(1)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let edges_allocated_capacity_len = edges.len();
    let from_table_allocated_capacity_len = if working.from_table_was_allocated {
        0
    } else {
        128
    };
    Ok(ReferencePathGraph {
        nodes,
        edges,
        nodes_allocated_capacity_len,
        edges_allocated_capacity_len,
        past_nodes_allocated_capacity_len: 0,
        from_table_allocated_capacity_len,
        generation: graph_index_word::<I>(working.generation, "path-graph generation", format)?,
        ranks: graph_index_word::<I>(working.ranks, "path-graph ranks", format)?,
        max_from: graph_index_word::<I>(working.max_from, "path-graph max from", format)?,
        temp_nodes: graph_index_word::<I>(
            working.temp_nodes,
            "path-graph temporary nodes",
            format,
        )?,
        report_node_index: 0,
        report_edge_range: (0, 0),
        report_m: (0, 0),
        report_f_node_index: 0,
        report_f_location: 0,
    })
}

fn cpp_std_sort_reference_graph_edges_to<I: IndexWord>(edges: &mut [ReferenceGraphEdge<I>]) {
    cpp_std_sort_by(edges, |left, right| {
        left.to.into_u64() < right.to.into_u64()
    });
}

fn parallel_radix_sort_copy_by<
    T: Copy + Default + Send + Sync,
    H: Fn(&T) -> u64 + Copy + Send + Sync,
    F: Fn(&T, &T) -> bool + Copy + Send + Sync,
>(
    source: &[T],
    destination: &mut Vec<T>,
    hash: H,
    less: F,
    max_value: u64,
    thread_count: usize,
) -> Result<(), ReferenceBuildError> {
    if thread_count == 0 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let required_capacity = source
        .len()
        .checked_add(1)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    destination.clear();
    if destination.capacity() < required_capacity {
        *destination = Vec::new();
        destination
            .try_reserve_exact(required_capacity)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    }
    destination.resize(source.len(), T::default());
    parallel_radix_sort_copy_into_by(source, destination, hash, less, max_value, thread_count)
}

fn parallel_radix_sort_copy_into_by<
    T: Copy + Default + Send + Sync,
    H: Fn(&T) -> u64 + Copy + Send + Sync,
    F: Fn(&T, &T) -> bool + Copy + Send + Sync,
>(
    source: &[T],
    destination: &mut [T],
    hash: H,
    less: F,
    max_value: u64,
    thread_count: usize,
) -> Result<(), ReferenceBuildError> {
    const RADIX_BITS: u32 = 9;
    const RADIX_BINS: usize = 1 << RADIX_BITS;
    if thread_count == 0 || source.len() != destination.len() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    if source.len() <= 64 {
        destination.copy_from_slice(source);
        cpp_std_sort_by(destination, less);
        return Ok(());
    }
    let significant_bits = (u64::BITS - max_value.leading_zeros()).max(1);
    let right_shift = significant_bits.saturating_sub(RADIX_BITS);
    let occupied = usize::try_from((max_value >> right_shift).saturating_add(1))
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?
        .min(RADIX_BINS);
    let ranges = path_graph_worker_ranges(source.len(), thread_count);
    let counts = thread::scope(|scope| {
        let mut workers = Vec::with_capacity(ranges.len());
        for &(start, end) in &ranges {
            let values = &source[start..end];
            workers.push(scope.spawn(move || {
                let mut counts = vec![0usize; occupied];
                for value in values {
                    let bin = usize::try_from(hash(value) >> right_shift)
                        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                    let count = counts
                        .get_mut(bin)
                        .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                    *count = count
                        .checked_add(1)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                }
                Ok::<_, ReferenceBuildError>(counts)
            }));
        }
        let mut counts = Vec::with_capacity(workers.len());
        for worker in workers {
            counts.push(
                worker
                    .join()
                    .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??,
            );
        }
        Ok::<_, ReferenceBuildError>(counts)
    })?;
    let mut boundaries = Vec::with_capacity(occupied + 1);
    boundaries.push(0usize);
    let mut total = 0usize;
    for bin in 0..occupied {
        for worker_counts in &counts {
            total = total
                .checked_add(worker_counts[bin])
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        boundaries.push(total);
    }
    if total != source.len() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let mut worker_outputs = (0..ranges.len())
        .map(|_| Vec::with_capacity(occupied))
        .collect::<Vec<_>>();
    let mut remaining = &mut *destination;
    for bin in 0..occupied {
        for worker in 0..ranges.len() {
            let (worker_output, rest) = remaining.split_at_mut(counts[worker][bin]);
            worker_outputs[worker].push(worker_output);
            remaining = rest;
        }
    }
    if !remaining.is_empty() {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    thread::scope(|scope| {
        let mut workers = Vec::with_capacity(ranges.len());
        for ((start, end), mut outputs) in ranges.iter().copied().zip(worker_outputs) {
            let values = &source[start..end];
            workers.push(scope.spawn(move || {
                let mut cursors = vec![0usize; occupied];
                for value in values {
                    let bin = usize::try_from(hash(value) >> right_shift)
                        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                    let cursor = cursors
                        .get_mut(bin)
                        .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                    *outputs
                        .get_mut(bin)
                        .and_then(|output| output.get_mut(*cursor))
                        .ok_or(ReferenceBuildError::InvalidRecordLayout)? = *value;
                    *cursor += 1;
                }
                if outputs
                    .iter()
                    .zip(cursors)
                    .any(|(output, cursor)| output.len() != cursor)
                {
                    return Err(ReferenceBuildError::InvalidRecordLayout);
                }
                Ok::<_, ReferenceBuildError>(())
            }));
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| ReferenceBuildError::InvalidRecordLayout)??;
        }
        Ok::<_, ReferenceBuildError>(())
    })?;

    let sort_ranges = balanced_radix_bin_ranges(&boundaries, thread_count);
    thread::scope(|scope| {
        let mut workers = Vec::with_capacity(sort_ranges.len());
        let mut remaining = &mut *destination;
        let mut consumed = 0usize;
        for (first_bin, last_bin) in sort_ranges {
            let end = boundaries[last_bin];
            let (worker_values, rest) = remaining.split_at_mut(end - consumed);
            remaining = rest;
            let worker_boundaries = &boundaries[first_bin..=last_bin];
            let base = boundaries[first_bin];
            workers.push(scope.spawn(move || {
                for bin in 0..worker_boundaries.len() - 1 {
                    let start = worker_boundaries[bin] - base;
                    let end = worker_boundaries[bin + 1] - base;
                    if end - start > 1 {
                        cpp_radix_sort_in_place_by(
                            &mut worker_values[start..end],
                            hash,
                            less,
                            right_shift,
                        );
                    }
                }
            }));
            consumed = end;
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| ReferenceBuildError::InvalidRecordLayout)?;
        }
        Ok::<_, ReferenceBuildError>(())
    })?;
    Ok(())
}

fn cpp_radix_sort_in_place_by<T: Copy, H: Fn(&T) -> u64 + Copy, F: Fn(&T, &T) -> bool + Copy>(
    values: &mut [T],
    hash: H,
    less: F,
    log_size: u32,
) {
    const SHIFT: u32 = 8;
    const BLOCKS: usize = 1 << (SHIFT + 1);
    const BLOCK_MASK: u64 = (BLOCKS - 1) as u64;
    let right_shift = if log_size > SHIFT {
        log_size - SHIFT
    } else {
        0
    };
    let mut counts = [0usize; BLOCKS];
    for value in values.iter() {
        let bin = ((hash(value) >> right_shift) & BLOCK_MASK) as usize;
        counts[bin] += 1;
    }
    let mut boundaries = [0usize; BLOCKS + 1];
    let mut places = [0usize; BLOCKS];
    for bin in 1..BLOCKS {
        boundaries[bin] = boundaries[bin - 1] + counts[bin - 1];
        places[bin] = boundaries[bin];
    }
    boundaries[BLOCKS] = values.len();
    for bin in 0..BLOCKS {
        while places[bin] != boundaries[bin + 1] {
            let mut current = values[places[bin]];
            let mut target = ((hash(&current) >> right_shift) & BLOCK_MASK) as usize;
            while target != bin {
                let target_index = places[target];
                let displaced = values[target_index];
                values[target_index] = current;
                places[target] += 1;
                current = displaced;
                target = ((hash(&current) >> right_shift) & BLOCK_MASK) as usize;
            }
            values[places[bin]] = current;
            places[bin] += 1;
        }
    }
    for bin in 0..BLOCKS {
        let start = boundaries[bin];
        let end = boundaries[bin + 1];
        if end - start > 64 && right_shift != 0 {
            cpp_radix_sort_in_place_by(&mut values[start..end], hash, less, right_shift);
        } else if end - start > 1 {
            cpp_std_sort_by(&mut values[start..end], less);
        }
    }
}

fn balanced_radix_bin_ranges(boundaries: &[usize], thread_count: usize) -> Vec<(usize, usize)> {
    let bins = boundaries.len().saturating_sub(1);
    let worker_count = thread_count.min(bins.max(1));
    let mut ranges = Vec::with_capacity(worker_count);
    let mut first = 0usize;
    for worker in 0..worker_count {
        let workers_left = worker_count - worker;
        let bins_left = bins - first;
        if workers_left == 1 {
            ranges.push((first, bins));
            break;
        }
        let remaining_elements = boundaries[bins] - boundaries[first];
        let target = remaining_elements / workers_left;
        let max_last = bins - (workers_left - 1);
        let mut last = first + 1;
        while last < max_last && boundaries[last] - boundaries[first] < target {
            last += 1;
        }
        if bins_left == workers_left {
            last = first + 1;
        }
        ranges.push((first, last));
        first = last;
    }
    ranges
}

fn cpp_std_sort_by<T: Copy, F: Fn(&T, &T) -> bool + Copy>(values: &mut [T], less: F) {
    const INSERTION_SORT_THRESHOLD: usize = 16;

    fn move_median_to_first<T: Copy, F: Fn(&T, &T) -> bool + Copy>(values: &mut [T], less: F) {
        let middle = values.len() / 2;
        let last = values.len() - 1;
        let selected = if less(&values[1], &values[middle]) {
            if less(&values[middle], &values[last]) {
                middle
            } else if less(&values[1], &values[last]) {
                last
            } else {
                1
            }
        } else if less(&values[1], &values[last]) {
            1
        } else if less(&values[middle], &values[last]) {
            last
        } else {
            middle
        };
        values.swap(0, selected);
    }

    fn partition<T: Copy, F: Fn(&T, &T) -> bool + Copy>(values: &mut [T], less: F) -> usize {
        move_median_to_first(values, less);
        let pivot = values[0];
        let mut first = 1usize;
        let mut last = values.len();
        loop {
            while less(&values[first], &pivot) {
                first += 1;
            }
            last -= 1;
            while less(&pivot, &values[last]) {
                last -= 1;
            }
            if first >= last {
                return first;
            }
            values.swap(first, last);
            first += 1;
        }
    }

    fn introsort<T: Copy, F: Fn(&T, &T) -> bool + Copy>(
        values: &mut [T],
        mut depth: usize,
        less: F,
    ) {
        let mut end = values.len();
        while end > INSERTION_SORT_THRESHOLD {
            if depth == 0 {
                values[..end].sort_unstable_by(|left, right| {
                    if less(left, right) {
                        std::cmp::Ordering::Less
                    } else if less(right, left) {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });
                return;
            }
            depth -= 1;
            let cut = partition(&mut values[..end], less);
            introsort(&mut values[cut..end], depth, less);
            end = cut;
        }
    }

    fn unguarded_insert<T: Copy, F: Fn(&T, &T) -> bool + Copy>(
        values: &mut [T],
        index: usize,
        less: F,
    ) {
        let value = values[index];
        let mut current = index;
        while less(&value, &values[current - 1]) {
            values[current] = values[current - 1];
            current -= 1;
        }
        values[current] = value;
    }

    fn insertion_sort<T: Copy, F: Fn(&T, &T) -> bool + Copy>(values: &mut [T], less: F) {
        for index in 1..values.len() {
            let value = values[index];
            if less(&value, &values[0]) {
                values.copy_within(0..index, 1);
                values[0] = value;
            } else {
                unguarded_insert(values, index, less);
            }
        }
    }

    if values.len() < 2 {
        return;
    }
    let depth = (usize::BITS - values.len().leading_zeros() - 1) as usize * 2;
    introsort(values, depth, less);
    if values.len() > INSERTION_SORT_THRESHOLD {
        insertion_sort(&mut values[..INSERTION_SORT_THRESHOLD], less);
        for index in INSERTION_SORT_THRESHOLD..values.len() {
            unguarded_insert(values, index, less);
        }
    } else {
        insertion_sort(values, less);
    }
}

fn graph_index_word<I: IndexWord>(
    value: u64,
    field: &'static str,
    format: IndexFormat,
) -> Result<I, ReferenceBuildError> {
    snp_index_word::<I>(value, field, format)
}

fn graph_max_index_word<I: IndexWord>(format: IndexFormat) -> Result<I, ReferenceBuildError> {
    let value = match I::WIDTH {
        4 => u64::from(u32::MAX),
        8 => u64::MAX,
        _ => return Err(ReferenceBuildError::InvalidRecordLayout),
    };
    graph_index_word::<I>(value, "reference-graph insertion value", format)
}

fn automatic_snp_haplotypes<I: IndexWord>(
    parsed: &[(usize, Alt<I>, Vec<u8>)],
    format: IndexFormat,
) -> Result<Vec<Haplotype<I>>, ReferenceBuildError> {
    let mut haplotypes = Vec::new();
    haplotypes
        .try_reserve_exact(parsed.len())
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    for (original, alt, _) in parsed {
        let right = if alt.alt_type == AltType::SnpDeletion {
            alt.pos
                .into_u64()
                .checked_add(alt.len.into_u64())
                .and_then(|value| value.checked_sub(1))
                .ok_or(ReferenceBuildError::LengthOverflow)?
        } else {
            alt.pos.into_u64()
        };
        haplotypes.push(Haplotype {
            left: alt.pos,
            right: snp_index_word::<I>(right, "haplotype right", format)?,
            alts: vec![snp_index_word::<I>(
                *original as u64,
                "haplotype ALT index",
                format,
            )?],
        });
    }
    Ok(haplotypes)
}

fn parse_explicit_haplotypes<I: IndexWord, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    references: &[(Vec<u8>, u64, usize)],
    parsed: &[(usize, Alt<I>, Vec<u8>)],
    scanner: &mut dyn AltTokenSource,
) -> Result<Vec<Haplotype<I>>, ReferenceBuildError> {
    let mut haplotypes = Vec::new();
    let mut input_record = 0usize;
    while let Some(haplotype_id) = scanner.next_owned_token()? {
        if haplotype_id.first() == Some(&b'#') {
            scanner.skip_line()?;
            continue;
        }
        input_record = input_record
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let chromosome =
            scanner.required_haplotype_token(input_record, "missing haplotype chromosome")?;
        let left = scanner.required_haplotype_token(input_record, "missing haplotype left")?;
        let right = scanner.required_haplotype_token(input_record, "missing haplotype right")?;
        let alt_list =
            scanner.required_haplotype_token(input_record, "missing haplotype ALT list")?;
        let left = parse_snp_u64(&left).ok_or(ReferenceBuildError::InvalidHaplotypeInput {
            record: input_record,
            reason: "invalid haplotype left",
        })?;
        let right = parse_snp_u64(&right).ok_or(ReferenceBuildError::InvalidHaplotypeInput {
            record: input_record,
            reason: "invalid haplotype right",
        })?;
        if left > right {
            return Err(ReferenceBuildError::InvalidHaplotypeInput {
                record: input_record,
                reason: "haplotype left exceeds right",
            });
        }

        let Some(reference_index) = references
            .iter()
            .position(|(name, _, _)| name.as_slice() == chromosome.as_slice())
        else {
            continue;
        };
        let (_, joined_reference_start, record_start) = &references[reference_index];
        let Some((left, right)) = translate_haplotype_interval(
            image,
            *record_start,
            *joined_reference_start,
            references
                .get(reference_index + 1)
                .map(|(_, joined_start, _)| *joined_start),
            left,
            right,
        )?
        else {
            continue;
        };

        let mut alts = Vec::new();
        for alt_name in alt_list
            .split(|&byte| byte == b',')
            .filter(|alt_name| !alt_name.is_empty())
        {
            if let Some((original, _, _)) = parsed
                .iter()
                .rev()
                .find(|(_, _, name)| name.as_slice() == alt_name)
            {
                alts.push(snp_index_word::<I>(
                    *original as u64,
                    "haplotype ALT index",
                    image.options.format,
                )?);
            }
        }
        if alts.is_empty() {
            continue;
        }
        haplotypes.push(Haplotype {
            left: snp_index_word::<I>(left, "haplotype left", image.options.format)?,
            right: snp_index_word::<I>(right, "haplotype right", image.options.format)?,
            alts,
        });
    }
    haplotypes.sort_unstable_by(|left, right| {
        left.left
            .into_u64()
            .cmp(&right.left.into_u64())
            .then_with(|| left.right.into_u64().cmp(&right.right.into_u64()))
    });
    Ok(haplotypes)
}

fn parse_splice_sites<I: IndexWord, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    references: &[(Vec<u8>, u64, usize)],
    parsed: &mut Vec<(usize, Alt<I>, Vec<u8>)>,
    scanner: &mut dyn AltTokenSource,
) -> Result<(), ReferenceBuildError> {
    let mut sequence_counts = BTreeMap::<u64, u64>::new();
    let mut sequence_rows = Vec::<(usize, u64)>::new();
    let mut input_record = 0usize;
    while let Some(chromosome) = scanner.next_owned_token()? {
        if chromosome.first() == Some(&b'#') {
            scanner.skip_line()?;
            continue;
        }
        input_record = input_record
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let left = scanner.required_splice_site_token(input_record, "missing splice-site left")?;
        let right =
            scanner.required_splice_site_token(input_record, "missing splice-site right")?;
        let strand =
            scanner.required_splice_site_token(input_record, "missing splice-site strand")?;
        let left = parse_snp_u64(&left).ok_or(ReferenceBuildError::InvalidSpliceSiteInput {
            record: input_record,
            reason: "invalid splice-site left",
        })?;
        let right = parse_snp_u64(&right).ok_or(ReferenceBuildError::InvalidSpliceSiteInput {
            record: input_record,
            reason: "invalid splice-site right",
        })?;
        let left = left
            .checked_add(1)
            .ok_or(ReferenceBuildError::InvalidSpliceSiteInput {
                record: input_record,
                reason: "splice-site left overflow",
            })?;
        let Some(right) = right.checked_sub(1) else {
            continue;
        };
        if left >= right {
            continue;
        }

        let Some(reference_index) = references
            .iter()
            .position(|(name, _, _)| name.as_slice() == chromosome.as_slice())
        else {
            continue;
        };
        let (_, joined_reference_start, record_start) = &references[reference_index];
        if !reference_position_is_unambiguous(image, *record_start, left - 1)
            || !right.checked_add(1).is_some_and(|position| {
                reference_position_is_unambiguous(image, *record_start, position)
            })
        {
            continue;
        }
        let Some((left, right)) = translate_haplotype_interval(
            image,
            *record_start,
            *joined_reference_start,
            references
                .get(reference_index + 1)
                .map(|(_, joined_start, _)| *joined_start),
            left,
            right,
        )?
        else {
            continue;
        };

        let context = splice_context_sequence(&image.joined, left, right)?;
        if context.is_some()
            && parsed.last().is_some_and(|(_, alt, _)| {
                alt.pos.into_u64() == left && alt.len.into_u64() == right
            })
        {
            continue;
        }
        if let Some(context) = context {
            let count = sequence_counts.entry(context).or_default();
            *count = count
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }

        let original = parsed.len();
        parsed.push((
            original,
            Alt {
                pos: snp_index_word::<I>(left, "splice-site left", image.options.format)?,
                alt_type: AltType::SpliceSite,
                len: snp_index_word::<I>(right, "splice-site right", image.options.format)?,
                seq: alt_flag_union(strand.first() == Some(&b'+'), false),
            },
            b"ss".to_vec(),
        ));
        if let Some(context) = context {
            sequence_rows.push((original, context));
        }
    }

    for (original, context) in sequence_rows {
        let excluded = sequence_counts.get(&context).copied().unwrap_or(0) > 1;
        let alt = &mut parsed
            .get_mut(original)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .1;
        alt.seq = alt_flag_union(alt_flag_forward(alt.seq), excluded);
    }
    Ok(())
}

fn parse_exons<I: IndexWord, T: DnaText>(
    image: &ReferenceIndexImage<T>,
    references: &[(Vec<u8>, u64, usize)],
    parsed: &mut Vec<(usize, Alt<I>, Vec<u8>)>,
    scanner: &mut dyn AltTokenSource,
) -> Result<(), ReferenceBuildError> {
    let mut input_record = 0usize;
    while let Some(chromosome) = scanner.next_owned_token()? {
        if chromosome.first() == Some(&b'#') {
            scanner.skip_line()?;
            continue;
        }
        input_record = input_record
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let left = scanner.required_exon_token(input_record, "missing exon left")?;
        let right = scanner.required_exon_token(input_record, "missing exon right")?;
        let strand = scanner.required_exon_token(input_record, "missing exon strand")?;
        let left = parse_snp_u64(&left).ok_or(ReferenceBuildError::InvalidExonInput {
            record: input_record,
            reason: "invalid exon left",
        })?;
        let right = parse_snp_u64(&right).ok_or(ReferenceBuildError::InvalidExonInput {
            record: input_record,
            reason: "invalid exon right",
        })?;
        let left = left
            .checked_add(1)
            .ok_or(ReferenceBuildError::InvalidExonInput {
                record: input_record,
                reason: "exon left overflow",
            })?;
        let Some(right) = right.checked_sub(1) else {
            continue;
        };
        if left >= right {
            continue;
        }

        let Some(reference_index) = references
            .iter()
            .position(|(name, _, _)| name.as_slice() == chromosome.as_slice())
        else {
            continue;
        };
        let (_, joined_reference_start, record_start) = &references[reference_index];
        let Some((left, right)) = translate_haplotype_interval(
            image,
            *record_start,
            *joined_reference_start,
            references
                .get(reference_index + 1)
                .map(|(_, joined_start, _)| *joined_start),
            left,
            right,
        )?
        else {
            continue;
        };
        let original = parsed.len();
        parsed.push((
            original,
            Alt {
                pos: snp_index_word::<I>(left, "exon left", image.options.format)?,
                alt_type: AltType::Exon,
                len: snp_index_word::<I>(right, "exon right", image.options.format)?,
                seq: alt_flag_union(strand.first() == Some(&b'+'), false),
            },
            b"exon".to_vec(),
        ));
    }
    Ok(())
}

fn reference_position_is_unambiguous<T: DnaText>(
    image: &ReferenceIndexImage<T>,
    record_start: usize,
    mut position: u64,
) -> bool {
    for (offset, record) in image.records[record_start..].iter().enumerate() {
        if offset != 0 && record.first {
            return false;
        }
        if position < record.off {
            return false;
        }
        position -= record.off;
        if position < record.len {
            return true;
        }
        position -= record.len;
    }
    false
}

fn splice_context_sequence<T: DnaText>(
    joined: &T,
    left: u64,
    right: u64,
) -> Result<Option<u64>, ReferenceBuildError> {
    const SEQUENCE_LENGTH: u64 = 16;
    let joined_len = joined.len() as u64;
    let Some(right_context_end) = right
        .checked_add(1)
        .and_then(|value| value.checked_add(SEQUENCE_LENGTH))
    else {
        return Ok(None);
    };
    if left < SEQUENCE_LENGTH || right_context_end > joined_len {
        return Ok(None);
    }
    let mut sequence = 0u64;
    for position in (left - SEQUENCE_LENGTH)..left {
        let position =
            usize::try_from(position).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        sequence = (sequence << 2) | u64::from(joined.base(position));
    }
    for position in (right + 1)..right_context_end {
        let position =
            usize::try_from(position).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        sequence = (sequence << 2) | u64::from(joined.base(position));
    }
    Ok(Some(sequence))
}

fn alt_flag_union(forward: bool, excluded: bool) -> u64 {
    u64::from_ne_bytes([u8::from(forward), u8::from(excluded), 0, 0, 0, 0, 0, 0])
}

fn alt_flag_forward(sequence: u64) -> bool {
    sequence.to_ne_bytes()[0] != 0
}

fn alt_flag_excluded(sequence: u64) -> bool {
    sequence.to_ne_bytes()[1] != 0
}

fn translate_haplotype_interval<T: DnaText>(
    image: &ReferenceIndexImage<T>,
    record_start: usize,
    joined_reference_start: u64,
    next_joined_reference_start: Option<u64>,
    mut left: u64,
    mut right: u64,
) -> Result<Option<(u64, u64)>, ReferenceBuildError> {
    let mut added = 0u64;
    for (offset, record) in image.records[record_start..].iter().enumerate() {
        if offset != 0 && record.first {
            break;
        }
        if left < record.off {
            return Ok(None);
        }
        left -= record.off;
        right = right
            .checked_sub(record.off)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        if left < record.len {
            if right >= record.len {
                return Ok(None);
            }
            break;
        }
        left -= record.len;
        right = right
            .checked_sub(record.len)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        added = added
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    let left = joined_reference_start
        .checked_add(added)
        .and_then(|value| value.checked_add(left))
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let right = joined_reference_start
        .checked_add(added)
        .and_then(|value| value.checked_add(right))
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let limit = next_joined_reference_start.unwrap_or(image.unambiguous_len);
    Ok((right < limit).then_some((left, right)))
}

fn translate_snp_position<T: DnaText>(
    image: &ReferenceIndexImage<T>,
    record_start: usize,
    joined_reference_start: u64,
    next_joined_reference_start: Option<u64>,
    genome_position: u64,
    input_type: SnpInputType,
) -> Result<Option<u64>, ReferenceBuildError> {
    let mut position = genome_position;
    let mut added = 0u64;
    for (offset, record) in image.records[record_start..].iter().enumerate() {
        if offset != 0 && record.first {
            break;
        }
        if position < record.off {
            return Ok(None);
        }
        position -= record.off;
        if position == 0 && matches!(input_type, SnpInputType::Insertion | SnpInputType::Deletion) {
            return Ok(None);
        }
        if position < record.len {
            break;
        }
        position -= record.len;
        added = added
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    let position = joined_reference_start
        .checked_add(added)
        .and_then(|value| value.checked_add(position))
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let limit = next_joined_reference_start.unwrap_or(image.unambiguous_len);
    Ok((position < limit).then_some(position))
}

fn builder_alt_cmp<I: IndexWord>(left: &Alt<I>, right: &Alt<I>) -> std::cmp::Ordering {
    left.pos
        .into_u64()
        .cmp(&right.pos.into_u64())
        .then_with(|| {
            if left.alt_type == right.alt_type {
                std::cmp::Ordering::Equal
            } else if left.alt_type == AltType::None || right.alt_type == AltType::None {
                if left.alt_type == AltType::None {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                }
            } else if left.alt_type == AltType::SnpInsertion {
                std::cmp::Ordering::Less
            } else if right.alt_type == AltType::SnpInsertion {
                std::cmp::Ordering::Greater
            } else {
                left.alt_type.raw().cmp(&right.alt_type.raw())
            }
        })
        .then_with(|| left.len.into_u64().cmp(&right.len.into_u64()))
        .then_with(|| left.seq.cmp(&right.seq))
}

fn snp_index_word<I: IndexWord>(
    value: u64,
    field: &'static str,
    format: IndexFormat,
) -> Result<I, ReferenceBuildError> {
    I::from_u64(value).ok_or(ReferenceBuildError::IndexWordOverflow {
        field,
        value,
        format,
    })
}

fn alt_base_code(byte: u8) -> Option<u8> {
    match byte.to_ascii_uppercase() {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' => Some(3),
        _ => None,
    }
}

fn parse_snp_u64(token: &[u8]) -> Option<u64> {
    let token = token.strip_prefix(b"+").unwrap_or(token);
    if token.is_empty() {
        return None;
    }
    token.iter().try_fold(0u64, |value, &byte| {
        let digit = byte.checked_sub(b'0').filter(|&digit| digit < 10)?;
        value.checked_mul(10)?.checked_add(u64::from(digit))
    })
}

trait AltTokenSource {
    fn next_owned_token(&mut self) -> Result<Option<Vec<u8>>, ReferenceBuildError>;

    fn skip_line(&mut self) -> Result<(), ReferenceBuildError>;

    fn required_snp_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<Vec<u8>, ReferenceBuildError> {
        self.next_owned_token()?
            .ok_or(ReferenceBuildError::InvalidSnpInput { record, reason })
    }

    fn required_haplotype_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<Vec<u8>, ReferenceBuildError> {
        self.next_owned_token()?
            .ok_or(ReferenceBuildError::InvalidHaplotypeInput { record, reason })
    }

    fn required_splice_site_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<Vec<u8>, ReferenceBuildError> {
        self.next_owned_token()?
            .ok_or(ReferenceBuildError::InvalidSpliceSiteInput { record, reason })
    }

    fn required_exon_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<Vec<u8>, ReferenceBuildError> {
        self.next_owned_token()?
            .ok_or(ReferenceBuildError::InvalidExonInput { record, reason })
    }
}

struct SliceAltTokenScanner<'a> {
    scanner: SnpTokenScanner<'a>,
}

impl<'a> SliceAltTokenScanner<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            scanner: SnpTokenScanner::new(input),
        }
    }
}

impl AltTokenSource for SliceAltTokenScanner<'_> {
    fn next_owned_token(&mut self) -> Result<Option<Vec<u8>>, ReferenceBuildError> {
        Ok(self.scanner.next_token().map(<[u8]>::to_vec))
    }

    fn skip_line(&mut self) -> Result<(), ReferenceBuildError> {
        self.scanner.skip_line();
        Ok(())
    }
}

struct FileAltTokenScanner<R> {
    reader: R,
    path: PathBuf,
    buffer: [u8; 64 * 1024],
    cursor: usize,
    filled: usize,
}

impl<R: Read> FileAltTokenScanner<R> {
    fn new(reader: R, path: &Path) -> Self {
        Self {
            reader,
            path: path.to_path_buf(),
            buffer: [0; 64 * 1024],
            cursor: 0,
            filled: 0,
        }
    }

    fn peek_byte(&mut self) -> Result<Option<u8>, ReferenceBuildError> {
        if self.cursor == self.filled {
            self.filled = self.reader.read(&mut self.buffer).map_err(|source| {
                ReferenceBuildError::InputIo {
                    path: self.path.clone(),
                    source,
                }
            })?;
            self.cursor = 0;
            if self.filled == 0 {
                return Ok(None);
            }
        }
        Ok(Some(self.buffer[self.cursor]))
    }

    fn consume_byte(&mut self) {
        debug_assert!(self.cursor < self.filled);
        self.cursor += 1;
    }
}

impl<R: Read> AltTokenSource for FileAltTokenScanner<R> {
    fn next_owned_token(&mut self) -> Result<Option<Vec<u8>>, ReferenceBuildError> {
        while self
            .peek_byte()?
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            self.consume_byte();
        }
        let mut token = Vec::new();
        while let Some(byte) = self.peek_byte()? {
            if byte.is_ascii_whitespace() {
                break;
            }
            token
                .try_reserve(1)
                .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
            token.push(byte);
            self.consume_byte();
        }
        Ok((!token.is_empty()).then_some(token))
    }

    fn skip_line(&mut self) -> Result<(), ReferenceBuildError> {
        while self.peek_byte()?.is_some_and(|byte| byte != b'\n') {
            self.consume_byte();
        }
        Ok(())
    }
}

struct SnpTokenScanner<'a> {
    input: &'a [u8],
    cursor: usize,
}

impl<'a> SnpTokenScanner<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, cursor: 0 }
    }

    fn next_token(&mut self) -> Option<&'a [u8]> {
        while self
            .input
            .get(self.cursor)
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            self.cursor += 1;
        }
        let start = self.cursor;
        while self
            .input
            .get(self.cursor)
            .is_some_and(|byte| !byte.is_ascii_whitespace())
        {
            self.cursor += 1;
        }
        (start != self.cursor).then(|| &self.input[start..self.cursor])
    }

    fn required_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<&'a [u8], ReferenceBuildError> {
        self.next_token()
            .ok_or(ReferenceBuildError::InvalidSnpInput { record, reason })
    }

    fn required_haplotype_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<&'a [u8], ReferenceBuildError> {
        self.next_token()
            .ok_or(ReferenceBuildError::InvalidHaplotypeInput { record, reason })
    }

    fn required_splice_site_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<&'a [u8], ReferenceBuildError> {
        self.next_token()
            .ok_or(ReferenceBuildError::InvalidSpliceSiteInput { record, reason })
    }

    fn required_exon_token(
        &mut self,
        record: usize,
        reason: &'static str,
    ) -> Result<&'a [u8], ReferenceBuildError> {
        self.next_token()
            .ok_or(ReferenceBuildError::InvalidExonInput { record, reason })
    }

    fn skip_line(&mut self) {
        while self
            .input
            .get(self.cursor)
            .is_some_and(|&byte| byte != b'\n')
        {
            self.cursor += 1;
        }
    }
}

fn build_reference_index_with_storage<T: JoinedBaseStorage>(
    inputs: &[&[u8]],
    options: ReferenceBuildOptions,
    read_options: ReferenceReadOptions,
) -> Result<ReferenceIndexImage<T>, ReferenceBuildError> {
    let mut packed = BitPairBuffer::<T>::default();
    let (records, reference_names, reference_len) =
        parse_reference_inputs(inputs, read_options, &mut packed)?;

    Ok(ReferenceIndexImage {
        options,
        records,
        packed: packed.bytes,
        joined: packed.joined,
        reference_names,
        unambiguous_len: packed.len,
        reference_len,
    })
}

fn parse_reference_inputs<S: BitPairSink>(
    inputs: &[&[u8]],
    read_options: ReferenceReadOptions,
    packed: &mut S,
) -> Result<(Vec<ReferenceBuildRecord>, Vec<Vec<u8>>, u64), ReferenceBuildError> {
    let mut records = Vec::new();
    let mut reference_names = Vec::new();
    let mut saw_nonempty_input = false;
    let mut reference_len = 0u64;

    for (input_index, input) in inputs.iter().enumerate() {
        if input.is_empty() {
            continue;
        }
        saw_nonempty_input = true;
        parse_fasta_input(
            input,
            input_index,
            &mut records,
            packed,
            &mut reference_names,
            &mut reference_len,
            read_options,
        )?;
    }
    if !saw_nonempty_input {
        return Err(ReferenceBuildError::NoInput);
    }
    if packed.len() == 0 {
        return Err(ReferenceBuildError::NoUnambiguousBases);
    }
    Ok((records, reference_names, reference_len))
}

fn parse_reference_path_inputs<P: AsRef<Path>, S: BitPairSink>(
    input_paths: &[P],
    read_options: ReferenceReadOptions,
    packed: &mut S,
) -> Result<(Vec<ReferenceBuildRecord>, Vec<Vec<u8>>, u64), ReferenceBuildError> {
    let mut records = Vec::new();
    let mut reference_names = Vec::new();
    let mut saw_nonempty_input = false;
    let mut reference_len = 0u64;

    for (input_index, input_path) in input_paths.iter().enumerate() {
        let input_path = input_path.as_ref();
        let mut input =
            fs::File::open(input_path).map_err(|source| ReferenceBuildError::InputIo {
                path: input_path.to_path_buf(),
                source,
            })?;
        saw_nonempty_input |= parse_fasta_reader(
            &mut input,
            input_index,
            input_path,
            &mut records,
            packed,
            &mut reference_names,
            &mut reference_len,
            read_options,
        )?;
    }
    if !saw_nonempty_input {
        return Err(ReferenceBuildError::NoInput);
    }
    if packed.len() == 0 {
        return Err(ReferenceBuildError::NoUnambiguousBases);
    }
    Ok((records, reference_names, reference_len))
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum StreamingFastaState {
    Leading,
    Header,
    AfterHeader,
    Sequence,
}

#[allow(clippy::too_many_arguments)]
fn parse_fasta_reader<R: Read, S: BitPairSink>(
    input: &mut R,
    input_index: usize,
    input_path: &Path,
    records: &mut Vec<ReferenceBuildRecord>,
    packed: &mut S,
    reference_names: &mut Vec<Vec<u8>>,
    reference_len: &mut u64,
    read_options: ReferenceReadOptions,
) -> Result<bool, ReferenceBuildError> {
    let mut state = StreamingFastaState::Leading;
    let mut saw_byte = false;
    let mut name = Vec::<u8>::new();
    let mut record_start = records.len();
    let mut gap = 0u64;
    let mut run = 0u64;
    let mut buffer = [0u8; 64 * 1024];

    loop {
        let read = input
            .read(&mut buffer)
            .map_err(|source| ReferenceBuildError::InputIo {
                path: input_path.to_path_buf(),
                source,
            })?;
        if read == 0 {
            break;
        }
        saw_byte = true;
        for &byte in &buffer[..read] {
            match state {
                StreamingFastaState::Leading => {
                    if byte.is_ascii_whitespace() {
                        continue;
                    }
                    if byte != b'>' {
                        return Err(ReferenceBuildError::InvalidFasta { input: input_index });
                    }
                    state = StreamingFastaState::Header;
                    record_start = records.len();
                }
                StreamingFastaState::Header => {
                    if matches!(byte, b'\r' | b'\n') {
                        state = StreamingFastaState::AfterHeader;
                    } else {
                        name.try_reserve(1)
                            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                        name.push(byte);
                    }
                }
                StreamingFastaState::AfterHeader => {
                    if matches!(byte, b'\r' | b'\n') {
                        continue;
                    }
                    if byte == b'>' {
                        finish_fasta_record(
                            Some(&name),
                            record_start,
                            gap,
                            run,
                            records,
                            Some(reference_names),
                            reference_len,
                        )?;
                        name.clear();
                        record_start = records.len();
                        gap = 0;
                        run = 0;
                        state = StreamingFastaState::Header;
                    } else {
                        append_sequence_byte(
                            byte,
                            packed,
                            records,
                            record_start,
                            &mut gap,
                            &mut run,
                            read_options,
                        )?;
                        state = StreamingFastaState::Sequence;
                    }
                }
                StreamingFastaState::Sequence => {
                    if byte == b'>' {
                        finish_fasta_record(
                            Some(&name),
                            record_start,
                            gap,
                            run,
                            records,
                            Some(reference_names),
                            reference_len,
                        )?;
                        name.clear();
                        record_start = records.len();
                        gap = 0;
                        run = 0;
                        state = StreamingFastaState::Header;
                    } else {
                        append_sequence_byte(
                            byte,
                            packed,
                            records,
                            record_start,
                            &mut gap,
                            &mut run,
                            read_options,
                        )?;
                    }
                }
            }
        }
    }

    if !saw_byte {
        return Ok(false);
    }
    if state == StreamingFastaState::Leading {
        return Err(ReferenceBuildError::InvalidFasta { input: input_index });
    }
    finish_fasta_record(
        Some(&name),
        record_start,
        gap,
        run,
        records,
        Some(reference_names),
        reference_len,
    )?;
    Ok(true)
}

fn parse_fasta_input<S: BitPairSink>(
    input: &[u8],
    input_index: usize,
    records: &mut Vec<ReferenceBuildRecord>,
    packed: &mut S,
    reference_names: &mut Vec<Vec<u8>>,
    reference_len: &mut u64,
    read_options: ReferenceReadOptions,
) -> Result<(), ReferenceBuildError> {
    let mut cursor = input
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(input.len());
    if input.get(cursor) != Some(&b'>') {
        return Err(ReferenceBuildError::InvalidFasta { input: input_index });
    }

    while cursor < input.len() {
        debug_assert_eq!(input[cursor], b'>');
        cursor += 1;
        let name_start = cursor;
        while cursor < input.len() && !matches!(input[cursor], b'\r' | b'\n') {
            cursor += 1;
        }
        let name = &input[name_start..cursor];
        while cursor < input.len() && matches!(input[cursor], b'\r' | b'\n') {
            cursor += 1;
        }
        let sequence_start = cursor;
        while cursor < input.len() && input[cursor] != b'>' {
            cursor += 1;
        }
        let record_start = records.len();
        append_sequence(
            &input[sequence_start..cursor],
            records,
            packed,
            reference_len,
            read_options,
        )?;
        if records.len() != record_start {
            if name.is_empty() {
                reference_names.push(reference_names.len().to_string().into_bytes());
            } else {
                reference_names.push(name.to_vec());
            }
        }
    }
    Ok(())
}

fn append_sequence<S: BitPairSink>(
    sequence: &[u8],
    records: &mut Vec<ReferenceBuildRecord>,
    packed: &mut S,
    reference_len: &mut u64,
    read_options: ReferenceReadOptions,
) -> Result<(), ReferenceBuildError> {
    let record_start = records.len();
    let mut gap = 0u64;
    let mut run = 0u64;

    for &byte in sequence {
        append_sequence_byte(
            byte,
            packed,
            records,
            record_start,
            &mut gap,
            &mut run,
            read_options,
        )?;
    }

    finish_fasta_record(None, record_start, gap, run, records, None, reference_len)
}

fn append_sequence_byte<S: BitPairSink>(
    byte: u8,
    packed: &mut S,
    records: &mut Vec<ReferenceBuildRecord>,
    record_start: usize,
    gap: &mut u64,
    run: &mut u64,
    read_options: ReferenceReadOptions,
) -> Result<(), ReferenceBuildError> {
    match dna_symbol(byte, read_options) {
        DnaSymbol::Base(code) => {
            packed.push(code)?;
            *run = run
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        DnaSymbol::Ambiguous => {
            if *run != 0 {
                records.push(ReferenceBuildRecord {
                    off: *gap,
                    len: *run,
                    first: records.len() == record_start,
                });
                *gap = 0;
                *run = 0;
            }
            *gap = gap
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        DnaSymbol::Ignored => {}
    }
    Ok(())
}

fn finish_fasta_record(
    name: Option<&[u8]>,
    record_start: usize,
    gap: u64,
    run: u64,
    records: &mut Vec<ReferenceBuildRecord>,
    reference_names: Option<&mut Vec<Vec<u8>>>,
    reference_len: &mut u64,
) -> Result<(), ReferenceBuildError> {
    if run != 0 {
        records.push(ReferenceBuildRecord {
            off: gap,
            len: run,
            first: records.len() == record_start,
        });
    } else if records.len() != record_start && gap != 0 {
        records.push(ReferenceBuildRecord {
            off: gap,
            len: 0,
            first: false,
        });
    }

    if records.len() != record_start {
        if let (Some(name), Some(reference_names)) = (name, reference_names) {
            if name.is_empty() {
                reference_names.push(reference_names.len().to_string().into_bytes());
            } else {
                reference_names.push(name.to_vec());
            }
        }
    }

    for record in &records[record_start..] {
        *reference_len = reference_len
            .checked_add(record.off)
            .and_then(|value| value.checked_add(record.len))
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    Ok(())
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DnaSymbol {
    Base(u8),
    Ambiguous,
    Ignored,
}

fn dna_symbol(byte: u8, read_options: ReferenceReadOptions) -> DnaSymbol {
    match byte {
        b'A' | b'a' => DnaSymbol::Base(0),
        b'C' | b'c' => DnaSymbol::Base(1),
        b'G' | b'g' => DnaSymbol::Base(2),
        b'T' | b't' => DnaSymbol::Base(3),
        b'B' | b'b' | b'D' | b'd' | b'H' | b'h' | b'K' | b'k' | b'M' | b'm' | b'N' | b'n'
        | b'R' | b'r' | b'S' | b's' | b'V' | b'v' | b'W' | b'w' | b'X' | b'x' | b'Y' | b'y'
        | b'-' => {
            if read_options.ns_to_as {
                DnaSymbol::Base(0)
            } else {
                DnaSymbol::Ambiguous
            }
        }
        _ => DnaSymbol::Ignored,
    }
}

trait JoinedBaseStorage: DnaText + Default {
    fn push_code(&mut self, code: u8) -> Result<(), ReferenceBuildError>;
}

impl JoinedBaseStorage for Vec<u8> {
    fn push_code(&mut self, code: u8) -> Result<(), ReferenceBuildError> {
        self.try_reserve(1)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        self.push(code);
        Ok(())
    }
}

impl JoinedBaseStorage for PackedDnaString {
    fn push_code(&mut self, code: u8) -> Result<(), ReferenceBuildError> {
        self.push_base(code)
            .map_err(ReferenceBuildError::SuffixArrayBuild)
    }
}

#[derive(Debug)]
struct BitPairBuffer<T> {
    bytes: Vec<u8>,
    joined: T,
    len: u64,
}

impl<T: Default> Default for BitPairBuffer<T> {
    fn default() -> Self {
        Self {
            bytes: Vec::new(),
            joined: T::default(),
            len: 0,
        }
    }
}

trait BitPairSink {
    fn push(&mut self, code: u8) -> Result<(), ReferenceBuildError>;
    fn len(&self) -> u64;
}

impl<T: JoinedBaseStorage> BitPairSink for BitPairBuffer<T> {
    fn push(&mut self, code: u8) -> Result<(), ReferenceBuildError> {
        let byte_index =
            usize::try_from(self.len >> 2).map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let shift = ((self.len & 3) << 1) as u32;
        if byte_index == self.bytes.len() {
            self.bytes.push(0);
        }
        self.bytes[byte_index] |= code << shift;
        self.joined.push_code(code)?;
        self.len = self
            .len
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        Ok(())
    }

    fn len(&self) -> u64 {
        self.len
    }
}

struct StreamingBitPairBuffer<T> {
    writer: BufWriter<fs::File>,
    path: PathBuf,
    current_byte: u8,
    occupied_slots: u8,
    joined: T,
    len: u64,
}

impl<T: Default> StreamingBitPairBuffer<T> {
    fn create(path: PathBuf) -> Result<Self, ReferenceBuildError> {
        let writer = fs::File::create(&path).map_err(|source| ReferenceBuildError::Io {
            path: path.clone(),
            source,
        })?;
        Ok(Self {
            writer: BufWriter::with_capacity(1 << 20, writer),
            path,
            current_byte: 0,
            occupied_slots: 0,
            joined: T::default(),
            len: 0,
        })
    }

    fn finish(mut self) -> Result<(T, u64), ReferenceBuildError> {
        if self.occupied_slots != 0 {
            self.writer
                .write_all(&[self.current_byte])
                .map_err(|source| ReferenceBuildError::Io {
                    path: self.path.clone(),
                    source,
                })?;
        }
        self.writer
            .flush()
            .map_err(|source| ReferenceBuildError::Io {
                path: self.path,
                source,
            })?;
        Ok((self.joined, self.len))
    }
}

impl<T: JoinedBaseStorage> BitPairSink for StreamingBitPairBuffer<T> {
    fn push(&mut self, code: u8) -> Result<(), ReferenceBuildError> {
        self.joined.push_code(code)?;
        self.current_byte |= code << (u32::from(self.occupied_slots) * 2);
        self.occupied_slots += 1;
        self.len = self
            .len
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if self.occupied_slots == 4 {
            self.writer
                .write_all(&[self.current_byte])
                .map_err(|source| ReferenceBuildError::Io {
                    path: self.path.clone(),
                    source,
                })?;
            self.current_byte = 0;
            self.occupied_slots = 0;
        }
        Ok(())
    }

    fn len(&self) -> u64 {
        self.len
    }
}

#[derive(Debug, Copy, Clone)]
struct DnaTextWindow<'a, T: DnaText + ?Sized> {
    text: &'a T,
    start: usize,
    len: usize,
}

impl<'a, T: DnaText + ?Sized> DnaTextWindow<'a, T> {
    fn new(text: &'a T, start: usize, len: usize) -> Result<Self, ReferenceBuildError> {
        let end = start
            .checked_add(len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if end > text.len() {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        Ok(Self { text, start, len })
    }
}

impl<T: DnaText + ?Sized> DnaText for DnaTextWindow<'_, T> {
    fn len(&self) -> usize {
        self.len
    }

    fn base(&self, index: usize) -> u8 {
        assert!(index < self.len);
        self.text.base(self.start + index)
    }

    fn is_two_bit(&self) -> bool {
        self.text.is_two_bit()
    }

    fn prefix_key(&self, index: usize) -> u64 {
        assert!(index + crate::suffix_array::PREFIX_KEY_BASES <= self.len);
        self.text.prefix_key(self.start + index)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct GfmBodyStreamStats {
    gbwt_len: u64,
    num_nodes: u64,
    eftab_len: u64,
    gbwt_total_len: usize,
    side_buffer_len: usize,
    ftab_image_len: usize,
    ftab_image_allocated_capacity_len: usize,
    temporary_ftab_entry_width: usize,
    final_ftab_word_width: usize,
    final_ftab_preallocated_len: usize,
    side_buffer_allocated_capacity_len: usize,
    final_ftab_allocated_capacity_len: usize,
    temporary_ftab_allocated_capacity_len: usize,
    eftab_allocated_capacity_len: usize,
    source_allocation_category: usize,
    final_ftab_packed_image_overlap_len: usize,
    final_ftab_temporary_overlap_len: usize,
    lookup_fchr_len: usize,
    lookup_fchr_allocated_capacity_len: usize,
    z_offsets_len: usize,
    z_offsets_allocated_capacity_len: usize,
    lookup_z_offsets_allocated_capacity_len: usize,
    lookup_z_byte_offsets_allocated_capacity_len: usize,
    lookup_z_bit_offsets_allocated_capacity_len: usize,
    z_offsets_allocation_category: usize,
    lookup_z_offsets_len: usize,
    lookup_z_byte_offsets_len: usize,
    lookup_z_bit_offsets_len: usize,
    lookup_z_word_width: usize,
    lookup_z_bit_width: usize,
    suffix_validation_bitmap_len: usize,
    sampled_offsets_written: usize,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct LocalGfmWindowStreamStats {
    graph: bool,
    body: GfmBodyStreamStats,
}

struct LocalGfmWindowArtifact {
    primary: Vec<u8>,
    secondary: Vec<u8>,
    stats: Option<LocalGfmWindowStreamStats>,
}

fn write_graph_gfm_body_with_word<
    P: IndexWord,
    W: IndexWord,
    W1: Write + ?Sized,
    W2: Write + ?Sized,
>(
    mut graph: ReferencePathGraph<P>,
    options: GfmBuildOptions,
    format: IndexFormat,
    primary: &mut W1,
    primary_path: &Path,
    secondary: &mut W2,
    secondary_path: &Path,
) -> Result<GfmBodyStreamStats, ReferenceBuildError> {
    let gbwt_len = graph.edges.len();
    let num_nodes = graph.nodes.len();
    if gbwt_len == 0 || num_nodes == 0 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    if P::from_u64(gbwt_len as u64).is_none()
        || P::from_u64(num_nodes as u64).is_none()
        || W::from_u64(gbwt_len as u64).is_none()
        || W::from_u64(num_nodes as u64).is_none()
    {
        return Err(ReferenceBuildError::IndexWordOverflow {
            field: "graph GFM dimensions",
            value: gbwt_len.max(num_nodes) as u64,
            format,
        });
    }

    let ftab_chars = usize::try_from(options.ftab_chars)
        .map_err(|_| ReferenceBuildError::UnsupportedGfmLayout("ftabChars must be positive"))?;
    if ftab_chars == 0 || ftab_chars > 16 {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "graph GFM ftabChars must be in 1..=16",
        ));
    }
    let line_rate = u32::try_from(options.line_rate).map_err(|_| {
        ReferenceBuildError::UnsupportedGfmLayout("lineRate must be greater than 3")
    })?;
    if !(4..32).contains(&line_rate) {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "lineRate must be in 4..32",
        ));
    }
    let off_rate = u32::try_from(options.off_rate)
        .map_err(|_| ReferenceBuildError::UnsupportedGfmLayout("offRate must be non-negative"))?;
    if off_rate >= usize::BITS {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "offRate exceeds the host address width",
        ));
    }

    let line_size = 1usize
        .checked_shl(line_rate)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let counter_size = W::WIDTH
        .checked_mul(6)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let side_gbwt_size =
        line_size
            .checked_sub(counter_size)
            .ok_or(ReferenceBuildError::UnsupportedGfmLayout(
                "line size is too small for graph F/M and occurrence counters",
            ))?;
    if side_gbwt_size == 0 || side_gbwt_size & 3 != 0 {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "graph GFM side image must have a nonzero four-byte-aligned payload",
        ));
    }
    let side_gbwt_len = side_gbwt_size
        .checked_mul(2)
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let gbwt_size = gbwt_len
        .checked_div(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let num_sides = gbwt_size
        .checked_add(side_gbwt_size - 1)
        .and_then(|value| value.checked_div(side_gbwt_size))
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let gbwt_total_len = num_sides
        .checked_mul(line_size)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let ftab_shift = u32::try_from(
        ftab_chars
            .checked_mul(2)
            .ok_or(ReferenceBuildError::AllocationOverflow)?,
    )
    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    let ftab_len = 1usize
        .checked_shl(ftab_shift)
        .and_then(|value| value.checked_add(1))
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let sample_interval = 1usize
        .checked_shl(off_rate)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let expected_offs_len = num_nodes
        .checked_add(sample_interval - 1)
        .and_then(|value| value.checked_div(sample_interval))
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let build_options = ReferenceBuildOptions {
        format,
        endian: native_endian(),
    };

    let zero_word = W::from_u64(0).ok_or(ReferenceBuildError::IndexWordOverflow {
        field: "graph GFM zero ftab word",
        value: 0,
        format,
    })?;
    let final_ftab_allocated_capacity_len = pristine_elist_resize_capacity(ftab_len)?;
    let side_buffer_allocated_capacity_len = pristine_elist_resize_capacity(line_size)?;
    // Pinned graph `buildToDisk` allocates final ftab before the side buffer,
    // packed GFM image, and semantic `tFtab`; all three table/image owners are
    // therefore live together while `tFtab` is calculated.
    let mut ftab = Vec::new();
    ftab.try_reserve_exact(final_ftab_allocated_capacity_len)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    ftab.resize(ftab_len, zero_word);
    // Pinned graph `buildToDisk` retains one compact copy of the packed side
    // image only until `tFtab` has been calculated through `mapGLF`; it
    // allocates that image before the reusable side buffer.
    let mut ftab_image = zeroed_vec::<u8>(gbwt_total_len)?;
    let mut side_buffer = zeroed_elist_vec::<u8>(line_size, side_buffer_allocated_capacity_len)?;
    let mut sampled_offsets_written = 0usize;
    let mut encoded_word = Vec::with_capacity(W::WIDTH);
    let mut z_offsets = Vec::new();
    let mut z_offsets_allocated_capacity_len = 0usize;
    let mut occurrence = [0u64; 4];
    let mut base_counts = [0u64; 4];
    let mut m_occ = 0usize;
    let mut f_location = 0u64;
    let char_bytes_per_side = side_gbwt_size >> 1;
    let word_bits = W::WIDTH
        .checked_mul(8)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    let word_max = if word_bits == 64 {
        u64::MAX
    } else {
        1u64.checked_shl(word_bits as u32)
            .and_then(|value| value.checked_sub(1))
            .ok_or(ReferenceBuildError::AllocationOverflow)?
    };

    for side_index in 0..num_sides {
        side_buffer.fill(0);
        let occurrence_before_side = occurrence;
        let m_occ_before_side = m_occ as u64;
        let f_location_before_side = f_location;
        for side_byte in 0..char_bytes_per_side {
            for bit_pair in 0..4usize {
                let row_index = side_index
                    .checked_mul(side_gbwt_len)
                    .and_then(|value| value.checked_add(side_byte * 4))
                    .and_then(|value| value.checked_add(bit_pair))
                    .ok_or(ReferenceBuildError::LengthOverflow)?;
                let mut packed_char = 0usize;
                let mut f = false;
                let mut m = false;
                let mut count = true;
                if row_index < gbwt_len {
                    let row = graph
                        .next_row()?
                        .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                    f = row.f;
                    m = row.m;
                    if row.gbwt_char == b'Z' {
                        count = false;
                        let offset = W::from_u64(row_index as u64).ok_or(
                            ReferenceBuildError::IndexWordOverflow {
                                field: "graph GFM zero offset",
                                value: row_index as u64,
                                format,
                            },
                        )?;
                        push_elist(
                            &mut z_offsets,
                            &mut z_offsets_allocated_capacity_len,
                            offset,
                        )?;
                    } else {
                        packed_char = match row.gbwt_char {
                            b'A' => 0,
                            b'C' => 1,
                            b'G' => 2,
                            b'T' => 3,
                            _ => return Err(ReferenceBuildError::InvalidRecordLayout),
                        };
                        base_counts[packed_char] = base_counts[packed_char]
                            .checked_add(1)
                            .ok_or(ReferenceBuildError::LengthOverflow)?;
                    }
                    if m {
                        f_location = graph
                            .next_f_location()?
                            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
                            .into_u64();
                        if m_occ % sample_interval == 0 {
                            write_build_word_to::<W, _>(
                                row.position.into_u64() & word_max,
                                "graph GFM sampled node offset",
                                build_options,
                                secondary,
                                secondary_path,
                                &mut encoded_word,
                            )?;
                            sampled_offsets_written = sampled_offsets_written
                                .checked_add(1)
                                .ok_or(ReferenceBuildError::LengthOverflow)?;
                        }
                    }
                }
                if count {
                    occurrence[packed_char] = occurrence[packed_char]
                        .checked_add(1)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                }
                if m {
                    m_occ = m_occ
                        .checked_add(1)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                }

                side_buffer[side_byte] |= (packed_char as u8) << (bit_pair * 2);
                let f_byte = (side_gbwt_size >> 1) + (side_byte >> 1);
                let bit = bit_pair + ((side_byte & 1) << 2);
                side_buffer[f_byte] |= u8::from(f) << bit;
                let m_byte = f_byte + (side_gbwt_size >> 2);
                side_buffer[m_byte] |= u8::from(m) << bit;
            }
        }

        let counters = [
            f_location_before_side,
            m_occ_before_side,
            occurrence_before_side[0],
            occurrence_before_side[1],
            occurrence_before_side[2],
            occurrence_before_side[3],
        ];
        for (counter_index, value) in counters.into_iter().enumerate() {
            let begin = side_gbwt_size + counter_index * W::WIDTH;
            write_build_word_at::<W>(
                value,
                "graph GFM side counter",
                build_options,
                &mut side_buffer[begin..begin + W::WIDTH],
            )?;
        }
        let image_begin = side_index
            .checked_mul(line_size)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        let image_end = image_begin
            .checked_add(line_size)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
        ftab_image
            .get_mut(image_begin..image_end)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .copy_from_slice(&side_buffer);
        write_build_output(primary, primary_path, &side_buffer)?;
    }
    if graph.next_row()?.is_some()
        || graph.next_f_location()?.is_some()
        || m_occ != num_nodes
        || sampled_offsets_written != expected_offs_len
        || z_offsets.is_empty()
    {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }

    let mut fchr = [zero_word; 5];
    for index in 1..4 {
        base_counts[index] = base_counts[index]
            .checked_add(base_counts[index - 1])
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    for (target, value) in fchr[1..5].iter_mut().zip(base_counts) {
        *target = W::from_u64(value).ok_or(ReferenceBuildError::IndexWordOverflow {
            field: "graph GFM fchr entry",
            value,
            format,
        })?;
    }
    if fchr[4].into_u64() >= gbwt_len as u64 {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }

    let mut lookup_fchr = Vec::new();
    lookup_fchr
        .try_reserve_exact(fchr.len())
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    lookup_fchr.extend_from_slice(&fchr);
    let mut lookup_z_offsets = Vec::new();
    let lookup_z_offsets_allocated_capacity_len = pristine_elist_copy_capacity(z_offsets.len())?;
    lookup_z_offsets
        .try_reserve_exact(lookup_z_offsets_allocated_capacity_len)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    lookup_z_offsets.extend_from_slice(&z_offsets);
    let mut lookup_z_byte_offsets =
        zeroed_index_word_vec::<W>(lookup_z_offsets.len(), "graph GFM zero byte offset", format)?;
    let mut lookup_z_bit_offsets = zeroed_vec::<i32>(lookup_z_offsets.len())?;
    for (index, &offset) in lookup_z_offsets.iter().enumerate() {
        let offset = usize::try_from(offset.into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        let side_number = offset / side_gbwt_len;
        let side_char_offset = offset % side_gbwt_len;
        let side_byte_offset = side_number
            .checked_mul(line_size)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let byte_offset = side_byte_offset
            .checked_add(side_char_offset >> 2)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        lookup_z_byte_offsets[index] =
            W::from_u64(byte_offset as u64).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "graph GFM zero byte offset",
                value: byte_offset as u64,
                format,
            })?;
        lookup_z_bit_offsets[index] = (side_char_offset & 3) as i32;
    }

    let temporary_ftab = {
        let view = GraphGfmFtabView::<W>::new(
            &ftab_image,
            line_size,
            side_gbwt_size,
            side_gbwt_len,
            gbwt_len,
            &lookup_z_offsets,
            &lookup_z_byte_offsets,
            &lookup_z_bit_offsets,
            &lookup_fchr,
        );
        let mut temporary_ftab = Vec::new();
        temporary_ftab
            .try_reserve_exact(ftab_len - 1)
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        for index in 0..ftab_len - 1 {
            let mut query = index;
            let mut range = (0usize, gbwt_len);
            let mut searched = 0usize;
            while searched < ftab_chars {
                let base = query & 3;
                query >>= 2;
                range = view.map_glf(range, base)?;
                if range.0 >= range.1 {
                    break;
                }
                searched += 1;
            }
            if range.0 >= range.1 || searched < ftab_chars {
                let previous = temporary_ftab
                    .last()
                    .map_or(zero_word, |entry: &(W, W)| entry.1);
                temporary_ftab.push((previous, previous));
            } else {
                let low =
                    W::from_u64(range.0 as u64).ok_or(ReferenceBuildError::IndexWordOverflow {
                        field: "graph GFM temporary ftab low",
                        value: range.0 as u64,
                        format,
                    })?;
                let high =
                    W::from_u64(range.1 as u64).ok_or(ReferenceBuildError::IndexWordOverflow {
                        field: "graph GFM temporary ftab high",
                        value: range.1 as u64,
                        format,
                    })?;
                temporary_ftab.push((low, high));
            }
        }
        temporary_ftab
    };
    let temporary_ftab_allocated_capacity_len = temporary_ftab.len();
    let final_ftab_preallocated_len = ftab.len();
    let final_ftab_packed_image_overlap_len = ftab_image.len();
    let final_ftab_temporary_overlap_len = temporary_ftab.len();
    let lookup_fchr_len = lookup_fchr.len();
    let lookup_z_offsets_len = lookup_z_offsets.len();
    let lookup_z_byte_offsets_len = lookup_z_byte_offsets.len();
    let lookup_z_bit_offsets_len = lookup_z_bit_offsets.len();
    let ftab_image_len = ftab_image.len();
    drop(ftab_image);
    drop(lookup_fchr);
    drop(lookup_z_offsets);
    drop(lookup_z_byte_offsets);
    drop(lookup_z_bit_offsets);

    let eftab_len = temporary_ftab
        .windows(2)
        .filter(|entries| entries[0].1 != entries[1].0)
        .count()
        .checked_mul(2)
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    let eftab_bound = u64::try_from(gbwt_len)
        .map_err(|_| ReferenceBuildError::LengthOverflow)?
        .checked_add(
            u64::try_from(eftab_len >> 1).map_err(|_| ReferenceBuildError::LengthOverflow)?,
        )
        .ok_or(ReferenceBuildError::LengthOverflow)?;
    if eftab_bound > word_max {
        return Err(ReferenceBuildError::IndexWordOverflow {
            field: "graph GFM length plus eftab entries",
            value: eftab_bound,
            format,
        });
    }
    let eftab_allocated_capacity_len = pristine_elist_resize_capacity(eftab_len)?;
    let mut eftab = Vec::new();
    eftab
        .try_reserve_exact(eftab_allocated_capacity_len)
        .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    eftab.resize(eftab_len, zero_word);
    ftab[0] = temporary_ftab[0].0;
    ftab[1] = temporary_ftab[0].1;
    let mut eftab_cursor = 0usize;
    for index in 1..ftab_len - 1 {
        if ftab[index] != temporary_ftab[index].0 {
            let low = ftab[index];
            let high = temporary_ftab[index].0;
            let low_value = low.into_u64();
            let high_value = high.into_u64();
            if low_value > high_value.saturating_add(4) {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            let target = eftab_cursor
                .checked_mul(2)
                .ok_or(ReferenceBuildError::AllocationOverflow)?;
            let target_next = target
                .checked_add(1)
                .ok_or(ReferenceBuildError::AllocationOverflow)?;
            if target_next >= eftab.len() {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            eftab[target] = low;
            eftab[target_next] = high;
            let pointer = word_max ^ eftab_cursor as u64;
            ftab[index] = W::from_u64(pointer).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "graph GFM eftab pointer",
                value: pointer,
                format,
            })?;
            eftab_cursor += 1;
        }
        ftab[index + 1] = temporary_ftab[index].1;
    }
    if eftab_cursor.checked_mul(2) != Some(eftab_len) {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }

    write_build_word_to::<W, _>(
        z_offsets.len() as u64,
        "graph GFM zero-offset count",
        build_options,
        primary,
        primary_path,
        &mut encoded_word,
    )?;
    for &offset in &z_offsets {
        write_build_word_to::<W, _>(
            offset.into_u64(),
            "graph GFM zero offset",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }
    for value in fchr {
        write_build_word_to::<W, _>(
            value.into_u64(),
            "graph GFM fchr entry",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }
    for value in ftab {
        write_build_word_to::<W, _>(
            value.into_u64(),
            "graph GFM ftab entry",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }
    for value in eftab {
        write_build_word_to::<W, _>(
            value.into_u64(),
            "graph GFM eftab entry",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }

    Ok(GfmBodyStreamStats {
        gbwt_len: gbwt_len as u64,
        num_nodes: num_nodes as u64,
        eftab_len: eftab_len as u64,
        gbwt_total_len,
        side_buffer_len: side_buffer.len(),
        ftab_image_len,
        ftab_image_allocated_capacity_len: ftab_image_len,
        temporary_ftab_entry_width: W::WIDTH * 2,
        final_ftab_word_width: W::WIDTH,
        final_ftab_preallocated_len,
        side_buffer_allocated_capacity_len,
        final_ftab_allocated_capacity_len,
        temporary_ftab_allocated_capacity_len,
        eftab_allocated_capacity_len,
        source_allocation_category: GFM_ELIST_ALLOCATION_CATEGORY,
        final_ftab_packed_image_overlap_len,
        final_ftab_temporary_overlap_len,
        lookup_fchr_len,
        lookup_fchr_allocated_capacity_len: lookup_fchr_len,
        z_offsets_len: z_offsets.len(),
        z_offsets_allocated_capacity_len,
        lookup_z_offsets_allocated_capacity_len,
        lookup_z_byte_offsets_allocated_capacity_len: lookup_z_byte_offsets_len,
        lookup_z_bit_offsets_allocated_capacity_len: lookup_z_bit_offsets_len,
        z_offsets_allocation_category: 0,
        lookup_z_offsets_len,
        lookup_z_byte_offsets_len,
        lookup_z_bit_offsets_len,
        lookup_z_word_width: W::WIDTH,
        lookup_z_bit_width: std::mem::size_of::<i32>(),
        suffix_validation_bitmap_len: 0,
        sampled_offsets_written,
    })
}

#[derive(Debug, Copy, Clone)]
struct GraphGfmLocus {
    side_start: usize,
    side_number: usize,
    char_offset: usize,
    byte: usize,
    bit: usize,
}

struct GraphGfmFtabView<'a, W: IndexWord> {
    image: &'a [u8],
    line_size: usize,
    side_gbwt_size: usize,
    side_gbwt_len: usize,
    gbwt_len: usize,
    z_offsets: &'a [W],
    z_byte_offsets: &'a [W],
    z_bit_offsets: &'a [i32],
    fchr: &'a [W],
    word: std::marker::PhantomData<W>,
}

impl<'a, W: IndexWord> GraphGfmFtabView<'a, W> {
    fn new(
        image: &'a [u8],
        line_size: usize,
        side_gbwt_size: usize,
        side_gbwt_len: usize,
        gbwt_len: usize,
        z_offsets: &'a [W],
        z_byte_offsets: &'a [W],
        z_bit_offsets: &'a [i32],
        fchr: &'a [W],
    ) -> Self {
        Self {
            image,
            line_size,
            side_gbwt_size,
            side_gbwt_len,
            gbwt_len,
            z_offsets,
            z_byte_offsets,
            z_bit_offsets,
            fchr,
            word: std::marker::PhantomData,
        }
    }

    fn map_glf(
        &self,
        range: (usize, usize),
        base: usize,
    ) -> Result<(usize, usize), ReferenceBuildError> {
        if base >= 4 || range.0 > range.1 || range.1 > self.gbwt_len {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let mut top = self.map_lf(range.0, base)?;
        let mut bot = self.map_lf(range.1, base)?;
        if top
            .checked_add(1)
            .is_none_or(|value| value >= self.gbwt_len)
            || top >= bot
        {
            return Ok((0, 0));
        }

        let top_locus = self.locus(top + 1, true)?;
        let node_top = self
            .rank_m(&top_locus)?
            .checked_sub(1)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let (mut top_f_location, top_m_occurrence) =
            self.preceding_fm_checkpoint(&top_locus, node_top)?;
        if top_m_occurrence > 0 {
            top_f_location = top_f_location
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        let node_top_next = node_top
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        top = if node_top_next > top_m_occurrence {
            self.select_f(top_f_location, node_top_next - top_m_occurrence)?
        } else {
            top_f_location
        };

        let bot_locus = self.locus(bot, true)?;
        let node_bot = self.rank_m(&bot_locus)?;
        let (mut bot_f_location, bot_m_occurrence) = self.fm_checkpoint(&bot_locus)?;
        if bot_m_occurrence > 0 {
            bot_f_location = bot_f_location
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        let node_bot_next = node_bot
            .checked_add(1)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        bot = if node_bot_next > bot_m_occurrence {
            self.select_f(bot_f_location, node_bot_next - bot_m_occurrence)?
        } else {
            bot_f_location
        };
        if node_bot < node_top || bot < top || node_bot - node_top > bot - top {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        Ok((top, bot))
    }

    fn map_lf(&self, row: usize, base: usize) -> Result<usize, ReferenceBuildError> {
        let locus = self.locus(row, false)?;
        let within_side = self.count_base_before(&locus, base)?;
        let side_count = self.side_word(&locus, 2 + base)?;
        let fchr = usize::try_from(self.fchr[base].into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
        fchr.checked_add(side_count)
            .and_then(|value| value.checked_add(within_side))
            .ok_or(ReferenceBuildError::LengthOverflow)
    }

    fn rank_m(&self, locus: &GraphGfmLocus) -> Result<usize, ReferenceBuildError> {
        self.side_word(locus, 1)?
            .checked_add(self.count_bits_before(locus, false)?)
            .ok_or(ReferenceBuildError::LengthOverflow)
    }

    fn preceding_fm_checkpoint(
        &self,
        locus: &GraphGfmLocus,
        node_top: usize,
    ) -> Result<(usize, usize), ReferenceBuildError> {
        let mut side_start = locus.side_start;
        loop {
            let f_location = self.word_at(side_start + self.side_gbwt_size)?;
            let m_occurrence = self.word_at(side_start + self.side_gbwt_size + W::WIDTH)?;
            if m_occurrence <= node_top {
                return Ok((f_location, m_occurrence));
            }
            side_start = side_start
                .checked_sub(self.line_size)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        }
    }

    fn fm_checkpoint(&self, locus: &GraphGfmLocus) -> Result<(usize, usize), ReferenceBuildError> {
        Ok((self.side_word(locus, 0)?, self.side_word(locus, 1)?))
    }

    fn select_f(&self, start: usize, mut count: usize) -> Result<usize, ReferenceBuildError> {
        if count == 0 || start >= self.gbwt_len {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let mut locus = self.locus(start, true)?;
        loop {
            let side = self.side_slice(&locus)?;
            let f_start = self.side_gbwt_size >> 1;
            let f_bytes = side
                .get(f_start..f_start + (self.side_gbwt_size >> 2))
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            let side_row_start = locus
                .side_number
                .checked_mul(self.side_gbwt_len)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let rows_in_side = self
                .gbwt_len
                .saturating_sub(side_row_start)
                .min(self.side_gbwt_len);
            let mut byte = locus.byte;
            let mut bit = locus.bit;
            while byte.checked_mul(8).is_some_and(|row| row < rows_in_side) {
                let available = rows_in_side.saturating_sub(byte * 8).min(8);
                let value = *f_bytes
                    .get(byte)
                    .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
                while bit < available {
                    if (value >> bit) & 1 != 0 {
                        count -= 1;
                        if count == 0 {
                            return side_row_start
                                .checked_add(byte * 8 + bit)
                                .ok_or(ReferenceBuildError::LengthOverflow);
                        }
                    }
                    bit += 1;
                }
                byte += 1;
                bit = 0;
            }
            let next_side = locus
                .side_number
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let next_row = next_side
                .checked_mul(self.side_gbwt_len)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            if next_row >= self.gbwt_len {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            locus = self.locus(next_row, true)?;
        }
    }

    fn count_base_before(
        &self,
        locus: &GraphGfmLocus,
        base: usize,
    ) -> Result<usize, ReferenceBuildError> {
        let side = self.side_slice(locus)?;
        let bytes = side
            .get(..locus.byte)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let mut count = 0usize;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes(
                chunk
                    .try_into()
                    .map_err(|_| ReferenceBuildError::InvalidRecordLayout)?,
            );
            count = count
                .checked_add(graph_count_base_in_u64(base, word) as usize)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        for &byte in chunks.remainder() {
            count = count
                .checked_add(graph_count_base_in_byte(base, byte, 4))
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        if locus.bit > 0 {
            let byte = *side
                .get(locus.byte)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            count = count
                .checked_add(graph_count_base_in_byte(base, byte, locus.bit))
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        if base == 0 {
            if self.z_offsets.len() != self.z_byte_offsets.len()
                || self.z_offsets.len() != self.z_bit_offsets.len()
            {
                return Err(ReferenceBuildError::InvalidRecordLayout);
            }
            let current_byte = locus
                .side_start
                .checked_add(locus.byte)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
            let mut adjustment = 0usize;
            for (&byte_offset, &bit_offset) in self.z_byte_offsets.iter().zip(self.z_bit_offsets) {
                let byte_offset = usize::try_from(byte_offset.into_u64())
                    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
                let bit_offset = usize::try_from(bit_offset)
                    .map_err(|_| ReferenceBuildError::InvalidRecordLayout)?;
                if locus.side_start <= byte_offset
                    && current_byte >= byte_offset
                    && (current_byte > byte_offset || locus.bit > bit_offset)
                {
                    adjustment = adjustment
                        .checked_add(1)
                        .ok_or(ReferenceBuildError::LengthOverflow)?;
                }
            }
            count = count
                .checked_sub(adjustment)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        }
        Ok(count)
    }

    fn count_bits_before(
        &self,
        locus: &GraphGfmLocus,
        f_bits: bool,
    ) -> Result<usize, ReferenceBuildError> {
        let bit_start = if f_bits {
            self.side_gbwt_size >> 1
        } else {
            self.side_gbwt_size - (self.side_gbwt_size >> 2)
        };
        let side = self.side_slice(locus)?;
        let bits = side
            .get(bit_start..)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let mut count = bits
            .get(..locus.byte)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?
            .iter()
            .try_fold(0usize, |count, byte| {
                count
                    .checked_add(byte.count_ones() as usize)
                    .ok_or(ReferenceBuildError::LengthOverflow)
            })?;
        if locus.bit > 0 {
            let byte = *bits
                .get(locus.byte)
                .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
            let mask = (1u16 << locus.bit) - 1;
            count = count
                .checked_add((u16::from(byte) & mask).count_ones() as usize)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        Ok(count)
    }

    fn side_word(
        &self,
        locus: &GraphGfmLocus,
        counter: usize,
    ) -> Result<usize, ReferenceBuildError> {
        let offset = locus
            .side_start
            .checked_add(self.side_gbwt_size)
            .and_then(|value| value.checked_add(counter.checked_mul(W::WIDTH)?))
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        self.word_at(offset)
    }

    fn word_at(&self, offset: usize) -> Result<usize, ReferenceBuildError> {
        let end = offset
            .checked_add(W::WIDTH)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let bytes = self
            .image
            .get(offset..end)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        usize::try_from(W::decode(bytes, native_endian()).into_u64())
            .map_err(|_| ReferenceBuildError::AllocationOverflow)
    }

    fn locus(&self, row: usize, bits: bool) -> Result<GraphGfmLocus, ReferenceBuildError> {
        if row > self.gbwt_len || self.side_gbwt_len == 0 {
            return Err(ReferenceBuildError::InvalidRecordLayout);
        }
        let side_number = row / self.side_gbwt_len;
        let char_offset = row % self.side_gbwt_len;
        let side_start = side_number
            .checked_mul(self.line_size)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        let side_end = side_start
            .checked_add(self.line_size)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        self.image
            .get(side_start..side_end)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)?;
        let divisor = if bits { 8 } else { 4 };
        Ok(GraphGfmLocus {
            side_start,
            side_number,
            char_offset,
            byte: char_offset / divisor,
            bit: char_offset % divisor,
        })
    }

    fn side_slice(&self, locus: &GraphGfmLocus) -> Result<&'a [u8], ReferenceBuildError> {
        let side_end = locus
            .side_start
            .checked_add(self.line_size)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        self.image
            .get(locus.side_start..side_end)
            .ok_or(ReferenceBuildError::InvalidRecordLayout)
    }
}

fn graph_count_base_in_byte(base: usize, mut byte: u8, pairs: usize) -> usize {
    let mut count = 0usize;
    for _ in 0..pairs {
        count += usize::from(usize::from(byte & 3) == base);
        byte >>= 2;
    }
    count
}

fn graph_count_base_in_u64(base: usize, word: u64) -> u32 {
    const TABLE: [u64; 4] = [
        0xffff_ffff_ffff_ffff,
        0xaaaa_aaaa_aaaa_aaaa,
        0x5555_5555_5555_5555,
        0,
    ];
    let different = word ^ TABLE[base];
    let high = (different >> 1) & 0x5555_5555_5555_5555;
    (different & high).count_ones()
}

fn local_join_metadata_bytes(
    window: &LocalGfmWindow,
    options: ReferenceBuildOptions,
) -> Result<Vec<u8>, ReferenceBuildError> {
    let mut fragments = Vec::new();
    let mut joined_offset = 0u64;
    let mut reference_offset = 0u64;
    let mut pattern_count = 0usize;
    for record in &window.records {
        if record.first && record.len != 0 {
            pattern_count = pattern_count
                .checked_add(1)
                .ok_or(ReferenceBuildError::LengthOverflow)?;
        }
        reference_offset = reference_offset
            .checked_add(record.off)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        if record.len == 0 {
            continue;
        }
        fragments.push(ReferenceFragmentStart {
            joined_offset,
            reference_id: 0,
            reference_offset,
        });
        joined_offset = joined_offset
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
        reference_offset = reference_offset
            .checked_add(record.len)
            .ok_or(ReferenceBuildError::LengthOverflow)?;
    }
    if joined_offset != window.unambiguous_len
        || fragments.is_empty()
        || pattern_count != 1
        || !window.records.first().is_some_and(|record| record.first)
    {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    ReferenceJoinMetadata {
        options,
        pattern_lengths: vec![window.index_size],
        fragments,
    }
    .bytes_with_word::<u16>()
}

/// The `count` bases of a two-bit `text` at `start` as one integer, first
/// base most significant: the ftab prefix of the suffix at `start`. `None`
/// when the caller has to read the bases one at a time.
fn keyed_leading_bases(
    text: &(impl DnaText + ?Sized),
    start: usize,
    count: usize,
) -> Option<usize> {
    let key_bases = crate::suffix_array::PREFIX_KEY_BASES;
    let keyed = text.is_two_bit()
        && (1..=key_bases).contains(&count)
        && start
            .checked_add(key_bases)
            .is_some_and(|end| end <= text.len());
    keyed.then(|| (text.prefix_key(start) >> (2 * (key_bases - count))) as usize)
}

fn write_local_linear_gfm_body_with_word<I: IndexWord, F, W1: Write + ?Sized, W2: Write + ?Sized>(
    text: &(impl DnaText + ?Sized),
    line_rate: i32,
    off_rate: i32,
    ftab_chars: i32,
    build_options: ReferenceBuildOptions,
    next_suffix: &mut F,
    primary: &mut W1,
    primary_path: &Path,
    secondary: &mut W2,
    secondary_path: &Path,
) -> Result<GfmBodyStreamStats, ReferenceBuildError>
where
    F: FnMut() -> Result<Option<u64>, ReferenceBuildError>,
{
    let joined_len = text.len();
    let linear_len = joined_len
        .checked_add(1)
        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
    if I::from_u64(linear_len as u64).is_none() {
        return Err(ReferenceBuildError::IndexWordOverflow {
            field: "linear GFM row count",
            value: linear_len as u64,
            format: build_options.format,
        });
    }
    let ftab_chars = usize::try_from(ftab_chars)
        .map_err(|_| ReferenceBuildError::UnsupportedGfmLayout("ftabChars must be positive"))?;
    if ftab_chars == 0 || ftab_chars > 16 {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "linear GFM ftabChars must be in 1..=16",
        ));
    }
    let expected_eftab_len = ftab_chars
        .checked_mul(2)
        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
    let line_rate = u32::try_from(line_rate).map_err(|_| {
        ReferenceBuildError::UnsupportedGfmLayout("lineRate must be greater than 3")
    })?;
    if !(4..32).contains(&line_rate) {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "lineRate must be in 4..32",
        ));
    }
    let off_rate = u32::try_from(off_rate)
        .map_err(|_| ReferenceBuildError::UnsupportedGfmLayout("offRate must be non-negative"))?;
    if off_rate >= usize::BITS {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "offRate exceeds the host address width",
        ));
    }

    let line_size = 1usize
        .checked_shl(line_rate)
        .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
    let counter_size = I::WIDTH
        .checked_mul(4)
        .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
    let side_gbwt_size =
        line_size
            .checked_sub(counter_size)
            .ok_or(ReferenceBuildError::UnsupportedGfmLayout(
                "line size is too small for four occurrence counters",
            ))?;
    if side_gbwt_size == 0 {
        return Err(ReferenceBuildError::UnsupportedGfmLayout(
            "line size leaves no bytes for the GBWT side image",
        ));
    }
    let gbwt_size = linear_len
        .checked_div(4)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
    let num_sides = gbwt_size
        .checked_add(side_gbwt_size - 1)
        .and_then(|value| value.checked_div(side_gbwt_size))
        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
    let gbwt_total_len = num_sides
        .checked_mul(line_size)
        .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
    let ftab_shift = u32::try_from(
        ftab_chars
            .checked_mul(2)
            .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?,
    )
    .map_err(|_| ReferenceBuildError::AllocationOverflow)?;
    let ftab_len = 1usize
        .checked_shl(ftab_shift)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
    let sample_interval = 1usize
        .checked_shl(off_rate)
        .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
    let expected_offs_len = linear_len
        .checked_add(sample_interval - 1)
        .and_then(|value| value.checked_div(sample_interval))
        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;

    let ftab_allocated_capacity_len = pristine_elist_resize_capacity(ftab_len)?;
    let absorb_ftab_allocated_capacity_len = pristine_elist_resize_capacity(ftab_len)?;
    let side_buffer_allocated_capacity_len = pristine_elist_resize_capacity(line_size)?;
    let mut ftab = zeroed_index_word_elist_vec::<I>(
        ftab_len,
        ftab_allocated_capacity_len,
        "local linear GFM ftab word",
        build_options.format,
    )?;
    let mut absorb_ftab = zeroed_elist_vec::<u8>(ftab_len, absorb_ftab_allocated_capacity_len)?;
    // Match pinned linear allocation order for the fixed-width local consumer.
    let mut side_buffer = zeroed_elist_vec::<u8>(line_size, side_buffer_allocated_capacity_len)?;
    let mut sampled_offsets_written = 0usize;
    let mut encoded_word = Vec::with_capacity(I::WIDTH);
    let mut occurrence = [0u64; 4];
    let mut base_counts = [0u64; 4];
    let mut z_offsets = Vec::new();
    let mut z_offsets_allocated_capacity_len = 0usize;
    let mut absorb_count = 0u8;
    #[cfg(debug_assertions)]
    let mut last_suffix_prefix = 0usize;

    for side_index in 0..num_sides {
        side_buffer.fill(0);
        let occurrence_before_side = occurrence;
        for side_byte in 0..side_gbwt_size {
            let mut packed = 0u8;
            for bit_pair in 0..4usize {
                let row = side_index
                    .checked_mul(side_gbwt_size)
                    .and_then(|value| value.checked_add(side_byte))
                    .and_then(|value| value.checked_mul(4))
                    .and_then(|value| value.checked_add(bit_pair))
                    .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                let mut bwt_char = 0usize;
                let mut count = true;
                if row < linear_len {
                    let suffix =
                        next_suffix()?.ok_or_else(|| ReferenceBuildError::InvalidSuffixArray)?;
                    let suffix = usize::try_from(suffix)
                        .map_err(|_| ReferenceBuildError::InvalidSuffixArray)?;
                    if suffix >= linear_len {
                        return Err(ReferenceBuildError::InvalidSuffixArray);
                    }
                    if suffix == 0 {
                        count = false;
                        let offset = I::from_u64(row as u64).ok_or(
                            ReferenceBuildError::IndexWordOverflow {
                                field: "local linear GFM zero offset",
                                value: row as u64,
                                format: build_options.format,
                            },
                        )?;
                        push_elist(
                            &mut z_offsets,
                            &mut z_offsets_allocated_capacity_len,
                            offset,
                        )?;
                        if z_offsets.len() != 1 {
                            return Err(ReferenceBuildError::InvalidSuffixArray);
                        }
                    } else {
                        bwt_char = text.base(suffix - 1) as usize;
                        if bwt_char >= 4 {
                            return Err(ReferenceBuildError::InvalidSuffixArray);
                        }
                        base_counts[bwt_char] = base_counts[bwt_char]
                            .checked_add(1)
                            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                    }

                    let suffix_len = joined_len - suffix;
                    if suffix_len >= ftab_chars {
                        let suffix_prefix = match keyed_leading_bases(text, suffix, ftab_chars) {
                            Some(suffix_prefix) => suffix_prefix,
                            None => {
                                let mut suffix_prefix = 0usize;
                                for offset in 0..ftab_chars {
                                    let base = text.base(suffix + offset);
                                    if base >= 4 {
                                        return Err(ReferenceBuildError::InvalidSuffixArray);
                                    }
                                    suffix_prefix = suffix_prefix
                                        .checked_shl(2)
                                        .and_then(|value| value.checked_add(base as usize))
                                        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                                }
                                suffix_prefix
                            }
                        };
                        #[cfg(debug_assertions)]
                        {
                            if last_suffix_prefix > 0 {
                                debug_assert!(suffix_prefix >= last_suffix_prefix);
                            }
                            last_suffix_prefix = suffix_prefix;
                        }
                        let entry = suffix_prefix
                            .checked_add(1)
                            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                        let count = ftab[entry]
                            .into_u64()
                            .checked_add(1)
                            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                        ftab[entry] =
                            I::from_u64(count).ok_or(ReferenceBuildError::IndexWordOverflow {
                                field: "local linear GFM ftab count",
                                value: count,
                                format: build_options.format,
                            })?;
                        if absorb_count != 0 {
                            absorb_ftab[suffix_prefix] = absorb_count;
                            absorb_count = 0;
                        }
                    } else {
                        absorb_count = absorb_count.checked_add(1).ok_or(
                            ReferenceBuildError::UnsupportedGfmLayout(
                                "more than 255 adjacent short suffixes require absorption",
                            ),
                        )?;
                    }

                    if row % sample_interval == 0 {
                        write_build_word_to::<I, _>(
                            suffix as u64,
                            "sampled suffix-array offset",
                            build_options,
                            secondary,
                            secondary_path,
                            &mut encoded_word,
                        )?;
                        sampled_offsets_written = sampled_offsets_written
                            .checked_add(1)
                            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                    }
                }
                if count {
                    occurrence[bwt_char] = occurrence[bwt_char]
                        .checked_add(1)
                        .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
                }
                packed |= (bwt_char as u8) << (bit_pair * 2);
            }
            side_buffer[side_byte] = packed;
        }
        let counters_start = side_gbwt_size;
        for (counter_index, &value) in occurrence_before_side.iter().enumerate() {
            write_build_word_at::<I>(
                value,
                "GFM side occurrence count",
                build_options,
                &mut side_buffer[counters_start + counter_index * I::WIDTH
                    ..counters_start + (counter_index + 1) * I::WIDTH],
            )?;
        }
        write_build_output(primary, primary_path, &side_buffer)?;
    }
    if next_suffix()?.is_some() {
        return Err(ReferenceBuildError::InvalidSuffixArray);
    }
    if absorb_count != 0 {
        absorb_ftab[ftab_len - 1] = absorb_count;
    }
    if sampled_offsets_written != expected_offs_len {
        return Err(ReferenceBuildError::InvalidSuffixArray);
    }
    let z_offset = z_offsets
        .first()
        .ok_or_else(|| ReferenceBuildError::InvalidSuffixArray)?
        .into_u64();

    let mut fchr = [0u64; 5];
    for index in 1..4 {
        base_counts[index] = base_counts[index]
            .checked_add(base_counts[index - 1])
            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
    }
    fchr[1..5].copy_from_slice(&base_counts);

    let eftab_allocated_capacity_len = pristine_elist_resize_capacity(expected_eftab_len)?;
    let mut eftab = zeroed_index_word_elist_vec::<I>(
        expected_eftab_len,
        eftab_allocated_capacity_len,
        "local linear GFM eftab word",
        build_options.format,
    )?;
    let word_bits = I::WIDTH
        .checked_mul(8)
        .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
    let word_max = if word_bits == 64 {
        u64::MAX
    } else {
        1u64.checked_shl(word_bits as u32)
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?
    };
    let mut eftab_cursor = 0usize;
    let mut previous_high = ftab[0];
    for index in 1..ftab_len {
        let low_value = ftab[index]
            .into_u64()
            .checked_add(previous_high.into_u64())
            .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
        let low = I::from_u64(low_value).ok_or(ReferenceBuildError::IndexWordOverflow {
            field: "local linear GFM ftab prefix",
            value: low_value,
            format: build_options.format,
        })?;
        if absorb_ftab[index] != 0 {
            let high_value = low_value
                .checked_add(absorb_ftab[index] as u64)
                .ok_or_else(|| ReferenceBuildError::LengthOverflow)?;
            let high = I::from_u64(high_value).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "local linear GFM absorbed ftab high",
                value: high_value,
                format: build_options.format,
            })?;
            let eftab_index = eftab_cursor
                .checked_mul(2)
                .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
            let eftab_next = eftab_index
                .checked_add(1)
                .ok_or_else(|| ReferenceBuildError::AllocationOverflow)?;
            if eftab_next >= eftab.len() {
                return Err(ReferenceBuildError::UnsupportedGfmLayout(
                    "short-suffix absorption exceeds eftab capacity",
                ));
            }
            eftab[eftab_index] = low;
            eftab[eftab_next] = high;
            let pointer = word_max ^ eftab_cursor as u64;
            ftab[index] = I::from_u64(pointer).ok_or(ReferenceBuildError::IndexWordOverflow {
                field: "local linear GFM eftab pointer",
                value: pointer,
                format: build_options.format,
            })?;
            eftab_cursor += 1;
            previous_high = high;
        } else {
            ftab[index] = low;
            previous_high = low;
        }
    }
    if previous_high.into_u64() != linear_len as u64 {
        return Err(ReferenceBuildError::InvalidSuffixArray);
    }

    write_build_word_to::<I, _>(
        1,
        "GFM zero-offset count",
        build_options,
        primary,
        primary_path,
        &mut encoded_word,
    )?;
    write_build_word_to::<I, _>(
        z_offset,
        "GFM zero offset",
        build_options,
        primary,
        primary_path,
        &mut encoded_word,
    )?;
    for &value in &fchr {
        write_build_word_to::<I, _>(
            value,
            "GFM fchr entry",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }
    for &value in &ftab {
        write_build_word_to::<I, _>(
            value.into_u64(),
            "GFM ftab entry",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }
    for &value in &eftab {
        write_build_word_to::<I, _>(
            value.into_u64(),
            "GFM eftab entry",
            build_options,
            primary,
            primary_path,
            &mut encoded_word,
        )?;
    }

    Ok(GfmBodyStreamStats {
        gbwt_len: linear_len as u64,
        num_nodes: linear_len as u64,
        eftab_len: expected_eftab_len as u64,
        gbwt_total_len,
        side_buffer_len: side_buffer.len(),
        ftab_image_len: 0,
        ftab_image_allocated_capacity_len: 0,
        temporary_ftab_entry_width: 0,
        final_ftab_word_width: I::WIDTH,
        final_ftab_preallocated_len: ftab.len(),
        side_buffer_allocated_capacity_len,
        final_ftab_allocated_capacity_len: ftab_allocated_capacity_len,
        temporary_ftab_allocated_capacity_len: 0,
        eftab_allocated_capacity_len,
        source_allocation_category: GFM_ELIST_ALLOCATION_CATEGORY,
        z_offsets_len: z_offsets.len(),
        z_offsets_allocated_capacity_len,
        z_offsets_allocation_category: 0,
        final_ftab_packed_image_overlap_len: 0,
        final_ftab_temporary_overlap_len: 0,
        lookup_fchr_len: 0,
        lookup_fchr_allocated_capacity_len: 0,
        lookup_z_offsets_allocated_capacity_len: 0,
        lookup_z_byte_offsets_allocated_capacity_len: 0,
        lookup_z_bit_offsets_allocated_capacity_len: 0,
        lookup_z_offsets_len: 0,
        lookup_z_byte_offsets_len: 0,
        lookup_z_bit_offsets_len: 0,
        lookup_z_word_width: 0,
        lookup_z_bit_width: 0,
        suffix_validation_bitmap_len: 0,
        sampled_offsets_written,
    })
}

fn encode_i32(value: i32, endian: Endian, output: &mut Vec<u8>) {
    output.extend_from_slice(&encode_i32_bytes(value, endian));
}

fn encode_i32_bytes(value: i32, endian: Endian) -> [u8; 4] {
    match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    }
}

fn encode_u32(value: u32, endian: Endian, output: &mut Vec<u8>) {
    output.extend_from_slice(&match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    });
}

fn encode_u16(value: u16, endian: Endian, output: &mut Vec<u8>) {
    output.extend_from_slice(&match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    });
}

fn encode_u64(value: u64, endian: Endian, output: &mut Vec<u8>) {
    output.extend_from_slice(&match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    });
}

fn write_u64_at(value: u64, endian: Endian, output: &mut [u8]) {
    debug_assert_eq!(output.len(), 8);
    output.copy_from_slice(&match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    });
}

const fn native_endian() -> Endian {
    if cfg!(target_endian = "little") {
        Endian::Little
    } else {
        Endian::Big
    }
}

fn encode_build_word<I: IndexWord>(
    value: u64,
    field: &'static str,
    options: ReferenceBuildOptions,
    output: &mut Vec<u8>,
) -> Result<(), ReferenceBuildError> {
    let value = I::from_u64(value).ok_or(ReferenceBuildError::IndexWordOverflow {
        field,
        value,
        format: options.format,
    })?;
    value.encode(options.endian, output);
    Ok(())
}

fn write_build_output<W: Write + ?Sized>(
    output: &mut W,
    path: &Path,
    bytes: &[u8],
) -> Result<(), ReferenceBuildError> {
    output
        .write_all(bytes)
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn stream_position_build_output<W: Seek + ?Sized>(
    output: &mut W,
    path: &Path,
) -> Result<u64, ReferenceBuildError> {
    output
        .stream_position()
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn seek_build_output<W: Seek + ?Sized>(
    output: &mut W,
    path: &Path,
    position: u64,
) -> Result<(), ReferenceBuildError> {
    output
        .seek(SeekFrom::Start(position))
        .map(|_| ())
        .map_err(|source| ReferenceBuildError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn write_build_word_to<I: IndexWord, W: Write + ?Sized>(
    value: u64,
    field: &'static str,
    options: ReferenceBuildOptions,
    output: &mut W,
    path: &Path,
    scratch: &mut Vec<u8>,
) -> Result<(), ReferenceBuildError> {
    scratch.clear();
    encode_build_word::<I>(value, field, options, scratch)?;
    write_build_output(output, path, scratch)
}

fn write_build_word_at<I: IndexWord>(
    value: u64,
    field: &'static str,
    options: ReferenceBuildOptions,
    output: &mut [u8],
) -> Result<(), ReferenceBuildError> {
    if output.len() != I::WIDTH {
        return Err(ReferenceBuildError::InvalidRecordLayout);
    }
    let mut encoded = Vec::with_capacity(I::WIDTH);
    encode_build_word::<I>(value, field, options, &mut encoded)?;
    output.copy_from_slice(&encoded);
    Ok(())
}

fn zeroed_vec<T: Default + Clone>(length: usize) -> Result<Vec<T>, ReferenceBuildError> {
    let mut output = Vec::new();
    try_reserve_vec(&mut output, length)?;
    output.resize(length, T::default());
    Ok(output)
}

const GFM_ELIST_INITIAL_CAPACITY: usize = 128;
/// Pinned `EBWT_CAT`; used by the static GFM `EList` tables below.
const GFM_ELIST_ALLOCATION_CATEGORY: usize = 1;

fn reference_graph_predicted_capacity(length: u64) -> Result<usize, ReferenceBuildError> {
    let numerator = length
        .checked_mul(6)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    usize::try_from(numerator / 5).map_err(|_| ReferenceBuildError::AllocationOverflow)
}

fn pristine_elist_capacity_after_pushes(
    initial: usize,
    final_len: usize,
) -> Result<usize, ReferenceBuildError> {
    let mut capacity = initial;
    while capacity < final_len {
        capacity = pristine_elist_push_capacity(capacity)?;
    }
    Ok(capacity)
}

/// Capacity selected by a fresh pinned `EList<T, 128>::resize(requested)`.
/// This models the source's logical element capacity; it is neither an
/// allocator-address oracle nor a measured-RSS result.
fn pristine_elist_resize_capacity(requested: usize) -> Result<usize, ReferenceBuildError> {
    if requested == 0 {
        return Ok(0);
    }
    if requested <= GFM_ELIST_INITIAL_CAPACITY {
        return Ok(GFM_ELIST_INITIAL_CAPACITY);
    }

    let mut capacity = GFM_ELIST_INITIAL_CAPACITY
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    while capacity < requested {
        capacity = capacity
            .checked_mul(2)
            .ok_or(ReferenceBuildError::AllocationOverflow)?;
    }
    Ok(capacity)
}

fn pristine_elist_push_capacity(current: usize) -> Result<usize, ReferenceBuildError> {
    current
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(ReferenceBuildError::AllocationOverflow)
}

fn push_elist<T>(
    values: &mut Vec<T>,
    capacity: &mut usize,
    value: T,
) -> Result<(), ReferenceBuildError> {
    if values.is_empty() && *capacity == 0 {
        try_reserve_vec(values, GFM_ELIST_INITIAL_CAPACITY)?;
        *capacity = GFM_ELIST_INITIAL_CAPACITY;
    } else if values.len() == *capacity {
        let next = pristine_elist_push_capacity(*capacity)?;
        try_reserve_vec(values, next - values.len())?;
        *capacity = next;
    }
    values.push(value);
    Ok(())
}

/// A fresh pinned `EList` copy first has capacity 128. For a longer source it
/// performs one `expandNoCopy(source.size() + 1)`, selecting resize-style
/// capacity rather than replaying every source push boundary.
fn pristine_elist_copy_capacity(source_len: usize) -> Result<usize, ReferenceBuildError> {
    if source_len == 0 {
        return Ok(0);
    }
    if source_len <= GFM_ELIST_INITIAL_CAPACITY {
        return Ok(GFM_ELIST_INITIAL_CAPACITY);
    }
    let requested = source_len
        .checked_add(1)
        .ok_or(ReferenceBuildError::AllocationOverflow)?;
    pristine_elist_resize_capacity(requested)
}

/// Reserve the source-selected `EList` capacity while exposing only `length`
/// initialized elements to the GFM algorithms.
fn zeroed_elist_vec<T: Default + Clone>(
    length: usize,
    capacity: usize,
) -> Result<Vec<T>, ReferenceBuildError> {
    if capacity < length {
        return Err(ReferenceBuildError::AllocationOverflow);
    }
    let mut output = Vec::new();
    try_reserve_vec(&mut output, capacity)?;
    output.resize(length, T::default());
    Ok(output)
}

fn zeroed_index_word_vec<I: IndexWord>(
    length: usize,
    field: &'static str,
    format: IndexFormat,
) -> Result<Vec<I>, ReferenceBuildError> {
    let zero = I::from_u64(0).ok_or(ReferenceBuildError::IndexWordOverflow {
        field,
        value: 0,
        format,
    })?;
    let mut output = Vec::new();
    try_reserve_vec(&mut output, length)?;
    output.resize(length, zero);
    Ok(output)
}

fn zeroed_index_word_elist_vec<I: IndexWord>(
    length: usize,
    capacity: usize,
    field: &'static str,
    format: IndexFormat,
) -> Result<Vec<I>, ReferenceBuildError> {
    if capacity < length {
        return Err(ReferenceBuildError::AllocationOverflow);
    }
    let zero = I::from_u64(0).ok_or(ReferenceBuildError::IndexWordOverflow {
        field,
        value: 0,
        format,
    })?;
    let mut output = Vec::new();
    try_reserve_vec(&mut output, capacity)?;
    output.resize(length, zero);
    Ok(output)
}

fn reference_path(basename: &Path, part: u8, format: IndexFormat) -> PathBuf {
    let mut path = OsString::from(basename.as_os_str());
    path.push(format!(".{part}.{}", format.extension()));
    PathBuf::from(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_family_allocation_retries_rebuild_every_part_and_clean_workers() {
        let dir = TestDir::new();
        let input = dir.path.join("retry.fa");
        let mut seed = 901u32;
        let mut fasta = b">retry\n".to_vec();
        for _ in 0..8193 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            fasta.push(b"ACGT"[(seed & 3) as usize]);
        }
        fasta.push(b'\n');
        fs::write(&input, fasta).unwrap();
        let reference = ReferenceBuildOptions {
            format: IndexFormat::Small,
            endian: Endian::Little,
        };
        let mut global = GfmBuildOptions::hisat2_defaults(reference.format);
        global.ftab_chars = 4;
        for threads in [1, 2, 8] {
            let baseline = dir.path.join(format!("baseline-{threads}"));
            build_linear_family_with_hooks(
                &[&input],
                reference,
                ReferenceReadOptions::default(),
                global,
                threads,
                LinearSaBuildOptions::default(),
                &baseline,
                &LinearBuildHooks::default(),
            )
            .unwrap();
            for point in [
                LinearBuildPoint::Probe,
                LinearBuildPoint::DifferenceCover,
                LinearBuildPoint::Worker,
                LinearBuildPoint::GlobalArrays,
                LinearBuildPoint::PartialOutput,
            ] {
                if threads == 1 && point == LinearBuildPoint::Worker {
                    continue;
                }
                let destination = dir.path.join(format!("retry-{threads}-{point:?}"));
                let hooks = LinearBuildHooks::failing(
                    point,
                    SuffixArrayBuildError::AllocationFailed,
                    false,
                );
                build_linear_family_with_hooks(
                    &[&input],
                    reference,
                    ReferenceReadOptions::default(),
                    global,
                    threads,
                    LinearSaBuildOptions::default(),
                    &destination,
                    &hooks,
                )
                .unwrap();
                let state = hooks.state.as_ref().unwrap();
                let attempts = state.attempts.lock().unwrap();
                assert_eq!(attempts.len(), 2, "{threads} {point:?}");
                assert!(attempts[1].0 < attempts[0].0);
                assert!(
                    state
                        .temp_paths
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|path| !path.exists())
                );
                if point == LinearBuildPoint::PartialOutput {
                    assert!(state.partial_bytes.load(AtomicOrdering::Relaxed) > 100);
                }
                for part in 1..=8 {
                    assert_eq!(
                        fs::read(reference_path(&destination, part, reference.format)).unwrap(),
                        fs::read(reference_path(&baseline, part, reference.format)).unwrap(),
                        "{threads} {point:?} part {part}"
                    );
                }

                let hooks =
                    LinearBuildHooks::failing(point, SuffixArrayBuildError::AllocationFailed, true);
                let settings = LinearSaBuildOptions {
                    automatic_memory: false,
                    ..Default::default()
                };
                let error = build_linear_family_with_hooks(
                    &[&input],
                    reference,
                    ReferenceReadOptions::default(),
                    global,
                    threads,
                    settings,
                    &destination,
                    &hooks,
                )
                .unwrap_err();
                assert!(error.is_allocation_failure());
                let state = hooks.state.as_ref().unwrap();
                assert_eq!(state.attempts.lock().unwrap().len(), 1);
                assert!(
                    state
                        .temp_paths
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|path| !path.exists())
                );
                assert!(
                    (1..=8)
                        .all(|part| !reference_path(&destination, part, reference.format).exists())
                );
            }
        }
    }

    #[test]
    fn linear_family_never_retries_nonallocation_errors() {
        let dir = TestDir::new();
        let input = dir.path.join("fatal.fa");
        fs::write(&input, format!(">fatal\n{}\n", "ACGT".repeat(512))).unwrap();
        let reference = ReferenceBuildOptions {
            format: IndexFormat::Small,
            endian: Endian::Little,
        };
        for (point, error, skip_hits) in [
            (
                LinearBuildPoint::Probe,
                SuffixArrayBuildError::AllocationOverflow,
                0,
            ),
            (
                LinearBuildPoint::WorkerStart,
                SuffixArrayBuildError::ThreadedBlockWorkerFailed,
                1,
            ),
            (
                LinearBuildPoint::Worker,
                SuffixArrayBuildError::ThreadedBlockIo,
                0,
            ),
            (
                LinearBuildPoint::Worker,
                SuffixArrayBuildError::ThreadedBlockWorkerFailed,
                0,
            ),
            (
                LinearBuildPoint::PartialOutput,
                SuffixArrayBuildError::InvalidSuffixOffset,
                0,
            ),
        ] {
            let destination = dir.path.join(format!("fatal-{point:?}-{error:?}"));
            let hooks = LinearBuildHooks::failing_after(point, error, false, skip_hits);
            let result = build_linear_family_with_hooks(
                &[&input],
                reference,
                ReferenceReadOptions::default(),
                GfmBuildOptions::hisat2_defaults(reference.format),
                2,
                LinearSaBuildOptions::default(),
                &destination,
                &hooks,
            );
            assert!(result.is_err());
            assert!(!result.unwrap_err().is_allocation_failure());
            let state = hooks.state.as_ref().unwrap();
            assert_eq!(state.attempts.lock().unwrap().len(), 1);
            assert!(state.hits.load(AtomicOrdering::Relaxed) > skip_hits);
            assert!(
                state
                    .temp_paths
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|path| !path.exists())
            );
            assert!(
                (1..=8).all(|part| !reference_path(&destination, part, reference.format).exists())
            );
        }
    }

    #[test]
    fn linear_family_exhausted_allocation_retries_remove_partial_outputs() {
        let dir = TestDir::new();
        let input = dir.path.join("exhaust.fa");
        fs::write(&input, format!(">exhaust\n{}\n", "ACGT".repeat(1024))).unwrap();
        let reference = ReferenceBuildOptions {
            format: IndexFormat::Small,
            endian: Endian::Little,
        };
        let mut global = GfmBuildOptions::hisat2_defaults(reference.format);
        global.ftab_chars = 4;
        for threads in [1, 2] {
            let destination = dir.path.join(format!("exhaust-{threads}"));
            let hooks = LinearBuildHooks::failing(
                LinearBuildPoint::PartialOutput,
                SuffixArrayBuildError::AllocationFailed,
                true,
            );
            let result = build_linear_family_with_hooks(
                &[&input],
                reference,
                ReferenceReadOptions::default(),
                global,
                threads,
                LinearSaBuildOptions {
                    bucket_size: LinearSaBucketSize::Absolute(64),
                    dcv: 16,
                    automatic_memory: true,
                },
                &destination,
                &hooks,
            );
            assert!(matches!(result, Err(ReferenceBuildError::AllocationFailed)));
            let state = hooks.state.as_ref().unwrap();
            assert!(state.attempts.lock().unwrap().len() > 1);
            assert!(state.partial_bytes.load(AtomicOrdering::Relaxed) > 100);
            assert!(
                state
                    .temp_paths
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|path| !path.exists())
            );
            assert!(
                (1..=8).all(|part| !reference_path(&destination, part, reference.format).exists())
            );
        }
    }
    use crate::alt::{RuntimeAltLoadPolicy, decode_alt_db};
    use crate::index::{
        GfmGlobalIndex, GfmHeader, GfmLocalIndexCollection, GfmReferenceIndex, TypedGfmGlobalIndex,
        TypedGfmHeader, TypedGfmLocalIndexes, TypedGfmReferenceIndex, TypedLoadedIndex,
        TypedProductionIndex, load_typed_index, load_typed_production_index,
        read_gfm_header_with_format, read_global_gfm_index_pair, read_local_gfm_indexes,
        read_reference_index_pair,
    };
    use crate::repeat::decode_repeat_section_with_word;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    static REPEAT_RFM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct ChunkedReader<'a> {
        input: &'a [u8],
        cursor: usize,
        chunk_size: usize,
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            if self.cursor == self.input.len() {
                return Ok(0);
            }
            let count = self
                .chunk_size
                .min(output.len())
                .min(self.input.len() - self.cursor);
            output[..count].copy_from_slice(&self.input[self.cursor..self.cursor + count]);
            self.cursor += count;
            Ok(count)
        }
    }

    #[test]
    fn file_backed_alt_token_scanner_matches_slice_across_chunk_boundaries() {
        fn visible_tokens(
            scanner: &mut dyn AltTokenSource,
        ) -> Result<Vec<Vec<u8>>, ReferenceBuildError> {
            let mut tokens = Vec::new();
            while let Some(token) = scanner.next_owned_token()? {
                if token.first() == Some(&b'#') {
                    scanner.skip_line()?;
                } else {
                    tokens.push(token);
                }
            }
            Ok(tokens)
        }

        let mut input =
            b"  first single chr 2 A\r\n# ignored tokens here\r\nsecond insertion chr 5 GT\n"
                .to_vec();
        input.extend(std::iter::repeat_n(b'x', 70_000));
        input.extend_from_slice(b" deletion chr 9 3\n#tail");
        let expected = visible_tokens(&mut SliceAltTokenScanner::new(&input)).unwrap();

        for chunk_size in [1, 2, 3, 7, 31, 64 * 1024] {
            let reader = ChunkedReader {
                input: &input,
                cursor: 0,
                chunk_size,
            };
            let mut scanner = FileAltTokenScanner::new(reader, Path::new("chunked.snp"));
            assert_eq!(
                visible_tokens(&mut scanner).unwrap(),
                expected,
                "chunk size {chunk_size}"
            );
        }
    }

    #[test]
    fn pristine_elist_resize_capacity_matches_gfm_source_growth() {
        assert_eq!(pristine_elist_resize_capacity(0).unwrap(), 0);
        assert_eq!(pristine_elist_resize_capacity(1).unwrap(), 128);
        assert_eq!(pristine_elist_resize_capacity(128).unwrap(), 128);
        assert_eq!(pristine_elist_resize_capacity(129).unwrap(), 257);
        assert_eq!(pristine_elist_resize_capacity(257).unwrap(), 257);
        assert_eq!(pristine_elist_resize_capacity(258).unwrap(), 514);
        assert_eq!(pristine_elist_resize_capacity(65_537).unwrap(), 65_792);
        assert!(matches!(
            pristine_elist_resize_capacity(usize::MAX),
            Err(ReferenceBuildError::AllocationOverflow)
        ));
    }

    #[test]
    fn pristine_elist_push_and_copy_capacity_match_gfm_source() {
        let mut values = Vec::new();
        let mut capacity = 0usize;
        for value in 0..258u32 {
            push_elist(&mut values, &mut capacity, value).unwrap();
            match values.len() {
                1 => assert_eq!(capacity, 128),
                129 => assert_eq!(capacity, 257),
                258 => assert_eq!(capacity, 515),
                length => assert!(capacity >= length),
            }
        }

        assert_eq!(pristine_elist_copy_capacity(0).unwrap(), 0);
        assert_eq!(pristine_elist_copy_capacity(1).unwrap(), 128);
        assert_eq!(pristine_elist_copy_capacity(128).unwrap(), 128);
        assert_eq!(pristine_elist_copy_capacity(129).unwrap(), 257);
        assert_eq!(pristine_elist_copy_capacity(257).unwrap(), 514);
        assert_eq!(pristine_elist_copy_capacity(258).unwrap(), 514);
        assert_eq!(pristine_elist_copy_capacity(515).unwrap(), 1028);
        assert!(matches!(
            pristine_elist_push_capacity(usize::MAX / 2 + 1),
            Err(ReferenceBuildError::AllocationOverflow)
        ));
    }

    #[test]
    fn derives_records_and_low_bit_first_packing() {
        let input = b">a\nNNacgtRTA-\n>empty\n>only\nNNN\n>b\ncGxT\n";
        let built = build_reference_index(&[input], ReferenceBuildOptions::default()).unwrap();
        assert_eq!(
            built.records,
            vec![
                ReferenceBuildRecord {
                    off: 2,
                    len: 4,
                    first: true,
                },
                ReferenceBuildRecord {
                    off: 1,
                    len: 2,
                    first: false,
                },
                ReferenceBuildRecord {
                    off: 1,
                    len: 0,
                    first: false,
                },
                ReferenceBuildRecord {
                    off: 0,
                    len: 2,
                    first: true,
                },
                ReferenceBuildRecord {
                    off: 1,
                    len: 1,
                    first: false,
                },
            ]
        );
        assert_eq!(built.packed, vec![0xe4, 0x93, 0x03]);
        assert_eq!(built.joined, vec![0, 1, 2, 3, 3, 0, 1, 2, 3]);
        let suffix_array = built.naive_linear_suffix_array().unwrap();
        assert_eq!(suffix_array.rows, vec![0, 5, 1, 6, 2, 7, 4, 3, 8, 9]);
        let mut invalid_suffix_array = suffix_array.clone();
        invalid_suffix_array.rows[0] = invalid_suffix_array.rows[1];
        assert!(matches!(
            built.linear_gfm_index_pair(
                GfmBuildOptions::hisat2_defaults(IndexFormat::Small),
                &invalid_suffix_array,
            ),
            Err(ReferenceBuildError::InvalidSuffixArray)
        ));
        let mut invalid_line_size = GfmBuildOptions::hisat2_defaults(IndexFormat::Small);
        invalid_line_size.line_rate = 4;
        assert!(matches!(
            built.linear_gfm_index_pair(invalid_line_size, &suffix_array),
            Err(ReferenceBuildError::UnsupportedGfmLayout(_))
        ));
        assert_eq!(built.reference_names, [b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(built.reference_names_bytes(), b"a\nb\n\0");
        assert_eq!(built.unambiguous_len, 9);
        assert_eq!(built.reference_len, 14);
        assert_eq!(
            built.join_metadata().unwrap(),
            ReferenceJoinMetadata {
                options: ReferenceBuildOptions {
                    format: IndexFormat::Small,
                    endian: native_endian(),
                },
                pattern_lengths: vec![10, 4],
                fragments: vec![
                    ReferenceFragmentStart {
                        joined_offset: 0,
                        reference_id: 0,
                        reference_offset: 2,
                    },
                    ReferenceFragmentStart {
                        joined_offset: 4,
                        reference_id: 0,
                        reference_offset: 7,
                    },
                    ReferenceFragmentStart {
                        joined_offset: 6,
                        reference_id: 1,
                        reference_offset: 0,
                    },
                    ReferenceFragmentStart {
                        joined_offset: 8,
                        reference_id: 1,
                        reference_offset: 3,
                    },
                ],
            }
        );
    }

    #[test]
    fn rejects_inputs_without_an_unambiguous_stretch() {
        let error = build_reference_index(
            &[b">empty\n\n>ambiguous\nNN-RY\n"],
            ReferenceBuildOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(error, ReferenceBuildError::NoUnambiguousBases));
    }

    #[test]
    fn file_backed_fasta_state_machine_matches_slice_parser_at_chunk_boundaries() {
        let input =
            b" \r\n>chrA description\r\nNNacgtRTA-\r\n>\r\nC>embedded header\nTTxG\n>only\nNNN\n";
        let options = ReferenceBuildOptions {
            format: IndexFormat::Large,
            endian: Endian::Big,
        };
        let expected = build_packed_reference_index(&[input], options).unwrap();

        for chunk_size in [1, 2, 3, 7, 31, 64 * 1024] {
            let mut reader = ChunkedReader {
                input,
                cursor: 0,
                chunk_size,
            };
            let mut packed = BitPairBuffer::<PackedDnaString>::default();
            let mut records = Vec::new();
            let mut names = Vec::new();
            let mut reference_len = 0;
            assert!(
                parse_fasta_reader(
                    &mut reader,
                    0,
                    Path::new("chunked.fa"),
                    &mut records,
                    &mut packed,
                    &mut names,
                    &mut reference_len,
                    ReferenceReadOptions::default(),
                )
                .unwrap()
            );
            assert_eq!(records, expected.records, "chunk size {chunk_size}");
            assert_eq!(names, expected.reference_names, "chunk size {chunk_size}");
            assert_eq!(packed.bytes, expected.packed, "chunk size {chunk_size}");
            assert_eq!(packed.joined, expected.joined, "chunk size {chunk_size}");
            assert_eq!(
                packed.len, expected.unambiguous_len,
                "chunk size {chunk_size}"
            );
            assert_eq!(
                reference_len, expected.reference_len,
                "chunk size {chunk_size}"
            );
        }

        let mut empty = ChunkedReader {
            input: b"",
            cursor: 0,
            chunk_size: 1,
        };
        let mut packed = BitPairBuffer::<PackedDnaString>::default();
        assert!(
            !parse_fasta_reader(
                &mut empty,
                0,
                Path::new("empty.fa"),
                &mut Vec::new(),
                &mut packed,
                &mut Vec::new(),
                &mut 0,
                ReferenceReadOptions::default(),
            )
            .unwrap()
        );
    }

    #[test]
    fn streamed_reference_pair_matches_buffered_image_without_secondary_shadow() {
        let dir = TestDir::new();
        let first = b">chrA description\nNNacgtRTA-\n>empty\n>only\nNNN\n";
        let second = b">chrB\r\ncGxTAA\r\n";
        let inputs = [first.as_slice(), b"".as_slice(), second.as_slice()];
        let input_paths = [
            dir.path.join("streamed_first.fa"),
            dir.path.join("streamed_empty.fa"),
            dir.path.join("streamed_second.fa"),
        ];
        fs::write(&input_paths[0], first).unwrap();
        fs::write(&input_paths[1], b"").unwrap();
        fs::write(&input_paths[2], second).unwrap();

        for (format, endian) in [
            (IndexFormat::Small, Endian::Little),
            (IndexFormat::Small, Endian::Big),
            (IndexFormat::Large, Endian::Little),
            (IndexFormat::Large, Endian::Big),
        ] {
            let options = ReferenceBuildOptions { format, endian };
            let buffered = build_packed_reference_index(&inputs, options).unwrap();
            let basename = dir
                .path
                .join(format!("streamed_reference_{format:?}_{endian:?}"));
            let path_basename = dir
                .path
                .join(format!("streamed_reference_paths_{format:?}_{endian:?}"));
            let streamed = build_and_write_packed_reference_pair_with_read_options(
                &inputs,
                options,
                ReferenceReadOptions::default(),
                &basename,
            )
            .unwrap();
            let path_streamed = build_and_write_packed_reference_pair_from_paths_with_read_options(
                &input_paths,
                options,
                ReferenceReadOptions::default(),
                &path_basename,
            )
            .unwrap();

            assert!(streamed.packed.is_empty());
            assert!(path_streamed.packed.is_empty());
            assert_eq!(streamed.records, buffered.records);
            assert_eq!(path_streamed.records, buffered.records);
            assert_eq!(streamed.joined, buffered.joined);
            assert_eq!(path_streamed.joined, buffered.joined);
            assert_eq!(streamed.reference_names, buffered.reference_names);
            assert_eq!(path_streamed.reference_names, buffered.reference_names);
            assert_eq!(streamed.unambiguous_len, buffered.unambiguous_len);
            assert_eq!(path_streamed.unambiguous_len, buffered.unambiguous_len);
            assert_eq!(streamed.reference_len, buffered.reference_len);
            assert_eq!(path_streamed.reference_len, buffered.reference_len);
            assert_bytes_equal(
                &fs::read(reference_path(&basename, 3, format)).unwrap(),
                &buffered.record_bytes().unwrap(),
                &format!("{format:?}/{endian:?} streamed reference records"),
            );
            assert_bytes_equal(
                &fs::read(reference_path(&basename, 4, format)).unwrap(),
                &buffered.packed,
                &format!("{format:?}/{endian:?} streamed packed reference"),
            );
            assert_bytes_equal(
                &fs::read(reference_path(&path_basename, 3, format)).unwrap(),
                &buffered.record_bytes().unwrap(),
                &format!("{format:?}/{endian:?} file-backed reference records"),
            );
            assert_bytes_equal(
                &fs::read(reference_path(&path_basename, 4, format)).unwrap(),
                &buffered.packed,
                &format!("{format:?}/{endian:?} file-backed packed reference"),
            );
        }
    }

    #[test]
    fn graph_gfm_streams_sides_offsets_and_opens_secondary_before_headers() {
        let dir = TestDir::new();
        let mut fasta = b">chr\n".to_vec();
        for index in 0..600usize {
            fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        fasta.push(b'\n');
        let snps = b"s single chr 300 A\n";
        let inputs = AltBuildInputs {
            snps: Some(snps),
            ..AltBuildInputs::default()
        };

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let image = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            let options = GfmBuildOptions::hisat2_graph_defaults(format);
            let aggregate = image
                .graph_gfm_index_pair_with_threads(inputs, options, 2)
                .unwrap();
            let basename = dir.path.join(format!("graph_gfm_direct_{format:?}"));
            let primary_path = reference_path(&basename, 1, format);
            let secondary_path = reference_path(&basename, 2, format);
            let mut primary = fs::File::create(&primary_path).unwrap();
            let mut secondary = fs::File::create(&secondary_path).unwrap();
            let stats = match format {
                IndexFormat::Small => {
                    let alt_db = parse_alt_db::<u32, _>(&image, inputs).unwrap();
                    image
                        .write_graph_gfm_index_pair_with_alt_db::<u32, _, _>(
                            &alt_db,
                            options,
                            2,
                            &mut primary,
                            &primary_path,
                            &mut secondary,
                            &secondary_path,
                        )
                        .unwrap()
                }
                IndexFormat::Large => {
                    let alt_db = parse_alt_db::<u64, _>(&image, inputs).unwrap();
                    image
                        .write_graph_gfm_index_pair_with_alt_db::<u64, _, _>(
                            &alt_db,
                            options,
                            2,
                            &mut primary,
                            &primary_path,
                            &mut secondary,
                            &secondary_path,
                        )
                        .unwrap()
                }
            };
            primary.flush().unwrap();
            secondary.flush().unwrap();
            drop(primary);
            drop(secondary);
            assert!(stats.gbwt_total_len > stats.side_buffer_len);
            assert_eq!(stats.ftab_image_len, stats.gbwt_total_len);
            assert_eq!(
                stats.ftab_image_allocated_capacity_len,
                stats.ftab_image_len
            );
            assert_eq!(stats.temporary_ftab_entry_width, format.index_width() * 2);
            assert_eq!(stats.final_ftab_word_width, format.index_width());
            let expected_ftab_len = (1usize << (options.ftab_chars as usize * 2)) + 1;
            let expected_ftab_capacity = pristine_elist_resize_capacity(expected_ftab_len).unwrap();
            let expected_side_capacity =
                pristine_elist_resize_capacity(stats.side_buffer_len).unwrap();
            let expected_eftab_capacity =
                pristine_elist_resize_capacity(stats.eftab_len as usize).unwrap();
            assert_eq!(stats.final_ftab_preallocated_len, expected_ftab_len);
            assert_eq!(
                stats.final_ftab_allocated_capacity_len,
                expected_ftab_capacity
            );
            assert_eq!(
                stats.side_buffer_allocated_capacity_len,
                expected_side_capacity
            );
            assert_eq!(
                stats.temporary_ftab_allocated_capacity_len,
                expected_ftab_len - 1
            );
            assert_eq!(stats.eftab_allocated_capacity_len, expected_eftab_capacity);
            assert_eq!(stats.source_allocation_category, 1);
            assert_eq!(stats.z_offsets_len, 1);
            assert_eq!(stats.z_offsets_allocated_capacity_len, 128);
            assert_eq!(stats.lookup_z_offsets_allocated_capacity_len, 128);
            assert_eq!(
                stats.lookup_z_byte_offsets_allocated_capacity_len,
                stats.lookup_z_offsets_len
            );
            assert_eq!(
                stats.lookup_z_bit_offsets_allocated_capacity_len,
                stats.lookup_z_offsets_len
            );
            assert_eq!(stats.z_offsets_allocation_category, 0);
            assert_eq!(
                stats.final_ftab_packed_image_overlap_len,
                stats.gbwt_total_len
            );
            assert_eq!(
                stats.final_ftab_temporary_overlap_len + 1,
                expected_ftab_len
            );
            assert_eq!(stats.lookup_fchr_len, 5);
            assert_eq!(stats.lookup_fchr_allocated_capacity_len, 5);
            assert!(stats.lookup_z_offsets_len > 0);
            assert_eq!(stats.lookup_z_byte_offsets_len, stats.lookup_z_offsets_len);
            assert_eq!(stats.lookup_z_bit_offsets_len, stats.lookup_z_offsets_len);
            assert_eq!(stats.lookup_z_word_width, format.index_width());
            assert_eq!(stats.lookup_z_bit_width, std::mem::size_of::<i32>());
            assert!(stats.sampled_offsets_written > 1);
            assert_bytes_equal(
                &fs::read(&primary_path).unwrap(),
                &aggregate.primary,
                &format!("{format:?} streamed graph GFM primary"),
            );
            assert_bytes_equal(
                &fs::read(&secondary_path).unwrap(),
                &aggregate.secondary,
                &format!("{format:?} streamed graph GFM secondary"),
            );

            let failure_basename = dir.path.join(format!("graph_gfm_part2_open_{format:?}"));
            let failure_primary = reference_path(&failure_basename, 1, format);
            fs::create_dir(reference_path(&failure_basename, 2, format)).unwrap();
            assert!(matches!(
                image.build_and_write_graph_index_tail(inputs, options, 2, &failure_basename),
                Err(ReferenceBuildError::Io { .. })
            ));
            assert_eq!(fs::metadata(failure_primary).unwrap().len(), 0);
            assert!(!reference_path(&failure_basename, 7, format).exists());
            assert!(!reference_path(&failure_basename, 8, format).exists());
        }
    }

    #[test]
    fn local_graph_gfm_streams_windows_and_opens_secondary_before_headers() {
        let dir = TestDir::new();
        let mut fasta = b">chr\n".to_vec();
        for index in 0..60_000usize {
            fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        fasta.push(b'\n');
        let mut snps = b"first single chr 100 A\noverlap insertion chr 56500 ".to_vec();
        snps.extend(std::iter::repeat_n(b'A', 65_536));
        snps.push(b'\n');
        let inputs = AltBuildInputs {
            snps: Some(&snps),
            ..AltBuildInputs::default()
        };

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let image = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            let aggregate = image.graph_local_gfm_index_pair(inputs).unwrap();
            for thread_count in [2usize, 3, 8] {
                let mut threaded_primary = io::Cursor::new(Vec::new());
                let mut threaded_secondary = Vec::new();
                match format {
                    IndexFormat::Small => {
                        let alt_db = parse_alt_db::<u32, _>(&image, inputs).unwrap();
                        image
                            .write_local_gfm_index_pair_with_word_and_threads::<u32, _, _>(
                                Some(&alt_db),
                                LOCAL_GRAPH_GFM_LINE_RATE,
                                thread_count,
                                &mut threaded_primary,
                                Path::new("<threaded-local-graph-primary>"),
                                &mut threaded_secondary,
                                Path::new("<threaded-local-graph-secondary>"),
                            )
                            .unwrap();
                    }
                    IndexFormat::Large => {
                        let alt_db = parse_alt_db::<u64, _>(&image, inputs).unwrap();
                        image
                            .write_local_gfm_index_pair_with_word_and_threads::<u64, _, _>(
                                Some(&alt_db),
                                LOCAL_GRAPH_GFM_LINE_RATE,
                                thread_count,
                                &mut threaded_primary,
                                Path::new("<threaded-local-graph-primary>"),
                                &mut threaded_secondary,
                                Path::new("<threaded-local-graph-secondary>"),
                            )
                            .unwrap();
                    }
                }
                assert_bytes_equal(
                    &threaded_primary.into_inner(),
                    &aggregate.primary,
                    &format!("{format:?} local graph primary threads {thread_count}"),
                );
                assert_bytes_equal(
                    &threaded_secondary,
                    &aggregate.secondary,
                    &format!("{format:?} local graph secondary threads {thread_count}"),
                );
            }
            let basename = dir.path.join(format!("local_graph_direct_{format:?}"));
            let primary_path = reference_path(&basename, 5, format);
            let secondary_path = reference_path(&basename, 6, format);
            let mut primary = fs::File::create(&primary_path).unwrap();
            let mut secondary = fs::File::create(&secondary_path).unwrap();
            let stats = match format {
                IndexFormat::Small => {
                    let alt_db = parse_alt_db::<u32, _>(&image, inputs).unwrap();
                    image
                        .write_local_gfm_index_pair_with_word::<u32, _, _>(
                            Some(&alt_db),
                            LOCAL_GRAPH_GFM_LINE_RATE,
                            &mut primary,
                            &primary_path,
                            &mut secondary,
                            &secondary_path,
                        )
                        .unwrap()
                }
                IndexFormat::Large => {
                    let alt_db = parse_alt_db::<u64, _>(&image, inputs).unwrap();
                    image
                        .write_local_gfm_index_pair_with_word::<u64, _, _>(
                            Some(&alt_db),
                            LOCAL_GRAPH_GFM_LINE_RATE,
                            &mut primary,
                            &primary_path,
                            &mut secondary,
                            &secondary_path,
                        )
                        .unwrap()
                }
            };
            primary.flush().unwrap();
            secondary.flush().unwrap();
            drop(primary);
            drop(secondary);

            assert_eq!(stats.len(), 2);
            assert!(stats.iter().any(|stats| stats.graph));
            assert!(stats.iter().any(|stats| !stats.graph));
            let expected_ftab_len = (1usize << (LOCAL_GFM_FTAB_CHARS as usize * 2)) + 1;
            let expected_ftab_capacity = pristine_elist_resize_capacity(expected_ftab_len).unwrap();
            for stats in &stats {
                assert_eq!(stats.body.final_ftab_preallocated_len, expected_ftab_len);
                assert_eq!(
                    stats.body.final_ftab_allocated_capacity_len,
                    expected_ftab_capacity
                );
                assert_eq!(
                    stats.body.side_buffer_allocated_capacity_len,
                    pristine_elist_resize_capacity(stats.body.side_buffer_len).unwrap()
                );
                assert_eq!(
                    stats.body.eftab_allocated_capacity_len,
                    pristine_elist_resize_capacity(stats.body.eftab_len as usize).unwrap()
                );
                assert_eq!(stats.body.source_allocation_category, 1);
                if stats.graph {
                    assert_eq!(stats.body.z_offsets_len, 1);
                    assert_eq!(stats.body.z_offsets_allocated_capacity_len, 128);
                    assert_eq!(stats.body.lookup_z_offsets_allocated_capacity_len, 128);
                    assert_eq!(
                        stats.body.lookup_z_byte_offsets_allocated_capacity_len,
                        stats.body.lookup_z_offsets_len
                    );
                    assert_eq!(
                        stats.body.lookup_z_bit_offsets_allocated_capacity_len,
                        stats.body.lookup_z_offsets_len
                    );
                    assert_eq!(stats.body.z_offsets_allocation_category, 0);
                } else {
                    assert_eq!(stats.body.z_offsets_len, 1);
                    assert_eq!(stats.body.z_offsets_allocated_capacity_len, 128);
                    assert_eq!(stats.body.lookup_z_offsets_allocated_capacity_len, 0);
                    assert_eq!(stats.body.lookup_z_byte_offsets_allocated_capacity_len, 0);
                    assert_eq!(stats.body.lookup_z_bit_offsets_allocated_capacity_len, 0);
                    assert_eq!(stats.body.z_offsets_allocation_category, 0);
                }
                if stats.graph {
                    assert_eq!(stats.body.ftab_image_len, stats.body.gbwt_total_len);
                    assert_eq!(
                        stats.body.ftab_image_allocated_capacity_len,
                        stats.body.ftab_image_len
                    );
                    assert_eq!(stats.body.temporary_ftab_entry_width, 4);
                    assert_eq!(
                        stats.body.final_ftab_packed_image_overlap_len,
                        stats.body.gbwt_total_len
                    );
                    assert_eq!(
                        stats.body.final_ftab_temporary_overlap_len + 1,
                        expected_ftab_len
                    );
                    assert_eq!(
                        stats.body.temporary_ftab_allocated_capacity_len,
                        expected_ftab_len - 1
                    );
                    assert_eq!(stats.body.lookup_fchr_len, 5);
                    assert_eq!(stats.body.lookup_fchr_allocated_capacity_len, 5);
                    assert!(stats.body.lookup_z_offsets_len > 0);
                    assert_eq!(
                        stats.body.lookup_z_byte_offsets_len,
                        stats.body.lookup_z_offsets_len
                    );
                    assert_eq!(
                        stats.body.lookup_z_bit_offsets_len,
                        stats.body.lookup_z_offsets_len
                    );
                    assert_eq!(stats.body.lookup_z_word_width, 2);
                    assert_eq!(stats.body.lookup_z_bit_width, std::mem::size_of::<i32>());
                } else {
                    assert_eq!(stats.body.ftab_image_len, 0);
                    assert_eq!(stats.body.ftab_image_allocated_capacity_len, 0);
                    assert_eq!(stats.body.temporary_ftab_entry_width, 0);
                    assert_eq!(stats.body.final_ftab_packed_image_overlap_len, 0);
                    assert_eq!(stats.body.final_ftab_temporary_overlap_len, 0);
                    assert_eq!(stats.body.temporary_ftab_allocated_capacity_len, 0);
                    assert_eq!(stats.body.lookup_fchr_len, 0);
                    assert_eq!(stats.body.lookup_fchr_allocated_capacity_len, 0);
                    assert_eq!(stats.body.lookup_z_offsets_len, 0);
                    assert_eq!(stats.body.lookup_z_byte_offsets_len, 0);
                    assert_eq!(stats.body.lookup_z_bit_offsets_len, 0);
                    assert_eq!(stats.body.lookup_z_word_width, 0);
                    assert_eq!(stats.body.lookup_z_bit_width, 0);
                }
                assert_eq!(stats.body.final_ftab_word_width, 2);
                assert_eq!(stats.body.suffix_validation_bitmap_len, 0);
            }
            assert!(
                stats
                    .iter()
                    .all(|stats| stats.body.sampled_offsets_written > 1)
            );
            assert!(
                stats
                    .iter()
                    .any(|stats| stats.body.gbwt_total_len > stats.body.side_buffer_len)
            );
            assert_bytes_equal(
                &fs::read(&primary_path).unwrap(),
                &aggregate.primary,
                &format!("{format:?} streamed local graph GFM primary"),
            );
            assert_bytes_equal(
                &fs::read(&secondary_path).unwrap(),
                &aggregate.secondary,
                &format!("{format:?} streamed local graph GFM secondary"),
            );

            let failure_basename = dir.path.join(format!("local_graph_part6_open_{format:?}"));
            let failure_primary = reference_path(&failure_basename, 5, format);
            fs::create_dir(reference_path(&failure_basename, 6, format)).unwrap();
            assert!(matches!(
                image.build_and_write_graph_index_tail(
                    inputs,
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    2,
                    &failure_basename,
                ),
                Err(ReferenceBuildError::Io { .. })
            ));
            assert_eq!(fs::metadata(failure_primary).unwrap().len(), 0);
            for part in [1, 2, 7, 8] {
                assert!(reference_path(&failure_basename, part, format).exists());
            }
        }
    }

    #[test]
    fn repeat_rfm_groups_stream_sides_offsets_and_open_secondary_before_headers() {
        let _repeat_rfm_guard = REPEAT_RFM_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TestDir::new();
        let first = "ACGT".repeat(300);
        let second = "TGCA".repeat(270);
        let fasta = format!(">repA\n{first}\n>repB\n{second}\n");
        let repeat_lens = [(600, 1_200), (540, 1_080)];

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let image = build_packed_reference_index(
                &[fasta.as_bytes()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            let options = GfmBuildOptions::hisat2_graph_defaults(format);
            let build_options = RepeatLocalRfmBuildOptions {
                thread_count: 2,
                seed: 0,
            };
            let aggregate = image
                .repeat_rfm_index_pair_source_blockwise(&repeat_lens, options, build_options)
                .unwrap();
            let basename = dir.path.join(format!("repeat_rfm_direct_{format:?}"));
            let stream_stats = image
                .build_and_write_repeat_rfm_index_pair_source_blockwise(
                    &repeat_lens,
                    options,
                    build_options,
                    &basename,
                )
                .unwrap();
            assert_eq!(stream_stats.len(), 2);
            let expected_ftab_len = (1usize << (options.ftab_chars as usize * 2)) + 1;
            let expected_ftab_capacity = pristine_elist_resize_capacity(expected_ftab_len).unwrap();
            for stats in &stream_stats {
                assert!(stats.gbwt_total_len > stats.side_buffer_len);
                assert_eq!(stats.ftab_word_width, format.index_width());
                assert_eq!(stats.ftab_preallocated_len, expected_ftab_len);
                assert_eq!(stats.ftab_allocated_capacity_len, expected_ftab_capacity);
                assert_eq!(stats.z_offsets_len, 1);
                assert_eq!(stats.z_offsets_allocated_capacity_len, 128);
                assert_eq!(stats.z_offsets_allocation_category, 0);
                assert_eq!(
                    stats.absorb_ftab_allocated_capacity_len,
                    expected_ftab_capacity
                );
                assert_eq!(
                    stats.side_buffer_allocated_capacity_len,
                    pristine_elist_resize_capacity(stats.side_buffer_len).unwrap()
                );
                assert_eq!(
                    stats.eftab_allocated_capacity_len,
                    pristine_elist_resize_capacity(
                        GfmBuildOptions::hisat2_graph_defaults(format).ftab_chars as usize * 2
                    )
                    .unwrap()
                );
                assert_eq!(stats.source_allocation_category, 1);
                assert_eq!(stats.suffix_validation_bitmap_len, 0);
                assert!(stats.sampled_offsets_written > 1);
            }
            assert_bytes_equal(
                &fs::read(reference_path(&basename, 1, format)).unwrap(),
                &aggregate.primary,
                &format!("{format:?} incremental repeat RFM primary"),
            );
            assert_bytes_equal(
                &fs::read(reference_path(&basename, 2, format)).unwrap(),
                &aggregate.secondary,
                &format!("{format:?} incremental repeat RFM secondary"),
            );

            let failure_basename = dir.path.join(format!("repeat_rfm_part2_open_{format:?}"));
            let failure_primary = reference_path(&failure_basename, 1, format);
            fs::create_dir(reference_path(&failure_basename, 2, format)).unwrap();
            assert!(matches!(
                image.build_and_write_repeat_rfm_index_pair_source_blockwise(
                    &repeat_lens,
                    options,
                    build_options,
                    &failure_basename,
                ),
                Err(ReferenceBuildError::Io { .. })
            ));
            assert_eq!(fs::metadata(&failure_primary).unwrap().len(), 0);
        }

        let repeat_temp_paths = take_repeat_suffix_array_test_paths();
        assert!(!repeat_temp_paths.is_empty());
        assert!(repeat_temp_paths.iter().all(|path| !path.exists()));
    }

    #[test]
    fn ntoa_graph_family_matches_pristine_reference_conversion_and_complete_files() {
        let dir = TestDir::new();
        let fasta = b">chr\nACGTBDHKMNRSVWXY-ACGT\n";
        let snps = b"inside_ambiguous single chr 10 C\n";
        let fasta_path = dir.path.join("ntoa.fa");
        let snp_path = dir.path.join("ntoa.snp");
        fs::write(&fasta_path, fasta).unwrap();
        fs::write(&snp_path, snps).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let alt_inputs = AltBuildInputs {
            snps: Some(snps),
            ..AltBuildInputs::default()
        };

        assert!(matches!(
            build_bounded_graph_index_family(
                &[fasta],
                ReferenceBuildOptions::default(),
                alt_inputs,
                GfmBuildOptions::hisat2_graph_defaults(IndexFormat::Small),
                1,
            )
            .unwrap_err(),
            ReferenceBuildError::NonGraphReference
        ));

        for (format, endian, builder_name) in [
            (IndexFormat::Small, Endian::Little, "hisat2-build-s"),
            (IndexFormat::Small, Endian::Big, "hisat2-build-s"),
            (IndexFormat::Large, Endian::Little, "hisat2-build-l"),
            (IndexFormat::Large, Endian::Big, "hisat2-build-l"),
        ] {
            let suffix = format!("{format:?}_{endian:?}").to_ascii_lowercase();
            let pristine_basename = dir.path.join(format!("ntoa_cpp_{suffix}"));
            let rust_basename = dir.path.join(format!("ntoa_rust_{suffix}"));
            let staged_basename = dir.path.join(format!("ntoa_staged_{suffix}"));
            let path_staged_basename = dir.path.join(format!("ntoa_path_staged_{suffix}"));
            let mut command = Command::new(origin.join(builder_name));
            command
                .arg("--quiet")
                .arg("--ntoa")
                .arg("--snp")
                .arg(&snp_path);
            if endian == Endian::Big {
                command.arg("--big");
            }
            let output = command
                .arg(&fasta_path)
                .arg(&pristine_basename)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{builder_name} --ntoa failed for {format:?}/{endian:?} with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let family = build_bounded_graph_index_family_with_read_options(
                &[fasta],
                ReferenceBuildOptions { format, endian },
                ReferenceReadOptions { ns_to_as: true },
                alt_inputs,
                GfmBuildOptions::hisat2_graph_defaults(format),
                1,
            )
            .unwrap_or_else(|error| {
                panic!("Rust --ntoa family failed for {format:?}/{endian:?}: {error}")
            });
            family.write(&rust_basename).unwrap();
            build_and_write_bounded_graph_index_family_with_read_options(
                &[fasta],
                ReferenceBuildOptions { format, endian },
                ReferenceReadOptions { ns_to_as: true },
                alt_inputs,
                GfmBuildOptions::hisat2_graph_defaults(format),
                1,
                &staged_basename,
            )
            .unwrap_or_else(|error| {
                panic!("staged Rust --ntoa family failed for {format:?}/{endian:?}: {error}")
            });
            build_and_write_bounded_graph_index_family_from_paths_with_read_options(
                std::slice::from_ref(&fasta_path),
                ReferenceBuildOptions { format, endian },
                ReferenceReadOptions { ns_to_as: true },
                alt_inputs,
                GfmBuildOptions::hisat2_graph_defaults(format),
                1,
                &path_staged_basename,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "file-backed staged Rust --ntoa family failed for {format:?}/{endian:?}: {error}"
                )
            });

            for part in 1..=8 {
                assert_bytes_equal(
                    &fs::read(reference_path(&rust_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_basename, part, format)).unwrap(),
                    &format!("{format:?}/{endian:?} --ntoa graph family part {part}"),
                );
                assert_bytes_equal(
                    &fs::read(reference_path(&staged_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_basename, part, format)).unwrap(),
                    &format!("{format:?}/{endian:?} staged --ntoa graph family part {part}"),
                );
                assert_bytes_equal(
                    &fs::read(reference_path(&path_staged_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_basename, part, format)).unwrap(),
                    &format!(
                        "{format:?}/{endian:?} file-backed staged --ntoa graph family part {part}"
                    ),
                );
            }

            match read_reference_index_pair(&rust_basename, format).unwrap() {
                TypedGfmReferenceIndex::Small(discovered) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_eq!(discovered.reference.records.len(), 1);
                    assert_eq!(discovered.reference.records[0].off, 0);
                    assert_eq!(discovered.reference.records[0].len, 21);
                }
                TypedGfmReferenceIndex::Large(discovered) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_eq!(discovered.reference.records.len(), 1);
                    assert_eq!(discovered.reference.records[0].off, 0);
                    assert_eq!(discovered.reference.records[0].len, 21);
                }
            }
            match load_typed_index(&rust_basename).unwrap() {
                TypedLoadedIndex::Small(loaded) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_eq!(loaded.alt.unwrap().decoded.value.alts.len(), 1);
                    assert!(!loaded.index.metadata.linear_fm);
                }
                TypedLoadedIndex::Large(loaded) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_eq!(loaded.alt.unwrap().decoded.value.alts.len(), 1);
                    assert!(!loaded.index.metadata.linear_fm);
                }
            }
        }
    }

    #[test]
    fn repeat_parent_layout_survives_parent_image_drop_with_source_state_only() {
        let parent = b">chrA description removed\nAAANCCNNGG\n>chrB tail removed\nTT\n";
        let layout = {
            let image = build_packed_reference_index(
                &[parent],
                ReferenceBuildOptions {
                    format: IndexFormat::Large,
                    endian: Endian::Big,
                },
            )
            .unwrap();
            assert!(!image.packed.is_empty());
            assert!(!image.joined.words().is_empty());
            let layout = repeat_parent_reference_layout(&image).unwrap();
            drop(image);
            layout
        };

        assert_eq!(layout.format, IndexFormat::Large);
        assert_eq!(layout.reference_names, [b"chrA", b"chrB"]);
        assert_eq!(layout.unambiguous_len, 9);
        assert_eq!(
            layout.records,
            [
                ReferenceBuildRecord {
                    off: 0,
                    len: 3,
                    first: true,
                },
                ReferenceBuildRecord {
                    off: 1,
                    len: 2,
                    first: false,
                },
                ReferenceBuildRecord {
                    off: 2,
                    len: 2,
                    first: false,
                },
                ReferenceBuildRecord {
                    off: 0,
                    len: 2,
                    first: true,
                },
            ]
        );

        let references = repeat_parent_reference_descriptors(&layout).unwrap();
        assert_eq!(references.len(), 2);
        assert_eq!(references[0].joined_start, 0);
        assert_eq!(references[0].joined_len, 7);
        assert_eq!(references[1].joined_start, 7);
        assert_eq!(references[1].joined_len, 2);
        assert_eq!(
            translate_repeat_parent_position(&layout, &references[0], 2, 1).unwrap(),
            2
        );
        assert_eq!(
            translate_repeat_parent_position(&layout, &references[0], 4, 1).unwrap(),
            3
        );
        assert_eq!(
            translate_repeat_parent_position(&layout, &references[0], 8, 1).unwrap(),
            5
        );
        assert_eq!(
            translate_repeat_parent_position(&layout, &references[1], 1, 1).unwrap(),
            8
        );
    }

    #[test]
    fn graph_repeat_families_match_pristine_and_rollback_as_one_driver_sequence() {
        fn assert_repeat_alt_breadth<I: IndexWord>(actual: &AltDb<I>) {
            assert_eq!(actual.altnames, [b"asub", b"ains", b"zdel", b"bsub"]);
            assert_eq!(actual.alts.len(), 4);
            assert_eq!(
                actual
                    .alts
                    .iter()
                    .map(|alt| (
                        alt.pos.into_u64(),
                        alt.alt_type,
                        alt.len.into_u64(),
                        alt.seq,
                    ))
                    .collect::<Vec<_>>(),
                [
                    (8, AltType::SnpSingle, 1, 1),
                    (20, AltType::SnpInsertion, 2, 11),
                    (30, AltType::SnpDeletion, 3, 0),
                    (104, AltType::SnpSingle, 1, 0),
                ]
            );
            assert_eq!(
                actual
                    .haplotypes
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|haplotype| (
                        haplotype.left.into_u64(),
                        haplotype.right.into_u64(),
                        haplotype
                            .alts
                            .iter()
                            .map(|alt| alt.into_u64())
                            .collect::<Vec<_>>(),
                    ))
                    .collect::<Vec<_>>(),
                [(8, 32, vec![0, 1, 2]), (104, 104, vec![3])]
            );
        }

        fn assert_decoded_repeat_tail<I: IndexWord>(seven: &[u8]) {
            let decoded = decode_repeat_section_with_word::<I>(seven, &[true, true]).unwrap();
            assert_eq!(
                decoded
                    .repeat_lens
                    .iter()
                    .map(|&(minimum, maximum)| (minimum.into_u64(), maximum.into_u64()))
                    .collect::<Vec<_>>(),
                vec![(40, 60), (70, 70)]
            );
            assert_eq!(decoded.repeat_groups.ranges.len(), 2);
            assert_eq!(decoded.kmer_tables.ranges.len(), 2);

            let repeats = decoded.repeat_db.repeats();
            assert_eq!(repeats.len(), 3);
            assert_eq!(
                repeats
                    .iter()
                    .map(|repeat| (
                        repeat.rep_id.into_u64(),
                        repeat.rep_pos.into_u64(),
                        repeat.rep_len.into_u64(),
                        repeat.alleles.len(),
                        repeat.positions.len(),
                    ))
                    .collect::<Vec<_>>(),
                vec![(0, 0, 60, 2, 3), (0, 60, 40, 1, 1), (1, 0, 70, 1, 2)]
            );
            assert_eq!(
                repeats[0]
                    .positions
                    .iter()
                    .map(|position| position.joined_off.into_u64())
                    .collect::<Vec<_>>(),
                vec![20, 300, 640]
            );
            assert_eq!(repeats[1].positions[0].joined_off.into_u64(), 800);
            assert_eq!(
                repeats[2]
                    .positions
                    .iter()
                    .map(|position| position.joined_off.into_u64())
                    .collect::<Vec<_>>(),
                vec![100, 900]
            );

            for range in &decoded.kmer_tables.ranges {
                let table = RB_KmerTable::<I>::from_bytes(
                    &seven[range.clone()],
                    cfg!(target_endian = "big"),
                )
                .unwrap();
                assert_eq!(table.window(), REPEAT_KMER_W);
                assert_eq!(table.k(), REPEAT_KMER_K);
                assert!(!table.kmer_table().is_empty());
                assert!(!table.positions().is_empty());
            }
        }

        let _repeat_rfm_guard = REPEAT_RFM_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TestDir::new();
        let mut parent_a = "ACGT".repeat(150).into_bytes();
        parent_a[250] = b'N';
        let parent_a = String::from_utf8(parent_a).unwrap();
        let parent_b = "TGCA".repeat(150);
        let parent =
            format!(">chrA description retained in FASTA\n{parent_a}\n>chrB\n{parent_b}\n")
                .into_bytes();
        let mut repeat_a = "ACGT".repeat(25).into_bytes();
        repeat_a[50] = b'N';
        let repeat_a = String::from_utf8(repeat_a).unwrap();
        let repeat_b = format!("{}TG", "TGCA".repeat(17));
        let repeat =
            format!(">repA description retained in FASTA\n{repeat_a}\n>repB\n{repeat_b}\n")
                .into_bytes();
        let repeat_info = b">familyA*1 repA 0 60 2 2 asub,ains chrA:300:- chrB:40:+\n\
>familyA*0 repA 10 50 1 1 zdel chrA:20:+\n\
>familyB*0 repA 60 40 1 0 chrB:200:-\n\
>familyC*0 repB 0 70 2 1 bsub chrB:300:+ chrA:100:-\n";
        let parent_snps = b"parent_snp single chrA 100 C\n";
        let repeat_snps = b"zdel deletion repA 30 3\n\
bsub single repB 4 A\n\
ains insertion repA 20 GT\n\
asub single repA 8 C\n\
missing single absent 0 C\n\
same single repA 0 A\n\
bad single repA 1 N\n";
        let repeat_haplotypes = b"h_second repB 4 4 bsub,missing\n\
h_multi repA 8 32 asub,ains,zdel,missing\n\
missing absent 0 1 asub\n\
unknowns repA 20 20 missing\n";

        let parent_path = dir.path.join("repeat_parent.fa");
        let repeat_path = dir.path.join("repeat_reference.fa");
        let repeat_info_path = dir.path.join("repeat.info");
        let parent_snp_path = dir.path.join("repeat_parent.snp");
        let repeat_snp_path = dir.path.join("repeat_reference.snp");
        let repeat_haplotype_path = dir.path.join("repeat_reference.ht");
        fs::write(&parent_path, &parent).unwrap();
        fs::write(&repeat_path, &repeat).unwrap();
        fs::write(&repeat_info_path, repeat_info).unwrap();
        fs::write(&parent_snp_path, parent_snps).unwrap();
        fs::write(&repeat_snp_path, repeat_snps).unwrap();
        fs::write(&repeat_haplotype_path, repeat_haplotypes).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, endian, builder_name) in [
            (IndexFormat::Small, Endian::Little, "hisat2-build-s"),
            (IndexFormat::Small, Endian::Big, "hisat2-build-s"),
            (IndexFormat::Large, Endian::Little, "hisat2-build-l"),
            (IndexFormat::Large, Endian::Big, "hisat2-build-l"),
        ] {
            let suffix = format!("{format:?}_{endian:?}").to_ascii_lowercase();
            let pristine_basename = dir.path.join(format!("repeat_cpp_{suffix}"));
            let rust_basename = dir.path.join(format!("repeat_rust_{suffix}"));
            let staged_rust_basename = dir.path.join(format!("repeat_rust_staged_{suffix}"));
            let mut command = Command::new(origin.join(builder_name));
            command
                .arg("--quiet")
                .arg("-p")
                .arg("2")
                .arg("--ntoa")
                .arg("--snp")
                .arg(&parent_snp_path)
                .arg("--repeat-ref")
                .arg(&repeat_path)
                .arg("--repeat-info")
                .arg(&repeat_info_path)
                .arg("--repeat-snp")
                .arg(&repeat_snp_path)
                .arg("--repeat-haplotype")
                .arg(&repeat_haplotype_path);
            if endian == Endian::Big {
                command.arg("--big");
            }
            let output = command
                .arg(&parent_path)
                .arg(&pristine_basename)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{builder_name} repeat family build failed for {format:?}/{endian:?} with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let family = build_bounded_graph_repeat_index_family_with_read_options(
                &[parent.as_slice()],
                &[repeat.as_slice()],
                ReferenceBuildOptions { format, endian },
                ReferenceReadOptions { ns_to_as: true },
                AltBuildInputs {
                    snps: Some(parent_snps),
                    ..AltBuildInputs::default()
                },
                AltBuildInputs {
                    snps: Some(repeat_snps),
                    haplotypes: Some(repeat_haplotypes),
                    ..AltBuildInputs::default()
                },
                repeat_info,
                GfmBuildOptions::hisat2_graph_defaults(format),
                2,
            )
            .unwrap_or_else(|error| {
                panic!("Rust graph+repeat family build failed for {format:?}/{endian:?}: {error}")
            });
            family.write(&rust_basename).unwrap();
            build_and_write_bounded_graph_repeat_index_family_with_read_options(
                &[parent.as_slice()],
                &[repeat.as_slice()],
                ReferenceBuildOptions { format, endian },
                ReferenceReadOptions { ns_to_as: true },
                AltBuildInputs {
                    snps: Some(parent_snps),
                    ..AltBuildInputs::default()
                },
                AltBuildInputs {
                    snps: Some(repeat_snps),
                    haplotypes: Some(repeat_haplotypes),
                    ..AltBuildInputs::default()
                },
                repeat_info,
                GfmBuildOptions::hisat2_graph_defaults(format),
                2,
                &staged_rust_basename,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "staged Rust graph+repeat family build failed for {format:?}/{endian:?}: {error}"
                )
            });
            let rust_repeat_basename = repeat_family_basename(&rust_basename);
            let staged_rust_repeat_basename = repeat_family_basename(&staged_rust_basename);
            let pristine_repeat_basename = repeat_family_basename(&pristine_basename);
            let pristine_sa_path =
                PathBuf::from(format!("{}.0.sa", pristine_repeat_basename.display()));
            assert!(!pristine_sa_path.exists());
            let repeat_temp_paths = take_repeat_suffix_array_test_paths();
            assert!(!repeat_temp_paths.is_empty());
            assert!(repeat_temp_paths.iter().all(|path| !path.exists()));

            for part in 1..=8 {
                assert_bytes_equal(
                    &fs::read(reference_path(&rust_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_basename, part, format)).unwrap(),
                    &format!("{format:?}/{endian:?} parent graph family part {part}"),
                );
                assert_bytes_equal(
                    &fs::read(reference_path(&staged_rust_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_basename, part, format)).unwrap(),
                    &format!("{format:?}/{endian:?} staged parent graph family part {part}"),
                );
            }

            for part in [1, 2, 3, 4, 7, 8] {
                assert_bytes_equal(
                    &fs::read(reference_path(&rust_repeat_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_repeat_basename, part, format)).unwrap(),
                    &format!("{format:?}/{endian:?} repeat family part {part}"),
                );
                assert_bytes_equal(
                    &fs::read(reference_path(&staged_rust_repeat_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&pristine_repeat_basename, part, format)).unwrap(),
                    &format!("{format:?}/{endian:?} staged repeat family part {part}"),
                );
            }

            match format {
                IndexFormat::Small => {
                    assert_repeat_alt_breadth(
                        &decode_alt_db::<u32>(&family.repeat.alt.seven, &family.repeat.alt.eight)
                            .unwrap(),
                    );
                    assert_decoded_repeat_tail::<u32>(&family.repeat.alt.seven);
                }
                IndexFormat::Large => {
                    assert_repeat_alt_breadth(
                        &decode_alt_db::<u64>(&family.repeat.alt.seven, &family.repeat.alt.eight)
                            .unwrap(),
                    );
                    assert_decoded_repeat_tail::<u64>(&family.repeat.alt.seven);
                }
            }
            match load_typed_production_index(&rust_basename, RuntimeAltLoadPolicy::default())
                .unwrap()
            {
                TypedProductionIndex::Small(loaded) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_eq!(loaded.alt().decoded.value.alts.len(), 1);
                    assert!(!loaded.index().metadata.linear_fm);
                    let repeat = loaded.repeat().unwrap();
                    assert_repeat_alt_breadth(&repeat.alt.decoded.value);
                    assert_eq!(
                        repeat.alt.decoded.value.haplotypes.as_ref().unwrap().len(),
                        2
                    );
                    assert_eq!(repeat.rfm.groups.len(), 2);
                    assert_eq!(
                        repeat.rfm.groups[0].index.refnames,
                        ["repA description retained in FASTA"]
                    );
                    assert_eq!(repeat.rfm.groups[1].index.refnames, ["repB"]);
                    assert_eq!(repeat.rfm.groups[0].index.metadata.len, 100);
                    assert_eq!(repeat.rfm.groups[1].index.metadata.len, 70);
                }
                TypedProductionIndex::Large(loaded) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_eq!(loaded.alt().decoded.value.alts.len(), 1);
                    assert!(!loaded.index().metadata.linear_fm);
                    let repeat = loaded.repeat().unwrap();
                    assert_repeat_alt_breadth(&repeat.alt.decoded.value);
                    assert_eq!(
                        repeat.alt.decoded.value.haplotypes.as_ref().unwrap().len(),
                        2
                    );
                    assert_eq!(repeat.rfm.groups.len(), 2);
                    assert_eq!(
                        repeat.rfm.groups[0].index.refnames,
                        ["repA description retained in FASTA"]
                    );
                    assert_eq!(repeat.rfm.groups[1].index.refnames, ["repB"]);
                    assert_eq!(repeat.rfm.groups[0].index.metadata.len, 100);
                    assert_eq!(repeat.rfm.groups[1].index.metadata.len, 70);
                }
            }

            if endian == Endian::Little {
                let pristine_parent_reference_rollback_basename = dir
                    .path
                    .join(format!("repeat_cpp_parent_reference_rollback_{format:?}"));
                let pristine_parent_reference_rollback_repeat =
                    repeat_family_basename(&pristine_parent_reference_rollback_basename);
                fs::create_dir(reference_path(
                    &pristine_parent_reference_rollback_basename,
                    4,
                    format,
                ))
                .unwrap();
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("2")
                    .arg("--ntoa")
                    .arg("--snp")
                    .arg(&parent_snp_path)
                    .arg("--repeat-ref")
                    .arg(&repeat_path)
                    .arg("--repeat-info")
                    .arg(&repeat_info_path)
                    .arg("--repeat-snp")
                    .arg(&repeat_snp_path)
                    .arg("--repeat-haplotype")
                    .arg(&repeat_haplotype_path)
                    .arg(&parent_path)
                    .arg(&pristine_parent_reference_rollback_basename)
                    .output()
                    .unwrap();
                assert!(
                    !output.status.success(),
                    "{builder_name} parent part-4 rollback fixture unexpectedly succeeded for {format:?}"
                );
                for part in 1..=8 {
                    assert!(
                        !reference_path(&pristine_parent_reference_rollback_basename, part, format)
                            .exists()
                    );
                    assert!(
                        !reference_path(&pristine_parent_reference_rollback_repeat, part, format)
                            .exists()
                    );
                }

                let staged_parent_reference_rollback_basename = dir
                    .path
                    .join(format!("repeat_rust_parent_reference_rollback_{format:?}"));
                let staged_parent_reference_rollback_repeat =
                    repeat_family_basename(&staged_parent_reference_rollback_basename);
                fs::create_dir(reference_path(
                    &staged_parent_reference_rollback_basename,
                    4,
                    format,
                ))
                .unwrap();
                assert!(matches!(
                    build_and_write_bounded_graph_repeat_index_family_with_read_options(
                        &[parent.as_slice()],
                        &[repeat.as_slice()],
                        ReferenceBuildOptions { format, endian },
                        ReferenceReadOptions { ns_to_as: true },
                        AltBuildInputs {
                            snps: Some(parent_snps),
                            ..AltBuildInputs::default()
                        },
                        AltBuildInputs {
                            snps: Some(repeat_snps),
                            haplotypes: Some(repeat_haplotypes),
                            ..AltBuildInputs::default()
                        },
                        repeat_info,
                        GfmBuildOptions::hisat2_graph_defaults(format),
                        2,
                        &staged_parent_reference_rollback_basename,
                    ),
                    Err(ReferenceBuildError::Io { .. })
                ));
                for part in 1..=8 {
                    assert!(
                        !reference_path(&staged_parent_reference_rollback_basename, part, format)
                            .exists()
                    );
                    assert!(
                        !reference_path(&staged_parent_reference_rollback_repeat, part, format)
                            .exists()
                    );
                }

                let pristine_parent_late_rollback_basename = dir
                    .path
                    .join(format!("repeat_cpp_parent_late_rollback_{format:?}"));
                let pristine_parent_late_rollback_repeat =
                    repeat_family_basename(&pristine_parent_late_rollback_basename);
                fs::create_dir(reference_path(
                    &pristine_parent_late_rollback_basename,
                    6,
                    format,
                ))
                .unwrap();
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("2")
                    .arg("--ntoa")
                    .arg("--snp")
                    .arg(&parent_snp_path)
                    .arg("--repeat-ref")
                    .arg(&repeat_path)
                    .arg("--repeat-info")
                    .arg(&repeat_info_path)
                    .arg("--repeat-snp")
                    .arg(&repeat_snp_path)
                    .arg("--repeat-haplotype")
                    .arg(&repeat_haplotype_path)
                    .arg(&parent_path)
                    .arg(&pristine_parent_late_rollback_basename)
                    .output()
                    .unwrap();
                assert!(
                    !output.status.success(),
                    "{builder_name} parent part-6 rollback fixture unexpectedly succeeded for {format:?}"
                );
                for part in 1..=8 {
                    assert!(
                        !reference_path(&pristine_parent_late_rollback_basename, part, format)
                            .exists()
                    );
                    assert!(
                        !reference_path(&pristine_parent_late_rollback_repeat, part, format)
                            .exists()
                    );
                }

                let staged_parent_late_rollback_basename = dir
                    .path
                    .join(format!("repeat_rust_parent_late_rollback_{format:?}"));
                let staged_parent_late_rollback_repeat =
                    repeat_family_basename(&staged_parent_late_rollback_basename);
                fs::create_dir(reference_path(
                    &staged_parent_late_rollback_basename,
                    6,
                    format,
                ))
                .unwrap();
                assert!(matches!(
                    build_and_write_bounded_graph_repeat_index_family_with_read_options(
                        &[parent.as_slice()],
                        &[repeat.as_slice()],
                        ReferenceBuildOptions { format, endian },
                        ReferenceReadOptions { ns_to_as: true },
                        AltBuildInputs {
                            snps: Some(parent_snps),
                            ..AltBuildInputs::default()
                        },
                        AltBuildInputs {
                            snps: Some(repeat_snps),
                            haplotypes: Some(repeat_haplotypes),
                            ..AltBuildInputs::default()
                        },
                        repeat_info,
                        GfmBuildOptions::hisat2_graph_defaults(format),
                        2,
                        &staged_parent_late_rollback_basename,
                    ),
                    Err(ReferenceBuildError::Io { .. })
                ));
                for part in 1..=8 {
                    assert!(
                        !reference_path(&staged_parent_late_rollback_basename, part, format)
                            .exists()
                    );
                    assert!(
                        !reference_path(&staged_parent_late_rollback_repeat, part, format).exists()
                    );
                }

                let pristine_rollback_basename =
                    dir.path.join(format!("repeat_cpp_rollback_{format:?}"));
                let pristine_rollback_repeat = repeat_family_basename(&pristine_rollback_basename);
                for part in [5, 6, 8] {
                    fs::create_dir(reference_path(&pristine_rollback_repeat, part, format))
                        .unwrap();
                }
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("2")
                    .arg("--ntoa")
                    .arg("--snp")
                    .arg(&parent_snp_path)
                    .arg("--repeat-ref")
                    .arg(&repeat_path)
                    .arg("--repeat-info")
                    .arg(&repeat_info_path)
                    .arg("--repeat-snp")
                    .arg(&repeat_snp_path)
                    .arg("--repeat-haplotype")
                    .arg(&repeat_haplotype_path)
                    .arg(&parent_path)
                    .arg(&pristine_rollback_basename)
                    .output()
                    .unwrap();
                assert!(
                    !output.status.success(),
                    "{builder_name} repeat rollback fixture unexpectedly succeeded for {format:?}"
                );
                for part in 1..=8 {
                    assert!(!reference_path(&pristine_rollback_basename, part, format).exists());
                    assert!(!reference_path(&pristine_rollback_repeat, part, format).exists());
                }

                let rust_rollback_basename =
                    dir.path.join(format!("repeat_rust_rollback_{format:?}"));
                let rust_rollback_repeat = repeat_family_basename(&rust_rollback_basename);
                for part in [5, 6, 8] {
                    fs::create_dir(reference_path(&rust_rollback_repeat, part, format)).unwrap();
                }
                assert!(matches!(
                    family.write(&rust_rollback_basename),
                    Err(ReferenceBuildError::Io { .. })
                ));
                for part in 1..=8 {
                    assert!(!reference_path(&rust_rollback_basename, part, format).exists());
                    assert!(!reference_path(&rust_rollback_repeat, part, format).exists());
                }

                let staged_rollback_basename = dir
                    .path
                    .join(format!("repeat_rust_staged_rollback_{format:?}"));
                let staged_rollback_repeat = repeat_family_basename(&staged_rollback_basename);
                for part in [5, 6, 8] {
                    fs::create_dir(reference_path(&staged_rollback_repeat, part, format)).unwrap();
                }
                assert!(matches!(
                    build_and_write_bounded_graph_repeat_index_family_with_read_options(
                        &[parent.as_slice()],
                        &[repeat.as_slice()],
                        ReferenceBuildOptions { format, endian },
                        ReferenceReadOptions { ns_to_as: true },
                        AltBuildInputs {
                            snps: Some(parent_snps),
                            ..AltBuildInputs::default()
                        },
                        AltBuildInputs {
                            snps: Some(repeat_snps),
                            haplotypes: Some(repeat_haplotypes),
                            ..AltBuildInputs::default()
                        },
                        repeat_info,
                        GfmBuildOptions::hisat2_graph_defaults(format),
                        2,
                        &staged_rollback_basename,
                    ),
                    Err(ReferenceBuildError::Io { .. })
                ));
                for part in 1..=8 {
                    assert!(!reference_path(&staged_rollback_basename, part, format).exists());
                    assert!(!reference_path(&staged_rollback_repeat, part, format).exists());
                }

                let pristine_repeat_part2_rollback_basename = dir
                    .path
                    .join(format!("repeat_cpp_part2_rollback_{format:?}"));
                let pristine_repeat_part2_rollback_repeat =
                    repeat_family_basename(&pristine_repeat_part2_rollback_basename);
                fs::create_dir(reference_path(
                    &pristine_repeat_part2_rollback_repeat,
                    2,
                    format,
                ))
                .unwrap();
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("2")
                    .arg("--ntoa")
                    .arg("--snp")
                    .arg(&parent_snp_path)
                    .arg("--repeat-ref")
                    .arg(&repeat_path)
                    .arg("--repeat-info")
                    .arg(&repeat_info_path)
                    .arg("--repeat-snp")
                    .arg(&repeat_snp_path)
                    .arg("--repeat-haplotype")
                    .arg(&repeat_haplotype_path)
                    .arg(&parent_path)
                    .arg(&pristine_repeat_part2_rollback_basename)
                    .output()
                    .unwrap();
                assert!(
                    !output.status.success(),
                    "{builder_name} repeat part-2 rollback fixture unexpectedly succeeded for {format:?}"
                );
                for part in 1..=8 {
                    assert!(
                        !reference_path(&pristine_repeat_part2_rollback_basename, part, format)
                            .exists()
                    );
                    assert!(
                        !reference_path(&pristine_repeat_part2_rollback_repeat, part, format)
                            .exists()
                    );
                }

                let staged_repeat_part2_rollback_basename = dir
                    .path
                    .join(format!("repeat_rust_staged_part2_rollback_{format:?}"));
                let staged_repeat_part2_rollback_repeat =
                    repeat_family_basename(&staged_repeat_part2_rollback_basename);
                fs::create_dir(reference_path(
                    &staged_repeat_part2_rollback_repeat,
                    2,
                    format,
                ))
                .unwrap();
                assert!(matches!(
                    build_and_write_bounded_graph_repeat_index_family_with_read_options(
                        &[parent.as_slice()],
                        &[repeat.as_slice()],
                        ReferenceBuildOptions { format, endian },
                        ReferenceReadOptions { ns_to_as: true },
                        AltBuildInputs {
                            snps: Some(parent_snps),
                            ..AltBuildInputs::default()
                        },
                        AltBuildInputs {
                            snps: Some(repeat_snps),
                            haplotypes: Some(repeat_haplotypes),
                            ..AltBuildInputs::default()
                        },
                        repeat_info,
                        GfmBuildOptions::hisat2_graph_defaults(format),
                        2,
                        &staged_repeat_part2_rollback_basename,
                    ),
                    Err(ReferenceBuildError::Io { .. })
                ));
                for part in 1..=8 {
                    assert!(
                        !reference_path(&staged_repeat_part2_rollback_basename, part, format)
                            .exists()
                    );
                    assert!(
                        !reference_path(&staged_repeat_part2_rollback_repeat, part, format)
                            .exists()
                    );
                }
            }
        }

        assert!(matches!(
            build_bounded_repeat_index_source_blockwise_with_read_options(
                &[parent.as_slice()],
                &[repeat.as_slice()],
                ReferenceBuildOptions {
                    format: IndexFormat::Small,
                    endian: Endian::Little,
                },
                ReferenceReadOptions { ns_to_as: true },
                GfmBuildOptions::hisat2_graph_defaults(IndexFormat::Small),
                AltBuildInputs {
                    snps: Some(repeat_snps),
                    haplotypes: Some(repeat_haplotypes),
                    ..AltBuildInputs::default()
                },
                repeat_info,
                RepeatLocalRfmBuildOptions {
                    thread_count: 0,
                    seed: 0,
                },
            ),
            Err(ReferenceBuildError::UnsupportedGfmLayout(
                "repeat LocalRFM thread count must be positive"
            ))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn repeat_info_assert_boundaries_use_pristine_abort_and_rust_rejection() {
        use std::os::unix::process::ExitStatusExt;

        // `gfm.h` places four repeat-info failures before a diagnostic/throw:
        // ALT-list count mismatch, ambiguous and out-of-range parent
        // coordinates, and `repPos < baseOff`. The supplied release builders
        // compile assertions out with `-DNDEBUG`, so this authority uses the
        // pinned Makefile's debug target flags in a private temporary output.
        // SIGABRT deliberately bypasses ordinary rollback/destructor cleanup;
        // the Rust checks below are explicit rejection and staged cleanup, not
        // byte/process parity for an aborted C++ build or for NDEBUG behavior.
        fn compile_pristine_debug_builder(origin: &Path, output: &Path, large: bool) {
            let version = fs::read_to_string(origin.join("VERSION"))
                .unwrap()
                .trim()
                .to_string();
            let compiler_options = "-O0 -g3 -m64 -msse2 -DPOPCNT_CAPABILITY -std=c++11";
            let sources = [
                "hisat2_build.cpp",
                "ccnt_lut.cpp",
                "ref_read.cpp",
                "alphabet.cpp",
                "shmem.cpp",
                "edit.cpp",
                "gfm.cpp",
                "reference.cpp",
                "ds.cpp",
                "multikey_qsort.cpp",
                "limit.cpp",
                "random_source.cpp",
                "tinythread.cpp",
                "diff_sample.cpp",
                "hisat2_build_main.cpp",
            ]
            .map(|source| origin.join(source));

            let mut command = Command::new("g++");
            if large {
                command.arg("-DBOWTIE2_64BIT_INDEX");
            }
            command
                .args([
                    "-O0",
                    "-g3",
                    "-m64",
                    "-msse2",
                    &format!("-DCOMPILER_OPTIONS=\"{compiler_options}\""),
                    "-DPOPCNT_CAPABILITY",
                    "-std=c++11",
                    "-fno-strict-aliasing",
                    &format!("-DHISAT2_VERSION=\"{version}\""),
                    "-DBUILD_HOST=\"assert-boundary-audit\"",
                    "-DBUILD_TIME=\"assert-boundary-audit\"",
                    "-DCOMPILER_VERSION=\"assert-boundary-audit\"",
                    "-D_LARGEFILE_SOURCE",
                    "-D_FILE_OFFSET_BITS=64",
                    "-D_GNU_SOURCE",
                    "-DBOWTIE_MM",
                    "-DBOWTIE2",
                    "-Wall",
                    "-DMASSIVE_DATA_RLCSA",
                    "-I.",
                    "-Ithird_party",
                    "-o",
                ])
                .arg(output)
                .args(sources)
                .arg("-lpthread");
            let compilation = command.current_dir(origin).output().unwrap();
            let status = compilation.status;
            assert!(
                status.success(),
                "pinned debug builder authority compilation failed: {status}\n{}",
                String::from_utf8_lossy(&compilation.stderr)
            );
        }

        let _repeat_rfm_guard = REPEAT_RFM_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = TestDir::new();
        let parent = b">chr\nAAAAAAAAAANAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n>chr2\nAAAA\n";
        let repeat = format!(">rep\n{}\n", "ACGT".repeat(12)).into_bytes();
        let parent_snps = b"parent_snp single chr 20 C\n";
        let repeat_snps = b"repeat_snp single rep 4 C\n";
        let cases: [(&str, &[u8], &str); 5] = [
            (
                "alt_count_mismatch",
                &b">family*0 rep 0 32 1 2 repeat_snp chr:0:+\n"[..],
                "repeat ALT-name count does not match declared count",
            ),
            (
                "ambiguous_parent_coordinate",
                &b">family*0 rep 0 32 1 1 repeat_snp chr:10:+\n"[..],
                "parent repeat coordinate falls in an ambiguous stretch",
            ),
            (
                "parent_coordinate_crosses_reference",
                &b">family*0 rep 0 32 1 1 repeat_snp chr:50:+\n"[..],
                "parent repeat coordinate lies beyond its reference",
            ),
            (
                "parent_coordinate_beyond_reference",
                &b">family*0 rep 0 32 1 1 repeat_snp chr2:10:+\n"[..],
                "parent repeat coordinate lies beyond its reference",
            ),
            (
                "allele_position_precedes_base_offset",
                &b">familyA*0 rep 0 16 1 1 repeat_snp chr:0:+\n\
                   >familyB*0 rep 16 16 1 1 repeat_snp chr:0:+\n\
                   >familyB*1 rep 8 24 1 1 repeat_snp chr:0:+\n"[..],
                "repeat allele position precedes its group base offset",
            ),
        ];

        let parent_path = dir.path.join("malformed_repeat_parent.fa");
        let repeat_path = dir.path.join("malformed_repeat_reference.fa");
        let parent_snp_path = dir.path.join("malformed_repeat_parent.snp");
        let repeat_snp_path = dir.path.join("malformed_repeat_reference.snp");
        fs::write(&parent_path, parent).unwrap();
        fs::write(&repeat_path, &repeat).unwrap();
        fs::write(&parent_snp_path, parent_snps).unwrap();
        fs::write(&repeat_snp_path, repeat_snps).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let small_debug_builder = dir.path.join("hisat2-build-s-debug-assert-boundary");
        let large_debug_builder = dir.path.join("hisat2-build-l-debug-assert-boundary");
        compile_pristine_debug_builder(&origin, &small_debug_builder, false);
        compile_pristine_debug_builder(&origin, &large_debug_builder, true);

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let debug_builder = match format {
                IndexFormat::Small => &small_debug_builder,
                IndexFormat::Large => &large_debug_builder,
            };
            for &(name, repeat_info, rust_reason) in &cases {
                let repeat_info_path = dir
                    .path
                    .join(format!("repeat_assert_{name}_{format:?}.info"));
                fs::write(&repeat_info_path, repeat_info).unwrap();
                let pristine_basename = dir
                    .path
                    .join(format!("repeat_assert_cpp_{name}_{format:?}"));
                let output = Command::new(debug_builder)
                    .arg("--quiet")
                    .arg("-p")
                    .arg("2")
                    .arg("--snp")
                    .arg(&parent_snp_path)
                    .arg("--repeat-ref")
                    .arg(&repeat_path)
                    .arg("--repeat-info")
                    .arg(&repeat_info_path)
                    .arg("--repeat-snp")
                    .arg(&repeat_snp_path)
                    .arg(&parent_path)
                    .arg(&pristine_basename)
                    .output()
                    .unwrap();
                assert!(
                    !output.status.success(),
                    "debug builder unexpectedly accepted assert-boundary case {name}"
                );
                assert_eq!(
                    output.status.signal(),
                    Some(6),
                    "{format:?}/{name} debug builder did not terminate via assertion: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    String::from_utf8_lossy(&output.stderr).contains("Assertion"),
                    "{format:?}/{name} debug builder did not report an assertion: {}",
                    String::from_utf8_lossy(&output.stderr)
                );

                let rust_basename = dir
                    .path
                    .join(format!("repeat_assert_rust_{name}_{format:?}"));
                let rust_error = build_and_write_bounded_graph_repeat_index_family(
                    &[parent.as_slice()],
                    &[repeat.as_slice()],
                    ReferenceBuildOptions {
                        format,
                        endian: Endian::Little,
                    },
                    AltBuildInputs {
                        snps: Some(parent_snps),
                        ..AltBuildInputs::default()
                    },
                    AltBuildInputs {
                        snps: Some(repeat_snps),
                        ..AltBuildInputs::default()
                    },
                    repeat_info,
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    2,
                    &rust_basename,
                )
                .unwrap_err();
                assert!(
                    matches!(
                        &rust_error,
                        ReferenceBuildError::InvalidRepeatInput { reason, .. }
                            if *reason == rust_reason
                    ),
                    "{format:?}/{name} unexpected Rust rejection: {rust_error:?}"
                );
                let rust_repeat_basename = repeat_family_basename(&rust_basename);
                for part in 1..=8 {
                    assert!(!reference_path(&rust_basename, part, format).exists());
                    assert!(!reference_path(&rust_repeat_basename, part, format).exists());
                }
            }
        }
    }

    #[test]
    fn malformed_repeat_info_matches_pristine_failure_and_registered_cleanup() {
        let dir = TestDir::new();
        let parent = b">chr\nAAAAAAAAAANAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n";
        let repeat = b">rep\nACGTACGTACGTACGTACGTACGTACGTACGT\n";
        let parent_snps = b"parent_snp single chr 20 C\n";
        let repeat_snps = b"repeat_snp single rep 4 C\n";
        let cases: [(&str, &[u8]); 6] = [
            (
                "missing_marker",
                &b"family*0 rep 0 32 1 1 repeat_snp chr:0:+\n"[..],
            ),
            (
                "missing_repeat_reference",
                &b">family*0 absent 0 32 1 1 repeat_snp chr:0:+\n"[..],
            ),
            (
                "unknown_alt_name",
                &b">family*0 rep 0 32 1 1 absent_snp chr:0:+\n"[..],
            ),
            (
                "missing_parent_reference",
                &b">family*0 rep 0 32 1 1 repeat_snp absent:0:+\n"[..],
            ),
            (
                "malformed_parent_coordinate",
                &b">family*0 rep 0 32 1 1 repeat_snp chr0+\n"[..],
            ),
            (
                "terminal_length_mismatch",
                &b">family*0 rep 0 31 1 1 repeat_snp chr:0:+\n"[..],
            ),
        ];

        let parent_path = dir.path.join("malformed_repeat_parent.fa");
        let repeat_path = dir.path.join("malformed_repeat_reference.fa");
        let parent_snp_path = dir.path.join("malformed_repeat_parent.snp");
        let repeat_snp_path = dir.path.join("malformed_repeat_reference.snp");
        fs::write(&parent_path, parent).unwrap();
        fs::write(&repeat_path, repeat).unwrap();
        fs::write(&parent_snp_path, parent_snps).unwrap();
        fs::write(&repeat_snp_path, repeat_snps).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            for &(name, repeat_info) in &cases {
                let repeat_info_path = dir
                    .path
                    .join(format!("malformed_repeat_{name}_{format:?}.info"));
                fs::write(&repeat_info_path, repeat_info).unwrap();
                let pristine_basename = dir
                    .path
                    .join(format!("malformed_repeat_cpp_{name}_{format:?}"));
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("2")
                    .arg("--snp")
                    .arg(&parent_snp_path)
                    .arg("--repeat-ref")
                    .arg(&repeat_path)
                    .arg("--repeat-info")
                    .arg(&repeat_info_path)
                    .arg("--repeat-snp")
                    .arg(&repeat_snp_path)
                    .arg(&parent_path)
                    .arg(&pristine_basename)
                    .output()
                    .unwrap();
                assert!(
                    !output.status.success(),
                    "{builder_name} unexpectedly accepted malformed repeat-info case {name}"
                );

                let pristine_repeat_basename = repeat_family_basename(&pristine_basename);
                for part in 1..=8 {
                    assert!(
                        !reference_path(&pristine_basename, part, format).exists(),
                        "{format:?}/{name} pristine retained parent part {part}"
                    );
                    assert!(
                        !reference_path(&pristine_repeat_basename, part, format).exists(),
                        "{format:?}/{name} pristine retained repeat part {part}"
                    );
                }

                let rust_basename = dir
                    .path
                    .join(format!("malformed_repeat_rust_{name}_{format:?}"));
                assert!(matches!(
                    build_and_write_bounded_graph_repeat_index_family(
                        &[parent.as_slice()],
                        &[repeat.as_slice()],
                        ReferenceBuildOptions {
                            format,
                            endian: Endian::Little,
                        },
                        AltBuildInputs {
                            snps: Some(parent_snps),
                            ..AltBuildInputs::default()
                        },
                        AltBuildInputs {
                            snps: Some(repeat_snps),
                            ..AltBuildInputs::default()
                        },
                        repeat_info,
                        GfmBuildOptions::hisat2_graph_defaults(format),
                        2,
                        &rust_basename,
                    ),
                    Err(ReferenceBuildError::InvalidRepeatInput { .. })
                ));
                let rust_repeat_basename = repeat_family_basename(&rust_basename);
                for part in 1..=8 {
                    assert!(!reference_path(&rust_basename, part, format).exists());
                    assert!(!reference_path(&rust_repeat_basename, part, format).exists());
                }
            }
        }
    }

    #[test]
    fn matches_pristine_cpp_for_width_endian_and_fasta_edges() {
        let dir = TestDir::new();
        let input1 = b">leading\r\nNNacgtRTA-\r\n>empty\r\n>only_gaps\r\nBDHKMNRSVWXY.-\r\n>commentish\r\nAC# comment ACGT N\r\nTG\r\n>\r\ntca\r\n";
        let input2 = b">second\nuA1C?G!T\n>trailing\nACNN";
        let fasta1 = dir.path.join("one.fa");
        let fasta2 = dir.path.join("two.fa");
        let empty_fasta = dir.path.join("empty.fa");
        fs::write(&fasta1, input1).unwrap();
        fs::write(&fasta2, input2).unwrap();
        fs::write(&empty_fasta, []).unwrap();
        let fasta_arg = format!(
            "{},{},{}",
            fasta1.display(),
            empty_fasta.display(),
            fasta2.display()
        );
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, endian, builder_name) in [
            (IndexFormat::Small, Endian::Little, "hisat2-build-s"),
            (IndexFormat::Small, Endian::Big, "hisat2-build-s"),
            (IndexFormat::Large, Endian::Little, "hisat2-build-l"),
            (IndexFormat::Large, Endian::Big, "hisat2-build-l"),
        ] {
            let suffix = format!("{:?}_{:?}", format, endian).to_ascii_lowercase();
            let cpp_basename = dir.path.join(format!("cpp_{suffix}"));
            let rust_basename = dir.path.join(format!("rust_{suffix}"));
            let packed_rust_basename = dir.path.join(format!("packed_rust_{suffix}"));
            let mut command = Command::new(origin.join(builder_name));
            command.arg("--justref").arg("--quiet");
            if endian == Endian::Big {
                command.arg("--big");
            }
            let output = command.arg(&fasta_arg).arg(&cpp_basename).output().unwrap();
            assert!(
                output.status.success(),
                "{builder_name} failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let built = build_reference_index(
                &[input1, &[], input2],
                ReferenceBuildOptions { format, endian },
            )
            .unwrap();
            let packed_built = build_packed_reference_index(
                &[input1, &[], input2],
                ReferenceBuildOptions { format, endian },
            )
            .unwrap();
            built.write(&rust_basename).unwrap();
            packed_built.write(&packed_rust_basename).unwrap();

            assert_eq!(packed_built.records, built.records);
            assert_eq!(packed_built.packed, built.packed);
            assert_eq!(packed_built.reference_names, built.reference_names);
            assert_eq!(packed_built.unambiguous_len, built.unambiguous_len);
            assert_eq!(packed_built.reference_len, built.reference_len);
            assert_eq!(packed_built.joined.len(), built.joined.len());
            for index in 0..built.joined.len() {
                assert_eq!(packed_built.joined.base(index), built.joined[index]);
            }
            assert_eq!(
                packed_built.joined,
                PackedDnaString::from_bases(&built.joined).unwrap()
            );

            for part in [3, 4] {
                let cpp = reference_path(&cpp_basename, part, format);
                let rust = reference_path(&rust_basename, part, format);
                let packed_rust = reference_path(&packed_rust_basename, part, format);
                assert_eq!(
                    fs::read(&rust).unwrap(),
                    fs::read(&cpp).unwrap(),
                    "{format:?} {endian:?} .{part} differs"
                );
                assert_eq!(
                    fs::read(&packed_rust).unwrap(),
                    fs::read(&cpp).unwrap(),
                    "{format:?} {endian:?} direct-packed .{part} differs"
                );
            }

            match read_reference_index_pair(&rust_basename, format).unwrap() {
                TypedGfmReferenceIndex::Small(discovered) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_round_trip(&discovered.reference, &built);
                }
                TypedGfmReferenceIndex::Large(discovered) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_round_trip(&discovered.reference, &built);
                }
            }
        }
    }

    #[test]
    fn matches_pristine_cpp_complete_global_gfm_for_width_and_endian() {
        let dir = TestDir::new();
        let input1 = b">one name\nNNACGT-RTA\n>discarded\n>\nAA\n";
        let mut input2 = b">two words\ncGxTNN\n>multi side\n".to_vec();
        for index in 0..513usize {
            input2.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        input2.push(b'\n');
        let fasta1 = dir.path.join("reference_one.fa");
        let fasta2 = dir.path.join("reference_two.fa");
        fs::write(&fasta1, input1).unwrap();
        fs::write(&fasta2, &input2).unwrap();
        let fasta_arg = format!("{},{}", fasta1.display(), fasta2.display());
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, endian, builder_name) in [
            (IndexFormat::Small, Endian::Little, "hisat2-build-s"),
            (IndexFormat::Small, Endian::Big, "hisat2-build-s"),
            (IndexFormat::Large, Endian::Little, "hisat2-build-l"),
            (IndexFormat::Large, Endian::Big, "hisat2-build-l"),
        ] {
            let suffix = format!("metadata_{format:?}_{endian:?}").to_ascii_lowercase();
            let basename = dir.path.join(suffix);
            let mut command = Command::new(origin.join(builder_name));
            command.arg("--quiet");
            if endian == Endian::Big {
                command.arg("--big");
            }
            let output = command.arg(&fasta_arg).arg(&basename).output().unwrap();
            assert!(
                output.status.success(),
                "{builder_name} failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let built =
                build_reference_index(&[input1, &input2], ReferenceBuildOptions { format, endian })
                    .unwrap();
            let direct_packed_built = build_packed_reference_index(
                &[input1, &input2],
                ReferenceBuildOptions { format, endian },
            )
            .unwrap();
            let gfm_options = GfmBuildOptions::hisat2_defaults(format);
            let prefix = built.gfm_primary_prefix_bytes(gfm_options).unwrap();
            let primary = fs::read(reference_path(&basename, 1, format)).unwrap();
            assert_eq!(
                &primary[..prefix.len()],
                prefix,
                "{format:?} {endian:?} GFM header/join prefix differs"
            );
            let names = built.reference_names_bytes();
            assert!(
                primary.ends_with(&names),
                "{format:?} {endian:?} reference-name tail differs"
            );
            let secondary = fs::read(reference_path(&basename, 2, format)).unwrap();
            assert_eq!(
                &secondary[..4],
                built.gfm_secondary_prefix_bytes(),
                "{format:?} {endian:?} secondary sentinel differs"
            );

            let suffix_array = built.naive_linear_suffix_array().unwrap();
            let pair = built
                .linear_gfm_index_pair(gfm_options, &suffix_array)
                .unwrap();
            let blockwise_pair = built
                .linear_gfm_index_pair_blockwise(
                    gfm_options,
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: 41,
                        period: 64,
                        seed: 0,
                    },
                )
                .unwrap();
            let packed_blockwise_pair = built
                .linear_gfm_index_pair_blockwise_packed(
                    gfm_options,
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: 41,
                        period: 64,
                        seed: 0,
                    },
                )
                .unwrap();
            let direct_packed_blockwise_pair = direct_packed_built
                .linear_gfm_index_pair_blockwise(
                    gfm_options,
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: 41,
                        period: 64,
                        seed: 0,
                    },
                )
                .unwrap();
            let threaded_block_base = dir
                .path
                .join(format!("threaded_blocks_{format:?}_{endian:?}"));
            let threaded_pair = built
                .linear_gfm_index_pair_threaded_blockwise(
                    gfm_options,
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: 41,
                        period: 64,
                        seed: 0,
                    },
                    3,
                    &threaded_block_base,
                )
                .unwrap();
            let packed_threaded_block_base = dir
                .path
                .join(format!("packed_threaded_blocks_{format:?}_{endian:?}"));
            let packed_threaded_pair = built
                .linear_gfm_index_pair_threaded_blockwise_packed(
                    gfm_options,
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: 41,
                        period: 64,
                        seed: 0,
                    },
                    3,
                    &packed_threaded_block_base,
                )
                .unwrap();
            let direct_packed_threaded_block_base = dir.path.join(format!(
                "direct_packed_threaded_blocks_{format:?}_{endian:?}"
            ));
            let direct_packed_threaded_pair = direct_packed_built
                .linear_gfm_index_pair_threaded_blockwise(
                    gfm_options,
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: 41,
                        period: 64,
                        seed: 0,
                    },
                    3,
                    &direct_packed_threaded_block_base,
                )
                .unwrap();
            assert_bytes_equal(
                &blockwise_pair.primary,
                &pair.primary,
                &format!("{format:?} {endian:?} blockwise-stream primary"),
            );
            assert_bytes_equal(
                &blockwise_pair.secondary,
                &pair.secondary,
                &format!("{format:?} {endian:?} blockwise-stream secondary"),
            );
            assert_bytes_equal(
                &threaded_pair.primary,
                &pair.primary,
                &format!("{format:?} {endian:?} threaded-blockwise primary"),
            );
            assert_bytes_equal(
                &threaded_pair.secondary,
                &pair.secondary,
                &format!("{format:?} {endian:?} threaded-blockwise secondary"),
            );
            assert_bytes_equal(
                &packed_blockwise_pair.primary,
                &pair.primary,
                &format!("{format:?} {endian:?} packed-blockwise primary"),
            );
            assert_bytes_equal(
                &packed_blockwise_pair.secondary,
                &pair.secondary,
                &format!("{format:?} {endian:?} packed-blockwise secondary"),
            );
            assert_bytes_equal(
                &packed_threaded_pair.primary,
                &pair.primary,
                &format!("{format:?} {endian:?} packed-threaded primary"),
            );
            assert_bytes_equal(
                &packed_threaded_pair.secondary,
                &pair.secondary,
                &format!("{format:?} {endian:?} packed-threaded secondary"),
            );
            assert_bytes_equal(
                &direct_packed_blockwise_pair.primary,
                &pair.primary,
                &format!("{format:?} {endian:?} direct-packed primary"),
            );
            assert_bytes_equal(
                &direct_packed_blockwise_pair.secondary,
                &pair.secondary,
                &format!("{format:?} {endian:?} direct-packed secondary"),
            );
            assert_bytes_equal(
                &direct_packed_threaded_pair.primary,
                &pair.primary,
                &format!("{format:?} {endian:?} direct-packed-threaded primary"),
            );
            assert_bytes_equal(
                &direct_packed_threaded_pair.secondary,
                &pair.secondary,
                &format!("{format:?} {endian:?} direct-packed-threaded secondary"),
            );
            let threaded_prefix = threaded_block_base
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            assert!(fs::read_dir(&dir.path).unwrap().all(|entry| {
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&threaded_prefix)
            }));
            let packed_threaded_prefix = packed_threaded_block_base
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            assert!(fs::read_dir(&dir.path).unwrap().all(|entry| {
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&packed_threaded_prefix)
            }));
            let direct_packed_threaded_prefix = direct_packed_threaded_block_base
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            assert!(fs::read_dir(&dir.path).unwrap().all(|entry| {
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&direct_packed_threaded_prefix)
            }));
            assert_bytes_equal(
                &pair.primary,
                &primary,
                &format!("{format:?} {endian:?} complete global primary"),
            );
            assert_bytes_equal(
                &pair.secondary,
                &secondary,
                &format!("{format:?} {endian:?} complete global secondary"),
            );

            let rust_basename = dir.path.join(format!("rust_header_{format:?}_{endian:?}"));
            fs::write(reference_path(&rust_basename, 1, format), &prefix).unwrap();
            match read_gfm_header_with_format(&rust_basename, format).unwrap() {
                TypedGfmHeader::Small(discovered) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_gfm_header(&discovered.header, &built, gfm_options);
                }
                TypedGfmHeader::Large(discovered) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_gfm_header(&discovered.header, &built, gfm_options);
                }
            }

            let rust_pair_basename = dir.path.join(format!("rust_pair_{format:?}_{endian:?}"));
            pair.write(&rust_pair_basename, format).unwrap();
            match read_global_gfm_index_pair(&rust_pair_basename, format).unwrap() {
                TypedGfmGlobalIndex::Small(discovered) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_global_gfm(&discovered.index, &built, gfm_options, &suffix_array);
                }
                TypedGfmGlobalIndex::Large(discovered) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_global_gfm(&discovered.index, &built, gfm_options, &suffix_array);
                }
            }
        }
    }

    #[test]
    fn linear_no_alt_complete_family_matches_pristine_hierarchical_files() {
        let dir = TestDir::new();
        let mut fasta = b">gap_ref\nA".to_vec();
        fasta.extend(std::iter::repeat_n(b'N', 120_000));
        fasta.extend_from_slice(b"C\n>dense_ref\n");
        for index in 0..2_000usize {
            fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        fasta.push(b'\n');
        let fasta_path = dir.path.join("local_plan.fa");
        fs::write(&fasta_path, &fasta).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            let basename = dir.path.join(format!("local_plan_{format:?}"));
            let output = Command::new(origin.join(builder_name))
                .arg("--quiet")
                .arg("-p")
                .arg("1")
                .arg(&fasta_path)
                .arg(&basename)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{builder_name} failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let built = build_packed_reference_index(
                &[&fasta],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            let plan = built.local_gfm_window_plan().unwrap();
            assert_eq!(plan.reference_lengths, [120_002, 2_000]);
            assert_eq!(plan.windows.len(), 4);
            assert_eq!(plan.windows[0].unambiguous_len, 1);
            assert_eq!(plan.windows[1].unambiguous_len, 0);
            assert_eq!(plan.windows[2].unambiguous_len, 1);
            assert_eq!(plan.windows[3].unambiguous_len, 2_000);

            let pair = built.linear_local_gfm_index_pair().unwrap();
            let unpacked = build_reference_index(
                &[&fasta],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Big,
                },
            )
            .unwrap();
            let unpacked_pair = unpacked.linear_local_gfm_index_pair().unwrap();
            assert_eq!(pair, unpacked_pair);
            let pristine_primary = fs::read(reference_path(&basename, 5, format)).unwrap();
            let pristine_secondary = fs::read(reference_path(&basename, 6, format)).unwrap();
            assert_bytes_equal(
                &pair.primary,
                &pristine_primary,
                &format!("{format:?} complete local primary"),
            );
            assert_bytes_equal(
                &pair.secondary,
                &pristine_secondary,
                &format!("{format:?} complete local secondary"),
            );

            let no_alt = built.no_alt_index_pair().unwrap();
            assert_eq!(no_alt, unpacked.no_alt_index_pair().unwrap());
            assert_bytes_equal(
                &no_alt.seven,
                &fs::read(reference_path(&basename, 7, format)).unwrap(),
                &format!("{format:?} modern empty ALT primary"),
            );
            assert_bytes_equal(
                &no_alt.eight,
                &fs::read(reference_path(&basename, 8, format)).unwrap(),
                &format!("{format:?} modern empty ALT names"),
            );

            let rust_basename = dir.path.join(format!("rust_local_{format:?}"));
            let global = built
                .linear_gfm_index_pair_blockwise(
                    GfmBuildOptions::hisat2_defaults(format),
                    BlockwiseMembershipOptions {
                        format,
                        bucket_size: built.unambiguous_len + 1,
                        period: 1024,
                        seed: 0,
                    },
                )
                .unwrap();
            global.write(&rust_basename, format).unwrap();
            built.write(&rust_basename).unwrap();
            pair.write(&rust_basename, format).unwrap();
            no_alt.write(&rust_basename, format).unwrap();
            for part in 1..=8 {
                assert_bytes_equal(
                    &fs::read(reference_path(&rust_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&basename, part, format)).unwrap(),
                    &format!("{format:?} complete no-ALT family part {part}"),
                );
            }
            match read_local_gfm_indexes(&rust_basename).unwrap() {
                TypedGfmLocalIndexes::Small(discovered) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_local_window_plan(&discovered.local_indexes, &plan);
                }
                TypedGfmLocalIndexes::Large(discovered) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_local_window_plan(&discovered.local_indexes, &plan);
                }
            }
            match load_typed_index(&rust_basename).unwrap() {
                TypedLoadedIndex::Small(loaded) => {
                    assert_eq!(format, IndexFormat::Small);
                    let alt = loaded.alt.as_ref().expect("modern empty ALT pair");
                    assert!(alt.decoded.value.alts.is_empty());
                    assert!(alt.decoded.value.altnames.is_empty());
                    assert_eq!(alt.decoded.value.haplotypes, Some(Vec::new()));
                }
                TypedLoadedIndex::Large(loaded) => {
                    assert_eq!(format, IndexFormat::Large);
                    let alt = loaded.alt.as_ref().expect("modern empty ALT pair");
                    assert!(alt.decoded.value.alts.is_empty());
                    assert!(alt.decoded.value.altnames.is_empty());
                    assert_eq!(alt.decoded.value.haplotypes, Some(Vec::new()));
                }
            }

            match read_local_gfm_indexes(&basename).unwrap() {
                TypedGfmLocalIndexes::Small(discovered) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_local_window_plan(&discovered.local_indexes, &plan);
                }
                TypedGfmLocalIndexes::Large(discovered) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_local_window_plan(&discovered.local_indexes, &plan);
                }
            }
        }
    }

    #[test]
    fn full_size_single_block_repeat_local_rfm_reports_high_water() {
        fn vm_hwm_kb() -> u64 {
            fs::read_to_string("/proc/self/status")
                .unwrap()
                .lines()
                .find_map(|line| {
                    let value = line.strip_prefix("VmHWM:")?;
                    value
                        .trim()
                        .trim_end_matches("kB")
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
                .expect("Linux status must report VmHWM in kB")
        }

        const TEXT_LEN: usize = 120_000;
        let sequence = (0..TEXT_LEN)
            .map(|index| b"ACGT"[(index + (index / 7)) & 3])
            .collect::<Vec<_>>();
        let fasta = format!(">rep\n{}\n", String::from_utf8(sequence).unwrap()).into_bytes();
        let image = build_packed_reference_index(
            &[fasta.as_slice()],
            ReferenceBuildOptions {
                format: IndexFormat::Small,
                endian: Endian::Little,
            },
        )
        .unwrap();
        let options = GfmBuildOptions::hisat2_graph_defaults(IndexFormat::Small);
        let build_options = RepeatLocalRfmBuildOptions {
            thread_count: 2,
            seed: 0,
        };
        let dir = TestDir::new();
        let basename = dir.path.join("repeat_local_rfm");

        let before_hwm_kb = vm_hwm_kb();
        let stats = image
            .build_and_write_repeat_rfm_index_pair_source_blockwise(
                &[(TEXT_LEN as u64, TEXT_LEN as u64)],
                options,
                build_options,
                &basename,
            )
            .unwrap();
        let after_hwm_kb = vm_hwm_kb();

        assert_eq!(stats.len(), 1);
        assert!(stats[0].gbwt_total_len > stats[0].side_buffer_len);
        let expected_ftab_len = (1usize << (options.ftab_chars as usize * 2)) + 1;
        assert_eq!(stats[0].ftab_preallocated_len, expected_ftab_len);
        assert!(stats[0].sampled_offsets_written > 1);
        assert!(
            fs::metadata(reference_path(&basename, 1, IndexFormat::Small))
                .unwrap()
                .len()
                > 0
        );
        assert!(
            fs::metadata(reference_path(&basename, 2, IndexFormat::Small))
                .unwrap()
                .len()
                > 0
        );
        let repeat_temp_paths = take_repeat_suffix_array_test_paths();
        assert!(!repeat_temp_paths.is_empty());
        assert!(repeat_temp_paths.iter().all(|path| !path.exists()));
        assert!(after_hwm_kb >= before_hwm_kb);
        println!("VMHWM_BEFORE_KB={before_hwm_kb}");
        println!("VMHWM_AFTER_KB={after_hwm_kb}");
    }

    #[test]
    fn snp_alt_pair_matches_pristine_translation_sort_and_haplotypes() {
        let dir = TestDir::new();
        let fasta = b">chrA description\nACGTNNACGTAC\n>chrB\nTTGCA\n";
        let snps = b"# ignored comment\n\
zdel deletion chrA 8 2\n\
bsub single chrB 1 A\n\
ains insertion chrA 7 GT\n\
asub single chrA 3 A\n\
missing single absent 0 C\n\
same single chrA 0 A\n\
gap insertion chrA 4 AC\n\
bad single chrA 1 N\n";
        let fasta_path = dir.path.join("snp.fa");
        let snp_path = dir.path.join("snp.txt");
        fs::write(&fasta_path, fasta).unwrap();
        fs::write(&snp_path, snps).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            let basename = dir.path.join(format!("snp_{format:?}"));
            let output = Command::new(origin.join(builder_name))
                .arg("--quiet")
                .arg("-p")
                .arg("1")
                .arg("--snp")
                .arg(&snp_path)
                .arg(&fasta_path)
                .arg(&basename)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{builder_name} failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let built = build_packed_reference_index(
                &[fasta],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Big,
                },
            )
            .unwrap();
            let pair = built.snp_alt_index_pair(snps).unwrap();
            assert_bytes_equal(
                &pair.seven,
                &fs::read(reference_path(&basename, 7, format)).unwrap(),
                &format!("{format:?} translated SNP ALT primary"),
            );
            assert_bytes_equal(
                &pair.eight,
                &fs::read(reference_path(&basename, 8, format)).unwrap(),
                &format!("{format:?} translated SNP ALT names"),
            );
            match format {
                IndexFormat::Small => {
                    assert_snp_alt_db(&decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap())
                }
                IndexFormat::Large => {
                    assert_snp_alt_db(&decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap())
                }
            }
        }
    }

    #[test]
    fn explicit_haplotype_pair_matches_pristine_translation_filter_sort_and_remap() {
        let dir = TestDir::new();
        let fasta = b">chrA description\nACGTNNACGTAC\n>chrB\nTTGCA\n";
        let snps = b"# ignored comment\n\
zdel deletion chrA 8 2\n\
bsub single chrB 1 A\n\
ains insertion chrA 7 GT\n\
asub single chrA 3 A\n\
missing single absent 0 C\n\
same single chrA 0 A\n\
gap insertion chrA 4 AC\n\
bad single chrA 1 N\n";
        let haplotypes = b"# ignored comment\n\
hchrB chrB 0 2 bsub,missing\n\
hsecond chrA 7 10 ains,zdel,missing\n\
hfirst chrA 3 3 asub\n\
missing absent 0 1 asub\n\
gap chrA 4 4 asub\n\
cross chrA 3 7 asub,ains\n\
unknowns chrA 6 6 missing\n";
        let fasta_path = dir.path.join("haplotype.fa");
        let snp_path = dir.path.join("haplotype.snp");
        let haplotype_path = dir.path.join("haplotype.ht");
        fs::write(&fasta_path, fasta).unwrap();
        fs::write(&snp_path, snps).unwrap();
        fs::write(&haplotype_path, haplotypes).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            let basename = dir.path.join(format!("haplotype_{format:?}"));
            let output = Command::new(origin.join(builder_name))
                .arg("--quiet")
                .arg("-p")
                .arg("1")
                .arg("--snp")
                .arg(&snp_path)
                .arg("--haplotype")
                .arg(&haplotype_path)
                .arg(&fasta_path)
                .arg(&basename)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{builder_name} failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let built = build_packed_reference_index(
                &[fasta],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Big,
                },
            )
            .unwrap();
            let pair = built
                .snp_haplotype_alt_index_pair(snps, haplotypes)
                .unwrap();
            assert_bytes_equal(
                &pair.seven,
                &fs::read(reference_path(&basename, 7, format)).unwrap(),
                &format!("{format:?} explicit haplotype ALT primary"),
            );
            assert_bytes_equal(
                &pair.eight,
                &fs::read(reference_path(&basename, 8, format)).unwrap(),
                &format!("{format:?} explicit haplotype ALT names"),
            );
            match format {
                IndexFormat::Small => assert_explicit_haplotype_alt_db(
                    &decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap(),
                ),
                IndexFormat::Large => assert_explicit_haplotype_alt_db(
                    &decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap(),
                ),
            }
        }

        let built = build_packed_reference_index(
            &[fasta],
            ReferenceBuildOptions {
                format: IndexFormat::Small,
                endian: Endian::Little,
            },
        )
        .unwrap();
        assert!(matches!(
            built
                .snp_haplotype_alt_index_pair(snps, b"bad chrA 9 3 asub\n")
                .unwrap_err(),
            ReferenceBuildError::InvalidHaplotypeInput {
                record: 1,
                reason: "haplotype left exceeds right",
            }
        ));
    }

    #[test]
    fn combined_alt_graph_family_matches_pristine_translation_bytes_and_loads() {
        let dir = TestDir::new();
        let mut fasta = b">chrA description\n".to_vec();
        fasta.extend(std::iter::repeat_n(b'A', 40));
        fasta.extend_from_slice(b"NN");
        fasta.extend(std::iter::repeat_n(b'A', 80));
        fasta.extend_from_slice(b"\n>chrB\n");
        fasta.extend(std::iter::repeat_n(b'C', 60));
        fasta.push(b'\n');
        let snps = b"snp1 single chrA 52 C\nins insertion chrB 5 GT\n";
        let haplotypes = b"h2 chrB 5 5 ins\nh1 chrA 52 52 snp1\n";
        let splice_sites = b"# ignored comment\n\
chrA 50 70 +\n\
chrA 50 70 -\n\
chrA 10 30 +\n\
chrA 80 100 -\n\
chrB 20 40 -\n\
chrA 35 45 +\n\
chrA 40 50 +\n\
absent 10 30 +\n\
chrA 5 6 +\n";
        let exons = b"# ignored comment\n\
chrA 42 50 -\n\
chrA 0 10 +\n\
chrB 10 20 +\n\
chrA 35 45 +\n\
absent 0 10 +\n\
chrA 5 6 +\n";
        let fasta_path = dir.path.join("features.fa");
        let snp_path = dir.path.join("features.snp");
        let haplotype_path = dir.path.join("features.ht");
        let splice_site_path = dir.path.join("features.ss");
        let exon_path = dir.path.join("features.exon");
        fs::write(&fasta_path, &fasta).unwrap();
        fs::write(&snp_path, snps).unwrap();
        fs::write(&haplotype_path, haplotypes).unwrap();
        fs::write(&splice_site_path, splice_sites).unwrap();
        fs::write(&exon_path, exons).unwrap();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            let basename = dir.path.join(format!("features_{format:?}"));
            let output = Command::new(origin.join(builder_name))
                .arg("--quiet")
                .arg("-p")
                .arg("1")
                .arg("--snp")
                .arg(&snp_path)
                .arg("--haplotype")
                .arg(&haplotype_path)
                .arg("--ss")
                .arg(&splice_site_path)
                .arg("--exon")
                .arg(&exon_path)
                .arg(&fasta_path)
                .arg(&basename)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{builder_name} failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );

            let built = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Big,
                },
            )
            .unwrap();
            let pair = built
                .alt_index_pair(AltBuildInputs {
                    snps: Some(snps),
                    haplotypes: Some(haplotypes),
                    splice_sites: Some(splice_sites),
                    exons: Some(exons),
                })
                .unwrap();
            assert_bytes_equal(
                &pair.seven,
                &fs::read(reference_path(&basename, 7, format)).unwrap(),
                &format!("{format:?} splice/exon ALT primary"),
            );
            assert_bytes_equal(
                &pair.eight,
                &fs::read(reference_path(&basename, 8, format)).unwrap(),
                &format!("{format:?} splice/exon ALT names"),
            );
            match format {
                IndexFormat::Small => assert_splice_exon_alt_db(
                    &decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap(),
                ),
                IndexFormat::Large => assert_splice_exon_alt_db(
                    &decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap(),
                ),
            }

            let rust_basename = dir.path.join(format!("features_rust_{format:?}"));
            let family = build_bounded_graph_index_family(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
                AltBuildInputs {
                    snps: Some(snps),
                    haplotypes: Some(haplotypes),
                    splice_sites: Some(splice_sites),
                    exons: Some(exons),
                },
                GfmBuildOptions::hisat2_graph_defaults(format),
                1,
            )
            .unwrap_or_else(|error| {
                panic!("combined graph family build failed for {format:?}: {error}")
            });
            family.write(&rust_basename).unwrap();
            let path_backed_basename = dir.path.join(format!("features_path_backed_{format:?}"));
            build_and_write_bounded_graph_index_family_from_all_paths(
                std::slice::from_ref(&fasta_path),
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
                AltBuildPathInputs {
                    snps: Some(&snp_path),
                    haplotypes: Some(&haplotype_path),
                    splice_sites: Some(&splice_site_path),
                    exons: Some(&exon_path),
                },
                GfmBuildOptions::hisat2_graph_defaults(format),
                1,
                &path_backed_basename,
            )
            .unwrap_or_else(|error| {
                panic!("path-backed combined graph family failed for {format:?}: {error}")
            });
            for part in 1..=8 {
                assert_bytes_equal(
                    &fs::read(reference_path(&rust_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&basename, part, format)).unwrap(),
                    &format!("{format:?} combined ALT graph family part {part}"),
                );
                assert_bytes_equal(
                    &fs::read(reference_path(&path_backed_basename, part, format)).unwrap(),
                    &fs::read(reference_path(&basename, part, format)).unwrap(),
                    &format!("{format:?} path-backed combined graph family part {part}"),
                );
            }
            match load_typed_index(&rust_basename).unwrap() {
                TypedLoadedIndex::Small(loaded) => {
                    assert_eq!(format, IndexFormat::Small);
                    assert_splice_exon_alt_db(&loaded.alt.unwrap().decoded.value);
                    assert!(!loaded.index.metadata.linear_fm);
                }
                TypedLoadedIndex::Large(loaded) => {
                    assert_eq!(format, IndexFormat::Large);
                    assert_splice_exon_alt_db(&loaded.alt.unwrap().decoded.value);
                    assert!(!loaded.index.metadata.linear_fm);
                }
            }
        }

        let built = build_packed_reference_index(
            &[fasta.as_slice()],
            ReferenceBuildOptions {
                format: IndexFormat::Small,
                endian: Endian::Little,
            },
        )
        .unwrap();
        assert_eq!(
            built.alt_index_pair(AltBuildInputs::default()).unwrap(),
            built.no_alt_index_pair().unwrap()
        );
        assert!(matches!(
            built
                .alt_index_pair(AltBuildInputs {
                    splice_sites: Some(b"chrA invalid 30 +\n"),
                    ..AltBuildInputs::default()
                })
                .unwrap_err(),
            ReferenceBuildError::InvalidSpliceSiteInput {
                record: 1,
                reason: "invalid splice-site left",
            }
        ));
        assert!(matches!(
            built
                .alt_index_pair(AltBuildInputs {
                    exons: Some(b"chrA 0 invalid +\n"),
                    ..AltBuildInputs::default()
                })
                .unwrap_err(),
            ReferenceBuildError::InvalidExonInput {
                record: 1,
                reason: "invalid exon right",
            }
        ));
    }

    #[test]
    fn bounded_reference_graph_matches_pristine_nodes_edges_and_tail() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/reference_graph_oracle.cpp");
        let cases = [
            (
                "single",
                "01230123",
                AltBuildInputs {
                    snps: Some(b"s single chr 2 A\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "insertion",
                "01230123",
                AltBuildInputs {
                    snps: Some(b"i insertion chr 2 T\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "deletion",
                "0123012301",
                AltBuildInputs {
                    snps: Some(b"d deletion chr 2 2\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "splice",
                "01230230",
                AltBuildInputs {
                    splice_sites: Some(b"chr 1 6 +\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "multi_haplotype",
                "012301230123",
                AltBuildInputs {
                    snps: Some(b"s single chr 2 A\ni insertion chr 5 T\n"),
                    haplotypes: Some(b"h chr 2 5 s,i\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "reverse_determinize",
                "01230123",
                AltBuildInputs {
                    snps: Some(b"i insertion chr 2 C\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "reverse_determinize_long",
                "01230123012301230123012301230123",
                AltBuildInputs {
                    snps: Some(b"i insertion chr 2 C\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "reverse_determinize_deletion",
                "01130123",
                AltBuildInputs {
                    snps: Some(b"d deletion chr 2 1\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "reverse_determinize_splice",
                "012301230123",
                AltBuildInputs {
                    splice_sites: Some(b"chr 1 10 +\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "late_generation_five",
                "00000000000000000000000000000000",
                AltBuildInputs {
                    snps: Some(b"s single chr 10 C\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "late_generation_six",
                "0123012301230123012301230123012301230123",
                AltBuildInputs {
                    snps: Some(b"s single chr 10 A\n"),
                    ..AltBuildInputs::default()
                },
            ),
        ];

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let oracle = compile_reference_graph_oracle(
                &dir.path,
                &origin,
                &oracle_source,
                format == IndexFormat::Large,
            );
            for (name, encoded, inputs) in cases {
                let mut fasta = b">chr\n".to_vec();
                fasta.extend(encoded.bytes().map(|base| b"ACGT"[(base - b'0') as usize]));
                fasta.push(b'\n');
                let built = build_packed_reference_index(
                    &[fasta.as_slice()],
                    ReferenceBuildOptions {
                        format,
                        endian: Endian::Little,
                    },
                )
                .unwrap();
                let pair = built.alt_index_pair(inputs).unwrap();
                let graph = built.reference_graph(inputs).unwrap();
                assert_eq!(
                    graph,
                    built.reference_graph_with_threads(inputs, 3).unwrap(),
                    "non-fragmented thread count changed {format:?}/{name}"
                );
                let (actual, alts, haplotypes) = match (graph, format) {
                    (TypedReferenceGraph::Small(graph), IndexFormat::Small) => {
                        let db = decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap();
                        (
                            format_reference_graph(&graph),
                            format_reference_graph_alts(&db),
                            format_reference_graph_haplotypes(&db),
                        )
                    }
                    (TypedReferenceGraph::Large(graph), IndexFormat::Large) => {
                        let db = decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap();
                        (
                            format_reference_graph(&graph),
                            format_reference_graph_alts(&db),
                            format_reference_graph_haplotypes(&db),
                        )
                    }
                    _ => panic!("reference-graph format mismatch"),
                };
                let output = Command::new(&oracle)
                    .arg(encoded)
                    .arg(&alts)
                    .arg(haplotypes)
                    .arg(dir.path.join(format!("{name}_{format:?}")))
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "reference graph oracle failed for {format:?}/{name}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    actual,
                    String::from_utf8(output.stdout).unwrap(),
                    "reference graph mismatch for {format:?}/{name}"
                );
            }

            let mut encoded = String::with_capacity(80_000);
            let mut fasta = b">chr\n".to_vec();
            for index in 0..80_000usize {
                if index == 40_000 {
                    fasta.push(b'N');
                }
                let base = (index & 3) as u8;
                encoded.push(char::from(b'0' + base));
                fasta.push(b"ACGT"[usize::from(base)]);
            }
            fasta.push(b'\n');
            let built = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            assert_eq!(built.records.len(), 2);
            assert_eq!(built.unambiguous_len, 80_000);
            let fragmented_cases: [(&str, &[u8]); 2] = [
                (
                    "substitutions",
                    b"first single chr 20000 C\nsecond single chr 60001 G\n",
                ),
                (
                    "reverse_determinize",
                    b"first insertion chr 20000 C\nsecond single chr 60001 G\n",
                ),
            ];
            for (name, snps) in fragmented_cases {
                let inputs = AltBuildInputs {
                    snps: Some(snps),
                    ..AltBuildInputs::default()
                };
                let pair = built.alt_index_pair(inputs).unwrap();
                let (actual, alts, haplotypes) =
                    match (built.reference_graph(inputs).unwrap(), format) {
                        (TypedReferenceGraph::Small(graph), IndexFormat::Small) => {
                            let db = decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap();
                            (
                                format_reference_graph(&graph),
                                format_reference_graph_alts(&db),
                                format_reference_graph_haplotypes(&db),
                            )
                        }
                        (TypedReferenceGraph::Large(graph), IndexFormat::Large) => {
                            let db = decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap();
                            (
                                format_reference_graph(&graph),
                                format_reference_graph_alts(&db),
                                format_reference_graph_haplotypes(&db),
                            )
                        }
                        _ => panic!("fragmented reference-graph format mismatch"),
                    };
                let output = Command::new(&oracle)
                    .arg(&encoded)
                    .arg(alts)
                    .arg(haplotypes)
                    .arg(dir.path.join(format!("fragmented_{name}_{format:?}")))
                    .arg("40000:40000")
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "fragmented reference graph oracle failed for {format:?}/{name}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    actual,
                    String::from_utf8(output.stdout).unwrap(),
                    "fragmented reference graph mismatch for {format:?}/{name}"
                );
            }
        }

        let fasta = b">chr\nACGTACGT\n";
        let built = build_packed_reference_index(
            &[fasta],
            ReferenceBuildOptions {
                format: IndexFormat::Small,
                endian: Endian::Little,
            },
        )
        .unwrap();
        assert!(matches!(
            built
                .reference_graph(AltBuildInputs::default())
                .unwrap_err(),
            ReferenceBuildError::NonGraphReference
        ));
    }

    #[test]
    fn fragmented_reference_graph_chunk_plan_matches_pristine_alt_relaxation() {
        const JOINED_LEN: usize = 1_100_000;
        const ALT_POSITION: usize = 550_000;

        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/reference_graph_oracle.cpp");
        let encoded_path = dir.path.join("fragmented_chunk_plan.txt");
        let encoded = (0..JOINED_LEN)
            .map(|index| b'0' + (index & 3) as u8)
            .collect::<Vec<_>>();
        fs::write(&encoded_path, &encoded).unwrap();

        let mut fasta = b">chr\n".to_vec();
        fasta.extend(encoded.iter().map(|base| b"ACGT"[(base - b'0') as usize]));
        fasta.push(b'\n');
        let snps = format!("boundary single chr {ALT_POSITION} C\n").into_bytes();
        let inputs = AltBuildInputs {
            snps: Some(&snps),
            ..AltBuildInputs::default()
        };

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let oracle = compile_reference_graph_oracle(
                &dir.path,
                &origin,
                &oracle_source,
                format == IndexFormat::Large,
            );
            let built = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            assert_eq!(built.records.len(), 1);
            assert_eq!(built.records[0].len, JOINED_LEN as u64);
            let pair = built.alt_index_pair(inputs).unwrap();
            let (actual, alts, haplotypes) = match format {
                IndexFormat::Small => {
                    let db = decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap();
                    (
                        fragmented_reference_graph_chunk_lengths(
                            &built.records,
                            &db,
                            built.unambiguous_len,
                        )
                        .unwrap(),
                        format_reference_graph_alts(&db),
                        format_reference_graph_haplotypes(&db),
                    )
                }
                IndexFormat::Large => {
                    let db = decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap();
                    (
                        fragmented_reference_graph_chunk_lengths(
                            &built.records,
                            &db,
                            built.unambiguous_len,
                        )
                        .unwrap(),
                        format_reference_graph_alts(&db),
                        format_reference_graph_haplotypes(&db),
                    )
                }
            };
            assert_eq!(actual, [550_130, 549_870]);

            let output = Command::new(&oracle)
                .arg(format!("@{}", encoded_path.display()))
                .arg(alts)
                .arg(haplotypes)
                .arg(dir.path.join(format!("chunk_plan_{format:?}")))
                .arg(JOINED_LEN.to_string())
                .arg("chunks")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "fragmented chunk-plan oracle failed for {format:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let expected = format!(
                "chunks={}\n{}",
                actual.len(),
                actual
                    .iter()
                    .map(|length| format!("chunk={length}\n"))
                    .collect::<String>()
            );
            assert_eq!(
                expected,
                String::from_utf8(output.stdout).unwrap(),
                "fragmented chunk-plan mismatch for {format:?}"
            );
        }
    }

    #[test]
    fn threaded_fragmented_reference_graph_matches_pristine_worker_stitching() {
        const JOINED_LEN: usize = 160_000;

        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/reference_graph_oracle.cpp");
        let encoded_path = dir.path.join("threaded_fragmented_reference.txt");
        let encoded = (0..JOINED_LEN)
            .map(|index| b'0' + (index & 3) as u8)
            .collect::<Vec<_>>();
        fs::write(&encoded_path, &encoded).unwrap();

        let mut fasta = b">chr\n".to_vec();
        for (index, &base) in encoded.iter().enumerate() {
            if index != 0 && index % 40_000 == 0 {
                fasta.push(b'N');
            }
            fasta.push(b"ACGT"[(base - b'0') as usize]);
        }
        fasta.push(b'\n');
        let snps = b"a single chr 20000 C\n\
                     b single chr 60001 C\n\
                     c single chr 100002 C\n\
                     d single chr 140003 C\n";
        let inputs = AltBuildInputs {
            snps: Some(snps),
            ..AltBuildInputs::default()
        };

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let oracle = compile_reference_graph_oracle(
                &dir.path,
                &origin,
                &oracle_source,
                format == IndexFormat::Large,
            );
            let built = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            assert_eq!(built.records.len(), 4);
            assert!(built.records.iter().all(|record| record.len == 40_000));
            assert_eq!(built.unambiguous_len, JOINED_LEN as u64);
            assert!(matches!(
                built.reference_graph_with_threads(inputs, 0).unwrap_err(),
                ReferenceBuildError::InvalidRecordLayout
            ));
            let pair = built.alt_index_pair(inputs).unwrap();
            let (alts, haplotypes) = match format {
                IndexFormat::Small => {
                    let db = decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap();
                    (
                        format_reference_graph_alts(&db),
                        format_reference_graph_haplotypes(&db),
                    )
                }
                IndexFormat::Large => {
                    let db = decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap();
                    (
                        format_reference_graph_alts(&db),
                        format_reference_graph_haplotypes(&db),
                    )
                }
            };
            let single_worker = match (built.reference_graph(inputs).unwrap(), format) {
                (TypedReferenceGraph::Small(graph), IndexFormat::Small) => {
                    format_reference_graph(&graph)
                }
                (TypedReferenceGraph::Large(graph), IndexFormat::Large) => {
                    format_reference_graph(&graph)
                }
                _ => panic!("single-worker fragmented reference-graph format mismatch"),
            };

            for thread_count in [2usize, 3, 8] {
                let actual = match (
                    built
                        .reference_graph_with_threads(inputs, thread_count)
                        .unwrap(),
                    format,
                ) {
                    (TypedReferenceGraph::Small(graph), IndexFormat::Small) => {
                        format_reference_graph(&graph)
                    }
                    (TypedReferenceGraph::Large(graph), IndexFormat::Large) => {
                        format_reference_graph(&graph)
                    }
                    _ => panic!("threaded fragmented reference-graph format mismatch"),
                };
                if thread_count == 2 {
                    assert_ne!(
                        actual, single_worker,
                        "worker-boundary edge order was not exercised for {format:?}"
                    );
                }
                let output = Command::new(&oracle)
                    .arg(format!("@{}", encoded_path.display()))
                    .arg(&alts)
                    .arg(&haplotypes)
                    .arg(
                        dir.path
                            .join(format!("threaded_fragmented_{format:?}_{thread_count}")),
                    )
                    .arg("40000:40000:40000:40000")
                    .arg(thread_count.to_string())
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "threaded fragmented oracle failed for {format:?}/{thread_count}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    actual,
                    String::from_utf8(output.stdout).unwrap(),
                    "threaded fragmented graph mismatch for {format:?}/{thread_count}"
                );
            }
        }
    }

    #[test]
    fn fragmented_reference_graph_worker_files_match_pristine_lifecycle() {
        const JOINED_LEN: usize = 160_000;
        const THREAD_COUNT: usize = 3;

        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/reference_graph_oracle.cpp");
        let encoded_path = dir.path.join("file_backed_fragmented_reference.txt");
        let encoded = (0..JOINED_LEN)
            .map(|index| b'0' + (index & 3) as u8)
            .collect::<Vec<_>>();
        fs::write(&encoded_path, &encoded).unwrap();

        let mut fasta = b">chr\n".to_vec();
        for (index, &base) in encoded.iter().enumerate() {
            if index != 0 && index % 40_000 == 0 {
                fasta.push(b'N');
            }
            fasta.push(b"ACGT"[(base - b'0') as usize]);
        }
        fasta.push(b'\n');
        let snps = b"a single chr 20000 C\n\
                     b single chr 60001 C\n\
                     c single chr 100002 C\n\
                     d single chr 140003 C\n";
        let inputs = AltBuildInputs {
            snps: Some(snps),
            ..AltBuildInputs::default()
        };

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let oracle = compile_reference_graph_oracle(
                &dir.path,
                &origin,
                &oracle_source,
                format == IndexFormat::Large,
            );
            let built = build_packed_reference_index(
                &[fasta.as_slice()],
                ReferenceBuildOptions {
                    format,
                    endian: Endian::Little,
                },
            )
            .unwrap();
            let pair = built.alt_index_pair(inputs).unwrap();

            let (alts, haplotypes) = match format {
                IndexFormat::Small => {
                    let db = decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap();
                    (
                        format_reference_graph_alts(&db),
                        format_reference_graph_haplotypes(&db),
                    )
                }
                IndexFormat::Large => {
                    let db = decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap();
                    (
                        format_reference_graph_alts(&db),
                        format_reference_graph_haplotypes(&db),
                    )
                }
            };

            let cpp_keep_base = dir.path.join(format!("cpp_rf_keep_{format:?}"));
            let cpp_keep = Command::new(&oracle)
                .arg(format!("@{}", encoded_path.display()))
                .arg(&alts)
                .arg(&haplotypes)
                .arg(&cpp_keep_base)
                .arg("40000:40000:40000:40000")
                .arg(THREAD_COUNT.to_string())
                .arg("keepfiles")
                .output()
                .unwrap();
            assert!(
                cpp_keep.status.success(),
                "reference-graph keepfiles oracle failed for {format:?}: {}",
                String::from_utf8_lossy(&cpp_keep.stderr)
            );

            let rust_keep_base = dir.path.join(format!("rust_rf_keep_{format:?}"));
            let rust_graph = match format {
                IndexFormat::Small => {
                    let db = parse_alt_db::<u32, _>(&built, inputs).unwrap();
                    format_reference_graph(
                        &build_fragmented_reference_graph_at::<u32>(
                            &built.joined,
                            &built.records,
                            format,
                            &db,
                            THREAD_COUNT,
                            &rust_keep_base,
                            false,
                        )
                        .unwrap(),
                    )
                }
                IndexFormat::Large => {
                    let db = parse_alt_db::<u64, _>(&built, inputs).unwrap();
                    format_reference_graph(
                        &build_fragmented_reference_graph_at::<u64>(
                            &built.joined,
                            &built.records,
                            format,
                            &db,
                            THREAD_COUNT,
                            &rust_keep_base,
                            false,
                        )
                        .unwrap(),
                    )
                }
            };
            assert_eq!(rust_graph, String::from_utf8(cpp_keep.stdout).unwrap());
            for worker_id in 0..THREAD_COUNT {
                let cpp_path = fragmented_reference_graph_worker_path(&cpp_keep_base, worker_id);
                let rust_path = fragmented_reference_graph_worker_path(&rust_keep_base, worker_id);
                assert_bytes_equal(
                    &fs::read(&rust_path).unwrap(),
                    &fs::read(&cpp_path).unwrap(),
                    &format!("{format:?} fragmented worker {worker_id} .rf"),
                );
            }

            let cpp_delete_base = dir.path.join(format!("cpp_rf_delete_{format:?}"));
            let cpp_delete = Command::new(&oracle)
                .arg(format!("@{}", encoded_path.display()))
                .arg(&alts)
                .arg(&haplotypes)
                .arg(&cpp_delete_base)
                .arg("40000:40000:40000:40000")
                .arg(THREAD_COUNT.to_string())
                .output()
                .unwrap();
            assert!(cpp_delete.status.success());
            assert!((0..THREAD_COUNT).all(|worker_id| {
                !fragmented_reference_graph_worker_path(&cpp_delete_base, worker_id).exists()
            }));

            let rust_delete_base = dir.path.join(format!("rust_rf_delete_{format:?}"));
            match format {
                IndexFormat::Small => {
                    let db = parse_alt_db::<u32, _>(&built, inputs).unwrap();
                    build_fragmented_reference_graph_at::<u32>(
                        &built.joined,
                        &built.records,
                        format,
                        &db,
                        THREAD_COUNT,
                        &rust_delete_base,
                        true,
                    )
                    .unwrap();
                }
                IndexFormat::Large => {
                    let db = parse_alt_db::<u64, _>(&built, inputs).unwrap();
                    build_fragmented_reference_graph_at::<u64>(
                        &built.joined,
                        &built.records,
                        format,
                        &db,
                        THREAD_COUNT,
                        &rust_delete_base,
                        true,
                    )
                    .unwrap();
                }
            }
            assert!((0..THREAD_COUNT).all(|worker_id| {
                !fragmented_reference_graph_worker_path(&rust_delete_base, worker_id).exists()
            }));

            let cpp_error_base = dir.path.join(format!("cpp_rf_error_{format:?}"));
            let cpp_error = Command::new(&oracle)
                .arg(format!("@{}", encoded_path.display()))
                .arg(&alts)
                .arg(&haplotypes)
                .arg(&cpp_error_base)
                .arg("40000:40000:40000:40000")
                .arg(THREAD_COUNT.to_string())
                .arg("readerror")
                .output()
                .unwrap();
            assert_eq!(cpp_error.status.code(), Some(12));
            let cpp_error_bitmap = (0..THREAD_COUNT)
                .map(|worker_id| {
                    fragmented_reference_graph_worker_path(&cpp_error_base, worker_id).exists()
                })
                .collect::<Vec<_>>();

            let rust_error_base = dir.path.join(format!("rust_rf_error_{format:?}"));
            let rust_error_bitmap = match format {
                IndexFormat::Small => {
                    let db = parse_alt_db::<u32, _>(&built, inputs).unwrap();
                    let workers = write_fragmented_reference_graph_worker_files::<u32>(
                        &built.joined,
                        &built.records,
                        format,
                        &db,
                        THREAD_COUNT,
                        &rust_error_base,
                    )
                    .unwrap();
                    fs::remove_file(fragmented_reference_graph_worker_path(&rust_error_base, 1))
                        .unwrap();
                    assert!(matches!(
                        merge_fragmented_reference_graph_worker_files::<u32>(
                            workers,
                            built.unambiguous_len,
                            format,
                            true,
                        ),
                        Err(ReferenceBuildError::Io { .. })
                    ));
                    (0..THREAD_COUNT)
                        .map(|worker_id| {
                            fragmented_reference_graph_worker_path(&rust_error_base, worker_id)
                                .exists()
                        })
                        .collect::<Vec<_>>()
                }
                IndexFormat::Large => {
                    let db = parse_alt_db::<u64, _>(&built, inputs).unwrap();
                    let workers = write_fragmented_reference_graph_worker_files::<u64>(
                        &built.joined,
                        &built.records,
                        format,
                        &db,
                        THREAD_COUNT,
                        &rust_error_base,
                    )
                    .unwrap();
                    fs::remove_file(fragmented_reference_graph_worker_path(&rust_error_base, 1))
                        .unwrap();
                    assert!(matches!(
                        merge_fragmented_reference_graph_worker_files::<u64>(
                            workers,
                            built.unambiguous_len,
                            format,
                            true,
                        ),
                        Err(ReferenceBuildError::Io { .. })
                    ));
                    (0..THREAD_COUNT)
                        .map(|worker_id| {
                            fragmented_reference_graph_worker_path(&rust_error_base, worker_id)
                                .exists()
                        })
                        .collect::<Vec<_>>()
                }
            };
            assert_eq!(rust_error_bitmap, cpp_error_bitmap);
            assert_eq!(rust_error_bitmap, [false, false, true]);

            let missing_base = dir
                .path
                .join(format!("missing_rf_parent_{format:?}"))
                .join("graph");
            let cpp_write_error = Command::new(&oracle)
                .arg(format!("@{}", encoded_path.display()))
                .arg(&alts)
                .arg(&haplotypes)
                .arg(&missing_base)
                .arg("40000:40000:40000:40000")
                .arg("1")
                .output()
                .unwrap();
            assert_eq!(cpp_write_error.status.code(), Some(12));
            let rust_write_error = match format {
                IndexFormat::Small => {
                    let db = parse_alt_db::<u32, _>(&built, inputs).unwrap();
                    write_fragmented_reference_graph_worker_files::<u32>(
                        &built.joined,
                        &built.records,
                        format,
                        &db,
                        1,
                        &missing_base,
                    )
                }
                IndexFormat::Large => {
                    let db = parse_alt_db::<u64, _>(&built, inputs).unwrap();
                    write_fragmented_reference_graph_worker_files::<u64>(
                        &built.joined,
                        &built.records,
                        format,
                        &db,
                        1,
                        &missing_base,
                    )
                }
            };
            assert!(matches!(
                rust_write_error,
                Err(ReferenceBuildError::Io { .. })
            ));
        }
    }

    #[test]
    fn working_path_graph_storage_matches_pristine_index_word_widths() {
        assert_eq!(std::mem::size_of::<WorkingPathNode<u32>>(), 16);
        assert_eq!(std::mem::size_of::<WorkingPathEdge<u32>>(), 12);
        assert_eq!(std::mem::size_of::<WorkingPathNode<u64>>(), 32);
        assert_eq!(std::mem::size_of::<WorkingPathEdge<u64>>(), 24);
    }

    #[test]
    fn bounded_path_graph_matches_pristine_generations_nodes_edges_and_rows() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/path_graph_oracle.cpp");
        let cases = [
            (
                "single",
                "01230123",
                AltBuildInputs {
                    snps: Some(b"s single chr 2 A\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "insertion",
                "01230123",
                AltBuildInputs {
                    snps: Some(b"i insertion chr 2 T\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "deletion",
                "0123012301",
                AltBuildInputs {
                    snps: Some(b"d deletion chr 2 2\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "splice",
                "01230230",
                AltBuildInputs {
                    splice_sites: Some(b"chr 1 6 +\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "multi_haplotype",
                "012301230123",
                AltBuildInputs {
                    snps: Some(b"s single chr 2 A\ni insertion chr 5 T\n"),
                    haplotypes: Some(b"h chr 2 5 s,i\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "reverse_determinize",
                "01230123",
                AltBuildInputs {
                    snps: Some(b"i insertion chr 2 C\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "late_generation_five",
                "00000000000000000000000000000000",
                AltBuildInputs {
                    snps: Some(b"s single chr 10 C\n"),
                    ..AltBuildInputs::default()
                },
            ),
            (
                "late_generation_six",
                "0123012301230123012301230123012301230123",
                AltBuildInputs {
                    snps: Some(b"s single chr 10 A\n"),
                    ..AltBuildInputs::default()
                },
            ),
        ];

        for format in [IndexFormat::Small, IndexFormat::Large] {
            let oracle = compile_path_graph_oracle(
                &dir.path,
                &origin,
                &oracle_source,
                format == IndexFormat::Large,
            );
            for (name, encoded, inputs) in cases {
                let mut fasta = b">chr\n".to_vec();
                fasta.extend(encoded.bytes().map(|base| b"ACGT"[(base - b'0') as usize]));
                fasta.push(b'\n');
                let built = build_packed_reference_index(
                    &[fasta.as_slice()],
                    ReferenceBuildOptions {
                        format,
                        endian: Endian::Little,
                    },
                )
                .unwrap();
                let pair = built.alt_index_pair(inputs).unwrap();
                let path_graph = built.path_graph(inputs).unwrap_or_else(|error| {
                    panic!("path graph build failed for {format:?}/{name}: {error}")
                });
                let (actual, alts, haplotypes) = match (path_graph, format) {
                    (TypedReferencePathGraph::Small(graph), IndexFormat::Small) => {
                        let db = decode_alt_db::<u32>(&pair.seven, &pair.eight).unwrap();
                        (
                            format_reference_path_graph(graph),
                            format_reference_graph_alts(&db),
                            format_reference_graph_haplotypes(&db),
                        )
                    }
                    (TypedReferencePathGraph::Large(graph), IndexFormat::Large) => {
                        let db = decode_alt_db::<u64>(&pair.seven, &pair.eight).unwrap();
                        (
                            format_reference_path_graph(graph),
                            format_reference_graph_alts(&db),
                            format_reference_graph_haplotypes(&db),
                        )
                    }
                    _ => panic!("path-graph format mismatch"),
                };
                for thread_count in [2usize, 3, 8] {
                    let threaded = built
                        .path_graph_with_threads(inputs, thread_count)
                        .unwrap_or_else(|error| {
                            panic!(
                                "threaded path graph failed for {format:?}/{name}/{thread_count}: {error}"
                            )
                        });
                    let threaded = match (threaded, format) {
                        (TypedReferencePathGraph::Small(graph), IndexFormat::Small) => {
                            format_reference_path_graph(graph)
                        }
                        (TypedReferencePathGraph::Large(graph), IndexFormat::Large) => {
                            format_reference_path_graph(graph)
                        }
                        _ => panic!("threaded path-graph format mismatch"),
                    };
                    assert_eq!(
                        threaded, actual,
                        "threaded path graph mismatch for {format:?}/{name}/{thread_count}"
                    );
                }
                let output = Command::new(&oracle)
                    .arg(encoded)
                    .arg(&alts)
                    .arg(haplotypes)
                    .arg(dir.path.join(format!("path_{name}_{format:?}")))
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "path graph oracle failed for {format:?}/{name}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    actual,
                    String::from_utf8(output.stdout).unwrap(),
                    "path graph mismatch for {format:?}/{name}"
                );
            }
        }
    }

    #[test]
    fn local_gfm_parallel_batches_match_serial_across_reference_boundaries() {
        let mut fasta = b">first\n".to_vec();
        for index in 0..115_000usize {
            fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        fasta.extend_from_slice(b"\n>second\n");
        for index in 0..60_000usize {
            fasta.push(b"TGCA"[(index.wrapping_mul(index + 5) + index / 11) & 3]);
        }
        fasta.push(b'\n');
        let image = build_packed_reference_index(
            &[fasta.as_slice()],
            ReferenceBuildOptions {
                format: IndexFormat::Small,
                endian: Endian::Little,
            },
        )
        .unwrap();
        let plan = image.local_gfm_window_plan().unwrap();
        assert_eq!(plan.windows.len(), 5);
        assert_eq!(plan.windows[0].reference_id, 0);
        assert_eq!(plan.windows[2].reference_id, 0);
        assert_eq!(plan.windows[3].reference_id, 1);

        let serial = image
            .local_gfm_index_pair_with_word::<u32>(None, LOCAL_GFM_LINE_RATE)
            .unwrap();
        for thread_count in [2usize, 3, 8] {
            let mut primary = io::Cursor::new(Vec::new());
            let mut secondary = Vec::new();
            let stats = image
                .write_local_gfm_index_pair_with_word_and_threads::<u32, _, _>(
                    None,
                    LOCAL_GFM_LINE_RATE,
                    thread_count,
                    &mut primary,
                    Path::new("<parallel-local-primary>"),
                    &mut secondary,
                    Path::new("<parallel-local-secondary>"),
                )
                .unwrap();
            assert_eq!(stats.len(), plan.windows.len());
            assert_bytes_equal(
                &primary.into_inner(),
                &serial.primary,
                &format!("local primary thread count {thread_count}"),
            );
            assert_bytes_equal(
                &secondary,
                &serial.secondary,
                &format!("local secondary thread count {thread_count}"),
            );
        }
    }

    #[test]
    fn bounded_global_graph_gfm_pair_matches_pristine_complete_files() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let mut cases = vec![
            (
                "substitution",
                b">chr\nACGTACGT\n".to_vec(),
                b"s single chr 2 A\n".to_vec(),
                2,
            ),
            (
                "substitution_default_ftab",
                b">chr\nACGTACGT\n".to_vec(),
                b"s single chr 2 A\n".to_vec(),
                10,
            ),
            (
                "insertion",
                b">chr\nACGTACGT\n".to_vec(),
                b"i insertion chr 2 T\n".to_vec(),
                2,
            ),
            (
                "deletion",
                b">chr\nACGTACGTAC\n".to_vec(),
                b"d deletion chr 2 2\n".to_vec(),
                2,
            ),
            (
                "reverse_determinize",
                b">chr\nACGTACGT\n".to_vec(),
                b"i insertion chr 2 C\n".to_vec(),
                2,
            ),
            (
                "late_generation_five",
                b">chr\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n".to_vec(),
                b"s single chr 10 C\n".to_vec(),
                2,
            ),
            (
                "late_generation_six",
                b">chr\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n".to_vec(),
                b"s single chr 10 A\n".to_vec(),
                2,
            ),
        ];
        let mut multi_side_fasta = b">chr\n".to_vec();
        for index in 0..600usize {
            multi_side_fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        multi_side_fasta.push(b'\n');
        cases.push((
            "multi_side",
            multi_side_fasta,
            b"s single chr 300 A\n".to_vec(),
            2,
        ));
        let mut fragmented_fasta = b">chr\n".to_vec();
        for index in 0..80_000usize {
            if index == 40_000 {
                fragmented_fasta.push(b'N');
            }
            fragmented_fasta.push(b"ACGT"[index & 3]);
        }
        fragmented_fasta.push(b'\n');
        cases.push((
            "fragmented_multi_record",
            fragmented_fasta,
            b"first single chr 20000 C\nsecond single chr 60001 G\n".to_vec(),
            2,
        ));

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            for (name, fasta, snps, ftab_chars) in &cases {
                let fasta_path = dir.path.join(format!("graph_{name}_{format:?}.fa"));
                let snp_path = dir.path.join(format!("graph_{name}_{format:?}.snp"));
                let basename = dir.path.join(format!("graph_{name}_{format:?}"));
                fs::write(&fasta_path, fasta).unwrap();
                fs::write(&snp_path, snps).unwrap();
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("1")
                    .arg("-t")
                    .arg(ftab_chars.to_string())
                    .arg("--snp")
                    .arg(&snp_path)
                    .arg(&fasta_path)
                    .arg(&basename)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{builder_name} failed for {name} with {}\nstdout:\n{}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );

                let built = build_packed_reference_index(
                    &[fasta.as_slice()],
                    ReferenceBuildOptions {
                        format,
                        endian: Endian::Little,
                    },
                )
                .unwrap();
                let mut options = GfmBuildOptions::hisat2_graph_defaults(format);
                options.ftab_chars = *ftab_chars;
                let inputs = AltBuildInputs {
                    snps: Some(snps.as_slice()),
                    ..AltBuildInputs::default()
                };
                if *name == "multi_side" {
                    let edge_count = match built.path_graph(inputs).unwrap() {
                        TypedReferencePathGraph::Small(graph) => graph.edges.len(),
                        TypedReferencePathGraph::Large(graph) => graph.edges.len(),
                    };
                    let width = match format {
                        IndexFormat::Small => std::mem::size_of::<u32>(),
                        IndexFormat::Large => std::mem::size_of::<u64>(),
                    };
                    let side_capacity = ((1usize << options.line_rate) - 6 * width) * 2;
                    assert!(edge_count > side_capacity);
                }
                let pair = built
                    .graph_gfm_index_pair(inputs, options)
                    .unwrap_or_else(|error| {
                        panic!("graph GFM build failed for {format:?}/{name}: {error}")
                    });
                assert_bytes_equal(
                    &pair.primary,
                    &fs::read(reference_path(&basename, 1, format)).unwrap(),
                    &format!("{format:?}/{name} complete graph GFM primary"),
                );
                assert_bytes_equal(
                    &pair.secondary,
                    &fs::read(reference_path(&basename, 2, format)).unwrap(),
                    &format!("{format:?}/{name} complete graph GFM secondary"),
                );
                if *name == "fragmented_multi_record" {
                    let threaded_basename =
                        dir.path.join(format!("graph_{name}_threaded_{format:?}"));
                    let output = Command::new(origin.join(builder_name))
                        .arg("--quiet")
                        .arg("-p")
                        .arg("2")
                        .arg("-t")
                        .arg(ftab_chars.to_string())
                        .arg("--snp")
                        .arg(&snp_path)
                        .arg(&fasta_path)
                        .arg(&threaded_basename)
                        .output()
                        .unwrap();
                    assert!(
                        output.status.success(),
                        "threaded {builder_name} failed for {name} with {}\nstdout:\n{}\nstderr:\n{}",
                        output.status,
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let threaded_pair = built
                        .graph_gfm_index_pair_with_threads(inputs, options, 2)
                        .unwrap_or_else(|error| {
                            panic!("threaded graph GFM build failed for {format:?}/{name}: {error}")
                        });
                    assert_bytes_equal(
                        &threaded_pair.primary,
                        &fs::read(reference_path(&threaded_basename, 1, format)).unwrap(),
                        &format!("{format:?}/{name} threaded complete graph GFM primary"),
                    );
                    assert_bytes_equal(
                        &threaded_pair.secondary,
                        &fs::read(reference_path(&threaded_basename, 2, format)).unwrap(),
                        &format!("{format:?}/{name} threaded complete graph GFM secondary"),
                    );
                }
                if *name == "multi_side" {
                    let rust_basename = dir.path.join(format!("graph_rust_{format:?}"));
                    pair.write(&rust_basename, format).unwrap();
                    match read_global_gfm_index_pair(&rust_basename, format).unwrap() {
                        TypedGfmGlobalIndex::Small(discovered) => {
                            assert_eq!(format, IndexFormat::Small);
                            assert!(
                                discovered.index.header.gbwt_len.into_u64()
                                    > discovered.index.header.len.into_u64() + 1
                            );
                            assert_eq!(discovered.index.header.line_rate, options.line_rate);
                            assert_eq!(discovered.index.header.ftab_chars, *ftab_chars);
                            assert!(!discovered.index.zoffs.is_empty());
                        }
                        TypedGfmGlobalIndex::Large(discovered) => {
                            assert_eq!(format, IndexFormat::Large);
                            assert!(
                                discovered.index.header.gbwt_len.into_u64()
                                    > discovered.index.header.len.into_u64() + 1
                            );
                            assert_eq!(discovered.index.header.line_rate, options.line_rate);
                            assert_eq!(discovered.index.header.ftab_chars, *ftab_chars);
                            assert!(!discovered.index.zoffs.is_empty());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_local_graph_gfm_pair_matches_pristine_complete_files() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let mut cases = vec![
            (
                "substitution",
                b">chr\nACGTACGT\n".to_vec(),
                b"s single chr 2 A\n".to_vec(),
            ),
            (
                "insertion",
                b">chr\nACGTACGT\n".to_vec(),
                b"i insertion chr 2 T\n".to_vec(),
            ),
            (
                "deletion",
                b">chr\nACGTACGTAC\n".to_vec(),
                b"d deletion chr 2 2\n".to_vec(),
            ),
            (
                "reverse_determinize",
                b">chr\nACGTACGT\n".to_vec(),
                b"i insertion chr 2 C\n".to_vec(),
            ),
            (
                "late_generation_five",
                b">chr\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n".to_vec(),
                b"s single chr 10 C\n".to_vec(),
            ),
            (
                "late_generation_six",
                b">chr\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n".to_vec(),
                b"s single chr 10 A\n".to_vec(),
            ),
        ];
        let mut multi_side_fasta = b">chr\n".to_vec();
        for index in 0..600usize {
            multi_side_fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        multi_side_fasta.push(b'\n');
        cases.push((
            "multi_side",
            multi_side_fasta,
            b"s single chr 300 A\n".to_vec(),
        ));
        let mut overlap_fasta = b">chr\n".to_vec();
        for index in 0..60_000usize {
            overlap_fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        overlap_fasta.push(b'\n');
        cases.push((
            "overlap_windows",
            overlap_fasta,
            b"first single chr 100 A\noverlap single chr 56500 A\n".to_vec(),
        ));

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            for (name, fasta, snps) in &cases {
                let fasta_path = dir.path.join(format!("local_graph_{name}_{format:?}.fa"));
                let snp_path = dir.path.join(format!("local_graph_{name}_{format:?}.snp"));
                let basename = dir.path.join(format!("local_graph_{name}_{format:?}"));
                fs::write(&fasta_path, fasta).unwrap();
                fs::write(&snp_path, snps).unwrap();
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg("1")
                    .arg("--snp")
                    .arg(&snp_path)
                    .arg(&fasta_path)
                    .arg(&basename)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{builder_name} failed for {name} with {}\nstdout:\n{}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                let built = build_packed_reference_index(
                    &[fasta.as_slice()],
                    ReferenceBuildOptions {
                        format,
                        endian: Endian::Little,
                    },
                )
                .unwrap();
                let pair = built
                    .graph_local_gfm_index_pair(AltBuildInputs {
                        snps: Some(snps.as_slice()),
                        ..AltBuildInputs::default()
                    })
                    .unwrap_or_else(|error| {
                        panic!("local graph GFM build failed for {format:?}/{name}: {error}")
                    });
                assert_bytes_equal(
                    &pair.primary,
                    &fs::read(reference_path(&basename, 5, format)).unwrap(),
                    &format!("{format:?}/{name} complete local graph GFM primary"),
                );
                assert_bytes_equal(
                    &pair.secondary,
                    &fs::read(reference_path(&basename, 6, format)).unwrap(),
                    &format!("{format:?}/{name} complete local graph GFM secondary"),
                );
                if *name == "overlap_windows" {
                    let rust_basename = dir.path.join(format!("local_graph_rust_{format:?}"));
                    for part in 1..=4 {
                        fs::write(
                            reference_path(&rust_basename, part, format),
                            fs::read(reference_path(&basename, part, format)).unwrap(),
                        )
                        .unwrap();
                    }
                    pair.write(&rust_basename, format).unwrap();
                    match read_local_gfm_indexes(&rust_basename).unwrap() {
                        TypedGfmLocalIndexes::Small(discovered) => {
                            assert_eq!(format, IndexFormat::Small);
                            assert_eq!(
                                discovered.local_indexes.line_rate,
                                LOCAL_GRAPH_GFM_LINE_RATE
                            );
                            assert_eq!(discovered.local_indexes.indexes.len(), 2);
                        }
                        TypedGfmLocalIndexes::Large(discovered) => {
                            assert_eq!(format, IndexFormat::Large);
                            assert_eq!(
                                discovered.local_indexes.line_rate,
                                LOCAL_GRAPH_GFM_LINE_RATE
                            );
                            assert_eq!(discovered.local_indexes.indexes.len(), 2);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_snp_graph_complete_family_matches_pristine_and_loads() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let mut multi_side_fasta = b">chr\n".to_vec();
        for index in 0..600usize {
            multi_side_fasta.push(b"ACGT"[(index.wrapping_mul(index + 3) + index / 7) & 3]);
        }
        multi_side_fasta.push(b'\n');
        let mut fragmented_fasta = b">chr\n".to_vec();
        for index in 0..80_000usize {
            if index == 40_000 {
                fragmented_fasta.push(b'N');
            }
            fragmented_fasta.push(b"ACGT"[index & 3]);
        }
        fragmented_fasta.push(b'\n');
        let cases: [(&str, Vec<u8>, &[u8], usize, usize); 2] = [
            (
                "multi_side",
                multi_side_fasta,
                b"s single chr 300 A\n",
                1,
                1,
            ),
            (
                "threaded_fragmented",
                fragmented_fasta,
                b"first single chr 20000 C\nsecond single chr 60001 G\n",
                2,
                2,
            ),
        ];

        for (name, fasta, snps, thread_count, expected_alts) in cases {
            let fasta_path = dir.path.join(format!("graph_family_{name}.fa"));
            let snp_path = dir.path.join(format!("graph_family_{name}.snp"));
            fs::write(&fasta_path, &fasta).unwrap();
            fs::write(&snp_path, snps).unwrap();

            for (format, builder_name) in [
                (IndexFormat::Small, "hisat2-build-s"),
                (IndexFormat::Large, "hisat2-build-l"),
            ] {
                let pristine_basename =
                    dir.path.join(format!("graph_family_cpp_{name}_{format:?}"));
                let output = Command::new(origin.join(builder_name))
                    .arg("--quiet")
                    .arg("-p")
                    .arg(thread_count.to_string())
                    .arg("--snp")
                    .arg(&snp_path)
                    .arg(&fasta_path)
                    .arg(&pristine_basename)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{builder_name} failed for {name} with {}\nstdout:\n{}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );

                let family = build_bounded_graph_index_family(
                    &[fasta.as_slice()],
                    ReferenceBuildOptions {
                        format,
                        endian: Endian::Little,
                    },
                    AltBuildInputs {
                        snps: Some(snps),
                        ..AltBuildInputs::default()
                    },
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    thread_count,
                )
                .unwrap_or_else(|error| {
                    panic!("graph family build failed for {format:?}/{name}: {error}")
                });
                let rust_basename = dir
                    .path
                    .join(format!("graph_family_rust_{name}_{format:?}"));
                family.write(&rust_basename).unwrap();

                for part in 1..=8 {
                    assert_bytes_equal(
                        &fs::read(reference_path(&rust_basename, part, format)).unwrap(),
                        &fs::read(reference_path(&pristine_basename, part, format)).unwrap(),
                        &format!("{format:?}/{name} complete bounded SNP graph family part {part}"),
                    );
                }
                match load_typed_index(&rust_basename).unwrap() {
                    TypedLoadedIndex::Small(loaded) => {
                        assert_eq!(format, IndexFormat::Small);
                        assert_eq!(
                            loaded.alt.as_ref().unwrap().decoded.value.alts.len(),
                            expected_alts
                        );
                        assert!(!loaded.index.metadata.linear_fm);
                        assert!(
                            loaded.index.metadata.gbwt_len.into_u64()
                                > loaded.index.metadata.len.into_u64() + 1
                        );
                    }
                    TypedLoadedIndex::Large(loaded) => {
                        assert_eq!(format, IndexFormat::Large);
                        assert_eq!(
                            loaded.alt.as_ref().unwrap().decoded.value.alts.len(),
                            expected_alts
                        );
                        assert!(!loaded.index.metadata.linear_fm);
                        assert!(
                            loaded.index.metadata.gbwt_len.into_u64()
                                > loaded.index.metadata.len.into_u64() + 1
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_graph_family_orchestration_matches_pristine_rollback() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let fasta = b">chr\nACGTACGTACGTACGTACGTACGTACGTACGT\n";
        let snps = b"s single chr 16 C\n";
        let fasta_path = dir.path.join("graph_family_rollback.fa");
        let snp_path = dir.path.join("graph_family_rollback.snp");
        fs::write(&fasta_path, fasta).unwrap();
        fs::write(&snp_path, snps).unwrap();

        for (format, builder_name) in [
            (IndexFormat::Small, "hisat2-build-s"),
            (IndexFormat::Large, "hisat2-build-l"),
        ] {
            let options = ReferenceBuildOptions {
                format,
                endian: Endian::Little,
            };
            let alt_inputs = AltBuildInputs {
                snps: Some(snps),
                ..AltBuildInputs::default()
            };
            let family = build_bounded_graph_index_family(
                &[fasta.as_slice()],
                options,
                alt_inputs,
                GfmBuildOptions::hisat2_graph_defaults(format),
                1,
            )
            .unwrap();

            let pristine_basename = dir
                .path
                .join(format!("graph_family_rollback_cpp_{format:?}"));
            let rust_basename = dir
                .path
                .join(format!("graph_family_rollback_rust_{format:?}"));
            let staged_basename = dir
                .path
                .join(format!("graph_family_rollback_staged_{format:?}"));
            fs::create_dir(reference_path(&pristine_basename, 8, format)).unwrap();
            fs::create_dir(reference_path(&rust_basename, 8, format)).unwrap();
            fs::create_dir(reference_path(&staged_basename, 8, format)).unwrap();

            let output = Command::new(origin.join(builder_name))
                .arg("--quiet")
                .arg("--snp")
                .arg(&snp_path)
                .arg(&fasta_path)
                .arg(&pristine_basename)
                .output()
                .unwrap();
            assert!(
                !output.status.success(),
                "{builder_name} unexpectedly accepted a directory at part 8"
            );
            assert!(family.write(&rust_basename).is_err());
            assert!(
                build_and_write_bounded_graph_index_family(
                    &[fasta.as_slice()],
                    options,
                    alt_inputs,
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    1,
                    &staged_basename,
                )
                .is_err()
            );

            for part in 1..=8 {
                let pristine_path = reference_path(&pristine_basename, part, format);
                let rust_path = reference_path(&rust_basename, part, format);
                let staged_path = reference_path(&staged_basename, part, format);
                assert_eq!(
                    pristine_path.is_file(),
                    rust_path.is_file(),
                    "{format:?} rollback regular-file bitmap differs at part {part}"
                );
                assert!(
                    !rust_path.is_file(),
                    "{format:?} Rust rollback retained regular part {part}"
                );
                assert_eq!(
                    pristine_path.is_dir(),
                    rust_path.is_dir(),
                    "{format:?} rollback directory bitmap differs at part {part}"
                );
                assert!(
                    !rust_path.is_dir(),
                    "{format:?} Rust rollback retained empty directory part {part}"
                );
                assert!(
                    !staged_path.exists(),
                    "{format:?} staged rollback retained part {part}"
                );
            }

            let construction_basename = dir
                .path
                .join(format!("graph_family_construction_error_{format:?}"));
            assert!(
                build_bounded_graph_index_family(
                    &[fasta.as_slice()],
                    options,
                    alt_inputs,
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    0,
                )
                .is_err()
            );
            assert!(
                (1..=8)
                    .all(|part| { !reference_path(&construction_basename, part, format).exists() })
            );

            let missing_input_basename = dir
                .path
                .join(format!("graph_family_missing_input_{format:?}"));
            let missing_input = dir.path.join(format!("missing_{format:?}.fa"));
            assert!(matches!(
                build_and_write_bounded_graph_index_family_from_paths(
                    std::slice::from_ref(&missing_input),
                    options,
                    alt_inputs,
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    1,
                    &missing_input_basename,
                ),
                Err(ReferenceBuildError::InputIo { path, .. }) if path == missing_input
            ));
            assert!(
                (1..=8).all(|part| {
                    !reference_path(&missing_input_basename, part, format).exists()
                })
            );

            let missing_alt_basename = dir
                .path
                .join(format!("graph_family_missing_alt_{format:?}"));
            let missing_alt = dir.path.join(format!("missing_{format:?}.snp"));
            assert!(matches!(
                build_and_write_bounded_graph_index_family_from_all_paths(
                    std::slice::from_ref(&fasta_path),
                    options,
                    AltBuildPathInputs {
                        snps: Some(&missing_alt),
                        ..AltBuildPathInputs::default()
                    },
                    GfmBuildOptions::hisat2_graph_defaults(format),
                    1,
                    &missing_alt_basename,
                ),
                Err(ReferenceBuildError::InputIo { path, .. }) if path == missing_alt
            ));
            assert!(
                (1..=8)
                    .all(|part| { !reference_path(&missing_alt_basename, part, format).exists() })
            );
        }
    }

    fn assert_snp_alt_db<I: IndexWord>(actual: &AltDb<I>) {
        assert_snp_alt_rows(actual);
        let haplotypes = actual.haplotypes.as_ref().unwrap();
        let observed = haplotypes
            .iter()
            .map(|haplotype| {
                (
                    haplotype.left.into_u64(),
                    haplotype.right.into_u64(),
                    haplotype
                        .alts
                        .iter()
                        .map(|alt| alt.into_u64())
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            observed,
            [
                (6, 7, vec![2]),
                (11, 11, vec![3]),
                (5, 5, vec![1]),
                (3, 3, vec![0]),
            ]
        );
    }

    fn assert_snp_alt_rows<I: IndexWord>(actual: &AltDb<I>) {
        assert_eq!(actual.altnames, [b"asub", b"ains", b"zdel", b"bsub"]);
        assert_eq!(actual.alts.len(), 4);
        let observed = actual
            .alts
            .iter()
            .map(|alt| {
                (
                    alt.pos.into_u64(),
                    alt.alt_type,
                    alt.len.into_u64(),
                    alt.seq,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            observed,
            [
                (3, AltType::SnpSingle, 1, 0),
                (5, AltType::SnpInsertion, 2, 11),
                (6, AltType::SnpDeletion, 2, 0),
                (11, AltType::SnpSingle, 1, 0),
            ]
        );
    }

    fn assert_explicit_haplotype_alt_db<I: IndexWord>(actual: &AltDb<I>) {
        assert_snp_alt_rows(actual);
        let haplotypes = actual.haplotypes.as_ref().unwrap();
        let observed = haplotypes
            .iter()
            .map(|haplotype| {
                (
                    haplotype.left.into_u64(),
                    haplotype.right.into_u64(),
                    haplotype
                        .alts
                        .iter()
                        .map(|alt| alt.into_u64())
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            observed,
            [(3, 3, vec![0]), (5, 8, vec![1, 2]), (10, 12, vec![3]),]
        );
    }

    fn assert_splice_exon_alt_db<I: IndexWord>(actual: &AltDb<I>) {
        assert_eq!(
            actual.altnames,
            vec![
                b"exon".to_vec(),
                b"ss".to_vec(),
                b"exon".to_vec(),
                b"ss".to_vec(),
                b"snp1".to_vec(),
                b"ss".to_vec(),
                b"ins".to_vec(),
                b"exon".to_vec(),
                b"ss".to_vec(),
            ]
        );
        let observed = actual
            .alts
            .iter()
            .map(|alt| {
                (
                    alt.pos.into_u64(),
                    alt.alt_type,
                    alt.len.into_u64(),
                    alt.seq,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            observed,
            [
                (1, AltType::Exon, 9, alt_flag_union(true, false)),
                (11, AltType::SpliceSite, 29, alt_flag_union(true, false)),
                (41, AltType::Exon, 47, alt_flag_union(false, false)),
                (49, AltType::SpliceSite, 67, alt_flag_union(true, true)),
                (50, AltType::SnpSingle, 1, 1),
                (79, AltType::SpliceSite, 97, alt_flag_union(false, true)),
                (125, AltType::SnpInsertion, 2, 11),
                (131, AltType::Exon, 139, alt_flag_union(true, false)),
                (141, AltType::SpliceSite, 159, alt_flag_union(false, false)),
            ]
        );
        let haplotypes = actual.haplotypes.as_ref().unwrap();
        let observed = haplotypes
            .iter()
            .map(|haplotype| {
                (
                    haplotype.left.into_u64(),
                    haplotype.right.into_u64(),
                    haplotype
                        .alts
                        .iter()
                        .map(|alt| alt.into_u64())
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(observed, [(50, 50, vec![4]), (125, 125, vec![6])]);
    }

    fn compile_reference_graph_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "reference_graph_large"
        } else {
            "reference_graph_small"
        });
        let mut command = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "g++".into()));
        command
            .arg("-O2")
            .arg("-DNDEBUG")
            .arg("-std=c++11")
            .arg("-pthread")
            .arg(format!("-I{}", origin.display()));
        if large {
            command.arg("-DBOWTIE_64BIT_INDEX");
        }
        let status = command
            .arg(source)
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg(origin.join("alphabet.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(status.success(), "failed to compile reference graph oracle");
        output
    }

    fn compile_path_graph_oracle(dir: &Path, origin: &Path, source: &Path, large: bool) -> PathBuf {
        let output = dir.join(if large {
            "path_graph_large"
        } else {
            "path_graph_small"
        });
        let mut command = Command::new("g++");
        command.args(["-O2", "-DNDEBUG", "-std=c++11", "-pthread"]);
        if large {
            command.arg("-DBOWTIE_64BIT_INDEX");
        }
        let status = command
            .arg(format!("-I{}", origin.display()))
            .arg(source)
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg(origin.join("alphabet.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(status.success(), "failed to compile path graph oracle");
        output
    }

    fn format_reference_graph<I: IndexWord>(graph: &ReferenceGraph<I>) -> String {
        let mut output = String::from("nongraph=0\n");
        output.push_str(&format!("last={}\n", graph.last_node.into_u64()));
        output.push_str(&format!("nodes={}\n", graph.nodes.len()));
        output.push_str(&format!(
            "node_capacity={}\n",
            graph.nodes_allocated_capacity_len
        ));
        for (index, node) in graph.nodes.iter().enumerate() {
            output.push_str(&format!(
                "node={index},{},{}\n",
                node.label,
                node.value.into_u64()
            ));
        }
        output.push_str(&format!("edges={}\n", graph.edges.len()));
        output.push_str(&format!(
            "edge_capacity={}\n",
            graph.edges_allocated_capacity_len
        ));
        for edge in &graph.edges {
            output.push_str(&format!(
                "edge={},{}\n",
                edge.from.into_u64(),
                edge.to.into_u64()
            ));
        }
        output
    }

    fn format_reference_path_graph<I: IndexWord>(mut graph: ReferencePathGraph<I>) -> String {
        let mut output = String::new();
        output.push_str(&format!("generation={}\n", graph.generation.into_u64()));
        output.push_str("sorted=1\n");
        output.push_str(&format!("ranks={}\n", graph.ranks.into_u64()));
        output.push_str(&format!("max_from={}\n", graph.max_from.into_u64()));
        output.push_str(&format!("temp_nodes={}\n", graph.temp_nodes.into_u64()));
        output.push_str(&format!("nodes={}\n", graph.nodes.len()));
        output.push_str(&format!(
            "node_capacity={}\n",
            graph.nodes_allocated_capacity_len
        ));
        output.push_str(&format!(
            "past_capacity={}\n",
            graph.past_nodes_allocated_capacity_len
        ));
        output.push_str(&format!(
            "from_capacity={}\n",
            graph.from_table_allocated_capacity_len
        ));
        for (index, node) in graph.nodes.iter().enumerate() {
            output.push_str(&format!(
                "node={index},{},{},{},{}\n",
                node.from.into_u64(),
                node.to.into_u64(),
                node.key.0.into_u64(),
                node.key.1.into_u64()
            ));
        }
        output.push_str(&format!("edges={}\n", graph.edges.len()));
        output.push_str(&format!(
            "edge_capacity={}\n",
            graph.edges_allocated_capacity_len
        ));
        for (index, edge) in graph.edges.iter().enumerate() {
            output.push_str(&format!(
                "edge={index},{},{},{}\n",
                edge.from.into_u64(),
                edge.to.into_u64(),
                edge.label
            ));
        }
        let mut row = 0usize;
        while let Some(value) = graph.next_row().unwrap() {
            output.push_str(&format!(
                "row={row},{},{},{},{}\n",
                value.gbwt_char,
                u8::from(value.f),
                u8::from(value.m),
                value.position.into_u64()
            ));
            row += 1;
        }
        let mut f_index = 0usize;
        while let Some(location) = graph.next_f_location().unwrap() {
            output.push_str(&format!("floc={f_index},{}\n", location.into_u64()));
            f_index += 1;
        }
        output
    }

    fn format_reference_graph_alts<I: IndexWord>(db: &AltDb<I>) -> String {
        if db.alts.is_empty() {
            return "-".to_owned();
        }
        db.alts
            .iter()
            .map(|alt| {
                format!(
                    "{},{},{},{}",
                    alt.alt_type.raw(),
                    alt.pos.into_u64(),
                    alt.len.into_u64(),
                    alt.seq
                )
            })
            .collect::<Vec<_>>()
            .join(";")
    }

    fn format_reference_graph_haplotypes<I: IndexWord>(db: &AltDb<I>) -> String {
        let haplotypes = db.haplotypes.as_deref().unwrap_or_default();
        if haplotypes.is_empty() {
            return "-".to_owned();
        }
        haplotypes
            .iter()
            .map(|haplotype| {
                let alts = haplotype
                    .alts
                    .iter()
                    .map(|alt| alt.into_u64().to_string())
                    .collect::<Vec<_>>()
                    .join(":");
                format!(
                    "{},{},{}",
                    haplotype.left.into_u64(),
                    haplotype.right.into_u64(),
                    alts
                )
            })
            .collect::<Vec<_>>()
            .join(";")
    }

    fn assert_local_window_plan<I: IndexWord>(
        actual: &GfmLocalIndexCollection<I>,
        expected: &LocalGfmWindowPlan,
    ) {
        assert_eq!(actual.count.into_u64(), expected.windows.len() as u64);
        assert_eq!(actual.line_rate, 6);
        assert_eq!(actual.lines_per_side, 2);
        assert_eq!(actual.off_rate, 3);
        assert_eq!(actual.ftab_chars, 6);
        assert_eq!(actual.flags, -1);
        assert_eq!(actual.indexes.len(), expected.windows.len());

        for (actual, expected) in actual.indexes.iter().zip(&expected.windows) {
            assert_eq!(actual.ref_id.into_u64(), expected.reference_id);
            assert_eq!(actual.local_offset.into_u64(), expected.local_offset);
            assert_eq!(actual.joined_offset.into_u64(), expected.joined_offset);
            assert_eq!(u64::from(actual.header.len), expected.unambiguous_len);
            if expected.unambiguous_len == 0 {
                assert_eq!(actual.header.gbwt_len, 0);
                assert_eq!(actual.header.num_nodes, 0);
                assert_eq!(actual.header.eftab_len, 0);
                assert!(actual.body.is_none());
                continue;
            }
            assert_eq!(
                u64::from(actual.header.gbwt_len),
                expected.unambiguous_len + 1
            );
            assert_eq!(
                u64::from(actual.header.num_nodes),
                expected.unambiguous_len + 1
            );
            assert_eq!(actual.header.eftab_len, 12);
            let body = actual.body.as_ref().unwrap();
            assert_eq!(body.n_pat, 1);
            assert_eq!(body.plen, [expected.index_size as u16]);

            let mut joined_offset = 0u16;
            let mut reference_offset = 0u16;
            let mut rstarts = Vec::new();
            for record in &expected.records {
                reference_offset = reference_offset.checked_add(record.off as u16).unwrap();
                if record.len != 0 {
                    rstarts.push([joined_offset, 0, reference_offset]);
                    joined_offset = joined_offset.checked_add(record.len as u16).unwrap();
                    reference_offset = reference_offset.checked_add(record.len as u16).unwrap();
                }
            }
            assert_eq!(body.n_frag as usize, rstarts.len());
            assert_eq!(body.rstarts, rstarts);
        }
    }

    fn assert_global_gfm<I: IndexWord>(
        index: &GfmGlobalIndex<I>,
        built: &ReferenceIndexImage,
        options: GfmBuildOptions,
        suffix_array: &LinearSuffixArray,
    ) {
        assert_gfm_header(&index.header, built, options);
        let metadata = built.join_metadata().unwrap();
        assert_eq!(index.n_frag.into_u64(), metadata.fragments.len() as u64);
        assert_eq!(index.rstarts.len(), metadata.fragments.len());
        assert_eq!(index.zoffs.len(), 1);
        let zero_row = suffix_array.rows.iter().position(|&row| row == 0).unwrap() as u64;
        assert_eq!(index.zoffs[0].into_u64(), zero_row);
        assert_eq!(
            index.refnames,
            built
                .reference_names
                .iter()
                .map(|name| String::from_utf8(name.clone()).unwrap())
                .collect::<Vec<_>>()
        );
        let interval = 1usize << options.off_rate;
        assert_eq!(
            index
                .offs
                .iter()
                .map(|value| value.into_u64())
                .collect::<Vec<_>>(),
            suffix_array
                .rows
                .iter()
                .step_by(interval)
                .copied()
                .collect::<Vec<_>>()
        );
    }

    fn assert_bytes_equal(actual: &[u8], expected: &[u8], label: &str) {
        let first_difference = actual
            .iter()
            .zip(expected)
            .position(|(actual, expected)| actual != expected);
        assert!(
            first_difference.is_none() && actual.len() == expected.len(),
            "{label} differs: actual_len={}, expected_len={}, first_difference={:?}, actual_byte={:?}, expected_byte={:?}",
            actual.len(),
            expected.len(),
            first_difference,
            first_difference.and_then(|index| actual.get(index)),
            first_difference.and_then(|index| expected.get(index)),
        );
    }

    fn assert_gfm_header<I: IndexWord>(
        header: &GfmHeader<I>,
        built: &ReferenceIndexImage,
        options: GfmBuildOptions,
    ) {
        let expected = built.gfm_header(options).unwrap();
        let metadata = built.join_metadata().unwrap();
        assert_eq!(header.endian, expected.endian);
        assert_eq!(header.version, expected.version);
        assert_eq!(header.len.into_u64(), expected.len);
        assert_eq!(header.gbwt_len.into_u64(), expected.gbwt_len);
        assert_eq!(header.num_nodes.into_u64(), expected.num_nodes);
        assert_eq!(header.line_rate, expected.line_rate);
        assert_eq!(header.lines_per_side, expected.lines_per_side);
        assert_eq!(header.off_rate, expected.off_rate);
        assert_eq!(header.ftab_chars, expected.ftab_chars);
        assert_eq!(header.eftab_len.into_u64(), expected.eftab_len);
        assert_eq!(header.flags, expected.flags);
        assert_eq!(
            header.n_pat.into_u64(),
            metadata.pattern_lengths.len() as u64
        );
        assert!(
            header
                .plen
                .iter()
                .map(|value| value.into_u64())
                .eq(metadata.pattern_lengths)
        );
    }

    fn assert_round_trip<I: IndexWord>(
        reference: &GfmReferenceIndex<I>,
        built: &ReferenceIndexImage,
    ) {
        assert_eq!(reference.endian, built.options.endian);
        assert_eq!(
            reference.record_count.into_u64(),
            built.records.len() as u64
        );
        assert_eq!(reference.records.len(), built.records.len());
        for (actual, expected) in reference.records.iter().zip(&built.records) {
            assert_eq!(actual.off.into_u64(), expected.off);
            assert_eq!(actual.len.into_u64(), expected.len);
            assert_eq!(actual.first, expected.first);
        }
        assert_eq!(reference.packed, built.packed);
    }

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new() -> Self {
            let suffix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "hisat2_rs_reference_builder_{}_{}",
                std::process::id(),
                suffix
            ));
            fs::create_dir(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
