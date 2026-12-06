//! Raw codec and runtime value types for the HISAT2 `.7`/`.8` ALT index pair.
//!
//! [`Alt`], [`Haplotype`], and [`AltDb`] are the raw serialized records.
//! [`build_runtime_alt_db`] performs the post-load conversion from `gfm.h`,
//! producing the separately typed [`RuntimeAltDb`].

use crate::cpp_elist::CppEList128;
use crate::edit::{Edit, EditKind, SpliceDirection};
use crate::genome_hit::{
    AltExtensionContext, AltExtensionEngine, AltExtensionRequest, AltExtensionResult,
    ExtensionDirection, GenomeIndex, GenomeReference, GraphPolicy, HaplotypeCursor,
    SingleSnpLookup,
};
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AltFile {
    Seven,
    Eight,
}

impl fmt::Display for AltFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Seven => f.write_str(".7"),
            Self::Eight => f.write_str(".8"),
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u32)]
pub enum AltType {
    None = 0,
    SnpSingle = 1,
    SnpInsertion = 2,
    SnpDeletion = 3,
    SpliceSite = 5,
    Exon = 6,
}

impl AltType {
    pub const fn raw(self) -> u32 {
        self as u32
    }

    pub const fn is_snp(self) -> bool {
        matches!(
            self,
            Self::SnpSingle | Self::SnpInsertion | Self::SnpDeletion
        )
    }

    pub const fn is_splice_site(self) -> bool {
        matches!(self, Self::SpliceSite)
    }

    pub const fn is_mismatch(self) -> bool {
        matches!(self, Self::SnpSingle)
    }

    pub const fn is_gap(self) -> bool {
        matches!(
            self,
            Self::SnpInsertion | Self::SnpDeletion | Self::SpliceSite
        )
    }

    pub const fn is_deletion(self) -> bool {
        matches!(self, Self::SnpDeletion)
    }

    pub const fn is_insertion(self) -> bool {
        matches!(self, Self::SnpInsertion)
    }

    pub const fn is_exon(self) -> bool {
        matches!(self, Self::Exon)
    }
}

impl TryFrom<u32> for AltType {
    type Error = AltCodecError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::SnpSingle),
            2 => Ok(Self::SnpInsertion),
            3 => Ok(Self::SnpDeletion),
            4 => Err(AltCodecError::UnsupportedAltType { value }),
            5 => Ok(Self::SpliceSite),
            6 => Ok(Self::Exon),
            _ => Err(AltCodecError::InvalidAltType { value }),
        }
    }
}

mod sealed {
    pub trait Sealed {}

    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

/// A C++ HISAT2 index word.
///
/// Global `.ht2`/`.ht2l` indexes use `u32`/`u64`; local GFM payloads use the
/// C++ `local_index_t` width `u16`. The trait is sealed to those exact widths.
pub trait IndexWord: sealed::Sealed + Copy + Default + fmt::Debug + Eq + Ord {
    const WIDTH: usize;

    #[doc(hidden)]
    fn decode(bytes: &[u8], endian: Endian) -> Self;

    #[doc(hidden)]
    fn encode(self, endian: Endian, output: &mut Vec<u8>);

    #[doc(hidden)]
    fn from_u64(value: u64) -> Option<Self>;

    #[doc(hidden)]
    fn into_u64(self) -> u64;
}

impl IndexWord for u16 {
    const WIDTH: usize = 2;

    fn decode(bytes: &[u8], endian: Endian) -> Self {
        let bytes: [u8; 2] = bytes.try_into().expect("u16 word width");
        match endian {
            Endian::Little => Self::from_le_bytes(bytes),
            Endian::Big => Self::from_be_bytes(bytes),
        }
    }

    fn encode(self, endian: Endian, output: &mut Vec<u8>) {
        output.extend_from_slice(&match endian {
            Endian::Little => self.to_le_bytes(),
            Endian::Big => self.to_be_bytes(),
        });
    }

    fn from_u64(value: u64) -> Option<Self> {
        value.try_into().ok()
    }

    fn into_u64(self) -> u64 {
        self.into()
    }
}

impl IndexWord for u32 {
    const WIDTH: usize = 4;

    fn decode(bytes: &[u8], endian: Endian) -> Self {
        let bytes: [u8; 4] = bytes.try_into().expect("u32 word width");
        match endian {
            Endian::Little => Self::from_le_bytes(bytes),
            Endian::Big => Self::from_be_bytes(bytes),
        }
    }

    fn encode(self, endian: Endian, output: &mut Vec<u8>) {
        output.extend_from_slice(&match endian {
            Endian::Little => self.to_le_bytes(),
            Endian::Big => self.to_be_bytes(),
        });
    }

    fn from_u64(value: u64) -> Option<Self> {
        value.try_into().ok()
    }

    fn into_u64(self) -> u64 {
        self.into()
    }
}

impl IndexWord for u64 {
    const WIDTH: usize = 8;

    fn decode(bytes: &[u8], endian: Endian) -> Self {
        let bytes: [u8; 8] = bytes.try_into().expect("u64 word width");
        match endian {
            Endian::Little => Self::from_le_bytes(bytes),
            Endian::Big => Self::from_be_bytes(bytes),
        }
    }

    fn encode(self, endian: Endian, output: &mut Vec<u8>) {
        output.extend_from_slice(&match endian {
            Endian::Little => self.to_le_bytes(),
            Endian::Big => self.to_be_bytes(),
        });
    }

    fn from_u64(value: u64) -> Option<Self> {
        Some(value)
    }

    fn into_u64(self) -> u64 {
        self
    }
}

/// A raw ALT record exactly as decoded from `.7`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Alt<I> {
    pub pos: I,
    pub alt_type: AltType,
    pub len: I,
    /// Uninterpreted C++ `ALT::seq` union storage.
    pub seq: u64,
}

impl<I> Alt<I> {
    pub const fn is_snp(&self) -> bool {
        self.alt_type.is_snp()
    }

    pub const fn is_splice_site(&self) -> bool {
        self.alt_type.is_splice_site()
    }

    pub const fn is_mismatch(&self) -> bool {
        self.alt_type.is_mismatch()
    }

    pub const fn is_gap(&self) -> bool {
        self.alt_type.is_gap()
    }

    pub const fn is_deletion(&self) -> bool {
        self.alt_type.is_deletion()
    }

    pub const fn is_insertion(&self) -> bool {
        self.alt_type.is_insertion()
    }

    pub const fn is_exon(&self) -> bool {
        self.alt_type.is_exon()
    }
}

/// A raw haplotype record whose ALT IDs still address the serialized ALT list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Haplotype<I> {
    pub left: I,
    pub right: I,
    pub alts: Vec<I>,
}

/// The raw decoded `.7`/`.8` ALT data, before the GFM runtime conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AltDb<I> {
    pub alts: Vec<Alt<I>>,
    /// Raw non-whitespace byte tokens read with C++ `operator>>` semantics.
    pub altnames: Vec<Vec<u8>>,
    /// `None` is the legacy ALT-record EOF; `Some` is the modern count tail.
    pub haplotypes: Option<Vec<Haplotype<I>>>,
}

impl<I> AltDb<I> {
    pub fn has_snps(&self) -> bool {
        self.alts.iter().any(Alt::is_snp)
    }

    pub fn has_splice_sites(&self) -> bool {
        self.alts.iter().any(Alt::is_splice_site)
    }

    pub fn has_exons(&self) -> bool {
        self.alts.iter().any(Alt::is_exon)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAltDb<I> {
    pub endian: Endian,
    pub value: AltDb<I>,
    /// Offset immediately after the ALT/haplotype section in `.7`.
    pub seven_bytes_consumed: usize,
}

/// Explicit raw-layer names for code that crosses into the runtime layer.
pub type RawAlt<I> = Alt<I>;
pub type RawHaplotype<I> = Haplotype<I>;
pub type RawAltDb<I> = AltDb<I>;
pub type DecodedRawAltDb<I> = DecodedAltDb<I>;

/// An ALT record after splice filtering, reverse-record expansion, and sorting.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RuntimeAlt<I> {
    pub pos: I,
    pub alt_type: AltType,
    pub len: I,
    /// C++ `ALT::seq` union storage after runtime mutations.
    pub seq: u64,
}

impl<I> RuntimeAlt<I> {
    pub const fn is_snp(&self) -> bool {
        self.alt_type.is_snp()
    }

    pub const fn is_splice_site(&self) -> bool {
        self.alt_type.is_splice_site()
    }

    pub const fn is_mismatch(&self) -> bool {
        self.alt_type.is_mismatch()
    }

    pub const fn is_gap(&self) -> bool {
        self.alt_type.is_gap()
    }

    pub const fn is_deletion(&self) -> bool {
        self.alt_type.is_deletion()
    }

    pub const fn is_insertion(&self) -> bool {
        self.alt_type.is_insertion()
    }

    pub const fn is_exon(&self) -> bool {
        self.alt_type.is_exon()
    }

    /// The C++ union's `fw` member, where that member has runtime meaning.
    pub fn fw(&self) -> Option<bool> {
        (self.is_splice_site() || self.is_exon()).then(|| cpp_union_bool(self.seq, 0))
    }

    /// The C++ union's `reversed` member, where that member has runtime meaning.
    pub fn reversed(&self) -> Option<bool> {
        self.is_deletion().then(|| cpp_union_bool(self.seq, 0))
    }

    /// The C++ union's `excluded` member, which is meaningful for splice sites.
    pub fn excluded(&self) -> Option<bool> {
        self.is_splice_site().then(|| cpp_union_bool(self.seq, 1))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeHaplotype<I> {
    pub left: I,
    pub right: I,
    /// ALT IDs in the final sorted [`RuntimeAltDb::alts`] list.
    pub alts: Vec<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeAltDb<I> {
    pub alts: Vec<RuntimeAlt<I>>,
    pub altnames: Vec<Vec<u8>>,
    pub haplotypes: Vec<RuntimeHaplotype<I>>,
    pub haplotype_maxrights: Vec<I>,
    has_snps: bool,
    has_splice_sites: bool,
    has_exons: bool,
}

impl<I> RuntimeAltDb<I> {
    pub const fn has_snps(&self) -> bool {
        self.has_snps
    }

    pub const fn has_splice_sites(&self) -> bool {
        self.has_splice_sites
    }

    pub const fn has_exons(&self) -> bool {
        self.has_exons
    }
}

impl<I: IndexWord> SingleSnpLookup for RuntimeAltDb<I> {
    fn single_snp_id(&self, joined_position: GenomeIndex, read_base: u8) -> Option<u32> {
        let position = I::from_u64(joined_position)?;
        let comparison = RuntimeAlt {
            pos: position,
            alt_type: AltType::None,
            len: I::from_u64(0)?,
            seq: 0,
        };
        let mut high = self.alts.len();
        let mut low = 0_usize;
        let first = loop {
            if low == high {
                break low;
            }
            let middle = low + ((high - low) >> 1);
            debug_assert_ne!(middle, high);
            if cpp_runtime_alt_cmp(&self.alts[middle], &comparison) == Ordering::Less {
                if low == middle {
                    break high;
                }
                low = middle;
            } else {
                high = middle;
            }
        };

        for (alt_id, alt) in self.alts.iter().enumerate().skip(first) {
            let alt_position = alt.pos.into_u64();
            if alt_position > joined_position {
                break;
            }
            if alt_position == joined_position
                && alt.alt_type == AltType::SnpSingle
                && alt.seq == u64::from(read_base)
            {
                return Some(u32::try_from(alt_id).expect("runtime ALT ID exceeds u32"));
            }
        }
        None
    }
}

/// Production adapter for C++ GenomeHit::alignWithALTs.
///
/// The original routine receives ALT data, reference data, and GraphPolicy on
/// every call. The Rust trait carries call-specific offsets and output
/// buffers, so these three alignment-wide dependencies are retained here.
#[derive(Debug, Default)]
struct CppSStringExpandable {
    values: Vec<u8>,
    print_values: Vec<std::mem::MaybeUninit<u8>>,
    logical_capacity: usize,
}

impl CppSStringExpandable {
    fn assignment_copy_for_fresh_destination(&self) -> Self {
        let requested = self.values.len();
        if requested == 0 {
            return Self::default();
        }

        let logical_capacity = requested
            .checked_add(1024)
            .and_then(|value| value.checked_mul(2))
            .expect("C++ SStringExpandable capacity overflow");
        let allocation_capacity = logical_capacity
            .checked_add(1)
            .expect("C++ SStringExpandable allocation overflow");
        let mut values = Vec::with_capacity(allocation_capacity);
        let mut print_values = Vec::with_capacity(allocation_capacity);
        print_values.resize_with(requested, std::mem::MaybeUninit::uninit);
        values.extend_from_slice(&self.values);
        Self {
            values,
            print_values,
            logical_capacity,
        }
    }

    fn resize_and_fill(&mut self, requested: usize, value: u8) {
        debug_assert_eq!(self.values.len(), self.print_values.len());
        if requested > self.logical_capacity {
            let logical_capacity = requested
                .checked_add(1024)
                .and_then(|value| value.checked_mul(2))
                .expect("C++ SStringExpandable capacity overflow");
            let allocation_capacity = logical_capacity
                .checked_add(1)
                .expect("C++ SStringExpandable allocation overflow");
            let mut replacement_values = Vec::with_capacity(allocation_capacity);
            let mut replacement_print_values = Vec::with_capacity(allocation_capacity);

            replacement_values.extend_from_slice(&self.values);
            let old_values = std::mem::take(&mut self.values);
            drop(old_values);

            replacement_print_values.extend_from_slice(&self.print_values);
            let old_print_values = std::mem::take(&mut self.print_values);
            drop(old_print_values);

            self.values = replacement_values;
            self.print_values = replacement_print_values;
            self.logical_capacity = logical_capacity;
        }
        assert!(requested <= self.values.capacity());
        assert!(requested <= self.print_values.capacity());

        let retained = self.values.len().min(requested);
        self.values[..retained].fill(value);
        self.values.resize(requested, value);
        self.print_values
            .resize_with(requested, std::mem::MaybeUninit::uninit);
    }
}

#[derive(Debug)]
struct CppReferenceEList128 {
    values: Vec<CppSStringExpandable>,
    logical_capacity: usize,
    memory: crate::memory_tally::MemoryAllocation,
}

impl Default for CppReferenceEList128 {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            logical_capacity: 128,
            memory: crate::memory_tally::MemoryAllocation::new(crate::memory_tally::UNCAT_CAT),
        }
    }
}

impl CppReferenceEList128 {
    fn ensure_depth(&mut self, depth: usize) {
        if self.memory.amount() == 0 {
            self.values = Vec::with_capacity(self.logical_capacity);
            self.memory.replace(
                u64::try_from(self.logical_capacity)
                    .expect("C++ EList<SStringExpandable,128> capacity overflow"),
            );
        }
        while self.values.len() <= depth {
            if self.values.len() == self.logical_capacity {
                let next = self
                    .logical_capacity
                    .checked_mul(2)
                    .and_then(|value| value.checked_add(1))
                    .expect("C++ EList<SStringExpandable,128> growth overflow");
                let mut replacement = Vec::with_capacity(next);
                let old_capacity = self.memory.begin_copy_replacement(
                    u64::try_from(next)
                        .expect("C++ EList<SStringExpandable,128> capacity overflow"),
                );
                replacement.extend(
                    self.values
                        .iter()
                        .map(CppSStringExpandable::assignment_copy_for_fresh_destination),
                );
                let old_values = std::mem::take(&mut self.values);
                drop(old_values);
                self.memory.finish_copy_replacement(old_capacity);
                self.values = replacement;
                self.logical_capacity = next;
            }
            self.values.push(CppSStringExpandable::default());
        }
    }

    fn reference_base(&self, window: ScratchReferenceWindow, index: usize) -> u8 {
        assert!(index < window.len);
        self.values[window.depth].values[window.start + index]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchReferenceWindow {
    depth: usize,
    start: usize,
    len: usize,
}

impl ScratchReferenceWindow {
    fn prefix(self, len: usize) -> Self {
        assert!(len <= self.len);
        Self { len, ..self }
    }

    fn suffix(self, offset: usize) -> Self {
        assert!(offset <= self.len);
        Self {
            start: self.start + offset,
            len: self.len - offset,
            ..self
        }
    }
}

#[derive(Debug)]
struct CppXferEList128<T> {
    values: Vec<T>,
    logical_capacity: usize,
    memory: crate::memory_tally::MemoryAllocation,
}

impl<T> Default for CppXferEList128<T> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            logical_capacity: 128,
            memory: crate::memory_tally::MemoryAllocation::new(crate::memory_tally::UNCAT_CAT),
        }
    }
}

impl<T: Default> CppXferEList128<T> {
    fn ensure_depth(&mut self, depth: usize) {
        if self.memory.amount() == 0 {
            self.values = Vec::with_capacity(self.logical_capacity);
            self.memory.replace(
                u64::try_from(self.logical_capacity).expect("C++ EList<_,128> capacity overflow"),
            );
        }
        while self.values.len() <= depth {
            if self.values.len() == self.logical_capacity {
                let next = self
                    .logical_capacity
                    .checked_mul(2)
                    .and_then(|value| value.checked_add(1))
                    .expect("C++ EList<_,128> growth overflow");
                let mut replacement = Vec::with_capacity(next);
                let old_capacity = self.memory.begin_copy_replacement(
                    u64::try_from(next).expect("C++ EList<_,128> capacity overflow"),
                );
                replacement.append(&mut self.values);
                let old_values = std::mem::take(&mut self.values);
                drop(old_values);
                self.memory.finish_copy_replacement(old_capacity);
                self.values = replacement;
                self.logical_capacity = next;
            }
            self.values.push(T::default());
        }
    }
}

#[derive(Debug)]
struct CppELList128x4<T> {
    slots: Vec<CppEList128<T>>,
    logical_capacity: usize,
    active_len: usize,
    memory: crate::memory_tally::MemoryAllocation,
}

impl<T> Default for CppELList128x4<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            logical_capacity: 4,
            active_len: 0,
            memory: crate::memory_tally::MemoryAllocation::new(crate::memory_tally::UNCAT_CAT),
        }
    }
}

impl<T: Clone> CppELList128x4<T> {
    fn clear(&mut self) {
        self.active_len = 0;
    }

    fn push_assign_from_slice(&mut self, source: &[T]) {
        if self.memory.amount() == 0 {
            self.slots = Vec::with_capacity(self.logical_capacity);
            self.slots
                .resize_with(self.logical_capacity, CppEList128::default);
            self.memory.replace(
                u64::try_from(self.logical_capacity)
                    .expect("C++ ELList<_,128,4> capacity overflow"),
            );
        }
        if self.active_len == self.logical_capacity {
            let next = self
                .logical_capacity
                .checked_mul(2)
                .and_then(|value| value.checked_add(1))
                .expect("C++ ELList<_,128,4> growth overflow");
            let mut replacement = Vec::with_capacity(next);
            replacement.resize_with(next, CppEList128::default);
            let old_capacity = self.memory.begin_copy_replacement(
                u64::try_from(next).expect("C++ ELList<_,128,4> capacity overflow"),
            );
            for (destination, source) in replacement
                .iter_mut()
                .zip(self.slots.iter_mut())
                .take(self.active_len)
            {
                *destination = std::mem::take(source);
            }
            let old_slots = std::mem::replace(&mut self.slots, replacement);
            self.logical_capacity = next;
            drop(old_slots);
            self.memory.finish_copy_replacement(old_capacity);
        }

        self.slots[self.active_len].assign_from_slice(source);
        self.active_len += 1;
    }

    fn visit(&self, visitor: &mut dyn FnMut(&[T])) {
        for slot in self.slots.iter().take(self.active_len) {
            visitor(slot);
        }
    }
}

#[derive(Debug, Default)]
struct RetainedHaplotypeLists {
    slots: CppXferEList128<CppEList128<HaplotypeCursor>>,
    active_len: usize,
}

impl RetainedHaplotypeLists {
    fn begin_call(&mut self) {
        self.active_len = 0;
    }

    fn ensure_depth(&mut self, depth: usize) {
        while self.active_len <= depth {
            self.slots.ensure_depth(self.active_len);
            self.active_len += 1;
        }
    }

    fn get(&self, depth: usize) -> &[HaplotypeCursor] {
        assert!(depth < self.active_len);
        &self.slots.values[depth]
    }

    fn clear_current_and_previous(
        &mut self,
        depth: usize,
    ) -> (
        Option<&[HaplotypeCursor]>,
        &mut CppEList128<HaplotypeCursor>,
    ) {
        assert!(depth < self.active_len);
        let active = &mut self.slots.values[..self.active_len];
        let (before, current_and_after) = active.split_at_mut(depth);
        let current = &mut current_and_after[0];
        current.clear();
        let previous = before.last().map(AsRef::as_ref);
        (previous, current)
    }
}

/// Worker-local ALT scratch corresponding to C++ `SharedTempVars`.
#[derive(Debug, Default)]
pub(crate) struct RuntimeAltScratch {
    raw_reference_by_depth: CppReferenceEList128,
    temporary_edits: CppEList128<Edit>,
    candidate_edits: CppELList128x4<Edit>,
    haplotype_lists: RetainedHaplotypeLists,
}

enum RuntimeAltScratchStorage<'a> {
    Owned(RuntimeAltScratch),
    Borrowed(&'a mut RuntimeAltScratch),
}

impl RuntimeAltScratchStorage<'_> {
    fn as_ref(&self) -> &RuntimeAltScratch {
        match self {
            Self::Owned(scratch) => scratch,
            Self::Borrowed(scratch) => scratch,
        }
    }

    fn as_mut(&mut self) -> &mut RuntimeAltScratch {
        match self {
            Self::Owned(scratch) => scratch,
            Self::Borrowed(scratch) => scratch,
        }
    }
}

pub struct RuntimeAltExtensionEngine<'a, 'scratch, I, R: ?Sized> {
    alt_db: &'a RuntimeAltDb<I>,
    reference: &'a R,
    graph_policy: GraphPolicy,
    scratch: RuntimeAltScratchStorage<'scratch>,
}

impl<'a, I, R: ?Sized> RuntimeAltExtensionEngine<'a, 'static, I, R> {
    pub fn new(alt_db: &'a RuntimeAltDb<I>, reference: &'a R, graph_policy: GraphPolicy) -> Self {
        Self {
            alt_db,
            reference,
            graph_policy,
            scratch: RuntimeAltScratchStorage::Owned(RuntimeAltScratch::default()),
        }
    }

    pub(crate) fn with_scratch<'scratch>(
        alt_db: &'a RuntimeAltDb<I>,
        reference: &'a R,
        graph_policy: GraphPolicy,
        scratch: &'scratch mut RuntimeAltScratch,
    ) -> RuntimeAltExtensionEngine<'a, 'scratch, I, R> {
        RuntimeAltExtensionEngine {
            alt_db,
            reference,
            graph_policy,
            scratch: RuntimeAltScratchStorage::Borrowed(scratch),
        }
    }
}

impl<'a, 'scratch, I, R: ?Sized> RuntimeAltExtensionEngine<'a, 'scratch, I, R> {
    pub const fn alt_db(&self) -> &'a RuntimeAltDb<I> {
        self.alt_db
    }

    pub const fn graph_policy(&self) -> GraphPolicy {
        self.graph_policy
    }
}

struct RuntimeAltContext<'a, I, R: ?Sized> {
    alt_db: &'a RuntimeAltDb<I>,
    reference: &'a R,
    graph_policy: GraphPolicy,
}

struct RuntimeAltAlignmentState<'edits> {
    best_read_offset: i64,
    output_edits: &'edits mut CppEList128<Edit>,
    candidate_edits: CppELList128x4<Edit>,
    collect_candidates: bool,
    reference_ns: GenomeIndex,
    haplotype_lists: RetainedHaplotypeLists,
    num_alts_tried: GenomeIndex,
}

impl<'edits> RuntimeAltAlignmentState<'edits> {
    fn new(
        best_read_offset: i64,
        output_edits: &'edits mut CppEList128<Edit>,
        collect_candidates: bool,
        mut candidate_edits: CppELList128x4<Edit>,
        mut haplotype_lists: RetainedHaplotypeLists,
    ) -> Self {
        if collect_candidates {
            candidate_edits.clear();
        }
        haplotype_lists.begin_call();
        Self {
            best_read_offset,
            output_edits,
            candidate_edits,
            collect_candidates,
            reference_ns: 0,
            haplotype_lists,
            num_alts_tried: 0,
        }
    }

    fn ensure_haplotype_depth(&mut self, depth: usize) {
        self.haplotype_lists.ensure_depth(depth);
    }

    fn assign_best_edits(&mut self, edits: &[Edit]) {
        self.output_edits.assign_from_slice(edits);
    }

    fn record_right_linear(&mut self, endpoint: i64, edits: &[Edit], reference_ns: GenomeIndex) {
        if endpoint > self.best_read_offset {
            self.best_read_offset = endpoint;
            self.assign_best_edits(edits);
            self.reference_ns = reference_ns;
            if self.collect_candidates {
                self.candidate_edits.clear();
            }
        } else if endpoint == self.best_read_offset && self.collect_candidates {
            self.candidate_edits.push_assign_from_slice(edits);
        }
    }

    fn record_right_alt(&mut self, endpoint: i64, edits: &[Edit]) {
        assert!(self.best_read_offset <= endpoint);
        if self.best_read_offset < endpoint && self.collect_candidates {
            self.candidate_edits.clear();
        }
        if self.collect_candidates {
            self.candidate_edits.push_assign_from_slice(edits);
        }
        self.best_read_offset = endpoint;
        self.assign_best_edits(edits);
    }
}

impl<I, R> RuntimeAltContext<'_, I, R>
where
    I: IndexWord,
    R: GenomeReference + ?Sized,
{
    #[allow(clippy::too_many_arguments)]
    fn align_left_with_alts(
        &self,
        scratch: &mut RuntimeAltScratch,
        joined_offset: GenomeIndex,
        read_sequence: &[u8],
        read_offset_add: GenomeIndex,
        read_offset: GenomeIndex,
        read_len: GenomeIndex,
        reference_id: GenomeIndex,
        reference_offset: i64,
        reference_len: GenomeIndex,
        temporary_edits: &mut CppEList128<Edit>,
        state: &mut RuntimeAltAlignmentState<'_>,
        reference_sequence: ScratchReferenceWindow,
        max_mismatches: GenomeIndex,
        depth: GenomeIndex,
        previous_alt_type: AltType,
    ) -> GenomeIndex {
        let mut temporary_mismatches = 0;
        let mut minimum_read_index = genome_index_to_i64(read_offset, "left read offset");
        let mut mismatch_minimum_read_index = minimum_read_index;
        let mut mismatch_reference_ns = 0;
        let mut reference_index = genome_index_to_i64(reference_len, "left reference length") - 1;

        while reference_index >= 0 && mismatch_minimum_read_index >= 0 {
            let reference_base = scratch.raw_reference_by_depth.reference_base(
                reference_sequence,
                nonnegative_i64_to_usize(reference_index, "left reference index"),
            );
            let read_base = read_sequence
                [nonnegative_i64_to_usize(mismatch_minimum_read_index, "left read index")];
            if reference_base != read_base || read_base == 4 {
                if temporary_mismatches == 0 {
                    minimum_read_index = mismatch_minimum_read_index;
                }
                if temporary_mismatches >= max_mismatches {
                    break;
                }
                temporary_mismatches += 1;
                temporary_edits.insert(
                    0,
                    Edit::new(
                        EditKind::Mismatch,
                        cxx_u32_from_i64(mismatch_minimum_read_index),
                        dna_base(reference_base),
                        dna_base(read_base),
                    ),
                );
            }
            if reference_base == 4 {
                mismatch_reference_ns += 1;
            }
            reference_index -= 1;
            mismatch_minimum_read_index -= 1;
        }

        if temporary_mismatches == 0 {
            minimum_read_index = mismatch_minimum_read_index;
        }
        if mismatch_minimum_read_index < state.best_read_offset {
            state.best_read_offset = mismatch_minimum_read_index;
            state.assign_best_edits(temporary_edits);
            state.reference_ns = mismatch_reference_ns;
        }
        if mismatch_minimum_read_index < 0 {
            return read_len;
        }
        if temporary_mismatches > 0 {
            let mismatch_count = genome_index_to_usize(temporary_mismatches, "left mismatch count");
            temporary_edits.drain(..mismatch_count);
        }

        let mut alt_range_first = 0_i64;
        let mut alt_range_second = 0_i64;
        if !self.alt_db.alts.is_empty() {
            const MIN_K: GenomeIndex = 16;
            assert!(mismatch_minimum_read_index <= genome_index_to_i64(read_offset, "read offset"));
            let mut read_difference = read_offset
                - u64::try_from(mismatch_minimum_read_index)
                    .expect("left mismatch read offset is negative");
            read_difference = read_difference.saturating_sub(MIN_K);
            if self.graph_policy.enable_codis {
                read_difference = 0;
            }
            let comparison_position = joined_offset.saturating_sub(read_difference);
            let lower_bound = self.alt_lower_bound(comparison_position);
            alt_range_first = lower_bound as i64;
            alt_range_second = lower_bound as i64;
            if lower_bound >= self.alt_db.alts.len() {
                alt_range_first -= 1;
                alt_range_second -= 1;
            }

            while alt_range_first >= 0 {
                let alt = &self.alt_db.alts
                    [usize::try_from(alt_range_first).expect("nonnegative left ALT range index")];
                let alt_position = alt.pos.into_u64();
                if alt.is_snp() {
                    if alt.is_deletion() && alt.reversed() == Some(false) {
                        alt_range_first -= 1;
                        continue;
                    }
                    if alt_position
                        .checked_add(read_len)
                        .expect("left ALT reach overflow")
                        < joined_offset
                    {
                        break;
                    }
                } else if alt.is_splice_site() {
                    if alt.pos.into_u64() < alt.len.into_u64() {
                        alt_range_first -= 1;
                        continue;
                    }
                    if alt_position
                        .checked_add(read_len)
                        .and_then(|value| value.checked_sub(1))
                        .expect("left splice reach overflow")
                        < joined_offset
                    {
                        break;
                    }
                } else {
                    assert!(alt.is_exon());
                    alt_range_first -= 1;
                    continue;
                }
                alt_range_first -= 1;
            }
        }

        let depth_index = genome_index_to_usize(depth, "ALT recursion depth");
        {
            let (previous_list, haplotype_list) = state
                .haplotype_lists
                .clear_current_and_previous(depth_index);
            if self.graph_policy.use_haplotype && !self.alt_db.haplotypes.is_empty() {
                if let Some(previous_list) = previous_list {
                    for cursor in previous_list.iter().copied() {
                        let haplotype_index =
                            genome_index_to_usize(cursor.haplotype_index, "haplotype index");
                        let haplotype = &self.alt_db.haplotypes[haplotype_index];
                        let cursor_index =
                            genome_index_to_usize(cursor.alt_index, "haplotype ALT cursor");
                        assert!(cursor_index < haplotype.alts.len());
                        let haplotype_alt_id = index_word_to_usize(
                            haplotype.alts[cursor_index],
                            "haplotype ALT index",
                        );
                        let selected_alt_id = temporary_edits
                            .first()
                            .and_then(|edit| edit.alt_id)
                            .expect("left recursive ALT edit has no ALT ID")
                            as usize;
                        if !runtime_alts_same(
                            &self.alt_db.alts[selected_alt_id],
                            &self.alt_db.alts[haplotype_alt_id],
                        ) {
                            continue;
                        }
                        if cursor_index == 0 {
                            self.add_haplotypes(
                                joined_offset,
                                haplotype_list,
                                read_len,
                                true,
                                false,
                            );
                        } else {
                            haplotype_list.push_back(HaplotypeCursor {
                                haplotype_index: cursor.haplotype_index,
                                alt_index: cursor.alt_index - 1,
                            });
                        }
                    }
                }
                if haplotype_list.is_empty() {
                    self.add_haplotypes(joined_offset, haplotype_list, read_len, true, depth == 0);
                }
            }
        }

        let original_edit_count = temporary_edits.len();
        if alt_range_second > alt_range_first {
            let start =
                usize::try_from(alt_range_first + 1).expect("left ALT range start is negative");
            let end = usize::try_from(alt_range_second).expect("left ALT range end is negative");
            for alt_id in (start..=end).rev() {
                let original_alt = self.alt_db.alts[alt_id];
                let mut alt = original_alt;
                if alt.pos.into_u64() >= joined_offset {
                    continue;
                }
                if alt.is_splice_site() {
                    if alt.pos.into_u64() < alt.len.into_u64() {
                        continue;
                    }
                    std::mem::swap(&mut alt.pos, &mut alt.len);
                }
                if alt.is_deletion() {
                    if alt.reversed() != Some(true) {
                        continue;
                    }
                    let normalized_position = alt
                        .pos
                        .into_u64()
                        .checked_sub(alt.len.into_u64())
                        .and_then(|value| value.checked_add(1))
                        .expect("reverse deletion normalization underflow");
                    alt.pos = I::from_u64(normalized_position)
                        .expect("normalized deletion position exceeds index width");
                }
                if alt.is_exon() {
                    continue;
                }

                let mut reference_index =
                    genome_index_to_i64(reference_len, "left reference length") - 1;
                let mut read_index = genome_index_to_i64(read_offset, "left read offset");
                let alt_position = alt.pos.into_u64();
                let difference = match alt.alt_type {
                    AltType::SnpSingle => joined_offset
                        .checked_sub(alt_position)
                        .and_then(|value| value.checked_sub(1))
                        .expect("left SNP offset underflow"),
                    AltType::SnpDeletion => {
                        let deletion_end = alt_position
                            .checked_add(alt.len.into_u64())
                            .expect("left deletion end overflow");
                        if deletion_end >= joined_offset {
                            continue;
                        }
                        joined_offset - deletion_end
                    }
                    AltType::SnpInsertion => joined_offset
                        .checked_sub(alt_position)
                        .expect("left insertion offset underflow"),
                    AltType::SpliceSite => joined_offset
                        .checked_sub(
                            alt.len
                                .into_u64()
                                .checked_add(1)
                                .expect("left splice end overflow"),
                        )
                        .expect("left splice offset underflow"),
                    AltType::None | AltType::Exon => {
                        panic!("unsupported ALT type in left alignWithALTs")
                    }
                };
                let difference = genome_index_to_i64(difference, "left ALT offset");
                if reference_index < difference || read_index < difference {
                    continue;
                }
                reference_index -= difference;
                read_index -= difference;
                let mut read_base =
                    read_sequence[nonnegative_i64_to_usize(read_index, "left ALT read index")];
                if read_index < minimum_read_index {
                    if alt.is_insertion() && read_index + 1 >= minimum_read_index {
                        continue;
                    }
                    break;
                }

                let rejected_by_haplotype = {
                    let haplotype_list = state.haplotype_lists.get(depth_index);
                    !haplotype_list.is_empty()
                        && alt.is_snp()
                        && !self.haplotype_supports_alt(haplotype_list, alt_id)
                };
                if rejected_by_haplotype {
                    continue;
                }

                let mut compatible = false;
                match alt.alt_type {
                    AltType::SnpSingle => {
                        if u64::from(read_base) == alt.seq {
                            let reference_base = scratch.raw_reference_by_depth.reference_base(
                                reference_sequence,
                                nonnegative_i64_to_usize(
                                    reference_index,
                                    "left SNP reference index",
                                ),
                            );
                            temporary_edits.insert(
                                0,
                                alt_edit(
                                    EditKind::Mismatch,
                                    read_index,
                                    reference_base,
                                    read_base,
                                    alt_id,
                                ),
                            );
                            read_index -= 1;
                            reference_index -= 1;
                            compatible = true;
                        }
                    }
                    AltType::SnpDeletion => {
                        let deletion_len =
                            genome_index_to_i64(alt.len.into_u64(), "left deletion length");
                        if reference_offset + reference_index > deletion_len {
                            if reference_index > deletion_len {
                                for index in 0..alt.len.into_u64() {
                                    let index = genome_index_to_i64(index, "deletion base index");
                                    let reference_base =
                                        scratch.raw_reference_by_depth.reference_base(
                                            reference_sequence,
                                            nonnegative_i64_to_usize(
                                                reference_index - index,
                                                "left deletion reference index",
                                            ),
                                        );
                                    temporary_edits.insert(
                                        0,
                                        alt_edit(
                                            EditKind::ReadGap,
                                            read_index + 1,
                                            reference_base,
                                            5,
                                            alt_id,
                                        ),
                                    );
                                }
                            } else {
                                let new_reference_offset = reference_offset - deletion_len;
                                let new_reference_len =
                                    u64::try_from(reference_index + deletion_len + 10)
                                        .expect("left long-deletion reference length is negative");
                                let child_depth = genome_index_to_usize(
                                    depth.checked_add(1).expect("ALT depth overflow"),
                                    "ALT child depth",
                                );
                                scratch.raw_reference_by_depth.ensure_depth(child_depth);
                                let extended_range = self.load_reference_window_into(
                                    &mut scratch.raw_reference_by_depth.values[child_depth],
                                    reference_id,
                                    new_reference_offset,
                                    new_reference_len,
                                );
                                let extended_reference = ScratchReferenceWindow {
                                    depth: child_depth,
                                    start: extended_range.start,
                                    len: extended_range.len(),
                                };
                                for index in 0..alt.len.into_u64() {
                                    let index = genome_index_to_i64(index, "deletion base index");
                                    let reference_base =
                                        scratch.raw_reference_by_depth.reference_base(
                                            extended_reference,
                                            nonnegative_i64_to_usize(
                                                reference_index - index + deletion_len,
                                                "left long-deletion reference index",
                                            ),
                                        );
                                    temporary_edits.insert(
                                        0,
                                        alt_edit(
                                            EditKind::ReadGap,
                                            read_index + 1,
                                            reference_base,
                                            5,
                                            alt_id,
                                        ),
                                    );
                                }
                            }
                            reference_index -= deletion_len;
                            compatible = true;
                        }
                    }
                    AltType::SnpInsertion => {
                        let insertion_len =
                            genome_index_to_i64(alt.len.into_u64(), "left insertion length");
                        if read_index > insertion_len {
                            let mut same_sequence = true;
                            for index in 0..alt.len.into_u64() {
                                let index_i64 = genome_index_to_i64(index, "insertion base index");
                                read_base = read_sequence[nonnegative_i64_to_usize(
                                    read_index - index_i64,
                                    "left insertion read index",
                                )];
                                let shift = u32::try_from(index << 1)
                                    .expect("left insertion ALT shift exceeds uint32_t");
                                let snp_base = ((alt.seq >> shift) & 3) as u8;
                                if read_base != snp_base {
                                    same_sequence = false;
                                    break;
                                }
                                temporary_edits.insert(
                                    0,
                                    alt_edit(
                                        EditKind::ReferenceGap,
                                        read_index - index_i64,
                                        5,
                                        read_base,
                                        alt_id,
                                    ),
                                );
                            }
                            if same_sequence {
                                read_index -= insertion_len;
                                compatible = true;
                            }
                        }
                    }
                    AltType::SpliceSite => {
                        let add_splice = !(read_index
                            == genome_index_to_i64(read_offset, "left read offset")
                            && previous_alt_type == AltType::SpliceSite);
                        if add_splice {
                            assert!(
                                read_index
                                    < genome_index_to_i64(reference_len, "left reference length",)
                            );
                            let intron_len = alt
                                .len
                                .into_u64()
                                .checked_sub(alt.pos.into_u64())
                                .and_then(|value| value.checked_add(1))
                                .expect("left splice length underflow");
                            temporary_edits.insert(
                                0,
                                Edit::splice(
                                    cxx_u32_from_i64(read_index + 1),
                                    intron_len as u32,
                                    splice_direction(&alt),
                                    true,
                                ),
                            );
                            compatible = true;
                        }
                    }
                    AltType::None | AltType::Exon => unreachable!(),
                }

                if compatible {
                    state.num_alts_tried = state.num_alts_tried.wrapping_add(1);
                    assert!(read_index <= genome_index_to_i64(read_offset, "left read offset"));
                    if read_index < 0 {
                        state.best_read_offset = read_index;
                        state.assign_best_edits(temporary_edits);
                        return read_len;
                    }

                    let mut next_joined_offset = alt.pos.into_u64();
                    let mut next_reference_offset = i32::try_from(reference_offset)
                        .expect("left next reference offset exceeds C++ int");
                    let next_read_offset =
                        u64::try_from(read_index).expect("left next read offset is negative");
                    let next_read_len = i32::try_from(next_read_offset)
                        .expect("left next read offset exceeds C++ int")
                        .checked_add(1)
                        .expect("left next read length overflow");
                    let mut next_reference_len = i32::try_from(reference_index + 1)
                        .expect("left next reference length exceeds C++ int");
                    let mut next_reference_sequence =
                        Some(reference_sequence.prefix(nonnegative_i64_to_usize(
                            i64::from(next_reference_len),
                            "left next reference length",
                        )));

                    if alt.is_splice_site() {
                        let intron_len = alt
                            .len
                            .into_u64()
                            .checked_sub(alt.pos.into_u64())
                            .and_then(|value| value.checked_add(1))
                            .expect("left splice length underflow");
                        next_joined_offset = alt.pos.into_u64();
                        next_reference_offset =
                            cxx_int_sub_index_value::<I>(next_reference_offset, intron_len);
                        next_reference_sequence = None;
                    }
                    if next_reference_len < next_read_len {
                        let mut added_len = next_read_len
                            .checked_add(10)
                            .and_then(|value| value.checked_sub(next_reference_len))
                            .expect("left reference extension overflow");
                        if next_reference_offset < added_len {
                            added_len = next_reference_offset;
                        }
                        next_reference_offset = next_reference_offset
                            .checked_sub(added_len)
                            .expect("left reference offset extension overflow");
                        next_reference_len = next_reference_len
                            .checked_add(added_len)
                            .expect("left next reference length overflow");
                        next_reference_sequence = None;
                    }

                    let next_read_len_index =
                        u64::try_from(next_read_len).expect("left next read length is negative");

                    let aligned_len = self.align_with_alts_recur(
                        scratch,
                        next_joined_offset,
                        read_sequence,
                        read_offset_add,
                        next_read_offset,
                        next_read_len_index,
                        reference_id,
                        i64::from(next_reference_offset),
                        u64::try_from(next_reference_len)
                            .expect("left next reference length is negative"),
                        ExtensionDirection::Left,
                        temporary_edits,
                        state,
                        next_reference_sequence,
                        max_mismatches,
                        depth + 1,
                        alt.alt_type,
                    );
                    if aligned_len == next_read_len_index {
                        return read_len;
                    }
                }

                assert!(original_edit_count <= temporary_edits.len());
                if original_edit_count < temporary_edits.len() {
                    let added = temporary_edits.len() - original_edit_count;
                    temporary_edits.drain(..added);
                }
            }
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn align_right_with_alts(
        &self,
        scratch: &mut RuntimeAltScratch,
        joined_offset: GenomeIndex,
        read_sequence: &[u8],
        read_offset_add: GenomeIndex,
        read_offset: GenomeIndex,
        read_len: GenomeIndex,
        reference_id: GenomeIndex,
        reference_offset: i64,
        reference_len: GenomeIndex,
        temporary_edits: &mut CppEList128<Edit>,
        state: &mut RuntimeAltAlignmentState<'_>,
        reference_sequence: ScratchReferenceWindow,
        max_mismatches: GenomeIndex,
        depth: GenomeIndex,
    ) -> GenomeIndex {
        let mut temporary_mismatches = 0;
        let mut maximum_read_index = 0;
        let mut mismatch_maximum_read_index = 0;
        let mut mismatch_reference_ns = 0;
        let mut reference_index = 0;

        while reference_index < reference_len && mismatch_maximum_read_index < read_len {
            let reference_base = scratch.raw_reference_by_depth.reference_base(
                reference_sequence,
                genome_index_to_usize(reference_index, "right reference index"),
            );
            let absolute_read_index = read_offset
                .checked_add(mismatch_maximum_read_index)
                .expect("right read index overflow");
            let read_base =
                read_sequence[genome_index_to_usize(absolute_read_index, "right read index")];
            if reference_base != read_base || read_base == 4 {
                if temporary_mismatches == 0 {
                    maximum_read_index = mismatch_maximum_read_index;
                }
                if temporary_mismatches >= max_mismatches {
                    break;
                }
                temporary_mismatches += 1;
                temporary_edits.push_back(Edit::new(
                    EditKind::Mismatch,
                    cxx_u32_from_u64(
                        mismatch_maximum_read_index
                            .checked_add(read_offset_add)
                            .expect("right mismatch edit position overflow"),
                    ),
                    dna_base(reference_base),
                    dna_base(read_base),
                ));
            }
            if reference_base == 4 {
                mismatch_reference_ns += 1;
            }
            reference_index += 1;
            mismatch_maximum_read_index += 1;
        }
        if temporary_mismatches == 0 {
            maximum_read_index = mismatch_maximum_read_index;
        }

        let endpoint = read_offset
            .checked_add(mismatch_maximum_read_index)
            .expect("right aligned endpoint overflow");
        state.record_right_linear(
            genome_index_to_i64(endpoint, "right aligned endpoint"),
            temporary_edits,
            mismatch_reference_ns,
        );
        if mismatch_maximum_read_index == reference_len {
            return mismatch_maximum_read_index;
        }

        const MIN_K: GenomeIndex = 16;
        let mut read_difference = maximum_read_index.saturating_sub(MIN_K);
        if self.graph_policy.enable_codis {
            read_difference = 0;
        }
        let comparison_position = joined_offset
            .checked_add(read_difference)
            .expect("right ALT comparison position overflow");
        let alt_range_first = self.alt_lower_bound(comparison_position);
        if alt_range_first >= self.alt_db.alts.len() {
            return 0;
        }
        let maximum_alt_position = joined_offset
            .checked_add(maximum_read_index)
            .expect("right ALT range overflow");
        let mut alt_range_second = alt_range_first;
        while alt_range_second < self.alt_db.alts.len() {
            let alt = &self.alt_db.alts[alt_range_second];
            if alt.is_splice_site() && alt.pos.into_u64() > alt.len.into_u64() {
                alt_range_second += 1;
                continue;
            }
            if alt.is_deletion() && alt.reversed() == Some(true) {
                alt_range_second += 1;
                continue;
            }
            if alt.pos.into_u64() > maximum_alt_position {
                break;
            }
            alt_range_second += 1;
        }

        if mismatch_maximum_read_index == read_len {
            let further_search = self.alt_db.alts[alt_range_first..alt_range_second]
                .iter()
                .any(|alt| alt.is_splice_site() && alt.pos.into_u64() < alt.len.into_u64());
            if !further_search {
                return mismatch_maximum_read_index;
            }
        }
        if temporary_mismatches > 0 {
            let retained = temporary_edits
                .len()
                .checked_sub(genome_index_to_usize(
                    temporary_mismatches,
                    "right mismatch count",
                ))
                .expect("right temporary mismatch count exceeds edits");
            temporary_edits.truncate(retained);
        }

        let depth_index = genome_index_to_usize(depth, "ALT recursion depth");
        {
            let (previous_list, haplotype_list) = state
                .haplotype_lists
                .clear_current_and_previous(depth_index);
            if self.graph_policy.use_haplotype && !self.alt_db.haplotypes.is_empty() {
                if let Some(previous_list) = previous_list {
                    for cursor in previous_list.iter().copied() {
                        let haplotype_index =
                            genome_index_to_usize(cursor.haplotype_index, "haplotype index");
                        let haplotype = &self.alt_db.haplotypes[haplotype_index];
                        let cursor_index =
                            genome_index_to_usize(cursor.alt_index, "haplotype ALT cursor");
                        if cursor_index < haplotype.alts.len() {
                            let haplotype_alt_id = index_word_to_usize(
                                haplotype.alts[cursor_index],
                                "haplotype ALT index",
                            );
                            let selected_alt_id = temporary_edits
                                .last()
                                .and_then(|edit| edit.alt_id)
                                .expect("right recursive ALT edit has no ALT ID")
                                as usize;
                            if !runtime_alts_same(
                                &self.alt_db.alts[selected_alt_id],
                                &self.alt_db.alts[haplotype_alt_id],
                            ) {
                                continue;
                            }
                        }
                        if cursor_index + 1 >= haplotype.alts.len()
                            && joined_offset > haplotype.right.into_u64()
                        {
                            self.add_haplotypes(
                                joined_offset,
                                haplotype_list,
                                read_len,
                                false,
                                false,
                            );
                        } else {
                            haplotype_list.push_back(HaplotypeCursor {
                                haplotype_index: cursor.haplotype_index,
                                alt_index: cursor.alt_index + 1,
                            });
                        }
                    }
                }
                if haplotype_list.is_empty() {
                    self.add_haplotypes(
                        joined_offset,
                        haplotype_list,
                        read_len,
                        false,
                        depth == 0 && read_offset_add == 0,
                    );
                }
            }
        }

        let original_edit_count = temporary_edits.len();
        for alt_id in alt_range_first..alt_range_second {
            let alt = &self.alt_db.alts[alt_id];
            if alt.is_splice_site() && alt.pos.into_u64() > alt.len.into_u64() {
                continue;
            }
            if alt.is_exon() {
                continue;
            }
            if alt.is_deletion() && alt.reversed() == Some(true) {
                continue;
            }

            let alt_position = alt.pos.into_u64();
            assert!(joined_offset <= alt_position);
            let mut reference_index = alt_position - joined_offset;
            let mut read_index = reference_index;
            if read_index >= read_len {
                continue;
            }
            assert!(read_index <= maximum_read_index);
            let reference_base = scratch.raw_reference_by_depth.reference_base(
                reference_sequence,
                genome_index_to_usize(reference_index, "right ALT reference index"),
            );
            let mut read_base = read_sequence[genome_index_to_usize(
                read_offset
                    .checked_add(read_index)
                    .expect("right ALT read index overflow"),
                "right ALT read index",
            )];

            let rejected_by_haplotype = {
                let haplotype_list = state.haplotype_lists.get(depth_index);
                !haplotype_list.is_empty()
                    && alt.is_snp()
                    && !self.haplotype_supports_alt(haplotype_list, alt_id)
            };
            if rejected_by_haplotype {
                continue;
            }

            let mut compatible = false;
            match alt.alt_type {
                AltType::SnpSingle => {
                    if u64::from(read_base) == alt.seq {
                        temporary_edits.push_back(alt_edit(
                            EditKind::Mismatch,
                            genome_index_to_i64(
                                read_index
                                    .checked_add(read_offset_add)
                                    .expect("right SNP edit position overflow"),
                                "right SNP edit position",
                            ),
                            reference_base,
                            read_base,
                            alt_id,
                        ));
                        read_index += 1;
                        reference_index += 1;
                        compatible = true;
                    }
                }
                AltType::SnpDeletion => {
                    let try_deletion = read_index > 0
                        || (read_index == 0
                            && depth > 0
                            && temporary_edits
                                .last()
                                .is_some_and(|edit| edit.kind != EditKind::ReadGap));
                    if try_deletion {
                        let deletion_len = alt.len.into_u64();
                        if reference_index
                            .checked_add(deletion_len)
                            .is_some_and(|end| end <= reference_len)
                        {
                            for index in 0..deletion_len {
                                let reference_base = scratch.raw_reference_by_depth.reference_base(
                                    reference_sequence,
                                    genome_index_to_usize(
                                        reference_index + index,
                                        "right deletion reference index",
                                    ),
                                );
                                temporary_edits.push_back(alt_edit(
                                    EditKind::ReadGap,
                                    genome_index_to_i64(read_index, "right deletion edit position")
                                        + genome_index_to_i64(
                                            read_offset_add,
                                            "right read offset add",
                                        ),
                                    reference_base,
                                    5,
                                    alt_id,
                                ));
                            }
                            reference_index += deletion_len;
                            compatible = true;
                        } else {
                            let new_reference_len = reference_index
                                .checked_add(deletion_len)
                                .and_then(|value| value.checked_add(10))
                                .expect("right long-deletion reference length overflow");
                            let child_depth = genome_index_to_usize(
                                depth.checked_add(1).expect("ALT depth overflow"),
                                "ALT child depth",
                            );
                            scratch.raw_reference_by_depth.ensure_depth(child_depth);
                            let extended_range = self.load_reference_window_into(
                                &mut scratch.raw_reference_by_depth.values[child_depth],
                                reference_id,
                                reference_offset,
                                new_reference_len,
                            );
                            let extended_reference = ScratchReferenceWindow {
                                depth: child_depth,
                                start: extended_range.start,
                                len: extended_range.len(),
                            };
                            for index in 0..deletion_len {
                                let reference_base = scratch.raw_reference_by_depth.reference_base(
                                    extended_reference,
                                    genome_index_to_usize(
                                        reference_index + index,
                                        "right long-deletion reference index",
                                    ),
                                );
                                temporary_edits.push_back(alt_edit(
                                    EditKind::ReadGap,
                                    genome_index_to_i64(read_index, "right deletion edit position")
                                        + genome_index_to_i64(
                                            read_offset_add,
                                            "right read offset add",
                                        ),
                                    reference_base,
                                    5,
                                    alt_id,
                                ));
                            }
                            reference_index += deletion_len;
                            compatible = true;
                        }
                    }
                }
                AltType::SnpInsertion => {
                    let insertion_len = alt.len.into_u64();
                    if read_index
                        .checked_add(insertion_len)
                        .is_some_and(|end| end <= read_len)
                        && reference_index > 0
                    {
                        let mut same_sequence = true;
                        for index in 0..insertion_len {
                            read_base = read_sequence[genome_index_to_usize(
                                read_offset
                                    .checked_add(read_index)
                                    .and_then(|value| value.checked_add(index))
                                    .expect("right insertion read index overflow"),
                                "right insertion read index",
                            )];
                            let shift = u32::try_from(
                                insertion_len
                                    .checked_sub(index)
                                    .and_then(|value| value.checked_sub(1))
                                    .and_then(|value| value.checked_mul(2))
                                    .expect("right insertion ALT shift underflow"),
                            )
                            .expect("right insertion ALT shift exceeds uint32_t");
                            let snp_base = ((alt.seq >> shift) & 3) as u8;
                            if read_base != snp_base {
                                same_sequence = false;
                                break;
                            }
                            temporary_edits.push_back(alt_edit(
                                EditKind::ReferenceGap,
                                genome_index_to_i64(
                                    read_index
                                        .checked_add(index)
                                        .and_then(|value| value.checked_add(read_offset_add))
                                        .expect("right insertion edit position overflow"),
                                    "right insertion edit position",
                                ),
                                5,
                                read_base,
                                alt_id,
                            ));
                        }
                        if same_sequence {
                            read_index += insertion_len;
                            compatible = true;
                        }
                    }
                }
                AltType::SpliceSite => {
                    let try_splice = read_index > 0
                        || (read_index == 0
                            && depth > 0
                            && temporary_edits
                                .last()
                                .is_some_and(|edit| edit.kind != EditKind::Splice));
                    if try_splice {
                        assert!(read_index < reference_len);
                        let intron_len = alt
                            .len
                            .into_u64()
                            .checked_sub(alt.pos.into_u64())
                            .and_then(|value| value.checked_add(1))
                            .expect("right splice length underflow");
                        temporary_edits.push_back(Edit::splice(
                            cxx_u32_from_u64(
                                read_index
                                    .checked_add(read_offset_add)
                                    .expect("right splice edit position overflow"),
                            ),
                            intron_len as u32,
                            splice_direction(alt),
                            true,
                        ));
                        compatible = true;
                    }
                }
                AltType::None | AltType::Exon => {
                    panic!("unsupported ALT type in right alignWithALTs")
                }
            }

            if compatible {
                state.num_alts_tried = state.num_alts_tried.wrapping_add(1);
                if read_index == read_len {
                    let endpoint = read_offset
                        .checked_add(read_index)
                        .expect("right ALT endpoint overflow");
                    state.record_right_alt(
                        genome_index_to_i64(endpoint, "right ALT endpoint"),
                        temporary_edits,
                    );
                    return read_index;
                }

                let mut next_joined_offset = match alt.alt_type {
                    AltType::SnpSingle => alt
                        .pos
                        .into_u64()
                        .checked_add(1)
                        .expect("right SNP joined offset overflow"),
                    AltType::SnpDeletion => alt
                        .pos
                        .into_u64()
                        .checked_add(alt.len.into_u64())
                        .expect("right deletion joined offset overflow"),
                    AltType::SnpInsertion => alt.pos.into_u64(),
                    AltType::SpliceSite => alt
                        .len
                        .into_u64()
                        .checked_add(1)
                        .expect("right splice joined offset overflow"),
                    AltType::None | AltType::Exon => unreachable!(),
                };
                let mut next_reference_offset = reference_offset
                    .checked_add(genome_index_to_i64(
                        reference_index,
                        "right reference index",
                    ))
                    .expect("right next reference offset overflow");
                let next_read_offset = read_offset
                    .checked_add(read_index)
                    .expect("right next read offset overflow");
                let next_read_len = read_len - read_index;
                let mut next_reference_len = reference_len.saturating_sub(reference_index);
                let mut next_reference_sequence = (reference_index <= reference_len).then(|| {
                    reference_sequence.suffix(genome_index_to_usize(
                        reference_index,
                        "right next reference index",
                    ))
                });

                if alt.is_deletion() && reference_len <= reference_index {
                    next_reference_len = 0;
                } else if alt.is_splice_site() {
                    let intron_len = alt
                        .len
                        .into_u64()
                        .checked_sub(alt.pos.into_u64())
                        .and_then(|value| value.checked_add(1))
                        .expect("right splice length underflow");
                    next_joined_offset = alt
                        .len
                        .into_u64()
                        .checked_add(1)
                        .expect("right splice joined offset overflow");
                    next_reference_offset = next_reference_offset
                        .checked_add(genome_index_to_i64(intron_len, "right splice length"))
                        .expect("right splice reference offset overflow");
                    next_reference_sequence = None;
                }
                if next_reference_len < next_read_len {
                    next_reference_len = next_read_len
                        .checked_add(10)
                        .expect("right next reference length overflow");
                    next_reference_sequence = None;
                }

                let aligned_len = self.align_with_alts_recur(
                    scratch,
                    next_joined_offset,
                    read_sequence,
                    read_offset_add
                        .checked_add(read_index)
                        .expect("right recursive edit offset overflow"),
                    next_read_offset,
                    next_read_len,
                    reference_id,
                    next_reference_offset,
                    next_reference_len,
                    ExtensionDirection::Right,
                    temporary_edits,
                    state,
                    next_reference_sequence,
                    max_mismatches,
                    depth + 1,
                    alt.alt_type,
                );
                if aligned_len > 0 {
                    assert!(
                        read_offset
                            .checked_add(read_index)
                            .and_then(|value| value.checked_add(aligned_len))
                            .is_some_and(|value| {
                                genome_index_to_i64(value, "right recursive endpoint")
                                    <= state.best_read_offset
                            })
                    );
                    let search_further = if alt.is_splice_site() {
                        self.alt_db.alts[alt_id + 1..alt_range_second]
                            .iter()
                            .any(|candidate| {
                                candidate.is_splice_site()
                                    && candidate.pos.into_u64() < candidate.len.into_u64()
                            })
                    } else {
                        false
                    };
                    if !search_further
                        && read_index
                            .checked_add(aligned_len)
                            .is_some_and(|value| value == read_len)
                    {
                        return read_index + aligned_len;
                    }
                }
            }

            assert!(original_edit_count <= temporary_edits.len());
            temporary_edits.truncate(original_edit_count);
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn align_with_alts_recur(
        &self,
        scratch: &mut RuntimeAltScratch,
        joined_offset: GenomeIndex,
        read_sequence: &[u8],
        read_offset_add: GenomeIndex,
        read_offset: GenomeIndex,
        read_len: GenomeIndex,
        reference_id: GenomeIndex,
        reference_offset: i64,
        mut reference_len: GenomeIndex,
        direction: ExtensionDirection,
        temporary_edits: &mut CppEList128<Edit>,
        state: &mut RuntimeAltAlignmentState<'_>,
        reference_sequence: Option<ScratchReferenceWindow>,
        max_mismatches: GenomeIndex,
        depth: GenomeIndex,
        previous_alt_type: AltType,
    ) -> GenomeIndex {
        let max_alts_at_depth = (self.graph_policy.max_alts_tried as u128) + (depth as u128);
        if (state.num_alts_tried as u128) > max_alts_at_depth {
            return 0;
        }
        assert!(read_len > 0);
        assert!(reference_len > 0);

        let depth_index = genome_index_to_usize(depth, "ALT recursion depth");
        state.ensure_haplotype_depth(depth_index);
        scratch.raw_reference_by_depth.ensure_depth(depth_index);
        if reference_offset < 0 {
            // C++ compares int rfoff with size_t contig_len. Negative values
            // are promoted to size_t and satisfy rfoff >= contig_len.
            return 0;
        }

        let contig_len = self.reference.approximate_len(reference_id);
        let reference_offset =
            u64::try_from(reference_offset).expect("nonnegative reference offset");
        if reference_offset >= contig_len {
            return 0;
        }
        if reference_offset
            .checked_add(reference_len)
            .is_none_or(|end| end > contig_len)
        {
            reference_len = contig_len - reference_offset;
        }
        if reference_len == 0 {
            return 0;
        }

        let requested_reference_len = genome_index_to_usize(reference_len, "reference length");
        let reference_sequence = match reference_sequence {
            Some(sequence) => sequence.prefix(requested_reference_len),
            None => {
                let range = self.load_reference_window_into(
                    &mut scratch.raw_reference_by_depth.values[depth_index],
                    reference_id,
                    genome_index_to_i64(reference_offset, "reference offset"),
                    reference_len,
                );
                ScratchReferenceWindow {
                    depth: depth_index,
                    start: range.start,
                    len: range.len(),
                }
            }
        };

        match direction {
            ExtensionDirection::Left => self.align_left_with_alts(
                scratch,
                joined_offset,
                read_sequence,
                read_offset_add,
                read_offset,
                read_len,
                reference_id,
                genome_index_to_i64(reference_offset, "reference offset"),
                reference_len,
                temporary_edits,
                state,
                reference_sequence,
                max_mismatches,
                depth,
                previous_alt_type,
            ),
            ExtensionDirection::Right => self.align_right_with_alts(
                scratch,
                joined_offset,
                read_sequence,
                read_offset_add,
                read_offset,
                read_len,
                reference_id,
                genome_index_to_i64(reference_offset, "reference offset"),
                reference_len,
                temporary_edits,
                state,
                reference_sequence,
                max_mismatches,
                depth,
            ),
        }
    }

    fn load_reference_window_into(
        &self,
        result: &mut CppSStringExpandable,
        reference_id: GenomeIndex,
        reference_offset: i64,
        reference_len: GenomeIndex,
    ) -> std::ops::Range<usize> {
        let len = genome_index_to_usize(reference_len, "reference window length");
        let raw_len = len
            .checked_add(32)
            .expect("C++ ALT reference buffer length overflow");
        result.resize_and_fill(raw_len, 4);

        let request_start = if reference_offset > 0 {
            u64::try_from(reference_offset).expect("positive ALT reference offset")
        } else {
            0
        };
        let request_len = if reference_offset > 0 {
            reference_len
        } else {
            reference_len
                .checked_sub(reference_offset.unsigned_abs())
                .expect("C++ ALT reference request length underflow")
        };
        let request_len = genome_index_to_usize(request_len, "ALT reference request length");
        let returned_offset = self.reference.stretch_cushioned_into_at(
            reference_id,
            request_start,
            request_len,
            &mut result.values,
            16,
        );
        assert!(
            returned_offset < 16,
            "reference stretch returned an invalid C++ ALT offset"
        );

        let visible_start_signed = i64::try_from(16 + returned_offset)
            .expect("C++ ALT visible origin exceeds i64")
            .checked_add(reference_offset.min(0))
            .expect("C++ ALT visible origin overflow");
        let visible_start = usize::try_from(visible_start_signed)
            .expect("C++ ALT visible origin precedes retained buffer");
        let visible_end = visible_start
            .checked_add(len)
            .expect("C++ ALT visible reference range overflow");
        assert!(
            visible_end <= raw_len,
            "C++ ALT visible reference range exceeds retained buffer"
        );
        debug_assert_eq!(result.values.len(), raw_len);
        debug_assert!(
            result.values[visible_start..visible_end]
                .iter()
                .all(|base| *base <= 4)
        );
        visible_start..visible_end
    }

    fn alt_lower_bound(&self, position: GenomeIndex) -> usize {
        let position = I::from_u64(position).expect("ALT position exceeds index width");
        let comparison = RuntimeAlt {
            pos: position,
            alt_type: AltType::None,
            len: I::from_u64(0).expect("zero fits index width"),
            seq: 0,
        };
        self.alt_db
            .alts
            .partition_point(|alt| cpp_runtime_alt_cmp(alt, &comparison) == Ordering::Less)
    }

    fn haplotype_lower_bound(&self, position: GenomeIndex) -> usize {
        self.alt_db.haplotypes.partition_point(|haplotype| {
            haplotype.left.into_u64() < position
                || (haplotype.left.into_u64() == position && haplotype.right.into_u64() < position)
        })
    }

    fn add_haplotypes(
        &self,
        position: GenomeIndex,
        haplotype_list: &mut CppEList128<HaplotypeCursor>,
        read_len: GenomeIndex,
        left_extension: bool,
        initial: bool,
    ) {
        let lower_bound = self.haplotype_lower_bound(position);
        if lower_bound >= self.alt_db.haplotypes.len() {
            return;
        }

        if left_extension {
            let mut index = lower_bound as i64;
            while index >= 0 {
                let haplotype_index = usize::try_from(index).expect("nonnegative haplotype index");
                let haplotype = &self.alt_db.haplotypes[haplotype_index];
                let right = haplotype.right.into_u64();
                if !initial && right >= position {
                    index -= 1;
                    continue;
                }

                let max_right = self.alt_db.haplotype_maxrights[haplotype_index].into_u64();
                assert!(max_right >= right);
                let last_reachable = max_right
                    .checked_add(read_len)
                    .and_then(|value| value.checked_sub(1))
                    .expect("left haplotype reach overflow");
                if last_reachable < position {
                    break;
                }
                if haplotype.alts.is_empty()
                    || haplotype_list
                        .iter()
                        .any(|cursor| cursor.haplotype_index == haplotype_index as GenomeIndex)
                {
                    index -= 1;
                    continue;
                }

                let alt_index = if right < position {
                    haplotype.alts.len() - 1
                } else {
                    assert!(initial);
                    let mut selected = haplotype.alts.len();
                    for candidate in (0..haplotype.alts.len()).rev() {
                        selected = candidate;
                        let alt_id =
                            index_word_to_usize(haplotype.alts[candidate], "haplotype ALT index");
                        let alt = &self.alt_db.alts[alt_id];
                        assert!(alt.is_snp());
                        if position > alt.pos.into_u64() {
                            break;
                        }
                    }
                    if selected == haplotype.alts.len() {
                        index -= 1;
                        continue;
                    }
                    selected
                };
                haplotype_list.push_back(HaplotypeCursor {
                    haplotype_index: haplotype_index as GenomeIndex,
                    alt_index: alt_index as GenomeIndex,
                });
                index -= 1;
            }
        } else {
            if initial {
                let mut index = lower_bound as i64;
                while index >= 0 {
                    let haplotype_index =
                        usize::try_from(index).expect("nonnegative haplotype index");
                    let haplotype = &self.alt_db.haplotypes[haplotype_index];
                    let right = haplotype.right.into_u64();
                    let left = haplotype.left.into_u64();
                    let max_right = self.alt_db.haplotype_maxrights[haplotype_index].into_u64();
                    assert!(max_right >= right);
                    if max_right < position {
                        break;
                    }
                    if right < position
                        || left > position
                        || haplotype.alts.is_empty()
                        || haplotype_list
                            .iter()
                            .any(|cursor| cursor.haplotype_index == haplotype_index as GenomeIndex)
                    {
                        index -= 1;
                        continue;
                    }

                    let mut selected = haplotype.alts.len();
                    for candidate in 0..haplotype.alts.len() {
                        selected = candidate;
                        let alt_id =
                            index_word_to_usize(haplotype.alts[candidate], "haplotype ALT index");
                        let alt = &self.alt_db.alts[alt_id];
                        assert!(alt.is_snp());
                        if position <= alt.pos.into_u64() {
                            break;
                        }
                    }
                    if selected != haplotype.alts.len() {
                        haplotype_list.push_back(HaplotypeCursor {
                            haplotype_index: haplotype_index as GenomeIndex,
                            alt_index: selected as GenomeIndex,
                        });
                    }
                    index -= 1;
                }
            }

            for haplotype_index in lower_bound..self.alt_db.haplotypes.len() {
                let haplotype = &self.alt_db.haplotypes[haplotype_index];
                let left = haplotype.left.into_u64();
                if left < position {
                    continue;
                }
                if left
                    >= position
                        .checked_add(read_len)
                        .expect("right haplotype reach overflow")
                {
                    break;
                }
                if haplotype.alts.is_empty()
                    || haplotype_list
                        .iter()
                        .any(|cursor| cursor.haplotype_index == haplotype_index as GenomeIndex)
                {
                    continue;
                }
                haplotype_list.push_back(HaplotypeCursor {
                    haplotype_index: haplotype_index as GenomeIndex,
                    alt_index: 0,
                });
            }
        }
    }

    fn haplotype_supports_alt(&self, haplotype_list: &[HaplotypeCursor], alt_id: usize) -> bool {
        haplotype_list.iter().any(|cursor| {
            let haplotype = &self.alt_db.haplotypes
                [genome_index_to_usize(cursor.haplotype_index, "haplotype index")];
            let cursor_index = genome_index_to_usize(cursor.alt_index, "haplotype ALT cursor");
            if cursor_index >= haplotype.alts.len() {
                return false;
            }
            let haplotype_alt_id =
                index_word_to_usize(haplotype.alts[cursor_index], "haplotype ALT index");
            runtime_alts_same(
                &self.alt_db.alts[alt_id],
                &self.alt_db.alts[haplotype_alt_id],
            )
        })
    }
}

impl<I, R> AltExtensionEngine for RuntimeAltExtensionEngine<'_, '_, I, R>
where
    I: IndexWord,
    R: GenomeReference + ?Sized,
{
    fn alt_extension_context(&self) -> Option<AltExtensionContext> {
        Some(AltExtensionContext::new(
            &self.alt_db.alts,
            self.graph_policy,
        ))
    }

    fn visit_candidate_edits(&self, visitor: &mut dyn FnMut(&[Edit])) {
        self.scratch.as_ref().candidate_edits.visit(visitor);
    }

    fn align_with_alts(&mut self, request: AltExtensionRequest<'_>) -> AltExtensionResult {
        let context = RuntimeAltContext {
            alt_db: self.alt_db,
            reference: self.reference,
            graph_policy: self.graph_policy,
        };
        let scratch = self.scratch.as_mut();
        let AltExtensionRequest {
            joined_offset,
            sequence,
            base_read_offset,
            read_offset,
            read_len,
            reference_id,
            reference_offset,
            reference_len,
            direction,
            edits,
            haplotype_cursors: _,
            collect_candidate_edits,
            max_mismatches,
        } = request;

        assert!(read_len > 0);
        assert!(reference_len > 0);
        match direction {
            ExtensionDirection::Left => {
                assert!(read_offset < sequence.len() as GenomeIndex);
                assert!(read_len <= sequence.len() as GenomeIndex);
            }
            ExtensionDirection::Right => assert!(
                read_offset
                    .checked_add(read_len)
                    .is_some_and(|end| end <= sequence.len() as GenomeIndex)
            ),
        }
        assert!(base_read_offset <= read_offset);

        let initial_edit_count = edits.len();
        let mut temporary_edits = std::mem::take(&mut scratch.temporary_edits);
        temporary_edits.assign_from_slice(edits);
        let candidate_edits = std::mem::take(&mut scratch.candidate_edits);
        let haplotype_lists = std::mem::take(&mut scratch.haplotype_lists);
        let read_offset_add = read_offset - base_read_offset;
        let (best_read_offset, reference_ns, candidate_edits, haplotype_lists) = {
            let mut state = RuntimeAltAlignmentState::new(
                genome_index_to_i64(read_offset, "read offset"),
                edits,
                collect_candidate_edits,
                candidate_edits,
                haplotype_lists,
            );

            context.align_with_alts_recur(
                scratch,
                joined_offset,
                sequence,
                read_offset_add,
                read_offset,
                read_len,
                reference_id,
                reference_offset,
                reference_len,
                direction,
                &mut temporary_edits,
                &mut state,
                None,
                max_mismatches,
                0,
                AltType::None,
            );

            let RuntimeAltAlignmentState {
                best_read_offset,
                output_edits: _,
                candidate_edits,
                collect_candidates: _,
                reference_ns,
                haplotype_lists,
                num_alts_tried: _,
            } = state;
            (
                best_read_offset,
                reference_ns,
                candidate_edits,
                haplotype_lists,
            )
        };
        scratch.temporary_edits = temporary_edits;
        scratch.candidate_edits = candidate_edits;
        scratch.haplotype_lists = haplotype_lists;

        let read_offset_i64 = genome_index_to_i64(read_offset, "read offset");
        let mut extension_len = match direction {
            ExtensionDirection::Left => {
                assert!(best_read_offset >= -1);
                assert!(best_read_offset <= read_offset_i64);
                u64::try_from(read_offset_i64 - best_read_offset)
                    .expect("left ALT extension length is negative")
            }
            ExtensionDirection::Right => {
                let read_end = read_offset
                    .checked_add(read_len)
                    .expect("right ALT read end overflow");
                assert!(best_read_offset >= read_offset_i64);
                assert!(best_read_offset <= genome_index_to_i64(read_end, "read end"));
                u64::try_from(best_read_offset - read_offset_i64)
                    .expect("right ALT extension length is negative")
            }
        };

        if extension_len > 0 && !edits.is_empty() {
            let first = edits[0];
            if GenomeIndex::from(first.pos)
                .checked_add(extension_len)
                .is_some_and(|position| {
                    position
                        == base_read_offset
                            .checked_add(1)
                            .expect("base read offset overflow")
                })
            {
                if matches!(
                    first.kind,
                    EditKind::ReadGap | EditKind::ReferenceGap | EditKind::Splice
                ) || (first.kind == EditKind::Mismatch && first.chr == b'N')
                {
                    extension_len = 0;
                }
            }

            let last = *edits.last().expect("nonempty edit list");
            let last_extension_position = read_offset
                .checked_sub(base_read_offset)
                .and_then(|offset| offset.checked_add(extension_len))
                .and_then(|offset| offset.checked_sub(1));
            if extension_len > 0
                && last_extension_position == Some(GenomeIndex::from(last.pos))
                && matches!(last.kind, EditKind::ReadGap | EditKind::ReferenceGap)
            {
                extension_len = 0;
            }

            if extension_len == 0 && edits.len() > initial_edit_count {
                let added = edits.len() - initial_edit_count;
                match direction {
                    ExtensionDirection::Left => {
                        edits.drain(..added);
                    }
                    ExtensionDirection::Right => edits.truncate(initial_edit_count),
                }
            }
        }

        AltExtensionResult {
            aligned_len: extension_len,
            reference_ns,
        }
    }
}

/// The two GFM constructor switches that affect ALT post-load conversion.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RuntimeAltLoadPolicy {
    pub load_splice_sites: bool,
    pub use_haplotype: bool,
}

impl RuntimeAltLoadPolicy {
    pub const fn new(load_splice_sites: bool, use_haplotype: bool) -> Self {
        Self {
            load_splice_sites,
            use_haplotype,
        }
    }
}

impl Default for RuntimeAltLoadPolicy {
    fn default() -> Self {
        Self::new(true, false)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeAltError {
    AltNameCountMismatch {
        alts: usize,
        altnames: usize,
    },
    InvalidHaplotypeRange {
        haplotype: usize,
        left: u64,
        right: u64,
    },
    HaplotypeAltIndexOutOfRange {
        haplotype: usize,
        haplotype_alt: usize,
        raw_alt_id: u64,
        raw_alt_count: usize,
    },
    HaplotypeReferencesFilteredSplice {
        haplotype: usize,
        haplotype_alt: usize,
        raw_alt_id: u64,
    },
    ReverseDeletionPositionOutOfRange {
        raw_alt_id: usize,
        pos: u64,
        len: u64,
        width: usize,
    },
    RuntimeAltIndexOutOfRange {
        index: usize,
        width: usize,
    },
}

impl fmt::Display for RuntimeAltError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AltNameCountMismatch { alts, altnames } => write!(
                f,
                "raw ALT count {alts} does not match raw ALT-name count {altnames}"
            ),
            Self::InvalidHaplotypeRange {
                haplotype,
                left,
                right,
            } => write!(
                f,
                "raw haplotype {haplotype} has left {left} greater than right {right}"
            ),
            Self::HaplotypeAltIndexOutOfRange {
                haplotype,
                haplotype_alt,
                raw_alt_id,
                raw_alt_count,
            } => write!(
                f,
                "raw haplotype {haplotype} ALT {haplotype_alt} references raw ALT ID {raw_alt_id}, but only {raw_alt_count} raw ALTs exist"
            ),
            Self::HaplotypeReferencesFilteredSplice {
                haplotype,
                haplotype_alt,
                raw_alt_id,
            } => write!(
                f,
                "raw haplotype {haplotype} ALT {haplotype_alt} references splice-site ALT ID {raw_alt_id}, which the load policy filtered out"
            ),
            Self::ReverseDeletionPositionOutOfRange {
                raw_alt_id,
                pos,
                len,
                width,
            } => write!(
                f,
                "raw deletion ALT {raw_alt_id} end position pos({pos}) + len({len}) - 1 does not fit the {width}-byte index width"
            ),
            Self::RuntimeAltIndexOutOfRange { index, width } => write!(
                f,
                "runtime ALT index {index} does not fit the {width}-byte index width"
            ),
        }
    }
}

impl Error for RuntimeAltError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AltCodecError {
    Truncated {
        file: AltFile,
        field: &'static str,
        offset: usize,
        needed: usize,
        remaining: usize,
    },
    InvalidEndianMarker {
        file: AltFile,
        marker: [u8; 4],
    },
    EndianMarkerMismatch {
        seven: Endian,
        eight: Endian,
    },
    AltNameHeaderCountMismatch {
        alts: u64,
        altnames: u64,
    },
    AltNameTokenCountMismatch {
        expected: u64,
        actual: u64,
    },
    UnsupportedAltType {
        value: u32,
    },
    InvalidAltType {
        value: u32,
    },
    InvalidHaplotypeRange {
        haplotype: u64,
        left: u64,
        right: u64,
    },
    CountOutOfRange {
        field: &'static str,
        value: u64,
        width: usize,
    },
}

impl fmt::Display for AltCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated {
                file,
                field,
                offset,
                needed,
                remaining,
            } => write!(
                f,
                "truncated {file} {field} at byte {offset}: need {needed} bytes, have {remaining}"
            ),
            Self::InvalidEndianMarker { file, marker } => {
                write!(f, "invalid {file} endian marker {marker:02x?}")
            }
            Self::EndianMarkerMismatch { seven, eight } => write!(
                f,
                ".7/.8 endian marker mismatch: .7 is {seven:?}, .8 is {eight:?}"
            ),
            Self::AltNameHeaderCountMismatch { alts, altnames } => write!(
                f,
                ".7 ALT count {alts} does not match .8 ALT-name count {altnames}"
            ),
            Self::AltNameTokenCountMismatch { expected, actual } => write!(
                f,
                ".8 contains {actual} whitespace-delimited ALT names; expected {expected}"
            ),
            Self::UnsupportedAltType { value } => write!(
                f,
                "ALT type {value} (ALT_SNP_ALT) is explicitly unsupported by HISAT2"
            ),
            Self::InvalidAltType { value } => write!(f, "invalid ALT type {value}; expected 0..=6"),
            Self::InvalidHaplotypeRange {
                haplotype,
                left,
                right,
            } => write!(
                f,
                "haplotype {haplotype} has left {left} greater than right {right}"
            ),
            Self::CountOutOfRange {
                field,
                value,
                width,
            } => write!(
                f,
                "{field} value {value} does not fit the {width}-byte index width"
            ),
        }
    }
}

impl Error for AltCodecError {}

struct RuntimeAltEntry<I> {
    alt: RuntimeAlt<I>,
    name: Vec<u8>,
    /// C++ `buf[i].second`: compact original index, then append index.
    source_order: usize,
    raw_alt_id: usize,
}

/// Convert raw decoded ALT data into the in-memory layout built by `GFM`.
///
/// This covers the ALT/haplotype portions of `gfm.h:715-797` and
/// `gfm.h:868-921`. It intentionally does not read files or repeat-index data.
pub fn build_runtime_alt_db<I: IndexWord>(
    raw: RawAltDb<I>,
    policy: RuntimeAltLoadPolicy,
) -> Result<RuntimeAltDb<I>, RuntimeAltError> {
    let AltDb {
        alts: raw_alts,
        altnames: raw_altnames,
        haplotypes: raw_haplotypes,
    } = raw;

    if raw_alts.len() != raw_altnames.len() {
        return Err(RuntimeAltError::AltNameCountMismatch {
            alts: raw_alts.len(),
            altnames: raw_altnames.len(),
        });
    }
    if let Some(haplotypes) = &raw_haplotypes {
        validate_raw_haplotypes(haplotypes, raw_alts.len())?;
    }

    let raw_alt_count = raw_alts.len();
    let mut raw_to_original = vec![None; raw_alt_count];
    let mut entries = Vec::with_capacity(raw_alt_count);
    let mut has_snps = false;
    let mut has_splice_sites = false;
    let mut has_exons = false;

    for (raw_alt_id, (raw_alt, name)) in raw_alts
        .into_iter()
        .zip(raw_altnames.into_iter())
        .enumerate()
    {
        if !policy.load_splice_sites && raw_alt.is_splice_site() {
            continue;
        }

        let alt = RuntimeAlt {
            pos: raw_alt.pos,
            alt_type: raw_alt.alt_type,
            len: raw_alt.len,
            seq: raw_alt.seq,
        };
        has_snps |= alt.is_snp();
        has_splice_sites |= alt.is_splice_site();
        has_exons |= alt.is_exon();

        let source_order = entries.len();
        raw_to_original[raw_alt_id] = Some(source_order);
        entries.push(RuntimeAltEntry {
            alt,
            name,
            source_order,
            raw_alt_id,
        });
    }

    let original_alt_count = entries.len();
    for original_alt_id in 0..original_alt_count {
        let alt = entries[original_alt_id].alt;
        let raw_alt_id = entries[original_alt_id].raw_alt_id;
        if alt.is_splice_site() {
            entries.push(RuntimeAltEntry {
                alt: RuntimeAlt {
                    pos: alt.len,
                    len: alt.pos,
                    ..alt
                },
                name: b"ssr".to_vec(),
                source_order: entries.len(),
                raw_alt_id,
            });
        } else if alt.is_deletion() {
            let mut reverse = alt;
            reverse.pos = reverse_deletion_position::<I>(raw_alt_id, alt.pos, alt.len)?;
            set_cpp_union_bool(&mut reverse.seq, 0, true);
            let name = entries[original_alt_id].name.clone();
            entries.push(RuntimeAltEntry {
                alt: reverse,
                name,
                source_order: entries.len(),
                raw_alt_id,
            });
        }
    }

    let mut original_to_runtime: Vec<usize> = (0..original_alt_count).collect();
    if entries.len() > 1 && entries.len() > original_alt_count {
        entries.sort_unstable_by(|left, right| {
            cpp_runtime_alt_cmp(&left.alt, &right.alt)
                .then_with(|| left.source_order.cmp(&right.source_order))
        });
        for (runtime_alt_id, entry) in entries.iter().enumerate() {
            if entry.source_order < original_alt_count {
                original_to_runtime[entry.source_order] = runtime_alt_id;
            }
        }
    }

    let (haplotypes, haplotype_maxrights) = if policy.use_haplotype {
        let raw_haplotypes = raw_haplotypes.unwrap_or_default();
        build_runtime_haplotypes(raw_haplotypes, &raw_to_original, &original_to_runtime)?
    } else {
        (Vec::new(), Vec::new())
    };

    let mut alts = Vec::with_capacity(entries.len());
    let mut altnames = Vec::with_capacity(entries.len());
    for entry in entries {
        alts.push(entry.alt);
        altnames.push(entry.name);
    }

    Ok(RuntimeAltDb {
        alts,
        altnames,
        haplotypes,
        haplotype_maxrights,
        has_snps,
        has_splice_sites,
        has_exons,
    })
}

fn validate_raw_haplotypes<I: IndexWord>(
    haplotypes: &[RawHaplotype<I>],
    raw_alt_count: usize,
) -> Result<(), RuntimeAltError> {
    for (haplotype, value) in haplotypes.iter().enumerate() {
        let left = value.left.into_u64();
        let right = value.right.into_u64();
        if left > right {
            return Err(RuntimeAltError::InvalidHaplotypeRange {
                haplotype,
                left,
                right,
            });
        }
        for (haplotype_alt, raw_alt_id) in value.alts.iter().enumerate() {
            let raw_alt_id = raw_alt_id.into_u64();
            let in_range = usize::try_from(raw_alt_id)
                .ok()
                .is_some_and(|raw_alt_id| raw_alt_id < raw_alt_count);
            if !in_range {
                return Err(RuntimeAltError::HaplotypeAltIndexOutOfRange {
                    haplotype,
                    haplotype_alt,
                    raw_alt_id,
                    raw_alt_count,
                });
            }
        }
    }
    Ok(())
}

fn build_runtime_haplotypes<I: IndexWord>(
    raw_haplotypes: Vec<RawHaplotype<I>>,
    raw_to_original: &[Option<usize>],
    original_to_runtime: &[usize],
) -> Result<(Vec<RuntimeHaplotype<I>>, Vec<I>), RuntimeAltError> {
    let mut haplotypes = Vec::with_capacity(raw_haplotypes.len());
    let mut haplotype_maxrights = Vec::with_capacity(raw_haplotypes.len());
    let mut max_right: Option<I> = None;

    for (haplotype, raw) in raw_haplotypes.into_iter().enumerate() {
        let mut alts = Vec::with_capacity(raw.alts.len());
        for (haplotype_alt, raw_alt_id) in raw.alts.into_iter().enumerate() {
            let raw_alt_id_u64 = raw_alt_id.into_u64();
            let raw_alt_id = usize::try_from(raw_alt_id_u64).map_err(|_| {
                RuntimeAltError::HaplotypeAltIndexOutOfRange {
                    haplotype,
                    haplotype_alt,
                    raw_alt_id: raw_alt_id_u64,
                    raw_alt_count: raw_to_original.len(),
                }
            })?;
            let original_alt_id = raw_to_original[raw_alt_id].ok_or(
                RuntimeAltError::HaplotypeReferencesFilteredSplice {
                    haplotype,
                    haplotype_alt,
                    raw_alt_id: raw_alt_id_u64,
                },
            )?;
            let runtime_alt_id = original_to_runtime[original_alt_id];
            let runtime_alt_id = I::from_u64(runtime_alt_id as u64).ok_or(
                RuntimeAltError::RuntimeAltIndexOutOfRange {
                    index: runtime_alt_id,
                    width: I::WIDTH,
                },
            )?;
            alts.push(runtime_alt_id);
        }

        max_right = Some(match max_right {
            Some(previous) if previous.into_u64() >= raw.right.into_u64() => previous,
            _ => raw.right,
        });
        haplotype_maxrights.push(max_right.expect("the current right initialized the prefix"));
        haplotypes.push(RuntimeHaplotype {
            left: raw.left,
            right: raw.right,
            alts,
        });
    }

    Ok((haplotypes, haplotype_maxrights))
}

fn reverse_deletion_position<I: IndexWord>(
    raw_alt_id: usize,
    pos: I,
    len: I,
) -> Result<I, RuntimeAltError> {
    let pos = pos.into_u64();
    let len = len.into_u64();
    let reverse_pos = (len > 0)
        .then(|| pos.checked_add(len).and_then(|end| end.checked_sub(1)))
        .flatten()
        .and_then(I::from_u64)
        .ok_or(RuntimeAltError::ReverseDeletionPositionOutOfRange {
            raw_alt_id,
            pos,
            len,
            width: I::WIDTH,
        })?;
    Ok(reverse_pos)
}

fn cpp_runtime_alt_cmp<I: IndexWord>(left: &RuntimeAlt<I>, right: &RuntimeAlt<I>) -> Ordering {
    left.pos
        .into_u64()
        .cmp(&right.pos.into_u64())
        .then_with(|| cpp_alt_type_cmp(left.alt_type, right.alt_type))
        .then_with(|| left.len.into_u64().cmp(&right.len.into_u64()))
        .then_with(|| left.seq.cmp(&right.seq))
}

fn cpp_alt_type_cmp(left: AltType, right: AltType) -> Ordering {
    if left == right {
        Ordering::Equal
    } else if left == AltType::None || right == AltType::None {
        if left == AltType::None {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    } else if left == AltType::SnpInsertion {
        Ordering::Less
    } else if right == AltType::SnpInsertion {
        Ordering::Greater
    } else {
        left.raw().cmp(&right.raw())
    }
}

fn genome_index_to_i64(value: GenomeIndex, field: &str) -> i64 {
    i64::try_from(value).unwrap_or_else(|_| panic!("{field} exceeds C++ signed range"))
}

fn genome_index_to_usize(value: GenomeIndex, field: &str) -> usize {
    usize::try_from(value).unwrap_or_else(|_| panic!("{field} exceeds addressable memory"))
}

fn nonnegative_i64_to_usize(value: i64, field: &str) -> usize {
    usize::try_from(value).unwrap_or_else(|_| panic!("{field} is negative or too large"))
}

fn index_word_to_usize<I: IndexWord>(value: I, field: &str) -> usize {
    usize::try_from(value.into_u64())
        .unwrap_or_else(|_| panic!("{field} exceeds addressable memory"))
}

fn cxx_u32_from_i64(value: i64) -> u32 {
    value as u32
}

fn cxx_int_sub_index_value<I: IndexWord>(left: i32, right: u64) -> i32 {
    match I::WIDTH {
        2 => left.wrapping_sub(right as i32),
        4 => (left as u32).wrapping_sub(right as u32) as i32,
        8 => (i64::from(left) as u64).wrapping_sub(right) as i32,
        _ => unreachable!("sealed C++ index word width"),
    }
}

fn cxx_u32_from_u64(value: u64) -> u32 {
    value as u32
}

fn dna_base(code: u8) -> u8 {
    match code {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        4 => b'N',
        5 => b'-',
        _ => panic!("invalid C++ DNA code {code}"),
    }
}

fn alt_edit(
    kind: EditKind,
    position: i64,
    reference_base: u8,
    read_base: u8,
    alt_id: usize,
) -> Edit {
    Edit::new(
        kind,
        cxx_u32_from_i64(position),
        dna_base(reference_base),
        dna_base(read_base),
    )
    .with_alt_id(Some(alt_id as u32))
}

fn splice_direction<I>(alt: &RuntimeAlt<I>) -> SpliceDirection {
    if alt.fw().expect("splice ALT has no strand flag") {
        SpliceDirection::Forward
    } else {
        SpliceDirection::Reverse
    }
}

fn runtime_alts_same<I: IndexWord>(left: &RuntimeAlt<I>, right: &RuntimeAlt<I>) -> bool {
    if left.alt_type != right.alt_type {
        return false;
    }
    match left.alt_type {
        AltType::SnpSingle => left.pos.into_u64() == right.pos.into_u64() && left.seq == right.seq,
        AltType::SnpDeletion | AltType::SnpInsertion | AltType::SpliceSite => {
            if left.is_insertion() && left.seq != right.seq {
                return false;
            }
            let left_reversed = cpp_union_bool(left.seq, 0);
            let right_reversed = cpp_union_bool(right.seq, 0);
            if left_reversed == right_reversed {
                left.pos.into_u64() == right.pos.into_u64()
                    && left.len.into_u64() == right.len.into_u64()
            } else if left_reversed {
                left.pos
                    .into_u64()
                    .checked_sub(left.len.into_u64())
                    .and_then(|value| value.checked_add(1))
                    == Some(right.pos.into_u64())
                    && left.len.into_u64() == right.len.into_u64()
            } else {
                right
                    .pos
                    .into_u64()
                    .checked_sub(right.len.into_u64())
                    .and_then(|value| value.checked_add(1))
                    == Some(left.pos.into_u64())
                    && left.len.into_u64() == right.len.into_u64()
            }
        }
        AltType::None | AltType::Exon => {
            panic!("C++ ALT::isSame is undefined for this ALT type")
        }
    }
}

fn cpp_union_bool(seq: u64, byte: usize) -> bool {
    seq.to_ne_bytes()[byte] != 0
}

fn set_cpp_union_bool(seq: &mut u64, byte: usize, value: bool) {
    let mut bytes = seq.to_ne_bytes();
    bytes[byte] = u8::from(value);
    *seq = u64::from_ne_bytes(bytes);
}

/// Decode the ALT section and discard only the codec metadata.
pub fn decode_alt_db<I: IndexWord>(seven: &[u8], eight: &[u8]) -> Result<AltDb<I>, AltCodecError> {
    Ok(decode_alt_db_prefix::<I>(seven, eight)?.value)
}

/// Decode the ALT section and report where a later `.7` section begins.
///
/// Modern indexes may append repeat-index data after the haplotype records;
/// this function leaves that data unparsed and reports its starting offset.
pub fn decode_alt_db_prefix<I: IndexWord>(
    seven: &[u8],
    eight: &[u8],
) -> Result<DecodedAltDb<I>, AltCodecError> {
    let mut seven_reader = ByteReader::new(AltFile::Seven, seven);
    let seven_endian = read_endian_marker(&mut seven_reader)?;
    let alt_count = read_index::<I>(&mut seven_reader, seven_endian, "ALT count")?.into_u64();

    let mut eight_reader = ByteReader::new(AltFile::Eight, eight);
    let eight_endian = read_endian_marker(&mut eight_reader)?;
    if seven_endian != eight_endian {
        return Err(AltCodecError::EndianMarkerMismatch {
            seven: seven_endian,
            eight: eight_endian,
        });
    }
    let altname_count =
        read_index::<I>(&mut eight_reader, eight_endian, "ALT-name count")?.into_u64();
    if alt_count != altname_count {
        return Err(AltCodecError::AltNameHeaderCountMismatch {
            alts: alt_count,
            altnames: altname_count,
        });
    }

    let mut alts = Vec::new();
    for _ in 0..alt_count {
        let pos = read_index::<I>(&mut seven_reader, seven_endian, "ALT position")?;
        let alt_type = AltType::try_from(read_u32(&mut seven_reader, seven_endian, "ALT type")?)?;
        let len = read_index::<I>(&mut seven_reader, seven_endian, "ALT length")?;
        let seq = read_u64(&mut seven_reader, seven_endian, "ALT seq")?;
        alts.push(Alt {
            pos,
            alt_type,
            len,
            seq,
        });
    }

    let altnames = read_alt_names(eight_reader.remaining());
    let actual_name_count = altnames.len() as u64;
    if actual_name_count != alt_count {
        return Err(AltCodecError::AltNameTokenCountMismatch {
            expected: alt_count,
            actual: actual_name_count,
        });
    }

    let haplotypes = if seven_reader.is_empty() {
        None
    } else {
        let haplotype_count =
            read_index::<I>(&mut seven_reader, seven_endian, "haplotype count")?.into_u64();
        let mut haplotypes = Vec::new();
        for haplotype in 0..haplotype_count {
            let left = read_index::<I>(&mut seven_reader, seven_endian, "haplotype left")?;
            let right = read_index::<I>(&mut seven_reader, seven_endian, "haplotype right")?;
            if left.into_u64() > right.into_u64() {
                return Err(AltCodecError::InvalidHaplotypeRange {
                    haplotype,
                    left: left.into_u64(),
                    right: right.into_u64(),
                });
            }
            let haplotype_alt_count =
                read_index::<I>(&mut seven_reader, seven_endian, "haplotype ALT count")?.into_u64();
            let mut haplotype_alts = Vec::new();
            for _ in 0..haplotype_alt_count {
                haplotype_alts.push(read_index::<I>(
                    &mut seven_reader,
                    seven_endian,
                    "haplotype ALT index",
                )?);
            }
            haplotypes.push(Haplotype {
                left,
                right,
                alts: haplotype_alts,
            });
        }
        Some(haplotypes)
    };

    Ok(DecodedAltDb {
        endian: seven_endian,
        value: AltDb {
            alts,
            altnames,
            haplotypes,
        },
        seven_bytes_consumed: seven_reader.offset(),
    })
}

/// Encode exactly the `.7` ALT/haplotype section and the complete `.8` file.
pub fn encode_alt_db<I: IndexWord>(
    value: &AltDb<I>,
    endian: Endian,
) -> Result<(Vec<u8>, Vec<u8>), AltCodecError> {
    let alt_count = count_word::<I>("ALT count", value.alts.len())?;
    if value.alts.len() != value.altnames.len() {
        return Err(AltCodecError::AltNameHeaderCountMismatch {
            alts: value.alts.len() as u64,
            altnames: value.altnames.len() as u64,
        });
    }

    let mut seven = Vec::new();
    write_endian_marker(&mut seven, endian);
    write_index(alt_count, endian, &mut seven);
    for alt in &value.alts {
        write_index(alt.pos, endian, &mut seven);
        write_u32(alt.alt_type.raw(), endian, &mut seven);
        write_index(alt.len, endian, &mut seven);
        write_u64(alt.seq, endian, &mut seven);
    }

    if let Some(haplotypes) = &value.haplotypes {
        let haplotype_count = count_word::<I>("haplotype count", haplotypes.len())?;
        write_index(haplotype_count, endian, &mut seven);
        for haplotype in haplotypes {
            write_index(haplotype.left, endian, &mut seven);
            write_index(haplotype.right, endian, &mut seven);
            let haplotype_alt_count = count_word::<I>("haplotype ALT count", haplotype.alts.len())?;
            write_index(haplotype_alt_count, endian, &mut seven);
            for &alt in &haplotype.alts {
                write_index(alt, endian, &mut seven);
            }
        }
    }

    let mut eight = Vec::new();
    write_endian_marker(&mut eight, endian);
    write_index(alt_count, endian, &mut eight);
    for altname in &value.altnames {
        eight.extend_from_slice(altname);
        eight.push(b'\n');
    }

    Ok((seven, eight))
}

fn count_word<I: IndexWord>(field: &'static str, value: usize) -> Result<I, AltCodecError> {
    let value = value as u64;
    I::from_u64(value).ok_or(AltCodecError::CountOutOfRange {
        field,
        value,
        width: I::WIDTH,
    })
}

fn read_alt_names(bytes: &[u8]) -> Vec<Vec<u8>> {
    bytes
        .split(|byte| is_c_whitespace(*byte))
        .filter(|name| !name.is_empty())
        .map(<[u8]>::to_vec)
        .collect()
}

fn is_c_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

fn read_endian_marker(reader: &mut ByteReader<'_>) -> Result<Endian, AltCodecError> {
    let marker: [u8; 4] = reader.read(4, "endianness marker")?.try_into().unwrap();
    match marker {
        [1, 0, 0, 0] => Ok(Endian::Little),
        [0, 0, 0, 1] => Ok(Endian::Big),
        _ => Err(AltCodecError::InvalidEndianMarker {
            file: reader.file,
            marker,
        }),
    }
}

fn read_index<I: IndexWord>(
    reader: &mut ByteReader<'_>,
    endian: Endian,
    field: &'static str,
) -> Result<I, AltCodecError> {
    Ok(I::decode(reader.read(I::WIDTH, field)?, endian))
}

fn read_u32(
    reader: &mut ByteReader<'_>,
    endian: Endian,
    field: &'static str,
) -> Result<u32, AltCodecError> {
    let bytes: [u8; 4] = reader.read(4, field)?.try_into().unwrap();
    Ok(match endian {
        Endian::Little => u32::from_le_bytes(bytes),
        Endian::Big => u32::from_be_bytes(bytes),
    })
}

fn read_u64(
    reader: &mut ByteReader<'_>,
    endian: Endian,
    field: &'static str,
) -> Result<u64, AltCodecError> {
    let bytes: [u8; 8] = reader.read(8, field)?.try_into().unwrap();
    Ok(match endian {
        Endian::Little => u64::from_le_bytes(bytes),
        Endian::Big => u64::from_be_bytes(bytes),
    })
}

fn write_endian_marker(output: &mut Vec<u8>, endian: Endian) {
    output.extend_from_slice(&match endian {
        Endian::Little => 1i32.to_le_bytes(),
        Endian::Big => 1i32.to_be_bytes(),
    });
}

fn write_index<I: IndexWord>(value: I, endian: Endian, output: &mut Vec<u8>) {
    value.encode(endian, output);
}

fn write_u32(value: u32, endian: Endian, output: &mut Vec<u8>) {
    output.extend_from_slice(&match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    });
}

fn write_u64(value: u64, endian: Endian, output: &mut Vec<u8>) {
    output.extend_from_slice(&match endian {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => value.to_be_bytes(),
    });
}

struct ByteReader<'a> {
    file: AltFile,
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    fn new(file: AltFile, bytes: &'a [u8]) -> Self {
        Self {
            file,
            bytes,
            offset: 0,
        }
    }

    fn read(&mut self, needed: usize, field: &'static str) -> Result<&'a [u8], AltCodecError> {
        let remaining = self.bytes.len().saturating_sub(self.offset);
        if remaining < needed {
            return Err(AltCodecError::Truncated {
                file: self.file,
                field,
                offset: self.offset,
                needed,
                remaining,
            });
        }
        let start = self.offset;
        self.offset += needed;
        Ok(&self.bytes[start..self.offset])
    }

    fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.offset..]
    }

    fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    fn offset(&self) -> usize {
        self.offset
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const RAW_SEQ_VALUES: [u64; 6] = [
        0,
        0x0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210,
        u64::MAX,
        0x8000_0000_0000_0001,
        0x55aa_aa55_1234_5678,
    ];

    fn word<I: IndexWord>(value: u64) -> I {
        I::from_u64(value).expect("test value fits index width")
    }

    fn cpp_elist<T: Clone>(values: &[T]) -> CppEList128<T> {
        let mut list = CppEList128::default();
        list.assign_from_slice(values);
        list
    }

    fn sample<I: IndexWord>(modern: bool) -> AltDb<I> {
        let types = [
            AltType::None,
            AltType::SnpSingle,
            AltType::SnpInsertion,
            AltType::SnpDeletion,
            AltType::SpliceSite,
            AltType::Exon,
        ];
        let alts = types
            .into_iter()
            .enumerate()
            .map(|(index, alt_type)| Alt {
                pos: word::<I>(0x1020_3040 + index as u64),
                alt_type,
                len: word::<I>(index as u64 + 1),
                seq: RAW_SEQ_VALUES[index],
            })
            .collect();
        let altnames = ["none", "sgl", "ins", "del", "ss", "exon"]
            .map(|name| name.as_bytes().to_vec())
            .to_vec();
        let haplotypes = modern.then(|| {
            vec![
                Haplotype {
                    left: word::<I>(0x1020_3040),
                    right: word::<I>(0x1020_3050),
                    alts: vec![word::<I>(1), word::<I>(3), word::<I>(5)],
                },
                Haplotype {
                    left: word::<I>(0x2030_4050),
                    right: word::<I>(0x2030_4050),
                    alts: Vec::new(),
                },
            ]
        });
        AltDb {
            alts,
            altnames,
            haplotypes,
        }
    }

    fn assert_round_trip<I: IndexWord>(endian: Endian, modern: bool) {
        let expected = sample::<I>(modern);
        let (seven, eight) = encode_alt_db(&expected, endian).unwrap();
        let expected_marker = match endian {
            Endian::Little => [1, 0, 0, 0],
            Endian::Big => [0, 0, 0, 1],
        };
        assert_eq!(seven[..4], expected_marker);
        assert_eq!(eight[..4], expected_marker);

        let decoded = decode_alt_db_prefix::<I>(&seven, &eight).unwrap();
        assert_eq!(decoded.endian, endian);
        assert_eq!(decoded.seven_bytes_consumed, seven.len());
        assert_eq!(decoded.value, expected);
        assert_eq!(
            decoded
                .value
                .alts
                .iter()
                .map(|alt| alt.seq)
                .collect::<Vec<_>>(),
            RAW_SEQ_VALUES
        );
    }

    #[test]
    fn little_endian_w4_legacy_round_trip() {
        assert_round_trip::<u32>(Endian::Little, false);
    }

    #[test]
    fn big_endian_w4_legacy_round_trip() {
        assert_round_trip::<u32>(Endian::Big, false);
    }

    #[test]
    fn little_endian_w8_legacy_round_trip() {
        assert_round_trip::<u64>(Endian::Little, false);
    }

    #[test]
    fn big_endian_w8_legacy_round_trip() {
        assert_round_trip::<u64>(Endian::Big, false);
    }

    #[test]
    fn little_endian_w4_modern_round_trip() {
        assert_round_trip::<u32>(Endian::Little, true);
    }

    #[test]
    fn big_endian_w4_modern_round_trip() {
        assert_round_trip::<u32>(Endian::Big, true);
    }

    #[test]
    fn little_endian_w8_modern_round_trip() {
        assert_round_trip::<u64>(Endian::Little, true);
    }

    #[test]
    fn big_endian_w8_modern_round_trip() {
        assert_round_trip::<u64>(Endian::Big, true);
    }

    #[test]
    fn legacy_eof_and_modern_empty_tail_remain_distinct() {
        let legacy = sample::<u32>(false);
        let mut modern = legacy.clone();
        modern.haplotypes = Some(Vec::new());

        let (legacy_seven, legacy_eight) = encode_alt_db(&legacy, Endian::Little).unwrap();
        let (modern_seven, modern_eight) = encode_alt_db(&modern, Endian::Little).unwrap();
        assert_eq!(
            modern_seven.len(),
            legacy_seven.len() + u32::BITS as usize / 8
        );
        assert_eq!(legacy_eight, modern_eight);
        assert_eq!(
            decode_alt_db::<u32>(&legacy_seven, &legacy_eight)
                .unwrap()
                .haplotypes,
            None
        );
        assert_eq!(
            decode_alt_db::<u32>(&modern_seven, &modern_eight)
                .unwrap()
                .haplotypes,
            Some(Vec::new())
        );
    }

    #[test]
    fn dot_eight_names_use_ascii_whitespace_tokens() {
        let expected = sample::<u32>(false);
        let (seven, mut eight) = encode_alt_db(&expected, Endian::Little).unwrap();
        eight.truncate(8);
        eight.extend_from_slice(b"\tnone\r\nsgl");
        eight.push(0x0b);
        eight.extend_from_slice(b"ins");
        eight.push(0x0c);
        eight.extend_from_slice(b"del ss\nexon  \t");

        let decoded = decode_alt_db::<u32>(&seven, &eight).unwrap();
        assert_eq!(decoded.altnames, expected.altnames);
    }

    #[test]
    fn dot_eight_preserves_non_utf8_name_bytes() {
        let value = AltDb {
            alts: vec![Alt {
                pos: 7u32,
                alt_type: AltType::SnpSingle,
                len: 1,
                seq: 3,
            }],
            altnames: vec![vec![b'r', b's', 0xff]],
            haplotypes: None,
        };
        let (seven, eight) = encode_alt_db(&value, Endian::Big).unwrap();
        assert_eq!(decode_alt_db::<u32>(&seven, &eight).unwrap(), value);
    }

    #[test]
    fn all_serialized_alt_types_except_four_are_accepted() {
        let expected = sample::<u32>(false);
        let (seven, eight) = encode_alt_db(&expected, Endian::Little).unwrap();
        let decoded = decode_alt_db::<u32>(&seven, &eight).unwrap();
        assert_eq!(
            decoded
                .alts
                .iter()
                .map(|alt| alt.alt_type.raw())
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 5, 6]
        );
    }

    #[test]
    fn alt_type_four_is_an_explicit_error() {
        let value = AltDb {
            alts: vec![Alt {
                pos: 1u32,
                alt_type: AltType::SnpSingle,
                len: 1,
                seq: 0,
            }],
            altnames: vec![b"alt".to_vec()],
            haplotypes: None,
        };
        let (mut seven, eight) = encode_alt_db(&value, Endian::Little).unwrap();
        let type_offset = 4 + u32::BITS as usize / 8 + u32::BITS as usize / 8;
        seven[type_offset..type_offset + 4].copy_from_slice(&4u32.to_le_bytes());

        assert_eq!(
            decode_alt_db::<u32>(&seven, &eight),
            Err(AltCodecError::UnsupportedAltType { value: 4 })
        );
    }

    #[test]
    fn alt_type_above_six_is_invalid() {
        let value = AltDb {
            alts: vec![Alt {
                pos: 1u64,
                alt_type: AltType::SnpSingle,
                len: 1,
                seq: 0,
            }],
            altnames: vec![b"alt".to_vec()],
            haplotypes: None,
        };
        let (mut seven, eight) = encode_alt_db(&value, Endian::Big).unwrap();
        let type_offset = 4 + u64::BITS as usize / 8 + u64::BITS as usize / 8;
        seven[type_offset..type_offset + 4].copy_from_slice(&7u32.to_be_bytes());

        assert_eq!(
            decode_alt_db::<u64>(&seven, &eight),
            Err(AltCodecError::InvalidAltType { value: 7 })
        );
    }

    #[test]
    fn rejects_invalid_and_mismatched_endian_markers() {
        let value = sample::<u32>(false);
        let (mut seven, mut eight) = encode_alt_db(&value, Endian::Little).unwrap();
        seven[..4].copy_from_slice(&[2, 0, 0, 0]);
        assert!(matches!(
            decode_alt_db::<u32>(&seven, &eight),
            Err(AltCodecError::InvalidEndianMarker {
                file: AltFile::Seven,
                ..
            })
        ));

        let (seven, _) = encode_alt_db(&value, Endian::Little).unwrap();
        eight[..4].copy_from_slice(&[0, 0, 0, 1]);
        assert_eq!(
            decode_alt_db::<u32>(&seven, &eight),
            Err(AltCodecError::EndianMarkerMismatch {
                seven: Endian::Little,
                eight: Endian::Big,
            })
        );
    }

    #[test]
    fn rejects_header_and_token_name_count_mismatches() {
        let value = sample::<u32>(false);
        let (seven, mut eight) = encode_alt_db(&value, Endian::Little).unwrap();
        eight[4..8].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(
            decode_alt_db::<u32>(&seven, &eight),
            Err(AltCodecError::AltNameHeaderCountMismatch {
                alts: 6,
                altnames: 5,
            })
        );

        let (_, mut eight) = encode_alt_db(&value, Endian::Little).unwrap();
        eight.truncate(eight.len() - b"exon\n".len());
        assert_eq!(
            decode_alt_db::<u32>(&seven, &eight),
            Err(AltCodecError::AltNameTokenCountMismatch {
                expected: 6,
                actual: 5,
            })
        );

        let (_, mut eight) = encode_alt_db(&value, Endian::Little).unwrap();
        eight.extend_from_slice(b"extra\n");
        assert_eq!(
            decode_alt_db::<u32>(&seven, &eight),
            Err(AltCodecError::AltNameTokenCountMismatch {
                expected: 6,
                actual: 7,
            })
        );
    }

    #[test]
    fn rejects_truncated_markers_alt_records_and_name_headers() {
        let value = sample::<u64>(false);
        let (seven, eight) = encode_alt_db(&value, Endian::Big).unwrap();

        assert!(matches!(
            decode_alt_db::<u64>(&seven[..3], &eight),
            Err(AltCodecError::Truncated {
                file: AltFile::Seven,
                field: "endianness marker",
                ..
            })
        ));
        assert!(matches!(
            decode_alt_db::<u64>(&seven[..seven.len() - 1], &eight),
            Err(AltCodecError::Truncated {
                file: AltFile::Seven,
                field: "ALT seq",
                ..
            })
        ));
        assert!(matches!(
            decode_alt_db::<u64>(&seven, &eight[..7]),
            Err(AltCodecError::Truncated {
                file: AltFile::Eight,
                field: "ALT-name count",
                ..
            })
        ));
    }

    #[test]
    fn rejects_partial_or_truncated_modern_haplotype_tail() {
        let legacy = sample::<u32>(false);
        let (mut partial_count, eight) = encode_alt_db(&legacy, Endian::Little).unwrap();
        partial_count.extend_from_slice(&[1, 0]);
        assert!(matches!(
            decode_alt_db::<u32>(&partial_count, &eight),
            Err(AltCodecError::Truncated {
                file: AltFile::Seven,
                field: "haplotype count",
                ..
            })
        ));

        let modern = sample::<u32>(true);
        let (seven, eight) = encode_alt_db(&modern, Endian::Little).unwrap();
        assert!(matches!(
            decode_alt_db::<u32>(&seven[..seven.len() - 1], &eight),
            Err(AltCodecError::Truncated {
                file: AltFile::Seven,
                field: "haplotype ALT count",
                ..
            })
        ));

        let first_haplotype_end = seven.len() - 3 * u32::BITS as usize / 8;
        assert!(matches!(
            decode_alt_db::<u32>(&seven[..first_haplotype_end - 1], &eight),
            Err(AltCodecError::Truncated {
                file: AltFile::Seven,
                field: "haplotype ALT index",
                ..
            })
        ));
    }

    #[test]
    fn rejects_haplotype_with_left_greater_than_right() {
        let value = AltDb {
            alts: Vec::<Alt<u64>>::new(),
            altnames: Vec::new(),
            haplotypes: Some(vec![Haplotype {
                left: 9,
                right: 8,
                alts: Vec::new(),
            }]),
        };
        let (seven, eight) = encode_alt_db(&value, Endian::Big).unwrap();
        assert_eq!(
            decode_alt_db::<u64>(&seven, &eight),
            Err(AltCodecError::InvalidHaplotypeRange {
                haplotype: 0,
                left: 9,
                right: 8,
            })
        );
    }

    #[test]
    fn prefix_decode_stops_before_following_dot_seven_sections() {
        let value = sample::<u32>(true);
        let (mut seven, eight) = encode_alt_db(&value, Endian::Little).unwrap();
        let alt_section_len = seven.len();
        seven.extend_from_slice(b"repeat-section");

        let decoded = decode_alt_db_prefix::<u32>(&seven, &eight).unwrap();
        assert_eq!(decoded.value, value);
        assert_eq!(decoded.seven_bytes_consumed, alt_section_len);
        assert_eq!(&seven[decoded.seven_bytes_consumed..], b"repeat-section");
    }

    fn union_flags(first: bool, second: bool) -> u64 {
        let mut bytes = [0; 8];
        bytes[0] = u8::from(first);
        bytes[1] = u8::from(second);
        u64::from_ne_bytes(bytes)
    }

    fn raw_alt(pos: u32, alt_type: AltType, len: u32, seq: u64) -> Alt<u32> {
        Alt {
            pos,
            alt_type,
            len,
            seq,
        }
    }

    #[test]
    fn runtime_fixture_matches_cpp_expansion_sort_names_and_haplotype_maps() {
        let raw = AltDb {
            alts: vec![
                raw_alt(10, AltType::SnpSingle, 1, 2),
                raw_alt(6, AltType::SpliceSite, 20, union_flags(true, true)),
                raw_alt(8, AltType::SnpDeletion, 3, 0),
                raw_alt(10, AltType::SnpInsertion, 2, 9),
                raw_alt(10, AltType::None, 7, 0),
                raw_alt(10, AltType::SnpSingle, 1, 2),
                raw_alt(10, AltType::Exon, 11, union_flags(false, false)),
                raw_alt(10, AltType::SnpSingle, 1, 1),
                raw_alt(10, AltType::SnpSingle, 2, 0),
                raw_alt(10, AltType::SpliceSite, 25, union_flags(false, false)),
            ],
            altnames: [
                "sgl-a",
                "ss-left6",
                "del",
                "ins",
                "none",
                "sgl-b",
                "exon",
                "sgl-seq1",
                "sgl-len2",
                "ss-left10",
            ]
            .map(|name| name.as_bytes().to_vec())
            .to_vec(),
            haplotypes: Some(vec![
                Haplotype {
                    left: 1,
                    right: 12,
                    alts: vec![3, 2, 0],
                },
                Haplotype {
                    left: 2,
                    right: 9,
                    alts: vec![5, 4, 8],
                },
                Haplotype {
                    left: 3,
                    right: 15,
                    alts: vec![6, 1, 9, 7],
                },
            ]),
        };

        let runtime = build_runtime_alt_db(raw, RuntimeAltLoadPolicy::new(true, true)).unwrap();

        assert!(runtime.has_snps());
        assert!(runtime.has_splice_sites());
        assert!(runtime.has_exons());
        assert_eq!(
            runtime
                .alts
                .iter()
                .map(|alt| (alt.pos, alt.alt_type, alt.len))
                .collect::<Vec<_>>(),
            vec![
                (6, AltType::SpliceSite, 20),
                (8, AltType::SnpDeletion, 3),
                (10, AltType::None, 7),
                (10, AltType::SnpInsertion, 2),
                (10, AltType::SnpSingle, 1),
                (10, AltType::SnpSingle, 1),
                (10, AltType::SnpSingle, 1),
                (10, AltType::SnpSingle, 2),
                (10, AltType::SnpDeletion, 3),
                (10, AltType::SpliceSite, 25),
                (10, AltType::Exon, 11),
                (20, AltType::SpliceSite, 6),
                (25, AltType::SpliceSite, 10),
            ]
        );
        assert_eq!(
            runtime.altnames,
            [
                "ss-left6",
                "del",
                "none",
                "ins",
                "sgl-seq1",
                "sgl-a",
                "sgl-b",
                "sgl-len2",
                "del",
                "ss-left10",
                "exon",
                "ssr",
                "ssr",
            ]
            .map(|name| name.as_bytes().to_vec())
            .to_vec()
        );
        assert_eq!(runtime.alts[0].fw(), Some(true));
        assert_eq!(runtime.alts[0].excluded(), Some(true));
        assert_eq!(runtime.alts[1].reversed(), Some(false));
        assert_eq!(runtime.alts[8].reversed(), Some(true));
        assert_eq!(runtime.alts[11].fw(), Some(true));
        assert_eq!(runtime.alts[11].excluded(), Some(true));
        assert_eq!(runtime.alts[12].fw(), Some(false));
        assert_eq!(
            runtime
                .haplotypes
                .iter()
                .map(|haplotype| haplotype.alts.clone())
                .collect::<Vec<_>>(),
            vec![vec![3, 1, 5], vec![6, 2, 7], vec![10, 0, 9, 4]]
        );
        assert_eq!(runtime.haplotype_maxrights, vec![12, 12, 15]);
    }

    #[test]
    fn runtime_fixture_filters_splices_and_remaps_raw_alt_ids() {
        let raw = AltDb {
            alts: vec![
                raw_alt(8, AltType::SnpSingle, 1, 2),
                raw_alt(4, AltType::SpliceSite, 12, union_flags(true, false)),
                raw_alt(6, AltType::SnpDeletion, 3, 0),
                raw_alt(8, AltType::SnpSingle, 1, 1),
            ],
            altnames: ["left", "ss", "del", "right"]
                .map(|name| name.as_bytes().to_vec())
                .to_vec(),
            haplotypes: Some(vec![Haplotype {
                left: 5,
                right: 11,
                alts: vec![3, 0, 2],
            }]),
        };

        let runtime = build_runtime_alt_db(raw, RuntimeAltLoadPolicy::new(false, true)).unwrap();

        assert!(!runtime.has_splice_sites());
        assert_eq!(
            runtime
                .alts
                .iter()
                .map(|alt| (alt.pos, alt.alt_type, alt.reversed()))
                .collect::<Vec<_>>(),
            vec![
                (6, AltType::SnpDeletion, Some(false)),
                (8, AltType::SnpSingle, None),
                (8, AltType::SnpSingle, None),
                (8, AltType::SnpDeletion, Some(true)),
            ]
        );
        assert_eq!(
            runtime.altnames,
            ["del", "right", "left", "del"]
                .map(|name| name.as_bytes().to_vec())
                .to_vec()
        );
        assert_eq!(runtime.haplotypes[0].alts, vec![1, 2, 0]);
        assert_eq!(runtime.haplotype_maxrights, vec![11]);
    }

    #[test]
    fn runtime_without_reverse_records_preserves_cpp_input_order() {
        let raw = AltDb {
            alts: vec![
                raw_alt(20, AltType::SnpSingle, 1, 1),
                raw_alt(1, AltType::SnpSingle, 1, 2),
            ],
            altnames: vec![b"twenty".to_vec(), b"one".to_vec()],
            haplotypes: None,
        };

        let runtime = build_runtime_alt_db(raw, RuntimeAltLoadPolicy::default()).unwrap();
        assert_eq!(
            runtime.alts.iter().map(|alt| alt.pos).collect::<Vec<_>>(),
            vec![20, 1]
        );
        assert_eq!(runtime.altnames, vec![b"twenty".to_vec(), b"one".to_vec()]);
    }

    #[test]
    fn runtime_accepts_legacy_missing_haplotypes_and_rejects_unmappable_data() {
        let legacy = AltDb {
            alts: Vec::<Alt<u32>>::new(),
            altnames: Vec::new(),
            haplotypes: None,
        };
        let legacy = build_runtime_alt_db(legacy, RuntimeAltLoadPolicy::new(true, true)).unwrap();
        assert!(legacy.haplotypes.is_empty());
        assert!(legacy.haplotype_maxrights.is_empty());

        let filtered = AltDb {
            alts: vec![raw_alt(
                4,
                AltType::SpliceSite,
                12,
                union_flags(true, false),
            )],
            altnames: vec![b"ss".to_vec()],
            haplotypes: Some(vec![Haplotype {
                left: 4,
                right: 12,
                alts: vec![0],
            }]),
        };
        assert_eq!(
            build_runtime_alt_db(filtered, RuntimeAltLoadPolicy::new(false, true)),
            Err(RuntimeAltError::HaplotypeReferencesFilteredSplice {
                haplotype: 0,
                haplotype_alt: 0,
                raw_alt_id: 0,
            })
        );

        let invalid_deletion = AltDb {
            alts: vec![raw_alt(7, AltType::SnpDeletion, 0, 0)],
            altnames: vec![b"del".to_vec()],
            haplotypes: None,
        };
        assert_eq!(
            build_runtime_alt_db(invalid_deletion, RuntimeAltLoadPolicy::default()),
            Err(RuntimeAltError::ReverseDeletionPositionOutOfRange {
                raw_alt_id: 0,
                pos: 7,
                len: 0,
                width: 4,
            })
        );
    }

    #[test]
    fn no_splice_policy_filters_only_splice_alts() {
        let raw = AltDb {
            alts: vec![
                raw_alt(2, AltType::SnpSingle, 1, 1),
                raw_alt(4, AltType::SnpInsertion, 2, 6),
                raw_alt(6, AltType::SnpDeletion, 2, 0),
                raw_alt(8, AltType::SpliceSite, 20, union_flags(true, false)),
                raw_alt(10, AltType::Exon, 14, union_flags(false, false)),
            ],
            altnames: ["single", "insertion", "deletion", "splice", "exon"]
                .map(|name| name.as_bytes().to_vec())
                .to_vec(),
            haplotypes: None,
        };

        let runtime = build_runtime_alt_db(raw, RuntimeAltLoadPolicy::new(false, true)).unwrap();
        assert!(runtime.has_snps());
        assert!(!runtime.has_splice_sites());
        assert!(runtime.has_exons());
        assert!(runtime.haplotypes.is_empty());
        assert_eq!(
            runtime
                .alts
                .iter()
                .map(|alt| (alt.pos, alt.alt_type, alt.reversed()))
                .collect::<Vec<_>>(),
            vec![
                (2, AltType::SnpSingle, None),
                (4, AltType::SnpInsertion, None),
                (6, AltType::SnpDeletion, Some(false)),
                (7, AltType::SnpDeletion, Some(true)),
                (10, AltType::Exon, None),
            ]
        );
        assert_eq!(
            runtime.altnames,
            ["single", "insertion", "deletion", "deletion", "exon"]
                .map(|name| name.as_bytes().to_vec())
                .to_vec()
        );
    }

    struct EngineReference {
        bases: Vec<u8>,
    }

    impl GenomeReference for EngineReference {
        fn reference_count(&self) -> GenomeIndex {
            1
        }

        fn approximate_len(&self, reference_id: GenomeIndex) -> GenomeIndex {
            assert_eq!(reference_id, 0);
            self.bases.len() as GenomeIndex
        }

        fn stretch(
            &self,
            reference_id: GenomeIndex,
            reference_offset: GenomeIndex,
            len: usize,
        ) -> Vec<u8> {
            assert_eq!(reference_id, 0);
            (0..len)
                .map(|index| {
                    self.bases
                        .get(reference_offset as usize + index)
                        .copied()
                        .unwrap_or(4)
                })
                .collect()
        }

        fn stretch_append(
            &self,
            reference_id: GenomeIndex,
            reference_offset: GenomeIndex,
            len: usize,
            destination: &mut Vec<u8>,
        ) {
            assert_eq!(reference_id, 0);
            destination.extend((0..len).map(|index| {
                self.bases
                    .get(reference_offset as usize + index)
                    .copied()
                    .unwrap_or(4)
            }));
        }

        fn base(&self, reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8 {
            assert_eq!(reference_id, 0);
            self.bases
                .get(reference_offset as usize)
                .copied()
                .unwrap_or(4)
        }
    }

    #[derive(Default)]
    struct DirectOriginReference {
        calls: RefCell<Vec<(GenomeIndex, GenomeIndex, usize, usize, usize)>>,
    }

    impl DirectOriginReference {
        fn code(reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8 {
            ((reference_id + reference_offset) & 3) as u8
        }
    }

    impl GenomeReference for DirectOriginReference {
        fn reference_count(&self) -> GenomeIndex {
            8
        }

        fn approximate_len(&self, _reference_id: GenomeIndex) -> GenomeIndex {
            4096
        }

        fn stretch(
            &self,
            reference_id: GenomeIndex,
            reference_offset: GenomeIndex,
            len: usize,
        ) -> Vec<u8> {
            (0..len)
                .map(|index| {
                    Self::code(
                        reference_id,
                        reference_offset + GenomeIndex::try_from(index).unwrap(),
                    )
                })
                .collect()
        }

        fn stretch_cushioned_into_at(
            &self,
            reference_id: GenomeIndex,
            reference_offset: GenomeIndex,
            len: usize,
            destination: &mut [u8],
            destination_origin: usize,
        ) -> usize {
            let returned_offset = 4 + usize::try_from(reference_id & 3).unwrap();
            let scratch_end = destination_origin + len + 16;
            let scratch = &mut destination[destination_origin..scratch_end];
            for (index, base) in scratch[returned_offset..returned_offset + len]
                .iter_mut()
                .enumerate()
            {
                *base = Self::code(
                    reference_id,
                    reference_offset + GenomeIndex::try_from(index).unwrap(),
                );
            }
            self.calls.borrow_mut().push((
                reference_id,
                reference_offset,
                len,
                destination_origin,
                returned_offset,
            ));
            returned_offset
        }

        fn base(&self, reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8 {
            Self::code(reference_id, reference_offset)
        }
    }

    #[test]
    fn alt_refbuf_direct_origin_matches_cpp_formulas_for_u32_and_u64() {
        fn run<I: IndexWord>() {
            let db = RuntimeAltDb::<I> {
                alts: Vec::new(),
                altnames: Vec::new(),
                haplotypes: Vec::new(),
                haplotype_maxrights: Vec::new(),
                has_snps: false,
                has_splice_sites: false,
                has_exons: false,
            };
            let reference = DirectOriginReference::default();
            let context = RuntimeAltContext {
                alt_db: &db,
                reference: &reference,
                graph_policy: GraphPolicy::new(8, false, false, false),
            };
            let cases = [
                (0, -16, 24),
                (0, -15, 24),
                (0, -1, 17),
                (0, 0, 17),
                (0, 1, 16),
                (0, 0, 12),
                (1, 0, 12),
                (2, 0, 12),
                (3, 0, 12),
                (0, 0, 8),
                (0, 0, 9),
            ];
            let mut buffer = CppSStringExpandable::default();

            for (reference_id, reference_offset, reference_len) in cases {
                let range = context.load_reference_window_into(
                    &mut buffer,
                    reference_id,
                    reference_offset,
                    reference_len,
                );
                let returned_offset = 4 + usize::try_from(reference_id & 3).unwrap();
                let request_start = reference_offset.max(0) as GenomeIndex;
                let request_len = if reference_offset > 0 {
                    reference_len
                } else {
                    reference_len - reference_offset.unsigned_abs()
                };
                let visible_start = usize::try_from(
                    16_i64 + i64::try_from(returned_offset).unwrap() + reference_offset.min(0),
                )
                .unwrap();
                assert_eq!(range, visible_start..visible_start + reference_len as usize);
                assert_eq!(buffer.values.len(), reference_len as usize + 32);
                assert_eq!(buffer.print_values.len(), reference_len as usize + 32);

                let direct_start = 16 + returned_offset;
                let direct_end = direct_start + request_len as usize;
                assert!(buffer.values[..direct_start].iter().all(|base| *base == 4));
                assert!(buffer.values[direct_end..].iter().all(|base| *base == 4));
                let expected_visible = (0..reference_len)
                    .map(|index| {
                        let position = reference_offset + index as i64;
                        if position < 0 {
                            4
                        } else {
                            DirectOriginReference::code(reference_id, position as GenomeIndex)
                        }
                    })
                    .collect::<Vec<_>>();
                assert_eq!(&buffer.values[range], expected_visible);
                assert_eq!(
                    reference.calls.borrow().last().copied(),
                    Some((
                        reference_id,
                        request_start,
                        request_len as usize,
                        16,
                        returned_offset,
                    ))
                );
            }
        }

        run::<u32>();
        run::<u64>();
    }

    fn runtime_engine_db(
        alts: Vec<RuntimeAlt<u32>>,
        haplotypes: Vec<RuntimeHaplotype<u32>>,
    ) -> RuntimeAltDb<u32> {
        let mut max_right = 0;
        let haplotype_maxrights = haplotypes
            .iter()
            .map(|haplotype| {
                max_right = max_right.max(haplotype.right);
                max_right
            })
            .collect();
        RuntimeAltDb {
            has_snps: alts.iter().any(RuntimeAlt::is_snp),
            has_splice_sites: alts.iter().any(RuntimeAlt::is_splice_site),
            has_exons: alts.iter().any(RuntimeAlt::is_exon),
            altnames: vec![Vec::new(); alts.len()],
            alts,
            haplotypes,
            haplotype_maxrights,
        }
    }

    #[test]
    fn single_snp_lookup_scans_same_position_for_first_matching_single_snp() {
        let db = runtime_engine_db(
            vec![
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpInsertion,
                    len: 1,
                    seq: 2,
                },
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 1,
                },
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 2,
                },
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpSingle,
                    len: 2,
                    seq: 2,
                },
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpDeletion,
                    len: 3,
                    seq: 3,
                },
            ],
            Vec::new(),
        );

        assert_eq!(db.single_snp_id(100, 1), Some(1));
        assert_eq!(db.single_snp_id(100, 2), Some(2));
        assert_eq!(db.single_snp_id(100, 3), None);
        assert_eq!(db.single_snp_id(100, 4), None);
    }

    #[test]
    fn single_snp_lookup_respects_sorted_position_boundaries() {
        let db = runtime_engine_db(
            vec![
                RuntimeAlt {
                    pos: 10,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 1,
                },
                RuntimeAlt {
                    pos: 20,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 2,
                },
            ],
            Vec::new(),
        );

        assert_eq!(db.single_snp_id(9, 1), None);
        assert_eq!(db.single_snp_id(10, 1), Some(0));
        assert_eq!(db.single_snp_id(11, 1), None);
        assert_eq!(db.single_snp_id(19, 2), None);
        assert_eq!(db.single_snp_id(20, 2), Some(1));
        assert_eq!(db.single_snp_id(21, 2), None);
        assert_eq!(db.single_snp_id(u64::from(u32::MAX) + 1, 2), None);
    }

    #[test]
    fn single_snp_lookup_u64_preserves_large_position_and_u32_alt_id() {
        let joined_position = u64::from(u32::MAX) + 17;
        let db = RuntimeAltDb {
            alts: vec![
                RuntimeAlt {
                    pos: joined_position - 1,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 1,
                },
                RuntimeAlt {
                    pos: joined_position,
                    alt_type: AltType::SnpInsertion,
                    len: 1,
                    seq: 2,
                },
                RuntimeAlt {
                    pos: joined_position,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 2,
                },
            ],
            altnames: vec![Vec::new(); 3],
            haplotypes: Vec::new(),
            haplotype_maxrights: Vec::new(),
            has_snps: true,
            has_splice_sites: false,
            has_exons: false,
        };

        let alt_id: u32 = db
            .single_snp_id(joined_position, 2)
            .expect("large-index SNP should be found");
        assert_eq!(alt_id, 2);
        assert_eq!(db.single_snp_id(joined_position - 1, 1), Some(0));
        assert_eq!(db.single_snp_id(joined_position + 1, 2), None);
    }

    #[test]
    fn runtime_engine_maps_terminal_right_snp_and_candidate_edits() {
        let db = runtime_engine_db(
            vec![RuntimeAlt {
                pos: 100,
                alt_type: AltType::SnpSingle,
                len: 1,
                seq: 2,
            }],
            Vec::new(),
        );
        let reference = EngineReference { bases: vec![0] };
        let mut engine = RuntimeAltExtensionEngine::new(
            &db,
            &reference,
            GraphPolicy::new(8, false, false, false),
        );
        let mut edits = CppEList128::default();
        let mut cursors = cpp_elist(&[HaplotypeCursor {
            haplotype_index: 9,
            alt_index: 7,
        }]);
        let result = engine.align_with_alts(AltExtensionRequest {
            joined_offset: 100,
            sequence: &[2],
            base_read_offset: 0,
            read_offset: 0,
            read_len: 1,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 1,
            direction: ExtensionDirection::Right,
            edits: &mut edits,
            haplotype_cursors: &mut cursors,
            collect_candidate_edits: true,
            max_mismatches: 0,
        });

        assert_eq!(
            result,
            AltExtensionResult {
                aligned_len: 1,
                reference_ns: 0,
            }
        );
        assert_eq!(
            edits,
            vec![Edit::new(EditKind::Mismatch, 0, b'A', b'G').with_alt_id(Some(0))]
        );
        let mut candidates = Vec::new();
        engine.visit_candidate_edits(&mut |edits| candidates.push(edits.to_vec()));
        assert_eq!(candidates, vec![edits.to_vec()]);
        assert_eq!(
            cursors,
            vec![HaplotypeCursor {
                haplotype_index: 9,
                alt_index: 7,
            }]
        );
    }

    #[test]
    fn runtime_engine_maps_right_insertion_and_deletion_recursion() {
        let insertion_db = runtime_engine_db(
            vec![RuntimeAlt {
                pos: 101,
                alt_type: AltType::SnpInsertion,
                len: 2,
                seq: 11,
            }],
            Vec::new(),
        );
        let insertion_reference = EngineReference { bases: vec![0, 1] };
        let mut insertion_engine = RuntimeAltExtensionEngine::new(
            &insertion_db,
            &insertion_reference,
            GraphPolicy::new(8, false, false, false),
        );
        let mut insertion_edits = CppEList128::default();
        let mut insertion_cursors = CppEList128::default();
        let insertion_result = insertion_engine.align_with_alts(AltExtensionRequest {
            joined_offset: 100,
            sequence: &[0, 2, 3, 1],
            base_read_offset: 0,
            read_offset: 0,
            read_len: 4,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 2,
            direction: ExtensionDirection::Right,
            edits: &mut insertion_edits,
            haplotype_cursors: &mut insertion_cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });
        assert_eq!(insertion_result.aligned_len, 4);
        assert_eq!(
            insertion_edits,
            vec![
                Edit::new(EditKind::ReferenceGap, 1, b'-', b'G').with_alt_id(Some(0)),
                Edit::new(EditKind::ReferenceGap, 2, b'-', b'T').with_alt_id(Some(0)),
            ]
        );

        let deletion_db = runtime_engine_db(
            vec![RuntimeAlt {
                pos: 101,
                alt_type: AltType::SnpDeletion,
                len: 2,
                seq: 0,
            }],
            Vec::new(),
        );
        let deletion_reference = EngineReference {
            bases: vec![0, 2, 3, 1, 2],
        };
        let mut deletion_engine = RuntimeAltExtensionEngine::new(
            &deletion_db,
            &deletion_reference,
            GraphPolicy::new(8, false, false, false),
        );
        let mut deletion_edits = CppEList128::default();
        let mut deletion_cursors = CppEList128::default();
        let deletion_result = deletion_engine.align_with_alts(AltExtensionRequest {
            joined_offset: 100,
            sequence: &[0, 1, 2],
            base_read_offset: 0,
            read_offset: 0,
            read_len: 3,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 5,
            direction: ExtensionDirection::Right,
            edits: &mut deletion_edits,
            haplotype_cursors: &mut deletion_cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });
        assert_eq!(deletion_result.aligned_len, 3);
        assert_eq!(
            deletion_edits,
            vec![
                Edit::new(EditKind::ReadGap, 1, b'G', b'-').with_alt_id(Some(0)),
                Edit::new(EditKind::ReadGap, 1, b'T', b'-').with_alt_id(Some(0)),
            ]
        );
    }

    #[test]
    fn runtime_depth_128_growth_keeps_raw_slots_owned_during_recursion() {
        let db = runtime_engine_db(
            (0..129)
                .map(|position| RuntimeAlt {
                    pos: position,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 1,
                })
                .collect(),
            Vec::new(),
        );
        let reference = EngineReference {
            bases: vec![0; 4096],
        };
        let mut scratch = RuntimeAltScratch::default();

        let run = |scratch: &mut RuntimeAltScratch,
                   len: GenomeIndex,
                   read_base: u8,
                   expected_edits: usize| {
            let mut engine = RuntimeAltExtensionEngine::with_scratch(
                &db,
                &reference,
                GraphPolicy::new(8, false, false, false),
                scratch,
            );
            let sequence = vec![read_base; genome_index_to_usize(len, "test read length")];
            let mut edits = CppEList128::default();
            let mut cursors = CppEList128::default();
            let result = engine.align_with_alts(AltExtensionRequest {
                joined_offset: 0,
                sequence: &sequence,
                base_read_offset: 0,
                read_offset: 0,
                read_len: len,
                reference_id: 0,
                reference_offset: 0,
                reference_len: len,
                direction: ExtensionDirection::Right,
                edits: &mut edits,
                haplotype_cursors: &mut cursors,
                collect_candidate_edits: false,
                max_mismatches: 0,
            });
            assert_eq!(edits.len(), expected_edits);
            result
        };

        assert_eq!(run(&mut scratch, 4096, 0, 0).aligned_len, 4096);
        assert_eq!(scratch.raw_reference_by_depth.logical_capacity, 128);
        assert_eq!(scratch.haplotype_lists.slots.logical_capacity, 128);
        assert_eq!(
            scratch.raw_reference_by_depth.values[0].logical_capacity,
            (4096 + 32 + 1024) * 2
        );
        let raw_outer = scratch.raw_reference_by_depth.values.as_ptr();
        let raw_depth_zero = scratch.raw_reference_by_depth.values[0].values.as_ptr();
        let haplotype_outer = scratch.haplotype_lists.slots.values.as_ptr();

        assert_eq!(run(&mut scratch, 129, 1, 129).aligned_len, 129);
        assert_eq!(scratch.raw_reference_by_depth.logical_capacity, 257);
        assert_eq!(scratch.raw_reference_by_depth.values.len(), 129);
        assert_ne!(scratch.raw_reference_by_depth.values.as_ptr(), raw_outer);
        assert_ne!(
            scratch.raw_reference_by_depth.values[0].values.as_ptr(),
            raw_depth_zero
        );
        assert_eq!(
            scratch.raw_reference_by_depth.values[0].logical_capacity,
            (129 + 32 + 1024) * 2
        );
        assert_eq!(scratch.haplotype_lists.slots.logical_capacity, 257);
        assert_eq!(scratch.haplotype_lists.active_len, 129);
        assert_ne!(
            scratch.haplotype_lists.slots.values.as_ptr(),
            haplotype_outer
        );
    }

    #[test]
    fn runtime_engine_maps_left_snp_and_haplotype_gate() {
        let left_db = runtime_engine_db(
            vec![RuntimeAlt {
                pos: 95,
                alt_type: AltType::SnpSingle,
                len: 1,
                seq: 1,
            }],
            Vec::new(),
        );
        let left_reference = EngineReference {
            bases: vec![0, 0, 0, 0, 0],
        };
        let mut left_engine = RuntimeAltExtensionEngine::new(
            &left_db,
            &left_reference,
            GraphPolicy::new(8, false, false, false),
        );
        let mut left_edits = CppEList128::default();
        let mut left_cursors = CppEList128::default();
        let left_result = left_engine.align_with_alts(AltExtensionRequest {
            joined_offset: 100,
            sequence: &[1, 0, 0, 0, 0, 0],
            base_read_offset: 4,
            read_offset: 4,
            read_len: 5,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 5,
            direction: ExtensionDirection::Left,
            edits: &mut left_edits,
            haplotype_cursors: &mut left_cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });
        assert_eq!(left_result.aligned_len, 5);
        assert_eq!(
            left_edits,
            vec![Edit::new(EditKind::Mismatch, 0, b'A', b'C').with_alt_id(Some(0))]
        );

        let haplotype_db = runtime_engine_db(
            vec![
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 1,
                },
                RuntimeAlt {
                    pos: 100,
                    alt_type: AltType::SnpSingle,
                    len: 1,
                    seq: 2,
                },
            ],
            vec![RuntimeHaplotype {
                left: 100,
                right: 110,
                alts: vec![0],
            }],
        );
        let haplotype_reference = EngineReference { bases: vec![0] };
        let mut haplotype_engine = RuntimeAltExtensionEngine::new(
            &haplotype_db,
            &haplotype_reference,
            GraphPolicy::new(8, true, true, false),
        );
        let mut haplotype_edits = CppEList128::default();
        let mut haplotype_cursors = CppEList128::default();
        let haplotype_result = haplotype_engine.align_with_alts(AltExtensionRequest {
            joined_offset: 100,
            sequence: &[2],
            base_read_offset: 0,
            read_offset: 0,
            read_len: 1,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 1,
            direction: ExtensionDirection::Right,
            edits: &mut haplotype_edits,
            haplotype_cursors: &mut haplotype_cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });
        assert_eq!(haplotype_result.aligned_len, 0);
        assert!(haplotype_edits.is_empty());
        assert!(haplotype_cursors.is_empty());
    }

    #[test]
    fn runtime_engine_maps_forward_splice_reference_jump() {
        let db = runtime_engine_db(
            vec![RuntimeAlt {
                pos: 101,
                alt_type: AltType::SpliceSite,
                len: 105,
                seq: union_flags(true, false),
            }],
            Vec::new(),
        );
        let reference = EngineReference {
            bases: vec![0, 2, 3, 0, 2, 3, 1],
        };
        let mut engine = RuntimeAltExtensionEngine::new(
            &db,
            &reference,
            GraphPolicy::new(8, false, false, false),
        );
        let mut edits = CppEList128::default();
        let mut cursors = CppEList128::default();
        let result = engine.align_with_alts(AltExtensionRequest {
            joined_offset: 100,
            sequence: &[0, 1],
            base_read_offset: 0,
            read_offset: 0,
            read_len: 2,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 7,
            direction: ExtensionDirection::Right,
            edits: &mut edits,
            haplotype_cursors: &mut cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });

        assert_eq!(result.aligned_len, 2);
        assert_eq!(
            edits,
            vec![Edit::splice(1, 5, SpliceDirection::Forward, true)]
        );
    }

    #[test]
    fn runtime_engine_matches_cxx_negative_reference_offset_promotion() {
        let db = runtime_engine_db(Vec::new(), Vec::new());
        let reference = EngineReference { bases: vec![0] };
        let mut engine = RuntimeAltExtensionEngine::new(
            &db,
            &reference,
            GraphPolicy::new(8, false, false, false),
        );

        for reference_offset in [-17, -16, -1] {
            let mut edits = CppEList128::default();
            let mut cursors = CppEList128::default();
            let result = engine.align_with_alts(AltExtensionRequest {
                joined_offset: 0,
                sequence: &[0],
                base_read_offset: 0,
                read_offset: 0,
                read_len: 1,
                reference_id: 0,
                reference_offset,
                reference_len: 1,
                direction: ExtensionDirection::Right,
                edits: &mut edits,
                haplotype_cursors: &mut cursors,
                collect_candidate_edits: false,
                max_mismatches: 0,
            });
            assert_eq!(result, AltExtensionResult::default());
            assert!(edits.is_empty());
        }

        let mut edits = CppEList128::default();
        let mut cursors = CppEList128::default();
        let result = engine.align_with_alts(AltExtensionRequest {
            joined_offset: 0,
            sequence: &[0],
            base_read_offset: 0,
            read_offset: 0,
            read_len: 1,
            reference_id: 0,
            reference_offset: 0,
            reference_len: 1,
            direction: ExtensionDirection::Right,
            edits: &mut edits,
            haplotype_cursors: &mut cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });
        assert_eq!(result.aligned_len, 1);
    }

    #[test]
    fn cxx_left_splice_int_subtract_uses_index_promotion_before_int_assignment() {
        assert_eq!(cxx_int_sub_index_value::<u16>(3, 5), -2);
        assert_eq!(cxx_int_sub_index_value::<u32>(3, 5), -2);
        assert_eq!(cxx_int_sub_index_value::<u64>(3, 5), -2);
        assert_eq!(cxx_int_sub_index_value::<u32>(2, u64::from(u32::MAX)), 3);
        assert_eq!(cxx_int_sub_index_value::<u64>(-1, u64::MAX), 0);
    }

    #[test]
    fn cxx_left_splice_recursion_accepts_wrapped_negative_reference_offset() {
        // Reverse splice records have pos > len before the left-walk swap.  A
        // splice longer than the available left reference offset makes C++'s
        // `int -= index_t` assignment negative; release C++ then rejects the
        // recursive branch through its signed/unsigned contig-length check.
        let db = runtime_engine_db(
            vec![RuntimeAlt {
                pos: 105,
                alt_type: AltType::SpliceSite,
                len: 101,
                seq: union_flags(true, false),
            }],
            Vec::new(),
        );
        let reference = EngineReference {
            bases: vec![0, 0, 0],
        };
        let mut engine = RuntimeAltExtensionEngine::new(
            &db,
            &reference,
            GraphPolicy::new(8, false, false, false),
        );
        let mut edits = CppEList128::default();
        let mut cursors = CppEList128::default();

        let result = engine.align_with_alts(AltExtensionRequest {
            joined_offset: 106,
            sequence: &[1, 1, 1],
            base_read_offset: 0,
            read_offset: 2,
            read_len: 3,
            reference_id: 0,
            reference_offset: 3,
            reference_len: 3,
            direction: ExtensionDirection::Left,
            edits: &mut edits,
            haplotype_cursors: &mut cursors,
            collect_candidate_edits: false,
            max_mismatches: 0,
        });

        assert_eq!(result, AltExtensionResult::default());
        assert!(edits.is_empty());
    }

    #[test]
    fn runtime_alt_reference_scratch_reuses_depth_buffer_across_calls() {
        let db = runtime_engine_db(Vec::new(), Vec::new());
        let reference = EngineReference {
            bases: vec![0; 8192],
        };
        let mut scratch = RuntimeAltScratch::default();

        let run = |scratch: &mut RuntimeAltScratch, reference_len: GenomeIndex| {
            let mut engine = RuntimeAltExtensionEngine::with_scratch(
                &db,
                &reference,
                GraphPolicy::new(8, false, false, false),
                scratch,
            );
            let mut edits = CppEList128::default();
            let mut cursors = CppEList128::default();
            engine.align_with_alts(AltExtensionRequest {
                joined_offset: 0,
                sequence: &vec![0; reference_len as usize],
                base_read_offset: 0,
                read_offset: 0,
                read_len: reference_len,
                reference_id: 0,
                reference_offset: 0,
                reference_len,
                direction: ExtensionDirection::Right,
                edits: &mut edits,
                haplotype_cursors: &mut cursors,
                collect_candidate_edits: false,
                max_mismatches: 0,
            })
        };

        assert_eq!(run(&mut scratch, 32).aligned_len, 32);
        let initial = scratch.raw_reference_by_depth.values[0].values.as_ptr();
        let initial_capacity = scratch.raw_reference_by_depth.values[0].logical_capacity;
        assert_eq!(initial_capacity, (32 + 32 + 1024) * 2);
        assert_eq!(scratch.raw_reference_by_depth.logical_capacity, 128);

        assert_eq!(run(&mut scratch, 16).aligned_len, 16);
        assert_eq!(
            scratch.raw_reference_by_depth.values[0].values.as_ptr(),
            initial
        );
        assert_eq!(
            scratch.raw_reference_by_depth.values[0].logical_capacity,
            initial_capacity
        );

        assert_eq!(run(&mut scratch, 4096).aligned_len, 4096);
        assert_ne!(
            scratch.raw_reference_by_depth.values[0].values.as_ptr(),
            initial
        );
        assert_eq!(
            scratch.raw_reference_by_depth.values[0].logical_capacity,
            (4096 + 32 + 1024) * 2
        );
    }

    #[test]
    fn raw_reference_outer_growth_assignment_copies_active_sstrings() {
        let mut buffers = CppReferenceEList128::default();
        for depth in 0..128 {
            buffers.ensure_depth(depth);
            let buffer = &mut buffers.values[depth];
            buffer.resize_and_fill(2048 + depth, depth as u8);
            buffer.resize_and_fill(depth + 1, depth as u8);
        }

        let old_outer = buffers.values.as_ptr();
        let snapshots = buffers
            .values
            .iter()
            .map(|buffer| {
                (
                    buffer.values.as_ptr(),
                    buffer.print_values.as_ptr(),
                    buffer.logical_capacity,
                    buffer.values.clone(),
                )
            })
            .collect::<Vec<_>>();

        buffers.ensure_depth(128);

        assert_ne!(buffers.values.as_ptr(), old_outer);
        assert_eq!(buffers.logical_capacity, 257);
        assert_eq!(buffers.memory.amount(), 257);
        assert_eq!(buffers.values.len(), 129);
        for (depth, buffer) in buffers.values.iter().take(128).enumerate() {
            let (old_values, old_print_values, old_capacity, old_contents) = &snapshots[depth];
            assert_ne!(buffer.values.as_ptr(), *old_values);
            assert_ne!(buffer.print_values.as_ptr(), *old_print_values);
            assert_eq!(buffer.logical_capacity, (buffer.values.len() + 1024) * 2);
            assert!(buffer.logical_capacity < *old_capacity);
            assert_eq!(&buffer.values, old_contents);
            assert_eq!(buffer.print_values.len(), buffer.values.len());
        }
        assert!(buffers.values[128].values.is_empty());
        assert!(buffers.values[128].print_values.is_empty());
        assert_eq!(buffers.values[128].logical_capacity, 0);
    }

    #[test]
    fn sstring_assignment_copy_discards_retained_capacity_for_empty_source() {
        let mut source = CppSStringExpandable::default();
        source.resize_and_fill(4096, 4);
        let old_values = source.values.as_ptr();
        let old_print_values = source.print_values.as_ptr();
        assert!(source.logical_capacity > 0);

        source.resize_and_fill(0, 4);
        assert_eq!(source.values.as_ptr(), old_values);
        assert_eq!(source.print_values.as_ptr(), old_print_values);
        assert!(source.logical_capacity > 0);

        let copy = source.assignment_copy_for_fresh_destination();
        assert!(copy.values.is_empty());
        assert!(copy.print_values.is_empty());
        assert_eq!(copy.logical_capacity, 0);
        assert_eq!(copy.values.capacity(), 0);
        assert_eq!(copy.print_values.capacity(), 0);
    }

    #[test]
    fn retained_haplotype_lists_split_previous_current_and_reuse_inner_storage() {
        let mut lists = RetainedHaplotypeLists::default();
        let first = HaplotypeCursor {
            haplotype_index: 3,
            alt_index: 2,
        };
        let second = HaplotypeCursor {
            haplotype_index: 5,
            alt_index: 1,
        };

        lists.begin_call();
        {
            lists.ensure_depth(0);
            let (previous, current) = lists.clear_current_and_previous(0);
            assert!(previous.is_none());
            assert!(current.is_empty());
            current.push_back(first);
            current.push_back(second);
        }
        let depth_zero_pointer = lists.slots.values[0].as_ptr();

        {
            lists.ensure_depth(1);
            let (previous, current) = lists.clear_current_and_previous(1);
            assert_eq!(previous.unwrap(), &[first, second]);
            assert!(current.is_empty());
            current.push_back(HaplotypeCursor {
                haplotype_index: first.haplotype_index,
                alt_index: first.alt_index - 1,
            });
        }
        let depth_one_pointer = lists.slots.values[1].as_ptr();
        let retained_depth_one = lists.slots.values[1].to_vec();

        lists.begin_call();
        lists.ensure_depth(1);
        assert_eq!(&*lists.slots.values[0], &[first, second]);
        assert_eq!(&*lists.slots.values[1], retained_depth_one.as_slice());

        {
            let (previous, current) = lists.clear_current_and_previous(0);
            assert!(previous.is_none());
            assert_eq!(current.as_ptr(), depth_zero_pointer);
            assert!(current.is_empty());
            current.push_back(second);
            assert_eq!(current.as_ptr(), depth_zero_pointer);
        }
        {
            let (previous, current) = lists.clear_current_and_previous(1);
            assert_eq!(previous.unwrap(), &[second]);
            assert_eq!(current.as_ptr(), depth_one_pointer);
            assert!(current.is_empty());
            current.push_back(first);
            assert_eq!(current.as_ptr(), depth_one_pointer);
        }
    }

    #[test]
    fn haplotype_outer_growth_transfers_active_inner_storage() {
        let mut lists = RetainedHaplotypeLists::default();
        lists.begin_call();
        lists.ensure_depth(127);
        for depth in 0..128 {
            lists.slots.values[depth].push_back(HaplotypeCursor {
                haplotype_index: depth as GenomeIndex,
                alt_index: (depth + 1) as GenomeIndex,
            });
        }
        for alt_index in 1..129 {
            lists.slots.values[0].push_back(HaplotypeCursor {
                haplotype_index: 0,
                alt_index,
            });
        }
        lists.slots.values[0].truncate(1);

        let old_outer = lists.slots.values.as_ptr();
        let snapshots = lists
            .slots
            .values
            .iter()
            .map(|slot| (slot.as_ptr(), slot.capacity(), slot.to_vec()))
            .collect::<Vec<_>>();

        lists.ensure_depth(128);

        assert_ne!(lists.slots.values.as_ptr(), old_outer);
        assert_eq!(lists.slots.logical_capacity, 257);
        assert_eq!(lists.slots.memory.amount(), 257);
        assert_eq!(lists.active_len, 129);
        for (depth, slot) in lists.slots.values.iter().take(128).enumerate() {
            let (old_values, old_capacity, old_contents) = &snapshots[depth];
            assert_eq!(slot.as_ptr(), *old_values);
            assert_eq!(slot.capacity(), *old_capacity);
            assert_eq!(slot.as_ref(), old_contents.as_slice());
        }
        assert!(lists.slots.values[128].is_empty());
        assert_eq!(lists.slots.values[128].capacity(), 128);
    }

    #[test]
    fn cpp_sstring_expandable_reuses_and_replaces_both_backings_together() {
        let mut buffer = CppSStringExpandable::default();
        buffer.resize_and_fill(3, 4);

        assert_eq!(buffer.logical_capacity, (3 + 1024) * 2);
        assert!(buffer.values.capacity() >= buffer.logical_capacity + 1);
        assert!(buffer.print_values.capacity() >= buffer.logical_capacity + 1);
        assert_eq!(buffer.values, [4, 4, 4]);
        assert_eq!(buffer.print_values.len(), 3);

        let cold_values = buffer.values.as_ptr();
        let cold_print_values = buffer.print_values.as_ptr();
        let logical_capacity = buffer.logical_capacity;

        buffer.resize_and_fill(2, 3);
        assert_eq!(buffer.values.as_ptr(), cold_values);
        assert_eq!(buffer.print_values.as_ptr(), cold_print_values);
        assert_eq!(buffer.values, [3, 3]);
        assert_eq!(buffer.print_values.len(), 2);

        buffer.resize_and_fill(logical_capacity, 2);
        assert_eq!(buffer.values.as_ptr(), cold_values);
        assert_eq!(buffer.print_values.as_ptr(), cold_print_values);
        assert!(buffer.values.iter().all(|value| *value == 2));
        assert_eq!(buffer.print_values.len(), logical_capacity);

        buffer.resize_and_fill(logical_capacity + 1, 1);
        assert_ne!(buffer.values.as_ptr(), cold_values);
        assert_ne!(buffer.print_values.as_ptr(), cold_print_values);
        assert_eq!(buffer.logical_capacity, (logical_capacity + 1 + 1024) * 2);
        assert!(buffer.values.iter().all(|value| *value == 1));
        assert_eq!(buffer.print_values.len(), logical_capacity + 1);
    }

    #[test]
    fn cpp_candidate_ellist_clear_reuses_outer_and_inner_storage() {
        let mut candidates = CppELList128x4::default();
        let first = [
            Edit::new(EditKind::Mismatch, 1, b'A', b'C'),
            Edit::new(EditKind::Mismatch, 2, b'G', b'T'),
        ];
        candidates.push_assign_from_slice(&first);

        assert_eq!(candidates.logical_capacity, 4);
        assert_eq!(candidates.memory.amount(), 4);
        assert_eq!(candidates.slots.len(), 4);
        assert_eq!(candidates.active_len, 1);
        assert_eq!(candidates.slots[0].capacity(), 128);
        assert_eq!(candidates.slots[0].memory_amount(), 128);
        let outer = candidates.slots.as_ptr();
        let inner = candidates.slots[0].as_ptr();

        candidates.clear();
        assert_eq!(candidates.active_len, 0);
        assert_eq!(candidates.slots.as_ptr(), outer);
        assert_eq!(candidates.slots[0].as_ptr(), inner);
        assert_eq!(&*candidates.slots[0], first.as_slice());

        let second = [Edit::new(EditKind::Mismatch, 3, b'C', b'A')];
        candidates.push_assign_from_slice(&second);
        assert_eq!(candidates.active_len, 1);
        assert_eq!(candidates.slots.as_ptr(), outer);
        assert_eq!(candidates.slots[0].as_ptr(), inner);
        assert_eq!(&*candidates.slots[0], second.as_slice());
    }

    #[test]
    fn cpp_candidate_ellist_uses_cxx_outer_transfer_and_inner_assignment_growth() {
        let mut candidates = CppELList128x4::default();
        for position in 0..4 {
            candidates.push_assign_from_slice(&[Edit::new(
                EditKind::Mismatch,
                position,
                b'A',
                b'C',
            )]);
        }
        let outer = candidates.slots.as_ptr();
        let transferred_inner = candidates.slots[0].as_ptr();

        candidates.push_assign_from_slice(&[Edit::new(EditKind::Mismatch, 4, b'A', b'C')]);
        assert_eq!(candidates.active_len, 5);
        assert_eq!(candidates.logical_capacity, 9);
        assert_eq!(candidates.memory.amount(), 9);
        assert_ne!(candidates.slots.as_ptr(), outer);
        assert_eq!(candidates.slots[0].as_ptr(), transferred_inner);

        let large = (0..129)
            .map(|position| Edit::new(EditKind::Mismatch, position, b'A', b'C'))
            .collect::<Vec<_>>();
        candidates.clear();
        candidates.push_assign_from_slice(&large);
        assert_eq!(candidates.logical_capacity, 9);
        assert_eq!(candidates.slots[0].capacity(), 257);
        assert_eq!(candidates.slots[0].memory_amount(), 257);
        assert_eq!(&*candidates.slots[0], large.as_slice());
    }
}
