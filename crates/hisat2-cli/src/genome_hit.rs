use crate::alt::{IndexWord, RuntimeAlt};
use crate::cpp_elist::CppEList128;
use crate::edit::{Edit, EditKind, SpliceDirection};

pub type GenomeIndex = u64;

const CXX_MIN_I32: i64 = i32::MIN as i64;
const SPLICE_REFERENCE_EXTENSION: GenomeIndex = 14;
const DNA_BASES: &[u8; 5] = b"ACGTN";

const fn cxx_index_to_int(value: GenomeIndex) -> i32 {
    (value as u32) as i32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Orientation {
    Forward,
    ReverseComplement,
}

impl Orientation {
    pub const fn from_cxx_forward(forward: bool) -> Self {
        if forward {
            Self::Forward
        } else {
            Self::ReverseComplement
        }
    }

    pub const fn cxx_forward(self) -> bool {
        matches!(self, Self::Forward)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadSpan {
    pub offset: GenomeIndex,
    pub len: GenomeIndex,
}

impl ReadSpan {
    pub const fn new(offset: GenomeIndex, len: GenomeIndex) -> Self {
        Self { offset, len }
    }

    pub fn end(self) -> GenomeIndex {
        self.offset
            .checked_add(self.len)
            .expect("GenomeHit read span end overflow")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Trims {
    pub five_prime: GenomeIndex,
    pub three_prime: GenomeIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReferencePosition {
    pub id: GenomeIndex,
    pub offset: GenomeIndex,
    pub joined_offset: GenomeIndex,
}

impl ReferencePosition {
    pub const fn new(id: GenomeIndex, offset: GenomeIndex, joined_offset: GenomeIndex) -> Self {
        Self {
            id,
            offset,
            joined_offset,
        }
    }
}

/// A C++ `_ht_list` pair: haplotype index plus the current ALT index in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HaplotypeCursor {
    pub haplotype_index: GenomeIndex,
    pub alt_index: GenomeIndex,
}

/// Safe-Rust owner for one C++ `LinkedEListNode<EList<T, 128>>`.
///
/// Active `GenomeHit` values own one detached node. `SharedTempVars` owns the
/// same node through its free-list head while the hit is inactive.
#[derive(Debug)]
pub(crate) struct LinkedEListNode<T> {
    pub(crate) payload: CppEList128<T>,
    pub(crate) next: Option<Box<LinkedEListNode<T>>>,
}

impl<T> Default for LinkedEListNode<T> {
    fn default() -> Self {
        Self {
            payload: CppEList128::default(),
            next: None,
        }
    }
}

/// Nullable owner matching a C++ `GenomeHit` payload-node pointer.
pub struct PooledCppEList128<T> {
    node: Option<Box<LinkedEListNode<T>>>,
}

impl<T> Default for PooledCppEList128<T> {
    fn default() -> Self {
        Self { node: None }
    }
}

impl<T> PooledCppEList128<T> {
    fn from_payload(payload: CppEList128<T>) -> Self {
        Self {
            node: Some(Box::new(LinkedEListNode {
                payload,
                next: None,
            })),
        }
    }

    pub(crate) fn attached(&self) -> bool {
        self.node.is_some()
    }

    pub fn null(&self) -> bool {
        self.node.as_ref().is_none_or(|node| node.payload.null())
    }

    pub fn capacity(&self) -> usize {
        self.node
            .as_ref()
            .map_or(128, |node| node.payload.capacity())
    }

    pub(crate) fn attach_node(&mut self, node: Box<LinkedEListNode<T>>) {
        assert!(
            self.node.is_none(),
            "C++ GenomeHit payload node is already attached"
        );
        assert!(
            node.next.is_none(),
            "acquired C++ LinkedEList node must be detached"
        );
        self.node = Some(node);
    }

    pub(crate) fn take_node(&mut self) -> Option<Box<LinkedEListNode<T>>> {
        self.node.take()
    }

    fn payload(&self) -> &CppEList128<T> {
        &self
            .node
            .as_ref()
            .expect("C++ GenomeHit payload node is null")
            .payload
    }

    fn payload_mut(&mut self) -> &mut CppEList128<T> {
        &mut self
            .node
            .as_mut()
            .expect("C++ GenomeHit payload node is null")
            .payload
    }
}

impl<T: Clone> Clone for PooledCppEList128<T> {
    fn clone(&self) -> Self {
        self.node.as_ref().map_or_else(Self::default, |node| {
            Self::from_payload(node.payload.clone())
        })
    }
}

impl<T: PartialEq> PartialEq for PooledCppEList128<T> {
    fn eq(&self, other: &Self) -> bool {
        match (&self.node, &other.node) {
            (Some(left), Some(right)) => left.payload == right.payload,
            (None, None) => true,
            (Some(node), None) | (None, Some(node)) => node.payload.is_empty(),
        }
    }
}

impl<T: Eq> Eq for PooledCppEList128<T> {}

impl<T: std::fmt::Debug> std::fmt::Debug for PooledCppEList128<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.node {
            Some(node) => node.payload.fmt(formatter),
            None => formatter.debug_list().finish(),
        }
    }
}

impl<T> std::ops::Deref for PooledCppEList128<T> {
    type Target = CppEList128<T>;

    fn deref(&self) -> &Self::Target {
        self.payload()
    }
}

impl<T> std::ops::DerefMut for PooledCppEList128<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.payload_mut()
    }
}

impl<T> AsRef<[T]> for PooledCppEList128<T> {
    fn as_ref(&self) -> &[T] {
        self.payload().as_ref()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenomeHitScore {
    pub alignment: i64,
    pub local: i64,
    pub splice: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HitSegment {
    pub read_span: ReadSpan,
    pub reference_offset: GenomeIndex,
}

/// The four oriented buffers used by C++ `Read` in `GenomeHit` methods.
/// Sequence bytes are C++ `BTDnaString` codes (`A=0`, `C=1`, `G=2`,
/// `T=3`, `N=4`); quality bytes retain their Phred+33 representation.
#[derive(Clone, Copy, Debug)]
pub struct GenomeHitRead<'a> {
    pub forward: &'a [u8],
    pub reverse_complement: &'a [u8],
    pub qualities: &'a [u8],
    pub reverse_qualities: &'a [u8],
}

pub(crate) fn cxx_quality_len_is_valid(read_len: usize, quality_len: usize) -> bool {
    quality_len == read_len || read_len.checked_add(1) == Some(quality_len)
}

impl<'a> GenomeHitRead<'a> {
    pub fn new(
        forward: &'a [u8],
        reverse_complement: &'a [u8],
        qualities: &'a [u8],
        reverse_qualities: &'a [u8],
    ) -> Self {
        assert_eq!(forward.len(), reverse_complement.len());
        assert!(cxx_quality_len_is_valid(forward.len(), qualities.len()));
        assert_eq!(qualities.len(), reverse_qualities.len());
        assert!(forward.iter().all(|base| *base <= 4));
        assert!(reverse_complement.iter().all(|base| *base <= 4));
        assert!(qualities.iter().all(|quality| *quality >= 33));
        assert!(reverse_qualities.iter().all(|quality| *quality >= 33));
        Self {
            forward,
            reverse_complement,
            qualities,
            reverse_qualities,
        }
    }

    /// Borrow buffers owned by a C++ `Read::finalize()` equivalent.
    pub(crate) fn from_finalized_cpp_read(
        forward: &'a [u8],
        reverse_complement: &'a [u8],
        qualities: &'a [u8],
        reverse_qualities: &'a [u8],
    ) -> Self {
        debug_assert_eq!(forward.len(), reverse_complement.len());
        debug_assert!(cxx_quality_len_is_valid(forward.len(), qualities.len()));
        debug_assert_eq!(qualities.len(), reverse_qualities.len());
        debug_assert!(forward.iter().all(|base| *base <= 4));
        debug_assert!(reverse_complement.iter().all(|base| *base <= 4));
        debug_assert!(qualities.iter().all(|quality| *quality >= 33));
        debug_assert!(reverse_qualities.iter().all(|quality| *quality >= 33));
        Self {
            forward,
            reverse_complement,
            qualities,
            reverse_qualities,
        }
    }

    pub fn len(self) -> GenomeIndex {
        self.forward
            .len()
            .try_into()
            .expect("C++ Read length exceeds index_t")
    }

    fn oriented(self, orientation: Orientation) -> (&'a [u8], &'a [u8]) {
        match orientation {
            Orientation::Forward => (self.forward, self.qualities),
            Orientation::ReverseComplement => (self.reverse_complement, self.reverse_qualities),
        }
    }
}

/// Calls made by C++ `GenomeHit` into `Scoring`.
pub trait GenomeHitScoring {
    fn score(&self, read_base: u8, reference_mask: u8, phred_quality: u8) -> i64;
    fn soft_clip_penalty(&self, ascii_quality: u8) -> i64;
    fn match_bonus(&self) -> i64;
    fn read_gap_open(&self) -> i64;
    fn read_gap_extend(&self) -> i64;
    fn reference_gap_open(&self) -> i64;
    fn reference_gap_extend(&self) -> i64;
    fn gap_barrier(&self) -> i32;
    fn canonical_splice_penalty(&self, intron_len: u32) -> i64;
    fn noncanonical_splice_penalty(&self, intron_len: u32) -> i64;
    fn conflicting_splice_penalty(&self) -> i64;
    fn max_read_gaps(&self, minimum_score: i64, read_len: usize) -> i32;
    fn max_reference_gaps(&self, minimum_score: i64, read_len: usize) -> i32;
}

/// C++ `SpliceSiteDB::probscore` dependency.
pub trait SpliceProbability {
    fn probability_score(&self, donor_sequence: i64, acceptor_sequence: i64) -> f32;
}

/// C++ `BitPairReference` operations used by `combineWith` and `extend`.
pub trait GenomeReference {
    fn reference_count(&self) -> GenomeIndex;
    fn approximate_len(&self, reference_id: GenomeIndex) -> GenomeIndex;
    fn stretch(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
    ) -> Vec<u8>;
    fn stretch_into(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) {
        let stretch = self.stretch(reference_id, reference_offset, len);
        destination.clear();
        destination.extend(stretch);
    }
    fn stretch_append(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) {
        let stretch = self.stretch(reference_id, reference_offset, len);
        destination.extend(stretch);
    }
    fn stretch_into_slice(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        destination: &mut [u8],
    ) {
        let stretch = self.stretch(reference_id, reference_offset, destination.len());
        destination.copy_from_slice(&stretch);
    }
    fn stretch_cushioned_into(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) -> usize {
        let scratch_len = len
            .checked_add(16)
            .expect("C++ reference stretch scratch length overflow");
        destination.resize(scratch_len, 4);
        self.stretch_cushioned_into_at(reference_id, reference_offset, len, destination, 0)
    }
    fn stretch_cushioned_into_at(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut [u8],
        destination_origin: usize,
    ) -> usize {
        let scratch_len = len
            .checked_add(16)
            .expect("C++ reference stretch scratch length overflow");
        let destination_end = destination_origin
            .checked_add(scratch_len)
            .expect("C++ reference stretch destination overflow");
        let scratch = destination
            .get_mut(destination_origin..destination_end)
            .expect("C++ reference stretch destination is too short");
        if len == 0 {
            return 0;
        }
        self.stretch_into_slice(reference_id, reference_offset, &mut scratch[4..4 + len]);
        4
    }
    fn base(&self, reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8;
}

/// Exact adapter point for the ordered ALT lower-bound scan in C++
/// `GenomeHit::combineWith`.
pub trait SingleSnpLookup {
    fn single_snp_id(&self, joined_position: GenomeIndex, read_base: u8) -> Option<u32>;
}

/// Worker-local scratch owned by C++ `SharedTempVars` and reused by
/// `GenomeHit::combineWith`.
#[derive(Debug, Default)]
pub(crate) struct GenomeHitCombineWorkspace {
    reference_buffer: Vec<u8>,
    other_reference_buffer: Vec<u8>,
    prefix_scores: Vec<i64>,
    suffix_scores: Vec<i64>,
}

impl SingleSnpLookup for () {
    fn single_snp_id(&self, _joined_position: GenomeIndex, _read_base: u8) -> Option<u32> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenomeHitPolicy {
    pub min_k_local: GenomeIndex,
    pub min_intron_len: GenomeIndex,
    pub max_intron_len: GenomeIndex,
    pub min_anchor_len: GenomeIndex,
    pub min_anchor_len_noncanonical: GenomeIndex,
}

/// C++ `calculateScore`'s complete assessment of one novel splice.
///
/// This is crate-visible so projected alignment paths can use the same
/// effective-anchor and invalidation rules as a materialized `GenomeHit`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NovelSpliceAssessment {
    pub effective_left_anchor_len: i64,
    pub effective_right_anchor_len: i64,
    pub shorter_anchor_len: u32,
    pub maximum_intron_len: u32,
    pub splice_probability: Option<f32>,
    pub splice_probability_threshold: Option<f32>,
    pub intron_too_long: bool,
    pub splice_probability_too_low: bool,
    pub short_anchor_invalidation_count: usize,
}

impl NovelSpliceAssessment {
    pub fn min_i32_penalty_count(self) -> usize {
        usize::from(self.intron_too_long)
            + usize::from(self.splice_probability_too_low)
            + self.short_anchor_invalidation_count
    }

    pub(crate) fn score_penalty(self) -> i64 {
        let count = i64::try_from(self.min_i32_penalty_count())
            .expect("novel splice penalty count exceeds C++ int64_t");
        CXX_MIN_I32
            .checked_mul(count)
            .expect("novel splice penalties overflow C++ int64_t")
    }
}

/// C++ `GraphPolicy` state carried by graph-aware alignment orchestration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphPolicy {
    pub max_alts_tried: usize,
    pub use_haplotype: bool,
    pub haplotype_only: bool,
    pub enable_codis: bool,
}

impl GraphPolicy {
    pub const fn new(
        max_alts_tried: usize,
        use_haplotype: bool,
        haplotype_only: bool,
        enable_codis: bool,
    ) -> Self {
        Self {
            max_alts_tried,
            use_haplotype,
            haplotype_only,
            enable_codis,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownSpliceSite {
    pub left: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtensionDirection {
    Left,
    Right,
}

/// One source-equivalent call to C++ `GenomeHit::alignWithALTs`.
pub struct AltExtensionRequest<'a> {
    pub joined_offset: GenomeIndex,
    pub sequence: &'a [u8],
    pub base_read_offset: GenomeIndex,
    pub read_offset: GenomeIndex,
    pub read_len: GenomeIndex,
    pub reference_id: GenomeIndex,
    pub reference_offset: i64,
    pub reference_len: GenomeIndex,
    pub direction: ExtensionDirection,
    pub edits: &'a mut CppEList128<Edit>,
    pub haplotype_cursors: &'a mut CppEList128<HaplotypeCursor>,
    /// Whether C++ receives a non-null `candidate_edits` pointer for this call.
    pub collect_candidate_edits: bool,
    pub max_mismatches: GenomeIndex,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AltExtensionResult {
    pub aligned_len: GenomeIndex,
    pub reference_ns: GenomeIndex,
}

/// Identity of the ALT inputs retained by an [`AltExtensionEngine`].
///
/// Engines that own alignment-wide ALT state can expose this value so callers
/// can reject a split C++ `ALTDB`/`GraphPolicy` context before alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AltExtensionContext {
    alts_data: *const (),
    alts_len: usize,
    index_word_width: usize,
    graph_policy: GraphPolicy,
}

impl AltExtensionContext {
    pub fn new<I: IndexWord>(alts: &[RuntimeAlt<I>], graph_policy: GraphPolicy) -> Self {
        Self {
            alts_data: alts.as_ptr().cast(),
            alts_len: alts.len(),
            index_word_width: I::WIDTH,
            graph_policy,
        }
    }
}

/// Runtime adapter for C++ `alignWithALTs`. For a left extension, newly
/// generated edits must be inserted at the beginning exactly as the C++
/// routine does; right-extension edits are appended.
pub trait AltExtensionEngine {
    /// Return the retained ALT input identity when the engine can prove it.
    /// Implementations that do not retain ALT state may use the default.
    fn alt_extension_context(&self) -> Option<AltExtensionContext> {
        None
    }

    /// Visit the candidate lists retained by the most recent collecting call.
    fn visit_candidate_edits(&self, _visitor: &mut dyn FnMut(&[Edit])) {}

    fn align_with_alts(&mut self, request: AltExtensionRequest<'_>) -> AltExtensionResult;
}

fn assert_alt_extension_context<I, E>(
    alts: &[RuntimeAlt<I>],
    graph_policy: GraphPolicy,
    alt_engine: &E,
) where
    I: IndexWord,
    E: AltExtensionEngine,
{
    if let Some(engine_context) = alt_engine.alt_extension_context() {
        assert_eq!(
            engine_context,
            AltExtensionContext::new(alts, graph_policy),
            "ALT extension engine context differs from adjustWithALT inputs"
        );
    }
}

/// Inputs to the static C++ `GenomeHit::adjustWithALT` path used by
/// `getAnchorHits` after a seed coordinate has been retrieved.
pub struct SeedAltAdjustmentRequest<'read, 'alts, I: IndexWord> {
    pub read: GenomeHitRead<'read>,
    pub orientation: Orientation,
    pub read_span: ReadSpan,
    pub reference: ReferencePosition,
    pub linear_fm: bool,
    pub off_rate: i32,
    pub alts: &'alts [RuntimeAlt<I>],
    pub graph_policy: GraphPolicy,
}

/// C++ returns the `found` value from the final splice-offset iteration, while
/// callers also observe the independent change in `genomeHits.size()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeedAltAdjustmentResult {
    pub found: bool,
    pub genome_hits_added: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenomeHitExtension {
    pub left: GenomeIndex,
    pub right: GenomeIndex,
}

impl GenomeHitExtension {
    pub const fn extended(self) -> bool {
        self.left > 0 || self.right > 0
    }
}

/// Owned value state for the non-runtime portion of C++ `GenomeHit`.
///
/// Edits remain in caller-supplied C++ order. `PartialEq` is full Rust value
/// equality; [`GenomeHit::cxx_eq`] reproduces the narrower C++ operator.
#[derive(Clone, Debug, PartialEq)]
pub struct GenomeHit {
    pub orientation: Orientation,
    pub read_span: ReadSpan,
    pub trims: Trims,
    pub reference: ReferencePosition,
    pub repeat: bool,
    pub edits: PooledCppEList128<Edit>,
    pub haplotype_cursors: PooledCppEList128<HaplotypeCursor>,
    pub score: GenomeHitScore,
    pub hit_count: GenomeIndex,
}

/// Operations used by static C++ `GenomeHit::adjustWithALT` on its
/// `EList<GenomeHit>` destination.
pub trait GenomeHitListOwner {
    fn as_slice(&self) -> &[GenomeHit];
    fn as_mut_slice(&mut self) -> &mut [GenomeHit];
    fn push_initialized(
        &mut self,
        orientation: Orientation,
        read_span: ReadSpan,
        reference: ReferencePosition,
    ) -> usize;
    fn push_cxx_assign(&mut self, source_index: usize) -> usize;
    fn pop_back(&mut self);

    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn get(&self, index: usize) -> Option<&GenomeHit> {
        self.as_slice().get(index)
    }

    fn get_mut(&mut self, index: usize) -> Option<&mut GenomeHit> {
        self.as_mut_slice().get_mut(index)
    }
}

impl GenomeHitListOwner for Vec<GenomeHit> {
    fn as_slice(&self) -> &[GenomeHit] {
        self
    }

    fn as_mut_slice(&mut self) -> &mut [GenomeHit] {
        self
    }

    fn push_initialized(
        &mut self,
        orientation: Orientation,
        read_span: ReadSpan,
        reference: ReferencePosition,
    ) -> usize {
        let index = self.len();
        self.push(GenomeHit::new(
            orientation,
            read_span,
            Trims::default(),
            reference,
            Vec::new(),
        ));
        index
    }

    fn push_cxx_assign(&mut self, source_index: usize) -> usize {
        let copy = self[source_index].cxx_copy();
        let index = self.len();
        self.push(copy);
        index
    }

    fn pop_back(&mut self) {
        self.pop().expect("C++ EList::pop_back requires a value");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CombineScoreChecks {
    BothScored,
    FreshLeftSeed,
    FreshRightSeed,
}

impl CombineScoreChecks {
    const fn check_left(self) -> bool {
        matches!(self, Self::BothScored)
    }

    const fn check_right(self) -> bool {
        matches!(self, Self::BothScored)
    }
}

impl GenomeHit {
    pub(crate) fn cxx_default_slot() -> Self {
        Self {
            orientation: Orientation::ReverseComplement,
            read_span: ReadSpan::new(GenomeIndex::MAX, GenomeIndex::MAX),
            trims: Trims::default(),
            reference: ReferencePosition::new(GenomeIndex::MAX, GenomeIndex::MAX, GenomeIndex::MAX),
            repeat: false,
            edits: PooledCppEList128::default(),
            haplotype_cursors: PooledCppEList128::default(),
            score: GenomeHitScore {
                alignment: i64::MIN,
                local: i64::MIN,
                splice: 0.0,
            },
            hit_count: 1,
        }
    }

    pub(crate) fn cxx_init(
        &mut self,
        orientation: Orientation,
        read_span: ReadSpan,
        trims: Trims,
        reference: ReferencePosition,
        repeat: bool,
    ) {
        self.orientation = orientation;
        self.read_span = read_span;
        self.trims = trims;
        self.reference = reference;
        self.repeat = repeat;
        self.edits.clear();
        self.haplotype_cursors.clear();
        self.score = GenomeHitScore::default();
        self.hit_count = 1;
    }

    pub fn new(
        orientation: Orientation,
        read_span: ReadSpan,
        trims: Trims,
        reference: ReferencePosition,
        edits: Vec<Edit>,
    ) -> Self {
        let mut cxx_edits = CppEList128::default();
        cxx_edits.assign_from_slice(&edits);
        Self {
            orientation,
            read_span,
            trims,
            reference,
            repeat: false,
            edits: PooledCppEList128::from_payload(cxx_edits),
            haplotype_cursors: PooledCppEList128::from_payload(CppEList128::default()),
            score: GenomeHitScore::default(),
            hit_count: 1,
        }
    }

    /// Reproduce the C++ `GenomeHit` copy constructor and assignment operator.
    /// Both copy the alignment payload through `init()` and reset `_hitcount`.
    pub fn cxx_copy(&self) -> Self {
        let mut copied = Self::new(
            self.orientation,
            self.read_span,
            self.trims,
            self.reference,
            Vec::new(),
        );
        copied.cxx_assign_from(self);
        copied
    }

    /// Reproduce C++ `GenomeHit::operator=` while retaining the destination
    /// payload allocations owned by an already-constructed outer `EList` slot.
    pub(crate) fn cxx_assign_from(&mut self, other: &Self) {
        if std::ptr::eq(self, other) {
            return;
        }
        self.orientation = other.orientation;
        self.read_span = other.read_span;
        self.trims = other.trims;
        self.reference = other.reference;
        self.repeat = other.repeat;
        self.edits.assign_from_slice(&other.edits);
        self.haplotype_cursors
            .assign_from_slice(&other.haplotype_cursors);
        self.score = other.score;
        self.hit_count = 1;
    }

    /// Reproduce C++ `GenomeHit::operator==`.
    ///
    /// Joined-reference state, haplotype cursors, all scores, repeat state,
    /// and hit count are ignored. Corresponding read gaps compare equal solely
    /// by being read gaps; corresponding reference gaps behave the same way.
    /// Every other edit delegates to [`Edit::cxx_eq`].
    pub fn cxx_eq(&self, other: &Self) -> bool {
        if self.orientation != other.orientation
            || self.read_span != other.read_span
            || self.reference.id != other.reference.id
            || self.reference.offset != other.reference.offset
            || self.trims != other.trims
            || self.edits.len() != other.edits.len()
        {
            return false;
        }

        self.edits
            .iter()
            .zip(other.edits.iter())
            .all(|(edit, other_edit)| match edit.kind {
                EditKind::ReadGap => other_edit.kind == EditKind::ReadGap,
                EditKind::ReferenceGap => other_edit.kind == EditKind::ReferenceGap,
                _ => edit.cxx_eq(other_edit),
            })
    }

    /// Port of C++ `GenomeHit::reverse`, used when a repeat instance is
    /// represented on the opposite genomic strand.
    pub fn reverse_repeat_alignment(&mut self, read_len: GenomeIndex) {
        self.orientation = match self.orientation {
            Orientation::Forward => Orientation::ReverseComplement,
            Orientation::ReverseComplement => Orientation::Forward,
        };
        let end = self
            .trims
            .five_prime
            .checked_add(self.read_span.offset)
            .and_then(|value| value.checked_add(self.read_span.len))
            .expect("repeat reverse read end overflow");
        assert!(end <= read_len);
        self.read_span.offset = read_len - end;
        std::mem::swap(&mut self.trims.five_prime, &mut self.trims.three_prime);
        let read_len = usize::try_from(read_len).expect("repeat reverse read length exceeds usize");
        Edit::invert_positions(&mut self.edits, read_len, false);
        Edit::complement_bases(&mut self.edits);
    }

    /// Exact orchestration performed by the static C++ `adjustWithALT` call
    /// reached from `getAnchorHits`. The ALT alignment itself remains behind
    /// [`AltExtensionEngine`].
    pub fn adjust_seed_with_alts<I, E, O>(
        request: SeedAltAdjustmentRequest<'_, '_, I>,
        genome_hits: &mut O,
        alt_engine: &mut E,
    ) -> SeedAltAdjustmentResult
    where
        I: IndexWord,
        E: AltExtensionEngine,
        O: GenomeHitListOwner,
    {
        let SeedAltAdjustmentRequest {
            read,
            orientation,
            read_span,
            reference,
            linear_fm,
            off_rate,
            alts,
            graph_policy,
        } = request;
        assert!(read_span.len > 0, "seed GenomeHit length must be positive");
        assert!(
            read_span.end() <= read.len(),
            "seed GenomeHit lies outside the read"
        );

        let initial_genome_hit_count = genome_hits.len();
        if linear_fm {
            genome_hits.push_initialized(orientation, read_span, reference);
            return SeedAltAdjustmentResult {
                found: true,
                genome_hits_added: 1,
            };
        }
        assert_alt_extension_context(alts, graph_policy, alt_engine);

        let width = graph_offset_width(off_rate);
        let splice_start = reference.joined_offset.saturating_sub(width);
        let splice_end = reference
            .joined_offset
            .checked_add(width)
            .expect("seed splice-offset window overflow");
        let splice_offsets = find_splice_offsets(false, alts, splice_start, splice_end);
        assert!(!splice_offsets.is_empty());
        let (sequence, _) = read.oriented(orientation);
        let mut found = false;

        for splice_offset in splice_offsets {
            let splice_reference_offset =
                apply_required_offset::<I>(reference.offset, splice_offset);
            let splice_joined_offset =
                apply_required_offset::<I>(reference.joined_offset, splice_offset);
            let previous_genome_hit_count = genome_hits.len();
            let primary_index = genome_hits.push_initialized(
                orientation,
                read_span,
                ReferencePosition::new(reference.id, splice_reference_offset, splice_joined_offset),
            );
            debug_assert_eq!(primary_index, previous_genome_hit_count);

            let offset_start = splice_joined_offset.saturating_sub(width);
            let offset_end = splice_joined_offset
                .checked_add(width)
                .expect("seed indel-offset window overflow");
            let (mut offset_differences, single_offset_count) =
                find_offset_differences(false, alts, offset_start, offset_end);
            cap_offset_differences(&mut offset_differences, single_offset_count, graph_policy);

            let original_joined_offset = splice_joined_offset;
            let original_reference_offset = splice_reference_offset;
            let mut found_primary = false;
            for offset_difference in offset_differences {
                if found_primary {
                    break;
                }
                let Some((adjusted_joined_offset, adjusted_reference_offset)) =
                    apply_optional_seed_offset(
                        original_joined_offset,
                        original_reference_offset,
                        offset_difference,
                    )
                else {
                    continue;
                };

                let alignment_result = {
                    let primary = genome_hits
                        .get_mut(primary_index)
                        .expect("C++ primary GenomeHit slot must remain active");
                    primary.reference.joined_offset = adjusted_joined_offset;
                    primary.reference.offset = adjusted_reference_offset;
                    primary.edits.clear();
                    let request_reference_offset = cxx_index_to_int(adjusted_reference_offset);
                    alt_engine.align_with_alts(AltExtensionRequest {
                        joined_offset: adjusted_joined_offset,
                        sequence,
                        base_read_offset: read_span.offset,
                        read_offset: read_span.offset,
                        read_len: read_span.len,
                        reference_id: reference.id,
                        reference_offset: i64::from(request_reference_offset),
                        reference_len: read_span
                            .len
                            .checked_add(10)
                            .expect("seed ALT reference length overflow"),
                        direction: ExtensionDirection::Right,
                        edits: &mut primary.edits,
                        haplotype_cursors: &mut primary.haplotype_cursors,
                        collect_candidate_edits: true,
                        max_mismatches: 0,
                    })
                };

                if alignment_result.aligned_len == read_span.len {
                    found_primary = true;
                    if genome_hits.as_slice()[..primary_index]
                        .iter()
                        .any(|existing| {
                            existing.cxx_eq(
                                genome_hits
                                    .get(primary_index)
                                    .expect("C++ primary GenomeHit slot must remain active"),
                            )
                        })
                    {
                        found_primary = false;
                        continue;
                    }

                    alt_engine.visit_candidate_edits(&mut |edits| {
                        let source_index = genome_hits
                            .len()
                            .checked_sub(1)
                            .expect("C++ candidate GenomeHit requires a source slot");
                        let candidate_index = genome_hits.push_cxx_assign(source_index);
                        genome_hits
                            .get_mut(candidate_index)
                            .expect("C++ candidate GenomeHit slot must remain active")
                            .edits
                            .assign_from_slice(edits);
                        if genome_hits.as_slice()[..candidate_index]
                            .iter()
                            .any(|existing| {
                                existing.cxx_eq(
                                    genome_hits
                                        .get(candidate_index)
                                        .expect("C++ candidate GenomeHit slot must remain active"),
                                )
                            })
                        {
                            genome_hits.pop_back();
                        }
                    });
                } else {
                    genome_hits
                        .get_mut(primary_index)
                        .expect("C++ primary GenomeHit slot must remain active")
                        .edits
                        .clear();
                }
            }

            if !found_primary {
                debug_assert_eq!(genome_hits.len(), primary_index + 1);
                genome_hits.pop_back();
            }
            found = genome_hits.len() > previous_genome_hit_count;
        }

        SeedAltAdjustmentResult {
            found,
            genome_hits_added: genome_hits.len() - initial_genome_hit_count,
        }
    }

    /// Exact orchestration of the member C++ `GenomeHit::adjustWithALT`.
    ///
    /// Unlike [`Self::adjust_seed_with_alts`], this mutates only the current
    /// hit. Candidate edit vectors are requested from `alignWithALTs` but are
    /// not materialized as additional `GenomeHit` values.
    pub fn adjust_with_alts<I, E>(
        &mut self,
        read: &GenomeHitRead<'_>,
        linear_fm: bool,
        off_rate: i32,
        alts: &[RuntimeAlt<I>],
        graph_policy: GraphPolicy,
        alt_engine: &mut E,
    ) -> bool
    where
        I: IndexWord,
        E: AltExtensionEngine,
    {
        if linear_fm {
            return true;
        }

        assert!(self.read_span.len > 0, "GenomeHit length must be positive");
        assert!(
            self.read_span.end() <= read.len(),
            "GenomeHit lies outside the read"
        );
        assert_alt_extension_context(alts, graph_policy, alt_engine);

        let width = graph_offset_width(off_rate);
        let offset_start = self.reference.joined_offset.saturating_sub(width);
        let offset_end = self
            .reference
            .joined_offset
            .checked_add(width)
            .expect("member ALT offset window overflow");
        let (mut offset_differences, single_offset_count) =
            find_offset_differences(false, alts, offset_start, offset_end);
        cap_offset_differences(&mut offset_differences, single_offset_count, graph_policy);
        assert_eq!(offset_differences.first(), Some(&(0, 0)));

        let (sequence, _) = (*read).oriented(self.orientation);
        let original_joined_offset = self.reference.joined_offset;
        let original_reference_offset = self.reference.offset;
        let mut found = false;

        for offset_difference in offset_differences {
            if found {
                break;
            }
            let Some((joined_offset, reference_offset)) = apply_optional_seed_offset(
                original_joined_offset,
                original_reference_offset,
                offset_difference,
            ) else {
                continue;
            };

            self.reference.joined_offset = joined_offset;
            self.reference.offset = reference_offset;
            let request_reference_offset = cxx_index_to_int(reference_offset);
            let alignment_result = alt_engine.align_with_alts(AltExtensionRequest {
                joined_offset,
                sequence,
                base_read_offset: self.read_span.offset,
                read_offset: self.read_span.offset,
                read_len: self.read_span.len,
                reference_id: self.reference.id,
                reference_offset: i64::from(request_reference_offset),
                reference_len: self
                    .read_span
                    .len
                    .checked_add(10)
                    .expect("member ALT reference length overflow"),
                direction: ExtensionDirection::Right,
                edits: &mut self.edits,
                haplotype_cursors: &mut self.haplotype_cursors,
                collect_candidate_edits: true,
                max_mismatches: 0,
            });

            if alignment_result.aligned_len == self.read_span.len {
                found = true;
            } else {
                self.edits.clear();
            }
        }

        found
    }

    /// Member `adjustWithALT` fast path for a freshly initialized exact seed.
    /// The member API never exposes candidate edit alternatives, so an exact
    /// non-N match to the linear reference proves the same empty-edit result.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adjust_fresh_with_alts_exact_reference<I, E, R>(
        &mut self,
        read: &GenomeHitRead<'_>,
        linear_fm: bool,
        off_rate: i32,
        alts: &[RuntimeAlt<I>],
        graph_policy: GraphPolicy,
        alt_engine: &mut E,
        reference: &R,
        reference_scratch: &mut Vec<u8>,
    ) -> bool
    where
        I: IndexWord,
        E: AltExtensionEngine,
        R: GenomeReference + ?Sized,
    {
        if linear_fm {
            return true;
        }

        assert!(self.read_span.len > 0, "GenomeHit length must be positive");
        assert!(
            self.read_span.end() <= read.len(),
            "GenomeHit lies outside the read"
        );
        assert!(self.edits.is_empty(), "fresh GenomeHit edits must be empty");
        assert!(
            self.haplotype_cursors.is_empty(),
            "fresh GenomeHit haplotype cursors must be empty"
        );
        assert_alt_extension_context(alts, graph_policy, alt_engine);

        let reference_end = self.reference.offset.checked_add(self.read_span.len);
        if reference_end.is_some_and(|end| end <= reference.approximate_len(self.reference.id)) {
            let read_start = to_usize(self.read_span.offset, "fresh ALT read offset");
            let read_len = to_usize(self.read_span.len, "fresh ALT read length");
            let read_end = read_start
                .checked_add(read_len)
                .expect("fresh ALT read end overflow");
            let (sequence, _) = (*read).oriented(self.orientation);
            let read_bases = &sequence[read_start..read_end];
            reference_scratch.resize(read_len, 4);
            reference.stretch_into_slice(
                self.reference.id,
                self.reference.offset,
                reference_scratch,
            );
            debug_assert!(reference_scratch.iter().all(|base| *base <= 4));
            if read_bases
                .iter()
                .zip(reference_scratch.iter())
                .all(|(read_base, reference_base)| *read_base < 4 && read_base == reference_base)
            {
                return true;
            }
        }

        self.adjust_with_alts(read, linear_fm, off_rate, alts, graph_policy, alt_engine)
    }

    /// Return the left partial alignment up to, but not including, the first
    /// splice, gap, or ALT-owned mismatch.
    pub fn left_segment(&self) -> HitSegment {
        let len = self
            .edits
            .iter()
            .find(|edit| is_segment_barrier(edit))
            .map_or(self.read_span.len, |edit| GenomeIndex::from(edit.pos));
        assert!(
            len <= self.read_span.len,
            "GenomeHit left barrier lies outside the read span"
        );

        HitSegment {
            read_span: ReadSpan::new(self.read_span.offset, len),
            reference_offset: self.reference.offset,
        }
    }

    /// Return the right partial alignment beginning at the last splice, gap,
    /// or ALT-owned mismatch.
    ///
    /// C++ excludes a reference-gap read base and an ALT-owned mismatch from
    /// the right segment. A splice or read gap consumes no read base at the
    /// barrier, so its position remains included in the right segment.
    pub fn right_segment(&self) -> HitSegment {
        let Some(barrier) = self
            .edits
            .iter()
            .rev()
            .find(|edit| is_segment_barrier(edit))
        else {
            return HitSegment {
                read_span: self.read_span,
                reference_offset: self.reference.offset,
            };
        };

        assert!(
            GenomeIndex::from(barrier.pos) < self.read_span.len,
            "GenomeHit right barrier lies outside the read span"
        );
        let mut read_offset = self
            .read_span
            .offset
            .checked_add(GenomeIndex::from(barrier.pos))
            .expect("GenomeHit right segment read offset overflow");
        let mut len = self.read_span.len - GenomeIndex::from(barrier.pos);

        if matches!(barrier.kind, EditKind::ReferenceGap | EditKind::Mismatch) {
            read_offset = read_offset
                .checked_add(1)
                .expect("GenomeHit right segment read offset overflow");
            len = len
                .checked_sub(1)
                .expect("GenomeHit right segment length underflow");
            if barrier.kind == EditKind::ReferenceGap {
                assert!(
                    len > 0,
                    "C++ getRight requires a read base after a reference gap"
                );
            }
        }

        let reference_offset = self
            .right_ref_end()
            .checked_sub(len)
            .expect("GenomeHit right segment reference offset underflow");

        HitSegment {
            read_span: ReadSpan::new(read_offset, len),
            reference_offset,
        }
    }

    /// Return the exclusive reference coordinate at the right end of the hit.
    pub fn right_ref_end(&self) -> GenomeIndex {
        let mut end = self
            .reference
            .offset
            .checked_add(self.read_span.len)
            .expect("GenomeHit reference end overflow");

        for edit in self.edits.iter() {
            end = match edit.kind {
                EditKind::Splice => end
                    .checked_add(GenomeIndex::from(edit.splice_len))
                    .expect("GenomeHit splice length overflows reference end"),
                EditKind::ReadGap => end
                    .checked_add(1)
                    .expect("GenomeHit read gap overflows reference end"),
                EditKind::ReferenceGap => end
                    .checked_sub(1)
                    .expect("GenomeHit reference gap underflows reference end"),
                EditKind::Mismatch | EditKind::Snp => end,
            };
        }

        end
    }

    /// Exact port of C++ `GenomeHit::trim5`.
    ///
    /// C++ requires the trim to equal `_rdoff` and the previous `_trim5` to
    /// be zero. It then assigns only `_trim5` and recalculates every score
    /// component from the complete hit.
    pub fn trim5<S, P>(
        &mut self,
        trim5: GenomeIndex,
        read: &GenomeHitRead<'_>,
        splice_probability: &P,
        scoring: &S,
        policy: GenomeHitPolicy,
    ) where
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        assert_eq!(self.read_span.offset, trim5);
        assert_eq!(self.trims.five_prime, 0);
        self.trims.five_prime = trim5;
        self.calculate_score(read, splice_probability, scoring, policy);
    }

    /// Exact port of C++ `GenomeHit::trim3`.
    ///
    /// C++ overwrites only `_trim3`: the read span, reference position,
    /// edits, and haplotype cursors remain attached to the same alignment.
    /// It then recalculates every score component from the complete hit.
    pub fn trim3<S, P>(
        &mut self,
        trim3: GenomeIndex,
        read: &GenomeHitRead<'_>,
        splice_probability: &P,
        scoring: &S,
        policy: GenomeHitPolicy,
    ) where
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        self.trims.three_prime = trim3;
        self.calculate_score(read, splice_probability, scoring, policy);
    }

    /// Exact port of C++ `GenomeHit::replace_edits_with_alts`.
    pub fn replace_edits_with_alts<I, S, P, R>(
        &mut self,
        read: &GenomeHitRead<'_>,
        alts: &[RuntimeAlt<I>],
        splice_probability: &P,
        scoring: &S,
        policy: GenomeHitPolicy,
        reference: &R,
    ) where
        I: IndexWord,
        S: GenomeHitScoring,
        P: SpliceProbability,
        R: GenomeReference + ?Sized,
    {
        assert!(self.read_span.len < cxx_index_max::<I>());
        if alts.is_empty() {
            return;
        }
        if self.edits.is_empty() {
            return;
        }

        let joined_offset = cxx_index_value::<I>(self.reference.joined_offset, "joined offset");
        let mut offset = 0_i32;
        let mut index = 0;
        while index < self.edits.len() {
            let mut next_index = index + 1;
            let edit = self.edits[index];
            if edit.kind == EditKind::Splice {
                debug_assert!(false, "C++ replace_edits_with_alts rejects splice edits");
            } else if matches!(edit.kind, EditKind::ReadGap | EditKind::ReferenceGap) {
                while next_index < self.edits.len() && self.edits[next_index].kind == edit.kind {
                    next_index += 1;
                }
            }

            if edit.alt_id.is_none() {
                let comparison_position =
                    cxx_alt_comparison_position::<I>(joined_offset, edit.pos, offset);
                let mut alt_index = alt_lower_bound(alts, comparison_position);
                while alt_index < alts.len() {
                    let alt = &alts[alt_index];
                    if alt_position(alt) > comparison_position {
                        break;
                    }
                    if edit.kind == EditKind::Mismatch {
                        if !alt.is_mismatch() {
                            alt_index += 1;
                            continue;
                        }
                        let alt_base = b"ACGT"[usize::try_from(alt.seq)
                            .expect("C++ ALT SNP sequence exceeds host usize")];
                        if alt_base == edit.qchr {
                            self.edits[index].alt_id =
                                Some(u32::try_from(alt_index).expect("runtime ALT ID exceeds u32"));
                            break;
                        }
                    } else {
                        let gap = next_index - index;
                        if edit.kind == EditKind::ReadGap {
                            if !alt.is_deletion() {
                                alt_index += 1;
                                continue;
                            }
                            if alt_len(alt) == gap as GenomeIndex {
                                let alt_id =
                                    u32::try_from(alt_index).expect("runtime ALT ID exceeds u32");
                                for grouped_edit in &mut self.edits[index..next_index] {
                                    grouped_edit.alt_id = Some(alt_id);
                                }
                                break;
                            }
                        } else {
                            assert_eq!(edit.kind, EditKind::ReferenceGap);
                            if !alt.is_insertion() {
                                alt_index += 1;
                                continue;
                            }
                            if alt_len(alt) == gap as GenomeIndex {
                                let mut sequence = 0_u64;
                                for grouped_edit in &self.edits[index..next_index] {
                                    sequence = (sequence << 2)
                                        | u64::from(ascii_dna_code(grouped_edit.qchr));
                                }
                                if alt.seq == sequence {
                                    let alt_id = u32::try_from(alt_index)
                                        .expect("runtime ALT ID exceeds u32");
                                    for grouped_edit in &mut self.edits[index..next_index] {
                                        grouped_edit.alt_id = Some(alt_id);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    alt_index += 1;
                }
            }

            if edit.kind == EditKind::Splice {
                offset = (offset as u32).wrapping_add(edit.splice_len) as i32;
            } else if matches!(edit.kind, EditKind::ReadGap | EditKind::ReferenceGap) {
                let gap = next_index - index;
                if edit.kind == EditKind::ReadGap {
                    assert!(joined_offset > gap as GenomeIndex);
                    offset = (offset as usize).wrapping_add(gap) as i32;
                } else {
                    offset = (offset as usize).wrapping_sub(gap) as i32;
                }
            }

            index = next_index;
        }

        let _ = reference;
        self.calculate_score(read, splice_probability, scoring, policy);
    }

    /// Exact port of C++ `GenomeHit::calculateScore`.
    pub fn calculate_score<S, P>(
        &mut self,
        read: &GenomeHitRead<'_>,
        splice_probability: &P,
        scoring: &S,
        policy: GenomeHitPolicy,
    ) -> i64
    where
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        let (sequence, qualities) = (*read).oriented(self.orientation);
        let read_len = read.len();
        debug_assert!(self.read_span.end() <= read_len);

        // These are source parameters even though this HISAT2 implementation
        // does not read them in calculateScore.
        let _ = (policy.min_k_local, policy.min_intron_len);

        let mut score = 0_i64;
        let mut splice_score = 0_f64;
        let local_score = 0_i64;
        let mut short_splices = 0_u64;
        let mut mismatches = 0_u64;
        let mut reference_offset_base = self.reference.offset as i64;
        let mut conflicting_splice_sites = false;
        let mut splice_sense = crate::edit::SpliceDirection::Unknown;

        for (index, edit) in self.edits.iter().enumerate() {
            debug_assert!(GenomeIndex::from(edit.pos) < self.read_span.len);
            match edit.kind {
                EditKind::Mismatch => {
                    if edit.alt_id.is_none() {
                        let ascii_quality = qualities[to_usize(
                            self.read_span.offset + GenomeIndex::from(edit.pos),
                            "mismatch quality index",
                        )];
                        debug_assert!(ascii_quality >= 33);
                        score += scoring.score(
                            ascii_dna_code(edit.qchr),
                            ascii_dna_mask(edit.chr),
                            ascii_quality - 33,
                        );
                        mismatches += 1;
                    }
                }
                EditKind::Splice => {
                    if !edit.known_splice {
                        let assessment = assess_novel_splice(
                            read_len,
                            self.read_span.offset,
                            self.trims,
                            &self.edits,
                            index,
                            policy,
                            splice_probability,
                        );
                        score += assessment.score_penalty();

                        if edit.alt_id.is_none() {
                            if edit.splice_direction.is_canonical() {
                                score -= scoring.canonical_splice_penalty(edit.splice_len);
                            } else {
                                score -= scoring.noncanonical_splice_penalty(edit.splice_len);
                            }
                        }

                        if assessment.shorter_anchor_len <= 15 {
                            short_splices += 1;
                            splice_score += f64::from(edit.splice_len);
                        }
                    }

                    if !conflicting_splice_sites {
                        if splice_sense == crate::edit::SpliceDirection::Unknown {
                            splice_sense = edit.splice_direction;
                        } else if edit.splice_direction != crate::edit::SpliceDirection::Unknown
                            && !splice_sense.same_sense(edit.splice_direction)
                        {
                            conflicting_splice_sites = true;
                        }
                    }

                    reference_offset_base += i64::from(edit.splice_len);
                }
                EditKind::ReadGap => {
                    let mut open = true;
                    if index > 0
                        && self.edits[index - 1].kind == EditKind::ReadGap
                        && self.edits[index - 1].pos == edit.pos
                    {
                        open = false;
                    }
                    if edit.alt_id.is_none() {
                        score -= if open {
                            scoring.read_gap_open()
                        } else {
                            scoring.read_gap_extend()
                        };
                    }
                    reference_offset_base += 1;
                }
                EditKind::ReferenceGap => {
                    let mut open = true;
                    if index > 0
                        && self.edits[index - 1].kind == EditKind::ReferenceGap
                        && self.edits[index - 1].pos + 1 == edit.pos
                    {
                        open = false;
                    }
                    if edit.alt_id.is_none() {
                        score -= if open {
                            scoring.reference_gap_open()
                        } else {
                            scoring.reference_gap_extend()
                        };
                    }
                    reference_offset_base -= 1;
                }
                EditKind::Snp => {
                    debug_assert!(false, "C++ GenomeHit::calculateScore rejects EDIT_TYPE_SNP")
                }
            }
        }
        let _ = reference_offset_base;

        // C++ intentionally indexes both trim loops from the beginning of the
        // oriented quality buffer.
        for index in 0..self.trims.five_prime {
            score -= scoring.soft_clip_penalty(qualities[to_usize(index, "5' trim index")]);
        }
        for index in 0..self.trims.three_prime {
            score -= scoring.soft_clip_penalty(qualities[to_usize(index, "3' trim index")]);
        }

        if conflicting_splice_sites {
            score -= scoring.conflicting_splice_penalty();
        }
        if short_splices > 1 {
            splice_score /= short_splices as f64;
        }

        debug_assert!(mismatches <= self.read_span.len);
        score += (self.read_span.len - mismatches) as i64 * scoring.match_bonus();

        self.score = GenomeHitScore {
            alignment: score,
            local: local_score,
            splice: splice_score,
        };
        let _ = sequence;
        score
    }

    /// Exact port of C++ `GenomeHit::compatibleWith`.
    pub fn compatible_with(
        &self,
        other: &Self,
        min_intron_len: GenomeIndex,
        max_intron_len: GenomeIndex,
        no_spliced_alignment: bool,
    ) -> bool {
        if std::ptr::eq(self, other) {
            return false;
        }
        if self.orientation != other.orientation || self.reference.id != other.reference.id {
            return false;
        }
        if self.read_span.offset > other.read_span.offset {
            return false;
        }
        if self.read_span.end() > other.read_span.end() {
            return false;
        }
        if self.reference.offset > other.reference.offset {
            return false;
        }

        let this_segment = self.right_segment();
        let other_segment = other.left_segment();
        if this_segment.read_span.offset > other_segment.read_span.offset {
            return false;
        }
        if this_segment.read_span.end() > other_segment.read_span.end() {
            return false;
        }
        if this_segment.reference_offset > other_segment.reference_offset {
            return false;
        }

        let reference_difference = other_segment.reference_offset - this_segment.reference_offset;
        let read_difference = other_segment.read_span.offset - this_segment.read_span.offset;
        let _ = min_intron_len;
        if !no_spliced_alignment
            && reference_difference
                > read_difference
                    .checked_add(max_intron_len)
                    .expect("compatibleWith intron bound overflow")
        {
            return false;
        }
        true
    }

    /// Exact port of the active branches in C++ `GenomeHit::combineWith`.
    pub fn combine_with<R, A, S, P>(
        &mut self,
        other: &Self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alternatives: &A,
        splice_probability: &P,
        scoring: &S,
        minimum_score: i64,
        policy: GenomeHitPolicy,
        known_splice_site: Option<KnownSpliceSite>,
        no_spliced_alignment: bool,
    ) -> bool
    where
        R: GenomeReference,
        A: SingleSnpLookup,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        let mut workspace = GenomeHitCombineWorkspace::default();
        self.combine_impl(
            other,
            read,
            reference,
            alternatives,
            splice_probability,
            scoring,
            minimum_score,
            policy,
            known_splice_site,
            no_spliced_alignment,
            CombineScoreChecks::BothScored,
            &mut workspace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine_with_fresh_left_seed_with_workspace<R, A, S, P>(
        &mut self,
        other: &Self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alternatives: &A,
        splice_probability: &P,
        scoring: &S,
        minimum_score: i64,
        policy: GenomeHitPolicy,
        known_splice_site: Option<KnownSpliceSite>,
        no_spliced_alignment: bool,
        workspace: &mut GenomeHitCombineWorkspace,
    ) -> bool
    where
        R: GenomeReference,
        A: SingleSnpLookup,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        self.combine_impl(
            other,
            read,
            reference,
            alternatives,
            splice_probability,
            scoring,
            minimum_score,
            policy,
            known_splice_site,
            no_spliced_alignment,
            CombineScoreChecks::FreshLeftSeed,
            workspace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine_with_fresh_right_seed_with_workspace<R, A, S, P>(
        &mut self,
        other: &Self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alternatives: &A,
        splice_probability: &P,
        scoring: &S,
        minimum_score: i64,
        policy: GenomeHitPolicy,
        known_splice_site: Option<KnownSpliceSite>,
        no_spliced_alignment: bool,
        workspace: &mut GenomeHitCombineWorkspace,
    ) -> bool
    where
        R: GenomeReference,
        A: SingleSnpLookup,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        self.combine_impl(
            other,
            read,
            reference,
            alternatives,
            splice_probability,
            scoring,
            minimum_score,
            policy,
            known_splice_site,
            no_spliced_alignment,
            CombineScoreChecks::FreshRightSeed,
            workspace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_impl<R, A, S, P>(
        &mut self,
        other: &Self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alternatives: &A,
        splice_probability: &P,
        scoring: &S,
        minimum_score: i64,
        policy: GenomeHitPolicy,
        known_splice_site: Option<KnownSpliceSite>,
        no_spliced_alignment: bool,
        score_checks: CombineScoreChecks,
        workspace: &mut GenomeHitCombineWorkspace,
    ) -> bool
    where
        R: GenomeReference,
        A: SingleSnpLookup,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        if std::ptr::eq(self, other) {
            return false;
        }
        debug_assert!(self.compatible_with(
            other,
            policy.min_intron_len,
            policy.max_intron_len,
            no_spliced_alignment,
        ));
        debug_assert_eq!(self.reference.id, other.reference.id);
        debug_assert!(self.reference.id < reference.reference_count());

        let (this_segment, this_segment_score) = self.right_segment_with_score(read, scoring);
        if score_checks.check_left() {
            debug_assert!(this_segment_score <= 0);
            debug_assert!(this_segment_score >= self.score.alignment);
        }
        let (other_segment, other_segment_score) = other.left_segment_with_score(read, scoring);
        if score_checks.check_right() {
            debug_assert!(other_segment_score <= 0);
            debug_assert!(other_segment_score >= other.score.alignment);
        }

        debug_assert!(this_segment.read_span.offset <= other_segment.read_span.offset);
        if this_segment.read_span.len != 0
            && other_segment.read_span.len != 0
            && this_segment.read_span.end() > other_segment.read_span.end()
        {
            return false;
        }
        debug_assert!(this_segment.read_span.end() <= other_segment.read_span.end());

        let bridge_len = other_segment
            .read_span
            .offset
            .checked_sub(this_segment.read_span.offset)
            .and_then(|difference| difference.checked_add(other_segment.read_span.len))
            .expect("combineWith bridge length overflow");
        let reference_len = reference.approximate_len(self.reference.id);
        if this_segment
            .reference_offset
            .checked_add(bridge_len)
            .is_none_or(|end| end > reference_len)
        {
            return false;
        }

        let reference_difference = other_segment.reference_offset - this_segment.reference_offset;
        let read_difference = other_segment.read_span.offset - this_segment.read_span.offset;
        let mut spliced = false;
        let mut insertion = false;
        let mut deletion = false;
        if reference_difference != read_difference {
            if reference_difference > read_difference {
                if !no_spliced_alignment
                    && reference_difference - read_difference >= policy.min_intron_len
                {
                    debug_assert!(reference_difference - read_difference <= policy.max_intron_len);
                    spliced = true;
                } else {
                    deletion = true;
                }
            } else {
                insertion = true;
            }
        }
        debug_assert!(!(insertion && (spliced || deletion)));
        debug_assert!(!(spliced && deletion));
        if no_spliced_alignment && spliced {
            return false;
        }

        if !spliced
            && !insertion
            && !deletion
            && this_segment.read_span.end() == other_segment.read_span.offset
        {
            let add_offset = other.read_span.offset - self.read_span.offset;
            for mut edit in other.edits.iter().copied() {
                edit.pos = shift_edit_position(edit.pos, add_offset);
                self.edits.push_back(edit);
            }
            self.read_span.len = self
                .read_span
                .len
                .checked_add(other.read_span.len)
                .expect("combineWith hit length overflow");
            self.calculate_score(read, splice_probability, scoring, policy);
            return true;
        }

        let (sequence, qualities) = (*read).oriented(self.orientation);
        let read_len = read.len();
        let mut remaining_score = minimum_score
            - (self.score.alignment - this_segment_score)
            - (other.score.alignment - other_segment_score);
        if remaining_score > 0 {
            remaining_score = 0;
        }

        let mut read_gaps = 0_i32;
        let mut reference_gaps = 0_i32;
        if !spliced {
            let gap_score = remaining_score + scoring.canonical_splice_penalty(0);
            read_gaps = scoring.max_read_gaps(gap_score, sequence.len());
            reference_gaps = scoring.max_reference_gaps(gap_score, sequence.len());
            debug_assert!(read_gaps >= 0 && reference_gaps >= 0);
        }
        if insertion
            && reference_difference
                .checked_add(reference_gaps as GenomeIndex)
                .is_none_or(|value| value < read_difference)
        {
            return false;
        }
        if deletion
            && read_difference
                .checked_add(read_gaps as GenomeIndex)
                .is_none_or(|value| value < reference_difference)
        {
            return false;
        }

        let mut this_reference_extension = read_gaps as GenomeIndex;
        if spliced {
            this_reference_extension = this_reference_extension
                .checked_add(SPLICE_REFERENCE_EXTENSION)
                .expect("splice reference extension overflow");
        }
        let bridge_reference_end = this_segment.reference_offset + bridge_len;
        if bridge_reference_end > reference_len {
            return false;
        }
        if bridge_reference_end + this_reference_extension > reference_len {
            this_reference_extension = reference_len - bridge_reference_end;
        }

        let GenomeHitCombineWorkspace {
            reference_buffer,
            other_reference_buffer: other_reference_storage,
            prefix_scores,
            suffix_scores,
        } = workspace;
        let reference_buffer = checked_reference_stretch_into(
            reference,
            self.reference.id,
            this_segment.reference_offset,
            bridge_len + this_reference_extension,
            reference_buffer,
        );

        let mut max_score_index = None;
        let mut max_score = i64::MIN;
        let mut max_splice_direction = SpliceDirection::Unknown;
        let mut max_splice_score = 0_f32;
        let mut donor_sequence = 0_i64;
        let mut acceptor_sequence = 0_i64;
        let splice_gap_max_score_index = None::<usize>;
        let splice_gap_offset = 0_i32;
        let other_reference_pointer_origin: i32;
        let other_reference_buffer: &[u8];

        if spliced || insertion || deletion {
            let maximum_other_extension = other_segment
                .reference_offset
                .wrapping_add(other_segment.read_span.len)
                .wrapping_sub(bridge_len);
            let other_reference_extension = read_gaps
                .wrapping_add(cxx_index_to_int(SPLICE_REFERENCE_EXTENSION))
                .min(cxx_index_to_int(maximum_other_extension));
            let second_reference_start =
                maximum_other_extension.wrapping_sub(other_reference_extension as GenomeIndex);
            let second_reference_request_len =
                bridge_len.wrapping_add(other_reference_extension as GenomeIndex);
            let second_reference_window = checked_other_reference_stretch_into(
                reference,
                other.reference.id,
                second_reference_start,
                second_reference_request_len,
                other_reference_extension,
                other_reference_storage,
            );
            other_reference_buffer = second_reference_window.storage;
            other_reference_pointer_origin = second_reference_window.pointer_origin;

            let len = to_usize(bridge_len, "combineWith bridge length");
            if prefix_scores.len() < len {
                prefix_scores.resize(len, 0);
            }
            if suffix_scores.len() < len {
                suffix_scores.resize(len, 0);
            }
            let prefix_scores = &mut prefix_scores[..len];
            let suffix_scores = &mut suffix_scores[..len];
            if spliced {
                let mut prefix_limit = 0_usize;
                while prefix_limit < len {
                    let read_base = sequence[to_usize(
                        this_segment.read_span.offset + prefix_limit as GenomeIndex,
                        "combineWith prefix read index",
                    )];
                    let reference_base = reference_buffer[prefix_limit];
                    prefix_scores[prefix_limit] = if prefix_limit > 0 {
                        prefix_scores[prefix_limit - 1]
                    } else {
                        0
                    };
                    if read_base != reference_base {
                        let ascii_quality = qualities[to_usize(
                            this_segment.read_span.offset + prefix_limit as GenomeIndex,
                            "combineWith prefix quality index",
                        )];
                        debug_assert!(reference_base <= 4);
                        debug_assert!(ascii_quality >= 33);
                        prefix_scores[prefix_limit] +=
                            scoring.score(read_base, 1_u8 << reference_base, ascii_quality - 33);
                    }
                    if prefix_scores[prefix_limit] < remaining_score {
                        break;
                    }
                    prefix_limit += 1;
                }

                let mut suffix_index = len as isize - 1;
                while suffix_index >= 0 {
                    let index = suffix_index as usize;
                    let read_base = sequence[to_usize(
                        this_segment.read_span.offset + index as GenomeIndex,
                        "combineWith suffix read index",
                    )];
                    let reference_base = relative_reference_base(
                        &other_reference_buffer,
                        other_reference_pointer_origin,
                        suffix_index as i32,
                    );
                    suffix_scores[index] = if index + 1 < len {
                        suffix_scores[index + 1]
                    } else {
                        0
                    };
                    if read_base != reference_base {
                        let ascii_quality = qualities[to_usize(
                            this_segment.read_span.offset + index as GenomeIndex,
                            "combineWith suffix quality index",
                        )];
                        debug_assert!(reference_base <= 4);
                        debug_assert!(ascii_quality >= 33);
                        suffix_scores[index] +=
                            scoring.score(read_base, 1_u8 << reference_base, ascii_quality - 33);
                    }
                    if suffix_scores[index] < remaining_score {
                        break;
                    }
                    suffix_index -= 1;
                }

                let mut suffix_limit = suffix_index.max(0) as usize;
                if let Some(splice_site) = known_splice_site {
                    let splice_left = GenomeIndex::from(splice_site.left);
                    debug_assert!(this_segment.reference_offset <= splice_left);
                    let fixed_index = to_usize(
                        splice_left - this_segment.reference_offset,
                        "known splice-site bridge index",
                    );
                    if suffix_limit <= fixed_index {
                        suffix_limit = fixed_index;
                        prefix_limit = suffix_limit + 1;
                    } else {
                        prefix_limit = suffix_limit;
                    }
                }

                let mut left_index = suffix_limit;
                let mut right_index = suffix_limit + 1;
                while left_index < prefix_limit && right_index < len {
                    let mut temporary_score =
                        prefix_scores[left_index] + suffix_scores[right_index];
                    let donor = if left_index + 2 < reference_buffer.len() {
                        (reference_buffer[left_index + 1] << 4) | reference_buffer[left_index + 2]
                    } else {
                        0xff
                    };
                    let right_index_i32 = right_index as i32;
                    let acceptor = if right_index_i32.wrapping_sub(2)
                        >= other_reference_extension.wrapping_neg()
                    {
                        (relative_reference_base(
                            &other_reference_buffer,
                            other_reference_pointer_origin,
                            right_index_i32.wrapping_sub(2),
                        ) << 4)
                            | relative_reference_base(
                                &other_reference_buffer,
                                other_reference_pointer_origin,
                                right_index_i32.wrapping_sub(1),
                            )
                    } else {
                        0xff
                    };

                    let (splice_direction, canonical, semi_canonical) =
                        splice_motif(donor, acceptor);
                    temporary_score -= if canonical {
                        scoring.canonical_splice_penalty(0)
                    } else {
                        scoring.noncanonical_splice_penalty(0)
                    };

                    let mut temporary_donor_sequence = 0_i64;
                    let mut temporary_acceptor_sequence = 0_i64;
                    let mut splice_probability_score = 0_f32;
                    if canonical {
                        if splice_direction == SpliceDirection::Forward {
                            if left_index + 1 >= 3
                                && reference_buffer.len() > left_index + 6
                                && right_index_i32.wrapping_add(other_reference_extension) >= 14
                                && len > right_index
                            {
                                for base in &reference_buffer[left_index + 1 - 3..=left_index + 6] {
                                    temporary_donor_sequence = (temporary_donor_sequence << 2)
                                        | i64::from(splice_sequence_base(*base));
                                }
                                for relative in right_index_i32.wrapping_sub(14)..=right_index_i32 {
                                    let base = relative_reference_base(
                                        &other_reference_buffer,
                                        other_reference_pointer_origin,
                                        relative,
                                    );
                                    temporary_acceptor_sequence = (temporary_acceptor_sequence
                                        << 2)
                                        | i64::from(splice_sequence_base(base));
                                }
                            }
                        } else if splice_direction == SpliceDirection::Reverse {
                            if left_index + 1 >= 1
                                && reference_buffer.len() > left_index + 14
                                && right_index_i32.wrapping_add(other_reference_extension) >= 6
                                && len > right_index + 2
                            {
                                for absolute in (left_index..=left_index + 14).rev() {
                                    let base =
                                        splice_sequence_base(reference_buffer[absolute]) ^ 0x3;
                                    temporary_acceptor_sequence =
                                        (temporary_acceptor_sequence << 2) | i64::from(base);
                                }
                                for relative in (right_index_i32.wrapping_sub(6)
                                    ..=right_index_i32.wrapping_add(2))
                                    .rev()
                                {
                                    let base = splice_sequence_base(relative_reference_base(
                                        &other_reference_buffer,
                                        other_reference_pointer_origin,
                                        relative,
                                    )) ^ 0x3;
                                    temporary_donor_sequence =
                                        (temporary_donor_sequence << 2) | i64::from(base);
                                }
                            }
                        }
                        splice_probability_score = splice_probability.probability_score(
                            temporary_donor_sequence,
                            temporary_acceptor_sequence,
                        );
                    }

                    let replace = (max_splice_direction == SpliceDirection::Unknown
                        && splice_direction == SpliceDirection::Unknown
                        && max_score < temporary_score)
                        || (max_splice_direction == SpliceDirection::Unknown
                            && splice_direction == SpliceDirection::Unknown
                            && max_score == temporary_score
                            && semi_canonical)
                        || (max_splice_direction != SpliceDirection::Unknown
                            && splice_direction != SpliceDirection::Unknown
                            && (max_score < temporary_score
                                || (max_score == temporary_score
                                    && max_splice_score < splice_probability_score)))
                        || (max_splice_direction == SpliceDirection::Unknown
                            && splice_direction != SpliceDirection::Unknown);
                    if replace {
                        max_score = temporary_score;
                        max_score_index = Some(left_index);
                        max_splice_direction = splice_direction;
                        max_splice_score = splice_probability_score;
                        if max_splice_direction != SpliceDirection::Unknown {
                            donor_sequence = temporary_donor_sequence;
                            acceptor_sequence = temporary_acceptor_sequence;
                        } else {
                            donor_sequence = 0;
                            acceptor_sequence = 0;
                        }
                    }
                    left_index += 1;
                    right_index += 1;
                }
            } else {
                debug_assert!(insertion || deletion);
                let insertion_len = if insertion {
                    (read_difference as u32).wrapping_sub(reference_difference as u32) as i32
                } else {
                    0
                };
                let deletion_len = if deletion {
                    (reference_difference as u32).wrapping_sub(read_difference as u32) as i32
                } else {
                    0
                };
                let gap_penalty = if insertion {
                    -(scoring.reference_gap_open()
                        + scoring.reference_gap_extend() * (i64::from(insertion_len) - 1))
                } else {
                    -(scoring.read_gap_open()
                        + scoring.read_gap_extend() * (i64::from(deletion_len) - 1))
                };
                if gap_penalty < remaining_score {
                    return false;
                }

                let mut prefix_limit = 0_usize;
                while prefix_limit < len {
                    let read_base = sequence[to_usize(
                        this_segment.read_span.offset + prefix_limit as GenomeIndex,
                        "combineWith indel prefix read index",
                    )];
                    let reference_base = reference_buffer[prefix_limit];
                    prefix_scores[prefix_limit] = if prefix_limit > 0 {
                        prefix_scores[prefix_limit - 1]
                    } else {
                        0
                    };
                    if read_base != reference_base {
                        let ascii_quality = qualities[to_usize(
                            this_segment.read_span.offset + prefix_limit as GenomeIndex,
                            "combineWith indel prefix quality index",
                        )];
                        debug_assert!(reference_base <= 4);
                        debug_assert!(ascii_quality >= 33);
                        prefix_scores[prefix_limit] +=
                            scoring.score(read_base, 1_u8 << reference_base, ascii_quality - 33);
                    }
                    if prefix_scores[prefix_limit] + gap_penalty < remaining_score {
                        break;
                    }
                    prefix_limit += 1;
                }

                let mut suffix_index = len as isize - 1;
                while suffix_index >= 0 {
                    let index = suffix_index as usize;
                    let read_base = sequence[to_usize(
                        this_segment.read_span.offset + index as GenomeIndex,
                        "combineWith indel suffix read index",
                    )];
                    let reference_base = relative_reference_base(
                        &other_reference_buffer,
                        other_reference_pointer_origin,
                        suffix_index as i32,
                    );
                    suffix_scores[index] = if index + 1 < len {
                        suffix_scores[index + 1]
                    } else {
                        0
                    };
                    if read_base != reference_base {
                        let ascii_quality = qualities[to_usize(
                            this_segment.read_span.offset + index as GenomeIndex,
                            "combineWith indel suffix quality index",
                        )];
                        debug_assert!(reference_base <= 4);
                        debug_assert!(ascii_quality >= 33);
                        suffix_scores[index] +=
                            scoring.score(read_base, 1_u8 << reference_base, ascii_quality - 33);
                    }
                    if suffix_scores[index] + gap_penalty < remaining_score {
                        break;
                    }
                    suffix_index -= 1;
                }

                debug_assert!(insertion_len >= 0);
                let insertion_len = insertion_len as usize;
                let suffix_limit = if suffix_index < insertion_len as isize {
                    0
                } else {
                    suffix_index as usize - insertion_len
                };
                let mut left_index = suffix_limit;
                let mut right_index = suffix_limit + 1 + insertion_len;
                while left_index < prefix_limit && right_index < len {
                    let temporary_score =
                        prefix_scores[left_index] + suffix_scores[right_index] + gap_penalty;
                    if max_score < temporary_score {
                        max_score = temporary_score;
                        max_score_index = Some(left_index);
                    }
                    left_index += 1;
                    right_index += 1;
                }
            }

            let Some(selected_index) = max_score_index else {
                return false;
            };
            if spliced && known_splice_site.is_none() {
                let shorter_anchor_len = (selected_index + 1).min(len - selected_index - 1);
                let shorter_anchor_len_u32 =
                    u32::try_from(shorter_anchor_len).expect("splice anchor exceeds uint32_t");
                let observed_reference_difference =
                    other_segment.reference_offset - this_segment.reference_offset;
                if matches!(
                    max_splice_direction,
                    SpliceDirection::SemiForward
                        | SpliceDirection::SemiReverse
                        | SpliceDirection::Unknown
                ) {
                    if (shorter_anchor_len as GenomeIndex) < policy.min_anchor_len_noncanonical
                        && intron_len_probability_noncanonical(
                            shorter_anchor_len_u32,
                            observed_reference_difference,
                            policy.max_intron_len,
                        ) > 0.01
                    {
                        return false;
                    }
                } else if (shorter_anchor_len as GenomeIndex) < policy.min_anchor_len
                    && intron_len_probability(
                        shorter_anchor_len_u32,
                        observed_reference_difference,
                        policy.max_intron_len,
                    ) > 0.01
                {
                    return false;
                }
            }
            if max_score < remaining_score {
                return false;
            }
        } else {
            other_reference_pointer_origin = 0;
            other_reference_buffer = &[];
        }

        let selected_index = match max_score_index {
            Some(selected_index) => selected_index,
            None if !spliced && !insertion && !deletion => usize::MAX,
            None => return false,
        };
        if let Some(barrier_index) = self.edits.iter().rposition(is_segment_barrier) {
            self.edits.truncate(barrier_index + 1);
        } else {
            self.edits.clear();
        }

        let len = to_usize(bridge_len, "combineWith bridge length");
        let add_offset = this_segment.read_span.offset - self.read_span.offset;
        if spliced {
            let read_gap_offset = (-splice_gap_offset.min(0)) as usize;
            let reference_gap_offset = splice_gap_offset.max(0) as usize;
            for index in 0..len {
                let read_base = sequence[to_usize(
                    this_segment.read_span.offset + index as GenomeIndex,
                    "spliced bridge read index",
                )];
                let reference_base = if splice_gap_max_score_index
                    .is_some_and(|gap_index| gap_index <= selected_index)
                {
                    let gap_index = splice_gap_max_score_index.expect("checked splice gap index");
                    if index <= gap_index {
                        reference_buffer[index]
                    } else if index <= selected_index {
                        reference_buffer[index - reference_gap_offset + read_gap_offset]
                    } else {
                        relative_reference_base(
                            &other_reference_buffer,
                            other_reference_pointer_origin,
                            index as i32,
                        )
                    }
                } else if index <= selected_index {
                    reference_buffer[index]
                } else if splice_gap_max_score_index.is_some_and(|gap_index| index <= gap_index) {
                    relative_reference_base(
                        &other_reference_buffer,
                        other_reference_pointer_origin,
                        (index as i32)
                            .wrapping_add(reference_gap_offset as i32)
                            .wrapping_sub(read_gap_offset as i32),
                    )
                } else {
                    relative_reference_base(
                        &other_reference_buffer,
                        other_reference_pointer_origin,
                        index as i32,
                    )
                };
                if read_base != reference_base {
                    self.edits.push_back(Edit::new(
                        EditKind::Mismatch,
                        bridge_edit_position(index, add_offset),
                        dna_code_to_ascii(reference_base),
                        dna_code_to_ascii(read_base),
                    ));
                }
                if index == selected_index {
                    let mut left = this_segment.reference_offset + index as GenomeIndex + 1;
                    if splice_gap_max_score_index
                        .is_some_and(|gap_index| gap_index <= selected_index)
                    {
                        left = left - reference_gap_offset as GenomeIndex
                            + read_gap_offset as GenomeIndex;
                    }
                    let mut right = other_segment.reference_offset + other_segment.read_span.len
                        - (bridge_len - index as GenomeIndex - 1);
                    if splice_gap_max_score_index
                        .is_some_and(|gap_index| gap_index > selected_index)
                    {
                        right = right + reference_gap_offset as GenomeIndex
                            - read_gap_offset as GenomeIndex;
                    }
                    debug_assert!(left < right);
                    let mut splice = Edit::splice(
                        bridge_edit_position(index + 1, add_offset),
                        right.wrapping_sub(left) as u32,
                        max_splice_direction,
                        known_splice_site.is_some(),
                    );
                    splice.donor_sequence = donor_sequence;
                    splice.acceptor_sequence = acceptor_sequence;
                    self.edits.push_back(splice);
                }
                // splice_gap_offset is hard-coded to zero in the C++ source;
                // the following source branch is therefore unreachable.
                debug_assert!(splice_gap_offset == 0 || splice_gap_max_score_index.is_some());
            }
        } else {
            let mut insertion_offset = 0_u64;
            let mut index = 0_usize;
            while index < len {
                let read_base = sequence[to_usize(
                    this_segment.read_span.offset + index as GenomeIndex,
                    "indel bridge read index",
                )];
                let reference_base = if index <= selected_index {
                    reference_buffer[index]
                } else {
                    relative_reference_base(
                        &other_reference_buffer,
                        other_reference_pointer_origin,
                        index as i32,
                    )
                };
                if read_base != reference_base {
                    let joined_position = self
                        .reference
                        .joined_offset
                        .checked_add(index as GenomeIndex)
                        .and_then(|value| {
                            value.checked_add(this_segment.reference_offset - self.reference.offset)
                        })
                        .and_then(|value| value.checked_sub(insertion_offset))
                        .expect("ALT lookup joined position overflow");
                    self.edits.push_back(
                        Edit::new(
                            EditKind::Mismatch,
                            bridge_edit_position(index, add_offset),
                            dna_code_to_ascii(reference_base),
                            dna_code_to_ascii(read_base),
                        )
                        .with_alt_id(alternatives.single_snp_id(joined_position, read_base)),
                    );
                }
                if index == selected_index {
                    let left = this_segment.reference_offset + index as GenomeIndex + 1;
                    if other_segment.reference_offset + other_segment.read_span.len
                        < bridge_len - index as GenomeIndex - 1
                    {
                        return false;
                    }
                    let right = other_segment.reference_offset + other_segment.read_span.len
                        - (bridge_len - index as GenomeIndex - 1);
                    if deletion {
                        debug_assert!(left < right);
                        let gap_len = right - left;
                        for gap_index in 0..gap_len {
                            let reference_base = if index + 1 + (gap_index as usize) < len {
                                reference_buffer[index + 1 + gap_index as usize]
                            } else {
                                let reference_offset = this_segment.reference_offset
                                    + index as GenomeIndex
                                    + 1
                                    + gap_index;
                                checked_reference_base(
                                    reference,
                                    self.reference.id,
                                    reference_offset,
                                )
                            };
                            self.edits.push_back(Edit::new(
                                EditKind::ReadGap,
                                bridge_edit_position(index + 1, add_offset),
                                dna_code_to_ascii(reference_base),
                                b'-',
                            ));
                        }
                    } else {
                        debug_assert!(insertion);
                        debug_assert!(right < left);
                        let gap_len = left - right;
                        for gap_index in 0..gap_len {
                            let read_index = this_segment.read_span.offset
                                + index as GenomeIndex
                                + 1
                                + gap_index;
                            let read_base =
                                sequence[to_usize(read_index, "inserted read base index")];
                            self.edits.push_back(Edit::new(
                                EditKind::ReferenceGap,
                                bridge_edit_position(index + 1 + gap_index as usize, add_offset),
                                b'-',
                                dna_code_to_ascii(read_base),
                            ));
                        }
                        index += to_usize(gap_len, "bridge insertion length");
                        insertion_offset += gap_len;
                    }
                }
                index += 1;
            }
        }

        let first_retained_other_edit = other
            .edits
            .iter()
            .position(is_segment_barrier)
            .unwrap_or(other.edits.len());
        let other_add_offset = other.read_span.offset - self.read_span.offset;
        for mut edit in other.edits[first_retained_other_edit..].iter().copied() {
            edit.pos = shift_edit_position(edit.pos, other_add_offset);
            self.edits.push_back(edit);
        }
        if insertion || deletion || (spliced && splice_gap_offset != 0) {
            self.left_align(read);
        }

        debug_assert!(self.read_span.end() <= other.read_span.end());
        self.read_span.len = other.read_span.end() - self.read_span.offset;
        debug_assert_eq!(self.trims.three_prime, 0);
        self.trims.three_prime = self
            .trims
            .three_prime
            .checked_add(other.trims.three_prime)
            .expect("combineWith trim3 overflow");
        self.calculate_score(read, splice_probability, scoring, policy);
        debug_assert!(self.read_span.end() <= read_len);
        true
    }

    /// Exact port of the release-mode behavior in C++ `GenomeHit::extend`.
    pub fn extend<R, E, S, P>(
        &mut self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alt_engine: &mut E,
        splice_probability: &P,
        scoring: &S,
        minimum_score: i64,
        policy: GenomeHitPolicy,
        extension: &mut GenomeHitExtension,
        max_mismatches: GenomeIndex,
    ) -> bool
    where
        R: GenomeReference,
        E: AltExtensionEngine,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        self.extend_impl(
            read,
            reference,
            alt_engine,
            splice_probability,
            scoring,
            Some(minimum_score),
            policy,
            extension,
            max_mismatches,
        )
    }

    /// C++ `hybridSearch` release path for a seed produced by
    /// `getAnchorHits`: `GenomeHit::init` leaves `_score` at zero and the
    /// debug-only score assertion is not part of the production executable.
    pub(crate) fn extend_unscored<R, E, S, P>(
        &mut self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alt_engine: &mut E,
        splice_probability: &P,
        scoring: &S,
        _minimum_score: i64,
        policy: GenomeHitPolicy,
        extension: &mut GenomeHitExtension,
        max_mismatches: GenomeIndex,
    ) -> bool
    where
        R: GenomeReference,
        E: AltExtensionEngine,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        assert_eq!(
            self.score.alignment, 0,
            "C++ fresh GenomeHit::init must retain its default score zero"
        );
        self.extend_impl(
            read,
            reference,
            alt_engine,
            splice_probability,
            scoring,
            None,
            policy,
            extension,
            max_mismatches,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn extend_impl<R, E, S, P>(
        &mut self,
        read: &GenomeHitRead<'_>,
        reference: &R,
        alt_engine: &mut E,
        splice_probability: &P,
        scoring: &S,
        minimum_score: Option<i64>,
        policy: GenomeHitPolicy,
        extension: &mut GenomeHitExtension,
        max_mismatches: GenomeIndex,
    ) -> bool
    where
        R: GenomeReference,
        E: AltExtensionEngine,
        S: GenomeHitScoring,
        P: SpliceProbability,
    {
        assert!(self.reference.id < reference.reference_count());
        let max_left_extension = extension.left;
        let max_right_extension = extension.right;
        assert!(max_left_extension > 0 || max_right_extension > 0);
        extension.left = 0;
        extension.right = 0;

        let read_len = read.len();
        let (sequence, _) = (*read).oriented(self.orientation);

        if max_left_extension > 0 && self.read_span.offset > 0 {
            let left_segment = self.left_segment();
            assert_eq!(left_segment.read_span.offset, self.read_span.offset);
            assert_eq!(left_segment.reference_offset, self.reference.offset);
            if self.reference.offset == 0 {
                return false;
            }

            let read_offset = cxx_index_to_int(self.read_span.offset);
            let reference_offset = cxx_index_to_int(self.reference.offset);
            let mut extension_reference_offset = reference_offset.wrapping_sub(read_offset);
            if let Some(minimum_score) = minimum_score {
                assert!(
                    self.score.alignment >= minimum_score,
                    "GenomeHit score {} is below minimum score {} for read span {}+{}",
                    self.score.alignment,
                    minimum_score,
                    self.read_span.offset,
                    self.read_span.len
                );
            }

            let mut extension_reference_len = self.read_span.offset.wrapping_add(10);
            let left_padding = extension_reference_len.wrapping_sub(self.read_span.offset);
            extension_reference_offset =
                extension_reference_offset.wrapping_sub(cxx_index_to_int(left_padding));
            if extension_reference_offset < 0 {
                extension_reference_len =
                    extension_reference_len.wrapping_add(extension_reference_offset as GenomeIndex);
                extension_reference_offset = 0;
            }

            let previous_edit_count = self.edits.len();
            let result = alt_engine.align_with_alts(AltExtensionRequest {
                joined_offset: self.reference.joined_offset,
                sequence,
                base_read_offset: self.read_span.offset - 1,
                read_offset: self.read_span.offset - 1,
                read_len: self.read_span.offset,
                reference_id: self.reference.id,
                reference_offset: i64::from(extension_reference_offset),
                reference_len: extension_reference_len,
                direction: ExtensionDirection::Left,
                edits: &mut self.edits,
                haplotype_cursors: &mut self.haplotype_cursors,
                collect_candidate_edits: false,
                max_mismatches,
            });

            // C++ rejects known SNPs and splice sites here along with ordinary edits.
            if self.read_span.len == 0 && max_mismatches == 0 && !self.edits.is_empty() {
                self.edits.clear();
                return false;
            }

            if result.aligned_len > 0 {
                extension.left = result.aligned_len;
                assert!(previous_edit_count <= self.edits.len());
                let added_edit_count = self.edits.len() - previous_edit_count;
                let mut reference_extension = i32::try_from(result.aligned_len)
                    .expect("GenomeHit left extension exceeds C++ int");
                for edit in &self.edits[..added_edit_count] {
                    reference_extension = match edit.kind {
                        EditKind::ReferenceGap => reference_extension
                            .checked_sub(1)
                            .expect("GenomeHit left reference extension underflow"),
                        EditKind::ReadGap => reference_extension
                            .checked_add(1)
                            .expect("GenomeHit left reference extension overflow"),
                        EditKind::Splice => reference_extension
                            .checked_add(
                                i32::try_from(edit.splice_len)
                                    .expect("GenomeHit left splice length exceeds C++ int"),
                            )
                            .expect("GenomeHit left splice extension overflow"),
                        EditKind::Mismatch | EditKind::Snp => reference_extension,
                    };
                }

                assert!(result.aligned_len <= self.read_span.offset);
                self.read_span.offset -= result.aligned_len;
                let reference_extension = GenomeIndex::try_from(reference_extension)
                    .expect("GenomeHit left reference extension is negative");
                assert!(reference_extension <= self.reference.offset);
                self.reference.offset -= reference_extension;
                self.read_span.len = self
                    .read_span
                    .len
                    .checked_add(result.aligned_len)
                    .expect("GenomeHit left read length overflow");
                assert!(self.read_span.len <= read_len);
                assert!(result.reference_ns <= reference_extension);
                let joined_extension = reference_extension - result.reference_ns;
                assert!(joined_extension <= self.reference.joined_offset);
                self.reference.joined_offset -= joined_extension;

                for (index, edit) in self.edits.iter_mut().enumerate() {
                    if index < added_edit_count {
                        let absolute_position = GenomeIndex::from(edit.pos);
                        assert!(absolute_position >= self.read_span.offset);
                        edit.pos = to_u32(
                            absolute_position - self.read_span.offset,
                            "left-extension edit position",
                        );
                    } else {
                        edit.pos = edit
                            .pos
                            .checked_add(to_u32(
                                result.aligned_len,
                                "left-extension edit position shift",
                            ))
                            .expect("left-extension edit position overflow");
                    }
                }
            }
        }

        if max_right_extension > 0 && self.read_span.end() < read_len {
            let right_segment = self.right_segment();
            let extension_reference_offset = right_segment
                .reference_offset
                .checked_add(right_segment.read_span.len)
                .expect("GenomeHit right reference offset overflow");
            assert_eq!(self.read_span.end(), right_segment.read_span.end());
            let remaining_read_len = read_len - right_segment.read_span.end();
            let reference_len = reference.approximate_len(self.reference.id);

            if extension_reference_offset < reference_len {
                let mut extension_reference_len = remaining_read_len
                    .checked_add(10)
                    .expect("GenomeHit right reference length overflow");
                let available_reference_len = reference_len - extension_reference_offset;
                if extension_reference_len > available_reference_len {
                    extension_reference_len = available_reference_len;
                }

                // pristine hi_aligner.h keeps ref_ext as int; splLen is uint32_t,
                // so current GCC preserves the low 32 bits through each update.
                let mut reference_extension = cxx_index_to_int(self.read_span.len);
                for edit in self.edits.iter() {
                    reference_extension = match edit.kind {
                        EditKind::ReferenceGap => reference_extension.wrapping_sub(1),
                        EditKind::ReadGap => reference_extension.wrapping_add(1),
                        EditKind::Splice => {
                            reference_extension.wrapping_add(edit.splice_len as i32)
                        }
                        EditKind::Mismatch if edit.chr == b'N' => {
                            reference_extension.wrapping_sub(1)
                        }
                        EditKind::Mismatch | EditKind::Snp => reference_extension,
                    };
                }
                // For .ht2l, index_t is uint64_t; C++ converts ref_ext to uint64_t
                // before the addition and performs the operation modulo 2^64.
                let joined_offset = self
                    .reference
                    .joined_offset
                    .wrapping_add(reference_extension as GenomeIndex);
                let request_reference_offset = cxx_index_to_int(extension_reference_offset);
                let read_offset = self.read_span.end();
                let result = alt_engine.align_with_alts(AltExtensionRequest {
                    joined_offset,
                    sequence,
                    base_read_offset: self.read_span.offset,
                    read_offset,
                    read_len: read_len - read_offset,
                    reference_id: self.reference.id,
                    reference_offset: i64::from(request_reference_offset),
                    reference_len: extension_reference_len,
                    direction: ExtensionDirection::Right,
                    edits: &mut self.edits,
                    haplotype_cursors: &mut self.haplotype_cursors,
                    collect_candidate_edits: false,
                    max_mismatches,
                });

                // C++ applies the same zero-length rule after a right extension.
                if self.read_span.len == 0 && max_mismatches == 0 && !self.edits.is_empty() {
                    self.edits.clear();
                    return false;
                }

                if result.aligned_len > 0 {
                    extension.right = result.aligned_len;
                    self.read_span.len = self
                        .read_span
                        .len
                        .checked_add(result.aligned_len)
                        .expect("GenomeHit right read length overflow");
                }
            }
        }

        assert!(self.read_span.end() <= read_len);
        self.calculate_score(read, splice_probability, scoring, policy);
        extension.extended()
    }

    fn left_align(&mut self, read: &GenomeHitRead<'_>) {
        let (sequence, _) = (*read).oriented(self.orientation);
        let read_len = read.len();
        let mut edit_index = 0_usize;
        while edit_index < self.edits.len() {
            let kind = self.edits[edit_index].kind;
            if !matches!(kind, EditKind::ReadGap | EditKind::ReferenceGap)
                || self.edits[edit_index].alt_id.is_some()
            {
                edit_index += 1;
                continue;
            }

            let first_position = self.edits[edit_index].pos;
            let mut group_end = edit_index + 1;
            while group_end < self.edits.len() {
                let candidate = &self.edits[group_end];
                if candidate.kind != kind {
                    break;
                }
                if kind == EditKind::ReadGap {
                    if candidate.pos != first_position {
                        break;
                    }
                } else {
                    let expected = first_position
                        .checked_add(
                            u32::try_from(group_end - edit_index)
                                .expect("gap group length exceeds uint32_t"),
                        )
                        .expect("reference-gap group position overflow");
                    if candidate.pos != expected {
                        break;
                    }
                }
                group_end += 1;
            }
            let last_index = group_end - 1;
            let barrier_position = if edit_index > 0 {
                self.edits[edit_index - 1].pos
            } else {
                0
            };
            let mut read_position = i64::from(first_position) - 1;
            while read_position > i64::from(barrier_position) {
                assert!((read_position as GenomeIndex) < read_len);
                let sequence_index = self
                    .read_span
                    .offset
                    .checked_add(read_position as GenomeIndex)
                    .expect("leftAlign read index overflow");
                let read_base = sequence[to_usize(sequence_index, "leftAlign read index")];
                let trailing_gap_base = if kind == EditKind::ReadGap {
                    self.edits[last_index].chr
                } else {
                    self.edits[last_index].qchr
                };
                if trailing_gap_base != dna_code_to_ascii(read_base) {
                    break;
                }

                for index in (edit_index + 1..=last_index).rev() {
                    if kind == EditKind::ReadGap {
                        self.edits[index].chr = self.edits[index - 1].chr;
                    } else {
                        self.edits[index].qchr = self.edits[index - 1].qchr;
                    }
                    self.edits[index].pos = self.edits[index]
                        .pos
                        .checked_sub(1)
                        .expect("leftAlign gap position underflow");
                }
                if kind == EditKind::ReadGap {
                    self.edits[edit_index].chr = dna_code_to_ascii(read_base);
                } else {
                    self.edits[edit_index].qchr = dna_code_to_ascii(read_base);
                }
                self.edits[edit_index].pos = self.edits[edit_index]
                    .pos
                    .checked_sub(1)
                    .expect("leftAlign gap position underflow");
                read_position -= 1;
            }
            edit_index = group_end;
        }
    }

    fn left_segment_with_score<S>(&self, read: &GenomeHitRead<'_>, scoring: &S) -> (HitSegment, i64)
    where
        S: GenomeHitScoring,
    {
        let (_, qualities) = (*read).oriented(self.orientation);
        let mut score = 0;
        let mut segment = HitSegment {
            read_span: self.read_span,
            reference_offset: self.reference.offset,
        };
        for edit in self.edits.iter() {
            if is_segment_barrier(edit) {
                segment.read_span.len = GenomeIndex::from(edit.pos);
                break;
            }
            if edit.kind == EditKind::Mismatch && edit.alt_id.is_none() {
                score += score_mismatch_at(edit, self.read_span.offset, qualities, scoring);
            }
        }
        (segment, score)
    }

    fn right_segment_with_score<S>(
        &self,
        read: &GenomeHitRead<'_>,
        scoring: &S,
    ) -> (HitSegment, i64)
    where
        S: GenomeHitScoring,
    {
        let (_, qualities) = (*read).oriented(self.orientation);
        let mut score = 0;
        for edit in self.edits.iter().rev() {
            if is_segment_barrier(edit) {
                return (self.right_segment(), score);
            }
            if edit.kind == EditKind::Mismatch && edit.alt_id.is_none() {
                score += score_mismatch_at(edit, self.read_span.offset, qualities, scoring);
            }
        }
        (
            HitSegment {
                read_span: self.read_span,
                reference_offset: self.reference.offset,
            },
            score,
        )
    }
}

fn to_usize(value: GenomeIndex, field: &str) -> usize {
    usize::try_from(value).unwrap_or_else(|_| panic!("{field} exceeds host usize"))
}

fn to_u32(value: GenomeIndex, field: &str) -> u32 {
    u32::try_from(value).unwrap_or_else(|_| panic!("{field} exceeds C++ uint32_t"))
}

fn phred_quality(ascii_quality: u8) -> u8 {
    ascii_quality
        .checked_sub(33)
        .expect("C++ quality is below Phred+33")
}

fn shift_edit_position(position: u32, offset: GenomeIndex) -> u32 {
    position
        .checked_add(to_u32(offset, "edit position shift"))
        .expect("edit position shift overflows C++ uint32_t")
}

fn bridge_edit_position(index: usize, offset: GenomeIndex) -> u32 {
    (offset as u32).wrapping_add(index as u32)
}

fn checked_reference_stretch<R: GenomeReference>(
    reference: &R,
    reference_id: GenomeIndex,
    reference_offset: GenomeIndex,
    len: GenomeIndex,
) -> Vec<u8> {
    let expected_len = to_usize(len, "reference stretch length");
    let result = reference.stretch(reference_id, reference_offset, expected_len);
    assert_eq!(result.len(), expected_len);
    assert!(result.iter().all(|base| *base <= 4));
    result
}

fn checked_reference_stretch_into<'a, R: GenomeReference>(
    reference: &R,
    reference_id: GenomeIndex,
    reference_offset: GenomeIndex,
    len: GenomeIndex,
    destination: &'a mut Vec<u8>,
) -> &'a [u8] {
    let expected_len = to_usize(len, "reference stretch length");
    let offset =
        reference.stretch_cushioned_into(reference_id, reference_offset, expected_len, destination);
    let end = offset
        .checked_add(expected_len)
        .expect("reference stretch valid slice overflow");
    let valid = destination
        .get(offset..end)
        .expect("reference stretch returned an invalid C++ offset");
    debug_assert_eq!(destination.len(), expected_len + 16);
    debug_assert!(valid.iter().all(|base| *base <= 4));
    valid
}

struct CxxOtherReferenceWindow<'a> {
    storage: &'a [u8],
    pointer_origin: i32,
}

fn checked_other_reference_stretch_into<'a, R: GenomeReference>(
    reference: &R,
    reference_id: GenomeIndex,
    reference_offset: GenomeIndex,
    request_len: GenomeIndex,
    other_reference_extension: i32,
    destination: &'a mut Vec<u8>,
) -> CxxOtherReferenceWindow<'a> {
    let expected_len = to_usize(request_len, "other reference stretch length");
    let scratch_len = to_usize(
        request_len.wrapping_add(16),
        "other reference stretch scratch length",
    );
    if scratch_len > destination.capacity() {
        let additional = scratch_len
            .checked_sub(destination.len())
            .expect("other reference stretch scratch shrink underflow");
        destination
            .try_reserve_exact(additional)
            .unwrap_or_else(|error| {
                panic!(
                    "C++ raw_refbuf2 resize failed before second getStretch: requested={scratch_len}: {error}"
                )
            });
    }
    destination.resize(scratch_len, 4);
    let offset =
        reference.stretch_cushioned_into(reference_id, reference_offset, expected_len, destination);
    let pointer_origin = i32::try_from(offset)
        .expect("reference stretch offset exceeds C++ int")
        .wrapping_add(other_reference_extension);
    debug_assert_eq!(destination.len(), scratch_len);
    CxxOtherReferenceWindow {
        storage: destination,
        pointer_origin,
    }
}

fn checked_reference_base<R: GenomeReference>(
    reference: &R,
    reference_id: GenomeIndex,
    reference_offset: GenomeIndex,
) -> u8 {
    let base = reference.base(reference_id, reference_offset);
    debug_assert!(base <= 4);
    base
}

fn relative_reference_base(buffer: &[u8], origin: i32, relative_index: i32) -> u8 {
    let absolute = origin.wrapping_add(relative_index);
    assert!(absolute >= 0);
    buffer[absolute as usize]
}

fn splice_sequence_base(base: u8) -> u8 {
    if base > 3 { 0 } else { base }
}

fn splice_motif(donor: u8, acceptor: u8) -> (SpliceDirection, bool, bool) {
    const GT: u8 = 0x23;
    const AG: u8 = 0x02;
    const GT_REVERSE_COMPLEMENT: u8 = 0x01;
    const AG_REVERSE_COMPLEMENT: u8 = 0x13;
    const GC: u8 = 0x21;
    const GC_REVERSE_COMPLEMENT: u8 = 0x21;
    const AT: u8 = 0x03;
    const AC: u8 = 0x01;
    const AT_REVERSE_COMPLEMENT: u8 = 0x03;
    const AC_REVERSE_COMPLEMENT: u8 = 0x20;

    if donor == GT && acceptor == AG {
        (SpliceDirection::Forward, true, false)
    } else if donor == AG_REVERSE_COMPLEMENT && acceptor == GT_REVERSE_COMPLEMENT {
        (SpliceDirection::Reverse, true, false)
    } else if (donor == GC && acceptor == AG) || (donor == AT && acceptor == AC) {
        (SpliceDirection::SemiForward, false, true)
    } else if (donor == AG_REVERSE_COMPLEMENT && acceptor == GC_REVERSE_COMPLEMENT)
        || (donor == AC_REVERSE_COMPLEMENT && acceptor == AT_REVERSE_COMPLEMENT)
    {
        (SpliceDirection::SemiReverse, false, true)
    } else {
        (SpliceDirection::Unknown, false, false)
    }
}

fn dna_code_to_ascii(code: u8) -> u8 {
    DNA_BASES[usize::from(code)]
}

fn ascii_dna_code(base: u8) -> u8 {
    match base {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        b'N' | b'n' => 4,
        _ => panic!("C++ dna2col has no DNA code for byte {base}"),
    }
}

fn ascii_dna_mask(base: u8) -> u8 {
    match base {
        b'A' | b'a' => 1,
        b'C' | b'c' => 2,
        b'M' | b'm' => 3,
        b'G' | b'g' => 4,
        b'R' | b'r' => 5,
        b'S' | b's' => 6,
        b'V' | b'v' => 7,
        b'T' | b't' => 8,
        b'W' | b'w' => 9,
        b'Y' | b'y' => 10,
        b'H' | b'h' => 11,
        b'K' | b'k' => 12,
        b'D' | b'd' => 13,
        b'B' | b'b' => 14,
        b'N' | b'n' => 15,
        _ => 0,
    }
}

fn reference_mask_from_code(code: u8) -> u8 {
    assert!(code <= 4);
    1_u8 << code
}

fn score_mismatch_at<S>(edit: &Edit, read_offset: GenomeIndex, qualities: &[u8], scoring: &S) -> i64
where
    S: GenomeHitScoring,
{
    let quality_index = read_offset
        .checked_add(GenomeIndex::from(edit.pos))
        .expect("mismatch quality index overflow");
    let ascii_quality = qualities[to_usize(quality_index, "mismatch quality index")];
    let phred_quality = ascii_quality
        .checked_sub(33)
        .expect("C++ mismatch quality is below Phred+33");
    scoring.score(
        ascii_dna_code(edit.qchr),
        ascii_dna_mask(edit.chr),
        phred_quality,
    )
}

pub(crate) fn assess_novel_splice<P>(
    read_len: GenomeIndex,
    read_offset: GenomeIndex,
    trims: Trims,
    edits: &[Edit],
    splice_index: usize,
    policy: GenomeHitPolicy,
    splice_probability: &P,
) -> NovelSpliceAssessment
where
    P: SpliceProbability,
{
    let splice = edits
        .get(splice_index)
        .expect("novel splice index lies outside the edit list");
    assert_eq!(splice.kind, EditKind::Splice);
    assert!(!splice.known_splice);

    let raw_left_anchor_len = read_offset
        .checked_add(GenomeIndex::from(splice.pos))
        .expect("left splice anchor overflow");
    assert!(raw_left_anchor_len > 0);
    assert!(raw_left_anchor_len < read_len);
    let raw_right_anchor_len = read_len - raw_left_anchor_len;

    // C++ discounts only preceding non-ALT mismatches on the left, but all
    // following mismatch/gap edits on the right.
    let preceding_mismatches = edits[..splice_index]
        .iter()
        .filter(|edit| edit.kind == EditKind::Mismatch && edit.alt_id.is_none())
        .count();
    let following_anchor_edits = edits[splice_index + 1..]
        .iter()
        .filter(|edit| is_short_anchor_invalidating_edit(edit))
        .count();
    let effective_left_anchor_len = effective_anchor_len(raw_left_anchor_len, preceding_mismatches);
    let effective_right_anchor_len =
        effective_anchor_len(raw_right_anchor_len, following_anchor_edits);
    let shorter_anchor_len_i64 = effective_left_anchor_len
        .min(effective_right_anchor_len)
        .max(1);
    let shorter_anchor_len = u32::try_from(shorter_anchor_len_i64)
        .expect("effective splice anchor exceeds C++ uint32_t");

    let maximum_intron_len = if splice.splice_direction.is_canonical() {
        max_intron_len(
            shorter_anchor_len,
            to_u32(policy.min_anchor_len, "minimum canonical anchor length"),
        )
    } else {
        max_intron_len_noncanonical(
            shorter_anchor_len,
            to_u32(
                policy.min_anchor_len_noncanonical,
                "minimum noncanonical anchor length",
            ),
        )
    };

    let restricted = GenomeIndex::from(maximum_intron_len) < policy.max_intron_len;
    let intron_too_long = restricted && splice.splice_len > maximum_intron_len;
    let (observed_probability, probability_threshold, splice_probability_too_low) =
        if restricted && splice.splice_direction.is_canonical() {
            let observed = splice_probability
                .probability_score(splice.donor_sequence, splice.acceptor_sequence);
            let threshold = canonical_splice_probability_threshold(splice.splice_len);
            (Some(observed), Some(threshold), observed < threshold)
        } else {
            (None, None, false)
        };

    let short_anchor_invalidation_count = if restricted {
        // Preserve C++'s comparison after clamping the shorter anchor to one.
        let shorter_anchor_is_left = shorter_anchor_len_i64 == effective_left_anchor_len;
        let (trimmed, short_side_edits) = if shorter_anchor_is_left {
            (trims.five_prime > 0, &edits[..splice_index])
        } else {
            (trims.three_prime > 0, &edits[splice_index + 1..])
        };
        usize::from(trimmed)
            + short_side_edits
                .iter()
                .filter(|edit| is_short_anchor_invalidating_edit(edit))
                .count()
    } else {
        0
    };

    NovelSpliceAssessment {
        effective_left_anchor_len,
        effective_right_anchor_len,
        shorter_anchor_len,
        maximum_intron_len,
        splice_probability: observed_probability,
        splice_probability_threshold: probability_threshold,
        intron_too_long,
        splice_probability_too_low,
        short_anchor_invalidation_count,
    }
}

fn effective_anchor_len(raw_anchor_len: GenomeIndex, edit_count: usize) -> i64 {
    let raw_anchor_len = i64::try_from(raw_anchor_len).expect("splice anchor exceeds C++ int64_t");
    let edit_discount = i64::try_from(edit_count)
        .expect("splice anchor edit count exceeds C++ int64_t")
        .checked_mul(2)
        .expect("splice anchor edit discount overflows C++ int64_t");
    raw_anchor_len
        .checked_sub(edit_discount)
        .expect("effective splice anchor underflows C++ int64_t")
}

fn is_short_anchor_invalidating_edit(edit: &Edit) -> bool {
    matches!(
        edit.kind,
        EditKind::Mismatch | EditKind::ReadGap | EditKind::ReferenceGap
    )
}

fn canonical_splice_probability_threshold(intron_len: u32) -> f32 {
    if intron_len >> 16 != 0 {
        0.99
    } else if intron_len >> 15 != 0 {
        0.97
    } else if intron_len >> 14 != 0 {
        0.94
    } else if intron_len >> 13 != 0 {
        0.91
    } else if intron_len >> 12 != 0 {
        0.88
    } else {
        0.8
    }
}

pub(crate) fn max_intron_len(mut anchor: u32, min_anchor_len: u32) -> u32 {
    if anchor < min_anchor_len {
        return 0;
    }
    if anchor < 2 {
        anchor = 2;
    }
    let shift = ((anchor << 1) - 4).clamp(13, 30);
    1_u32 << shift
}

pub(crate) fn max_intron_len_noncanonical(mut anchor: u32, min_anchor_len: u32) -> u32 {
    if anchor < min_anchor_len {
        return 0;
    }
    if anchor < 5 {
        anchor = 5;
    }
    let shift = ((anchor << 1) - 10).min(30);
    1_u32 << shift
}

fn intron_len_probability(
    anchor: u32,
    intron_len: GenomeIndex,
    max_intron_len: GenomeIndex,
) -> f32 {
    let mut expected = max_intron_len;
    if anchor < 14 {
        expected = 1_u64 << ((anchor << 1) + 4);
    }
    expected = expected.min(max_intron_len);
    assert!(expected > 0);
    ((intron_len as f32) / (expected as f32)).min(1.0)
}

fn intron_len_probability_noncanonical(
    anchor: u32,
    intron_len: GenomeIndex,
    max_intron_len: GenomeIndex,
) -> f32 {
    let mut expected = max_intron_len;
    if anchor < 16 {
        expected = 1_u64 << (anchor << 1);
    }
    expected = expected.min(max_intron_len);
    assert!(expected > 0);
    ((intron_len as f32) / (expected as f32)).min(1.0)
}

fn graph_offset_width(off_rate: i32) -> GenomeIndex {
    let shift = u32::try_from(
        off_rate
            .checked_add(2)
            .expect("graph offset-rate shift overflow"),
    )
    .expect("graph offset rate is below -2");
    1_u64
        .checked_shl(shift)
        .expect("graph offset-rate width overflow")
}

fn alt_position<I: IndexWord>(alt: &RuntimeAlt<I>) -> GenomeIndex {
    alt.pos.into_u64()
}

fn alt_len<I: IndexWord>(alt: &RuntimeAlt<I>) -> GenomeIndex {
    alt.len.into_u64()
}

fn alt_lower_bound<I: IndexWord>(alts: &[RuntimeAlt<I>], position: GenomeIndex) -> usize {
    alts.partition_point(|alt| alt_position(alt) < position)
}

fn cxx_index_max<I: IndexWord>() -> GenomeIndex {
    match I::WIDTH {
        4 => GenomeIndex::from(u32::MAX),
        8 => u64::MAX,
        _ => unreachable!("IndexWord is sealed to C++ u32/u64 index_t"),
    }
}

fn cxx_index_value<I: IndexWord>(value: GenomeIndex, field: &str) -> GenomeIndex {
    match I::WIDTH {
        4 => GenomeIndex::from(
            u32::try_from(value).unwrap_or_else(|_| panic!("{field} exceeds C++ uint32_t index_t")),
        ),
        8 => value,
        _ => unreachable!("IndexWord is sealed to C++ u32/u64 index_t"),
    }
}

fn cxx_alt_comparison_position<I: IndexWord>(
    joined_offset: GenomeIndex,
    edit_position: u32,
    offset: i32,
) -> GenomeIndex {
    match I::WIDTH {
        4 => GenomeIndex::from(
            u32::try_from(joined_offset)
                .expect("joined offset exceeds C++ uint32_t index_t")
                .wrapping_add(edit_position)
                .wrapping_add(offset as u32),
        ),
        8 => joined_offset
            .wrapping_add(GenomeIndex::from(edit_position))
            .wrapping_add((i64::from(offset)) as u64),
        _ => unreachable!("IndexWord is sealed to C++ u32/u64 index_t"),
    }
}

fn find_splice_offsets<I: IndexWord>(
    linear_fm: bool,
    alts: &[RuntimeAlt<I>],
    start: GenomeIndex,
    end: GenomeIndex,
) -> Vec<(GenomeIndex, i32)> {
    let mut splice_offsets = vec![(0, 0)];
    if linear_fm || !alts.iter().any(RuntimeAlt::is_splice_site) {
        return splice_offsets;
    }

    let first = alt_lower_bound(alts, start);
    for alt in &alts[first..] {
        let left = alt_position(alt);
        if left >= end {
            break;
        }
        if !alt.is_splice_site() {
            continue;
        }
        let right = alt_len(alt);
        if left < right {
            splice_offsets.push((
                right
                    .checked_sub(left)
                    .and_then(|offset| offset.checked_add(1))
                    .expect("forward splice offset overflow"),
                1,
            ));

            let relax = 5;
            let nested_start = right.saturating_sub(relax);
            let nested_end = right
                .checked_add(relax)
                .expect("splice-offset relaxation overflow");
            let nested_first = alt_lower_bound(alts, nested_start);
            for alt2 in &alts[nested_first..] {
                if !alt2.is_splice_site() {
                    continue;
                }
                let left2 = alt_position(alt2);
                let right2 = alt_len(alt2);
                if left2 < right2 {
                    continue;
                }
                let splice_sum = left
                    .checked_add(right)
                    .expect("splice coordinate sum overflow");
                let splice_sum2 = left2
                    .checked_add(right2)
                    .expect("splice coordinate sum overflow");
                if splice_sum2 == splice_sum {
                    continue;
                }
                if left2 > nested_end {
                    break;
                }
                if right2 < left {
                    splice_offsets.push((left - right2, -1));
                } else {
                    splice_offsets.push((right2 - left, 1));
                }
            }
        } else {
            splice_offsets.push((
                left.checked_sub(right)
                    .and_then(|offset| offset.checked_add(1))
                    .expect("reverse splice offset overflow"),
                -1,
            ));
        }
    }

    if splice_offsets.len() > 1 {
        splice_offsets.sort_unstable();
        splice_offsets.dedup();
    }
    splice_offsets
}

fn find_offset_differences<I: IndexWord>(
    linear_fm: bool,
    alts: &[RuntimeAlt<I>],
    start: GenomeIndex,
    end: GenomeIndex,
) -> (Vec<(GenomeIndex, i32)>, usize) {
    let mut offset_differences = vec![(0, 0)];
    if linear_fm {
        return (offset_differences, 1);
    }

    let first = alt_lower_bound(alts, start);
    let mut second = first;
    while second < alts.len() {
        let alt = &alts[second];
        if alt.is_splice_site() && alt_position(alt) > alt_len(alt) {
            second += 1;
            continue;
        }
        if alt.is_deletion() && alt.reversed() == Some(true) {
            second += 1;
            continue;
        }
        if alt_position(alt) >= end {
            break;
        }
        second += 1;
    }
    if first >= second {
        return (offset_differences, 1);
    }

    for alt in alts[first..second].iter().rev() {
        let Some(offset) = single_gap_offset(alt) else {
            continue;
        };
        offset_differences.push(offset_pair(offset));
    }
    if offset_differences.len() > 1 {
        offset_differences.sort_unstable();
        offset_differences.dedup();
    }

    let single_offset_count = offset_differences.len();
    for outer_index in (first..second).rev() {
        let outer = &alts[outer_index];
        let Some(mut offset) = single_gap_offset(outer) else {
            continue;
        };
        let outer_position = alt_position(outer);
        for inner_index in (first..outer_index).rev() {
            let inner = &alts[inner_index];
            let Some(inner_offset) = single_gap_offset(inner) else {
                continue;
            };
            let inner_position = alt_position(inner);
            if inner.is_deletion() {
                let inner_end = inner_position
                    .checked_add(alt_len(inner))
                    .expect("deletion ALT end overflow");
                if inner_end >= outer_position {
                    continue;
                }
                offset = offset
                    .checked_add(inner_offset)
                    .expect("cumulative deletion offset overflow");
            } else {
                debug_assert!(inner.is_insertion());
                if inner_position >= outer_position {
                    continue;
                }
                offset = offset
                    .checked_add(inner_offset)
                    .expect("cumulative insertion offset overflow");
            }

            if !offset_differences
                .iter()
                .any(|difference| signed_offset(*difference) == i128::from(offset))
            {
                offset_differences.push(offset_pair(offset));
            }
        }
    }

    (offset_differences, single_offset_count)
}

fn single_gap_offset<I: IndexWord>(alt: &RuntimeAlt<I>) -> Option<i64> {
    if !alt.is_gap() || alt.is_splice_site() || (alt.is_deletion() && alt.reversed() == Some(true))
    {
        return None;
    }

    let len = i64::try_from(alt_len(alt)).expect("ALT gap length exceeds C++ int64_t");
    assert_ne!(len, 0, "ALT gap length must be nonzero");
    if alt.is_deletion() {
        Some(len)
    } else {
        assert!(alt.is_insertion());
        Some(-len)
    }
}

fn offset_pair(offset: i64) -> (GenomeIndex, i32) {
    (offset.unsigned_abs(), if offset > 0 { 1 } else { -1 })
}

fn signed_offset(offset: (GenomeIndex, i32)) -> i128 {
    i128::from(offset.0) * i128::from(offset.1)
}

fn cap_offset_differences(
    offset_differences: &mut Vec<(GenomeIndex, i32)>,
    single_offset_count: usize,
    graph_policy: GraphPolicy,
) {
    assert!(single_offset_count <= offset_differences.len());
    let max_cumulative_offsets = usize::max(4, graph_policy.max_alts_tried / 4);
    if offset_differences.len() - single_offset_count > max_cumulative_offsets {
        offset_differences.truncate(single_offset_count + max_cumulative_offsets);
    }
}

fn apply_required_offset<I: IndexWord>(
    original: GenomeIndex,
    offset: (GenomeIndex, i32),
) -> GenomeIndex {
    // C++ applies splice-site offsets directly to unsigned index_t without
    // the bounds guard used later for optional indel offsets.
    match I::WIDTH {
        4 => GenomeIndex::from(if offset.1 >= 0 {
            u32::try_from(original)
                .expect("required seed offset source exceeds C++ uint32_t")
                .wrapping_add(
                    u32::try_from(offset.0).expect("required seed offset exceeds C++ uint32_t"),
                )
        } else {
            u32::try_from(original)
                .expect("required seed offset source exceeds C++ uint32_t")
                .wrapping_sub(
                    u32::try_from(offset.0).expect("required seed offset exceeds C++ uint32_t"),
                )
        }),
        8 => {
            if offset.1 >= 0 {
                original.wrapping_add(offset.0)
            } else {
                original.wrapping_sub(offset.0)
            }
        }
        _ => unreachable!("IndexWord is sealed to C++ u32/u64 index_t"),
    }
}

fn apply_optional_seed_offset(
    original_joined_offset: GenomeIndex,
    original_reference_offset: GenomeIndex,
    offset: (GenomeIndex, i32),
) -> Option<(GenomeIndex, GenomeIndex)> {
    if offset.1 >= 0 {
        Some((
            original_joined_offset
                .checked_add(offset.0)
                .expect("positive joined seed offset overflow"),
            original_reference_offset
                .checked_add(offset.0)
                .expect("positive reference seed offset overflow"),
        ))
    } else if original_reference_offset < offset.0 {
        None
    } else {
        Some((
            original_joined_offset
                .checked_sub(offset.0)
                .expect("negative joined seed offset underflow"),
            original_reference_offset - offset.0,
        ))
    }
}

fn is_segment_barrier(edit: &Edit) -> bool {
    matches!(
        edit.kind,
        EditKind::Splice | EditKind::ReadGap | EditKind::ReferenceGap
    ) || (edit.kind == EditKind::Mismatch && edit.alt_id.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alt::AltType;
    use crate::edit::{READ_GAP_SECONDARY_POSITION, SpliceDirection};
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    fn mismatch(pos: u32) -> Edit {
        Edit::new(EditKind::Mismatch, pos, b'C', b'T')
    }

    fn base_hit(edits: Vec<Edit>) -> GenomeHit {
        GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(10, 8),
            Trims {
                five_prime: 2,
                three_prime: 3,
            },
            ReferencePosition::new(4, 100, 1_000),
            edits,
        )
    }

    #[test]
    fn cxx_copy_resets_hit_count_and_preserves_alignment_payload() {
        let mut hit = base_hit(vec![mismatch(3)]);
        hit.repeat = true;
        hit.hit_count = 17;
        hit.score = GenomeHitScore {
            alignment: -5,
            local: 7,
            splice: 11.5,
        };
        hit.haplotype_cursors.push_back(HaplotypeCursor {
            haplotype_index: 13,
            alt_index: 19,
        });

        let copied = hit.cxx_copy();

        assert_eq!(copied.hit_count, 1);
        assert_eq!(copied.orientation, hit.orientation);
        assert_eq!(copied.read_span, hit.read_span);
        assert_eq!(copied.trims, hit.trims);
        assert_eq!(copied.reference, hit.reference);
        assert_eq!(copied.repeat, hit.repeat);
        assert_eq!(copied.edits, hit.edits);
        assert_eq!(copied.haplotype_cursors, hit.haplotype_cursors);
        assert_eq!(copied.score, hit.score);
        assert!(copied.edits.capacity() >= 128);
        assert!(copied.haplotype_cursors.capacity() >= 128);
    }

    #[test]
    fn cxx_assignment_retains_destination_payload_allocations() {
        let mut source = base_hit((0..17).map(mismatch).collect());
        let source_haplotype_cursors = (0..9)
            .map(|index| HaplotypeCursor {
                haplotype_index: index,
                alt_index: index + 1,
            })
            .collect::<Vec<_>>();
        source
            .haplotype_cursors
            .assign_from_slice(&source_haplotype_cursors);
        source.hit_count = 41;

        let mut destination = base_hit((0..257).map(mismatch).collect());
        let destination_haplotype_cursors = (0..193)
            .map(|index| HaplotypeCursor {
                haplotype_index: index,
                alt_index: index + 1,
            })
            .collect::<Vec<_>>();
        destination
            .haplotype_cursors
            .assign_from_slice(&destination_haplotype_cursors);
        let edits_ptr = destination.edits.as_ptr();
        let edits_capacity = destination.edits.capacity();
        let cursors_ptr = destination.haplotype_cursors.as_ptr();
        let cursors_capacity = destination.haplotype_cursors.capacity();

        destination.cxx_assign_from(&source);

        assert_eq!(destination.edits, source.edits);
        assert_eq!(destination.haplotype_cursors, source.haplotype_cursors);
        assert_eq!(destination.hit_count, 1);
        assert_eq!(destination.edits.as_ptr(), edits_ptr);
        assert_eq!(destination.edits.capacity(), edits_capacity);
        assert_eq!(destination.haplotype_cursors.as_ptr(), cursors_ptr);
        assert_eq!(destination.haplotype_cursors.capacity(), cursors_capacity);
    }

    struct OwnedRead {
        forward: Vec<u8>,
        reverse_complement: Vec<u8>,
        qualities: Vec<u8>,
        reverse_qualities: Vec<u8>,
    }

    impl OwnedRead {
        fn new(len: usize) -> Self {
            Self {
                forward: (0..len).map(|index| (index % 4) as u8).collect(),
                reverse_complement: (0..len).map(|index| (3 - index % 4) as u8).collect(),
                qualities: vec![b'I'; len],
                reverse_qualities: vec![b'J'; len],
            }
        }

        fn view(&self) -> GenomeHitRead<'_> {
            GenomeHitRead::new(
                &self.forward,
                &self.reverse_complement,
                &self.qualities,
                &self.reverse_qualities,
            )
        }
    }

    #[test]
    fn cpp_one_extra_quality_is_reversed_as_part_of_the_complete_quality_buffer() {
        let forward = [0, 1, 2, 3];
        let reverse_complement = [0, 1, 2, 3];
        let qualities = *b"IJKLM";
        let reverse_qualities = *b"MLKJI";
        let view = GenomeHitRead::new(
            &forward,
            &reverse_complement,
            &qualities,
            &reverse_qualities,
        );

        assert_eq!(view.len(), 4);
        assert_eq!(view.oriented(Orientation::Forward).1, b"IJKLM");
        assert_eq!(view.oriented(Orientation::ReverseComplement).1, b"MLKJI");
    }

    #[test]
    #[should_panic]
    fn cpp_two_extra_qualities_remain_invalid() {
        GenomeHitRead::new(&[0, 1, 2, 3], &[0, 1, 2, 3], b"IJKLMN", b"NMLKJI");
    }

    struct TestReference {
        lengths: Vec<GenomeIndex>,
    }

    impl GenomeReference for TestReference {
        fn reference_count(&self) -> GenomeIndex {
            self.lengths
                .len()
                .try_into()
                .expect("test reference count exceeds index_t")
        }

        fn approximate_len(&self, reference_id: GenomeIndex) -> GenomeIndex {
            self.lengths[to_usize(reference_id, "test reference id")]
        }

        fn stretch(
            &self,
            _reference_id: GenomeIndex,
            _reference_offset: GenomeIndex,
            len: usize,
        ) -> Vec<u8> {
            vec![0; len]
        }

        fn base(&self, _reference_id: GenomeIndex, _reference_offset: GenomeIndex) -> u8 {
            0
        }
    }

    #[derive(Clone, Copy)]
    struct TestScoring {
        match_bonus: i64,
    }

    impl GenomeHitScoring for TestScoring {
        fn score(&self, _read_base: u8, _reference_mask: u8, _phred_quality: u8) -> i64 {
            -5
        }

        fn soft_clip_penalty(&self, _ascii_quality: u8) -> i64 {
            1
        }

        fn match_bonus(&self) -> i64 {
            self.match_bonus
        }

        fn read_gap_open(&self) -> i64 {
            2
        }

        fn read_gap_extend(&self) -> i64 {
            1
        }

        fn reference_gap_open(&self) -> i64 {
            2
        }

        fn reference_gap_extend(&self) -> i64 {
            1
        }

        fn gap_barrier(&self) -> i32 {
            4
        }

        fn canonical_splice_penalty(&self, _intron_len: u32) -> i64 {
            3
        }

        fn noncanonical_splice_penalty(&self, _intron_len: u32) -> i64 {
            4
        }

        fn conflicting_splice_penalty(&self) -> i64 {
            5
        }

        fn max_read_gaps(&self, _minimum_score: i64, _read_len: usize) -> i32 {
            0
        }

        fn max_reference_gaps(&self, _minimum_score: i64, _read_len: usize) -> i32 {
            0
        }
    }

    struct TestSpliceProbability;

    impl SpliceProbability for TestSpliceProbability {
        fn probability_score(&self, _donor_sequence: i64, _acceptor_sequence: i64) -> f32 {
            1.0
        }
    }

    struct ParityScoring;

    impl GenomeHitScoring for ParityScoring {
        fn score(&self, _read_base: u8, _reference_mask: u8, _phred_quality: u8) -> i64 {
            -6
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
            4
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

    struct FixedSpliceProbability {
        value: f32,
        calls: Cell<usize>,
    }

    impl FixedSpliceProbability {
        fn new(value: f32) -> Self {
            Self {
                value,
                calls: Cell::new(0),
            }
        }
    }

    impl SpliceProbability for FixedSpliceProbability {
        fn probability_score(&self, _donor_sequence: i64, _acceptor_sequence: i64) -> f32 {
            self.calls.set(self.calls.get() + 1);
            self.value
        }
    }

    struct PrefixQualityScoring;

    impl GenomeHitScoring for PrefixQualityScoring {
        fn score(&self, _read_base: u8, _reference_mask: u8, _phred_quality: u8) -> i64 {
            panic!("trim3 preservation test must not score ALT-owned mismatches")
        }

        fn soft_clip_penalty(&self, ascii_quality: u8) -> i64 {
            i64::from(ascii_quality - 32)
        }

        fn match_bonus(&self) -> i64 {
            2
        }

        fn read_gap_open(&self) -> i64 {
            panic!("trim3 preservation test must not score ALT-owned read gaps")
        }

        fn read_gap_extend(&self) -> i64 {
            panic!("trim3 preservation test must not score ALT-owned read gaps")
        }

        fn reference_gap_open(&self) -> i64 {
            panic!("trim3 preservation test has no reference gaps")
        }

        fn reference_gap_extend(&self) -> i64 {
            panic!("trim3 preservation test has no reference gaps")
        }

        fn gap_barrier(&self) -> i32 {
            4
        }

        fn canonical_splice_penalty(&self, _intron_len: u32) -> i64 {
            panic!("trim3 preservation test uses a known splice")
        }

        fn noncanonical_splice_penalty(&self, _intron_len: u32) -> i64 {
            panic!("trim3 preservation test uses a known splice")
        }

        fn conflicting_splice_penalty(&self) -> i64 {
            panic!("trim3 preservation test has one splice sense")
        }

        fn max_read_gaps(&self, _minimum_score: i64, _read_len: usize) -> i32 {
            panic!("trim3 does not query gap limits")
        }

        fn max_reference_gaps(&self, _minimum_score: i64, _read_len: usize) -> i32 {
            panic!("trim3 does not query gap limits")
        }
    }

    struct SequenceReference {
        bases: Vec<u8>,
    }

    impl GenomeReference for SequenceReference {
        fn reference_count(&self) -> GenomeIndex {
            1
        }

        fn approximate_len(&self, reference_id: GenomeIndex) -> GenomeIndex {
            assert_eq!(reference_id, 0);
            self.bases
                .len()
                .try_into()
                .expect("test reference length exceeds index_t")
        }

        fn stretch(
            &self,
            reference_id: GenomeIndex,
            reference_offset: GenomeIndex,
            len: usize,
        ) -> Vec<u8> {
            assert_eq!(reference_id, 0);
            let start = to_usize(reference_offset, "test sequence reference offset");
            self.bases[start..start + len].to_vec()
        }

        fn base(&self, reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8 {
            assert_eq!(reference_id, 0);
            self.bases[to_usize(reference_offset, "test sequence reference base")]
        }
    }

    #[derive(Default)]
    struct RecordingSpliceProbability {
        calls: RefCell<Vec<(i64, i64)>>,
    }

    impl SpliceProbability for RecordingSpliceProbability {
        fn probability_score(&self, donor_sequence: i64, acceptor_sequence: i64) -> f32 {
            self.calls
                .borrow_mut()
                .push((donor_sequence, acceptor_sequence));
            1.0
        }
    }

    #[derive(Clone, Debug)]
    struct ExtensionScript {
        direction: ExtensionDirection,
        result: AltExtensionResult,
        added_edits: Vec<Edit>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RecordedExtensionRequest {
        joined_offset: GenomeIndex,
        sequence: Vec<u8>,
        base_read_offset: GenomeIndex,
        read_offset: GenomeIndex,
        read_len: GenomeIndex,
        reference_id: GenomeIndex,
        reference_offset: i64,
        reference_len: GenomeIndex,
        direction: ExtensionDirection,
        edit_count: usize,
        max_mismatches: GenomeIndex,
    }

    struct ScriptedAltExtensionEngine {
        scripts: VecDeque<ExtensionScript>,
        requests: Vec<RecordedExtensionRequest>,
    }

    impl ScriptedAltExtensionEngine {
        fn new(scripts: impl IntoIterator<Item = ExtensionScript>) -> Self {
            Self {
                scripts: scripts.into_iter().collect(),
                requests: Vec::new(),
            }
        }
    }

    impl AltExtensionEngine for ScriptedAltExtensionEngine {
        fn align_with_alts(&mut self, request: AltExtensionRequest<'_>) -> AltExtensionResult {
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
            assert!(!collect_candidate_edits);
            let script = self
                .scripts
                .pop_front()
                .expect("unexpected alignWithALTs call");
            assert_eq!(direction, script.direction);
            self.requests.push(RecordedExtensionRequest {
                joined_offset,
                sequence: sequence.to_vec(),
                base_read_offset,
                read_offset,
                read_len,
                reference_id,
                reference_offset,
                reference_len,
                direction,
                edit_count: edits.len(),
                max_mismatches,
            });

            match direction {
                ExtensionDirection::Left => {
                    for edit in script.added_edits.into_iter().rev() {
                        edits.insert(0, edit);
                    }
                }
                ExtensionDirection::Right => edits.push_back_slice(&script.added_edits),
            }
            script.result
        }
    }

    #[derive(Clone, Debug)]
    struct SeedAdjustmentScript {
        result: AltExtensionResult,
        primary_edits: Vec<Edit>,
        candidate_edits: Vec<Vec<Edit>>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RecordedSeedAdjustmentRequest {
        joined_offset: GenomeIndex,
        sequence: Vec<u8>,
        base_read_offset: GenomeIndex,
        read_offset: GenomeIndex,
        read_len: GenomeIndex,
        reference_id: GenomeIndex,
        reference_offset: i64,
        reference_len: GenomeIndex,
        direction: ExtensionDirection,
        edit_count: usize,
        candidate_edits_requested: bool,
        max_mismatches: GenomeIndex,
    }

    struct ScriptedSeedAdjustmentEngine {
        scripts: VecDeque<SeedAdjustmentScript>,
        requests: Vec<RecordedSeedAdjustmentRequest>,
        candidate_edits: Vec<Vec<Edit>>,
        context: Option<AltExtensionContext>,
    }

    impl ScriptedSeedAdjustmentEngine {
        fn new(scripts: impl IntoIterator<Item = SeedAdjustmentScript>) -> Self {
            Self {
                scripts: scripts.into_iter().collect(),
                requests: Vec::new(),
                candidate_edits: Vec::new(),
                context: None,
            }
        }

        fn with_context(mut self, context: AltExtensionContext) -> Self {
            self.context = Some(context);
            self
        }
    }

    impl AltExtensionEngine for ScriptedSeedAdjustmentEngine {
        fn alt_extension_context(&self) -> Option<AltExtensionContext> {
            self.context
        }

        fn visit_candidate_edits(&self, visitor: &mut dyn FnMut(&[Edit])) {
            for edits in &self.candidate_edits {
                visitor(edits);
            }
        }

        fn align_with_alts(&mut self, request: AltExtensionRequest<'_>) -> AltExtensionResult {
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
            let script = self
                .scripts
                .pop_front()
                .expect("unexpected seed adjust alignWithALTs call");
            self.requests.push(RecordedSeedAdjustmentRequest {
                joined_offset,
                sequence: sequence.to_vec(),
                base_read_offset,
                read_offset,
                read_len,
                reference_id,
                reference_offset,
                reference_len,
                direction,
                edit_count: edits.len(),
                candidate_edits_requested: collect_candidate_edits,
                max_mismatches,
            });

            edits.push_back_slice(&script.primary_edits);
            if collect_candidate_edits {
                self.candidate_edits = script.candidate_edits;
            } else {
                assert!(script.candidate_edits.is_empty());
            }
            script.result
        }
    }

    fn runtime_alt(
        pos: u32,
        alt_type: AltType,
        len: u32,
        first_union_flag: bool,
    ) -> RuntimeAlt<u32> {
        let mut bytes = 0_u64.to_ne_bytes();
        bytes[0] = u8::from(first_union_flag);
        RuntimeAlt {
            pos,
            alt_type,
            len,
            seq: u64::from_ne_bytes(bytes),
        }
    }

    fn extension_hit(
        read_offset: GenomeIndex,
        read_len: GenomeIndex,
        reference_offset: GenomeIndex,
        joined_offset: GenomeIndex,
        edits: Vec<Edit>,
    ) -> GenomeHit {
        GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(read_offset, read_len),
            Trims::default(),
            ReferencePosition::new(0, reference_offset, joined_offset),
            edits,
        )
    }

    fn extension_policy() -> GenomeHitPolicy {
        GenomeHitPolicy {
            min_k_local: 3,
            min_intron_len: 20,
            max_intron_len: 500_000,
            min_anchor_len: 8,
            min_anchor_len_noncanonical: 12,
        }
    }

    fn left_extension_outcome(
        reference_offset: GenomeIndex,
        result: AltExtensionResult,
    ) -> (
        bool,
        GenomeHitExtension,
        GenomeHit,
        RecordedExtensionRequest,
    ) {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let reference = TestReference {
            lengths: vec![reference_offset + 100],
        };
        let scoring = TestScoring { match_bonus: 3 };
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Left,
            result,
            added_edits: Vec::new(),
        }]);
        let mut hit = extension_hit(5, 3, reference_offset, reference_offset, Vec::new());
        let mut extension = GenomeHitExtension { left: 1, right: 0 };

        let extended = hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            2,
        );
        assert!(engine.scripts.is_empty());
        assert_eq!(engine.requests.len(), 1);
        (extended, extension, hit, engine.requests.pop().unwrap())
    }

    fn splice_score_parity_policy() -> GenomeHitPolicy {
        GenomeHitPolicy {
            min_k_local: 3,
            min_intron_len: 20,
            max_intron_len: 500_000,
            min_anchor_len: 7,
            min_anchor_len_noncanonical: 12,
        }
    }

    fn assert_packed_splice_probability_call(
        reference_bases: Vec<u8>,
        expected_direction: SpliceDirection,
        expected_sequences: (i64, i64),
    ) {
        let reference = SequenceReference {
            bases: reference_bases,
        };
        let sequence = vec![0; 20];
        let qualities = vec![b'I'; 20];
        let read = GenomeHitRead::new(&sequence, &sequence, &qualities, &qualities);
        let mut left = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(0, 10),
            Trims::default(),
            ReferencePosition::new(0, 100, 100),
            Vec::new(),
        );
        let right = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(10, 10),
            Trims::default(),
            ReferencePosition::new(0, 210, 210),
            Vec::new(),
        );
        let splice_probability = RecordingSpliceProbability::default();

        assert!(left.combine_with(
            &right,
            &read,
            &reference,
            &(),
            &splice_probability,
            &TestScoring { match_bonus: 0 },
            -1_000,
            extension_policy(),
            Some(KnownSpliceSite { left: 108 }),
            false,
        ));

        let calls = splice_probability.calls.borrow();
        assert_eq!(calls.as_slice(), &[expected_sequences]);
        let splice = left
            .edits
            .iter()
            .find(|edit| edit.kind == EditKind::Splice)
            .expect("combined hit must contain the selected splice");
        assert_eq!(splice.splice_direction, expected_direction);
        assert_eq!(
            (splice.donor_sequence, splice.acceptor_sequence),
            expected_sequences
        );
    }

    #[test]
    fn combine_with_scores_plain_bridge_without_indel_or_splice() {
        let reference = SequenceReference { bases: vec![0; 64] };
        let mut sequence = vec![0; 10];
        sequence[4] = 1;
        let qualities = vec![b'I'; sequence.len()];
        let read = GenomeHitRead::new(&sequence, &sequence, &qualities, &qualities);
        let mut left = extension_hit(0, 4, 10, 10, Vec::new());
        let right = extension_hit(5, 5, 15, 15, Vec::new());

        assert!(left.combine_with(
            &right,
            &read,
            &reference,
            &(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 0 },
            -100,
            extension_policy(),
            None,
            true,
        ));
        assert_eq!(left.read_span, ReadSpan::new(0, 10));
        assert_eq!(left.edits.len(), 1);
        assert_eq!(left.edits[0].kind, EditKind::Mismatch);
        assert_eq!(left.edits[0].pos, 4);
    }

    #[test]
    fn combine_with_scores_forced_2688_long_splice_with_effective_short_anchor() {
        const PARENT_REFERENCE_OFFSET: usize = 514_363;
        const CANDIDATE_REFERENCE_OFFSET: usize = 586_483;
        const LONG_INTRON_LEN: u32 = 71_912;

        let mut reference_bases = vec![0; 600_000];
        // The selected boundary is read offset 137: GT at the donor and AG at
        // the acceptor. Three suffix mismatches reduce its raw 13-base anchor.
        reference_bases[514_582] = 2;
        reference_bases[514_583] = 3;
        reference_bases[586_492] = 0;
        reference_bases[586_493] = 2;
        for mismatch_reference_offset in [586_497, 586_500, 586_503] {
            reference_bases[mismatch_reference_offset] = 1;
        }
        let reference = SequenceReference {
            bases: reference_bases,
        };
        let sequence = vec![0; 150];
        let qualities = vec![b'I'; sequence.len()];
        let read = GenomeHitRead::new(&sequence, &sequence, &qualities, &qualities);

        let mut parent = extension_hit(
            0,
            126,
            PARENT_REFERENCE_OFFSET as GenomeIndex,
            PARENT_REFERENCE_OFFSET as GenomeIndex,
            vec![Edit::splice(49, 82, SpliceDirection::Forward, false)],
        );
        let candidate_edits = [14, 17, 20]
            .into_iter()
            .map(|pos| Edit::new(EditKind::Mismatch, pos, b'C', b'A'))
            .collect::<Vec<_>>();
        let mut candidate = extension_hit(
            126,
            24,
            CANDIDATE_REFERENCE_OFFSET as GenomeIndex,
            CANDIDATE_REFERENCE_OFFSET as GenomeIndex,
            candidate_edits,
        );
        candidate.score.alignment = -18;
        let splice_probability = FixedSpliceProbability::new(0.977_567);

        assert!(parent.combine_with(
            &candidate,
            &read,
            &reference,
            &(),
            &splice_probability,
            &ParityScoring,
            -100,
            splice_score_parity_policy(),
            None,
            false,
        ));

        let splice_index = parent
            .edits
            .iter()
            .position(|edit| edit.kind == EditKind::Splice && edit.splice_len == LONG_INTRON_LEN)
            .expect("forced long splice");
        assert_eq!(parent.edits[splice_index].pos, 137);
        let assessment = assess_novel_splice(
            read.len(),
            parent.read_span.offset,
            parent.trims,
            &parent.edits,
            splice_index,
            splice_score_parity_policy(),
            &splice_probability,
        );
        assert_eq!(assessment.effective_left_anchor_len, 137);
        assert_eq!(assessment.effective_right_anchor_len, 7);
        assert_eq!(assessment.shorter_anchor_len, 7);
        assert_eq!(assessment.maximum_intron_len, 8_192);
        assert_eq!(assessment.splice_probability, Some(0.977_567));
        assert_eq!(assessment.splice_probability_threshold, Some(0.99));
        assert!(assessment.intron_too_long);
        assert!(assessment.splice_probability_too_low);
        assert_eq!(assessment.short_anchor_invalidation_count, 3);
        assert_eq!(assessment.min_i32_penalty_count(), 5);
        assert_eq!(parent.score.alignment, -10_737_418_258);
    }

    #[test]
    fn combine_workspace_retains_cpp_shared_temp_backing_allocations() {
        let mut reference_bases = vec![0; 256];
        reference_bases[109] = 2;
        reference_bases[110] = 3;
        reference_bases[208] = 0;
        reference_bases[209] = 2;
        let reference = SequenceReference {
            bases: reference_bases,
        };
        let sequence = vec![0; 20];
        let qualities = vec![b'I'; sequence.len()];
        let read = GenomeHitRead::new(&sequence, &sequence, &qualities, &qualities);
        let left = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(0, 10),
            Trims::default(),
            ReferencePosition::new(0, 100, 100),
            Vec::new(),
        );
        let right = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(10, 10),
            Trims::default(),
            ReferencePosition::new(0, 210, 210),
            Vec::new(),
        );
        let mut workspace = GenomeHitCombineWorkspace::default();
        let mut first = left.clone();
        assert!(first.combine_with_fresh_left_seed_with_workspace(
            &right,
            &read,
            &reference,
            &(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 0 },
            -1_000,
            extension_policy(),
            Some(KnownSpliceSite { left: 108 }),
            false,
            &mut workspace,
        ));
        assert!(workspace.reference_buffer.capacity() >= workspace.reference_buffer.len());
        assert!(
            workspace.other_reference_buffer.capacity() >= workspace.other_reference_buffer.len()
        );
        let backing = (
            workspace.reference_buffer.as_ptr(),
            workspace.reference_buffer.capacity(),
            workspace.other_reference_buffer.as_ptr(),
            workspace.other_reference_buffer.capacity(),
            workspace.prefix_scores.as_ptr(),
            workspace.prefix_scores.capacity(),
            workspace.suffix_scores.as_ptr(),
            workspace.suffix_scores.capacity(),
        );

        let mut second = left;
        assert!(second.combine_with_fresh_left_seed_with_workspace(
            &right,
            &read,
            &reference,
            &(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 0 },
            -1_000,
            extension_policy(),
            Some(KnownSpliceSite { left: 108 }),
            false,
            &mut workspace,
        ));
        assert_eq!(first, second);
        assert_eq!(
            backing,
            (
                workspace.reference_buffer.as_ptr(),
                workspace.reference_buffer.capacity(),
                workspace.other_reference_buffer.as_ptr(),
                workspace.other_reference_buffer.capacity(),
                workspace.prefix_scores.as_ptr(),
                workspace.prefix_scores.capacity(),
                workspace.suffix_scores.as_ptr(),
                workspace.suffix_scores.capacity(),
            )
        );
    }

    #[test]
    fn calculate_score_keeps_valid_canonical_anchor_boundaries() {
        let short_read = OwnedRead::new(30);
        let short_probability = FixedSpliceProbability::new(0.91);
        let mut threshold_boundary = extension_hit(
            0,
            30,
            100,
            100,
            vec![Edit::splice(7, 8_192, SpliceDirection::Forward, false)],
        );
        assert_eq!(
            threshold_boundary.calculate_score(
                &short_read.view(),
                &short_probability,
                &ParityScoring,
                splice_score_parity_policy(),
            ),
            0
        );
        assert_eq!(short_probability.calls.get(), 1);

        let long_read = OwnedRead::new(150);
        let unused_probability = FixedSpliceProbability::new(0.0);
        let mut clean_long_anchor = extension_hit(
            0,
            150,
            100,
            100,
            vec![Edit::splice(137, 71_912, SpliceDirection::Forward, false)],
        );
        assert_eq!(
            clean_long_anchor.calculate_score(
                &long_read.view(),
                &unused_probability,
                &ParityScoring,
                splice_score_parity_policy(),
            ),
            0
        );
        assert_eq!(max_intron_len(13, 7), 4_194_304);
        assert_eq!(unused_probability.calls.get(), 0);
    }

    #[test]
    fn forward_splice_probability_packs_ambiguous_donor_and_acceptor_bases_as_a() {
        let mut reference = vec![0; 300];
        reference[106] = 4;
        reference[109] = 2;
        reference[110] = 3;
        reference[195] = 4;
        reference[208] = 2;

        assert_packed_splice_probability_call(reference, SpliceDirection::Forward, (0x0b00, 0x08));
    }

    #[test]
    fn reverse_splice_probability_packs_ambiguous_donor_and_acceptor_bases_before_complementing() {
        let mut reference = vec![0; 300];
        reference[109] = 1;
        reference[110] = 3;
        reference[122] = 4;
        reference[208] = 1;
        reference[211] = 4;

        assert_packed_splice_probability_call(
            reference,
            SpliceDirection::Reverse,
            (0x3fbff, 0x3fffffcb),
        );
    }

    #[test]
    fn trim5_preserves_hit_state_and_recalculates_the_cpp_trim_sensitive_splice_score() {
        let read = OwnedRead::new(20);
        let splice = Edit::splice(0, 100, SpliceDirection::Forward, false);
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(4, 14),
            Trims {
                five_prime: 0,
                three_prime: 2,
            },
            ReferencePosition::new(0, 100, 1_000),
            vec![splice],
        );
        hit.haplotype_cursors.assign_from_slice(&[HaplotypeCursor {
            haplotype_index: 11,
            alt_index: 13,
        }]);
        hit.repeat = true;
        hit.hit_count = 17;
        hit.score = GenomeHitScore {
            alignment: 123,
            local: 456,
            splice: 789.0,
        };
        let original_read_span = hit.read_span;
        let original_reference = hit.reference;
        let original_right_ref_end = hit.right_ref_end();
        let original_edits = hit.edits.clone();
        let original_haplotype_cursors = hit.haplotype_cursors.clone();
        let policy = GenomeHitPolicy {
            min_k_local: 3,
            min_intron_len: 20,
            max_intron_len: 10_000,
            min_anchor_len: 2,
            min_anchor_len_noncanonical: 2,
        };

        hit.trim5(
            4,
            &read.view(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 1 },
            policy,
        );

        assert_eq!(
            hit.trims,
            Trims {
                five_prime: 4,
                three_prime: 2,
            }
        );
        assert_eq!(hit.orientation, Orientation::Forward);
        assert_eq!(hit.read_span, original_read_span);
        assert_eq!(hit.reference, original_reference);
        assert_eq!(hit.right_ref_end(), original_right_ref_end);
        assert_eq!(hit.edits, original_edits);
        assert_eq!(hit.haplotype_cursors, original_haplotype_cursors);
        assert!(hit.repeat);
        assert_eq!(hit.hit_count, 17);
        assert_eq!(
            hit.score,
            GenomeHitScore {
                alignment: CXX_MIN_I32 + 5,
                local: 0,
                splice: 100.0,
            }
        );
    }

    #[test]
    #[should_panic]
    fn trim5_rejects_a_value_different_from_the_cpp_read_offset() {
        let read = OwnedRead::new(8);
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(2, 4),
            Trims::default(),
            ReferencePosition::new(0, 100, 1_000),
            Vec::new(),
        );

        hit.trim5(
            1,
            &read.view(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 1 },
            extension_policy(),
        );
    }

    #[test]
    #[should_panic]
    fn trim5_rejects_a_nonzero_previous_cpp_trim() {
        let read = OwnedRead::new(8);
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(2, 4),
            Trims {
                five_prime: 1,
                three_prime: 0,
            },
            ReferencePosition::new(0, 100, 1_000),
            Vec::new(),
        );

        hit.trim5(
            2,
            &read.view(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 1 },
            extension_policy(),
        );
    }

    #[test]
    fn trim3_overwrites_only_the_cpp_trim_and_rescores_from_oriented_prefix_qualities() {
        let forward = vec![0; 8];
        let reverse_complement = vec![3; 8];
        let qualities = vec![b'I'; 8];
        let reverse_qualities = (33_u8..=40).collect::<Vec<_>>();
        let read = GenomeHitRead::new(
            &forward,
            &reverse_complement,
            &qualities,
            &reverse_qualities,
        );
        let edits = vec![
            mismatch(0).with_alt_id(Some(7)),
            Edit::splice(1, 25, SpliceDirection::Forward, true),
            Edit::new(EditKind::ReadGap, 3, b'A', b'-').with_alt_id(Some(9)),
        ];
        let mut hit = GenomeHit::new(
            Orientation::ReverseComplement,
            ReadSpan::new(2, 4),
            Trims {
                five_prime: 1,
                three_prime: 2,
            },
            ReferencePosition::new(4, 100, 1_000),
            edits.clone(),
        );
        hit.haplotype_cursors.assign_from_slice(&[HaplotypeCursor {
            haplotype_index: 11,
            alt_index: 13,
        }]);
        hit.repeat = true;
        hit.hit_count = 17;
        hit.score = GenomeHitScore {
            alignment: 999,
            local: 888,
            splice: 777.0,
        };
        let original_read_span = hit.read_span;
        let original_reference = hit.reference;
        let original_right_ref_end = hit.right_ref_end();
        let original_haplotype_cursors = hit.haplotype_cursors.clone();

        hit.trim3(
            3,
            &read,
            &TestSpliceProbability,
            &PrefixQualityScoring,
            extension_policy(),
        );

        assert_eq!(
            hit.trims,
            Trims {
                five_prime: 1,
                three_prime: 3,
            }
        );
        assert_eq!(hit.read_span, original_read_span);
        assert_eq!(hit.reference, original_reference);
        assert_eq!(hit.right_ref_end(), original_right_ref_end);
        assert_eq!(hit.edits.as_ref(), edits.as_slice());
        assert_eq!(hit.haplotype_cursors, original_haplotype_cursors);
        assert!(hit.repeat);
        assert_eq!(hit.hit_count, 17);
        assert_eq!(
            hit.score,
            GenomeHitScore {
                alignment: 1,
                local: 0,
                splice: 0.0,
            }
        );
    }

    #[test]
    fn trim3_recalculates_the_cpp_trim_sensitive_novel_splice_penalty() {
        let read = OwnedRead::new(20);
        let splice = Edit::splice(14, 100, SpliceDirection::Forward, false);
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(0, 16),
            Trims::default(),
            ReferencePosition::new(0, 100, 1_000),
            vec![splice],
        );
        hit.score = GenomeHitScore {
            alignment: 123,
            local: 456,
            splice: 789.0,
        };
        let original_right_ref_end = hit.right_ref_end();
        let policy = GenomeHitPolicy {
            min_k_local: 3,
            min_intron_len: 20,
            max_intron_len: 10_000,
            min_anchor_len: 2,
            min_anchor_len_noncanonical: 2,
        };

        hit.trim3(
            4,
            &read.view(),
            &TestSpliceProbability,
            &TestScoring { match_bonus: 1 },
            policy,
        );

        assert_eq!(hit.trims.three_prime, 4);
        assert_eq!(hit.read_span, ReadSpan::new(0, 16));
        assert_eq!(hit.reference, ReferencePosition::new(0, 100, 1_000));
        assert_eq!(hit.right_ref_end(), original_right_ref_end);
        assert_eq!(hit.edits.as_ref(), &[splice]);
        assert_eq!(
            hit.score,
            GenomeHitScore {
                alignment: CXX_MIN_I32 + 9,
                local: 0,
                splice: 100.0,
            }
        );
    }

    #[test]
    fn orientation_round_trips_the_cxx_forward_flag() {
        for forward in [false, true] {
            let orientation = Orientation::from_cxx_forward(forward);
            assert_eq!(orientation.cxx_forward(), forward);
        }
    }

    #[test]
    fn constructor_owns_all_foundational_value_state() {
        let edit = mismatch(2);
        let hit = base_hit(vec![edit]);

        assert_eq!(hit.orientation, Orientation::Forward);
        assert_eq!(hit.read_span, ReadSpan::new(10, 8));
        assert_eq!(hit.read_span.end(), 18);
        assert_eq!(hit.trims.five_prime, 2);
        assert_eq!(hit.trims.three_prime, 3);
        assert_eq!(hit.reference, ReferencePosition::new(4, 100, 1_000));
        assert_eq!(hit.edits.as_ref(), &[edit]);
        assert!(hit.haplotype_cursors.is_empty());
        assert_eq!(hit.score, GenomeHitScore::default());
        assert!(!hit.repeat);
        assert_eq!(hit.hit_count, 1);
    }

    #[test]
    fn reverse_repeat_alignment_matches_cpp_reverse_for_all_edit_kinds() {
        let mismatch_edit = Edit::new(EditKind::Mismatch, 1, b'C', b'T');
        let mut splice = Edit::splice(2, 19, SpliceDirection::Reverse, true);
        splice.donor_sequence = 0x123;
        splice.acceptor_sequence = 0x456;
        splice.alt_id = Some(7);
        let snp = Edit::new(EditKind::Snp, 3, b'R', b'A').with_alt_id(Some(11));
        let mut read_gap = Edit::new(EditKind::ReadGap, 5, b'A', b'-');
        read_gap.pos2 = READ_GAP_SECONDARY_POSITION - 3;
        read_gap.alt_id = Some(13);
        let reference_gap = Edit::new(EditKind::ReferenceGap, 7, b'-', b'G').with_alt_id(Some(17));
        let original_edits = vec![mismatch_edit, splice, snp, read_gap, reference_gap];

        // The splice and mismatch land at the same position. C++ keeps the
        // reversed list order because GenomeHit::reverse does not request sorting.
        let expected_edits = vec![
            Edit {
                chr: b'-',
                qchr: b'C',
                pos: 22,
                ..reference_gap
            },
            Edit {
                chr: b'T',
                qchr: b'-',
                pos: 25,
                pos2: READ_GAP_SECONDARY_POSITION + 3,
                ..read_gap
            },
            Edit {
                chr: b'Y',
                qchr: b'T',
                pos: 26,
                ..snp
            },
            Edit { pos: 28, ..splice },
            Edit {
                chr: b'G',
                qchr: b'A',
                pos: 28,
                ..mismatch_edit
            },
        ];
        let reference = ReferencePosition::new(4, 100, 1_000);
        let haplotype_cursors = vec![HaplotypeCursor {
            haplotype_index: 23,
            alt_index: 29,
        }];
        let score = GenomeHitScore {
            alignment: -31,
            local: -37,
            splice: 0.75,
        };

        for (orientation, expected_orientation) in [
            (Orientation::Forward, Orientation::ReverseComplement),
            (Orientation::ReverseComplement, Orientation::Forward),
        ] {
            let mut hit = GenomeHit::new(
                orientation,
                ReadSpan::new(7, 8),
                Trims {
                    five_prime: 3,
                    three_prime: 4,
                },
                reference,
                original_edits.clone(),
            );
            hit.repeat = true;
            hit.haplotype_cursors.assign_from_slice(&haplotype_cursors);
            hit.score = score;
            hit.hit_count = 41;

            hit.reverse_repeat_alignment(30);

            assert_eq!(hit.orientation, expected_orientation);
            assert_eq!(hit.read_span, ReadSpan::new(12, 8));
            assert_eq!(
                hit.trims,
                Trims {
                    five_prime: 4,
                    three_prime: 3,
                }
            );
            assert_eq!(hit.reference, reference);
            assert!(hit.repeat);
            assert_eq!(hit.edits.as_ref(), expected_edits.as_slice());
            assert_eq!(hit.haplotype_cursors.as_ref(), haplotype_cursors.as_slice());
            assert_eq!(hit.score, score);
            assert_eq!(hit.hit_count, 41);
        }
    }

    #[test]
    fn reverse_repeat_alignment_accepts_read_gap_at_read_end() {
        let mut read_gap = Edit::new(EditKind::ReadGap, 12, b'A', b'-');
        read_gap.pos2 = READ_GAP_SECONDARY_POSITION + 5;
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(7, 3),
            Trims {
                five_prime: 2,
                three_prime: 0,
            },
            ReferencePosition::new(0, 10, 10),
            vec![read_gap],
        );

        hit.reverse_repeat_alignment(12);

        assert_eq!(hit.orientation, Orientation::ReverseComplement);
        assert_eq!(hit.read_span, ReadSpan::new(0, 3));
        assert_eq!(
            hit.trims,
            Trims {
                five_prime: 0,
                three_prime: 2,
            }
        );
        assert_eq!(
            hit.edits.as_ref(),
            &[Edit {
                chr: b'T',
                pos: 0,
                pos2: READ_GAP_SECONDARY_POSITION - 5,
                ..read_gap
            }]
        );
    }

    #[test]
    #[should_panic]
    fn reverse_repeat_alignment_rejects_alignment_past_read_end() {
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(8, 3),
            Trims {
                five_prime: 2,
                three_prime: 0,
            },
            ReferencePosition::new(0, 10, 10),
            Vec::new(),
        );

        hit.reverse_repeat_alignment(12);
    }

    #[test]
    fn cxx_eq_compares_every_cpp_identity_field() {
        let base = base_hit(vec![mismatch(2)]);

        let mut changed = base.clone();
        changed.orientation = Orientation::ReverseComplement;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.read_span.offset += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.read_span.len += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.reference.id += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.reference.offset += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.trims.five_prime += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.trims.three_prime += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.edits.clear();
        assert!(!base.cxx_eq(&changed));

        let mut changed = base.clone();
        changed.edits[0].pos += 1;
        assert!(!base.cxx_eq(&changed));
    }

    #[test]
    fn cxx_eq_ignores_non_identity_genome_hit_fields() {
        let base = base_hit(vec![mismatch(2)]);
        let mut changed = base.clone();
        changed.reference.joined_offset += 1;
        changed.repeat = true;
        changed.haplotype_cursors.push_back(HaplotypeCursor {
            haplotype_index: 7,
            alt_index: 8,
        });
        changed.score = GenomeHitScore {
            alignment: -10,
            local: -11,
            splice: 0.75,
        };
        changed.hit_count = 99;

        assert!(base.cxx_eq(&changed));
        assert_ne!(base, changed);
    }

    #[test]
    fn cxx_eq_keeps_edit_sequence_order() {
        let first = base_hit(vec![mismatch(1), mismatch(4)]);
        let second = base_hit(vec![mismatch(4), mismatch(1)]);
        assert!(!first.cxx_eq(&second));
    }

    #[test]
    fn gap_equality_uses_only_the_corresponding_gap_kind() {
        let read_gap = base_hit(vec![Edit::new(EditKind::ReadGap, 1, b'A', b'-')]);
        let mut other_read_gap = read_gap.clone();
        other_read_gap.edits[0] = Edit {
            chr: b'N',
            qchr: b'T',
            pos: 7,
            pos2: 3,
            splice_len: 19,
            splice_direction: SpliceDirection::Reverse,
            known_splice: true,
            donor_sequence: 20,
            acceptor_sequence: 21,
            alt_id: Some(22),
            ..other_read_gap.edits[0]
        };
        assert!(read_gap.cxx_eq(&other_read_gap));
        assert_ne!(read_gap, other_read_gap);

        let reference_gap = base_hit(vec![Edit::new(EditKind::ReferenceGap, 1, b'-', b'A')]);
        let mut other_reference_gap = reference_gap.clone();
        other_reference_gap.edits[0] = Edit {
            chr: b'T',
            qchr: b'N',
            pos: 6,
            pos2: 4,
            alt_id: Some(23),
            ..other_reference_gap.edits[0]
        };
        assert!(reference_gap.cxx_eq(&other_reference_gap));
        assert_ne!(reference_gap, other_reference_gap);

        assert!(!read_gap.cxx_eq(&reference_gap));
    }

    #[test]
    fn non_gap_edit_comparison_delegates_to_edit_cxx_eq() {
        let base = base_hit(vec![mismatch(2)]);
        let mut changed = base.clone();
        changed.edits[0].alt_id = Some(5);
        changed.edits[0].known_splice = true;

        assert!(base.cxx_eq(&changed));
        assert_ne!(base, changed);
    }

    #[test]
    fn left_segment_barriers_match_cpp_for_every_edit_kind() {
        let barriers = [
            Edit::splice(3, 20, SpliceDirection::Forward, false),
            Edit::new(EditKind::ReadGap, 3, b'A', b'-'),
            Edit::new(EditKind::ReferenceGap, 3, b'-', b'A'),
            mismatch(3).with_alt_id(Some(9)),
        ];

        for barrier in barriers {
            assert_eq!(
                base_hit(vec![barrier]).left_segment(),
                HitSegment {
                    read_span: ReadSpan::new(10, 3),
                    reference_offset: 100,
                }
            );
        }

        for transparent in [
            mismatch(3),
            Edit::new(EditKind::Snp, 3, b'C', b'T').with_alt_id(Some(9)),
        ] {
            assert_eq!(
                base_hit(vec![transparent]).left_segment(),
                HitSegment {
                    read_span: ReadSpan::new(10, 8),
                    reference_offset: 100,
                }
            );
        }
    }

    #[test]
    fn left_segment_stops_at_the_first_ordered_barrier() {
        let hit = base_hit(vec![
            mismatch(1),
            Edit::new(EditKind::ReadGap, 3, b'A', b'-'),
            Edit::splice(6, 20, SpliceDirection::Forward, false),
        ]);

        assert_eq!(hit.left_segment().read_span, ReadSpan::new(10, 3));
    }

    #[test]
    fn alt_owned_mismatch_is_a_segment_barrier() {
        let hit = base_hit(vec![mismatch(3).with_alt_id(Some(17))]);

        assert_eq!(
            hit.left_segment(),
            HitSegment {
                read_span: ReadSpan::new(10, 3),
                reference_offset: 100,
            }
        );
        assert_eq!(
            hit.right_segment(),
            HitSegment {
                read_span: ReadSpan::new(14, 4),
                reference_offset: 104,
            }
        );
    }

    #[test]
    fn unowned_mismatch_is_transparent_to_both_segments() {
        let hit = base_hit(vec![mismatch(3)]);
        let whole = HitSegment {
            read_span: ReadSpan::new(10, 8),
            reference_offset: 100,
        };

        assert_eq!(hit.left_segment(), whole);
        assert_eq!(hit.right_segment(), whole);
    }

    #[test]
    fn right_segment_barrier_consumption_matches_cpp() {
        let splice = base_hit(vec![Edit::splice(3, 11, SpliceDirection::Forward, false)]);
        assert_eq!(
            splice.right_segment(),
            HitSegment {
                read_span: ReadSpan::new(13, 5),
                reference_offset: 114,
            }
        );

        let read_gap = base_hit(vec![Edit::new(EditKind::ReadGap, 3, b'A', b'-')]);
        assert_eq!(
            read_gap.right_segment(),
            HitSegment {
                read_span: ReadSpan::new(13, 5),
                reference_offset: 104,
            }
        );

        let reference_gap = base_hit(vec![Edit::new(EditKind::ReferenceGap, 3, b'-', b'A')]);
        assert_eq!(
            reference_gap.right_segment(),
            HitSegment {
                read_span: ReadSpan::new(14, 4),
                reference_offset: 103,
            }
        );
    }

    #[test]
    fn reference_gap_read_base_is_excluded_from_the_right_segment() {
        let hit = base_hit(vec![Edit::new(EditKind::ReferenceGap, 5, b'-', b'G')]);

        let segment = hit.right_segment();
        assert_eq!(segment.read_span.offset, 16);
        assert_eq!(segment.read_span.len, 2);
        assert_eq!(segment.reference_offset, 105);
    }

    #[test]
    fn right_segment_starts_after_the_last_ordered_barrier() {
        let hit = base_hit(vec![
            Edit::new(EditKind::ReadGap, 2, b'A', b'-'),
            mismatch(4),
            mismatch(5).with_alt_id(Some(3)),
            mismatch(7),
        ]);

        assert_eq!(
            hit.right_segment(),
            HitSegment {
                read_span: ReadSpan::new(16, 2),
                reference_offset: 107,
            }
        );
    }

    #[test]
    fn right_ref_end_accounts_for_every_edit_kind() {
        let cases = [
            (mismatch(1), 108),
            (Edit::new(EditKind::Snp, 1, b'C', b'T'), 108),
            (Edit::new(EditKind::ReadGap, 1, b'A', b'-'), 109),
            (Edit::new(EditKind::ReferenceGap, 1, b'-', b'A'), 107),
            (Edit::splice(1, 13, SpliceDirection::Forward, false), 121),
        ];

        for (edit, expected) in cases {
            assert_eq!(base_hit(vec![edit]).right_ref_end(), expected);
        }

        let combined = base_hit(vec![
            mismatch(0),
            Edit::new(EditKind::ReadGap, 1, b'A', b'-'),
            Edit::new(EditKind::ReferenceGap, 2, b'-', b'A'),
            Edit::splice(3, 13, SpliceDirection::Reverse, true),
            Edit::new(EditKind::Snp, 4, b'C', b'T'),
        ]);
        assert_eq!(combined.right_ref_end(), 121);
    }

    #[test]
    #[should_panic(expected = "reference gap underflows reference end")]
    fn right_ref_end_rejects_reference_gap_underflow() {
        let mut hit = base_hit(vec![Edit::new(EditKind::ReferenceGap, 0, b'-', b'A')]);
        hit.reference.offset = 0;
        hit.read_span.len = 0;
        let _ = hit.right_ref_end();
    }

    #[test]
    #[should_panic(expected = "requires a read base after a reference gap")]
    fn right_segment_rejects_terminal_reference_gap() {
        let hit = base_hit(vec![Edit::new(EditKind::ReferenceGap, 7, b'-', b'A')]);
        let _ = hit.right_segment();
    }

    #[test]
    fn extend_uses_maximum_values_only_as_direction_gates() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let reference = TestReference { lengths: vec![200] };
        let scoring = TestScoring { match_bonus: 3 };
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Right,
            result: AltExtensionResult {
                aligned_len: 3,
                reference_ns: 0,
            },
            added_edits: Vec::new(),
        }]);
        let mut hit = extension_hit(2, 2, 50, 500, Vec::new());
        let mut extension = GenomeHitExtension { left: 0, right: 1 };

        assert!(hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            2,
        ));

        assert_eq!(extension, GenomeHitExtension { left: 0, right: 3 });
        assert_eq!(hit.read_span, ReadSpan::new(2, 5));
        assert_eq!(hit.score.alignment, 15);
        assert!(engine.scripts.is_empty());
        assert_eq!(
            engine.requests,
            vec![RecordedExtensionRequest {
                joined_offset: 502,
                sequence: owned_read.forward.clone(),
                base_read_offset: 2,
                read_offset: 4,
                read_len: 4,
                reference_id: 0,
                reference_offset: 52,
                reference_len: 14,
                direction: ExtensionDirection::Right,
                edit_count: 0,
                max_mismatches: 2,
            }]
        );
    }

    #[test]
    fn extend_left_u64_reference_offset_uses_cpp_32_bit_int_cast() {
        let reference_offset = u64::from(u32::MAX) + 0x2000;
        let (extended, extension, hit, request) = left_extension_outcome(
            reference_offset,
            AltExtensionResult {
                aligned_len: 2,
                reference_ns: 0,
            },
        );

        // C++: (int)0x1_0000_1fff - 5 - 10 = 8176.
        assert_eq!(request.reference_offset, 8_176);
        assert_eq!(request.reference_len, 15);
        assert!(extended);
        assert_eq!(extension, GenomeHitExtension { left: 2, right: 0 });
        assert_eq!(hit.read_span, ReadSpan::new(3, 5));
        assert_eq!(hit.reference.offset, reference_offset - 2);
        assert_eq!(hit.reference.joined_offset, reference_offset - 2);
    }

    #[test]
    fn extend_left_u64_reference_offset_sign_bit_uses_cpp_index_wrap() {
        let reference_offset = (1_u64 << 32) + (1_u64 << 31) + 20;
        let (extended, extension, _, request) =
            left_extension_outcome(reference_offset, AltExtensionResult::default());

        // C++ casts to -2147483628, subtracts 5 and 10, then executes
        // uint64_t reflen += rl before resetting rl to zero.
        assert_eq!(request.reference_offset, 0);
        assert_eq!(request.reference_len, 18_446_744_071_562_067_988);
        assert!(!extended);
        assert_eq!(extension, GenomeHitExtension::default());
    }

    #[test]
    fn extend_left_updates_cpp_bookkeeping_and_edit_positions() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let reference = TestReference { lengths: vec![200] };
        let scoring = TestScoring { match_bonus: 3 };
        let added_edits = vec![
            Edit::new(EditKind::ReferenceGap, 3, b'-', b'A'),
            Edit::new(EditKind::ReadGap, 4, b'C', b'-'),
            Edit::splice(4, 3, SpliceDirection::Forward, true),
        ];
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Left,
            result: AltExtensionResult {
                aligned_len: 2,
                reference_ns: 1,
            },
            added_edits,
        }]);
        let mut hit = extension_hit(5, 3, 40, 100, vec![mismatch(1)]);
        let mut extension = GenomeHitExtension { left: 99, right: 0 };

        assert!(hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            2,
        ));

        assert_eq!(extension, GenomeHitExtension { left: 2, right: 0 });
        assert_eq!(hit.read_span, ReadSpan::new(3, 5));
        assert_eq!(hit.reference.offset, 35);
        assert_eq!(hit.reference.joined_offset, 96);
        assert_eq!(
            hit.edits.iter().map(|edit| edit.pos).collect::<Vec<_>>(),
            vec![0, 1, 1, 3]
        );
        assert_eq!(
            hit.edits.iter().map(|edit| edit.kind).collect::<Vec<_>>(),
            vec![
                EditKind::ReferenceGap,
                EditKind::ReadGap,
                EditKind::Splice,
                EditKind::Mismatch,
            ]
        );
        assert_eq!(hit.score.alignment, 3);
        assert!(engine.scripts.is_empty());
        assert_eq!(
            engine.requests,
            vec![RecordedExtensionRequest {
                joined_offset: 100,
                sequence: owned_read.forward.clone(),
                base_read_offset: 4,
                read_offset: 4,
                read_len: 5,
                reference_id: 0,
                reference_offset: 25,
                reference_len: 15,
                direction: ExtensionDirection::Left,
                edit_count: 1,
                max_mismatches: 2,
            }]
        );
    }

    #[test]
    fn extend_zero_length_mm_zero_clears_edits_and_returns_before_right_or_rescore() {
        let owned_read = OwnedRead::new(6);
        let read = owned_read.view();
        let reference = TestReference { lengths: vec![200] };
        let scoring = TestScoring { match_bonus: 3 };
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Left,
            result: AltExtensionResult {
                aligned_len: 1,
                reference_ns: 0,
            },
            added_edits: vec![Edit::new(EditKind::Mismatch, 1, b'C', b'A')],
        }]);
        let mut hit = extension_hit(2, 0, 40, 100, Vec::new());
        hit.score = GenomeHitScore {
            alignment: 17,
            local: 18,
            splice: 0.5,
        };
        let original_score = hit.score;
        let mut extension = GenomeHitExtension { left: 1, right: 1 };

        assert!(!hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            0,
        ));

        assert_eq!(extension, GenomeHitExtension::default());
        assert_eq!(hit.read_span, ReadSpan::new(2, 0));
        assert!(hit.edits.is_empty());
        assert_eq!(hit.score, original_score);
        assert!(engine.scripts.is_empty());
        assert_eq!(engine.requests.len(), 1);
        assert_eq!(engine.requests[0].direction, ExtensionDirection::Left);
    }

    #[test]
    fn extend_right_request_uses_cpp_reference_extension_rules() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let reference = TestReference { lengths: vec![68] };
        let scoring = TestScoring { match_bonus: 3 };
        let edits = vec![
            Edit::new(EditKind::ReferenceGap, 0, b'-', b'A'),
            Edit::new(EditKind::ReadGap, 1, b'C', b'-'),
            Edit::splice(2, 7, SpliceDirection::Forward, true),
            Edit::new(EditKind::Mismatch, 3, b'N', b'A'),
        ];
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Right,
            result: AltExtensionResult {
                aligned_len: 2,
                reference_ns: 0,
            },
            added_edits: Vec::new(),
        }]);
        let mut hit = extension_hit(2, 4, 50, 1_000, edits);
        let mut extension = GenomeHitExtension { left: 0, right: 1 };

        assert!(hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            4,
        ));

        assert_eq!(extension, GenomeHitExtension { left: 0, right: 2 });
        assert_eq!(hit.read_span, ReadSpan::new(2, 6));
        assert_eq!(hit.score.alignment, 6);
        assert!(engine.scripts.is_empty());
        assert_eq!(
            engine.requests,
            vec![RecordedExtensionRequest {
                joined_offset: 1_010,
                sequence: owned_read.forward.clone(),
                base_read_offset: 2,
                read_offset: 6,
                read_len: 4,
                reference_id: 0,
                reference_offset: 61,
                reference_len: 7,
                direction: ExtensionDirection::Right,
                edit_count: 4,
                max_mismatches: 4,
            }]
        );
    }

    #[test]
    fn extend_right_request_wraps_ht2l_int_narrowing_like_gcc() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let reference_offset = (1_u64 << 32) + 32;
        let splice_len = (i32::MAX as u32) + 1;
        let reference = TestReference {
            lengths: vec![reference_offset + u64::from(splice_len) + 100],
        };
        let scoring = TestScoring { match_bonus: 3 };
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Right,
            result: AltExtensionResult::default(),
            added_edits: Vec::new(),
        }]);
        let mut hit = extension_hit(
            2,
            4,
            reference_offset,
            1_000,
            vec![Edit::splice(2, splice_len, SpliceDirection::Forward, true)],
        );
        let mut extension = GenomeHitExtension { left: 0, right: 1 };

        assert!(!hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            4,
        ));

        assert_eq!(extension, GenomeHitExtension::default());
        assert!(engine.scripts.is_empty());
        assert_eq!(engine.requests.len(), 1);
        let request = &engine.requests[0];
        let expected_reference_extension = -2_147_483_644_i32;
        assert_eq!(request.reference_offset, -2_147_483_612);
        assert_eq!(
            request.joined_offset,
            1_000_u64.wrapping_add(expected_reference_extension as u64)
        );
        assert_eq!(request.reference_len, 14);
        assert_eq!(request.direction, ExtensionDirection::Right);
    }

    #[test]
    fn extend_recalculates_score_even_when_no_extension_succeeds() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let reference = TestReference { lengths: vec![200] };
        let scoring = TestScoring { match_bonus: 3 };
        let mut engine = ScriptedAltExtensionEngine::new([ExtensionScript {
            direction: ExtensionDirection::Right,
            result: AltExtensionResult::default(),
            added_edits: Vec::new(),
        }]);
        let mut hit = extension_hit(2, 3, 50, 700, Vec::new());
        hit.score = GenomeHitScore {
            alignment: 99,
            local: 88,
            splice: 0.75,
        };
        let mut extension = GenomeHitExtension { left: 0, right: 7 };

        assert!(!hit.extend(
            &read,
            &reference,
            &mut engine,
            &TestSpliceProbability,
            &scoring,
            -100,
            extension_policy(),
            &mut extension,
            1,
        ));

        assert_eq!(extension, GenomeHitExtension::default());
        assert_eq!(hit.read_span, ReadSpan::new(2, 3));
        assert_eq!(
            hit.score,
            GenomeHitScore {
                alignment: 9,
                local: 0,
                splice: 0.0,
            }
        );
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn seed_splice_offsets_are_sorted_unique_and_keep_cpp_zero_entry() {
        let alts = vec![
            runtime_alt(10, AltType::SpliceSite, 20, false),
            runtime_alt(10, AltType::SpliceSite, 20, false),
            runtime_alt(20, AltType::SpliceSite, 10, false),
            runtime_alt(21, AltType::SpliceSite, 10, false),
            runtime_alt(22, AltType::SpliceSite, 7, false),
            runtime_alt(23, AltType::SpliceSite, 12, false),
        ];

        assert_eq!(
            find_splice_offsets(false, &alts, 0, 30),
            vec![
                (0, 0),
                (0, 1),
                (2, 1),
                (3, -1),
                (11, -1),
                (11, 1),
                (12, -1),
                (16, -1),
            ]
        );
        assert_eq!(find_splice_offsets(true, &alts, 0, 30), vec![(0, 0)]);
    }

    #[test]
    fn required_splice_offsets_wrap_at_cpp_index_width() {
        assert_eq!(
            apply_required_offset::<u32>(2, (5, -1)),
            u64::from(u32::MAX - 2)
        );
        assert_eq!(apply_required_offset::<u32>(u64::from(u32::MAX), (2, 1)), 1);
        assert_eq!(apply_required_offset::<u64>(2, (5, -1)), u64::MAX - 2);
        assert_eq!(apply_required_offset::<u64>(u64::MAX, (2, 1)), 1);
    }

    #[test]
    fn seed_offset_differences_keep_sorted_singles_then_generation_order_and_exact_cap() {
        let alts = vec![
            runtime_alt(10, AltType::SnpInsertion, 2, false),
            runtime_alt(12, AltType::SnpInsertion, 2, false),
            runtime_alt(20, AltType::SnpDeletion, 3, false),
            runtime_alt(22, AltType::SnpDeletion, 3, true),
            runtime_alt(30, AltType::SnpInsertion, 4, false),
            runtime_alt(40, AltType::SnpDeletion, 5, false),
            runtime_alt(44, AltType::SnpDeletion, 5, true),
        ];
        let (offsets, single_count) = find_offset_differences(false, &alts, 0, 50);

        assert_eq!(single_count, 5);
        assert_eq!(
            offsets,
            vec![
                (0, 0),
                (2, -1),
                (3, 1),
                (4, -1),
                (5, 1),
                (1, 1),
                (4, 1),
                (2, 1),
                (1, -1),
                (3, -1),
                (5, -1),
            ]
        );

        let mut capped_at_four = offsets.clone();
        cap_offset_differences(
            &mut capped_at_four,
            single_count,
            GraphPolicy::new(15, true, true, true),
        );
        assert_eq!(capped_at_four, offsets[..single_count + 4]);

        let mut capped_at_five = offsets.clone();
        cap_offset_differences(
            &mut capped_at_five,
            single_count,
            GraphPolicy::new(20, false, false, false),
        );
        assert_eq!(capped_at_five, offsets[..single_count + 5]);
    }

    #[test]
    fn seed_adjustment_calls_capped_offsets_in_cpp_order_with_rightward_zero_mm_requests() {
        let owned_read = OwnedRead::new(12);
        let read = owned_read.view();
        let alts = vec![
            runtime_alt(10, AltType::SnpInsertion, 2, false),
            runtime_alt(12, AltType::SnpInsertion, 2, false),
            runtime_alt(20, AltType::SnpDeletion, 3, false),
            runtime_alt(22, AltType::SnpDeletion, 3, true),
            runtime_alt(30, AltType::SnpInsertion, 4, false),
            runtime_alt(40, AltType::SnpDeletion, 5, false),
            runtime_alt(44, AltType::SnpDeletion, 5, true),
        ];
        let scripts = (0..9).map(|_| SeedAdjustmentScript {
            result: AltExtensionResult::default(),
            primary_edits: Vec::new(),
            candidate_edits: Vec::new(),
        });
        let mut engine = ScriptedSeedAdjustmentEngine::new(scripts);
        let mut genome_hits = Vec::new();

        let result = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::Forward,
                read_span: ReadSpan::new(3, 5),
                reference: ReferencePosition::new(2, 1_000, 25),
                linear_fm: false,
                off_rate: 4,
                alts: &alts,
                graph_policy: GraphPolicy::new(15, false, false, false),
            },
            &mut genome_hits,
            &mut engine,
        );

        assert_eq!(result, SeedAltAdjustmentResult::default());
        assert!(genome_hits.is_empty());
        assert!(engine.scripts.is_empty());
        assert_eq!(
            engine
                .requests
                .iter()
                .map(|request| (request.joined_offset, request.reference_offset))
                .collect::<Vec<_>>(),
            vec![
                (25, 1_000),
                (23, 998),
                (28, 1_003),
                (21, 996),
                (30, 1_005),
                (26, 1_001),
                (29, 1_004),
                (27, 1_002),
                (24, 999),
            ]
        );
        assert!(engine.requests.iter().all(|request| {
            request.sequence == owned_read.forward
                && request.base_read_offset == 3
                && request.read_offset == 3
                && request.read_len == 5
                && request.reference_id == 2
                && request.reference_len == 15
                && request.direction == ExtensionDirection::Right
                && request.edit_count == 0
                && request.candidate_edits_requested
                && request.max_mismatches == 0
        }));
    }

    #[test]
    fn seed_adjustment_narrows_ht2l_reference_offset_like_gcc_int() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let read_span = ReadSpan::new(1, 4);
        let reference_offset = (1_u64 << 32) + (i32::MAX as u64) + 17;
        let joined_offset = reference_offset + 100;
        let mut engine = ScriptedSeedAdjustmentEngine::new([SeedAdjustmentScript {
            result: AltExtensionResult {
                aligned_len: read_span.len,
                reference_ns: 0,
            },
            primary_edits: Vec::new(),
            candidate_edits: Vec::new(),
        }]);
        let mut genome_hits = Vec::new();

        let result = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::Forward,
                read_span,
                reference: ReferencePosition::new(0, reference_offset, joined_offset),
                linear_fm: false,
                off_rate: 0,
                alts: &[] as &[RuntimeAlt<u64>],
                graph_policy: GraphPolicy::default(),
            },
            &mut genome_hits,
            &mut engine,
        );

        assert_eq!(
            result,
            SeedAltAdjustmentResult {
                found: true,
                genome_hits_added: 1,
            }
        );
        assert_eq!(engine.requests.len(), 1);
        assert_eq!(engine.requests[0].reference_offset, -2_147_483_632);
        assert_eq!(engine.requests[0].joined_offset, joined_offset);
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn seed_adjustment_keeps_primary_then_unique_candidates_in_engine_discovery_order() {
        let owned_read = OwnedRead::new(12);
        let read = owned_read.view();
        let read_span = ReadSpan::new(3, 5);
        let reference = ReferencePosition::new(2, 1_000, 500);
        let existing_edit = mismatch(0);
        let primary_edit = mismatch(2);
        let candidate_one = mismatch(1).with_alt_id(Some(7));
        let duplicate_candidate_one = mismatch(1).with_alt_id(Some(99));
        let candidate_two = Edit::new(EditKind::Snp, 4, b'A', b'G');
        let mut genome_hits = vec![GenomeHit::new(
            Orientation::ReverseComplement,
            read_span,
            Trims::default(),
            reference,
            vec![existing_edit],
        )];
        let mut engine = ScriptedSeedAdjustmentEngine::new([SeedAdjustmentScript {
            result: AltExtensionResult {
                aligned_len: read_span.len,
                reference_ns: 0,
            },
            primary_edits: vec![primary_edit],
            candidate_edits: vec![
                vec![candidate_one],
                vec![existing_edit],
                vec![candidate_two],
                vec![duplicate_candidate_one],
            ],
        }]);

        let result = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::ReverseComplement,
                read_span,
                reference,
                linear_fm: false,
                off_rate: 0,
                alts: &[] as &[RuntimeAlt<u32>],
                graph_policy: GraphPolicy::default(),
            },
            &mut genome_hits,
            &mut engine,
        );

        assert_eq!(
            result,
            SeedAltAdjustmentResult {
                found: true,
                genome_hits_added: 3,
            }
        );
        assert_eq!(
            genome_hits
                .iter()
                .map(|hit| hit.edits.to_vec())
                .collect::<Vec<_>>(),
            vec![
                vec![existing_edit],
                vec![primary_edit],
                vec![candidate_one],
                vec![candidate_two],
            ]
        );
        assert!(engine.scripts.is_empty());
        assert_eq!(
            engine.requests,
            vec![RecordedSeedAdjustmentRequest {
                joined_offset: 500,
                sequence: owned_read.reverse_complement.clone(),
                base_read_offset: 3,
                read_offset: 3,
                read_len: 5,
                reference_id: 2,
                reference_offset: 1_000,
                reference_len: 15,
                direction: ExtensionDirection::Right,
                edit_count: 0,
                candidate_edits_requested: true,
                max_mismatches: 0,
            }]
        );
    }

    #[test]
    fn seed_adjustment_discards_duplicate_primary_candidates_before_next_offset() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let read_span = ReadSpan::new(2, 5);
        let reference = ReferencePosition::new(1, 1_000, 500);
        let duplicate_primary = mismatch(1);
        let discarded_candidate = mismatch(3);
        let unique_primary = mismatch(2);
        let retained_candidate = Edit::new(EditKind::Snp, 4, b'C', b'A');
        let alts = vec![runtime_alt(500, AltType::SnpInsertion, 2, false)];
        let mut genome_hits = vec![GenomeHit::new(
            Orientation::Forward,
            read_span,
            Trims::default(),
            ReferencePosition::new(1, 1_000, 999),
            vec![duplicate_primary],
        )];
        let mut engine = ScriptedSeedAdjustmentEngine::new([
            SeedAdjustmentScript {
                result: AltExtensionResult {
                    aligned_len: read_span.len,
                    reference_ns: 0,
                },
                primary_edits: vec![duplicate_primary],
                candidate_edits: vec![vec![discarded_candidate]],
            },
            SeedAdjustmentScript {
                result: AltExtensionResult {
                    aligned_len: read_span.len,
                    reference_ns: 0,
                },
                primary_edits: vec![unique_primary],
                candidate_edits: vec![vec![retained_candidate]],
            },
        ]);

        let result = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::Forward,
                read_span,
                reference,
                linear_fm: false,
                off_rate: 0,
                alts: &alts,
                graph_policy: GraphPolicy::default(),
            },
            &mut genome_hits,
            &mut engine,
        );

        assert_eq!(
            result,
            SeedAltAdjustmentResult {
                found: true,
                genome_hits_added: 2,
            }
        );
        assert_eq!(
            engine
                .requests
                .iter()
                .map(|request| (request.joined_offset, request.reference_offset))
                .collect::<Vec<_>>(),
            vec![(500, 1_000), (498, 998)]
        );
        assert_eq!(genome_hits[1].edits.as_ref(), &[unique_primary]);
        assert_eq!(genome_hits[2].edits.as_ref(), &[retained_candidate]);
        assert!(
            genome_hits
                .iter()
                .all(|hit| hit.edits.as_ref() != &[discarded_candidate])
        );
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn seed_adjustment_visits_all_splice_offsets_and_separates_last_found_from_delta() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let read_span = ReadSpan::new(2, 5);
        let reference = ReferencePosition::new(1, 1_000, 105);
        let alts = vec![
            runtime_alt(100, AltType::SpliceSite, 110, false),
            runtime_alt(110, AltType::SpliceSite, 100, false),
        ];
        let mut engine = ScriptedSeedAdjustmentEngine::new([
            SeedAdjustmentScript {
                result: AltExtensionResult {
                    aligned_len: read_span.len,
                    reference_ns: 0,
                },
                primary_edits: vec![mismatch(0)],
                candidate_edits: Vec::new(),
            },
            SeedAdjustmentScript {
                result: AltExtensionResult {
                    aligned_len: read_span.len,
                    reference_ns: 0,
                },
                primary_edits: vec![mismatch(1)],
                candidate_edits: Vec::new(),
            },
            SeedAdjustmentScript {
                result: AltExtensionResult::default(),
                primary_edits: Vec::new(),
                candidate_edits: Vec::new(),
            },
        ]);
        let mut genome_hits = Vec::new();

        let result = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::Forward,
                read_span,
                reference,
                linear_fm: false,
                off_rate: 2,
                alts: &alts,
                graph_policy: GraphPolicy::default(),
            },
            &mut genome_hits,
            &mut engine,
        );

        assert_eq!(
            result,
            SeedAltAdjustmentResult {
                found: false,
                genome_hits_added: 2,
            }
        );
        assert_eq!(genome_hits.len(), 2);
        assert_eq!(
            engine
                .requests
                .iter()
                .map(|request| (request.joined_offset, request.reference_offset))
                .collect::<Vec<_>>(),
            vec![(105, 1_000), (94, 989), (116, 1_011)]
        );
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn member_adjustment_linear_fm_returns_immediately_without_touching_hit_or_engine() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let other_alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let graph_policy = GraphPolicy::new(16, false, false, false);
        let mut engine = ScriptedSeedAdjustmentEngine::new([]).with_context(
            AltExtensionContext::new(&other_alts, GraphPolicy::new(99, true, true, true)),
        );
        let mut hit = GenomeHit::new(
            Orientation::ReverseComplement,
            ReadSpan::new(2, 5),
            Trims::default(),
            ReferencePosition::new(3, 700, 900),
            vec![mismatch(1)],
        );
        hit.haplotype_cursors.push_back(HaplotypeCursor {
            haplotype_index: 4,
            alt_index: 5,
        });
        let original = hit.clone();

        assert!(hit.adjust_with_alts(&read, true, 4, &alts, graph_policy, &mut engine,));

        assert_eq!(hit, original);
        assert!(engine.requests.is_empty());
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn fresh_member_adjustment_skips_alt_engine_for_exact_non_n_reference_match() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let read_span = ReadSpan::new(2, 5);
        let mut reference_bases = vec![0; 20];
        reference_bases[7..12].copy_from_slice(&owned_read.forward[2..7]);
        let reference = SequenceReference {
            bases: reference_bases,
        };
        let alts = Vec::<RuntimeAlt<u32>>::new();
        let graph_policy = GraphPolicy::default();
        let mut engine = ScriptedSeedAdjustmentEngine::new([])
            .with_context(AltExtensionContext::new(&alts, graph_policy));
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            read_span,
            Trims::default(),
            ReferencePosition::new(0, 7, 700),
            Vec::new(),
        );
        let mut scratch = Vec::new();

        assert!(hit.adjust_fresh_with_alts_exact_reference(
            &read,
            false,
            4,
            &alts,
            graph_policy,
            &mut engine,
            &reference,
            &mut scratch,
        ));

        assert!(hit.edits.is_empty());
        assert!(hit.haplotype_cursors.is_empty());
        assert!(engine.requests.is_empty());
        assert_eq!(scratch, owned_read.forward[2..7]);
    }

    #[test]
    fn fresh_member_adjustment_falls_back_to_alt_engine_on_reference_mismatch() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let read_span = ReadSpan::new(2, 5);
        let reference = SequenceReference { bases: vec![3; 20] };
        let alts = Vec::<RuntimeAlt<u32>>::new();
        let graph_policy = GraphPolicy::default();
        let mut engine = ScriptedSeedAdjustmentEngine::new([SeedAdjustmentScript {
            result: AltExtensionResult {
                aligned_len: read_span.len,
                reference_ns: 0,
            },
            primary_edits: Vec::new(),
            candidate_edits: Vec::new(),
        }])
        .with_context(AltExtensionContext::new(&alts, graph_policy));
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            read_span,
            Trims::default(),
            ReferencePosition::new(0, 7, 700),
            Vec::new(),
        );
        let mut scratch = Vec::new();

        assert!(hit.adjust_fresh_with_alts_exact_reference(
            &read,
            false,
            4,
            &alts,
            graph_policy,
            &mut engine,
            &reference,
            &mut scratch,
        ));

        assert_eq!(engine.requests.len(), 1);
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn fresh_member_adjustment_falls_back_to_alt_engine_when_read_contains_n() {
        let mut owned_read = OwnedRead::new(10);
        owned_read.forward[4] = 4;
        let read = owned_read.view();
        let read_span = ReadSpan::new(2, 5);
        let mut reference_bases = vec![0; 20];
        reference_bases[7..12].copy_from_slice(&owned_read.forward[2..7]);
        let reference = SequenceReference {
            bases: reference_bases,
        };
        let alts = Vec::<RuntimeAlt<u32>>::new();
        let graph_policy = GraphPolicy::default();
        let mut engine = ScriptedSeedAdjustmentEngine::new([SeedAdjustmentScript {
            result: AltExtensionResult {
                aligned_len: read_span.len,
                reference_ns: 1,
            },
            primary_edits: Vec::new(),
            candidate_edits: Vec::new(),
        }])
        .with_context(AltExtensionContext::new(&alts, graph_policy));
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            read_span,
            Trims::default(),
            ReferencePosition::new(0, 7, 700),
            Vec::new(),
        );
        let mut scratch = Vec::new();

        assert!(hit.adjust_fresh_with_alts_exact_reference(
            &read,
            false,
            4,
            &alts,
            graph_policy,
            &mut engine,
            &reference,
            &mut scratch,
        ));

        assert_eq!(engine.requests.len(), 1);
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn member_adjustment_narrows_ht2l_reference_offset_like_gcc_int() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let read_span = ReadSpan::new(1, 4);
        let reference_offset = (1_u64 << 32) + (i32::MAX as u64) + 17;
        let joined_offset = reference_offset + 100;
        let mut engine = ScriptedSeedAdjustmentEngine::new([SeedAdjustmentScript {
            result: AltExtensionResult {
                aligned_len: read_span.len,
                reference_ns: 0,
            },
            primary_edits: Vec::new(),
            candidate_edits: Vec::new(),
        }]);
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            read_span,
            Trims::default(),
            ReferencePosition::new(0, reference_offset, joined_offset),
            Vec::new(),
        );

        assert!(hit.adjust_with_alts(
            &read,
            false,
            0,
            &[] as &[RuntimeAlt<u64>],
            GraphPolicy::default(),
            &mut engine,
        ));

        assert_eq!(engine.requests.len(), 1);
        assert_eq!(engine.requests[0].reference_offset, -2_147_483_632);
        assert_eq!(engine.requests[0].joined_offset, joined_offset);
        assert!(engine.scripts.is_empty());
    }

    #[test]
    fn member_adjustment_calls_capped_offsets_in_cpp_order_and_keeps_last_failed_position() {
        let owned_read = OwnedRead::new(12);
        let read = owned_read.view();
        let alts = vec![
            runtime_alt(10, AltType::SnpInsertion, 2, false),
            runtime_alt(12, AltType::SnpInsertion, 2, false),
            runtime_alt(20, AltType::SnpDeletion, 3, false),
            runtime_alt(22, AltType::SnpDeletion, 3, true),
            runtime_alt(30, AltType::SnpInsertion, 4, false),
            runtime_alt(40, AltType::SnpDeletion, 5, false),
            runtime_alt(44, AltType::SnpDeletion, 5, true),
        ];
        let graph_policy = GraphPolicy::new(15, false, false, false);
        let scripts = (0..9).map(|index| SeedAdjustmentScript {
            result: AltExtensionResult::default(),
            primary_edits: vec![mismatch(index % 5)],
            candidate_edits: vec![vec![mismatch((index + 1) % 5)]],
        });
        let mut engine = ScriptedSeedAdjustmentEngine::new(scripts)
            .with_context(AltExtensionContext::new(&alts, graph_policy));
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(3, 5),
            Trims::default(),
            ReferencePosition::new(2, 1_000, 25),
            vec![mismatch(4)],
        );

        assert!(!hit.adjust_with_alts(&read, false, 4, &alts, graph_policy, &mut engine,));

        assert_eq!(hit.reference, ReferencePosition::new(2, 999, 24));
        assert!(hit.edits.is_empty());
        assert!(engine.scripts.is_empty());
        assert_eq!(
            engine
                .requests
                .iter()
                .map(|request| (request.joined_offset, request.reference_offset))
                .collect::<Vec<_>>(),
            vec![
                (25, 1_000),
                (23, 998),
                (28, 1_003),
                (21, 996),
                (30, 1_005),
                (26, 1_001),
                (29, 1_004),
                (27, 1_002),
                (24, 999),
            ]
        );
        assert_eq!(
            engine
                .requests
                .iter()
                .map(|request| request.edit_count)
                .collect::<Vec<_>>(),
            vec![1, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert!(engine.requests.iter().all(|request| {
            request.sequence == owned_read.forward
                && request.base_read_offset == 3
                && request.read_offset == 3
                && request.read_len == 5
                && request.reference_id == 2
                && request.reference_len == 15
                && request.direction == ExtensionDirection::Right
                && request.candidate_edits_requested
                && request.max_mismatches == 0
        }));
    }

    #[test]
    fn member_adjustment_preserves_initial_edits_then_ignores_candidate_hit_materialization() {
        let owned_read = OwnedRead::new(10);
        let read = owned_read.view();
        let alts = vec![runtime_alt(500, AltType::SnpInsertion, 2, false)];
        let graph_policy = GraphPolicy::new(16, false, false, false);
        let retained_primary = mismatch(2).with_alt_id(Some(7));
        let ignored_candidate = Edit::new(EditKind::Snp, 4, b'A', b'G');
        let mut engine = ScriptedSeedAdjustmentEngine::new([
            SeedAdjustmentScript {
                result: AltExtensionResult {
                    aligned_len: 4,
                    reference_ns: 0,
                },
                primary_edits: vec![mismatch(0)],
                candidate_edits: vec![vec![mismatch(1)]],
            },
            SeedAdjustmentScript {
                result: AltExtensionResult {
                    aligned_len: 5,
                    reference_ns: 0,
                },
                primary_edits: vec![retained_primary],
                candidate_edits: vec![vec![ignored_candidate]],
            },
        ])
        .with_context(AltExtensionContext::new(&alts, graph_policy));
        let mut hit = GenomeHit::new(
            Orientation::ReverseComplement,
            ReadSpan::new(2, 5),
            Trims::default(),
            ReferencePosition::new(1, 1_000, 500),
            vec![mismatch(4)],
        );

        assert!(hit.adjust_with_alts(&read, false, 0, &alts, graph_policy, &mut engine,));

        assert_eq!(hit.reference, ReferencePosition::new(1, 998, 498));
        assert_eq!(hit.edits.as_ref(), &[retained_primary]);
        assert_ne!(hit.edits.as_ref(), &[ignored_candidate]);
        assert!(engine.scripts.is_empty());
        assert_eq!(engine.requests.len(), 2);
        assert_eq!(
            engine
                .requests
                .iter()
                .map(|request| request.edit_count)
                .collect::<Vec<_>>(),
            vec![1, 0]
        );
        assert!(engine.requests.iter().all(|request| {
            request.sequence == owned_read.reverse_complement
                && request.candidate_edits_requested
                && request.direction == ExtensionDirection::Right
        }));
    }

    #[test]
    #[should_panic(expected = "ALT extension engine context differs from adjustWithALT inputs")]
    fn member_adjustment_rejects_split_alt_engine_context() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let other_alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let graph_policy = GraphPolicy::new(16, false, false, false);
        let mut engine = ScriptedSeedAdjustmentEngine::new([])
            .with_context(AltExtensionContext::new(&other_alts, graph_policy));
        let mut hit = GenomeHit::new(
            Orientation::Forward,
            ReadSpan::new(1, 5),
            Trims::default(),
            ReferencePosition::new(0, 100, 100),
            Vec::new(),
        );

        let _ = hit.adjust_with_alts(&read, false, 0, &alts, graph_policy, &mut engine);
    }

    #[test]
    #[should_panic(expected = "ALT extension engine context differs from adjustWithALT inputs")]
    fn nonlinear_seed_adjustment_rejects_split_alt_engine_context() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let other_alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let graph_policy = GraphPolicy::new(16, false, false, false);
        let mut engine = ScriptedSeedAdjustmentEngine::new([])
            .with_context(AltExtensionContext::new(&other_alts, graph_policy));
        let mut genome_hits = Vec::new();

        let _ = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::Forward,
                read_span: ReadSpan::new(1, 5),
                reference: ReferencePosition::new(0, 100, 100),
                linear_fm: false,
                off_rate: 0,
                alts: &alts,
                graph_policy,
            },
            &mut genome_hits,
            &mut engine,
        );
    }

    #[test]
    fn linear_seed_adjustment_pushes_one_hit_without_calling_alt_engine() {
        let owned_read = OwnedRead::new(8);
        let read = owned_read.view();
        let alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let other_alts = vec![runtime_alt(100, AltType::SnpInsertion, 2, false)];
        let mut engine = ScriptedSeedAdjustmentEngine::new([]).with_context(
            AltExtensionContext::new(&other_alts, GraphPolicy::new(99, true, true, true)),
        );
        let mut genome_hits = Vec::new();

        let result = GenomeHit::adjust_seed_with_alts(
            SeedAltAdjustmentRequest {
                read,
                orientation: Orientation::Forward,
                read_span: ReadSpan::new(1, 5),
                reference: ReferencePosition::new(3, 700, 900),
                linear_fm: true,
                off_rate: 4,
                alts: &alts,
                graph_policy: GraphPolicy::default(),
            },
            &mut genome_hits,
            &mut engine,
        );

        assert_eq!(
            result,
            SeedAltAdjustmentResult {
                found: true,
                genome_hits_added: 1,
            }
        );
        assert_eq!(genome_hits.len(), 1);
        assert!(genome_hits[0].edits.is_empty());
        assert!(engine.requests.is_empty());
        assert!(engine.scripts.is_empty());
    }
}
