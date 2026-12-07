//! Source-faithful planning primitives for HISAT2's blockwise suffix array.
//!
//! This module currently covers deterministic sample planning, ranked
//! difference-cover construction, streaming block membership, and the
//! difference-cover multikey block sorter, and the source-shaped single-thread
//! on-demand iterator. Parallel V-sort and the threaded numbered block-file
//! producer/ordered consumer lifecycle are source-shaped as well. The same
//! algorithms consume both byte-per-base and pristine-shaped 2-bit DNA text.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::index::IndexFormat;

// Instance-owned fault points exercise the production retry/cleanup path.
// Release builds carry no state and the checks compile away.
#[derive(Clone, Default)]
pub(crate) struct LinearBuildHooks {
    #[cfg(test)]
    pub(crate) state: Option<Arc<LinearBuildFault>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinearBuildPoint {
    Probe,
    DifferenceCover,
    WorkerStart,
    Worker,
    GlobalArrays,
    PartialOutput,
}

#[cfg(test)]
pub(crate) struct LinearBuildFault {
    pub(crate) point: LinearBuildPoint,
    pub(crate) error: SuffixArrayBuildError,
    pub(crate) repeat: bool,
    skip_hits: usize,
    pub(crate) hits: std::sync::atomic::AtomicUsize,
    pub(crate) attempts: Mutex<Vec<(u64, u32)>>,
    pub(crate) temp_paths: Mutex<Vec<PathBuf>>,
    pub(crate) partial_bytes: std::sync::atomic::AtomicU64,
}

impl LinearBuildHooks {
    #[cfg(test)]
    pub(crate) fn failing(
        point: LinearBuildPoint,
        error: SuffixArrayBuildError,
        repeat: bool,
    ) -> Self {
        Self::failing_after(point, error, repeat, 0)
    }

    #[cfg(test)]
    pub(crate) fn failing_after(
        point: LinearBuildPoint,
        error: SuffixArrayBuildError,
        repeat: bool,
        skip_hits: usize,
    ) -> Self {
        Self {
            state: Some(Arc::new(LinearBuildFault {
                point,
                error,
                repeat,
                skip_hits,
                hits: Default::default(),
                attempts: Default::default(),
                temp_paths: Default::default(),
                partial_bytes: Default::default(),
            })),
        }
    }
    #[inline]
    pub(crate) fn check(&self, point: LinearBuildPoint) -> Result<(), SuffixArrayBuildError> {
        #[cfg(test)]
        if let Some(state) = &self.state {
            if state.point == point {
                let hit = state.hits.fetch_add(1, Ordering::Relaxed);
                if hit >= state.skip_hits && (state.repeat || hit == state.skip_hits) {
                    return Err(state.error);
                }
            }
        }
        let _ = point;
        Ok(())
    }

    pub(crate) fn record_attempt(&self, attempt: &BlockwiseAllocationAttempt) {
        #[cfg(test)]
        if let Some(state) = &self.state {
            state
                .attempts
                .lock()
                .unwrap()
                .push((attempt.bmax, attempt.dcv));
        }
        let _ = attempt;
    }

    pub(crate) fn record_temp_path(&self, path: &Path) {
        #[cfg(test)]
        if let Some(state) = &self.state {
            state.temp_paths.lock().unwrap().push(path.to_path_buf());
        }
        let _ = path;
    }

    pub(crate) fn output_buffer_capacity(&self) -> usize {
        #[cfg(test)]
        if self.state.is_some() {
            return 64;
        }
        1 << 20
    }
}

/// Read-only A/C/G/T text interface consumed by the suffix-array machinery.
///
/// Pristine templates the same algorithms over both `SString<char>` and
/// `S2bDnaString`. Keeping base access behind this interface lets the Rust
/// implementation exercise the real 2-bit representation without unpacking
/// it into a byte-per-base shadow string.
pub trait DnaText: fmt::Debug + Send + Sync {
    fn len(&self) -> usize;
    fn base(&self, index: usize) -> u8;

    /// Whether every base is a two-bit code (`0..=3`). Only then does a packed
    /// integer key order equal-length prefixes exactly like per-base comparison.
    fn is_two_bit(&self) -> bool {
        false
    }

    /// The text as `S2bDnaString` words when it is stored that way: base `i`
    /// occupies bits `2 * (i & 15)` and up of word `i >> 4`.
    fn packed_words(&self) -> Option<&[u32]> {
        None
    }

    /// The `PREFIX_KEY_BASES` bases starting at `index`, most significant
    /// first, so integer order equals lexicographic order. Requires
    /// `index + PREFIX_KEY_BASES <= len()` and a two-bit text.
    fn prefix_key(&self, index: usize) -> u64 {
        (0..PREFIX_KEY_BASES).fold(0u64, |key, offset| {
            (key << 2) | u64::from(self.base(index + offset))
        })
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl DnaText for [u8] {
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }

    fn base(&self, index: usize) -> u8 {
        self[index]
    }
}

impl DnaText for Vec<u8> {
    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn base(&self, index: usize) -> u8 {
        self[index]
    }
}

impl<const N: usize> DnaText for [u8; N] {
    fn len(&self) -> usize {
        N
    }

    fn base(&self, index: usize) -> u8 {
        self[index]
    }
}

/// Source-shaped equivalent of pristine `S2bDnaString`.
///
/// Each native `u32` contains 16 bases. Base zero occupies bits 0..=1, base
/// one bits 2..=3, and so on. The unused high slots of the final word remain
/// zero, matching `S2bDnaString::install`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackedDnaString {
    words: Vec<u32>,
    len: usize,
}

impl PackedDnaString {
    pub(crate) fn try_clone(&self) -> Result<Self, SuffixArrayBuildError> {
        Ok(Self {
            words: try_clone_vec(&self.words)?,
            len: self.len,
        })
    }

    pub fn from_bases(bases: &[u8]) -> Result<Self, SuffixArrayBuildError> {
        if bases.iter().any(|&base| base >= 4) {
            return Err(SuffixArrayBuildError::InvalidBase);
        }
        let word_count = bases
            .len()
            .checked_add(15)
            .ok_or(SuffixArrayBuildError::AllocationOverflow)?
            / 16;
        let mut words = zeroed_vec(word_count)?;
        for (index, &base) in bases.iter().enumerate() {
            words[index >> 4] |= u32::from(base) << ((index & 15) << 1);
        }
        Ok(Self {
            words,
            len: bases.len(),
        })
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn storage_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u32>()
    }

    pub(crate) fn push_base(&mut self, base: u8) -> Result<(), SuffixArrayBuildError> {
        if base >= 4 {
            return Err(SuffixArrayBuildError::InvalidBase);
        }
        if (self.len & 15) == 0 {
            try_reserve_vec(&mut self.words, 1)?;
            self.words.push(0);
        }
        self.words[self.len >> 4] |= u32::from(base) << ((self.len & 15) << 1);
        self.len = self
            .len
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        Ok(())
    }
}

impl DnaText for PackedDnaString {
    fn len(&self) -> usize {
        self.len
    }

    fn base(&self, index: usize) -> u8 {
        assert!(index < self.len);
        ((self.words[index >> 4] >> ((index & 15) << 1)) & 3) as u8
    }

    fn is_two_bit(&self) -> bool {
        true
    }

    fn packed_words(&self) -> Option<&[u32]> {
        Some(&self.words)
    }

    fn prefix_key(&self, index: usize) -> u64 {
        assert!(index + PREFIX_KEY_BASES <= self.len);
        let word = index >> 4;
        let shift = (index & 15) << 1;
        // 32 bases span at most three words; the third exists whenever it is used.
        let low = u128::from(self.words[word]) | (u128::from(self.words[word + 1]) << 32);
        let high = u128::from(self.words.get(word + 2).copied().unwrap_or(0)) << 64;
        // Base `index` now sits in bits 0..=1. Reversing all bits moves it to
        // the top with its two bits swapped; swap each pair back.
        let reversed = (((low | high) >> shift) as u64).reverse_bits();
        ((reversed & 0x5555_5555_5555_5555) << 1) | ((reversed >> 1) & 0x5555_5555_5555_5555)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BlockwiseSampleOptions {
    pub format: IndexFormat,
    pub bucket_size: u64,
    pub seed: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockwiseSamplePlan {
    /// C++ clamps `BlockwiseSA::_bucketSz` to at least two.
    pub bucket_size: u64,
    /// Sorted right-hand suffix bookends. There is one more output block than
    /// there are samples; the last block ends with the empty suffix.
    pub sample_suffixes: Vec<u64>,
    /// Final block sizes including each right-hand sample or the final empty
    /// suffix. These are observational metadata, not serialized index bytes.
    pub block_sizes: Vec<u64>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DifferenceCoverOptions {
    pub format: IndexFormat,
    pub period: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DifferenceCoverLayout {
    pub period: u32,
    /// Difference-cover residues in the same order as C++ `_ds`.
    pub cover: Vec<u32>,
    /// C++ `_dmap`: for each modular difference, the first observed anchor.
    pub delta_map: Vec<u32>,
    /// C++ `_doffs`, including the final end offset.
    pub section_offsets: Vec<u64>,
    /// The unpadded `sPrime` suffix offsets in Burkhardt's mu order.
    pub sample_offsets: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DifferenceCoverRanks {
    pub layout: DifferenceCoverLayout,
    pub inverse_suffix_array: Vec<u64>,
    text_len: u64,
    residue_to_cover_index: Vec<Option<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelDifferenceCoverVSort {
    pub query_depth: usize,
    pub boundaries: Vec<usize>,
    pub partially_sorted_samples: Vec<u64>,
    pub partially_sorted_order: Vec<u64>,
    pub sorted_samples: Vec<u64>,
    pub sorted_order: Vec<u64>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BlockwiseMembershipOptions {
    pub format: IndexFormat,
    pub bucket_size: u64,
    pub period: u32,
    pub seed: u32,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BlockwiseAllocationPolicyOptions {
    pub format: IndexFormat,
    pub joined_length: u64,
    pub thread_count: usize,
    pub bmax: Option<u64>,
    pub bmax_sqrt_multiplier: Option<u64>,
    pub bmax_divisor: Option<u64>,
    pub dcv: u32,
    pub ftab_length: u64,
    pub side_size: u64,
    pub automatic_memory: bool,
    pub packed: bool,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BlockwiseAllocationAttempt {
    pub ordinal: usize,
    pub bmax: u64,
    pub dcv: u32,
    pub rewind_outputs: bool,
    /// Return value of pristine `DifferenceCoverSample::simulateAllocs`,
    /// narrowed to the index word and multiplied by `nthreads + 1` when
    /// applicable. This is the outer byte-array allocation, not a total-RSS
    /// estimate.
    pub difference_cover_outer_bytes: Option<u64>,
    /// Peak temporary word array allocated inside
    /// `DifferenceCoverSample::simulateAllocs`.
    pub difference_cover_probe_bytes: Option<u64>,
    /// Return value of pristine `KarkkainenBlockwiseSA::simulateAllocs`,
    /// narrowed to the selected index word.
    pub blockwise_outer_bytes: u64,
    /// Peak temporary word array allocated inside
    /// `KarkkainenBlockwiseSA::simulateAllocs`.
    pub blockwise_probe_bytes: u64,
    pub ftab_bytes: u64,
    pub side_bytes: u64,
    /// The source comment says 20 MB, but it allocates 20M `uint32_t`
    /// elements, i.e. 80 MiB.
    pub caution_bytes: u64,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BlockwiseAllocationTerminal {
    Success,
    FatalAllocation,
    /// Exact current `hisat2_build.cpp` behavior: the outer catch sets the
    /// global packed flag and then returns without invoking `driver` again.
    AutoPackedSwitchWithoutRetry,
    PackedMemoryExhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockwiseAllocationPlan {
    pub resolved_bmax: u64,
    pub attempts: Vec<BlockwiseAllocationAttempt>,
    pub terminal: BlockwiseAllocationTerminal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockwiseMembershipBlock {
    pub lower_sample: Option<u64>,
    pub upper_sample: Option<u64>,
    /// Scan-order members before C++ `qsort(bucket)`.
    pub unsorted_suffixes: Vec<u64>,
    /// The RHS sample, or the empty suffix for the final block.
    pub terminal_suffix: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockwiseMembershipPlan {
    pub bucket_size: u64,
    pub sample_suffixes: Vec<u64>,
    pub blocks: Vec<BlockwiseMembershipBlock>,
}

/// Single-thread, on-demand form of pristine `KarkkainenBlockwiseSA`.
///
/// Blocks are accumulated and sorted only when `next_suffix` crosses a block
/// boundary. The cursor fields intentionally mirror `_cur`, `_itrBucketIdx`,
/// `_itrBucketPos`, and `_itrPushedBackSuffix`, including the source behavior
/// that `reset_suffix_iterator` does not rewind `_itrBucketIdx`.
#[derive(Debug)]
pub struct KarkkainenBlockwiseSuffixArray<'a, T: DnaText + ?Sized = [u8]> {
    text: &'a T,
    block_text_validation: BlockTextValidation,
    period: u32,
    sample_plan: BlockwiseSamplePlan,
    difference_cover: DifferenceCoverRanks,
    current_block: usize,
    iterator_block_index: usize,
    iterator_bucket: Vec<u64>,
    iterator_bucket_position: Option<usize>,
    pushed_back_suffix: Option<u64>,
}

/// Pristine-shaped multi-thread block producer and ordered temporary-file
/// consumer. Workers claim block numbers under one mutex, write numbered
/// native-endian `.sa` files, and publish completion only after close. The
/// iterator waits for and removes those files strictly by block number.
pub struct ThreadedKarkkainenBlockwiseSuffixArray {
    format: IndexFormat,
    thread_count: usize,
    base_filename: PathBuf,
    text: ThreadedDnaText,
    block_text_validation: BlockTextValidation,
    period: u32,
    sample_plan: Arc<BlockwiseSamplePlan>,
    difference_cover: Arc<DifferenceCoverRanks>,
    shared: Arc<(Mutex<ThreadedBlockState>, Condvar)>,
    workers: Vec<thread::JoinHandle<()>>,
    launched: bool,
    iterator_block_index: usize,
    iterator_bucket: Vec<u64>,
    iterator_bucket_position: Option<usize>,
    pushed_back_suffix: Option<u64>,
    hooks: LinearBuildHooks,
    io_error: ThreadedIoError,
}

#[derive(Debug)]
struct ThreadedBlockState {
    next_block: usize,
    done: Vec<bool>,
    worker_error: Option<SuffixArrayBuildError>,
    cancelled: bool,
}

// Dispatch once per worker, so the production packed text remains concrete
// throughout suffix comparison while callers can still supply any DnaText.
#[derive(Clone)]
enum ThreadedDnaText {
    Packed(Arc<PackedDnaString>),
    Dynamic(Arc<dyn DnaText>),
}

#[derive(Clone)]
struct ThreadedBlockWorkerContext {
    format: IndexFormat,
    base_filename: PathBuf,
    text: ThreadedDnaText,
    block_text_validation: BlockTextValidation,
    period: u32,
    sample_plan: Arc<BlockwiseSamplePlan>,
    difference_cover: Arc<DifferenceCoverRanks>,
    hooks: LinearBuildHooks,
    io_error: ThreadedIoError,
}

type ThreadedIoError = Arc<Mutex<Option<(PathBuf, io::Error)>>>;

#[derive(Debug, Clone, Copy)]
enum BlockTextValidation {
    EveryBlock,
    // Only typed packed constructors may select this: packed base access
    // always yields 0..=3, and shared packed text has no interior mutation.
    PackedInvariant,
}

fn record_threaded_io_error(
    errors: &ThreadedIoError,
    path: &Path,
    source: io::Error,
) -> SuffixArrayBuildError {
    let mut error = errors.lock().unwrap_or_else(|error| error.into_inner());
    if error.is_none() {
        *error = Some((path.to_path_buf(), source));
    }
    SuffixArrayBuildError::ThreadedBlockIo
}

impl<'a, T: DnaText + ?Sized> KarkkainenBlockwiseSuffixArray<'a, T> {
    pub fn new(
        text: &'a T,
        options: BlockwiseMembershipOptions,
    ) -> Result<Self, SuffixArrayBuildError> {
        Self::new_with_hooks(text, options, &LinearBuildHooks::default())
    }

    pub(crate) fn new_with_hooks(
        text: &'a T,
        options: BlockwiseMembershipOptions,
        hooks: &LinearBuildHooks,
    ) -> Result<Self, SuffixArrayBuildError> {
        let sample_plan = plan_blockwise_samples(
            text,
            BlockwiseSampleOptions {
                format: options.format,
                bucket_size: options.bucket_size,
                seed: options.seed,
            },
        )?;
        let difference_cover = build_difference_cover_ranks_with_hooks(
            text,
            DifferenceCoverOptions {
                format: options.format,
                period: options.period,
            },
            1,
            hooks,
        )?;
        Ok(Self {
            text,
            block_text_validation: BlockTextValidation::EveryBlock,
            period: options.period,
            sample_plan,
            difference_cover,
            current_block: 0,
            iterator_block_index: 0,
            iterator_bucket: Vec::new(),
            iterator_bucket_position: None,
            pushed_back_suffix: None,
        })
    }

    pub fn len(&self) -> usize {
        self.text.len().saturating_add(1)
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn bucket_size(&self) -> u64 {
        self.sample_plan.bucket_size
    }

    pub fn sample_suffixes(&self) -> &[u64] {
        &self.sample_plan.sample_suffixes
    }

    pub fn current_bucket(&self) -> &[u64] {
        &self.iterator_bucket
    }

    pub fn current_block(&self) -> usize {
        self.current_block
    }

    pub fn iterator_block_index(&self) -> usize {
        self.iterator_block_index
    }

    pub fn iterator_bucket_position(&self) -> Option<usize> {
        self.iterator_bucket_position
    }

    pub fn pushed_back_suffix(&self) -> Option<u64> {
        self.pushed_back_suffix
    }

    pub fn is_reset(&self) -> bool {
        self.current_block == 0
    }

    pub fn suffix_iterator_is_reset(&self) -> bool {
        self.iterator_bucket.is_empty()
            && self.iterator_bucket_position.is_none()
            && self.pushed_back_suffix.is_none()
            && self.is_reset()
    }

    pub fn has_more_blocks(&self) -> bool {
        self.iterator_block_index <= self.sample_plan.sample_suffixes.len()
    }

    /// Mirror `BlockwiseSA::resetSuffixItr` exactly. In particular, pristine
    /// C++ does not reset `_itrBucketIdx` here.
    pub fn reset_suffix_iterator(&mut self) {
        self.iterator_bucket.clear();
        self.iterator_bucket_position = None;
        self.pushed_back_suffix = None;
        self.current_block = 0;
    }

    /// Fill the retained iterator bucket with one sorted `nextBlock` result.
    /// Cursor advancement remains owned by `next_suffix`, as in pristine C++.
    pub fn next_block(&mut self, block_index: usize) -> Result<&[u64], SuffixArrayBuildError> {
        let terminal_suffix = fill_unsorted_block(
            self.text,
            &self.sample_plan,
            &self.difference_cover,
            self.period,
            block_index,
            &mut self.iterator_bucket,
        )?;
        sort_block_suffixes(
            self.text,
            &self.difference_cover,
            &mut self.iterator_bucket,
            self.block_text_validation,
        )?;
        self.iterator_bucket.push(terminal_suffix);
        if self.iterator_bucket.len() as u64 != self.sample_plan.block_sizes[block_index] {
            return Err(SuffixArrayBuildError::InvalidBlockwiseMembership);
        }
        Ok(&self.iterator_bucket)
    }

    pub fn next_suffix(&mut self) -> Result<u64, SuffixArrayBuildError> {
        if let Some(suffix) = self.pushed_back_suffix.take() {
            return Ok(suffix);
        }
        while self.iterator_bucket.is_empty()
            || self
                .iterator_bucket_position
                .is_none_or(|position| position >= self.iterator_bucket.len())
        {
            if !self.has_more_blocks() {
                return Err(SuffixArrayBuildError::SuffixArrayExhausted);
            }
            let block = self.current_block;
            self.next_block(block)?;
            self.current_block = self
                .current_block
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            self.iterator_block_index = self
                .iterator_block_index
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            self.iterator_bucket_position = Some(0);
        }
        let position = self
            .iterator_bucket_position
            .ok_or(SuffixArrayBuildError::InvalidSuffixIteratorState)?;
        let suffix = self.iterator_bucket[position];
        self.iterator_bucket_position = Some(
            position
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?,
        );
        Ok(suffix)
    }

    /// Mirror `BlockwiseSA::hasMoreSuffixes`: prefetch one suffix and retain it
    /// in the pushback slot, while converting only end-of-stream to `false`.
    pub fn has_more_suffixes(&mut self) -> Result<bool, SuffixArrayBuildError> {
        if self.pushed_back_suffix.is_some() {
            return Ok(true);
        }
        match self.next_suffix() {
            Ok(suffix) => {
                self.pushed_back_suffix = Some(suffix);
                Ok(true)
            }
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(false),
            Err(error) => Err(error),
        }
    }
}

impl<'a> KarkkainenBlockwiseSuffixArray<'a, PackedDnaString> {
    pub(crate) fn new_packed_with_hooks(
        text: &'a PackedDnaString,
        options: BlockwiseMembershipOptions,
        hooks: &LinearBuildHooks,
    ) -> Result<Self, SuffixArrayBuildError> {
        let mut result = Self::new_with_hooks(text, options, hooks)?;
        result.block_text_validation = BlockTextValidation::PackedInvariant;
        Ok(result)
    }
}

impl ThreadedKarkkainenBlockwiseSuffixArray {
    pub(crate) fn new_packed_with_hooks(
        text: Arc<PackedDnaString>,
        options: BlockwiseMembershipOptions,
        thread_count: usize,
        base_filename: impl Into<PathBuf>,
        hooks: LinearBuildHooks,
    ) -> Result<Self, SuffixArrayBuildError> {
        let mut result = Self::new_with_text_and_hooks(
            text,
            ThreadedDnaText::Packed,
            options,
            thread_count,
            base_filename,
            hooks,
        )?;
        result.block_text_validation = BlockTextValidation::PackedInvariant;
        Ok(result)
    }

    pub fn new(
        text: &[u8],
        options: BlockwiseMembershipOptions,
        thread_count: usize,
        base_filename: impl Into<PathBuf>,
    ) -> Result<Self, SuffixArrayBuildError> {
        Self::new_with_text(
            Arc::new(try_clone_vec(text)?),
            options,
            thread_count,
            base_filename,
        )
    }

    pub fn new_with_text(
        text: Arc<dyn DnaText>,
        options: BlockwiseMembershipOptions,
        thread_count: usize,
        base_filename: impl Into<PathBuf>,
    ) -> Result<Self, SuffixArrayBuildError> {
        Self::new_with_text_and_hooks(
            text,
            ThreadedDnaText::Dynamic,
            options,
            thread_count,
            base_filename,
            LinearBuildHooks::default(),
        )
    }

    fn new_with_text_and_hooks<T: DnaText + ?Sized>(
        text: Arc<T>,
        store_text: fn(Arc<T>) -> ThreadedDnaText,
        options: BlockwiseMembershipOptions,
        thread_count: usize,
        base_filename: impl Into<PathBuf>,
        hooks: LinearBuildHooks,
    ) -> Result<Self, SuffixArrayBuildError> {
        if thread_count <= 1 {
            return Err(SuffixArrayBuildError::InvalidThreadCount);
        }
        let difference_cover = Arc::new(build_difference_cover_ranks_with_hooks(
            text.as_ref(),
            DifferenceCoverOptions {
                format: options.format,
                period: options.period,
            },
            thread_count,
            &hooks,
        )?);
        let sample_plan = Arc::new(plan_blockwise_samples_with_threads(
            text.as_ref(),
            BlockwiseSampleOptions {
                format: options.format,
                bucket_size: options.bucket_size,
                seed: options.seed,
            },
            thread_count,
        )?);
        let block_count = sample_plan
            .sample_suffixes
            .len()
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::AllocationOverflow)?;
        Ok(Self {
            format: options.format,
            thread_count,
            base_filename: base_filename.into(),
            text: store_text(text),
            block_text_validation: BlockTextValidation::EveryBlock,
            period: options.period,
            sample_plan,
            difference_cover,
            shared: Arc::new((
                Mutex::new(ThreadedBlockState {
                    next_block: 0,
                    done: zeroed_vec(block_count)?,
                    worker_error: None,
                    cancelled: false,
                }),
                Condvar::new(),
            )),
            workers: Vec::new(),
            launched: false,
            iterator_block_index: 0,
            iterator_bucket: Vec::new(),
            iterator_bucket_position: None,
            pushed_back_suffix: None,
            hooks,
            io_error: Arc::new(Mutex::new(None)),
        })
    }

    pub fn has_more_blocks(&self) -> bool {
        self.iterator_block_index <= self.sample_plan.sample_suffixes.len()
    }

    pub fn current_bucket(&self) -> &[u64] {
        &self.iterator_bucket
    }

    pub fn iterator_block_index(&self) -> usize {
        self.iterator_block_index
    }

    pub fn iterator_bucket_position(&self) -> Option<usize> {
        self.iterator_bucket_position
    }

    pub fn pushed_back_suffix(&self) -> Option<u64> {
        self.pushed_back_suffix
    }

    pub fn workers_launched(&self) -> bool {
        self.launched
    }

    pub fn next_suffix(&mut self) -> Result<u64, SuffixArrayBuildError> {
        self.launch_workers()?;
        if let Some(suffix) = self.pushed_back_suffix.take() {
            return Ok(suffix);
        }
        while self.iterator_bucket.is_empty()
            || self
                .iterator_bucket_position
                .is_none_or(|position| position >= self.iterator_bucket.len())
        {
            if !self.has_more_blocks() {
                return Err(SuffixArrayBuildError::SuffixArrayExhausted);
            }
            self.wait_for_block(self.iterator_block_index)?;
            let path = threaded_block_path(&self.base_filename, self.iterator_block_index);
            self.iterator_bucket = read_threaded_block_file(&path, self.format, &self.io_error)?;
            let _ = fs::remove_file(&path);
            self.iterator_block_index = self
                .iterator_block_index
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            self.iterator_bucket_position = Some(0);
        }
        let position = self
            .iterator_bucket_position
            .ok_or(SuffixArrayBuildError::InvalidSuffixIteratorState)?;
        let suffix = self.iterator_bucket[position];
        self.iterator_bucket_position = Some(
            position
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?,
        );
        Ok(suffix)
    }

    pub fn has_more_suffixes(&mut self) -> Result<bool, SuffixArrayBuildError> {
        if self.pushed_back_suffix.is_some() {
            return Ok(true);
        }
        match self.next_suffix() {
            Ok(suffix) => {
                self.pushed_back_suffix = Some(suffix);
                Ok(true)
            }
            Err(SuffixArrayBuildError::SuffixArrayExhausted) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn launch_workers(&mut self) -> Result<(), SuffixArrayBuildError> {
        if self.launched {
            return Ok(());
        }
        self.launched = true;
        try_reserve_vec(&mut self.workers, self.thread_count)?;
        let context = ThreadedBlockWorkerContext {
            format: self.format,
            base_filename: self.base_filename.clone(),
            text: self.text.clone(),
            block_text_validation: self.block_text_validation,
            period: self.period,
            sample_plan: Arc::clone(&self.sample_plan),
            difference_cover: Arc::clone(&self.difference_cover),
            hooks: self.hooks.clone(),
            io_error: Arc::clone(&self.io_error),
        };
        for worker_index in 0..self.thread_count {
            let worker_context = context.clone();
            let shared = Arc::clone(&self.shared);
            self.hooks.check(LinearBuildPoint::WorkerStart)?;
            let worker = thread::Builder::new()
                .name(format!("hisat2-sa-block-{worker_index}"))
                .spawn(move || threaded_block_worker(worker_context, shared))
                .map_err(|_| SuffixArrayBuildError::ThreadedBlockWorkerFailed)?;
            self.workers.push(worker);
        }
        Ok(())
    }

    fn wait_for_block(&self, block_index: usize) -> Result<(), SuffixArrayBuildError> {
        let (lock, ready) = &*self.shared;
        let mut state = lock
            .lock()
            .map_err(|_| SuffixArrayBuildError::ThreadedBlockWorkerFailed)?;
        while !state.done[block_index] && state.worker_error.is_none() && !state.cancelled {
            state = ready
                .wait(state)
                .map_err(|_| SuffixArrayBuildError::ThreadedBlockWorkerFailed)?;
        }
        if let Some(error) = state.worker_error {
            return Err(error);
        }
        if state.cancelled {
            return Err(SuffixArrayBuildError::ThreadedBlockWorkerFailed);
        }
        Ok(())
    }

    #[cfg(test)]
    fn wait_for_all_blocks(&self) -> Result<(), SuffixArrayBuildError> {
        for block_index in 0..self.sample_plan.block_sizes.len() {
            self.wait_for_block(block_index)?;
        }
        Ok(())
    }

    /// Check every producer, including errors published after the final row
    /// was consumed. A successful consumer alone does not prove completion.
    pub fn finish(&mut self) -> Result<(), SuffixArrayBuildError> {
        self.join_workers()
    }

    pub(crate) fn take_io_error(&mut self) -> Option<(PathBuf, io::Error)> {
        self.io_error
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
    }

    /// Stop claiming new blocks and join all producers before deleting their
    /// files or beginning another allocation attempt.
    pub fn cancel_and_finish(&mut self) -> Result<(), SuffixArrayBuildError> {
        let (lock, ready) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|error| error.into_inner());
        state.cancelled = true;
        ready.notify_all();
        drop(state);
        self.join_workers()
    }

    fn join_workers(&mut self) -> Result<(), SuffixArrayBuildError> {
        let mut error = None;
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                record_worker_error(&mut error, SuffixArrayBuildError::ThreadedBlockWorkerFailed);
            }
        }
        let state = self
            .shared
            .0
            .lock()
            .map_err(|_| SuffixArrayBuildError::ThreadedBlockWorkerFailed)?;
        if let Some(worker_error) = state.worker_error {
            record_worker_error(&mut error, worker_error);
        }
        error.map_or(Ok(()), Err)
    }
}

impl Drop for ThreadedKarkkainenBlockwiseSuffixArray {
    fn drop(&mut self) {
        let _ = self.cancel_and_finish();
    }
}

fn threaded_block_worker(
    context: ThreadedBlockWorkerContext,
    shared: Arc<(Mutex<ThreadedBlockState>, Condvar)>,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &context.text {
        ThreadedDnaText::Packed(text) => {
            threaded_block_worker_loop(text.as_ref(), &context, &shared)
        }
        ThreadedDnaText::Dynamic(text) => {
            threaded_block_worker_loop(text.as_ref(), &context, &shared)
        }
    }))
    .unwrap_or(Err(SuffixArrayBuildError::ThreadedBlockWorkerFailed));
    if let Err(error) = result {
        let (lock, ready) = &*shared;
        let mut state = lock.lock().unwrap_or_else(|error| error.into_inner());
        record_worker_error(&mut state.worker_error, error);
        state.cancelled = true;
        ready.notify_all();
    }
}

fn threaded_block_worker_loop(
    text: &(impl DnaText + ?Sized),
    context: &ThreadedBlockWorkerContext,
    shared: &Arc<(Mutex<ThreadedBlockState>, Condvar)>,
) -> Result<(), SuffixArrayBuildError> {
    let mut bucket = Vec::new();
    loop {
        let block_index = {
            let (lock, _) = &**shared;
            let mut state = lock
                .lock()
                .map_err(|_| SuffixArrayBuildError::ThreadedBlockWorkerFailed)?;
            if state.cancelled {
                return Ok(());
            }
            if state.next_block > context.sample_plan.sample_suffixes.len() {
                return Ok(());
            }
            let block_index = state.next_block;
            state.next_block = state
                .next_block
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            block_index
        };

        context.hooks.check(LinearBuildPoint::Worker)?;
        let terminal_suffix = fill_unsorted_block(
            text,
            &context.sample_plan,
            &context.difference_cover,
            context.period,
            block_index,
            &mut bucket,
        )?;
        sort_block_suffixes(
            text,
            &context.difference_cover,
            &mut bucket,
            context.block_text_validation,
        )?;
        bucket.push(terminal_suffix);
        if bucket.len() as u64 != context.sample_plan.block_sizes[block_index] {
            return Err(SuffixArrayBuildError::InvalidBlockwiseMembership);
        }
        let path = threaded_block_path(&context.base_filename, block_index);
        write_threaded_block_file(&path, context.format, &bucket, &context.io_error)?;
        bucket.clear();

        let (lock, ready) = &**shared;
        let mut state = lock
            .lock()
            .map_err(|_| SuffixArrayBuildError::ThreadedBlockWorkerFailed)?;
        state.done[block_index] = true;
        ready.notify_all();
    }
}

fn threaded_block_path(base_filename: &Path, block_index: usize) -> PathBuf {
    let mut filename = base_filename.as_os_str().to_os_string();
    filename.push(format!(".{block_index}.sa"));
    PathBuf::from(filename)
}

fn write_threaded_block_file(
    path: &Path,
    format: IndexFormat,
    bucket: &[u64],
    errors: &ThreadedIoError,
) -> Result<(), SuffixArrayBuildError> {
    let file =
        File::create(path).map_err(|source| record_threaded_io_error(errors, path, source))?;
    let mut file = BufWriter::new(file);
    let result = (|| {
        write_threaded_index_word(&mut file, format, bucket.len() as u64, path, errors)?;
        for &suffix in bucket {
            write_threaded_index_word(&mut file, format, suffix, path, errors)?;
        }
        file.flush()
            .map_err(|source| record_threaded_io_error(errors, path, source))
    })();
    drop(file.into_parts());
    result
}

fn write_threaded_index_word(
    output: &mut impl Write,
    format: IndexFormat,
    value: u64,
    path: &Path,
    errors: &ThreadedIoError,
) -> Result<(), SuffixArrayBuildError> {
    match format {
        IndexFormat::Small => output
            .write_all(
                &u32::try_from(value)
                    .map_err(|_| SuffixArrayBuildError::IndexWordOverflow)?
                    .to_ne_bytes(),
            )
            .map_err(|source| record_threaded_io_error(errors, path, source)),
        IndexFormat::Large => output
            .write_all(&value.to_ne_bytes())
            .map_err(|source| record_threaded_io_error(errors, path, source)),
    }
}

fn read_threaded_block_file(
    path: &Path,
    format: IndexFormat,
    errors: &ThreadedIoError,
) -> Result<Vec<u64>, SuffixArrayBuildError> {
    let file = File::open(path).map_err(|source| record_threaded_io_error(errors, path, source))?;
    let mut file = BufReader::new(file);
    let count = read_threaded_index_word(&mut file, format, path, errors)?;
    let count = usize::try_from(count).map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    let mut bucket = Vec::new();
    try_reserve_vec(&mut bucket, count)?;
    for _ in 0..count {
        bucket.push(read_threaded_index_word(&mut file, format, path, errors)?);
    }
    Ok(bucket)
}

fn read_threaded_index_word(
    input: &mut impl Read,
    format: IndexFormat,
    path: &Path,
    errors: &ThreadedIoError,
) -> Result<u64, SuffixArrayBuildError> {
    match format {
        IndexFormat::Small => {
            let mut bytes = [0u8; 4];
            input
                .read_exact(&mut bytes)
                .map_err(|source| record_threaded_io_error(errors, path, source))?;
            Ok(u64::from(u32::from_ne_bytes(bytes)))
        }
        IndexFormat::Large => {
            let mut bytes = [0u8; 8];
            input
                .read_exact(&mut bytes)
                .map_err(|source| record_threaded_io_error(errors, path, source))?;
            Ok(u64::from_ne_bytes(bytes))
        }
    }
}

impl DifferenceCoverRanks {
    pub fn is_covered(&self, offset: u64) -> bool {
        let residue = (offset % u64::from(self.layout.period)) as usize;
        self.residue_to_cover_index[residue].is_some()
    }

    pub fn rank(&self, offset: u64) -> Result<u64, SuffixArrayBuildError> {
        if offset >= self.text_len {
            return Err(SuffixArrayBuildError::InvalidSuffixOffset);
        }
        let period = u64::from(self.layout.period);
        let residue = (offset % period) as usize;
        let cover_index = self.residue_to_cover_index[residue]
            .ok_or(SuffixArrayBuildError::UncoveredSuffixOffset)?;
        let section_index = offset / period;
        let section_start = self.layout.section_offsets[cover_index];
        let section_end = self.layout.section_offsets[cover_index + 1];
        if section_index >= section_end - section_start {
            return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
        }
        let rank_index = section_start
            .checked_add(section_index)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        let rank_index =
            usize::try_from(rank_index).map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
        self.inverse_suffix_array
            .get(rank_index)
            .copied()
            .ok_or(SuffixArrayBuildError::InvalidDifferenceCoverRank)
    }

    pub fn break_tie(&self, left: u64, right: u64) -> Result<i64, SuffixArrayBuildError> {
        if left == right || left >= self.text_len || right >= self.text_len {
            return Err(SuffixArrayBuildError::InvalidSuffixOffset);
        }
        let left_rank = self.rank(left)?;
        let right_rank = self.rank(right)?;
        let left_rank = i64::try_from(left_rank)
            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        let right_rank = i64::try_from(right_rank)
            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        Ok(left_rank - right_rank)
    }

    /// Return C++ `OFF_MASK` as `None` when the first bases differ.
    pub fn tie_break_offset(
        &self,
        text: &(impl DnaText + ?Sized),
        left: u64,
        right: u64,
    ) -> Result<Option<u32>, SuffixArrayBuildError> {
        if text.len() as u64 != self.text_len {
            return Err(SuffixArrayBuildError::DifferenceCoverTextMismatch);
        }
        let left_index =
            usize::try_from(left).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
        let right_index =
            usize::try_from(right).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
        if left == right || left_index >= text.len() || right_index >= text.len() {
            return Err(SuffixArrayBuildError::InvalidSuffixOffset);
        }
        if text.base(left_index) != text.base(right_index) {
            return Ok(None);
        }
        let period = self.layout.period;
        let left_mod = (left % u64::from(period)) as u32;
        let right_mod = (right % u64::from(period)) as u32;
        let difference_left = if right_mod >= left_mod {
            right_mod - left_mod
        } else {
            right_mod + period - left_mod
        };
        let difference_right = if left_mod >= right_mod {
            left_mod - right_mod
        } else {
            left_mod + period - right_mod
        };
        let destination_left = self.layout.delta_map[difference_left as usize];
        let destination_right = self.layout.delta_map[difference_right as usize];
        let delta_left = if destination_left >= left_mod {
            destination_left - left_mod
        } else {
            destination_left + period - left_mod
        };
        let delta_right = if destination_right >= right_mod {
            destination_right - right_mod
        } else {
            destination_right + period - right_mod
        };
        if !self.is_covered(left + u64::from(delta_left))
            || !self.is_covered(right + u64::from(delta_left))
            || !self.is_covered(left + u64::from(delta_right))
            || !self.is_covered(right + u64::from(delta_right))
        {
            return Err(SuffixArrayBuildError::InvalidDifferenceCover);
        }
        Ok(Some(delta_left.min(delta_right)))
    }
}

/// Expose pristine's parallel V-sort partition and final worker output.
pub fn plan_parallel_difference_cover_vsort(
    text: &(impl DnaText + ?Sized),
    options: DifferenceCoverOptions,
    thread_count: usize,
) -> Result<ParallelDifferenceCoverVSort, SuffixArrayBuildError> {
    validate_difference_cover_text(text)?;
    if thread_count <= 1 {
        return Err(SuffixArrayBuildError::InvalidThreadCount);
    }
    let text_len = u64::try_from(text.len()).map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
    let layout = plan_difference_cover_layout(text_len, options)?;
    let mut sorted_samples = layout.sample_offsets;
    let mut sorted_order = Vec::new();
    try_reserve_vec(&mut sorted_order, sorted_samples.len())?;
    sorted_order.extend(0..sorted_samples.len() as u64);
    let query_depth = parallel_vsort_query_depth(thread_count);
    let mut boundaries = Vec::new();
    multikey_vsort_range(
        text,
        &mut sorted_samples,
        &mut sorted_order,
        0,
        query_depth,
        Some(&mut boundaries),
    )?;
    let partially_sorted_samples = try_clone_vec(&sorted_samples)?;
    let partially_sorted_order = try_clone_vec(&sorted_order)?;
    sort_vsort_boundaries_parallel(
        text,
        &mut sorted_samples,
        &mut sorted_order,
        &boundaries,
        query_depth,
        options.period as usize,
        thread_count,
    )?;
    Ok(ParallelDifferenceCoverVSort {
        query_depth,
        boundaries,
        partially_sorted_samples,
        partially_sorted_order,
        sorted_samples,
        sorted_order,
    })
}

/// Build the ranked difference-cover sample used by `breakTie` through the
/// pristine single-thread path.
pub fn build_difference_cover_ranks(
    text: &(impl DnaText + ?Sized),
    options: DifferenceCoverOptions,
) -> Result<DifferenceCoverRanks, SuffixArrayBuildError> {
    build_difference_cover_ranks_with_threads(text, options, 1)
}

/// Build ranked difference-cover state with pristine's single- or
/// multi-thread V-sort dispatch.
pub fn build_difference_cover_ranks_with_threads(
    text: &(impl DnaText + ?Sized),
    options: DifferenceCoverOptions,
    thread_count: usize,
) -> Result<DifferenceCoverRanks, SuffixArrayBuildError> {
    build_difference_cover_ranks_with_hooks(
        text,
        options,
        thread_count,
        &LinearBuildHooks::default(),
    )
}

fn build_difference_cover_ranks_with_hooks(
    text: &(impl DnaText + ?Sized),
    options: DifferenceCoverOptions,
    thread_count: usize,
    hooks: &LinearBuildHooks,
) -> Result<DifferenceCoverRanks, SuffixArrayBuildError> {
    validate_difference_cover_text(text)?;
    if thread_count == 0 {
        return Err(SuffixArrayBuildError::InvalidThreadCount);
    }
    let text_len = u64::try_from(text.len()).map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
    let layout = plan_difference_cover_layout(text_len, options)?;
    let sample_count = layout.sample_offsets.len();
    let padded_count = sample_count
        .checked_add(1)
        .ok_or(SuffixArrayBuildError::AllocationOverflow)?;
    let ls_size = match options.format {
        IndexFormat::Small => 0x1000_0000usize,
        IndexFormat::Large => 0x100_0000_0000_0000usize,
    };
    if padded_count >= ls_size || sample_count > i64::MAX as usize {
        return Err(SuffixArrayBuildError::LarssonSadakaneOverflow);
    }

    let mut sorted_samples = try_clone_vec(&layout.sample_offsets)?;
    let mut sample_order = Vec::new();
    try_reserve_vec(&mut sample_order, sample_count)?;
    hooks.check(LinearBuildPoint::DifferenceCover)?;
    for index in 0..sample_count {
        sample_order.push(index as u64);
    }
    if thread_count == 1 {
        multikey_vsort(text, &mut sorted_samples, &mut sample_order, options.period)?;
    } else {
        let query_depth = parallel_vsort_query_depth(thread_count);
        let mut boundaries = Vec::new();
        multikey_vsort_range(
            text,
            &mut sorted_samples,
            &mut sample_order,
            0,
            query_depth,
            Some(&mut boundaries),
        )?;
        sort_vsort_boundaries_parallel(
            text,
            &mut sorted_samples,
            &mut sample_order,
            &boundaries,
            query_depth,
            options.period as usize,
            thread_count,
        )?;
    }

    let mut inverse = zeroed_vec::<i64>(padded_count)?;
    let mut next_rank = 0i64;
    if sample_count > 0 {
        for index in 0..sample_count.saturating_sub(1) {
            let original_index = usize::try_from(sample_order[index])
                .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
            inverse[original_index] = next_rank;
            if !suffix_same_up_to(
                text,
                sorted_samples[index],
                sorted_samples[index + 1],
                options.period,
            )? {
                next_rank += 1;
            }
        }
        let original_index = usize::try_from(sample_order[sample_count - 1])
            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        inverse[original_index] = next_rank;
    }

    let sample_count_i64 =
        i64::try_from(sample_count).map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
    inverse[sample_count] = sample_count_i64;
    let mut suffix_array = Vec::new();
    try_reserve_vec(&mut suffix_array, padded_count)?;
    for &suffix in &layout.sample_offsets {
        suffix_array.push(
            i64::try_from(suffix).map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?,
        );
    }
    suffix_array.push(sample_count_i64);
    let numeric_max = match options.format {
        IndexFormat::Small => i64::from(i32::MAX),
        IndexFormat::Large => i64::MAX,
    };
    larsson_sadakane_suffix_sort(
        &mut inverse,
        &mut suffix_array,
        sample_count,
        padded_count,
        numeric_max,
    )?;
    inverse.truncate(sample_count);
    let mut inverse_suffix_array = Vec::new();
    try_reserve_vec(&mut inverse_suffix_array, sample_count)?;
    for rank in inverse {
        let rank = rank
            .checked_sub(1)
            .ok_or(SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        inverse_suffix_array.push(
            u64::try_from(rank).map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?,
        );
    }

    let mut residue_to_cover_index = zeroed_vec::<Option<usize>>(options.period as usize)?;
    for (index, &residue) in layout.cover.iter().enumerate() {
        residue_to_cover_index[residue as usize] = Some(index);
    }
    Ok(DifferenceCoverRanks {
        layout,
        inverse_suffix_array,
        text_len,
        residue_to_cover_index,
    })
}

fn validate_difference_cover_text(
    text: &(impl DnaText + ?Sized),
) -> Result<(), SuffixArrayBuildError> {
    if text.is_empty() {
        return Err(SuffixArrayBuildError::EmptyText);
    }
    if (0..text.len()).any(|index| text.base(index) >= 4) {
        return Err(SuffixArrayBuildError::InvalidBase);
    }
    Ok(())
}

/// Sort one block of suffix offsets with HISAT2's difference-cover multikey
/// sorter.
///
/// This is the algorithm used by `KarkkainenBlockwiseSA::qsort`. It preserves
/// the source selection-sort and bucket-sort cutoffs and falls back to
/// difference-cover quicksort only after the multikey depth passes the cover
/// period. It intentionally does not use Rust's comparator sort.
pub fn sort_suffixes_with_difference_cover(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    suffixes: &mut [u64],
) -> Result<(), SuffixArrayBuildError> {
    sort_block_suffixes(
        text,
        difference_cover,
        suffixes,
        BlockTextValidation::EveryBlock,
    )
}

fn sort_block_suffixes(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    suffixes: &mut [u64],
    validation: BlockTextValidation,
) -> Result<(), SuffixArrayBuildError> {
    if text.len() as u64 != difference_cover.text_len {
        return Err(SuffixArrayBuildError::DifferenceCoverTextMismatch);
    }
    if matches!(validation, BlockTextValidation::EveryBlock)
        && (0..text.len()).any(|index| text.base(index) >= 4)
    {
        return Err(SuffixArrayBuildError::InvalidBase);
    }
    for &suffix in suffixes.iter() {
        if suffix >= difference_cover.text_len {
            return Err(SuffixArrayBuildError::InvalidSuffixOffset);
        }
    }
    if text.is_two_bit() {
        return keyed_block_sort(text, difference_cover, suffixes);
    }
    multikey_dc_sort(text, suffixes, difference_cover, 0, suffixes.len(), 0)
}

/// Largest range sorted through the reusable `(key, suffix)` scratch buffer.
const KEYED_SORT_SCRATCH_LEN: usize = 1 << 16;
/// Bases consumed by one in-place radix pass over a larger range.
const KEYED_RADIX_BASES: usize = 6;
const KEYED_RADIX_BUCKETS: usize = 1 << (2 * KEYED_RADIX_BASES);

/// Sort one block of a two-bit text into the same order as
/// `multikey_dc_sort`, touching the text a few times per suffix instead of
/// once per suffix per base.
///
/// Suffixes with a full prefix key are radix-partitioned in place and then
/// sorted by key in cache-sized ranges. Suffixes whose keys are equal share
/// `PREFIX_KEY_BASES` bases and go to `multikey_dc_sort` at that depth; the
/// few suffixes too close to the text end for a key are inserted afterwards
/// with the exact comparator. The suffix order is total, so the result is the
/// same permutation.
fn keyed_block_sort(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    suffixes: &mut [u64],
) -> Result<(), SuffixArrayBuildError> {
    let keyed_suffixes = prefix_keyed_suffix_count(text);
    let mut keyed_len = suffixes.len();
    let mut index = 0usize;
    while index < keyed_len {
        if suffixes[index] >= keyed_suffixes {
            keyed_len -= 1;
            suffixes.swap(index, keyed_len);
        } else {
            index += 1;
        }
    }

    let mut scratch = KeyedSortScratch::default();
    if scratch
        .pairs
        .try_reserve_exact(keyed_len.min(KEYED_SORT_SCRATCH_LEN))
        .is_err()
    {
        // The scratch buffer is only an accelerator; sort without it.
        return multikey_dc_sort(text, suffixes, difference_cover, 0, suffixes.len(), 0);
    }
    keyed_sort_range(
        text,
        difference_cover,
        suffixes,
        0,
        keyed_len,
        0,
        &mut scratch,
    )?;

    for tail in keyed_len..suffixes.len() {
        let unkeyed = suffixes[tail] as usize;
        let position = suffixes[..tail].partition_point(|&sorted| {
            compare_cpp_suffixes(text, sorted as usize, unkeyed) == std::cmp::Ordering::Less
        });
        suffixes[position..=tail].rotate_right(1);
    }
    Ok(())
}

/// Order every pending run by successive `PREFIX_KEY_BASES`-base keys.
///
/// A run whose members still tie after one key is split into runs that share
/// one more key. Once a run shares more than one difference-cover period, or
/// a member has no full key left before the text end, `multikey_dc_sort`
/// finishes it exactly as it would have at that depth.
fn keyed_sort_runs(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    suffixes: &mut [u64],
    scratch: &mut KeyedSortScratch,
) -> Result<(), SuffixArrayBuildError> {
    let period = difference_cover.layout.period as usize;
    let text_len = text.len();
    while let Some(run) = scratch.runs.pop() {
        let members = &mut suffixes[run.begin..run.end];
        if run.depth > period && members.len() == 2 {
            // What `quicksort_with_difference_cover` does for two suffixes.
            if !difference_cover_suffix_less(text, difference_cover, members[0], members[1])? {
                members.swap(0, 1);
            }
            continue;
        }
        let keyed = run.depth <= period
            && members
                .iter()
                .all(|&suffix| suffix as usize + run.depth + PREFIX_KEY_BASES <= text_len);
        if !keyed {
            multikey_dc_sort(
                text,
                suffixes,
                difference_cover,
                run.begin,
                run.end,
                run.depth,
            )?;
            continue;
        }

        scratch.pairs.clear();
        scratch.pairs.extend(
            members
                .iter()
                .map(|&suffix| (text.prefix_key(suffix as usize + run.depth), suffix)),
        );
        scratch.pairs.sort_unstable();
        for (slot, &(_, suffix)) in members.iter_mut().zip(scratch.pairs.iter()) {
            *slot = suffix;
        }
        let next_depth = run.depth + PREFIX_KEY_BASES;
        let mut tie_begin = 0usize;
        while tie_begin < scratch.pairs.len() {
            let key = scratch.pairs[tie_begin].0;
            let mut tie_end = tie_begin + 1;
            while tie_end < scratch.pairs.len() && scratch.pairs[tie_end].0 == key {
                tie_end += 1;
            }
            if tie_end - tie_begin > 1 {
                try_push(
                    &mut scratch.runs,
                    DcSortRange {
                        begin: run.begin + tie_begin,
                        end: run.begin + tie_end,
                        depth: next_depth,
                    },
                )?;
            }
            tie_begin = tie_end;
        }
    }
    Ok(())
}

/// Reusable buffers of `keyed_block_sort`.
#[derive(Default)]
struct KeyedSortScratch {
    /// `(key, suffix)` pairs of the range being sorted.
    pairs: Vec<(u64, u64)>,
    /// Ranges whose members share `depth` bases and still need ordering.
    runs: Vec<DcSortRange>,
}

/// Sort `suffixes[begin..end]`, all of which have a full prefix key and share
/// their first `depth` bases.
fn keyed_sort_range(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    suffixes: &mut [u64],
    begin: usize,
    end: usize,
    depth: usize,
    scratch: &mut KeyedSortScratch,
) -> Result<(), SuffixArrayBuildError> {
    let count = end - begin;
    if count <= 1 {
        return Ok(());
    }
    if count <= KEYED_SORT_SCRATCH_LEN {
        // The first key starts at the suffix itself, so it also covers the
        // `depth` bases the range already shares.
        try_push(
            &mut scratch.runs,
            DcSortRange {
                begin,
                end,
                depth: 0,
            },
        )?;
        return keyed_sort_runs(text, difference_cover, suffixes, scratch);
    }
    if depth + KEYED_RADIX_BASES > PREFIX_KEY_BASES {
        return multikey_dc_sort(text, suffixes, difference_cover, begin, end, depth);
    }

    // In-place radix partition on the next `KEYED_RADIX_BASES` bases.
    let shift = 2 * (PREFIX_KEY_BASES - depth - KEYED_RADIX_BASES);
    let digit = |suffix: u64| {
        ((text.prefix_key(suffix as usize) >> shift) as usize) & (KEYED_RADIX_BUCKETS - 1)
    };
    let mut bucket_ends = zeroed_vec::<usize>(KEYED_RADIX_BUCKETS)?;
    for &suffix in &suffixes[begin..end] {
        bucket_ends[digit(suffix)] += 1;
    }
    let mut bucket_cursors = zeroed_vec::<usize>(KEYED_RADIX_BUCKETS)?;
    let mut next_begin = begin;
    for (cursor, bucket_end) in bucket_cursors.iter_mut().zip(bucket_ends.iter_mut()) {
        *cursor = next_begin;
        next_begin += *bucket_end;
        *bucket_end = next_begin;
    }
    for bucket in 0..KEYED_RADIX_BUCKETS {
        while bucket_cursors[bucket] < bucket_ends[bucket] {
            let mut suffix = suffixes[bucket_cursors[bucket]];
            let mut destination = digit(suffix);
            while destination != bucket {
                std::mem::swap(&mut suffix, &mut suffixes[bucket_cursors[destination]]);
                bucket_cursors[destination] += 1;
                destination = digit(suffix);
            }
            suffixes[bucket_cursors[bucket]] = suffix;
            bucket_cursors[bucket] += 1;
        }
    }
    drop(bucket_cursors);

    let mut bucket_begin = begin;
    for &bucket_end in &bucket_ends {
        keyed_sort_range(
            text,
            difference_cover,
            suffixes,
            bucket_begin,
            bucket_end,
            depth + KEYED_RADIX_BASES,
            scratch,
        )?;
        bucket_begin = bucket_end;
    }
    Ok(())
}

/// Materialize the source-order membership phase of every `nextBlock` call.
///
/// The returned members have not passed through C++'s difference-cover
/// multikey block sort. Keeping that boundary explicit prevents this phase
/// from being mistaken for a complete suffix-array producer.
pub fn plan_blockwise_memberships(
    text: &(impl DnaText + ?Sized),
    options: BlockwiseMembershipOptions,
) -> Result<BlockwiseMembershipPlan, SuffixArrayBuildError> {
    let sample_plan = plan_blockwise_samples(
        text,
        BlockwiseSampleOptions {
            format: options.format,
            bucket_size: options.bucket_size,
            seed: options.seed,
        },
    )?;
    let difference_cover = build_difference_cover_ranks(
        text,
        DifferenceCoverOptions {
            format: options.format,
            period: options.period,
        },
    )?;
    let block_count = sample_plan
        .sample_suffixes
        .len()
        .checked_add(1)
        .ok_or(SuffixArrayBuildError::AllocationOverflow)?;
    let mut blocks = Vec::new();
    try_reserve_vec(&mut blocks, block_count)?;

    for block_index in 0..block_count {
        let lower_sample = block_index
            .checked_sub(1)
            .map(|index| sample_plan.sample_suffixes[index]);
        let upper_sample = sample_plan.sample_suffixes.get(block_index).copied();
        let mut unsorted_suffixes = Vec::new();
        let terminal_suffix = fill_unsorted_block(
            text,
            &sample_plan,
            &difference_cover,
            options.period,
            block_index,
            &mut unsorted_suffixes,
        )?;
        blocks.push(BlockwiseMembershipBlock {
            lower_sample,
            upper_sample,
            unsorted_suffixes,
            terminal_suffix,
        });
    }

    Ok(BlockwiseMembershipPlan {
        bucket_size: sample_plan.bucket_size,
        sample_suffixes: sample_plan.sample_suffixes,
        blocks,
    })
}

fn fill_unsorted_block(
    text: &(impl DnaText + ?Sized),
    sample_plan: &BlockwiseSamplePlan,
    difference_cover: &DifferenceCoverRanks,
    period: u32,
    block_index: usize,
    output: &mut Vec<u64>,
) -> Result<u64, SuffixArrayBuildError> {
    let expected_size = sample_plan
        .block_sizes
        .get(block_index)
        .copied()
        .ok_or(SuffixArrayBuildError::InvalidBlockwiseMembership)?;
    let expected_members = expected_size
        .checked_sub(1)
        .ok_or(SuffixArrayBuildError::InvalidBlockwiseMembership)?;
    let expected_members =
        usize::try_from(expected_members).map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    output.clear();
    // Include the terminal bookend now: its later push must not allocate.
    try_reserve_vec(
        output,
        expected_members
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::AllocationOverflow)?,
    )?;

    let lower_sample = block_index
        .checked_sub(1)
        .map(|index| sample_plan.sample_suffixes[index]);
    let upper_sample = sample_plan.sample_suffixes.get(block_index).copied();
    let text_len = u64::try_from(text.len()).map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
    if sample_plan.sample_suffixes.is_empty() {
        output.extend(0..text_len);
    } else {
        let lower_z = match lower_sample {
            Some(suffix) => calc_suffix_z(text, suffix, period)?,
            None => Vec::new(),
        };
        let upper_z = match upper_sample {
            Some(suffix) => calc_suffix_z(text, suffix, period)?,
            None => Vec::new(),
        };
        let mut lower_state = SuffixComparisonState::default();
        let mut upper_state = SuffixComparisonState::default();
        // Two suffixes that both have `PREFIX_KEY_BASES` real bases and differ
        // inside them are ordered by their packed prefix keys alone. Only equal
        // keys, and suffixes too close to the text end, need the streaming
        // comparison; its state stays a valid Z-box when calls are skipped.
        let keyed_suffixes = prefix_keyed_suffix_count(text);
        let prefix_key =
            |suffix: u64| (suffix < keyed_suffixes).then(|| prefix_key_at(text, suffix));
        let lower_key = lower_sample.and_then(prefix_key);
        let upper_key = upper_sample.and_then(prefix_key);
        // Whether `suffix` lies strictly between the two bookends.
        let mut is_member =
            |suffix: u64, suffix_key: Option<u64>| -> Result<bool, SuffixArrayBuildError> {
                if Some(suffix) == lower_sample || Some(suffix) == upper_sample {
                    return Ok(false);
                }
                if let Some(upper) = upper_sample {
                    let below_upper = match (suffix_key, upper_key) {
                        (Some(suffix_key), Some(upper_key)) if suffix_key != upper_key => {
                            suffix_key < upper_key
                        }
                        _ => streaming_suffix_cmp(
                            text,
                            difference_cover,
                            upper,
                            suffix,
                            &mut upper_state,
                            &upper_z,
                        )?,
                    };
                    if !below_upper {
                        return Ok(false);
                    }
                }
                if let Some(lower) = lower_sample {
                    let below_lower = match (suffix_key, lower_key) {
                        (Some(suffix_key), Some(lower_key)) if suffix_key != lower_key => {
                            suffix_key < lower_key
                        }
                        _ => streaming_suffix_cmp(
                            text,
                            difference_cover,
                            lower,
                            suffix,
                            &mut lower_state,
                            &lower_z,
                        )?,
                    };
                    if below_lower {
                        return Ok(false);
                    }
                }
                Ok(true)
            };

        // Packed texts are scanned one word at a time: only suffixes whose
        // first bases can fall between the bookend keys are examined at all.
        let mut scanned = 0u64;
        if let Some(prefilter) = PrefixCandidateFilter::new(
            lower_sample.is_some(),
            lower_key,
            upper_sample.is_some(),
            upper_key,
        ) && let Some(words) = text.packed_words()
        {
            let word_count = (keyed_suffixes / PACKED_WORD_BASES) as usize;
            for word_index in 0..word_count {
                let window =
                    u64::from(words[word_index]) | (u64::from(words[word_index + 1]) << 32);
                let mut candidates = prefilter.candidates(window);
                while candidates != 0 {
                    let suffix = word_index as u64 * PACKED_WORD_BASES
                        + u64::from(candidates.trailing_zeros() / 2);
                    candidates &= candidates - 1;
                    if is_member(suffix, Some(prefix_key_at(text, suffix)))? {
                        if output.len() == expected_members {
                            return Err(SuffixArrayBuildError::InvalidBlockwiseMembership);
                        }
                        output.push(suffix);
                    }
                }
            }
            scanned = word_count as u64 * PACKED_WORD_BASES;
        }

        let mut rolling_key = 0u64;
        for suffix in scanned..text_len {
            let suffix_key = if suffix < keyed_suffixes {
                rolling_key = if suffix == scanned {
                    prefix_key_at(text, suffix)
                } else {
                    (rolling_key << 2)
                        | u64::from(text.base(suffix as usize + PREFIX_KEY_BASES - 1))
                };
                Some(rolling_key)
            } else {
                None
            };
            if !is_member(suffix, suffix_key)? {
                continue;
            }
            if output.len() == expected_members {
                return Err(SuffixArrayBuildError::InvalidBlockwiseMembership);
            }
            output.push(suffix);
        }
    }
    if output.len() != expected_members {
        return Err(SuffixArrayBuildError::InvalidBlockwiseMembership);
    }
    Ok(upper_sample.unwrap_or(text_len))
}

/// Bases packed into one `u64` suffix prefix key, most significant base first.
pub(crate) const PREFIX_KEY_BASES: usize = 32;

/// Bases in one `S2bDnaString` word.
const PACKED_WORD_BASES: u64 = 16;
/// Longest leading-base pattern a `PrefixCandidateFilter` matches.
const PREFILTER_MAX_BASES: usize = 8;
/// Most leading-base patterns a `PrefixCandidateFilter` matches.
const PREFILTER_MAX_PATTERNS: usize = 4;
const EVEN_BITS: u64 = 0x5555_5555_5555_5555;

/// Finds, 16 suffixes at a time, the ones whose leading bases can lie between
/// two prefix keys.
///
/// The key range `[lower, upper]` covers a few consecutive `bases`-long
/// prefixes. A suffix that starts with none of them has a key outside the
/// range, so it is on the far side of one bookend and no comparison is
/// needed; every other suffix is a candidate for the exact test.
struct PrefixCandidateFilter {
    bases: usize,
    pattern_count: usize,
    /// `patterns[p][t]` is base `t` of pattern `p`.
    patterns: [[u8; PREFILTER_MAX_BASES]; PREFILTER_MAX_PATTERNS],
}

impl PrefixCandidateFilter {
    /// `None` when a bookend has no key or the range excludes too little.
    fn new(
        has_lower: bool,
        lower_key: Option<u64>,
        has_upper: bool,
        upper_key: Option<u64>,
    ) -> Option<Self> {
        let lower = match (has_lower, lower_key) {
            (false, _) => 0,
            (true, Some(key)) => key,
            (true, None) => return None,
        };
        let upper = match (has_upper, upper_key) {
            (false, _) => u64::MAX,
            (true, Some(key)) => key,
            (true, None) => return None,
        };
        if lower > upper {
            return None;
        }
        for bases in (1..=PREFILTER_MAX_BASES).rev() {
            let shift = 2 * (PREFIX_KEY_BASES - bases);
            let first = lower >> shift;
            let pattern_count = ((upper >> shift) - first + 1) as usize;
            if pattern_count > PREFILTER_MAX_PATTERNS {
                continue;
            }
            if pattern_count as u64 == 1u64 << (2 * bases) {
                // Every prefix of this length is in range: nothing to exclude.
                return None;
            }
            let mut patterns = [[0u8; PREFILTER_MAX_BASES]; PREFILTER_MAX_PATTERNS];
            for (offset, pattern) in patterns.iter_mut().take(pattern_count).enumerate() {
                let prefix = first + offset as u64;
                for (position, base) in pattern.iter_mut().take(bases).enumerate() {
                    *base = ((prefix >> (2 * (bases - 1 - position))) & 3) as u8;
                }
            }
            return Some(Self {
                bases,
                pattern_count,
                patterns,
            });
        }
        None
    }

    /// `window` holds 32 consecutive bases, the first in bits 0..=1. Bit `2j`
    /// of the result is set when the suffix at base `j < 16` is a candidate.
    #[inline]
    fn candidates(&self, window: u64) -> u64 {
        // `equals[b]` has bit `2j` set when base `j` of the window is `b`.
        let mut equals = [0u64; 4];
        for (base, mask) in equals.iter_mut().enumerate() {
            let difference = window ^ (EVEN_BITS * base as u64);
            *mask = !(difference | (difference >> 1)) & EVEN_BITS;
        }
        let mut candidates = 0u64;
        for pattern in &self.patterns[..self.pattern_count] {
            let mut matches = EVEN_BITS;
            for (position, &base) in pattern[..self.bases].iter().enumerate() {
                matches &= equals[usize::from(base)] >> (2 * position);
            }
            candidates |= matches;
        }
        candidates & 0xffff_ffff
    }
}

/// Number of leading suffixes that have a full prefix key, or zero when the
/// text cannot be keyed.
fn prefix_keyed_suffix_count(text: &(impl DnaText + ?Sized)) -> u64 {
    if !text.is_two_bit() {
        return 0;
    }
    text.len()
        .checked_sub(PREFIX_KEY_BASES - 1)
        .map_or(0, |count| count as u64)
}

/// Key of the `PREFIX_KEY_BASES` bases at `suffix`; integer order equals
/// lexicographic order. The caller checks `suffix < prefix_keyed_suffix_count`.
fn prefix_key_at(text: &(impl DnaText + ?Sized), suffix: u64) -> u64 {
    text.prefix_key(suffix as usize)
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct SuffixComparisonState {
    furthest_left: i64,
    furthest_right: i64,
    right_is_soft: bool,
}

impl Default for SuffixComparisonState {
    fn default() -> Self {
        Self {
            furthest_left: -1,
            furthest_right: -1,
            right_is_soft: false,
        }
    }
}

fn calc_suffix_z(
    text: &(impl DnaText + ?Sized),
    suffix: u64,
    limit: u32,
) -> Result<Vec<u64>, SuffixArrayBuildError> {
    let suffix = usize::try_from(suffix).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    if suffix >= text.len() || limit == 0 {
        return Err(SuffixArrayBuildError::InvalidSuffixOffset);
    }
    let mut z = zeroed_vec::<u64>(limit as usize)?;
    let mut left = 0usize;
    let mut right = 0usize;
    for offset in 1..z.len() {
        if suffix + offset >= text.len() {
            break;
        }
        if offset > right {
            let mut scan = offset;
            while suffix + scan < text.len()
                && text.base(suffix + scan) == text.base(suffix + scan - offset)
            {
                scan += 1;
            }
            z[offset] = (scan - offset) as u64;
            if z[offset] > 0 {
                left = offset;
                right = offset + z[offset] as usize - 1;
            }
        } else {
            let remaining = right - offset + 1;
            let mirrored = offset - left;
            if z[mirrored] < remaining as u64 {
                z[offset] = z[mirrored];
            } else if z[mirrored] > 0 {
                let mut extension = 0usize;
                while suffix + extension + right + 1 < text.len()
                    && text.base(suffix + extension + right + 1)
                        == text.base(suffix + remaining + extension)
                {
                    extension += 1;
                }
                z[offset] = (remaining + extension) as u64;
                right += extension;
                left = offset;
            }
        }
    }
    Ok(z)
}

fn suffix_lcp(
    text: &(impl DnaText + ?Sized),
    left: u64,
    right: u64,
) -> Result<u64, SuffixArrayBuildError> {
    let left = usize::try_from(left).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    let right = usize::try_from(right).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    if left > text.len() || right > text.len() {
        return Err(SuffixArrayBuildError::InvalidSuffixOffset);
    }
    let mut length = 0usize;
    while left + length < text.len()
        && right + length < text.len()
        && text.base(left + length) == text.base(right + length)
    {
        length += 1;
    }
    Ok(length as u64)
}

fn lookup_suffix_z(
    text: &(impl DnaText + ?Sized),
    z_offset: u64,
    suffix: u64,
    z: &[u64],
) -> Result<u64, SuffixArrayBuildError> {
    let z_index =
        usize::try_from(z_offset).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    if let Some(&value) = z.get(z_index) {
        return Ok(value);
    }
    suffix_lcp(
        text,
        suffix
            .checked_add(z_offset)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?,
        suffix,
    )
}

fn tie_breaking_lcp(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    left: u64,
    right: u64,
) -> Result<(bool, u64, bool), SuffixArrayBuildError> {
    let tie_offset = difference_cover
        .tie_break_offset(text, left, right)?
        .unwrap_or(u32::MAX);
    let mut lcp = 0u64;
    let text_len = text.len() as u64;
    while lcp < u64::from(tie_offset)
        && lcp < text_len - left
        && lcp < text_len - right
        && text.base((left + lcp) as usize) == text.base((right + lcp) as usize)
    {
        lcp += 1;
    }
    if lcp == text_len - left {
        Ok((false, lcp, false))
    } else if lcp == text_len - right {
        Ok((true, lcp, false))
    } else if lcp == u64::from(tie_offset) {
        let comparison = difference_cover.break_tie(left + lcp, right + lcp)?;
        Ok((comparison < 0, lcp, true))
    } else {
        Ok((
            text.base((left + lcp) as usize) < text.base((right + lcp) as usize),
            lcp,
            false,
        ))
    }
}

/// Return `true` when suffix `candidate` is less than suffix `bookend` under
/// HISAT2's `endlt=false` ordering.
fn streaming_suffix_cmp(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    bookend: u64,
    candidate: u64,
    state: &mut SuffixComparisonState,
    z: &[u64],
) -> Result<bool, SuffixArrayBuildError> {
    let text_len = text.len() as u64;
    if bookend >= text_len || candidate >= text_len || bookend == candidate {
        return Err(SuffixArrayBuildError::InvalidSuffixOffset);
    }
    let candidate_signed =
        i64::try_from(candidate).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    let text_len_signed =
        i64::try_from(text_len).map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
    let mut lcp;
    if candidate_signed > state.furthest_right {
        state.furthest_right = candidate_signed;
        lcp = 0;
        state.right_is_soft = false;
    } else {
        if candidate_signed <= state.furthest_left {
            return Err(SuffixArrayBuildError::InvalidSuffixComparisonState);
        }
        let z_index = u64::try_from(candidate_signed - state.furthest_left)
            .map_err(|_| SuffixArrayBuildError::InvalidSuffixComparisonState)?;
        if z_index < u64::from(difference_cover.layout.period) {
            lcp = lookup_suffix_z(text, z_index, bookend, z)?;
            if candidate + lcp > text_len {
                lcp = text_len - candidate;
            }
        } else {
            let (result, tie_lcp, is_soft) =
                tie_breaking_lcp(text, difference_cover, candidate, bookend)?;
            state.furthest_left = candidate_signed;
            state.furthest_right = i64::try_from(candidate + tie_lcp)
                .map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
            state.right_is_soft = is_soft;
            return Ok(result);
        }
    }

    let match_end = candidate
        .checked_add(lcp)
        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    let match_end = i64::try_from(match_end).map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
    if match_end == state.furthest_right {
        while lcp < text_len - bookend
            && state.furthest_right < text_len_signed
            && text.base((bookend + lcp) as usize) == text.base(state.furthest_right as usize)
        {
            state.furthest_right += 1;
            lcp += 1;
        }
        state.furthest_left = candidate_signed;
        state.right_is_soft = false;
    } else if match_end > state.furthest_right {
        lcp = u64::try_from(state.furthest_right - candidate_signed)
            .map_err(|_| SuffixArrayBuildError::InvalidSuffixComparisonState)?;
        state.furthest_left = candidate_signed;
        if state.right_is_soft {
            while lcp < text_len - bookend
                && state.furthest_right < text_len_signed
                && text.base((bookend + lcp) as usize) == text.base(state.furthest_right as usize)
            {
                state.furthest_right += 1;
                lcp += 1;
            }
            state.right_is_soft = false;
        }
    }

    let candidate_end = candidate + lcp;
    let bookend_end = bookend + lcp;
    Ok(candidate_end != text_len
        && (lcp == text_len - bookend
            || text.base(candidate_end as usize) < text.base(bookend_end as usize)))
}

/// Plan the representation built by `DifferenceCoverSample::buildSPrime`.
///
/// The production builder's supported lifecycle uses power-of-two periods from
/// four through 4096. This function closes the cover/delta/mu-layout boundary;
/// it does not yet rank `sPrime` or provide `breakTie`.
pub fn plan_difference_cover_layout(
    text_len: u64,
    options: DifferenceCoverOptions,
) -> Result<DifferenceCoverLayout, SuffixArrayBuildError> {
    if options.period < 4 || options.period > 4096 || !options.period.is_power_of_two() {
        return Err(SuffixArrayBuildError::InvalidDifferenceCoverPeriod);
    }
    if options.format == IndexFormat::Small && text_len > u64::from(u32::MAX) {
        return Err(SuffixArrayBuildError::IndexWordOverflow);
    }

    let cover = difference_cover(options.period)?;
    if !difference_cover_is_complete(options.period, &cover)? {
        return Err(SuffixArrayBuildError::InvalidDifferenceCover);
    }
    let delta_map = difference_cover_delta_map(options.period, &cover)?;
    let period = u64::from(options.period);
    let text_len_div_period = text_len / period;
    let text_len_mod_period = text_len % period;

    let mut section_offsets = Vec::new();
    try_reserve_vec(
        &mut section_offsets,
        cover
            .len()
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::AllocationOverflow)?,
    )?;
    let mut sample_count = 0u64;
    for &residue in &cover {
        section_offsets.push(sample_count);
        let section_size = text_len_div_period
            .checked_add(u64::from(u64::from(residue) <= text_len_mod_period))
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        sample_count = sample_count
            .checked_add(section_size)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    }
    section_offsets.push(sample_count);

    let sample_count_usize =
        usize::try_from(sample_count).map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    let mut sample_offsets = Vec::new();
    try_reserve_vec(&mut sample_offsets, sample_count_usize)?;
    sample_offsets.resize(sample_count_usize, u64::MAX);
    for block in 0..=text_len_div_period {
        let base = block
            .checked_mul(period)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        for (cover_index, &residue) in cover.iter().enumerate() {
            let suffix = base
                .checked_add(u64::from(residue))
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            if suffix > text_len {
                break;
            }
            let destination = section_offsets[cover_index]
                .checked_add(block)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            let destination = usize::try_from(destination)
                .map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
            if destination >= sample_offsets.len() || sample_offsets[destination] != u64::MAX {
                return Err(SuffixArrayBuildError::InvalidDifferenceCover);
            }
            sample_offsets[destination] = suffix;
        }
    }
    if sample_offsets.iter().any(|&suffix| suffix == u64::MAX) {
        return Err(SuffixArrayBuildError::InvalidDifferenceCover);
    }

    Ok(DifferenceCoverLayout {
        period: options.period,
        cover,
        delta_map,
        section_offsets,
        sample_offsets,
    })
}

fn difference_cover(period: u32) -> Result<Vec<u32>, SuffixArrayBuildError> {
    let hardcoded: &[u32] = match period {
        4 => &[0, 1, 2],
        8 => &[0, 1, 2, 4],
        16 => &[0, 1, 2, 5, 8],
        32 => &[0, 1, 2, 3, 7, 11, 19],
        64 => &[0, 1, 2, 5, 14, 16, 34, 42, 59],
        _ => &[],
    };
    if !hardcoded.is_empty() {
        return try_clone_vec(hardcoded);
    }

    for r in 0..16u32 {
        let max_period = 24 * r * r + 36 * r + 13;
        if period > max_period {
            continue;
        }
        let samples = colbourn_ling_samples(r)?;
        let mut cover = Vec::new();
        try_reserve_vec(&mut cover, samples.len())?;
        for mut sample in samples {
            if sample < period {
                cover.push(sample);
                continue;
            }
            sample %= period;
            for index in 0..cover.len() {
                if sample == cover[index] {
                    break;
                }
                if sample < cover[index] {
                    cover.insert(index, sample);
                    break;
                }
            }
        }
        return Ok(cover);
    }
    Err(SuffixArrayBuildError::InvalidDifferenceCoverPeriod)
}

fn colbourn_ling_samples(r: u32) -> Result<Vec<u32>, SuffixArrayBuildError> {
    let sample_count = r
        .checked_mul(6)
        .and_then(|value| value.checked_add(4))
        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    let sample_count =
        usize::try_from(sample_count).map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    let mut samples = zeroed_vec::<u32>(sample_count)?;
    let mut index = 1usize;
    for _ in 0..r {
        samples[index] = samples[index - 1] + 1;
        index += 1;
    }
    samples[index] = samples[index - 1] + r + 1;
    index += 1;
    for _ in 0..r {
        samples[index] = samples[index - 1] + 2 * r + 1;
        index += 1;
    }
    for _ in 0..(2 * r + 1) {
        samples[index] = samples[index - 1] + 4 * r + 3;
        index += 1;
    }
    for _ in 0..(r + 1) {
        samples[index] = samples[index - 1] + 2 * r + 2;
        index += 1;
    }
    for _ in 0..r {
        samples[index] = samples[index - 1] + 1;
        index += 1;
    }
    if index != samples.len() {
        return Err(SuffixArrayBuildError::InvalidDifferenceCover);
    }
    Ok(samples)
}

fn difference_cover_delta_map(
    period: u32,
    cover: &[u32],
) -> Result<Vec<u32>, SuffixArrayBuildError> {
    let mut delta_map = Vec::new();
    try_reserve_vec(&mut delta_map, period as usize)?;
    delta_map.resize(period as usize, u32::MAX);
    delta_map[0] = 0;
    for left in 0..cover.len() {
        for right in left + 1..cover.len() {
            let left_difference = cover[right] - cover[left];
            let right_difference = cover[left] + period - cover[right];
            if delta_map[left_difference as usize] == u32::MAX {
                delta_map[left_difference as usize] = cover[left];
            }
            if delta_map[right_difference as usize] == u32::MAX {
                delta_map[right_difference as usize] = cover[right];
            }
        }
    }
    if delta_map.iter().any(|&anchor| anchor == u32::MAX) {
        return Err(SuffixArrayBuildError::InvalidDifferenceCover);
    }
    Ok(delta_map)
}

fn difference_cover_is_complete(period: u32, cover: &[u32]) -> Result<bool, SuffixArrayBuildError> {
    let mut covered = zeroed_vec::<bool>(period as usize)?;
    covered[0] = true;
    for left in 0..cover.len() {
        for right in left + 1..cover.len() {
            covered[(cover[right] - cover[left]) as usize] = true;
            covered[(cover[left] + period - cover[right]) as usize] = true;
        }
    }
    Ok(covered.into_iter().all(|value| value))
}

const BUCKET_SORT_CUTOFF: usize = 4 * 1024 * 1024;
const SELECTION_SORT_CUTOFF: usize = 6;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct DcSortRange {
    begin: usize,
    end: usize,
    depth: usize,
}

fn multikey_dc_sort(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    difference_cover: &DifferenceCoverRanks,
    begin: usize,
    end: usize,
    depth: usize,
) -> Result<(), SuffixArrayBuildError> {
    if begin > end || end > suffixes.len() {
        return Err(SuffixArrayBuildError::InvalidBlockwiseSort);
    }
    let mut ranges = Vec::new();
    try_reserve_vec(&mut ranges, 64)?;
    try_push(&mut ranges, DcSortRange { begin, end, depth })?;
    while let Some(range) = ranges.pop() {
        let count = range.end - range.begin;
        if count <= 1 {
            continue;
        }
        if range.depth > difference_cover.layout.period as usize {
            quicksort_with_difference_cover(
                text,
                suffixes,
                difference_cover,
                range.begin,
                range.end,
            )?;
            continue;
        }
        if count <= BUCKET_SORT_CUTOFF {
            bucket_sort_with_difference_cover(
                text,
                suffixes,
                difference_cover,
                range.begin,
                range.end,
                range.depth,
            )?;
            continue;
        }

        let mut pivot_index = range.begin;
        for candidate in range.begin + 1..=range.begin + 4 {
            let value = suffix_character(text, suffixes[candidate], range.depth)?;
            if value == 1 || value == 2 {
                pivot_index = candidate;
                break;
            }
        }
        suffixes.swap(range.begin, pivot_index);
        let pivot = suffix_character(text, suffixes[range.begin], range.depth)?;
        let mut equal_left = range.begin;
        let mut scan_left = range.begin;
        let mut scan_right = range.end as isize - 1;
        let mut equal_right = scan_right;
        loop {
            while (scan_left as isize) <= scan_right {
                let value = suffix_character(text, suffixes[scan_left], range.depth)?;
                if pivot < value {
                    break;
                }
                if pivot == value {
                    suffixes.swap(equal_left, scan_left);
                    equal_left += 1;
                }
                scan_left += 1;
            }
            while scan_right >= scan_left as isize {
                let scan_right_index = scan_right as usize;
                let value = suffix_character(text, suffixes[scan_right_index], range.depth)?;
                if pivot > value {
                    break;
                }
                if pivot == value {
                    suffixes.swap(scan_right_index, equal_right as usize);
                    equal_right -= 1;
                }
                scan_right -= 1;
            }
            if (scan_left as isize) > scan_right {
                break;
            }
            suffixes.swap(scan_left, scan_right as usize);
            scan_left += 1;
            scan_right -= 1;
        }

        let left_swap_count = (equal_left - range.begin).min(scan_left - equal_left);
        vecswap_single(
            suffixes,
            range.begin,
            scan_left - left_swap_count,
            left_swap_count,
        );
        let right_greater_count = (equal_right - scan_right) as usize;
        let right_equal_count = (range.end as isize - equal_right - 1) as usize;
        let right_swap_count = right_greater_count.min(right_equal_count);
        vecswap_single(
            suffixes,
            scan_left,
            range.end - right_swap_count,
            right_swap_count,
        );

        let less_count = scan_left - equal_left;
        let equal_count = (equal_left - range.begin) + right_equal_count;
        let greater_count = right_greater_count;
        if greater_count > 0 && pivot < 3 {
            try_push(
                &mut ranges,
                DcSortRange {
                    begin: range.end - greater_count,
                    end: range.end,
                    depth: range.depth,
                },
            )?;
        }
        if pivot != 4 {
            try_push(
                &mut ranges,
                DcSortRange {
                    begin: range.begin + less_count,
                    end: range.begin + less_count + equal_count,
                    depth: range
                        .depth
                        .checked_add(1)
                        .ok_or(SuffixArrayBuildError::LengthOverflow)?,
                },
            )?;
        }
        if less_count > 0 {
            try_push(
                &mut ranges,
                DcSortRange {
                    begin: range.begin,
                    end: range.begin + less_count,
                    depth: range.depth,
                },
            )?;
        }
    }
    Ok(())
}

fn bucket_sort_with_difference_cover(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    difference_cover: &DifferenceCoverRanks,
    begin: usize,
    end: usize,
    depth: usize,
) -> Result<(), SuffixArrayBuildError> {
    let mut ranges = Vec::new();
    try_reserve_vec(&mut ranges, 64)?;
    try_push(&mut ranges, DcSortRange { begin, end, depth })?;
    while let Some(range) = ranges.pop() {
        let count = range.end - range.begin;
        if count <= 1 {
            continue;
        }
        if range.depth > difference_cover.layout.period as usize {
            quicksort_with_difference_cover(
                text,
                suffixes,
                difference_cover,
                range.begin,
                range.end,
            )?;
            continue;
        }
        if count <= SELECTION_SORT_CUTOFF {
            selection_sort_with_difference_cover(
                text,
                suffixes,
                difference_cover,
                range.begin,
                range.end,
                range.depth,
            )?;
            continue;
        }

        let mut counts = [0usize; 5];
        for &suffix in &suffixes[range.begin..range.end] {
            let value = usize::from(suffix_character(text, suffix, range.depth)?);
            counts[value] = counts[value]
                .checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        }
        let mut buckets: [Vec<u64>; 5] = std::array::from_fn(|_| Vec::new());
        for (bucket, &count) in buckets.iter_mut().zip(&counts) {
            try_reserve_vec(bucket, count)?;
        }
        for &suffix in &suffixes[range.begin..range.end] {
            let value = usize::from(suffix_character(text, suffix, range.depth)?);
            buckets[value].push(suffix);
        }
        let mut destination = range.begin;
        let mut starts = [range.begin; 5];
        for (category, bucket) in buckets.iter().enumerate() {
            starts[category] = destination;
            let next = destination
                .checked_add(bucket.len())
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
            suffixes[destination..next].copy_from_slice(bucket);
            destination = next;
        }
        if destination != range.end {
            return Err(SuffixArrayBuildError::InvalidBlockwiseSort);
        }
        let next_depth = range
            .depth
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        for category in 0..4 {
            if counts[category] > 0 {
                try_push(
                    &mut ranges,
                    DcSortRange {
                        begin: starts[category],
                        end: starts[category] + counts[category],
                        depth: next_depth,
                    },
                )?;
            }
        }
    }
    Ok(())
}

fn selection_sort_with_difference_cover(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    difference_cover: &DifferenceCoverRanks,
    begin: usize,
    end: usize,
    depth: usize,
) -> Result<(), SuffixArrayBuildError> {
    if end <= begin + 1 || end - begin > SELECTION_SORT_CUTOFF {
        return Err(SuffixArrayBuildError::InvalidBlockwiseSort);
    }
    let mut limit = difference_cover.layout.period as usize;
    if end == begin + 2 {
        let offset =
            difference_cover.tie_break_offset(text, suffixes[begin], suffixes[begin + 1])?;
        let offset = offset.filter(|&offset| {
            suffixes[begin] + u64::from(offset) < text.len() as u64
                && suffixes[begin + 1] + u64::from(offset) < text.len() as u64
        });
        if let Some(offset) = offset {
            let offset = offset as usize;
            if offset < depth {
                return quicksort_with_difference_cover(
                    text,
                    suffixes,
                    difference_cover,
                    begin,
                    end,
                );
            }
            limit = offset - depth + 1;
        }
    }

    for index in begin..end - 1 {
        let mut target = index;
        let mut target_offset = suffix_offset_at_depth(suffixes[index], depth)?;
        for candidate in index + 1..end {
            let candidate_offset = suffix_offset_at_depth(suffixes[candidate], depth)?;
            let mut candidate_is_less = false;
            let mut resolved = false;
            for compared in 0..=limit {
                let candidate_character = character_at_absolute(text, candidate_offset, compared)?;
                let target_character = character_at_absolute(text, target_offset, compared)?;
                if candidate_character > target_character {
                    resolved = true;
                    break;
                }
                if candidate_character < target_character {
                    candidate_is_less = true;
                    resolved = true;
                    break;
                }
                if compared == limit {
                    let candidate_end = candidate_offset
                        .checked_add(compared)
                        .and_then(|value| value.checked_add(1))
                        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
                    let target_end = target_offset
                        .checked_add(compared)
                        .and_then(|value| value.checked_add(1))
                        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
                    if candidate_end == text.len() {
                        resolved = true;
                        break;
                    }
                    if target_end == text.len() {
                        candidate_is_less = true;
                        resolved = true;
                        break;
                    }
                }
            }
            if !resolved {
                candidate_is_less = difference_cover_suffix_less(
                    text,
                    difference_cover,
                    suffixes[candidate],
                    suffixes[target],
                )?;
            }
            if candidate_is_less {
                target = candidate;
                target_offset = candidate_offset;
            }
        }
        if index != target {
            suffixes.swap(index, target);
        }
    }
    Ok(())
}

fn quicksort_with_difference_cover(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    difference_cover: &DifferenceCoverRanks,
    begin: usize,
    end: usize,
) -> Result<(), SuffixArrayBuildError> {
    let mut ranges = Vec::new();
    try_reserve_vec(&mut ranges, 64)?;
    try_push(&mut ranges, (begin, end))?;
    while let Some((range_begin, range_end)) = ranges.pop() {
        let count = range_end - range_begin;
        if count <= 1 {
            continue;
        }
        let pivot_index = range_begin + count / 2;
        suffixes.swap(range_end - 1, pivot_index);
        let mut lower_count = 0usize;
        for index in range_begin..range_end - 1 {
            if difference_cover_suffix_less(
                text,
                difference_cover,
                suffixes[index],
                suffixes[range_end - 1],
            )? {
                suffixes.swap(index, range_begin + lower_count);
                lower_count += 1;
            }
        }
        let pivot_destination = range_begin + lower_count;
        suffixes.swap(range_end - 1, pivot_destination);
        if pivot_destination > range_begin {
            try_push(&mut ranges, (range_begin, pivot_destination))?;
        }
        if range_end > pivot_destination + 1 {
            try_push(&mut ranges, (pivot_destination + 1, range_end))?;
        }
    }
    Ok(())
}

fn difference_cover_suffix_less(
    text: &(impl DnaText + ?Sized),
    difference_cover: &DifferenceCoverRanks,
    left: u64,
    right: u64,
) -> Result<bool, SuffixArrayBuildError> {
    let offset = difference_cover
        .tie_break_offset(text, left, right)?
        .ok_or(SuffixArrayBuildError::InvalidBlockwiseSort)?;
    if offset >= difference_cover.layout.period
        || left + u64::from(offset) >= text.len() as u64
        || right + u64::from(offset) >= text.len() as u64
    {
        return Err(SuffixArrayBuildError::InvalidBlockwiseSort);
    }
    Ok(difference_cover.break_tie(left + u64::from(offset), right + u64::from(offset))? < 0)
}

fn suffix_offset_at_depth(suffix: u64, depth: usize) -> Result<usize, SuffixArrayBuildError> {
    usize::try_from(suffix)
        .map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?
        .checked_add(depth)
        .ok_or(SuffixArrayBuildError::LengthOverflow)
}

fn character_at_absolute(
    text: &(impl DnaText + ?Sized),
    base_offset: usize,
    relative_offset: usize,
) -> Result<u8, SuffixArrayBuildError> {
    let offset = base_offset
        .checked_add(relative_offset)
        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    Ok(if offset < text.len() {
        text.base(offset)
    } else {
        4
    })
}

fn vecswap_single(suffixes: &mut [u64], left: usize, right: usize, count: usize) {
    for offset in (0..count).rev() {
        suffixes.swap(left + offset, right + offset);
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct VSortRange {
    begin: usize,
    end: usize,
    depth: usize,
}

fn multikey_vsort(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    order: &mut [u64],
    upto: u32,
) -> Result<(), SuffixArrayBuildError> {
    multikey_vsort_range(text, suffixes, order, 0, upto as usize, None)
}

fn multikey_vsort_range(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    order: &mut [u64],
    start_depth: usize,
    upto: usize,
    mut boundaries: Option<&mut Vec<usize>>,
) -> Result<(), SuffixArrayBuildError> {
    if suffixes.len() != order.len() {
        return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
    }
    let mut ranges = Vec::new();
    try_reserve_vec(&mut ranges, 64)?;
    try_push(
        &mut ranges,
        VSortRange {
            begin: 0,
            end: suffixes.len(),
            depth: start_depth,
        },
    )?;
    while let Some(range) = ranges.pop() {
        if range.depth == upto {
            if let Some(boundaries) = boundaries.as_deref_mut() {
                try_push(boundaries, range.end)?;
            }
            continue;
        }
        let count = range.end - range.begin;
        if count <= 1 {
            if count == 1
                && let Some(boundaries) = boundaries.as_deref_mut()
            {
                try_push(boundaries, range.end)?;
            }
            continue;
        }

        let mut pivot_index = range.begin;
        if count >= 5 {
            for candidate in range.begin + 1..=range.begin + 4 {
                let value = suffix_character(text, suffixes[candidate], range.depth)?;
                if value == 1 || value == 2 {
                    pivot_index = candidate;
                    break;
                }
            }
        }
        if pivot_index != range.begin {
            suffixes.swap(range.begin, pivot_index);
            order.swap(range.begin, pivot_index);
        }
        let pivot = suffix_character(text, suffixes[range.begin], range.depth)?;
        let mut equal_left = range.begin;
        let mut scan_left = range.begin;
        let mut scan_right = range.end as isize - 1;
        let mut equal_right = scan_right;
        loop {
            while (scan_left as isize) <= scan_right {
                let value = suffix_character(text, suffixes[scan_left], range.depth)?;
                if pivot < value {
                    break;
                }
                if pivot == value {
                    suffixes.swap(equal_left, scan_left);
                    order.swap(equal_left, scan_left);
                    equal_left += 1;
                }
                scan_left += 1;
            }
            while scan_right >= scan_left as isize {
                let scan_right_index = scan_right as usize;
                let value = suffix_character(text, suffixes[scan_right_index], range.depth)?;
                if pivot > value {
                    break;
                }
                if pivot == value {
                    let equal_right_index = equal_right as usize;
                    suffixes.swap(scan_right_index, equal_right_index);
                    order.swap(scan_right_index, equal_right_index);
                    equal_right -= 1;
                }
                scan_right -= 1;
            }
            if (scan_left as isize) > scan_right {
                break;
            }
            let scan_right_index = scan_right as usize;
            suffixes.swap(scan_left, scan_right_index);
            order.swap(scan_left, scan_right_index);
            scan_left += 1;
            scan_right -= 1;
        }

        let left_swap_count = (equal_left - range.begin).min(scan_left - equal_left);
        vecswap_pair(
            suffixes,
            order,
            range.begin,
            scan_left - left_swap_count,
            left_swap_count,
        );
        let right_equal_count = (equal_right - scan_right) as usize;
        let right_tail_count = range.end as isize - equal_right - 1;
        let right_swap_count = right_equal_count.min(right_tail_count as usize);
        vecswap_pair(
            suffixes,
            order,
            scan_left,
            range.end - right_swap_count,
            right_swap_count,
        );

        let less_count = scan_left - equal_left;
        let greater_count = right_equal_count;
        let equal_count = (equal_left - range.begin) + right_tail_count as usize;
        if greater_count > 0 {
            try_push(
                &mut ranges,
                VSortRange {
                    begin: range.end - greater_count,
                    end: range.end,
                    depth: range.depth,
                },
            )?;
        }
        try_push(
            &mut ranges,
            VSortRange {
                begin: range.begin + less_count,
                end: range.begin + less_count + equal_count,
                depth: range.depth + 1,
            },
        )?;
        if less_count > 0 {
            try_push(
                &mut ranges,
                VSortRange {
                    begin: range.begin,
                    end: range.begin + less_count,
                    depth: range.depth,
                },
            )?;
        }
    }
    Ok(())
}

fn parallel_vsort_query_depth(thread_count: usize) -> usize {
    usize::BITS as usize - thread_count.leading_zeros() as usize
}

fn sort_vsort_boundaries_parallel(
    text: &(impl DnaText + ?Sized),
    suffixes: &mut [u64],
    order: &mut [u64],
    boundaries: &[usize],
    depth: usize,
    upto: usize,
    thread_count: usize,
) -> Result<(), SuffixArrayBuildError> {
    if thread_count == 0 || suffixes.len() != order.len() {
        return Err(SuffixArrayBuildError::InvalidThreadCount);
    }
    if boundaries.is_empty() {
        return Ok(());
    }
    if boundaries.last().copied() != Some(suffixes.len())
        || boundaries.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(SuffixArrayBuildError::InvalidParallelVSortBoundary);
    }

    let mut jobs = VecDeque::new();
    std::alloc::Layout::array::<(&mut [u64], &mut [u64])>(boundaries.len())
        .map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    jobs.try_reserve_exact(boundaries.len())
        .map_err(|_| SuffixArrayBuildError::AllocationFailed)?;
    let mut suffix_tail = suffixes;
    let mut order_tail = order;
    let mut previous = 0usize;
    for &boundary in boundaries {
        let length = boundary
            .checked_sub(previous)
            .ok_or(SuffixArrayBuildError::InvalidParallelVSortBoundary)?;
        let (suffix_job, suffix_rest) = suffix_tail.split_at_mut(length);
        let (order_job, order_rest) = order_tail.split_at_mut(length);
        jobs.push_back((suffix_job, order_job));
        suffix_tail = suffix_rest;
        order_tail = order_rest;
        previous = boundary;
    }
    if !suffix_tail.is_empty() || !order_tail.is_empty() {
        return Err(SuffixArrayBuildError::InvalidParallelVSortBoundary);
    }

    let jobs = Mutex::new(jobs);
    let cancelled = AtomicBool::new(false);
    thread::scope(|scope| -> Result<(), SuffixArrayBuildError> {
        let mut workers = Vec::new();
        try_reserve_vec(&mut workers, thread_count)?;
        let mut error = None;
        for worker in 0..thread_count {
            let handle = thread::Builder::new()
                .name(format!("hisat2-vsort-{worker}"))
                .spawn_scoped(scope, || {
                    run_vsort_jobs(text, &jobs, &cancelled, depth, upto)
                });
            match handle {
                Ok(handle) => workers.push(handle),
                Err(_) => {
                    cancelled.store(true, Ordering::Relaxed);
                    record_worker_error(
                        &mut error,
                        SuffixArrayBuildError::ParallelVSortWorkerFailed,
                    );
                    break;
                }
            }
        }
        for worker in workers {
            if let Err(next) = worker
                .join()
                .unwrap_or(Err(SuffixArrayBuildError::ParallelVSortWorkerFailed))
            {
                record_worker_error(&mut error, next);
            }
        }
        error.map_or(Ok(()), Err)
    })
}

fn run_vsort_jobs(
    text: &(impl DnaText + ?Sized),
    jobs: &Mutex<VecDeque<(&mut [u64], &mut [u64])>>,
    cancelled: &AtomicBool,
    depth: usize,
    upto: usize,
) -> Result<(), SuffixArrayBuildError> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            if cancelled.load(Ordering::Relaxed) {
                return Ok(());
            }
            let job = jobs
                .lock()
                .map_err(|_| SuffixArrayBuildError::ParallelVSortWorkerFailed)?
                .pop_front();
            let Some((suffixes, order)) = job else {
                return Ok(());
            };
            if suffixes.len() > 1 {
                multikey_vsort_range(text, suffixes, order, depth, upto, None)?;
            }
        }
    }))
    .unwrap_or(Err(SuffixArrayBuildError::ParallelVSortWorkerFailed));
    if result.is_err() {
        cancelled.store(true, Ordering::Relaxed);
    }
    result
}

fn suffix_character(
    text: &(impl DnaText + ?Sized),
    suffix: u64,
    depth: usize,
) -> Result<u8, SuffixArrayBuildError> {
    let suffix = usize::try_from(suffix).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    let offset = suffix
        .checked_add(depth)
        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    Ok(if offset < text.len() {
        text.base(offset)
    } else {
        4
    })
}

fn vecswap_pair(suffixes: &mut [u64], order: &mut [u64], left: usize, right: usize, count: usize) {
    for offset in (0..count).rev() {
        suffixes.swap(left + offset, right + offset);
        order.swap(left + offset, right + offset);
    }
}

fn suffix_same_up_to(
    text: &(impl DnaText + ?Sized),
    left: u64,
    right: u64,
    upto: u32,
) -> Result<bool, SuffixArrayBuildError> {
    let left = usize::try_from(left).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    let right = usize::try_from(right).map_err(|_| SuffixArrayBuildError::InvalidSuffixOffset)?;
    for depth in 0..upto as usize {
        let left_end = left
            .checked_add(depth)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?
            >= text.len();
        let right_end = right
            .checked_add(depth)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?
            >= text.len();
        if left_end != right_end {
            return Ok(false);
        }
        if left_end {
            return Ok(true);
        }
        if text.base(left + depth) != text.base(right + depth) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn larsson_sadakane_suffix_sort(
    inverse: &mut [i64],
    suffix_array: &mut [i64],
    symbol_count: usize,
    alphabet_size: usize,
    numeric_max: i64,
) -> Result<(), SuffixArrayBuildError> {
    if inverse.len() != symbol_count + 1
        || suffix_array.len() != symbol_count + 1
        || alphabet_size != symbol_count + 1
    {
        return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
    }
    let mut sorter = LarssonSadakane {
        suffix_array,
        inverse,
        aggregated_symbols: 0,
        sorted_depth: 0,
        numeric_max,
    };
    sorter.sort(symbol_count, alphabet_size, 0)
}

struct LarssonSadakane<'a> {
    suffix_array: &'a mut [i64],
    inverse: &'a mut [i64],
    aggregated_symbols: usize,
    sorted_depth: usize,
    numeric_max: i64,
}

impl LarssonSadakane<'_> {
    fn key(&self, position: usize) -> Result<i64, SuffixArrayBuildError> {
        let suffix = *self
            .suffix_array
            .get(position)
            .ok_or(SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        let suffix = usize::try_from(suffix)
            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        let index = suffix
            .checked_add(self.sorted_depth)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        self.inverse
            .get(index)
            .copied()
            .ok_or(SuffixArrayBuildError::InvalidDifferenceCoverRank)
    }

    fn update_group(&mut self, first: usize, last: usize) -> Result<(), SuffixArrayBuildError> {
        if first > last || last >= self.suffix_array.len() {
            return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
        }
        let group =
            i64::try_from(last).map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
        let first_suffix = usize::try_from(self.suffix_array[first])
            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        self.inverse[first_suffix] = group;
        if first == last {
            self.suffix_array[first] = -1;
        } else {
            for position in first + 1..=last {
                let suffix = usize::try_from(self.suffix_array[position])
                    .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
                self.inverse[suffix] = group;
            }
        }
        Ok(())
    }

    fn selection_sort_split(
        &mut self,
        start: usize,
        count: usize,
    ) -> Result<(), SuffixArrayBuildError> {
        if count == 0 || start + count > self.suffix_array.len() {
            return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
        }
        let mut group_start = start;
        let last = start + count - 1;
        while group_start < last {
            let mut equal_end = group_start + 1;
            let mut smallest = self.key(group_start)?;
            for position in group_start + 1..=last {
                let value = self.key(position)?;
                if value < smallest {
                    smallest = value;
                    self.suffix_array.swap(position, group_start);
                    equal_end = group_start + 1;
                } else if value == smallest {
                    self.suffix_array.swap(position, equal_end);
                    equal_end += 1;
                }
            }
            self.update_group(group_start, equal_end - 1)?;
            group_start = equal_end;
        }
        if group_start == last {
            let suffix = usize::try_from(self.suffix_array[group_start])
                .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
            self.inverse[suffix] = i64::try_from(group_start)
                .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
            self.suffix_array[group_start] = -1;
        }
        Ok(())
    }

    fn median_of_three(
        &self,
        left: usize,
        middle: usize,
        right: usize,
    ) -> Result<usize, SuffixArrayBuildError> {
        let left_key = self.key(left)?;
        let middle_key = self.key(middle)?;
        let right_key = self.key(right)?;
        Ok(if left_key < middle_key {
            if middle_key < right_key {
                middle
            } else if left_key < right_key {
                right
            } else {
                left
            }
        } else if middle_key > right_key {
            middle
        } else if left_key > right_key {
            right
        } else {
            left
        })
    }

    fn choose_pivot(&self, start: usize, count: usize) -> Result<i64, SuffixArrayBuildError> {
        let mut middle = start + (count >> 1);
        if count > 7 {
            let mut left = start;
            let mut right = start + count - 1;
            if count > 40 {
                let stride = count >> 3;
                left = self.median_of_three(left, left + stride, left + stride * 2)?;
                middle = self.median_of_three(middle - stride, middle, middle + stride)?;
                right = self.median_of_three(right - stride * 2, right - stride, right)?;
            }
            middle = self.median_of_three(left, middle, right)?;
        }
        self.key(middle)
    }

    fn sort_split(&mut self, start: usize, count: usize) -> Result<(), SuffixArrayBuildError> {
        if count < 7 {
            return self.selection_sort_split(start, count);
        }
        let pivot = self.choose_pivot(start, count)?;
        let mut equal_left = start;
        let mut scan_left = start;
        let mut scan_right = (start + count - 1) as isize;
        let mut equal_right = scan_right;
        loop {
            while scan_left as isize <= scan_right {
                let value = self.key(scan_left)?;
                if value > pivot {
                    break;
                }
                if value == pivot {
                    self.suffix_array.swap(equal_left, scan_left);
                    equal_left += 1;
                }
                scan_left += 1;
            }
            while scan_right >= scan_left as isize {
                let scan_right_index = scan_right as usize;
                let value = self.key(scan_right_index)?;
                if value < pivot {
                    break;
                }
                if value == pivot {
                    self.suffix_array
                        .swap(scan_right_index, equal_right as usize);
                    equal_right -= 1;
                }
                scan_right -= 1;
            }
            if scan_left as isize > scan_right {
                break;
            }
            self.suffix_array.swap(scan_left, scan_right as usize);
            scan_left += 1;
            scan_right -= 1;
        }
        let end = start + count;
        let left_swap_count = (equal_left - start).min(scan_left - equal_left);
        for offset in 0..left_swap_count {
            self.suffix_array
                .swap(start + offset, scan_left - left_swap_count + offset);
        }
        let greater_count = (equal_right - scan_right) as usize;
        let right_equal_count = (end as isize - equal_right - 1) as usize;
        let right_swap_count = greater_count.min(right_equal_count);
        for offset in 0..right_swap_count {
            self.suffix_array
                .swap(scan_left + offset, end - right_swap_count + offset);
        }

        let less_count = scan_left - equal_left;
        let greater_count = (equal_right - scan_right) as usize;
        if less_count > 0 {
            self.sort_split(start, less_count)?;
        }
        let group_first = start + less_count;
        let group_last = end
            .checked_sub(greater_count)
            .and_then(|value| value.checked_sub(1))
            .ok_or(SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        self.update_group(group_first, group_last)?;
        if greater_count > 0 {
            self.sort_split(end - greater_count, greater_count)?;
        }
        Ok(())
    }

    fn transform(
        &mut self,
        symbol_count: usize,
        alphabet_size: usize,
        lower_bound: i64,
        maximum_symbol: i64,
    ) -> Result<i64, SuffixArrayBuildError> {
        let alphabet_span = i64::try_from(alphabet_size)
            .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?
            - lower_bound;
        if alphabet_span <= 0 || maximum_symbol < alphabet_span {
            return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
        }
        let mut symbol_bits = 0usize;
        let mut remaining = u64::try_from(alphabet_span)
            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
        while remaining != 0 {
            symbol_bits += 1;
            remaining >>= 1;
        }
        let maximum_symbol_u64 = u64::try_from(maximum_symbol)
            .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
        let overflow_limit = maximum_symbol_u64 >> symbol_bits;
        let alphabet_span_u64 = alphabet_span as u64;
        let mut first_chunk = 0u64;
        let mut maximum_chunk = 0u64;
        self.aggregated_symbols = 0;
        while self.aggregated_symbols < symbol_count && maximum_chunk <= overflow_limit {
            let next_maximum = (maximum_chunk << symbol_bits) | alphabet_span_u64;
            if next_maximum > maximum_symbol_u64 {
                break;
            }
            let symbol = self.inverse[self.aggregated_symbols] - lower_bound + 1;
            if symbol < 0 {
                return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
            }
            first_chunk = (first_chunk << symbol_bits) | symbol as u64;
            maximum_chunk = next_maximum;
            self.aggregated_symbols += 1;
        }
        if self.aggregated_symbols == 0 {
            return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
        }
        let mask_shift = (self.aggregated_symbols - 1)
            .checked_mul(symbol_bits)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        if mask_shift >= 64 {
            return Err(SuffixArrayBuildError::LarssonSadakaneOverflow);
        }
        let mask = (1u64 << mask_shift).wrapping_sub(1);
        self.inverse[symbol_count] = lower_bound - 1;

        let new_alphabet_size;
        if maximum_chunk <= symbol_count as u64 {
            let maximum_chunk = maximum_chunk as usize;
            self.suffix_array[..=maximum_chunk].fill(0);
            let mut chunk = first_chunk;
            for position in self.aggregated_symbols..=symbol_count {
                self.suffix_array[chunk as usize] = 1;
                let next_symbol = self.inverse[position] - lower_bound + 1;
                chunk = ((chunk & mask) << symbol_bits) | next_symbol as u64;
            }
            for _ in 1..self.aggregated_symbols {
                self.suffix_array[chunk as usize] = 1;
                chunk = (chunk & mask) << symbol_bits;
            }
            let mut next = 1i64;
            for value in &mut self.suffix_array[..=maximum_chunk] {
                if *value != 0 {
                    *value = next;
                    next += 1;
                }
            }
            let mut output = 0usize;
            let mut input = self.aggregated_symbols;
            chunk = first_chunk;
            while input <= symbol_count {
                self.inverse[output] = self.suffix_array[chunk as usize];
                let next_symbol = self.inverse[input] - lower_bound + 1;
                chunk = ((chunk & mask) << symbol_bits) | next_symbol as u64;
                output += 1;
                input += 1;
            }
            while output < symbol_count {
                self.inverse[output] = self.suffix_array[chunk as usize];
                chunk = (chunk & mask) << symbol_bits;
                output += 1;
            }
            new_alphabet_size = next;
        } else {
            let mut output = 0usize;
            let mut input = self.aggregated_symbols;
            let mut chunk = first_chunk;
            while input <= symbol_count {
                self.inverse[output] = i64::try_from(chunk)
                    .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
                let next_symbol = self.inverse[input] - lower_bound + 1;
                chunk = ((chunk & mask) << symbol_bits) | next_symbol as u64;
                output += 1;
                input += 1;
            }
            while output < symbol_count {
                self.inverse[output] = i64::try_from(chunk)
                    .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
                chunk = (chunk & mask) << symbol_bits;
                output += 1;
            }
            new_alphabet_size = i64::try_from(maximum_chunk + 1)
                .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
        }
        self.inverse[symbol_count] = 0;
        Ok(new_alphabet_size)
    }

    fn sort(
        &mut self,
        symbol_count: usize,
        alphabet_size: usize,
        lower_bound: i64,
    ) -> Result<(), SuffixArrayBuildError> {
        // The DifferenceCoverSample call always has k=n+1, so pristine takes
        // the non-bucketed Larsson-Sadakane initialization branch.
        if symbol_count >= alphabet_size.saturating_sub(lower_bound as usize) {
            return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
        }
        self.transform(symbol_count, alphabet_size, lower_bound, self.numeric_max)?;
        for index in 0..=symbol_count {
            self.suffix_array[index] =
                i64::try_from(index).map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
        }
        self.sorted_depth = 0;
        self.sort_split(0, symbol_count + 1)?;
        self.sorted_depth = self.aggregated_symbols;

        let negative_symbol_count = -i64::try_from(symbol_count)
            .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
        while self.suffix_array[0] >= negative_symbol_count {
            let mut position = 0usize;
            let mut sorted_length = 0i64;
            loop {
                let suffix = self.suffix_array[position];
                if suffix < 0 {
                    let skip = usize::try_from(-suffix)
                        .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
                    position = position
                        .checked_add(skip)
                        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
                    sorted_length += suffix;
                } else {
                    if sorted_length != 0 {
                        let destination = usize::try_from(position as i64 + sorted_length)
                            .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
                        self.suffix_array[destination] = sorted_length;
                        sorted_length = 0;
                    }
                    let suffix = usize::try_from(suffix)
                        .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
                    let group_end = usize::try_from(self.inverse[suffix] + 1)
                        .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
                    if group_end <= position {
                        return Err(SuffixArrayBuildError::InvalidDifferenceCoverRank);
                    }
                    self.sort_split(position, group_end - position)?;
                    position = group_end;
                }
                if position > symbol_count {
                    break;
                }
            }
            if sorted_length != 0 {
                let destination = usize::try_from(position as i64 + sorted_length)
                    .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
                self.suffix_array[destination] = sorted_length;
            }
            self.sorted_depth = self
                .sorted_depth
                .checked_mul(2)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        }

        for suffix in 0..=symbol_count {
            let rank = usize::try_from(self.inverse[suffix])
                .map_err(|_| SuffixArrayBuildError::InvalidDifferenceCoverRank)?;
            self.suffix_array[rank] = i64::try_from(suffix)
                .map_err(|_| SuffixArrayBuildError::LarssonSadakaneOverflow)?;
        }
        Ok(())
    }
}

/// Reproduce the `GFM::initFromVector` bmax/dcv retry state machine. The
/// caller supplies how many consecutive construction attempts report
/// allocation failure; the next attempt succeeds unless the source policy
/// reaches an earlier terminal condition.
pub fn plan_blockwise_allocation_policy(
    options: BlockwiseAllocationPolicyOptions,
    failed_attempts: usize,
) -> Result<BlockwiseAllocationPlan, SuffixArrayBuildError> {
    let mut observed_attempts = 0usize;
    run_blockwise_allocation_policy(options, |_| {
        let succeeds = observed_attempts >= failed_attempts;
        observed_attempts = observed_attempts
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        Ok(succeeds)
    })
}

/// Execute the source-shaped retry policy around a caller-provided allocation
/// or construction attempt. `Ok(false)` is the equivalent of caught
/// `bad_alloc`; non-allocation failures should be returned as `Err` and are
/// not retried.
pub fn run_blockwise_allocation_policy<F, E>(
    options: BlockwiseAllocationPolicyOptions,
    mut attempt_succeeds: F,
) -> Result<BlockwiseAllocationPlan, E>
where
    F: FnMut(&BlockwiseAllocationAttempt) -> Result<bool, E>,
    E: From<SuffixArrayBuildError>,
{
    if options.joined_length == 0 || options.thread_count == 0 {
        return Err(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy.into());
    }
    let word_mask = index_word_mask(options.format);
    if options.joined_length > word_mask
        || options
            .bmax
            .is_some_and(|value| value == 0 || value > word_mask)
        || options
            .bmax_sqrt_multiplier
            .is_some_and(|value| value == 0 || value > word_mask)
        || options
            .bmax_divisor
            .is_some_and(|value| value == 0 || value > word_mask)
        || options.ftab_length > word_mask
        || options.side_size > word_mask
    {
        return Err(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy.into());
    }

    let resolved_bmax = if let Some(bmax) = options.bmax {
        bmax
    } else if let Some(multiplier) = options.bmax_sqrt_multiplier {
        // Preserve the current pristine expression exactly. `bmax` is still
        // OFF_MASK here; the source multiplies that sentinel directly rather
        // than first assigning sqrt(length).
        wrapping_index_mul(word_mask, multiplier, options.format)
    } else if let Some(divisor) = options.bmax_divisor {
        let denominator = wrapping_index_mul(
            divisor,
            u64::try_from(options.thread_count)
                .map_err(|_| SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy)?,
            options.format,
        );
        if denominator == 0 {
            return Err(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy.into());
        }
        // The explicit `max<uint32_t>` in pristine narrows even large-index
        // quotients to 32 bits before applying the lower bound.
        u64::from((options.joined_length / denominator) as u32).max(1)
    } else {
        u64::from((options.joined_length as f64).sqrt() as u32)
    };

    let mut bmax = resolved_bmax;
    let mut dcv = options.dcv;
    let mut iteration = 0usize;
    let mut first = true;
    let mut attempts = Vec::new();
    loop {
        if !first && bmax < 40 && options.automatic_memory {
            return Ok(BlockwiseAllocationPlan {
                resolved_bmax,
                attempts,
                terminal: if options.packed {
                    BlockwiseAllocationTerminal::PackedMemoryExhausted
                } else {
                    BlockwiseAllocationTerminal::AutoPackedSwitchWithoutRetry
                },
            });
        }
        let rewind_outputs = !first;
        if dcv > 4096 {
            dcv = 4096;
        }
        if iteration % 6 == 5 && dcv < 4096 && dcv != 0 {
            dcv <<= 1;
        } else {
            bmax -= bmax >> 2;
        }
        iteration = iteration
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;

        let (difference_cover_outer_bytes, difference_cover_probe_bytes) = if dcv == 0 {
            // Pinned optimized pristine returns zero from the no-DC
            // `simulateAllocs` call. Its nominal inner size expression
            // contains division by zero, so do not invent an inner probe size.
            (Some(0), None)
        } else {
            let cover_size = u64::try_from(difference_cover(dcv)?.len())
                .map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
            let sample_prime_size = options
                .joined_length
                .checked_div(u64::from(dcv))
                .ok_or(SuffixArrayBuildError::AllocationOverflow)?
                .wrapping_mul(cover_size);
            let raw_size = sample_prime_size.wrapping_mul(4);
            let narrowed = wrap_index_word(raw_size, options.format);
            let outer = if options.thread_count > 1 {
                wrapping_index_mul(
                    narrowed,
                    u64::try_from(
                        options
                            .thread_count
                            .checked_add(1)
                            .ok_or(SuffixArrayBuildError::AllocationOverflow)?,
                    )
                    .map_err(|_| SuffixArrayBuildError::AllocationOverflow)?,
                    options.format,
                )
            } else {
                narrowed
            };
            let probe = sample_prime_size
                .wrapping_mul(3)
                .wrapping_add(1024 * 1024)
                .wrapping_mul(index_word_bytes(options.format));
            (Some(outer), Some(probe))
        };
        let blockwise_sample_estimate = options.joined_length / bmax.saturating_sub(1).max(1);
        let blockwise_probe_bytes = bmax
            .wrapping_add(blockwise_sample_estimate)
            .wrapping_add(1024 * 1024)
            .wrapping_mul(index_word_bytes(options.format));
        let ftab_bytes = wrapping_index_mul(options.ftab_length, 2, options.format)
            .wrapping_mul(index_word_bytes(options.format));
        let ordinal = attempts.len();
        try_push(
            &mut attempts,
            BlockwiseAllocationAttempt {
                ordinal,
                bmax,
                dcv,
                rewind_outputs,
                difference_cover_outer_bytes,
                difference_cover_probe_bytes,
                blockwise_outer_bytes: wrap_index_word(bmax, options.format),
                blockwise_probe_bytes,
                ftab_bytes,
                side_bytes: options.side_size,
                caution_bytes: 20 * 1024 * 1024 * 4,
            },
        )?;

        let succeeded = attempt_succeeds(
            attempts
                .last()
                .ok_or(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy)?,
        )?;
        if succeeded {
            return Ok(BlockwiseAllocationPlan {
                resolved_bmax,
                attempts,
                terminal: BlockwiseAllocationTerminal::Success,
            });
        }
        if !options.automatic_memory {
            return Ok(BlockwiseAllocationPlan {
                resolved_bmax,
                attempts,
                terminal: BlockwiseAllocationTerminal::FatalAllocation,
            });
        }
        first = false;
    }
}

fn checked_blockwise_probe_sizes(
    attempt: &BlockwiseAllocationAttempt,
    options: BlockwiseAllocationPolicyOptions,
) -> Result<(u64, u64, u64, u64), SuffixArrayBuildError> {
    let cover_size = difference_cover(attempt.dcv)?.len() as u64;
    let (dc_outer, dc_probe, sa_probe, ftab_bytes) = (|| {
        let width = index_word_bytes(options.format);
        let samples = options
            .joined_length
            .checked_div(u64::from(attempt.dcv))?
            .checked_mul(cover_size)?;
        let raw_dc = samples.checked_mul(4)?;
        let dc_outer = if options.thread_count > 1 {
            raw_dc.checked_mul((options.thread_count as u64).checked_add(1)?)?
        } else {
            raw_dc
        };
        let dc_probe = samples
            .checked_mul(3)?
            .checked_add(1024 * 1024)?
            .checked_mul(width)?;
        let sa_samples = options.joined_length / attempt.bmax.saturating_sub(1).max(1);
        let sa_probe = attempt
            .bmax
            .checked_add(sa_samples)?
            .checked_add(1024 * 1024)?
            .checked_mul(width)?;
        let ftab_elements = options.ftab_length.checked_mul(2)?;
        if ftab_elements > index_word_mask(options.format) {
            return None;
        }
        let ftab_bytes = ftab_elements.checked_mul(width)?;
        Some((dc_outer, dc_probe, sa_probe, ftab_bytes))
    })()
    .ok_or(SuffixArrayBuildError::AllocationOverflow)?;
    // The oracle records the original C++ cast to the index word. The
    // production probe reserves the full byte count with checked arithmetic.
    if Some(wrap_index_word(dc_outer, options.format)) != attempt.difference_cover_outer_bytes
        || Some(dc_probe) != attempt.difference_cover_probe_bytes
        || sa_probe != attempt.blockwise_probe_bytes
        || ftab_bytes != attempt.ftab_bytes
    {
        return Err(SuffixArrayBuildError::AllocationOverflow);
    }
    Ok((dc_outer, dc_probe, sa_probe, ftab_bytes))
}

/// Exercise the source's virtual-allocation test without touching probe pages.
/// Keep the outer arrays alive in the same order as `GFM::initFromVector`.
pub(crate) fn probe_blockwise_allocations(
    attempt: &BlockwiseAllocationAttempt,
    options: BlockwiseAllocationPolicyOptions,
    hooks: &LinearBuildHooks,
) -> Result<(), SuffixArrayBuildError> {
    let (dc_outer, dc_probe, sa_probe, ftab_bytes) =
        checked_blockwise_probe_sizes(attempt, options)?;
    fn reserve(bytes: u64) -> Result<Vec<u8>, SuffixArrayBuildError> {
        let count =
            usize::try_from(bytes).map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
        let mut allocation = Vec::new();
        try_reserve_vec(&mut allocation, count)?;
        Ok(allocation)
    }
    drop(reserve(dc_probe)?);
    let difference_cover = reserve(dc_outer)?;
    hooks.check(LinearBuildPoint::Probe)?;
    drop(reserve(sa_probe)?);
    let blockwise = reserve(attempt.blockwise_outer_bytes)?;
    let ftab = reserve(ftab_bytes)?;
    let side = reserve(attempt.side_bytes)?;
    let caution = reserve(attempt.caution_bytes)?;
    std::hint::black_box((&difference_cover, &blockwise, &ftab, &side, &caution));
    Ok(())
}

const fn index_word_mask(format: IndexFormat) -> u64 {
    match format {
        IndexFormat::Small => u32::MAX as u64,
        IndexFormat::Large => u64::MAX,
    }
}

const fn index_word_bytes(format: IndexFormat) -> u64 {
    match format {
        IndexFormat::Small => 4,
        IndexFormat::Large => 8,
    }
}

const fn wrap_index_word(value: u64, format: IndexFormat) -> u64 {
    value & index_word_mask(format)
}

const fn wrapping_index_mul(left: u64, right: u64, format: IndexFormat) -> u64 {
    match format {
        IndexFormat::Small => (left as u32).wrapping_mul(right as u32) as u64,
        IndexFormat::Large => left.wrapping_mul(right),
    }
}

pub fn plan_blockwise_samples(
    text: &(impl DnaText + ?Sized),
    options: BlockwiseSampleOptions,
) -> Result<BlockwiseSamplePlan, SuffixArrayBuildError> {
    plan_blockwise_samples_with_threads(text, options, 1)
}

/// Plan sample suffixes using pristine's per-thread `BinarySorting_worker`
/// partitions and deterministic thread-order reduction.
pub fn plan_blockwise_samples_with_threads(
    text: &(impl DnaText + ?Sized),
    options: BlockwiseSampleOptions,
    thread_count: usize,
) -> Result<BlockwiseSamplePlan, SuffixArrayBuildError> {
    if text.is_empty() {
        return Err(SuffixArrayBuildError::EmptyText);
    }
    if (0..text.len()).any(|index| text.base(index) >= 4) {
        return Err(SuffixArrayBuildError::InvalidBase);
    }
    if thread_count == 0 {
        return Err(SuffixArrayBuildError::InvalidThreadCount);
    }
    let text_len = u64::try_from(text.len()).map_err(|_| SuffixArrayBuildError::LengthOverflow)?;
    let bucket_size = options.bucket_size.max(2);
    if bucket_size > text_len {
        return Ok(BlockwiseSamplePlan {
            bucket_size,
            sample_suffixes: Vec::new(),
            block_sizes: try_clone_vec(&[text_len + 1])?,
        });
    }

    let target_non_sample_size = bucket_size - 1;
    let initial_sample_count = text_len
        .checked_div(target_non_sample_size)
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_mul(2))
        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    let initial_sample_count = usize::try_from(initial_sample_count)
        .map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    let mut samples = Vec::new();
    try_reserve_vec(&mut samples, initial_sample_count)?;
    let mut random = CppRandomSource::new(options.seed);
    for _ in 0..initial_sample_count {
        let suffix = match options.format {
            IndexFormat::Small => u64::from(random.next_u32()) % text_len,
            IndexFormat::Large => random.next_u64() % text_len,
        };
        samples.push(suffix);
    }

    // C++ first sorts numeric offsets to remove duplicates before performing
    // its suffix multikey sort.
    samples.sort_unstable();
    samples.dedup();
    samples.sort_unstable_by(|left, right| {
        compare_cpp_suffixes(text, *left as usize, *right as usize)
    });

    // `limit` starts at five and is pre-decremented in the C++ while
    // condition, producing at most five split/merge passes.
    for _ in 0..5 {
        let (mut bucket_sizes, mut bucket_representatives) =
            bucket_statistics_with_threads(text, &samples, thread_count)?;
        let mut added = 0usize;
        let mut bucket = 0isize;
        while bucket < bucket_sizes.len() as isize {
            let index = bucket as usize;
            let merged_size = if index + 1 < bucket_sizes.len() {
                bucket_sizes[index]
                    .checked_add(bucket_sizes[index + 1])
                    .and_then(|value| value.checked_add(1))
                    .ok_or(SuffixArrayBuildError::LengthOverflow)?
            } else {
                target_non_sample_size + 1
            };
            if merged_size <= target_non_sample_size {
                bucket_sizes[index + 1] = bucket_sizes[index + 1]
                    .checked_add(bucket_sizes[index])
                    .and_then(|value| value.checked_add(1))
                    .ok_or(SuffixArrayBuildError::LengthOverflow)?;
                bucket_representatives[index + 1] = Some(samples[index + added]);
                samples.remove(index + added);
                bucket_sizes.remove(index);
                bucket_representatives.remove(index);
                bucket -= 1;
            } else if bucket_sizes[index] > target_non_sample_size {
                let representative = bucket_representatives[index]
                    .ok_or(SuffixArrayBuildError::MissingBucketRepresentative)?;
                try_reserve_vec(&mut samples, 1)?;
                samples.insert(index + added, representative);
                added += 1;
            }
            bucket += 1;
        }
        if added == 0 {
            break;
        }
    }

    let (non_sample_sizes, _) = bucket_statistics_with_threads(text, &samples, thread_count)?;
    let mut block_sizes = Vec::new();
    try_reserve_vec(&mut block_sizes, non_sample_sizes.len())?;
    for size in non_sample_sizes {
        block_sizes.push(
            size.checked_add(1)
                .ok_or(SuffixArrayBuildError::LengthOverflow)?,
        );
    }
    let total_rows = block_sizes.iter().try_fold(0u64, |total, &size| {
        total
            .checked_add(size)
            .ok_or(SuffixArrayBuildError::LengthOverflow)
    })?;
    if total_rows != text_len + 1 {
        return Err(SuffixArrayBuildError::InvalidSamplePlan);
    }

    Ok(BlockwiseSamplePlan {
        bucket_size,
        sample_suffixes: samples,
        block_sizes,
    })
}

fn bucket_statistics(
    text: &(impl DnaText + ?Sized),
    samples: &[u64],
) -> Result<(Vec<u64>, Vec<Option<u64>>), SuffixArrayBuildError> {
    bucket_statistics_range(text, samples, 0, text.len())
}

fn bucket_statistics_with_threads(
    text: &(impl DnaText + ?Sized),
    samples: &[u64],
    thread_count: usize,
) -> Result<(Vec<u64>, Vec<Option<u64>>), SuffixArrayBuildError> {
    if thread_count == 1 {
        return bucket_statistics(text, samples);
    }
    thread::scope(|scope| {
        let mut workers = Vec::new();
        try_reserve_vec(&mut workers, thread_count)?;
        let mut error = None;
        for worker_index in 0..thread_count {
            let begin = text.len() / thread_count * worker_index;
            let end = if worker_index + 1 == thread_count {
                text.len()
            } else {
                text.len() / thread_count * (worker_index + 1)
            };
            match thread::Builder::new()
                .name(format!("hisat2-sa-sample-{worker_index}"))
                .spawn_scoped(scope, move || {
                    bucket_statistics_range(text, samples, begin, end)
                }) {
                Ok(worker) => workers.push(worker),
                Err(_) => {
                    record_worker_error(
                        &mut error,
                        SuffixArrayBuildError::ParallelSampleWorkerFailed,
                    );
                    break;
                }
            }
        }

        let mut combined: Option<(Vec<u64>, Vec<Option<u64>>)> = None;
        for worker in workers {
            let result = worker
                .join()
                .unwrap_or(Err(SuffixArrayBuildError::ParallelSampleWorkerFailed));
            let (worker_sizes, worker_representatives) = match result {
                Ok(result) => result,
                Err(next) => {
                    record_worker_error(&mut error, next);
                    continue;
                }
            };
            if let Some((sizes, representatives)) = combined.as_mut() {
                for bucket in 0..sizes.len() {
                    if let Some(size) = sizes[bucket].checked_add(worker_sizes[bucket]) {
                        sizes[bucket] = size;
                    } else {
                        record_worker_error(&mut error, SuffixArrayBuildError::LengthOverflow);
                    }
                    if representatives[bucket].is_none() {
                        representatives[bucket] = worker_representatives[bucket];
                    }
                }
            } else {
                combined = Some((worker_sizes, worker_representatives));
            }
        }
        if let Some(error) = error {
            Err(error)
        } else {
            combined.ok_or(SuffixArrayBuildError::InvalidSamplePlan)
        }
    })
}

fn bucket_statistics_range(
    text: &(impl DnaText + ?Sized),
    samples: &[u64],
    begin: usize,
    end: usize,
) -> Result<(Vec<u64>, Vec<Option<u64>>), SuffixArrayBuildError> {
    let bucket_count = samples
        .len()
        .checked_add(1)
        .ok_or(SuffixArrayBuildError::AllocationOverflow)?;
    let mut sizes = zeroed_vec::<u64>(bucket_count)?;
    let mut representatives = zeroed_vec::<Option<u64>>(bucket_count)?;
    // Most probes are decided by packed prefix keys; see `fill_unsorted_block`.
    let keyed_suffixes = prefix_keyed_suffix_count(text);
    let mut sample_keys = zeroed_vec::<Option<u64>>(samples.len())?;
    for (key, &sample) in sample_keys.iter_mut().zip(samples) {
        *key = (sample < keyed_suffixes).then(|| prefix_key_at(text, sample));
    }
    let sample_key_index = SampleKeyIndex::new(&sample_keys)?;
    let mut rolling_key = 0u64;
    for suffix in begin..end {
        let suffix_key = if (suffix as u64) < keyed_suffixes {
            rolling_key = if suffix == begin {
                prefix_key_at(text, suffix as u64)
            } else {
                (rolling_key << 2) | u64::from(text.base(suffix + PREFIX_KEY_BASES - 1))
            };
            Some(rolling_key)
        } else {
            None
        };
        let bucket = match (suffix_key, &sample_key_index) {
            (Some(suffix_key), Some(index)) => index.bucket(suffix_key),
            _ => None,
        };
        let bucket = match bucket {
            Some(bucket) => bucket,
            None => {
                let Some(bucket) =
                    binary_sa_search_with_keys(text, suffix, samples, suffix_key, &sample_keys)?
                else {
                    continue;
                };
                bucket
            }
        };
        sizes[bucket] = sizes[bucket]
            .checked_add(1)
            .ok_or(SuffixArrayBuildError::LengthOverflow)?;
        if representatives[bucket].is_none() || (suffix & 100) == 0 {
            representatives[bucket] = Some(suffix as u64);
        }
    }
    Ok((sizes, representatives))
}

/// Leading key bits that select one cell of a `SampleKeyIndex`.
const SAMPLE_KEY_CELL_BITS: u32 = 12;

/// Locates a prefix key among the sorted sample keys without a binary search
/// over the samples: the key's leading bits select the few samples that share
/// them.
struct SampleKeyIndex {
    keys: Vec<u64>,
    /// `cell_starts[c]` is the number of keys whose leading bits are below `c`.
    cell_starts: Vec<usize>,
}

impl SampleKeyIndex {
    /// `None` unless every sample has a key and the keys are sorted, which
    /// holds whenever the samples themselves are in suffix order.
    fn new(sample_keys: &[Option<u64>]) -> Result<Option<Self>, SuffixArrayBuildError> {
        let mut keys = zeroed_vec::<u64>(sample_keys.len())?;
        for (key, sample_key) in keys.iter_mut().zip(sample_keys) {
            let Some(sample_key) = sample_key else {
                return Ok(None);
            };
            *key = *sample_key;
        }
        if keys.windows(2).any(|pair| pair[0] > pair[1]) {
            return Ok(None);
        }
        let mut cell_starts = zeroed_vec::<usize>((1usize << SAMPLE_KEY_CELL_BITS) + 1)?;
        for (cell, start) in cell_starts.iter_mut().enumerate() {
            *start =
                keys.partition_point(|&key| ((key >> (64 - SAMPLE_KEY_CELL_BITS)) as usize) < cell);
        }
        Ok(Some(Self { keys, cell_starts }))
    }

    /// The number of samples whose key is below `key`, which is the bucket of
    /// a suffix with that key. `None` when a sample has the same key, so that
    /// only an exact comparison can place the suffix.
    #[inline]
    fn bucket(&self, key: u64) -> Option<usize> {
        let cell = (key >> (64 - SAMPLE_KEY_CELL_BITS)) as usize;
        let cell_start = self.cell_starts[cell];
        // A skewed text can put most samples in one cell, so search the cell
        // rather than walk it.
        let cell_keys = &self.keys[cell_start..self.cell_starts[cell + 1]];
        let below = cell_keys.partition_point(|&sample_key| sample_key < key);
        (cell_keys.get(below) != Some(&key)).then_some(cell_start + below)
    }
}

/// Port of `binarySASearch`. `None` is the C++ maximum-word sentinel returned
/// when the query itself is one of the sample suffixes.
fn binary_sa_search(
    text: &(impl DnaText + ?Sized),
    query: usize,
    samples: &[u64],
) -> Result<Option<usize>, SuffixArrayBuildError> {
    binary_sa_search_with_keys(text, query, samples, None, &[])
}

/// `binary_sa_search` with optional packed prefix keys for the query and for
/// each sample. A probe whose two keys differ is ordered by the keys alone;
/// leaving the LCP bounds untouched there keeps them valid lower bounds.
fn binary_sa_search_with_keys(
    text: &(impl DnaText + ?Sized),
    query: usize,
    samples: &[u64],
    query_key: Option<u64>,
    sample_keys: &[Option<u64>],
) -> Result<Option<usize>, SuffixArrayBuildError> {
    let mut left_lcp = 0usize;
    let mut right_lcp = 0usize;
    let mut left = 0usize;
    let mut right = samples
        .len()
        .checked_add(1)
        .ok_or(SuffixArrayBuildError::LengthOverflow)?;
    while right > left {
        let middle = (left + right) >> 1;
        if middle == left {
            if middle > 0 && samples[middle - 1] == query as u64 {
                return Ok(None);
            }
            return Ok(Some(middle));
        }
        let suffix = usize::try_from(samples[middle - 1])
            .map_err(|_| SuffixArrayBuildError::InvalidSamplePlan)?;
        if suffix == query {
            return Ok(None);
        }
        if suffix >= text.len() || query >= text.len() {
            return Err(SuffixArrayBuildError::InvalidSamplePlan);
        }
        if let (Some(query_key), Some(sample_key)) =
            (query_key, sample_keys.get(middle - 1).copied().flatten())
            && sample_key != query_key
        {
            if sample_key < query_key {
                left = middle;
            } else {
                right = middle;
            }
            continue;
        }
        let mut lcp = left_lcp.min(right_lcp);
        while suffix + lcp < text.len()
            && query + lcp < text.len()
            && text.base(suffix + lcp) == text.base(query + lcp)
        {
            lcp += 1;
        }
        let suffix_fell = suffix + lcp == text.len();
        let query_fell = query + lcp == text.len();
        let fell = suffix_fell || query_fell;
        if (fell && query_fell) || (!fell && text.base(suffix + lcp) < text.base(query + lcp)) {
            left = middle;
            left_lcp = left_lcp.max(lcp);
        } else if (fell && suffix_fell)
            || (!fell && text.base(suffix + lcp) > text.base(query + lcp))
        {
            right = middle;
            right_lcp = right_lcp.max(lcp);
        } else {
            return Err(SuffixArrayBuildError::InvalidSamplePlan);
        }
    }
    Err(SuffixArrayBuildError::InvalidSamplePlan)
}

/// HISAT2 passes `endlt=false` to its suffix comparators: when one suffix is a
/// prefix of another, the longer suffix sorts first and the empty suffix last.
pub(crate) fn compare_cpp_suffixes(
    text: &(impl DnaText + ?Sized),
    left: usize,
    right: usize,
) -> std::cmp::Ordering {
    let mut offset = 0usize;
    while left + offset < text.len() && right + offset < text.len() {
        match text.base(left + offset).cmp(&text.base(right + offset)) {
            std::cmp::Ordering::Equal => {}
            order => return order,
        }
        offset += 1;
    }
    (text.len() - right).cmp(&(text.len() - left))
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct CppRandomSource {
    last: u32,
}

impl CppRandomSource {
    const MULTIPLIER: u32 = 1_664_525;
    const INCREMENT: u32 = 1_013_904_223;

    const fn new(seed: u32) -> Self {
        Self { last: seed }
    }

    fn next_u32(&mut self) -> u32 {
        self.last = self
            .last
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(Self::INCREMENT);
        let mut result = self.last >> 16;
        self.last = self
            .last
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(Self::INCREMENT);
        result ^= self.last;
        result
    }

    fn next_u64(&mut self) -> u64 {
        (u64::from(self.next_u32()) << 32) | u64::from(self.next_u32())
    }
}

/// Check capacity arithmetic before asking the allocator. A reserve failure
/// after this check is recoverable; an impossible layout is not.
pub(crate) fn try_reserve_vec<T>(
    values: &mut Vec<T>,
    additional: usize,
) -> Result<(), SuffixArrayBuildError> {
    let length = values
        .len()
        .checked_add(additional)
        .ok_or(SuffixArrayBuildError::AllocationOverflow)?;
    std::alloc::Layout::array::<T>(length)
        .map_err(|_| SuffixArrayBuildError::AllocationOverflow)?;
    values
        .try_reserve_exact(additional)
        .map_err(|_| SuffixArrayBuildError::AllocationFailed)
}

fn try_clone_vec<T: Copy>(values: &[T]) -> Result<Vec<T>, SuffixArrayBuildError> {
    let mut result = Vec::new();
    try_reserve_vec(&mut result, values.len())?;
    result.extend_from_slice(values);
    Ok(result)
}

fn try_push<T>(values: &mut Vec<T>, value: T) -> Result<(), SuffixArrayBuildError> {
    if values.len() == values.capacity() {
        let capacity = values.capacity().saturating_mul(2).max(8);
        try_reserve_vec(values, capacity - values.len())?;
    }
    values.push(value);
    Ok(())
}

fn record_worker_error(error: &mut Option<SuffixArrayBuildError>, next: SuffixArrayBuildError) {
    if error.is_none() || *error == Some(SuffixArrayBuildError::AllocationFailed) {
        *error = Some(next);
    }
}

fn zeroed_vec<T: Default + Clone>(length: usize) -> Result<Vec<T>, SuffixArrayBuildError> {
    let mut output = Vec::new();
    try_reserve_vec(&mut output, length)?;
    output.resize(length, T::default());
    Ok(output)
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SuffixArrayBuildError {
    EmptyText,
    InvalidBase,
    InvalidDifferenceCoverPeriod,
    InvalidDifferenceCover,
    InvalidDifferenceCoverRank,
    InvalidBlockwiseMembership,
    InvalidBlockwiseSort,
    InvalidBlockwiseAllocationPolicy,
    InvalidSuffixIteratorState,
    SuffixArrayExhausted,
    InvalidThreadCount,
    ParallelSampleWorkerFailed,
    InvalidParallelVSortBoundary,
    ParallelVSortWorkerFailed,
    ThreadedBlockWorkerFailed,
    ThreadedBlockIo,
    InvalidSuffixComparisonState,
    DifferenceCoverTextMismatch,
    InvalidSuffixOffset,
    UncoveredSuffixOffset,
    LarssonSadakaneOverflow,
    IndexWordOverflow,
    LengthOverflow,
    AllocationOverflow,
    AllocationFailed,
    MissingBucketRepresentative,
    InvalidSamplePlan,
}

impl fmt::Display for SuffixArrayBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyText => f.write_str("blockwise suffix-array text is empty"),
            Self::InvalidBase => f.write_str("blockwise suffix-array text contains a base above 3"),
            Self::InvalidDifferenceCoverPeriod => {
                f.write_str("difference-cover period must be a power of two between 4 and 4096")
            }
            Self::InvalidDifferenceCover => f.write_str("invalid difference-cover representation"),
            Self::InvalidDifferenceCoverRank => {
                f.write_str("invalid difference-cover rank representation")
            }
            Self::InvalidBlockwiseMembership => f.write_str("invalid blockwise suffix membership"),
            Self::InvalidBlockwiseSort => f.write_str("invalid blockwise suffix sort state"),
            Self::InvalidBlockwiseAllocationPolicy => {
                f.write_str("invalid blockwise suffix-array allocation policy")
            }
            Self::InvalidSuffixIteratorState => {
                f.write_str("invalid blockwise suffix iterator state")
            }
            Self::SuffixArrayExhausted => f.write_str("no more suffixes"),
            Self::InvalidThreadCount => {
                f.write_str("suffix-array thread count is invalid for the selected path")
            }
            Self::ParallelSampleWorkerFailed => {
                f.write_str("parallel blockwise sample worker failed")
            }
            Self::InvalidParallelVSortBoundary => {
                f.write_str("invalid parallel difference-cover V-sort boundary")
            }
            Self::ParallelVSortWorkerFailed => {
                f.write_str("parallel difference-cover V-sort worker failed")
            }
            Self::ThreadedBlockWorkerFailed => {
                f.write_str("threaded blockwise suffix-array worker failed")
            }
            Self::ThreadedBlockIo => {
                f.write_str("threaded blockwise suffix-array temporary-file I/O failed")
            }
            Self::InvalidSuffixComparisonState => {
                f.write_str("invalid streaming suffix-comparison state")
            }
            Self::DifferenceCoverTextMismatch => {
                f.write_str("difference-cover query text does not match the ranked text")
            }
            Self::InvalidSuffixOffset => f.write_str("invalid suffix offset"),
            Self::UncoveredSuffixOffset => {
                f.write_str("suffix offset is not covered by the difference cover")
            }
            Self::LarssonSadakaneOverflow => {
                f.write_str("difference-cover sample exceeds the Larsson-Sadakane signed range")
            }
            Self::IndexWordOverflow => {
                f.write_str("difference-cover text length exceeds the selected index word")
            }
            Self::LengthOverflow => f.write_str("blockwise suffix-array length overflow"),
            Self::AllocationFailed => f.write_str("suffix-array memory allocation failed"),
            Self::AllocationOverflow => {
                f.write_str("blockwise suffix-array allocation size overflow")
            }
            Self::MissingBucketRepresentative => {
                f.write_str("oversized suffix-array bucket has no representative")
            }
            Self::InvalidSamplePlan => f.write_str("invalid blockwise suffix-array sample plan"),
        }
    }
}

impl Error for SuffixArrayBuildError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// The packed-key helpers against their per-base definitions.
    #[test]
    fn packed_key_helpers_match_per_base_definitions() {
        let mut state = 0x6a09_e667_f3bc_c909u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut bases: Vec<u8> = (0..2_000).map(|_| (next() & 3) as u8).collect();
        // Low-complexity stretches make short prefixes recur.
        bases[300..420].fill(0);
        bases[900..1_000].fill(3);
        let packed = PackedDnaString::from_bases(&bases).unwrap();
        let key_of = |start: usize| {
            bases[start..start + PREFIX_KEY_BASES]
                .iter()
                .fold(0u64, |key, &base| (key << 2) | u64::from(base))
        };
        let keyed = bases.len() - PREFIX_KEY_BASES + 1;
        let keys: Vec<u64> = (0..keyed).map(key_of).collect();
        for (start, &key) in keys.iter().enumerate() {
            assert_eq!(packed.prefix_key(start), key, "start={start}");
            assert_eq!(bases.as_slice().prefix_key(start), key, "start={start}");
        }

        // Every non-candidate must lie outside the key range.
        let words = packed.packed_words().unwrap();
        let mut filters = 0usize;
        for _ in 0..400 {
            let first = keys[(next() % keyed as u64) as usize];
            let second = keys[(next() % keyed as u64) as usize];
            let (lower, upper) = (first.min(second), first.max(second));
            for (has_lower, has_upper) in [(true, true), (false, true), (true, false)] {
                let Some(filter) =
                    PrefixCandidateFilter::new(has_lower, Some(lower), has_upper, Some(upper))
                else {
                    continue;
                };
                filters += 1;
                for word_index in 0..keyed / 16 {
                    let window =
                        u64::from(words[word_index]) | (u64::from(words[word_index + 1]) << 32);
                    let candidates = filter.candidates(window);
                    for offset in 0..16 {
                        let key = keys[word_index * 16 + offset];
                        let in_range = (!has_lower || key >= lower) && (!has_upper || key <= upper);
                        let candidate = candidates & (1 << (2 * offset)) != 0;
                        assert!(candidate || !in_range, "missed suffix in key range");
                    }
                    assert_eq!(candidates & !0x5555_5555, 0);
                }
            }
        }
        assert!(filters > 100);
        assert!(PrefixCandidateFilter::new(true, None, true, Some(7)).is_none());
        assert!(PrefixCandidateFilter::new(false, None, false, None).is_none());

        // A bucket is the number of sample keys below the query key.
        let mut sample_keys: Vec<u64> = (0..300)
            .map(|_| keys[(next() % keyed as u64) as usize])
            .collect();
        sample_keys.sort_unstable();
        let optional: Vec<Option<u64>> = sample_keys.iter().copied().map(Some).collect();
        let index = SampleKeyIndex::new(&optional).unwrap().unwrap();
        for &key in keys.iter().chain([0, u64::MAX].iter()) {
            let below = sample_keys.partition_point(|&sample| sample < key);
            let tied = sample_keys.binary_search(&key).is_ok();
            assert_eq!(index.bucket(key), (!tied).then_some(below));
        }
        // A skewed text puts every sample key in one cell, some of them repeated.
        let dense: Vec<u64> = (0..300u64).map(|rank| (rank / 3) * 5).collect();
        let optional_dense: Vec<Option<u64>> = dense.iter().copied().map(Some).collect();
        let dense_index = SampleKeyIndex::new(&optional_dense).unwrap().unwrap();
        for key in 0..510u64 {
            let below = dense.partition_point(|&sample| sample < key);
            let tied = dense.binary_search(&key).is_ok();
            assert_eq!(dense_index.bucket(key), (!tied).then_some(below));
        }
        let mut unsorted = optional.clone();
        unsorted.swap(0, 299);
        assert!(SampleKeyIndex::new(&unsorted).unwrap().is_none());
        let mut unkeyed = optional;
        unkeyed[5] = None;
        assert!(SampleKeyIndex::new(&unkeyed).unwrap().is_none());
    }

    /// `keyed_block_sort` must produce the permutation `multikey_dc_sort`
    /// does. The same bases as `[u8]` never take the keyed path, so they are
    /// the reference; adjacent suffixes are also checked with the exact
    /// comparator. The texts reach the radix passes, ties deeper than one
    /// key and one period, radix buckets that never shrink, and suffixes
    /// without a full key.
    #[test]
    fn keyed_block_sort_matches_multikey_sort() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut random = |len: usize| (0..len).map(|_| (next() & 3) as u8).collect::<Vec<u8>>();
        let mut cases: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
        for len in [1usize, 2, 31, 32, 33, 40, 97] {
            cases.push((random(len), vec![4, 64]));
        }
        cases.push((vec![0; 150], vec![4, 64]));
        cases.push((vec![3; 150], vec![4, 64]));
        // Copies of one unit with sparse edits: ties of every length up to
        // several periods, and more suffixes than one scratch buffer holds.
        let unit = random(2_500);
        let mut repeats: Vec<u8> = unit.iter().copied().cycle().take(80_000).collect();
        for position in (1_700..repeats.len()).step_by(4_099) {
            repeats[position] = (repeats[position] + 1) & 3;
        }
        cases.push((repeats, vec![64, 1024]));
        // One run longer than the scratch buffer: every radix pass keeps a
        // single oversized bucket.
        let mut homopolymer = random(500);
        homopolymer.extend(std::iter::repeat_n(2u8, 70_000));
        homopolymer.extend(random(500));
        cases.push((homopolymer, vec![64]));

        for (text, periods) in &cases {
            let packed = PackedDnaString::from_bases(text).unwrap();
            for &period in periods {
                let options = DifferenceCoverOptions {
                    format: IndexFormat::Small,
                    period,
                };
                let ranks = build_difference_cover_ranks(text.as_slice(), options).unwrap();
                let mut scrambled: Vec<u64> = (0..text.len() as u64).collect();
                for index in (1..scrambled.len()).rev() {
                    scrambled.swap(index, (next() % (index as u64 + 1)) as usize);
                }
                let every_third: Vec<u64> = scrambled.iter().copied().step_by(3).collect();
                for members in [scrambled, every_third] {
                    let mut expected = members.clone();
                    sort_suffixes_with_difference_cover(text.as_slice(), &ranks, &mut expected)
                        .unwrap();
                    let mut actual = members;
                    sort_suffixes_with_difference_cover(&packed, &ranks, &mut actual).unwrap();
                    assert!(
                        actual == expected,
                        "len={} period={period} members={}",
                        text.len(),
                        expected.len()
                    );
                    assert!(actual.windows(2).all(|pair| {
                        compare_cpp_suffixes(text.as_slice(), pair[0] as usize, pair[1] as usize)
                            == std::cmp::Ordering::Less
                    }));
                }
            }
        }
    }

    /// The packed-key shortcuts must not change any membership or sample plan:
    /// a `PackedDnaString` (keyed) has to agree with the same bases as `[u8]`
    /// (per-base comparison only), including on repeats longer than one key
    /// and on suffixes that end inside the last key.
    #[test]
    fn packed_prefix_keys_match_per_base_blockwise_plans() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut texts: Vec<Vec<u8>> = Vec::new();
        for len in [1usize, 31, 32, 33, 64, 65, 700] {
            texts.push((0..len).map(|_| (next() & 3) as u8).collect());
        }
        // Long exact repeats: every 32-base key recurs, forcing the fallback.
        let unit: Vec<u8> = (0..41).map(|_| (next() & 3) as u8).collect();
        texts.push(unit.iter().copied().cycle().take(600).collect());
        texts.push(vec![3; 200]);
        texts.push(vec![0; 97]);
        // Near-repeats that first differ beyond one key, and a text whose tail
        // repeats its head so short suffixes share prefixes with keyed ones.
        let mut near = unit.iter().copied().cycle().take(500).collect::<Vec<u8>>();
        for position in [77usize, 201, 340, 499] {
            near[position] = (near[position] + 1) & 3;
        }
        texts.push(near);
        let mut tail = (0..300).map(|_| (next() & 3) as u8).collect::<Vec<u8>>();
        let head = tail[..45].to_vec();
        tail.extend_from_slice(&head);
        texts.push(tail);
        // Long enough for many whole words in the word-wise candidate scan,
        // with a repeated stretch so bookend keys recur.
        let mut long = (0..6_000).map(|_| (next() & 3) as u8).collect::<Vec<u8>>();
        let stretch = long[100..900].to_vec();
        long.extend_from_slice(&stretch);
        long.extend((0..37).map(|_| (next() & 3) as u8));
        texts.push(long);

        for text in &texts {
            let packed = PackedDnaString::from_bases(text).unwrap();
            assert!(packed.is_two_bit() && !text.as_slice().is_two_bit());
            for period in [4u32, 64, 1024] {
                for bucket_size in [2u64, 9, 41, 258] {
                    let options = BlockwiseMembershipOptions {
                        format: IndexFormat::Small,
                        bucket_size,
                        period,
                        seed: 0,
                    };
                    assert_eq!(
                        plan_blockwise_memberships(&packed, options),
                        plan_blockwise_memberships(text.as_slice(), options),
                        "len={} period={period} bucket={bucket_size}",
                        text.len()
                    );
                }
            }
        }
    }

    #[test]
    fn public_block_sort_preserves_validation_order_and_empty_slice_checks() {
        let text = [0, 1, 2, 3, 0, 1, 2, 3];
        let ranks = build_difference_cover_ranks(
            &text,
            DifferenceCoverOptions {
                format: IndexFormat::Small,
                period: 4,
            },
        )
        .unwrap();
        assert_eq!(
            sort_suffixes_with_difference_cover(&[4; 7], &ranks, &mut [u64::MAX]),
            Err(SuffixArrayBuildError::DifferenceCoverTextMismatch)
        );
        assert_eq!(
            sort_suffixes_with_difference_cover(&[4; 7], &ranks, &mut []),
            Err(SuffixArrayBuildError::DifferenceCoverTextMismatch)
        );
        assert_eq!(
            sort_suffixes_with_difference_cover(&[4; 8], &ranks, &mut [u64::MAX]),
            Err(SuffixArrayBuildError::InvalidBase)
        );
        assert_eq!(
            sort_suffixes_with_difference_cover(&[4; 8], &ranks, &mut []),
            Err(SuffixArrayBuildError::InvalidBase)
        );
        for offset in [text.len() as u64, u64::MAX] {
            assert_eq!(
                sort_suffixes_with_difference_cover(&text, &ranks, &mut [offset]),
                Err(SuffixArrayBuildError::InvalidSuffixOffset)
            );
        }
        assert_eq!(
            sort_suffixes_with_difference_cover(&text, &ranks, &mut []),
            Ok(())
        );
    }

    #[test]
    fn packed_block_sort_keeps_length_and_suffix_bounds_checks() {
        let packed = PackedDnaString::from_bases(&[0, 1, 2, 3, 0, 1, 2, 3]).unwrap();
        let shorter = PackedDnaString::from_bases(&[0, 1, 2, 3, 0, 1, 2]).unwrap();
        for format in [IndexFormat::Small, IndexFormat::Large] {
            let ranks =
                build_difference_cover_ranks(&packed, DifferenceCoverOptions { format, period: 4 })
                    .unwrap();
            for mut suffixes in [vec![u64::MAX], Vec::new()] {
                assert_eq!(
                    sort_block_suffixes(
                        &shorter,
                        &ranks,
                        &mut suffixes,
                        BlockTextValidation::PackedInvariant,
                    ),
                    Err(SuffixArrayBuildError::DifferenceCoverTextMismatch)
                );
            }
            for offset in [packed.len() as u64, u64::MAX] {
                assert_eq!(
                    sort_block_suffixes(
                        &packed,
                        &ranks,
                        &mut [offset],
                        BlockTextValidation::PackedInvariant,
                    ),
                    Err(SuffixArrayBuildError::InvalidSuffixOffset)
                );
            }
            assert_eq!(
                sort_block_suffixes(
                    &packed,
                    &ranks,
                    &mut [],
                    BlockTextValidation::PackedInvariant,
                ),
                Ok(())
            );
        }
    }

    #[test]
    fn public_block_iterators_revalidate_mutated_text_and_join_failed_workers() {
        use std::sync::atomic::{AtomicU8, Ordering};

        #[derive(Debug)]
        struct MutableText(Vec<AtomicU8>);
        impl DnaText for MutableText {
            fn len(&self) -> usize {
                self.0.len()
            }

            fn base(&self, offset: usize) -> u8 {
                self.0[offset].load(Ordering::Relaxed)
            }
        }

        let dir = TestDir::new();
        for format in [IndexFormat::Small, IndexFormat::Large] {
            let text = Arc::new(MutableText(
                [0, 1, 2, 3, 0, 1, 2, 3]
                    .into_iter()
                    .map(AtomicU8::new)
                    .collect(),
            ));
            let options = BlockwiseMembershipOptions {
                format,
                // A single bucket reaches sorting without reading bases during membership.
                bucket_size: text.len() as u64 + 1,
                period: 4,
                seed: 0,
            };
            {
                let mut suffix_array =
                    KarkkainenBlockwiseSuffixArray::new(text.as_ref(), options).unwrap();
                assert!(suffix_array.sample_suffixes().is_empty());
                text.0[3].store(4, Ordering::Relaxed);
                assert_eq!(
                    suffix_array.next_suffix(),
                    Err(SuffixArrayBuildError::InvalidBase)
                );
            }
            for thread_count in [2, 8] {
                text.0[3].store(3, Ordering::Relaxed);
                let shared_text: Arc<dyn DnaText> = text.clone();
                let base_filename = dir.path.join(format!("mutated_{format:?}_{thread_count}"));
                let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new_with_text(
                    shared_text,
                    options,
                    thread_count,
                    &base_filename,
                )
                .unwrap();
                assert!(!suffix_array.workers_launched());
                assert!(suffix_array.sample_plan.sample_suffixes.is_empty());
                text.0[3].store(4, Ordering::Relaxed);
                assert_eq!(
                    suffix_array.next_suffix(),
                    Err(SuffixArrayBuildError::InvalidBase)
                );
                assert_eq!(
                    suffix_array.cancel_and_finish(),
                    Err(SuffixArrayBuildError::InvalidBase)
                );
                assert!(suffix_array.workers.is_empty());
                assert!(suffix_array.shared.0.lock().unwrap().cancelled);
                assert_eq!(threaded_file_bitmap(&base_filename, 1), "0");
            }
        }
    }

    #[test]
    fn threaded_finish_prioritizes_late_fatal_error_and_joins_every_worker() {
        let dir = TestDir::new();
        for fatal in [
            SuffixArrayBuildError::ThreadedBlockIo,
            SuffixArrayBuildError::AllocationOverflow,
        ] {
            let mut sa = ThreadedKarkkainenBlockwiseSuffixArray::new(
                &[0, 1, 2, 3, 0, 1],
                BlockwiseMembershipOptions {
                    format: IndexFormat::Small,
                    bucket_size: 3,
                    period: 4,
                    seed: 0,
                },
                2,
                dir.path.join("late"),
            )
            .unwrap();
            sa.launched = true;
            {
                let mut state = sa.shared.0.lock().unwrap();
                state.worker_error = Some(SuffixArrayBuildError::AllocationFailed);
                state.cancelled = true;
            }
            let shared = Arc::clone(&sa.shared);
            let (send, receive) = std::sync::mpsc::channel();
            sa.workers.push(thread::spawn(move || {
                receive.recv().unwrap();
                let mut state = shared.0.lock().unwrap();
                record_worker_error(&mut state.worker_error, fatal);
                shared.1.notify_all();
            }));
            assert_eq!(
                sa.next_suffix(),
                Err(SuffixArrayBuildError::AllocationFailed)
            );
            send.send(()).unwrap();
            assert_eq!(sa.cancel_and_finish(), Err(fatal));
            assert!(sa.workers.is_empty());
            assert_eq!(sa.finish(), Err(fatal));
        }
    }

    #[test]
    fn threaded_worker_panic_wakes_consumer_and_cancels_remaining_work() {
        #[derive(Debug)]
        struct PanickingText(Vec<u8>);
        impl DnaText for PanickingText {
            fn len(&self) -> usize {
                self.0.len()
            }
            fn base(&self, offset: usize) -> u8 {
                if thread::current()
                    .name()
                    .is_some_and(|name| name.starts_with("hisat2-sa-block-"))
                {
                    panic!("injected SA worker panic");
                }
                self.0[offset]
            }
        }
        let dir = TestDir::new();
        let text: Arc<dyn DnaText> = Arc::new(PanickingText(vec![0, 1, 2, 3, 0, 1, 2, 3]));
        let mut sa = ThreadedKarkkainenBlockwiseSuffixArray::new_with_text(
            text,
            BlockwiseMembershipOptions {
                format: IndexFormat::Small,
                bucket_size: 3,
                period: 4,
                seed: 0,
            },
            2,
            dir.path.join("panic"),
        )
        .unwrap();
        assert_eq!(
            sa.next_suffix(),
            Err(SuffixArrayBuildError::ThreadedBlockWorkerFailed)
        );
        assert_eq!(
            sa.cancel_and_finish(),
            Err(SuffixArrayBuildError::ThreadedBlockWorkerFailed)
        );
        assert!(sa.workers.is_empty());
        assert!(sa.shared.0.lock().unwrap().cancelled);
    }

    #[test]
    fn capacity_overflow_is_not_a_retryable_allocation_failure() {
        let mut values = Vec::<u64>::new();
        assert_eq!(
            try_reserve_vec(&mut values, usize::MAX),
            Err(SuffixArrayBuildError::AllocationOverflow)
        );
        let options = BlockwiseAllocationPolicyOptions {
            format: IndexFormat::Large,
            joined_length: 1024,
            thread_count: 2,
            bmax: Some(1u64 << 62),
            bmax_sqrt_multiplier: None,
            bmax_divisor: None,
            dcv: 1024,
            ftab_length: 17,
            side_size: 64,
            automatic_memory: true,
            packed: true,
        };
        let mut count = 0;
        let result = run_blockwise_allocation_policy(options, |attempt| {
            count += 1;
            probe_blockwise_allocations(attempt, options, &LinearBuildHooks::default())?;
            Ok(true)
        });
        assert_eq!(result, Err(SuffixArrayBuildError::AllocationOverflow));
        assert_eq!(count, 1);
    }

    #[test]
    fn small_index_probe_checks_full_difference_cover_byte_count() {
        let options = BlockwiseAllocationPolicyOptions {
            format: IndexFormat::Small,
            joined_length: 3_709_658_392,
            thread_count: 8,
            bmax: None,
            bmax_sqrt_multiplier: None,
            bmax_divisor: Some(4),
            dcv: 1024,
            ftab_length: (1 << 20) + 1,
            side_size: 64,
            automatic_memory: true,
            packed: true,
        };
        let plan = plan_blockwise_allocation_policy(options, 0).unwrap();
        let attempt = &plan.attempts[0];
        assert_eq!(attempt.difference_cover_outer_bytes, Some(921_739_424));
        let (outer_bytes, _, _, _) = checked_blockwise_probe_sizes(attempt, options).unwrap();
        assert_eq!(outer_bytes, 5_216_706_720);
    }

    #[test]
    fn vsort_panic_cancels_unclaimed_jobs() {
        #[derive(Debug)]
        struct PanicText;
        impl DnaText for PanicText {
            fn len(&self) -> usize {
                8
            }
            fn base(&self, _: usize) -> u8 {
                panic!("injected V-sort panic");
            }
        }
        let mut suffixes = [2, 1, 0, 5, 4, 3];
        let mut order = [2, 1, 0, 5, 4, 3];
        let jobs = Mutex::new(
            suffixes
                .chunks_mut(3)
                .zip(order.chunks_mut(3))
                .collect::<VecDeque<_>>(),
        );
        let cancelled = AtomicBool::new(false);
        assert_eq!(
            run_vsort_jobs(&PanicText, &jobs, &cancelled, 0, 4),
            Err(SuffixArrayBuildError::ParallelVSortWorkerFailed)
        );
        assert!(cancelled.load(Ordering::Relaxed));
        assert_eq!(jobs.lock().unwrap().len(), 1);
        // A surviving producer must leave the next job untouched.
        run_vsort_jobs(&[0, 1, 2, 3, 0, 1, 2, 3], &jobs, &cancelled, 0, 4).unwrap();
        assert_eq!(jobs.lock().unwrap().len(), 1);
    }

    #[test]
    fn blockwise_allocation_policy_matches_pristine_retry_and_simulation_state() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_allocation_policy_oracle.cpp");
        let small_oracle =
            compile_blockwise_allocation_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_allocation_oracle(&dir.path, &origin, &oracle_source, true);
        let cases = [
            (
                257u64,
                1usize,
                None,
                None,
                Some(4u64),
                1024u32,
                0usize,
                true,
                false,
                true,
            ),
            (257, 4, None, None, Some(4), 64, 1, true, false, true),
            (4103, 2, Some(400), None, None, 64, 5, true, false, true),
            (4103, 7, Some(10_000), None, None, 64, 12, true, false, true),
            (257, 3, Some(100), None, None, 8192, 1, true, false, true),
            (257, 2, Some(41), None, None, 1024, 100, true, false, true),
            (257, 2, Some(41), None, None, 1024, 100, true, true, true),
            (257, 2, Some(100), None, None, 1024, 1, false, false, true),
            (257, 2, None, Some(2), None, 1024, 0, true, false, false),
            (4103, 1, None, None, None, 1024, 0, true, false, true),
            (257, 2, Some(100), None, None, 0, 1, true, false, true),
            (
                257,
                2,
                Some(400),
                Some(3),
                Some(9),
                64,
                0,
                true,
                false,
                true,
            ),
            (257, 2, None, Some(3), Some(9), 64, 0, true, false, false),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for &(
                joined_length,
                thread_count,
                bmax,
                bmax_sqrt_multiplier,
                bmax_divisor,
                dcv,
                failed_attempts,
                automatic_memory,
                packed,
                call_simulators,
            ) in &cases
            {
                let output = Command::new(oracle)
                    .arg(joined_length.to_string())
                    .arg(thread_count.to_string())
                    .arg(optional_oracle_word(bmax))
                    .arg(optional_oracle_word(bmax_sqrt_multiplier))
                    .arg(optional_oracle_word(bmax_divisor))
                    .arg("1048577")
                    .arg("64")
                    .arg(dcv.to_string())
                    .arg(failed_attempts.to_string())
                    .arg(u8::from(automatic_memory).to_string())
                    .arg(u8::from(packed).to_string())
                    .arg(u8::from(call_simulators).to_string())
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "pristine blockwise allocation oracle failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let actual = plan_blockwise_allocation_policy(
                    BlockwiseAllocationPolicyOptions {
                        format,
                        joined_length,
                        thread_count,
                        bmax,
                        bmax_sqrt_multiplier,
                        bmax_divisor,
                        dcv,
                        ftab_length: 1_048_577,
                        side_size: 64,
                        automatic_memory,
                        packed,
                    },
                    failed_attempts,
                )
                .unwrap();
                assert_eq!(
                    format_allocation_plan(&actual),
                    std::str::from_utf8(&output.stdout).unwrap(),
                    "{format:?} len={joined_length} threads={thread_count} bmax={bmax:?} sqrt={bmax_sqrt_multiplier:?} div={bmax_divisor:?} dcv={dcv} failures={failed_attempts} auto={automatic_memory} packed={packed}"
                );
            }
        }
    }

    fn optional_oracle_word(value: Option<u64>) -> String {
        value
            .map(|value| value.to_string())
            .unwrap_or_else(|| "x".to_owned())
    }

    fn format_allocation_plan(plan: &BlockwiseAllocationPlan) -> String {
        let mut output = format!("resolved={}\n", plan.resolved_bmax);
        for attempt in &plan.attempts {
            output.push_str(&format!(
                "attempt{}={}:{}:{}:{}:{}:{}:{}:{}:{}:{}\n",
                attempt.ordinal,
                attempt.bmax,
                attempt.dcv,
                u8::from(attempt.rewind_outputs),
                attempt
                    .difference_cover_outer_bytes
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "none".to_owned()),
                attempt
                    .difference_cover_probe_bytes
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "none".to_owned()),
                attempt.blockwise_outer_bytes,
                attempt.blockwise_probe_bytes,
                attempt.ftab_bytes,
                attempt.side_bytes,
                attempt.caution_bytes,
            ));
        }
        let terminal = match plan.terminal {
            BlockwiseAllocationTerminal::Success => "success",
            BlockwiseAllocationTerminal::FatalAllocation => "fatal_allocation",
            BlockwiseAllocationTerminal::AutoPackedSwitchWithoutRetry => {
                "auto_packed_switch_no_retry"
            }
            BlockwiseAllocationTerminal::PackedMemoryExhausted => "packed_exhausted",
        };
        output.push_str(&format!("terminal={terminal}\n"));
        output
    }

    #[test]
    fn sample_plans_match_pristine_cpp_for_width_bucket_and_seed() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_samples_oracle.cpp");
        let small_oracle = compile_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle = compile_oracle(&dir.path, &origin, &oracle_source, true);
        let text = (0..257usize)
            .map(|index| ((index.wrapping_mul(index + 5) + index / 11) & 3) as u8)
            .collect::<Vec<_>>();
        let encoded = text
            .iter()
            .map(|base| char::from(b'0' + *base))
            .collect::<String>();

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for bucket_size in [2u64, 9, 41, 258] {
                for seed in [0u32, 17] {
                    let plan = plan_blockwise_samples(
                        &text,
                        BlockwiseSampleOptions {
                            format,
                            bucket_size,
                            seed,
                        },
                    )
                    .unwrap();
                    let output = Command::new(oracle)
                        .arg(&encoded)
                        .arg(bucket_size.to_string())
                        .arg(seed.to_string())
                        .output()
                        .unwrap();
                    assert!(
                        output.status.success(),
                        "pristine sample oracle failed: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let expected = parse_samples(&output.stdout);
                    assert_eq!(
                        plan.sample_suffixes, expected,
                        "{format:?} bucket={bucket_size} seed={seed}"
                    );
                    assert_eq!(plan.block_sizes.iter().sum::<u64>(), text.len() as u64 + 1);
                }
            }
        }
    }

    #[test]
    fn difference_cover_layout_matches_pristine_cpp_for_width_period_and_length() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/difference_cover_layout_oracle.cpp");
        let small_oracle =
            compile_difference_cover_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_difference_cover_oracle(&dir.path, &origin, &oracle_source, true);

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 8, 16, 32, 64, 128, 1024, 4096] {
                for text_len in [0u64, 1, 17, 257, 4103] {
                    let actual = plan_difference_cover_layout(
                        text_len,
                        DifferenceCoverOptions { format, period },
                    )
                    .unwrap();
                    let output = Command::new(oracle)
                        .arg(text_len.to_string())
                        .arg(period.to_string())
                        .output()
                        .unwrap();
                    assert!(
                        output.status.success(),
                        "pristine difference-cover oracle failed: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let expected = parse_difference_cover_layout(&output.stdout);
                    assert_eq!(
                        actual.cover, expected.cover,
                        "{format:?} period={period} text_len={text_len} cover"
                    );
                    assert_eq!(
                        actual.delta_map, expected.delta_map,
                        "{format:?} period={period} text_len={text_len} delta"
                    );
                    assert_eq!(
                        actual.section_offsets, expected.section_offsets,
                        "{format:?} period={period} text_len={text_len} sections"
                    );
                    assert_eq!(
                        actual.sample_offsets, expected.sample_offsets,
                        "{format:?} period={period} text_len={text_len} samples"
                    );
                }
            }
        }
    }

    #[test]
    fn difference_cover_layout_rejects_unsupported_periods_and_small_width_overflow() {
        let allocation_options = BlockwiseAllocationPolicyOptions {
            format: IndexFormat::Small,
            joined_length: 17,
            thread_count: 1,
            bmax: None,
            bmax_sqrt_multiplier: None,
            bmax_divisor: Some(4),
            dcv: 1024,
            ftab_length: 1025,
            side_size: 64,
            automatic_memory: true,
            packed: false,
        };
        assert_eq!(
            plan_blockwise_allocation_policy(
                BlockwiseAllocationPolicyOptions {
                    joined_length: 0,
                    ..allocation_options
                },
                0,
            ),
            Err(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy)
        );
        assert_eq!(
            plan_blockwise_allocation_policy(
                BlockwiseAllocationPolicyOptions {
                    thread_count: 0,
                    ..allocation_options
                },
                0,
            ),
            Err(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy)
        );
        assert_eq!(
            plan_blockwise_allocation_policy(
                BlockwiseAllocationPolicyOptions {
                    bmax: Some(0),
                    ..allocation_options
                },
                0,
            ),
            Err(SuffixArrayBuildError::InvalidBlockwiseAllocationPolicy)
        );
        for period in [0u32, 3, 6, 8192] {
            assert_eq!(
                plan_difference_cover_layout(
                    17,
                    DifferenceCoverOptions {
                        format: IndexFormat::Small,
                        period,
                    },
                ),
                Err(SuffixArrayBuildError::InvalidDifferenceCoverPeriod)
            );
        }
        assert_eq!(
            plan_difference_cover_layout(
                u64::from(u32::MAX) + 1,
                DifferenceCoverOptions {
                    format: IndexFormat::Small,
                    period: 1024,
                },
            ),
            Err(SuffixArrayBuildError::IndexWordOverflow)
        );
        assert_eq!(
            build_difference_cover_ranks(
                &[],
                DifferenceCoverOptions {
                    format: IndexFormat::Small,
                    period: 1024,
                },
            ),
            Err(SuffixArrayBuildError::EmptyText)
        );
        assert_eq!(
            build_difference_cover_ranks_with_threads(
                &[0],
                DifferenceCoverOptions {
                    format: IndexFormat::Small,
                    period: 4,
                },
                0,
            ),
            Err(SuffixArrayBuildError::InvalidThreadCount)
        );
        assert_eq!(
            plan_parallel_difference_cover_vsort(
                &[0],
                DifferenceCoverOptions {
                    format: IndexFormat::Small,
                    period: 4,
                },
                1,
            ),
            Err(SuffixArrayBuildError::InvalidThreadCount)
        );
        assert_eq!(
            plan_blockwise_samples_with_threads(
                &[0],
                BlockwiseSampleOptions {
                    format: IndexFormat::Small,
                    bucket_size: 2,
                    seed: 0,
                },
                0,
            ),
            Err(SuffixArrayBuildError::InvalidThreadCount)
        );
        assert!(matches!(
            ThreadedKarkkainenBlockwiseSuffixArray::new(
                &[0],
                BlockwiseMembershipOptions {
                    format: IndexFormat::Small,
                    bucket_size: 2,
                    period: 4,
                    seed: 0,
                },
                1,
                "unused",
            ),
            Err(SuffixArrayBuildError::InvalidThreadCount)
        ));
    }

    #[test]
    fn difference_cover_ranks_and_ties_match_pristine_cpp() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/difference_cover_rank_oracle.cpp");
        let small_oracle =
            compile_difference_cover_rank_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_difference_cover_rank_oracle(&dir.path, &origin, &oracle_source, true);
        let texts = [
            vec![0],
            (0..17usize)
                .map(|index| ((index * 3 + index / 5) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..257usize)
                .map(|index| ((index.wrapping_mul(index + 5) + index / 11) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..129usize)
                .map(|index| ((index + index / 17) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 8, 16, 32, 64, 128, 1024, 4096] {
                for text in &texts {
                    let encoded = text
                        .iter()
                        .map(|base| char::from(b'0' + *base))
                        .collect::<String>();
                    let output = Command::new(oracle)
                        .arg(&encoded)
                        .arg(period.to_string())
                        .output()
                        .unwrap();
                    assert!(
                        output.status.success(),
                        "pristine difference-cover rank oracle failed: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let expected = parse_difference_cover_rank_state(&output.stdout);
                    let options = DifferenceCoverOptions { format, period };
                    let layout = plan_difference_cover_layout(text.len() as u64, options).unwrap();
                    let mut v_sorted = layout.sample_offsets.clone();
                    let mut v_order = (0..v_sorted.len() as u64).collect::<Vec<_>>();
                    multikey_vsort(text, &mut v_sorted, &mut v_order, period).unwrap();
                    assert_eq!(
                        v_sorted,
                        expected.v_sorted,
                        "{format:?} period={period} len={} V-sort suffixes",
                        text.len()
                    );
                    assert_eq!(
                        v_order,
                        expected.v_order,
                        "{format:?} period={period} len={} V-sort order",
                        text.len()
                    );

                    let ranks = build_difference_cover_ranks(text, options).unwrap();
                    assert_eq!(
                        ranks.inverse_suffix_array,
                        expected.inverse_suffix_array,
                        "{format:?} period={period} len={} ISA prime",
                        text.len()
                    );
                    for &(offset, expected_rank) in &expected.ranks {
                        assert!(ranks.is_covered(offset));
                        assert_eq!(ranks.rank(offset).unwrap(), expected_rank);
                    }
                    for &(left, right, expected_offset, expected_comparison) in &expected.ties {
                        let actual_offset =
                            ranks.tie_break_offset(text, left, right).unwrap().unwrap();
                        assert_eq!(actual_offset, expected_offset);
                        assert_eq!(
                            ranks
                                .break_tie(
                                    left + u64::from(actual_offset),
                                    right + u64::from(actual_offset),
                                )
                                .unwrap(),
                            expected_comparison
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_difference_cover_vsort_matches_pristine_partitions_and_ranks() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/difference_cover_parallel_rank_oracle.cpp");
        let small_oracle =
            compile_parallel_difference_cover_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_parallel_difference_cover_oracle(&dir.path, &origin, &oracle_source, true);
        let texts = [
            (0..17usize)
                .map(|index| ((index * 3 + index / 5) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..257usize)
                .map(|index| ((index.wrapping_mul(index + 5) + index / 11) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 64, 1024] {
                for thread_count in [2usize, 3, 4, 7] {
                    for text in &texts {
                        let encoded = text
                            .iter()
                            .map(|base| char::from(b'0' + *base))
                            .collect::<String>();
                        let output = Command::new(oracle)
                            .arg(&encoded)
                            .arg(period.to_string())
                            .arg(thread_count.to_string())
                            .output()
                            .unwrap();
                        assert!(
                            output.status.success(),
                            "pristine parallel V-sort oracle failed: {}",
                            String::from_utf8_lossy(&output.stderr)
                        );
                        let expected = parse_parallel_vsort_state(&output.stdout);
                        let options = DifferenceCoverOptions { format, period };
                        let actual =
                            plan_parallel_difference_cover_vsort(text, options, thread_count)
                                .unwrap();
                        assert_eq!(actual.query_depth, expected.query_depth);
                        assert_eq!(actual.boundaries, expected.boundaries);
                        assert_eq!(
                            actual.partially_sorted_samples,
                            expected.partially_sorted_samples
                        );
                        assert_eq!(
                            actual.partially_sorted_order,
                            expected.partially_sorted_order
                        );
                        assert_eq!(actual.sorted_samples, expected.sorted_samples);
                        assert_eq!(actual.sorted_order, expected.sorted_order);
                        let ranks =
                            build_difference_cover_ranks_with_threads(text, options, thread_count)
                                .unwrap();
                        assert_eq!(
                            ranks.inverse_suffix_array,
                            expected.inverse_suffix_array,
                            "{format:?} period={period} threads={thread_count} len={}",
                            text.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn blockwise_memberships_match_pristine_streaming_suffix_cmp() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_membership_oracle.cpp");
        let small_oracle =
            compile_blockwise_membership_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_membership_oracle(&dir.path, &origin, &oracle_source, true);
        let texts = [
            (0..257usize)
                .map(|index| ((index.wrapping_mul(index + 5) + index / 11) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..129usize)
                .map(|index| ((index + index / 17) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 64, 1024] {
                for bucket_size in [2u64, 9, 41, 258] {
                    for text in &texts {
                        let encoded = text
                            .iter()
                            .map(|base| char::from(b'0' + *base))
                            .collect::<String>();
                        let output = Command::new(oracle)
                            .arg(&encoded)
                            .arg(bucket_size.to_string())
                            .arg(period.to_string())
                            .arg("0")
                            .output()
                            .unwrap();
                        assert!(
                            output.status.success(),
                            "pristine block-membership oracle failed: {}",
                            String::from_utf8_lossy(&output.stderr)
                        );
                        let expected = parse_blockwise_memberships(&output.stdout);
                        let actual = plan_blockwise_memberships(
                            text,
                            BlockwiseMembershipOptions {
                                format,
                                bucket_size,
                                period,
                                seed: 0,
                            },
                        )
                        .unwrap();
                        assert_eq!(actual.sample_suffixes, expected.sample_suffixes);
                        assert_eq!(actual.blocks.len(), expected.blocks.len());
                        for (index, (actual_block, expected_block)) in
                            actual.blocks.iter().zip(&expected.blocks).enumerate()
                        {
                            assert_eq!(
                                actual_block.unsorted_suffixes,
                                expected_block.unsorted_suffixes,
                                "{format:?} period={period} bucket={bucket_size} len={} block={index}",
                                text.len()
                            );
                            assert_eq!(
                                actual_block.terminal_suffix,
                                expected_block.terminal_suffix
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn blockwise_sorted_stream_matches_pristine_next_suffix() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_sorted_stream_oracle.cpp");
        let small_oracle =
            compile_blockwise_sorted_stream_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_sorted_stream_oracle(&dir.path, &origin, &oracle_source, true);
        let texts = [
            (0..257usize)
                .map(|index| ((index.wrapping_mul(index + 5) + index / 11) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..129usize)
                .map(|index| ((index + index / 17) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 64, 1024] {
                for bucket_size in [2u64, 9, 41, 258] {
                    for text in &texts {
                        let encoded = text
                            .iter()
                            .map(|base| char::from(b'0' + *base))
                            .collect::<String>();
                        let output = Command::new(oracle)
                            .arg(&encoded)
                            .arg(bucket_size.to_string())
                            .arg(period.to_string())
                            .arg("0")
                            .output()
                            .unwrap();
                        assert!(
                            output.status.success(),
                            "pristine sorted-stream oracle failed: {}",
                            String::from_utf8_lossy(&output.stderr)
                        );
                        let stdout = std::str::from_utf8(&output.stdout).unwrap();
                        let expected = parse_named_values::<u64>(stdout.trim(), "suffixes");
                        let options = BlockwiseMembershipOptions {
                            format,
                            bucket_size,
                            period,
                            seed: 0,
                        };
                        let mut suffix_array =
                            KarkkainenBlockwiseSuffixArray::new(text, options).unwrap();
                        let mut actual = Vec::new();
                        actual.try_reserve_exact(text.len() + 1).unwrap();
                        loop {
                            match suffix_array.next_suffix() {
                                Ok(suffix) => actual.push(suffix),
                                Err(SuffixArrayBuildError::SuffixArrayExhausted) => break,
                                Err(error) => panic!("blockwise iterator failed: {error}"),
                            }
                        }
                        assert_eq!(
                            actual,
                            expected,
                            "{format:?} period={period} bucket={bucket_size} len={}",
                            text.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn packed_dna_storage_and_blockwise_stream_match_pristine_s2b() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_packed_string_oracle.cpp");
        let small_oracle =
            compile_blockwise_packed_string_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_packed_string_oracle(&dir.path, &origin, &oracle_source, true);
        let mut random_seed = 0x9e37_79b9u32;
        let random_text = (0..257)
            .map(|_| {
                random_seed ^= random_seed << 13;
                random_seed ^= random_seed >> 17;
                random_seed ^= random_seed << 5;
                (random_seed & 3) as u8
            })
            .collect::<Vec<_>>();
        let texts = [
            (0..257usize)
                .map(|index| ((index.wrapping_mul(index + 5) + index / 11) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..129usize)
                .map(|index| ((index + index / 17) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
            random_text,
            vec![0; 65],
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 64, 1024] {
                for bucket_size in [9u64, 41, 258] {
                    for (text_index, text) in texts.iter().enumerate() {
                        let encoded = text
                            .iter()
                            .map(|base| char::from(b'0' + *base))
                            .collect::<String>();
                        let output = Command::new(oracle)
                            .arg(&encoded)
                            .arg(bucket_size.to_string())
                            .arg(period.to_string())
                            .arg("0")
                            .output()
                            .unwrap();
                        assert!(
                            output.status.success(),
                            "pristine packed-string oracle failed: {}",
                            String::from_utf8_lossy(&output.stderr)
                        );
                        let stdout = std::str::from_utf8(&output.stdout).unwrap();
                        let mut lines = stdout.lines();
                        let expected_len =
                            parse_named_values::<usize>(lines.next().unwrap(), "length");
                        let expected_words =
                            parse_named_values::<u32>(lines.next().unwrap(), "words");
                        let expected_bases =
                            parse_named_values::<u8>(lines.next().unwrap(), "bases");
                        let expected_suffixes =
                            parse_named_values::<u64>(lines.next().unwrap(), "suffixes");
                        assert!(lines.next().is_none());

                        let packed = PackedDnaString::from_bases(text).unwrap();
                        assert_eq!(expected_len, vec![packed.len()]);
                        assert_eq!(packed.words(), expected_words);
                        assert_eq!(packed.storage_bytes(), expected_words.len() * 4);
                        let actual_bases = (0..packed.len())
                            .map(|index| packed.base(index))
                            .collect::<Vec<_>>();
                        assert_eq!(actual_bases, expected_bases);

                        let options = BlockwiseMembershipOptions {
                            format,
                            bucket_size,
                            period,
                            seed: 0,
                        };
                        for (entry, mut suffix_array) in [
                            (
                                "public",
                                KarkkainenBlockwiseSuffixArray::new(&packed, options).unwrap(),
                            ),
                            (
                                "packed",
                                KarkkainenBlockwiseSuffixArray::new_packed_with_hooks(
                                    &packed,
                                    options,
                                    &LinearBuildHooks::default(),
                                )
                                .unwrap(),
                            ),
                        ] {
                            let mut actual_suffixes = Vec::new();
                            loop {
                                match suffix_array.next_suffix() {
                                    Ok(suffix) => actual_suffixes.push(suffix),
                                    Err(SuffixArrayBuildError::SuffixArrayExhausted) => break,
                                    Err(error) => panic!("{entry} packed iterator failed: {error}"),
                                }
                            }
                            assert_eq!(
                                actual_suffixes, expected_suffixes,
                                "{entry} {format:?} period={period} bucket={bucket_size} text={text_index}",
                            );
                        }
                        let packed = Arc::new(packed);
                        for thread_count in [2, 8] {
                            let base_filename = dir.path.join(format!(
                                "packed_{format:?}_{period}_{bucket_size}_{text_index}_{thread_count}"
                            ));
                            let mut suffix_array =
                                ThreadedKarkkainenBlockwiseSuffixArray::new_packed_with_hooks(
                                    Arc::clone(&packed),
                                    options,
                                    thread_count,
                                    &base_filename,
                                    LinearBuildHooks::default(),
                                )
                                .unwrap();
                            let block_count = suffix_array.sample_plan.block_sizes.len();
                            let mut actual_suffixes = Vec::new();
                            loop {
                                match suffix_array.next_suffix() {
                                    Ok(suffix) => actual_suffixes.push(suffix),
                                    Err(SuffixArrayBuildError::SuffixArrayExhausted) => break,
                                    Err(error) => {
                                        panic!("packed threaded iterator failed: {error}")
                                    }
                                }
                            }
                            suffix_array.finish().unwrap();
                            assert!(suffix_array.workers.is_empty());
                            assert_eq!(
                                threaded_file_bitmap(&base_filename, block_count),
                                "0".repeat(block_count)
                            );
                            assert_eq!(
                                actual_suffixes, expected_suffixes,
                                "packed {format:?} period={period} bucket={bucket_size} text={text_index} threads={thread_count}",
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn blockwise_iterator_lifecycle_matches_pristine_cursor_state() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_iterator_lifecycle_oracle.cpp");
        let small_oracle =
            compile_blockwise_iterator_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_iterator_oracle(&dir.path, &origin, &oracle_source, true);
        let texts = [
            (0..129usize)
                .map(|index| ((index + index / 17) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 64, 1024] {
                for text in &texts {
                    let encoded = text
                        .iter()
                        .map(|base| char::from(b'0' + *base))
                        .collect::<String>();
                    let output = Command::new(oracle)
                        .arg(&encoded)
                        .arg("9")
                        .arg(period.to_string())
                        .arg("0")
                        .output()
                        .unwrap();
                    assert!(
                        output.status.success(),
                        "pristine iterator oracle failed: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let expected = std::str::from_utf8(&output.stdout).unwrap();
                    let mut suffix_array = KarkkainenBlockwiseSuffixArray::new(
                        text,
                        BlockwiseMembershipOptions {
                            format,
                            bucket_size: 9,
                            period,
                            seed: 0,
                        },
                    )
                    .unwrap();
                    let mut actual = String::new();
                    append_iterator_state(&mut actual, "initial", &suffix_array);
                    actual.push_str(&format!(
                        "has1={}\n",
                        u8::from(suffix_array.has_more_suffixes().unwrap())
                    ));
                    append_iterator_state(&mut actual, "after_has1", &suffix_array);
                    actual.push_str(&format!(
                        "has2={}\n",
                        u8::from(suffix_array.has_more_suffixes().unwrap())
                    ));
                    append_iterator_state(&mut actual, "after_has2", &suffix_array);
                    actual.push_str(&format!("next1={}\n", suffix_array.next_suffix().unwrap()));
                    append_iterator_state(&mut actual, "after_next1", &suffix_array);
                    actual.push_str(&format!("next2={}\n", suffix_array.next_suffix().unwrap()));
                    append_iterator_state(&mut actual, "after_next2", &suffix_array);

                    while suffix_array.iterator_bucket_position().unwrap()
                        < suffix_array.current_bucket().len()
                    {
                        suffix_array.next_suffix().unwrap();
                    }
                    append_iterator_state(&mut actual, "first_block_exhausted", &suffix_array);
                    actual.push_str(&format!(
                        "next_block_first={}\n",
                        suffix_array.next_suffix().unwrap()
                    ));
                    append_iterator_state(&mut actual, "after_next_block_first", &suffix_array);

                    suffix_array.reset_suffix_iterator();
                    append_iterator_state(&mut actual, "after_reset", &suffix_array);
                    actual.push_str(&format!(
                        "has_after_reset={}\n",
                        u8::from(suffix_array.has_more_suffixes().unwrap())
                    ));
                    append_iterator_state(&mut actual, "after_has_after_reset", &suffix_array);
                    actual.push_str(&format!(
                        "next_after_reset={}\n",
                        suffix_array.next_suffix().unwrap()
                    ));
                    append_iterator_state(&mut actual, "after_next_after_reset", &suffix_array);
                    assert_eq!(
                        actual,
                        expected,
                        "{format:?} period={period} len={}",
                        text.len()
                    );
                }
            }
        }
    }

    #[test]
    fn threaded_block_files_and_ordered_lifecycle_match_pristine_cpp() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_threaded_file_oracle.cpp");
        let small_oracle =
            compile_blockwise_threaded_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_threaded_oracle(&dir.path, &origin, &oracle_source, true);
        let texts = [
            (0..129usize)
                .map(|index| ((index + index / 17) & 3) as u8)
                .collect::<Vec<_>>(),
            (0..73usize)
                .map(|index| if index % 19 == 0 { 1 } else { 0 })
                .collect::<Vec<_>>(),
        ];

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            for period in [4u32, 64, 1024] {
                for bucket_size in [9u64, 41] {
                    for thread_count in [2usize, 3, 4] {
                        for (text_index, text) in texts.iter().enumerate() {
                            let encoded = text
                                .iter()
                                .map(|base| char::from(b'0' + *base))
                                .collect::<String>();
                            let case_name = format!(
                                "{:?}_{period}_{bucket_size}_{thread_count}_{text_index}",
                                format
                            );
                            let cpp_base = dir.path.join(format!("cpp_{case_name}"));
                            let rust_base = dir.path.join(format!("rust_{case_name}"));
                            let expected = Command::new(oracle)
                                .arg(&encoded)
                                .arg(bucket_size.to_string())
                                .arg(period.to_string())
                                .arg("0")
                                .arg(thread_count.to_string())
                                .arg(&cpp_base)
                                .output()
                                .unwrap();
                            assert!(
                                expected.status.success(),
                                "pristine threaded-block oracle failed: {}",
                                String::from_utf8_lossy(&expected.stderr)
                            );
                            let actual = observe_threaded_block_lifecycle(
                                text,
                                BlockwiseMembershipOptions {
                                    format,
                                    bucket_size,
                                    period,
                                    seed: 0,
                                },
                                thread_count,
                                &rust_base,
                            );
                            assert_eq!(
                                actual,
                                std::str::from_utf8(&expected.stdout).unwrap(),
                                "{format:?} period={period} bucket={bucket_size} threads={thread_count} len={}",
                                text.len()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn threaded_block_file_errors_match_pristine_boundaries_without_hanging() {
        let dir = TestDir::new();
        let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
        let oracle_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/oracle/blockwise_sa_threaded_error_oracle.cpp");
        let small_oracle =
            compile_blockwise_threaded_error_oracle(&dir.path, &origin, &oracle_source, false);
        let large_oracle =
            compile_blockwise_threaded_error_oracle(&dir.path, &origin, &oracle_source, true);
        let text = (0..73usize)
            .map(|index| if index % 19 == 0 { 1 } else { 0 })
            .collect::<Vec<_>>();
        let encoded = text
            .iter()
            .map(|base| char::from(b'0' + *base))
            .collect::<String>();

        for (format, oracle) in [
            (IndexFormat::Small, &small_oracle),
            (IndexFormat::Large, &large_oracle),
        ] {
            let cpp_base = dir.path.join(format!("cpp_read_error_{format:?}"));
            let rust_base = dir.path.join(format!("rust_read_error_{format:?}"));
            let expected = Command::new(oracle)
                .arg(&encoded)
                .arg("9")
                .arg("64")
                .arg("0")
                .arg("2")
                .arg(&cpp_base)
                .output()
                .unwrap();
            assert!(
                expected.status.success(),
                "pristine threaded read-error oracle failed: {}",
                String::from_utf8_lossy(&expected.stderr)
            );
            let actual = observe_threaded_read_error(&text, format, &rust_base);
            assert_eq!(actual, std::str::from_utf8(&expected.stdout).unwrap());

            let missing_parent = dir.path.join(format!("missing_{format:?}"));
            let missing_base = missing_parent.join("bucket");
            let cpp_write_error = Command::new(oracle)
                .arg(&encoded)
                .arg("9")
                .arg("64")
                .arg("0")
                .arg("2")
                .arg(&missing_base)
                .output()
                .unwrap();
            assert!(!cpp_write_error.status.success());
            assert!(
                String::from_utf8_lossy(&cpp_write_error.stderr)
                    .contains("Could not open file for writing a bucket")
            );

            let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new(
                &text,
                BlockwiseMembershipOptions {
                    format,
                    bucket_size: 9,
                    period: 64,
                    seed: 0,
                },
                2,
                &missing_base,
            )
            .unwrap();
            assert_eq!(
                suffix_array.next_suffix(),
                Err(SuffixArrayBuildError::ThreadedBlockIo)
            );
            assert_eq!(
                suffix_array.cancel_and_finish(),
                Err(SuffixArrayBuildError::ThreadedBlockIo)
            );
            let (path, source) = suffix_array.take_io_error().unwrap();
            assert_eq!(path.parent(), Some(missing_parent.as_path()));
            assert_eq!(source.kind(), io::ErrorKind::NotFound);
            assert!(suffix_array.workers.is_empty());
        }
    }

    fn observe_threaded_read_error(
        text: &[u8],
        format: IndexFormat,
        base_filename: &Path,
    ) -> String {
        let block_count;
        let mut output = String::new();
        {
            let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new(
                text,
                BlockwiseMembershipOptions {
                    format,
                    bucket_size: 9,
                    period: 64,
                    seed: 0,
                },
                2,
                base_filename,
            )
            .unwrap();
            suffix_array.launch_workers().unwrap();
            suffix_array.wait_for_all_blocks().unwrap();
            block_count = suffix_array.sample_plan.block_sizes.len();
            fs::remove_file(threaded_block_path(base_filename, 0)).unwrap();
            output.push_str(&format!(
                "read_error={}\n",
                u8::from(matches!(
                    suffix_array.next_suffix(),
                    Err(SuffixArrayBuildError::ThreadedBlockIo)
                ))
            ));
            output.push_str(&format!(
                "remaining={}\n",
                threaded_file_bitmap(base_filename, block_count)
            ));
        }
        output.push_str(&format!(
            "after_drop={}\n",
            threaded_file_bitmap(base_filename, block_count)
        ));
        output
    }

    fn observe_threaded_block_lifecycle(
        text: &[u8],
        options: BlockwiseMembershipOptions,
        thread_count: usize,
        base_filename: &Path,
    ) -> String {
        let mut output = String::new();
        let block_count;
        {
            let mut suffix_array = ThreadedKarkkainenBlockwiseSuffixArray::new(
                text,
                options,
                thread_count,
                base_filename,
            )
            .unwrap();
            block_count = suffix_array.sample_plan.block_sizes.len();
            output.push_str(&format!(
                "initial_threads={}\nblock_count={block_count}\n",
                suffix_array.workers.len()
            ));
            suffix_array.launch_workers().unwrap();
            suffix_array.wait_for_all_blocks().unwrap();
            let state = suffix_array.shared.0.lock().unwrap();
            output.push_str(&format!(
                "launched_threads={}\nclaimed={}\ndone={}\n",
                suffix_array.workers.len(),
                state.next_block,
                state
                    .done
                    .iter()
                    .map(|done| if *done { '1' } else { '0' })
                    .collect::<String>()
            ));
            drop(state);
            for block_index in 0..block_count {
                let bytes = fs::read(threaded_block_path(base_filename, block_index)).unwrap();
                output.push_str(&format!("file{block_index}={}\n", bytes_to_hex(&bytes)));
            }

            let mut stream = Vec::new();
            let mut deletion_states = Vec::new();
            let mut previous_block_index = suffix_array.iterator_block_index;
            loop {
                match suffix_array.next_suffix() {
                    Ok(suffix) => {
                        stream.push(suffix);
                        if suffix_array.iterator_block_index != previous_block_index {
                            deletion_states.push(threaded_file_bitmap(base_filename, block_count));
                            previous_block_index = suffix_array.iterator_block_index;
                        }
                    }
                    Err(SuffixArrayBuildError::SuffixArrayExhausted) => break,
                    Err(error) => panic!("threaded block iterator failed: {error}"),
                }
            }
            output.push_str("stream=");
            output.push_str(
                &stream
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            output.push('\n');
            for (block_index, bitmap) in deletion_states.iter().enumerate() {
                output.push_str(&format!("delete{block_index}={bitmap}\n"));
            }
        }
        output.push_str(&format!(
            "after_drop={}\n",
            threaded_file_bitmap(base_filename, block_count)
        ));
        output
    }

    fn threaded_file_bitmap(base_filename: &Path, block_count: usize) -> String {
        (0..block_count)
            .map(|block_index| {
                if threaded_block_path(base_filename, block_index).exists() {
                    '1'
                } else {
                    '0'
                }
            })
            .collect()
    }

    fn bytes_to_hex(bytes: &[u8]) -> String {
        use std::fmt::Write as _;

        let mut output = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            write!(&mut output, "{byte:02x}").unwrap();
        }
        output
    }

    fn append_iterator_state<T: DnaText + ?Sized>(
        output: &mut String,
        label: &str,
        suffix_array: &KarkkainenBlockwiseSuffixArray<'_, T>,
    ) {
        let position = suffix_array
            .iterator_bucket_position()
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_owned());
        let pushback = suffix_array
            .pushed_back_suffix()
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_owned());
        let bucket = suffix_array
            .current_bucket()
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        output.push_str(&format!(
            "state={label}|cur={}|block_index={}|position={position}|pushback={pushback}|bucket={bucket}|more_blocks={}|reset={}|suffix_reset={}\n",
            suffix_array.current_block(),
            suffix_array.iterator_block_index(),
            u8::from(suffix_array.has_more_blocks()),
            u8::from(suffix_array.is_reset()),
            u8::from(suffix_array.suffix_iterator_is_reset()),
        ));
    }

    fn compile_blockwise_allocation_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_allocation_large"
        } else {
            "blockwise_allocation_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine blockwise allocation oracle"
        );
        output
    }

    fn compile_oracle(dir: &Path, origin: &Path, source: &Path, large: bool) -> PathBuf {
        let output = dir.join(if large {
            "samples_large"
        } else {
            "samples_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(status.success(), "failed to compile pristine sample oracle");
        output
    }

    fn compile_difference_cover_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "difference_cover_large"
        } else {
            "difference_cover_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine difference-cover oracle"
        );
        output
    }

    fn compile_difference_cover_rank_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "difference_cover_rank_large"
        } else {
            "difference_cover_rank_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine difference-cover rank oracle"
        );
        output
    }

    fn compile_parallel_difference_cover_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "difference_cover_parallel_large"
        } else {
            "difference_cover_parallel_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine parallel difference-cover oracle"
        );
        output
    }

    fn compile_blockwise_membership_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_membership_large"
        } else {
            "blockwise_membership_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine block-membership oracle"
        );
        output
    }

    fn compile_blockwise_sorted_stream_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_sorted_stream_large"
        } else {
            "blockwise_sorted_stream_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine sorted-stream oracle"
        );
        output
    }

    fn compile_blockwise_packed_string_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_packed_string_large"
        } else {
            "blockwise_packed_string_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine packed-string oracle"
        );
        output
    }

    fn compile_blockwise_iterator_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_iterator_large"
        } else {
            "blockwise_iterator_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine iterator oracle"
        );
        output
    }

    fn compile_blockwise_threaded_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_threaded_large"
        } else {
            "blockwise_threaded_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine threaded-block oracle"
        );
        output
    }

    fn compile_blockwise_threaded_error_oracle(
        dir: &Path,
        origin: &Path,
        source: &Path,
        large: bool,
    ) -> PathBuf {
        let output = dir.join(if large {
            "blockwise_threaded_error_large"
        } else {
            "blockwise_threaded_error_small"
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
            .arg(origin.join("diff_sample.cpp"))
            .arg(origin.join("ds.cpp"))
            .arg(origin.join("tinythread.cpp"))
            .arg(origin.join("random_source.cpp"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to compile pristine threaded-block error oracle"
        );
        output
    }

    fn parse_samples(bytes: &[u8]) -> Vec<u64> {
        let text = std::str::from_utf8(bytes).unwrap().trim();
        if text.is_empty() {
            return Vec::new();
        }
        text.split(',')
            .map(|value| value.parse::<u64>().unwrap())
            .collect()
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OracleDifferenceCoverLayout {
        cover: Vec<u32>,
        delta_map: Vec<u32>,
        section_offsets: Vec<u64>,
        sample_offsets: Vec<u64>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OracleDifferenceCoverRankState {
        v_sorted: Vec<u64>,
        v_order: Vec<u64>,
        inverse_suffix_array: Vec<u64>,
        ranks: Vec<(u64, u64)>,
        ties: Vec<(u64, u64, u32, i64)>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OracleParallelVSortState {
        query_depth: usize,
        boundaries: Vec<usize>,
        partially_sorted_samples: Vec<u64>,
        partially_sorted_order: Vec<u64>,
        sorted_samples: Vec<u64>,
        sorted_order: Vec<u64>,
        inverse_suffix_array: Vec<u64>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OracleBlockwiseMembership {
        sample_suffixes: Vec<u64>,
        blocks: Vec<OracleMembershipBlock>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OracleMembershipBlock {
        unsorted_suffixes: Vec<u64>,
        terminal_suffix: u64,
    }

    fn parse_difference_cover_layout(bytes: &[u8]) -> OracleDifferenceCoverLayout {
        let text = std::str::from_utf8(bytes).unwrap();
        let mut lines = text.lines();
        let cover = parse_named_values::<u32>(lines.next().unwrap(), "cover");
        let delta_map = parse_named_values::<u32>(lines.next().unwrap(), "delta");
        let section_offsets = parse_named_values::<u64>(lines.next().unwrap(), "sections");
        let sample_offsets = parse_named_values::<u64>(lines.next().unwrap(), "samples");
        assert!(lines.next().is_none());
        OracleDifferenceCoverLayout {
            cover,
            delta_map,
            section_offsets,
            sample_offsets,
        }
    }

    fn parse_difference_cover_rank_state(bytes: &[u8]) -> OracleDifferenceCoverRankState {
        let text = std::str::from_utf8(bytes).unwrap();
        let mut lines = text.lines();
        let v_sorted = parse_named_values::<u64>(lines.next().unwrap(), "vsorted");
        let v_order = parse_named_values::<u64>(lines.next().unwrap(), "vorder");
        let inverse_suffix_array = parse_named_values::<u64>(lines.next().unwrap(), "isa");
        let ranks = parse_tuple_line(lines.next().unwrap(), "ranks", 2)
            .into_iter()
            .map(|values| (values[0] as u64, values[1] as u64))
            .collect();
        let ties = parse_tuple_line(lines.next().unwrap(), "ties", 4)
            .into_iter()
            .map(|values| {
                (
                    values[0] as u64,
                    values[1] as u64,
                    values[2] as u32,
                    values[3],
                )
            })
            .collect();
        assert!(lines.next().is_none());
        OracleDifferenceCoverRankState {
            v_sorted,
            v_order,
            inverse_suffix_array,
            ranks,
            ties,
        }
    }

    fn parse_parallel_vsort_state(bytes: &[u8]) -> OracleParallelVSortState {
        let text = std::str::from_utf8(bytes).unwrap();
        let mut lines = text.lines();
        let query_depth = parse_named_values::<usize>(lines.next().unwrap(), "query_depth")[0];
        let boundaries = parse_named_values::<usize>(lines.next().unwrap(), "boundaries");
        let partially_sorted_samples = parse_named_values::<u64>(lines.next().unwrap(), "partial");
        let partially_sorted_order =
            parse_named_values::<u64>(lines.next().unwrap(), "partial_order");
        let sorted_samples = parse_named_values::<u64>(lines.next().unwrap(), "final");
        let sorted_order = parse_named_values::<u64>(lines.next().unwrap(), "final_order");
        let inverse_suffix_array = parse_named_values::<u64>(lines.next().unwrap(), "isa");
        assert!(lines.next().is_none());
        OracleParallelVSortState {
            query_depth,
            boundaries,
            partially_sorted_samples,
            partially_sorted_order,
            sorted_samples,
            sorted_order,
            inverse_suffix_array,
        }
    }

    fn parse_blockwise_memberships(bytes: &[u8]) -> OracleBlockwiseMembership {
        let text = std::str::from_utf8(bytes).unwrap();
        let mut lines = text.lines();
        let sample_suffixes = parse_named_values::<u64>(lines.next().unwrap(), "samples");
        let mut blocks = Vec::new();
        for (index, line) in lines.enumerate() {
            let (name, body) = line.split_once('=').unwrap();
            assert_eq!(name, format!("block{index}"));
            let (members, terminal) = body.split_once('|').unwrap();
            let unsorted_suffixes = if members.is_empty() {
                Vec::new()
            } else {
                members
                    .split(',')
                    .map(|value| value.parse::<u64>().unwrap())
                    .collect()
            };
            blocks.push(OracleMembershipBlock {
                unsorted_suffixes,
                terminal_suffix: terminal.parse::<u64>().unwrap(),
            });
        }
        OracleBlockwiseMembership {
            sample_suffixes,
            blocks,
        }
    }

    fn parse_tuple_line(line: &str, expected_name: &str, width: usize) -> Vec<Vec<i64>> {
        let (name, values) = line.split_once('=').unwrap();
        assert_eq!(name, expected_name);
        if values.is_empty() {
            return Vec::new();
        }
        values
            .split(',')
            .map(|tuple| {
                let values = tuple
                    .split(':')
                    .map(|value| value.parse::<i64>().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(values.len(), width);
                values
            })
            .collect()
    }

    fn parse_named_values<T>(line: &str, expected_name: &str) -> Vec<T>
    where
        T: std::str::FromStr,
        T::Err: std::fmt::Debug,
    {
        let (name, values) = line.split_once('=').unwrap();
        assert_eq!(name, expected_name);
        if values.is_empty() {
            return Vec::new();
        }
        values
            .split(',')
            .map(|value| value.parse::<T>().unwrap())
            .collect()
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
                "hisat2_rs_suffix_samples_{}_{}",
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
