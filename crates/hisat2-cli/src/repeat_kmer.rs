//! Mechanical port of the enabled code in repeat_kmer.h.
//!
//! The serialized representation is the RB_KmerTable payload embedded in a
//! .rep.7 file. C++ `size_t` fields follow the host pointer width, while
//! `TIndexOffU` follows the selected index family (`u32` or `u64`).

#![allow(non_camel_case_types)]

use crate::alt::{Endian, IndexWord};
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;
use std::io::{self, Cursor, Read, Write};

pub type TIndexOffU<I = u32> = I;

pub const DEFAULT_W: usize = 5;
pub const DEFAULT_K: usize = 31;
pub const DEFAULT_MAX_NUM_ALIGNMENT: TIndexOffU = 1000;
const DEFAULT_MAX_NUM_ALIGNMENT_VALUE: u64 = 1000;

#[derive(Debug)]
pub enum RepeatKmerError {
    InvalidK {
        k: usize,
    },
    InvalidWindow {
        window: usize,
    },
    SequenceRangeOutOfBounds {
        offset: usize,
        needed_end: usize,
        sequence_len: usize,
    },
    ArithmeticOverflow {
        field: &'static str,
    },
    SizeOverflow {
        field: &'static str,
        value: u64,
    },
    IndexWordOverflow {
        field: &'static str,
        value: usize,
        width: usize,
    },
    AllocationFailed {
        field: &'static str,
        count: u64,
    },
    Truncated {
        field: &'static str,
    },
    InvalidPositionRange {
        table_index: usize,
        begin: u64,
        end: u64,
        position_count: usize,
    },
    CorruptMinimizerIndex {
        index: usize,
        count: usize,
    },
    Io(io::Error),
}

impl fmt::Display for RepeatKmerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidK { k } => write!(f, "invalid k-mer length {k}; expected 1..=32"),
            Self::InvalidWindow { window } => {
                write!(f, "invalid minimizer window {window}; expected at least 1")
            }
            Self::SequenceRangeOutOfBounds {
                offset,
                needed_end,
                sequence_len,
            } => write!(
                f,
                "sequence range beginning at {offset} needs end {needed_end}, but length is {sequence_len}"
            ),
            Self::ArithmeticOverflow { field } => {
                write!(f, "arithmetic overflow while computing {field}")
            }
            Self::SizeOverflow { field, value } => {
                write!(f, "{field} value {value} does not fit usize")
            }
            Self::IndexWordOverflow {
                field,
                value,
                width,
            } => {
                write!(
                    f,
                    "{field} value {value} does not fit a {width}-byte index word"
                )
            }
            Self::AllocationFailed { field, count } => {
                write!(f, "failed to allocate {count} entries for {field}")
            }
            Self::Truncated { field } => write!(f, "truncated RB_KmerTable while reading {field}"),
            Self::InvalidPositionRange {
                table_index,
                begin,
                end,
                position_count,
            } => write!(
                f,
                "k-mer table entry {table_index} has invalid position range {begin}..{end} for {position_count} positions"
            ),
            Self::CorruptMinimizerIndex { index, count } => write!(
                f,
                "minimizer index {index} is outside the minimizer list of length {count}"
            ),
            Self::Io(error) => write!(f, "RB_KmerTable I/O error: {error}"),
        }
    }
}

impl Error for RepeatKmerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

pub struct RB_Minimizer;

impl RB_Minimizer {
    #[allow(non_upper_case_globals)]
    pub const default_w: usize = DEFAULT_W;
    #[allow(non_upper_case_globals)]
    pub const default_k: usize = DEFAULT_K;

    pub fn get_minimizer<TStr: AsRef<[u8]> + ?Sized>(
        seq: &TStr,
        off: usize,
        window: usize,
        k: usize,
    ) -> Result<(u64, usize), RepeatKmerError> {
        let seq = seq.as_ref();
        validate_window_range(seq.len(), off, window, k)?;

        let mut minimizer = (Self::get_kmer(seq, off, k)?, off);
        let mut kmer = minimizer.0;
        for i in off + 1..off + window {
            let base_index = i + k - 1;
            let next_kmer = get_next_kmer_at(kmer, seq[base_index], k, Some(base_index))?;
            if Self::minimizer_leq(next_kmer, minimizer.0) {
                minimizer.0 = next_kmer;
                minimizer.1 = i;
            }
            kmer = next_kmer;
        }
        Ok(minimizer)
    }

    pub fn get_minimizers<TStr: AsRef<[u8]> + ?Sized>(
        seq: &TStr,
        window: usize,
        k: usize,
        minimizers: &mut Vec<(u64, usize)>,
    ) -> Result<(), RepeatKmerError> {
        let seq = seq.as_ref();
        validate_window_range(seq.len(), 0, window, k)?;

        minimizers.clear();
        let mut minimizer = Self::get_minimizer(seq, 0, window, k)?;
        minimizers.push(minimizer);
        let mut kmer = Self::get_kmer(seq, window - 1, k)?;
        let span = window + k - 1;
        let mut i = 1usize;
        while i + span <= seq.len() {
            let base_index = i + span - 1;
            let next_kmer = get_next_kmer_at(kmer, seq[base_index], k, Some(base_index))?;
            if minimizer.1 < i {
                minimizer = Self::get_minimizer(seq, i, window, k)?;
            } else if Self::minimizer_leq(next_kmer, minimizer.0) {
                minimizer.0 = next_kmer;
                minimizer.1 = i + window - 1;
            }
            minimizers.push(minimizer);
            kmer = next_kmer;
            i += 1;
        }

        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(minimizers.len() + window + k - 2, seq.len());
            for (i, &actual) in minimizers.iter().enumerate() {
                let expected = Self::get_minimizer(seq, i, window, k)?;
                debug_assert_eq!(actual, expected);
            }
        }

        Ok(())
    }

    pub fn minimizers<TStr: AsRef<[u8]> + ?Sized>(
        seq: &TStr,
        window: usize,
        k: usize,
    ) -> Result<Vec<(u64, usize)>, RepeatKmerError> {
        let mut minimizers = Vec::new();
        Self::get_minimizers(seq, window, k, &mut minimizers)?;
        Ok(minimizers)
    }

    pub fn convert_minimizer(mut x: u64) -> u64 {
        x = (!x).wrapping_add(x.wrapping_shl(21));
        x ^= x >> 24;
        x = x
            .wrapping_add(x.wrapping_shl(3))
            .wrapping_add(x.wrapping_shl(8));
        x ^= x >> 14;
        x = x
            .wrapping_add(x.wrapping_shl(2))
            .wrapping_add(x.wrapping_shl(4));
        x ^= x >> 28;
        x = x.wrapping_add(x.wrapping_shl(31));
        x
    }

    pub fn get_kmer<TStr: AsRef<[u8]> + ?Sized>(
        seq: &TStr,
        offset: usize,
        k: usize,
    ) -> Result<u64, RepeatKmerError> {
        validate_k(k)?;
        let seq = seq.as_ref();
        let end = offset
            .checked_add(k)
            .ok_or(RepeatKmerError::ArithmeticOverflow { field: "k-mer end" })?;
        if end > seq.len() {
            return Err(RepeatKmerError::SequenceRangeOutOfBounds {
                offset,
                needed_end: end,
                sequence_len: seq.len(),
            });
        }

        let mut kmer = 0u64;
        for &base in &seq[offset..end] {
            let value = encode_base(base);
            kmer = (kmer << 2) | value;
        }
        Ok(kmer)
    }

    pub fn get_next_kmer(kmer: u64, base: u8, k: usize) -> Result<u64, RepeatKmerError> {
        get_next_kmer_at(kmer, base, k, None)
    }

    pub fn get_string(mut kmer: u64, k: usize) -> Result<String, RepeatKmerError> {
        validate_k(k)?;
        let mut seq = vec![b'A'; k];
        for i in (0..k).rev() {
            seq[i] = b"ACGT"[(kmer & 0x3) as usize];
            kmer >>= 2;
        }
        Ok(String::from_utf8(seq).expect("ACGT is valid UTF-8"))
    }

    fn minimizer_leq(kmer: u64, kmer2: u64) -> bool {
        Self::convert_minimizer(kmer) <= Self::convert_minimizer(kmer2)
    }
}

fn validate_k(k: usize) -> Result<(), RepeatKmerError> {
    if (1..=32).contains(&k) {
        Ok(())
    } else {
        Err(RepeatKmerError::InvalidK { k })
    }
}

fn validate_window_range(
    sequence_len: usize,
    offset: usize,
    window: usize,
    k: usize,
) -> Result<(), RepeatKmerError> {
    validate_k(k)?;
    if window == 0 {
        return Err(RepeatKmerError::InvalidWindow { window });
    }
    let span = window
        .checked_add(k)
        .and_then(|value| value.checked_sub(1))
        .ok_or(RepeatKmerError::ArithmeticOverflow {
            field: "minimizer window span",
        })?;
    let needed_end = offset
        .checked_add(span)
        .ok_or(RepeatKmerError::ArithmeticOverflow {
            field: "minimizer window end",
        })?;
    if needed_end > sequence_len {
        return Err(RepeatKmerError::SequenceRangeOutOfBounds {
            offset,
            needed_end,
            sequence_len,
        });
    }
    Ok(())
}

fn encode_base(base: u8) -> u64 {
    let value = match base {
        0..=3 => base,
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        b'N' | b'n' => 4,
        _ => 0,
    };
    u64::from(value)
}

fn get_next_kmer_at(
    mut kmer: u64,
    base: u8,
    k: usize,
    _index: Option<usize>,
) -> Result<u64, RepeatKmerError> {
    validate_k(k)?;
    let mask = (1u64 << ((k - 1) * 2)).wrapping_sub(1);
    kmer &= mask;
    let base = encode_base(base);
    Ok((kmer << 2) | base)
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RB_Alignment<I: IndexWord = u32> {
    pub pos: I,
    pub off: I,
    pub len: I,
}

impl<I: IndexWord> Default for RB_Alignment<I> {
    fn default() -> Self {
        Self {
            pos: index_zero(),
            off: index_zero(),
            len: index_zero(),
        }
    }
}

pub struct RB_Alignment_CMPbyLen;

impl RB_Alignment_CMPbyLen {
    pub fn compare<I: IndexWord>(a: &RB_Alignment<I>, b: &RB_Alignment<I>) -> Ordering {
        b.len
            .into_u64()
            .cmp(&a.len.into_u64())
            .then_with(|| a.pos.into_u64().cmp(&b.pos.into_u64()))
    }
}

fn alignment_position_order<I: IndexWord>(a: &RB_Alignment<I>, b: &RB_Alignment<I>) -> Ordering {
    a.pos
        .into_u64()
        .cmp(&b.pos.into_u64())
        .then_with(|| b.len.into_u64().cmp(&a.len.into_u64()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RB_KmerTable<I: IndexWord = u32> {
    w_: usize,
    k_: usize,
    kmer_table_: Vec<(u64, I)>,
    pos_list_: Vec<I>,
}

impl<I: IndexWord> Default for RB_KmerTable<I> {
    fn default() -> Self {
        Self {
            w_: 0,
            k_: 0,
            kmer_table_: Vec::new(),
            pos_list_: Vec::new(),
        }
    }
}

#[allow(non_snake_case)]
impl<I: IndexWord> RB_KmerTable<I> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_parts_with_word(
        w: usize,
        k: usize,
        kmer_table: Vec<(u64, I)>,
        pos_list: Vec<I>,
    ) -> Self {
        Self {
            w_: w,
            k_: k,
            kmer_table_: kmer_table,
            pos_list_: pos_list,
        }
    }

    pub fn window(&self) -> usize {
        self.w_
    }

    pub fn k(&self) -> usize {
        self.k_
    }

    pub fn kmer_table(&self) -> &[(u64, I)] {
        &self.kmer_table_
    }

    pub fn positions(&self) -> &[I] {
        &self.pos_list_
    }

    /// Build the source-shaped minimizer table from one repeat group's
    /// ordered sequence spans. This mirrors enabled `RB_KmerTable::build`:
    /// consecutive duplicate `(minimizer, position)` rows are suppressed
    /// before the temporary pair list is sorted, and the compact table stores
    /// the first position-list offset for each distinct minimizer.
    pub fn build<TStr: AsRef<[u8]>>(
        &mut self,
        sequences: &[TStr],
        window: usize,
        k: usize,
    ) -> Result<(), RepeatKmerError> {
        validate_k(k)?;
        if window == 0 {
            return Err(RepeatKmerError::InvalidWindow { window });
        }

        self.w_ = window;
        self.k_ = k;
        self.kmer_table_.clear();
        self.pos_list_.clear();

        let mut temporary = Vec::<(u64, I)>::new();
        let mut base_offset = 0u64;
        let mut minimizers = Vec::new();
        for sequence in sequences {
            let sequence = sequence.as_ref();
            RB_Minimizer::get_minimizers(sequence, window, k, &mut minimizers)?;
            temporary.try_reserve(minimizers.len()).map_err(|_| {
                RepeatKmerError::AllocationFailed {
                    field: "temporary minimizer table",
                    count: minimizers.len() as u64,
                }
            })?;
            for &(minimizer, position) in &minimizers {
                let absolute = base_offset.checked_add(position as u64).ok_or(
                    RepeatKmerError::ArithmeticOverflow {
                        field: "repeat minimizer position",
                    },
                )?;
                let absolute = I::from_u64(absolute).ok_or(RepeatKmerError::IndexWordOverflow {
                    field: "repeat minimizer position",
                    value: usize::try_from(absolute).unwrap_or(usize::MAX),
                    width: I::WIDTH,
                })?;
                if temporary
                    .last()
                    .is_some_and(|&(last_minimizer, last_position)| {
                        last_minimizer == minimizer && last_position == absolute
                    })
                {
                    continue;
                }
                temporary.push((minimizer, absolute));
            }
            base_offset = base_offset.checked_add(sequence.len() as u64).ok_or(
                RepeatKmerError::ArithmeticOverflow {
                    field: "repeat sequence base offset",
                },
            )?;
        }

        temporary.sort_unstable_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| left.1.into_u64().cmp(&right.1.into_u64()))
        });
        self.kmer_table_.try_reserve(temporary.len()).map_err(|_| {
            RepeatKmerError::AllocationFailed {
                field: "k-mer table",
                count: temporary.len() as u64,
            }
        })?;
        self.pos_list_.try_reserve(temporary.len()).map_err(|_| {
            RepeatKmerError::AllocationFailed {
                field: "k-mer position list",
                count: temporary.len() as u64,
            }
        })?;
        for (minimizer, position) in temporary {
            if self
                .kmer_table_
                .last()
                .is_none_or(|&(last, _)| last != minimizer)
            {
                let offset = I::from_u64(self.pos_list_.len() as u64).ok_or(
                    RepeatKmerError::IndexWordOverflow {
                        field: "k-mer position-list offset",
                        value: self.pos_list_.len(),
                        width: I::WIDTH,
                    },
                )?;
                self.kmer_table_.push((minimizer, offset));
            }
            self.pos_list_.push(position);
        }
        Ok(())
    }

    pub fn isIn(&self, kmer: u64) -> bool {
        let index = self.lower_bound((kmer, index_zero()));
        index < self.kmer_table_.len() && self.kmer_table_[index].0 == kmer
    }

    pub fn is_in(&self, kmer: u64) -> bool {
        self.isIn(kmer)
    }

    #[allow(unused_assignments)]
    pub fn isRepeat<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
    ) -> Result<bool, RepeatKmerError> {
        RB_Minimizer::get_minimizers(query, self.w_, self.k_, minimizers)?;

        let mut _est_count = 0usize;
        let mut prev_minimizer = 0u64;
        let mut prev_in = false;
        for &(minimizer, _) in minimizers.iter() {
            let mut curr_in = false;
            if minimizer == prev_minimizer {
                if prev_in {
                    _est_count += 1;
                }
                curr_in = prev_in;
            } else if self.isIn(minimizer) {
                curr_in = true;
                _est_count += 1;
                return Ok(true);
            }
            prev_minimizer = minimizer;
            prev_in = curr_in;
        }

        Ok(false)
    }

    pub fn is_repeat<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
    ) -> Result<bool, RepeatKmerError> {
        self.isRepeat(query, minimizers)
    }

    pub fn isRepeatEither<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        rc_query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
    ) -> Result<bool, RepeatKmerError> {
        if self.isRepeat(query, minimizers)? {
            return Ok(true);
        }
        self.isRepeat(rc_query, minimizers)
    }

    pub fn is_repeat_either<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        rc_query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
    ) -> Result<bool, RepeatKmerError> {
        self.isRepeatEither(query, rc_query, minimizers)
    }

    pub fn findRepeats<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
        repeats: &mut Vec<I>,
    ) -> Result<(), RepeatKmerError> {
        repeats.clear();
        RB_Minimizer::get_minimizers(query, self.w_, self.k_, minimizers)?;
        for i in 0..minimizers.len() {
            if i > 0 && minimizers[i].0 == minimizers[i - 1].0 {
                continue;
            }
            let minimizer = (minimizers[i].0, index_zero());
            let mut j = self.lower_bound(minimizer);
            while j < self.kmer_table_.len() && minimizer.0 == self.kmer_table_[j].0 {
                repeats.push(self.kmer_table_[j].1);
                j += 1;
            }
        }
        if repeats.is_empty() {
            return Ok(());
        }

        let mut remove_count = 0usize;
        repeats.sort_unstable_by_key(|value| value.into_u64());
        let mut i = 0usize;
        while i + 1 < repeats.len() {
            let mut j = i + 1;
            while j < repeats.len() {
                if repeats[i] == repeats[j] {
                    repeats[j] = index_max();
                    remove_count += 1;
                    j += 1;
                } else {
                    break;
                }
            }
            i = j;
        }
        repeats.sort_unstable_by_key(|value| value.into_u64());
        debug_assert!(remove_count < repeats.len());
        repeats.truncate(repeats.len() - remove_count);
        Ok(())
    }

    pub fn find_repeats<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
        repeats: &mut Vec<I>,
    ) -> Result<(), RepeatKmerError> {
        self.findRepeats(query, minimizers, repeats)
    }

    pub fn findAlignments<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
        position2D: &mut Vec<Vec<RB_Alignment<I>>>,
        alignments: &mut Vec<RB_Alignment<I>>,
        max_num_alignment: I,
    ) -> Result<(), RepeatKmerError> {
        minimizers.clear();
        RB_Minimizer::get_minimizers(query, self.w_, self.k_, minimizers)?;

        let position_count = self.pos_list_.len();
        let position_count_word = index_from_usize(position_count, "position count")?;
        position2D.clear();
        for i in 0..minimizers.len() {
            if i > 0 && minimizers[i].0 == minimizers[i - 1].0 {
                continue;
            }
            let minimizer = (minimizers[i].0, index_zero());
            let index = self.lower_bound(minimizer);
            if index < self.kmer_table_.len() && self.kmer_table_[index].0 == minimizer.0 {
                let begin = self.kmer_table_[index].1;
                let end = if index + 1 < self.kmer_table_.len() {
                    self.kmer_table_[index + 1].1
                } else {
                    position_count_word
                };
                if begin.into_u64() > end.into_u64()
                    || index_to_usize(end, "position range end")? > position_count
                {
                    return Err(RepeatKmerError::InvalidPositionRange {
                        table_index: index,
                        begin: begin.into_u64(),
                        end: end.into_u64(),
                        position_count,
                    });
                }
                let minimizer_index = index_from_usize(i, "minimizer index")?;
                position2D.push(vec![
                    RB_Alignment {
                        pos: begin,
                        off: minimizer_index,
                        len: index_zero(),
                    },
                    RB_Alignment {
                        pos: end,
                        off: minimizer_index,
                        len: index_zero(),
                    },
                ]);
            }
        }

        alignments.clear();
        if position2D.is_empty() {
            return Ok(());
        }

        for pass in 0..position2D.len() {
            let mut num_i = 0usize;
            let mut num_pos = usize::MAX;
            for (j, positions) in position2D.iter().enumerate() {
                if positions.is_empty() {
                    continue;
                }
                debug_assert_eq!(positions.len(), 2);
                let cur_num_pos = index_wrapping_sub(positions[1].pos, positions[0].pos);
                if cur_num_pos.into_u64() == 0 {
                    continue;
                }
                let cur_num_pos = index_to_usize(cur_num_pos, "position range length")?;
                if cur_num_pos < num_pos {
                    num_i = j;
                    num_pos = cur_num_pos;
                }
            }

            let max_num_alignment = index_to_usize(max_num_alignment, "maximum alignments")?;
            if num_pos > max_num_alignment && !alignments.is_empty() {
                break;
            }
            if num_pos > max_num_alignment {
                break;
            }

            let begin = position2D[num_i][0].pos;
            let end = position2D[num_i][1].pos;
            let min_i = index_to_usize(position2D[num_i][0].off, "minimizer index")?;
            debug_assert_eq!(
                num_pos,
                index_to_usize(index_wrapping_sub(end, begin), "position range length")?
            );
            let minimizer =
                minimizers
                    .get(min_i)
                    .ok_or(RepeatKmerError::CorruptMinimizerIndex {
                        index: min_i,
                        count: minimizers.len(),
                    })?;
            let minimizer_offset = minimizer.1;
            let alignment_offset = index_from_usize(minimizer_offset, "minimizer sequence offset")?;
            let alignment_len = index_from_usize(self.k_, "k-mer length")?;

            position2D[num_i].clear();
            let begin = index_to_usize(begin, "position range begin")?;
            let end = index_to_usize(end, "position range end")?;
            for j in begin..end {
                let pos = self.pos_list_[j];
                if pos.into_u64() < minimizer_offset as u64 {
                    continue;
                }
                position2D[num_i].push(RB_Alignment {
                    pos,
                    off: alignment_offset,
                    len: alignment_len,
                });
            }

            if pass == 0 {
                alignments.extend_from_slice(&position2D[num_i]);
            } else {
                let mut a = 0usize;
                let mut p = 0usize;
                let num_alignment = alignments.len();
                while a < num_alignment && p < position2D[num_i].len() {
                    let position = position2D[num_i][p];
                    if alignments[a].pos.into_u64() < position.pos.into_u64() {
                        let off_diff = index_wrapping_sub(position.off, alignments[a].off);
                        if index_wrapping_sub(position.pos, alignments[a].pos) == off_diff {
                            alignments[a].len = index_wrapping_add(
                                index_min(off_diff, alignments[a].len),
                                position.len,
                            );
                            a += 1;
                            p += 1;
                        } else {
                            a += 1;
                        }
                    } else if alignments[a].pos.into_u64() > position.pos.into_u64() {
                        let off_diff = index_wrapping_sub(alignments[a].off, position.off);
                        if index_wrapping_sub(alignments[a].pos, position.pos) == off_diff {
                            alignments[a].pos = position.pos;
                            alignments[a].off = position.off;
                            alignments[a].len = index_wrapping_add(
                                index_min(off_diff, position.len),
                                alignments[a].len,
                            );
                            debug_assert!(
                                alignments[a].pos.into_u64() >= alignments[a].off.into_u64()
                            );
                            a += 1;
                            p += 1;
                        } else {
                            alignments.push(position);
                            p += 1;
                        }
                    } else {
                        debug_assert_eq!(alignments[a].pos, position.pos);
                        a += 1;
                        p += 1;
                    }
                }

                while p < position2D[num_i].len() {
                    let position = position2D[num_i][p];
                    alignments.push(position);
                    p += 1;
                }

                if pass + 1 < position2D.len() {
                    alignments.sort_unstable_by(alignment_position_order);
                }
            }

            position2D[num_i].clear();

            if alignments.len() >= max_num_alignment {
                break;
            }
        }

        if alignments.is_empty() {
            return Ok(());
        }

        for alignment in alignments.iter_mut() {
            alignment.pos = index_wrapping_sub(alignment.pos, alignment.off);
        }
        alignments.sort_unstable_by(alignment_position_order);

        let mut remove_count = 0usize;
        let alignment_count = alignments.len();
        let mut i = 0usize;
        while i + 1 + remove_count < alignment_count {
            let mut j = i + 1 + remove_count;
            while j < alignment_count {
                if alignments[i].pos != alignments[j].pos {
                    debug_assert!(j >= i + 1);
                    if j > i + 1 {
                        alignments[i + 1] = alignments[j];
                    }
                    break;
                }
                remove_count += 1;
                j += 1;
            }
            i += 1;
        }

        debug_assert!(remove_count < alignments.len());
        if remove_count > 0 {
            alignments.truncate(alignments.len() - remove_count);
        }
        if alignments.len() > 1 {
            alignments.sort_unstable_by(RB_Alignment_CMPbyLen::compare);
        }
        Ok(())
    }

    pub fn find_alignments<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
        position2d: &mut Vec<Vec<RB_Alignment<I>>>,
        alignments: &mut Vec<RB_Alignment<I>>,
        max_num_alignment: I,
    ) -> Result<(), RepeatKmerError> {
        self.findAlignments(query, minimizers, position2d, alignments, max_num_alignment)
    }

    pub fn findAlignmentsDefault<TStr: AsRef<[u8]> + ?Sized>(
        &self,
        query: &TStr,
        minimizers: &mut Vec<(u64, usize)>,
        position2D: &mut Vec<Vec<RB_Alignment<I>>>,
        alignments: &mut Vec<RB_Alignment<I>>,
    ) -> Result<(), RepeatKmerError> {
        self.findAlignments(
            query,
            minimizers,
            position2D,
            alignments,
            I::from_u64(DEFAULT_MAX_NUM_ALIGNMENT_VALUE)
                .expect("the default alignment limit fits every index word"),
        )
    }

    pub fn write<W: Write>(&self, output: &mut W, big_endian: bool) -> Result<(), RepeatKmerError> {
        write_usize(output, self.w_, big_endian)?;
        write_usize(output, self.k_, big_endian)?;
        write_usize(output, self.kmer_table_.len(), big_endian)?;
        for &(kmer, offset) in &self.kmer_table_ {
            write_u64(output, kmer, big_endian)?;
            write_index(output, offset, big_endian)?;
        }
        write_usize(output, self.pos_list_.len(), big_endian)?;
        for &position in &self.pos_list_ {
            write_index(output, position, big_endian)?;
        }
        Ok(())
    }

    pub fn read<R: Read>(
        &mut self,
        input: &mut R,
        big_endian: bool,
    ) -> Result<(), RepeatKmerError> {
        let w = read_usize(input, big_endian, "window")?;
        let k = read_usize(input, big_endian, "k-mer length")?;
        let kmer_count = read_usize(input, big_endian, "k-mer count")?;
        let kmer_count_u64 =
            u64::try_from(kmer_count).expect("supported size_t width does not exceed u64");
        let mut kmer_table = Vec::new();
        kmer_table.try_reserve_exact(kmer_count).map_err(|_| {
            RepeatKmerError::AllocationFailed {
                field: "k-mer table",
                count: kmer_count_u64,
            }
        })?;
        while kmer_table.len() < kmer_count {
            let kmer = read_u64(input, big_endian, "k-mer value")?;
            let offset = read_index(input, big_endian, "k-mer position offset")?;
            kmer_table.push((kmer, offset));
        }

        let position_count = read_usize(input, big_endian, "position count")?;
        let position_count_u64 =
            u64::try_from(position_count).expect("supported size_t width does not exceed u64");
        let mut pos_list = Vec::new();
        pos_list.try_reserve_exact(position_count).map_err(|_| {
            RepeatKmerError::AllocationFailed {
                field: "position list",
                count: position_count_u64,
            }
        })?;
        while pos_list.len() < position_count {
            pos_list.push(read_index(input, big_endian, "position")?);
        }

        self.w_ = w;
        self.k_ = k;
        self.kmer_table_ = kmer_table;
        self.pos_list_ = pos_list;
        Ok(())
    }

    pub fn from_reader<R: Read>(input: &mut R, big_endian: bool) -> Result<Self, RepeatKmerError> {
        let mut table = Self::new();
        table.read(input, big_endian)?;
        Ok(table)
    }

    pub fn to_bytes(&self, big_endian: bool) -> Result<Vec<u8>, RepeatKmerError> {
        let kmer_bytes = self.kmer_table_.len().checked_mul(8 + I::WIDTH).ok_or(
            RepeatKmerError::ArithmeticOverflow {
                field: "encoded k-mer table size",
            },
        )?;
        let position_bytes = self.pos_list_.len().checked_mul(I::WIDTH).ok_or(
            RepeatKmerError::ArithmeticOverflow {
                field: "encoded position list size",
            },
        )?;
        let size_fields = std::mem::size_of::<usize>().checked_mul(4).ok_or(
            RepeatKmerError::ArithmeticOverflow {
                field: "encoded size_t fields",
            },
        )?;
        let capacity = size_fields
            .checked_add(kmer_bytes)
            .and_then(|value| value.checked_add(position_bytes))
            .ok_or(RepeatKmerError::ArithmeticOverflow {
                field: "encoded RB_KmerTable size",
            })?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(capacity)
            .map_err(|_| RepeatKmerError::AllocationFailed {
                field: "encoded RB_KmerTable",
                count: capacity as u64,
            })?;
        self.write(&mut output, big_endian)?;
        Ok(output)
    }

    pub fn from_bytes(bytes: &[u8], big_endian: bool) -> Result<Self, RepeatKmerError> {
        let mut input = Cursor::new(bytes);
        Self::from_reader(&mut input, big_endian)
    }

    fn lower_bound(&self, key: (u64, I)) -> usize {
        let mut first = 0usize;
        let mut count = self.kmer_table_.len();
        while count > 0 {
            let step = count / 2;
            let index = first + step;
            if kmer_entry_cmp(self.kmer_table_[index], key) == Ordering::Less {
                first = index + 1;
                count -= step + 1;
            } else {
                count = step;
            }
        }
        first
    }
}

impl RB_KmerTable<u32> {
    /// Backward-compatible small-index constructor.
    pub fn from_parts(w: usize, k: usize, kmer_table: Vec<(u64, u32)>, pos_list: Vec<u32>) -> Self {
        Self::from_parts_with_word(w, k, kmer_table, pos_list)
    }
}

fn index_zero<I: IndexWord>() -> I {
    I::from_u64(0).expect("zero fits every index word")
}

fn index_max<I: IndexWord>() -> I {
    let value = match I::WIDTH {
        4 => u64::from(u32::MAX),
        8 => u64::MAX,
        width => panic!("unsupported index word width {width}"),
    };
    I::from_u64(value).expect("the selected maximum fits its index word")
}

fn index_from_usize<I: IndexWord>(value: usize, field: &'static str) -> Result<I, RepeatKmerError> {
    I::from_u64(value as u64).ok_or(RepeatKmerError::IndexWordOverflow {
        field,
        value,
        width: I::WIDTH,
    })
}

fn index_to_usize<I: IndexWord>(value: I, field: &'static str) -> Result<usize, RepeatKmerError> {
    usize::try_from(value.into_u64()).map_err(|_| RepeatKmerError::SizeOverflow {
        field,
        value: value.into_u64(),
    })
}

fn index_wrapping_add<I: IndexWord>(left: I, right: I) -> I {
    let value = match I::WIDTH {
        4 => u64::from((left.into_u64() as u32).wrapping_add(right.into_u64() as u32)),
        8 => left.into_u64().wrapping_add(right.into_u64()),
        width => panic!("unsupported index word width {width}"),
    };
    I::from_u64(value).expect("width-preserving addition fits the index word")
}

fn index_wrapping_sub<I: IndexWord>(left: I, right: I) -> I {
    let value = match I::WIDTH {
        4 => u64::from((left.into_u64() as u32).wrapping_sub(right.into_u64() as u32)),
        8 => left.into_u64().wrapping_sub(right.into_u64()),
        width => panic!("unsupported index word width {width}"),
    };
    I::from_u64(value).expect("width-preserving subtraction fits the index word")
}

fn index_min<I: IndexWord>(left: I, right: I) -> I {
    if left.into_u64() <= right.into_u64() {
        left
    } else {
        right
    }
}

fn kmer_entry_cmp<I: IndexWord>(left: (u64, I), right: (u64, I)) -> Ordering {
    left.0
        .cmp(&right.0)
        .then_with(|| left.1.into_u64().cmp(&right.1.into_u64()))
}

fn write_index<W: Write, I: IndexWord>(
    output: &mut W,
    value: I,
    big_endian: bool,
) -> Result<(), RepeatKmerError> {
    let mut bytes = Vec::with_capacity(I::WIDTH);
    value.encode(
        if big_endian {
            Endian::Big
        } else {
            Endian::Little
        },
        &mut bytes,
    );
    output.write_all(&bytes).map_err(RepeatKmerError::Io)
}

fn write_u64<W: Write>(
    output: &mut W,
    value: u64,
    big_endian: bool,
) -> Result<(), RepeatKmerError> {
    let bytes = if big_endian {
        value.to_be_bytes()
    } else {
        value.to_le_bytes()
    };
    output.write_all(&bytes).map_err(RepeatKmerError::Io)
}

fn write_usize<W: Write>(
    output: &mut W,
    value: usize,
    big_endian: bool,
) -> Result<(), RepeatKmerError> {
    let bytes = if big_endian {
        value.to_be_bytes()
    } else {
        value.to_le_bytes()
    };
    output.write_all(&bytes).map_err(RepeatKmerError::Io)
}

fn read_index<R: Read, I: IndexWord>(
    input: &mut R,
    big_endian: bool,
    field: &'static str,
) -> Result<I, RepeatKmerError> {
    let mut bytes = vec![0u8; I::WIDTH];
    read_exact(input, &mut bytes, field)?;
    Ok(I::decode(
        &bytes,
        if big_endian {
            Endian::Big
        } else {
            Endian::Little
        },
    ))
}

fn read_u64<R: Read>(
    input: &mut R,
    big_endian: bool,
    field: &'static str,
) -> Result<u64, RepeatKmerError> {
    let mut bytes = [0u8; 8];
    read_exact(input, &mut bytes, field)?;
    Ok(if big_endian {
        u64::from_be_bytes(bytes)
    } else {
        u64::from_le_bytes(bytes)
    })
}

fn read_usize<R: Read>(
    input: &mut R,
    big_endian: bool,
    field: &'static str,
) -> Result<usize, RepeatKmerError> {
    let mut bytes = [0u8; std::mem::size_of::<usize>()];
    read_exact(input, &mut bytes, field)?;
    Ok(if big_endian {
        usize::from_be_bytes(bytes)
    } else {
        usize::from_le_bytes(bytes)
    })
}

fn read_exact<R: Read>(
    input: &mut R,
    bytes: &mut [u8],
    field: &'static str,
) -> Result<(), RepeatKmerError> {
    match input.read_exact(bytes) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            Err(RepeatKmerError::Truncated { field })
        }
        Err(error) => Err(RepeatKmerError::Io(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codec_table() -> RB_KmerTable {
        RB_KmerTable::from_parts_with_word(
            5,
            31,
            vec![(0x0102_0304_0506_0708, 0x1122_3344)],
            vec![0x5566_7788, 0x99aa_bbcc],
        )
    }

    fn codec_table_u64() -> RB_KmerTable<u64> {
        RB_KmerTable::from_parts_with_word(
            5,
            31,
            vec![(0x0102_0304_0506_0708, 0x1122_3344_5566_7788)],
            vec![0x99aa_bbcc_ddee_ff00, 0x0102_0304_0506_0708],
        )
    }

    fn alignment_table() -> RB_KmerTable {
        RB_KmerTable::from_parts(
            1,
            1,
            vec![(0, 0), (1, 2), (2, 6)],
            vec![10, 20, 10, 11, 21, 31, 12, 22],
        )
    }

    #[test]
    fn codec_size_t_fields_follow_the_host_width() {
        let table = RB_KmerTable::<u64>::from_parts_with_word(5, 31, Vec::new(), Vec::new());
        for big_endian in [false, true] {
            let encoded = table.to_bytes(big_endian).unwrap();
            assert_eq!(encoded.len(), 4 * std::mem::size_of::<usize>());
            assert_eq!(
                RB_KmerTable::<u64>::from_bytes(&encoded, big_endian).unwrap(),
                table
            );
        }

        let large_word: TIndexOffU<u64> = u64::from(u32::MAX) + 1;
        assert_eq!(large_word, u64::from(u32::MAX) + 1);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn codec_is_exact_for_little_endian_64_bit_size_t_and_u32_offsets() {
        let expected = vec![
            0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // w
            0x1f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // k
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // k-mer count
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // k-mer
            0x44, 0x33, 0x22, 0x11, // offset
            0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // position count
            0x88, 0x77, 0x66, 0x55, // position 0
            0xcc, 0xbb, 0xaa, 0x99, // position 1
        ];
        let encoded = codec_table().to_bytes(false).unwrap();
        assert_eq!(encoded, expected);
        assert_eq!(
            RB_KmerTable::from_bytes(&encoded, false).unwrap(),
            codec_table()
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn codec_is_exact_for_big_endian_64_bit_size_t_and_u32_offsets() {
        let expected = vec![
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, // w
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, // k
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, // k-mer count
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // k-mer
            0x11, 0x22, 0x33, 0x44, // offset
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, // position count
            0x55, 0x66, 0x77, 0x88, // position 0
            0x99, 0xaa, 0xbb, 0xcc, // position 1
        ];
        let encoded = codec_table().to_bytes(true).unwrap();
        assert_eq!(encoded, expected);
        assert_eq!(
            RB_KmerTable::from_bytes(&encoded, true).unwrap(),
            codec_table()
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn codec_is_exact_for_little_endian_64_bit_size_t_and_u64_offsets() {
        let expected = vec![
            0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // w
            0x1f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // k
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // k-mer count
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // k-mer
            0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // offset
            0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // position count
            0x00, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, // position 0
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // position 1
        ];
        let encoded = codec_table_u64().to_bytes(false).unwrap();
        assert_eq!(encoded, expected);
        assert_eq!(
            RB_KmerTable::<u64>::from_bytes(&encoded, false).unwrap(),
            codec_table_u64()
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn codec_is_exact_for_big_endian_64_bit_size_t_and_u64_offsets() {
        let expected = vec![
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, // w
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, // k
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, // k-mer count
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // k-mer
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, // offset
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, // position count
            0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, // position 0
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // position 1
        ];
        let encoded = codec_table_u64().to_bytes(true).unwrap();
        assert_eq!(encoded, expected);
        assert_eq!(
            RB_KmerTable::<u64>::from_bytes(&encoded, true).unwrap(),
            codec_table_u64()
        );
    }

    #[test]
    fn u64_lookup_and_alignment_positions_preserve_large_values() {
        let large_position = u64::from(u32::MAX) + 17;
        let table =
            RB_KmerTable::<u64>::from_parts_with_word(1, 1, vec![(0, 0)], vec![large_position]);
        let mut minimizers = Vec::new();
        let mut repeats = Vec::new();
        table
            .findRepeats(b"A", &mut minimizers, &mut repeats)
            .unwrap();
        assert_eq!(repeats, vec![0]);

        let mut position2d = Vec::new();
        let mut alignments = Vec::new();
        table
            .findAlignments(
                b"A",
                &mut minimizers,
                &mut position2d,
                &mut alignments,
                1000,
            )
            .unwrap();
        assert_eq!(
            alignments,
            vec![RB_Alignment {
                pos: large_position,
                off: 0,
                len: 1,
            }]
        );
    }

    #[test]
    fn minimizer_chooses_the_later_kmer_on_a_right_hand_tie() {
        assert_eq!(RB_Minimizer::get_minimizer(b"AA", 0, 2, 1).unwrap(), (0, 1));

        let mut minimizers = Vec::new();
        RB_Minimizer::get_minimizers(b"AAA", 2, 1, &mut minimizers).unwrap();
        assert_eq!(minimizers, vec![(0, 1), (0, 2)]);
    }

    #[test]
    fn kmer_input_uses_the_cxx_asc2dna_mapping() {
        assert_eq!(RB_Minimizer::get_kmer(b"ACGT", 0, 4).unwrap(), 0x1b);
        assert_eq!(RB_Minimizer::get_kmer(&[0, 1, 2, 3], 0, 4).unwrap(), 0x1b);
        assert_eq!(RB_Minimizer::get_kmer(b"AcGT", 0, 4).unwrap(), 0x1b);
        assert_eq!(RB_Minimizer::get_kmer(b"ACNT", 0, 4).unwrap(), 0x13);
        assert_eq!(RB_Minimizer::get_kmer(b"ACXT", 0, 4).unwrap(), 0x13);
    }

    #[test]
    fn find_alignments_merges_deduplicates_and_sorts_by_length_then_position() {
        let table = alignment_table();
        let mut minimizers = Vec::new();
        let mut position2d = Vec::new();
        let mut alignments = Vec::new();
        table
            .findAlignments(
                b"ACG",
                &mut minimizers,
                &mut position2d,
                &mut alignments,
                10,
            )
            .unwrap();

        assert_eq!(
            alignments,
            vec![
                RB_Alignment {
                    pos: 10,
                    off: 0,
                    len: 2,
                },
                RB_Alignment {
                    pos: 20,
                    off: 0,
                    len: 2,
                },
                RB_Alignment {
                    pos: 30,
                    off: 1,
                    len: 1,
                },
            ]
        );
    }

    #[test]
    fn find_alignments_honors_the_exact_maximum_boundary() {
        let table = alignment_table();
        let mut minimizers = Vec::new();
        let mut position2d = Vec::new();
        let mut alignments = Vec::new();

        table
            .findAlignments(b"ACG", &mut minimizers, &mut position2d, &mut alignments, 2)
            .unwrap();
        assert_eq!(
            alignments,
            vec![
                RB_Alignment {
                    pos: 10,
                    off: 0,
                    len: 1,
                },
                RB_Alignment {
                    pos: 20,
                    off: 0,
                    len: 1,
                },
            ]
        );

        table
            .findAlignments(b"ACG", &mut minimizers, &mut position2d, &mut alignments, 1)
            .unwrap();
        assert!(alignments.is_empty());
    }

    #[test]
    fn find_alignments_does_not_truncate_a_pass_that_crosses_the_maximum() {
        let table = RB_KmerTable::from_parts(1, 1, vec![(0, 0), (1, 1)], vec![100, 10, 20]);
        let mut minimizers = Vec::new();
        let mut position2d = Vec::new();
        let mut alignments = Vec::new();

        table
            .findAlignments(b"AC", &mut minimizers, &mut position2d, &mut alignments, 2)
            .unwrap();

        assert_eq!(alignments.len(), 3);
        assert_eq!(
            alignments,
            vec![
                RB_Alignment {
                    pos: 9,
                    off: 1,
                    len: 1,
                },
                RB_Alignment {
                    pos: 19,
                    off: 1,
                    len: 1,
                },
                RB_Alignment {
                    pos: 100,
                    off: 0,
                    len: 1,
                },
            ]
        );
    }

    #[test]
    fn find_repeats_uses_the_cpp_sort_sentinel_and_truncate_deduplication() {
        let table = RB_KmerTable::from_parts(1, 1, vec![(1, 7), (1, 7)], Vec::new());
        let mut minimizers = Vec::new();
        let mut repeats = Vec::new();
        table
            .findRepeats(b"C", &mut minimizers, &mut repeats)
            .unwrap();
        assert_eq!(repeats, vec![7]);
    }

    #[test]
    fn build_compacts_sorted_minimizers_across_sequence_base_offsets() {
        let mut table = RB_KmerTable::<u32>::new();
        table
            .build(&[b"ACGT".as_slice(), b"AC".as_slice()], 1, 2)
            .unwrap();

        assert_eq!(table.window(), 1);
        assert_eq!(table.k(), 2);
        assert_eq!(table.kmer_table(), &[(1, 0), (6, 2), (11, 3)]);
        assert_eq!(table.positions(), &[0, 4, 1, 2]);
    }
}
