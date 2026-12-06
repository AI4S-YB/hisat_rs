//! Repeat database codec and coordinate lookup.
//!
//! This is a mechanical generic port of the repeat data model and control flow
//! in `repeat.h`. Fields serialized as C++ `index_t` use the selected `u32` or
//! `u64` index word. Fixed `u16`, `u8`, and `uint64_t` fields retain their
//! original widths.

use crate::alt::{Endian, IndexWord};
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;
use std::ops::Range;

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct RepeatAllele {
    pub allele_pos: u16,
    pub allele_len: u16,
}

impl RepeatAllele {
    pub const fn new(allele_pos: u16, allele_len: u16) -> Self {
        Self {
            allele_pos,
            allele_len,
        }
    }

    pub fn compatible<I: IndexWord>(self, left: I, right: I) -> bool {
        let allele_pos = u64::from(self.allele_pos);
        left.into_u64() >= allele_pos && right.into_u64() <= allele_pos + u64::from(self.allele_len)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RepeatCoord<I: IndexWord = u32> {
    pub tid: I,
    pub toff: I,
    pub joined_off: I,
    pub fw: bool,
    pub allele_id: I,
}

impl<I: IndexWord> RepeatCoord<I> {
    pub const fn new_with_word(tid: I, toff: I, joined_off: I, fw: bool, allele_id: I) -> Self {
        Self {
            tid,
            toff,
            joined_off,
            fw,
            allele_id,
        }
    }
}

impl RepeatCoord<u32> {
    /// Backward-compatible small-index constructor.
    pub const fn new(tid: u32, toff: u32, joined_off: u32, fw: bool, allele_id: u32) -> Self {
        Self::new_with_word(tid, toff, joined_off, fw, allele_id)
    }
}

impl<I: IndexWord> Default for RepeatCoord<I> {
    fn default() -> Self {
        Self {
            tid: index_zero(),
            toff: index_zero(),
            joined_off: index_zero(),
            fw: false,
            allele_id: index_zero(),
        }
    }
}

impl<I: IndexWord> Ord for RepeatCoord<I> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.joined_off
            .into_u64()
            .cmp(&other.joined_off.into_u64())
            // C++ orders forward coordinates before reverse coordinates.
            .then_with(|| other.fw.cmp(&self.fw))
            .then_with(|| self.allele_id.into_u64().cmp(&other.allele_id.into_u64()))
    }
}

impl<I: IndexWord> PartialOrd for RepeatCoord<I> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repeat<I: IndexWord = u32> {
    pub rep_name: String,
    pub rep_id: I,
    pub rep_pos: I,
    pub rep_len: I,
    pub alleles: Vec<RepeatAllele>,
    pub positions: Vec<RepeatCoord<I>>,
}

impl<I: IndexWord> Default for Repeat<I> {
    fn default() -> Self {
        Self {
            rep_name: String::new(),
            rep_id: index_zero(),
            rep_pos: index_zero(),
            rep_len: index_zero(),
            alleles: Vec::new(),
            positions: Vec::new(),
        }
    }
}

impl<I: IndexWord> Repeat<I> {
    pub fn new(
        rep_name: String,
        rep_id: I,
        rep_pos: I,
        rep_len: I,
        alleles: Vec<RepeatAllele>,
        positions: Vec<RepeatCoord<I>>,
    ) -> Self {
        Self {
            rep_name,
            rep_id,
            rep_pos,
            rep_len,
            alleles,
            positions,
        }
    }
}

pub type RepeatCoordPair<I = u32> = (RepeatCoord<I>, RepeatCoord<I>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatDb<I: IndexWord = u32> {
    repeats: Vec<Repeat<I>>,
    repeat_map: Vec<Vec<(I, I)>>,
}

impl<I: IndexWord> Default for RepeatDb<I> {
    fn default() -> Self {
        Self {
            repeats: Vec::new(),
            repeat_map: Vec::new(),
        }
    }
}

#[allow(clippy::upper_case_acronyms)]
pub type RepeatDB<I = u32> = RepeatDb<I>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbsoluteOffsetTable {
    /// Absolute offset of the `index_t` table count.
    pub count_offset: usize,
    /// Absolute range occupied by the `u64` end-offset array.
    pub offsets_range: Range<usize>,
    /// Absolute range occupied by all table payloads.
    pub data_range: Range<usize>,
    /// Raw absolute `u64` end offsets from the file.
    pub end_offsets: Vec<u64>,
    /// Absolute half-open payload range for each group/table.
    pub ranges: Vec<Range<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRepeatSection<I: IndexWord = u32> {
    pub endian: Endian,
    /// Absolute offset immediately after the ALT/haplotype prefix.
    pub alt_haplotype_end: usize,
    pub repeat_lens: Vec<(I, I)>,
    pub included_repeat_lens: Vec<(I, I)>,
    pub include_repeat: Vec<bool>,
    pub repeat_db: RepeatDb<I>,
    pub repeat_groups: AbsoluteOffsetTable,
    /// Opaque k-mer table layout. No k-mer payload parsing is performed.
    pub kmer_tables: AbsoluteOffsetTable,
    pub repeat_lens_range: Range<usize>,
    pub repeat_db_range: Range<usize>,
    pub kmer_tail_range: Range<usize>,
    /// C++ seeks to this absolute position after the final k-mer table.
    pub seven_bytes_consumed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepeatError {
    Truncated {
        field: &'static str,
        offset: usize,
        needed: usize,
        remaining: usize,
    },
    InvalidEndianMarker {
        marker: [u8; 4],
    },
    InvalidReaderRange {
        start: usize,
        end: usize,
        file_len: usize,
    },
    InvalidHaplotypeRange {
        haplotype: u64,
        left: u64,
        right: u64,
    },
    CountByteSizeOverflow {
        field: &'static str,
        count: u64,
        element_width: usize,
    },
    AllocationFailed {
        field: &'static str,
        count: u64,
    },
    ZeroCount {
        field: &'static str,
    },
    IncludeMaskLengthMismatch {
        expected: usize,
        actual: usize,
    },
    CountMismatch {
        field: &'static str,
        expected: u64,
        actual: u64,
    },
    AbsoluteOffsetBeforeData {
        table: &'static str,
        index: usize,
        offset: u64,
        data_start: usize,
    },
    AbsoluteOffsetNotMonotonic {
        table: &'static str,
        index: usize,
        previous: u64,
        offset: u64,
    },
    AbsoluteOffsetBeyondFile {
        table: &'static str,
        index: usize,
        offset: u64,
        file_len: usize,
    },
    RepeatGroupTooShort {
        group: usize,
        range: Range<usize>,
    },
    RepeatGroupTrailingBytes {
        group: usize,
        offset: usize,
        end: usize,
    },
    InvalidAlleleId {
        repeat_index: u64,
        position_index: u64,
        allele_id: u64,
        allele_count: usize,
    },
    TooManyRepeats {
        count: usize,
    },
    InvalidRepeatIdOrder {
        repeat_index: usize,
        rep_id: u64,
        current_group: Option<u64>,
    },
    RepeatLengthOverflow {
        rep_id: u64,
        previous_end: u64,
        rep_len: u64,
    },
    InvalidRstartsLength {
        len: usize,
    },
    EmptyRstarts,
    InvalidRstartOrder {
        region: usize,
        lower: u64,
        upper: u64,
    },
    JoinedOffsetOutsideRstarts {
        joined_off: u64,
    },
    CoordinateUnderflow {
        field: &'static str,
        value: u64,
        subtrahend: u64,
    },
    CoordinateOverflow {
        field: &'static str,
        left: u64,
        right: u64,
    },
    AlleleOutsideRepeat {
        repeat_index: usize,
        allele_id: u64,
        allele_pos: u16,
        allele_len: u16,
        rep_len: u64,
    },
    QueryOutsideRepeat {
        repeat_index: u64,
        left: u64,
        right: u64,
        rep_len: u64,
    },
    InvalidQueryRange {
        left: u64,
        right: u64,
        strict: bool,
    },
    QueryLeftOutsideRepeatMap {
        rep_id: u64,
        left: u64,
    },
    CorruptRepeatMap {
        rep_id: u64,
        repeat_index: u64,
        repeat_count: usize,
    },
    PositionsNotSorted {
        repeat_index: usize,
        position_index: usize,
    },
}

impl fmt::Display for RepeatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated {
                field,
                offset,
                needed,
                remaining,
            } => write!(
                f,
                "truncated .7 {field} at byte {offset}: need {needed} bytes, have {remaining}"
            ),
            Self::InvalidEndianMarker { marker } => {
                write!(f, "invalid .7 endian marker {marker:02x?}")
            }
            Self::InvalidReaderRange {
                start,
                end,
                file_len,
            } => write!(
                f,
                "invalid .7 reader range {start}..{end} for file length {file_len}"
            ),
            Self::InvalidHaplotypeRange {
                haplotype,
                left,
                right,
            } => write!(
                f,
                "haplotype {haplotype} has left {left} greater than right {right}"
            ),
            Self::CountByteSizeOverflow {
                field,
                count,
                element_width,
            } => write!(
                f,
                "{field} count {count} times element width {element_width} does not fit usize"
            ),
            Self::AllocationFailed { field, count } => {
                write!(f, "could not reserve storage for {count} {field}")
            }
            Self::ZeroCount { field } => write!(f, "{field} must be greater than zero"),
            Self::IncludeMaskLengthMismatch { expected, actual } => write!(
                f,
                "repeat include mask has length {actual}; expected {expected}"
            ),
            Self::CountMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field} count is {actual}; expected {expected}"),
            Self::AbsoluteOffsetBeforeData {
                table,
                index,
                offset,
                data_start,
            } => write!(
                f,
                "{table} absolute end offset {index} is {offset}, before payload start {data_start}"
            ),
            Self::AbsoluteOffsetNotMonotonic {
                table,
                index,
                previous,
                offset,
            } => write!(
                f,
                "{table} absolute end offset {index} is {offset}, before previous end {previous}"
            ),
            Self::AbsoluteOffsetBeyondFile {
                table,
                index,
                offset,
                file_len,
            } => write!(
                f,
                "{table} absolute end offset {index} is {offset}, beyond file length {file_len}"
            ),
            Self::RepeatGroupTooShort { group, range } => write!(
                f,
                "repeat group {group} range {}..{} cannot contain its repeat count",
                range.start, range.end
            ),
            Self::RepeatGroupTrailingBytes { group, offset, end } => write!(
                f,
                "repeat group {group} ended at byte {offset}, but its absolute end offset is {end}"
            ),
            Self::InvalidAlleleId {
                repeat_index,
                position_index,
                allele_id,
                allele_count,
            } => write!(
                f,
                "repeat {repeat_index} position {position_index} uses allele ID {allele_id}, but only {allele_count} alleles exist"
            ),
            Self::TooManyRepeats { count } => {
                write!(
                    f,
                    "repeat count {count} does not fit the selected index word"
                )
            }
            Self::InvalidRepeatIdOrder {
                repeat_index,
                rep_id,
                current_group,
            } => write!(
                f,
                "repeat {repeat_index} has repID {rep_id}, incompatible with current compact group {current_group:?}"
            ),
            Self::RepeatLengthOverflow {
                rep_id,
                previous_end,
                rep_len,
            } => write!(
                f,
                "repeat group {rep_id} cumulative end {previous_end} + length {rep_len} overflows the selected index word"
            ),
            Self::InvalidRstartsLength { len } => {
                write!(f, "rstarts length {len} is not a multiple of three")
            }
            Self::EmptyRstarts => f.write_str("rstarts is empty but repeat positions exist"),
            Self::InvalidRstartOrder {
                region,
                lower,
                upper,
            } => write!(
                f,
                "rstarts region {region} has lower {lower} and non-greater upper {upper}"
            ),
            Self::JoinedOffsetOutsideRstarts { joined_off } => write!(
                f,
                "joined offset {joined_off} is outside the ranges described by rstarts"
            ),
            Self::CoordinateUnderflow {
                field,
                value,
                subtrahend,
            } => write!(
                f,
                "{field} value {value} cannot subtract correction {subtrahend}"
            ),
            Self::CoordinateOverflow { field, left, right } => {
                write!(
                    f,
                    "{field} addition {left} + {right} overflows the selected index word"
                )
            }
            Self::AlleleOutsideRepeat {
                repeat_index,
                allele_id,
                allele_pos,
                allele_len,
                rep_len,
            } => write!(
                f,
                "repeat {repeat_index} allele {allele_id} range {allele_pos}+{allele_len} exceeds repeat length {rep_len}"
            ),
            Self::QueryOutsideRepeat {
                repeat_index,
                left,
                right,
                rep_len,
            } => write!(
                f,
                "repeat {repeat_index} query range {left}..{right} exceeds repeat length {rep_len}"
            ),
            Self::InvalidQueryRange {
                left,
                right,
                strict,
            } => {
                let relation = if *strict { "less than" } else { "at most" };
                write!(f, "query left {left} must be {relation} right {right}")
            }
            Self::QueryLeftOutsideRepeatMap { rep_id, left } => write!(
                f,
                "query left {left} is at or beyond the end of repeat map {rep_id}"
            ),
            Self::CorruptRepeatMap {
                rep_id,
                repeat_index,
                repeat_count,
            } => write!(
                f,
                "repeat map {rep_id} points to repeat {repeat_index}, but only {repeat_count} repeats exist"
            ),
            Self::PositionsNotSorted {
                repeat_index,
                position_index,
            } => write!(
                f,
                "repeat {repeat_index} positions stop being joined-offset sorted at position {position_index}"
            ),
        }
    }
}

impl Error for RepeatError {}

impl<I: IndexWord> RepeatDb<I> {
    pub fn new(repeats: Vec<Repeat<I>>) -> Self {
        Self {
            repeats,
            repeat_map: Vec::new(),
        }
    }

    pub fn empty(&self) -> bool {
        self.repeats.is_empty()
    }

    pub fn repeats(&self) -> &[Repeat<I>] {
        &self.repeats
    }

    pub fn repeats_mut(&mut self) -> &mut Vec<Repeat<I>> {
        self.repeat_map.clear();
        &mut self.repeats
    }

    pub fn repeat_map(&self) -> &[Vec<(I, I)>] {
        &self.repeat_map
    }

    /// Build the cumulative repeat map and convert joined offsets to `tid` and
    /// `toff`, preserving the two C++ sort passes.
    pub fn construct(&mut self, rstarts: &[I]) -> Result<(), RepeatError> {
        if self.repeats.is_empty() {
            self.repeat_map.clear();
            return Ok(());
        }
        if rstarts.len() % 3 != 0 {
            return Err(RepeatError::InvalidRstartsLength { len: rstarts.len() });
        }

        let mut repeat_map: Vec<Vec<(I, I)>> = Vec::new();
        reserve(&mut repeat_map, self.repeats.len(), "repeat-map groups")?;

        for (repeat_index, repeat) in self.repeats.iter().enumerate() {
            let current_group = repeat_map
                .len()
                .checked_sub(1)
                .map(|value| index_from_usize(value, "repeat group"))
                .transpose()?;
            let new_group_id = index_from_usize(repeat_map.len(), "repeat group")?;
            if repeat.rep_id == new_group_id {
                repeat_map.push(Vec::new());
            } else if current_group != Some(repeat.rep_id) {
                return Err(RepeatError::InvalidRepeatIdOrder {
                    repeat_index,
                    rep_id: repeat.rep_id.into_u64(),
                    current_group: current_group.map(IndexWord::into_u64),
                });
            }

            let repeat_index_word = index_from_usize(repeat_index, "repeat index")?;
            let group = repeat_map
                .last_mut()
                .ok_or(RepeatError::InvalidRepeatIdOrder {
                    repeat_index,
                    rep_id: repeat.rep_id.into_u64(),
                    current_group: current_group.map(IndexWord::into_u64),
                })?;
            let end = group.last().map_or(repeat.rep_len, |entry| {
                index_wrapping_add(entry.0, repeat.rep_len)
            });
            reserve(group, 1, "repeat-map entries")?;
            group.push((end, repeat_index_word));
        }

        let position_count = self.repeats.iter().try_fold(0usize, |total, repeat| {
            total
                .checked_add(repeat.positions.len())
                .ok_or(RepeatError::TooManyRepeats { count: usize::MAX })
        })?;
        let _ = index_from_usize::<I>(position_count, "repeat position count")?;

        let mut joined_off_list: Vec<(RepeatCoord<I>, I)> = Vec::new();
        reserve(
            &mut joined_off_list,
            position_count,
            "joined repeat positions",
        )?;
        for repeat in &self.repeats {
            for position in &repeat.positions {
                let original_index =
                    index_from_usize(joined_off_list.len(), "joined repeat position index")?;
                joined_off_list.push((
                    RepeatCoord {
                        tid: index_zero(),
                        toff: index_zero(),
                        joined_off: position.joined_off,
                        fw: position.fw,
                        allele_id: position.allele_id,
                    },
                    original_index,
                ));
            }
        }

        joined_off_list.sort_unstable_by_key(|entry| entry.0.joined_off.into_u64());

        let rlen = rstarts.len() / 3;
        let mut position_index = 0usize;
        let mut region = 0usize;
        while position_index < joined_off_list.len() && region < rlen {
            let off = joined_off_list[position_index].0.joined_off;
            let lower = rstarts[region * 3];
            let upper = if region + 1 == rlen {
                index_max()
            } else {
                rstarts[(region + 1) * 3]
            };
            debug_assert!(upper.into_u64() > lower.into_u64());
            if off.into_u64() >= upper.into_u64() {
                region += 1;
                continue;
            }
            debug_assert!(off.into_u64() >= lower.into_u64());
            let toff = index_wrapping_add(index_wrapping_sub(off, lower), rstarts[region * 3 + 2]);
            joined_off_list[position_index].0.tid = rstarts[region * 3 + 1];
            joined_off_list[position_index].0.toff = toff;
            position_index += 1;
        }

        joined_off_list.sort_unstable_by_key(|entry| entry.1.into_u64());

        let mut flat_index = 0usize;
        let joined_off_count = joined_off_list.len();
        for (repeat_index, repeat) in self.repeats.iter().enumerate() {
            for (local_position_index, position) in repeat.positions.iter().enumerate() {
                let entry =
                    joined_off_list
                        .get_mut(flat_index)
                        .ok_or(RepeatError::CorruptRepeatMap {
                            rep_id: repeat.rep_id.into_u64(),
                            repeat_index: flat_index as u64,
                            repeat_count: joined_off_count,
                        })?;
                debug_assert_eq!(entry.0.joined_off, position.joined_off);
                let allele_index =
                    index_to_usize(entry.0.allele_id, "repeat allele ID").map_err(|_| {
                        RepeatError::InvalidAlleleId {
                            repeat_index: repeat_index as u64,
                            position_index: local_position_index as u64,
                            allele_id: entry.0.allele_id.into_u64(),
                            allele_count: repeat.alleles.len(),
                        }
                    })?;
                let allele =
                    repeat
                        .alleles
                        .get(allele_index)
                        .ok_or(RepeatError::InvalidAlleleId {
                            repeat_index: repeat_index as u64,
                            position_index: local_position_index as u64,
                            allele_id: entry.0.allele_id.into_u64(),
                            allele_count: repeat.alleles.len(),
                        })?;
                if entry.0.fw {
                    let allele_pos: I = index_from_u64(u64::from(allele.allele_pos));
                    entry.0.joined_off = index_wrapping_sub(entry.0.joined_off, allele_pos);
                    entry.0.toff = index_wrapping_sub(entry.0.toff, allele_pos);
                } else {
                    let allele_pos: I = index_from_u64(u64::from(allele.allele_pos));
                    let allele_len: I = index_from_u64(u64::from(allele.allele_len));
                    debug_assert!(
                        index_wrapping_add(allele_pos, allele_len).into_u64()
                            <= repeat.rep_len.into_u64()
                    );
                    let sub_len = index_wrapping_sub(
                        index_wrapping_sub(repeat.rep_len, allele_pos),
                        allele_len,
                    );
                    entry.0.joined_off = index_wrapping_sub(entry.0.joined_off, sub_len);
                    entry.0.toff = index_wrapping_sub(entry.0.toff, sub_len);
                }
                flat_index += 1;
            }
        }

        if flat_index != joined_off_list.len() {
            return Err(RepeatError::TooManyRepeats {
                count: joined_off_list.len(),
            });
        }

        flat_index = 0;
        for repeat in &mut self.repeats {
            for position in &mut repeat.positions {
                let converted =
                    joined_off_list
                        .get(flat_index)
                        .ok_or(RepeatError::CorruptRepeatMap {
                            rep_id: repeat.rep_id.into_u64(),
                            repeat_index: flat_index as u64,
                            repeat_count: joined_off_list.len(),
                        })?;
                *position = converted.0;
                flat_index += 1;
            }
        }

        self.repeat_map = repeat_map;
        Ok(())
    }

    pub fn repeat_exist(&self, rep_id: I, left: I, right: I) -> Result<bool, RepeatError> {
        if index_to_usize(rep_id, "repeat ID").map_or(true, |index| index >= self.repeat_map.len())
        {
            return Ok(false);
        }
        Ok(self.locate_repeat(rep_id, left, right)?.is_some())
    }

    pub fn get_coords(
        &self,
        rep_id: I,
        left: I,
        right: I,
        near_positions: &mut Vec<RepeatCoordPair<I>>,
        max_positions: I,
    ) -> Result<bool, RepeatError> {
        near_positions.clear();
        if index_to_usize(rep_id, "repeat ID").map_or(true, |index| index >= self.repeat_map.len())
        {
            return Ok(false);
        }
        let Some(located) = self.locate_repeat(rep_id, left, right)? else {
            return Ok(false);
        };
        let repeat = self.repeat_at(rep_id, located.repeat_index)?;

        for (position_index, position) in repeat.positions.iter().enumerate() {
            let allele = allele_at(repeat, located.repeat_index, position_index, position)?;
            if !allele.compatible(located.adj_left, located.adj_right) {
                continue;
            }
            let projected = project_coord(
                repeat,
                located.repeat_index,
                position,
                located.adj_left,
                located.adj_right,
            )?;
            reserve(near_positions, 1, "near repeat positions")?;
            near_positions.push((projected, RepeatCoord::default()));
            if reached_limit(near_positions.len(), max_positions) {
                break;
            }
        }

        Ok(!near_positions.is_empty())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_coords(
        &self,
        anchor_left: I,
        anchor_right: I,
        rep_id: I,
        left: I,
        right: I,
        near_positions: &mut Vec<RepeatCoordPair<I>>,
        max_positions: I,
        dist: I,
    ) -> Result<bool, RepeatError> {
        near_positions.clear();
        if index_to_usize(rep_id, "repeat ID").map_or(true, |index| index >= self.repeat_map.len())
        {
            return Ok(false);
        }
        let Some(located) = self.locate_repeat(rep_id, left, right)? else {
            return Ok(false);
        };
        let repeat = self.repeat_at(rep_id, located.repeat_index)?;
        let lower = if anchor_left.into_u64() >= dist.into_u64() {
            index_wrapping_sub(anchor_left, dist)
        } else {
            index_zero()
        };
        let mut position_index = lower_bound_joined_off(&repeat.positions, lower);
        while position_index < repeat.positions.len() {
            let position = &repeat.positions[position_index];
            let pos = index_wrapping_add(position.joined_off, located.adj_left);
            if index_wrapping_add(pos, dist).into_u64() < anchor_left.into_u64() {
                position_index += 1;
                continue;
            }
            if index_wrapping_add(anchor_right, dist).into_u64() < pos.into_u64() {
                break;
            }

            let allele = allele_at(repeat, located.repeat_index, position_index, position)?;
            if allele.compatible(located.adj_left, located.adj_right) {
                let projected = project_coord(
                    repeat,
                    located.repeat_index,
                    position,
                    located.adj_left,
                    located.adj_right,
                )?;
                reserve(near_positions, 1, "near repeat positions")?;
                near_positions.push((projected, RepeatCoord::default()));
                if reached_limit(near_positions.len(), max_positions) {
                    break;
                }
            }
            position_index += 1;
        }

        Ok(!near_positions.is_empty())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_common_coords(
        &self,
        rep_id: I,
        left: I,
        right: I,
        rep_id2: I,
        left2: I,
        right2: I,
        common_positions: &mut Vec<RepeatCoordPair<I>>,
        max_positions: I,
        dist: I,
    ) -> Result<bool, RepeatError> {
        common_positions.clear();
        if index_to_usize(rep_id, "repeat ID").map_or(true, |index| index >= self.repeat_map.len())
            || index_to_usize(rep_id2, "repeat ID")
                .map_or(true, |index| index >= self.repeat_map.len())
        {
            return Ok(false);
        }

        debug_assert!(left.into_u64() < right.into_u64());
        let Some(located) = self.locate_repeat(rep_id, left, right)? else {
            return Ok(false);
        };
        debug_assert!(left2.into_u64() < right2.into_u64());
        let Some(located2) = self.locate_repeat(rep_id2, left2, right2)? else {
            return Ok(false);
        };

        let repeat = self.repeat_at(rep_id, located.repeat_index)?;
        let repeat2 = self.repeat_at(rep_id2, located2.repeat_index)?;
        let mut jsave = 0usize;
        for (i, position) in repeat.positions.iter().enumerate() {
            let allele = allele_at(repeat, located.repeat_index, i, position)?;
            if !allele.compatible(located.adj_left, located.adj_right) {
                continue;
            }
            let i_pos = index_wrapping_add(position.joined_off, located.adj_left);
            let mut j = jsave;
            while j < repeat2.positions.len() {
                let position2 = &repeat2.positions[j];
                let j_pos = index_wrapping_add(position2.joined_off, located2.adj_left);
                if index_wrapping_add(j_pos, dist).into_u64() < i_pos.into_u64() {
                    jsave = j + 1;
                    j += 1;
                    continue;
                }
                if index_wrapping_add(i_pos, dist).into_u64() < j_pos.into_u64() {
                    break;
                }

                let allele2 = allele_at(repeat2, located2.repeat_index, j, position2)?;
                if allele2.compatible(located2.adj_left, located2.adj_right) {
                    let first = project_coord(
                        repeat,
                        located.repeat_index,
                        position,
                        located.adj_left,
                        located.adj_right,
                    )?;
                    let second = project_coord(
                        repeat2,
                        located2.repeat_index,
                        position2,
                        located2.adj_left,
                        located2.adj_right,
                    )?;
                    reserve(common_positions, 1, "common repeat positions")?;
                    common_positions.push((first, second));
                    if reached_limit(common_positions.len(), max_positions) {
                        break;
                    }
                }
                j += 1;
            }

            if reached_limit(common_positions.len(), max_positions) {
                break;
            }
        }

        Ok(!common_positions.is_empty())
    }

    fn locate_repeat(
        &self,
        rep_id: I,
        left: I,
        right: I,
    ) -> Result<Option<LocatedRepeat<I>>, RepeatError> {
        let map_index = index_to_usize(rep_id, "repeat ID").map_err(|_| {
            RepeatError::QueryLeftOutsideRepeatMap {
                rep_id: rep_id.into_u64(),
                left: left.into_u64(),
            }
        })?;
        let repeat_map =
            self.repeat_map
                .get(map_index)
                .ok_or(RepeatError::QueryLeftOutsideRepeatMap {
                    rep_id: rep_id.into_u64(),
                    left: left.into_u64(),
                })?;
        let key = (left, index_max());
        let repeat_map_index = lower_bound_pair(repeat_map, key);
        let Some(&(end, repeat_index)) = repeat_map.get(repeat_map_index) else {
            return Err(RepeatError::QueryLeftOutsideRepeatMap {
                rep_id: rep_id.into_u64(),
                left: left.into_u64(),
            });
        };
        if right.into_u64() > end.into_u64() {
            return Ok(None);
        }
        let previous_end = if repeat_map_index == 0 {
            index_zero()
        } else {
            repeat_map[repeat_map_index - 1].0
        };
        let adj_left = index_wrapping_sub(left, previous_end);
        let adj_right = index_wrapping_sub(right, previous_end);
        Ok(Some(LocatedRepeat {
            repeat_index,
            adj_left,
            adj_right,
        }))
    }

    fn repeat_at(&self, rep_id: I, repeat_index: I) -> Result<&Repeat<I>, RepeatError> {
        let index = index_to_usize(repeat_index, "repeat index").map_err(|_| {
            RepeatError::CorruptRepeatMap {
                rep_id: rep_id.into_u64(),
                repeat_index: repeat_index.into_u64(),
                repeat_count: self.repeats.len(),
            }
        })?;
        self.repeats
            .get(index)
            .ok_or(RepeatError::CorruptRepeatMap {
                rep_id: rep_id.into_u64(),
                repeat_index: repeat_index.into_u64(),
                repeat_count: self.repeats.len(),
            })
    }
}

#[derive(Debug, Copy, Clone)]
struct LocatedRepeat<I: IndexWord> {
    repeat_index: I,
    adj_left: I,
    adj_right: I,
}

/// Locate the repeat tail in a complete small-index `.7` file.
pub fn locate_repeat_section(seven: &[u8]) -> Result<(Endian, usize), RepeatError> {
    locate_repeat_section_with_word::<u32>(seven)
}

/// Locate the repeat tail using the C++ `index_t` width selected by `I`.
pub fn locate_repeat_section_with_word<I: IndexWord>(
    seven: &[u8],
) -> Result<(Endian, usize), RepeatError> {
    let mut reader = ByteReader::new(seven);
    let marker_bytes = reader.read(4, "endianness marker")?;
    let marker = [
        marker_bytes[0],
        marker_bytes[1],
        marker_bytes[2],
        marker_bytes[3],
    ];
    let endian = match marker {
        [1, 0, 0, 0] => Endian::Little,
        [0, 0, 0, 1] => Endian::Big,
        _ => return Err(RepeatError::InvalidEndianMarker { marker }),
    };

    let alt_count = reader.read_index::<I>(endian, "ALT count")?.into_u64();
    let alt_record_width = I::WIDTH
        .checked_mul(2)
        .and_then(|width| width.checked_add(12))
        .ok_or(RepeatError::CountByteSizeOverflow {
            field: "ALT record width",
            count: 1,
            element_width: I::WIDTH,
        })?;
    let alt_bytes = count_bytes("ALT records", alt_count, alt_record_width)?;
    reader.skip(alt_bytes, "ALT records")?;

    let haplotype_count = reader
        .read_index::<I>(endian, "haplotype count")?
        .into_u64();
    for haplotype in 0..haplotype_count {
        let left = reader.read_index::<I>(endian, "haplotype left")?.into_u64();
        let right = reader
            .read_index::<I>(endian, "haplotype right")?
            .into_u64();
        if left > right {
            return Err(RepeatError::InvalidHaplotypeRange {
                haplotype,
                left,
                right,
            });
        }
        let haplotype_alt_count = reader
            .read_index::<I>(endian, "haplotype ALT count")?
            .into_u64();
        let haplotype_alt_bytes =
            count_bytes("haplotype ALT indexes", haplotype_alt_count, I::WIDTH)?;
        reader.skip(haplotype_alt_bytes, "haplotype ALT indexes")?;
    }

    Ok((endian, reader.offset()))
}

/// Decode the repeat tail of a complete small-index `.rep.7.ht2` file.
pub fn decode_repeat_section(
    seven: &[u8],
    include_repeat: &[bool],
) -> Result<DecodedRepeatSection, RepeatError> {
    decode_repeat_section_with_word::<u32>(seven, include_repeat)
}

/// Decode the repeat tail using the C++ `index_t` width selected by `I`.
pub fn decode_repeat_section_with_word<I: IndexWord>(
    seven: &[u8],
    include_repeat: &[bool],
) -> Result<DecodedRepeatSection<I>, RepeatError> {
    let (endian, repeat_section_offset) = locate_repeat_section_with_word::<I>(seven)?;
    decode_repeat_section_at_with_word::<I>(seven, repeat_section_offset, endian, include_repeat)
}

/// Read the repeat-group length table that precedes RepeatDB in `.rep.7`.
pub fn read_repeat_lens(seven: &[u8]) -> Result<Vec<(u32, u32)>, RepeatError> {
    read_repeat_lens_with_word::<u32>(seven)
}

/// Read repeat-group lengths using the C++ `index_t` width selected by `I`.
pub fn read_repeat_lens_with_word<I: IndexWord>(seven: &[u8]) -> Result<Vec<(I, I)>, RepeatError> {
    let (endian, repeat_section_offset) = locate_repeat_section_with_word::<I>(seven)?;
    let mut reader = ByteReader::from_offset(seven, repeat_section_offset)?;
    let repeat_index_count = reader.read_index::<I>(endian, "repeat-index count")?;
    let repeat_index_count_u64 = repeat_index_count.into_u64();
    if repeat_index_count_u64 == 0 {
        return Err(RepeatError::ZeroCount {
            field: "repeat-index count",
        });
    }
    let repeat_index_count_usize = usize::try_from(repeat_index_count_u64).map_err(|_| {
        RepeatError::CountByteSizeOverflow {
            field: "repeat-index count",
            count: repeat_index_count_u64,
            element_width: 1,
        }
    })?;
    let repeat_lens_bytes =
        count_bytes("repeat length pairs", repeat_index_count_u64, I::WIDTH * 2)?;
    reader.ensure(repeat_lens_bytes, "repeat length pairs")?;
    let mut repeat_lens = Vec::new();
    reserve(
        &mut repeat_lens,
        repeat_index_count_usize,
        "repeat length pairs",
    )?;
    for _ in 0..repeat_index_count_u64 {
        repeat_lens.push((
            reader.read_index::<I>(endian, "minimum repeat length")?,
            reader.read_index::<I>(endian, "maximum repeat length")?,
        ));
    }
    Ok(repeat_lens)
}

/// Port of the active read-length selection loop in `gfm.h`.
pub fn select_repeat_groups<I: IndexWord>(
    repeat_lens: &[(I, I)],
    sorted_read_lens: &[usize],
) -> Vec<bool> {
    if sorted_read_lens.is_empty() {
        return vec![true; repeat_lens.len()];
    }

    let mut included = vec![false; repeat_lens.len()];
    let mut repeat_index = 0usize;
    let mut read_index = 0usize;
    while repeat_index < repeat_lens.len() && read_index < sorted_read_lens.len() {
        if repeat_lens[repeat_index].0.into_u64() >= sorted_read_lens[read_index] as u64 {
            included[repeat_index] = true;
            read_index += 1;
        } else {
            repeat_index += 1;
        }
    }
    if let Some(last) = included.last_mut() {
        *last = true;
    }
    included
}

/// Decode every repeat group in a complete small-index `.rep.7.ht2` file.
pub fn decode_all_repeat_groups(seven: &[u8]) -> Result<DecodedRepeatSection, RepeatError> {
    decode_all_repeat_groups_with_word::<u32>(seven)
}

/// Decode every repeat group using the C++ `index_t` width selected by `I`.
pub fn decode_all_repeat_groups_with_word<I: IndexWord>(
    seven: &[u8],
) -> Result<DecodedRepeatSection<I>, RepeatError> {
    let repeat_lens = read_repeat_lens_with_word::<I>(seven)?;
    decode_repeat_section_with_word::<I>(seven, &vec![true; repeat_lens.len()])
}

/// Decode a repeat tail at an absolute offset in the complete `.7` file.
///
/// Group and k-mer offsets in this format are absolute file offsets, so
/// `seven` must be the complete file rather than a sliced repeat payload.
pub fn decode_repeat_section_at(
    seven: &[u8],
    repeat_section_offset: usize,
    endian: Endian,
    include_repeat: &[bool],
) -> Result<DecodedRepeatSection, RepeatError> {
    decode_repeat_section_at_with_word::<u32>(seven, repeat_section_offset, endian, include_repeat)
}

/// Decode a repeat tail at an absolute offset using the selected `index_t` width.
pub fn decode_repeat_section_at_with_word<I: IndexWord>(
    seven: &[u8],
    repeat_section_offset: usize,
    endian: Endian,
    include_repeat: &[bool],
) -> Result<DecodedRepeatSection<I>, RepeatError> {
    let mut reader = ByteReader::from_offset(seven, repeat_section_offset)?;
    let repeat_lens_start = reader.offset();
    let repeat_index_count = reader.read_index::<I>(endian, "repeat-index count")?;
    let repeat_index_count_u64 = repeat_index_count.into_u64();
    if repeat_index_count_u64 == 0 {
        return Err(RepeatError::ZeroCount {
            field: "repeat-index count",
        });
    }
    let repeat_index_count_usize = usize::try_from(repeat_index_count_u64).map_err(|_| {
        RepeatError::CountByteSizeOverflow {
            field: "repeat-index count",
            count: repeat_index_count_u64,
            element_width: 1,
        }
    })?;
    if include_repeat.len() != repeat_index_count_usize {
        return Err(RepeatError::IncludeMaskLengthMismatch {
            expected: repeat_index_count_usize,
            actual: include_repeat.len(),
        });
    }

    let repeat_lens_bytes =
        count_bytes("repeat length pairs", repeat_index_count_u64, I::WIDTH * 2)?;
    reader.ensure(repeat_lens_bytes, "repeat length pairs")?;
    let mut repeat_lens = Vec::new();
    reserve(
        &mut repeat_lens,
        repeat_index_count_usize,
        "repeat length pairs",
    )?;
    for _ in 0..repeat_index_count_u64 {
        repeat_lens.push((
            reader.read_index::<I>(endian, "minimum repeat length")?,
            reader.read_index::<I>(endian, "maximum repeat length")?,
        ));
    }
    let repeat_db_start = reader.offset();

    let repeat_group_count = reader.read_index::<I>(endian, "repeat-group count")?;
    let repeat_group_count_u64 = repeat_group_count.into_u64();
    if repeat_group_count_u64 == 0 {
        return Err(RepeatError::ZeroCount {
            field: "repeat-group count",
        });
    }
    if repeat_group_count != repeat_index_count {
        return Err(RepeatError::CountMismatch {
            field: "repeat-group",
            expected: repeat_index_count_u64,
            actual: repeat_group_count_u64,
        });
    }
    let repeat_group_count_usize = usize::try_from(repeat_group_count_u64).map_err(|_| {
        RepeatError::CountByteSizeOverflow {
            field: "repeat-group count",
            count: repeat_group_count_u64,
            element_width: 1,
        }
    })?;
    let repeat_group_offsets_start = reader.offset();
    let repeat_group_offsets_bytes =
        count_bytes("repeat-group absolute offsets", repeat_group_count_u64, 8)?;
    reader.ensure(repeat_group_offsets_bytes, "repeat-group absolute offsets")?;
    let mut repeat_group_end_offsets = Vec::new();
    reserve(
        &mut repeat_group_end_offsets,
        repeat_group_count_usize,
        "repeat-group offsets",
    )?;
    for _ in 0..repeat_group_count_u64 {
        repeat_group_end_offsets.push(reader.read_u64(endian, "repeat-group absolute end")?);
    }
    let repeat_group_offsets_end = reader.offset();
    let repeat_group_data_start = reader.offset();
    let repeat_group_ranges = absolute_ranges(
        seven.len(),
        "repeat group",
        repeat_group_data_start,
        &repeat_group_end_offsets,
    )?;
    for (group, range) in repeat_group_ranges.iter().enumerate() {
        if range.end - range.start < I::WIDTH {
            return Err(RepeatError::RepeatGroupTooShort {
                group,
                range: range.clone(),
            });
        }
    }
    let repeat_db_end =
        repeat_group_ranges
            .last()
            .map(|range| range.end)
            .ok_or(RepeatError::ZeroCount {
                field: "repeat-group count",
            })?;

    let mut repeats = Vec::new();
    let mut compact_rep_id = index_zero::<I>();
    for (group, range) in repeat_group_ranges.iter().enumerate() {
        if !include_repeat[group] {
            continue;
        }
        let mut group_reader = ByteReader::bounded(seven, range.start, range.end)?;
        let repeat_count = group_reader.read_index::<I>(endian, "group repeat count")?;
        let repeat_count_u64 = repeat_count.into_u64();
        let minimum_repeat_bytes =
            count_bytes("minimum repeat records", repeat_count_u64, I::WIDTH * 5)?;
        group_reader.ensure(minimum_repeat_bytes, "minimum repeat records")?;
        let repeat_count_usize =
            usize::try_from(repeat_count_u64).map_err(|_| RepeatError::CountByteSizeOverflow {
                field: "group repeat count",
                count: repeat_count_u64,
                element_width: 1,
            })?;
        let new_repeat_count = repeats
            .len()
            .checked_add(repeat_count_usize)
            .ok_or(RepeatError::TooManyRepeats { count: usize::MAX })?;
        let _ = index_from_usize::<I>(new_repeat_count, "repeat count")?;
        reserve(&mut repeats, repeat_count_usize, "repeats")?;
        for _ in 0..repeat_count_u64 {
            let repeat_index = index_from_usize(repeats.len(), "repeat index")?;
            repeats.push(read_repeat(
                &mut group_reader,
                endian,
                compact_rep_id,
                repeat_index,
            )?);
        }
        if group_reader.offset() != range.end {
            return Err(RepeatError::RepeatGroupTrailingBytes {
                group,
                offset: group_reader.offset(),
                end: range.end,
            });
        }
        compact_rep_id = index_wrapping_add(compact_rep_id, index_from_u64(1));
    }

    let mut kmer_reader = ByteReader::from_offset(seven, repeat_db_end)?;
    let kmer_count_offset = kmer_reader.offset();
    let kmer_table_count = kmer_reader.read_index::<I>(endian, "k-mer table count")?;
    let kmer_table_count_u64 = kmer_table_count.into_u64();
    if kmer_table_count != repeat_index_count {
        return Err(RepeatError::CountMismatch {
            field: "k-mer table",
            expected: repeat_index_count_u64,
            actual: kmer_table_count_u64,
        });
    }
    let kmer_count_usize =
        usize::try_from(kmer_table_count_u64).map_err(|_| RepeatError::CountByteSizeOverflow {
            field: "k-mer table count",
            count: kmer_table_count_u64,
            element_width: 1,
        })?;
    let kmer_offsets_start = kmer_reader.offset();
    let kmer_offsets_bytes = count_bytes("k-mer table absolute offsets", kmer_table_count_u64, 8)?;
    kmer_reader.ensure(kmer_offsets_bytes, "k-mer table absolute offsets")?;
    let mut kmer_end_offsets = Vec::new();
    reserve(
        &mut kmer_end_offsets,
        kmer_count_usize,
        "k-mer table offsets",
    )?;
    for _ in 0..kmer_table_count_u64 {
        kmer_end_offsets.push(kmer_reader.read_u64(endian, "k-mer table absolute end")?);
    }
    let kmer_offsets_end = kmer_reader.offset();
    let kmer_data_start = kmer_reader.offset();
    let kmer_ranges = absolute_ranges(
        seven.len(),
        "k-mer table",
        kmer_data_start,
        &kmer_end_offsets,
    )?;
    let kmer_end = kmer_ranges
        .last()
        .map(|range| range.end)
        .ok_or(RepeatError::ZeroCount {
            field: "k-mer table count",
        })?;

    let included_count = include_repeat.iter().filter(|&&included| included).count();
    let mut included_repeat_lens = Vec::new();
    reserve(
        &mut included_repeat_lens,
        included_count,
        "included repeat length pairs",
    )?;
    for (&lens, &included) in repeat_lens.iter().zip(include_repeat) {
        if included {
            included_repeat_lens.push(lens);
        }
    }
    let mut include_repeat_copy = Vec::new();
    reserve(
        &mut include_repeat_copy,
        include_repeat.len(),
        "repeat include mask",
    )?;
    include_repeat_copy.extend_from_slice(include_repeat);
    let repeat_groups = AbsoluteOffsetTable {
        count_offset: repeat_db_start,
        offsets_range: repeat_group_offsets_start..repeat_group_offsets_end,
        data_range: repeat_group_data_start..repeat_db_end,
        end_offsets: repeat_group_end_offsets,
        ranges: repeat_group_ranges,
    };
    let kmer_tables = AbsoluteOffsetTable {
        count_offset: kmer_count_offset,
        offsets_range: kmer_offsets_start..kmer_offsets_end,
        data_range: kmer_data_start..kmer_end,
        end_offsets: kmer_end_offsets,
        ranges: kmer_ranges,
    };

    Ok(DecodedRepeatSection {
        endian,
        alt_haplotype_end: repeat_section_offset,
        repeat_lens,
        included_repeat_lens,
        include_repeat: include_repeat_copy,
        repeat_db: RepeatDb::new(repeats),
        repeat_groups,
        kmer_tables,
        repeat_lens_range: repeat_lens_start..repeat_db_start,
        repeat_db_range: repeat_db_start..repeat_db_end,
        kmer_tail_range: kmer_count_offset..kmer_end,
        seven_bytes_consumed: kmer_end,
    })
}

fn read_repeat<I: IndexWord>(
    reader: &mut ByteReader<'_>,
    endian: Endian,
    compact_rep_id: I,
    repeat_index: I,
) -> Result<Repeat<I>, RepeatError> {
    let _serialized_rep_id = reader.read_index::<I>(endian, "repeat ID")?;
    let rep_pos = reader.read_index::<I>(endian, "repeat position")?;
    let rep_len = reader.read_index::<I>(endian, "repeat length")?;
    let allele_count = reader.read_index::<I>(endian, "repeat allele count")?;
    let allele_count_u64 = allele_count.into_u64();
    let allele_bytes = count_bytes("repeat alleles", allele_count_u64, 4)?;
    let alleles_and_position_count =
        allele_bytes
            .checked_add(I::WIDTH)
            .ok_or(RepeatError::CountByteSizeOverflow {
                field: "repeat alleles and position count",
                count: allele_count_u64,
                element_width: 4,
            })?;
    reader.ensure(alleles_and_position_count, "repeat alleles")?;
    let allele_count_usize =
        usize::try_from(allele_count_u64).map_err(|_| RepeatError::CountByteSizeOverflow {
            field: "repeat allele count",
            count: allele_count_u64,
            element_width: 1,
        })?;
    let mut alleles = Vec::new();
    reserve(&mut alleles, allele_count_usize, "repeat alleles")?;
    for _ in 0..allele_count_u64 {
        alleles.push(RepeatAllele {
            allele_pos: reader.read_u16(endian, "repeat allele position")?,
            allele_len: reader.read_u16(endian, "repeat allele length")?,
        });
    }

    let position_count = reader.read_index::<I>(endian, "repeat position count")?;
    let position_count_u64 = position_count.into_u64();
    let position_bytes = count_bytes("repeat positions", position_count_u64, I::WIDTH * 2 + 1)?;
    reader.ensure(position_bytes, "repeat positions")?;
    let position_count_usize =
        usize::try_from(position_count_u64).map_err(|_| RepeatError::CountByteSizeOverflow {
            field: "repeat position count",
            count: position_count_u64,
            element_width: 1,
        })?;
    let mut positions = Vec::new();
    reserve(&mut positions, position_count_usize, "repeat positions")?;
    for position_index in 0..position_count_u64 {
        let joined_off = reader.read_index::<I>(endian, "repeat joined offset")?;
        let fw = reader.read_u8("repeat orientation")? != 0;
        let allele_id = reader.read_index::<I>(endian, "repeat allele ID")?;
        if index_to_usize(allele_id, "repeat allele ID")
            .map_or(true, |index| index >= alleles.len())
        {
            return Err(RepeatError::InvalidAlleleId {
                repeat_index: repeat_index.into_u64(),
                position_index,
                allele_id: allele_id.into_u64(),
                allele_count: alleles.len(),
            });
        }
        positions.push(RepeatCoord {
            tid: index_zero(),
            toff: index_zero(),
            joined_off,
            fw,
            allele_id,
        });
    }

    Ok(Repeat {
        rep_name: String::new(),
        rep_id: compact_rep_id,
        rep_pos,
        rep_len,
        alleles,
        positions,
    })
}

fn absolute_ranges(
    file_len: usize,
    table: &'static str,
    data_start: usize,
    end_offsets: &[u64],
) -> Result<Vec<Range<usize>>, RepeatError> {
    let mut ranges = Vec::new();
    reserve(&mut ranges, end_offsets.len(), "absolute offset ranges")?;
    let data_start_u64 =
        u64::try_from(data_start).map_err(|_| RepeatError::CountByteSizeOverflow {
            field: "absolute data start",
            count: data_start as u64,
            element_width: 1,
        })?;
    let mut previous = data_start_u64;
    for (index, &offset) in end_offsets.iter().enumerate() {
        if index == 0 && offset < data_start_u64 {
            return Err(RepeatError::AbsoluteOffsetBeforeData {
                table,
                index,
                offset,
                data_start,
            });
        }
        if offset < previous {
            return Err(RepeatError::AbsoluteOffsetNotMonotonic {
                table,
                index,
                previous,
                offset,
            });
        }
        if offset > file_len as u64 {
            return Err(RepeatError::AbsoluteOffsetBeyondFile {
                table,
                index,
                offset,
                file_len,
            });
        }
        let start =
            usize::try_from(previous).map_err(|_| RepeatError::AbsoluteOffsetBeyondFile {
                table,
                index,
                offset: previous,
                file_len,
            })?;
        let end = usize::try_from(offset).map_err(|_| RepeatError::AbsoluteOffsetBeyondFile {
            table,
            index,
            offset,
            file_len,
        })?;
        ranges.push(start..end);
        previous = offset;
    }
    Ok(ranges)
}

fn lower_bound_pair<I: IndexWord>(entries: &[(I, I)], key: (I, I)) -> usize {
    let mut lo = 0usize;
    let mut hi = entries.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if index_pair_cmp(entries[mid], key) == Ordering::Less {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn lower_bound_joined_off<I: IndexWord>(positions: &[RepeatCoord<I>], joined_off: I) -> usize {
    let key = RepeatCoord {
        joined_off,
        ..RepeatCoord::default()
    };
    let mut lo = 0usize;
    let mut hi = positions.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if positions[mid] < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn allele_at<'a, I: IndexWord>(
    repeat: &'a Repeat<I>,
    repeat_index: I,
    position_index: usize,
    position: &RepeatCoord<I>,
) -> Result<&'a RepeatAllele, RepeatError> {
    let allele_index = index_to_usize(position.allele_id, "repeat allele ID").map_err(|_| {
        RepeatError::InvalidAlleleId {
            repeat_index: repeat_index.into_u64(),
            position_index: position_index as u64,
            allele_id: position.allele_id.into_u64(),
            allele_count: repeat.alleles.len(),
        }
    })?;
    repeat
        .alleles
        .get(allele_index)
        .ok_or(RepeatError::InvalidAlleleId {
            repeat_index: repeat_index.into_u64(),
            position_index: position_index as u64,
            allele_id: position.allele_id.into_u64(),
            allele_count: repeat.alleles.len(),
        })
}

fn project_coord<I: IndexWord>(
    repeat: &Repeat<I>,
    _repeat_index: I,
    position: &RepeatCoord<I>,
    adj_left: I,
    adj_right: I,
) -> Result<RepeatCoord<I>, RepeatError> {
    let offset = if position.fw {
        adj_left
    } else {
        let len = index_wrapping_sub(adj_right, adj_left);
        debug_assert!(index_wrapping_add(adj_left, len).into_u64() <= repeat.rep_len.into_u64());
        index_wrapping_sub(index_wrapping_sub(repeat.rep_len, adj_left), len)
    };
    let mut projected = *position;
    projected.joined_off = index_wrapping_add(projected.joined_off, offset);
    projected.toff = index_wrapping_add(projected.toff, offset);
    Ok(projected)
}

fn reached_limit<I: IndexWord>(len: usize, max_positions: I) -> bool {
    len as u64 >= max_positions.into_u64()
}

fn index_zero<I: IndexWord>() -> I {
    I::from_u64(0).expect("zero fits every index word")
}

fn index_max<I: IndexWord>() -> I {
    index_from_u64(match I::WIDTH {
        4 => u64::from(u32::MAX),
        8 => u64::MAX,
        width => panic!("unsupported index word width {width}"),
    })
}

fn index_from_u64<I: IndexWord>(value: u64) -> I {
    I::from_u64(value).expect("value is known to fit the selected index word")
}

fn index_from_usize<I: IndexWord>(value: usize, _field: &'static str) -> Result<I, RepeatError> {
    I::from_u64(value as u64).ok_or(RepeatError::TooManyRepeats { count: value })
}

fn index_to_usize<I: IndexWord>(value: I, field: &'static str) -> Result<usize, RepeatError> {
    usize::try_from(value.into_u64()).map_err(|_| RepeatError::CountByteSizeOverflow {
        field,
        count: value.into_u64(),
        element_width: I::WIDTH,
    })
}

fn index_wrapping_add<I: IndexWord>(left: I, right: I) -> I {
    let value = match I::WIDTH {
        4 => u64::from((left.into_u64() as u32).wrapping_add(right.into_u64() as u32)),
        8 => left.into_u64().wrapping_add(right.into_u64()),
        width => panic!("unsupported index word width {width}"),
    };
    index_from_u64(value)
}

fn index_wrapping_sub<I: IndexWord>(left: I, right: I) -> I {
    let value = match I::WIDTH {
        4 => u64::from((left.into_u64() as u32).wrapping_sub(right.into_u64() as u32)),
        8 => left.into_u64().wrapping_sub(right.into_u64()),
        width => panic!("unsupported index word width {width}"),
    };
    index_from_u64(value)
}

fn index_pair_cmp<I: IndexWord>(left: (I, I), right: (I, I)) -> Ordering {
    left.0
        .into_u64()
        .cmp(&right.0.into_u64())
        .then_with(|| left.1.into_u64().cmp(&right.1.into_u64()))
}

fn count_bytes(
    field: &'static str,
    count: u64,
    element_width: usize,
) -> Result<usize, RepeatError> {
    let count = usize::try_from(count).map_err(|_| RepeatError::CountByteSizeOverflow {
        field,
        count,
        element_width,
    })?;
    count
        .checked_mul(element_width)
        .ok_or(RepeatError::CountByteSizeOverflow {
            field,
            count: count as u64,
            element_width,
        })
}

fn reserve<T>(
    values: &mut Vec<T>,
    additional: usize,
    field: &'static str,
) -> Result<(), RepeatError> {
    values
        .try_reserve_exact(additional)
        .map_err(|_| RepeatError::AllocationFailed {
            field,
            count: additional as u64,
        })
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    offset: usize,
    end: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            offset: 0,
            end: bytes.len(),
        }
    }

    fn from_offset(bytes: &'a [u8], offset: usize) -> Result<Self, RepeatError> {
        Self::bounded(bytes, offset, bytes.len())
    }

    fn bounded(bytes: &'a [u8], start: usize, end: usize) -> Result<Self, RepeatError> {
        if start > end || end > bytes.len() {
            return Err(RepeatError::InvalidReaderRange {
                start,
                end,
                file_len: bytes.len(),
            });
        }
        Ok(Self {
            bytes,
            offset: start,
            end,
        })
    }

    fn offset(&self) -> usize {
        self.offset
    }

    fn remaining(&self) -> usize {
        self.end - self.offset
    }

    fn ensure(&self, needed: usize, field: &'static str) -> Result<(), RepeatError> {
        let remaining = self.remaining();
        if remaining < needed {
            Err(RepeatError::Truncated {
                field,
                offset: self.offset,
                needed,
                remaining,
            })
        } else {
            Ok(())
        }
    }

    fn read(&mut self, needed: usize, field: &'static str) -> Result<&'a [u8], RepeatError> {
        self.ensure(needed, field)?;
        let start = self.offset;
        self.offset += needed;
        Ok(&self.bytes[start..self.offset])
    }

    fn skip(&mut self, needed: usize, field: &'static str) -> Result<(), RepeatError> {
        self.read(needed, field).map(|_| ())
    }

    fn read_u8(&mut self, field: &'static str) -> Result<u8, RepeatError> {
        Ok(self.read(1, field)?[0])
    }

    fn read_u16(&mut self, endian: Endian, field: &'static str) -> Result<u16, RepeatError> {
        let bytes = self.read(2, field)?;
        let bytes = [bytes[0], bytes[1]];
        Ok(match endian {
            Endian::Little => u16::from_le_bytes(bytes),
            Endian::Big => u16::from_be_bytes(bytes),
        })
    }

    fn read_index<I: IndexWord>(
        &mut self,
        endian: Endian,
        field: &'static str,
    ) -> Result<I, RepeatError> {
        let bytes = self.read(I::WIDTH, field)?;
        Ok(I::decode(bytes, endian))
    }

    fn read_u64(&mut self, endian: Endian, field: &'static str) -> Result<u64, RepeatError> {
        let bytes = self.read(8, field)?;
        let bytes = [
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ];
        Ok(match endian {
            Endian::Little => u64::from_le_bytes(bytes),
            Endian::Big => u64::from_be_bytes(bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u16(output: &mut Vec<u8>, value: u16, endian: Endian) {
        output.extend_from_slice(&match endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        });
    }

    fn write_u32(output: &mut Vec<u8>, value: u32, endian: Endian) {
        output.extend_from_slice(&match endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        });
    }

    fn write_u64(output: &mut Vec<u8>, value: u64, endian: Endian) {
        output.extend_from_slice(&match endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        });
    }

    fn write_index<I: IndexWord>(output: &mut Vec<u8>, value: I, endian: Endian) {
        value.encode(endian, output);
    }

    fn patch_u64(output: &mut [u8], offset: usize, value: u64, endian: Endian) {
        let bytes = match endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        };
        output[offset..offset + 8].copy_from_slice(&bytes);
    }

    fn encode_repeat<I: IndexWord>(output: &mut Vec<u8>, repeat: &Repeat<I>, endian: Endian) {
        write_index(output, repeat.rep_id, endian);
        write_index(output, repeat.rep_pos, endian);
        write_index(output, repeat.rep_len, endian);
        write_index(
            output,
            I::from_u64(repeat.alleles.len() as u64).unwrap(),
            endian,
        );
        for allele in &repeat.alleles {
            write_u16(output, allele.allele_pos, endian);
            write_u16(output, allele.allele_len, endian);
        }
        write_index(
            output,
            I::from_u64(repeat.positions.len() as u64).unwrap(),
            endian,
        );
        for position in &repeat.positions {
            write_index(output, position.joined_off, endian);
            output.push(u8::from(position.fw));
            write_index(output, position.allele_id, endian);
        }
    }

    fn encode_file(
        endian: Endian,
        repeat_lens: &[(u32, u32)],
        groups: &[Vec<Repeat>],
        kmer_payloads: &[Vec<u8>],
    ) -> Vec<u8> {
        encode_file_with_word(endian, repeat_lens, groups, kmer_payloads)
    }

    fn encode_file_with_word<I: IndexWord>(
        endian: Endian,
        repeat_lens: &[(I, I)],
        groups: &[Vec<Repeat<I>>],
        kmer_payloads: &[Vec<u8>],
    ) -> Vec<u8> {
        assert_eq!(repeat_lens.len(), groups.len());
        assert_eq!(repeat_lens.len(), kmer_payloads.len());

        let mut output = Vec::new();
        output.extend_from_slice(&match endian {
            Endian::Little => 1i32.to_le_bytes(),
            Endian::Big => 1i32.to_be_bytes(),
        });

        // One fixed-width ALT and one haplotype make the repeat offset nonzero
        // and exercise locating the repeat tail after both preceding sections.
        write_index(&mut output, I::from_u64(1).unwrap(), endian);
        write_index(&mut output, I::from_u64(17).unwrap(), endian);
        write_u32(&mut output, 1, endian);
        write_index(&mut output, I::from_u64(1).unwrap(), endian);
        write_u64(&mut output, 3, endian);
        write_index(&mut output, I::from_u64(1).unwrap(), endian);
        write_index(&mut output, I::from_u64(10).unwrap(), endian);
        write_index(&mut output, I::from_u64(20).unwrap(), endian);
        write_index(&mut output, I::from_u64(1).unwrap(), endian);
        write_index(&mut output, I::from_u64(0).unwrap(), endian);

        write_index(
            &mut output,
            I::from_u64(repeat_lens.len() as u64).unwrap(),
            endian,
        );
        for &(minimum, maximum) in repeat_lens {
            write_index(&mut output, minimum, endian);
            write_index(&mut output, maximum, endian);
        }

        write_index(
            &mut output,
            I::from_u64(groups.len() as u64).unwrap(),
            endian,
        );
        let group_offset_slots = output.len();
        for _ in groups {
            write_u64(&mut output, 0, endian);
        }
        let mut group_ends = Vec::new();
        for group in groups {
            write_index(
                &mut output,
                I::from_u64(group.len() as u64).unwrap(),
                endian,
            );
            for repeat in group {
                encode_repeat(&mut output, repeat, endian);
            }
            group_ends.push(output.len() as u64);
        }
        for (index, &end) in group_ends.iter().enumerate() {
            patch_u64(&mut output, group_offset_slots + index * 8, end, endian);
        }

        write_index(
            &mut output,
            I::from_u64(kmer_payloads.len() as u64).unwrap(),
            endian,
        );
        let kmer_offset_slots = output.len();
        for _ in kmer_payloads {
            write_u64(&mut output, 0, endian);
        }
        let mut kmer_ends = Vec::new();
        for payload in kmer_payloads {
            output.extend_from_slice(payload);
            kmer_ends.push(output.len() as u64);
        }
        for (index, &end) in kmer_ends.iter().enumerate() {
            patch_u64(&mut output, kmer_offset_slots + index * 8, end, endian);
        }

        output
    }

    fn encoded_repeat(serialized_rep_id: u32, joined_off: u32) -> Repeat {
        Repeat::new(
            String::new(),
            serialized_rep_id,
            7,
            40,
            vec![RepeatAllele::new(3, 20)],
            vec![RepeatCoord::new(0, 0, joined_off, true, 0)],
        )
    }

    fn encoded_repeat_u64(serialized_rep_id: u64, joined_off: u64) -> Repeat<u64> {
        Repeat::new(
            String::new(),
            serialized_rep_id,
            u64::from(u32::MAX) + 7,
            u64::from(u32::MAX) + 40,
            vec![RepeatAllele::new(3, 20)],
            vec![RepeatCoord::new_with_word(0, 0, joined_off, true, 0)],
        )
    }

    #[test]
    fn decodes_small_repeat_tail_in_both_endian_orders() {
        for endian in [Endian::Little, Endian::Big] {
            let file = encode_file(
                endian,
                &[(20, 40)],
                &[vec![encoded_repeat(19, 1234)]],
                &[vec![0xaa, 0xbb, 0xcc]],
            );
            let decoded = decode_repeat_section(&file, &[true]).unwrap();
            assert_eq!(decode_all_repeat_groups(&file).unwrap(), decoded);

            assert_eq!(decoded.endian, endian);
            assert_eq!(decoded.alt_haplotype_end, 48);
            assert_eq!(decoded.repeat_lens, vec![(20, 40)]);
            assert_eq!(decoded.repeat_db.repeats().len(), 1);
            let repeat = &decoded.repeat_db.repeats()[0];
            assert_eq!(repeat.rep_id, 0);
            assert_eq!(repeat.rep_pos, 7);
            assert_eq!(repeat.rep_len, 40);
            assert_eq!(repeat.alleles, vec![RepeatAllele::new(3, 20)]);
            assert_eq!(repeat.positions[0].joined_off, 1234);
            assert_eq!(
                &file[decoded.kmer_tables.ranges[0].clone()],
                &[0xaa, 0xbb, 0xcc]
            );
            assert_eq!(decoded.seven_bytes_consumed, file.len());
        }
    }

    #[test]
    fn decodes_large_repeat_tail_in_both_endian_orders() {
        let minimum = u64::from(u32::MAX) + 20;
        let maximum = u64::from(u32::MAX) + 40;
        let joined_off = u64::from(u32::MAX) + 1234;
        for endian in [Endian::Little, Endian::Big] {
            let file = encode_file_with_word(
                endian,
                &[(minimum, maximum)],
                &[vec![encoded_repeat_u64(19, joined_off)]],
                &[vec![0xaa, 0xbb, 0xcc]],
            );
            let decoded = decode_repeat_section_with_word::<u64>(&file, &[true]).unwrap();
            assert_eq!(
                decode_all_repeat_groups_with_word::<u64>(&file).unwrap(),
                decoded
            );

            assert_eq!(decoded.endian, endian);
            assert_eq!(decoded.alt_haplotype_end, 80);
            assert_eq!(decoded.repeat_lens, vec![(minimum, maximum)]);
            assert_eq!(
                read_repeat_lens_with_word::<u64>(&file).unwrap(),
                decoded.repeat_lens
            );
            let repeat = &decoded.repeat_db.repeats()[0];
            assert_eq!(repeat.rep_id, 0);
            assert_eq!(repeat.rep_pos, u64::from(u32::MAX) + 7);
            assert_eq!(repeat.rep_len, u64::from(u32::MAX) + 40);
            assert_eq!(repeat.positions[0].joined_off, joined_off);
            assert_eq!(
                &file[decoded.kmer_tables.ranges[0].clone()],
                &[0xaa, 0xbb, 0xcc]
            );
            assert_eq!(decoded.seven_bytes_consumed, file.len());
        }
    }

    #[test]
    fn repeat_group_selection_matches_the_cxx_read_length_loop() {
        let repeat_lens = [(10, 19), (20, 29), (30, 39)];

        assert_eq!(select_repeat_groups(&repeat_lens, &[]), [true, true, true]);
        assert_eq!(
            select_repeat_groups(&repeat_lens, &[15, 25, 100]),
            [false, true, true]
        );
        assert_eq!(
            select_repeat_groups(&repeat_lens, &[5, 6]),
            [true, false, true]
        );

        let file = encode_file(
            Endian::Little,
            &repeat_lens,
            &[
                vec![encoded_repeat(0, 100)],
                vec![encoded_repeat(1, 200)],
                vec![encoded_repeat(2, 300)],
            ],
            &[vec![1], vec![2], vec![3]],
        );
        assert_eq!(read_repeat_lens(&file).unwrap(), repeat_lens);
    }

    #[test]
    fn include_mask_uses_absolute_offsets_and_compacts_rep_ids() {
        let mut groups = vec![
            vec![encoded_repeat(40, 100)],
            vec![encoded_repeat(90, 200)],
            vec![encoded_repeat(150, 300)],
        ];
        // The excluded group is not parsed by C++; only its absolute end
        // offset is used to seek to the next included group.
        groups[1][0].positions[0].allele_id = 99;
        let file = encode_file(
            Endian::Little,
            &[(10, 20), (21, 30), (31, 40)],
            &groups,
            &[vec![1], vec![2, 3], vec![4, 5, 6]],
        );
        let decoded = decode_repeat_section(&file, &[true, false, true]).unwrap();

        assert_eq!(decoded.include_repeat, vec![true, false, true]);
        assert_eq!(decoded.included_repeat_lens, vec![(10, 20), (31, 40)]);
        assert_eq!(decoded.repeat_db.repeats().len(), 2);
        assert_eq!(decoded.repeat_db.repeats()[0].rep_id, 0);
        assert_eq!(decoded.repeat_db.repeats()[0].positions[0].joined_off, 100);
        assert_eq!(decoded.repeat_db.repeats()[1].rep_id, 1);
        assert_eq!(decoded.repeat_db.repeats()[1].positions[0].joined_off, 300);

        assert_eq!(decoded.repeat_groups.ranges.len(), 3);
        assert_eq!(
            decoded.repeat_groups.ranges[0].start,
            decoded.repeat_groups.offsets_range.end
        );
        for (end_offset, range) in decoded
            .repeat_groups
            .end_offsets
            .iter()
            .zip(&decoded.repeat_groups.ranges)
        {
            assert_eq!(*end_offset, range.end as u64);
            assert!(range.start >= decoded.alt_haplotype_end);
        }
        assert_eq!(&file[decoded.kmer_tables.ranges[1].clone()], &[2, 3]);
        assert_eq!(&file[decoded.kmer_tables.ranges[2].clone()], &[4, 5, 6]);
    }

    #[test]
    fn construct_and_get_coords_apply_forward_and_reverse_corrections() {
        let repeat = Repeat::new(
            String::new(),
            0,
            0,
            100,
            vec![RepeatAllele::new(10, 20), RepeatAllele::new(30, 20)],
            vec![
                RepeatCoord::new(0, 0, 110, true, 0),
                RepeatCoord::new(0, 0, 260, false, 1),
            ],
        );
        let mut db = RepeatDb::new(vec![repeat]);
        db.construct(&[0, 7, 1000]).unwrap();

        assert_eq!(db.repeat_map(), &[vec![(100, 0)]]);
        assert_eq!(
            db.repeats()[0].positions,
            vec![
                RepeatCoord::new(7, 1100, 100, true, 0),
                RepeatCoord::new(7, 1210, 210, false, 1),
            ]
        );

        let mut positions = Vec::new();
        assert!(db.get_coords(0, 12, 16, &mut positions, u32::MAX).unwrap());
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].0, RepeatCoord::new(7, 1112, 112, true, 0));

        assert!(db.get_coords(0, 32, 36, &mut positions, u32::MAX).unwrap());
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].0, RepeatCoord::new(7, 1274, 274, false, 1));

        assert!(db.get_coords(0, 12, 16, &mut positions, 0).unwrap());
        assert_eq!(positions.len(), 1);
    }

    #[test]
    fn construct_wraps_cumulative_repeat_lengths() {
        let mut db = RepeatDb::new(vec![
            Repeat::new(String::new(), 0, 0, u32::MAX, Vec::new(), Vec::new()),
            Repeat::new(String::new(), 0, 0, 2, Vec::new(), Vec::new()),
        ]);

        db.construct(&[]).unwrap();

        assert_eq!(db.repeat_map(), &[vec![(u32::MAX, 0), (1, 1)]]);
    }

    #[test]
    fn construct_wraps_rstarts_projection_and_allele_corrections() {
        let repeat = Repeat::new(
            String::new(),
            0,
            0,
            100,
            vec![RepeatAllele::new(10, 20), RepeatAllele::new(10, 20)],
            vec![
                RepeatCoord::new(0, 0, 5, true, 0),
                RepeatCoord::new(0, 0, 6, false, 1),
            ],
        );
        let mut db = RepeatDb::new(vec![repeat]);

        db.construct(&[0, 7, u32::MAX]).unwrap();

        assert_eq!(
            db.repeats()[0].positions,
            vec![
                RepeatCoord::new(7, u32::MAX - 5, u32::MAX - 4, true, 0),
                RepeatCoord::new(7, u32::MAX - 64, u32::MAX - 63, false, 1),
            ]
        );
    }

    #[test]
    fn construct_keeps_cpp_max_rstart_endpoint_unprojected() {
        let repeat = Repeat::new(
            String::new(),
            0,
            0,
            1,
            vec![RepeatAllele::new(0, 1)],
            vec![RepeatCoord::new(9, 9, u32::MAX, true, 0)],
        );
        let mut db = RepeatDb::new(vec![repeat]);

        db.construct(&[0, 7, 123]).unwrap();

        assert_eq!(
            db.repeats()[0].positions,
            vec![RepeatCoord::new(0, 0, u32::MAX, true, 0)]
        );
    }

    fn boundary_repeat(rep_id: u32, joined_off: u32, fw: bool) -> Repeat {
        Repeat::new(
            String::new(),
            rep_id,
            0,
            100,
            vec![RepeatAllele::new(0, 100)],
            vec![RepeatCoord::new(0, 0, joined_off, fw, 0)],
        )
    }

    fn boundary_db(repeats: Vec<Repeat>) -> RepeatDb {
        let mut db = RepeatDb::new(repeats);
        db.construct(&[0, 0, 0]).unwrap();
        db
    }

    fn common_coords_db() -> RepeatDb {
        let allele = vec![RepeatAllele::new(0, 100)];
        let mut db = RepeatDb::new(vec![
            Repeat::new(
                String::new(),
                0,
                0,
                100,
                allele.clone(),
                vec![
                    RepeatCoord::new(0, 0, 100, true, 0),
                    RepeatCoord::new(0, 0, 200, true, 0),
                    RepeatCoord::new(0, 0, 400, true, 0),
                ],
            ),
            Repeat::new(
                String::new(),
                1,
                0,
                100,
                allele,
                vec![
                    RepeatCoord::new(0, 0, 105, true, 0),
                    RepeatCoord::new(0, 0, 210, true, 0),
                    RepeatCoord::new(0, 0, 1000, true, 0),
                ],
            ),
        ]);
        db.construct(&[0, 0, 0]).unwrap();
        db
    }

    #[test]
    fn find_common_coords_preserves_dist_and_max_positions_control_flow() {
        let db = common_coords_db();
        let mut common = Vec::new();

        assert!(
            !db.find_common_coords(0, 10, 20, 1, 10, 20, &mut common, u32::MAX, 4)
                .unwrap()
        );
        assert!(common.is_empty());

        assert!(
            db.find_common_coords(0, 10, 20, 1, 10, 20, &mut common, u32::MAX, 10)
                .unwrap()
        );
        assert_eq!(common.len(), 2);
        assert_eq!((common[0].0.joined_off, common[0].1.joined_off), (110, 115));
        assert_eq!((common[1].0.joined_off, common[1].1.joined_off), (210, 220));

        assert!(
            db.find_common_coords(0, 10, 20, 1, 10, 20, &mut common, 1, 10)
                .unwrap()
        );
        assert_eq!(common.len(), 1);
        assert_eq!((common[0].0.joined_off, common[0].1.joined_off), (110, 115));

        // C++ checks the limit after appending, so zero still admits one pair.
        assert!(
            db.find_common_coords(0, 10, 20, 1, 10, 20, &mut common, 0, 10)
                .unwrap()
        );
        assert_eq!(common.len(), 1);
    }

    #[test]
    fn find_coords_accepts_legal_reverse_candidate_that_wraps() {
        let db = boundary_db(vec![boundary_repeat(0, u32::MAX - 10, false)]);
        let mut positions = Vec::new();

        assert!(
            db.find_coords(5, 10, 0, 20, 30, &mut positions, u32::MAX, 5)
                .unwrap()
        );
        assert_eq!(
            positions,
            vec![(
                RepeatCoord::new(0, 59, 59, false, 0),
                RepeatCoord::default()
            )]
        );
    }

    #[test]
    fn find_coords_distance_bounds_wrap_without_coordinate_errors() {
        let db = boundary_db(vec![boundary_repeat(0, 10, true)]);
        let mut positions = Vec::new();

        assert_eq!(
            db.find_coords(6, 7, 0, 1, 2, &mut positions, u32::MAX, u32::MAX - 5,),
            Ok(false)
        );
        assert!(positions.is_empty());

        assert_eq!(
            db.find_coords(1, u32::MAX - 5, 0, 1, 2, &mut positions, u32::MAX, 10,),
            Ok(false)
        );
        assert!(positions.is_empty());
    }

    #[test]
    fn find_coords_does_not_reject_a_range_cpp_does_not_assert() {
        let db = boundary_db(vec![boundary_repeat(0, 100, true)]);
        let mut positions = Vec::new();

        assert!(
            db.find_coords(120, 120, 0, 20, 10, &mut positions, u32::MAX, 21)
                .unwrap()
        );
        assert_eq!(positions[0].0, RepeatCoord::new(0, 120, 120, true, 0));
    }

    #[test]
    fn find_common_coords_candidate_positions_wrap() {
        let db = boundary_db(vec![
            boundary_repeat(0, u32::MAX - 10, true),
            boundary_repeat(1, u32::MAX - 8, true),
        ]);
        let mut common = Vec::new();

        assert!(
            db.find_common_coords(0, 20, 21, 1, 18, 19, &mut common, u32::MAX, 1)
                .unwrap()
        );
        assert_eq!(common.len(), 1);
        assert_eq!((common[0].0.joined_off, common[0].1.joined_off), (9, 9));
        assert_eq!((common[0].0.toff, common[0].1.toff), (9, 9));
    }

    #[test]
    fn find_common_coords_distance_bounds_wrap_without_coordinate_errors() {
        let lower_db = boundary_db(vec![
            boundary_repeat(0, 1, true),
            boundary_repeat(1, 11, true),
        ]);
        let mut common = Vec::new();
        assert_eq!(
            lower_db.find_common_coords(0, 1, 2, 1, 1, 2, &mut common, u32::MAX, u32::MAX - 10,),
            Ok(false)
        );
        assert!(common.is_empty());

        let upper_db = boundary_db(vec![
            boundary_repeat(0, 11, true),
            boundary_repeat(1, 9, true),
        ]);
        assert_eq!(
            upper_db.find_common_coords(0, 1, 2, 1, 1, 2, &mut common, u32::MAX, u32::MAX - 10,),
            Ok(false)
        );
        assert!(common.is_empty());
    }

    #[test]
    fn project_coord_wraps_joined_and_reference_offsets() {
        let repeat = boundary_repeat(0, 1, true);
        let position = RepeatCoord::new(9, u32::MAX - 4, u32::MAX - 2, true, 0);

        assert_eq!(
            project_coord(&repeat, 0, &position, 10, 20).unwrap(),
            RepeatCoord::new(9, 5, 7, true, 0)
        );
    }

    #[test]
    fn project_coord_wraps_each_reverse_expression() {
        let repeat = boundary_repeat(0, 1, false);
        let position = RepeatCoord::new(9, u32::MAX - 4, u32::MAX - 2, false, 0);

        assert_eq!(
            project_coord(&repeat, 0, &position, u32::MAX - 5, 4).unwrap(),
            RepeatCoord::new(9, 91, 93, false, 0)
        );
    }

    #[test]
    fn repeat_exist_and_find_coords_keep_cpp_lower_bound_boundaries() {
        let db = common_coords_db();
        assert!(db.repeat_exist(0, 0, 100).unwrap());
        assert!(matches!(
            db.repeat_exist(0, 100, 100),
            Err(RepeatError::QueryLeftOutsideRepeatMap {
                rep_id: 0,
                left: 100
            })
        ));

        let mut positions = Vec::new();
        assert!(
            !db.find_coords(206, 206, 0, 10, 20, &mut positions, u32::MAX, 5)
                .unwrap()
        );
        assert!(positions.is_empty());

        let mut zero_boundary = RepeatDb::new(vec![Repeat::new(
            String::new(),
            0,
            0,
            240,
            vec![RepeatAllele::new(0, 240)],
            vec![RepeatCoord::new(0, 240, 240, true, 0)],
        )]);
        zero_boundary.construct(&[0, 0, 0]).unwrap();
        assert!(
            zero_boundary
                .find_coords(610, 670, 0, 20, 80, &mut positions, u32::MAX, 1000)
                .unwrap()
        );
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].0.joined_off, 260);
    }

    #[test]
    fn malformed_repeat_tail_returns_explicit_errors() {
        let file = encode_file(
            Endian::Little,
            &[(20, 40)],
            &[vec![encoded_repeat(0, 100)]],
            &[vec![1, 2, 3]],
        );
        assert!(matches!(
            decode_repeat_section(&file, &[]),
            Err(RepeatError::IncludeMaskLengthMismatch {
                expected: 1,
                actual: 0
            })
        ));

        let decoded = decode_repeat_section(&file, &[true]).unwrap();
        let mut bad_offset = file.clone();
        patch_u64(
            &mut bad_offset,
            decoded.repeat_groups.offsets_range.start,
            4,
            Endian::Little,
        );
        assert!(matches!(
            decode_repeat_section(&bad_offset, &[true]),
            Err(RepeatError::AbsoluteOffsetBeforeData {
                table: "repeat group",
                index: 0,
                ..
            })
        ));

        let invalid_allele = Repeat::new(
            String::new(),
            0,
            0,
            40,
            vec![RepeatAllele::new(0, 20)],
            vec![RepeatCoord::new(0, 0, 100, true, 1)],
        );
        let invalid_file = encode_file(
            Endian::Little,
            &[(20, 40)],
            &[vec![invalid_allele]],
            &[vec![1]],
        );
        assert!(matches!(
            decode_repeat_section(&invalid_file, &[true]),
            Err(RepeatError::InvalidAlleleId {
                allele_id: 1,
                allele_count: 1,
                ..
            })
        ));

        let truncated = &file[..file.len() - 1];
        assert!(matches!(
            decode_repeat_section(truncated, &[true]),
            Err(RepeatError::AbsoluteOffsetBeyondFile {
                table: "k-mer table",
                ..
            })
        ));

        for end in 0..file.len() {
            let outcome = std::panic::catch_unwind(|| decode_repeat_section(&file[..end], &[true]));
            assert!(
                outcome.is_ok(),
                "decoder panicked at truncation offset {end}"
            );
        }
    }

    #[test]
    fn repeat_coord_order_places_forward_before_reverse_at_same_offset() {
        let mut coords = vec![
            RepeatCoord::new(9, 9, 10, false, 0),
            RepeatCoord::new(1, 1, 10, true, 2),
            RepeatCoord::new(2, 2, 10, true, 1),
        ];
        coords.sort();
        assert_eq!(coords[0].allele_id, 1);
        assert_eq!(coords[1].allele_id, 2);
        assert!(!coords[2].fw);
    }
}
