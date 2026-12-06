use std::cmp::Ordering;

/// C++ uses this value for `pos2` on edits whose query character is not `-`.
pub const DEFAULT_SECONDARY_POSITION: u32 = u32::MAX;

/// C++ starts read-gap `pos2` in the middle of the `u32` range so adjacent
/// bases in one gap can be ordered on either side of the first edit.
pub const READ_GAP_SECONDARY_POSITION: u32 = u32::MAX >> 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum EditKind {
    ReadGap = 1,
    ReferenceGap = 2,
    Mismatch = 3,
    Snp = 4,
    Splice = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum SpliceDirection {
    Unknown = 1,
    Forward = 2,
    Reverse = 3,
    SemiForward = 4,
    SemiReverse = 5,
}

impl SpliceDirection {
    pub const fn is_canonical(self) -> bool {
        matches!(self, Self::Forward | Self::Reverse)
    }

    pub const fn is_forward_sense(self) -> bool {
        matches!(self, Self::Forward | Self::SemiForward)
    }

    pub const fn is_reverse_sense(self) -> bool {
        matches!(self, Self::Reverse | Self::SemiReverse)
    }

    pub const fn same_sense(self, other: Self) -> bool {
        (self.is_forward_sense() && other.is_forward_sense())
            || (self.is_reverse_sense() && other.is_reverse_sense())
            || matches!((self, other), (Self::Unknown, Self::Unknown))
    }
}

/// An owned Rust value corresponding to C++ `Edit`.
///
/// `PartialEq`/`Eq` compare every stored field. Use [`Edit::cxx_eq`] only when
/// reproducing C++ `Edit::operator==`, whose ignored fields depend on the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Edit {
    pub chr: u8,
    pub qchr: u8,
    pub kind: EditKind,
    pub pos: u32,
    pub pos2: u32,
    pub splice_len: u32,
    pub splice_direction: SpliceDirection,
    pub known_splice: bool,
    pub donor_sequence: i64,
    pub acceptor_sequence: i64,
    pub alt_id: Option<u32>,
}

impl Edit {
    pub const fn new(kind: EditKind, pos: u32, chr: u8, qchr: u8) -> Self {
        Self {
            chr,
            qchr,
            kind,
            pos,
            pos2: if qchr == b'-' {
                READ_GAP_SECONDARY_POSITION
            } else {
                DEFAULT_SECONDARY_POSITION
            },
            splice_len: 0,
            splice_direction: SpliceDirection::Unknown,
            known_splice: false,
            donor_sequence: 0,
            acceptor_sequence: 0,
            alt_id: None,
        }
    }

    pub const fn splice(
        pos: u32,
        splice_len: u32,
        splice_direction: SpliceDirection,
        known_splice: bool,
    ) -> Self {
        Self {
            chr: b'A',
            qchr: b'A',
            kind: EditKind::Splice,
            pos,
            pos2: DEFAULT_SECONDARY_POSITION,
            splice_len,
            splice_direction,
            known_splice,
            donor_sequence: 0,
            acceptor_sequence: 0,
            alt_id: None,
        }
    }

    pub const fn with_alt_id(mut self, alt_id: Option<u32>) -> Self {
        self.alt_id = alt_id;
        self
    }

    pub const fn is_read_gap(self) -> bool {
        matches!(self.kind, EditKind::ReadGap)
    }

    pub const fn is_reference_gap(self) -> bool {
        matches!(self.kind, EditKind::ReferenceGap)
    }

    pub const fn is_gap(self) -> bool {
        self.is_read_gap() || self.is_reference_gap()
    }

    pub const fn is_mismatch(self) -> bool {
        matches!(self.kind, EditKind::Mismatch)
    }

    pub const fn is_splice(self) -> bool {
        matches!(self.kind, EditKind::Splice)
    }

    pub const fn has_n(self) -> bool {
        self.chr == b'N' || self.qchr == b'N'
    }

    /// Reproduce C++ `Edit::operator==` rather than Rust structural equality.
    ///
    /// Non-splice edits compare only kind, `pos`, `chr`, and `qchr`. Splice
    /// edits compare only kind, `pos`, `pos2`, length, and direction. In
    /// particular, ALT ownership, known-splice state, and splice sequence
    /// payloads never participate.
    pub fn cxx_eq(&self, other: &Self) -> bool {
        if self.kind != other.kind || self.pos != other.pos {
            return false;
        }

        if self.kind != EditKind::Splice {
            self.chr == other.chr && self.qchr == other.qchr
        } else {
            self.pos2 == other.pos2
                && self.splice_len == other.splice_len
                && self.splice_direction == other.splice_direction
        }
    }

    /// Reproduce the key used by C++ `Edit::operator<` and `Edit::sort`.
    ///
    /// This is deliberately separate from Rust `Ord`: the C++ ordering key
    /// ignores fields that Rust structural equality retains, so implementing
    /// `Ord` directly would violate Rust's `cmp == Equal`/`Eq` contract.
    pub fn cxx_cmp(&self, other: &Self) -> Ordering {
        self.pos
            .cmp(&other.pos)
            .then_with(|| self.pos2.cmp(&other.pos2))
            .then_with(|| (self.kind as u8).cmp(&(other.kind as u8)))
            .then_with(|| self.chr.cmp(&other.chr))
            .then_with(|| self.qchr.cmp(&other.qchr))
    }

    pub fn sort_cxx(edits: &mut [Self]) {
        edits.sort_by(Self::cxx_cmp);
    }

    /// Flip edit positions so they are measured from the other end of a read.
    ///
    /// This reproduces C++ `Edit::invertPoss(edits, size, sort)`: the list is
    /// reversed before positions are adjusted, and sorting is optional.
    pub fn invert_positions(edits: &mut [Self], size: usize, sort: bool) {
        let edit_count = edits.len();
        let mut reverse_index = 0;
        for index in 0..edit_count / 2 {
            edits.swap(index, edit_count - reverse_index - 1);
            reverse_index += 1;
        }

        for edit in edits.iter_mut() {
            debug_assert!(
                (edit.pos as usize) < size || (edit.is_read_gap() && edit.pos as usize == size)
            );

            if edit.is_read_gap() || edit.is_splice() {
                edit.pos = (size - edit.pos as usize) as u32;
            } else {
                edit.pos = (size - edit.pos as usize - 1) as u32;
            }

            if edit.is_read_gap() {
                let pos2_diff = i64::from(edit.pos2) - i64::from(READ_GAP_SECONDARY_POSITION);
                let pos2_new = i64::from(edit.pos2) - 2 * pos2_diff;
                debug_assert!(pos2_diff == 0 || pos2_new as u32 != READ_GAP_SECONDARY_POSITION);
                edit.pos2 = pos2_new as u32;
            }
        }

        if sort {
            Self::sort_cxx(edits);
            debug_assert!(edits.windows(2).all(|pair| pair[1].pos >= pair[0].pos));
        }
    }

    /// Port of C++ `Edit::complement` and `asc2dnacomp` for repeat remapping.
    pub fn complement_bases(edits: &mut [Self]) {
        for edit in edits {
            if edit.kind == EditKind::Splice {
                continue;
            }
            edit.chr = complement_ascii_base(edit.chr);
            edit.qchr = complement_ascii_base(edit.qchr);
        }
    }

    pub fn is_cxx_ordered(edits: &[Self]) -> bool {
        edits
            .windows(2)
            .all(|pair| pair[0].cxx_cmp(&pair[1]) != Ordering::Greater)
    }
}

fn complement_ascii_base(base: u8) -> u8 {
    match base {
        b'A' | b'a' => b'T',
        b'B' | b'b' => b'V',
        b'C' | b'c' => b'G',
        b'D' | b'd' => b'H',
        b'G' | b'g' => b'C',
        b'H' | b'h' => b'D',
        b'K' | b'k' => b'M',
        b'M' | b'm' => b'K',
        b'N' | b'n' => b'N',
        b'R' | b'r' => b'Y',
        b'S' | b's' => b'S',
        b'T' | b't' => b'A',
        b'V' | b'v' => b'B',
        b'W' | b'w' => b'W',
        b'Y' | b'y' => b'R',
        b'-' => b'-',
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mismatch() -> Edit {
        Edit::new(EditKind::Mismatch, 7, b'C', b'T')
    }

    #[test]
    fn discriminants_match_the_cxx_enums() {
        assert_eq!(EditKind::ReadGap as u8, 1);
        assert_eq!(EditKind::ReferenceGap as u8, 2);
        assert_eq!(EditKind::Mismatch as u8, 3);
        assert_eq!(EditKind::Snp as u8, 4);
        assert_eq!(EditKind::Splice as u8, 5);

        assert_eq!(SpliceDirection::Unknown as u8, 1);
        assert_eq!(SpliceDirection::Forward as u8, 2);
        assert_eq!(SpliceDirection::Reverse as u8, 3);
        assert_eq!(SpliceDirection::SemiForward as u8, 4);
        assert_eq!(SpliceDirection::SemiReverse as u8, 5);
    }

    #[test]
    fn constructors_preserve_cxx_secondary_position_and_alt_ownership() {
        let mismatch = mismatch().with_alt_id(Some(19));
        assert_eq!(mismatch.pos2, DEFAULT_SECONDARY_POSITION);
        assert_eq!(mismatch.alt_id, Some(19));

        let read_gap = Edit::new(EditKind::ReadGap, 7, b'A', b'-');
        assert_eq!(read_gap.pos2, READ_GAP_SECONDARY_POSITION);
        assert_eq!(read_gap.alt_id, None);

        let splice = Edit::splice(7, 91, SpliceDirection::Forward, true);
        assert_eq!(splice.kind, EditKind::Splice);
        assert_eq!(splice.pos2, DEFAULT_SECONDARY_POSITION);
        assert_eq!(splice.splice_len, 91);
        assert_eq!(splice.splice_direction, SpliceDirection::Forward);
        assert!(splice.known_splice);
    }

    #[test]
    fn predicates_cover_every_edit_kind() {
        let cases = [
            (EditKind::ReadGap, true, true, false, false),
            (EditKind::ReferenceGap, false, true, false, false),
            (EditKind::Mismatch, false, false, true, false),
            (EditKind::Snp, false, false, false, false),
            (EditKind::Splice, false, false, false, true),
        ];

        for (kind, read_gap, gap, mismatch, splice) in cases {
            let edit = Edit::new(kind, 1, b'N', b'A');
            assert_eq!(edit.is_read_gap(), read_gap);
            assert_eq!(edit.is_reference_gap(), kind == EditKind::ReferenceGap);
            assert_eq!(edit.is_gap(), gap);
            assert_eq!(edit.is_mismatch(), mismatch);
            assert_eq!(edit.is_splice(), splice);
            assert!(edit.has_n());
        }
    }

    #[test]
    fn non_splice_cxx_eq_compares_only_kind_position_and_bases() {
        let base = mismatch();

        let mut changed = base;
        changed.kind = EditKind::Snp;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base;
        changed.pos += 1;
        assert!(!base.cxx_eq(&changed));

        let mut changed = base;
        changed.chr = b'G';
        assert!(!base.cxx_eq(&changed));

        let mut changed = base;
        changed.qchr = b'A';
        assert!(!base.cxx_eq(&changed));

        let mut ignored = base;
        ignored.pos2 = 3;
        ignored.splice_len = 99;
        ignored.splice_direction = SpliceDirection::Reverse;
        ignored.known_splice = true;
        ignored.donor_sequence = 11;
        ignored.acceptor_sequence = 12;
        ignored.alt_id = Some(13);
        assert!(base.cxx_eq(&ignored));
        assert_ne!(base, ignored);
    }

    #[test]
    fn splice_cxx_eq_compares_only_position_secondary_position_length_and_direction() {
        let base = Edit::splice(7, 91, SpliceDirection::Forward, false);

        for changed in [
            Edit { pos: 8, ..base },
            Edit { pos2: 4, ..base },
            Edit {
                splice_len: 92,
                ..base
            },
            Edit {
                splice_direction: SpliceDirection::Reverse,
                ..base
            },
            Edit {
                kind: EditKind::Mismatch,
                ..base
            },
        ] {
            assert!(!base.cxx_eq(&changed));
        }

        let ignored = Edit {
            chr: b'T',
            qchr: b'C',
            known_splice: true,
            donor_sequence: 21,
            acceptor_sequence: 22,
            alt_id: Some(23),
            ..base
        };
        assert!(base.cxx_eq(&ignored));
        assert_ne!(base, ignored);
    }

    #[test]
    fn edit_level_gap_equality_still_checks_position_and_bases() {
        let base = Edit::new(EditKind::ReadGap, 4, b'C', b'-');
        assert!(!base.cxx_eq(&Edit { pos: 5, ..base }));
        assert!(!base.cxx_eq(&Edit { chr: b'G', ..base }));

        let base = Edit::new(EditKind::ReferenceGap, 4, b'-', b'C');
        assert!(!base.cxx_eq(&Edit { pos: 5, ..base }));
        assert!(!base.cxx_eq(&Edit { qchr: b'G', ..base }));
    }

    #[test]
    fn cxx_order_uses_exactly_pos_pos2_kind_chr_qchr() {
        let base = mismatch();

        assert_eq!(Edit { pos: 6, ..base }.cxx_cmp(&base), Ordering::Less);
        assert_eq!(Edit { pos2: 3, ..base }.cxx_cmp(&base), Ordering::Less);
        assert_eq!(
            Edit {
                kind: EditKind::ReferenceGap,
                ..base
            }
            .cxx_cmp(&base),
            Ordering::Less
        );
        assert_eq!(Edit { chr: b'A', ..base }.cxx_cmp(&base), Ordering::Less);
        assert_eq!(Edit { qchr: b'A', ..base }.cxx_cmp(&base), Ordering::Less);

        let ignored = Edit {
            splice_len: 100,
            splice_direction: SpliceDirection::Reverse,
            known_splice: true,
            donor_sequence: 1,
            acceptor_sequence: 2,
            alt_id: Some(3),
            ..base
        };
        assert_eq!(base.cxx_cmp(&ignored), Ordering::Equal);
        assert_ne!(base, ignored);
    }

    #[test]
    fn cxx_sort_orders_edits_by_the_cpp_key() {
        let mut edits = [
            Edit::new(EditKind::Mismatch, 8, b'C', b'T'),
            Edit::new(EditKind::Mismatch, 7, b'G', b'T'),
            Edit::new(EditKind::ReferenceGap, 7, b'-', b'T'),
            Edit::new(EditKind::ReadGap, 7, b'C', b'-'),
        ];
        assert!(!Edit::is_cxx_ordered(&edits));

        Edit::sort_cxx(&mut edits);

        assert!(Edit::is_cxx_ordered(&edits));
        assert_eq!(edits[0].kind, EditKind::ReadGap);
        assert_eq!(edits[1].kind, EditKind::ReferenceGap);
        assert_eq!(edits[2].kind, EditKind::Mismatch);
        assert_eq!(edits[3].pos, 8);
    }

    #[test]
    fn invert_positions_transforms_each_edit_kind_and_read_gap_pos2() {
        let size = 10;
        let mut edits = [
            Edit {
                pos2: 23,
                ..Edit::new(EditKind::Snp, 1, b'A', b'G')
            },
            Edit {
                pos2: 17,
                ..Edit::new(EditKind::Mismatch, 2, b'C', b'T')
            },
            Edit {
                pos2: 19,
                ..Edit::new(EditKind::ReferenceGap, 3, b'-', b'A')
            },
            Edit::splice(4, 91, SpliceDirection::Forward, true),
            Edit {
                pos2: READ_GAP_SECONDARY_POSITION - 2,
                ..Edit::new(EditKind::ReadGap, size as u32, b'G', b'-')
            },
        ];

        Edit::invert_positions(&mut edits, size, false);

        assert_eq!(edits[0].kind, EditKind::ReadGap);
        assert_eq!(edits[0].pos, 0);
        assert_eq!(edits[0].pos2, READ_GAP_SECONDARY_POSITION + 2);
        assert_eq!(edits[1].kind, EditKind::Splice);
        assert_eq!(edits[1].pos, 6);
        assert_eq!(edits[1].pos2, DEFAULT_SECONDARY_POSITION);
        assert_eq!(edits[2].kind, EditKind::ReferenceGap);
        assert_eq!(edits[2].pos, 6);
        assert_eq!(edits[2].pos2, 19);
        assert_eq!(edits[3].kind, EditKind::Mismatch);
        assert_eq!(edits[3].pos, 7);
        assert_eq!(edits[3].pos2, 17);
        assert_eq!(edits[4].kind, EditKind::Snp);
        assert_eq!(edits[4].pos, 8);
        assert_eq!(edits[4].pos2, 23);
    }

    #[test]
    fn invert_positions_without_sort_keeps_the_reversed_order() {
        let mut edits = [
            Edit::new(EditKind::Mismatch, 1, b'C', b'T'),
            Edit::new(EditKind::ReadGap, 2, b'A', b'-'),
            Edit::splice(2, 20, SpliceDirection::Forward, false),
            Edit::new(EditKind::ReferenceGap, 3, b'-', b'G'),
        ];

        Edit::invert_positions(&mut edits, 10, false);

        assert_eq!(
            edits.map(|edit| (edit.kind, edit.pos)),
            [
                (EditKind::ReferenceGap, 6),
                (EditKind::Splice, 8),
                (EditKind::ReadGap, 8),
                (EditKind::Mismatch, 8),
            ]
        );
        assert!(!Edit::is_cxx_ordered(&edits));
    }

    #[test]
    fn invert_positions_with_sort_uses_the_cxx_edit_order() {
        let mut edits = [
            Edit::new(EditKind::Mismatch, 1, b'C', b'T'),
            Edit::new(EditKind::ReadGap, 2, b'A', b'-'),
            Edit::splice(2, 20, SpliceDirection::Forward, false),
            Edit::new(EditKind::ReferenceGap, 3, b'-', b'G'),
        ];

        Edit::invert_positions(&mut edits, 10, true);

        assert_eq!(
            edits.map(|edit| (edit.kind, edit.pos)),
            [
                (EditKind::ReferenceGap, 6),
                (EditKind::ReadGap, 8),
                (EditKind::Mismatch, 8),
                (EditKind::Splice, 8),
            ]
        );
        assert!(Edit::is_cxx_ordered(&edits));
    }

    #[test]
    fn invert_positions_round_trips_with_and_without_sorting() {
        let original = [
            Edit::new(EditKind::Mismatch, 1, b'C', b'T'),
            Edit {
                pos2: READ_GAP_SECONDARY_POSITION - 3,
                ..Edit::new(EditKind::ReadGap, 2, b'A', b'-')
            },
            Edit::splice(2, 20, SpliceDirection::Forward, false),
            Edit::new(EditKind::ReferenceGap, 3, b'-', b'G'),
        ];

        for sort in [false, true] {
            let mut edits = original;
            Edit::invert_positions(&mut edits, 10, sort);
            Edit::invert_positions(&mut edits, 10, sort);
            assert_eq!(edits, original, "sort={sort}");
        }
    }

    #[test]
    fn complement_bases_matches_cxx_ambiguous_ascii_table() {
        let mut edits = vec![
            Edit::new(EditKind::Mismatch, 0, b'B', b'y'),
            Edit::new(EditKind::Splice, 1, b'A', b'C'),
            Edit::new(EditKind::ReferenceGap, 2, b'-', b'N'),
        ];

        Edit::complement_bases(&mut edits);

        assert_eq!((edits[0].chr, edits[0].qchr), (b'V', b'R'));
        assert_eq!((edits[1].chr, edits[1].qchr), (b'A', b'C'));
        assert_eq!((edits[2].chr, edits[2].qchr), (b'-', b'N'));
    }
}
