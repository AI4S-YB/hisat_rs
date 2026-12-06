//! Mechanical owner-model port of the production C++ `Read` state.
//!
//! Authority:
//! - `hisat2origin/read.h:47-165` (`Read`, `reset`, `finalize`,
//!   `constructRevComps`, `constructReverses`)
//! - `hisat2origin/read.h:325-359` (production fields)
//! - `hisat2origin/sstring.h:1857-1875` (`BTString::installReverse`)
//! - `hisat2origin/sstring.h:2917-2935` (`BTDnaString::installReverseComp`)
//! - `hisat2origin/sstring.h:1817-1820,3446` (`BTString::operator[]` returns
//!   `const char&`)
//! - `hisat2origin/pat.h:50-91` (`genRandSeed`)
//! - `hisat2origin/pat.cpp:94-103,125-129` (finalize-then-seed lifecycle)
//! - `hisat2origin/Makefile:175-181,381-383` (authoritative GCC release flags)
//!
//! Sequence buffers contain the C++ DNA5 codes `0=A, 1=C, 2=G, 3=T, 4=N`.
//! Quality, name, and original-input buffers retain their raw byte values.  No
//! conversion to or from the separate Rust `NormalizedRead` model is provided.

use std::mem::MaybeUninit;

use crate::genome_hit::GenomeHitRead;

pub const MAX_ALTERNATIVES: usize = 3;

/// C++ only forward-declares `HitSet` before embedding `HitSet*` in `Read`.
/// This uninhabited type preserves that opaque pointer boundary.
pub enum HitSet {}

/// Owned counterpart of C++ `Read`, `hisat2origin/read.h:47-359`.
///
/// `mate` and `hitset` are deliberately `MaybeUninit`: the C++ default
/// constructor calls `reset()`, and `reset()` does not initialize either field
/// (`read.h:49,53-80,348,359`).
pub struct Read {
    pub pat_fw: Vec<u8>,
    pub pat_rc: Vec<u8>,
    pub qual: Vec<u8>,

    pub alt_pat_fw: [Vec<u8>; MAX_ALTERNATIVES],
    pub alt_pat_rc: [Vec<u8>; MAX_ALTERNATIVES],
    pub alt_qual: [Vec<u8>; MAX_ALTERNATIVES],

    pub pat_fw_rev: Vec<u8>,
    pub pat_rc_rev: Vec<u8>,
    pub qual_rev: Vec<u8>,

    pub alt_pat_fw_rev: [Vec<u8>; MAX_ALTERNATIVES],
    pub alt_pat_rc_rev: [Vec<u8>; MAX_ALTERNATIVES],
    pub alt_qual_rev: [Vec<u8>; MAX_ALTERNATIVES],

    pub read_orig_buf: Vec<u8>,

    pub name: Vec<u8>,
    pub rdid: u64,
    pub endid: u64,
    pub mate: MaybeUninit<i32>,
    pub seed: u32,
    pub ns_: usize,
    pub alts: i32,
    pub fuzzy: bool,
    pub color: bool,
    pub primer: i8,
    pub trimc: i8,
    pub filter: i8,
    pub trimmed5: i32,
    pub trimmed3: i32,
    pub hitset: MaybeUninit<*mut HitSet>,
}

/// Zero-copy view of the six primary finalized buffers in C++ `Read`.
///
/// The `fw` and `ebwt_fw` selectors below use the same booleans and truth
/// tables as `hisat2origin/aligner_seed.h:2071-2076`.
#[derive(Clone, Copy, Debug)]
pub struct ReadView<'a> {
    pub pat_fw: &'a [u8],
    pub pat_rc: &'a [u8],
    pub pat_fw_rev: &'a [u8],
    pub pat_rc_rev: &'a [u8],
    pub qual: &'a [u8],
    pub qual_rev: &'a [u8],
}

impl<'a> ReadView<'a> {
    /// C++ `fw ? read.patFw : read.patRc`.
    pub const fn oriented_sequence(self, fw: bool) -> &'a [u8] {
        if fw { self.pat_fw } else { self.pat_rc }
    }

    /// C++ `fw ? read.qual : read.qualRev`.
    pub const fn oriented_qualities(self, fw: bool) -> &'a [u8] {
        if fw { self.qual } else { self.qual_rev }
    }

    /// C++ seed-search sequence selection for read and index orientations.
    pub const fn seed_sequence(self, fw: bool, ebwt_fw: bool) -> &'a [u8] {
        match (fw, ebwt_fw) {
            (true, true) => self.pat_fw,
            (true, false) => self.pat_fw_rev,
            (false, true) => self.pat_rc,
            (false, false) => self.pat_rc_rev,
        }
    }

    /// C++ seed-search quality selection for read and index orientations.
    pub const fn seed_qualities(self, fw: bool, ebwt_fw: bool) -> &'a [u8] {
        match (fw, ebwt_fw) {
            (true, true) | (false, false) => self.qual,
            (true, false) | (false, true) => self.qual_rev,
        }
    }

    /// Borrow the four buffers consumed by Rust's mechanical `GenomeHit` port.
    pub fn genome_hit_read(self) -> GenomeHitRead<'a> {
        GenomeHitRead::from_finalized_cpp_read(self.pat_fw, self.pat_rc, self.qual, self.qual_rev)
    }
}

impl Read {
    /// C++ `Read::Read()` and `Read::reset()`, `hisat2origin/read.h:49,53-80`.
    pub fn new() -> Self {
        let mut read = Self {
            pat_fw: Vec::new(),
            pat_rc: Vec::new(),
            qual: Vec::new(),
            alt_pat_fw: empty_buffer_triplet(),
            alt_pat_rc: empty_buffer_triplet(),
            alt_qual: empty_buffer_triplet(),
            pat_fw_rev: Vec::new(),
            pat_rc_rev: Vec::new(),
            qual_rev: Vec::new(),
            alt_pat_fw_rev: empty_buffer_triplet(),
            alt_pat_rc_rev: empty_buffer_triplet(),
            alt_qual_rev: empty_buffer_triplet(),
            read_orig_buf: Vec::new(),
            name: Vec::new(),
            rdid: 0,
            endid: 0,
            mate: MaybeUninit::uninit(),
            seed: 0,
            ns_: 0,
            alts: 0,
            fuzzy: false,
            color: false,
            primer: b'?' as i8,
            trimc: b'?' as i8,
            filter: b'?' as i8,
            trimmed5: 0,
            trimmed3: 0,
            hitset: MaybeUninit::uninit(),
        };
        read.reset();
        read
    }

    /// C++ `Read::reset()`, `hisat2origin/read.h:53-80`.
    ///
    /// As in C++, this does not write `mate` or `hitset`.
    pub fn reset(&mut self) {
        self.rdid = 0;
        self.endid = 0;
        self.alts = 0;
        self.trimmed5 = 0;
        self.trimmed3 = 0;
        self.read_orig_buf.clear();
        self.pat_fw.clear();
        self.pat_rc.clear();
        self.qual.clear();
        self.pat_fw_rev.clear();
        self.pat_rc_rev.clear();
        self.qual_rev.clear();
        self.name.clear();
        for j in 0..MAX_ALTERNATIVES {
            self.alt_pat_fw[j].clear();
            self.alt_pat_fw_rev[j].clear();
            self.alt_pat_rc[j].clear();
            self.alt_pat_rc_rev[j].clear();
            self.alt_qual[j].clear();
            self.alt_qual_rev[j].clear();
        }
        self.color = false;
        self.fuzzy = false;
        self.primer = b'?' as i8;
        self.trimc = b'?' as i8;
        self.filter = b'?' as i8;
        self.seed = 0;
        self.ns_ = 0;
    }

    /// C++ `Read::finalize()`, `hisat2origin/read.h:82-93`.
    ///
    /// The C++ method accumulates into `ns_`; it does not clear the counter and
    /// it does not calculate `seed`.
    pub fn finalize(&mut self) {
        for &base in &self.pat_fw {
            if i32::from(base) > 3 {
                self.ns_ = self.ns_.wrapping_add(1);
            }
        }
        self.construct_rev_comps();
        self.construct_reverses();
    }

    /// C++ `Read::constructRevComps()`, `hisat2origin/read.h:133-150`.
    pub fn construct_rev_comps(&mut self) {
        if self.color {
            install_reverse(&mut self.pat_rc, &self.pat_fw);
            for j in 0..self.alts {
                let j = j as usize;
                install_reverse(&mut self.alt_pat_rc[j], &self.alt_pat_fw[j]);
            }
        } else {
            install_reverse_comp(&mut self.pat_rc, &self.pat_fw);
            for j in 0..self.alts {
                let j = j as usize;
                install_reverse_comp(&mut self.alt_pat_rc[j], &self.alt_pat_fw[j]);
            }
        }
    }

    /// C++ `Read::constructReverses()`, `hisat2origin/read.h:152-165`.
    pub fn construct_reverses(&mut self) {
        install_reverse(&mut self.pat_fw_rev, &self.pat_fw);
        install_reverse(&mut self.pat_rc_rev, &self.pat_rc);
        install_reverse(&mut self.qual_rev, &self.qual);
        for j in 0..self.alts {
            let j = j as usize;
            install_reverse(&mut self.alt_pat_fw_rev[j], &self.alt_pat_fw[j]);
            install_reverse(&mut self.alt_pat_rc_rev[j], &self.alt_pat_rc[j]);
            install_reverse(&mut self.alt_qual_rev[j], &self.alt_qual[j]);
        }
    }

    /// C++ `Read::empty()`, `hisat2origin/read.h:116-119`.
    pub fn empty(&self) -> bool {
        self.pat_fw.is_empty()
    }

    /// C++ `Read::length()`, `hisat2origin/read.h:121-124`.
    pub fn length(&self) -> usize {
        self.pat_fw.len()
    }

    /// C++ `Read::ns()`, `hisat2origin/read.h:126-131`.
    pub fn ns(&self) -> usize {
        self.ns_
    }

    /// Borrow the C++ finalized read buffers without allocation or conversion.
    pub fn view(&self) -> ReadView<'_> {
        ReadView {
            pat_fw: &self.pat_fw,
            pat_rc: &self.pat_rc,
            pat_fw_rev: &self.pat_fw_rev,
            pat_rc_rev: &self.pat_rc_rev,
            qual: &self.qual,
            qual_rev: &self.qual_rev,
        }
    }
}

impl Default for Read {
    fn default() -> Self {
        Self::new()
    }
}

/// C++ `genRandSeed`, `hisat2origin/pat.h:50-91`.
///
/// This indexes exactly `qry.len()` quality bytes, just as C++ does.  A shorter
/// quality buffer violates the production `Read` invariant; quality suffix
/// bytes beyond the query length are ignored.  Quality and name bytes are
/// promoted through signed 8-bit `char`, matching the authoritative x86-64 GCC
/// build.
pub fn gen_rand_seed(qry: &[u8], qual: &[u8], name: &[u8], seed: u32) -> u32 {
    let mut rseed = seed.wrapping_add(101);
    for factor in [59_u32, 61, 67, 71, 73, 79, 83] {
        rseed = rseed.wrapping_mul(factor);
    }

    for (i, &base) in qry.iter().enumerate() {
        debug_assert!(base <= 4, "C++ BTDnaString code must be in 0..=4");
        let off = ((i & 15) << 1) as u32;
        rseed ^= (i32::from(base).wrapping_shl(off)) as u32;
    }

    for i in 0..qry.len() {
        let quality = qual[i];
        let off = ((i & 3) << 3) as u32;
        rseed ^= signed_char_shift(quality, off);
    }

    for (i, &byte) in name.iter().enumerate() {
        if byte == b'/' {
            break;
        }
        let off = ((i & 3) << 3) as u32;
        rseed ^= signed_char_shift(byte, off);
    }

    rseed
}

fn empty_buffer_triplet() -> [Vec<u8>; MAX_ALTERNATIVES] {
    [Vec::new(), Vec::new(), Vec::new()]
}

fn install_reverse(dst: &mut Vec<u8>, src: &[u8]) {
    dst.clear();
    dst.extend(src.iter().rev().copied());
}

fn install_reverse_comp(dst: &mut Vec<u8>, src: &[u8]) {
    dst.clear();
    dst.extend(src.iter().rev().copied().map(|base| {
        debug_assert!(base <= 4, "C++ BTDnaString code must be in 0..=4");
        if base == 4 { 4 } else { base ^ 3 }
    }));
}

fn signed_char_shift(byte: u8, shift: u32) -> u32 {
    (i32::from(byte as i8).wrapping_shl(shift)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    // `hisat2origin/read.h:49,53-80,325-359`.
    #[test]
    fn reset_clears_exact_cpp_fields_and_preserves_mate_and_hitset_slots() {
        let mut read = Read::new();
        read.pat_fw = vec![0, 4];
        read.pat_rc = vec![4, 3];
        read.qual = b"!I".to_vec();
        read.pat_fw_rev = vec![4, 0];
        read.pat_rc_rev = vec![3, 4];
        read.qual_rev = b"I!".to_vec();
        read.read_orig_buf = b"@r\0\nAN\n+\n!I\n".to_vec();
        read.name = b"r/2".to_vec();
        for j in 0..MAX_ALTERNATIVES {
            read.alt_pat_fw[j] = vec![j as u8];
            read.alt_pat_rc[j] = vec![4 - j as u8];
            read.alt_qual[j] = vec![b'A' + j as u8];
            read.alt_pat_fw_rev[j] = vec![j as u8];
            read.alt_pat_rc_rev[j] = vec![4 - j as u8];
            read.alt_qual_rev[j] = vec![b'Z' - j as u8];
        }
        read.rdid = 41;
        read.endid = 42;
        read.mate.write(2);
        read.seed = 0xdead_beef;
        read.ns_ = 9;
        read.alts = 3;
        read.fuzzy = true;
        read.color = true;
        read.primer = b'A' as i8;
        read.trimc = b'2' as i8;
        read.filter = b'1' as i8;
        read.trimmed5 = 5;
        read.trimmed3 = 3;
        let hitset = 0x1234usize as *mut HitSet;
        read.hitset.write(hitset);

        read.reset();

        assert!(read.empty());
        assert_eq!(read.length(), 0);
        assert_eq!(read.rdid, 0);
        assert_eq!(read.endid, 0);
        assert_eq!(read.alts, 0);
        assert_eq!(read.trimmed5, 0);
        assert_eq!(read.trimmed3, 0);
        assert!(read.read_orig_buf.is_empty());
        assert!(read.pat_rc.is_empty());
        assert!(read.qual.is_empty());
        assert!(read.pat_fw_rev.is_empty());
        assert!(read.pat_rc_rev.is_empty());
        assert!(read.qual_rev.is_empty());
        assert!(read.name.is_empty());
        for j in 0..MAX_ALTERNATIVES {
            assert!(read.alt_pat_fw[j].is_empty());
            assert!(read.alt_pat_rc[j].is_empty());
            assert!(read.alt_qual[j].is_empty());
            assert!(read.alt_pat_fw_rev[j].is_empty());
            assert!(read.alt_pat_rc_rev[j].is_empty());
            assert!(read.alt_qual_rev[j].is_empty());
        }
        assert!(!read.color);
        assert!(!read.fuzzy);
        assert_eq!(read.primer, b'?' as i8);
        assert_eq!(read.trimc, b'?' as i8);
        assert_eq!(read.filter, b'?' as i8);
        assert_eq!(read.seed, 0);
        assert_eq!(read.ns(), 0);
        assert_eq!(unsafe { read.mate.assume_init() }, 2);
        assert_eq!(unsafe { read.hitset.assume_init() }, hitset);
    }

    // `hisat2origin/read.h:85-93,138-165`; DNA5 complement:
    // `hisat2origin/sstring.h:2917-2935`.
    #[test]
    fn finalize_constructs_non_color_primary_and_three_alternative_buffers() {
        let mut read = Read::new();
        read.pat_fw = vec![0, 1, 2, 3, 4];
        read.qual = b"!#I~?".to_vec();
        read.alts = 3;
        read.alt_pat_fw = [vec![0, 4, 3], vec![1, 2], vec![4]];
        read.alt_qual = [b"ABC".to_vec(), b"xy".to_vec(), b"!".to_vec()];

        read.finalize();

        assert_eq!(read.ns(), 1);
        assert_eq!(read.pat_rc, vec![4, 0, 1, 2, 3]);
        assert_eq!(read.pat_fw_rev, vec![4, 3, 2, 1, 0]);
        assert_eq!(read.pat_rc_rev, vec![3, 2, 1, 0, 4]);
        assert_eq!(read.qual_rev, b"?~I#!");
        assert_eq!(read.alt_pat_rc, [vec![0, 4, 3], vec![1, 2], vec![4]]);
        assert_eq!(read.alt_pat_fw_rev, [vec![3, 4, 0], vec![2, 1], vec![4]]);
        assert_eq!(read.alt_pat_rc_rev, [vec![3, 4, 0], vec![2, 1], vec![4]]);
        assert_eq!(
            read.alt_qual_rev,
            [b"CBA".to_vec(), b"yx".to_vec(), b"!".to_vec()]
        );
    }

    // Colorspace branch and `j < alts`: `hisat2origin/read.h:138-149,156-164`.
    #[test]
    fn colorspace_reverses_without_complement_and_leaves_inactive_alts_untouched() {
        let mut read = Read::new();
        read.color = true;
        read.pat_fw = vec![0, 1, 4, 3];
        read.qual = b"abcd".to_vec();
        read.alts = 1;
        read.alt_pat_fw[0] = vec![0, 2, 4];
        read.alt_qual[0] = b"123".to_vec();
        read.alt_pat_rc[1] = vec![91];
        read.alt_pat_fw_rev[1] = vec![92];
        read.alt_pat_rc_rev[1] = vec![93];
        read.alt_qual_rev[1] = vec![94];

        read.finalize();

        assert_eq!(read.pat_rc, vec![3, 4, 1, 0]);
        assert_eq!(read.pat_fw_rev, vec![3, 4, 1, 0]);
        assert_eq!(read.pat_rc_rev, vec![0, 1, 4, 3]);
        assert_eq!(read.qual_rev, b"dcba");
        assert_eq!(read.alt_pat_rc[0], vec![4, 2, 0]);
        assert_eq!(read.alt_pat_fw_rev[0], vec![4, 2, 0]);
        assert_eq!(read.alt_pat_rc_rev[0], vec![0, 2, 4]);
        assert_eq!(read.alt_qual_rev[0], b"321");
        assert_eq!(read.alt_pat_rc[1], vec![91]);
        assert_eq!(read.alt_pat_fw_rev[1], vec![92]);
        assert_eq!(read.alt_pat_rc_rev[1], vec![93]);
        assert_eq!(read.alt_qual_rev[1], vec![94]);
    }

    // `ns_` accumulation: `hisat2origin/read.h:85-90`; trim/original fields:
    // `read.h:341-342,349-350,357-358`; seed follows finalize externally at
    // `hisat2origin/pat.cpp:94-103,125-129`.
    #[test]
    fn repeated_finalize_accumulates_ns_without_touching_seed_trim_or_original_buffer() {
        let mut read = Read::new();
        read.pat_fw = vec![4, 0, 4];
        read.qual = b"ABC".to_vec();
        read.seed = 0x1020_3040;
        read.trimmed5 = 2;
        read.trimmed3 = 1;
        read.read_orig_buf = b"@raw\r\nNAN\r\n+\r\nABC\r\n\0".to_vec();

        read.finalize();
        read.finalize();

        assert_eq!(read.ns(), 4);
        assert_eq!(read.seed, 0x1020_3040);
        assert_eq!(read.trimmed5, 2);
        assert_eq!(read.trimmed3, 1);
        assert_eq!(read.read_orig_buf, b"@raw\r\nNAN\r\n+\r\nABC\r\n\0");
    }

    // Empty install boundaries: `hisat2origin/sstring.h:1857-1875,
    // 2917-2935`; lifecycle calls: `hisat2origin/read.h:138-165`.
    #[test]
    fn reconstruction_from_empty_sources_clears_all_active_derived_buffers() {
        let mut read = Read::new();
        read.alts = 1;
        read.pat_rc = vec![1];
        read.pat_fw_rev = vec![2];
        read.pat_rc_rev = vec![3];
        read.qual_rev = vec![4];
        read.alt_pat_rc[0] = vec![5];
        read.alt_pat_fw_rev[0] = vec![6];
        read.alt_pat_rc_rev[0] = vec![7];
        read.alt_qual_rev[0] = vec![8];

        read.construct_rev_comps();
        read.construct_reverses();

        assert!(read.pat_rc.is_empty());
        assert!(read.pat_fw_rev.is_empty());
        assert!(read.pat_rc_rev.is_empty());
        assert!(read.qual_rev.is_empty());
        assert!(read.alt_pat_rc[0].is_empty());
        assert!(read.alt_pat_fw_rev[0].is_empty());
        assert!(read.alt_pat_rc_rev[0].is_empty());
        assert!(read.alt_qual_rev[0].is_empty());
    }

    // Primary orientation selection: `hisat2origin/hi_aligner.h:1528-1529`;
    // seed/index selection: `hisat2origin/aligner_seed.h:2071-2076`.
    #[test]
    fn borrowed_view_matches_cpp_orientation_truth_tables_without_copying() {
        let mut read = Read::new();
        read.pat_fw = vec![0, 1, 2, 3, 4];
        read.qual = b"ABCDE".to_vec();
        read.finalize();

        let view = read.view();

        assert!(std::ptr::eq(view.pat_fw.as_ptr(), read.pat_fw.as_ptr()));
        assert!(std::ptr::eq(view.pat_rc.as_ptr(), read.pat_rc.as_ptr()));
        assert!(std::ptr::eq(
            view.pat_fw_rev.as_ptr(),
            read.pat_fw_rev.as_ptr()
        ));
        assert!(std::ptr::eq(
            view.pat_rc_rev.as_ptr(),
            read.pat_rc_rev.as_ptr()
        ));
        assert!(std::ptr::eq(view.qual.as_ptr(), read.qual.as_ptr()));
        assert!(std::ptr::eq(view.qual_rev.as_ptr(), read.qual_rev.as_ptr()));

        assert_eq!(view.oriented_sequence(true), read.pat_fw);
        assert_eq!(view.oriented_qualities(true), read.qual);
        assert_eq!(view.oriented_sequence(false), read.pat_rc);
        assert_eq!(view.oriented_qualities(false), read.qual_rev);

        let truth_table = [
            (true, true, read.pat_fw.as_slice(), read.qual.as_slice()),
            (
                true,
                false,
                read.pat_fw_rev.as_slice(),
                read.qual_rev.as_slice(),
            ),
            (
                false,
                true,
                read.pat_rc.as_slice(),
                read.qual_rev.as_slice(),
            ),
            (
                false,
                false,
                read.pat_rc_rev.as_slice(),
                read.qual.as_slice(),
            ),
        ];
        for (fw, ebwt_fw, sequence, qualities) in truth_table {
            assert_eq!(view.seed_sequence(fw, ebwt_fw), sequence);
            assert_eq!(view.seed_qualities(fw, ebwt_fw), qualities);
        }

        let genome_hit_read = view.genome_hit_read();
        assert!(std::ptr::eq(
            genome_hit_read.forward.as_ptr(),
            read.pat_fw.as_ptr()
        ));
        assert!(std::ptr::eq(
            genome_hit_read.reverse_complement.as_ptr(),
            read.pat_rc.as_ptr()
        ));
        assert!(std::ptr::eq(
            genome_hit_read.qualities.as_ptr(),
            read.qual.as_ptr()
        ));
        assert!(std::ptr::eq(
            genome_hit_read.reverse_qualities.as_ptr(),
            read.qual_rev.as_ptr()
        ));
    }

    // `hisat2origin/pat.h:55-91`, including slash termination at lines 82-89.
    #[test]
    fn gen_rand_seed_matches_cpp_known_vector_and_stops_name_at_first_slash() {
        let qry = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
        let qual = b"ABCDEIIIII";

        let seed = gen_rand_seed(&qry, qual, b"read42/1 extra", 0);

        assert_eq!(seed, 1_259_502_796);
        assert_eq!(seed, gen_rand_seed(&qry, qual, b"read42", 0));
        assert_eq!(seed, gen_rand_seed(&qry, qual, b"read42/2", 0));
    }

    // Full raw-name loop: `hisat2origin/pat.h:80-89`.  The expected values
    // were evaluated with the authoritative GCC release flags from
    // `hisat2origin/Makefile:175-180,381-383`.
    #[test]
    fn gen_rand_seed_consumes_every_raw_name_byte_until_the_first_slash() {
        let qry = [0, 1, 2, 3, 4, 0];
        let qual = b"ABCDEF";
        let full_name = b"raw name\0\x80\xfftail";
        let slash_name = b"pre\xff/1 ignore\x80";

        assert_eq!(gen_rand_seed(&qry, qual, full_name, 17), 190_205_927);
        assert_eq!(gen_rand_seed(&qry, qual, slash_name, 17), 3_309_688_042);
        assert_eq!(
            gen_rand_seed(&qry, qual, slash_name, 17),
            gen_rand_seed(&qry, qual, b"pre\xff", 17)
        );
    }

    // Sequence shift cycle: `hisat2origin/pat.h:64-71`; quality/name shift
    // cycles: `pat.h:72-89`; unsigned seed arithmetic: `pat.h:63`.
    #[test]
    fn gen_rand_seed_covers_uint32_wrap_and_all_shift_cycle_boundaries() {
        let qry = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 2, 4];
        let qual = b"!\"#$%&'()*+,-./01";
        let name = b"abcdefghijk";

        assert_eq!(gen_rand_seed(&qry, qual, name, u32::MAX), 3_477_010_560);
    }

    // Signed `char` promotion in `hisat2origin/pat.h:74-78,82-88`; the
    // authoritative x86-64 GCC build has signed plain `char`.
    #[test]
    fn gen_rand_seed_preserves_signed_char_quality_and_name_bits() {
        let qry = [0, 1, 2, 3];
        let qual = [127, 128, 255, 64];
        let name = [b'n', 128, 255, b'x'];

        assert_eq!(gen_rand_seed(&qry, &qual, &name, 7), 1_883_888_001);
    }

    // Quality loop is bounded by `qlen`, `hisat2origin/pat.h:64,72-79`.
    #[test]
    fn gen_rand_seed_ignores_quality_suffix_beyond_query_length() {
        let qry = [0, 1, 2];
        let prefix = [b'A', b'B', b'C'];
        let with_suffix = [b'A', b'B', b'C', 0, 255];

        assert_eq!(
            gen_rand_seed(&qry, &prefix, b"name", 11),
            gen_rand_seed(&qry, &with_suffix, b"name", 11)
        );
    }

    // C++ indexes `qual[i]` for every `i < qlen`, `hisat2origin/pat.h:64,
    // 74-75`; no short-quality padding rule exists.
    #[test]
    #[should_panic]
    fn gen_rand_seed_does_not_tolerate_a_quality_buffer_shorter_than_query() {
        let _ = gen_rand_seed(&[0, 1], b"!", b"name", 0);
    }
}
