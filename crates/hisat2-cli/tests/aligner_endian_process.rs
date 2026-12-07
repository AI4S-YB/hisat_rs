//! A big-endian index must align exactly like the same index in host byte order.
//!
//! `scripts/smoke.py` writes `TOY_REFERENCE` with `random.Random(14)`. On it, an aligner that
//! keeps the C++ POPCNT branch for a switched-endian index never finishes; on the xorshift
//! reference it finishes with different alignments. Both are covered here.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "hisat2-rs-aligner-endian-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self { path }
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("aligner endian test evidence retained at {}", self.path.display());
            return;
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_under_deadline(command: &mut Command, seconds: u64) -> Output {
    let mut bounded = Command::new("timeout");
    bounded.arg("--kill-after=5s").arg(format!("{seconds}s"));
    bounded.arg(command.get_program());
    bounded.args(command.get_args());
    for (key, value) in command.get_envs() {
        match value {
            Some(value) => {
                bounded.env(key, value);
            }
            None => {
                bounded.env_remove(key);
            }
        }
    }
    if let Some(directory) = command.get_current_dir() {
        bounded.current_dir(directory);
    }
    bounded.output().unwrap()
}

fn member(basename: &Path, part: u8) -> PathBuf {
    PathBuf::from(format!("{}.{}.ht2", basename.display(), part))
}

fn little_word(image: &[u8], offset: usize) -> usize {
    u32::from_le_bytes(image[offset..offset + 4].try_into().unwrap()) as usize
}

fn swap_words(image: &mut [u8], start: usize, end: usize) {
    assert_eq!((end - start) % 4, 0);
    for offset in (start..end).step_by(4) {
        image[offset..offset + 4].reverse();
    }
}

/// Re-encode a small linear index the way `hisat2-build` writes it on a big-endian host.
///
/// The packed BWT payload inside each side is a byte array, so it keeps its bytes. Every
/// multi-byte word around it (the header, the side counters, and the offset tables) changes
/// byte order. `hisat2-build --big` only records a flag, so the conversion is done here.
fn to_big_endian(little: &Path, big: &Path) {
    let mut primary = fs::read(member(little, 1)).unwrap();
    let header: Vec<usize> = (0..12).map(|index| little_word(&primary, index * 4)).collect();
    let [sentinel, _, text_len, stored_gbwt_len, _, line_rate, _, _, ftab_chars, eftab_len, _, n_pat] =
        header[..]
            .try_into()
            .unwrap();
    assert_eq!(sentinel, 1);
    let fragment_cursor = 48 + 4 * n_pat;
    let n_frag = little_word(&primary, fragment_cursor);
    let gbwt_start = fragment_cursor + 4 + n_frag * 12;
    let linear = stored_gbwt_len == 0 || stored_gbwt_len == text_len + 1;
    assert!(linear, "the conversion covers linear indexes only");
    let gbwt_len = if stored_gbwt_len == 0 {
        text_len + 1
    } else {
        stored_gbwt_len
    };
    let side_size = 1usize << line_rate;
    let payload_size = side_size - 4 * 4;
    let packed_size = gbwt_len / 4 + 1;
    let sides = (packed_size + payload_size - 1) / payload_size;
    let gbwt_end = gbwt_start + sides * side_size;
    let zoffs = little_word(&primary, gbwt_end);
    let trailer_end =
        gbwt_end + 4 * (1 + zoffs + 5 + (1usize << (ftab_chars * 2)) + 1 + eftab_len);
    assert!(trailer_end <= primary.len());
    swap_words(&mut primary, 0, gbwt_start);
    for side_start in (gbwt_start..gbwt_end).step_by(side_size) {
        swap_words(&mut primary, side_start + payload_size, side_start + side_size);
    }
    swap_words(&mut primary, gbwt_end, trailer_end);
    fs::write(member(big, 1), &primary).unwrap();

    let mut secondary = fs::read(member(little, 2)).unwrap();
    assert_eq!(little_word(&secondary, 0), 1);
    let secondary_len = secondary.len();
    swap_words(&mut secondary, 0, secondary_len);
    fs::write(member(big, 2), &secondary).unwrap();
    for part in 3..=8 {
        fs::copy(member(little, part), member(big, part)).unwrap();
    }
}

fn build_index(dir: &TestDir, builder: &str) -> PathBuf {
    let basename = dir.path.join("little");
    let mut command = Command::new(builder);
    command
        .arg("--quiet")
        .args(["-p", "1"])
        .arg(dir.path.join("reference.fa"))
        .arg(&basename);
    let output = run_under_deadline(&mut command, 120);
    assert!(
        output.status.success(),
        "index build failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for part in 1..=8 {
        assert!(member(&basename, part).is_file(), "missing index member {part}");
    }
    basename
}

fn align(dir: &TestDir, aligner: &str, index: &Path, label: &str) -> Vec<u8> {
    let sam = dir.path.join(format!("{label}.sam"));
    let mut command = Command::new(aligner);
    command
        .arg("-x")
        .arg(index)
        .arg("-U")
        .arg(dir.path.join("reads.fq"))
        .arg("-S")
        .arg(&sam)
        .args([
            "-p",
            "1",
            "--no-spliced-alignment",
            "--reorder",
            "--seed",
            "0",
            "--no-head",
            "-q",
        ]);
    let output = run_under_deadline(&mut command, 60);
    assert_ne!(
        output.status.code(),
        Some(124),
        "aligner did not finish on the {label}-endian index; SAM retained at {}",
        sam.display()
    );
    assert!(
        output.status.success(),
        "alignment failed on the {label}-endian index: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    fs::read(&sam).unwrap()
}

const TOY_REFERENCE: &str = "ACGGGATGTTTAGCGGGGCCGCAAAGAAGCTTTAAGCATCGTCTGGAAAGGAACTAATTCTTGTTTTAGTTCTTACTGTATTAGGTGGGCATGATAACGAAGGGAACCACGGCCCGGGACCGTTCTGTACTTGAGACCACCGTTCTAAGGTTCTCACCCACGATTGTGAGAAATAACAAGACTCATTTAGAGCGACAGAATTTGGGAGCGGCTAATGTTGTCATTCTACCCGACATAACGTTCAACGTCTAGTCGGTGACTCGTGACAAGTGGGCCACACCGTTGCGCGGTAAAGGCGCCACTGTATATACACTCACGTAAACCACTTGTAGAGGCTTAGATGAATCCAGCGTACATGTCTCTGCGCCAGCACCCTGACCACGAGCCGCCAGCATGTTCATCTCGCGATTATGTGGGAAGACCCTGTTTTATCAGACTTTGGTTGTGGCACGATTACTAACTCCCTACGCAGGACAAAACTCAGGTTATAAAATCACAGGAACTGCCGGTTCTCCTCGTCAATGTCCTGGTGAAGACAAAGACGTTTCGTCACTTCGAGAGGGTCATATATTGAGAGCGCAGTTAGGGCGGGTAATTGAGTGGCCAGCCTCTGTTGAATGACTCTTAGGGTTTGGTTCGCTTTTGCATGCACAACACACTCCCATGCATTACATCCCGTGCCGGTGCTGCGGAACTTGAAATTTCCAGTACGTGGTAAATAATCACAGTCGACGAGCGACTTTAGTAGAACGATATACCTAAACGCCCACCCCGGTCCAATATGTATTTGAGCACGGATCTAGCAACCAACCGAGTCGCTATTAAGAAAAAAATTCTATCTCGCTTGGATAGACTGGTCGTAGAAGTAACGATAACGCTGTCTATCCCGTCTCACTTTGCTCTTCGTCCACTTCACCAGCGTGACCTCTCCTGTCGACTCAGGTACTTGAAAGCGCAGATTTTCACAGCGAAAGTCGTCCCAGGCCGCGCTGGTCGAGGGGAGCGCTCTCCATGGTGAGACAGT";

fn xorshift_reference() -> String {
    let mut state = 0x459ea207u32;
    let mut reference = String::new();
    for _ in 0..2051 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        reference.push(b"ACGT"[(state & 3) as usize] as char);
    }
    reference
}

fn check_reference(label: &str, reference: &str) {
    let dir = TestDir::new();
    let builder = env!("CARGO_BIN_EXE_hisat2-build-rs");
    let aligner = env!("CARGO_BIN_EXE_hisat2-rs");
    fs::write(
        dir.path.join("reference.fa"),
        format!(">toy\n{reference}\n"),
    )
    .unwrap();
    let mut reads = String::new();
    let mut read_count = 0;
    let step = ((reference.len() - 75) / 160).max(1);
    for start in (0..reference.len() - 75).step_by(step) {
        let query = &reference[start..start + 75];
        reads.push_str(&format!("@query-{start}\n{query}\n+\n{}\n", "I".repeat(75)));
        read_count += 1;
    }
    fs::write(dir.path.join("reads.fq"), reads).unwrap();

    let little = build_index(&dir, builder);
    let big = dir.path.join("big");
    to_big_endian(&little, &big);
    assert_ne!(
        fs::read(member(&little, 1)).unwrap(),
        fs::read(member(&big, 1)).unwrap(),
        "{label}: the converted index still has the host byte order"
    );
    let little_sam = align(&dir, aligner, &little, "little");
    let big_sam = align(&dir, aligner, &big, "big");
    let records = little_sam
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty() && line[0] != b'@')
        .count();
    assert_eq!(records, read_count, "{label}: little-endian alignments");
    assert_eq!(little_sam, big_sam, "{label}: byte order changed the alignments");
}

#[test]
fn aligner_reads_big_and_little_endian_indexes_with_the_same_output() {
    check_reference("toy", TOY_REFERENCE);
    check_reference("xorshift", &xorshift_reference());
}
