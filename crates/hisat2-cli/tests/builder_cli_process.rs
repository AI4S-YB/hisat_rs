use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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
            "hisat2-build-rs-cli-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self { path }
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("builder test evidence retained at {}", self.path.display());
            return;
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn bounded_builder_cli_matches_pristine_for_declared_complete_families() {
    let dir = TestDir::new();
    let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
    let rust_builder = env!("CARGO_BIN_EXE_hisat2-build-rs");
    let fasta = b">chrA description\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAANNAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n>chrB\nCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC\n";
    let snps = b"snp1 single chrA 52 C\nins insertion chrB 5 GT\n";
    let haplotypes = b"h2 chrB 5 5 ins\nh1 chrA 52 52 snp1\n";
    let splice_sites = b"# comment\nchrA 50 70 +\nchrA 10 30 +\nchrB 20 40 -\n";
    let exons = b"# comment\nchrA 42 50 -\nchrA 0 10 +\nchrB 10 20 +\n";
    let fasta_path = dir.path.join("reference.fa");
    let snp_path = dir.path.join("variants.snp");
    let haplotype_path = dir.path.join("variants.ht");
    let splice_site_path = dir.path.join("sites.ss");
    let exon_path = dir.path.join("features.exon");
    fs::write(&fasta_path, fasta).unwrap();
    fs::write(&snp_path, snps).unwrap();
    fs::write(&haplotype_path, haplotypes).unwrap();
    fs::write(&splice_site_path, splice_sites).unwrap();
    fs::write(&exon_path, exons).unwrap();

    for (large, big, pristine_name, extension) in [
        (false, false, "hisat2-build-s", "ht2"),
        (false, true, "hisat2-build-s", "ht2"),
        (true, false, "hisat2-build-l", "ht2l"),
        (true, true, "hisat2-build-l", "ht2l"),
    ] {
        let label = format!(
            "{}_{}",
            if large { "large" } else { "small" },
            if big { "big" } else { "little" }
        );
        let pristine_basename = dir.path.join(format!("pristine_{label}"));
        let rust_basename = dir.path.join(format!("rust_{label}"));
        let mut pristine = Command::new(origin.join(pristine_name));
        pristine
            .arg("--quiet")
            .arg("-p")
            .arg("1")
            .arg("--ntoa")
            .arg("--snp")
            .arg(&snp_path)
            .arg("--haplotype")
            .arg(&haplotype_path)
            .arg("--ss")
            .arg(&splice_site_path)
            .arg("--exon")
            .arg(&exon_path);
        if big {
            pristine.arg("--big");
        }
        let pristine_output = pristine
            .arg(&fasta_path)
            .arg(&pristine_basename)
            .output()
            .unwrap();
        assert!(
            pristine_output.status.success(),
            "pristine {label} failed:\n{}",
            String::from_utf8_lossy(&pristine_output.stderr)
        );

        let mut rust = Command::new(rust_builder);
        rust.arg("--quiet")
            .arg("-p")
            .arg("1")
            .arg("--ntoa")
            .arg("--snp")
            .arg(&snp_path)
            .arg("--haplotype")
            .arg(&haplotype_path)
            .arg("--ss")
            .arg(&splice_site_path)
            .arg("--exon")
            .arg(&exon_path);
        if large {
            rust.arg("--large-index");
        }
        if big {
            rust.arg("--big");
        }
        let rust_output = rust.arg(&fasta_path).arg(&rust_basename).output().unwrap();
        assert!(
            rust_output.status.success(),
            "Rust {label} failed:\n{}",
            String::from_utf8_lossy(&rust_output.stderr)
        );

        for part in 1..=8 {
            let pristine_bytes = fs::read(index_path(&pristine_basename, part, extension)).unwrap();
            let rust_bytes = fs::read(index_path(&rust_basename, part, extension)).unwrap();
            assert_eq!(rust_bytes, pristine_bytes, "{label} part {part}");
        }
    }
}

#[test]
fn bounded_builder_cli_matches_pristine_for_default_linear_families() {
    let dir = TestDir::new();
    let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
    let rust_builder = env!("CARGO_BIN_EXE_hisat2-build-rs");
    let first_fasta = dir.path.join("linear-a.fa");
    let second_fasta = dir.path.join("linear-b.fa");
    fs::write(
        &first_fasta,
        b">chrA description retained\nACGTNNACGTACGTACGT\n",
    )
    .unwrap();
    fs::write(&second_fasta, b">chrB\nTTTTCCCCAAAAGGGG\n").unwrap();
    let reference_list = format!("{},{}", first_fasta.display(), second_fasta.display());

    for (large, big, pristine_name, extension) in [
        (false, false, "hisat2-build-s", "ht2"),
        (false, true, "hisat2-build-s", "ht2"),
        (true, false, "hisat2-build-l", "ht2l"),
        (true, true, "hisat2-build-l", "ht2l"),
    ] {
        let label = format!(
            "linear_{}_{}",
            if large { "large" } else { "small" },
            if big { "big" } else { "little" }
        );
        let pristine_basename = dir.path.join(format!("pristine_{label}"));
        let rust_basename = dir.path.join(format!("rust_{label}"));
        let mut pristine = Command::new(origin.join(pristine_name));
        pristine.arg("--quiet").arg("-p").arg("2");
        if big {
            pristine.arg("--big");
        }
        let pristine_output = pristine
            .arg(&reference_list)
            .arg(&pristine_basename)
            .output()
            .unwrap();
        assert!(
            pristine_output.status.success(),
            "pristine {label} failed:\n{}",
            String::from_utf8_lossy(&pristine_output.stderr)
        );

        let mut rust = Command::new(rust_builder);
        rust.arg("--quiet").arg("-p").arg("2");
        if large {
            rust.arg("--large-index");
        }
        if big {
            rust.arg("--big");
        }
        let rust_output = rust
            .arg(&reference_list)
            .arg(&rust_basename)
            .output()
            .unwrap();
        assert!(
            rust_output.status.success(),
            "Rust {label} failed:\n{}",
            String::from_utf8_lossy(&rust_output.stderr)
        );

        for part in 1..=8 {
            let pristine_bytes = fs::read(index_path(&pristine_basename, part, extension)).unwrap();
            let rust_bytes = fs::read(index_path(&rust_basename, part, extension)).unwrap();
            assert_eq!(rust_bytes, pristine_bytes, "{label} part {part}");
        }
    }
}

#[test]
fn bounded_builder_cli_matches_pristine_for_graph_repeat_families() {
    let dir = TestDir::new();
    let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
    let rust_builder = env!("CARGO_BIN_EXE_hisat2-build-rs");
    let mut parent_a = "ACGT".repeat(150).into_bytes();
    parent_a[250] = b'N';
    let parent = format!(
        ">chrA description retained in FASTA\n{}\n>chrB\n{}\n",
        String::from_utf8(parent_a).unwrap(),
        "TGCA".repeat(150)
    );
    let mut repeat_a = "ACGT".repeat(25).into_bytes();
    repeat_a[50] = b'N';
    let repeat = format!(
        ">repA description retained in FASTA\n{}\n>repB\n{}TG\n",
        String::from_utf8(repeat_a).unwrap(),
        "TGCA".repeat(17)
    );
    let repeat_info = b">familyA*1 repA 0 60 2 2 asub,ains chrA:300:- chrB:40:+\n\
>familyA*0 repA 10 50 1 1 zdel chrA:20:+\n\
>familyB*0 repA 60 40 1 0 chrB:200:-\n\
>familyC*0 repB 0 70 2 1 bsub chrB:300:+ chrA:100:-\n";
    let parent_snps = b"parent_snp single chrA 100 C\n";
    let repeat_snps = b"zdel deletion repA 30 3\n\
bsub single repB 4 A\n\
ains insertion repA 20 GT\n\
asub single repA 8 C\n";
    let repeat_haplotypes = b"h_second repB 4 4 bsub\n\
h_multi repA 8 32 asub,ains,zdel\n";
    let parent_path = dir.path.join("repeat-parent.fa");
    let repeat_path = dir.path.join("repeat-reference.fa");
    let repeat_info_path = dir.path.join("repeat.info");
    let parent_snp_path = dir.path.join("parent.snp");
    let repeat_snp_path = dir.path.join("repeat.snp");
    let repeat_haplotype_path = dir.path.join("repeat.ht");
    fs::write(&parent_path, parent).unwrap();
    fs::write(&repeat_path, repeat).unwrap();
    fs::write(&repeat_info_path, repeat_info).unwrap();
    fs::write(&parent_snp_path, parent_snps).unwrap();
    fs::write(&repeat_snp_path, repeat_snps).unwrap();
    fs::write(&repeat_haplotype_path, repeat_haplotypes).unwrap();

    for (large, big, pristine_name, extension) in [
        (false, false, "hisat2-build-s", "ht2"),
        (false, true, "hisat2-build-s", "ht2"),
        (true, false, "hisat2-build-l", "ht2l"),
        (true, true, "hisat2-build-l", "ht2l"),
    ] {
        let label = format!(
            "repeat_{}_{}",
            if large { "large" } else { "small" },
            if big { "big" } else { "little" }
        );
        let pristine_basename = dir.path.join(format!("pristine_{label}"));
        let rust_basename = dir.path.join(format!("rust_{label}"));
        let mut pristine = Command::new(origin.join(pristine_name));
        pristine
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
        if big {
            pristine.arg("--big");
        }
        let output = pristine
            .arg(&parent_path)
            .arg(&pristine_basename)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "pristine {label} failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );

        let mut rust = Command::new(rust_builder);
        rust.arg("--quiet")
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
        if large {
            rust.arg("--large-index");
        }
        if big {
            rust.arg("--big");
        }
        let output = rust.arg(&parent_path).arg(&rust_basename).output().unwrap();
        assert!(
            output.status.success(),
            "Rust {label} failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );

        for part in 1..=8 {
            assert_eq!(
                fs::read(index_path(&rust_basename, part, extension)).unwrap(),
                fs::read(index_path(&pristine_basename, part, extension)).unwrap(),
                "{label} parent part {part}"
            );
        }
        let rust_repeat = PathBuf::from(format!("{}.rep", rust_basename.display()));
        let pristine_repeat = PathBuf::from(format!("{}.rep", pristine_basename.display()));
        for part in [1, 2, 3, 4, 7, 8] {
            assert_eq!(
                fs::read(index_path(&rust_repeat, part, extension)).unwrap(),
                fs::read(index_path(&pristine_repeat, part, extension)).unwrap(),
                "{label} repeat part {part}"
            );
        }
        for part in [5, 6] {
            assert!(!index_path(&rust_repeat, part, extension).exists());
            assert!(!index_path(&pristine_repeat, part, extension).exists());
        }
    }

    let missing_info_basename = dir.path.join("repeat-missing-info");
    let missing_info_path = dir.path.join("missing-repeat.info");
    let output = Command::new(rust_builder)
        .arg("--quiet")
        .arg("-p")
        .arg("2")
        .arg("--ntoa")
        .arg("--snp")
        .arg(&parent_snp_path)
        .arg("--repeat-ref")
        .arg(&repeat_path)
        .arg("--repeat-info")
        .arg(&missing_info_path)
        .arg("--repeat-snp")
        .arg(&repeat_snp_path)
        .arg(&parent_path)
        .arg(&missing_info_basename)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(&missing_info_path.to_string_lossy()[..])
    );
    let missing_info_repeat = PathBuf::from(format!("{}.rep", missing_info_basename.display()));
    assert!((1..=8).all(|part| !index_path(&missing_info_basename, part, "ht2").exists()));
    assert!((1..=8).all(|part| !index_path(&missing_info_repeat, part, "ht2").exists()));

    let late_basename = dir.path.join("repeat-late-part2");
    let late_repeat = PathBuf::from(format!("{}.rep", late_basename.display()));
    let blocked_part2 = index_path(&late_repeat, 2, "ht2");
    fs::create_dir(&blocked_part2).unwrap();
    fs::write(blocked_part2.join("keep"), b"nonempty").unwrap();
    let output = Command::new(rust_builder)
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
        .arg(&late_basename)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!((1..=8).all(|part| !index_path(&late_basename, part, "ht2").exists()));
    assert!(
        (1..=8)
            .filter(|&part| part != 2)
            .all(|part| !index_path(&late_repeat, part, "ht2").exists())
    );
    assert!(blocked_part2.join("keep").exists());
}

#[test]
fn repeat_parent_omitted_and_empty_splice_sites_match_their_pristine_families() {
    let dir = TestDir::new();
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixture = manifest.join("../../evaluation/tests/repeat_minimal");
    let pristine = manifest.join("../../../hisat2origin/hisat2-build-l");
    let rust = Path::new(env!("CARGO_BIN_EXE_hisat2-build-rs"));
    let empty_sites = dir.path.join("empty.ss");
    fs::write(&empty_sites, b"").unwrap();

    for mode in ["omitted", "empty"] {
        for (implementation, builder) in [("pristine", pristine.as_path()), ("rust", rust)] {
            let output_dir = dir.path.join(mode).join(implementation);
            fs::create_dir_all(&output_dir).unwrap();
            let mut cmd = Command::new(builder);
            cmd.current_dir(&output_dir).args(["--quiet", "-p", "1"]);
            if implementation == "rust" {
                cmd.arg("--large-index");
            }
            if mode == "empty" {
                cmd.arg("--ss").arg(&empty_sites);
            }
            let output = cmd
                .arg("--repeat-ref")
                .arg(fixture.join("repeat.fa"))
                .arg("--repeat-info")
                .arg(fixture.join("repeat.info"))
                .arg(fixture.join("genome.fa"))
                .arg("index")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{mode}/{implementation}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(fs::read_dir(output_dir).unwrap().count(), 14);
        }
    }

    let parent_files = (1..=8).map(|part| format!("index.{part}.ht2l"));
    let repeat_files = [1, 2, 3, 4, 7, 8]
        .into_iter()
        .map(|part| format!("index.rep.{part}.ht2l"));
    let mut differing_files = Vec::new();
    for file in parent_files.chain(repeat_files) {
        let read = |mode: &str, implementation: &str| {
            fs::read(dir.path.join(mode).join(implementation).join(&file)).unwrap()
        };
        let omitted = read("omitted", "pristine");
        let empty = read("empty", "pristine");
        assert!(read("omitted", "rust") == omitted, "omitted: {file}");
        assert!(read("empty", "rust") == empty, "empty: {file}");
        if omitted != empty {
            differing_files.push(file);
        }
    }
    assert_eq!(
        differing_files,
        ["index.1.ht2l", "index.5.ht2l", "index.rep.1.ht2l"]
    );
}

#[test]
fn bounded_builder_cli_rejects_uncovered_scope_and_rolls_back_input_errors() {
    let dir = TestDir::new();
    let rust_builder = env!("CARGO_BIN_EXE_hisat2-build-rs");
    let fasta_path = dir.path.join("reference.fa");
    fs::write(&fasta_path, b">chr\nACGTACGTACGTACGT\n").unwrap();
    let basename = dir.path.join("missing_alt");
    let missing_snp = dir.path.join("missing.snp");
    let output = Command::new(rust_builder)
        .arg("--quiet")
        .arg("--snp")
        .arg(&missing_snp)
        .arg(&fasta_path)
        .arg(&basename)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains(&missing_snp.to_string_lossy()[..]));
    assert!((1..=8).all(|part| !index_path(&basename, part, "ht2").exists()));

    let missing_fasta_basename = dir.path.join("missing_fasta");
    let missing_fasta = dir.path.join("missing.fa");
    let output = Command::new(rust_builder)
        .arg("--quiet")
        .arg(&missing_fasta)
        .arg(&missing_fasta_basename)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains(&missing_fasta.to_string_lossy()[..]));
    assert!((1..=8).all(|part| !index_path(&missing_fasta_basename, part, "ht2").exists()));

    let late_failure_basename = dir.path.join("late_linear_failure");
    let blocked_part = index_path(&late_failure_basename, 6, "ht2");
    fs::create_dir(&blocked_part).unwrap();
    fs::write(blocked_part.join("keep"), b"nonempty").unwrap();
    let output = Command::new(rust_builder)
        .arg("--quiet")
        .arg("-p")
        .arg("2")
        .arg(&fasta_path)
        .arg(&late_failure_basename)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        (1..=8)
            .filter(|&part| part != 6)
            .all(|part| { !index_path(&late_failure_basename, part, "ht2").exists() })
    );
    assert!(blocked_part.join("keep").exists());

    let unsupported = Command::new(rust_builder)
        .arg("--repeat-min")
        .arg("10")
        .arg(&fasta_path)
        .arg(dir.path.join("unsupported"))
        .output()
        .unwrap();
    assert!(!unsupported.status.success());
    assert!(String::from_utf8_lossy(&unsupported.stderr).contains("unsupported option"));

    let haplotype_only = Command::new(rust_builder)
        .arg("--haplotype")
        .arg("variants.ht")
        .arg(&fasta_path)
        .arg(dir.path.join("haplotype_only"))
        .output()
        .unwrap();
    assert!(!haplotype_only.status.success());
    assert!(String::from_utf8_lossy(&haplotype_only.stderr).contains("--haplotype requires"));

    let help = Command::new(rust_builder).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Bounded parent-only"));
}

fn index_path(basename: &Path, part: u8, extension: impl AsRef<OsStr>) -> PathBuf {
    PathBuf::from(format!(
        "{}.{part}.{}",
        basename.display(),
        extension.as_ref().to_string_lossy()
    ))
}

#[test]
fn linear_sa_controls_match_pristine_across_width_endian_threads_and_inputs() {
    let dir = TestDir::new();
    let origin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin");
    let mut state = 0x459ea207u32;
    let mut random = String::new();
    for _ in 0..2051 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        random.push(b"ACGT"[(state & 3) as usize] as char);
    }
    let primary = dir.path.join("random.fa");
    let second = dir.path.join("repeat.fa");
    let tiny = dir.path.join("tiny.fa");
    fs::write(
        &primary,
        format!(">random\n{random}\n>gaps\nNNACGTNNNNACGNN\n"),
    )
    .unwrap();
    fs::write(
        &second,
        format!(">repeat\n{}T\n>single\nA\n", "ACGT".repeat(263)),
    )
    .unwrap();
    fs::write(&tiny, b">tiny\nA\n").unwrap();
    let inputs = [
        format!("{},{}", primary.display(), second.display()),
        tiny.display().to_string(),
    ];
    let controls: &[&[&str]] = &[
        &[],
        &["--bmax", "193", "--dcv", "16"],
        &["--bmaxdivn=7", "--dcv=8193", "--noauto"],
        &["--bmax=181", "--bmaxdivn", "5", "-a"],
        &["--bmaxdivn=5", "--bmax=179", "--dcv=4"],
    ];
    let mut failures = Vec::new();
    let mut verified_families = 0;
    for large in [false, true] {
        for big in [false, true] {
            for threads in [1, 2, 8] {
                for (input_id, input) in inputs.iter().enumerate() {
                    for (control_id, control) in controls.iter().enumerate() {
                        let label = format!("{large}-{big}-p{threads}-i{input_id}-c{control_id}");
                        let cpp_base = dir.path.join(format!("cpp-{label}"));
                        let rust_base = dir.path.join(format!("rust-{label}"));
                        let mut both_succeeded = true;
                        for (binary, basename, is_rust) in [
                            (
                                origin.join(if large {
                                    "hisat2-build-l"
                                } else {
                                    "hisat2-build-s"
                                }),
                                &cpp_base,
                                false,
                            ),
                            (
                                PathBuf::from(env!("CARGO_BIN_EXE_hisat2-build-rs")),
                                &rust_base,
                                true,
                            ),
                        ] {
                            let mut command = Command::new("timeout");
                            command
                                .arg("120s")
                                .arg(binary)
                                .arg("--quiet")
                                .args(["-p", &threads.to_string()])
                                .args(*control);
                            if big {
                                command.arg("--big");
                            }
                            if is_rust && large {
                                command.arg("--large-index");
                            }
                            command.arg(input).arg(basename);
                            let output = command.output().unwrap();
                            if !output.status.success() {
                                both_succeeded = false;
                                let prefix = if is_rust { "rust" } else { "cpp" };
                                fs::write(
                                    dir.path.join(format!("{prefix}-{label}.stdout")),
                                    &output.stdout,
                                )
                                .unwrap();
                                fs::write(
                                    dir.path.join(format!("{prefix}-{label}.stderr")),
                                    &output.stderr,
                                )
                                .unwrap();
                                let failure = format!(
                                    "{label} rust={is_rust}: {:?}; {command:?}",
                                    output.status
                                );
                                eprintln!("{failure}");
                                failures.push(failure);
                            }
                        }
                        // A failed authority remains a failed gate. Continue the
                        // independent cases so it cannot hide their outcomes.
                        if !both_succeeded {
                            continue;
                        }
                        let extension = if large { "ht2l" } else { "ht2" };
                        let mut identical = true;
                        for part in 1..=8 {
                            let cpp_path = index_path(&cpp_base, part, extension);
                            let rust_path = index_path(&rust_base, part, extension);
                            if fs::read(&rust_path).unwrap() != fs::read(&cpp_path).unwrap() {
                                identical = false;
                                failures.push(format!("{label} part {part}: byte mismatch"));
                            }
                        }
                        if identical {
                            verified_families += 1;
                            for part in 1..=8 {
                                fs::remove_file(index_path(&cpp_base, part, extension)).unwrap();
                                fs::remove_file(index_path(&rust_base, part, extension)).unwrap();
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "linear SA matrix: {verified_families}/120 families verified, {} failed processes/parts",
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg(target_os = "linux")]
fn linear_sa_resource_limit_retries_and_preserves_old_family_in_noauto_mode() {
    use std::os::unix::process::CommandExt;
    let dir = TestDir::new();
    let origin =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hisat2origin/hisat2-build-s");
    let fasta_path = dir.path.join("million.fa");
    let mut fasta = b">million\n".to_vec();
    let mut state = 0x47926141u32;
    for _ in 0..1_000_000 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        fasta.push(b"ACGT"[(state & 3) as usize]);
    }
    fasta.push(b'\n');
    fs::write(&fasta_path, fasta).unwrap();
    for threads in [1, 2] {
        let cpp_base = dir.path.join(format!("cpp-p{threads}"));
        let output = Command::new("timeout")
            .arg("120s")
            .arg(&origin)
            .args(["--quiet", "-p", &threads.to_string()])
            .arg(&fasta_path)
            .arg(&cpp_base)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "C++ failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let rust_base = dir.path.join(format!("rust-p{threads}"));
        for noauto in [false, true] {
            let mut command = Command::new("timeout");
            command
                .arg("120s")
                .arg(env!("CARGO_BIN_EXE_hisat2-build-rs"))
                .args([
                    "--quiet",
                    "-p",
                    &threads.to_string(),
                    "--bmax",
                    "1073741824",
                ]);
            if noauto {
                command.arg("--noauto");
            }
            command
                .arg(&fasta_path)
                .arg(&rust_base)
                .env("TMPDIR", &dir.path);
            unsafe {
                command.pre_exec(|| {
                    let limit = libc::rlimit {
                        rlim_cur: 512 * 1024 * 1024,
                        rlim_max: 512 * 1024 * 1024,
                    };
                    if libc::setrlimit(libc::RLIMIT_AS, &limit) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            let output = command.output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            let allocation_failures = stderr.matches("linear SA allocation failure:").count();
            let retries = stderr.matches("linear SA retry:").count();
            if noauto {
                assert_eq!(
                    output.status.code(),
                    Some(1),
                    "noauto: {:?} {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    String::from_utf8_lossy(&output.stderr).contains("memory allocation failed")
                );
                assert_eq!(
                    allocation_failures, 1,
                    "--noauto must stop at its first failed probe"
                );
                assert_eq!(retries, 0, "--noauto must never begin another attempt");
            } else {
                assert!(
                    output.status.success(),
                    "automatic p{threads}: {:?} {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    allocation_failures > 0,
                    "limit did not exercise an allocation retry"
                );
                assert_eq!(
                    retries, allocation_failures,
                    "each failed probe must lead to one retry before success"
                );
            }
            eprintln!(
                "RLIMIT_AS=512MiB p{threads} noauto={noauto} allocation_failures={allocation_failures} exit={:?}\n{stderr}",
                output.status.code()
            );
            for part in 1..=8 {
                assert_eq!(
                    fs::read(index_path(&rust_base, part, "ht2")).unwrap(),
                    fs::read(index_path(&cpp_base, part, "ht2")).unwrap(),
                    "p{threads} noauto={noauto} part {part}"
                );
            }
            assert!(fs::read_dir(&dir.path).unwrap().all(|entry| {
                let name = entry.unwrap().file_name().to_string_lossy().into_owned();
                !name.contains("hisat2-rs-") && !name.ends_with(".sa")
            }));
        }
    }
}

#[test]
fn linear_controls_reject_graph_input_before_creating_staging_files() {
    let dir = TestDir::new();
    let basename = dir.path.join("old");
    for part in 1..=8 {
        fs::write(
            index_path(&basename, part, "ht2"),
            format!("old part {part}"),
        )
        .unwrap();
    }
    for control in ["--bmax=100", "--bmaxdivn=4", "--dcv=64", "--noauto", "-a"] {
        for repeat in [false, true] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_hisat2-build-rs"));
            command.arg(control).args(["--snp", "missing.snp"]);
            if repeat {
                command.args([
                    "--repeat-ref",
                    "missing-repeat.fa",
                    "--repeat-info",
                    "missing.info",
                ]);
            }
            let output = command.arg("missing.fa").arg(&basename).output().unwrap();
            assert_eq!(output.status.code(), Some(1));
            assert!(String::from_utf8_lossy(&output.stderr).contains("require linear input"));
            for part in 1..=8 {
                assert_eq!(
                    fs::read_to_string(index_path(&basename, part, "ht2")).unwrap(),
                    format!("old part {part}")
                );
            }
            assert_eq!(fs::read_dir(&dir.path).unwrap().count(), 8);
        }
    }
}
