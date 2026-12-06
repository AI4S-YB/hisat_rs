# Validation and performance evidence

The public checkout contains the Rust alignment and index-building source from the **December 6, 2026 preview**, its supporting Perl and Python scripts, and selected tests. The primary differential reference was pristine HISAT2 C++ at [`99583d7536b9ee017ac07de8834017a3bf99a2fe`](https://github.com/DaehwanKimLab/hisat2/commit/99583d7536b9ee017ac07de8834017a3bf99a2fe). The figures below are machine and workload specific. Source publication and the separate full qualification each have their own evidence.

## How the outputs were checked

Corresponding index files were compared independently. Representative tests built an index with each implementation, then used that implementation's own index for alignment. Paired gzip tests used the normal wrapper, and verified raw SAM and standard streams separately. Complete-file pineapple qualification used ordered headerless SAM, seed `0`, eight threads and known splice sites. Audit records also checked the expected read counts, primary record counts, exits and process cleanup. For cases with SAM headers, the `@PG CL` command string can vary with program and file paths.

### December 6 source preview

| Check | Coverage | Observed outcome |
| --- | --- | --- |
| Whole pineapple linear index | 8 files, 651,383,899 bytes | Every member and the quiet build streams matched. |
| Whole pineapple annotated graph index | 8 files, 860,512,653 bytes | Every index member matched. |
| Normal linear gzip pipeline | 2,000,000 paired reads, 4,000,000 primary records, 2,082,022,615 SAM bytes | Complete ordered headerless SAM, stdout and stderr matched. |
| Annotated graph pipeline | Three 50,000-pair tests | Complete headerless SAM, stdout and stderr matched for all three. |
| Repeat index and failure recovery | 13 configurations, 182 files, two injected faults | Index files matched. An existing 14-member family was preserved in both faults, and a retry matched. |
| Ordered multiple sources | 15 full cases, three sampling cases, eight stress executions covering 200,004 SAM records | Stress comparisons used pristine C++ complete output produced without `--reorder`, placed in input order. Four older same-flag C++ p2 runs timed out. Their original partial outputs and failures were retained. |
| Temporary splice sites | 19 targeted worker tests, single-source p8 and controlled cross-source replay | Single-source p8 SAM, novel sites and the two standard streams matched C++ p8. The cross-source Rust p8 output matched the complete C++ p1 reference on that fixture. |
| Install and rebuild | 1 Mb reference, 100 pairs each with FASTA and gzip FASTQ, 23 locked crates | Each installed workflow matched eight index files, SAM and both streams from build and align, for 13 file comparisons. An offline rebuild from the preview package reproduced both ELF files byte for byte using the recorded build inputs. |

The full-sample replay and formal benchmarks used the frozen Linux executables from this qualification. [Full results and build identifiers](#linux-qualification-2026-12-06)

## Linux qualification, 2026-12-06

The full-sample replay and same-host benchmarks ran on Rocky Linux 9.6 x86-64 and concluded on December 7, 2026 at 04:01 China Standard Time. The candidate used Rust 1.94.1 and the locked Cargo dependencies. The builder SHA-256 starts with `be400246d1da` and the aligner SHA-256 starts with `c369de7f73b8`. The independently built `v0.1.0-preview.1` downloads have their own five-platform build and smoke-test records. [Full SHA-256 identifiers](#artifact-identifiers) · [Release verification](https://github.com/AI4S-YB/hisat_rs/actions/runs/47629600531)

### Full-sample replay

The candidate used its own eight-file linear pineapple index. It completed **39/39** samples, covering **996,706,501 read pairs**, **1,993,413,002 primary records** and **1,028,438,301,634 bytes** of ordered headerless SAM. The audit checked SAM SHA-256 values computed during execution and confirmed the archived files' identities and lengths. All SAM, stdout and stderr outputs matched the corresponding same-host C++ outputs. Replay was a correctness check.

### Same-host performance, 2026-12-06

Eight `-p 8` workloads used pristine C++, native R1 and the frozen candidate on the same Linux host. Six interleaved scored rounds per workload produced 144 scored runs, out of 180 successful runs in total. The table reports median wall-clock seconds. All five alignment workloads processed two million pairs per run. The direct-core cases read decompressed FASTQ. The wrapper cases include gzip decoding, and the XFS case includes writing and closing an actual SAM file.

| Workload | Pristine C++ (s) | Native R1 (s) | Dec 6 Rust (s) | 1% non-regression vs R1 |
| --- | ---: | ---: | ---: | --- |
| First contig, linear index | 4.575 | 9.180 | 6.640 | Supported |
| Whole reference, linear index | 113.135 | 253.635 | 200.015 | Supported |
| Whole reference, annotated graph index | 376.685 | 533.460 | 526.875 | Inconclusive |
| Sample A, direct core to `/dev/null` | 29.320 | 37.715 | 37.665 | Supported |
| Sample B, direct core to `/dev/null` | 21.070 | 25.400 | 25.360 | Supported |
| Sample C, direct core to `/dev/null` | 24.070 | 29.815 | 29.720 | Supported |
| Sample C, gzip wrapper to `/dev/null` | 33.760 | 31.810 | 31.810 | Supported |
| Sample C, gzip wrapper to XFS SAM | 34.900 | 33.035 | 33.095 | Supported |

The 1% classification uses the upper bounds of paired 95% wall and CPU time ratios and the maximum process RSS ratio against R1. Seven workloads supported non-regression. The annotated graph's candidate/R1 paired intervals were **0.9742–1.0146** for wall and **0.9700–1.0345** for CPU time, yielding an inconclusive result. The XFS workload retained 21 SAM files totaling 41,008,377,564 bytes. SAM, stdout and stderr each underwent 20 direct byte comparisons.

### Workspace test outcomes

The full Cargo workspace recorded **2,018 passed, 2 failed and 1 ignored**, with exit 101. The separate release builder suite recorded **7 passed and 1 failed**, also with exit 101. Both suites recorded the same four pristine C++ timeouts in the linear builder differential at `-p 8`, `--bmax 179` and `--dcv 4`. The C++ results for those four configurations remain open for this candidate. The corresponding historical exception applies to November 24 R1. The other workspace failure was a source assertion tied to a literal code fragment. A test-only revision passed in isolation. The original workspace result is retained. All 13 targeted source checks, the demo and both release multi-source checks passed.

## December 5 frozen build

- **Pineapple, linear:** 39 of 39 complete paired samples, 996,706,501 read pairs and 1,993,413,002 primary records. The complete ordered headerless SAM output comprised 1,028,438,301,634 bytes. All 39 raw SAM, stdout and stderr comparisons matched. Early attempts stopped under host protection and an interrupted sample was rerun. The successful reconciliation preserved the original attempts.
- **Pineapple, annotated graph:** whole-reference eight-file index families matched. Three 50,000-pair selections produced identical headerless SAM and stderr.
- **Pea, default linear:** eight complete index files totalling 5,668,732,257 bytes matched. Six samples of 20,000 pairs each were exercised with known splice sites and with spliced alignment disabled, for 12 matching SAM, stdout and stderr comparisons. Complete annotated pea graph construction remains open.
- **Builder matrix:** 33 additional cases matched 312 index files, with 16 expected missing members. Default stdout differed in eight cases, and stderr differed in 33 cases. Four separate pristine p8/DCV4 cases lacked a successful same-parameter reference. They remain recorded as timeouts.

## Same-host performance, 2026-12-05

The historical Linux comparisons used a shared Rocky Linux 9.6 x86-64 host with Intel Xeon Platinum 8470 CPUs. Each case used eight pinned CPUs and six balanced, serial three-implementation orders. All eight cases completed, with 180 successful processes across validation, warm-up and scoring, including 144 scored processes. The correctness run on the full 39 samples was separate.

Elapsed time is the wall-clock median in seconds. CPU time sums user and system time, then takes the median. The CSV gives the largest scored GNU `time` process RSS in KiB. Its 95% bounds describe paired ratios across the six scored rounds. All eight cases met the study's original 1% non-regression classification relative to native R1. That classification concerns the historical binaries and per-case resource and time checks.

| Workload | Pristine C++ (s) | Native R1 (s) | Dec 5 Rust (s) |
| --- | ---: | ---: | ---: |
| First contig, linear index | 4.180 | 9.185 | 6.635 |
| Whole reference, linear index | 112.270 | 254.685 | 194.480 |
| Whole reference, annotated graph index | 361.380 | 524.520 | 511.075 |
| Sample A, direct core to `/dev/null` | 29.305 | 37.695 | 37.765 |
| Sample B, direct core to `/dev/null` | 21.070 | 25.395 | 25.430 |
| Sample C, direct core to `/dev/null` | 24.150 | 29.750 | 29.780 |
| Sample C, gzip wrapper to `/dev/null` | 33.755 | 31.765 | 31.865 |
| Sample C, gzip wrapper to XFS SAM | 34.555 | 32.835 | 32.875 |

All aligner configurations processed two million read pairs. Direct-core cases read already decompressed FASTQ and include SAM serialization. The gzip cases include decompression and the wrapper. The XFS case also includes normal writes and close, with 21 real SAM outputs totalling 41,008,377,564 bytes, independently rehashed and compared. It did not call `fsync`. The three boundaries were measured in separate sessions. Timing differences between those sessions cannot be used to isolate decompression or disk cost. The plots are reproducible from the [public CSV](linux-benchmark-2026-12-05.csv) using `python3 docs/plot_benchmark.py` with Matplotlib 3.9.4 installed.

## Historical records

- **September 14 PGO snapshot.** Twenty mango samples contained 424,711,677 read pairs and were run against each of two references at p16. All 40 full SAM SHA-256 sums, aggregate metrics and raw stderr outputs matched. Aggregate elapsed time was 20,141.01 s for Rust and 21,555.42 s for the C++ authority, a 6.562% reduction, with 35 of 40 runs faster. Rust PGO and the authority were measured in separate sessions on the original platform. The original external FASTQ, authority and PGO records were unavailable after the Linux migration, so this historical result is presented with that limitation.
- **November 24 R1.** The accepted scoped handoff preserved an original workspace result of 2,010 passed, one failed and one ignored. The release builder was six passed and one failed. In the index matrix 116 of 120 configurations matched exactly. Pristine C++ timed out in the other four at p8, with DCV4 and small/large × little/big formats. Independent C++ p2 builds supplied 32 matching index members. The scoped acceptance exception applies to the November 24 R1 binary. The original p8 outcomes remain failures. Standalone Demo and release multi-source tests passed.
- **December 1–2 assessment.** The interrupted assessment recorded 288 successful exits and four timeouts. Nine index-build configurations ran six rounds. Two supported non-regression against R1 under that protocol. Evidence was insufficient for the other seven. The alignment and pea capacity stages remained pending.
- **Native Linux continuation.** A bounded 1 Mb reference and 100 read pairs verified the rebuilt C++, R1 and candidate using all eight index members, SAM and stderr. Resource monitoring and cleanup were also exercised independently. Later Linux performance scores were collected on the new host in a separate protocol.

## Support boundaries

- The public build is validated on glibc Linux x86-64. The wrapper uses Perl and Python. It expects a prebuilt index in the documented workflow. For files passed through the wrapper, prefer shell-safe names.
- The bounded builder supports selected linear, annotated graph and repeat families. `--bmax`, `--bmaxdivn`, `--dcv` and `--noauto` are linear suffix-array controls. Full upstream option and combination coverage remains open, including `--offrate`, `--ftabchars` and `--justref`. Repeat construction requires both `--repeat-ref` and `--repeat-info`. Parent annotations may be omitted in the preview's supported repeat case. Omitted and explicitly empty annotations can differ in their index encoding.
- Default builder diagnostics and SAM `@PG CL` paths can differ from upstream. The exact comparisons identify quiet build streams or headerless SAM where used. Native measurements also preserve the four pristine p8/DCV4 timeout cases and the open whole-pea annotated graph capacity result.
- The repository includes selected source and synthetic tests. The broader internal suite uses additional upstream binaries, fixture indexes, GDB and separately managed real sequencing data. Historical runs and their raw failures are retained in their original archive. The repository publishes aggregate results, methods, identities and the sanitized benchmark table.

## Reproduce a small differential

Build HISAT-RS using the [README](../README.md#build-and-run-on-linux), then build the pinned upstream tools in a separate sibling checkout. Use a C++ compiler and the upstream build prerequisites for this optional step.

```sh
git clone https://github.com/DaehwanKimLab/hisat2.git ../hisat2origin
git -C ../hisat2origin checkout --detach 99583d7536b9ee017ac07de8834017a3bf99a2fe
make -C ../hisat2origin -j2 hisat2-build-s hisat2-build-l hisat2-align-s hisat2-align-l
python3 scripts/smoke.py --output demo-differential --pristine ../hisat2origin
cargo +1.94.1 test --locked -p hisat2-cli --test builder_cli_process \
  bounded_builder_cli_matches_pristine_for_default_linear_families -- --exact
```

Source-only worker tests run with `cargo +1.94.1 test --locked -p hisat2-cli --lib worker::tests`.

## Artifact identifiers

These SHA-256 identifiers refer to the evaluation artifacts described above. A fresh build from Git can embed different build metadata. The December 5 CSV publishes timings using workload aliases.

| Evidence item | SHA-256 |
| --- | --- |
| December 6 Linux qualification builder ELF | `be400246d1da7bb9395a7a861ae16102ab8badf88438e48403cad1cfb1f5caf9` |
| December 6 Linux qualification aligner ELF | `c369de7f73b8207b04877141f6680c697ae0922bdb84af93ce03113edba67c76` |
| December 6 package audit | `cc7abce69f6a7db2e3b43b7b39e36ca53ec51e71a3a76b8326a47f828c431d68` |
| December 6 full-sample replay audit | `f0d4e782982be57f4bc134e75ae69d6f6c710b3bbd6476a12086ff1e2c02f83a` |
| December 6 same-host timing audit | `e0c9a44e63f0b6dfcd4472935d0b02553e8e6c38e2fcdbf3f3140430eb37bd06` |
| December 5 frozen builder ELF | `8285d5e994c823ad1cde1f332052eb197a84af070476bb6d21c32af9f89fba6b` |
| December 5 frozen aligner ELF | `2b2b0b260436d877313f38ad635d9b5f1de4c79d497ca5a822c32ff2ffe01c4c` |
| December 5 full-file and timing audit | `93cb7b083b46047e6b00a70d935100ef9d603bf4f128fe23155f657a1b98eabb` |
| December 5 seven-case timing reconciliation | `2af347ce6090180b029a977df262971f5c640ef9f552c64e00694bff8f66890e` |
| December 5 XFS timing reconciliation | `8f578c79b6d39eef9bf34556d0de613ba0d95219ed5744491e6e34fa746d34f2` |
