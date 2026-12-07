# HISAT-RS

[简体中文](README.zh-CN.md) · [Release downloads](https://github.com/AI4S-YB/hisat_rs/releases) · [Validation and benchmarks](docs/VALIDATION.md) · [GPL-3.0-or-later](LICENSE)

HISAT-RS reimplements the HISAT2 splice-aware aligner and index builder in Rust. It builds HISAT2-format indexes from FASTA and produces SAM from single-end or paired-end reads. The alignment and indexing algorithms run in Rust. The original command wrapper and read-statistics workflow use Perl and Python, and the Rust programs use native zlib and mimalloc dependencies.

The Rust port includes contributions from [CJ-Chen](https://github.com/CJ-Chen). [Authors](AUTHORS) · [GitHub contributors](https://github.com/AI4S-YB/hisat_rs/graphs/contributors)

**The December 6 Linux x86-64 candidate completed its full-sample replay and same-host benchmarks.** All 39 pineapple samples matched the pristine C++ outputs. Seven of eight timed workloads supported non-regression against native R1 under the 1% criterion. November 24 R1 remains the accepted scoped delivery. [Qualification results and build identifiers](docs/VALIDATION.md#linux-qualification-2026-12-06)

## How it fits together

```mermaid
flowchart LR
    Ref[Reference FASTA and optional annotations] --> Build[Rust index builder]
    Build --> Index[HISAT2 index family]
    Index --> Align[Rust alignment core]
    Reads[Single or paired FASTQ / FASTA] --> Wrapper[Perl launcher and decompression]
    Wrapper --> Align
    Align --> SAM[Ordered SAM when requested]
    Align --> Stats[Alignment summary]
```

The builder implements linear and selected annotated graph and repeat index families, including small and large index formats and both byte orders. It stages output before replacing an index family. The aligner loads these indexes, supports known and dynamically discovered splice sites, and can preserve output order across multiple read sources. See the [validation scope](docs/VALIDATION.md#support-boundaries) for tested combinations and known differences.

## Download a native preview

The published `v0.1.0-preview.2` archives cover Linux x86-64 and ARM64, macOS Intel and Apple Silicon, and Windows x64. Each archive contains the Rust aligner and index builder. Both programs run directly, and the alignment core can read gzip FASTQ without the Perl wrapper. The archives use profile-guided optimization. All five packages passed native smoke tests for index construction and paired gzip SAM output to a file and stdout. [Preview downloads](https://github.com/AI4S-YB/hisat_rs/releases/tag/v0.1.0-preview.2) · [Five-platform verification](https://github.com/AI4S-YB/hisat_rs/actions/runs/47803941421)

Run the binaries from the extracted archive on Linux or macOS.

```sh
./bin/hisat2-build-rs --quiet -p 8 reference.fa reference
./bin/hisat2-rs -x reference -1 reads_1.fq.gz -2 reads_2.fq.gz \
  -p 8 --seed 0 --reorder -S aligned.sam
```

Run the binaries from the archive directory in PowerShell on Windows.

```powershell
.\bin\hisat2-build-rs.exe --quiet -p 8 reference.fa reference
.\bin\hisat2-rs.exe -x reference -1 reads_1.fq.gz -2 reads_2.fq.gz -p 8 --seed 0 --reorder -S aligned.sam
```

## Build and run on Linux

Install Rust **1.94.1**, a C compiler, `pkg-config`, and zlib development headers. For the wrapper, install Perl with `FindBin` and the usual core modules, Python 3, and gzip. Install bzip2 if you use that input compression. The preview was verified on Rocky Linux 9.6, x86-64, with glibc 2.34.

```sh
git clone https://github.com/AI4S-YB/hisat_rs.git
cd hisat_rs
rustup toolchain install 1.94.1
cargo +1.94.1 build --locked --release -p hisat2-cli \
  --bin hisat2-rs --bin hisat2-build-rs
perl -MFindBin -e 1
python3 scripts/smoke.py
```

The smoke test creates a deterministic 1,024-base reference and two gzip read pairs. It checks all eight `.ht2` files and the positions and CIGAR strings of the four expected proper-pair SAM records. Its files are written to a new `demo/` directory by default. Use `--output` to choose another location.

For an existing reference and paired reads, run the Rust builder directly and use the wrapper for compressed inputs.

```sh
./target/release/hisat2-build-rs --quiet -p 8 reference.fa reference
./hisat2-rs-wrapper -x reference -1 reads_1.fq.gz -2 reads_2.fq.gz \
  -p 8 --seed 0 --reorder -S aligned.sam
```

You can pass a HISAT2 splice-site file with `--known-splicesite-infile sites.ss`. Use `--no-head` if you want to compare the SAM body byte for byte. When using `CARGO_TARGET_DIR`, set `HISAT2_RS_CORE` to the absolute path of the resulting `hisat2-rs` executable or pass `--build-dir` to the smoke script. Use shell-safe paths in wrapper input and output arguments. The launcher expects a prebuilt index for this workflow.

## Output verification

| Source or binary | Workload | Result |
| --- | --- | --- |
| **December 6 frozen Linux candidate** | 39 full pineapple samples | 996,706,501 read pairs and 1,993,413,002 primary records. All 39 ordered headerless SAM files (1,028,438,301,634 bytes total), stdout and stderr matched the same-host C++ outputs. |
| **December 6 source preview** | Whole pineapple reference, linear and annotated graph | Each of the two eight-file index families matched pristine C++ byte for byte. |
| December 6 source preview | Linear paired gzip, 2,000,000 pairs | 4,000,000 primary records. Complete headerless SAM, stdout and stderr matched. |
| December 6 source preview | Annotated graph, three samples × 50,000 pairs | Complete headerless SAM, stdout and stderr matched in all three comparisons. |
| December 6 source preview | Repeat, rollback and multi-source alignment | 182 index files matched across 13 repeat configurations. Two injected failures preserved the old index. Targeted ordered-output and temporary splice tests matched their specified C++ references. |
| December 6 package preview | Relocated installation, 100 FASTA pairs and 100 gzip FASTQ pairs | Each run matched 13 C++ files. Both Rust binaries were reproduced byte for byte from the package source and locked dependencies. |
| **December 5 frozen build** | 39 full pineapple samples | 996,706,501 read pairs, 1,993,413,002 primary records and 1,028,438,301,634 SAM bytes verified. All 39 complete ordered headerless SAM files, stdout and stderr matched same-host C++. |

The full Cargo workspace run recorded exit 101, with 2,018 tests passed, two failed and one ignored. Four same-parameter C++ p8/DCV4 cases timed out in the linear builder differential. A separate source assertion passed in isolation after a test-only revision. Whole-pea annotated graph capacity and full upstream CLI coverage remain open. [Validation report](docs/VALIDATION.md)

## Same-host performance

### December 6 Linux qualification

All eight workloads completed, with **180 successful runs** and **144 scored runs**. The candidate's median whole-reference linear build took **200.015 s**, compared with **253.635 s** for native R1 and **113.135 s** for pristine C++. The three direct-core alignments took **20.36–28.46%** more wall time than C++. The two gzip-wrapper cases took **5.17–5.78%** less wall time than C++. Whole-reference annotated graph construction had insufficient evidence at the 1% non-regression threshold. These results apply to the frozen Linux qualification binaries. [Eight-workload table, method and SHA-256 identifiers](docs/VALIDATION.md#linux-qualification-2026-12-06)

### December 5 historical benchmark

![Median wall time of Rust R1 and the December 5 Rust freeze relative to C++ for eight workloads](docs/linux-benchmark-2026-12-05.png)

On the December 5 freeze, whole-reference linear construction took **194.480 s**, down from **254.685 s** for native R1, with pristine C++ at **112.270 s**. The three direct-core alignments took **20.69–28.87%** more wall time than C++. The normal gzip wrapper writing a real XFS SAM file took **32.875 s**, compared with **32.835 s** for native R1 and **34.555 s** for C++.

These are six-round same-host measurements for the **December 5 binaries**. The direct-core and gzip-wrapper cases use different input and output boundaries. The XFS case includes writing and closing SAM, without `fsync`. Download the [24-row CSV](docs/linux-benchmark-2026-12-05.csv) for elapsed time, CPU time, RSS and paired intervals, or see the [full methodology](docs/VALIDATION.md#same-host-performance-2026-12-05).

## License and citation

HISAT-RS is distributed under the GNU General Public License version 3 or any later version. Upstream copyright, Bowtie 2 and suffix-sort notices are recorded in [NOTICE](NOTICE.md). The [dependency inventory](docs/DEPENDENCIES.md) lists the terms for the 23 locked crates.

Cite upstream HISAT2 when using the aligner. Kim, D., Paggi, J. M., Park, C. et al. *Graph-based genome alignment and genotyping with HISAT2 and HISAT-genotype*. Nature Biotechnology 37, 907–915 (2019). [DOI 10.1038/s41587-019-0201-4](https://doi.org/10.1038/s41587-019-0201-4)
