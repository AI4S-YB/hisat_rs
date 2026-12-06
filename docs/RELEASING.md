# Native preview releases

Download prebuilt preview artifacts from the [GitHub Releases page](https://github.com/AI4S-YB/hisat_rs/releases). Each archive contains both Rust executables in `bin/` and the project and bundled dependency notices. Compare the archive with its published SHA-256 before extracting it. The corresponding source archive contains the pinned source revision and locked Rust dependency sources for offline rebuilding.

| Platform | Architecture | Rust target |
| --- | --- | --- |
| Linux | x86-64 | `x86_64-unknown-linux-gnu` |
| Linux | ARM64 | `aarch64-unknown-linux-gnu` |
| macOS | Intel | `x86_64-apple-darwin` |
| macOS | Apple Silicon | `aarch64-apple-darwin` |
| Windows | x64 | `x86_64-pc-windows-msvc` |

Linux preview builds use a UBI 9 container on native runners for the glibc 2.34 baseline. macOS previews are built on macOS 15 runners and do not undergo Developer ID notarization. The direct Rust programs accept paired gzip FASTQ on all five targets. The source checkout also carries the upstream Perl wrapper for Linux workflows. Windows uses the direct executable and ordinary index loading. The `--mm` and `--shmem` options require Unix facilities. Test records are checked by line and field so the platform's native line endings can differ.

## GitHub Actions

Each native job uses Rust 1.94.1 and Cargo's locked dependency resolution. It builds the index builder and aligner, packages and unpacks the archive, then creates a fresh eight-member index and checks four proper-pair SAM records from two synthetic gzip read pairs. The smoke invokes both the `-S` file output and stdout using the archived aligner. Artifact identities bind to the triggering Git commit.

The binaries are built with profile-guided optimization unless `profile_guided` is cleared when starting the workflow. [`scripts/pgo-build.py`](../scripts/pgo-build.py) builds instrumented executables, runs them on a 12 Mb synthetic reference with repeats and spliced genes and on 60,000 simulated read pairs, then rebuilds with the collected profile. The script generates its training data, so the build downloads nothing extra. `BUILD-INFO.json` records the choice as `profile_guided`. A profile-guided executable is not expected to be reproducible bit for bit, because the profile depends on thread timing in the training runs.

Use **Release preview** under Actions to start the matrix. A normal manual run produces workflow artifacts. Selecting `draft_release` and giving a preview tag prepares a draft release after the matrix and corresponding-source job succeed. Review the five platform archives and source bundle before making the prerelease visible. [Workflow](../.github/workflows/release-preview.yml)

The platform smoke describes the downloadable preview. The large-data correctness and same-host timing in [the validation report](VALIDATION.md) retain their original binary identities and platform scope.

## Profile-guided build from a checkout

The same script works outside the workflow. It needs the toolchain's `llvm-tools` component and leaves the optimized executables where a plain release build puts them.

```sh
rustup component add llvm-tools --toolchain 1.94.1
python3 scripts/pgo-build.py
```

## Smoke an extracted archive

From a checkout of the corresponding source revision, pass the directory that contains the two extracted binaries to the smoke script.

```sh
python3 scripts/smoke.py --core --build-dir /path/to/extracted/bin --output /tmp/hisat-rs-smoke
```
