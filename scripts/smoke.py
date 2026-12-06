#!/usr/bin/env python3
"""Build a toy index and verify paired gzip alignment from this checkout."""

import argparse
import gzip
import os
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PARTS = {f"toy.{part}.ht2" for part in range(1, 9)}
STREAMS = {"align.sam", "align.stdout", "align.stderr", "build.stdout", "build.stderr"}


def write_inputs(directory):
    rng = random.Random(14)
    reference = "".join(rng.choice("ACGT") for _ in range(1024))
    (directory / "reference.fa").write_text(f">toy\n{reference}\n", encoding="ascii")
    complement = str.maketrans("ACGT", "TGCA")
    mates = ([], [])
    for fragment, start in enumerate((100, 300), 1):
        read1 = reference[start : start + 70]
        read2 = reference[start + 150 : start + 220].translate(complement)[::-1]
        for records, sequence in zip(mates, (read1, read2)):
            records.append(f"@demo{fragment}\n{sequence}\n+\n{'I' * len(sequence)}\n")
    for number, records in enumerate(mates, 1):
        with (directory / f"mate{number}.fq.gz").open("xb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                compressed.write("".join(records).encode("ascii"))


def command(argv, directory, label, env):
    stdout_path = directory / f"{label}.stdout"
    stderr_path = directory / f"{label}.stderr"
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            subprocess.run(argv, cwd=directory, env=env, stdout=stdout, stderr=stderr, check=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        diagnostic = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
        message = f"{label} failed: {error}; see {stderr_path}"
        if diagnostic:
            message += f"\n{diagnostic}"
        raise SystemExit(message) from error


def run_case(directory, builder, aligner, env, *, core=False):
    directory.mkdir()
    write_inputs(directory)
    command([builder, "--quiet", "-p", "2", "reference.fa", "toy"], directory, "build", env)
    arguments = [aligner, "-x", "toy", "-1", "mate1.fq.gz", "-2", "mate2.fq.gz", "-p", "2", "--seed", "0",
                 "--reorder", "--no-head"]
    sam_name = "align-é.sam" if core else "align.sam"
    command([*arguments, "-S", sam_name], directory, "align", env)
    parts = {item.name for item in directory.glob("toy.*") if item.is_file() and item.stat().st_size > 0}
    sam = (directory / sam_name).read_bytes().splitlines()
    records = [line.decode("ascii").split("\t") for line in sam]
    expected = [("demo1", 101), ("demo1", 251), ("demo2", 301), ("demo2", 451)]
    if parts != PARTS or len(records) != len(expected) or any(
        len(row) < 11 or row[0] != name or not int(row[1]) & 2 or int(row[1]) & (4 | 256 | 2048)
        or row[2] != "toy" or int(row[3]) != position or row[5] != "70M"
        for row, (name, position) in zip(records, expected)
    ):
        raise SystemExit(f"Unexpected index family or SAM records in {directory}")
    if core:
        command(arguments, directory, "align-to-stdout", env)
        redirected = (directory / "align-to-stdout.stdout").read_bytes().splitlines()
        if redirected != sam:
            raise SystemExit(f"File and stdout SAM records differ in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "demo", help="new directory for smoke test files")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "target/release", help="directory of the two Rust executables")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pristine", type=Path, help="optional directory of a built upstream HISAT2 checkout")
    mode.add_argument("--core", action="store_true", help="run the native aligner directly, without the Perl wrapper")
    args = parser.parse_args()
    output, build = args.output.resolve(), args.build_dir.resolve(strict=True)
    env = {key: value for key, value in os.environ.items() if key not in {
        "HISAT2_RS_CORE", "HISAT2_RS_DEBUG_CORE", "HISAT2_ALIGN_PROG", "HISAT2_ALIGN_PROG_DEBUG", "HISAT2_TRACE_FILE",
    }}
    env["LC_ALL"] = "C"
    output.mkdir(parents=True)
    suffix = ".exe" if os.name == "nt" else ""
    aligner = build / f"hisat2-rs{suffix}"
    builder = build / f"hisat2-build-rs{suffix}"
    if args.core:
        run_case(output / "rust", builder, aligner, env, core=True)
    else:
        run_case(output / "rust", builder, ROOT / "hisat2-rs-wrapper",
                 dict(env, HISAT2_RS_CORE=str(aligner)))
    if args.pristine:
        pristine = args.pristine.resolve(strict=True)
        run_case(output / "cpp", pristine / "hisat2-build", pristine / "hisat2", env)
        for name in sorted(PARTS | STREAMS):
            if (output / "rust" / name).read_bytes() != (output / "cpp" / name).read_bytes():
                raise SystemExit(f"Rust and upstream files differ: {name}")
        print("Rust and upstream match byte for byte on 13 files.")
    print(f"Eight .ht2 members and four proper-pair SAM records verified in {output}.")


if __name__ == "__main__":
    main()
