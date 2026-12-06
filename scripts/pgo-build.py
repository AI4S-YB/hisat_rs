#!/usr/bin/env python3
"""Build the two release executables with profile-guided optimization.

The script builds instrumented executables, runs them on a synthetic reference
and read set that it generates itself, and rebuilds with the collected profile.
The optimized executables land where a plain release build puts them.
"""

import argparse
import gzip
from itertools import accumulate
import os
from pathlib import Path
import random
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = "1.94.1"
PROGRAMS = ("hisat2-build-rs", "hisat2-rs")
CHROMOSOME_BASES = (5_000_000, 4_000_000, 3_000_000)
READ_PAIRS = 60_000
READ_BASES = 150
COMPLEMENT = bytes.maketrans(b"ACGTN", b"TGCAN")


def reverse_complement(sequence):
    return sequence.translate(COMPLEMENT)[::-1]


def substituted(rng, sequence, rate):
    """Return the sequence with about `rate` substitutions per base."""
    result = bytearray(sequence)
    if rate <= 0:
        return result
    position = int(rng.expovariate(rate))
    while position < len(result):
        result[position] = rng.choice(b"ACGT")
        position += 1 + int(rng.expovariate(rate))
    return result


def synthetic_chromosome(rng, length, families):
    """AT-rich random bases with diverged repeat copies, microsatellites and gaps."""
    bases = bytearray(rng.choices(b"ACGT", weights=(32, 18, 18, 32), k=length))

    def overwrite(piece):
        start = rng.randrange(length - len(piece))
        bases[start : start + len(piece)] = piece

    for _ in range(length // 6000):
        copy = substituted(rng, rng.choice(families), rng.uniform(0, 0.12))
        overwrite(reverse_complement(copy) if rng.random() < 0.5 else copy)
    for _ in range(length // 20000):
        unit = bytes(rng.choices(b"ACGT", k=rng.randint(1, 6)))
        overwrite((unit * 300)[: rng.randint(20, 300)])
    for _ in range(3):
        overwrite(b"N" * rng.randint(50, 2000))
    return bases


def spliced_transcripts(rng, bases):
    """Lay out genes along a chromosome, write their splice signals and join their exons."""
    transcripts = []
    start = rng.randint(2000, 10000)
    while True:
        lengths = [rng.randint(60, 500) for _ in range(rng.randint(1, 12))]
        introns = [min(20000, 70 + int(rng.lognormvariate(5.5, 1.0))) for _ in lengths[1:]]
        if start + sum(lengths) + sum(introns) + 2000 > len(bases):
            return transcripts
        # An intron of a reverse-strand gene reads CT..AC on the forward strand.
        donor, acceptor = (b"GT", b"AG") if rng.random() < 0.5 else (b"CT", b"AC")
        exons = []
        for length, intron in zip(lengths, [0, *introns]):
            if intron:
                bases[start : start + 2] = donor
                bases[start + intron - 2 : start + intron] = acceptor
                start += intron
            exons.append(bytes(bases[start : start + length]))
            start += length
        transcript = b"".join(exons)
        if len(transcript) >= 200 and b"N" not in transcript:
            transcripts.append(transcript)
        start += rng.randint(500, 15000)


def sequenced(rng, mate):
    """Add substitutions, an occasional short indel and occasional trimming."""
    read = substituted(rng, mate, 0.004)
    if rng.random() < 0.03:
        position = rng.randrange(20, len(read) - 20)
        size = rng.randint(1, 3)
        if rng.random() < 0.5:
            del read[position : position + size]
        else:
            read[position:position] = bytes(rng.choices(b"ACGT", k=size))
    if rng.random() < 0.08:
        del read[rng.randint(50, READ_BASES - 1) :]
    return bytes(read)


def write_training_inputs(directory):
    """Write genome.fa and paired FASTQ, plain and gzip, into a new directory."""
    rng = random.Random(20261206)
    families = [bytes(rng.choices(b"ACGT", k=rng.randint(300, 5000))) for _ in range(40)]
    chromosomes = [synthetic_chromosome(rng, length, families) for length in CHROMOSOME_BASES]
    transcripts = [transcript for bases in chromosomes for transcript in spliced_transcripts(rng, bases)]
    with (directory / "genome.fa").open("xb") as fasta:
        for number, bases in enumerate(chromosomes, 1):
            fasta.write(b">chr%d\n" % number)
            fasta.write(b"\n".join(bases[start : start + 80] for start in range(0, len(bases), 80)))
            fasta.write(b"\n")

    # Reads come mostly from transcripts with skewed expression, the rest from the genome or from nowhere.
    expression = list(accumulate(rng.lognormvariate(0, 1.5) * len(transcript) for transcript in transcripts))
    qualities = [
        bytes(33 + (rng.randint(12, 40) if rng.random() < 0.1 else 40 - max(0, cycle - 100) // 6)
              for cycle in range(READ_BASES + 3))
        for _ in range(256)
    ]
    names = ("mate1.fq", "mate2.fq")
    with (directory / names[0]).open("xb") as mate1, (directory / names[1]).open("xb") as mate2:
        for pair in range(READ_PAIRS):
            origin = rng.random()
            if origin < 0.88:
                source = rng.choices(transcripts, cum_weights=expression)[0]
            elif origin < 0.98:
                bases = rng.choice(chromosomes)
                start = rng.randrange(len(bases) - 1000)
                source = bytes(bases[start : start + 1000])
            else:
                source = bytes(rng.choices(b"ACGT", k=600))
            length = max(READ_BASES, min(len(source), int(rng.gauss(320, 60))))
            start = rng.randrange(len(source) - length + 1)
            fragment = source[start : start + length]
            if rng.random() < 0.5:
                fragment = reverse_complement(fragment)
            for handle, mate in ((mate1, fragment[:READ_BASES]), (mate2, reverse_complement(fragment[-READ_BASES:]))):
                read = sequenced(rng, mate)
                handle.write(b"@train%d\n%b\n+\n%b\n" % (pair, read, rng.choice(qualities)[: len(read)]))
    for name in names:
        with (directory / name).open("rb") as plain, (directory / f"{name}.gz").open("xb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                shutil.copyfileobj(plain, compressed)


def run(*command, cwd=ROOT, env=None):
    print("+", *command, flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def build(args, rust_flag, c_flag, target_dir=None):
    """Run the release build with one more rustc flag and return its output directory."""
    env = dict(os.environ)
    encoded = env.pop("CARGO_ENCODED_RUSTFLAGS", "")
    flags = encoded.split("\x1f") if encoded else env.pop("RUSTFLAGS", "").split()
    env.pop("RUSTFLAGS", None)
    # The encoded form keeps a profile path that contains spaces in one piece.
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*flags, rust_flag])
    if "apple" in (args.target or args.host) or "clang" in env.get("CC", ""):
        # The cc crate hands rustc's profile flags to clang. The profiles of the two
        # compilers need not be compatible, so C dependencies stay unprofiled.
        env["CFLAGS"] = f"{env.get('CFLAGS', '')} {c_flag}".strip()
    command = ["cargo", f"+{args.toolchain}", "build", "--release", "--locked", "-p", "hisat2-cli"]
    for program in PROGRAMS:
        command += ["--bin", program]
    if args.offline:
        command.append("--offline")
    if args.target:
        command += ["--target", args.target]
    if target_dir:
        command += ["--target-dir", str(target_dir)]
    run(*command, env=env)
    output = target_dir or ROOT / "target"
    return output / args.target / "release" if args.target else output / "release"


def train(directory, build_dir, threads):
    """Build an index and align the training reads with the instrumented executables."""
    env = {key: value for key, value in os.environ.items()
           if key != "LLVM_PROFILE_FILE" and not key.startswith("HISAT2_")}
    env["LC_ALL"] = "C"
    suffix = ".exe" if os.name == "nt" else ""
    builder, aligner = (str(build_dir / f"{program}{suffix}") for program in PROGRAMS)
    run(builder, "--quiet", "-p", threads, "genome.fa", "genome", cwd=directory, env=env)
    for label, inputs, workers in (
        ("paired", ("-1", "mate1.fq", "-2", "mate2.fq"), "1"),
        ("paired-gzip", ("-1", "mate1.fq.gz", "-2", "mate2.fq.gz"), threads),
        ("unpaired", ("-U", "mate1.fq"), threads),
    ):
        run(aligner, "-x", "genome", *inputs, "-p", workers, "-S", f"{label}.sam", cwd=directory, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="Rust target triple; the host by default")
    parser.add_argument("--toolchain", default=TOOLCHAIN, help="rustup toolchain with the llvm-tools component")
    parser.add_argument("--offline", action="store_true", help="build without network access")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="threads for the training runs")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "target" / "pgo", help="directory for training files")
    args = parser.parse_args()

    rustc = ("rustup", "run", args.toolchain, "rustc")
    version = subprocess.check_output([*rustc, "-vV"], text=True)
    args.host = next(line.split()[1] for line in version.splitlines() if line.startswith("host:"))
    sysroot = Path(subprocess.check_output([*rustc, "--print", "sysroot"], text=True).strip())
    profdata = sysroot / "lib" / "rustlib" / args.host / "bin" / ("llvm-profdata.exe" if os.name == "nt" else "llvm-profdata")
    if not profdata.is_file():
        raise SystemExit(f"llvm-profdata is missing; run: rustup component add llvm-tools --toolchain {args.toolchain}")

    work = args.work_dir.resolve()
    profiles, training, merged = work / "profiles", work / "training", work / "merged.profdata"
    for stale in (profiles, training):
        shutil.rmtree(stale, ignore_errors=True)
    profiles.mkdir(parents=True)
    training.mkdir()

    instrumented = build(args, f"-Cprofile-generate={profiles}", "-fno-profile-generate", work / "instrumented")
    write_training_inputs(training)
    train(training, instrumented, str(args.threads))
    if not any(profiles.glob("*.profraw")):
        raise SystemExit(f"The training runs wrote no profile into {profiles}")
    run(str(profdata), "merge", "-o", str(merged), str(profiles))
    optimized = build(args, f"-Cprofile-use={merged}", "-fno-profile-use")
    shutil.rmtree(training)
    print(f"Profile-guided executables are in {optimized}")


if __name__ == "__main__":
    main()
