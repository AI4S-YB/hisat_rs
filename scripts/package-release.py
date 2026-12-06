#!/usr/bin/env python3
"""Build and verify GitHub release archives from an already built checkout."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = "1.94.1"
TARGETS = {
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
}
PROGRAMS = ("hisat2-rs", "hisat2-build-rs")
DOCUMENTS = ("LICENSE", "AUTHORS", "NOTICE.md", "docs/DEPENDENCIES.md", "LICENSES/larsson-sadakane.txt")


def output(*command, cwd=ROOT):
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_member(handle, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as destination:
        shutil.copyfileobj(handle, destination)


def license_file(name):
    uppercase = name.upper()
    return uppercase.startswith(("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE"))


def copy_dependency_notices(stage):
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    for package in lock["package"]:
        if not package.get("source", "").startswith("registry+"):
            continue
        name = f"{package['name']}-{package['version']}"
        archives = (cargo_home / "registry" / "cache").glob(f"*/{name}.crate")
        crate = next((path for path in archives if sha256(path) == package["checksum"]), None)
        if crate is None:
            raise SystemExit(f"Missing or unverified locked crate archive: {name}")
        count = 0
        with tarfile.open(crate, "r:gz") as archive:
            for member in archive:
                filename = PurePosixPath(member.name)
                if not member.isfile() or not license_file(filename.name):
                    continue
                if filename.parts[0] != name or ".." in filename.parts or "\\" in member.name:
                    raise SystemExit(f"Invalid notice path in {crate}: {member.name}")
                with archive.extractfile(member) as handle:
                    copy_member(handle, stage / "LICENSES" / "third-party" / filename)
                count += 1
        if not count:
            raise SystemExit(f"No license notice found in locked crate: {name}")


def copy_standard_library_notices(stage):
    sysroot = Path(output("rustup", "run", TOOLCHAIN, "rustc", "--print", "sysroot"))
    source = sysroot / "share" / "doc" / "rust"
    target = stage / "LICENSES" / "rust-standard-library"
    notice = source / "COPYRIGHT-library.html"
    if not notice.is_file() or not (source / "licenses").is_dir():
        raise SystemExit(f"Missing standard-library notices from the Rust {TOOLCHAIN} toolchain")
    with notice.open("rb") as handle:
        copy_member(handle, target / notice.name)
    shutil.copytree(source / "licenses", target / "licenses")


def archive_stage(stage, destination, epoch):
    paths = sorted(stage.rglob("*"))
    for path in paths:
        if path.is_symlink():
            raise SystemExit(f"Unexpected symbolic link in archive staging: {path}")
    files = [path for path in paths if path.is_file()]
    if destination.suffix == ".zip":
        stamp = datetime.fromtimestamp(epoch, timezone.utc).timetuple()[:6]
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                name = path.relative_to(stage.parent).as_posix()
                entry = zipfile.ZipInfo(name, stamp)
                entry.create_system = 3
                entry.external_attr = path.stat().st_mode << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as source, archive.open(entry, "w") as target:
                    shutil.copyfileobj(source, target)
    else:
        with destination.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=epoch) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                for path in files:
                    name = path.relative_to(stage.parent).as_posix()
                    entry = archive.gettarinfo(str(path), name)
                    entry.uid = entry.gid = 0
                    entry.uname = entry.gname = ""
                    entry.mtime = epoch
                    with path.open("rb") as handle:
                        archive.addfile(entry, handle)


def write_checksum(path):
    with path.with_name(path.name + ".sha256").open("w", encoding="ascii", newline="\n") as checksum:
        checksum.write(f"{sha256(path)}  {path.name}\n")


def extracted_smoke(archive_path, stage_name, target, names, work):
    installed = work / "extracted" / "bin"
    command = zipfile.ZipFile if archive_path.suffix == ".zip" else tarfile.open
    with command(archive_path, "r") as archive:
        for name in names:
            member = f"{stage_name}/bin/{name}"
            opening = archive.open if archive_path.suffix == ".zip" else archive.extractfile
            with opening(member) as handle:
                copy_member(handle, installed / name)
            (installed / name).chmod(0o755)
    subprocess.run(
        [sys.executable, ROOT / "scripts/smoke.py", "--core", "--build-dir", installed, "--output", work / "smoke"],
        cwd=ROOT,
        check=True,
    )
    print(f"Verified fresh archive contents for {target}")


def package_binary(args, work, revision, epoch, repository):
    basename = f"hisat-rs-{revision[:12]}-{args.target}"
    source_basename = f"hisat-rs-{revision[:12]}-source.tar.gz"
    suffix = ".exe" if args.target.endswith("-msvc") else ""
    names = [f"{name}{suffix}" for name in PROGRAMS]
    stage = work / basename
    (stage / "bin").mkdir(parents=True)
    for name in names:
        shutil.copyfile(args.build_dir / name, stage / "bin" / name)
        (stage / "bin" / name).chmod(0o755)
    for name in DOCUMENTS:
        with (ROOT / name).open("rb") as handle:
            copy_member(handle, stage / name)
    copy_dependency_notices(stage)
    copy_standard_library_notices(stage)
    build_info = {
        "commit": revision,
        "target": args.target,
        "toolchain": output("rustup", "run", TOOLCHAIN, "rustc", "--version"),
        "profile_guided": args.profile_guided,
        "source": f"https://github.com/{repository}/tree/{revision}",
        "source_date_epoch": epoch,
        "corresponding_source_archive": source_basename,
        "programs": {f"bin/{name}": sha256(stage / "bin" / name) for name in names},
    }
    (stage / "BUILD-INFO.json").write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")
    prefix = ".\\bin\\" if suffix else "./bin/"
    readme = (
        "HISAT-RS native CLI preview\n\n"
        f"Build an index: {prefix}hisat2-build-rs{suffix} --quiet -p 2 reference.fa reference\n"
        f"Align reads: {prefix}hisat2-rs{suffix} -x reference -1 mates_1.fq.gz -2 mates_2.fq.gz -p 2 -S aligned.sam\n\n"
        "Corresponding source and dependency licenses are described in BUILD-INFO.json.\n"
        f"Download {source_basename} alongside this archive to rebuild offline.\n"
    )
    (stage / "README.txt").write_text(readme, encoding="utf-8")
    extension = ".zip" if suffix else ".tar.gz"
    destination = work / f"{basename}{extension}"
    archive_stage(stage, destination, epoch)
    extracted_smoke(destination, basename, args.target, names, work)
    return destination


def export_source(stage, work):
    tracked = work / "git-tracked.tar"
    subprocess.run(["git", "archive", "--format=tar", "--output", tracked, "HEAD"], cwd=ROOT, check=True)
    with tarfile.open(tracked, "r:") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if member.isdir():
                continue
            if not member.isfile() or name.is_absolute() or ".." in name.parts or "\\" in member.name:
                raise SystemExit(f"Unsupported member in source archive: {member.name}")
            with archive.extractfile(member) as handle:
                copy_member(handle, stage / name)
            (stage / name).chmod(0o755 if member.mode & 0o111 else 0o644)


def package_source(work, revision, epoch):
    basename = f"hisat-rs-{revision[:12]}-source"
    stage = work / basename
    export_source(stage, work)
    (stage / ".cargo").mkdir(exist_ok=True)
    with (stage / ".cargo" / "config.toml").open("xb") as config:
        subprocess.run(["cargo", f"+{TOOLCHAIN}", "vendor", "--locked", "vendor"], cwd=stage, stdout=config, check=True)
    env = dict(os.environ, CARGO_HOME=str(work / "empty-cargo-home"))
    (work / "empty-cargo-home").mkdir()
    subprocess.run(
        ["cargo", f"+{TOOLCHAIN}", "metadata", "--locked", "--offline", "--format-version", "1"],
        cwd=stage,
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    (stage / "BUILD-SOURCE.txt").write_text(
        f"Source commit: {revision}\n\n"
        f"Install Rust {TOOLCHAIN} and your platform's native C/C++ toolchain.\n"
        f"Set LIBZ_SYS_STATIC=1, VCPKGRS_DISABLE=1, and SOURCE_DATE_EPOCH={epoch} in the build environment.\n"
        "For the release's Windows-style static CRT build, set RUSTFLAGS=-C target-feature=+crt-static.\n"
        f"Then run: cargo +{TOOLCHAIN} build --release --locked --offline -p hisat2-cli "
        "--bin hisat2-build-rs --bin hisat2-rs\n\n"
        'Archives whose BUILD-INFO.json says "profile_guided": true were built with profile-guided optimization.\n'
        "For those, add the toolchain's llvm-tools component and run this instead of the cargo command: "
        "python3 scripts/pgo-build.py --offline\n",
        encoding="utf-8",
    )
    destination = work / f"{basename}.tar.gz"
    archive_stage(stage, destination, epoch)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="kind", required=True)
    binary = subparsers.add_parser("binary")
    binary.add_argument("--target", choices=sorted(TARGETS), required=True)
    binary.add_argument("--build-dir", type=Path, required=True)
    binary.add_argument("--profile-guided", action="store_true", help="record a scripts/pgo-build.py build")
    source = subparsers.add_parser("source")
    for subparser in (binary, source):
        subparser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    revision = output("git", "rev-parse", "HEAD")
    epoch = int(output("git", "show", "-s", "--format=%ct", revision))
    repository = os.environ.get("GITHUB_REPOSITORY", "AI4S-YB/hisat_rs")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        work = Path(scratch).resolve()
        if args.kind == "binary":
            archive = package_binary(args, work, revision, epoch, repository)
        else:
            archive = package_source(work, revision, epoch)
        destination = args.output / archive.name
        archive.replace(destination)
    write_checksum(destination)
    print(destination)


if __name__ == "__main__":
    main()
