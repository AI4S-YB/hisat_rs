use crate::alt::Endian;
use crate::index::IndexFormat;
use crate::index_builder::{
    AltBuildPathInputs, GfmBuildOptions, LinearSaBucketSize, LinearSaBuildOptions,
    ReferenceBuildOptions, ReferenceReadOptions,
    build_and_write_bounded_graph_index_family_from_all_paths_with_read_options,
    build_and_write_bounded_graph_repeat_index_family_from_all_paths_with_read_options,
    build_and_write_bounded_linear_index_family_from_paths_with_options,
};
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const BUILDER_USAGE: &str = "\
Usage: hisat2-build-rs [options] <reference_in> <ht2_index_base>\n\
\n\
Bounded parent-only linear or graph-family builder. reference_in is a\n\
comma-separated list of FASTA files. Without graph inputs, a linear no-ALT\n\
family is written.\n\
\n\
Supported options:\n\
  --large-index           write .ht2l instead of .ht2\n\
  --big                   write big-endian reference metadata\n\
  --ntoa                  convert ambiguous reference symbols to A\n\
  -p, --threads <int>     positive worker count (default: 1)\n\
  --bmax <int>            global linear SA bucket size\n\
  --bmaxdivn <int>        divide joined length by this value * threads (default: 4)\n\
  --dcv <int>             global linear SA difference-cover period (default: 1024)\n\
  -a, --noauto            disable global linear SA allocation retries\n\
                         These four controls require linear input; local GFM is unchanged.\n\
  --snp <path>            SNP input\n\
  --haplotype <path>      explicit haplotype input\n\
  --ss <path>             splice-site input\n\
  --exon <path>           exon input\n\
  --repeat-ref <paths>    comma-separated repeat FASTA input\n\
  --repeat-info <path>    repeat placement/group input\n\
  --repeat-snp <path>     repeat SNP input\n\
  --repeat-haplotype <path> explicit repeat haplotype input\n\
  -q, --quiet             suppress progress messages\n\
  -h, --help              print this help\n\
  --version               print version information\n";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuilderCliOptions {
    pub fasta_paths: Vec<PathBuf>,
    pub basename: PathBuf,
    pub format: IndexFormat,
    pub endian: Endian,
    pub ns_to_as: bool,
    pub thread_count: usize,
    pub linear_sa: Option<LinearSaBuildOptions>,
    pub snps: Option<PathBuf>,
    pub haplotypes: Option<PathBuf>,
    pub splice_sites: Option<PathBuf>,
    pub exons: Option<PathBuf>,
    pub repeat_fasta_paths: Option<Vec<PathBuf>>,
    pub repeat_info: Option<PathBuf>,
    pub repeat_snps: Option<PathBuf>,
    pub repeat_haplotypes: Option<PathBuf>,
    pub quiet: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuilderCliAction {
    Build(BuilderCliOptions),
    Help,
    Version,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuilderCliError(String);

impl BuilderCliError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for BuilderCliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BuilderCliError {}

pub fn parse_builder_args<I, S>(args: I) -> Result<BuilderCliAction, BuilderCliError>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut args = args.into_iter().map(Into::into);
    let _program = args.next();
    let mut format = IndexFormat::Small;
    let mut endian = Endian::Little;
    let mut ns_to_as = false;
    let mut thread_count = 1usize;
    let mut linear_sa: Option<LinearSaBuildOptions> = None;
    let mut supplied_buckets = Vec::new();
    let mut snps = None;
    let mut haplotypes = None;
    let mut splice_sites = None;
    let mut exons = None;
    let mut repeat_fasta_paths = None;
    let mut repeat_info = None;
    let mut repeat_snps = None;
    let mut repeat_haplotypes = None;
    let mut quiet = false;
    let mut positional = Vec::<OsString>::new();

    while let Some(arg) = args.next() {
        let Some(arg_text) = arg.to_str() else {
            positional.push(arg);
            continue;
        };
        let (name, inline) = arg_text
            .split_once('=')
            .map_or((arg_text, None), |(name, value)| (name, Some(value)));
        if matches!(name, "--bmax" | "--bmaxdivn" | "--dcv") {
            let value = match inline {
                Some(value) => OsString::from(value),
                None => required_value(&mut args, name)?,
            };
            let value = positive_sa_integer(&value, name)?;
            let settings = linear_sa.get_or_insert_with(LinearSaBuildOptions::default);
            match name {
                "--bmax" => {
                    settings.bucket_size = LinearSaBucketSize::Absolute(value);
                    supplied_buckets.push(settings.bucket_size);
                }
                "--bmaxdivn" => {
                    settings.bucket_size = LinearSaBucketSize::Divisor(
                        u32::try_from(value)
                            .map_err(|_| BuilderCliError::new("--bmaxdivn exceeds u32"))?,
                    );
                    supplied_buckets.push(settings.bucket_size);
                }
                "--dcv" => {
                    let dcv = u32::try_from(value)
                        .map_err(|_| BuilderCliError::new("--dcv exceeds u32"))?
                        .min(4096);
                    if dcv < 4 || !dcv.is_power_of_two() {
                        return Err(BuilderCliError::new(
                            "--dcv must be a power of two in 4..=4096 after clamping",
                        ));
                    }
                    settings.dcv = dcv;
                }
                _ => unreachable!(),
            }
            continue;
        }
        match arg_text {
            "-h" | "--help" => return Ok(BuilderCliAction::Help),
            "--version" => return Ok(BuilderCliAction::Version),
            "--large-index" => format = IndexFormat::Large,
            "--big" => endian = Endian::Big,
            "--ntoa" => ns_to_as = true,
            "-q" | "--quiet" => quiet = true,
            "-a" | "--noauto" => {
                linear_sa
                    .get_or_insert_with(LinearSaBuildOptions::default)
                    .automatic_memory = false
            }
            "-p" | "--threads" => {
                let value = required_value(&mut args, arg_text)?;
                let value = value
                    .to_str()
                    .ok_or_else(|| BuilderCliError::new("thread count is not valid UTF-8"))?;
                thread_count = value
                    .parse::<usize>()
                    .map_err(|_| BuilderCliError::new(format!("invalid thread count: {value}")))?;
                if thread_count == 0 {
                    return Err(BuilderCliError::new("thread count must be positive"));
                }
            }
            "--snp" => snps = Some(PathBuf::from(required_value(&mut args, arg_text)?)),
            "--haplotype" => haplotypes = Some(PathBuf::from(required_value(&mut args, arg_text)?)),
            "--ss" => splice_sites = Some(PathBuf::from(required_value(&mut args, arg_text)?)),
            "--exon" => exons = Some(PathBuf::from(required_value(&mut args, arg_text)?)),
            "--repeat-ref" => {
                let value = required_value(&mut args, arg_text)?;
                let value = value.to_str().ok_or_else(|| {
                    BuilderCliError::new("repeat reference list is not valid UTF-8")
                })?;
                repeat_fasta_paths = Some(parse_path_list(value, "repeat reference")?);
            }
            "--repeat-info" => {
                repeat_info = Some(PathBuf::from(required_value(&mut args, arg_text)?))
            }
            "--repeat-snp" => {
                repeat_snps = Some(PathBuf::from(required_value(&mut args, arg_text)?))
            }
            "--repeat-haplotype" => {
                repeat_haplotypes = Some(PathBuf::from(required_value(&mut args, arg_text)?))
            }
            "--" => {
                positional.extend(&mut args);
                break;
            }
            _ if arg_text.starts_with('-') => {
                return Err(BuilderCliError::new(format!(
                    "unsupported option in bounded builder scope: {arg_text}"
                )));
            }
            _ => positional.push(arg),
        }
    }

    if positional.len() != 2 {
        return Err(BuilderCliError::new(
            "expected <reference_in> and <ht2_index_base>",
        ));
    }
    if haplotypes.is_some() && snps.is_none() && splice_sites.is_none() && exons.is_none() {
        return Err(BuilderCliError::new(
            "--haplotype requires --snp, --ss, or --exon graph input",
        ));
    }
    let repeat_requested = repeat_fasta_paths.is_some()
        || repeat_info.is_some()
        || repeat_snps.is_some()
        || repeat_haplotypes.is_some();
    if repeat_requested && (repeat_fasta_paths.is_none() || repeat_info.is_none()) {
        return Err(BuilderCliError::new(
            "repeat mode requires both --repeat-ref and --repeat-info",
        ));
    }
    if repeat_haplotypes.is_some() && repeat_snps.is_none() {
        return Err(BuilderCliError::new(
            "--repeat-haplotype requires --repeat-snp",
        ));
    }
    let reference_list = positional.remove(0);
    let reference_list = reference_list
        .to_str()
        .ok_or_else(|| BuilderCliError::new("reference list is not valid UTF-8"))?;
    let fasta_paths = parse_path_list(reference_list, "reference")?;
    if linear_sa.is_some()
        && (snps.is_some()
            || haplotypes.is_some()
            || splice_sites.is_some()
            || exons.is_some()
            || repeat_requested)
    {
        return Err(BuilderCliError::new(
            "--bmax/--bmaxdivn/--dcv/--noauto require linear input without graph or repeat annotations",
        ));
    }
    // Format and thread count may appear after the bucket controls. Validate
    // every supplied value against those final settings, including overrides.
    for bucket_size in supplied_buckets {
        LinearSaBuildOptions {
            bucket_size,
            ..Default::default()
        }
        .validate(format, thread_count)
        .map_err(|error| BuilderCliError::new(error.to_string()))?;
    }
    let linear_sa = linear_sa
        .map(|settings| {
            settings
                .validate(format, thread_count)
                .map_err(|error| BuilderCliError::new(error.to_string()))
        })
        .transpose()?;

    Ok(BuilderCliAction::Build(BuilderCliOptions {
        fasta_paths,
        basename: PathBuf::from(positional.remove(0)),
        format,
        endian,
        ns_to_as,
        thread_count,
        linear_sa,
        snps,
        haplotypes,
        splice_sites,
        exons,
        repeat_fasta_paths,
        repeat_info,
        repeat_snps,
        repeat_haplotypes,
        quiet,
    }))
}

fn positive_sa_integer(value: &std::ffi::OsStr, name: &str) -> Result<u64, BuilderCliError> {
    let value = value
        .to_str()
        .filter(|value| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
        .ok_or_else(|| BuilderCliError::new(format!("{name} requires a positive integer")))?;
    value
        .parse::<u64>()
        .ok()
        .filter(|&value| value > 0)
        .ok_or_else(|| BuilderCliError::new(format!("invalid {name} value: {value}")))
}

fn parse_path_list(value: &str, label: &str) -> Result<Vec<PathBuf>, BuilderCliError> {
    let paths = value.split(',').map(PathBuf::from).collect::<Vec<_>>();
    if paths.iter().any(|path| path.as_os_str().is_empty()) {
        return Err(BuilderCliError::new(format!(
            "{label} list contains an empty path"
        )));
    }
    Ok(paths)
}

fn required_value<I>(args: &mut I, option: &str) -> Result<OsString, BuilderCliError>
where
    I: Iterator<Item = OsString>,
{
    args.next()
        .ok_or_else(|| BuilderCliError::new(format!("missing value for {option}")))
}

pub fn run_builder(
    options: &BuilderCliOptions,
) -> Result<(), crate::index_builder::ReferenceBuildError> {
    if let Some(settings) = options.linear_sa {
        settings.validate(options.format, options.thread_count)?;
        if options.snps.is_some()
            || options.haplotypes.is_some()
            || options.splice_sites.is_some()
            || options.exons.is_some()
            || options.repeat_fasta_paths.is_some()
            || options.repeat_info.is_some()
            || options.repeat_snps.is_some()
            || options.repeat_haplotypes.is_some()
        {
            return Err(
                crate::index_builder::ReferenceBuildError::UnsupportedGfmLayout(
                    "linear SA controls cannot be combined with graph or repeat input",
                ),
            );
        }
    }
    let staging_basename = unique_transaction_basename(&options.basename, "tmp");
    let include_repeat = options.repeat_fasta_paths.is_some();
    let final_paths = family_paths(&options.basename, options.format, include_repeat);
    let staging_paths = family_paths(&staging_basename, options.format, include_repeat);

    run_builder_at_basename(options, &staging_basename)?;
    commit_staged_family(&staging_paths, &final_paths, &options.basename)
}

fn run_builder_at_basename(
    options: &BuilderCliOptions,
    basename: &Path,
) -> Result<(), crate::index_builder::ReferenceBuildError> {
    let reference_options = ReferenceBuildOptions {
        format: options.format,
        endian: options.endian,
    };
    let read_options = ReferenceReadOptions {
        ns_to_as: options.ns_to_as,
    };
    if let (Some(repeat_fasta_paths), Some(repeat_info)) =
        (&options.repeat_fasta_paths, &options.repeat_info)
    {
        build_and_write_bounded_graph_repeat_index_family_from_all_paths_with_read_options(
            &options.fasta_paths,
            repeat_fasta_paths,
            reference_options,
            read_options,
            AltBuildPathInputs {
                snps: options.snps.as_deref(),
                haplotypes: options.haplotypes.as_deref(),
                splice_sites: options.splice_sites.as_deref(),
                exons: options.exons.as_deref(),
            },
            AltBuildPathInputs {
                snps: options.repeat_snps.as_deref(),
                haplotypes: options.repeat_haplotypes.as_deref(),
                ..AltBuildPathInputs::default()
            },
            repeat_info,
            if options.snps.is_some() || options.splice_sites.is_some() || options.exons.is_some() {
                GfmBuildOptions::hisat2_graph_defaults(options.format)
            } else {
                GfmBuildOptions::hisat2_defaults(options.format)
            },
            options.thread_count,
            basename,
        )
    } else if options.snps.is_none() && options.splice_sites.is_none() && options.exons.is_none() {
        build_and_write_bounded_linear_index_family_from_paths_with_options(
            &options.fasta_paths,
            reference_options,
            read_options,
            GfmBuildOptions::hisat2_defaults(options.format),
            options.thread_count,
            options.linear_sa.unwrap_or_default(),
            basename,
        )
    } else {
        build_and_write_bounded_graph_index_family_from_all_paths_with_read_options(
            &options.fasta_paths,
            reference_options,
            read_options,
            AltBuildPathInputs {
                snps: options.snps.as_deref(),
                haplotypes: options.haplotypes.as_deref(),
                splice_sites: options.splice_sites.as_deref(),
                exons: options.exons.as_deref(),
            },
            GfmBuildOptions::hisat2_graph_defaults(options.format),
            options.thread_count,
            basename,
        )
    }
}

static NEXT_TRANSACTION_ID: AtomicU64 = AtomicU64::new(0);

fn unique_transaction_basename(basename: &Path, label: &str) -> PathBuf {
    let id = NEXT_TRANSACTION_ID.fetch_add(1, Ordering::Relaxed);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut value = basename.as_os_str().to_os_string();
    value.push(format!(
        ".hisat2-rs-{label}-{}-{nonce}-{id}",
        std::process::id()
    ));
    PathBuf::from(value)
}

fn family_paths(basename: &Path, format: IndexFormat, include_repeat: bool) -> Vec<PathBuf> {
    let mut basenames = vec![basename.to_path_buf()];
    if include_repeat {
        let mut repeat = basename.as_os_str().to_os_string();
        repeat.push(".rep");
        basenames.push(PathBuf::from(repeat));
    }
    basenames
        .into_iter()
        .flat_map(|base| {
            (1..=8).map(move |part| {
                let mut path = base.as_os_str().to_os_string();
                path.push(format!(".{part}.{}", format.extension()));
                PathBuf::from(path)
            })
        })
        .collect()
}

fn transaction_io(path: &Path, source: io::Error) -> crate::index_builder::ReferenceBuildError {
    crate::index_builder::ReferenceBuildError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn commit_staged_family(
    staging_paths: &[PathBuf],
    final_paths: &[PathBuf],
    basename: &Path,
) -> Result<(), crate::index_builder::ReferenceBuildError> {
    let mut staging_cleanup = TransactionPathCleanup {
        paths: staging_paths,
        committed: false,
    };
    let include_repeat = final_paths.len() > 8;
    for (index, path) in staging_paths.iter().enumerate() {
        let required = index < 8 || (include_repeat && matches!(index - 8, 0 | 1 | 2 | 3 | 6 | 7));
        if !required {
            continue;
        }
        let metadata = path
            .symlink_metadata()
            .map_err(|source| transaction_io(path, source))?;
        if !metadata.file_type().is_file() {
            return Err(transaction_io(
                path,
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "staged index part is not a regular file",
                ),
            ));
        }
        // Windows FlushFileBuffers requires a write-capable handle.
        fs::File::options()
            .read(true)
            .write(cfg!(windows))
            .open(path)
            .and_then(|file| file.sync_all())
            .map_err(|source| transaction_io(path, source))?;
    }
    let backup_basename = unique_transaction_basename(basename, "backup");
    let format = if final_paths
        .first()
        .is_some_and(|path| path.extension().is_some_and(|ext| ext == "ht2l"))
    {
        IndexFormat::Large
    } else {
        IndexFormat::Small
    };
    let backup_paths = family_paths(&backup_basename, format, include_repeat);
    let mut backed_up = Vec::new();

    let mut installed = Vec::new();
    let commit_result = (|| {
        for (index, final_path) in final_paths.iter().enumerate() {
            let Some(metadata) = final_path
                .symlink_metadata()
                .map(Some)
                .or_else(|error| {
                    (error.kind() == io::ErrorKind::NotFound)
                        .then_some(None)
                        .ok_or(error)
                })
                .map_err(|source| transaction_io(final_path, source))?
            else {
                continue;
            };
            if !metadata.file_type().is_file() {
                return Err(transaction_io(
                    final_path,
                    io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        "index destination exists and is not a regular file",
                    ),
                ));
            }
            fs::rename(final_path, &backup_paths[index])
                .map_err(|source| transaction_io(final_path, source))?;
            backed_up.push(index);
        }
        for (index, staging_path) in staging_paths.iter().enumerate() {
            // Only repeat parts 5/6 may be absent. A required part that
            // disappears after validation must fail the rename and roll back.
            if include_repeat
                && matches!(index, 12 | 13)
                && !staging_path
                    .try_exists()
                    .map_err(|source| transaction_io(staging_path, source))?
            {
                continue;
            }
            fs::rename(staging_path, &final_paths[index])
                .map_err(|source| transaction_io(&final_paths[index], source))?;
            installed.push(index);
        }
        Ok(())
    })();
    if let Err(error) = commit_result {
        let mut rollback_errors = Vec::new();
        for &index in installed.iter().rev() {
            if let Err(source) = fs::rename(&final_paths[index], &staging_paths[index]) {
                rollback_errors.push(format!(
                    "could not move installed part {} back to {}: {source}",
                    final_paths[index].display(),
                    staging_paths[index].display(),
                ));
            }
        }
        rollback_errors.extend(restore_backups(final_paths, &backup_paths, &backed_up));
        if rollback_errors.is_empty() {
            return Err(error);
        }
        return Err(transaction_io(
            basename,
            io::Error::other(format!(
                "{error}; rollback incomplete: {}",
                rollback_errors.join("; ")
            )),
        ));
    }

    for index in backed_up {
        if let Err(error) = fs::remove_file(&backup_paths[index]) {
            eprintln!(
                "Warning: could not remove committed index backup {}: {error}",
                backup_paths[index].display()
            );
        }
    }
    staging_cleanup.committed = true;
    Ok(())
}

fn restore_backups(
    final_paths: &[PathBuf],
    backup_paths: &[PathBuf],
    backed_up: &[usize],
) -> Vec<String> {
    let mut errors = Vec::new();
    for &index in backed_up.iter().rev() {
        if let Err(source) = fs::rename(&backup_paths[index], &final_paths[index]) {
            errors.push(format!(
                "could not restore backup {} to {}: {source}",
                backup_paths[index].display(),
                final_paths[index].display(),
            ));
        }
    }
    errors
}

struct TransactionPathCleanup<'a> {
    paths: &'a [PathBuf],
    committed: bool,
}

impl Drop for TransactionPathCleanup<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for path in self.paths {
            if fs::remove_file(path).is_err() {
                let _ = fs::remove_dir(path);
            }
        }
    }
}

pub fn render_build_summary(options: &BuilderCliOptions) -> String {
    format!(
        "Building bounded {:?} {} family from {} FASTA file(s) at {}\n",
        options.format,
        if options.repeat_fasta_paths.is_some() {
            "graph+repeat"
        } else if options.snps.is_none()
            && options.splice_sites.is_none()
            && options.exons.is_none()
        {
            "linear"
        } else {
            "graph"
        },
        options.fasta_paths.len(),
        options.basename.display()
    )
}

pub fn version() -> &'static str {
    concat!("hisat2-build-rs version ", env!("CARGO_PKG_VERSION"), "\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TransactionTestDir(PathBuf);

    impl TransactionTestDir {
        fn new(label: &str) -> Self {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "hisat2-builder-transaction-{label}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TransactionTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn parses_the_declared_bounded_builder_scope() {
        let action = parse_builder_args([
            "hisat2-build-rs",
            "--large-index",
            "--big",
            "--ntoa",
            "-p",
            "3",
            "--snp",
            "variants.snp",
            "--haplotype",
            "variants.ht",
            "--ss",
            "sites.ss",
            "--exon",
            "features.exon",
            "--repeat-ref",
            "rep-a.fa,rep-b.fa",
            "--repeat-info",
            "repeat.info",
            "--repeat-snp",
            "repeat.snp",
            "--repeat-haplotype",
            "repeat.ht",
            "a.fa,b.fa",
            "index/out",
        ])
        .unwrap();
        let BuilderCliAction::Build(options) = action else {
            panic!("expected build action");
        };
        assert_eq!(
            options.fasta_paths,
            [PathBuf::from("a.fa"), PathBuf::from("b.fa")]
        );
        assert_eq!(options.basename, PathBuf::from("index/out"));
        assert_eq!(options.format, IndexFormat::Large);
        assert_eq!(options.endian, Endian::Big);
        assert!(options.ns_to_as);
        assert_eq!(options.thread_count, 3);
        assert_eq!(options.snps, Some(PathBuf::from("variants.snp")));
        assert_eq!(options.haplotypes, Some(PathBuf::from("variants.ht")));
        assert_eq!(options.splice_sites, Some(PathBuf::from("sites.ss")));
        assert_eq!(options.exons, Some(PathBuf::from("features.exon")));
        assert_eq!(
            options.repeat_fasta_paths,
            Some(vec![PathBuf::from("rep-a.fa"), PathBuf::from("rep-b.fa")])
        );
        assert_eq!(options.repeat_info, Some(PathBuf::from("repeat.info")));
        assert_eq!(options.repeat_snps, Some(PathBuf::from("repeat.snp")));
        assert_eq!(options.repeat_haplotypes, Some(PathBuf::from("repeat.ht")));
    }

    #[test]
    fn accepts_linear_and_rejects_uncovered_or_haplotype_only_invocations() {
        assert!(
            parse_builder_args(["hisat2-build-rs", "--repeat-ref", "rep.fa", "ref.fa", "out"])
                .unwrap_err()
                .to_string()
                .contains("requires both --repeat-ref and --repeat-info")
        );
        let BuilderCliAction::Build(linear) =
            parse_builder_args(["hisat2-build-rs", "ref.fa", "out"]).unwrap()
        else {
            panic!("expected linear build action");
        };
        assert!(linear.snps.is_none());
        assert!(linear.splice_sites.is_none());
        assert!(linear.exons.is_none());
        assert!(
            parse_builder_args(["hisat2-build-rs", "--haplotype", "a.ht", "ref.fa", "out",])
                .unwrap_err()
                .to_string()
                .contains("--haplotype requires")
        );
        assert!(
            parse_builder_args([
                "hisat2-build-rs",
                "-p",
                "0",
                "--snp",
                "a.snp",
                "ref.fa",
                "out",
            ])
            .unwrap_err()
            .to_string()
            .contains("must be positive")
        );
    }

    #[test]
    fn parses_linear_sa_controls_in_order_and_validates_ranges() {
        for (args, bucket, dcv, automatic_memory) in [
            (
                vec!["--bmax", "120", "--bmaxdivn=5", "--dcv=8193", "-a"],
                LinearSaBucketSize::Divisor(5),
                4096,
                false,
            ),
            (
                vec!["--bmaxdivn", "7", "--bmax=100", "--dcv", "4", "--noauto"],
                LinearSaBucketSize::Absolute(100),
                4,
                false,
            ),
            (
                vec!["--dcv=1024"],
                LinearSaBucketSize::Divisor(4),
                1024,
                true,
            ),
        ] {
            let args = [vec!["builder"], args, vec!["ref.fa", "index"]].concat();
            let BuilderCliAction::Build(options) = parse_builder_args(args).unwrap() else {
                panic!("build expected");
            };
            assert_eq!(
                options.linear_sa,
                Some(LinearSaBuildOptions {
                    bucket_size: bucket,
                    dcv,
                    automatic_memory
                })
            );
        }
        for args in [
            vec!["--bmax=0"],
            vec!["--bmax=-1"],
            vec!["--bmax=+1"],
            vec!["--bmax=1.5"],
            vec!["--bmax="],
            vec!["--bmax=4294967295"],
            vec!["--bmax=4294967296"],
            vec!["--large-index", "--bmax=18446744073709551615"],
            vec!["--bmax=18446744073709551616"],
            vec!["--bmaxdivn=4294967296"],
            vec!["--bmaxdivn=2147483648", "-p", "2"],
            vec!["--dcv=0"],
            vec!["--dcv=2"],
            vec!["--dcv=6"],
            vec!["--dcv=6", "--dcv=1024"],
            vec!["--bmax=4294967295", "--bmaxdivn=4"],
            vec!["--bmaxdivn=2147483648", "--bmax=100", "-p", "2"],
            vec!["--dcv=4294967296"],
            vec!["--noauto=1"],
            vec!["--bmax=100", "--snp", "missing.snp"],
            vec!["--dcv=1024", "--ss", "missing.ss"],
            vec!["--noauto", "--exon", "missing.exon"],
            vec![
                "--bmaxdivn=4",
                "--snp",
                "missing.snp",
                "--repeat-ref",
                "missing.fa",
                "--repeat-info",
                "missing.info",
            ],
        ] {
            let args = [vec!["builder"], args, vec!["ref.fa", "index"]].concat();
            assert!(
                parse_builder_args(args.clone()).is_err(),
                "accepted {args:?}"
            );
        }
    }

    #[test]
    fn transaction_replaces_complete_family_and_removes_backups() {
        let dir = TransactionTestDir::new("commit");
        let final_basename = dir.0.join("index");
        let staging_basename = dir.0.join("staging");
        let final_paths = family_paths(&final_basename, IndexFormat::Small, false);
        let staging_paths = family_paths(&staging_basename, IndexFormat::Small, false);
        for (index, path) in final_paths.iter().enumerate() {
            fs::write(path, format!("old-{index}")).unwrap();
        }
        for (index, path) in staging_paths.iter().enumerate() {
            fs::write(path, format!("new-{index}")).unwrap();
        }

        commit_staged_family(&staging_paths, &final_paths, &final_basename).unwrap();

        for (index, path) in final_paths.iter().enumerate() {
            assert_eq!(fs::read_to_string(path).unwrap(), format!("new-{index}"));
        }
        assert!(staging_paths.iter().all(|path| !path.exists()));
        let names = fs::read_dir(&dir.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        assert!(
            names
                .iter()
                .all(|name| !name.to_string_lossy().contains("backup"))
        );
    }

    #[test]
    fn transaction_failure_preserves_existing_family_and_cleans_staging() {
        let dir = TransactionTestDir::new("rollback");
        let final_basename = dir.0.join("index");
        let staging_basename = dir.0.join("staging");
        let final_paths = family_paths(&final_basename, IndexFormat::Small, false);
        let staging_paths = family_paths(&staging_basename, IndexFormat::Small, false);
        for (index, path) in final_paths.iter().enumerate() {
            if index == 3 {
                fs::create_dir(path).unwrap();
            } else {
                fs::write(path, format!("old-{index}")).unwrap();
            }
        }
        for (index, path) in staging_paths.iter().enumerate() {
            fs::write(path, format!("new-{index}")).unwrap();
        }

        let error =
            commit_staged_family(&staging_paths, &final_paths, &final_basename).unwrap_err();
        assert!(error.to_string().contains("not a regular file"));
        for (index, path) in final_paths.iter().enumerate() {
            if index == 3 {
                assert!(path.is_dir());
            } else {
                assert_eq!(fs::read_to_string(path).unwrap(), format!("old-{index}"));
            }
        }
        assert!(staging_paths.iter().all(|path| !path.exists()));
    }

    #[test]
    fn transaction_metadata_failure_restores_already_backed_up_parts() {
        let dir = TransactionTestDir::new("metadata-error");
        let final_basename = dir.0.join("index");
        let staging_basename = dir.0.join("staging");
        let original_paths = family_paths(&final_basename, IndexFormat::Small, false);
        let staging_paths = family_paths(&staging_basename, IndexFormat::Small, false);
        for (index, path) in original_paths.iter().enumerate() {
            fs::write(path, format!("old-{index}")).unwrap();
        }
        for (index, path) in staging_paths.iter().enumerate() {
            fs::write(path, format!("new-{index}")).unwrap();
        }
        let obstruction = dir.0.join("not-a-directory");
        fs::write(&obstruction, b"file").unwrap();
        let mut final_paths = original_paths.clone();
        final_paths[1] = obstruction.join("index.2.ht2");

        commit_staged_family(&staging_paths, &final_paths, &final_basename).unwrap_err();

        for (index, path) in original_paths.iter().enumerate() {
            assert_eq!(fs::read_to_string(path).unwrap(), format!("old-{index}"));
        }
        assert!(staging_paths.iter().all(|path| !path.exists()));
    }

    #[test]
    fn transaction_install_failure_restores_the_previous_family() {
        let dir = TransactionTestDir::new("install-error");
        let final_basename = dir.0.join("index");
        let original_paths = family_paths(&final_basename, IndexFormat::Small, false);
        let staging_paths = family_paths(&dir.0.join("staging"), IndexFormat::Small, false);
        for (index, path) in original_paths.iter().enumerate() {
            fs::write(path, format!("old-{index}")).unwrap();
        }
        for (index, path) in staging_paths.iter().enumerate() {
            fs::write(path, format!("new-{index}")).unwrap();
        }
        let mut final_paths = original_paths.clone();
        final_paths[7] = dir.0.join("missing-directory/index.8.ht2");

        commit_staged_family(&staging_paths, &final_paths, &final_basename).unwrap_err();

        for (index, path) in original_paths.iter().enumerate() {
            assert_eq!(fs::read_to_string(path).unwrap(), format!("old-{index}"));
        }
        assert!(staging_paths.iter().all(|path| !path.exists()));
    }

    #[test]
    fn transaction_missing_required_part_during_install_rolls_back() {
        let dir = TransactionTestDir::new("missing-install-part");
        let final_basename = dir.0.join("index");
        let final_paths = family_paths(&final_basename, IndexFormat::Small, false);
        let mut staging_paths = family_paths(&dir.0.join("staging"), IndexFormat::Small, false);
        // Reusing a staging path makes the first rename consume a file that
        // the second part already validated, without a timing-dependent race.
        staging_paths[1] = staging_paths[0].clone();
        for (index, path) in final_paths.iter().enumerate() {
            fs::write(path, format!("old-{index}")).unwrap();
        }
        for path in &staging_paths {
            fs::write(path, b"new").unwrap();
        }

        commit_staged_family(&staging_paths, &final_paths, &final_basename).unwrap_err();

        for (index, path) in final_paths.iter().enumerate() {
            assert_eq!(fs::read_to_string(path).unwrap(), format!("old-{index}"));
        }
        assert!(staging_paths.iter().all(|path| !path.exists()));
    }

    #[test]
    fn failed_backup_restore_retains_data_and_reports_both_paths() {
        let dir = TransactionTestDir::new("restore-error");
        let final_path = dir.0.join("index.1.ht2");
        let backup_path = dir.0.join("backup.1.ht2");
        fs::create_dir(&final_path).unwrap();
        fs::write(&backup_path, b"old-index").unwrap();

        let errors = restore_backups(
            std::slice::from_ref(&final_path),
            std::slice::from_ref(&backup_path),
            &[0],
        );

        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains(&backup_path.display().to_string()));
        assert!(errors[0].contains(&final_path.display().to_string()));
        assert_eq!(fs::read(backup_path).unwrap(), b"old-index");
    }

    #[test]
    fn transaction_rejects_incomplete_staging_before_touching_destinations() {
        let dir = TransactionTestDir::new("incomplete");
        let final_basename = dir.0.join("index");
        let staging_basename = dir.0.join("staging");
        let final_paths = family_paths(&final_basename, IndexFormat::Small, false);
        let staging_paths = family_paths(&staging_basename, IndexFormat::Small, false);
        for (index, path) in final_paths.iter().enumerate() {
            fs::write(path, format!("old-{index}")).unwrap();
        }
        for (index, path) in staging_paths.iter().enumerate().take(7) {
            fs::write(path, format!("new-{index}")).unwrap();
        }

        let error =
            commit_staged_family(&staging_paths, &final_paths, &final_basename).unwrap_err();
        assert!(error.to_string().contains("staging.8.ht2"));
        for (index, path) in final_paths.iter().enumerate() {
            assert_eq!(fs::read_to_string(path).unwrap(), format!("old-{index}"));
        }
        assert!(staging_paths.iter().all(|path| !path.exists()));
    }
}
