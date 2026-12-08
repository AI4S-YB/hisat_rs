use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use flate2::read::MultiGzDecoder;

use crate::cli::{
    AlignOptions, ParsedAlignOptions, PatternSourceCliOptions, PatternSourceFormat, ReadFormat,
};
use crate::genome_hit::{GenomeHitRead, cxx_quality_len_is_valid};
use crate::pattern_filebuf::PatternFileBuf;
use crate::quality::{char_to_phred33, int_to_phred33};
use crate::read_name::ReadNameBytes;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedInput {
    pub read_format: ReadFormat,
    pub pairs: Vec<NormalizedPair>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OccurrenceKey(pub u64);

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PatternSourceId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedPair {
    pub occurrence_key: OccurrenceKey,
    pub source_id: PatternSourceId,
    pub rdid: usize,
    pub endid: usize,
    pub mate1: NormalizedRead,
    pub mate2: Option<NormalizedRead>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedRead {
    pub name: ReadNameBytes,
    pub sequence: String,
    pub qualities: QualityBytes,
    pub source: PathBuf,
    pub mate: u8,
    pub filter: char,
}

/// C++ `BTString Read::qual`: an owned byte string, not a UTF-8 string.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct QualityBytes {
    bytes: Vec<u8>,
    original_record: Vec<u8>,
    fuzzy_alternates: Vec<(String, Vec<u8>)>,
}

impl QualityBytes {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn original_record(&self) -> &[u8] {
        &self.original_record
    }

    fn set_original_record(&mut self, original_record: Vec<u8>) {
        self.original_record = original_record;
    }

    fn set_fuzzy_alternates(&mut self, alternates: Vec<(String, Vec<u8>)>) {
        self.fuzzy_alternates = alternates;
    }

    pub fn insert_str(&mut self, index: usize, value: &str) {
        self.bytes.splice(index..index, value.bytes());
    }

    pub fn push(&mut self, value: char) {
        assert!(value.is_ascii());
        self.bytes.push(value as u8);
    }

    pub fn push_str(&mut self, value: &str) {
        self.bytes.extend_from_slice(value.as_bytes());
    }
}

impl Deref for QualityBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for QualityBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl From<Vec<u8>> for QualityBytes {
    fn from(value: Vec<u8>) -> Self {
        Self {
            bytes: value,
            original_record: Vec::new(),
            fuzzy_alternates: Vec::new(),
        }
    }
}

impl From<String> for QualityBytes {
    fn from(value: String) -> Self {
        Self::from(value.into_bytes())
    }
}

impl From<&str> for QualityBytes {
    fn from(value: &str) -> Self {
        Self::from(value.as_bytes().to_vec())
    }
}

impl PartialEq<str> for QualityBytes {
    fn eq(&self, other: &str) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl PartialEq<&str> for QualityBytes {
    fn eq(&self, other: &&str) -> bool {
        self == *other
    }
}

/// Owned equivalents of C++ `Read::patFw`, `patRc`, `qual`, and `qualRev`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedGenomeHitRead {
    forward: Vec<u8>,
    reverse_complement: Vec<u8>,
    qualities: Vec<u8>,
    reverse_qualities: Vec<u8>,
}

impl OwnedGenomeHitRead {
    pub fn from_normalized(read: &NormalizedRead) -> Self {
        assert!(
            cxx_quality_len_is_valid(read.sequence.len(), read.qualities.len()),
            "normalized read quality length must equal sequence length or the C++-accepted sequence length plus one"
        );

        let forward: Vec<_> = read.sequence.bytes().map(btdna_code).collect();
        let reverse_complement = forward
            .iter()
            .rev()
            .copied()
            .map(complement_btdna_code)
            .collect();
        let qualities = read.qualities.as_bytes().to_vec();
        let reverse_qualities = qualities.iter().rev().copied().collect();

        Self {
            forward,
            reverse_complement,
            qualities,
            reverse_qualities,
        }
    }

    pub fn view(&self) -> GenomeHitRead<'_> {
        GenomeHitRead::new(
            &self.forward,
            &self.reverse_complement,
            &self.qualities,
            &self.reverse_qualities,
        )
    }
}

impl From<&NormalizedRead> for OwnedGenomeHitRead {
    fn from(read: &NormalizedRead) -> Self {
        Self::from_normalized(read)
    }
}

impl NormalizedRead {
    pub fn len(&self) -> usize {
        self.sequence.len()
    }

    pub fn qual_len(&self) -> usize {
        self.qualities.len()
    }

    pub fn genome_hit_read(&self) -> OwnedGenomeHitRead {
        OwnedGenomeHitRead::from(self)
    }
}

fn btdna_code(base: u8) -> u8 {
    match base {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

fn complement_btdna_code(base: u8) -> u8 {
    match base {
        0 => 3,
        1 => 2,
        2 => 1,
        3 => 0,
        4 => 4,
        _ => unreachable!("BTDna code must be in 0..=4"),
    }
}

#[derive(Debug)]
pub enum InputError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Format {
        path: PathBuf,
        message: Vec<u8>,
    },
    NoValidReadFiles,
    MismatchedPairs {
        left: PathBuf,
        right: PathBuf,
        left_exhausted: bool,
    },
    MixedInputs,
    MissingInputs,
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Format { path, message } => {
                write!(f, "{}: ", path.display())?;
                write_display_bytes(f, message)
            }
            Self::NoValidReadFiles => write!(f, "No input read files were valid"),
            Self::MismatchedPairs { left_exhausted, .. } => {
                if *left_exhausted {
                    write!(
                        f,
                        "Error, fewer reads in file specified with -1 than in file specified with -2"
                    )
                } else {
                    write!(
                        f,
                        "Error, fewer reads in file specified with -2 than in file specified with -1"
                    )
                }
            }
            Self::MixedInputs => write!(f, "mixed paired and unpaired inputs are not supported"),
            Self::MissingInputs => write!(f, "missing read input argument"),
        }
    }
}

impl Error for InputError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

pub struct PreparedInput {
    read_format: ReadFormat,
    limit: Option<u64>,
    stop_after_lookahead: bool,
    next_occurrence_key: u64,
    next_source: usize,
    sources: Vec<PreparedConcreteSource>,
}

struct PreparedConcreteSource {
    source_id: PatternSourceId,
    next_rdid: usize,
    kind: PreparedConcreteSourceKind,
}

enum PreparedConcreteSourceKind {
    Unpaired(PreparedReadSource),
    Paired {
        left: PreparedReadSource,
        right: PreparedReadSource,
    },
    Interleaved(PreparedInterleavedSource),
}

enum PreparedReadSource {
    Files(PreparedFileReadSource),
    Vector(PreparedVectorReadSource),
    /// A file source parsed on its own thread, ahead of its consumer.
    ReadAhead(ReadAheadSource),
}

/// Reads one read-ahead thread parses before it hands them over.
const READ_AHEAD_BATCH_READS: usize = 64;
/// Batches a read-ahead thread may queue before it waits for its consumer.
const READ_AHEAD_QUEUED_BATCHES: usize = 16;

/// Consecutive reads of one file source, and how the source ended if it did.
struct ReadAheadBatch {
    reads: Vec<NormalizedRead>,
    end: Option<ReadAheadEnd>,
}

enum ReadAheadEnd {
    /// No reads are left; `path` is the file the source stopped in.
    Exhausted {
        path: PathBuf,
    },
    Failed(InputError),
}

/// A file source whose reads are parsed by a dedicated thread.
///
/// The consumer sees the results of the same `next_read` calls, in the same
/// order, as if it had made them itself. The thread starts at the first
/// request, which tells it the mate number and the first read number.
enum ReadAheadSource {
    Pending(PreparedFileReadSource),
    Running(ReadAheadStream),
}

struct ReadAheadStream {
    receiver: mpsc::Receiver<ReadAheadBatch>,
    parser: Option<thread::JoinHandle<()>>,
    reads: std::vec::IntoIter<NormalizedRead>,
    end: Option<ReadAheadEnd>,
    finished: bool,
    /// What `PreparedFileReadSource::current_path` would return right now.
    path: PathBuf,
}

struct PreparedFileReadSource {
    paths: Vec<PathBuf>,
    next_path: usize,
    parser: Option<ReadParser>,
    pattern_source: PatternSourceCliOptions,
}

struct PreparedVectorReadSource {
    reads: Vec<PreparedVectorRead>,
    cursor: usize,
}

struct PreparedVectorRead {
    name: ReadNameBytes,
    sequence: String,
    qualities: QualityBytes,
}

enum PreparedInterleavedSource {
    Tabbed(PreparedInterleavedFileSource),
    Vector(PreparedVectorPairSource),
    Unsupported(PreparedInterleavedFileSource),
}

struct PreparedInterleavedFileSource {
    paths: Vec<PathBuf>,
    next_path: usize,
    parser: Option<ReadParser>,
    pattern_source: PatternSourceCliOptions,
}

struct PreparedVectorPairSource {
    reads: Vec<PreparedVectorRead>,
    cursor: usize,
}

pub trait PreparedInputOptions {
    fn align_options(&self) -> &AlignOptions;
    fn pattern_source_options(&self) -> PatternSourceCliOptions;
    fn mates12(&self) -> &[String];
    fn q_upto(&self) -> Option<u64>;
}

impl PreparedInputOptions for AlignOptions {
    fn align_options(&self) -> &AlignOptions {
        self
    }

    fn pattern_source_options(&self) -> PatternSourceCliOptions {
        PatternSourceCliOptions::default()
    }

    fn mates12(&self) -> &[String] {
        &[]
    }

    fn q_upto(&self) -> Option<u64> {
        self.upto.map(u64::from)
    }
}

impl PreparedInputOptions for ParsedAlignOptions {
    fn align_options(&self) -> &AlignOptions {
        &self.align
    }

    fn pattern_source_options(&self) -> PatternSourceCliOptions {
        self.pattern_source
    }

    fn mates12(&self) -> &[String] {
        &self.mates12
    }

    fn q_upto(&self) -> Option<u64> {
        ParsedAlignOptions::q_upto(self)
    }
}

impl PreparedInput {
    pub fn open<O: PreparedInputOptions + ?Sized>(options: &O) -> Result<Self, InputError> {
        let pattern_source = options.pattern_source_options();
        let limit = options.q_upto().map(|q_upto| q_upto + 1);
        let mates12 = options.mates12();
        let align_options = options.align_options();
        let mut interleaved_sources = Vec::new();

        // `pat.cpp:347-452` constructs every factory list before choosing
        // PairedSoloPatternSource (`m12`) or PairedDualPatternSource. Sources
        // discarded by m12 therefore retain constructor file-open failures.
        for values in concrete_source_groups(mates12, pattern_source.file_parallel) {
            interleaved_sources.push(PreparedConcreteSource::interleaved(
                next_pattern_source_id(&interleaved_sources),
                values,
                pattern_source,
            )?);
        }

        if align_options.mate1.len() != align_options.mate2.len() {
            return Err(InputError::MissingInputs);
        }
        let left_groups =
            concrete_source_groups(&align_options.mate1, pattern_source.file_parallel);
        let right_groups =
            concrete_source_groups(&align_options.mate2, pattern_source.file_parallel);
        if left_groups.len() != right_groups.len() {
            return Err(InputError::MissingInputs);
        }

        // `pat.cpp:381-413`: all mate-1 PatternSources are constructed before
        // any mate-2 PatternSource.
        let mut left_sources = Vec::with_capacity(left_groups.len());
        for values in left_groups {
            left_sources.push(PreparedReadSource::open(values, pattern_source)?);
        }
        let mut right_sources = Vec::with_capacity(right_groups.len());
        for values in right_groups {
            right_sources.push(PreparedReadSource::open(values, pattern_source)?);
        }

        let mut dual_sources = Vec::new();
        for (left, right) in left_sources.into_iter().zip(right_sources) {
            dual_sources.push(PreparedConcreteSource::paired_sources(
                next_pattern_source_id(&dual_sources),
                left,
                right,
            ));
        }
        for values in concrete_source_groups(&align_options.unpaired, pattern_source.file_parallel)
        {
            dual_sources.push(PreparedConcreteSource::unpaired(
                next_pattern_source_id(&dual_sources),
                values,
                pattern_source,
            )?);
        }

        let sources = if mates12.is_empty() {
            dual_sources
        } else {
            interleaved_sources
        };

        if sources.is_empty() {
            return Err(InputError::MissingInputs);
        }
        Ok(Self {
            read_format: align_options.read_format,
            // The C++ search loop consumes one lookahead read beyond `-u N`.
            limit,
            stop_after_lookahead: false,
            next_occurrence_key: 0,
            next_source: 0,
            sources,
        })
    }

    /// Parses the two files of each paired source on their own threads.
    ///
    /// Pairs, errors and their order are the same as without it; only the
    /// parsing of mate 1 and mate 2 overlaps. A warning about an unreadable
    /// later file can reach stderr earlier than it would otherwise.
    pub fn read_mate_files_ahead(&mut self) {
        for source in &mut self.sources {
            if let PreparedConcreteSourceKind::Paired { left, right } = &mut source.kind {
                left.read_ahead();
                right.read_ahead();
            }
        }
    }

    pub fn next_pair(&mut self) -> Result<Option<NormalizedPair>, InputError> {
        if self.stop_after_lookahead {
            return Ok(None);
        }
        while let Some(source) = self.sources.get_mut(self.next_source) {
            let occurrence_key = OccurrenceKey(self.next_occurrence_key);
            if let Some(pair) = source.next_pair(occurrence_key)? {
                self.next_occurrence_key = self
                    .next_occurrence_key
                    .checked_add(1)
                    .expect("PreparedInput occurrence key overflow");
                if self
                    .limit
                    .is_some_and(|limit| pair.rdid as u64 + 1 >= limit)
                {
                    self.stop_after_lookahead = true;
                }
                return Ok(Some(pair));
            }
            self.next_source += 1;
        }
        Ok(None)
    }

    pub fn normalize(mut self) -> Result<NormalizedInput, InputError> {
        let mut pairs = Vec::new();
        while let Some(pair) = self.next_pair()? {
            pairs.push(pair);
        }
        Ok(NormalizedInput {
            read_format: self.read_format,
            pairs,
        })
    }
}

impl PreparedReadSource {
    fn open(
        values: Vec<String>,
        pattern_source: PatternSourceCliOptions,
    ) -> Result<Self, InputError> {
        if pattern_source.format == PatternSourceFormat::CommandLine {
            return Ok(Self::Vector(PreparedVectorReadSource::new(
                values,
                pattern_source,
            )));
        }
        let mut source = PreparedFileReadSource {
            paths: values.into_iter().map(PathBuf::from).collect(),
            next_path: 0,
            parser: None,
            pattern_source,
        };
        source.open_next()?;
        Ok(Self::Files(source))
    }

    fn next_read(&mut self, mate: u8, rdid: usize) -> Result<Option<NormalizedRead>, InputError> {
        match self {
            Self::Files(source) => source.next_read(mate, rdid),
            Self::Vector(source) => Ok(source.next_read(mate)),
            Self::ReadAhead(source) => source.next_read(mate, rdid),
        }
    }

    fn current_path(&self) -> PathBuf {
        match self {
            Self::Files(source) => source.current_path(),
            Self::Vector(_) => PathBuf::from("<command-line>"),
            Self::ReadAhead(ReadAheadSource::Pending(source)) => source.current_path(),
            Self::ReadAhead(ReadAheadSource::Running(stream)) => stream.path.clone(),
        }
    }

    /// Moves a file source onto its own parsing thread; other sources stay as they are.
    fn read_ahead(&mut self) {
        let source = std::mem::replace(self, Self::Vector(PreparedVectorReadSource::empty()));
        *self = match source {
            Self::Files(source) => Self::ReadAhead(ReadAheadSource::Pending(source)),
            other => other,
        };
    }
}

impl ReadAheadSource {
    fn next_read(&mut self, mate: u8, rdid: usize) -> Result<Option<NormalizedRead>, InputError> {
        if let Self::Pending(source) = self {
            let path = source.current_path();
            let source = std::mem::replace(
                source,
                PreparedFileReadSource {
                    paths: Vec::new(),
                    next_path: 0,
                    parser: None,
                    pattern_source: source.pattern_source,
                },
            );
            let (sender, receiver) = mpsc::sync_channel(READ_AHEAD_QUEUED_BATCHES);
            let parser = thread::Builder::new()
                .name(format!("hisat2-mate{mate}-input"))
                .spawn(move || run_read_ahead(source, mate, rdid, sender))
                .expect("failed to spawn a read-ahead input thread");
            *self = Self::Running(ReadAheadStream {
                receiver,
                parser: Some(parser),
                reads: Vec::new().into_iter(),
                end: None,
                finished: false,
                path,
            });
        }
        let Self::Running(stream) = self else {
            unreachable!("a pending read-ahead source was started above")
        };
        stream.next_read()
    }
}

impl ReadAheadStream {
    fn next_read(&mut self) -> Result<Option<NormalizedRead>, InputError> {
        loop {
            if let Some(read) = self.reads.next() {
                if read.source != self.path {
                    self.path.clone_from(&read.source);
                }
                return Ok(Some(read));
            }
            match self.end.take() {
                Some(ReadAheadEnd::Exhausted { path }) => {
                    self.path = path;
                    self.finished = true;
                }
                Some(ReadAheadEnd::Failed(error)) => {
                    self.finished = true;
                    return Err(error);
                }
                None => {}
            }
            if self.finished {
                return Ok(None);
            }
            match self.receiver.recv() {
                Ok(batch) => {
                    self.reads = batch.reads.into_iter();
                    self.end = batch.end;
                }
                Err(_) => {
                    // The thread ends without a final batch only by panicking.
                    self.finished = true;
                    if let Some(Err(panic)) = self.parser.take().map(thread::JoinHandle::join) {
                        std::panic::resume_unwind(panic);
                    }
                }
            }
        }
    }
}

/// Parses `source` to its end, or until the consumer goes away.
fn run_read_ahead(
    mut source: PreparedFileReadSource,
    mate: u8,
    mut rdid: usize,
    sender: mpsc::SyncSender<ReadAheadBatch>,
) {
    loop {
        let mut reads = Vec::with_capacity(READ_AHEAD_BATCH_READS);
        let mut end = None;
        while reads.len() < READ_AHEAD_BATCH_READS {
            match source.next_read(mate, rdid) {
                Ok(Some(read)) => {
                    reads.push(read);
                    rdid += 1;
                }
                Ok(None) => {
                    end = Some(ReadAheadEnd::Exhausted {
                        path: source.current_path(),
                    });
                    break;
                }
                Err(error) => {
                    end = Some(ReadAheadEnd::Failed(error));
                    break;
                }
            }
        }
        let last = end.is_some();
        if sender.send(ReadAheadBatch { reads, end }).is_err() || last {
            return;
        }
    }
}

impl PreparedFileReadSource {
    fn next_read(&mut self, mate: u8, rdid: usize) -> Result<Option<NormalizedRead>, InputError> {
        loop {
            let parser = self
                .parser
                .as_mut()
                .expect("prepared file source always has an active parser");
            if let Some(read) = parser.next_read(mate, rdid)? {
                return Ok(Some(read));
            }
            if self.next_path == self.paths.len() {
                return Ok(None);
            }
            self.open_next()?;
        }
    }

    fn open_next(&mut self) -> Result<(), InputError> {
        self.parser = None;
        while let Some(path) = self.paths.get(self.next_path).cloned() {
            self.next_path += 1;
            match ReadParser::open(&path, self.pattern_source) {
                Ok(parser) => {
                    self.parser = Some(parser);
                    return Ok(());
                }
                Err(InputError::Io { .. }) => {
                    eprintln!(
                        "Warning: Could not open read file \"{}\" for reading; skipping...",
                        path.display()
                    );
                }
                Err(error) => return Err(error),
            }
        }
        Err(InputError::NoValidReadFiles)
    }

    fn current_path(&self) -> PathBuf {
        self.parser
            .as_ref()
            .map(|parser| parser.path.clone())
            .unwrap_or_default()
    }
}

impl PreparedVectorReadSource {
    fn empty() -> Self {
        Self {
            reads: Vec::new(),
            cursor: 0,
        }
    }

    fn new(values: Vec<String>, pattern_source: PatternSourceCliOptions) -> Self {
        let reads = values
            .iter()
            .enumerate()
            .map(|(index, value)| prepare_vector_read(value, index, pattern_source))
            .collect();
        Self {
            reads,
            // `pat.cpp:456-461`: VectorPatternSource applies `skip` in its
            // constructor in addition to the search loop's global skip.
            cursor: pattern_source.skip as usize,
        }
    }

    fn next_read(&mut self, mate: u8) -> Option<NormalizedRead> {
        let read = self.reads.get(self.cursor)?;
        self.cursor += 1;
        Some(NormalizedRead {
            name: read.name.clone(),
            sequence: read.sequence.clone(),
            qualities: read.qualities.clone(),
            source: PathBuf::from("<command-line>"),
            mate,
            filter: '?',
        })
    }
}

impl PreparedConcreteSource {
    fn unpaired(
        source_id: PatternSourceId,
        values: Vec<String>,
        pattern_source: PatternSourceCliOptions,
    ) -> Result<Self, InputError> {
        Ok(Self {
            source_id,
            next_rdid: 0,
            kind: PreparedConcreteSourceKind::Unpaired(PreparedReadSource::open(
                values,
                pattern_source,
            )?),
        })
    }

    fn paired_sources(
        source_id: PatternSourceId,
        left: PreparedReadSource,
        right: PreparedReadSource,
    ) -> Self {
        Self {
            source_id,
            next_rdid: 0,
            kind: PreparedConcreteSourceKind::Paired { left, right },
        }
    }

    fn interleaved(
        source_id: PatternSourceId,
        values: Vec<String>,
        pattern_source: PatternSourceCliOptions,
    ) -> Result<Self, InputError> {
        Ok(Self {
            source_id,
            next_rdid: 0,
            kind: PreparedConcreteSourceKind::Interleaved(PreparedInterleavedSource::open(
                values,
                pattern_source,
            )?),
        })
    }

    fn next_pair(
        &mut self,
        occurrence_key: OccurrenceKey,
    ) -> Result<Option<NormalizedPair>, InputError> {
        let rdid = self.next_rdid;
        let pair = match &mut self.kind {
            PreparedConcreteSourceKind::Unpaired(source) => {
                let Some(mate1) = source.next_read(0, rdid)? else {
                    return Ok(None);
                };
                NormalizedPair {
                    occurrence_key,
                    source_id: self.source_id,
                    rdid,
                    endid: rdid,
                    mate1,
                    mate2: None,
                }
            }
            PreparedConcreteSourceKind::Paired { left, right } => {
                let left_read = left.next_read(1, rdid)?;
                let right_read = right.next_read(2, rdid)?;
                match (left_read, right_read) {
                    (Some(mate1), Some(mate2)) => NormalizedPair {
                        occurrence_key,
                        source_id: self.source_id,
                        rdid,
                        endid: rdid,
                        mate1,
                        mate2: Some(mate2),
                    },
                    (None, None) => return Ok(None),
                    (Some(_), None) => {
                        return Err(InputError::MismatchedPairs {
                            left: left.current_path(),
                            right: right.current_path(),
                            left_exhausted: false,
                        });
                    }
                    (None, Some(_)) => {
                        return Err(InputError::MismatchedPairs {
                            left: left.current_path(),
                            right: right.current_path(),
                            left_exhausted: true,
                        });
                    }
                }
            }
            PreparedConcreteSourceKind::Interleaved(source) => {
                let Some(pair) = source.next_pair(rdid, occurrence_key, self.source_id)? else {
                    return Ok(None);
                };
                pair
            }
        };
        self.next_rdid += 1;
        Ok(Some(pair))
    }
}

impl PreparedInterleavedSource {
    fn open(
        values: Vec<String>,
        pattern_source: PatternSourceCliOptions,
    ) -> Result<Self, InputError> {
        if pattern_source.format == PatternSourceFormat::CommandLine {
            return Ok(Self::Vector(PreparedVectorPairSource::new(
                values,
                pattern_source,
            )));
        }
        let source = PreparedInterleavedFileSource::open(values, pattern_source)?;
        if matches!(
            pattern_source.format,
            PatternSourceFormat::TabMate5 | PatternSourceFormat::TabMate6
        ) {
            Ok(Self::Tabbed(source))
        } else {
            Ok(Self::Unsupported(source))
        }
    }

    fn next_pair(
        &mut self,
        rdid: usize,
        occurrence_key: OccurrenceKey,
        source_id: PatternSourceId,
    ) -> Result<Option<NormalizedPair>, InputError> {
        match self {
            Self::Tabbed(source) => source.next_pair(rdid, occurrence_key, source_id),
            Self::Vector(source) => Ok(source.next_pair(rdid, occurrence_key, source_id)),
            Self::Unsupported(source) => Err(format_error(
                &source.current_path(),
                cpp_unsupported_read_pair_message(source.pattern_source.format),
            )),
        }
    }
}

fn cpp_unsupported_read_pair_message(format: PatternSourceFormat) -> &'static str {
    match format {
        PatternSourceFormat::Fasta => "In FastaPatternSource.readPair()",
        PatternSourceFormat::FastaContinuous => "In FastaContinuousPatternSource.readPair()",
        PatternSourceFormat::Fastq => "In FastqPatternSource.readPair()",
        PatternSourceFormat::Raw => "In RawPatternSource.readPair()",
        PatternSourceFormat::Qseq => "In QseqPatternSource.readPair()",
        PatternSourceFormat::TabMate5 | PatternSourceFormat::TabMate6 => {
            unreachable!("TabbedPatternSource implements readPair")
        }
        PatternSourceFormat::CommandLine => {
            unreachable!("VectorPatternSource implements nextReadPairImpl")
        }
    }
}

impl PreparedInterleavedFileSource {
    fn open(
        values: Vec<String>,
        pattern_source: PatternSourceCliOptions,
    ) -> Result<Self, InputError> {
        let mut source = Self {
            paths: values.into_iter().map(PathBuf::from).collect(),
            next_path: 0,
            parser: None,
            pattern_source,
        };
        source.open_next()?;
        Ok(source)
    }

    fn next_pair(
        &mut self,
        rdid: usize,
        occurrence_key: OccurrenceKey,
        source_id: PatternSourceId,
    ) -> Result<Option<NormalizedPair>, InputError> {
        loop {
            let parser = self
                .parser
                .as_mut()
                .expect("interleaved source always has an active parser");
            if let Some(pair) = parser.next_tabbed_pair(rdid, occurrence_key, source_id)? {
                return Ok(Some(pair));
            }
            if self.next_path == self.paths.len() {
                return Ok(None);
            }
            self.open_next()?;
        }
    }

    fn open_next(&mut self) -> Result<(), InputError> {
        self.parser = None;
        while let Some(path) = self.paths.get(self.next_path).cloned() {
            self.next_path += 1;
            match ReadParser::open(&path, self.pattern_source) {
                Ok(parser) => {
                    self.parser = Some(parser);
                    return Ok(());
                }
                Err(InputError::Io { .. }) => {
                    eprintln!(
                        "Warning: Could not open read file \"{}\" for reading; skipping...",
                        path.display()
                    );
                }
                Err(error) => return Err(error),
            }
        }
        Err(InputError::NoValidReadFiles)
    }

    fn current_path(&self) -> PathBuf {
        self.parser
            .as_ref()
            .map(|parser| parser.path.clone())
            .unwrap_or_default()
    }
}

impl PreparedVectorPairSource {
    fn new(values: Vec<String>, pattern_source: PatternSourceCliOptions) -> Self {
        Self {
            reads: values
                .iter()
                .enumerate()
                .map(|(index, value)| prepare_vector_read(value, index, pattern_source))
                .collect(),
            // `pat.cpp:602-605`: pair mode doubles the constructor cursor,
            // so VectorPatternSource skips two vector items per `-s` unit.
            cursor: (pattern_source.skip as usize) << 1,
        }
    }

    fn next_pair(
        &mut self,
        rdid: usize,
        occurrence_key: OccurrenceKey,
        source_id: PatternSourceId,
    ) -> Option<NormalizedPair> {
        if self.cursor + 1 >= self.reads.len() {
            return None;
        }
        let mate1 = &self.reads[self.cursor];
        let mate2 = &self.reads[self.cursor + 1];
        self.cursor += 2;
        let name = read_id_name(rdid);
        Some(NormalizedPair {
            occurrence_key,
            source_id,
            rdid,
            endid: rdid,
            mate1: NormalizedRead {
                name: name.clone(),
                sequence: mate1.sequence.clone(),
                qualities: mate1.qualities.clone(),
                source: PathBuf::from("<command-line>"),
                mate: 1,
                filter: '?',
            },
            mate2: Some(NormalizedRead {
                name,
                sequence: mate2.sequence.clone(),
                qualities: mate2.qualities.clone(),
                source: PathBuf::from("<command-line>"),
                mate: 2,
                filter: '?',
            }),
        })
    }
}

fn concrete_source_groups(values: &[String], file_parallel: bool) -> Vec<Vec<String>> {
    if values.is_empty() {
        Vec::new()
    } else if file_parallel {
        values.iter().cloned().map(|value| vec![value]).collect()
    } else {
        vec![values.to_vec()]
    }
}

fn next_pattern_source_id(sources: &[PreparedConcreteSource]) -> PatternSourceId {
    PatternSourceId(u32::try_from(sources.len()).expect("PreparedInput PatternSource ID overflow"))
}

fn prepare_vector_read(
    value: &str,
    index: usize,
    pattern_source: PatternSourceCliOptions,
) -> PreparedVectorRead {
    let (sequence, qualities) = split_cpp_vector_value(value.as_bytes());

    let trim5 = pattern_source.trim5 as usize;
    let trim3 = pattern_source.trim3 as usize;
    let trim_total = trim5.saturating_add(trim3);
    let sequence = if sequence.len() <= trim_total {
        &[][..]
    } else {
        &sequence[trim5..sequence.len() - trim3]
    };
    let mut qualities = qualities.to_vec();
    if qualities.len() > trim_total {
        qualities.drain(..trim5);
        qualities.truncate(qualities.len() - trim3);
    }
    qualities.resize(sequence.len(), b'I');
    qualities.truncate(sequence.len());

    PreparedVectorRead {
        name: read_id_name(index),
        sequence: sequence.iter().copied().map(cpp_dna_base).collect(),
        qualities: qualities.into(),
    }
}

fn split_cpp_vector_value(value: &[u8]) -> (&[u8], &[u8]) {
    let Some(colon) = value.iter().position(|byte| *byte == b':') else {
        return (value, &[]);
    };
    let quality_start = value[colon..]
        .iter()
        .position(|byte| *byte != b':')
        .map_or(value.len(), |offset| colon + offset);
    (&value[..colon], &value[quality_start..])
}

pub fn normalize_inputs<O: PreparedInputOptions + ?Sized>(
    options: &O,
) -> Result<NormalizedInput, InputError> {
    PreparedInput::open(options)?.normalize()
}

pub fn detect_read_format(path: &Path) -> Result<ReadFormat, InputError> {
    sniff_read_format(path)?.ok_or_else(|| format_error(path, "empty reads file"))
}

fn sniff_read_format(path: &Path) -> Result<Option<ReadFormat>, InputError> {
    let mut reader = BufReader::new(open_maybe_gzip(path)?);
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = reader
            .read_until(b'\n', &mut line)
            .map_err(|source| InputError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if read == 0 {
            return Ok(None);
        }
        let trimmed = trim_line_end(&line);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with(b">") {
            return Ok(Some(ReadFormat::Fasta));
        }
        if trimmed.starts_with(b"@") {
            return Ok(Some(ReadFormat::Fastq));
        }
        return Err(format_error(
            path,
            "reads file does not look like FASTA or FASTQ",
        ));
    }
}

struct ReadParser {
    path: PathBuf,
    reader: PatternFileBuf<Box<dyn Read + Send>>,
    format: PatternSourceFormat,
    pattern_source: PatternSourceCliOptions,
    pending_fasta_name: Option<ReadNameBytes>,
    pending_fasta_record_prefix: Vec<u8>,
    fasta_cont_name: Vec<u8>,
    fasta_cont_window: Vec<u8>,
    fasta_cont_eat: usize,
    fasta_cont_beginning: bool,
    fasta_cont_read_count: usize,
    first: bool,
}

impl ReadParser {
    fn open(path: &Path, pattern_source: PatternSourceCliOptions) -> Result<Self, InputError> {
        Ok(Self {
            path: path.to_path_buf(),
            reader: PatternFileBuf::new(open_maybe_gzip(path)?),
            format: pattern_source.format,
            pattern_source,
            pending_fasta_name: None,
            pending_fasta_record_prefix: Vec::new(),
            fasta_cont_name: Vec::new(),
            fasta_cont_window: Vec::new(),
            fasta_cont_eat: pattern_source.fasta_cont_len.saturating_sub(1) as usize,
            fasta_cont_beginning: true,
            fasta_cont_read_count: 0,
            first: true,
        })
    }

    fn next_read(&mut self, mate: u8, rdid: usize) -> Result<Option<NormalizedRead>, InputError> {
        self.reader.reset_consumed();
        match self.format {
            PatternSourceFormat::Fasta => self.next_fasta_read(mate, rdid),
            PatternSourceFormat::FastaContinuous => self.next_fasta_continuous_read(mate),
            PatternSourceFormat::Fastq => self.next_fastq_read(mate, rdid),
            PatternSourceFormat::Raw => self.next_raw_read(mate, rdid),
            PatternSourceFormat::Qseq => self.next_qseq_read(mate),
            PatternSourceFormat::TabMate5 | PatternSourceFormat::TabMate6 => {
                self.next_tabbed_read(mate, rdid)
            }
            PatternSourceFormat::CommandLine => {
                unreachable!("vector PatternSources do not use the file parser")
            }
        }
    }

    fn next_fasta_read(
        &mut self,
        mate: u8,
        rdid: usize,
    ) -> Result<Option<NormalizedRead>, InputError> {
        let name = match self.pending_fasta_name.take() {
            Some(name) => {
                self.reader
                    .replace_consumed(std::mem::take(&mut self.pending_fasta_record_prefix));
                name
            }
            None => {
                let mut saw_prefix_line = false;
                loop {
                    let Some(line) = self.read_byte_line()? else {
                        if saw_prefix_line {
                            return Err(format_error(
                                &self.path,
                                "reads file does not look like a FASTA file",
                            ));
                        }
                        return Ok(None);
                    };
                    saw_prefix_line = true;
                    if line.is_empty() || line.starts_with(b"#") || line.starts_with(b";") {
                        continue;
                    }
                    if let Some(name) = line.strip_prefix(b">") {
                        break ReadNameBytes::from(name);
                    }
                    return Err(format_error(
                        &self.path,
                        "reads file does not look like a FASTA file",
                    ));
                }
            }
        };

        let mut sequence = String::new();
        let mut saw_sequence_content = false;
        while let Some(line) = self.read_line()? {
            if let Some(next_name) = line.strip_prefix(b">") {
                self.pending_fasta_name = Some(ReadNameBytes::from(next_name));
                let header_len = line.len() + 1;
                let split_at = self.reader.consumed().len().saturating_sub(header_len);
                self.pending_fasta_record_prefix = self.reader.consumed()[split_at..].to_vec();
                let current = self.reader.consumed()[..split_at].to_vec();
                self.reader.replace_consumed(current);
                break;
            }
            saw_sequence_content |= !line.is_empty();
            normalize_fasta_sequence_bytes_into(&line, &mut sequence);
        }
        if self.pending_fasta_name.is_none() && !saw_sequence_content {
            return Ok(None);
        }
        trim_sequence(
            &mut sequence,
            self.pattern_source.trim5,
            self.pattern_source.trim3,
        );

        let name = if name.is_empty() {
            read_id_name(rdid)
        } else {
            name
        };
        let mut qualities = QualityBytes::from("I".repeat(sequence.len()));
        qualities.set_original_record(self.reader.consumed().to_vec());
        Ok(Some(NormalizedRead {
            name,
            sequence,
            qualities,
            source: self.path.clone(),
            mate,
            filter: '?',
        }))
    }

    fn next_fasta_continuous_read(
        &mut self,
        mate: u8,
    ) -> Result<Option<NormalizedRead>, InputError> {
        let length = self.pattern_source.fasta_cont_len as usize;
        let frequency = self.pattern_source.fasta_cont_freq as usize;
        loop {
            let Some(byte) = self.get()? else {
                return Ok(None);
            };
            if byte == b'>' {
                self.fasta_cont_name.clear();
                self.fasta_cont_window.clear();
                self.fasta_cont_eat = length.saturating_sub(1);
                self.fasta_cont_beginning = true;
                self.fasta_cont_read_count = 0;
                let mut saw_space = false;
                while let Some(next) = self.peek()? {
                    if next == b'\n' || next == b'\r' {
                        break;
                    }
                    if !saw_space {
                        saw_space = next.is_ascii_whitespace();
                    }
                    if !saw_space {
                        self.fasta_cont_name.push(next);
                    }
                    let _ = self.get()?;
                }
                self.skip_newlines()?;
                self.fasta_cont_name.push(b'_');
                continue;
            }

            let base = cpp_continuous_fasta_base(byte);
            let Some(base) = base else {
                continue;
            };
            self.fasta_cont_window.push(base);
            if self.fasta_cont_window.len() > length {
                self.fasta_cont_window.remove(0);
            }
            if self.fasta_cont_eat > 0 {
                self.fasta_cont_eat -= 1;
                if !self.fasta_cont_beginning {
                    self.fasta_cont_read_count += 1;
                }
                continue;
            }

            let mut name = self.fasta_cont_name.clone();
            name.extend_from_slice(self.fasta_cont_read_count.to_string().as_bytes());
            self.fasta_cont_eat = frequency.saturating_sub(1);
            self.fasta_cont_read_count += 1;
            self.fasta_cont_beginning = false;
            let sequence = String::from_utf8(self.fasta_cont_window.clone())
                .expect("continuous FASTA normalization is ASCII");
            return Ok(Some(NormalizedRead {
                name: ReadNameBytes::from(name),
                qualities: QualityBytes::from("I".repeat(sequence.len())),
                sequence,
                source: self.path.clone(),
                mate,
                filter: '?',
            }));
        }
    }

    fn next_fastq_read(
        &mut self,
        mate: u8,
        rdid: usize,
    ) -> Result<Option<NormalizedRead>, InputError> {
        let header = loop {
            let Some(line) = self.read_byte_line()? else {
                return Ok(None);
            };
            if line.is_empty() {
                continue;
            }
            break line;
        };

        let Some(name) = header.strip_prefix(b"@") else {
            return Err(format_error(
                &self.path,
                "reads file does not look like a FASTQ file",
            ));
        };
        let name = ReadNameBytes::from(name);

        let mut sequence_line = Vec::new();
        loop {
            let Some(line) = self.read_byte_line()? else {
                return Ok(None);
            };
            if line.starts_with(b"+") {
                break;
            }
            if sequence_line.is_empty() {
                // The usual record has one sequence line; keep it without a copy.
                sequence_line = line;
            } else {
                sequence_line.push(b'\n');
                sequence_line.extend_from_slice(&line);
            }
        }
        let (mut sequence, fuzzy_sequences) = if self.pattern_source.fuzzy {
            parse_fuzzy_sequence(&self.path, name.as_bytes(), &sequence_line)?
        } else {
            (normalized_sequence(&sequence_line, true), Vec::new())
        };
        trim_sequence(
            &mut sequence,
            self.pattern_source.trim5,
            self.pattern_source.trim3,
        );

        let mut qualities = if sequence.is_empty() {
            QualityBytes::default()
        } else {
            let line = if self.pattern_source.integer_qualities {
                self.read_fixed_quality_line()?
            } else {
                self.read_byte_line()?
            };
            let Some(line) = line else {
                return Err(too_few_qualities(&self.path, name.as_bytes()));
            };
            if self.pattern_source.fuzzy && !self.pattern_source.integer_qualities {
                let (mut primary, alternates) = self.parse_fuzzy_qualities(
                    name.as_bytes(),
                    &line,
                    sequence.len(),
                    &fuzzy_sequences,
                )?;
                primary.set_fuzzy_alternates(alternates);
                primary
            } else {
                self.parse_fastq_qualities(name.as_bytes(), &line, sequence.len())?
            }
        };
        qualities.set_original_record(self.reader.consumed().to_vec());
        let name = if name.is_empty() {
            read_id_name(rdid)
        } else {
            name
        };

        Ok(Some(NormalizedRead {
            name,
            sequence,
            qualities,
            source: self.path.clone(),
            mate,
            filter: '?',
        }))
    }

    fn next_raw_read(
        &mut self,
        mate: u8,
        rdid: usize,
    ) -> Result<Option<NormalizedRead>, InputError> {
        let mut current = loop {
            let Some(byte) = self.get()? else {
                return Ok(None);
            };
            if !byte.is_ascii_whitespace() {
                break byte;
            }
        };

        if self.first {
            if !cpp_raw_first_byte_is_valid(current) {
                let message = match current {
                    b'>' => concat!(
                        "reads file does not look like a Raw file\n",
                        "Reads file looks like a FASTA file; please use -f",
                    ),
                    b'@' => concat!(
                        "reads file does not look like a Raw file\n",
                        "Reads file looks like a FASTQ file; please use -q",
                    ),
                    _ => "reads file does not look like a Raw file",
                };
                return Err(format_error(&self.path, message));
            }
            self.first = false;
        }

        let mut sequence = String::new();
        let mut chars_read = 0usize;
        loop {
            if current.is_ascii_alphabetic() && chars_read >= self.pattern_source.trim5 as usize {
                sequence.push(cpp_dna_base(current));
            }
            // `pat.h:1551-1566`: raw trimming counts every byte in the token,
            // even punctuation that is not appended to the DNA string.
            chars_read += 1;
            if self.peek()?.is_none_or(|byte| byte.is_ascii_whitespace()) {
                break;
            }
            let Some(next) = self.get()? else {
                break;
            };
            current = next;
        }
        sequence.truncate(
            sequence
                .len()
                .saturating_sub(self.pattern_source.trim3 as usize),
        );
        self.consume_to_end_of_line()?;

        Ok(Some(NormalizedRead {
            name: read_id_name(rdid),
            qualities: {
                let mut qualities = QualityBytes::from("I".repeat(sequence.len()));
                qualities.set_original_record(self.reader.consumed().to_vec());
                qualities
            },
            sequence,
            source: self.path.clone(),
            mate,
            filter: '?',
        }))
    }

    fn next_qseq_read(&mut self, mate: u8) -> Result<Option<NormalizedRead>, InputError> {
        self.skip_newlines()?;
        self.reader.reset_consumed();
        if self.peek()?.is_none() {
            return Ok(None);
        }

        let mut fields = Vec::with_capacity(8);
        for _ in 0..8 {
            let Some(field) = self.read_qseq_field()? else {
                return Ok(None);
            };
            fields.push(field);
        }
        let mut name_bytes = Vec::new();
        for (index, field) in fields.iter().enumerate() {
            if index == 7 {
                name_bytes.push(b'/');
            } else if index > 0 {
                name_bytes.push(b'_');
            }
            name_bytes.extend_from_slice(field);
        }
        let name = ReadNameBytes::from(name_bytes);

        let (sequence, mut qualities) = if self.peek()? == Some(b'\t') {
            let _ = self.get()?;
            if self.get()? != Some(b'\t') {
                return Err(format_error(&self.path, "malformed empty QSEQ read"));
            }
            (String::new(), QualityBytes::default())
        } else {
            let (sequence, chars_read) = self.parse_sequence_field(true)?;
            let (qualities, delimiter) = self.parse_delimited_qualities(
                name.as_bytes(),
                chars_read,
                sequence.len(),
                self.pattern_source.trim5 as usize,
                &[b'\t'],
            )?;
            if delimiter != Some(b'\t') {
                return Err(format_error(
                    &self.path,
                    format_with_read_name(
                        b"QSEQ with name ",
                        name.as_bytes(),
                        b" did not have tab after qualities",
                    ),
                ));
            }
            (sequence, qualities)
        };

        let Some(filter) = self.get()? else {
            return Err(format_error(&self.path, "QSEQ filter field is empty"));
        };
        // `read_qseq.cpp:286-289` consumes one byte after the filter without
        // validating it; normally this is the physical newline.
        let _ = self.get()?;
        qualities.set_original_record(self.reader.consumed().to_vec());

        Ok(Some(NormalizedRead {
            name,
            sequence,
            qualities,
            source: self.path.clone(),
            mate,
            filter: char::from(filter),
        }))
    }

    fn next_tabbed_read(
        &mut self,
        mate: u8,
        rdid: usize,
    ) -> Result<Option<NormalizedRead>, InputError> {
        if self.peek()?.is_none() {
            return Ok(None);
        }

        let Some(name) = self.read_tab_field()? else {
            return Ok(None);
        };
        let name = if name.is_empty() {
            read_id_name(rdid)
        } else {
            ReadNameBytes::from(name)
        };
        let Some((sequence, chars_read)) = self.parse_tabbed_sequence_field()? else {
            return Ok(None);
        };
        let Some((mut qualities, _)) = self.parse_tabbed_delimited_qualities(
            name.as_bytes(),
            chars_read,
            sequence.len(),
            self.pattern_source.trim5 as usize,
            &[b'\n'],
        )?
        else {
            return Ok(None);
        };
        qualities.set_original_record(self.reader.consumed().to_vec());
        Ok(Some(NormalizedRead {
            name,
            sequence,
            qualities,
            source: self.path.clone(),
            mate,
            filter: '?',
        }))
    }

    fn next_tabbed_pair(
        &mut self,
        rdid: usize,
        occurrence_key: OccurrenceKey,
        source_id: PatternSourceId,
    ) -> Result<Option<NormalizedPair>, InputError> {
        self.skip_newlines()?;
        self.reader.reset_consumed();
        if self.peek()?.is_none() {
            return Ok(None);
        }

        let Some(first_name) = self.read_tab_field()? else {
            return Ok(None);
        };
        let first_name = if first_name.is_empty() {
            read_id_name(rdid)
        } else {
            ReadNameBytes::from(first_name)
        };
        let Some((first_sequence, first_chars_read)) = self.parse_tabbed_sequence_field()? else {
            return Ok(None);
        };
        let Some((mut first_qualities, delimiter)) = self.parse_tabbed_delimited_qualities(
            first_name.as_bytes(),
            first_chars_read,
            first_sequence.len(),
            self.pattern_source.trim5 as usize,
            &[b'\t', b'\n'],
        )?
        else {
            return Ok(None);
        };
        first_qualities.set_original_record(self.reader.consumed().to_vec());
        let mut mate1 = NormalizedRead {
            name: first_name.clone(),
            sequence: first_sequence,
            qualities: first_qualities,
            source: self.path.clone(),
            mate: 1,
            filter: '?',
        };

        if delimiter != Some(b'\t') {
            self.skip_newlines()?;
            return Ok(Some(NormalizedPair {
                occurrence_key,
                source_id,
                rdid,
                endid: rdid,
                mate1,
                mate2: None,
            }));
        }

        let second_name = if self.format == PatternSourceFormat::TabMate6 {
            let Some(name) = self.read_tab_field()? else {
                return Ok(None);
            };
            if name.is_empty() {
                read_id_name(rdid)
            } else {
                ReadNameBytes::from(name)
            }
        } else {
            first_name
        };
        let Some((second_sequence, second_chars_read)) = self.parse_tabbed_sequence_field()? else {
            return Ok(None);
        };
        let Some((mut second_qualities, _)) = self.parse_tabbed_delimited_qualities(
            second_name.as_bytes(),
            second_chars_read,
            second_sequence.len(),
            self.pattern_source.trim5 as usize,
            &[b'\n'],
        )?
        else {
            return Ok(None);
        };
        self.skip_newlines()?;
        let original_record = self.reader.consumed().to_vec();
        mate1.qualities.set_original_record(original_record.clone());
        second_qualities.set_original_record(original_record);
        Ok(Some(NormalizedPair {
            occurrence_key,
            source_id,
            rdid,
            endid: rdid,
            mate1,
            mate2: Some(NormalizedRead {
                name: second_name,
                sequence: second_sequence,
                qualities: second_qualities,
                source: self.path.clone(),
                mate: 2,
                filter: '?',
            }),
        }))
    }

    fn parse_fastq_qualities(
        &self,
        name: &[u8],
        line: &[u8],
        read_len: usize,
    ) -> Result<QualityBytes, InputError> {
        let mut qualities = if self.pattern_source.integer_qualities {
            let mut converted = Vec::new();
            for token in tokenize_cpp_integer_qualities(line) {
                converted.push(
                    int_to_phred33(cpp_atoi(token), self.pattern_source.solexa_qualities)
                        .map_err(|error| format_error(&self.path, error.to_string()))?,
                );
            }
            trim_quality_start(&mut converted, self.pattern_source.trim5);
            converted
        } else {
            let mut converted = Vec::with_capacity(line.len());
            for (index, &byte) in line.iter().enumerate() {
                if byte == b' ' {
                    return Err(wrong_quality_format(&self.path, name));
                }
                if index >= self.pattern_source.trim5 as usize {
                    converted.push(
                        char_to_phred33(
                            byte,
                            self.pattern_source.solexa_qualities,
                            self.pattern_source.phred64_qualities,
                        )
                        .map_err(|error| format_error(&self.path, error.to_string()))?,
                    );
                }
            }
            converted
        };

        trim_quality_end(&mut qualities, self.pattern_source.trim3);
        if qualities.len() < read_len {
            return Err(too_few_qualities(&self.path, name));
        }
        if qualities.len() > read_len + 1 {
            return Err(too_many_qualities(&self.path, name));
        }
        if self.pattern_source.integer_qualities {
            qualities.truncate(read_len);
        }
        Ok(qualities.into())
    }

    fn parse_fuzzy_qualities(
        &self,
        name: &[u8],
        line: &[u8],
        read_len: usize,
        alternate_sequences: &[String],
    ) -> Result<(QualityBytes, Vec<(String, Vec<u8>)>), InputError> {
        let fields = line.split(|byte| *byte == b' ').collect::<Vec<_>>();
        let nonempty = fields
            .iter()
            .filter(|field| !field.is_empty())
            .collect::<Vec<_>>();
        if nonempty.len().saturating_sub(1) > 3 {
            return Err(format_error(
                &self.path,
                format!(
                    "At most 3 alternate quality strings permitted; offending read: {}",
                    String::from_utf8_lossy(name)
                ),
            ));
        }
        let primary = nonempty.first().map_or(&[][..], |field| **field);
        let mut converted = primary
            .iter()
            .copied()
            .map(|byte| {
                char_to_phred33(
                    byte,
                    self.pattern_source.solexa_qualities,
                    self.pattern_source.phred64_qualities,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| format_error(&self.path, error.to_string()))?;
        trim_quality_start(&mut converted, self.pattern_source.trim5);
        trim_quality_end(&mut converted, self.pattern_source.trim3);
        if converted.len() < read_len {
            return Err(too_few_qualities(&self.path, name));
        }
        if converted.len() > read_len + 1 {
            return Err(too_many_qualities(&self.path, name));
        }
        converted.truncate(read_len);
        let mut alternates = Vec::new();
        for (index, quality) in nonempty.iter().skip(1).enumerate() {
            let Some(sequence) = alternate_sequences.get(index) else {
                break;
            };
            let mut sequence = sequence.clone();
            let mut quality = quality.to_vec();
            debug_assert_eq!(quality.len(), sequence.len());
            if self.pattern_source.trim3 > 0 {
                let trim3 = self.pattern_source.trim3 as usize;
                if quality.len() > trim3 {
                    sequence.truncate(trim3);
                    quality.truncate(trim3);
                } else {
                    sequence.clear();
                    quality.clear();
                }
            }
            if quality.is_empty() {
                continue;
            }
            if quality.len() > read_len {
                let shift = quality.len() - read_len;
                sequence.drain(..shift);
                quality.drain(..shift);
            } else if quality.len() < read_len {
                let shift = read_len - quality.len();
                sequence.insert_str(0, &"A".repeat(shift));
                let mut padded = vec![b'!'; shift];
                padded.extend(quality);
                quality = padded;
            }
            alternates.push((sequence, quality));
        }
        Ok((converted.into(), alternates))
    }

    fn parse_delimited_qualities(
        &mut self,
        name: &[u8],
        chars_read: usize,
        dst_len: usize,
        trim5: usize,
        delimiters: &[u8],
    ) -> Result<(QualityBytes, Option<u8>), InputError> {
        self.parse_delimited_qualities_with_eof(
            name, chars_read, dst_len, trim5, delimiters, false,
        )?
        .ok_or_else(|| {
            format_error(
                &self.path,
                format_with_read_name(b"truncated quality field for read ", name, b""),
            )
        })
    }

    fn parse_tabbed_delimited_qualities(
        &mut self,
        name: &[u8],
        chars_read: usize,
        dst_len: usize,
        trim5: usize,
        delimiters: &[u8],
    ) -> Result<Option<(QualityBytes, Option<u8>)>, InputError> {
        self.parse_delimited_qualities_with_eof(name, chars_read, dst_len, trim5, delimiters, true)
    }

    fn parse_delimited_qualities_with_eof(
        &mut self,
        name: &[u8],
        chars_read: usize,
        dst_len: usize,
        trim5: usize,
        delimiters: &[u8],
        eof_ends_current_file: bool,
    ) -> Result<Option<(QualityBytes, Option<u8>)>, InputError> {
        if self.pattern_source.integer_qualities {
            let mut qualities = Vec::new();
            let mut qualities_read = 0usize;
            // `pat.cpp:1455-1468`, `read_qseq.cpp:149-163`: Tabbed and
            // QSEQ integer qualities repeatedly call `gets(4096)` until
            // they have consumed at least one token per source base.
            while qualities_read < chars_read {
                let Some(line) = self.read_fixed_quality_line()? else {
                    break;
                };
                if line.is_empty() {
                    break;
                }
                for token in tokenize_cpp_integer_qualities(&line) {
                    let converted =
                        int_to_phred33(cpp_atoi(token), self.pattern_source.solexa_qualities)
                            .map_err(|error| format_error(&self.path, error.to_string()))?;
                    if qualities_read >= trim5 {
                        qualities.push(converted);
                    }
                    qualities_read += 1;
                }
            }
            if chars_read > qualities_read || qualities.len() < dst_len {
                return Err(too_few_qualities(&self.path, name));
            }
            qualities.truncate(dst_len);
            let delimiter = self.scan_to_delimiter(None, delimiters)?;
            return Ok(Some((qualities.into(), delimiter)));
        }

        let target_qualities = dst_len.saturating_add(trim5);
        let mut qualities = Vec::new();
        let mut qualities_read = 0usize;
        let mut current = None;
        while qualities_read < target_qualities {
            let Some(byte) = self.get()? else {
                if eof_ends_current_file {
                    return Ok(None);
                }
                return Err(format_error(
                    &self.path,
                    format_with_read_name(b"truncated quality field for read ", name, b""),
                ));
            };
            current = Some(byte);
            if byte == b' ' {
                return Err(wrong_quality_format(&self.path, name));
            }
            if byte.is_ascii_whitespace() || delimiters.contains(&byte) {
                break;
            }
            if qualities_read >= trim5 {
                qualities.push(
                    char_to_phred33(
                        byte,
                        self.pattern_source.solexa_qualities,
                        self.pattern_source.phred64_qualities,
                    )
                    .map_err(|error| format_error(&self.path, error.to_string()))?,
                );
            }
            qualities_read += 1;
        }
        if qualities_read < target_qualities || qualities.len() < dst_len {
            return Err(too_few_qualities(&self.path, name));
        }
        qualities.truncate(dst_len);
        let delimiter = self.scan_to_delimiter(current, delimiters)?;
        Ok(Some((qualities.into(), delimiter)))
    }

    fn parse_sequence_field(&mut self, dots_to_n: bool) -> Result<(String, usize), InputError> {
        self.parse_sequence_field_with_eof(dots_to_n)?
            .ok_or_else(|| format_error(&self.path, "truncated sequence field"))
    }

    fn parse_tabbed_sequence_field(&mut self) -> Result<Option<(String, usize)>, InputError> {
        self.parse_sequence_field_with_eof(false)
    }

    fn parse_sequence_field_with_eof(
        &mut self,
        dots_to_n: bool,
    ) -> Result<Option<(String, usize)>, InputError> {
        let mut sequence = String::new();
        let mut chars_read = 0usize;
        let mut begin = 0usize;
        loop {
            let Some(mut byte) = self.get()? else {
                return Ok(None);
            };
            if byte == b'\t' {
                break;
            }
            if dots_to_n && byte == b'.' {
                byte = b'N';
            }
            if byte.is_ascii_alphabetic() {
                if begin >= self.pattern_source.trim5 as usize {
                    sequence.push(cpp_dna_base(byte));
                }
                begin += 1;
                chars_read += 1;
            }
        }
        sequence.truncate(
            sequence
                .len()
                .saturating_sub(self.pattern_source.trim3 as usize),
        );
        Ok(Some((sequence, chars_read)))
    }

    fn read_tab_field(&mut self) -> Result<Option<Vec<u8>>, InputError> {
        let mut line = Vec::new();
        loop {
            let Some(byte) = self.get()? else {
                return Ok(None);
            };
            match byte {
                b'\t' => return Ok(Some(line)),
                b'\r' | b'\n' => return Ok(None),
                _ => line.push(byte),
            }
        }
    }

    fn read_qseq_field(&mut self) -> Result<Option<Vec<u8>>, InputError> {
        let mut field = Vec::new();
        loop {
            let Some(byte) = self.get()? else {
                return Ok(None);
            };
            match byte {
                b'\t' => return Ok(Some(field)),
                b'\r' | b'\n' => {
                    self.skip_newlines()?;
                    return Ok(None);
                }
                _ => field.push(byte),
            }
        }
    }

    fn scan_to_delimiter(
        &mut self,
        mut current: Option<u8>,
        delimiters: &[u8],
    ) -> Result<Option<u8>, InputError> {
        while current.is_none_or(|byte| !delimiters.contains(&byte)) {
            current = self.get()?;
            if current.is_none() {
                break;
            }
        }
        Ok(current)
    }

    fn read_byte_line(&mut self) -> Result<Option<Vec<u8>>, InputError> {
        let mut line = Vec::new();
        match self.reader.read_line(&mut line) {
            Ok(true) => Ok(Some(line)),
            Ok(false) => Ok(None),
            Err(source) => Err(InputError::Io {
                path: self.path.clone(),
                source,
            }),
        }
    }

    fn read_line(&mut self) -> Result<Option<Vec<u8>>, InputError> {
        self.read_byte_line()
    }

    fn read_fixed_quality_line(&mut self) -> Result<Option<Vec<u8>>, InputError> {
        if self.peek()?.is_none() {
            return Ok(None);
        }
        let mut buffer = [0u8; 4096];
        let length = self
            .reader
            .gets(&mut buffer, 4096)
            .map_err(|source| InputError::Io {
                path: self.path.clone(),
                source,
            })?;
        Ok(Some(buffer[..length].to_vec()))
    }

    fn consume_to_end_of_line(&mut self) -> Result<(), InputError> {
        while let Some(byte) = self.get()? {
            if byte == b'\r' || byte == b'\n' {
                self.skip_newlines()?;
                break;
            }
        }
        Ok(())
    }

    fn skip_newlines(&mut self) -> Result<(), InputError> {
        while self
            .peek()?
            .is_some_and(|byte| byte == b'\r' || byte == b'\n')
        {
            let _ = self.get()?;
        }
        Ok(())
    }

    fn peek(&mut self) -> Result<Option<u8>, InputError> {
        self.reader.peek().map_err(|source| InputError::Io {
            path: self.path.clone(),
            source,
        })
    }

    fn get(&mut self) -> Result<Option<u8>, InputError> {
        self.reader.get().map_err(|source| InputError::Io {
            path: self.path.clone(),
            source,
        })
    }
}

fn open_maybe_gzip(path: &Path) -> Result<Box<dyn Read + Send>, InputError> {
    // `BufferedFilePatternSource::open()` binds only the exact path `"-"` to
    // stdin.  The official wrapper likewise excludes `"-"` from its file
    // existence check and passes it through to the aligner.
    if path == Path::new("-") {
        return Ok(Box::new(io::stdin()));
    }

    let file = File::open(path).map_err(|source| InputError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if path.extension().is_some_and(|extension| extension == "gz") {
        Ok(Box::new(MultiGzDecoder::new(file)))
    } else {
        Ok(Box::new(file))
    }
}

/// The base each ASCII letter is read as; zero marks a byte that is dropped.
const SEQUENCE_LINE_BASE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut byte = 0usize;
    while byte < 256 {
        if (byte as u8).is_ascii_alphabetic() {
            table[byte] = cpp_dna_base(byte as u8) as u8;
        }
        byte += 1;
    }
    table
};

/// The bases of a sequence line: letters become A, C, G, T or N, a dot
/// becomes N when `dots_to_n` is set, and every other byte is dropped.
fn normalized_sequence(input: &[u8], dots_to_n: bool) -> String {
    let dot = if dots_to_n { b'N' } else { 0 };
    let mut bases = vec![0u8; input.len()];
    let mut kept = 0usize;
    for &byte in input {
        let base = if byte == b'.' {
            dot
        } else {
            SEQUENCE_LINE_BASE[usize::from(byte)]
        };
        bases[kept] = base;
        kept += usize::from(base != 0);
    }
    bases.truncate(kept);
    String::from_utf8(bases).expect("normalized bases are ASCII")
}

fn normalize_fasta_sequence_bytes_into(input: &[u8], output: &mut String) {
    for &byte in input {
        if cpp_raw_first_byte_is_valid(byte) {
            output.push(cpp_dna_base(byte));
        }
    }
}

const fn cpp_dna_base(byte: u8) -> char {
    match byte {
        b'C' | b'c' => 'C',
        b'G' | b'g' => 'G',
        b'T' | b't' => 'T',
        b'N' | b'n' => 'N',
        // `alphabet.cpp:298-319`: all other bytes map through `asc2dna`
        // to code zero, which is rendered as A by the Rust boundary.
        _ => 'A',
    }
}

fn cpp_continuous_fasta_base(byte: u8) -> Option<u8> {
    match byte {
        b'A' | b'a' => Some(b'A'),
        b'C' | b'c' => Some(b'C'),
        b'G' | b'g' => Some(b'G'),
        b'T' | b't' => Some(b'T'),
        b'B' | b'b' | b'D' | b'd' | b'H' | b'h' | b'K' | b'k' | b'M' | b'm' | b'N' | b'n'
        | b'R' | b'r' | b'S' | b's' | b'V' | b'v' | b'W' | b'w' | b'X' | b'x' | b'Y' | b'y' => {
            Some(b'N')
        }
        _ => None,
    }
}

fn cpp_raw_first_byte_is_valid(byte: u8) -> bool {
    matches!(
        byte,
        b'-' | b'A'
            | b'B'
            | b'C'
            | b'D'
            | b'G'
            | b'H'
            | b'K'
            | b'M'
            | b'N'
            | b'R'
            | b'S'
            | b'T'
            | b'V'
            | b'W'
            | b'X'
            | b'Y'
            | b'a'
            | b'b'
            | b'c'
            | b'd'
            | b'g'
            | b'h'
            | b'k'
            | b'm'
            | b'n'
            | b'r'
            | b's'
            | b't'
            | b'v'
            | b'w'
            | b'x'
            | b'y'
    )
}

fn read_id_name(rdid: usize) -> ReadNameBytes {
    ReadNameBytes::from(rdid.to_string())
}

fn write_display_bytes(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    for &byte in bytes {
        match byte {
            b'\n' => f.write_str("\n")?,
            b'\r' => f.write_str("\r")?,
            b'\t' => f.write_str("\t")?,
            b' '..=b'~' => write!(f, "{}", char::from(byte))?,
            _ => write!(f, "\\x{byte:02x}")?,
        }
    }
    Ok(())
}

fn format_with_read_name(prefix: &[u8], name: &[u8], suffix: &[u8]) -> Vec<u8> {
    // `operator<<` prints `BTString::toZBuf()`, so an embedded NUL ends the
    // name portion while all preceding bytes, including non-UTF-8, stay raw.
    let name = &name[..name
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(name.len())];
    let mut message = Vec::with_capacity(prefix.len() + name.len() + suffix.len());
    message.extend_from_slice(prefix);
    message.extend_from_slice(name);
    message.extend_from_slice(suffix);
    message
}

fn trim_sequence(sequence: &mut String, trim5: u32, trim3: u32) {
    let trim5 = (trim5 as usize).min(sequence.len());
    sequence.drain(..trim5);
    sequence.truncate(sequence.len().saturating_sub(trim3 as usize));
}

fn parse_fuzzy_sequence(
    path: &Path,
    name: &[u8],
    line: &[u8],
) -> Result<(String, Vec<String>), InputError> {
    let mut fields = vec![String::new()];
    for &byte in line {
        if byte == b' ' {
            if fields.last().is_some_and(String::is_empty) {
                continue;
            }
            if fields.len() == 4 {
                return Err(format_error(
                    path,
                    format!(
                        "At most 3 alternate sequence strings permitted; offending read: {}",
                        String::from_utf8_lossy(name)
                    ),
                ));
            }
            fields.push(String::new());
            continue;
        }
        let byte = if byte == b'-' { b'A' } else { byte };
        if byte.is_ascii_alphabetic() || byte == b'.' {
            fields
                .last_mut()
                .expect("the primary fuzzy sequence field always exists")
                .push(match byte.to_ascii_uppercase() {
                    b'A' | b'C' | b'G' | b'T' => byte.to_ascii_uppercase() as char,
                    _ => 'N',
                });
        }
    }
    let primary = fields.remove(0);
    Ok((primary, fields))
}

fn trim_quality_start(qualities: &mut Vec<u8>, trim5: u32) {
    let trim5 = (trim5 as usize).min(qualities.len());
    qualities.drain(..trim5);
}

fn trim_quality_end(qualities: &mut Vec<u8>, trim3: u32) {
    qualities.truncate(qualities.len().saturating_sub(trim3 as usize));
}

fn tokenize_cpp_integer_qualities(line: &[u8]) -> Vec<&[u8]> {
    if line.is_empty() {
        return Vec::new();
    }

    let mut tokens = Vec::new();
    let mut start = 0usize;
    while let Some(offset) = line[start..].iter().position(|byte| *byte == b' ') {
        let end = start + offset;
        tokens.push(&line[start..end]);
        start = end;
        while line.get(start) == Some(&b' ') {
            start += 1;
        }
        if start == line.len() {
            return tokens;
        }
    }
    tokens.push(&line[start..]);
    tokens
}

fn cpp_atoi(bytes: &[u8]) -> i32 {
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };

    let mut value = 0u64;
    let mut saw_digit = false;
    let limit = if negative {
        (i64::MAX as u64) + 1
    } else {
        i64::MAX as u64
    };
    while let Some(byte) = bytes.get(index).filter(|byte| byte.is_ascii_digit()) {
        saw_digit = true;
        value = value
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(*byte - b'0')))
            .unwrap_or(limit)
            .min(limit);
        index += 1;
    }
    if !saw_digit {
        return 0;
    }

    let value = if negative {
        if value == (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            -(value as i64)
        }
    } else {
        value as i64
    };
    value as i32
}

fn too_few_qualities(path: &Path, name: &[u8]) -> InputError {
    format_error(
        path,
        format_with_read_name(
            b"Read ",
            name,
            b" has more read characters than quality values.",
        ),
    )
}

fn too_many_qualities(path: &Path, name: &[u8]) -> InputError {
    format_error(
        path,
        format_with_read_name(
            b"Read ",
            name,
            b" has more quality values than read characters.",
        ),
    )
}

fn wrong_quality_format(path: &Path, name: &[u8]) -> InputError {
    format_error(
        path,
        format_with_read_name(
            b"Encountered one or more spaces while parsing the quality string for read ",
            name,
            b".  If this is a FASTQ file with integer (non-ASCII-encoded) qualities, try re-running with the --integer-quals option.",
        ),
    )
}

fn trim_line_end(mut line: &[u8]) -> &[u8] {
    while line
        .last()
        .is_some_and(|byte| matches!(byte, b'\r' | b'\n'))
    {
        line = &line[..line.len() - 1];
    }
    line
}

fn format_error(path: &Path, message: impl Into<Vec<u8>>) -> InputError {
    InputError::Format {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    use flate2::Compression;
    use flate2::write::GzEncoder;

    use super::*;

    #[test]
    fn fuzzy_sequence_parser_matches_cpp_primary_and_alternate_tokenization() {
        let (primary, alternates) =
            parse_fuzzy_sequence(Path::new("reads.fq"), b"r", b"AC-T TG.N A").unwrap();
        assert_eq!(primary, "ACAT");
        assert_eq!(alternates, ["TGNN", "A"]);

        let error = parse_fuzzy_sequence(Path::new("reads.fq"), b"bad", b"A C G T A").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("At most 3 alternate sequence strings permitted; offending read: bad")
        );
    }
    use crate::cli::parse_align_args;

    #[test]
    fn genome_hit_read_encodes_case_and_unknown_bases_as_btdna() {
        let read = normalized_read("AaCcGgTtNnX?", "!!!!!!!!!!!!");
        let owned = read.genome_hit_read();
        let view = owned.view();

        assert_eq!(view.forward, &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4]);
    }

    #[test]
    fn genome_hit_read_builds_exact_reverse_complement_codes() {
        let read = normalized_read("ACGTNX", "!!!!!!");
        let owned = OwnedGenomeHitRead::from_normalized(&read);
        let view = owned.view();

        assert_eq!(view.forward, &[0, 1, 2, 3, 4, 4]);
        assert_eq!(view.reverse_complement, &[4, 4, 0, 1, 2, 3]);
    }

    #[test]
    fn genome_hit_read_preserves_and_reverses_phred33_bytes() {
        let read = normalized_read("ACGTN", "!0Iz~");
        let owned = read.genome_hit_read();
        let view = owned.view();

        assert_eq!(view.qualities, b"!0Iz~");
        assert_eq!(view.reverse_qualities, b"~zI0!");
    }

    /// Every pair and the final error of a run, with or without read-ahead threads.
    fn paired_outcomes(arguments: &[String], read_ahead: bool) -> Vec<String> {
        let mut command = vec!["hisat2-rs".to_string(), "-x".to_string(), "idx".to_string()];
        command.extend_from_slice(arguments);
        let options = parse_align_args(command).unwrap();
        let mut prepared = PreparedInput::open(&options).unwrap();
        if read_ahead {
            prepared.read_mate_files_ahead();
        }
        let mut outcomes = Vec::new();
        loop {
            match prepared.next_pair() {
                Ok(Some(pair)) => outcomes.push(format!("{pair:?}")),
                Ok(None) => break,
                Err(error) => {
                    outcomes.push(format!("{error:?}"));
                    break;
                }
            }
        }
        outcomes
    }

    #[test]
    fn mate_read_ahead_gives_the_pairs_and_errors_of_sequential_parsing() {
        let dir = temp_dir();
        let records = |first: usize, count: usize| -> String {
            (first..first + count)
                // Every seventh record has no name and takes its read number instead.
                .map(|read| {
                    let name = if read % 7 == 0 {
                        String::new()
                    } else {
                        format!("r{read}")
                    };
                    format!("@{name}\nACGTAC\n+\nIIIIII\n")
                })
                .collect()
        };
        let write = |name: &str, contents: String| -> String {
            let path = dir.join(name);
            fs::write(&path, contents).unwrap();
            path.to_str().unwrap().to_string()
        };
        // File boundaries differ between the mates, and each side spans several batches.
        let left_a = write("left_a.fq", records(0, 3));
        let left_b = write("left_b.fq", records(3, 200));
        let right_a = write("right_a.fq", records(0, 150));
        let right_b = write("right_b.fq", records(150, 53));
        let right_short = write("right_short.fq", records(150, 20));
        let right_tail = write("right_tail.fq", records(170, 33));
        let left_short = write("left_short.fq", records(3, 20));
        let left_broken = write(
            "left_broken.fq",
            records(3, 90) + "not a record\n" + &records(93, 9),
        );
        let right_few_qualities = write(
            "right_few.fq",
            records(150, 30) + "@bad\nACGTAC\n+\nIII\n" + &records(181, 9),
        );
        let missing = dir.join("missing.fq").to_str().unwrap().to_string();

        let cases: Vec<(&str, Vec<String>)> = vec![
            (
                "two files per mate",
                vec![
                    "-1".into(),
                    format!("{left_a},{left_b}"),
                    "-2".into(),
                    format!("{right_a},{right_b}"),
                ],
            ),
            (
                "mate 2 ends first",
                vec![
                    "-1".into(),
                    format!("{left_a},{left_b}"),
                    "-2".into(),
                    format!("{right_a},{right_short}"),
                ],
            ),
            (
                "mate 1 ends first",
                vec![
                    "-1".into(),
                    format!("{left_a},{left_short}"),
                    "-2".into(),
                    format!("{right_a},{right_b}"),
                ],
            ),
            (
                "mate 1 has a malformed record",
                vec![
                    "-1".into(),
                    format!("{left_a},{left_broken}"),
                    "-2".into(),
                    format!("{right_a},{right_b}"),
                ],
            ),
            (
                "mate 2 has too few qualities",
                vec![
                    "-1".into(),
                    format!("{left_a},{left_b}"),
                    "-2".into(),
                    format!("{right_a},{right_few_qualities}"),
                ],
            ),
            (
                "the read limit stops before the malformed record",
                vec![
                    "-u".into(),
                    "40".into(),
                    "-1".into(),
                    format!("{left_a},{left_broken}"),
                    "-2".into(),
                    format!("{right_a},{right_b}"),
                ],
            ),
            (
                "an unreadable file is skipped",
                vec![
                    "-1".into(),
                    format!("{left_a},{missing},{left_b}"),
                    "-2".into(),
                    format!("{right_a},{right_short},{right_tail}"),
                ],
            ),
        ];
        for (label, arguments) in &cases {
            let sequential = paired_outcomes(arguments, false);
            assert_eq!(paired_outcomes(arguments, true), sequential, "{label}");
            assert!(!sequential.is_empty(), "{label}");
        }
        // The cases cover a complete run, both mismatch directions, and two kinds of error.
        let last = |case: usize| paired_outcomes(&cases[case].1, true).pop().unwrap();
        assert_eq!(paired_outcomes(&cases[0].1, true).len(), 203);
        assert!(last(1).contains("left_exhausted: false"));
        assert!(last(2).contains("left_exhausted: true"));
        assert!(last(3).starts_with("Format"));
        assert!(last(4).starts_with("Format"));
        assert_eq!(paired_outcomes(&cases[5].1, true).len(), 41);

        assert_eq!(paired_outcomes(&cases[6].1, true).len(), 203);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn normalized_sequence_matches_the_per_byte_definition() {
        let every_byte: Vec<u8> = (0..=u8::MAX).collect();
        for dots_to_n in [false, true] {
            let mut expected = String::new();
            for &byte in &every_byte {
                match byte {
                    b'.' if dots_to_n => expected.push('N'),
                    value if value.is_ascii_alphabetic() => expected.push(cpp_dna_base(value)),
                    _ => {}
                }
            }
            assert_eq!(normalized_sequence(&every_byte, dots_to_n), expected);
        }
        assert_eq!(normalized_sequence(b"", true), "");
        assert_eq!(normalized_sequence(b"ac-g t.N\nxR", true), "ACGTNNAA");
    }

    #[test]
    fn normalizes_fastq_reads() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@r1\nacgtn.\n+\nIIIIII\n@r2 note\nTTaa\n+\nHHHH\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(detect_read_format(&reads).unwrap(), ReadFormat::Fastq);
        assert_eq!(normalized.pairs.len(), 2);
        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"r1");
        assert_eq!(normalized.pairs[0].mate1.sequence, "ACGTNN");
        assert_eq!(normalized.pairs[0].mate1.qualities, "IIIIII");
        assert_eq!(normalized.pairs[1].mate1.name.as_bytes(), b"r2 note");
        assert_eq!(normalized.pairs[1].mate1.sequence, "TTAA");
        assert_eq!(normalized.pairs[0].mate1.filter, '?');

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_preserves_non_utf8_name_bytes() {
        let dir = temp_dir();
        let reads = dir.join("non-utf8-name.fq");
        fs::write(&reads, b"@fastq\x80\xff note\nACGT\n+\nIIII\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(detect_read_format(&reads).unwrap(), ReadFormat::Fastq);
        assert_eq!(
            normalized.pairs[0].mate1.name.as_bytes(),
            b"fastq\x80\xff note"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_empty_name_uses_ascii_rdid_bytes() {
        let dir = temp_dir();
        let reads = dir.join("empty-names.fq");
        fs::write(&reads, b"@\nA\n+\nI\n@\nC\n+\nI\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"0");
        assert_eq!(normalized.pairs[1].mate1.name.as_bytes(), b"1");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_empty_name_quality_error_precedes_default_name_installation() {
        let dir = temp_dir();
        let reads = dir.join("empty-name-quality-error.fq");
        fs::write(&reads, b"@\nACGT\n+\nIII\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        match error {
            InputError::Format { message, .. } => assert_eq!(
                message.as_slice(),
                b"Read  has more read characters than quality values."
            ),
            error => panic!("unexpected error: {error}"),
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_quality_error_preserves_non_utf8_name_bytes_and_stops_at_nul() {
        let dir = temp_dir();
        let reads = dir.join("non-utf8-quality-error.fq");
        fs::write(&reads, b"@bad\xff\0hidden\x80\nACGT\n+\nIII\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        match error {
            InputError::Format { message, .. } => assert_eq!(
                message.as_slice(),
                b"Read bad\xff has more read characters than quality values."
            ),
            error => panic!("unexpected error: {error}"),
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reports_cpp_too_few_qualities_diagnostic() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@malformed\nACGT\n+\nIII").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        match error {
            InputError::Format { message, .. } => assert_eq!(
                message.as_slice(),
                b"Read malformed has more read characters than quality values."
            ),
            error => panic!("unexpected error: {error}"),
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_quality_stops_at_the_first_physical_line() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@malformed\nACGT\n+\nII\nII\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        match error {
            InputError::Format { message, .. } => assert_eq!(
                message.as_slice(),
                b"Read malformed has more read characters than quality values."
            ),
            error => panic!("unexpected error: {error}"),
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reports_cpp_too_many_qualities_diagnostic() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@overlong\nACGT\n+\nIIIIII\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        match error {
            InputError::Format { message, .. } => assert_eq!(
                message.as_slice(),
                b"Read overlong has more quality values than read characters."
            ),
            error => panic!("unexpected error: {error}"),
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn accepts_cpp_single_extra_fastq_quality() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@one-extra\nACGT\n+\nIJKLM\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs[0].mate1.sequence, "ACGT");
        assert_eq!(normalized.pairs[0].mate1.qualities, "IJKLM");
        let owned = normalized.pairs[0].mate1.genome_hit_read();
        assert_eq!(owned.view().qualities, b"IJKLM");
        assert_eq!(owned.view().reverse_qualities, b"MLKJI");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_applies_trim_then_phred64_conversion() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@trimmed\nAAACGTCCC\n+\nhhhhhhhhh\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "-5",
            "2",
            "-3",
            "3",
            "--phred64",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        let read = &normalized.pairs[0].mate1;

        assert_eq!(read.sequence, "ACGT");
        assert_eq!(read.qualities, "IIII");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_solexa_conversion_precedes_phred64() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@solexa\nACGT\n+\n@@@@\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "--phred64",
            "--solexa-quals",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs[0].mate1.qualities, "$$$$");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_integer_qualities_use_cpp_tokenize_atoi_and_trims() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "@integer\nAACGT\n+\nbogus +10tail 100 -0 5\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "--int-quals",
            "-5",
            "1",
            "-3",
            "1",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        let read = &normalized.pairs[0].mate1;

        assert_eq!(read.sequence, "ACG");
        assert_eq!(read.qualities, "+~!");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    #[should_panic(expected = "sequence length plus one")]
    fn owned_genome_hit_read_rejects_two_extra_qualities() {
        normalized_read("ACGT", "IIIIII").genome_hit_read();
    }

    #[test]
    fn normalizes_qseq_fields_name_sequence_quality_and_filter() {
        let dir = temp_dir();
        let reads = dir.join("reads.qseq");
        fs::write(
            &reads,
            "MACHINE\t7\t3\t1101\t100\t200\tACGT\t1\tac.tN\tIIIII\t0ignored\n",
        )
        .unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "--qseq",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        let read = &normalized.pairs[0].mate1;

        assert_eq!(normalized.read_format, ReadFormat::Qseq);
        assert_eq!(read.name.as_bytes(), b"MACHINE_7_3_1101_100_200_ACGT/1");
        assert_eq!(read.sequence, "ACNTN");
        assert_eq!(read.qualities, "IIIII");
        assert_eq!(read.filter, '0');

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn qseq_preserves_non_utf8_name_bytes() {
        let dir = temp_dir();
        let reads = dir.join("non-utf8-name.qseq");
        fs::write(
            &reads,
            b"M\x80\xff\t7\t3\t1101\t100\t200\tACGT\t1\tACGT\tIIII\t1\n",
        )
        .unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "--qseq",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(
            normalized.pairs[0].mate1.name.as_bytes(),
            b"M\x80\xff_7_3_1101_100_200_ACGT/1"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn qseq_malformed_fields_follow_the_cursor_driven_cpp_failures() {
        let dir = temp_dir();
        for (name, record, expected) in [
            (
                "ten-fields.qseq",
                "M\t1\t2\t3\t4\t5\t0\t1\tACGT\tIIII\n",
                "QSEQ with name M_1_2_3_4_5_0/1 did not have tab after qualities",
            ),
            (
                "bad-quality.qseq",
                "M\t1\t2\t3\t4\t5\t0\t1\tACGT\tIII\t1\n",
                "Read M_1_2_3_4_5_0/1 has more read characters than quality values.",
            ),
        ] {
            let reads = dir.join(name);
            fs::write(&reads, record).unwrap();
            let options = parse_align_args([
                "hisat2-rs",
                "--qseq",
                "-x",
                "idx",
                "-U",
                reads.to_str().unwrap(),
            ])
            .unwrap();

            let error = normalize_inputs(&options).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }

        let reads = dir.join("twelve-fields.qseq");
        fs::write(&reads, "M\t1\t2\t3\t4\t5\t0\t1\tACGT\tIIII\t1\textra\n").unwrap();
        let options = parse_align_args([
            "hisat2-rs",
            "--qseq",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        assert_eq!(normalized.pairs.len(), 1);
        assert_eq!(normalized.pairs[0].mate1.sequence, "ACGT");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn qseq_applies_trim_and_phred64_conversion_without_rejecting_extra_tail() {
        let dir = temp_dir();
        let reads = dir.join("reads.qseq");
        fs::write(
            &reads,
            "M\t1\t2\t3\t4\t5\t0\t1\tAAACGTCCC\thhhhhhhhhzz\t1\n",
        )
        .unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "--qseq",
            "--phred64",
            "-5",
            "2",
            "-3",
            "3",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        let read = &normalized.pairs[0].mate1;

        assert_eq!(read.sequence, "ACGT");
        assert_eq!(read.qualities, "IIII");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn qseq_integer_qualities_preserve_cpp_missing_tab_failure() {
        let dir = temp_dir();
        let reads = dir.join("reads.qseq");
        fs::write(&reads, "M\t1\t2\t3\t4\t5\t0\t1\tACGT\t40 40 40 40\t1\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "--qseq",
            "--int-quals",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        match error {
            InputError::Format { message, .. } => assert_eq!(
                message.as_slice(),
                b"QSEQ with name M_1_2_3_4_5_0/1 did not have tab after qualities"
            ),
            error => panic!("unexpected error: {error}"),
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn normalizes_fasta_reads_with_default_qualities() {
        let dir = temp_dir();
        let reads = dir.join("reads.fa");
        fs::write(&reads, ">r1\nacgt\nNN..\n>r2\nccaa\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "-f",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(detect_read_format(&reads).unwrap(), ReadFormat::Fasta);
        assert_eq!(normalized.pairs.len(), 2);
        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"r1");
        assert_eq!(normalized.pairs[0].mate1.sequence, "ACGTNN");
        assert_eq!(normalized.pairs[0].mate1.qualities, "IIIIII");
        assert_eq!(normalized.pairs[1].mate1.sequence, "CCAA");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fasta_preserves_non_utf8_name_bytes() {
        let dir = temp_dir();
        let reads = dir.join("non-utf8-name.fa");
        fs::write(&reads, b">fasta\x80\xff note\nACGT\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "-f",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(detect_read_format(&reads).unwrap(), ReadFormat::Fasta);
        assert_eq!(
            normalized.pairs[0].mate1.name.as_bytes(),
            b"fasta\x80\xff note"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fasta_applies_trims_and_ignores_quality_encoding_modes() {
        let dir = temp_dir();
        let reads = dir.join("reads.fa");
        fs::write(&reads, ">trimmed\nAACGTCCC\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "-f",
            "--int-quals",
            "--solexa-quals",
            "--phred64",
            "-5",
            "2",
            "-3",
            "3",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        let read = &normalized.pairs[0].mate1;

        assert_eq!(read.sequence, "CGT");
        assert_eq!(read.qualities, "III");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cpp_integer_quality_tokenization_and_atoi_match_representative_tokens() {
        assert_eq!(
            tokenize_cpp_integer_qualities(b"  1  2 trailing "),
            vec![b"".as_slice(), b"1", b"2", b"trailing"]
        );
        assert_eq!(cpp_atoi(b""), 0);
        assert_eq!(cpp_atoi(b"+10tail"), 10);
        assert_eq!(cpp_atoi(b"-0"), 0);
        assert_eq!(cpp_atoi(b"bogus"), 0);
        assert_eq!(cpp_atoi(b"\t42rest"), 42);
    }

    #[test]
    fn vector_first_delimiter_run_is_folded_but_later_colons_are_quality_bytes() {
        assert_eq!(
            split_cpp_vector_value(b"AC::II:JJ"),
            (&b"AC"[..], &b"II:JJ"[..])
        );
        assert_eq!(split_cpp_vector_value(b"::II"), (&b""[..], &b"II"[..]));
        assert_eq!(split_cpp_vector_value(b"AC:::"), (&b"AC"[..], &b""[..]));
        assert_eq!(split_cpp_vector_value(b"AC"), (&b"AC"[..], &b""[..]));
    }

    #[test]
    fn command_line_mates12_pairs_adjacent_values_and_drops_an_odd_tail() {
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "AAAA",
            "-2",
            "CCCC",
            "-U",
            "GGGG",
            "--12",
            "AC::II,GT:::JJ,TT:KK",
            "-c",
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(
            options.pattern_source.format,
            PatternSourceFormat::CommandLine
        );
        assert_eq!(normalized.pairs.len(), 1);
        let pair = &normalized.pairs[0];
        assert_eq!(pair.occurrence_key, OccurrenceKey(0));
        assert_eq!(pair.source_id, PatternSourceId(0));
        assert_eq!(pair.rdid, 0);
        assert_eq!(pair.mate1.name.as_bytes(), b"0");
        assert_eq!(pair.mate1.sequence, "AC");
        assert_eq!(pair.mate1.qualities, "II");
        let mate2 = pair.mate2.as_ref().unwrap();
        assert_eq!(mate2.name.as_bytes(), b"0");
        assert_eq!(mate2.sequence, "GT");
        assert_eq!(mate2.qualities, "JJ");
    }

    #[test]
    fn command_line_mates12_pair_mode_doubles_the_constructor_skip_cursor() {
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "--12",
            "AAAA,CCCC,GGGG,TTTT,ACAC,CACA",
            "-c",
            "-s",
            "1",
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs.len(), 2);
        assert_eq!(normalized.pairs[0].mate1.sequence, "GGGG");
        assert_eq!(normalized.pairs[0].mate2.as_ref().unwrap().sequence, "TTTT");
        assert_eq!(normalized.pairs[0].rdid, 0);
        assert_eq!(normalized.pairs[1].mate1.sequence, "ACAC");
        assert_eq!(normalized.pairs[1].mate2.as_ref().unwrap().sequence, "CACA");
        assert_eq!(normalized.pairs[1].rdid, 1);
    }

    #[test]
    fn final_pattern_format_controls_how_mates12_values_are_dispatched() {
        let dir = temp_dir();
        let reads = dir.join("reads.tab5");
        fs::write(&reads, "tabbed\tACGT\tIIII\n").unwrap();

        let vector =
            parse_align_args(["hisat2-rs", "-x", "idx", "--12", "AAAA,CCCC", "-c"]).unwrap();
        assert_eq!(
            vector.pattern_source.format,
            PatternSourceFormat::CommandLine
        );
        assert_eq!(
            normalize_inputs(&vector).unwrap().pairs[0].mate1.sequence,
            "AAAA"
        );

        let tabbed = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-c",
            "--12",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        assert_eq!(tabbed.pattern_source.format, PatternSourceFormat::TabMate5);
        let normalized = normalize_inputs(&tabbed).unwrap();
        assert_eq!(normalized.pairs.len(), 1);
        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"tabbed");
        assert!(normalized.pairs[0].mate2.is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mates12_selection_occurs_after_discarded_dual_sources_are_constructed() {
        let dir = temp_dir();
        let reads = dir.join("reads.tab5");
        fs::write(&reads, "active\tACGT\tIIII\n").unwrap();
        let missing_left = dir.join("missing-left.tab5");
        let missing_right = dir.join("missing-right.tab5");

        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            missing_left.to_str().unwrap(),
            "-2",
            missing_right.to_str().unwrap(),
            "--tab5",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        assert!(matches!(
            PreparedInput::open(&options),
            Err(InputError::NoValidReadFiles)
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn unsupported_mates12_formats_use_exact_cpp_pattern_source_names() {
        assert_eq!(
            cpp_unsupported_read_pair_message(PatternSourceFormat::Fasta),
            "In FastaPatternSource.readPair()"
        );
        assert_eq!(
            cpp_unsupported_read_pair_message(PatternSourceFormat::Fastq),
            "In FastqPatternSource.readPair()"
        );
        assert_eq!(
            cpp_unsupported_read_pair_message(PatternSourceFormat::Raw),
            "In RawPatternSource.readPair()"
        );
        assert_eq!(
            cpp_unsupported_read_pair_message(PatternSourceFormat::Qseq),
            "In QseqPatternSource.readPair()"
        );
    }

    #[test]
    fn mixed_sources_keep_local_rdid_but_get_source_and_occurrence_identity() {
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-c",
            "-1",
            "AAAA",
            "-2",
            "CCCC",
            "-U",
            "GGGG",
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs.len(), 2);
        let paired = &normalized.pairs[0];
        assert_eq!(
            (paired.occurrence_key, paired.source_id, paired.rdid),
            (OccurrenceKey(0), PatternSourceId(0), 0)
        );
        assert!(paired.mate2.is_some());
        let unpaired = &normalized.pairs[1];
        assert_eq!(
            (unpaired.occurrence_key, unpaired.source_id, unpaired.rdid),
            (OccurrenceKey(1), PatternSourceId(1), 0)
        );
        assert!(unpaired.mate2.is_none());
    }

    #[test]
    fn file_parallel_controls_concrete_source_identity_and_local_rdid_reset() {
        let dir = temp_dir();
        let reads_a = dir.join("a.fq");
        let reads_b = dir.join("b.fq");
        fs::write(&reads_a, "@a\nAAAA\n+\nIIII\n").unwrap();
        fs::write(&reads_b, "@b\nCCCC\n+\nIIII\n").unwrap();
        let list = format!("{},{}", reads_a.display(), reads_b.display());

        let aggregate = parse_align_args(["hisat2-rs", "-x", "idx", "-U", &list]).unwrap();
        let aggregate = normalize_inputs(&aggregate).unwrap();
        assert_eq!(
            aggregate
                .pairs
                .iter()
                .map(|pair| (pair.occurrence_key, pair.source_id, pair.rdid))
                .collect::<Vec<_>>(),
            vec![
                (OccurrenceKey(0), PatternSourceId(0), 0),
                (OccurrenceKey(1), PatternSourceId(0), 1),
            ]
        );

        let parallel =
            parse_align_args(["hisat2-rs", "-x", "idx", "--filepar", "-U", &list]).unwrap();
        let parallel = normalize_inputs(&parallel).unwrap();
        assert_eq!(
            parallel
                .pairs
                .iter()
                .map(|pair| (pair.occurrence_key, pair.source_id, pair.rdid))
                .collect::<Vec<_>>(),
            vec![
                (OccurrenceKey(0), PatternSourceId(0), 0),
                (OccurrenceKey(1), PatternSourceId(1), 0),
            ]
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tabbed_pair_accepts_eof_and_integer_qualities_can_span_gets_calls() {
        let dir = temp_dir();
        let eof = dir.join("eof.tab5");
        fs::write(&eof, "pair\tACGT\tIIIIEXTRA\tTGCA\tJJJJTAIL").unwrap();
        let eof_options =
            parse_align_args(["hisat2-rs", "-x", "idx", "--tab5", eof.to_str().unwrap()]).unwrap();
        let eof_pair = normalize_inputs(&eof_options).unwrap().pairs.remove(0);
        assert_eq!(eof_pair.mate1.qualities, "IIII");
        assert_eq!(eof_pair.mate2.unwrap().qualities, "JJJJ");

        let integer = dir.join("integer-multiline.tab5");
        fs::write(&integer, "multi\tACGT\t10 10\n20 20").unwrap();
        let integer_options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "--tab5",
            integer.to_str().unwrap(),
            "--int-quals",
        ])
        .unwrap();
        let integer_pair = normalize_inputs(&integer_options).unwrap().pairs.remove(0);
        assert_eq!(integer_pair.mate1.sequence, "ACGT");
        assert_eq!(integer_pair.mate1.qualities, "++55");
        assert!(integer_pair.mate2.is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tabbed_single_truncated_first_file_advances_to_valid_second_file() {
        let dir = temp_dir();
        let valid = dir.join("valid.tab5");
        fs::write(&valid, "valid\tACGT\tIIII\n").unwrap();
        let pattern_source = PatternSourceCliOptions {
            format: PatternSourceFormat::TabMate5,
            ..PatternSourceCliOptions::default()
        };

        for (case, truncated) in [
            ("name", b"truncated".as_slice()),
            ("sequence", b"truncated\tACGT".as_slice()),
            ("quality", b"truncated\tACGT\tIII".as_slice()),
        ] {
            let first = dir.join(format!("truncated-{case}.tab5"));
            fs::write(&first, truncated).unwrap();
            let mut source = PreparedReadSource::open(
                vec![
                    first.to_str().unwrap().to_owned(),
                    valid.to_str().unwrap().to_owned(),
                ],
                pattern_source,
            )
            .unwrap();

            let read = source.next_read(0, 0).unwrap().unwrap();
            assert_eq!(read.name.as_bytes(), b"valid", "truncation case: {case}");
            assert_eq!(read.sequence, "ACGT", "truncation case: {case}");
            assert_eq!(read.qualities, "IIII", "truncation case: {case}");
            assert!(source.next_read(0, 1).unwrap().is_none());
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tabbed_mates12_truncated_first_file_advances_to_valid_second_file() {
        let dir = temp_dir();
        let truncated = dir.join("truncated.tab5");
        let valid = dir.join("valid.tab5");
        fs::write(&truncated, "discarded\tACGT\tIIII\tTGCA\tJJJ").unwrap();
        fs::write(&valid, "valid\tAAAA\tIIII\tCCCC\tJJJJ\n").unwrap();
        let list = format!("{},{}", truncated.display(), valid.display());
        let options = parse_align_args(["hisat2-rs", "-x", "idx", "--tab5", &list]).unwrap();

        let normalized = normalize_inputs(&options).unwrap();
        assert_eq!(normalized.pairs.len(), 1);
        let pair = &normalized.pairs[0];
        assert_eq!(pair.rdid, 0);
        assert_eq!(pair.mate1.name.as_bytes(), b"valid");
        assert_eq!(pair.mate1.sequence, "AAAA");
        let mate2 = pair.mate2.as_ref().unwrap();
        assert_eq!(mate2.name.as_bytes(), b"valid");
        assert_eq!(mate2.sequence, "CCCC");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tabbed_short_or_space_delimited_qualities_remain_fatal() {
        let dir = temp_dir();
        let valid = dir.join("valid.tab5");
        fs::write(&valid, "valid\tACGT\tIIII\n").unwrap();
        let pattern_source = PatternSourceCliOptions {
            format: PatternSourceFormat::TabMate5,
            ..PatternSourceCliOptions::default()
        };

        for (case, malformed, expected) in [
            (
                "too-few",
                b"bad\tACGT\tIII\n".as_slice(),
                "Read bad has more read characters than quality values.",
            ),
            (
                "space",
                b"bad\tACGT\tII I\n".as_slice(),
                "Encountered one or more spaces while parsing the quality string for read bad.  If this is a FASTQ file with integer (non-ASCII-encoded) qualities, try re-running with the --integer-quals option.",
            ),
        ] {
            let first = dir.join(format!("malformed-{case}.tab5"));
            fs::write(&first, malformed).unwrap();
            let mut source = PreparedReadSource::open(
                vec![
                    first.to_str().unwrap().to_owned(),
                    valid.to_str().unwrap().to_owned(),
                ],
                pattern_source,
            )
            .unwrap();

            let error = source.next_read(0, 0).unwrap_err();
            match error {
                InputError::Format { message, .. } => {
                    assert_eq!(message.as_slice(), expected.as_bytes())
                }
                error => panic!("unexpected error for {case}: {error}"),
            }
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_integer_quality_4093_and_4094_space_boundaries_reach_the_parser() {
        let dir = temp_dir();
        for (spaces, expected) in [(4093, b"!+".as_slice()), (4094, b"!\"".as_slice())] {
            let reads = dir.join(format!("boundary-{spaces}.fq"));
            let mut bytes = b"@boundary\nAA\n+\n".to_vec();
            bytes.extend(std::iter::repeat_n(b' ', spaces));
            bytes.extend_from_slice(b"10\n");
            fs::write(&reads, bytes).unwrap();

            let options = parse_align_args([
                "hisat2-rs",
                "--int-quals",
                "-x",
                "idx",
                "-U",
                reads.to_str().unwrap(),
            ])
            .unwrap();
            let normalized = normalize_inputs(&options).unwrap();
            assert_eq!(normalized.pairs[0].mate1.qualities.as_bytes(), expected);
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn fastq_quality_storage_preserves_non_utf8_integer_bytes() {
        let dir = temp_dir();
        let reads = dir.join("integer-non-utf8.fq");
        fs::write(&reads, b"@integer\nAA\n+\n100 101\n").unwrap();
        let options = parse_align_args([
            "hisat2-rs",
            "--int-quals",
            "--solexa-quals",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();
        assert_eq!(
            normalized.pairs[0].mate1.qualities.as_bytes(),
            &[0x85, 0x86]
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn raw_source_counts_non_letters_for_trim_but_only_appends_letters() {
        let dir = temp_dir();
        let reads = dir.join("reads.raw");
        fs::write(&reads, "  ACX-GT suffix\n").unwrap();
        let options = parse_align_args([
            "hisat2-rs",
            "-r",
            "-5",
            "2",
            "-3",
            "1",
            "-x",
            "idx",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs.len(), 1);
        assert_eq!(normalized.pairs[0].mate1.sequence, "AG");
        assert_eq!(normalized.pairs[0].mate1.qualities, "II");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tab6_uses_the_independent_second_name_at_eof() {
        let dir = temp_dir();
        let reads = dir.join("reads.tab6");
        fs::write(&reads, "left\tACGT\tIIII\tright\tTGCA\tJJJJ").unwrap();
        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "--tab6", reads.to_str().unwrap()])
                .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"left");
        assert_eq!(
            normalized.pairs[0].mate2.as_ref().unwrap().name.as_bytes(),
            b"right"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tabbed_preserves_non_utf8_name_bytes() {
        let dir = temp_dir();
        let reads = dir.join("non-utf8-name.tab5");
        fs::write(&reads, b"tabbed\x80\xff\tACGT\tIIII\n").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "--tab5", reads.to_str().unwrap()])
                .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"tabbed\x80\xff");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn normalizes_gzipped_fastq() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq.gz");
        let file = File::create(&reads).unwrap();
        let mut encoder = GzEncoder::new(file, Compression::default());
        encoder.write_all(b"@gz1\nACGT\n+\nIIII\n").unwrap();
        encoder.finish().unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(detect_read_format(&reads).unwrap(), ReadFormat::Fastq);
        assert_eq!(normalized.pairs.len(), 1);
        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"gz1");
        assert_eq!(normalized.pairs[0].mate1.sequence, "ACGT");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn normalizes_empty_unpaired_input_as_zero_reads() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(&reads, "").unwrap();

        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-U", reads.to_str().unwrap()]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert!(normalized.pairs.is_empty());
        assert!(detect_read_format(&reads).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn normalizes_empty_paired_input_as_zero_reads() {
        let dir = temp_dir();
        let left = dir.join("left.fq");
        let right = dir.join("right.fq");
        fs::write(&left, "").unwrap();
        fs::write(&right, "").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            left.to_str().unwrap(),
            "-2",
            right.to_str().unwrap(),
        ])
        .unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert!(normalized.pairs.is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn normalizes_comma_separated_unpaired_lists() {
        let dir = temp_dir();
        let reads_a = dir.join("a.fq");
        let reads_b = dir.join("b.fq");
        fs::write(&reads_a, "@a\nAAAA\n+\nIIII\n").unwrap();
        fs::write(&reads_b, "@b\nCCCC\n+\nIIII\n").unwrap();

        let list = format!("{},{}", reads_a.display(), reads_b.display());
        let options = parse_align_args(["hisat2-rs", "-x", "idx", "-U", &list]).unwrap();
        let normalized = normalize_inputs(&options).unwrap();

        assert_eq!(normalized.pairs.len(), 2);
        assert_eq!(normalized.pairs[0].mate1.name.as_bytes(), b"a");
        assert_eq!(normalized.pairs[1].mate1.name.as_bytes(), b"b");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn streams_unpaired_files_lazily_with_continuous_ids() {
        let dir = temp_dir();
        let reads_a = dir.join("a.fq");
        let reads_b = dir.join("b.fq");
        fs::write(&reads_a, "@a\nAAAA\n+\nIIII\n").unwrap();

        let list = format!("{},{}", reads_a.display(), reads_b.display());
        let options = parse_align_args(["hisat2-rs", "-x", "idx", "-U", &list]).unwrap();
        let mut prepared = PreparedInput::open(&options).unwrap();

        let first = prepared.next_pair().unwrap().unwrap();
        assert_eq!((first.rdid, first.endid), (0, 0));
        assert_eq!(first.mate1.name.as_bytes(), b"a");
        assert_eq!(first.mate1.source, reads_a);

        fs::write(&reads_b, "@b\nCCCC\n+\nIIII\n").unwrap();

        let second = prepared.next_pair().unwrap().unwrap();
        assert_eq!((second.rdid, second.endid), (1, 1));
        assert_eq!(second.mate1.name.as_bytes(), b"b");
        assert_eq!(second.mate1.source, reads_b);
        assert!(prepared.next_pair().unwrap().is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn streams_paired_files_lazily_in_lockstep_with_continuous_ids() {
        let dir = temp_dir();
        let left_a = dir.join("left-a.fq");
        let left_b = dir.join("left-b.fq");
        let right_a = dir.join("right-a.fq");
        let right_b = dir.join("right-b.fq");
        fs::write(&left_a, "@left-a\nAAAA\n+\nIIII\n").unwrap();
        fs::write(&right_a, "@right-a\nTTTT\n+\nIIII\n").unwrap();

        let left_list = format!("{},{}", left_a.display(), left_b.display());
        let right_list = format!("{},{}", right_a.display(), right_b.display());
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            &left_list,
            "-2",
            &right_list,
        ])
        .unwrap();
        let mut prepared = PreparedInput::open(&options).unwrap();

        let first = prepared.next_pair().unwrap().unwrap();
        assert_eq!((first.rdid, first.endid), (0, 0));
        assert_eq!(first.mate1.name.as_bytes(), b"left-a");
        assert_eq!(first.mate1.mate, 1);
        assert_eq!(first.mate2.as_ref().unwrap().name.as_bytes(), b"right-a");
        assert_eq!(first.mate2.as_ref().unwrap().mate, 2);

        fs::write(&left_b, "@left-b\nCCCC\n+\nIIII\n").unwrap();
        fs::write(&right_b, "@right-b\nGGGG\n+\nIIII\n").unwrap();

        let second = prepared.next_pair().unwrap().unwrap();
        assert_eq!((second.rdid, second.endid), (1, 1));
        assert_eq!(second.mate1.name.as_bytes(), b"left-b");
        assert_eq!(second.mate1.source, left_b);
        assert_eq!(second.mate2.as_ref().unwrap().name.as_bytes(), b"right-b");
        assert_eq!(second.mate2.as_ref().unwrap().source, right_b);
        assert!(prepared.next_pair().unwrap().is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn streaming_and_normalize_preserve_upto_lookahead() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(
            &reads,
            "@r0\nAAAA\n+\nIIII\n@r1\nCCCC\n+\nIIII\n@r2\nGGGG\n+\nIIII\n",
        )
        .unwrap();
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-u",
            "1",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();

        let mut prepared = PreparedInput::open(&options).unwrap();
        assert_eq!(prepared.next_pair().unwrap().unwrap().rdid, 0);
        assert_eq!(prepared.next_pair().unwrap().unwrap().rdid, 1);
        assert!(prepared.next_pair().unwrap().is_none());

        let normalized = normalize_inputs(&options).unwrap();
        assert_eq!(
            normalized
                .pairs
                .iter()
                .map(|pair| pair.rdid)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn skip_and_upto_preserve_global_qupto_lookahead() {
        let dir = temp_dir();
        let reads = dir.join("reads.fq");
        fs::write(
            &reads,
            "@r0\nAAAA\n+\nIIII\n@r1\nCCCC\n+\nIIII\n@r2\nGGGG\n+\nIIII\n@r3\nTTTT\n+\nIIII\n@r4\nACGT\n+\nIIII\n",
        )
        .unwrap();
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-s",
            "2",
            "-u",
            "1",
            "-U",
            reads.to_str().unwrap(),
        ])
        .unwrap();

        let mut prepared = PreparedInput::open(&options).unwrap();
        assert_eq!(prepared.next_pair().unwrap().unwrap().rdid, 0);
        assert_eq!(prepared.next_pair().unwrap().unwrap().rdid, 1);
        assert_eq!(prepared.next_pair().unwrap().unwrap().rdid, 2);
        assert_eq!(prepared.next_pair().unwrap().unwrap().rdid, 3);
        assert!(prepared.next_pair().unwrap().is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_paired_files_with_different_read_counts() {
        let dir = temp_dir();
        let left = dir.join("left.fq");
        let right = dir.join("right.fq");
        fs::write(&left, "@l1\nAAAA\n+\nIIII\n@l2\nCCCC\n+\nIIII\n").unwrap();
        fs::write(&right, "@r1\nTTTT\n+\nIIII\n").unwrap();

        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            left.to_str().unwrap(),
            "-2",
            right.to_str().unwrap(),
        ])
        .unwrap();
        let error = normalize_inputs(&options).unwrap_err();

        assert!(matches!(error, InputError::MismatchedPairs { .. }));
        let _ = fs::remove_dir_all(dir);
    }

    fn normalized_read(sequence: &str, qualities: &str) -> NormalizedRead {
        NormalizedRead {
            name: ReadNameBytes::from("read"),
            sequence: sequence.to_string(),
            qualities: qualities.into(),
            source: PathBuf::from("reads.fq"),
            mate: 0,
            filter: '?',
        }
    }

    fn temp_dir() -> PathBuf {
        // The clock alone repeats between parallel tests where it ticks in microseconds.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "hisat2_rs_input_test_{}_{}_{}",
            std::process::id(),
            suffix,
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }
}
