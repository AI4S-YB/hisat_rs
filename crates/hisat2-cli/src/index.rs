use std::error::Error;
use std::fmt;
use std::fs;
#[cfg(unix)]
use std::fs::File;
use std::io::{self, Cursor, Read};
use std::ops::Deref;
use std::ops::Range;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::Arc;

use crate::alt::{
    AltCodecError, DecodedAltDb, Endian as WordEndian, IndexWord, RuntimeAltDb, RuntimeAltError,
    RuntimeAltLoadPolicy, build_runtime_alt_db as convert_runtime_alt_db, decode_alt_db_prefix,
};
use crate::genome_hit::{GenomeIndex, GenomeReference};
use crate::repeat::{
    DecodedRepeatSection, RepeatError, decode_repeat_section_with_word, read_repeat_lens_with_word,
    select_repeat_groups,
};
use crate::repeat_kmer::{RB_KmerTable, RepeatKmerError};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct IndexIoOptions {
    pub memory_map: bool,
    pub memory_map_sweep: bool,
    pub large_index: Option<bool>,
    pub shared_memory: bool,
    pub load_names: bool,
}

impl Default for IndexIoOptions {
    fn default() -> Self {
        Self {
            memory_map: false,
            memory_map_sweep: false,
            large_index: None,
            shared_memory: false,
            load_names: true,
        }
    }
}

#[cfg(unix)]
#[derive(Debug)]
struct MappedFileInner {
    path: PathBuf,
    address: *mut core::ffi::c_void,
    len: usize,
    _file: File,
}

// A read-only MAP_SHARED mapping can be read concurrently for the complete
// search lifetime. The file descriptor is deliberately retained as C++ does.
#[cfg(unix)]
unsafe impl Send for MappedFileInner {}
#[cfg(unix)]
unsafe impl Sync for MappedFileInner {}

#[cfg(unix)]
impl Drop for MappedFileInner {
    fn drop(&mut self) {
        if self.len != 0 {
            unsafe { libc_munmap(self.address, self.len) };
        }
    }
}

#[cfg(unix)]
#[derive(Clone)]
struct MappedFile(Arc<MappedFileInner>);

#[cfg(unix)]
impl fmt::Debug for MappedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedFile")
            .field("path", &self.0.path)
            .field("len", &self.0.len)
            .finish()
    }
}

#[cfg(unix)]
impl PartialEq for MappedFile {
    fn eq(&self, other: &Self) -> bool {
        self.0.path == other.0.path && self.as_ref() == other.as_ref()
    }
}

#[cfg(unix)]
impl Eq for MappedFile {}

#[cfg(unix)]
impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        if self.0.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.0.address.cast::<u8>(), self.0.len) }
    }
}

#[cfg(not(unix))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct MappedFile;

#[cfg(not(unix))]
impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        &[]
    }
}

#[cfg(unix)]
unsafe extern "C" {
    #[link_name = "mmap"]
    fn c_mmap(
        address: *mut core::ffi::c_void,
        length: usize,
        protection: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut core::ffi::c_void;
    #[link_name = "munmap"]
    fn c_munmap(address: *mut core::ffi::c_void, length: usize) -> i32;
}

#[cfg(unix)]
unsafe fn libc_munmap(address: *mut core::ffi::c_void, length: usize) {
    unsafe {
        c_munmap(address, length);
    }
}

#[cfg(unix)]
fn map_shared(path: &Path, sweep: bool) -> Result<MappedFile, IndexError> {
    let file = File::open(path).map_err(|source| IndexError::MemoryMapOpen {
        path: path.to_path_buf(),
        source,
    })?;
    let len = file
        .metadata()
        .map_err(|source| IndexError::MemoryMapStat {
            path: path.to_path_buf(),
            source,
        })?
        .len() as usize;
    if len == 0 {
        return Err(IndexError::MemoryMap {
            path: path.to_path_buf(),
            source: io::Error::from_raw_os_error(22),
        });
    }
    let address = unsafe { c_mmap(std::ptr::null_mut(), len, 1, 1, file.as_raw_fd(), 0) };
    if address as isize == -1 {
        return Err(IndexError::MemoryMap {
            path: path.to_path_buf(),
            source: io::Error::last_os_error(),
        });
    }
    let mapped = MappedFile(Arc::new(MappedFileInner {
        path: path.to_path_buf(),
        address,
        len,
        _file: file,
    }));
    if sweep {
        let mut checksum = 0i32;
        for byte in mapped.as_ref().iter().step_by(1024) {
            checksum = checksum.wrapping_add(i32::from(*byte as i8));
        }
        std::hint::black_box(checksum);
    }
    Ok(mapped)
}

#[cfg(not(unix))]
fn map_shared(path: &Path, _sweep: bool) -> Result<MappedFile, IndexError> {
    Err(IndexError::MemoryMap {
        path: path.to_path_buf(),
        source: io::Error::new(
            io::ErrorKind::Unsupported,
            "memory-mapped indexes require a Unix target",
        ),
    })
}

#[cfg(unix)]
const SHMEM_INITIALIZING: u32 = 0xafba4242;
#[cfg(unix)]
const SHMEM_READY: u32 = 0xffaa6161;
#[cfg(unix)]
const SHMEM_MAGIC: u32 = 0x4853_5232;
#[cfg(unix)]
const SHMEM_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);
#[cfg(unix)]
const SHMEM_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

#[cfg(unix)]
#[repr(C)]
struct SysvSharedHeader {
    state: std::sync::atomic::AtomicU32,
    magic: u32,
    creator_pid: libc::pid_t,
    reserved: u32,
    key_fingerprint: u64,
    payload_fingerprint: u64,
}

#[cfg(unix)]
#[derive(Debug)]
struct SysvSharedInner {
    address: *mut core::ffi::c_void,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for SysvSharedInner {}
#[cfg(unix)]
unsafe impl Sync for SysvSharedInner {}

#[cfg(unix)]
impl Drop for SysvSharedInner {
    fn drop(&mut self) {
        unsafe {
            libc::shmdt(self.address);
        }
    }
}

#[cfg(unix)]
struct SysvAttachment {
    address: Option<*mut core::ffi::c_void>,
}

#[cfg(unix)]
impl SysvAttachment {
    fn release(mut self) -> *mut core::ffi::c_void {
        let address = self.address.take().expect("attached SysV address");
        address
    }
}

#[cfg(unix)]
impl Drop for SysvAttachment {
    fn drop(&mut self) {
        if let Some(address) = self.address {
            unsafe {
                libc::shmdt(address);
            }
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Debug)]
struct SysvSharedFile(Arc<SysvSharedInner>);

#[cfg(unix)]
impl AsRef<[u8]> for SysvSharedFile {
    fn as_ref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.0.address.cast(), self.0.len) }
    }
}

#[cfg(unix)]
impl PartialEq for SysvSharedFile {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

#[cfg(unix)]
impl Eq for SysvSharedFile {}

#[cfg(all(unix, test))]
type SysvSharedRetention = Vec<Option<SysvSharedFile>>;
#[cfg(all(unix, not(test)))]
type SysvSharedRetention = ();

#[cfg(unix)]
fn cxx_hash_string(value: &[u8]) -> i32 {
    let mut result = 0i32;
    let mut a = 63689i32;
    let b = 378551i32;
    for &byte in value {
        result = result.wrapping_mul(a).wrapping_add(i32::from(byte));
        a = a.wrapping_mul(b);
        if a == 0 {
            a = a.wrapping_add(b);
        }
    }
    result
}

#[cfg(unix)]
fn shared_fingerprint(value: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in value {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(unix)]
fn align_up(value: usize, alignment: usize) -> Option<usize> {
    value
        .checked_add(alignment.checked_sub(1)?)
        .map(|end| end & !(alignment - 1))
}

#[cfg(unix)]
fn process_is_alive(pid: libc::pid_t) -> bool {
    if pid <= 0 {
        return false;
    }
    let result = unsafe { libc::kill(pid, 0) };
    result == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(unix)]
fn remove_sysv_segment(id: libc::c_int, memory_name: &str) -> Result<(), IndexError> {
    if unsafe { libc::shmctl(id, libc::IPC_RMID, std::ptr::null_mut()) } < 0 {
        return Err(IndexError::SharedMemory {
            name: memory_name.to_owned(),
            source: io::Error::last_os_error(),
        });
    }
    Ok(())
}

#[cfg(unix)]
fn sysv_share_payload(
    key_name: &[u8],
    payload: &[u8],
    memory_name: &str,
) -> Result<SysvSharedFile, IndexError> {
    let len = payload.len();
    let header_offset =
        align_up(len, std::mem::align_of::<SysvSharedHeader>()).ok_or_else(|| {
            IndexError::SharedMemory {
                name: memory_name.to_owned(),
                source: io::Error::from_raw_os_error(libc::EINVAL),
            }
        })?;
    let segment_len = header_offset
        .checked_add(std::mem::size_of::<SysvSharedHeader>())
        .ok_or_else(|| IndexError::SharedMemory {
            name: memory_name.to_owned(),
            source: io::Error::from_raw_os_error(libc::EINVAL),
        })?;
    let key = cxx_hash_string(key_name) as libc::key_t;
    let key_fingerprint = shared_fingerprint(key_name);
    let payload_fingerprint = shared_fingerprint(payload);
    'segment: loop {
        let mut leader = true;
        let mut id =
            unsafe { libc::shmget(key, segment_len, libc::IPC_CREAT | libc::IPC_EXCL | 0o600) };
        if id < 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST) {
            leader = false;
            id = unsafe { libc::shmget(key, 0, 0) };
        }
        if id < 0 {
            let source = io::Error::last_os_error();
            if !leader && source.raw_os_error() == Some(libc::ENOENT) {
                continue;
            }
            match source.raw_os_error() {
                Some(libc::ENOMEM) => {
                    eprintln!("Out of memory allocating shared area {memory_name}")
                }
                Some(libc::EACCES) => eprintln!("EACCES"),
                Some(libc::EEXIST) => eprintln!("EEXIST"),
                Some(libc::ENOENT) => eprintln!("ENOENT"),
                Some(libc::ENOSPC) => eprintln!("ENOSPC"),
                Some(errno) => eprintln!("shmget returned {id} for and errno is {errno}"),
                None => eprintln!("shmget returned {id} for and errno is 0"),
            }
            return Err(IndexError::SharedMemory {
                name: memory_name.to_owned(),
                source,
            });
        }

        let address = unsafe { libc::shmat(id, std::ptr::null(), 0) };
        if address as isize == -1 {
            eprintln!("Failed to attach {memory_name} to shared memory with shmat().");
            return Err(IndexError::SharedMemoryAttach {
                name: memory_name.to_owned(),
                source: io::Error::last_os_error(),
            });
        }
        let attachment = SysvAttachment {
            address: Some(address),
        };
        if address.is_null() {
            eprintln!("{memory_name} pointer returned by shmat() was NULL.");
            return Err(IndexError::SharedMemoryAttach {
                name: memory_name.to_owned(),
                source: io::Error::from_raw_os_error(libc::EFAULT),
            });
        }
        let mut status = std::mem::MaybeUninit::<libc::shmid_ds>::zeroed();
        let ret = unsafe { libc::shmctl(id, libc::IPC_STAT, status.as_mut_ptr()) };
        if ret < 0 {
            let source = io::Error::last_os_error();
            let errno = source.raw_os_error().unwrap_or(0);
            eprintln!("shmctl returned {ret} for IPC_STAT and errno is {errno}");
            return Err(IndexError::SharedMemory {
                name: memory_name.to_owned(),
                source,
            });
        }
        let status = unsafe { status.assume_init() };
        // Darwin's libc packs this struct. Copy its fields before formatting.
        let actual_segment_len = status.shm_segsz;
        let actual_mode = status.shm_perm.mode;
        if actual_segment_len != segment_len || actual_mode & 0o077 != 0 {
            eprintln!(
                "Warning: shared-memory chunk is stale or has unsafe permissions (size {}, mode {:o}); replacing it",
                actual_segment_len,
                actual_mode & 0o777
            );
            remove_sysv_segment(id, memory_name)?;
            continue;
        }

        let header = unsafe {
            &*address
                .cast::<u8>()
                .add(header_offset)
                .cast::<SysvSharedHeader>()
        };
        if leader {
            unsafe {
                std::ptr::write(
                    address
                        .cast::<u8>()
                        .add(header_offset)
                        .cast::<SysvSharedHeader>(),
                    SysvSharedHeader {
                        state: std::sync::atomic::AtomicU32::new(SHMEM_INITIALIZING),
                        magic: SHMEM_MAGIC,
                        creator_pid: libc::getpid(),
                        reserved: 0,
                        key_fingerprint,
                        payload_fingerprint,
                    },
                );
                std::ptr::copy_nonoverlapping(payload.as_ptr(), address.cast(), len);
            }
            header
                .state
                .store(SHMEM_READY, std::sync::atomic::Ordering::Release);
        } else {
            let started = std::time::Instant::now();
            loop {
                let state = header.state.load(std::sync::atomic::Ordering::Acquire);
                if state == SHMEM_READY {
                    if header.magic != SHMEM_MAGIC
                        || header.key_fingerprint != key_fingerprint
                        || header.payload_fingerprint != payload_fingerprint
                    {
                        remove_sysv_segment(id, memory_name)?;
                        continue 'segment;
                    }
                    break;
                }
                let creator_pid = if header.magic == SHMEM_MAGIC {
                    header.creator_pid
                } else {
                    status.shm_cpid
                };
                if !process_is_alive(creator_pid) {
                    remove_sysv_segment(id, memory_name)?;
                    continue 'segment;
                }
                if started.elapsed() >= SHMEM_WAIT_LIMIT {
                    return Err(IndexError::SharedMemory {
                        name: memory_name.to_owned(),
                        source: io::Error::from_raw_os_error(libc::ETIMEDOUT),
                    });
                }
                std::thread::sleep(SHMEM_POLL_INTERVAL);
            }
        }
        return Ok(SysvSharedFile(Arc::new(SysvSharedInner {
            address: attachment.release(),
            len,
        })));
    }
}

#[cfg(unix)]
fn shared_key_name(path: &Path, suffix: &[u8]) -> Vec<u8> {
    let mut name = path.as_os_str().as_encoded_bytes().to_vec();
    name.extend_from_slice(suffix);
    name
}

#[cfg(unix)]
fn index_words_native<I: IndexWord>(words: impl IntoIterator<Item = I>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for word in words {
        let native = word.into_u64().to_ne_bytes();
        bytes.extend_from_slice(&native[..I::WIDTH]);
    }
    bytes
}

#[cfg(unix)]
fn share_gfm_components<I: IndexWord>(
    index: &mut IndexInfo<I>,
    primary_path: &Path,
    secondary_path: &Path,
    reference_path: Option<&Path>,
) -> Result<SysvSharedRetention, IndexError> {
    #[cfg(test)]
    let mut segments = Vec::new();
    if let Some(ftab) = &mut index.ftab {
        let shared_gbwt = sysv_share_payload(
            &shared_key_name(primary_path, b"[ebwt]"),
            &ftab.gbwt,
            "gfm[]",
        )?;
        #[cfg(not(test))]
        {
            ftab.runtime_gbwt = Some(shared_gbwt);
        }
        #[cfg(test)]
        segments.push(Some(shared_gbwt));
        let offs = index_words_native(ftab.offs.iter().copied());
        let shared_offs =
            sysv_share_payload(&shared_key_name(secondary_path, b"[offs]"), &offs, "offs")?;
        #[cfg(not(test))]
        {
            ftab.runtime_offs = Some(shared_offs);
        }
        #[cfg(test)]
        segments.push(Some(shared_offs));
    }
    // Pinned C++ constructs every LocalGFM with an empty base, so its SysV
    // names are not unique per local index. Keep each local on owned storage.
    if let (Some(path), Some(reference)) = (reference_path, &mut index.reference) {
        let shared =
            sysv_share_payload(&shared_key_name(path, b"[ref]"), &reference.buffer, "ref")?;
        #[cfg(not(test))]
        {
            reference.runtime_buffer = Some(shared);
        }
        #[cfg(test)]
        segments.push(Some(shared));
    }
    #[cfg(test)]
    {
        Ok(segments)
    }
    #[cfg(not(test))]
    {
        Ok(())
    }
}

#[cfg(unix)]
fn share_repeat_components<I: IndexWord>(
    _groups: &mut [LoadedRepeatFmGroup<I>],
    reference: &mut ReferenceInfo<I>,
    reference_path: &Path,
) -> Result<SysvSharedRetention, IndexError> {
    // Pinned C++ constructs every LocalRFM with an empty base, so repeat
    // groups have no authority-backed unique SysV identity. Keep their GFM
    // and offs payloads owned, as for LocalGFM, and share only the reference.
    let shared = sysv_share_payload(
        &shared_key_name(reference_path, b"[ref]"),
        &reference.buffer,
        "ref",
    )?;
    #[cfg(not(test))]
    {
        reference.runtime_buffer = Some(shared);
        Ok(())
    }
    #[cfg(test)]
    {
        Ok(vec![Some(shared)])
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum IndexFormat {
    Small,
    Large,
}

impl IndexFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Small => "ht2",
            Self::Large => "ht2l",
        }
    }

    pub const fn index_width(self) -> usize {
        match self {
            Self::Small => std::mem::size_of::<u32>(),
            Self::Large => std::mem::size_of::<u64>(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexFileFamily {
    pub basename: PathBuf,
    pub format: IndexFormat,
    pub core_files: [PathBuf; 6],
    pub alt_files: Option<[PathBuf; 2]>,
}

impl IndexFileFamily {
    pub fn primary_path(&self) -> &Path {
        &self.core_files[0]
    }
}

/// The serialized `GFM::readIntoMemory(..., justHeader=true)` boundary.
///
/// Every `I` field is a C++ `index_t`: `u32` for `.ht2`, `u64` for `.ht2l`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmHeader<I: IndexWord> {
    pub endian: WordEndian,
    pub version: u32,
    pub len: I,
    pub gbwt_len: I,
    pub num_nodes: I,
    pub line_rate: i32,
    pub lines_per_side: i32,
    pub off_rate: i32,
    pub ftab_chars: i32,
    pub eftab_len: I,
    pub flags: i32,
    pub n_pat: I,
    pub plen: Vec<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredGfmHeader<I: IndexWord> {
    pub family: IndexFileFamily,
    pub header: GfmHeader<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedGfmHeader {
    Small(DiscoveredGfmHeader<u32>),
    Large(DiscoveredGfmHeader<u64>),
}

impl TypedGfmHeader {
    pub fn family(&self) -> &IndexFileFamily {
        match self {
            Self::Small(discovered) => &discovered.family,
            Self::Large(discovered) => &discovered.family,
        }
    }
}

/// The fully decoded global GFM `.1`/`.2` pair.
///
/// Every integral field serialized as C++ `index_t` retains that exact width:
/// `u32` for `.ht2` and `u64` for `.ht2l`. The GBWT byte image remains in its
/// serialized byte order; [`GfmHeader::endian`] records how words embedded in
/// each side are encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmGlobalIndex<I: IndexWord> {
    pub header: GfmHeader<I>,
    pub n_frag: I,
    pub rstarts: Vec<[I; 3]>,
    pub gbwt: Vec<u8>,
    pub zoffs: Vec<I>,
    pub fchr: [I; 5],
    pub ftab: Vec<I>,
    pub eftab: Vec<I>,
    pub refnames: Vec<String>,
    pub offs: Vec<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredGfmGlobalIndex<I: IndexWord> {
    pub family: IndexFileFamily,
    pub index: GfmGlobalIndex<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedGfmGlobalIndex {
    Small(DiscoveredGfmGlobalIndex<u32>),
    Large(DiscoveredGfmGlobalIndex<u64>),
}

impl TypedGfmGlobalIndex {
    pub fn family(&self) -> &IndexFileFamily {
        match self {
            Self::Small(discovered) => &discovered.family,
            Self::Large(discovered) => &discovered.family,
        }
    }
}

/// The serialized `.3` reference-record payload and packed `.4` bases.
///
/// C++ writes every count, offset, and length here as `TIndexOffU`: `u32`
/// for `.ht2` and `u64` for `.ht2l`. The one-byte `first` flag and packed
/// two-bit reference bytes do not change width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmReferenceRecord<I: IndexWord> {
    pub off: I,
    pub len: I,
    pub first: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmReferenceIndex<I: IndexWord> {
    pub endian: WordEndian,
    pub record_count: I,
    pub records: Vec<GfmReferenceRecord<I>>,
    pub packed: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredGfmReferenceIndex<I: IndexWord> {
    pub family: IndexFileFamily,
    pub reference: GfmReferenceIndex<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedGfmReferenceIndex {
    Small(DiscoveredGfmReferenceIndex<u32>),
    Large(DiscoveredGfmReferenceIndex<u64>),
}

impl TypedGfmReferenceIndex {
    pub fn family(&self) -> &IndexFileFamily {
        match self {
            Self::Small(discovered) => &discovered.family,
            Self::Large(discovered) => &discovered.family,
        }
    }
}

/// The four fixed-width `local_index_t` values at the start of each local GFM.
/// HISAT2 instantiates `local_index_t` as `uint16_t` for both `.ht2` and
/// `.ht2l`; only the surrounding full-index coordinates change width.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GfmLocalHeader {
    pub len: u16,
    pub gbwt_len: u16,
    pub num_nodes: u16,
    pub eftab_len: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmLocalBody {
    pub n_pat: u16,
    pub plen: Vec<u16>,
    pub n_frag: u16,
    pub rstarts: Vec<[u16; 3]>,
    pub gbwt: Vec<u8>,
    pub zoffs: Vec<u16>,
    pub fchr: [u16; 5],
    pub ftab: Vec<u16>,
    pub eftab: Vec<u16>,
    pub offs: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmLocalIndex<I: IndexWord> {
    pub ref_id: I,
    pub local_offset: I,
    pub joined_offset: I,
    pub header: GfmLocalHeader,
    /// `None` is the exact C++ `len <= 0` local-index sentinel.
    pub body: Option<GfmLocalBody>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfmLocalIndexCollection<I: IndexWord> {
    pub endian: WordEndian,
    pub count: I,
    pub line_rate: i32,
    pub lines_per_side: i32,
    pub off_rate: i32,
    pub ftab_chars: i32,
    pub flags: i32,
    pub indexes: Vec<GfmLocalIndex<I>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredGfmLocalIndexes<I: IndexWord> {
    pub family: IndexFileFamily,
    pub local_indexes: GfmLocalIndexCollection<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedGfmLocalIndexes {
    Small(DiscoveredGfmLocalIndexes<u32>),
    Large(DiscoveredGfmLocalIndexes<u64>),
}

impl TypedGfmLocalIndexes {
    pub fn family(&self) -> &IndexFileFamily {
        match self {
            Self::Small(discovered) => &discovered.family,
            Self::Large(discovered) => &discovered.family,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexInfo<I: IndexWord = u32> {
    pub basename: PathBuf,
    pub extension: &'static str,
    pub files: Vec<PathBuf>,
    pub metadata: IndexMetadata<I>,
    pub refnames: Vec<String>,
    pub ftab: Option<IndexFtab<I>>,
    pub reference: Option<ReferenceInfo<I>>,
    pub local_indexes: Option<LocalIndexCollection<I>>,
}

/// A decoded `.7`/`.8` pair plus the exact paths it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedAltIndex<I> {
    pub seven_path: PathBuf,
    pub eight_path: PathBuf,
    pub decoded: DecodedAltDb<I>,
}

impl<I: IndexWord> LoadedAltIndex<I> {
    /// Build runtime ALT data while retaining the decoded raw `.7`/`.8` values.
    pub fn build_runtime_alt_db(
        &self,
        policy: RuntimeAltLoadPolicy,
    ) -> Result<RuntimeAltDb<I>, IndexError> {
        convert_runtime_alt_db(self.decoded.value.clone(), policy).map_err(|source| {
            IndexError::RuntimeAlt {
                seven_path: self.seven_path.clone(),
                eight_path: self.eight_path.clone(),
                source,
            }
        })
    }
}

/// The existing core index data together with its optional serialized ALT section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedIndex<I: IndexWord = u32> {
    pub index: IndexInfo<I>,
    /// `None` means the legacy index has no `.7`/`.8` pair.
    pub alt: Option<LoadedAltIndex<I>>,
    mapped_files: Vec<Option<MappedFile>>,
    #[cfg(all(unix, test))]
    shared_files: Vec<Option<SysvSharedFile>>,
    ebwt_memory: crate::memory_tally::MemoryCharge,
}

/// Core production ownership selected once from the `.ht2`/`.ht2l` family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedLoadedIndex {
    Small(LoadedIndex<u32>),
    Large(LoadedIndex<u64>),
}

impl TypedLoadedIndex {
    pub fn family(&self) -> IndexFormat {
        match self {
            Self::Small(_) => IndexFormat::Small,
            Self::Large(_) => IndexFormat::Large,
        }
    }
}

/// Stage 1-3 production ownership before search/SAM runtime propagation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedProductionIndex {
    Small(ProductionIndex<u32>),
    Large(ProductionIndex<u64>),
}

impl TypedProductionIndex {
    pub fn family(&self) -> IndexFormat {
        match self {
            Self::Small(_) => IndexFormat::Small,
            Self::Large(_) => IndexFormat::Large,
        }
    }
}

/// The repeat-index file family and the decoded metadata stored in `.rep.7`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedRepeatIndex<I: IndexWord = u32> {
    pub basename: PathBuf,
    pub files: Vec<PathBuf>,
    pub alt: LoadedAltIndex<I>,
    pub runtime_alt: RuntimeAltDb<I>,
    pub decoded: DecodedRepeatSection<I>,
    pub kmer_tables: Vec<LoadedRepeatKmerTable<I>>,
    pub rfm: LoadedRepeatFmIndex<I>,
    pub reference: ReferenceInfo<I>,
    mapped_files: Vec<Option<MappedFile>>,
    #[cfg(all(unix, test))]
    shared_files: Vec<Option<SysvSharedFile>>,
}

impl<I: IndexWord> LoadedRepeatIndex<I> {
    pub fn mapped_file_count(&self) -> usize {
        self.mapped_files.iter().flatten().count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedRepeatKmerTable<I: IndexWord = u32> {
    pub source_group: I,
    pub range: Range<usize>,
    pub table: RB_KmerTable<I>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedRepeatFmIndex<I: IndexWord = u32> {
    pub primary_path: PathBuf,
    pub secondary_path: PathBuf,
    pub version: i32,
    /// Compact routing table inherited from the `.rep.7` GFM state.
    pub repeat_lens: Vec<(I, I)>,
    /// Serialized `.rep.1` values, which C++ reads but does not route with.
    pub file_repeat_lens: Vec<(I, I)>,
    /// C++ serializes the per-group primary/secondary end positions as `uint64_t`.
    pub file_positions: Vec<(u64, u64)>,
    pub groups: Vec<LoadedRepeatFmGroup<I>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedRepeatFmGroup<I: IndexWord = u32> {
    pub source_group: I,
    pub repeat_lens: (I, I),
    pub primary_range: Range<usize>,
    pub secondary_range: Range<usize>,
    pub index: IndexInfo<I>,
}

impl<I: IndexWord> Deref for LoadedIndex<I> {
    type Target = IndexInfo<I>;

    fn deref(&self) -> &Self::Target {
        &self.index
    }
}

impl<I: IndexWord> LoadedIndex<I> {
    pub fn into_index(self) -> IndexInfo<I> {
        self.index
    }

    /// Build runtime ALT data when the index has a `.7`/`.8` pair.
    pub fn build_runtime_alt_db(
        &self,
        policy: RuntimeAltLoadPolicy,
    ) -> Result<Option<RuntimeAltDb<I>>, IndexError> {
        self.alt
            .as_ref()
            .map(|alt| alt.build_runtime_alt_db(policy))
            .transpose()
    }

    fn into_production_without_repeat(
        self,
        policy: RuntimeAltLoadPolicy,
    ) -> Result<ProductionIndex<I>, IndexError> {
        let [seven_path, eight_path] = alt_index_paths(&self.index.basename, self.index.extension);
        let Self {
            index,
            alt,
            mapped_files,
            #[cfg(all(unix, test))]
            shared_files,
            ebwt_memory,
        } = self;
        let alt = alt.ok_or(IndexError::MissingAltIndexPair {
            seven_path,
            eight_path,
        })?;
        let runtime_alt = alt.build_runtime_alt_db(policy)?;
        Ok(ProductionIndex {
            index,
            alt,
            runtime_alt,
            repeat: None,
            mapped_files,
            #[cfg(all(unix, test))]
            shared_files,
            ebwt_memory,
            _loader_capability: ProductionIndexLoaderCapability(()),
        })
    }

    fn into_production_with_repeat_options(
        self,
        policy: RuntimeAltLoadPolicy,
        use_repeat_index: bool,
        sorted_read_lens: &[usize],
        io_options: IndexIoOptions,
    ) -> Result<ProductionIndex<I>, IndexError> {
        let mut production = self.into_production_without_repeat(policy)?;
        production.repeat = use_repeat_index
            .then(|| {
                load_repeat_index::<I>(&production.index, policy, sorted_read_lens, io_options)
            })
            .transpose()?
            .flatten();
        Ok(production)
    }
}

/// The strict production index boundary: core index data, retained raw ALT
/// data, and the runtime ALT representation built under the requested policy.
///
/// A `ProductionIndex` can only be created by this module's production loaders;
/// external crates cannot forge one with a struct literal.
///
/// ```compile_fail
/// use hisat2_cli::index::ProductionIndex;
///
/// fn replace_repeat(index: ProductionIndex) -> ProductionIndex {
///     ProductionIndex {
///         repeat: None,
///         ..index
///     }
/// }
/// ```
///
/// Loader-owned fields also remain immutable after construction.
///
/// ```compile_fail
/// use hisat2_cli::index::ProductionIndex;
///
/// fn replace_index(mut production: ProductionIndex) {
///     production.index = production.index().clone();
/// }
/// ```
///
/// ```compile_fail
/// use hisat2_cli::index::ProductionIndex;
///
/// fn replace_alt(mut production: ProductionIndex) {
///     production.alt = production.alt().clone();
/// }
/// ```
///
/// ```compile_fail
/// use hisat2_cli::index::ProductionIndex;
///
/// fn replace_runtime_alt(mut production: ProductionIndex) {
///     production.runtime_alt = production.runtime_alt().clone();
/// }
/// ```
///
/// ```compile_fail
/// use hisat2_cli::index::ProductionIndex;
///
/// fn clear_repeat(mut production: ProductionIndex) {
///     production.repeat = None;
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductionIndex<I: IndexWord = u32> {
    index: IndexInfo<I>,
    alt: LoadedAltIndex<I>,
    runtime_alt: RuntimeAltDb<I>,
    repeat: Option<LoadedRepeatIndex<I>>,
    mapped_files: Vec<Option<MappedFile>>,
    #[cfg(all(unix, test))]
    shared_files: Vec<Option<SysvSharedFile>>,
    ebwt_memory: crate::memory_tally::MemoryCharge,
    _loader_capability: ProductionIndexLoaderCapability,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProductionIndexLoaderCapability(());

impl<I: IndexWord> Deref for ProductionIndex<I> {
    type Target = IndexInfo<I>;

    fn deref(&self) -> &Self::Target {
        &self.index
    }
}

impl<I: IndexWord> ProductionIndex<I> {
    pub const fn index(&self) -> &IndexInfo<I> {
        &self.index
    }

    pub const fn alt(&self) -> &LoadedAltIndex<I> {
        &self.alt
    }

    pub const fn runtime_alt(&self) -> &RuntimeAltDb<I> {
        &self.runtime_alt
    }

    pub const fn repeat(&self) -> Option<&LoadedRepeatIndex<I>> {
        self.repeat.as_ref()
    }

    pub fn mapped_file_count(&self) -> usize {
        self.mapped_files.iter().flatten().count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMetadata<I = u32> {
    pub len: I,
    pub gbwt_len: I,
    pub num_nodes: I,
    pub line_rate: i32,
    pub off_rate: i32,
    pub ftab_chars: i32,
    pub eftab_len: I,
    pub linear_fm: bool,
    pub n_pat: I,
    pub n_frag: I,
}

#[derive(Debug, Clone)]
pub struct IndexFtab<I = u32> {
    pub plen: Vec<I>,
    pub rstarts: Vec<[I; 3]>,
    pub gbwt: Vec<u8>,
    pub zoffs: Vec<I>,
    pub z_gbwt_byte_offs: Vec<I>,
    pub z_gbwt_bp_offs: Vec<i32>,
    pub fchr: [I; 5],
    pub big_endian: bool,
    pub ftab: Vec<I>,
    pub eftab: Vec<I>,
    pub offs: Vec<I>,
    #[cfg(all(unix, not(test)))]
    runtime_gbwt: Option<SysvSharedFile>,
    #[cfg(all(unix, not(test)))]
    runtime_offs: Option<SysvSharedFile>,
}

#[derive(Debug, Clone)]
pub struct ReferenceInfo<I: IndexWord = u32> {
    records: Vec<ReferenceRecord<I>>,
    cumulative_unambiguous_offsets: Vec<I>,
    cumulative_reference_offsets: Vec<I>,
    ref_record_offsets: Vec<usize>,
    ref_offsets: Vec<I>,
    ref_lens: Vec<I>,
    buffer: Vec<u8>,
    #[cfg(all(unix, not(test)))]
    runtime_buffer: Option<SysvSharedFile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ReferenceRecord<I: IndexWord = u32> {
    off: I,
    len: I,
    first: bool,
}

impl<I: PartialEq> PartialEq for IndexFtab<I> {
    fn eq(&self, other: &Self) -> bool {
        self.plen == other.plen
            && self.rstarts == other.rstarts
            && self.gbwt == other.gbwt
            && self.zoffs == other.zoffs
            && self.z_gbwt_byte_offs == other.z_gbwt_byte_offs
            && self.z_gbwt_bp_offs == other.z_gbwt_bp_offs
            && self.fchr == other.fchr
            && self.big_endian == other.big_endian
            && self.ftab == other.ftab
            && self.eftab == other.eftab
            && self.offs == other.offs
    }
}

impl<I: Eq> Eq for IndexFtab<I> {}

impl<I: IndexWord> IndexFtab<I> {
    pub(crate) fn post_read_init(&mut self, metadata: &IndexMetadata<I>) -> Result<(), IndexError> {
        let line_rate = u32::try_from(metadata.line_rate)
            .map_err(|_| format_error(Path::new("<index>"), "negative GFM line rate"))?;
        let side_sz = 1u64
            .checked_shl(line_rate)
            .ok_or_else(|| format_error(Path::new("<index>"), "GFM side size overflow"))?;
        let counter_words = if metadata.linear_fm { 4usize } else { 6usize };
        let counter_bytes = I::WIDTH
            .checked_mul(counter_words)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| format_error(Path::new("<index>"), "GFM counter size overflow"))?;
        let side_gbwt_sz = side_sz
            .checked_sub(counter_bytes)
            .ok_or_else(|| format_error(Path::new("<index>"), "invalid GFM side size"))?;
        let side_gbwt_len = side_gbwt_sz
            .checked_mul(if metadata.linear_fm { 4 } else { 2 })
            .ok_or_else(|| format_error(Path::new("<index>"), "GFM side length overflow"))?;
        if side_gbwt_len == 0 {
            return Err(format_error(
                Path::new("<index>"),
                "GFM side length must be nonzero",
            ));
        }

        let mut z_gbwt_byte_offs = Vec::with_capacity(self.zoffs.len());
        let mut z_gbwt_bp_offs = Vec::with_capacity(self.zoffs.len());
        for &zoff in &self.zoffs {
            let zoff = zoff.into_u64();
            let side_num = zoff / side_gbwt_len;
            let side_char_off = zoff % side_gbwt_len;
            let side_byte_off = side_num
                .checked_mul(side_sz)
                .ok_or_else(|| format_error(Path::new("<index>"), "zoff side offset overflow"))?;
            let byte_off = side_byte_off
                .checked_add(side_char_off >> 2)
                .and_then(I::from_u64)
                .ok_or_else(|| format_error(Path::new("<index>"), "zoff byte offset overflow"))?;
            z_gbwt_byte_offs.push(byte_off);
            z_gbwt_bp_offs.push((side_char_off & 3) as i32);
        }
        self.z_gbwt_byte_offs = z_gbwt_byte_offs;
        self.z_gbwt_bp_offs = z_gbwt_bp_offs;
        Ok(())
    }
}

impl<I: IndexWord> PartialEq for ReferenceInfo<I> {
    fn eq(&self, other: &Self) -> bool {
        self.records == other.records
            && self.cumulative_unambiguous_offsets == other.cumulative_unambiguous_offsets
            && self.cumulative_reference_offsets == other.cumulative_reference_offsets
            && self.ref_record_offsets == other.ref_record_offsets
            && self.ref_offsets == other.ref_offsets
            && self.ref_lens == other.ref_lens
            && self.buffer == other.buffer
    }
}

impl<I: IndexWord> Eq for ReferenceInfo<I> {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalIndexCollection<I: IndexWord = u32> {
    pub count: I,
    pub line_rate: i32,
    pub off_rate: i32,
    pub ftab_chars: i32,
    pub by_ref: Vec<Vec<Option<LocalIndex<I>>>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalIndex<I: IndexWord = u32> {
    pub ref_id: I,
    pub local_offset: I,
    pub joined_offset: I,
    /// Local GFM words are C++ `local_index_t` (`u16`) in both families.
    pub(crate) metadata: IndexMetadata<u16>,
    pub(crate) ftab: Option<IndexFtab<u16>>,
}

impl<I: IndexWord> LocalIndex<I> {
    pub fn metadata(&self) -> &IndexMetadata<u16> {
        &self.metadata
    }

    pub fn ftab(&self) -> Option<&IndexFtab<u16>> {
        self.ftab.as_ref()
    }
}

impl<I> IndexFtab<I> {
    pub(crate) fn runtime_gbwt(&self) -> &[u8] {
        #[cfg(all(unix, not(test)))]
        if let Some(shared) = &self.runtime_gbwt {
            return shared.as_ref();
        }
        &self.gbwt
    }
}

impl<I: Copy> IndexFtab<I> {
    pub(crate) fn runtime_off(&self, index: usize, _word_size: usize) -> Option<I> {
        #[cfg(all(unix, not(test)))]
        if let Some(shared) = &self.runtime_offs {
            let start = index.checked_mul(_word_size)?;
            let end = start.checked_add(_word_size)?;
            let bytes = shared.as_ref().get(start..end)?;
            if _word_size != std::mem::size_of::<I>() {
                return None;
            }
            let mut native = std::mem::MaybeUninit::<I>::uninit();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    native.as_mut_ptr().cast::<u8>(),
                    _word_size,
                );
                return Some(native.assume_init());
            }
        }
        self.offs.get(index).copied()
    }
}

impl<I: IndexWord> IndexInfo<I> {
    /// Load this index's exact `.7`/`.8` pair without applying GFM runtime transforms.
    pub fn load_alt_index(&self) -> Result<Option<LoadedAltIndex<I>>, IndexError> {
        let [seven_path, eight_path] = alt_index_paths(&self.basename, self.extension);
        load_alt_index_files(seven_path, eight_path)
    }

    pub fn reference_count(&self) -> I {
        let count = match &self.reference {
            Some(reference) => reference.ref_lens.len(),
            None => 0,
        };
        let count = u64::try_from(count).expect("reference count exceeds u64");
        I::from_u64(count).expect("reference count exceeds index width")
    }

    pub fn reference_count_genome(&self) -> GenomeIndex {
        self.reference_count().into_u64()
    }

    pub fn reference_base(&self, ref_id: I, ref_off: I) -> Option<u8> {
        self.reference_base_genome(ref_id.into_u64(), ref_off.into_u64())
    }

    pub fn reference_base_genome(&self, ref_id: GenomeIndex, ref_off: GenomeIndex) -> Option<u8> {
        self.reference.as_ref()?.base(ref_id, ref_off)
    }

    pub fn reference_stretch(&self, ref_id: I, ref_off: I, len: usize) -> Option<Vec<u8>> {
        self.reference_stretch_genome(ref_id.into_u64(), ref_off.into_u64(), len)
    }

    pub fn reference_stretch_genome(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
    ) -> Option<Vec<u8>> {
        self.reference.as_ref()?.stretch(ref_id, ref_off, len)
    }

    fn reference_stretch_genome_into(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) -> Option<()> {
        self.reference
            .as_ref()?
            .stretch_codes_into(ref_id, ref_off, len, destination)
    }

    fn reference_stretch_genome_append(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) -> Option<()> {
        self.reference
            .as_ref()?
            .stretch_codes_append(ref_id, ref_off, len, destination)
    }

    fn reference_stretch_genome_into_slice(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        destination: &mut [u8],
    ) -> Option<()> {
        self.reference
            .as_ref()?
            .stretch_codes_into_slice(ref_id, ref_off, destination)
    }

    pub fn reference_len(&self, ref_id: I) -> Option<I> {
        self.reference.as_ref()?.len(ref_id.into_u64())
    }

    pub fn reference_len_genome(&self, ref_id: GenomeIndex) -> Option<GenomeIndex> {
        self.reference
            .as_ref()?
            .len(ref_id)
            .map(IndexWord::into_u64)
    }

    pub fn text_off_to_joined(&self, reference_id: I, text_offset: I) -> Option<I> {
        let (success, joined_offset) = self.text_off_to_joined_mapping(reference_id, text_offset);
        let joined_offset = joined_offset?;
        success.then_some(joined_offset)
    }

    pub fn text_off_to_joined_genome(
        &self,
        reference_id: GenomeIndex,
        text_offset: GenomeIndex,
    ) -> Option<GenomeIndex> {
        let reference_id = I::from_u64(reference_id)?;
        let text_offset = I::from_u64(text_offset)?;
        self.text_off_to_joined(reference_id, text_offset)
            .map(|joined_offset| joined_offset.into_u64())
    }

    pub(crate) fn text_off_to_joined_into(
        &self,
        reference_id: I,
        text_offset: I,
        joined_offset: &mut I,
    ) -> bool {
        let (success, mapped) = self.text_off_to_joined_mapping(reference_id, text_offset);
        if let Some(mapped) = mapped {
            *joined_offset = mapped;
        }
        success
    }

    pub fn text_off_to_joined_into_genome(
        &self,
        reference_id: GenomeIndex,
        text_offset: GenomeIndex,
        joined_offset: &mut GenomeIndex,
    ) -> bool {
        let Some(reference_id) = I::from_u64(reference_id) else {
            return false;
        };
        let Some(text_offset) = I::from_u64(text_offset) else {
            return false;
        };
        let (success, mapped) = self.text_off_to_joined_mapping(reference_id, text_offset);
        if let Some(mapped) = mapped {
            *joined_offset = mapped.into_u64();
        }
        success
    }

    fn text_off_to_joined_mapping(&self, reference_id: I, text_offset: I) -> (bool, Option<I>) {
        let Some(ftab) = self.ftab.as_ref() else {
            return (false, None);
        };
        let reference_id = reference_id.into_u64();
        let text_offset = text_offset.into_u64();
        if reference_id >= self.metadata.n_pat.into_u64() {
            return (false, None);
        }
        let Ok(reference_slot) = usize::try_from(reference_id) else {
            return (false, None);
        };
        let Some(&text_len) = ftab.plen.get(reference_slot) else {
            return (false, None);
        };
        if text_offset >= text_len.into_u64() {
            return (false, None);
        }

        let Ok(fragment_count) = usize::try_from(self.metadata.n_frag.into_u64()) else {
            return (false, None);
        };
        let Some(rstarts) = ftab.rstarts.get(..fragment_count) else {
            return (false, None);
        };
        if rstarts.is_empty() {
            return (false, None);
        }

        let mut top = 0usize;
        let mut bot = fragment_count;
        let mut old_elt = None;
        loop {
            let elt = top + ((bot - top) >> 1);
            if old_elt == Some(elt) {
                return (false, None);
            }
            old_elt = Some(elt);

            let elt_tid = rstarts[elt][1].into_u64();
            if elt_tid == reference_id {
                let mut elt = elt;
                loop {
                    if reference_id != rstarts[elt][1].into_u64() {
                        return (false, None);
                    }
                    if rstarts[elt][2].into_u64() <= text_offset {
                        break;
                    }
                    if elt == 0 {
                        return (false, None);
                    }
                    elt -= 1;
                }

                loop {
                    let fragment = rstarts[elt];
                    let should_map = match rstarts.get(elt + 1) {
                        None => true,
                        Some(next) => {
                            reference_id.checked_add(1) == Some(next[1].into_u64())
                                || text_offset < next[2].into_u64()
                        }
                    };
                    if should_map {
                        let Some(delta) = text_offset.checked_sub(fragment[2].into_u64()) else {
                            return (false, None);
                        };
                        let Some(mapped) = fragment[0].into_u64().checked_add(delta) else {
                            return (false, None);
                        };
                        let Some(mapped) = I::from_u64(mapped) else {
                            return (false, None);
                        };
                        if let Some(next) = rstarts.get(elt + 1) {
                            if reference_id == next[1].into_u64()
                                && mapped.into_u64() >= next[0].into_u64()
                            {
                                return (false, Some(mapped));
                            }
                        }
                        return (true, Some(mapped));
                    }
                    elt += 1;
                }
            } else if elt_tid < reference_id {
                top = elt;
            } else {
                bot = elt;
            }
        }
    }

    pub fn local_index(&self, ref_id: I, ref_off: I) -> Option<&LocalIndex<I>> {
        self.local_indexes.as_ref()?.get(ref_id, ref_off)
    }

    pub fn local_index_genome(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
    ) -> Option<&LocalIndex<I>> {
        self.local_indexes.as_ref()?.get_genome(ref_id, ref_off)
    }

    pub fn previous_local_index(&self, local: &LocalIndex<I>) -> Option<&LocalIndex<I>> {
        self.local_indexes.as_ref()?.previous(local)
    }

    pub fn next_local_index(&self, local: &LocalIndex<I>) -> Option<&LocalIndex<I>> {
        self.local_indexes.as_ref()?.next(local)
    }
}

impl<I: IndexWord> GenomeReference for IndexInfo<I> {
    fn reference_count(&self) -> GenomeIndex {
        self.reference_count_genome()
    }

    fn approximate_len(&self, reference_id: GenomeIndex) -> GenomeIndex {
        match self.reference_len_genome(reference_id) {
            Some(len) => len,
            None => 0,
        }
    }

    fn stretch(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
    ) -> Vec<u8> {
        let mut bases = Vec::with_capacity(len);
        if self
            .reference_stretch_genome_into(reference_id, reference_offset, len, &mut bases)
            .is_some()
            && bases.len() == len
        {
            bases
        } else {
            vec![4; len]
        }
    }

    fn stretch_into(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) {
        destination.clear();
        if self
            .reference_stretch_genome_into(reference_id, reference_offset, len, destination)
            .is_some()
            && destination.len() == len
        {
            return;
        } else {
            destination.clear();
            destination.resize(len, 4);
        }
    }

    fn stretch_append(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) {
        let original_len = destination.len();
        if self
            .reference_stretch_genome_append(reference_id, reference_offset, len, destination)
            .is_some()
            && destination.len() == original_len.saturating_add(len)
        {
            return;
        }
        destination.truncate(original_len);
        destination.resize(original_len.saturating_add(len), 4);
    }

    fn stretch_into_slice(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        destination: &mut [u8],
    ) {
        if self
            .reference_stretch_genome_into_slice(reference_id, reference_offset, destination)
            .is_none()
        {
            destination.fill(4);
        }
    }

    fn stretch_cushioned_into(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut Vec<u8>,
    ) -> usize {
        let scratch_len = len
            .checked_add(16)
            .expect("C++ reference stretch scratch length overflow");
        destination.resize(scratch_len, 4);
        self.stretch_cushioned_into_at(reference_id, reference_offset, len, destination, 0)
    }

    fn stretch_cushioned_into_at(
        &self,
        reference_id: GenomeIndex,
        reference_offset: GenomeIndex,
        len: usize,
        destination: &mut [u8],
        destination_origin: usize,
    ) -> usize {
        let scratch_len = len
            .checked_add(16)
            .expect("C++ reference stretch scratch length overflow");
        let destination_end = destination_origin
            .checked_add(scratch_len)
            .expect("C++ reference stretch destination overflow");
        let scratch = destination
            .get_mut(destination_origin..destination_end)
            .expect("C++ reference stretch destination is too short");
        if len == 0 {
            return 0;
        }
        if let Some(offset) = self.reference.as_ref().and_then(|reference| {
            reference.stretch_codes_cushioned_into(reference_id, reference_offset, len, scratch)
        }) {
            return offset;
        }
        scratch[4..4 + len].fill(4);
        4
    }

    fn base(&self, reference_id: GenomeIndex, reference_offset: GenomeIndex) -> u8 {
        match self.reference_base_genome(reference_id, reference_offset) {
            Some(base) => reference_base_code(base),
            None => 4,
        }
    }
}

fn reference_base_code(base: u8) -> u8 {
    match base.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}

impl<I: IndexWord> LocalIndexCollection<I> {
    pub fn get(&self, ref_id: I, ref_off: I) -> Option<&LocalIndex<I>> {
        let ref_slot = usize::try_from(ref_id.into_u64()).ok()?;
        let offset_slot = ref_off.into_u64() / u64::from(LOCAL_INDEX_INTERVAL);
        let offset_index = usize::try_from(offset_slot).ok()?;
        let local_indexes = self.by_ref.get(ref_slot)?;
        local_indexes.get(offset_index)?.as_ref()
    }

    pub fn get_genome(&self, ref_id: GenomeIndex, ref_off: GenomeIndex) -> Option<&LocalIndex<I>> {
        self.get(I::from_u64(ref_id)?, I::from_u64(ref_off)?)
    }

    pub fn previous(&self, local: &LocalIndex<I>) -> Option<&LocalIndex<I>> {
        let local_offset = local.local_offset.into_u64();
        if local_offset < u64::from(LOCAL_INDEX_INTERVAL) {
            return None;
        }
        let previous_offset = local_offset.checked_sub(u64::from(LOCAL_INDEX_INTERVAL))?;
        let previous_offset = I::from_u64(previous_offset)?;
        self.get(local.ref_id, previous_offset)
    }

    pub fn next(&self, local: &LocalIndex<I>) -> Option<&LocalIndex<I>> {
        let next_offset = local
            .local_offset
            .into_u64()
            .checked_add(u64::from(LOCAL_INDEX_INTERVAL))?;
        let next_offset = I::from_u64(next_offset)?;
        self.get(local.ref_id, next_offset)
    }
}

impl ReferenceInfo {
    #[cfg(test)]
    pub(crate) fn from_sequences(sequences: Vec<Vec<u8>>) -> Self {
        let mut records = Vec::new();
        let mut ref_record_offsets = Vec::with_capacity(sequences.len() + 1);
        let mut ref_offsets = Vec::with_capacity(sequences.len());
        let mut ref_lens = Vec::with_capacity(sequences.len());
        let mut buffer = Vec::new();
        let mut packed_offset = 0usize;

        ref_record_offsets.push(0);
        for sequence in sequences {
            let sequence_len = u32::try_from(sequence.len()).expect("test reference exceeds u32");
            ref_offsets.push(
                u32::try_from(packed_offset).expect("test packed reference offset exceeds u32"),
            );
            ref_lens.push(sequence_len);
            records.push(ReferenceRecord {
                off: 0,
                len: sequence_len,
                first: true,
            });
            for base in sequence {
                if packed_offset & 3 == 0 {
                    buffer.push(0);
                }
                let code = match base.to_ascii_uppercase() {
                    b'A' => 0,
                    b'C' => 1,
                    b'G' => 2,
                    b'T' => 3,
                    _ => 0,
                };
                let byte = buffer.last_mut().expect("packed reference byte");
                *byte |= code << ((packed_offset & 3) << 1);
                packed_offset = packed_offset
                    .checked_add(1)
                    .expect("test packed reference offset overflow");
            }
            ref_record_offsets.push(records.len());
        }

        Self {
            records,
            cumulative_unambiguous_offsets: ref_offsets
                .iter()
                .copied()
                .chain(std::iter::once(
                    u32::try_from(packed_offset).expect("test packed reference offset exceeds u32"),
                ))
                .collect(),
            cumulative_reference_offsets: sequences_cumulative_reference_offsets(&ref_lens),
            ref_record_offsets,
            ref_offsets,
            ref_lens,
            buffer,
            #[cfg(all(unix, not(test)))]
            runtime_buffer: None,
        }
    }
}

impl<I: IndexWord> ReferenceInfo<I> {
    #[cfg(test)]
    pub(crate) fn ambiguous(ref_lens: Vec<I>) -> Self {
        Self {
            records: Vec::new(),
            cumulative_unambiguous_offsets: vec![
                I::from_u64(0).expect("zero fits every index word"),
            ],
            cumulative_reference_offsets: vec![I::from_u64(0).expect("zero fits every index word")],
            ref_record_offsets: vec![0; ref_lens.len() + 1],
            ref_offsets: vec![I::from_u64(0).expect("zero fits every index word"); ref_lens.len()],
            ref_lens,
            buffer: Vec::new(),
            #[cfg(all(unix, not(test)))]
            runtime_buffer: None,
        }
    }

    fn len(&self, ref_id: GenomeIndex) -> Option<I> {
        let ref_slot = usize::try_from(ref_id).ok()?;
        self.ref_lens.get(ref_slot).copied()
    }

    fn base(&self, ref_id: GenomeIndex, ref_off: GenomeIndex) -> Option<u8> {
        let ref_slot = usize::try_from(ref_id).ok()?;
        let rec_start = *self.ref_record_offsets.get(ref_slot)?;
        let rec_end = *self.ref_record_offsets.get(ref_slot.checked_add(1)?)?;
        let mut buffer_offset = self.ref_offsets.get(ref_slot)?.into_u64();
        let mut text_offset = 0u64;
        for record in self.records.get(rec_start..rec_end)? {
            text_offset = text_offset.checked_add(record.off.into_u64())?;
            if ref_off < text_offset {
                return Some(b'N');
            }
            let record_len = record.len.into_u64();
            let record_end = text_offset.checked_add(record_len)?;
            if ref_off < record_end {
                let within_record = ref_off.checked_sub(text_offset)?;
                buffer_offset = buffer_offset.checked_add(within_record)?;
                return self.packed_base(buffer_offset);
            }
            buffer_offset = buffer_offset.checked_add(record_len)?;
            text_offset = record_end;
        }
        Some(b'N')
    }

    fn stretch(&self, ref_id: GenomeIndex, ref_off: GenomeIndex, len: usize) -> Option<Vec<u8>> {
        let mut bases = Vec::with_capacity(len);
        self.stretch_into(ref_id, ref_off, len, &mut bases)?;
        Some(bases)
    }

    fn stretch_into(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
        bases: &mut Vec<u8>,
    ) -> Option<()> {
        bases.clear();
        let ref_slot = usize::try_from(ref_id).ok()?;
        let rec_start = *self.ref_record_offsets.get(ref_slot)?;
        let rec_end = *self.ref_record_offsets.get(ref_slot.checked_add(1)?)?;
        let mut buffer_offset = self.ref_offsets.get(ref_slot)?.into_u64();
        let requested_len = u64::try_from(len).ok()?;
        let target_end = ref_off.checked_add(requested_len)?;
        let mut text_offset = 0u64;
        let mut pos = ref_off;

        for record in self.records.get(rec_start..rec_end)? {
            text_offset = text_offset.checked_add(record.off.into_u64())?;
            if pos < text_offset {
                let gap_end = text_offset.min(target_end);
                Self::append_ambiguous(bases, gap_end.checked_sub(pos)?)?;
                pos = gap_end;
                if pos >= target_end {
                    return Some(());
                }
            }

            let record_len = record.len.into_u64();
            let record_end = text_offset.checked_add(record_len)?;
            if pos < record_end {
                let segment_start = pos.max(text_offset);
                let segment_end = record_end.min(target_end);
                let within_record = segment_start.checked_sub(text_offset)?;
                let mut packed_offset = buffer_offset.checked_add(within_record)?;
                let segment_len = segment_end.checked_sub(segment_start)?;
                let segment_len = usize::try_from(segment_len).ok()?;
                for _ in 0..segment_len {
                    bases.push(self.packed_base(packed_offset)?);
                    packed_offset = packed_offset.checked_add(1)?;
                }
                pos = segment_end;
                if pos >= target_end {
                    return Some(());
                }
            }

            buffer_offset = buffer_offset.checked_add(record_len)?;
            text_offset = record_end;
        }

        if pos < target_end {
            Self::append_ambiguous(bases, target_end.checked_sub(pos)?)?;
        }
        Some(())
    }

    fn stretch_codes_into(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
        bases: &mut Vec<u8>,
    ) -> Option<()> {
        bases.clear();
        self.stretch_codes_append(ref_id, ref_off, len, bases)
    }

    fn stretch_codes_append(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
        bases: &mut Vec<u8>,
    ) -> Option<()> {
        bases.reserve(len);
        self.stretch_codes_write(ref_id, ref_off, len, bases)
    }

    fn stretch_codes_into_slice(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        bases: &mut [u8],
    ) -> Option<()> {
        let len = bases.len();
        let mut writer = ReferenceCodeSliceWriter::new(bases);
        self.stretch_codes_write(ref_id, ref_off, len, &mut writer)?;
        (writer.written() == len).then_some(())
    }

    fn stretch_codes_cushioned_into(
        &self,
        ref_id: GenomeIndex,
        mut ref_off: GenomeIndex,
        len: usize,
        bases: &mut [u8],
    ) -> Option<usize> {
        let scratch_len = len.checked_add(16)?;
        let bases = bases.get_mut(..scratch_len)?;
        if len == 0 {
            return Some(0);
        }
        bases[..4].fill(4);

        let ref_slot = usize::try_from(ref_id).ok()?;
        let rec_start = *self.ref_record_offsets.get(ref_slot)?;
        let rec_end = *self.ref_record_offsets.get(ref_slot.checked_add(1)?)?;
        if rec_end <= rec_start {
            return None;
        }

        #[cfg(all(unix, not(test)))]
        let buffer = self
            .runtime_buffer
            .as_ref()
            .map_or(self.buffer.as_slice(), AsRef::as_ref);
        #[cfg(any(not(unix), test))]
        let buffer = self.buffer.as_slice();

        let mut cur = 4usize;
        let mut remaining = len;
        let mut buffer_offset = self.ref_offsets[ref_slot].into_u64();
        let mut text_offset = 0u64;
        let mut offset = 4isize;
        let mut first_stretch = true;
        let mut binary_searched = false;
        let mut record_index = rec_start;
        let mut left = rec_start;
        let mut right = rec_end;

        while record_index < rec_end {
            let mut original_buffer_offset = buffer_offset;
            debug_assert!(ref_off >= text_offset);
            if first_stretch && rec_end > rec_start.wrapping_add(16) {
                while left < right.wrapping_sub(1) {
                    let middle = left.wrapping_add(right.wrapping_sub(left) >> 1);
                    if self.cumulative_reference_offsets[middle].into_u64() <= ref_off {
                        left = middle;
                    } else {
                        right = middle;
                    }
                }
                record_index = left;
                text_offset = self.cumulative_reference_offsets[record_index].into_u64();
                buffer_offset = self.cumulative_unambiguous_offsets[record_index].into_u64();
                original_buffer_offset = buffer_offset;
                binary_searched = true;
                debug_assert!(
                    self.cumulative_reference_offsets[record_index + 1].into_u64() == 0
                        || self.cumulative_reference_offsets[record_index + 1].into_u64() > ref_off
                );
            }

            let record = &self.records[record_index];
            text_offset = text_offset.wrapping_add(record.off.into_u64());
            if ref_off < text_offset {
                let copy_count = text_offset.wrapping_sub(ref_off).min(remaining as u64) as usize;
                let end = cur.wrapping_add(copy_count);
                bases[cur..end].fill(4);
                remaining = remaining.wrapping_sub(copy_count);
                ref_off = ref_off.wrapping_add(copy_count as u64);
                cur = end;
                if remaining == 0 {
                    break;
                }
            }

            debug_assert!(ref_off >= text_offset);
            let record_len = record.len.into_u64();
            let record_end = text_offset.wrapping_add(record_len);
            if ref_off < record_end {
                buffer_offset = buffer_offset.wrapping_add(ref_off.wrapping_sub(text_offset));
            } else {
                buffer_offset = buffer_offset.wrapping_add(record_len);
            }
            text_offset = record_end;
            debug_assert!(
                self.cumulative_reference_offsets[record_index + 1].into_u64() == 0
                    || self.cumulative_reference_offsets[record_index + 1].into_u64()
                        == text_offset
            );
            debug_assert!(!binary_searched || ref_off < text_offset);

            if ref_off < text_offset {
                if first_stretch {
                    if ref_off.wrapping_add(8) < text_offset && remaining > 8 {
                        let partial = cur & 3;
                        if partial != 0 {
                            offset -= partial as isize;
                        }
                        let mut cur_word = cur >> 2;
                        let packed_partial = (buffer_offset & 3) as usize;
                        if packed_partial != 0 {
                            let byte = buffer[(buffer_offset >> 2) as usize];
                            let word_start = cur_word.wrapping_mul(4);
                            let word_end = word_start.wrapping_add(4);
                            bases[word_start..word_end]
                                .copy_from_slice(&REFERENCE_BYTE_TO_CODES[usize::from(byte)]);
                            let partial_end = word_start.wrapping_add(packed_partial);
                            bases[word_start..partial_end].fill(4);
                            cur_word = cur_word.wrapping_add(1);
                            offset += packed_partial as isize;
                            let chars = 4usize.wrapping_sub(packed_partial);
                            remaining = remaining.wrapping_sub(chars);
                            buffer_offset = buffer_offset.wrapping_add(chars as u64);
                            ref_off = ref_off.wrapping_add(chars as u64);
                        }
                        debug_assert_eq!(buffer_offset & 3, 0);
                        let mut packed_word = buffer_offset >> 2;
                        let count_limit = remaining >> 2;
                        let offset_limit =
                            (text_offset.wrapping_sub(ref_off.wrapping_add(4)) >> 2) as usize;
                        let limit = count_limit.min(offset_limit);
                        for _ in 0..limit {
                            let byte = buffer[packed_word as usize];
                            let word_start = cur_word.wrapping_mul(4);
                            let word_end = word_start.wrapping_add(4);
                            bases[word_start..word_end]
                                .copy_from_slice(&REFERENCE_BYTE_TO_CODES[usize::from(byte)]);
                            cur_word = cur_word.wrapping_add(1);
                            packed_word = packed_word.wrapping_add(1);
                        }
                        let copied = limit.wrapping_mul(4);
                        ref_off = ref_off.wrapping_add(copied as u64);
                        remaining = remaining.wrapping_sub(copied);
                        buffer_offset = packed_word << 2;
                        cur = cur_word << 2;
                    }
                    while ref_off < text_offset && remaining > 0 {
                        let byte = buffer[(buffer_offset >> 2) as usize];
                        let shift = ((buffer_offset & 3) << 1) as u32;
                        bases[cur] = (byte >> shift) & 3;
                        cur = cur.wrapping_add(1);
                        buffer_offset = buffer_offset.wrapping_add(1);
                        ref_off = ref_off.wrapping_add(1);
                        remaining = remaining.wrapping_sub(1);
                    }
                    first_stretch = false;
                } else {
                    while ref_off < text_offset && remaining > 0 {
                        let byte = buffer[(buffer_offset >> 2) as usize];
                        let shift = ((buffer_offset & 3) << 1) as u32;
                        bases[cur] = (byte >> shift) & 3;
                        cur = cur.wrapping_add(1);
                        buffer_offset = buffer_offset.wrapping_add(1);
                        ref_off = ref_off.wrapping_add(1);
                        remaining = remaining.wrapping_sub(1);
                    }
                }
            }

            if remaining == 0 {
                break;
            }
            debug_assert_eq!(
                record_len,
                buffer_offset.wrapping_sub(original_buffer_offset)
            );
            record_index = record_index.wrapping_add(1);
        }

        let end = cur.wrapping_add(remaining);
        bases[cur..end].fill(4);
        debug_assert!(offset >= 0);
        let offset = offset as usize;
        debug_assert!(offset < 16);
        debug_assert_eq!(end, offset.wrapping_add(len));
        Some(offset)
    }

    fn stretch_codes_write<W: ReferenceCodeWriter + ?Sized>(
        &self,
        ref_id: GenomeIndex,
        ref_off: GenomeIndex,
        len: usize,
        bases: &mut W,
    ) -> Option<()> {
        let ref_slot = usize::try_from(ref_id).ok()?;
        let rec_start = *self.ref_record_offsets.get(ref_slot)?;
        let rec_end = *self.ref_record_offsets.get(ref_slot.checked_add(1)?)?;
        let requested_len = u64::try_from(len).ok()?;
        let target_end = ref_off.checked_add(requested_len)?;

        let mut record_index = rec_start;
        let mut text_offset = 0u64;
        let mut buffer_offset = self.ref_offsets.get(ref_slot)?.into_u64();
        if rec_end > rec_start.saturating_add(16) {
            let mut left = rec_start;
            let mut right = rec_end;
            while left < right - 1 {
                let middle = left + ((right - left) >> 1);
                if self.cumulative_reference_offsets.get(middle)?.into_u64() <= ref_off {
                    left = middle;
                } else {
                    right = middle;
                }
            }
            record_index = left;
            text_offset = self
                .cumulative_reference_offsets
                .get(record_index)?
                .into_u64();
            buffer_offset = self
                .cumulative_unambiguous_offsets
                .get(record_index)?
                .into_u64();
        }

        let mut pos = ref_off;
        while record_index < rec_end {
            let record = self.records.get(record_index)?;
            text_offset = text_offset.checked_add(record.off.into_u64())?;
            if pos < text_offset {
                let gap_end = text_offset.min(target_end);
                bases.write_ambiguous(gap_end.checked_sub(pos)?)?;
                pos = gap_end;
                if pos >= target_end {
                    return Some(());
                }
            }

            let record_len = record.len.into_u64();
            let record_end = text_offset.checked_add(record_len)?;
            if pos < record_end {
                let segment_start = pos.max(text_offset);
                let segment_end = record_end.min(target_end);
                let within_record = segment_start.checked_sub(text_offset)?;
                let packed_offset = buffer_offset.checked_add(within_record)?;
                let segment_len = usize::try_from(segment_end.checked_sub(segment_start)?).ok()?;
                self.write_packed_codes(bases, packed_offset, segment_len)?;
                pos = segment_end;
                if pos >= target_end {
                    return Some(());
                }
            }

            buffer_offset = buffer_offset.checked_add(record_len)?;
            text_offset = record_end;
            record_index += 1;
        }

        if pos < target_end {
            bases.write_ambiguous(target_end.checked_sub(pos)?)?;
        }
        Some(())
    }

    fn write_packed_codes<W: ReferenceCodeWriter + ?Sized>(
        &self,
        bases: &mut W,
        mut packed_offset: u64,
        mut count: usize,
    ) -> Option<()> {
        #[cfg(all(unix, not(test)))]
        let buffer = self
            .runtime_buffer
            .as_ref()
            .map_or(self.buffer.as_slice(), AsRef::as_ref);
        #[cfg(any(not(unix), test))]
        let buffer = self.buffer.as_slice();

        while count > 0 && packed_offset & 3 != 0 {
            let byte = *buffer.get(usize::try_from(packed_offset >> 2).ok()?)?;
            bases.write_code((byte >> ((packed_offset & 3) << 1)) & 3)?;
            packed_offset = packed_offset.checked_add(1)?;
            count -= 1;
        }
        while count >= 4 {
            let byte = *buffer.get(usize::try_from(packed_offset >> 2).ok()?)?;
            bases.write_codes(&REFERENCE_BYTE_TO_CODES[usize::from(byte)])?;
            packed_offset = packed_offset.checked_add(4)?;
            count -= 4;
        }
        while count > 0 {
            let byte = *buffer.get(usize::try_from(packed_offset >> 2).ok()?)?;
            bases.write_code((byte >> ((packed_offset & 3) << 1)) & 3)?;
            packed_offset = packed_offset.checked_add(1)?;
            count -= 1;
        }
        Some(())
    }

    fn packed_base(&self, packed_offset: u64) -> Option<u8> {
        let byte_offset = usize::try_from(packed_offset >> 2).ok()?;
        #[cfg(all(unix, not(test)))]
        let buffer = self
            .runtime_buffer
            .as_ref()
            .map_or(self.buffer.as_slice(), AsRef::as_ref);
        #[cfg(any(not(unix), test))]
        let buffer = self.buffer.as_slice();
        let byte = *buffer.get(byte_offset)?;
        let shift = u32::try_from((packed_offset & 3) << 1).ok()?;
        Some(match (byte >> shift) & 3 {
            0 => b'A',
            1 => b'C',
            2 => b'G',
            3 => b'T',
            _ => b'N',
        })
    }

    fn append_ambiguous(bases: &mut Vec<u8>, count: u64) -> Option<()> {
        let count = usize::try_from(count).ok()?;
        let new_len = bases.len().checked_add(count)?;
        bases.resize(new_len, b'N');
        Some(())
    }
}

trait ReferenceCodeWriter {
    fn write_code(&mut self, code: u8) -> Option<()>;
    fn write_codes(&mut self, codes: &[u8]) -> Option<()>;
    fn write_ambiguous(&mut self, count: u64) -> Option<()>;
}

impl ReferenceCodeWriter for Vec<u8> {
    fn write_code(&mut self, code: u8) -> Option<()> {
        self.push(code);
        Some(())
    }

    fn write_codes(&mut self, codes: &[u8]) -> Option<()> {
        self.extend_from_slice(codes);
        Some(())
    }

    fn write_ambiguous(&mut self, count: u64) -> Option<()> {
        let count = usize::try_from(count).ok()?;
        let new_len = self.len().checked_add(count)?;
        self.resize(new_len, 4);
        Some(())
    }
}

struct ReferenceCodeSliceWriter<'a> {
    bases: &'a mut [u8],
    written: usize,
}

impl<'a> ReferenceCodeSliceWriter<'a> {
    fn new(bases: &'a mut [u8]) -> Self {
        Self { bases, written: 0 }
    }

    fn written(&self) -> usize {
        self.written
    }

    fn write_repeated(&mut self, code: u8, count: usize) -> Option<()> {
        let end = self.written.checked_add(count)?;
        self.bases.get_mut(self.written..end)?.fill(code);
        self.written = end;
        Some(())
    }
}

impl ReferenceCodeWriter for ReferenceCodeSliceWriter<'_> {
    fn write_code(&mut self, code: u8) -> Option<()> {
        self.write_repeated(code, 1)
    }

    fn write_codes(&mut self, codes: &[u8]) -> Option<()> {
        let end = self.written.checked_add(codes.len())?;
        self.bases
            .get_mut(self.written..end)?
            .copy_from_slice(codes);
        self.written = end;
        Some(())
    }

    fn write_ambiguous(&mut self, count: u64) -> Option<()> {
        self.write_repeated(4, usize::try_from(count).ok()?)
    }
}

const fn reference_byte_to_codes() -> [[u8; 4]; 256] {
    let mut table = [[0; 4]; 256];
    let mut byte = 0usize;
    while byte < table.len() {
        table[byte] = [
            (byte & 3) as u8,
            ((byte >> 2) & 3) as u8,
            ((byte >> 4) & 3) as u8,
            ((byte >> 6) & 3) as u8,
        ];
        byte += 1;
    }
    table
}

const REFERENCE_BYTE_TO_CODES: [[u8; 4]; 256] = reference_byte_to_codes();

fn sequences_cumulative_reference_offsets<I: IndexWord>(ref_lens: &[I]) -> Vec<I> {
    let zero = I::from_u64(0).expect("zero fits every index word");
    let mut offsets = vec![zero; ref_lens.len()];
    offsets.push(ref_lens.last().copied().unwrap_or(zero));
    offsets
}

#[derive(Debug)]
pub enum IndexError {
    MissingIndexFiles {
        basename: PathBuf,
        missing: Vec<PathBuf>,
    },
    UnsupportedLargeIndex {
        basename: PathBuf,
    },
    IncompleteAltIndexPair {
        present: PathBuf,
        missing: PathBuf,
    },
    MissingAltIndexPair {
        seven_path: PathBuf,
        eight_path: PathBuf,
    },
    MissingRepeatIndexFiles {
        basename: PathBuf,
        missing: Vec<PathBuf>,
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
    MemoryMapStat {
        path: PathBuf,
        source: io::Error,
    },
    MemoryMapOpen {
        path: PathBuf,
        source: io::Error,
    },
    MemoryMap {
        path: PathBuf,
        source: io::Error,
    },
    SharedMemory {
        name: String,
        source: io::Error,
    },
    SharedMemoryAttach {
        name: String,
        source: io::Error,
    },
    Format {
        path: PathBuf,
        message: String,
    },
    AltCodec {
        seven_path: PathBuf,
        eight_path: PathBuf,
        source: AltCodecError,
    },
    RuntimeAlt {
        seven_path: PathBuf,
        eight_path: PathBuf,
        source: RuntimeAltError,
    },
    RepeatCodec {
        seven_path: PathBuf,
        source: RepeatError,
    },
    RepeatKmerCodec {
        seven_path: PathBuf,
        group: usize,
        source: RepeatKmerError,
    },
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingIndexFiles { basename, missing } => write!(
                f,
                "missing HISAT2 index files for {}: {}",
                basename.display(),
                missing
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::UnsupportedLargeIndex { basename } => write!(
                f,
                "large .ht2l indexes are not supported by this Rust boundary: {}",
                basename.display()
            ),
            Self::IncompleteAltIndexPair { present, missing } => write!(
                f,
                "incomplete ALT index pair: found {}, missing {}",
                present.display(),
                missing.display()
            ),
            Self::MissingAltIndexPair {
                seven_path,
                eight_path,
            } => write!(
                f,
                "production alignment requires ALT index files {} and {}",
                seven_path.display(),
                eight_path.display()
            ),
            Self::MissingRepeatIndexFiles { basename, missing } => write!(
                f,
                "incomplete repeat index for {}: missing {}",
                basename.display(),
                missing
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::MemoryMapStat { path, .. } => write!(
                f,
                "Error: Could not stat index file {} prior to memory-mapping",
                path.display()
            ),
            Self::MemoryMapOpen { path, .. } => {
                write!(f, "Could not open index file {}", path.display())
            }
            Self::MemoryMap { path, .. } => write!(
                f,
                "Error: Could not memory-map the index file {}",
                path.display()
            ),
            Self::SharedMemory { name, source } => {
                write!(f, "shared-memory allocation failed for {name}: {source}")
            }
            Self::SharedMemoryAttach { name, .. } => {
                write!(f, "Failed to attach {name} to shared memory with shmat().")
            }
            Self::Format { path, message } => write!(f, "{}: {message}", path.display()),
            Self::AltCodec {
                seven_path,
                eight_path,
                source,
            } => write!(
                f,
                "invalid ALT index pair {}/{}: {source}",
                seven_path.display(),
                eight_path.display()
            ),
            Self::RuntimeAlt {
                seven_path,
                eight_path,
                source,
            } => write!(
                f,
                "cannot build runtime ALT data from {}/{}: {source}",
                seven_path.display(),
                eight_path.display()
            ),
            Self::RepeatCodec { seven_path, source } => write!(
                f,
                "invalid repeat index metadata in {}: {source}",
                seven_path.display()
            ),
            Self::RepeatKmerCodec {
                seven_path,
                group,
                source,
            } => write!(
                f,
                "invalid repeat k-mer table {group} in {}: {source}",
                seven_path.display()
            ),
        }
    }
}

impl Error for IndexError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. }
            | Self::MemoryMapStat { source, .. }
            | Self::MemoryMapOpen { source, .. }
            | Self::MemoryMap { source, .. }
            | Self::SharedMemory { source, .. }
            | Self::SharedMemoryAttach { source, .. } => Some(source),
            Self::AltCodec { source, .. } => Some(source),
            Self::RuntimeAlt { source, .. } => Some(source),
            Self::RepeatCodec { source, .. } => Some(source),
            Self::RepeatKmerCodec { source, .. } => Some(source),
            _ => None,
        }
    }
}

pub fn discover_index(basename: impl AsRef<Path>) -> Result<IndexInfo, IndexError> {
    Ok(load_index(basename)?.into_index())
}

/// Select and validate the index file family using the HISAT2 wrapper rule:
/// prefer `.ht2` when both primary files exist, otherwise use `.ht2l`.
pub fn discover_index_file_family(
    basename: impl AsRef<Path>,
) -> Result<IndexFileFamily, IndexError> {
    discover_index_file_family_with_preference(basename, None)
}

fn discover_index_file_family_with_preference(
    basename: impl AsRef<Path>,
    large_index: Option<bool>,
) -> Result<IndexFileFamily, IndexError> {
    let basename = normalize_basename(basename.as_ref());
    let small_primary = index_file_path(&basename, 1, IndexFormat::Small);
    let large_primary = index_file_path(&basename, 1, IndexFormat::Large);
    let format = match large_index {
        Some(false) => IndexFormat::Small,
        Some(true) => IndexFormat::Large,
        None if small_primary.is_file() || !large_primary.is_file() => IndexFormat::Small,
        None => IndexFormat::Large,
    };
    let core_files = core_index_files(&basename, format);
    let missing = core_files
        .iter()
        .filter(|path| !path.is_file())
        .cloned()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(IndexError::MissingIndexFiles { basename, missing });
    }

    let alt_paths = alt_index_paths(&basename, format.extension());
    let alt_files = match (alt_paths[0].is_file(), alt_paths[1].is_file()) {
        (false, false) => None,
        (true, false) => {
            return Err(IndexError::IncompleteAltIndexPair {
                present: alt_paths[0].clone(),
                missing: alt_paths[1].clone(),
            });
        }
        (false, true) => {
            return Err(IndexError::IncompleteAltIndexPair {
                present: alt_paths[1].clone(),
                missing: alt_paths[0].clone(),
            });
        }
        (true, true) => Some(alt_paths),
    };

    Ok(IndexFileFamily {
        basename,
        format,
        core_files,
        alt_files,
    })
}

/// Read the exact typed GFM header selected by the index file extension.
pub fn read_gfm_header(basename: impl AsRef<Path>) -> Result<TypedGfmHeader, IndexError> {
    let family = discover_index_file_family(basename)?;
    let path = family.primary_path();
    let bytes = fs::read(path).map_err(|source| IndexError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut cursor = Cursor::new(bytes.as_slice());
    let endian = read_endian_marker(path, &mut cursor)?;
    let version = read_u32(path, &mut cursor, endian)?;

    match family.format {
        IndexFormat::Small => Ok(TypedGfmHeader::Small(DiscoveredGfmHeader {
            header: read_gfm_header_payload::<u32>(path, &mut cursor, endian, version)?,
            family,
        })),
        IndexFormat::Large => Ok(TypedGfmHeader::Large(DiscoveredGfmHeader {
            header: read_gfm_header_payload::<u64>(path, &mut cursor, endian, version)?,
            family,
        })),
    }
}

/// Read an isolated `.1` GFM header with an explicitly selected index width.
/// This accepts the mechanically ported fixed-header/join-metadata prefix and
/// does not require `.2` through `.8` to exist.
pub fn read_gfm_header_with_format(
    basename: impl AsRef<Path>,
    format: IndexFormat,
) -> Result<TypedGfmHeader, IndexError> {
    let basename = normalize_basename(basename.as_ref());
    let family = IndexFileFamily {
        core_files: core_index_files(&basename, format),
        basename,
        format,
        alt_files: None,
    };
    let path = family.primary_path();
    let bytes = fs::read(path).map_err(|source| IndexError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut cursor = Cursor::new(bytes.as_slice());
    let endian = read_endian_marker(path, &mut cursor)?;
    let version = read_u32(path, &mut cursor, endian)?;

    match format {
        IndexFormat::Small => Ok(TypedGfmHeader::Small(DiscoveredGfmHeader {
            header: read_gfm_header_payload::<u32>(path, &mut cursor, endian, version)?,
            family,
        })),
        IndexFormat::Large => Ok(TypedGfmHeader::Large(DiscoveredGfmHeader {
            header: read_gfm_header_payload::<u64>(path, &mut cursor, endian, version)?,
            family,
        })),
    }
}

/// Decode the global GFM primary body and secondary suffix-array offsets using
/// the `index_t` width selected by the discovered `.ht2`/`.ht2l` family.
///
/// This is a format reader only. The legacy [`load_index`] compatibility API
/// remains small-index-only; the production CLI dispatches through the typed
/// loader and preserves this family width through the runtime.
pub fn read_global_gfm_index(
    basename: impl AsRef<Path>,
) -> Result<TypedGfmGlobalIndex, IndexError> {
    let family = discover_index_file_family(basename)?;
    match family.format {
        IndexFormat::Small => Ok(TypedGfmGlobalIndex::Small(
            read_discovered_global_gfm_index::<u32>(family)?,
        )),
        IndexFormat::Large => Ok(TypedGfmGlobalIndex::Large(
            read_discovered_global_gfm_index::<u64>(family)?,
        )),
    }
}

/// Decode an isolated global `.1`/`.2` GFM pair with an explicitly selected
/// word width. Unlike [`read_global_gfm_index`], this does not require the
/// reference, local, or graph index files to exist.
pub fn read_global_gfm_index_pair(
    basename: impl AsRef<Path>,
    format: IndexFormat,
) -> Result<TypedGfmGlobalIndex, IndexError> {
    let basename = normalize_basename(basename.as_ref());
    let family = IndexFileFamily {
        core_files: core_index_files(&basename, format),
        basename,
        format,
        alt_files: None,
    };
    match format {
        IndexFormat::Small => Ok(TypedGfmGlobalIndex::Small(
            read_discovered_global_gfm_index::<u32>(family)?,
        )),
        IndexFormat::Large => Ok(TypedGfmGlobalIndex::Large(
            read_discovered_global_gfm_index::<u64>(family)?,
        )),
    }
}

/// Decode the `.3` reference records and `.4` packed bases using the exact
/// `TIndexOffU` width selected by the `.ht2`/`.ht2l` family.
///
/// [`load_typed_index`] retains the same width in production ownership. The
/// production CLI dispatches the resulting small/large family into its
/// matching generic runtime; only the legacy [`load_index`] API is small-only.
pub fn read_reference_index(
    basename: impl AsRef<Path>,
) -> Result<TypedGfmReferenceIndex, IndexError> {
    let family = discover_index_file_family(basename)?;
    match family.format {
        IndexFormat::Small => Ok(TypedGfmReferenceIndex::Small(
            read_discovered_reference_index::<u32>(family)?,
        )),
        IndexFormat::Large => Ok(TypedGfmReferenceIndex::Large(
            read_discovered_reference_index::<u64>(family)?,
        )),
    }
}

/// Decode an isolated `.3`/`.4` reference pair with an explicitly selected
/// word width.  Unlike [`read_reference_index`], this does not require the
/// other four core index files to exist, which makes the mechanically ported
/// `hisat2-build --justref` boundary independently round-trippable.
pub fn read_reference_index_pair(
    basename: impl AsRef<Path>,
    format: IndexFormat,
) -> Result<TypedGfmReferenceIndex, IndexError> {
    let basename = normalize_basename(basename.as_ref());
    let family = IndexFileFamily {
        core_files: core_index_files(&basename, format),
        basename,
        format,
        alt_files: None,
    };
    match format {
        IndexFormat::Small => Ok(TypedGfmReferenceIndex::Small(
            read_discovered_reference_index::<u32>(family)?,
        )),
        IndexFormat::Large => Ok(TypedGfmReferenceIndex::Large(
            read_discovered_reference_index::<u64>(family)?,
        )),
    }
}

/// Decode the `.5`/`.6` hierarchical local-index payload.
///
/// The outer count and each local index's reference/global coordinates use
/// the family `index_t` width. Every local GFM word remains the C++
/// `local_index_t` width (`u16`) in both file families.
pub fn read_local_gfm_indexes(
    basename: impl AsRef<Path>,
) -> Result<TypedGfmLocalIndexes, IndexError> {
    let family = discover_index_file_family(basename)?;
    match family.format {
        IndexFormat::Small => Ok(TypedGfmLocalIndexes::Small(
            read_discovered_local_gfm_indexes::<u32>(family)?,
        )),
        IndexFormat::Large => Ok(TypedGfmLocalIndexes::Large(
            read_discovered_local_gfm_indexes::<u64>(family)?,
        )),
    }
}

/// Load the legacy small-index production boundary. Unlike [`load_index`],
/// this API requires both `.7` and `.8` files and always constructs runtime
/// ALT data. The production CLI uses the typed loader below for `.ht2` and
/// `.ht2l` dispatch.
pub fn load_production_index(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
) -> Result<ProductionIndex, IndexError> {
    load_production_index_with_read_lengths(basename, policy, &[])
}

pub fn load_production_index_with_read_lengths(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
    sorted_read_lens: &[usize],
) -> Result<ProductionIndex, IndexError> {
    load_production_index_with_repeat_options(basename, policy, true, sorted_read_lens)
}

pub fn load_production_index_with_repeat_options(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
    use_repeat_index: bool,
    sorted_read_lens: &[usize],
) -> Result<ProductionIndex, IndexError> {
    load_index(basename)?.into_production_with_repeat_options(
        policy,
        use_repeat_index,
        sorted_read_lens,
        IndexIoOptions::default(),
    )
}

/// Load core ownership using the exact `index_t` selected by the file family.
///
/// The production CLI uses this ownership path before dispatching search and
/// SAM generation to the matching `u32` or `u64` runtime family. The legacy
/// [`load_index`] compatibility API remains small-only.
pub fn load_typed_index(basename: impl AsRef<Path>) -> Result<TypedLoadedIndex, IndexError> {
    let family = discover_index_file_family(basename)?;
    match family.format {
        IndexFormat::Small => Ok(TypedLoadedIndex::Small(load_index_family::<u32>(family)?)),
        IndexFormat::Large => Ok(TypedLoadedIndex::Large(load_index_family::<u64>(family)?)),
    }
}

/// Construct small/large production ownership through the same typed loader.
///
/// This explicitly omits repeat ownership. The production CLI normally uses
/// [`load_typed_production_index_with_repeat_options`] and can dispatch either
/// family into the search and SAM runtime.
pub fn load_typed_production_index_without_repeat(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
) -> Result<TypedProductionIndex, IndexError> {
    load_typed_production_index_with_repeat_options(basename, policy, false, &[])
}

/// Construct typed small/large production ownership, including its matching
/// `.rep.ht2`/`.rep.ht2l` family when present.
///
/// The production CLI uses this typed ownership path so both `.ht2` and
/// `.ht2l` families enter the corresponding generic search/SAM runtime. Large
/// indexes remain rejected only by the legacy [`load_index`] compatibility
/// API.
pub fn load_typed_production_index(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
) -> Result<TypedProductionIndex, IndexError> {
    load_typed_production_index_with_read_lengths(basename, policy, &[])
}

pub fn load_typed_production_index_with_read_lengths(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
    sorted_read_lens: &[usize],
) -> Result<TypedProductionIndex, IndexError> {
    load_typed_production_index_with_repeat_options(basename, policy, true, sorted_read_lens)
}

pub fn load_typed_production_index_with_repeat_options(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
    use_repeat_index: bool,
    sorted_read_lens: &[usize],
) -> Result<TypedProductionIndex, IndexError> {
    load_typed_production_index_with_io_options(
        basename,
        policy,
        use_repeat_index,
        sorted_read_lens,
        IndexIoOptions::default(),
    )
}

pub fn load_typed_production_index_with_io_options(
    basename: impl AsRef<Path>,
    policy: RuntimeAltLoadPolicy,
    use_repeat_index: bool,
    sorted_read_lens: &[usize],
    io_options: IndexIoOptions,
) -> Result<TypedProductionIndex, IndexError> {
    let family = discover_index_file_family_with_preference(basename, io_options.large_index)?;
    let loaded = match family.format {
        IndexFormat::Small => {
            TypedLoadedIndex::Small(load_index_family_with_io::<u32>(family, io_options)?)
        }
        IndexFormat::Large => {
            TypedLoadedIndex::Large(load_index_family_with_io::<u64>(family, io_options)?)
        }
    };
    match loaded {
        TypedLoadedIndex::Small(index) => Ok(TypedProductionIndex::Small(
            index.into_production_with_repeat_options(
                policy,
                use_repeat_index,
                sorted_read_lens,
                io_options,
            )?,
        )),
        TypedLoadedIndex::Large(index) => Ok(TypedProductionIndex::Large(
            index.into_production_with_repeat_options(
                policy,
                use_repeat_index,
                sorted_read_lens,
                io_options,
            )?,
        )),
    }
}

/// Load the legacy small-index compatibility boundary and retain the decoded
/// ALT/haplotype section.
///
/// Production CLI dispatch uses [`load_typed_production_index_with_repeat_options`]
/// so `.ht2l` ownership never passes through this small-only API.
pub fn load_index(basename: impl AsRef<Path>) -> Result<LoadedIndex, IndexError> {
    let family = discover_index_file_family(basename)?;
    if family.format == IndexFormat::Large {
        return Err(IndexError::UnsupportedLargeIndex {
            basename: family.basename,
        });
    }
    load_index_family::<u32>(family)
}

fn load_index_family<I: IndexWord>(family: IndexFileFamily) -> Result<LoadedIndex<I>, IndexError> {
    load_index_family_with_io(family, IndexIoOptions::default())
}

fn load_index_family_with_io<I: IndexWord>(
    family: IndexFileFamily,
    io_options: IndexIoOptions,
) -> Result<LoadedIndex<I>, IndexError> {
    debug_assert_eq!(family.format.index_width(), I::WIDTH);
    let basename = family.basename;
    let extension = family.format.extension();
    let mut files = family.core_files.to_vec();

    let mapped_files = if io_options.memory_map {
        family
            .core_files
            .iter()
            .enumerate()
            .map(|(slot, path)| {
                (slot != 2)
                    .then(|| map_shared(path, io_options.memory_map_sweep))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let bytes = |slot: usize| {
        let mapped = mapped_files
            .get(slot)
            .and_then(Option::as_ref)
            .map(AsRef::as_ref);
        mapped
    };

    let (metadata, mut refnames, mut ftab) = read_index_metadata_from::<I>(&files[0], bytes(0))?;
    if let Some(ftab) = &mut ftab {
        ftab.offs = read_index_offsets_from::<I>(&files[1], &metadata, ftab.big_endian, bytes(1))?;
        ftab.post_read_init(&metadata)?;
    }
    let reference = read_reference_from::<I>(&files[2], &files[3], bytes(2), bytes(3))?;
    if !io_options.load_names {
        let count = reference
            .as_ref()
            .map_or(0, |reference| reference.ref_lens.len());
        refnames = (0..count).map(|index| index.to_string()).collect();
    }
    let local_indexes = read_local_indexes_from::<I>(&files[4], &files[5], bytes(4), bytes(5))?;
    let [seven_path, eight_path] = alt_index_paths(&basename, extension);
    let alt = load_alt_index_files::<I>(&seven_path, &eight_path)?;
    if alt.is_some() {
        files.push(seven_path);
        files.push(eight_path);
    }

    let mut index = IndexInfo {
        basename,
        extension,
        files,
        metadata,
        refnames,
        ftab,
        reference,
        local_indexes,
    };
    #[cfg(unix)]
    let _shared_files = if io_options.shared_memory {
        share_gfm_components(
            &mut index,
            &family.core_files[0],
            &family.core_files[1],
            Some(&family.core_files[3]),
        )?
    } else {
        #[cfg(test)]
        {
            Vec::new()
        }
        #[cfg(not(test))]
        {
            ()
        }
    };
    #[cfg(not(unix))]
    if io_options.shared_memory {
        return Err(IndexError::SharedMemory {
            name: "index".to_owned(),
            source: io::Error::new(
                io::ErrorKind::Unsupported,
                "shared-memory indexes require a Unix target",
            ),
        });
    }
    let ebwt_memory = crate::memory_tally::MemoryCharge::new(
        crate::memory_tally::EBWT_CAT,
        pristine_ebwt_tally_amount(&index),
    );
    Ok(LoadedIndex {
        index,
        alt,
        mapped_files,
        #[cfg(all(unix, test))]
        shared_files: _shared_files,
        ebwt_memory,
    })
}

fn pristine_ebwt_tally_amount<I: IndexWord>(index: &IndexInfo<I>) -> u64 {
    let mut amount = 0u64;
    if let Some(ftab) = &index.ftab {
        amount = amount.wrapping_add(pristine_gfm_tally_amount(ftab, I::WIDTH));
    }
    if let Some(locals) = &index.local_indexes {
        for local in locals.by_ref.iter().flatten().flatten() {
            if let Some(ftab) = &local.ftab {
                amount = amount.wrapping_add(pristine_gfm_tally_amount(ftab, 2));
            }
        }
    }
    amount
}

fn pristine_gfm_tally_amount<I>(ftab: &IndexFtab<I>, word_bytes: usize) -> u64 {
    let words = ftab
        .plen
        .len()
        .wrapping_add(ftab.rstarts.len().wrapping_mul(3))
        .wrapping_add(5)
        .wrapping_add(ftab.ftab.len())
        .wrapping_add(ftab.eftab.len())
        .wrapping_add(ftab.offs.len());
    // APtrWrap charges sizeof(T) * element count. The three z-offset ELists
    // charge element counts in pristine ds.h, while the GFM image is bytes.
    (words.wrapping_mul(word_bytes) as u64)
        .wrapping_add(ftab.gbwt.len() as u64)
        .wrapping_add(ftab.zoffs.len() as u64)
        .wrapping_add(ftab.zoffs.len() as u64)
        .wrapping_add(ftab.zoffs.len() as u64)
}

const LOCAL_INDEX_SIZE: u32 = (1 << 16) - (1 << 13);
const LOCAL_INDEX_OVERLAP: u32 = 1024;
const LOCAL_INDEX_INTERVAL: u32 = LOCAL_INDEX_SIZE - LOCAL_INDEX_OVERLAP;

fn normalize_basename(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    for suffix in [".1.ht2", ".1.ht2l", ".ht2", ".ht2l"] {
        if let Some(stripped) = text.strip_suffix(suffix) {
            return PathBuf::from(stripped);
        }
    }
    path.to_path_buf()
}

#[cfg(test)]
fn required_small_index_files(basename: &Path) -> Vec<PathBuf> {
    core_index_files(basename, IndexFormat::Small).to_vec()
}

fn repeat_index_basename(basename: &Path) -> PathBuf {
    let mut repeat_basename = basename.as_os_str().to_os_string();
    repeat_basename.push(".rep");
    PathBuf::from(repeat_basename)
}

fn required_repeat_index_files(basename: &Path, extension: &str) -> Vec<PathBuf> {
    [1, 2, 3, 4, 7, 8]
        .into_iter()
        .map(|number| PathBuf::from(format!("{}.{number}.{extension}", basename.display())))
        .collect()
}

#[cfg(test)]
fn required_small_repeat_index_files(basename: &Path) -> Vec<PathBuf> {
    required_repeat_index_files(basename, IndexFormat::Small.extension())
}

fn load_repeat_index<I: IndexWord>(
    index: &IndexInfo<I>,
    policy: RuntimeAltLoadPolicy,
    sorted_read_lens: &[usize],
    io_options: IndexIoOptions,
) -> Result<Option<LoadedRepeatIndex<I>>, IndexError> {
    let basename = repeat_index_basename(&index.basename);
    let files = required_repeat_index_files(&basename, index.extension);

    // C++ probes only `.rep.1`; without it the repeat index is considered absent.
    if !files[0].is_file() {
        return Ok(None);
    }

    let missing = files
        .iter()
        .filter(|path| !path.is_file())
        .cloned()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(IndexError::MissingRepeatIndexFiles { basename, missing });
    }

    // C++ memory-maps the repeat GFM primary/secondary files and the packed
    // repeat reference. The repeat reference metadata and ALT files retain
    // their ordinary stream-backed loading paths.
    let mapped_files = if io_options.memory_map {
        files[..4]
            .iter()
            .enumerate()
            .map(|(slot, path)| {
                (slot != 2)
                    .then(|| map_shared(path, io_options.memory_map_sweep))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let bytes = |slot: usize| {
        let mapped = mapped_files
            .get(slot)
            .and_then(Option::as_ref)
            .map(AsRef::as_ref);
        mapped
    };

    let seven_path = files[4].clone();
    let eight_path = files[5].clone();
    let alt = load_alt_index_files::<I>(&seven_path, &eight_path)?.ok_or_else(|| {
        IndexError::MissingAltIndexPair {
            seven_path: seven_path.clone(),
            eight_path,
        }
    })?;
    let runtime_alt =
        alt.build_runtime_alt_db(RuntimeAltLoadPolicy::new(policy.load_splice_sites, false))?;
    let seven = fs::read(&seven_path).map_err(|source| IndexError::Io {
        path: seven_path.clone(),
        source,
    })?;
    let repeat_lens =
        read_repeat_lens_with_word::<I>(&seven).map_err(|source| IndexError::RepeatCodec {
            seven_path: seven_path.clone(),
            source,
        })?;
    let include_repeat = select_repeat_groups(&repeat_lens, sorted_read_lens);
    let mut decoded =
        decode_repeat_section_with_word::<I>(&seven, &include_repeat).map_err(|source| {
            IndexError::RepeatCodec {
                seven_path: seven_path.clone(),
                source,
            }
        })?;
    let rstarts = index
        .ftab
        .as_ref()
        .map(|ftab| {
            ftab.rstarts
                .iter()
                .flat_map(|entry| entry.iter().copied())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    decoded
        .repeat_db
        .construct(&rstarts)
        .map_err(|source| IndexError::RepeatCodec {
            seven_path: seven_path.clone(),
            source,
        })?;
    let kmer_tables = load_repeat_kmer_tables::<I>(&seven_path, &seven, &decoded)?;
    let mut rfm = load_repeat_fm_index(
        &basename,
        index.extension,
        &files[0],
        &files[1],
        &decoded.include_repeat,
        &decoded.included_repeat_lens,
        bytes(0),
        bytes(1),
    )?;
    #[allow(unused_mut)]
    let mut reference = read_reference_with_include_from::<I>(
        &files[2],
        &files[3],
        Some(&decoded.include_repeat),
        bytes(2),
        bytes(3),
    )?
    .ok_or_else(|| format_error(&files[2], "repeat reference data is empty"))?;
    #[cfg(unix)]
    let _shared_files = if io_options.shared_memory {
        share_repeat_components(&mut rfm.groups, &mut reference, &files[3])?
    } else {
        #[cfg(test)]
        {
            Vec::new()
        }
        #[cfg(not(test))]
        {
            ()
        }
    };
    #[cfg(not(unix))]
    if io_options.shared_memory {
        return Err(IndexError::SharedMemory {
            name: "repeat index".to_owned(),
            source: io::Error::new(
                io::ErrorKind::Unsupported,
                "shared-memory indexes require a Unix target",
            ),
        });
    }

    Ok(Some(LoadedRepeatIndex {
        basename,
        files,
        alt,
        runtime_alt,
        decoded,
        kmer_tables,
        rfm,
        reference,
        mapped_files,
        #[cfg(all(unix, test))]
        shared_files: _shared_files,
    }))
}

fn load_repeat_kmer_tables<I: IndexWord>(
    seven_path: &Path,
    seven: &[u8],
    decoded: &DecodedRepeatSection<I>,
) -> Result<Vec<LoadedRepeatKmerTable<I>>, IndexError> {
    if decoded.kmer_tables.ranges.len() != decoded.include_repeat.len() {
        return Err(format_error(
            seven_path,
            format!(
                "repeat k-mer table count {} does not match include mask length {}",
                decoded.kmer_tables.ranges.len(),
                decoded.include_repeat.len()
            ),
        ));
    }

    let big_endian = matches!(decoded.endian, crate::alt::Endian::Big);
    let mut tables = Vec::with_capacity(
        decoded
            .include_repeat
            .iter()
            .filter(|&&include| include)
            .count(),
    );
    for (source_group, (range, &include)) in decoded
        .kmer_tables
        .ranges
        .iter()
        .zip(&decoded.include_repeat)
        .enumerate()
    {
        if !include {
            continue;
        }
        let mut cursor = Cursor::new(&seven[range.clone()]);
        let table = RB_KmerTable::<I>::from_reader(&mut cursor, big_endian).map_err(|source| {
            IndexError::RepeatKmerCodec {
                seven_path: seven_path.to_path_buf(),
                group: source_group,
                source,
            }
        })?;
        if cursor.position() as usize != range.len() {
            return Err(format_error(
                seven_path,
                format!(
                    "repeat k-mer table {source_group} consumed {} of {} bytes",
                    cursor.position(),
                    range.len()
                ),
            ));
        }
        let source_group_word = index_word_from_u64::<I>(
            seven_path,
            u64::try_from(source_group)
                .map_err(|_| format_error(seven_path, "repeat k-mer group does not fit u64"))?,
            "repeat k-mer source group",
        )?;
        tables.push(LoadedRepeatKmerTable {
            source_group: source_group_word,
            range: range.clone(),
            table,
        });
    }
    Ok(tables)
}

fn load_repeat_fm_index<I: IndexWord>(
    basename: &Path,
    extension: &'static str,
    primary_path: &Path,
    secondary_path: &Path,
    include_repeat: &[bool],
    routing_repeat_lens: &[(I, I)],
    mapped_primary: Option<&[u8]>,
    mapped_secondary: Option<&[u8]>,
) -> Result<LoadedRepeatFmIndex<I>, IndexError> {
    let primary_owned;
    let primary = if let Some(mapped) = mapped_primary {
        mapped
    } else {
        primary_owned = fs::read(primary_path).map_err(|source| IndexError::Io {
            path: primary_path.to_path_buf(),
            source,
        })?;
        primary_owned.as_slice()
    };
    let secondary_owned;
    let secondary = if let Some(mapped) = mapped_secondary {
        mapped
    } else {
        secondary_owned = fs::read(secondary_path).map_err(|source| IndexError::Io {
            path: secondary_path.to_path_buf(),
            source,
        })?;
        secondary_owned.as_slice()
    };
    let mut primary_cursor = Cursor::new(primary);
    let endian = read_endian_marker(primary_path, &mut primary_cursor)?;
    let mut secondary_cursor = Cursor::new(secondary);
    let secondary_endian = read_endian_marker(secondary_path, &mut secondary_cursor)?;
    if matches!(endian, Endian::Big) != matches!(secondary_endian, Endian::Big) {
        return Err(format_error(
            secondary_path,
            "repeat RFM secondary endian marker mismatch",
        ));
    }

    let version = read_i32(primary_path, &mut primary_cursor, endian)?;
    let group_count_word = read_index_word::<I>(primary_path, &mut primary_cursor, endian)?;
    let group_count = index_word_len(primary_path, group_count_word, "repeat RFM group count")?;
    if group_count == 0 {
        return Err(format_error(
            primary_path,
            "repeat RFM group count must be greater than zero",
        ));
    }
    if group_count != include_repeat.len() {
        return Err(format_error(
            primary_path,
            format!(
                "repeat RFM group count {group_count} does not match repeat include mask length {}",
                include_repeat.len()
            ),
        ));
    }
    let included_count = include_repeat.iter().filter(|&&include| include).count();
    if included_count != routing_repeat_lens.len() {
        return Err(format_error(
            primary_path,
            format!(
                "repeat RFM included group count {included_count} does not match routing lens count {}",
                routing_repeat_lens.len()
            ),
        ));
    }

    let mut file_repeat_lens = Vec::with_capacity(group_count);
    for _ in 0..group_count {
        file_repeat_lens.push((
            read_index_word::<I>(primary_path, &mut primary_cursor, endian)?,
            read_index_word::<I>(primary_path, &mut primary_cursor, endian)?,
        ));
    }
    let mut file_positions = Vec::with_capacity(group_count);
    for _ in 0..group_count {
        file_positions.push((
            read_u64(primary_path, &mut primary_cursor, endian)?,
            read_u64(primary_path, &mut primary_cursor, endian)?,
        ));
    }

    let mut primary_start = primary_cursor.position() as usize;
    let mut secondary_start = secondary_cursor.position() as usize;
    let mut ranges = Vec::with_capacity(group_count);
    for (group, &(primary_end, secondary_end)) in file_positions.iter().enumerate() {
        let primary_end = usize::try_from(primary_end).map_err(|_| {
            format_error(
                primary_path,
                format!("repeat RFM primary end offset {group} does not fit usize"),
            )
        })?;
        let secondary_end = usize::try_from(secondary_end).map_err(|_| {
            format_error(
                secondary_path,
                format!("repeat RFM secondary end offset {group} does not fit usize"),
            )
        })?;
        if primary_end < primary_start || primary_end > primary.len() {
            return Err(format_error(
                primary_path,
                format!(
                    "repeat RFM primary range {group} is {primary_start}..{primary_end} for file length {}",
                    primary.len()
                ),
            ));
        }
        if secondary_end < secondary_start || secondary_end > secondary.len() {
            return Err(format_error(
                secondary_path,
                format!(
                    "repeat RFM secondary range {group} is {secondary_start}..{secondary_end} for file length {}",
                    secondary.len()
                ),
            ));
        }
        ranges.push((primary_start..primary_end, secondary_start..secondary_end));
        primary_start = primary_end;
        secondary_start = secondary_end;
    }

    let mut groups = Vec::with_capacity(include_repeat.iter().filter(|&&include| include).count());
    for (source_group, ((primary_range, secondary_range), &include)) in
        ranges.into_iter().zip(include_repeat).enumerate()
    {
        if !include {
            continue;
        }

        let mut group_primary = Cursor::new(&primary[primary_range.clone()]);
        let header = read_gfm_header_payload::<I>(
            primary_path,
            &mut group_primary,
            endian,
            u32::try_from(version)
                .map_err(|_| format_error(primary_path, "negative repeat RFM version"))?,
        )?;
        let (metadata, refnames, mut ftab) =
            read_gfm_payload(primary_path, &mut group_primary, endian, header)?;
        if refnames.len() != 1 || ftab.as_ref().map_or(0, |ftab| ftab.plen.len()) != 1 {
            return Err(format_error(
                primary_path,
                format!(
                    "repeat RFM group {source_group} must contain exactly one reference name and length"
                ),
            ));
        }
        if group_primary.position() as usize != primary_range.len() {
            return Err(format_error(
                primary_path,
                format!(
                    "repeat RFM primary group {source_group} consumed {} of {} bytes",
                    group_primary.position(),
                    primary_range.len()
                ),
            ));
        }

        let mut group_secondary = Cursor::new(&secondary[secondary_range.clone()]);
        if let Some(ftab) = &mut ftab {
            ftab.offs = read_gfm_offsets(secondary_path, &mut group_secondary, &metadata, endian)?;
            ftab.post_read_init(&metadata)?;
        }
        if group_secondary.position() as usize != secondary_range.len() {
            return Err(format_error(
                secondary_path,
                format!(
                    "repeat RFM secondary group {source_group} consumed {} of {} bytes",
                    group_secondary.position(),
                    secondary_range.len()
                ),
            ));
        }

        let compact_group = groups.len();
        let source_group_word = index_word_from_u64::<I>(
            primary_path,
            u64::try_from(source_group)
                .map_err(|_| format_error(primary_path, "repeat RFM group does not fit u64"))?,
            "repeat RFM source group",
        )?;
        groups.push(LoadedRepeatFmGroup {
            source_group: source_group_word,
            repeat_lens: routing_repeat_lens[compact_group],
            primary_range,
            secondary_range,
            index: IndexInfo {
                basename: basename.to_path_buf(),
                extension,
                files: vec![primary_path.to_path_buf(), secondary_path.to_path_buf()],
                metadata,
                refnames,
                ftab,
                reference: None,
                local_indexes: None,
            },
        });
    }

    Ok(LoadedRepeatFmIndex {
        primary_path: primary_path.to_path_buf(),
        secondary_path: secondary_path.to_path_buf(),
        version,
        repeat_lens: routing_repeat_lens.to_vec(),
        file_repeat_lens,
        file_positions,
        groups,
    })
}

fn alt_index_paths(basename: &Path, extension: &str) -> [PathBuf; 2] {
    let mut seven_path = basename.as_os_str().to_os_string();
    seven_path.push(format!(".7.{extension}"));
    let mut eight_path = basename.as_os_str().to_os_string();
    eight_path.push(format!(".8.{extension}"));
    [PathBuf::from(seven_path), PathBuf::from(eight_path)]
}

#[cfg(test)]
fn large_index_files(basename: &Path) -> Vec<PathBuf> {
    (1..=8)
        .map(|number| index_file_path(basename, number, IndexFormat::Large))
        .collect()
}

fn core_index_files(basename: &Path, format: IndexFormat) -> [PathBuf; 6] {
    std::array::from_fn(|index| index_file_path(basename, index + 1, format))
}

fn index_file_path(basename: &Path, number: usize, format: IndexFormat) -> PathBuf {
    PathBuf::from(format!(
        "{}.{number}.{}",
        basename.display(),
        format.extension()
    ))
}

/// Load an explicit `.7`/`.8` pair; both absent is a legacy index, one absent is an error.
pub fn load_alt_index_files<I: IndexWord>(
    seven_path: impl AsRef<Path>,
    eight_path: impl AsRef<Path>,
) -> Result<Option<LoadedAltIndex<I>>, IndexError> {
    let seven_path = seven_path.as_ref().to_path_buf();
    let eight_path = eight_path.as_ref().to_path_buf();
    let seven_present = seven_path.is_file();
    let eight_present = eight_path.is_file();

    match (seven_present, eight_present) {
        (false, false) => return Ok(None),
        (true, false) => {
            return Err(IndexError::IncompleteAltIndexPair {
                present: seven_path,
                missing: eight_path,
            });
        }
        (false, true) => {
            return Err(IndexError::IncompleteAltIndexPair {
                present: eight_path,
                missing: seven_path,
            });
        }
        (true, true) => {}
    }

    let seven = fs::read(&seven_path).map_err(|source| IndexError::Io {
        path: seven_path.clone(),
        source,
    })?;
    let eight = fs::read(&eight_path).map_err(|source| IndexError::Io {
        path: eight_path.clone(),
        source,
    })?;
    let decoded =
        decode_alt_db_prefix::<I>(&seven, &eight).map_err(|source| IndexError::AltCodec {
            seven_path: seven_path.clone(),
            eight_path: eight_path.clone(),
            source,
        })?;

    Ok(Some(LoadedAltIndex {
        seven_path,
        eight_path,
        decoded,
    }))
}

fn read_index_metadata<I: IndexWord>(
    path: &Path,
) -> Result<(IndexMetadata<I>, Vec<String>, Option<IndexFtab<I>>), IndexError> {
    read_index_metadata_from(path, None)
}

fn read_index_metadata_from<I: IndexWord>(
    path: &Path,
    mapped: Option<&[u8]>,
) -> Result<(IndexMetadata<I>, Vec<String>, Option<IndexFtab<I>>), IndexError> {
    let owned;
    let bytes = if let Some(mapped) = mapped {
        mapped
    } else {
        owned = fs::read(path).map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        owned.as_slice()
    };
    let mut cursor = Cursor::new(bytes);
    let endian = read_endian_marker(path, &mut cursor)?;
    let version = read_u32(path, &mut cursor, endian)?;
    let header = read_gfm_header_payload::<I>(path, &mut cursor, endian, version)?;
    read_gfm_payload(path, &mut cursor, endian, header)
}

#[derive(Debug, Copy, Clone)]
struct GfmLayout {
    linear_fm: bool,
    gbwt_total_len: usize,
    ftab_len: usize,
    offs_len: usize,
}

#[derive(Debug)]
struct GfmGlobalBody<I: IndexWord> {
    n_frag: I,
    rstarts: Vec<[I; 3]>,
    gbwt: Vec<u8>,
    zoffs: Vec<I>,
    fchr: [I; 5],
    ftab: Vec<I>,
    eftab: Vec<I>,
    refnames: Vec<String>,
}

fn read_discovered_global_gfm_index<I: IndexWord>(
    family: IndexFileFamily,
) -> Result<DiscoveredGfmGlobalIndex<I>, IndexError> {
    let primary_path = family.core_files[0].clone();
    let secondary_path = family.core_files[1].clone();
    let bytes = fs::read(&primary_path).map_err(|source| IndexError::Io {
        path: primary_path.clone(),
        source,
    })?;
    let mut cursor = Cursor::new(bytes.as_slice());
    let endian = read_endian_marker(&primary_path, &mut cursor)?;
    let version = read_u32(&primary_path, &mut cursor, endian)?;
    let header = read_gfm_header_payload::<I>(&primary_path, &mut cursor, endian, version)?;
    let layout = gfm_layout(&primary_path, &header)?;
    let n_frag = read_index_word::<I>(&primary_path, &mut cursor, endian)?;
    let body = read_gfm_global_body(&primary_path, &mut cursor, endian, &header, &layout, n_frag)?;
    let offs = read_global_gfm_offsets::<I>(&secondary_path, endian, layout.offs_len)?;

    Ok(DiscoveredGfmGlobalIndex {
        family,
        index: GfmGlobalIndex {
            header,
            n_frag: body.n_frag,
            rstarts: body.rstarts,
            gbwt: body.gbwt,
            zoffs: body.zoffs,
            fchr: body.fchr,
            ftab: body.ftab,
            eftab: body.eftab,
            refnames: body.refnames,
            offs,
        },
    })
}

fn read_discovered_reference_index<I: IndexWord>(
    family: IndexFileFamily,
) -> Result<DiscoveredGfmReferenceIndex<I>, IndexError> {
    let path3 = family.core_files[2].clone();
    let path4 = family.core_files[3].clone();
    let bytes3 = fs::read(&path3).map_err(|source| IndexError::Io {
        path: path3.clone(),
        source,
    })?;
    let packed = fs::read(&path4).map_err(|source| IndexError::Io {
        path: path4.clone(),
        source,
    })?;

    let mut cursor = Cursor::new(bytes3.as_slice());
    let endian = read_endian_marker(&path3, &mut cursor)?;
    let record_count = read_index_word::<I>(&path3, &mut cursor, endian)?;
    let count = index_word_len(&path3, record_count, "reference record count")?;
    if count == 0 {
        return Err(format_error(&path3, "number of reference records is 0"));
    }
    let record_bytes = I::WIDTH
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_mul(count))
        .ok_or_else(|| format_error(&path3, "reference record byte count overflow"))?;
    require_bytes(&path3, &cursor, record_bytes, "reference records")?;

    let mut records = Vec::with_capacity(count);
    let mut unambiguous_len = 0u64;
    for index in 0..count {
        let off = read_index_word::<I>(&path3, &mut cursor, endian)?;
        let len = read_index_word::<I>(&path3, &mut cursor, endian)?;
        let mut first = [0u8; 1];
        cursor
            .read_exact(&mut first)
            .map_err(|source| IndexError::Io {
                path: path3.clone(),
                source,
            })?;
        if index == 0 && first[0] == 0 {
            return Err(format_error(
                &path3,
                "first reference record is not marked first",
            ));
        }
        unambiguous_len = unambiguous_len
            .checked_add(len.into_u64())
            .ok_or_else(|| format_error(&path3, "reference unambiguous length overflow"))?;
        records.push(GfmReferenceRecord {
            off,
            len,
            first: first[0] != 0,
        });
    }

    let packed_len = unambiguous_len
        .checked_add(3)
        .map(|value| value >> 2)
        .ok_or_else(|| format_error(&path4, "packed reference byte count overflow"))?;
    let packed_len = host_len(&path4, packed_len, "packed reference byte count")?;
    if packed.len() != packed_len {
        return Err(format_error(
            &path4,
            format!(
                "reference buffer has {} bytes; expected exactly {packed_len}",
                packed.len()
            ),
        ));
    }

    Ok(DiscoveredGfmReferenceIndex {
        family,
        reference: GfmReferenceIndex {
            endian: endian.word_endian(),
            record_count,
            records,
            packed,
        },
    })
}

fn read_discovered_local_gfm_indexes<I: IndexWord>(
    family: IndexFileFamily,
) -> Result<DiscoveredGfmLocalIndexes<I>, IndexError> {
    let path5 = family.core_files[4].clone();
    let path6 = family.core_files[5].clone();
    let bytes5 = fs::read(&path5).map_err(|source| IndexError::Io {
        path: path5.clone(),
        source,
    })?;
    let bytes6 = fs::read(&path6).map_err(|source| IndexError::Io {
        path: path6.clone(),
        source,
    })?;

    let mut primary = Cursor::new(bytes5.as_slice());
    let endian = read_endian_marker(&path5, &mut primary)?;
    let count = read_index_word::<I>(&path5, &mut primary, endian)?;
    let count_len = index_word_len(&path5, count, "local index count")?;
    let line_rate = read_i32(&path5, &mut primary, endian)?;
    let lines_per_side = read_i32(&path5, &mut primary, endian)?;
    let off_rate = read_i32(&path5, &mut primary, endian)?;
    let ftab_chars = read_i32(&path5, &mut primary, endian)?;
    let flags = read_i32(&path5, &mut primary, endian)?;

    let minimum_entry_bytes = I::WIDTH
        .checked_mul(3)
        .and_then(|value| value.checked_add(8))
        .and_then(|value| value.checked_mul(count_len))
        .ok_or_else(|| format_error(&path5, "local index minimum byte count overflow"))?;
    require_bytes(&path5, &primary, minimum_entry_bytes, "local index headers")?;

    let mut secondary = Cursor::new(bytes6.as_slice());
    let secondary_endian = read_endian_marker(&path6, &mut secondary)?;
    if matches!(secondary_endian, Endian::Big) != matches!(endian, Endian::Big) {
        return Err(format_error(
            &path6,
            "local secondary index endian marker mismatch",
        ));
    }

    let mut indexes = Vec::with_capacity(count_len);
    for _ in 0..count_len {
        indexes.push(read_one_local_gfm_index::<I>(
            &path5,
            &path6,
            &mut primary,
            &mut secondary,
            endian,
            line_rate,
            off_rate,
            ftab_chars,
        )?);
    }

    Ok(DiscoveredGfmLocalIndexes {
        family,
        local_indexes: GfmLocalIndexCollection {
            endian: endian.word_endian(),
            count,
            line_rate,
            lines_per_side,
            off_rate,
            ftab_chars,
            flags,
            indexes,
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn read_one_local_gfm_index<I: IndexWord>(
    path5: &Path,
    path6: &Path,
    primary: &mut Cursor<&[u8]>,
    secondary: &mut Cursor<&[u8]>,
    endian: Endian,
    line_rate: i32,
    off_rate: i32,
    ftab_chars: i32,
) -> Result<GfmLocalIndex<I>, IndexError> {
    let ref_id = read_index_word::<I>(path5, primary, endian)?;
    let local_offset = read_index_word::<I>(path5, primary, endian)?;
    let joined_offset = read_index_word::<I>(path5, primary, endian)?;
    let header = GfmLocalHeader {
        len: read_u16(path5, primary, endian)?,
        gbwt_len: read_u16(path5, primary, endian)?,
        num_nodes: read_u16(path5, primary, endian)?,
        eftab_len: read_u16(path5, primary, endian)?,
    };

    if header.len == 0 {
        return Ok(GfmLocalIndex {
            ref_id,
            local_offset,
            joined_offset,
            header,
            body: None,
        });
    }

    let n_pat = read_u16(path5, primary, endian)?;
    let plen = if endian.is_native() {
        read_native_index_words(path5, primary, usize::from(n_pat), "local plen")?
    } else {
        read_u16_words(path5, primary, endian, usize::from(n_pat), "local plen")?
    };
    let n_frag = read_u16(path5, primary, endian)?;
    let n_frag_len = usize::from(n_frag);
    let rstarts_words = n_frag_len
        .checked_mul(3)
        .ok_or_else(|| format_error(path5, "local rstarts entry count overflow"))?;
    let rstarts = if endian.is_native() {
        read_native_index_triples(path5, primary, n_frag_len, "local rstarts")?
    } else {
        require_u16_words(path5, primary, rstarts_words, "local rstarts")?;
        let mut rstarts = Vec::with_capacity(n_frag_len);
        for _ in 0..n_frag_len {
            rstarts.push([
                read_u16(path5, primary, endian)?,
                read_u16(path5, primary, endian)?,
                read_u16(path5, primary, endian)?,
            ]);
        }
        rstarts
    };

    let layout = local_gfm_layout(path5, header, line_rate, off_rate, ftab_chars)?;
    require_bytes(
        path5,
        primary,
        layout.gbwt_total_len,
        "local GBWT byte image",
    )?;
    let mut gbwt = vec![0; layout.gbwt_total_len];
    primary
        .read_exact(&mut gbwt)
        .map_err(|source| IndexError::Io {
            path: path5.to_path_buf(),
            source,
        })?;

    let zoffs_len = usize::from(read_u16(path5, primary, endian)?);
    let zoffs = read_u16_words(path5, primary, endian, zoffs_len, "local zOffs")?;
    let fchr = [
        read_u16(path5, primary, endian)?,
        read_u16(path5, primary, endian)?,
        read_u16(path5, primary, endian)?,
        read_u16(path5, primary, endian)?,
        read_u16(path5, primary, endian)?,
    ];
    let ftab = if endian.is_native() {
        read_native_index_words(path5, primary, layout.ftab_len, "local ftab")?
    } else {
        read_u16_words(path5, primary, endian, layout.ftab_len, "local ftab")?
    };
    let eftab_len = usize::from(header.eftab_len);
    let eftab = if endian.is_native() {
        read_native_index_words(path5, primary, eftab_len, "local eftab")?
    } else {
        read_u16_words(path5, primary, endian, eftab_len, "local eftab")?
    };
    let offs = if endian.is_native() {
        read_native_index_words(path6, secondary, layout.offs_len, "local offsets")?
    } else {
        read_u16_words(path6, secondary, endian, layout.offs_len, "local offsets")?
    };

    Ok(GfmLocalIndex {
        ref_id,
        local_offset,
        joined_offset,
        header,
        body: Some(GfmLocalBody {
            n_pat,
            plen,
            n_frag,
            rstarts,
            gbwt,
            zoffs,
            fchr,
            ftab,
            eftab,
            offs,
        }),
    })
}

fn read_gfm_payload<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    endian: Endian,
    header: GfmHeader<I>,
) -> Result<(IndexMetadata<I>, Vec<String>, Option<IndexFtab<I>>), IndexError> {
    let layout = gfm_layout(path, &header)?;
    let num_nodes =
        if header.num_nodes.into_u64() == 0 {
            index_word_from_u64::<I>(
                path,
                header.len.into_u64().checked_add(1).ok_or_else(|| {
                    format_error(path, "index numNodes sentinel overflows index_t")
                })?,
                "index numNodes sentinel",
            )?
        } else {
            header.num_nodes
        };
    let n_frag = read_index_word::<I>(path, cursor, endian)?;

    let metadata = IndexMetadata {
        len: header.len,
        gbwt_len: header.gbwt_len,
        num_nodes,
        line_rate: header.line_rate,
        off_rate: header.off_rate,
        ftab_chars: header.ftab_chars,
        eftab_len: header.eftab_len,
        linear_fm: layout.linear_fm,
        n_pat: header.n_pat,
        n_frag,
    };

    if cursor.position() as usize == cursor.get_ref().len() {
        return Ok((metadata, Vec::new(), None));
    }

    let body = read_gfm_global_body(path, cursor, endian, &header, &layout, n_frag)?;
    let refnames = body.refnames;
    let ftab = Some(IndexFtab {
        plen: header.plen,
        rstarts: body.rstarts,
        gbwt: body.gbwt,
        zoffs: body.zoffs,
        z_gbwt_byte_offs: Vec::new(),
        z_gbwt_bp_offs: Vec::new(),
        fchr: body.fchr,
        big_endian: matches!(endian, Endian::Big),
        ftab: body.ftab,
        eftab: body.eftab,
        offs: Vec::new(),
        #[cfg(all(unix, not(test)))]
        runtime_gbwt: None,
        #[cfg(all(unix, not(test)))]
        runtime_offs: None,
    });

    Ok((metadata, refnames, ftab))
}

#[derive(Debug, Copy, Clone)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn word_endian(self) -> WordEndian {
        match self {
            Self::Little => WordEndian::Little,
            Self::Big => WordEndian::Big,
        }
    }

    fn is_native(self) -> bool {
        matches!(self, Self::Little) == cfg!(target_endian = "little")
    }
}

fn read_endian_marker(path: &Path, cursor: &mut Cursor<&[u8]>) -> Result<Endian, IndexError> {
    let mut buffer = [0; 4];
    cursor
        .read_exact(&mut buffer)
        .map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    match buffer {
        [1, 0, 0, 0] => Ok(Endian::Little),
        [0, 0, 0, 1] => Ok(Endian::Big),
        _ => Err(format_error(path, "invalid HISAT2 endian marker")),
    }
}

fn read_u32(path: &Path, cursor: &mut Cursor<&[u8]>, endian: Endian) -> Result<u32, IndexError> {
    let mut buffer = [0; 4];
    cursor
        .read_exact(&mut buffer)
        .map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(match endian {
        Endian::Little => u32::from_le_bytes(buffer),
        Endian::Big => u32::from_be_bytes(buffer),
    })
}

fn read_u64(path: &Path, cursor: &mut Cursor<&[u8]>, endian: Endian) -> Result<u64, IndexError> {
    let mut buffer = [0; 8];
    cursor
        .read_exact(&mut buffer)
        .map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(match endian {
        Endian::Little => u64::from_le_bytes(buffer),
        Endian::Big => u64::from_be_bytes(buffer),
    })
}

fn read_index_word<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    endian: Endian,
) -> Result<I, IndexError> {
    let mut buffer = [0u8; 8];
    cursor
        .read_exact(&mut buffer[..I::WIDTH])
        .map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(I::decode(&buffer[..I::WIDTH], endian.word_endian()))
}

fn read_gfm_header_payload<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    endian: Endian,
    version: u32,
) -> Result<GfmHeader<I>, IndexError> {
    let len: I = read_index_word(path, cursor, endian)?;
    let gbwt_len: I = read_index_word(path, cursor, endian)?;
    let num_nodes: I = read_index_word(path, cursor, endian)?;
    let line_rate = read_i32(path, cursor, endian)?;
    let lines_per_side = read_i32(path, cursor, endian)?;
    let off_rate = read_i32(path, cursor, endian)?;
    let ftab_chars = read_i32(path, cursor, endian)?;
    let eftab_len: I = read_index_word(path, cursor, endian)?;
    let flags = read_i32(path, cursor, endian)?;
    let n_pat: I = read_index_word(path, cursor, endian)?;
    let plen_count = usize::try_from(n_pat.into_u64())
        .map_err(|_| format_error(path, "index nPat does not fit this platform"))?;
    let plen_bytes = plen_count
        .checked_mul(I::WIDTH)
        .ok_or_else(|| format_error(path, "index plen byte count overflow"))?;
    let position = usize::try_from(cursor.position())
        .map_err(|_| format_error(path, "index cursor position does not fit this platform"))?;
    let remaining = cursor.get_ref().len().saturating_sub(position);
    if plen_bytes > remaining {
        return Err(format_error(
            path,
            format!(
                "index plen requires {plen_bytes} bytes for {plen_count} entries; {remaining} bytes remain"
            ),
        ));
    }
    let plen = if endian.is_native() {
        read_native_index_words(path, cursor, plen_count, "plen")?
    } else {
        let mut plen = Vec::with_capacity(plen_count);
        for _ in 0..plen_count {
            plen.push(read_index_word(path, cursor, endian)?);
        }
        plen
    };

    Ok(GfmHeader {
        endian: endian.word_endian(),
        version,
        len,
        gbwt_len,
        num_nodes,
        line_rate,
        lines_per_side,
        off_rate,
        ftab_chars,
        eftab_len,
        flags,
        n_pat,
        plen,
    })
}

fn gfm_layout<I: IndexWord>(path: &Path, header: &GfmHeader<I>) -> Result<GfmLayout, IndexError> {
    let len = header.len.into_u64();
    let len_plus_one = len
        .checked_add(1)
        .ok_or_else(|| format_error(path, "index len + 1 overflow"))?;
    let serialized_gbwt_len = header.gbwt_len.into_u64();
    let linear_fm = serialized_gbwt_len == 0 || serialized_gbwt_len == len_plus_one;
    let gbwt_len = if serialized_gbwt_len == 0 {
        len_plus_one
    } else {
        serialized_gbwt_len
    };
    let num_nodes = if header.num_nodes.into_u64() == 0 {
        len_plus_one
    } else {
        header.num_nodes.into_u64()
    };

    let gbwt_chars_per_byte = if linear_fm { 4 } else { 2 };
    let gbwt_size = gbwt_len
        .checked_div(gbwt_chars_per_byte)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| format_error(path, "index GBWT size overflow"))?;
    let line_rate = u32::try_from(header.line_rate)
        .map_err(|_| format_error(path, "negative index lineRate"))?;
    let line_size = 1u64
        .checked_shl(line_rate)
        .ok_or_else(|| format_error(path, "index lineRate overflow"))?;
    let side_counter_words = if linear_fm { 4u64 } else { 6u64 };
    let side_counter_bytes = u64::try_from(I::WIDTH)
        .expect("index word width fits u64")
        .checked_mul(side_counter_words)
        .ok_or_else(|| format_error(path, "index side counter size overflow"))?;
    let side_gbwt_size = line_size
        .checked_sub(side_counter_bytes)
        .filter(|&value| value != 0)
        .ok_or_else(|| format_error(path, "invalid index side size"))?;
    let num_sides = gbwt_size.div_ceil(side_gbwt_size);
    let gbwt_total_len = num_sides
        .checked_mul(line_size)
        .ok_or_else(|| format_error(path, "index GBWT total length overflow"))?;

    let ftab_chars = u32::try_from(header.ftab_chars)
        .map_err(|_| format_error(path, "negative index ftabChars"))?;
    let ftab_bits = ftab_chars
        .checked_mul(2)
        .ok_or_else(|| format_error(path, "index ftab bit count overflow"))?;
    let ftab_len = 1u64
        .checked_shl(ftab_bits)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| format_error(path, "index ftab length overflow"))?;

    let offs_len = gfm_offsets_len(path, num_nodes, header.off_rate)?;

    Ok(GfmLayout {
        linear_fm,
        gbwt_total_len: host_len(path, gbwt_total_len, "GBWT total length")?,
        ftab_len: host_len(path, ftab_len, "ftab length")?,
        offs_len,
    })
}

fn local_gfm_layout(
    path: &Path,
    header: GfmLocalHeader,
    line_rate: i32,
    off_rate: i32,
    ftab_chars: i32,
) -> Result<GfmLayout, IndexError> {
    let len = u64::from(header.len);
    let len_plus_one = len
        .checked_add(1)
        .ok_or_else(|| format_error(path, "local index len + 1 overflow"))?;
    let serialized_gbwt_len = u64::from(header.gbwt_len);
    let linear_fm = serialized_gbwt_len == 0 || serialized_gbwt_len == len_plus_one;
    let gbwt_len = if serialized_gbwt_len == 0 {
        len_plus_one
    } else {
        serialized_gbwt_len
    };
    let num_nodes = if header.num_nodes == 0 {
        len_plus_one
    } else {
        u64::from(header.num_nodes)
    };

    let gbwt_chars_per_byte = if linear_fm { 4 } else { 2 };
    let gbwt_size = gbwt_len
        .checked_div(gbwt_chars_per_byte)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| format_error(path, "local index GBWT size overflow"))?;
    let line_rate = u32::try_from(line_rate)
        .map_err(|_| format_error(path, "negative local index lineRate"))?;
    let line_size = 1u64
        .checked_shl(line_rate)
        .ok_or_else(|| format_error(path, "local index lineRate overflow"))?;
    let side_counter_words = if linear_fm { 4u64 } else { 6u64 };
    let side_counter_bytes = 2u64
        .checked_mul(side_counter_words)
        .ok_or_else(|| format_error(path, "local index side counter size overflow"))?;
    let side_gbwt_size = line_size
        .checked_sub(side_counter_bytes)
        .filter(|&value| value != 0)
        .ok_or_else(|| format_error(path, "invalid local index side size"))?;
    let num_sides = gbwt_size.div_ceil(side_gbwt_size);
    let gbwt_total_len = num_sides
        .checked_mul(line_size)
        .ok_or_else(|| format_error(path, "local index GBWT total length overflow"))?;

    let ftab_chars = u32::try_from(ftab_chars)
        .map_err(|_| format_error(path, "negative local index ftabChars"))?;
    let ftab_bits = ftab_chars
        .checked_mul(2)
        .ok_or_else(|| format_error(path, "local index ftab bit count overflow"))?;
    let ftab_len = 1u64
        .checked_shl(ftab_bits)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| format_error(path, "local index ftab length overflow"))?;

    Ok(GfmLayout {
        linear_fm,
        gbwt_total_len: host_len(path, gbwt_total_len, "local GBWT total length")?,
        ftab_len: host_len(path, ftab_len, "local ftab length")?,
        offs_len: gfm_offsets_len(path, num_nodes, off_rate)?,
    })
}

fn gfm_offsets_len(path: &Path, num_nodes: u64, off_rate: i32) -> Result<usize, IndexError> {
    let off_rate =
        u32::try_from(off_rate).map_err(|_| format_error(path, "negative index offRate"))?;
    let interval = 1u64
        .checked_shl(off_rate)
        .ok_or_else(|| format_error(path, "index offRate overflow"))?;
    let rounded = num_nodes
        .checked_add(interval - 1)
        .ok_or_else(|| format_error(path, "index offsets length overflow"))?;
    host_len(path, rounded >> off_rate, "offsets length")
}

fn host_len(path: &Path, value: u64, field: &str) -> Result<usize, IndexError> {
    usize::try_from(value)
        .map_err(|_| format_error(path, format!("index {field} does not fit this platform")))
}

fn index_word_len<I: IndexWord>(path: &Path, value: I, field: &str) -> Result<usize, IndexError> {
    host_len(path, value.into_u64(), field)
}

fn index_word_from_u64<I: IndexWord>(
    path: &Path,
    value: u64,
    field: &str,
) -> Result<I, IndexError> {
    I::from_u64(value).ok_or_else(|| {
        format_error(
            path,
            format!("index {field} does not fit the selected index_t width"),
        )
    })
}

fn remaining_bytes(cursor: &Cursor<&[u8]>) -> Result<usize, IndexError> {
    let position = usize::try_from(cursor.position()).map_err(|_| {
        format_error(
            Path::new("<index>"),
            "index cursor position does not fit this platform",
        )
    })?;
    Ok(cursor.get_ref().len().saturating_sub(position))
}

fn require_bytes(
    path: &Path,
    cursor: &Cursor<&[u8]>,
    required: usize,
    field: &str,
) -> Result<(), IndexError> {
    let remaining = remaining_bytes(cursor)?;
    if required > remaining {
        return Err(format_error(
            path,
            format!("index {field} requires {required} bytes; {remaining} bytes remain"),
        ));
    }
    Ok(())
}

fn require_index_words<I: IndexWord>(
    path: &Path,
    cursor: &Cursor<&[u8]>,
    count: usize,
    field: &str,
) -> Result<(), IndexError> {
    let required = count
        .checked_mul(I::WIDTH)
        .ok_or_else(|| format_error(path, format!("index {field} byte count overflow")))?;
    require_bytes(path, cursor, required, field)
}

fn read_native_index_words<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    count: usize,
    field: &str,
) -> Result<Vec<I>, IndexError> {
    require_index_words::<I>(path, cursor, count, field)?;
    if std::mem::size_of::<I>() != I::WIDTH {
        return Err(format_error(path, "native index word width mismatch"));
    }
    let byte_count = count
        .checked_mul(I::WIDTH)
        .ok_or_else(|| format_error(path, format!("index {field} byte count overflow")))?;
    let start = usize::try_from(cursor.position())
        .map_err(|_| format_error(path, "index cursor position does not fit this platform"))?;
    let end = start
        .checked_add(byte_count)
        .ok_or_else(|| format_error(path, format!("index {field} byte range overflow")))?;
    let source = cursor
        .get_ref()
        .get(start..end)
        .ok_or_else(|| format_error(path, format!("index {field} validated range is missing")))?;
    let zero = I::from_u64(0).expect("sealed index word accepts zero");
    let mut values = vec![zero; count];
    if byte_count != 0 {
        // The destination is fully initialized, I is sealed to u16/u32/u64,
        // and the width check above proves the byte view covers the Vec exactly.
        let destination =
            unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), byte_count) };
        destination.copy_from_slice(source);
    }
    cursor.set_position(end as u64);
    Ok(values)
}

fn read_native_index_triples<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    count: usize,
    field: &str,
) -> Result<Vec<[I; 3]>, IndexError> {
    let word_count = count
        .checked_mul(3)
        .ok_or_else(|| format_error(path, format!("index {field} entry count overflow")))?;
    require_index_words::<I>(path, cursor, word_count, field)?;
    let byte_count = word_count
        .checked_mul(I::WIDTH)
        .ok_or_else(|| format_error(path, format!("index {field} byte count overflow")))?;
    if std::mem::size_of::<[I; 3]>()
        != I::WIDTH
            .checked_mul(3)
            .ok_or_else(|| format_error(path, "native index triple width overflow"))?
    {
        return Err(format_error(path, "native index triple width mismatch"));
    }
    let start = usize::try_from(cursor.position())
        .map_err(|_| format_error(path, "index cursor position does not fit this platform"))?;
    let end = start
        .checked_add(byte_count)
        .ok_or_else(|| format_error(path, format!("index {field} byte range overflow")))?;
    let source = cursor
        .get_ref()
        .get(start..end)
        .ok_or_else(|| format_error(path, format!("index {field} validated range is missing")))?;
    let zero = I::from_u64(0).expect("sealed index word accepts zero");
    let mut values = vec![[zero; 3]; count];
    if byte_count != 0 {
        // As above, the final typed storage is initialized before the raw copy.
        let destination =
            unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), byte_count) };
        destination.copy_from_slice(source);
    }
    cursor.set_position(end as u64);
    Ok(values)
}

fn read_index_words<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    endian: Endian,
    count: usize,
    field: &str,
) -> Result<Vec<I>, IndexError> {
    require_index_words::<I>(path, cursor, count, field)?;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        values.push(read_index_word(path, cursor, endian)?);
    }
    Ok(values)
}

fn require_u16_words(
    path: &Path,
    cursor: &Cursor<&[u8]>,
    count: usize,
    field: &str,
) -> Result<(), IndexError> {
    let required = count
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| format_error(path, format!("index {field} byte count overflow")))?;
    require_bytes(path, cursor, required, field)
}

fn read_u16_words(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    endian: Endian,
    count: usize,
    field: &str,
) -> Result<Vec<u16>, IndexError> {
    require_u16_words(path, cursor, count, field)?;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        values.push(read_u16(path, cursor, endian)?);
    }
    Ok(values)
}

fn read_gfm_global_body<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    endian: Endian,
    header: &GfmHeader<I>,
    layout: &GfmLayout,
    n_frag: I,
) -> Result<GfmGlobalBody<I>, IndexError> {
    let rstarts_len = index_word_len(path, n_frag, "nFrag")?;
    let rstarts_words = rstarts_len
        .checked_mul(3)
        .ok_or_else(|| format_error(path, "index rstarts entry count overflow"))?;
    let rstarts = if endian.is_native() {
        read_native_index_triples(path, cursor, rstarts_len, "rstarts")?
    } else {
        require_index_words::<I>(path, cursor, rstarts_words, "rstarts")?;
        let mut rstarts = Vec::with_capacity(rstarts_len);
        for _ in 0..rstarts_len {
            rstarts.push([
                read_index_word(path, cursor, endian)?,
                read_index_word(path, cursor, endian)?,
                read_index_word(path, cursor, endian)?,
            ]);
        }
        rstarts
    };

    require_bytes(path, cursor, layout.gbwt_total_len, "GBWT byte image")?;
    let mut gbwt = vec![0; layout.gbwt_total_len];
    cursor
        .read_exact(&mut gbwt)
        .map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let zoffs_len_word = read_index_word::<I>(path, cursor, endian)?;
    let zoffs_len = index_word_len(path, zoffs_len_word, "zOff count")?;
    let zoffs = read_index_words(path, cursor, endian, zoffs_len, "zOffs")?;

    let fchr = [
        read_index_word(path, cursor, endian)?,
        read_index_word(path, cursor, endian)?,
        read_index_word(path, cursor, endian)?,
        read_index_word(path, cursor, endian)?,
        read_index_word(path, cursor, endian)?,
    ];
    let ftab = if endian.is_native() {
        read_native_index_words(path, cursor, layout.ftab_len, "ftab")?
    } else {
        read_index_words(path, cursor, endian, layout.ftab_len, "ftab")?
    };
    let eftab_len = index_word_len(path, header.eftab_len, "eftab length")?;
    let eftab = if endian.is_native() {
        read_native_index_words(path, cursor, eftab_len, "eftab")?
    } else {
        read_index_words(path, cursor, endian, eftab_len, "eftab")?
    };
    let refnames = read_refnames(cursor);

    Ok(GfmGlobalBody {
        n_frag,
        rstarts,
        gbwt,
        zoffs,
        fchr,
        ftab,
        eftab,
        refnames,
    })
}

fn read_global_gfm_offsets<I: IndexWord>(
    path: &Path,
    expected_endian: Endian,
    offs_len: usize,
) -> Result<Vec<I>, IndexError> {
    let bytes = fs::read(path).map_err(|source| IndexError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut cursor = Cursor::new(bytes.as_slice());
    let endian = read_endian_marker(path, &mut cursor)?;
    if matches!(endian, Endian::Big) != matches!(expected_endian, Endian::Big) {
        return Err(format_error(path, "secondary index endian marker mismatch"));
    }
    if endian.is_native() {
        read_native_index_words(path, &mut cursor, offs_len, "offsets")
    } else {
        read_index_words(path, &mut cursor, endian, offs_len, "offsets")
    }
}

fn read_u16(path: &Path, cursor: &mut Cursor<&[u8]>, endian: Endian) -> Result<u16, IndexError> {
    let mut buffer = [0; 2];
    cursor
        .read_exact(&mut buffer)
        .map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(match endian {
        Endian::Little => u16::from_le_bytes(buffer),
        Endian::Big => u16::from_be_bytes(buffer),
    })
}

fn read_i32(path: &Path, cursor: &mut Cursor<&[u8]>, endian: Endian) -> Result<i32, IndexError> {
    Ok(read_u32(path, cursor, endian)? as i32)
}

fn read_refnames(cursor: &mut Cursor<&[u8]>) -> Vec<String> {
    let mut names = Vec::new();
    let mut current = String::new();
    let mut pos = cursor.position() as usize;
    while pos < cursor.get_ref().len() {
        let byte = cursor.get_ref()[pos];
        pos += 1;
        if byte == 0 {
            break;
        }
        if byte == b'\n' {
            names.push(std::mem::take(&mut current));
        } else {
            current.push(byte as char);
        }
    }
    cursor.set_position(pos as u64);
    if !current.is_empty() {
        names.push(current);
    }
    while names.last().is_some_and(|name| name.is_empty()) {
        names.pop();
    }
    names
}

fn read_index_offsets<I: IndexWord>(
    path: &Path,
    metadata: &IndexMetadata<I>,
    big_endian: bool,
) -> Result<Vec<I>, IndexError> {
    read_index_offsets_from(path, metadata, big_endian, None)
}

fn read_index_offsets_from<I: IndexWord>(
    path: &Path,
    metadata: &IndexMetadata<I>,
    big_endian: bool,
    mapped: Option<&[u8]>,
) -> Result<Vec<I>, IndexError> {
    let owned;
    let bytes = if let Some(mapped) = mapped {
        mapped
    } else {
        owned = fs::read(path).map_err(|source| IndexError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        owned.as_slice()
    };
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut cursor = Cursor::new(bytes);
    let endian = read_endian_marker(path, &mut cursor)?;
    if matches!(endian, Endian::Big) != big_endian {
        return Err(format_error(path, "secondary index endian marker mismatch"));
    }
    read_gfm_offsets(path, &mut cursor, metadata, endian)
}

fn read_small_index_offsets(
    path: &Path,
    metadata: &IndexMetadata,
    big_endian: bool,
) -> Result<Vec<u32>, IndexError> {
    read_index_offsets(path, metadata, big_endian)
}

fn read_gfm_offsets<I: IndexWord>(
    path: &Path,
    cursor: &mut Cursor<&[u8]>,
    metadata: &IndexMetadata<I>,
    endian: Endian,
) -> Result<Vec<I>, IndexError> {
    let offs_len = gfm_offsets_len(path, metadata.num_nodes.into_u64(), metadata.off_rate)?;
    if endian.is_native() {
        read_native_index_words(path, cursor, offs_len, "offsets")
    } else {
        read_index_words(path, cursor, endian, offs_len, "offsets")
    }
}

fn read_reference<I: IndexWord>(
    path3: &Path,
    path4: &Path,
) -> Result<Option<ReferenceInfo<I>>, IndexError> {
    read_reference_from(path3, path4, None, None)
}

fn read_reference_from<I: IndexWord>(
    path3: &Path,
    path4: &Path,
    mapped3: Option<&[u8]>,
    mapped4: Option<&[u8]>,
) -> Result<Option<ReferenceInfo<I>>, IndexError> {
    read_reference_with_include_from(path3, path4, None, mapped3, mapped4)
}

fn read_small_reference_with_include(
    path3: &Path,
    path4: &Path,
    included: Option<&[bool]>,
) -> Result<Option<ReferenceInfo>, IndexError> {
    read_reference_with_include::<u32>(path3, path4, included)
}

fn read_reference_with_include<I: IndexWord>(
    path3: &Path,
    path4: &Path,
    included: Option<&[bool]>,
) -> Result<Option<ReferenceInfo<I>>, IndexError> {
    read_reference_with_include_from(path3, path4, included, None, None)
}

fn read_reference_with_include_from<I: IndexWord>(
    path3: &Path,
    path4: &Path,
    included: Option<&[bool]>,
    mapped3: Option<&[u8]>,
    mapped4: Option<&[u8]>,
) -> Result<Option<ReferenceInfo<I>>, IndexError> {
    if !path3.is_file() || !path4.is_file() {
        return Ok(None);
    }
    let owned3;
    let bytes3 = if let Some(mapped) = mapped3 {
        mapped
    } else {
        owned3 = fs::read(path3).map_err(|source| IndexError::Io {
            path: path3.to_path_buf(),
            source,
        })?;
        owned3.as_slice()
    };
    let owned4;
    let bytes4 = if let Some(mapped) = mapped4 {
        mapped
    } else {
        owned4 = fs::read(path4).map_err(|source| IndexError::Io {
            path: path4.to_path_buf(),
            source,
        })?;
        owned4.as_slice()
    };
    if bytes3.is_empty() || bytes4.is_empty() {
        return Ok(None);
    }

    let mut cursor = Cursor::new(bytes3);
    let endian = read_endian_marker(path3, &mut cursor)?;
    let record_count_word = read_index_word::<I>(path3, &mut cursor, endian)?;
    let record_count = index_word_len(path3, record_count_word, "reference record count")?;
    if record_count == 0 {
        return Ok(None);
    }

    if let Some(included) = included
        && included.len() != record_count
    {
        return Err(format_error(
            path3,
            format!(
                "reference include mask length {} does not match record count {record_count}",
                included.len()
            ),
        ));
    }

    let mut records = Vec::with_capacity(record_count);
    let mut source_positions = Vec::with_capacity(record_count);
    let mut source_unambiguous = 0u64;
    for source_index in 0..record_count {
        let off = read_index_word::<I>(path3, &mut cursor, endian)?;
        let len = read_index_word::<I>(path3, &mut cursor, endian)?;
        let mut first = [0u8; 1];
        cursor
            .read_exact(&mut first)
            .map_err(|source| IndexError::Io {
                path: path3.to_path_buf(),
                source,
            })?;
        let record = ReferenceRecord {
            off,
            len,
            first: first[0] != 0,
        };
        let include = included.map_or(true, |mask| mask[source_index]);
        if include {
            source_positions.push(source_unambiguous);
            records.push(record);
        }
        source_unambiguous = source_unambiguous
            .checked_add(len.into_u64())
            .ok_or_else(|| format_error(path3, "source reference length overflow"))?;
    }

    if records.is_empty() {
        return Err(format_error(
            path3,
            "reference include mask excludes every record",
        ));
    }

    let mut ref_record_offsets = Vec::new();
    let mut ref_offsets = Vec::new();
    let mut ref_lens = Vec::new();
    let mut cumulative_unambiguous_offsets = Vec::with_capacity(records.len() + 1);
    let mut cumulative_reference_offsets = Vec::with_capacity(records.len() + 1);
    let mut cumulative_unambiguous = 0u64;
    let mut cumulative_text = 0u64;
    let mut refs_seen = 0usize;
    for (idx, record) in records.iter().enumerate() {
        if record.first {
            ref_record_offsets.push(idx);
            ref_offsets.push(index_word_from_u64(
                path3,
                cumulative_unambiguous,
                "reference packed offset",
            )?);
            if refs_seen > 0 {
                ref_lens.push(index_word_from_u64(
                    path3,
                    cumulative_text,
                    "reference text length",
                )?);
            }
            cumulative_text = 0;
            refs_seen += 1;
        } else if idx == 0 {
            return Err(format_error(
                path3,
                "first reference record is not marked first",
            ));
        }
        cumulative_unambiguous_offsets.push(index_word_from_u64(
            path3,
            cumulative_unambiguous,
            "cumulative unambiguous reference offset",
        )?);
        cumulative_reference_offsets.push(index_word_from_u64(
            path3,
            cumulative_text,
            "cumulative reference text offset",
        )?);
        cumulative_unambiguous = cumulative_unambiguous
            .checked_add(record.len.into_u64())
            .ok_or_else(|| format_error(path3, "reference unambiguous length overflow"))?;
        cumulative_text = cumulative_text
            .checked_add(record.off.into_u64())
            .and_then(|value| value.checked_add(record.len.into_u64()))
            .ok_or_else(|| format_error(path3, "reference text length overflow"))?;
    }
    ref_record_offsets.push(records.len());
    ref_offsets.push(index_word_from_u64(
        path3,
        cumulative_unambiguous,
        "reference packed offset",
    )?);
    ref_lens.push(index_word_from_u64(
        path3,
        cumulative_text,
        "reference text length",
    )?);
    cumulative_unambiguous_offsets.push(index_word_from_u64(
        path3,
        cumulative_unambiguous,
        "cumulative unambiguous reference cap",
    )?);
    cumulative_reference_offsets.push(index_word_from_u64(
        path3,
        cumulative_text,
        "cumulative reference text cap",
    )?);

    let source_bytes_needed = host_len(
        path4,
        source_unambiguous.div_ceil(4),
        "reference packed byte count",
    )?;
    if bytes4.len() < source_bytes_needed {
        return Err(format_error(
            path4,
            format!(
                "reference buffer has {} bytes; need {source_bytes_needed}",
                bytes4.len()
            ),
        ));
    }
    let buffer = if included.is_none() {
        if bytes4.len() != source_bytes_needed {
            return Err(format_error(
                path4,
                format!(
                    "reference buffer has {} bytes; expected exactly {source_bytes_needed}",
                    bytes4.len()
                ),
            ));
        }
        bytes4.to_vec()
    } else {
        if source_positions.len() != ref_lens.len() {
            return Err(format_error(
                path3,
                format!(
                    "selected reference records ({}) do not match selected reference sequences ({})",
                    source_positions.len(),
                    ref_lens.len()
                ),
            ));
        }
        let compact_len = host_len(
            path4,
            cumulative_unambiguous.div_ceil(4),
            "selected reference packed byte count",
        )?;
        let mut compact = vec![0u8; compact_len];
        let mut target_position = 0usize;
        for (&source_position, &reference_len) in source_positions.iter().zip(&ref_lens) {
            let source_position = host_len(path4, source_position, "reference source position")?;
            let reference_len = index_word_len(path4, reference_len, "reference length")?;
            for offset in 0..reference_len {
                let absolute = source_position.checked_add(offset).ok_or_else(|| {
                    format_error(path4, "selected reference source position overflow")
                })?;
                let byte = *bytes4.get(absolute >> 2).ok_or_else(|| {
                    format_error(path4, "selected reference source range exceeds .4 file")
                })?;
                let base = (byte >> ((absolute & 3) << 1)) & 3;
                compact[target_position >> 2] |= base << ((target_position & 3) << 1);
                target_position += 1;
            }
        }
        let expected_target = host_len(
            path4,
            cumulative_unambiguous,
            "selected reference base count",
        )?;
        if target_position != expected_target {
            return Err(format_error(
                path3,
                format!(
                    "selected reference copied {target_position} bases; expected {cumulative_unambiguous}"
                ),
            ));
        }
        compact
    };

    Ok(Some(ReferenceInfo {
        records,
        cumulative_unambiguous_offsets,
        cumulative_reference_offsets,
        ref_record_offsets,
        ref_offsets,
        ref_lens,
        buffer,
        #[cfg(all(unix, not(test)))]
        runtime_buffer: None,
    }))
}

fn read_local_indexes<I: IndexWord>(
    path5: &Path,
    path6: &Path,
) -> Result<Option<LocalIndexCollection<I>>, IndexError> {
    read_local_indexes_from(path5, path6, None, None)
}

fn read_local_indexes_from<I: IndexWord>(
    path5: &Path,
    path6: &Path,
    mapped5: Option<&[u8]>,
    mapped6: Option<&[u8]>,
) -> Result<Option<LocalIndexCollection<I>>, IndexError> {
    if mapped5.is_none() && mapped6.is_none() {
        return read_local_indexes_split_owned(path5, path6);
    }

    let owned5;
    let bytes5 = if let Some(mapped) = mapped5 {
        mapped
    } else {
        owned5 = fs::read(path5).map_err(|source| IndexError::Io {
            path: path5.to_path_buf(),
            source,
        })?;
        owned5.as_slice()
    };
    if bytes5.is_empty() {
        return Ok(None);
    }
    let owned6;
    let bytes6 = if let Some(mapped) = mapped6 {
        mapped
    } else {
        owned6 = fs::read(path6).map_err(|source| IndexError::Io {
            path: path6.to_path_buf(),
            source,
        })?;
        owned6.as_slice()
    };

    let mut primary = Cursor::new(bytes5);
    let endian = read_endian_marker(path5, &mut primary)?;
    let count = read_index_word::<I>(path5, &mut primary, endian)?;
    let count_len = index_word_len(path5, count, "local index count")?;
    let line_rate = read_i32(path5, &mut primary, endian)?;
    let _lines_per_side = read_i32(path5, &mut primary, endian)?;
    let off_rate = read_i32(path5, &mut primary, endian)?;
    let ftab_chars = read_i32(path5, &mut primary, endian)?;
    let _flags = read_i32(path5, &mut primary, endian)?;

    let mut secondary = Cursor::new(bytes6);
    if !bytes6.is_empty() {
        let secondary_endian = read_endian_marker(path6, &mut secondary)?;
        if matches!(secondary_endian, Endian::Big) != matches!(endian, Endian::Big) {
            return Err(format_error(
                path6,
                "local secondary index endian marker mismatch",
            ));
        }
    }

    let mut by_ref: Vec<Vec<Option<LocalIndex<I>>>> = Vec::new();
    for _ in 0..count_len {
        let local = read_one_local_index::<I>(
            path5,
            path6,
            &mut primary,
            Some(&mut secondary),
            endian,
            line_rate,
            off_rate,
            ftab_chars,
        )?;
        let ref_slot = index_word_len(path5, local.ref_id, "local reference id")?;
        let offset_slot = host_len(
            path5,
            local.local_offset.into_u64() / u64::from(LOCAL_INDEX_INTERVAL),
            "local offset slot",
        )?;
        if by_ref.len() <= ref_slot {
            by_ref.resize_with(ref_slot + 1, Vec::new);
        }
        if by_ref[ref_slot].len() <= offset_slot {
            by_ref[ref_slot].resize_with(offset_slot + 1, || None);
        }
        by_ref[ref_slot][offset_slot] = Some(local);
    }

    Ok(Some(LocalIndexCollection {
        count,
        line_rate,
        off_rate,
        ftab_chars,
        by_ref,
    }))
}

fn read_local_indexes_split_owned<I: IndexWord>(
    path5: &Path,
    path6: &Path,
) -> Result<Option<LocalIndexCollection<I>>, IndexError> {
    let bytes5 = fs::read(path5).map_err(|source| IndexError::Io {
        path: path5.to_path_buf(),
        source,
    })?;
    if bytes5.is_empty() {
        return Ok(None);
    }
    let mut primary = Cursor::new(bytes5.as_slice());
    let endian = read_endian_marker(path5, &mut primary)?;
    let count = read_index_word::<I>(path5, &mut primary, endian)?;
    let count_len = index_word_len(path5, count, "local index count")?;
    let line_rate = read_i32(path5, &mut primary, endian)?;
    let _lines_per_side = read_i32(path5, &mut primary, endian)?;
    let off_rate = read_i32(path5, &mut primary, endian)?;
    let ftab_chars = read_i32(path5, &mut primary, endian)?;
    let _flags = read_i32(path5, &mut primary, endian)?;

    let mut locals = Vec::with_capacity(count_len);
    for _ in 0..count_len {
        locals.push(read_one_local_index::<I>(
            path5,
            path6,
            &mut primary,
            None,
            endian,
            line_rate,
            off_rate,
            ftab_chars,
        )?);
    }
    drop(primary);
    drop(bytes5);

    let bytes6 = fs::read(path6).map_err(|source| IndexError::Io {
        path: path6.to_path_buf(),
        source,
    })?;
    let mut secondary = Cursor::new(bytes6.as_slice());
    if !bytes6.is_empty() {
        let secondary_endian = read_endian_marker(path6, &mut secondary)?;
        if matches!(secondary_endian, Endian::Big) != matches!(endian, Endian::Big) {
            return Err(format_error(
                path6,
                "local secondary index endian marker mismatch",
            ));
        }
    }
    for local in &mut locals {
        let Some(ftab) = &mut local.ftab else {
            continue;
        };
        let offs_len = local_offsets_len(&local.metadata)?;
        ftab.offs = if endian.is_native() {
            read_native_index_words(path6, &mut secondary, offs_len, "local offsets")?
        } else {
            let mut offs = Vec::with_capacity(offs_len);
            for _ in 0..offs_len {
                offs.push(read_u16(path6, &mut secondary, endian)?);
            }
            offs
        };
    }

    let mut by_ref: Vec<Vec<Option<LocalIndex<I>>>> = Vec::new();
    for local in locals {
        let ref_slot = index_word_len(path5, local.ref_id, "local reference id")?;
        let offset_slot = host_len(
            path5,
            local.local_offset.into_u64() / u64::from(LOCAL_INDEX_INTERVAL),
            "local offset slot",
        )?;
        if by_ref.len() <= ref_slot {
            by_ref.resize_with(ref_slot + 1, Vec::new);
        }
        if by_ref[ref_slot].len() <= offset_slot {
            by_ref[ref_slot].resize_with(offset_slot + 1, || None);
        }
        by_ref[ref_slot][offset_slot] = Some(local);
    }

    Ok(Some(LocalIndexCollection {
        count,
        line_rate,
        off_rate,
        ftab_chars,
        by_ref,
    }))
}

fn read_one_local_index<I: IndexWord>(
    path5: &Path,
    path6: &Path,
    primary: &mut Cursor<&[u8]>,
    secondary: Option<&mut Cursor<&[u8]>>,
    endian: Endian,
    line_rate: i32,
    off_rate: i32,
    ftab_chars: i32,
) -> Result<LocalIndex<I>, IndexError> {
    let ref_id = read_index_word::<I>(path5, primary, endian)?;
    let local_offset = read_index_word::<I>(path5, primary, endian)?;
    let joined_offset = read_index_word::<I>(path5, primary, endian)?;
    let len = read_u16(path5, primary, endian)?;
    let gbwt_len = read_u16(path5, primary, endian)?;
    let num_nodes = read_u16(path5, primary, endian)?;
    let eftab_len = read_u16(path5, primary, endian)?;

    let mut metadata = IndexMetadata {
        len,
        gbwt_len,
        num_nodes,
        line_rate,
        off_rate,
        ftab_chars,
        eftab_len,
        linear_fm: len + 1 == gbwt_len || gbwt_len == 0,
        n_pat: 0,
        n_frag: 0,
    };

    if len == 0 {
        return Ok(LocalIndex {
            ref_id,
            local_offset,
            joined_offset,
            metadata,
            ftab: None,
        });
    }

    metadata.n_pat = read_u16(path5, primary, endian)?;
    let plen = if endian.is_native() {
        read_native_index_words(path5, primary, usize::from(metadata.n_pat), "local plen")?
    } else {
        let mut plen = Vec::with_capacity(usize::from(metadata.n_pat));
        for _ in 0..metadata.n_pat {
            plen.push(read_u16(path5, primary, endian)?);
        }
        plen
    };
    metadata.n_frag = read_u16(path5, primary, endian)?;
    let rstarts_len = usize::from(metadata.n_frag);
    let rstarts = if endian.is_native() {
        read_native_index_triples(path5, primary, rstarts_len, "local rstarts")?
    } else {
        let mut rstarts = Vec::with_capacity(rstarts_len);
        for _ in 0..metadata.n_frag {
            rstarts.push([
                read_u16(path5, primary, endian)?,
                read_u16(path5, primary, endian)?,
                read_u16(path5, primary, endian)?,
            ]);
        }
        rstarts
    };

    let gbwt_total_len = local_gbwt_total_len(&metadata)?;
    let mut gbwt = vec![0; gbwt_total_len];
    primary
        .read_exact(&mut gbwt)
        .map_err(|source| IndexError::Io {
            path: path5.to_path_buf(),
            source,
        })?;

    let zoff_count = read_u16(path5, primary, endian)? as usize;
    let mut zoffs = Vec::with_capacity(zoff_count);
    for _ in 0..zoff_count {
        zoffs.push(read_u16(path5, primary, endian)?);
    }

    let mut fchr = [0u16; 5];
    for value in &mut fchr {
        *value = read_u16(path5, primary, endian)?;
    }

    let ftab_len = ftab_len(&metadata)?;
    let ftab = if endian.is_native() {
        read_native_index_words(path5, primary, ftab_len, "local ftab")?
    } else {
        let mut ftab = Vec::with_capacity(ftab_len);
        for _ in 0..ftab_len {
            ftab.push(read_u16(path5, primary, endian)?);
        }
        ftab
    };

    let eftab_len = usize::from(metadata.eftab_len);
    let eftab = if endian.is_native() {
        read_native_index_words(path5, primary, eftab_len, "local eftab")?
    } else {
        let mut eftab = Vec::with_capacity(eftab_len);
        for _ in 0..metadata.eftab_len {
            eftab.push(read_u16(path5, primary, endian)?);
        }
        eftab
    };

    let offs = if let Some(secondary) = secondary {
        let offs_len = local_offsets_len(&metadata)?;
        if endian.is_native() {
            read_native_index_words(path6, secondary, offs_len, "local offsets")?
        } else {
            let mut offs = Vec::with_capacity(offs_len);
            for _ in 0..offs_len {
                offs.push(read_u16(path6, secondary, endian)?);
            }
            offs
        }
    } else {
        Vec::new()
    };

    let mut ftab = IndexFtab {
        plen,
        rstarts,
        gbwt,
        zoffs,
        z_gbwt_byte_offs: Vec::new(),
        z_gbwt_bp_offs: Vec::new(),
        fchr,
        big_endian: matches!(endian, Endian::Big),
        ftab,
        eftab,
        offs,
        #[cfg(all(unix, not(test)))]
        runtime_gbwt: None,
        #[cfg(all(unix, not(test)))]
        runtime_offs: None,
    };
    ftab.post_read_init(&metadata)?;

    Ok(LocalIndex {
        ref_id,
        local_offset,
        joined_offset,
        metadata,
        ftab: Some(ftab),
    })
}

fn ftab_len(metadata: &IndexMetadata<u16>) -> Result<usize, IndexError> {
    if metadata.ftab_chars < 0 {
        return Err(format_error(Path::new("<index>"), "negative ftabChars"));
    }
    1usize
        .checked_shl((metadata.ftab_chars as u32) * 2)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| format_error(Path::new("<index>"), "index ftab length overflow"))
}

fn checked_mul(
    lhs: usize,
    rhs: usize,
    path: &Path,
    message: &'static str,
) -> Result<usize, IndexError> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| format_error(path, message))
}

fn local_offsets_len(metadata: &IndexMetadata<u16>) -> Result<usize, IndexError> {
    let sampled_space = u32::from(if metadata.linear_fm {
        if metadata.gbwt_len == 0 {
            metadata.len.saturating_add(1)
        } else {
            metadata.gbwt_len
        }
    } else {
        metadata.num_nodes
    });
    let off_rate = u32::try_from(metadata.off_rate)
        .map_err(|_| format_error(Path::new("<index>"), "negative local index offRate"))?;
    Ok(((sampled_space.saturating_add((1u32 << off_rate) - 1)) >> off_rate) as usize)
}

fn local_gbwt_total_len(metadata: &IndexMetadata<u16>) -> Result<usize, IndexError> {
    gbwt_total_len_for_word_size(metadata, 2)
}

fn gbwt_total_len_for_word_size(
    metadata: &IndexMetadata<u16>,
    word_size: usize,
) -> Result<usize, IndexError> {
    let gbwt_len = if metadata.gbwt_len == 0 {
        usize::from(metadata.len) + 1
    } else {
        usize::from(metadata.gbwt_len)
    };
    let gbwt_sz = if metadata.linear_fm {
        gbwt_len / 4 + 1
    } else {
        gbwt_len / 2 + 1
    };
    let line_sz = 1usize
        .checked_shl(metadata.line_rate as u32)
        .ok_or_else(|| format_error(Path::new("<index>"), "index line rate overflow"))?;
    let side_gbwt_sz = if metadata.linear_fm {
        line_sz.checked_sub(4 * word_size)
    } else {
        line_sz.checked_sub(6 * word_size)
    }
    .ok_or_else(|| format_error(Path::new("<index>"), "invalid index side size"))?;
    let num_sides = gbwt_sz.div_ceil(side_gbwt_sz);
    checked_mul(
        num_sides,
        line_sz,
        Path::new("<index>"),
        "index gbwt size overflow",
    )
}

fn format_error(path: &Path, message: impl Into<String>) -> IndexError {
    IndexError::Format {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::alt::{Alt, AltDb, AltFile, AltType, Endian as AltEndian, Haplotype, encode_alt_db};

    use super::*;

    #[test]
    fn native_bulk_words_and_triples_write_final_initialized_storage_for_all_widths() {
        fn assert_words<I: IndexWord>(values: &[u64]) {
            let expected = values
                .iter()
                .copied()
                .map(|value| I::from_u64(value).unwrap())
                .collect::<Vec<_>>();
            let mut bytes = Vec::new();
            for &value in &expected {
                let native = value.into_u64().to_ne_bytes();
                let start = if cfg!(target_endian = "little") {
                    0
                } else {
                    native.len() - I::WIDTH
                };
                bytes.extend_from_slice(&native[start..start + I::WIDTH]);
            }
            let mut cursor = Cursor::new(bytes.as_slice());
            let actual = read_native_index_words::<I>(
                Path::new("native-words"),
                &mut cursor,
                expected.len(),
                "fixture",
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(cursor.position() as usize, bytes.len());
        }

        assert_words::<u16>(&[0, 1, 0x1234, u16::MAX.into()]);
        assert_words::<u32>(&[0, 1, 0x1234_5678, u32::MAX.into()]);
        assert_words::<u64>(&[0, 1, 0x1234_5678_9abc_def0, u64::MAX]);

        let expected = [[1u32, 2, 3], [0x1020_3040, u32::MAX, 7]];
        let mut bytes = Vec::new();
        for triple in expected {
            for value in triple {
                bytes.extend_from_slice(&value.to_ne_bytes());
            }
        }
        let mut cursor = Cursor::new(bytes.as_slice());
        assert_eq!(
            read_native_index_triples::<u32>(
                Path::new("native-triples"),
                &mut cursor,
                expected.len(),
                "fixture triples",
            )
            .unwrap(),
            expected
        );
        assert_eq!(cursor.position() as usize, bytes.len());
    }

    #[test]
    fn native_bulk_preflight_rejects_truncation_before_touching_cursor_or_storage() {
        let path = Path::new("native-truncated");
        let bytes = [0u8; 7];
        let mut words = Cursor::new(bytes.as_slice());
        let error = read_native_index_words::<u32>(path, &mut words, 2, "words").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires 8 bytes; 7 bytes remain")
        );
        assert_eq!(words.position(), 0);

        let mut triples = Cursor::new(bytes.as_slice());
        let error = read_native_index_triples::<u16>(path, &mut triples, 2, "triples").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires 12 bytes; 7 bytes remain")
        );
        assert_eq!(triples.position(), 0);
    }

    #[test]
    fn post_read_init_derives_cpp_zoff_arrays_for_all_runtime_word_widths() {
        fn assert_offsets<I: IndexWord>(
            linear_fm: bool,
            line_rate: i32,
            zoffs: &[u64],
            expected_bytes: &[u64],
            expected_bp: &[i32],
        ) {
            let word = |value| I::from_u64(value).unwrap();
            let metadata = IndexMetadata {
                len: word(zoffs.iter().copied().max().unwrap_or(0)),
                gbwt_len: word(zoffs.iter().copied().max().unwrap_or(0) + 1),
                num_nodes: word(zoffs.iter().copied().max().unwrap_or(0) + 1),
                line_rate,
                off_rate: 0,
                ftab_chars: 1,
                eftab_len: word(0),
                linear_fm,
                n_pat: word(1),
                n_frag: word(1),
            };
            let mut ftab = IndexFtab {
                plen: vec![metadata.len],
                rstarts: vec![[word(0); 3]],
                gbwt: Vec::new(),
                zoffs: zoffs.iter().copied().map(word).collect(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [word(0); 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs: Vec::new(),
            };

            ftab.post_read_init(&metadata).unwrap();

            assert_eq!(
                ftab.z_gbwt_byte_offs
                    .iter()
                    .copied()
                    .map(IndexWord::into_u64)
                    .collect::<Vec<_>>(),
                expected_bytes
            );
            assert_eq!(ftab.z_gbwt_bp_offs, expected_bp);
            assert_eq!(ftab.zoffs.len(), ftab.z_gbwt_byte_offs.len());
            assert_eq!(ftab.zoffs.len(), ftab.z_gbwt_bp_offs.len());

            let clone = ftab.clone();
            assert_eq!(clone, ftab);
            if !clone.z_gbwt_bp_offs.is_empty() {
                let mut changed = clone;
                changed.z_gbwt_bp_offs[0] = (changed.z_gbwt_bp_offs[0] + 1) & 3;
                assert_ne!(changed, ftab);
            }
        }

        assert_offsets::<u16>(
            true,
            6,
            &[0, 3, 4, 223, 224],
            &[0, 0, 1, 55, 64],
            &[0, 3, 0, 3, 0],
        );
        assert_offsets::<u32>(
            false,
            6,
            &[0, 3, 4, 79, 80],
            &[0, 0, 1, 19, 64],
            &[0, 3, 0, 3, 0],
        );

        let high_side = u64::from(u32::MAX) / 128 + 2;
        let high_zoff = high_side * 160 + 3;
        assert_offsets::<u64>(
            false,
            7,
            &[159, 160, high_zoff],
            &[39, 128, high_side * 128],
            &[3, 0, 3],
        );
    }

    #[cfg(unix)]
    fn unique_sysv_test_key(label: &str) -> Vec<u8> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        format!("hisat2-rs-sysv-test-{label}-{}-{nonce}", std::process::id()).into_bytes()
    }

    #[cfg(unix)]
    fn remove_sysv_test_key(key_name: &[u8]) {
        let key = cxx_hash_string(key_name) as libc::key_t;
        let id = unsafe { libc::shmget(key, 0, 0) };
        if id >= 0 {
            let _ = unsafe { libc::shmctl(id, libc::IPC_RMID, std::ptr::null_mut()) };
        }
    }

    #[cfg(unix)]
    #[test]
    fn sysv_shared_payload_is_private_and_concurrent_followers_see_complete_bytes() {
        const THREADS: usize = 8;
        let key_name = unique_sysv_test_key("concurrent");
        let payload = vec![0x5au8; 256 * 1024];
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let mut workers = Vec::new();

        for _ in 0..THREADS {
            let key_name = key_name.clone();
            let payload = payload.clone();
            let barrier = std::sync::Arc::clone(&barrier);
            workers.push(std::thread::spawn(move || {
                barrier.wait();
                let shared = sysv_share_payload(&key_name, &payload, "test").unwrap();
                assert_eq!(shared.as_ref(), payload);
                shared
            }));
        }
        let shared = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();

        let id = unsafe { libc::shmget(cxx_hash_string(&key_name) as libc::key_t, 0, 0) };
        assert!(id >= 0);
        let mut status = std::mem::MaybeUninit::<libc::shmid_ds>::zeroed();
        assert_eq!(
            unsafe { libc::shmctl(id, libc::IPC_STAT, status.as_mut_ptr()) },
            0
        );
        let status = unsafe { status.assume_init() };
        assert_eq!(status.shm_perm.mode & 0o777, 0o600);
        drop(shared);
        remove_sysv_test_key(&key_name);
    }

    #[cfg(unix)]
    #[test]
    fn sysv_shared_payload_replaces_same_sized_content_mismatch() {
        let key_name = unique_sysv_test_key("fingerprint");
        let first = sysv_share_payload(&key_name, b"first-payload", "test").unwrap();
        assert_eq!(first.as_ref(), b"first-payload");
        drop(first);

        let second = sysv_share_payload(&key_name, b"other-payload", "test").unwrap();
        assert_eq!(second.as_ref(), b"other-payload");
        drop(second);
        remove_sysv_test_key(&key_name);
    }

    #[cfg(unix)]
    #[test]
    fn sysv_shared_payload_recovers_when_initializing_creator_is_dead() {
        let key_name = unique_sysv_test_key("dead-creator");
        let payload = b"recovered";
        let header_offset =
            align_up(payload.len(), std::mem::align_of::<SysvSharedHeader>()).unwrap();
        let segment_len = header_offset + std::mem::size_of::<SysvSharedHeader>();
        let key = cxx_hash_string(&key_name) as libc::key_t;
        let id =
            unsafe { libc::shmget(key, segment_len, libc::IPC_CREAT | libc::IPC_EXCL | 0o600) };
        assert!(id >= 0);
        let address = unsafe { libc::shmat(id, std::ptr::null(), 0) };
        assert_ne!(address as isize, -1);
        unsafe {
            std::ptr::write(
                address
                    .cast::<u8>()
                    .add(header_offset)
                    .cast::<SysvSharedHeader>(),
                SysvSharedHeader {
                    state: std::sync::atomic::AtomicU32::new(SHMEM_INITIALIZING),
                    magic: SHMEM_MAGIC,
                    creator_pid: libc::pid_t::MAX,
                    reserved: 0,
                    key_fingerprint: shared_fingerprint(&key_name),
                    payload_fingerprint: shared_fingerprint(payload),
                },
            );
            libc::shmdt(address);
        }

        let shared = sysv_share_payload(&key_name, payload, "test").unwrap();
        assert_eq!(shared.as_ref(), payload);
        drop(shared);
        remove_sysv_test_key(&key_name);
    }

    #[cfg(unix)]
    #[test]
    fn local_shmem_keeps_equal_sized_distinct_payloads_owned_and_unaliased() {
        let local = |local_offset, gbwt: Vec<u8>, offs: Vec<u16>| LocalIndex {
            ref_id: 0,
            local_offset,
            joined_offset: local_offset,
            metadata: IndexMetadata {
                len: 3,
                gbwt_len: 4,
                num_nodes: 0,
                line_rate: 6,
                off_rate: 1,
                ftab_chars: 1,
                eftab_len: 0,
                linear_fm: true,
                n_pat: 0,
                n_frag: 0,
            },
            ftab: Some(IndexFtab {
                plen: Vec::new(),
                rstarts: Vec::new(),
                gbwt,
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs,
            }),
        };
        let mut index = test_index(None);
        index.local_indexes = Some(LocalIndexCollection {
            count: 2,
            line_rate: 6,
            off_rate: 1,
            ftab_chars: 1,
            by_ref: vec![vec![
                Some(local(0, vec![1, 2, 3, 4], vec![11, 13])),
                Some(local(LOCAL_INDEX_INTERVAL, vec![9, 8, 7, 6], vec![17, 19])),
            ]],
        });

        let retained = share_gfm_components(
            &mut index,
            Path::new("/tmp/global.1.ht2"),
            Path::new("/tmp/global.2.ht2"),
            None,
        )
        .unwrap();
        assert!(retained.is_empty(), "local payloads must not enter SysV");

        let first = index.local_index(0, 0).unwrap().ftab().unwrap();
        let second = index
            .local_index(0, LOCAL_INDEX_INTERVAL)
            .unwrap()
            .ftab()
            .unwrap();
        assert_eq!(first.runtime_gbwt(), [1, 2, 3, 4]);
        assert_eq!(second.runtime_gbwt(), [9, 8, 7, 6]);
        assert_eq!(first.runtime_off(1, 2), Some(13));
        assert_eq!(second.runtime_off(1, 2), Some(19));
        assert_ne!(first.runtime_gbwt(), second.runtime_gbwt());
        assert_ne!(first.runtime_off(0, 2), second.runtime_off(0, 2));
    }

    #[cfg(unix)]
    #[test]
    fn repeat_shmem_keeps_equal_sized_distinct_group_payloads_owned_and_unaliased() {
        let group = |source_group, gbwt: Vec<u8>, offs: Vec<u32>| {
            let mut index = test_index(None);
            index.ftab = Some(IndexFtab {
                plen: vec![1],
                rstarts: Vec::new(),
                gbwt,
                zoffs: Vec::new(),
                z_gbwt_byte_offs: Vec::new(),
                z_gbwt_bp_offs: Vec::new(),
                fchr: [0; 5],
                big_endian: false,
                ftab: Vec::new(),
                eftab: Vec::new(),
                offs,
            });
            LoadedRepeatFmGroup {
                source_group,
                repeat_lens: (20, 40),
                primary_range: 0..4,
                secondary_range: 0..4,
                index,
            }
        };
        let mut groups = vec![
            group(0, vec![1, 2, 3, 4], vec![11, 13]),
            group(1, vec![9, 8, 7, 6], vec![17, 19]),
        ];
        let mut reference = ReferenceInfo::from_sequences(vec![b"ACGT".to_vec()]);
        let reference_path = temp_dir().join("repeat.4.ht2");

        let retained =
            share_repeat_components(&mut groups, &mut reference, &reference_path).unwrap();

        assert_eq!(
            retained.len(),
            1,
            "only the repeat reference may enter SysV"
        );
        let first = groups[0].index.ftab.as_ref().unwrap();
        let second = groups[1].index.ftab.as_ref().unwrap();
        assert_eq!(first.runtime_gbwt(), [1, 2, 3, 4]);
        assert_eq!(second.runtime_gbwt(), [9, 8, 7, 6]);
        assert_eq!(first.runtime_off(1, 4), Some(13));
        assert_eq!(second.runtime_off(1, 4), Some(19));
        assert_ne!(first.runtime_gbwt(), second.runtime_gbwt());
        assert_ne!(first.runtime_off(0, 4), second.runtime_off(0, 4));
    }

    #[test]
    fn genome_reference_maps_count_length_and_base_codes() {
        let index = test_index(Some(ReferenceInfo::from_sequences(vec![
            b"ACGT".to_vec(),
            b"TG".to_vec(),
        ])));

        assert_eq!(GenomeReference::reference_count(&index), 2);
        assert_eq!(GenomeReference::approximate_len(&index, 0), 4);
        assert_eq!(GenomeReference::approximate_len(&index, 1), 2);
        assert_eq!(GenomeReference::approximate_len(&index, u64::MAX), 0);
        assert_eq!(GenomeReference::base(&index, 0, 0), 0);
        assert_eq!(GenomeReference::base(&index, 0, 1), 1);
        assert_eq!(GenomeReference::base(&index, 0, 2), 2);
        assert_eq!(GenomeReference::base(&index, 0, 3), 3);
        assert_eq!(GenomeReference::base(&index, 0, 4), 4);
        assert_eq!(GenomeReference::base(&index, u64::MAX, 0), 4);
        assert_eq!(GenomeReference::base(&index, 0, u64::MAX), 4);
    }

    #[test]
    fn genome_reference_stretch_preserves_gaps_and_exact_length() {
        let mut reference = ReferenceInfo::from_sequences(vec![b"ACGTAC".to_vec()]);
        reference.records = vec![
            ReferenceRecord {
                off: 2,
                len: 4,
                first: true,
            },
            ReferenceRecord {
                off: 2,
                len: 2,
                first: false,
            },
        ];
        reference.cumulative_unambiguous_offsets = vec![0, 4, 6];
        reference.cumulative_reference_offsets = vec![0, 6, 10];
        reference.ref_record_offsets = vec![0, 2];
        reference.ref_lens = vec![10];
        let index = test_index(Some(reference));

        let stretch = GenomeReference::stretch(&index, 0, 0, 12);
        assert_eq!(stretch, vec![4, 4, 0, 1, 2, 3, 4, 4, 0, 1, 4, 4]);
        assert_eq!(stretch.len(), 12);
        assert!(stretch.iter().all(|base| *base <= 4));
        assert_eq!(GenomeReference::stretch(&index, 0, 9, 4), vec![1, 4, 4, 4]);
        assert_eq!(GenomeReference::stretch(&index, u64::MAX, 0, 3), vec![4; 3]);
        assert_eq!(GenomeReference::stretch(&index, 0, u64::MAX, 2), vec![4; 2]);
    }

    #[test]
    fn genome_reference_stretch_into_reuses_caller_capacity() {
        let sequence = (0..128).map(|index| b"ACGT"[index % 4]).collect::<Vec<_>>();
        let index = test_index(Some(ReferenceInfo::from_sequences(vec![sequence])));
        let mut destination = Vec::new();

        GenomeReference::stretch_into(&index, 0, 0, 96, &mut destination);
        let pointer = destination.as_ptr();
        let capacity = destination.capacity();
        assert!(capacity >= 96);
        assert_eq!(destination.len(), 96);
        assert_eq!(&destination[..8], &[0, 1, 2, 3, 0, 1, 2, 3]);

        GenomeReference::stretch_into(&index, 0, 16, 96, &mut destination);
        assert_eq!(destination.as_ptr(), pointer);
        assert_eq!(destination.capacity(), capacity);
        assert_eq!(&destination[..8], &[0, 1, 2, 3, 0, 1, 2, 3]);

        GenomeReference::stretch_into(&index, 0, 8, 32, &mut destination);
        assert_eq!(destination.as_ptr(), pointer);
        assert_eq!(destination.capacity(), capacity);
        assert_eq!(destination.len(), 32);

        let mut appended = vec![9, 8];
        GenomeReference::stretch_append(&index, 0, 1, 8, &mut appended);
        assert_eq!(appended, vec![9, 8, 1, 2, 3, 0, 1, 2, 3, 0]);

        GenomeReference::stretch_into(&index, u64::MAX, 0, 24, &mut destination);
        assert_eq!(destination.as_ptr(), pointer);
        assert_eq!(destination.capacity(), capacity);
        assert_eq!(destination, vec![4; 24]);
    }

    #[test]
    fn genome_reference_stretch_into_matches_cxx_binary_search_and_packed_decode() {
        let mut reference =
            ReferenceInfo::from_sequences(vec![(0..80).map(|index| b"ACGT"[index % 4]).collect()]);
        reference.records = (0..20)
            .map(|index| ReferenceRecord {
                off: u32::from(index % 3 == 0),
                len: 4,
                first: index == 0,
            })
            .collect();
        reference.ref_record_offsets = vec![0, reference.records.len()];
        reference.ref_lens = vec![87];
        reference.cumulative_unambiguous_offsets = (0..=20).map(|index| index * 4).collect();
        let mut cumulative_text = 0u32;
        reference.cumulative_reference_offsets = Vec::with_capacity(21);
        for record in &reference.records {
            reference.cumulative_reference_offsets.push(cumulative_text);
            cumulative_text += record.off + record.len;
        }
        reference.cumulative_reference_offsets.push(cumulative_text);
        let index = test_index(Some(reference));

        let expected = GenomeReference::stretch(&index, 0, 55, 28);
        let mut actual = Vec::new();
        GenomeReference::stretch_into(&index, 0, 55, 28, &mut actual);
        let mut slice_storage = [9; 30];
        GenomeReference::stretch_into_slice(&index, 0, 55, &mut slice_storage[1..29]);

        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 28);
        assert!(actual.contains(&4));
        assert_eq!(&slice_storage[1..29], expected);
        assert_eq!(slice_storage[0], 9);
        assert_eq!(slice_storage[29], 9);
    }

    #[test]
    fn u64_reference_access_preserves_high_offsets_lengths_bases_and_stretches() {
        let high_offset = u64::from(u32::MAX) + 33;
        let reference = ReferenceInfo::<u64> {
            records: vec![ReferenceRecord {
                off: high_offset,
                len: 4,
                first: true,
            }],
            cumulative_unambiguous_offsets: vec![0, 4],
            cumulative_reference_offsets: vec![0, high_offset + 4],
            ref_record_offsets: vec![0, 1],
            ref_offsets: vec![0],
            ref_lens: vec![high_offset + 4],
            buffer: vec![0b11_10_01_00],
        };
        let index = test_index_with_word(Some(reference));

        assert_eq!(index.reference_count(), 1);
        assert_eq!(index.reference_count_genome(), 1);
        assert_eq!(index.reference_len(0), Some(high_offset + 4));
        assert_eq!(index.reference_len_genome(0), Some(high_offset + 4));
        assert_eq!(GenomeReference::approximate_len(&index, 0), high_offset + 4);
        assert_eq!(index.reference_base(0, high_offset), Some(b'A'));
        assert_eq!(index.reference_base(0, high_offset + 3), Some(b'T'));
        assert_eq!(index.reference_base_genome(0, high_offset + 2), Some(b'G'));
        assert_eq!(
            index.reference_stretch(0, high_offset - 2, 6),
            Some(vec![b'N', b'N', b'A', b'C', b'G', b'T'])
        );
        assert_eq!(
            GenomeReference::stretch(&index, 0, high_offset - 2, 6),
            vec![4, 4, 0, 1, 2, 3]
        );

        let high_packed_offset = ReferenceInfo::<u64> {
            records: vec![ReferenceRecord {
                off: 0,
                len: 1,
                first: true,
            }],
            cumulative_unambiguous_offsets: vec![1u64 << 32, (1u64 << 32) + 1],
            cumulative_reference_offsets: vec![0, 1],
            ref_record_offsets: vec![0, 1],
            ref_offsets: vec![1u64 << 32],
            ref_lens: vec![1],
            buffer: vec![0],
        };
        assert_eq!(high_packed_offset.base(0, 0), None);
        assert_eq!(high_packed_offset.stretch(0, 0, 1), None);
    }

    #[test]
    fn genome_reference_uses_n_codes_when_reference_is_missing() {
        let index = test_index(None);

        assert_eq!(GenomeReference::reference_count(&index), 0);
        assert_eq!(GenomeReference::approximate_len(&index, 0), 0);
        assert_eq!(GenomeReference::base(&index, 0, 0), 4);
        assert_eq!(GenomeReference::stretch(&index, 0, 0, 5), vec![4; 5]);
        assert!(GenomeReference::stretch(&index, 0, 0, 0).is_empty());

        let mut destination = [9; 7];
        GenomeReference::stretch_into_slice(&index, 0, 0, &mut destination[1..6]);
        assert_eq!(destination, [9, 4, 4, 4, 4, 4, 9]);
    }

    #[test]
    fn repeat_reference_include_mask_repacks_selected_records_like_cxx() {
        let dir = temp_dir();
        let path3 = dir.join("idx.rep.3.ht2");
        let path4 = dir.join("idx.rep.4.ht2");
        let mut records = Vec::new();
        push_u32(&mut records, 1);
        push_u32(&mut records, 3);
        for _ in 0..3 {
            push_u32(&mut records, 0);
            push_u32(&mut records, 4);
            records.push(1);
        }
        fs::write(&path3, records).unwrap();
        fs::write(&path4, [0x00, 0x55, 0xaa]).unwrap();

        let reference =
            read_small_reference_with_include(&path3, &path4, Some(&[true, false, true]))
                .unwrap()
                .unwrap();

        assert_eq!(reference.ref_lens, vec![4, 4]);
        assert_eq!(reference.buffer, vec![0x00, 0xaa]);
        assert_eq!(reference.base(0, 0), Some(b'A'));
        assert_eq!(reference.base(1, 0), Some(b'G'));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn text_off_to_joined_maps_multiple_fragments_like_cxx_gfm() {
        let index = fragmented_text_index();

        assert_eq!(index.text_off_to_joined(0, 2), Some(0));
        assert_eq!(index.text_off_to_joined(0, 5), Some(3));
        assert_eq!(index.text_off_to_joined(0, 8), Some(4));
        assert_eq!(index.text_off_to_joined(0, 12), Some(8));
        assert_eq!(index.text_off_to_joined(0, 13), Some(9));
        assert_eq!(index.text_off_to_joined(1, 0), Some(11));
        assert_eq!(index.text_off_to_joined(1, 5), Some(16));
    }

    #[test]
    fn text_off_to_joined_rejects_ambiguous_reference_gaps() {
        let index = fragmented_text_index();

        assert_eq!(index.text_off_to_joined(0, 0), None);
        assert_eq!(index.text_off_to_joined(0, 1), None);
        assert_eq!(index.text_off_to_joined(0, 6), None);
        assert_eq!(index.text_off_to_joined(0, 7), None);
    }

    #[test]
    fn text_off_to_joined_into_preserves_cxx_failure_output() {
        let index = fragmented_text_index();
        let mut joined_offset = 0;

        assert!(!index.text_off_to_joined_into(0, 0, &mut joined_offset));
        assert_eq!(joined_offset, 0);

        assert!(!index.text_off_to_joined_into(0, 6, &mut joined_offset));
        assert_eq!(joined_offset, 4);
    }

    #[test]
    fn text_off_to_joined_honors_boundaries_and_missing_coordinates() {
        let index = fragmented_text_index();

        assert_eq!(index.text_off_to_joined(0, 14), Some(10));
        assert_eq!(index.text_off_to_joined(0, 15), None);
        assert_eq!(index.text_off_to_joined(1, 6), None);
        assert_eq!(index.text_off_to_joined(2, 0), None);
        assert_eq!(index.text_off_to_joined(u32::MAX, 0), None);
    }

    #[test]
    fn text_off_to_joined_requires_loaded_complete_fragment_metadata() {
        assert_eq!(test_index(None).text_off_to_joined(0, 0), None);

        let mut index = fragmented_text_index();
        index.metadata.n_frag += 1;
        assert_eq!(index.text_off_to_joined(0, 2), None);
    }

    #[test]
    fn u64_text_off_to_joined_preserves_high_coordinates() {
        let high_text_offset = u64::from(u32::MAX) + 101;
        let high_joined_offset = u64::from(u32::MAX) + 10_001;
        let mut index = test_index_with_word::<u64>(None);
        index.metadata.len = high_joined_offset + 100;
        index.metadata.n_pat = 1;
        index.metadata.n_frag = 1;
        index.ftab = Some(IndexFtab {
            plen: vec![high_text_offset + 100],
            rstarts: vec![[high_joined_offset, 0, high_text_offset]],
            gbwt: Vec::new(),
            zoffs: Vec::new(),
            z_gbwt_byte_offs: Vec::new(),
            z_gbwt_bp_offs: Vec::new(),
            fchr: [0; 5],
            big_endian: false,
            ftab: Vec::new(),
            eftab: Vec::new(),
            offs: Vec::new(),
        });

        assert_eq!(
            index.text_off_to_joined(0, high_text_offset + 17),
            Some(high_joined_offset + 17)
        );
        assert_eq!(
            index.text_off_to_joined_genome(0, high_text_offset + 31),
            Some(high_joined_offset + 31)
        );
        let mut joined_offset = 0;
        assert!(
            index.text_off_to_joined_into_genome(0, high_text_offset + 47, &mut joined_offset,)
        );
        assert_eq!(joined_offset, high_joined_offset + 47);
        assert_eq!(
            index.text_off_to_joined_genome(1u64 << 32, high_text_offset),
            None
        );
    }

    #[test]
    fn discovers_small_only_index() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);

        let info = discover_index(&basename).unwrap();

        assert_eq!(info.basename, basename);
        assert_eq!(info.extension, "ht2");
        assert_eq!(info.files.len(), 8);
        assert_eq!(info.metadata.len, 900_000);
        assert_eq!(info.metadata.gbwt_len, 958_359);
        assert_eq!(info.metadata.num_nodes, 954_773);
        assert_eq!(info.metadata.line_rate, 7);
        assert_eq!(info.metadata.off_rate, 4);
        assert_eq!(info.metadata.ftab_chars, 10);
        assert_eq!(info.metadata.eftab_len, 1278);
        assert!(!info.metadata.linear_fm);
        assert_eq!(info.metadata.n_pat, 2);
        assert_eq!(info.metadata.n_frag, 2);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn discovers_small_index_when_both_families_are_present() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        write_large_index_set(&basename);

        let family = discover_index_file_family(&basename).unwrap();
        let info = discover_index(&basename).unwrap();

        let expected_files = (1..=8)
            .map(|number| dir.join(format!("idx.{number}.ht2")))
            .collect::<Vec<_>>();
        assert_eq!(family.format, IndexFormat::Small);
        assert_eq!(info.basename, basename);
        assert_eq!(info.extension, "ht2");
        assert_eq!(info.files, expected_files);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn discovers_large_family_from_normalized_basename_forms() {
        let dir = temp_dir();
        let basename = dir.join("large");
        write_large_index_set(&basename);
        let inputs = [
            basename.clone(),
            PathBuf::from(format!("{}.1.ht2l", basename.display())),
            PathBuf::from(format!("{}.ht2l", basename.display())),
        ];

        for input in inputs {
            let family = discover_index_file_family(input).unwrap();

            assert_eq!(family.basename, basename);
            assert_eq!(family.format, IndexFormat::Large);
            assert_eq!(family.format.extension(), "ht2l");
            assert_eq!(family.format.index_width(), 8);
            assert_eq!(
                family.core_files,
                core_index_files(&basename, IndexFormat::Large)
            );
            assert_eq!(
                family.alt_files,
                Some(alt_index_paths(&basename, IndexFormat::Large.extension()))
            );
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reports_missing_large_core_files_before_runtime_rejection() {
        let dir = temp_dir();
        let basename = dir.join("large");
        let core_files = core_index_files(&basename, IndexFormat::Large);
        fs::write(&core_files[0], []).unwrap();

        let error = discover_index_file_family(&basename).unwrap_err();

        assert!(matches!(
            error,
            IndexError::MissingIndexFiles {
                basename: actual_basename,
                missing,
            } if actual_basename == basename && missing == core_files[1..].to_vec()
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_incomplete_large_alt_pair() {
        let dir = temp_dir();
        let basename = dir.join("large");
        for path in core_index_files(&basename, IndexFormat::Large) {
            fs::write(path, []).unwrap();
        }
        let [seven_path, eight_path] = alt_index_paths(&basename, IndexFormat::Large.extension());
        fs::write(&seven_path, []).unwrap();

        let error = discover_index_file_family(&basename).unwrap_err();

        assert!(matches!(
            error,
            IndexError::IncompleteAltIndexPair { present, missing }
                if present == seven_path && missing == eight_path
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_small_gfm_header_through_typed_dispatch() {
        let dir = temp_dir();
        let basename = dir.join("small");
        write_index_core(&basename);

        let typed = read_gfm_header(&basename).unwrap();
        let TypedGfmHeader::Small(discovered) = typed else {
            panic!(".ht2 family must dispatch to u32");
        };

        assert_eq!(discovered.family.format, IndexFormat::Small);
        assert_eq!(
            discovered.header,
            GfmHeader {
                endian: AltEndian::Little,
                version: 0x0200_0002,
                len: 900_000,
                gbwt_len: 958_359,
                num_nodes: 954_773,
                line_rate: 7,
                lines_per_side: 2,
                off_rate: 4,
                ftab_chars: 10,
                eftab_len: 1278,
                flags: -1,
                n_pat: 2,
                plen: vec![1_000_000, 500_000],
            }
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_large_gfm_header_without_narrowing_in_both_endian_orders() {
        let dir = temp_dir();

        for endian in [AltEndian::Little, AltEndian::Big] {
            let suffix = match endian {
                AltEndian::Little => "le",
                AltEndian::Big => "be",
            };
            let basename = dir.join(format!("large_{suffix}"));
            let expected = large_gfm_header_fixture(endian);
            write_gfm_header_family(&basename, IndexFormat::Large, &expected);

            let typed = read_gfm_header(&basename).unwrap();
            let TypedGfmHeader::Large(discovered) = typed else {
                panic!(".ht2l family must dispatch to u64");
            };

            assert_eq!(discovered.family.format, IndexFormat::Large);
            assert_eq!(discovered.header, expected);
            assert!(discovered.header.len > u64::from(u32::MAX));
            assert!(discovered.header.eftab_len > u64::from(u32::MAX));
            assert!(discovered.header.plen[0] > u64::from(u32::MAX));
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_complete_small_global_gfm_in_both_endian_orders() {
        let dir = temp_dir();

        for endian in [AltEndian::Little, AltEndian::Big] {
            let suffix = match endian {
                AltEndian::Little => "le",
                AltEndian::Big => "be",
            };
            let basename = dir.join(format!("small_global_{suffix}"));
            let expected = global_gfm_fixture::<u32>(endian, 6, 0);
            write_global_gfm_family(&basename, IndexFormat::Small, &expected);

            let typed = read_global_gfm_index(&basename).unwrap();
            let TypedGfmGlobalIndex::Small(discovered) = typed else {
                panic!(".ht2 family must dispatch its complete body to u32");
            };

            assert_eq!(discovered.family.format, IndexFormat::Small);
            assert_eq!(discovered.index, expected);
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_complete_large_global_gfm_without_narrowing_in_both_endian_orders() {
        let dir = temp_dir();
        let above_u32 = u64::from(u32::MAX) + 1;

        for endian in [AltEndian::Little, AltEndian::Big] {
            let suffix = match endian {
                AltEndian::Little => "le",
                AltEndian::Big => "be",
            };
            let basename = dir.join(format!("large_global_{suffix}"));
            let expected = global_gfm_fixture::<u64>(endian, 7, above_u32);
            write_global_gfm_family(&basename, IndexFormat::Large, &expected);

            let typed = read_global_gfm_index(&basename).unwrap();
            let TypedGfmGlobalIndex::Large(discovered) = typed else {
                panic!(".ht2l family must dispatch its complete body to u64");
            };

            assert_eq!(discovered.family.format, IndexFormat::Large);
            assert_eq!(discovered.index, expected);
            assert!(discovered.index.rstarts[0][0] > u64::from(u32::MAX));
            assert!(discovered.index.zoffs[0] > u64::from(u32::MAX));
            assert!(discovered.index.fchr[0] > u64::from(u32::MAX));
            assert!(discovered.index.ftab[0] > u64::from(u32::MAX));
            assert!(discovered.index.eftab[0] > u64::from(u32::MAX));
            assert!(discovered.index.offs[0] > u64::from(u32::MAX));
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_small_and_large_reference_payloads_in_both_endian_orders() {
        let dir = temp_dir();
        let above_u32 = u64::from(u32::MAX) + 1;

        for endian in [AltEndian::Little, AltEndian::Big] {
            let suffix = match endian {
                AltEndian::Little => "le",
                AltEndian::Big => "be",
            };

            let small_basename = dir.join(format!("small_reference_{suffix}"));
            let expected = reference_fixture::<u32>(endian, 0);
            write_reference_family(&small_basename, IndexFormat::Small, &expected);
            let TypedGfmReferenceIndex::Small(discovered) =
                read_reference_index(&small_basename).unwrap()
            else {
                panic!(".ht2 reference payload must dispatch to u32");
            };
            assert_eq!(discovered.reference, expected);

            let large_basename = dir.join(format!("large_reference_{suffix}"));
            let expected = reference_fixture::<u64>(endian, above_u32);
            write_reference_family(&large_basename, IndexFormat::Large, &expected);
            let TypedGfmReferenceIndex::Large(discovered) =
                read_reference_index(&large_basename).unwrap()
            else {
                panic!(".ht2l reference payload must dispatch to u64");
            };
            assert_eq!(discovered.reference, expected);
            assert!(discovered.reference.records[0].off > u64::from(u32::MAX));
            assert!(discovered.reference.records[1].off > u64::from(u32::MAX));
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reference_payload_requires_exact_packed_byte_count() {
        let dir = temp_dir();
        let basename = dir.join("truncated_reference");
        let expected = reference_fixture::<u64>(AltEndian::Little, u64::from(u32::MAX) + 1);
        write_reference_family(&basename, IndexFormat::Large, &expected);
        fs::write(index_file_path(&basename, 4, IndexFormat::Large), [0]).unwrap();

        let error = read_reference_index(&basename).unwrap_err();
        assert!(matches!(
            error,
            IndexError::Format { path, message }
                if path == index_file_path(&basename, 4, IndexFormat::Large)
                    && message == "reference buffer has 1 bytes; expected exactly 2"
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_small_and_large_local_payloads_with_cxx_word_widths_and_sentinels() {
        let dir = temp_dir();
        let above_u32 = u64::from(u32::MAX) + 1;

        for endian in [AltEndian::Little, AltEndian::Big] {
            let suffix = match endian {
                AltEndian::Little => "le",
                AltEndian::Big => "be",
            };

            let small_basename = dir.join(format!("small_local_{suffix}"));
            let expected = local_gfm_fixture::<u32>(endian, 0);
            write_local_gfm_family(&small_basename, IndexFormat::Small, &expected);
            let TypedGfmLocalIndexes::Small(discovered) =
                read_local_gfm_indexes(&small_basename).unwrap()
            else {
                panic!(".ht2 local payload must dispatch full coordinates to u32");
            };
            assert_eq!(discovered.local_indexes, expected);

            let large_basename = dir.join(format!("large_local_{suffix}"));
            let expected = local_gfm_fixture::<u64>(endian, above_u32);
            write_local_gfm_family(&large_basename, IndexFormat::Large, &expected);
            let TypedGfmLocalIndexes::Large(discovered) =
                read_local_gfm_indexes(&large_basename).unwrap()
            else {
                panic!(".ht2l local payload must dispatch full coordinates to u64");
            };
            assert_eq!(discovered.local_indexes, expected);
            assert!(discovered.local_indexes.indexes[0].ref_id > u64::from(u32::MAX));
            assert!(discovered.local_indexes.indexes[0].local_offset > u64::from(u32::MAX));
            assert!(discovered.local_indexes.indexes[0].joined_offset > u64::from(u32::MAX));

            let populated = &discovered.local_indexes.indexes[0];
            assert_eq!(populated.header.gbwt_len, 0);
            assert_eq!(populated.header.num_nodes, 0);
            assert_eq!(populated.body.as_ref().unwrap().gbwt.len(), 64);
            assert_eq!(populated.body.as_ref().unwrap().offs.len(), 4);
            assert_eq!(populated.body.as_ref().unwrap().ftab[2], u16::MAX);
            assert_eq!(discovered.local_indexes.indexes[1].header.len, 0);
            assert!(discovered.local_indexes.indexes[1].body.is_none());
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn runtime_local_index_retains_u16_payload_and_u64_coordinates() {
        let dir = temp_dir();
        let basename = dir.join("runtime_local_u16");
        let mut expected = local_gfm_fixture::<u64>(AltEndian::Little, 0);
        expected.indexes[0].joined_offset = u64::from(u32::MAX) + 33;
        write_local_gfm_family(&basename, IndexFormat::Large, &expected);

        let files = core_index_files(&basename, IndexFormat::Large);
        let locals = read_local_indexes::<u64>(&files[4], &files[5])
            .unwrap()
            .expect("runtime local indexes");
        let local = locals.by_ref[11][0].as_ref().expect("populated local");
        let metadata: &IndexMetadata<u16> = local.metadata();
        let ftab: &IndexFtab<u16> = local.ftab().expect("local payload");

        assert_eq!(local.ref_id, 11u64);
        assert_eq!(local.local_offset, 22u64);
        assert_eq!(local.joined_offset, u64::from(u32::MAX) + 33);
        assert_eq!(metadata.len, 6u16);
        assert_eq!(metadata.eftab_len, 2u16);
        assert_eq!(ftab.plen, [6u16]);
        assert_eq!(ftab.rstarts, [[0u16, 0, 0]]);
        assert_eq!(ftab.zoffs, [2u16]);
        assert_eq!(ftab.z_gbwt_byte_offs, [0u16]);
        assert_eq!(ftab.z_gbwt_bp_offs, [2i32]);
        assert_eq!(ftab.fchr, [0u16, 1, 2, 5, 6]);
        assert_eq!(ftab.ftab, [0u16, 1, u16::MAX, 4, 7]);
        assert_eq!(ftab.eftab, [0u16, 0]);
        assert_eq!(ftab.offs, [1u16, 3, 5, 6]);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn local_payload_rejects_mismatched_secondary_endian_sentinel() {
        let dir = temp_dir();
        let basename = dir.join("local_endian_mismatch");
        let expected = local_gfm_fixture::<u64>(AltEndian::Little, u64::from(u32::MAX) + 1);
        write_local_gfm_family(&basename, IndexFormat::Large, &expected);
        let path6 = index_file_path(&basename, 6, IndexFormat::Large);
        let mut secondary = fs::read(&path6).unwrap();
        secondary[..4].copy_from_slice(&1u32.to_be_bytes());
        fs::write(&path6, secondary).unwrap();

        let error = read_local_gfm_indexes(&basename).unwrap_err();
        assert!(matches!(
            error,
            IndexError::Format { path, message }
                if path == path6 && message == "local secondary index endian marker mismatch"
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn real_hisat2_build_small_and_large_global_fields_match() {
        let fixtures = authoritative_small_and_large_indexes();
        let small_basename = &fixtures.small_basename;
        let large_basename = &fixtures.large_basename;

        let TypedGfmGlobalIndex::Small(small) = read_global_gfm_index(&small_basename).unwrap()
        else {
            panic!("small fixture must dispatch to u32");
        };
        let TypedGfmGlobalIndex::Large(large) = read_global_gfm_index(&large_basename).unwrap()
        else {
            panic!("large fixture must dispatch to u64");
        };
        let small = small.index;
        let large = large.index;

        assert_eq!(small.header.len, 6);
        assert_eq!(small.header.gbwt_len, 7);
        assert_eq!(small.header.num_nodes, 7);
        assert_eq!(small.header.lines_per_side, 2);
        assert_eq!(small.header.off_rate, 4);
        assert_eq!(small.header.ftab_chars, 10);
        assert_eq!(small.header.eftab_len, 20);
        assert_eq!(small.header.n_pat, 1);
        assert_eq!(small.header.plen, vec![6]);
        assert_eq!(small.n_frag, 1);
        assert_eq!(small.rstarts, vec![[0, 0, 0]]);
        assert_eq!(small.zoffs, vec![2]);
        assert_eq!(small.fchr, [0, 1, 2, 5, 6]);
        assert_eq!(small.ftab.len(), 1_048_577);
        assert_eq!(small.eftab.len(), 20);
        assert_eq!(small.refnames, vec!["small"]);
        assert_eq!(small.offs, vec![1]);

        assert_eq!(small.header.version, large.header.version);
        assert_eq!(small.header.endian, large.header.endian);
        assert_eq!(u64::from(small.header.len), large.header.len);
        assert_eq!(u64::from(small.header.gbwt_len), large.header.gbwt_len);
        assert_eq!(u64::from(small.header.num_nodes), large.header.num_nodes);
        assert_eq!(small.header.line_rate, 6);
        assert_eq!(large.header.line_rate, 7);
        assert_eq!(small.header.lines_per_side, large.header.lines_per_side);
        assert_eq!(small.header.off_rate, large.header.off_rate);
        assert_eq!(small.header.ftab_chars, large.header.ftab_chars);
        assert_eq!(u64::from(small.header.eftab_len), large.header.eftab_len);
        assert_eq!(small.header.flags, large.header.flags);
        assert_eq!(u64::from(small.header.n_pat), large.header.n_pat);
        assert!(
            small
                .header
                .plen
                .iter()
                .copied()
                .map(u64::from)
                .eq(large.header.plen.iter().copied())
        );
        assert_eq!(u64::from(small.n_frag), large.n_frag);
        assert!(
            small
                .rstarts
                .iter()
                .flatten()
                .copied()
                .map(u64::from)
                .eq(large.rstarts.iter().flatten().copied())
        );
        assert!(
            small
                .zoffs
                .iter()
                .copied()
                .map(u64::from)
                .eq(large.zoffs.iter().copied())
        );
        assert!(
            small
                .fchr
                .iter()
                .copied()
                .map(u64::from)
                .eq(large.fchr.iter().copied())
        );
        assert_eq!(small.ftab.len(), large.ftab.len());
        assert!(
            small
                .eftab
                .iter()
                .copied()
                .map(u64::from)
                .eq(large.eftab.iter().copied())
        );
        assert_eq!(small.refnames, large.refnames);
        assert!(
            small
                .offs
                .iter()
                .copied()
                .map(u64::from)
                .eq(large.offs.iter().copied())
        );

        assert_eq!(small.gbwt.len(), 64);
        assert_eq!(large.gbwt.len(), 128);
        assert_eq!(fixture_hash_bytes(&small.gbwt), 0xd8bd_0c25_56e1_b01e);
        assert_eq!(fixture_hash_bytes(&large.gbwt), 0xde64_f6fa_a9d0_4e1e);
        assert_eq!(
            fixture_hash_words(small.rstarts.iter().flatten().copied()),
            0xd94d_1218_6c0f_2fb7
        );
        assert_eq!(
            fixture_hash_words(large.rstarts.iter().flatten().copied()),
            0xd94d_1218_6c0f_2fb7
        );
        assert_eq!(
            fixture_hash_words(small.zoffs.iter().copied()),
            0xaf63_bf4c_8601_bb45
        );
        assert_eq!(
            fixture_hash_words(large.zoffs.iter().copied()),
            0xaf63_bf4c_8601_bb45
        );
        assert_eq!(
            fixture_hash_words(small.fchr.iter().copied()),
            0x337f_a5d0_c534_9503
        );
        assert_eq!(
            fixture_hash_words(large.fchr.iter().copied()),
            0x337f_a5d0_c534_9503
        );
        assert_eq!(
            fixture_hash_words(small.ftab.iter().copied()),
            0x78ac_19d9_923e_466e
        );
        assert_eq!(
            fixture_hash_words(large.ftab.iter().copied()),
            0xc30d_99c2_923e_466e
        );
        assert_eq!(
            fixture_hash_words(small.eftab.iter().copied()),
            0x2b6a_1a0e_2aa4_2f48
        );
        assert_eq!(
            fixture_hash_words(large.eftab.iter().copied()),
            0x2b6a_1a0e_2aa4_2f48
        );
        assert_eq!(
            fixture_hash_words(small.offs.iter().copied()),
            0xaf63_bc4c_8601_b62c
        );
        assert_eq!(
            fixture_hash_words(large.offs.iter().copied()),
            0xaf63_bc4c_8601_b62c
        );
    }

    #[test]
    fn real_hisat2_build_small_and_large_reference_and_local_fields_match() {
        let fixtures = authoritative_small_and_large_indexes();
        let small_basename = &fixtures.small_basename;
        let large_basename = &fixtures.large_basename;

        let TypedGfmReferenceIndex::Small(small_reference) =
            read_reference_index(&small_basename).unwrap()
        else {
            panic!("small fixture must dispatch reference records to u32");
        };
        let TypedGfmReferenceIndex::Large(large_reference) =
            read_reference_index(&large_basename).unwrap()
        else {
            panic!("large fixture must dispatch reference records to u64");
        };
        let small_reference = small_reference.reference;
        let large_reference = large_reference.reference;
        assert_eq!(
            u64::from(small_reference.record_count),
            large_reference.record_count
        );
        assert_eq!(small_reference.records.len(), large_reference.records.len());
        for (small, large) in small_reference.records.iter().zip(&large_reference.records) {
            assert_eq!(u64::from(small.off), large.off);
            assert_eq!(u64::from(small.len), large.len);
            assert_eq!(small.first, large.first);
        }
        assert_eq!(small_reference.packed, large_reference.packed);

        let TypedGfmLocalIndexes::Small(small_locals) =
            read_local_gfm_indexes(&small_basename).unwrap()
        else {
            panic!("small fixture must dispatch local full coordinates to u32");
        };
        let TypedGfmLocalIndexes::Large(large_locals) =
            read_local_gfm_indexes(&large_basename).unwrap()
        else {
            panic!("large fixture must dispatch local full coordinates to u64");
        };
        let small_locals = small_locals.local_indexes;
        let large_locals = large_locals.local_indexes;
        assert_eq!(u64::from(small_locals.count), large_locals.count);
        assert_eq!(small_locals.line_rate, large_locals.line_rate);
        assert_eq!(small_locals.lines_per_side, large_locals.lines_per_side);
        assert_eq!(small_locals.off_rate, large_locals.off_rate);
        assert_eq!(small_locals.ftab_chars, large_locals.ftab_chars);
        assert_eq!(small_locals.flags, large_locals.flags);
        assert_eq!(small_locals.indexes.len(), large_locals.indexes.len());
        for (small, large) in small_locals.indexes.iter().zip(&large_locals.indexes) {
            assert_eq!(u64::from(small.ref_id), large.ref_id);
            assert_eq!(u64::from(small.local_offset), large.local_offset);
            assert_eq!(u64::from(small.joined_offset), large.joined_offset);
            assert_eq!(small.header, large.header);
            assert_eq!(small.body, large.body);
        }
    }

    #[test]
    fn real_hisat2_build_small_and_large_load_typed_production_ownership() {
        let fixtures = authoritative_small_and_large_indexes();

        let TypedProductionIndex::Small(small) = load_typed_production_index_without_repeat(
            &fixtures.small_basename,
            RuntimeAltLoadPolicy::default(),
        )
        .unwrap() else {
            panic!("small fixture must dispatch production ownership to u32");
        };
        let TypedProductionIndex::Large(large) = load_typed_production_index_without_repeat(
            &fixtures.large_basename,
            RuntimeAltLoadPolicy::default(),
        )
        .unwrap() else {
            panic!("large fixture must dispatch production ownership to u64");
        };
        assert!(matches!(
            load_index(&fixtures.large_basename),
            Err(IndexError::UnsupportedLargeIndex { basename })
                if basename.as_path() == fixtures.large_basename.as_path()
        ));

        assert_eq!(small.index.extension, "ht2");
        assert_eq!(large.index.extension, "ht2l");
        assert_eq!(small.index.files.len(), 8);
        assert_eq!(large.index.files.len(), 8);
        assert!(small.repeat.is_none());
        assert!(large.repeat.is_none());

        let TypedGfmGlobalIndex::Large(decoded_large_global) =
            read_global_gfm_index(&fixtures.large_basename).unwrap()
        else {
            panic!("large global decoder must retain u64 ownership");
        };
        assert_eq!(large.metadata.len, decoded_large_global.index.header.len);
        assert_eq!(large.metadata.n_frag, decoded_large_global.index.n_frag);
        assert_eq!(
            large.ftab.as_ref().unwrap().rstarts,
            decoded_large_global.index.rstarts
        );
        assert_eq!(
            large.ftab.as_ref().unwrap().offs,
            decoded_large_global.index.offs
        );

        assert_eq!(u64::from(small.metadata.len), large.metadata.len);
        assert_eq!(u64::from(small.metadata.gbwt_len), large.metadata.gbwt_len);
        assert_eq!(
            u64::from(small.metadata.num_nodes),
            large.metadata.num_nodes
        );
        assert_eq!(
            u64::from(small.metadata.eftab_len),
            large.metadata.eftab_len
        );
        assert_eq!(u64::from(small.metadata.n_pat), large.metadata.n_pat);
        assert_eq!(u64::from(small.metadata.n_frag), large.metadata.n_frag);
        assert_eq!(small.metadata.linear_fm, large.metadata.linear_fm);

        let small_ftab = small.ftab.as_ref().expect("small global GFM ownership");
        let large_ftab = large.ftab.as_ref().expect("large global GFM ownership");
        assert!(
            small_ftab
                .plen
                .iter()
                .copied()
                .map(u64::from)
                .eq(large_ftab.plen.iter().copied())
        );
        assert!(
            small_ftab
                .rstarts
                .iter()
                .flatten()
                .copied()
                .map(u64::from)
                .eq(large_ftab.rstarts.iter().flatten().copied())
        );
        assert!(
            small_ftab
                .offs
                .iter()
                .copied()
                .map(u64::from)
                .eq(large_ftab.offs.iter().copied())
        );

        let small_reference = small.reference.as_ref().expect("small reference ownership");
        let large_reference = large.reference.as_ref().expect("large reference ownership");
        let TypedGfmReferenceIndex::Large(decoded_large_reference) =
            read_reference_index(&fixtures.large_basename).unwrap()
        else {
            panic!("large reference decoder must retain u64 ownership");
        };
        assert_eq!(small_reference.records.len(), large_reference.records.len());
        assert_eq!(
            large_reference.records,
            decoded_large_reference
                .reference
                .records
                .into_iter()
                .map(|record| ReferenceRecord {
                    off: record.off,
                    len: record.len,
                    first: record.first,
                })
                .collect::<Vec<_>>()
        );
        assert!(
            small_reference
                .ref_lens
                .iter()
                .copied()
                .map(u64::from)
                .eq(large_reference.ref_lens.iter().copied())
        );
        assert_eq!(small_reference.buffer, large_reference.buffer);

        let small_locals = small
            .local_indexes
            .as_ref()
            .expect("small local-index ownership");
        let large_locals = large
            .local_indexes
            .as_ref()
            .expect("large local-index ownership");
        let TypedGfmLocalIndexes::Large(decoded_large_locals) =
            read_local_gfm_indexes(&fixtures.large_basename).unwrap()
        else {
            panic!("large local decoder must retain u64 ownership");
        };
        assert_eq!(u64::from(small_locals.count), large_locals.count);
        assert_eq!(small_locals.by_ref.len(), large_locals.by_ref.len());
        let owned_large_locals = large_locals
            .by_ref
            .iter()
            .flatten()
            .filter_map(Option::as_ref)
            .collect::<Vec<_>>();
        assert_eq!(
            owned_large_locals.len(),
            decoded_large_locals.local_indexes.indexes.len()
        );
        for (owned, decoded) in owned_large_locals
            .into_iter()
            .zip(&decoded_large_locals.local_indexes.indexes)
        {
            assert_eq!(owned.ref_id, decoded.ref_id);
            assert_eq!(owned.local_offset, decoded.local_offset);
            assert_eq!(owned.joined_offset, decoded.joined_offset);
        }

        let small_alt = &small.alt;
        let large_alt = &large.alt;
        assert_eq!(
            small_alt.decoded.value.alts.len(),
            large_alt.decoded.value.alts.len()
        );
        assert_eq!(
            small_alt.decoded.value.altnames,
            large_alt.decoded.value.altnames
        );
        assert_eq!(small.runtime_alt.alts.len(), large.runtime_alt.alts.len());
    }

    #[test]
    fn loaded_index_holds_the_modern_empty_alt_section() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);

        let loaded = load_index(&basename).unwrap();
        let alt = loaded.alt.as_ref().expect("modern ALT section");

        assert_eq!(alt.seven_path, dir.join("idx.7.ht2"));
        assert_eq!(alt.eight_path, dir.join("idx.8.ht2"));
        assert!(alt.decoded.value.alts.is_empty());
        assert!(alt.decoded.value.altnames.is_empty());
        assert_eq!(alt.decoded.value.haplotypes, Some(Vec::new()));
        assert_eq!(loaded.index.load_alt_index().unwrap().as_ref(), Some(alt));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn runtime_alt_db_is_none_when_alt_pair_is_missing() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_core(&basename);

        let loaded = load_index(&basename).unwrap();
        let runtime = loaded
            .build_runtime_alt_db(RuntimeAltLoadPolicy::default())
            .unwrap();

        assert!(loaded.alt.is_none());
        assert!(runtime.is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn runtime_alt_db_builds_without_discarding_raw_alt_data() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_core(&basename);
        let raw = sample_alt_db::<u32>(true);
        write_alt_index_tail(&basename, "ht2", &raw, AltEndian::Little);

        let loaded = load_index(&basename).unwrap();
        let raw_before = loaded
            .alt
            .as_ref()
            .expect("ALT pair is present")
            .decoded
            .value
            .clone();
        let runtime = loaded
            .build_runtime_alt_db(RuntimeAltLoadPolicy::new(true, true))
            .unwrap()
            .expect("present ALT pair builds runtime data");

        assert_eq!(runtime.alts.len(), 1);
        assert_eq!(runtime.altnames, vec![b"rs-test".to_vec()]);
        assert_eq!(runtime.haplotypes.len(), 1);
        assert_eq!(runtime.haplotypes[0].alts, vec![0]);
        assert_eq!(
            loaded.alt.as_ref().unwrap().decoded.value,
            raw_before,
            "runtime conversion must retain the decoded raw ALT data"
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn production_index_requires_both_alt_files() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_core(&basename);
        let [seven_path, eight_path] = alt_index_paths(&basename, "ht2");

        assert!(matches!(
            load_production_index(&basename, RuntimeAltLoadPolicy::default()),
            Err(IndexError::MissingAltIndexPair {
                seven_path: actual_seven,
                eight_path: actual_eight,
            }) if actual_seven == seven_path && actual_eight == eight_path
        ));

        let value = empty_alt_db::<u32>(true);
        let (seven, eight) = encode_alt_db(&value, AltEndian::Little).unwrap();
        fs::write(&seven_path, seven).unwrap();
        assert!(matches!(
            load_production_index(&basename, RuntimeAltLoadPolicy::default()),
            Err(IndexError::IncompleteAltIndexPair { present, missing })
                if present == seven_path && missing == eight_path
        ));

        fs::remove_file(&seven_path).unwrap();
        fs::write(&eight_path, eight).unwrap();
        assert!(matches!(
            load_production_index(&basename, RuntimeAltLoadPolicy::default()),
            Err(IndexError::IncompleteAltIndexPair { present, missing })
                if present == eight_path && missing == seven_path
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn production_index_retains_raw_alt_and_builds_runtime_alt() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_core(&basename);
        let raw = sample_alt_db::<u32>(true);
        let [seven_path, eight_path] =
            write_alt_index_tail(&basename, "ht2", &raw, AltEndian::Little);

        let loaded =
            load_production_index(&basename, RuntimeAltLoadPolicy::new(false, true)).unwrap();

        assert_eq!(loaded.alt.seven_path, seven_path);
        assert_eq!(loaded.alt.eight_path, eight_path);
        assert_eq!(loaded.alt.decoded.value, raw);
        assert_eq!(loaded.runtime_alt.alts.len(), 1);
        assert_eq!(loaded.runtime_alt.altnames, vec![b"rs-test".to_vec()]);
        assert_eq!(loaded.runtime_alt.haplotypes.len(), 1);
        assert_eq!(loaded.files.len(), 8);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn production_index_uses_rep_one_as_repeat_presence_probe() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        let repeat_basename = repeat_index_basename(&basename);
        let repeat_files = required_small_repeat_index_files(&repeat_basename);
        fs::write(&repeat_files[4], b"stray repeat metadata").unwrap();

        let loaded = load_production_index(&basename, RuntimeAltLoadPolicy::default()).unwrap();

        assert!(loaded.repeat.is_none());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn production_index_rejects_repeat_family_missing_required_files() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        let repeat_basename = repeat_index_basename(&basename);
        let repeat_files = required_small_repeat_index_files(&repeat_basename);
        fs::write(&repeat_files[0], []).unwrap();

        let disabled = load_production_index_with_repeat_options(
            &basename,
            RuntimeAltLoadPolicy::default(),
            false,
            &[],
        )
        .unwrap();
        assert!(disabled.repeat.is_none());

        let error = load_production_index(&basename, RuntimeAltLoadPolicy::default()).unwrap_err();

        assert!(matches!(
            error,
            IndexError::MissingRepeatIndexFiles {
                basename: actual_basename,
                missing,
            } if actual_basename == repeat_basename && missing == repeat_files[1..]
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn production_index_decodes_and_constructs_repeat_metadata() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        let repeat_files = write_empty_repeat_index_set(&basename);

        let loaded = load_production_index(&basename, RuntimeAltLoadPolicy::default()).unwrap();
        let repeat = loaded.repeat.expect("repeat index");

        assert_eq!(repeat.basename, repeat_index_basename(&basename));
        assert_eq!(repeat.files, repeat_files);
        assert!(repeat.alt.decoded.value.alts.is_empty());
        assert!(repeat.runtime_alt.alts.is_empty());
        assert_eq!(repeat.decoded.repeat_lens, vec![(20, 40)]);
        assert_eq!(repeat.decoded.included_repeat_lens, vec![(20, 40)]);
        assert_eq!(repeat.decoded.include_repeat, vec![true]);
        assert!(repeat.decoded.repeat_db.empty());
        assert!(repeat.decoded.repeat_db.repeat_map().is_empty());
        assert_eq!(repeat.kmer_tables.len(), 1);
        assert_eq!(repeat.kmer_tables[0].source_group, 0);
        assert_eq!(repeat.kmer_tables[0].table.window(), 5);
        assert_eq!(repeat.kmer_tables[0].table.k(), 31);
        assert!(repeat.kmer_tables[0].table.kmer_table().is_empty());
        assert!(repeat.kmer_tables[0].table.positions().is_empty());
        assert_eq!(repeat.rfm.repeat_lens, vec![(20, 40)]);
        assert_eq!(repeat.rfm.file_repeat_lens, vec![(20, 40)]);
        assert_eq!(repeat.rfm.groups.len(), 1);
        assert_eq!(repeat.rfm.groups[0].source_group, 0);
        assert_eq!(repeat.rfm.groups[0].repeat_lens, (20, 40));
        assert_eq!(repeat.rfm.groups[0].index.metadata.len, 1);
        assert_eq!(repeat.rfm.groups[0].index.metadata.num_nodes, 2);
        assert_eq!(repeat.rfm.groups[0].index.refnames, vec!["rep0"]);
        assert_eq!(
            repeat.rfm.groups[0].index.ftab.as_ref().unwrap().offs,
            vec![0]
        );
        assert_eq!(repeat.reference.len(0), Some(1));
        assert_eq!(repeat.reference.base(0, 0), Some(b'A'));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn typed_production_repeat_loader_preserves_small_and_large_index_words() {
        let dir = temp_dir();
        let small_basename = dir.join("small");
        let large_basename = dir.join("large");
        let above_u32 = u64::from(u32::MAX) + 1;

        write_typed_index_set::<u32>(&small_basename, IndexFormat::Small);
        let small_repeat_files =
            write_repeat_index_set_with_word::<u32>(&small_basename, IndexFormat::Small, 0, true);
        write_typed_index_set::<u64>(&large_basename, IndexFormat::Large);
        let large_repeat_files = write_repeat_index_set_with_word::<u64>(
            &large_basename,
            IndexFormat::Large,
            above_u32,
            true,
        );

        let TypedProductionIndex::Small(small) =
            load_typed_production_index(&small_basename, RuntimeAltLoadPolicy::default()).unwrap()
        else {
            panic!("small repeat ownership must use u32");
        };
        let TypedProductionIndex::Large(large) =
            load_typed_production_index(&large_basename, RuntimeAltLoadPolicy::default()).unwrap()
        else {
            panic!("large repeat ownership must use u64");
        };

        let small_repeat = small.repeat.expect("small repeat index");
        let large_repeat = large.repeat.expect("large repeat index");
        assert_eq!(small_repeat.files, small_repeat_files);
        assert_eq!(large_repeat.files, large_repeat_files);
        assert!(
            large_repeat
                .files
                .iter()
                .all(|path| path.to_string_lossy().ends_with(".ht2l"))
        );

        assert_eq!(small_repeat.decoded.repeat_lens, vec![(20, 40)]);
        assert_eq!(
            large_repeat.decoded.repeat_lens,
            vec![(above_u32 + 20, above_u32 + 40)]
        );
        assert_eq!(large_repeat.kmer_tables[0].source_group, 0);
        assert_eq!(
            large_repeat.kmer_tables[0].table.kmer_table(),
            &[(0x0123_4567_89ab_cdef, above_u32 + 60)]
        );
        assert_eq!(
            large_repeat.kmer_tables[0].table.positions(),
            &[above_u32 + 70]
        );

        assert_eq!(
            large_repeat.rfm.repeat_lens,
            vec![(above_u32 + 20, above_u32 + 40)]
        );
        assert_eq!(
            large_repeat.rfm.file_repeat_lens,
            vec![(above_u32 + 20, above_u32 + 40)]
        );
        let large_group = &large_repeat.rfm.groups[0];
        assert_eq!(large_group.source_group, 0);
        assert_eq!(large_group.index.extension, "ht2l");
        let large_group_ftab = large_group.index.ftab.as_ref().unwrap();
        assert_eq!(large_group_ftab.rstarts[0][0], above_u32 + 1);
        assert_eq!(large_group_ftab.zoffs[0], above_u32 + 4);
        assert_eq!(large_group_ftab.offs[0], above_u32 + 11);
        assert_eq!(large_repeat.reference.ref_lens[0], 1);

        assert!(matches!(
            load_index(&large_basename),
            Err(IndexError::UnsupportedLargeIndex { basename })
                if basename == large_basename
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn real_hisat2_build_small_and_large_repeat_production_ownership_matches() {
        let fixtures = authoritative_small_and_large_repeat_indexes();

        let TypedProductionIndex::Small(small) =
            load_typed_production_index(&fixtures.small_basename, RuntimeAltLoadPolicy::default())
                .unwrap()
        else {
            panic!("small real repeat index must use u32 ownership");
        };
        let TypedProductionIndex::Large(large) =
            load_typed_production_index(&fixtures.large_basename, RuntimeAltLoadPolicy::default())
                .unwrap()
        else {
            panic!("large real repeat index must use u64 ownership");
        };

        let small = small.repeat.as_ref().expect("small real repeat index");
        let large = large.repeat.as_ref().expect("large real repeat index");
        assert!(
            small
                .files
                .iter()
                .all(|path| path.to_string_lossy().ends_with(".ht2"))
        );
        assert!(
            large
                .files
                .iter()
                .all(|path| path.to_string_lossy().ends_with(".ht2l"))
        );

        assert!(
            small
                .decoded
                .repeat_lens
                .iter()
                .copied()
                .map(|(min, max)| (u64::from(min), u64::from(max)))
                .eq(large.decoded.repeat_lens.iter().copied())
        );
        assert_eq!(small.decoded.include_repeat, large.decoded.include_repeat);
        assert_eq!(
            small.decoded.repeat_db.repeats().len(),
            large.decoded.repeat_db.repeats().len()
        );
        for (small_repeat, large_repeat) in small
            .decoded
            .repeat_db
            .repeats()
            .iter()
            .zip(large.decoded.repeat_db.repeats())
        {
            assert_eq!(small_repeat.rep_name, large_repeat.rep_name);
            assert_eq!(u64::from(small_repeat.rep_id), large_repeat.rep_id);
            assert_eq!(u64::from(small_repeat.rep_pos), large_repeat.rep_pos);
            assert_eq!(u64::from(small_repeat.rep_len), large_repeat.rep_len);
            assert_eq!(small_repeat.alleles, large_repeat.alleles);
            assert_eq!(small_repeat.positions.len(), large_repeat.positions.len());
            for (small_position, large_position) in
                small_repeat.positions.iter().zip(&large_repeat.positions)
            {
                assert_eq!(u64::from(small_position.tid), large_position.tid);
                assert_eq!(u64::from(small_position.toff), large_position.toff);
                assert_eq!(
                    u64::from(small_position.joined_off),
                    large_position.joined_off
                );
                assert_eq!(small_position.fw, large_position.fw);
                assert_eq!(
                    u64::from(small_position.allele_id),
                    large_position.allele_id
                );
            }
        }

        assert_eq!(small.kmer_tables.len(), large.kmer_tables.len());
        for (small_table, large_table) in small.kmer_tables.iter().zip(&large.kmer_tables) {
            assert_eq!(
                u64::from(small_table.source_group),
                large_table.source_group
            );
            assert_eq!(small_table.table.window(), large_table.table.window());
            assert_eq!(small_table.table.k(), large_table.table.k());
            assert!(
                small_table
                    .table
                    .kmer_table()
                    .iter()
                    .copied()
                    .map(|(kmer, offset)| (kmer, u64::from(offset)))
                    .eq(large_table.table.kmer_table().iter().copied())
            );
            assert!(
                small_table
                    .table
                    .positions()
                    .iter()
                    .copied()
                    .map(u64::from)
                    .eq(large_table.table.positions().iter().copied())
            );
        }

        assert!(
            small
                .rfm
                .file_repeat_lens
                .iter()
                .copied()
                .map(|(min, max)| (u64::from(min), u64::from(max)))
                .eq(large.rfm.file_repeat_lens.iter().copied())
        );
        assert_eq!(small.rfm.groups.len(), large.rfm.groups.len());
        for (small_group, large_group) in small.rfm.groups.iter().zip(&large.rfm.groups) {
            assert_eq!(
                u64::from(small_group.source_group),
                large_group.source_group
            );
            assert_eq!(small_group.index.extension, "ht2");
            assert_eq!(large_group.index.extension, "ht2l");
            assert_eq!(
                u64::from(small_group.index.metadata.len),
                large_group.index.metadata.len
            );
            assert_eq!(
                u64::from(small_group.index.metadata.n_frag),
                large_group.index.metadata.n_frag
            );
            assert_eq!(small_group.index.refnames, large_group.index.refnames);
            let small_ftab = small_group.index.ftab.as_ref().unwrap();
            let large_ftab = large_group.index.ftab.as_ref().unwrap();
            assert!(
                small_ftab
                    .offs
                    .iter()
                    .copied()
                    .map(u64::from)
                    .eq(large_ftab.offs.iter().copied())
            );
        }

        assert_eq!(small.reference.records.len(), large.reference.records.len());
        for (small_record, large_record) in
            small.reference.records.iter().zip(&large.reference.records)
        {
            assert_eq!(u64::from(small_record.off), large_record.off);
            assert_eq!(u64::from(small_record.len), large_record.len);
            assert_eq!(small_record.first, large_record.first);
        }
        assert_eq!(small.reference.buffer, large.reference.buffer);
    }

    #[test]
    fn real_repeat_indexes_retain_shared_mappings_for_both_word_widths() {
        let fixtures = authoritative_small_and_large_repeat_indexes();
        let options = IndexIoOptions {
            memory_map: true,
            memory_map_sweep: true,
            large_index: None,
            ..IndexIoOptions::default()
        };
        let load = |basename: &Path| {
            load_typed_production_index_with_io_options(
                basename,
                RuntimeAltLoadPolicy::default(),
                true,
                &[],
                options,
            )
            .unwrap()
        };
        let TypedProductionIndex::Small(small) = load(&fixtures.small_basename) else {
            panic!("small repeat fixture must use u32 ownership");
        };
        let TypedProductionIndex::Large(large) = load(&fixtures.large_basename) else {
            panic!("large repeat fixture must use u64 ownership");
        };

        assert_eq!(small.mapped_file_count(), 5);
        assert_eq!(large.mapped_file_count(), 5);
        assert_eq!(small.repeat().unwrap().mapped_file_count(), 3);
        assert_eq!(large.repeat().unwrap().mapped_file_count(), 3);

        let worker_index = small.clone();
        let worker = std::thread::spawn(move || {
            let repeat = worker_index.repeat().unwrap();
            (repeat.mapped_file_count(), repeat.reference.base(0, 0))
        });
        assert_eq!(worker.join().unwrap(), (3, Some(b'T')));
    }

    #[test]
    fn runtime_alt_conversion_accepts_legacy_missing_haplotype_section() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_core(&basename);
        let raw = sample_alt_db::<u32>(false);
        write_alt_index_tail(&basename, "ht2", &raw, AltEndian::Little);

        let loaded = load_index(&basename).unwrap();
        let raw_before = loaded.alt.as_ref().unwrap().decoded.value.clone();
        let runtime = loaded
            .build_runtime_alt_db(RuntimeAltLoadPolicy::new(true, true))
            .unwrap()
            .expect("legacy ALT pair builds runtime data");

        assert!(runtime.haplotypes.is_empty());
        assert!(runtime.haplotype_maxrights.is_empty());
        assert_eq!(loaded.alt.as_ref().unwrap().decoded.value, raw_before);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn production_index_accepts_legacy_alt_without_haplotype_tail() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_core(&basename);
        let raw = sample_alt_db::<u32>(false);
        write_alt_index_tail(&basename, "ht2", &raw, AltEndian::Little);

        let loaded =
            load_production_index(&basename, RuntimeAltLoadPolicy::new(true, true)).unwrap();

        assert_eq!(loaded.alt.decoded.value.haplotypes, None);
        assert!(loaded.runtime_alt.haplotypes.is_empty());
        assert!(loaded.runtime_alt.haplotype_maxrights.is_empty());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn distinguishes_missing_pair_legacy_tail_and_modern_empty_section() {
        let dir = temp_dir();

        let missing_basename = dir.join("missing_pair");
        write_index_core(&missing_basename);
        let missing = load_index(&missing_basename).unwrap();
        assert!(missing.alt.is_none());
        assert_eq!(missing.files.len(), 6);
        assert!(missing.index.load_alt_index().unwrap().is_none());

        let legacy_tail_basename = dir.join("legacy_tail");
        write_index_core(&legacy_tail_basename);
        write_alt_index_tail(
            &legacy_tail_basename,
            "ht2",
            &empty_alt_db::<u32>(false),
            AltEndian::Little,
        );
        let legacy_tail = load_index(&legacy_tail_basename).unwrap();
        assert_eq!(
            legacy_tail
                .alt
                .as_ref()
                .expect("legacy ALT tail")
                .decoded
                .value
                .haplotypes,
            None
        );

        let modern_basename = dir.join("modern");
        write_index_core(&modern_basename);
        write_alt_index_tail(
            &modern_basename,
            "ht2",
            &empty_alt_db::<u32>(true),
            AltEndian::Little,
        );
        let modern = load_index(&modern_basename).unwrap();
        assert_eq!(
            modern
                .alt
                .as_ref()
                .expect("modern ALT section")
                .decoded
                .value
                .haplotypes,
            Some(Vec::new())
        );

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn loads_u32_and_u64_alt_tails_in_both_endian_orders() {
        let dir = temp_dir();

        for endian in [AltEndian::Little, AltEndian::Big] {
            assert_alt_tail_round_trip::<u32>(&dir, "ht2", endian, false);
            assert_alt_tail_round_trip::<u32>(&dir, "ht2", endian, true);
            assert_alt_tail_round_trip::<u64>(&dir, "ht2l", endian, false);
            assert_alt_tail_round_trip::<u64>(&dir, "ht2l", endian, true);
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_incomplete_alt_file_pairs() {
        let dir = temp_dir();
        let value = empty_alt_db::<u32>(true);
        let (seven, eight) = encode_alt_db(&value, AltEndian::Little).unwrap();

        let seven_only = dir.join("seven_only");
        write_index_core(&seven_only);
        let [seven_path, eight_path] = alt_index_paths(&seven_only, "ht2");
        fs::write(&seven_path, &seven).unwrap();
        assert!(matches!(
            load_index(&seven_only),
            Err(IndexError::IncompleteAltIndexPair {
                present,
                missing
            }) if present == seven_path && missing == eight_path
        ));

        let eight_only = dir.join("eight_only");
        write_index_core(&eight_only);
        let [seven_path, eight_path] = alt_index_paths(&eight_only, "ht2");
        fs::write(&eight_path, &eight).unwrap();
        assert!(matches!(
            load_index(&eight_only),
            Err(IndexError::IncompleteAltIndexPair {
                present,
                missing
            }) if present == eight_path && missing == seven_path
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_truncated_u32_and_u64_alt_files() {
        let dir = temp_dir();

        let small = dir.join("small");
        write_index_core(&small);
        let value = empty_alt_db::<u32>(true);
        let (mut seven, eight) = encode_alt_db(&value, AltEndian::Big).unwrap();
        seven.truncate(3);
        let [seven_path, eight_path] = alt_index_paths(&small, "ht2");
        fs::write(seven_path, seven).unwrap();
        fs::write(eight_path, eight).unwrap();
        assert!(matches!(
            discover_index(&small),
            Err(IndexError::AltCodec {
                source: AltCodecError::Truncated {
                    file: AltFile::Seven,
                    field: "endianness marker",
                    ..
                },
                ..
            })
        ));

        let large = dir.join("large");
        let value = sample_alt_db::<u64>(true);
        let (seven, mut eight) = encode_alt_db(&value, AltEndian::Little).unwrap();
        eight.truncate(4 + u64::BITS as usize / 8 - 1);
        let [seven_path, eight_path] = alt_index_paths(&large, "ht2l");
        fs::write(&seven_path, seven).unwrap();
        fs::write(&eight_path, eight).unwrap();
        assert!(matches!(
            load_alt_index_files::<u64>(&seven_path, &eight_path),
            Err(IndexError::AltCodec {
                source: AltCodecError::Truncated {
                    file: AltFile::Eight,
                    field: "ALT-name count",
                    ..
                },
                ..
            })
        ));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn accepts_dot_one_ht2_path_as_basename_input() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);

        let info = discover_index(dir.join("idx.1.ht2")).unwrap();

        assert_eq!(info.basename, basename);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn discovers_small_local_index_headers() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        write_empty_local_index_set(&basename);

        let info = discover_index(&basename).unwrap();
        let locals = info.local_indexes.as_ref().expect("local indexes");

        assert_eq!(locals.count, 1);
        assert_eq!(locals.line_rate, 7);
        assert_eq!(locals.off_rate, 3);
        assert_eq!(locals.ftab_chars, 6);
        assert!(info.local_index(0, 0).is_none());
        let local = info
            .local_index(0, LOCAL_INDEX_INTERVAL)
            .expect("local index at interval");
        assert_eq!(local.ref_id, 0);
        assert_eq!(local.local_offset, LOCAL_INDEX_INTERVAL);
        assert_eq!(local.joined_offset, 777);
        assert_eq!(local.metadata.len, 0);
        assert!(local.ftab.is_none());
        assert!(info.previous_local_index(local).is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn navigates_previous_small_local_index_like_cxx_hgfm() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        write_two_empty_local_index_set(&basename);

        let info = discover_index(&basename).unwrap();
        let second = info
            .local_index(0, LOCAL_INDEX_INTERVAL)
            .expect("second local index");
        let previous = info
            .previous_local_index(second)
            .expect("previous local index");

        assert_eq!(second.local_offset, LOCAL_INDEX_INTERVAL);
        assert_eq!(previous.local_offset, 0);
        assert_eq!(previous.joined_offset, 100);
        assert!(info.previous_local_index(previous).is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn navigates_next_small_local_index_like_cxx_hgfm() {
        let dir = temp_dir();
        let basename = dir.join("idx");
        write_index_set(&basename);
        write_two_empty_local_index_set(&basename);

        let info = discover_index(&basename).unwrap();
        let first = info.local_index(0, 0).expect("first local index");
        let next = info.next_local_index(first).expect("next local index");

        assert_eq!(first.local_offset, 0);
        assert_eq!(next.local_offset, LOCAL_INDEX_INTERVAL);
        assert_eq!(next.joined_offset, 777);
        assert!(info.next_local_index(next).is_none());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn navigates_u64_local_indexes_above_u32_without_narrowing() {
        let interval = u64::from(LOCAL_INDEX_INTERVAL);
        let current_slot = u64::from(u32::MAX) / interval + 2;
        let previous_offset = (current_slot - 1) * interval;
        let current_offset = current_slot * interval;
        let next_offset = (current_slot + 1) * interval;
        let joined_base = u64::from(u32::MAX) + 50_000;
        let local = |local_offset, joined_offset| LocalIndex::<u64> {
            ref_id: 0,
            local_offset,
            joined_offset,
            metadata: IndexMetadata {
                len: 0,
                gbwt_len: 0,
                num_nodes: 0,
                line_rate: 0,
                off_rate: 0,
                ftab_chars: 0,
                eftab_len: 0,
                linear_fm: false,
                n_pat: 0,
                n_frag: 0,
            },
            ftab: None,
        };
        let slot_count = usize::try_from(current_slot + 2).unwrap();
        let mut slots = vec![None; slot_count];
        slots[0] = Some(local(0, 7));
        slots[usize::try_from(current_slot - 1).unwrap()] =
            Some(local(previous_offset, joined_base - interval));
        slots[usize::try_from(current_slot).unwrap()] = Some(local(current_offset, joined_base));
        slots[usize::try_from(current_slot + 1).unwrap()] =
            Some(local(next_offset, joined_base + interval));

        let mut index = test_index_with_word::<u64>(None);
        index.local_indexes = Some(LocalIndexCollection {
            count: 4,
            line_rate: 0,
            off_rate: 0,
            ftab_chars: 0,
            by_ref: vec![slots],
        });

        let current = index
            .local_index(0, current_offset)
            .expect("high current local index");
        let previous = index
            .previous_local_index(current)
            .expect("high previous local index");
        let next = index
            .next_local_index(current)
            .expect("high next local index");

        assert!(current.local_offset > u64::from(u32::MAX));
        assert_eq!(current.joined_offset, joined_base);
        assert_eq!(previous.local_offset, previous_offset);
        assert_eq!(previous.joined_offset, joined_base - interval);
        assert_eq!(next.local_offset, next_offset);
        assert_eq!(next.joined_offset, joined_base + interval);
        assert_eq!(index.local_index_genome(0, next_offset), Some(next));
        assert!(index.local_index_genome(1u64 << 32, 0).is_none());
        assert!(index.next_local_index(next).is_none());
    }

    #[test]
    fn reports_missing_small_index_files() {
        let dir = temp_dir();
        let basename = dir.join("missing");
        let expected_missing = required_small_index_files(&basename);

        let error = discover_index(&basename).unwrap_err();

        assert!(matches!(
            error,
            IndexError::MissingIndexFiles {
                basename: actual_basename,
                missing,
            } if actual_basename == basename && missing == expected_missing
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn runtime_boundary_rejects_large_until_all_stages_are_supported() {
        let dir = temp_dir();
        let basename = dir.join("large");
        write_large_index_set(&basename);

        let error = discover_index(&basename).unwrap_err();

        assert!(matches!(
            error,
            IndexError::UnsupportedLargeIndex {
                basename: actual_basename,
            } if actual_basename == basename
        ));
        let _ = fs::remove_dir_all(dir);
    }

    fn write_index_set(basename: &Path) {
        write_index_core(basename);
        write_alt_index_tail(
            basename,
            "ht2",
            &empty_alt_db::<u32>(true),
            AltEndian::Little,
        );
    }

    fn write_typed_index_set<I: IndexWord>(basename: &Path, format: IndexFormat) {
        assert_eq!(format.index_width(), I::WIDTH);
        let word = |value| I::from_u64(value).expect("fixture structural word fits");
        let header = GfmHeader {
            endian: AltEndian::Little,
            version: 0x0200_0002,
            len: word(1),
            gbwt_len: word(2),
            num_nodes: word(2),
            line_rate: 7,
            lines_per_side: 2,
            off_rate: 1,
            ftab_chars: 1,
            eftab_len: word(0),
            flags: 0,
            n_pat: word(1),
            plen: vec![word(1)],
        };
        let mut primary = Vec::new();
        push_gfm_header(&mut primary, &header);
        word(0).encode(AltEndian::Little, &mut primary);

        let core_files = core_index_files(basename, format);
        fs::write(&core_files[0], primary).unwrap();
        for path in &core_files[1..] {
            fs::write(path, []).unwrap();
        }
        write_alt_index_tail(
            basename,
            format.extension(),
            &empty_alt_db::<I>(true),
            AltEndian::Little,
        );
    }

    fn write_empty_repeat_index_set(basename: &Path) -> Vec<PathBuf> {
        write_repeat_index_set_with_word::<u32>(basename, IndexFormat::Small, 0, false)
    }

    fn write_repeat_index_set_with_word<I: IndexWord>(
        basename: &Path,
        format: IndexFormat,
        word_base: u64,
        populated_kmer: bool,
    ) -> Vec<PathBuf> {
        assert_eq!(format.index_width(), I::WIDTH);
        let structural = |value| I::from_u64(value).expect("fixture structural word fits");
        let word = |value| I::from_u64(word_base + value).expect("fixture index word fits");
        let repeat_basename = repeat_index_basename(basename);
        let files = required_repeat_index_files(&repeat_basename, format.extension());
        for path in &files {
            fs::write(path, []).unwrap();
        }
        write_minimal_repeat_rfm::<I>(&files[0], &files[1], format, word_base);
        let mut reference_records = Vec::new();
        push_u32(&mut reference_records, 1);
        structural(1).encode(AltEndian::Little, &mut reference_records);
        structural(0).encode(AltEndian::Little, &mut reference_records);
        structural(1).encode(AltEndian::Little, &mut reference_records);
        reference_records.push(1);
        fs::write(&files[2], reference_records).unwrap();
        fs::write(&files[3], [0]).unwrap();

        let (mut seven, eight) =
            encode_alt_db(&empty_alt_db::<I>(true), AltEndian::Little).unwrap();
        structural(1).encode(AltEndian::Little, &mut seven);
        word(20).encode(AltEndian::Little, &mut seven);
        word(40).encode(AltEndian::Little, &mut seven);

        structural(1).encode(AltEndian::Little, &mut seven);
        let repeat_group_end_slot = seven.len();
        push_u64(&mut seven, 0);
        structural(0).encode(AltEndian::Little, &mut seven);
        let repeat_group_end = seven.len() as u64;
        patch_u64(&mut seven, repeat_group_end_slot, repeat_group_end);

        structural(1).encode(AltEndian::Little, &mut seven);
        let kmer_table_end_slot = seven.len();
        push_u64(&mut seven, 0);
        let (kmer_entries, positions) = if populated_kmer {
            (vec![(0x0123_4567_89ab_cdef, word(60))], vec![word(70)])
        } else {
            (Vec::new(), Vec::new())
        };
        let kmer_table = crate::repeat_kmer::RB_KmerTable::<I>::from_parts_with_word(
            5,
            31,
            kmer_entries,
            positions,
        )
        .to_bytes(false)
        .unwrap();
        seven.extend_from_slice(&kmer_table);
        let kmer_table_end = seven.len() as u64;
        patch_u64(&mut seven, kmer_table_end_slot, kmer_table_end);

        fs::write(&files[4], seven).unwrap();
        fs::write(&files[5], eight).unwrap();
        files
    }

    fn write_minimal_repeat_rfm<I: IndexWord>(
        primary_path: &Path,
        secondary_path: &Path,
        format: IndexFormat,
        word_base: u64,
    ) {
        assert_eq!(format.index_width(), I::WIDTH);
        let structural = |value| I::from_u64(value).expect("fixture structural word fits");
        let word = |value| I::from_u64(word_base + value).expect("fixture index word fits");
        let payload = |small_value, large_offset| {
            if word_base == 0 {
                structural(small_value)
            } else {
                word(large_offset)
            }
        };
        let mut primary = Vec::new();
        push_u32(&mut primary, 1);
        push_i32(&mut primary, 0x0200_0002);
        structural(1).encode(AltEndian::Little, &mut primary);
        word(20).encode(AltEndian::Little, &mut primary);
        word(40).encode(AltEndian::Little, &mut primary);
        let file_positions_slot = primary.len();
        push_u64(&mut primary, 0);
        push_u64(&mut primary, 0);

        structural(1).encode(AltEndian::Little, &mut primary);
        structural(2).encode(AltEndian::Little, &mut primary);
        structural(0).encode(AltEndian::Little, &mut primary);
        push_i32(&mut primary, 7);
        push_i32(&mut primary, 0);
        push_i32(&mut primary, 1);
        push_i32(&mut primary, 1);
        structural(0).encode(AltEndian::Little, &mut primary);
        push_i32(&mut primary, 0);
        structural(1).encode(AltEndian::Little, &mut primary);
        structural(1).encode(AltEndian::Little, &mut primary);
        structural(1).encode(AltEndian::Little, &mut primary);
        payload(0, 1).encode(AltEndian::Little, &mut primary);
        payload(0, 2).encode(AltEndian::Little, &mut primary);
        payload(0, 3).encode(AltEndian::Little, &mut primary);
        primary.extend_from_slice(&[0; 128]);
        structural(1).encode(AltEndian::Little, &mut primary);
        payload(0, 4).encode(AltEndian::Little, &mut primary);
        for (small_value, large_offset) in [0, 0, 1, 1, 2].into_iter().zip(5..10) {
            payload(small_value, large_offset).encode(AltEndian::Little, &mut primary);
        }
        for _ in 0..5 {
            payload(0, 10).encode(AltEndian::Little, &mut primary);
        }
        primary.extend_from_slice(b"rep0\0");

        let mut secondary = Vec::new();
        push_u32(&mut secondary, 1);
        payload(0, 11).encode(AltEndian::Little, &mut secondary);

        let primary_end = primary.len() as u64;
        let secondary_end = secondary.len() as u64;
        patch_u64(&mut primary, file_positions_slot, primary_end);
        patch_u64(&mut primary, file_positions_slot + 8, secondary_end);
        fs::write(primary_path, primary).unwrap();
        fs::write(secondary_path, secondary).unwrap();
    }

    fn write_large_index_set(basename: &Path) {
        for path in large_index_files(basename) {
            fs::write(path, b"large").unwrap();
        }
    }

    fn large_gfm_header_fixture(endian: AltEndian) -> GfmHeader<u64> {
        let above_u32 = u64::from(u32::MAX) + 1;
        GfmHeader {
            endian,
            version: 0x0200_0002,
            len: above_u32 + 900_000,
            gbwt_len: above_u32 + 958_359,
            num_nodes: above_u32 + 954_773,
            line_rate: 8,
            lines_per_side: 2,
            off_rate: 5,
            ftab_chars: 10,
            eftab_len: above_u32 + 1278,
            flags: -1,
            n_pat: 2,
            plen: vec![above_u32 + 1_000_000, above_u32 + 500_000],
        }
    }

    fn global_gfm_fixture<I: IndexWord>(
        endian: AltEndian,
        line_rate: i32,
        body_base: u64,
    ) -> GfmGlobalIndex<I> {
        let word = |value| {
            I::from_u64(body_base + value).expect("fixture body word fits selected index width")
        };
        let plain_word =
            |value| I::from_u64(value).expect("fixture structural word fits selected index width");
        let line_size = 1usize << u32::try_from(line_rate).unwrap();

        GfmGlobalIndex {
            header: GfmHeader {
                endian,
                version: 0x0200_0002,
                len: plain_word(6),
                gbwt_len: plain_word(7),
                num_nodes: plain_word(7),
                line_rate,
                lines_per_side: 2,
                off_rate: 1,
                ftab_chars: 1,
                eftab_len: plain_word(2),
                flags: -1,
                n_pat: plain_word(2),
                plen: vec![plain_word(4), plain_word(2)],
            },
            n_frag: plain_word(2),
            rstarts: vec![
                [word(10), word(11), word(12)],
                [word(13), word(14), word(15)],
            ],
            gbwt: (0..line_size)
                .map(|index| ((index * 37 + 11) & 0xff) as u8)
                .collect(),
            zoffs: vec![word(20), word(21)],
            fchr: [word(30), word(31), word(32), word(33), word(34)],
            ftab: vec![word(40), word(41), word(42), word(43), word(44)],
            eftab: vec![word(50), word(51)],
            refnames: vec!["alpha".to_string(), "beta".to_string()],
            offs: vec![word(60), word(61), word(62), word(63)],
        }
    }

    fn reference_fixture<I: IndexWord>(
        endian: AltEndian,
        coordinate_base: u64,
    ) -> GfmReferenceIndex<I> {
        let coordinate = |value| {
            I::from_u64(coordinate_base + value)
                .expect("fixture reference coordinate fits selected index width")
        };
        let plain_word =
            |value| I::from_u64(value).expect("fixture word fits selected index width");

        GfmReferenceIndex {
            endian,
            record_count: plain_word(2),
            records: vec![
                GfmReferenceRecord {
                    off: coordinate(17),
                    len: plain_word(3),
                    first: true,
                },
                GfmReferenceRecord {
                    off: coordinate(29),
                    len: plain_word(2),
                    first: false,
                },
            ],
            packed: vec![0b11_10_01_00, 0b00_00_00_01],
        }
    }

    fn local_gfm_fixture<I: IndexWord>(
        endian: AltEndian,
        coordinate_base: u64,
    ) -> GfmLocalIndexCollection<I> {
        let coordinate = |value| {
            I::from_u64(coordinate_base + value)
                .expect("fixture local coordinate fits selected index width")
        };
        let plain_word =
            |value| I::from_u64(value).expect("fixture word fits selected index width");

        GfmLocalIndexCollection {
            endian,
            count: plain_word(2),
            line_rate: 6,
            lines_per_side: 2,
            off_rate: 1,
            ftab_chars: 1,
            flags: -5,
            indexes: vec![
                GfmLocalIndex {
                    ref_id: coordinate(11),
                    local_offset: coordinate(22),
                    joined_offset: coordinate(33),
                    header: GfmLocalHeader {
                        len: 6,
                        gbwt_len: 0,
                        num_nodes: 0,
                        eftab_len: 2,
                    },
                    body: Some(GfmLocalBody {
                        n_pat: 1,
                        plen: vec![6],
                        n_frag: 1,
                        rstarts: vec![[0, 0, 0]],
                        gbwt: (0..64)
                            .map(|index| ((index * 29 + 7) & 0xff) as u8)
                            .collect(),
                        zoffs: vec![2],
                        fchr: [0, 1, 2, 5, 6],
                        ftab: vec![0, 1, u16::MAX, 4, 7],
                        eftab: vec![0, 0],
                        offs: vec![1, 3, 5, 6],
                    }),
                },
                GfmLocalIndex {
                    ref_id: coordinate(44),
                    local_offset: coordinate(55),
                    joined_offset: coordinate(66),
                    header: GfmLocalHeader {
                        len: 0,
                        gbwt_len: 0,
                        num_nodes: 0,
                        eftab_len: 0,
                    },
                    body: None,
                },
            ],
        }
    }

    fn write_gfm_header_family<I: IndexWord>(
        basename: &Path,
        format: IndexFormat,
        header: &GfmHeader<I>,
    ) {
        let mut primary = Vec::new();
        push_gfm_header(&mut primary, header);

        let core_files = core_index_files(basename, format);
        fs::write(&core_files[0], primary).unwrap();
        for path in &core_files[1..] {
            fs::write(path, []).unwrap();
        }
    }

    fn write_global_gfm_family<I: IndexWord>(
        basename: &Path,
        format: IndexFormat,
        index: &GfmGlobalIndex<I>,
    ) {
        let mut primary = Vec::new();
        push_gfm_header(&mut primary, &index.header);
        index.n_frag.encode(index.header.endian, &mut primary);
        for rstart in &index.rstarts {
            for &value in rstart {
                value.encode(index.header.endian, &mut primary);
            }
        }
        primary.extend_from_slice(&index.gbwt);
        I::from_u64(index.zoffs.len() as u64)
            .expect("fixture zOff count fits selected index width")
            .encode(index.header.endian, &mut primary);
        for &value in &index.zoffs {
            value.encode(index.header.endian, &mut primary);
        }
        for &value in &index.fchr {
            value.encode(index.header.endian, &mut primary);
        }
        for &value in &index.ftab {
            value.encode(index.header.endian, &mut primary);
        }
        for &value in &index.eftab {
            value.encode(index.header.endian, &mut primary);
        }
        for name in &index.refnames {
            primary.extend_from_slice(name.as_bytes());
            primary.push(b'\n');
        }
        primary.push(0);

        let mut secondary = Vec::new();
        push_u32_endian(&mut secondary, 1, index.header.endian);
        for &value in &index.offs {
            value.encode(index.header.endian, &mut secondary);
        }

        let core_files = core_index_files(basename, format);
        fs::write(&core_files[0], primary).unwrap();
        fs::write(&core_files[1], secondary).unwrap();
        for path in &core_files[2..] {
            fs::write(path, []).unwrap();
        }
    }

    fn write_reference_family<I: IndexWord>(
        basename: &Path,
        format: IndexFormat,
        reference: &GfmReferenceIndex<I>,
    ) {
        let core_files = core_index_files(basename, format);
        for path in &core_files {
            fs::write(path, []).unwrap();
        }

        let mut records = Vec::new();
        push_u32_endian(&mut records, 1, reference.endian);
        reference
            .record_count
            .encode(reference.endian, &mut records);
        for record in &reference.records {
            record.off.encode(reference.endian, &mut records);
            record.len.encode(reference.endian, &mut records);
            records.push(u8::from(record.first));
        }
        fs::write(&core_files[2], records).unwrap();
        fs::write(&core_files[3], &reference.packed).unwrap();
    }

    fn write_local_gfm_family<I: IndexWord>(
        basename: &Path,
        format: IndexFormat,
        collection: &GfmLocalIndexCollection<I>,
    ) {
        let core_files = core_index_files(basename, format);
        for path in &core_files {
            fs::write(path, []).unwrap();
        }

        let mut primary = Vec::new();
        push_u32_endian(&mut primary, 1, collection.endian);
        collection.count.encode(collection.endian, &mut primary);
        push_i32_endian(&mut primary, collection.line_rate, collection.endian);
        push_i32_endian(&mut primary, collection.lines_per_side, collection.endian);
        push_i32_endian(&mut primary, collection.off_rate, collection.endian);
        push_i32_endian(&mut primary, collection.ftab_chars, collection.endian);
        push_i32_endian(&mut primary, collection.flags, collection.endian);

        let mut secondary = Vec::new();
        push_u32_endian(&mut secondary, 1, collection.endian);
        for local in &collection.indexes {
            local.ref_id.encode(collection.endian, &mut primary);
            local.local_offset.encode(collection.endian, &mut primary);
            local.joined_offset.encode(collection.endian, &mut primary);
            for value in [
                local.header.len,
                local.header.gbwt_len,
                local.header.num_nodes,
                local.header.eftab_len,
            ] {
                push_u16_endian(&mut primary, value, collection.endian);
            }

            let Some(body) = &local.body else {
                continue;
            };
            push_u16_endian(&mut primary, body.n_pat, collection.endian);
            for &value in &body.plen {
                push_u16_endian(&mut primary, value, collection.endian);
            }
            push_u16_endian(&mut primary, body.n_frag, collection.endian);
            for rstart in &body.rstarts {
                for &value in rstart {
                    push_u16_endian(&mut primary, value, collection.endian);
                }
            }
            primary.extend_from_slice(&body.gbwt);
            push_u16_endian(
                &mut primary,
                u16::try_from(body.zoffs.len()).unwrap(),
                collection.endian,
            );
            for &value in &body.zoffs {
                push_u16_endian(&mut primary, value, collection.endian);
            }
            for &value in &body.fchr {
                push_u16_endian(&mut primary, value, collection.endian);
            }
            for &value in &body.ftab {
                push_u16_endian(&mut primary, value, collection.endian);
            }
            for &value in &body.eftab {
                push_u16_endian(&mut primary, value, collection.endian);
            }
            for &value in &body.offs {
                push_u16_endian(&mut secondary, value, collection.endian);
            }
        }
        primary.push(0);

        fs::write(&core_files[4], primary).unwrap();
        fs::write(&core_files[5], secondary).unwrap();
    }

    fn push_gfm_header<I: IndexWord>(primary: &mut Vec<u8>, header: &GfmHeader<I>) {
        push_u32_endian(primary, 1, header.endian);
        push_u32_endian(primary, header.version, header.endian);
        header.len.encode(header.endian, primary);
        header.gbwt_len.encode(header.endian, primary);
        header.num_nodes.encode(header.endian, primary);
        push_i32_endian(primary, header.line_rate, header.endian);
        push_i32_endian(primary, header.lines_per_side, header.endian);
        push_i32_endian(primary, header.off_rate, header.endian);
        push_i32_endian(primary, header.ftab_chars, header.endian);
        header.eftab_len.encode(header.endian, primary);
        push_i32_endian(primary, header.flags, header.endian);
        header.n_pat.encode(header.endian, primary);
        for &plen in &header.plen {
            plen.encode(header.endian, primary);
        }
    }

    fn test_index(reference: Option<ReferenceInfo>) -> IndexInfo {
        test_index_with_word(reference)
    }

    fn test_index_with_word<I: IndexWord>(reference: Option<ReferenceInfo<I>>) -> IndexInfo<I> {
        let n_pat = reference
            .as_ref()
            .map_or(0usize, |reference| reference.ref_lens.len());
        let n_pat = u64::try_from(n_pat).unwrap();
        let n_pat = I::from_u64(n_pat).unwrap();
        let zero = I::from_u64(0).unwrap();
        IndexInfo {
            basename: PathBuf::from("test"),
            extension: if I::WIDTH == std::mem::size_of::<u64>() {
                "ht2l"
            } else {
                "ht2"
            },
            files: Vec::new(),
            metadata: IndexMetadata {
                len: zero,
                gbwt_len: zero,
                num_nodes: zero,
                line_rate: 0,
                off_rate: 0,
                ftab_chars: 0,
                eftab_len: zero,
                linear_fm: false,
                n_pat,
                n_frag: zero,
            },
            refnames: Vec::new(),
            ftab: None,
            reference,
            local_indexes: None,
        }
    }

    fn fragmented_text_index() -> IndexInfo {
        let mut index = test_index(None);
        let plen = vec![15, 6];
        let rstarts = vec![[0, 0, 2], [4, 0, 8], [9, 0, 13], [11, 1, 0]];
        index.metadata.len = 17;
        index.metadata.n_pat = plen.len() as u32;
        index.metadata.n_frag = rstarts.len() as u32;
        index.ftab = Some(IndexFtab {
            plen,
            rstarts,
            gbwt: Vec::new(),
            zoffs: Vec::new(),
            z_gbwt_byte_offs: Vec::new(),
            z_gbwt_bp_offs: Vec::new(),
            fchr: [0; 5],
            big_endian: false,
            ftab: Vec::new(),
            eftab: Vec::new(),
            offs: Vec::new(),
        });
        index
    }

    fn write_index_core(basename: &Path) {
        let mut header = Vec::new();
        push_u32(&mut header, 1);
        push_u32(&mut header, 0x0200_0002);
        push_u32(&mut header, 900_000);
        push_u32(&mut header, 958_359);
        push_u32(&mut header, 954_773);
        push_i32(&mut header, 7);
        push_i32(&mut header, 2);
        push_i32(&mut header, 4);
        push_i32(&mut header, 10);
        push_u32(&mut header, 1278);
        push_i32(&mut header, -1);
        push_u32(&mut header, 2);
        push_u32(&mut header, 1_000_000);
        push_u32(&mut header, 500_000);
        push_u32(&mut header, 2);
        fs::write(format!("{}.1.ht2", basename.display()), header).unwrap();
        for number in 2..=6 {
            fs::write(format!("{}.{}.ht2", basename.display(), number), []).unwrap();
        }
    }

    fn empty_alt_db<I: IndexWord>(modern: bool) -> AltDb<I> {
        AltDb {
            alts: Vec::new(),
            altnames: Vec::new(),
            haplotypes: modern.then(Vec::new),
        }
    }

    fn sample_alt_db<I: IndexWord>(modern: bool) -> AltDb<I> {
        AltDb {
            alts: vec![Alt {
                pos: alt_word::<I>(0x1020_3040),
                alt_type: AltType::SnpInsertion,
                len: alt_word::<I>(7),
                seq: 0x0123_4567_89ab_cdef,
            }],
            altnames: vec![b"rs-test".to_vec()],
            haplotypes: modern.then(|| {
                vec![Haplotype {
                    left: alt_word::<I>(0x1020_3040),
                    right: alt_word::<I>(0x1020_3046),
                    alts: vec![alt_word::<I>(0)],
                }]
            }),
        }
    }

    fn alt_word<I: IndexWord>(value: u64) -> I {
        I::from_u64(value).expect("test ALT word fits index width")
    }

    fn write_alt_index_tail<I: IndexWord>(
        basename: &Path,
        extension: &str,
        value: &AltDb<I>,
        endian: AltEndian,
    ) -> [PathBuf; 2] {
        let (seven, eight) = encode_alt_db(value, endian).unwrap();
        let paths = alt_index_paths(basename, extension);
        fs::write(&paths[0], seven).unwrap();
        fs::write(&paths[1], eight).unwrap();
        paths
    }

    fn assert_alt_tail_round_trip<I: IndexWord>(
        dir: &Path,
        extension: &str,
        endian: AltEndian,
        modern: bool,
    ) {
        let basename = dir.join(format!(
            "tail_w{}_{}_{}",
            I::WIDTH,
            match endian {
                AltEndian::Little => "le",
                AltEndian::Big => "be",
            },
            if modern { "modern" } else { "legacy" }
        ));
        let expected = sample_alt_db::<I>(modern);
        let [seven_path, eight_path] =
            write_alt_index_tail(&basename, extension, &expected, endian);

        let loaded = load_alt_index_files::<I>(&seven_path, &eight_path)
            .unwrap()
            .expect("ALT files present");

        assert_eq!(loaded.seven_path, seven_path);
        assert_eq!(loaded.eight_path, eight_path);
        assert_eq!(loaded.decoded.endian, endian);
        assert_eq!(loaded.decoded.value, expected);
        assert_eq!(
            loaded.decoded.seven_bytes_consumed,
            fs::metadata(&loaded.seven_path).unwrap().len() as usize
        );
    }

    fn write_empty_local_index_set(basename: &Path) {
        write_local_index_set_with_entries(basename, &[(0, LOCAL_INDEX_INTERVAL, 777)]);
    }

    fn write_two_empty_local_index_set(basename: &Path) {
        write_local_index_set_with_entries(
            basename,
            &[(0, 0, 100), (0, LOCAL_INDEX_INTERVAL, 777)],
        );
    }

    fn write_local_index_set_with_entries(basename: &Path, entries: &[(u32, u32, u32)]) {
        let mut primary = Vec::new();
        push_u32(&mut primary, 1);
        push_u32(&mut primary, entries.len() as u32);
        push_i32(&mut primary, 7);
        push_i32(&mut primary, 1);
        push_i32(&mut primary, 3);
        push_i32(&mut primary, 6);
        push_i32(&mut primary, 0);
        for &(ref_id, local_offset, joined_offset) in entries {
            push_u32(&mut primary, ref_id);
            push_u32(&mut primary, local_offset);
            push_u32(&mut primary, joined_offset);
            push_u16(&mut primary, 0);
            push_u16(&mut primary, 0);
            push_u16(&mut primary, 0);
            push_u16(&mut primary, 0);
        }
        fs::write(format!("{}.5.ht2", basename.display()), primary).unwrap();

        let mut secondary = Vec::new();
        push_u32(&mut secondary, 1);
        fs::write(format!("{}.6.ht2", basename.display()), secondary).unwrap();
    }

    fn push_u32(buffer: &mut Vec<u8>, value: u32) {
        buffer.extend(value.to_le_bytes());
    }

    fn push_u32_endian(buffer: &mut Vec<u8>, value: u32, endian: AltEndian) {
        buffer.extend(match endian {
            AltEndian::Little => value.to_le_bytes(),
            AltEndian::Big => value.to_be_bytes(),
        });
    }

    fn push_u16(buffer: &mut Vec<u8>, value: u16) {
        buffer.extend(value.to_le_bytes());
    }

    fn push_u16_endian(buffer: &mut Vec<u8>, value: u16, endian: AltEndian) {
        buffer.extend(match endian {
            AltEndian::Little => value.to_le_bytes(),
            AltEndian::Big => value.to_be_bytes(),
        });
    }

    fn push_u64(buffer: &mut Vec<u8>, value: u64) {
        buffer.extend(value.to_le_bytes());
    }

    fn patch_u64(buffer: &mut [u8], offset: usize, value: u64) {
        buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn push_i32(buffer: &mut Vec<u8>, value: i32) {
        buffer.extend(value.to_le_bytes());
    }

    fn push_i32_endian(buffer: &mut Vec<u8>, value: i32, endian: AltEndian) {
        buffer.extend(match endian {
            AltEndian::Little => value.to_le_bytes(),
            AltEndian::Big => value.to_be_bytes(),
        });
    }

    fn fixture_hash_bytes(values: &[u8]) -> u64 {
        values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
            (hash ^ u64::from(value)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    fn fixture_hash_words<I: IndexWord>(values: impl IntoIterator<Item = I>) -> u64 {
        values
            .into_iter()
            .fold(0xcbf2_9ce4_8422_2325, |hash, value| {
                (hash ^ value.into_u64()).wrapping_mul(0x0000_0100_0000_01b3)
            })
    }

    struct AuthoritativeIndexFixtures {
        dir: PathBuf,
        small_basename: PathBuf,
        large_basename: PathBuf,
    }

    impl Drop for AuthoritativeIndexFixtures {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn authoritative_small_and_large_indexes() -> AuthoritativeIndexFixtures {
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let reference = workspace.join("evaluation/tests/the_small_example/small.fa");
        assert!(
            reference.is_file(),
            "missing authoritative fixture reference"
        );

        let dir = temp_dir();
        let small_basename = dir.join("small");
        let large_basename = dir.join("large");
        for (builder, basename) in [
            (workspace.join("hisat2-build-s"), &small_basename),
            (workspace.join("hisat2-build-l"), &large_basename),
        ] {
            assert!(
                builder.is_file(),
                "missing C++ index builder: {}",
                builder.display()
            );
            let output = Command::new(&builder)
                .arg("-q")
                .arg(&reference)
                .arg(basename)
                .output()
                .unwrap_or_else(|error| panic!("failed to run {}: {error}", builder.display()));
            assert!(
                output.status.success(),
                "{} failed with {}\nstdout:\n{}\nstderr:\n{}",
                builder.display(),
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }

        AuthoritativeIndexFixtures {
            dir,
            small_basename,
            large_basename,
        }
    }

    fn authoritative_small_and_large_repeat_indexes() -> AuthoritativeIndexFixtures {
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fixture = workspace.join("evaluation/tests/repeat_minimal");
        let reference = fixture.join("genome.fa");
        let repeat_reference = fixture.join("repeat.fa");
        let repeat_info = fixture.join("repeat.info");
        for path in [&reference, &repeat_reference, &repeat_info] {
            assert!(
                path.is_file(),
                "missing authoritative fixture: {}",
                path.display()
            );
        }

        let dir = temp_dir();
        let small_basename = dir.join("small_repeat");
        let large_basename = dir.join("large_repeat");
        for (builder, basename) in [
            (workspace.join("hisat2-build-s"), &small_basename),
            (workspace.join("hisat2-build-l"), &large_basename),
        ] {
            assert!(
                builder.is_file(),
                "missing C++ index builder: {}",
                builder.display()
            );
            let output = Command::new(&builder)
                .arg("-q")
                .arg("--repeat-ref")
                .arg(&repeat_reference)
                .arg("--repeat-info")
                .arg(&repeat_info)
                .arg(&reference)
                .arg(basename)
                .output()
                .unwrap_or_else(|error| panic!("failed to run {}: {error}", builder.display()));
            assert!(
                output.status.success(),
                "{} failed with {}\nstdout:\n{}\nstderr:\n{}",
                builder.display(),
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }

        AuthoritativeIndexFixtures {
            dir,
            small_basename,
            large_basename,
        }
    }

    fn temp_dir() -> PathBuf {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "hisat2_rs_index_test_{}_{}",
            std::process::id(),
            suffix
        ));
        fs::create_dir(&path).unwrap();
        path
    }
}
