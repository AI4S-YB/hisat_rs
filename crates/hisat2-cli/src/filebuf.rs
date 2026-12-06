#[cfg(not(windows))]
use std::ffi::CString;
use std::ffi::c_void;
use std::io;
use std::os::raw::{c_char, c_int};
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Mutex;

pub const OUTFILE_BUF_SIZE: usize = 16 * 1024;
const CPP_STRING_STDIO_BUFFER_SIZE: usize = 10 * 1024 * 1024;

mod cstdio {
    use super::{c_char, c_int, c_void};

    #[repr(C)]
    pub(super) struct File {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        #[cfg(not(windows))]
        #[cfg_attr(target_vendor = "apple", link_name = "__stdoutp")]
        pub(super) static mut stdout: *mut File;

        #[cfg(windows)]
        pub(super) fn __acrt_iob_func(index: u32) -> *mut File;
        #[cfg(windows)]
        pub(super) fn _wfopen(path: *const u16, mode: *const u16) -> *mut File;
        #[cfg(not(windows))]
        pub(super) fn fopen(path: *const c_char, mode: *const c_char) -> *mut File;
        pub(super) fn fwrite(
            ptr: *const c_void,
            size: usize,
            count: usize,
            stream: *mut File,
        ) -> usize;
        pub(super) fn fclose(stream: *mut File) -> c_int;
        pub(super) fn setvbuf(
            stream: *mut File,
            buffer: *mut c_char,
            mode: c_int,
            size: usize,
        ) -> c_int;
    }

    // glibc and the C++ authority use zero for _IOFBF.
    pub(super) const IOFBF: c_int = 0;
}

trait FwriteSink {
    fn fwrite_item(&mut self, bytes: &[u8]) -> usize;
    fn close(&mut self);
}

struct CFileSink {
    file: Option<NonNull<cstdio::File>>,
    close_on_close: bool,
}

// Access to the FILE* is serialized by the owning buffer or by libc fwrite.
unsafe impl Send for CFileSink {}

impl CFileSink {
    fn open(path: &Path, binary: bool, large_stdio_buffer: bool) -> io::Result<Self> {
        let file =
            NonNull::new(open_stdio_file(path, binary)?).ok_or_else(io::Error::last_os_error)?;

        if large_stdio_buffer
            && unsafe {
                cstdio::setvbuf(
                    file.as_ptr(),
                    ptr::null_mut(),
                    cstdio::IOFBF,
                    CPP_STRING_STDIO_BUFFER_SIZE,
                )
            } != 0
        {
            eprintln!(
                "Warning: Could not allocate the proper buffer size for output file stream. "
            );
        }

        Ok(Self {
            file: Some(file),
            close_on_close: true,
        })
    }

    fn stdout() -> Self {
        #[cfg(windows)]
        let stream = unsafe { cstdio::__acrt_iob_func(1) };
        #[cfg(not(windows))]
        let stream = unsafe { cstdio::stdout };
        let file = NonNull::new(stream).expect("C stdout pointer must be initialized");
        Self {
            file: Some(file),
            close_on_close: false,
        }
    }

    fn file(&self) -> NonNull<cstdio::File> {
        self.file.expect("C FILE must remain open until close")
    }
}

#[cfg(not(windows))]
fn open_stdio_file(path: &Path, binary: bool) -> io::Result<*mut cstdio::File> {
    let path = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "alignment output path contains an interior NUL byte",
        )
    })?;
    let mode: &[u8] = if binary { b"wb\0" } else { b"w\0" };
    Ok(unsafe { cstdio::fopen(path.as_ptr(), mode.as_ptr().cast::<c_char>()) })
}

#[cfg(windows)]
fn open_stdio_file(path: &Path, binary: bool) -> io::Result<*mut cstdio::File> {
    let mut path: Vec<u16> = path.as_os_str().encode_wide().collect();
    if path.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "alignment output path contains an interior NUL byte",
        ));
    }
    path.push(0);
    let mode = [u16::from(b'w'), if binary { u16::from(b'b') } else { 0 }, 0];
    Ok(unsafe { cstdio::_wfopen(path.as_ptr(), mode.as_ptr()) })
}

impl FwriteSink for CFileSink {
    fn fwrite_item(&mut self, bytes: &[u8]) -> usize {
        unsafe {
            cstdio::fwrite(
                bytes.as_ptr().cast::<c_void>(),
                bytes.len(),
                1,
                self.file().as_ptr(),
            )
        }
    }

    fn close(&mut self) {
        if self.close_on_close {
            if let Some(file) = self.file.take() {
                // C++ OutFileBuf ignores fclose's return value.
                let _ = unsafe { cstdio::fclose(file.as_ptr()) };
            }
        }
    }
}

struct OutFileBufCore<S: FwriteSink> {
    sink: S,
    buffer: [u8; OUTFILE_BUF_SIZE],
    cur: usize,
    closed: bool,
}

impl<S: FwriteSink> OutFileBufCore<S> {
    fn new(sink: S) -> Self {
        Self {
            sink,
            buffer: [0; OUTFILE_BUF_SIZE],
            cur: 0,
            closed: false,
        }
    }

    fn write(&mut self, byte: u8) -> io::Result<()> {
        self.assert_open();
        if self.cur == OUTFILE_BUF_SIZE {
            self.flush_buffer()?;
        }
        self.buffer[self.cur] = byte;
        self.cur += 1;
        Ok(())
    }

    fn write_string(&mut self, value: &str) -> io::Result<()> {
        self.write_chars(value.as_bytes())
    }

    fn write_chars(&mut self, value: &[u8]) -> io::Result<()> {
        self.assert_open();
        let len = value.len();

        if len > OUTFILE_BUF_SIZE - self.cur {
            if self.cur > 0 {
                self.flush_buffer()?;
            }
            if len >= OUTFILE_BUF_SIZE {
                // filebuf.h:600-601 and 644-645 ignore this fwrite result.
                let _ = self.sink.fwrite_item(value);
            } else {
                debug_assert_eq!(self.cur, 0);
                self.buffer[..len].copy_from_slice(value);
                self.cur = len;
            }
        } else {
            let end = self.cur + len;
            self.buffer[self.cur..end].copy_from_slice(value);
            self.cur = end;
        }

        debug_assert!(self.cur <= OUTFILE_BUF_SIZE);
        Ok(())
    }

    fn close(&mut self) -> io::Result<()> {
        if self.closed {
            return Ok(());
        }
        if self.cur > 0 {
            self.flush_buffer()?;
        }
        self.closed = true;
        self.sink.close();
        Ok(())
    }

    fn closed(&self) -> bool {
        self.closed
    }

    fn assert_open(&self) {
        assert!(!self.closed, "cannot write to a closed OutFileBuf");
    }

    fn flush_buffer(&mut self) -> io::Result<()> {
        if self.sink.fwrite_item(&self.buffer[..self.cur]) == 0 {
            eprintln!("Error while flushing and closing output");
            return Err(io::Error::other("Error while flushing and closing output"));
        }
        self.cur = 0;
        Ok(())
    }
}

impl<S: FwriteSink> Drop for OutFileBufCore<S> {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            panic!("OutFileBuf implicit close failed: {error}");
        }
    }
}

/// Mechanical C-stdio-backed port of C++ `OutFileBuf` from `filebuf.h`.
///
/// This preserves both buffering layers used by the authority: the explicit
/// 16 KiB `OutFileBuf` buffer and the libc `FILE*` buffer below `fwrite`.
/// Consequently, `process::exit` can flush bytes held by libc without running
/// this value's `Drop`, while `process::abort` leaves those bytes unflushed.
///
/// C++ can throw from `close()`, including through its destructor. Rust `Drop`
/// cannot return an `io::Error`, so callers that need the error must call
/// [`Self::close`] explicitly. Implicit close uses the same path and panics on
/// error; it performs no recovery flush.
pub struct OutFileBuf {
    core: OutFileBufCore<CFileSink>,
}

/// Shared per-read metrics buffer.
///
/// Unlike the C++ authority, which shares `OutFileBuf` state between workers
/// without synchronization, this wrapper serializes complete metrics reports.
/// That keeps every row intact and avoids data races on the cursor and buffer.
pub struct SharedMetricsOutFileBuf {
    core: Mutex<OutFileBufCore<CFileSink>>,
}

impl SharedMetricsOutFileBuf {
    pub fn open(path: impl AsRef<Path>, binary: bool) -> io::Result<Self> {
        Ok(Self {
            // hisat2.cpp constructs the metrics sink with the std::string
            // OutFileBuf constructor, which installs a 10 MiB stdio buffer.
            core: Mutex::new(OutFileBufCore::new(CFileSink::open(
                path.as_ref(),
                binary,
                true,
            )?)),
        })
    }

    pub fn write_bytes(&self, value: &[u8]) -> io::Result<()> {
        self.lock_core().write_chars(value)
    }

    pub(crate) fn write_char(&self, value: u8) -> io::Result<()> {
        self.lock_core().write(value)
    }

    pub(crate) fn write_chars(&self, value: &[u8]) -> io::Result<()> {
        self.write_bytes(value)
    }

    /// Writes one complete rendered report while holding a single lock.
    ///
    /// A report can contain the first header followed by one row, or just one
    /// row. Keeping the whole payload in one critical section prevents fields
    /// from different workers from being interleaved.
    pub fn write_metrics_report(&self, rendered: &[u8]) -> io::Result<()> {
        self.lock_core().write_chars(rendered)
    }

    fn lock_core(&self) -> std::sync::MutexGuard<'_, OutFileBufCore<CFileSink>> {
        self.core
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn close(&self) -> io::Result<()> {
        self.lock_core().close()
    }
}

impl OutFileBuf {
    /// Maps `OutFileBuf(const char*, bool)` at `filebuf.h:546-555`.
    ///
    /// This is the constructor selected by `hisat2.cpp:3767` for `-S` output
    /// and intentionally leaves the `FILE*` with libc's default buffering.
    pub fn open(path: impl AsRef<Path>, binary: bool) -> io::Result<Self> {
        Ok(Self {
            core: OutFileBufCore::new(CFileSink::open(path.as_ref(), binary, false)?),
        })
    }

    /// Maps the `std::string` overload at `filebuf.h:531-541`.
    pub fn open_with_large_stdio_buffer(path: impl AsRef<Path>, binary: bool) -> io::Result<Self> {
        Ok(Self {
            core: OutFileBufCore::new(CFileSink::open(path.as_ref(), binary, true)?),
        })
    }

    /// Maps the default stdout constructor at `filebuf.h:560-562`.
    pub fn stdout() -> Self {
        Self {
            core: OutFileBufCore::new(CFileSink::stdout()),
        }
    }

    /// Mechanical equivalent of `OutFileBuf::write(char)`.
    pub fn write(&mut self, byte: u8) -> io::Result<()> {
        self.core.write(byte)
    }

    /// Mechanical equivalent of `OutFileBuf::writeString`.
    ///
    /// `OutputQueue::finishRead` passes each completed record through this
    /// boundary at `outq.cpp:64-68`; this standalone port is not wired there.
    pub fn write_string(&mut self, value: &str) -> io::Result<()> {
        self.core.write_string(value)
    }

    pub fn write_bytes(&mut self, value: &[u8]) -> io::Result<()> {
        self.core.write_chars(value)
    }

    /// Mechanical equivalent of `OutFileBuf::writeChars`.
    pub fn write_chars(&mut self, value: &[u8]) -> io::Result<()> {
        self.core.write_chars(value)
    }

    /// Flushes the 16 KiB layer, then calls `fclose` for owned files.
    ///
    /// As in C++, closing the stdout-backed form does not call `fflush(stdout)`.
    pub fn close(&mut self) -> io::Result<()> {
        self.core.close()
    }

    pub fn closed(&self) -> bool {
        self.core.closed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::fs;
    use std::path::PathBuf;
    use std::process::{self, Command, Stdio};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::{SystemTime, UNIX_EPOCH};

    const TERMINATION_RECORD_SIZE: usize = 18_290;
    const HELPER_MODE_ENV: &str = "HISAT2_FILEBUF_TERMINATION_MODE";
    const HELPER_PATH_ENV: &str = "HISAT2_FILEBUF_TERMINATION_PATH";

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    #[derive(Default)]
    struct RecordedWrites {
        blocks: Vec<Vec<u8>>,
        close_count: usize,
    }

    #[derive(Clone)]
    struct RecordingSink {
        recorded: Rc<RefCell<RecordedWrites>>,
    }

    impl RecordingSink {
        fn new() -> (Self, Rc<RefCell<RecordedWrites>>) {
            let recorded = Rc::new(RefCell::new(RecordedWrites::default()));
            (
                Self {
                    recorded: Rc::clone(&recorded),
                },
                recorded,
            )
        }
    }

    impl FwriteSink for RecordingSink {
        fn fwrite_item(&mut self, bytes: &[u8]) -> usize {
            self.recorded.borrow_mut().blocks.push(bytes.to_vec());
            1
        }

        fn close(&mut self) {
            self.recorded.borrow_mut().close_count += 1;
        }
    }

    fn block_lengths(recorded: &Rc<RefCell<RecordedWrites>>) -> Vec<usize> {
        recorded.borrow().blocks.iter().map(Vec::len).collect()
    }

    #[test]
    fn write_char_keeps_16384_bytes_buffered_until_the_next_char() {
        let (sink, recorded) = RecordingSink::new();
        let mut output = OutFileBufCore::new(sink);

        for _ in 0..OUTFILE_BUF_SIZE {
            output.write(b'a').unwrap();
        }
        assert!(recorded.borrow().blocks.is_empty());
        assert_eq!(output.cur, OUTFILE_BUF_SIZE);

        output.write(b'b').unwrap();
        assert_eq!(block_lengths(&recorded), [OUTFILE_BUF_SIZE]);
        assert_eq!(output.cur, 1);

        output.close().unwrap();
        assert_eq!(block_lengths(&recorded), [OUTFILE_BUF_SIZE, 1]);
        assert!(output.closed());
    }

    #[test]
    fn write_chars_observes_16383_16384_and_16385_boundaries() {
        for len in [OUTFILE_BUF_SIZE - 1, OUTFILE_BUF_SIZE, OUTFILE_BUF_SIZE + 1] {
            let (sink, recorded) = RecordingSink::new();
            let mut output = OutFileBufCore::new(sink);
            let value = vec![b'x'; len];

            output.write_chars(&value).unwrap();
            if len <= OUTFILE_BUF_SIZE {
                assert!(recorded.borrow().blocks.is_empty(), "len={len}");
                assert_eq!(output.cur, len, "len={len}");
            } else {
                assert_eq!(block_lengths(&recorded), [len], "len={len}");
                assert_eq!(output.cur, 0, "len={len}");
            }

            output.close().unwrap();
            assert_eq!(block_lengths(&recorded), [len], "len={len}");
        }
    }

    #[test]
    fn overflowing_sub_buffer_block_flushes_prefix_then_stays_buffered() {
        let (sink, recorded) = RecordingSink::new();
        let mut output = OutFileBufCore::new(sink);

        output.write_chars(b"ab").unwrap();
        output
            .write_chars(&vec![b'c'; OUTFILE_BUF_SIZE - 1])
            .unwrap();

        assert_eq!(block_lengths(&recorded), [2]);
        assert_eq!(output.cur, OUTFILE_BUF_SIZE - 1);

        output.close().unwrap();
        assert_eq!(block_lengths(&recorded), [2, OUTFILE_BUF_SIZE - 1]);
    }

    #[test]
    fn overflowing_16384_byte_string_flushes_prefix_then_writes_directly() {
        let (sink, recorded) = RecordingSink::new();
        let mut output = OutFileBufCore::new(sink);

        output.write_string("p").unwrap();
        output.write_string(&"s".repeat(OUTFILE_BUF_SIZE)).unwrap();

        assert_eq!(block_lengths(&recorded), [1, OUTFILE_BUF_SIZE]);
        assert_eq!(output.cur, 0);

        output.close().unwrap();
        assert_eq!(block_lengths(&recorded), [1, OUTFILE_BUF_SIZE]);
    }

    #[test]
    fn close_flushes_once_and_is_idempotent() {
        let (sink, recorded) = RecordingSink::new();
        let mut output = OutFileBufCore::new(sink);

        output.write_chars(b"pending").unwrap();
        output.close().unwrap();
        output.close().unwrap();

        assert_eq!(block_lengths(&recorded), [b"pending".len()]);
        assert_eq!(recorded.borrow().close_count, 1);
        assert!(output.closed());
    }

    #[test]
    fn drop_uses_the_same_close_path_for_pending_bytes() {
        let (sink, recorded) = RecordingSink::new();
        {
            let mut output = OutFileBufCore::new(sink);
            output.write_chars(b"drop-pending").unwrap();
        }

        assert_eq!(block_lengths(&recorded), [b"drop-pending".len()]);
        assert_eq!(recorded.borrow().close_count, 1);
    }

    struct FailOnceSink {
        attempts: Rc<Cell<usize>>,
    }

    impl FwriteSink for FailOnceSink {
        fn fwrite_item(&mut self, _bytes: &[u8]) -> usize {
            let attempt = self.attempts.get();
            self.attempts.set(attempt + 1);
            usize::from(attempt != 0)
        }

        fn close(&mut self) {}
    }

    #[test]
    fn explicit_close_reports_flush_error_before_marking_closed() {
        let attempts = Rc::new(Cell::new(0));
        let sink = FailOnceSink {
            attempts: Rc::clone(&attempts),
        };
        let mut output = OutFileBufCore::new(sink);
        output.write_chars(b"pending").unwrap();

        assert!(output.close().is_err());
        assert!(!output.closed());
        assert_eq!(output.cur, b"pending".len());
        assert_eq!(attempts.get(), 1);

        output.close().unwrap();
        assert!(output.closed());
        assert_eq!(attempts.get(), 2);
    }

    struct AlwaysFailSink;

    impl FwriteSink for AlwaysFailSink {
        fn fwrite_item(&mut self, _bytes: &[u8]) -> usize {
            0
        }

        fn close(&mut self) {}
    }

    #[test]
    fn direct_large_write_preserves_cpp_unchecked_fwrite_behavior() {
        let mut output = OutFileBufCore::new(AlwaysFailSink);

        output
            .write_chars(&vec![b'x'; OUTFILE_BUF_SIZE + 1])
            .unwrap();
        assert_eq!(output.cur, 0);
        output.close().unwrap();
    }

    #[test]
    fn implicit_close_panics_when_drop_cannot_return_the_flush_error() {
        let panic = std::panic::catch_unwind(|| {
            let mut output = OutFileBufCore::new(AlwaysFailSink);
            output.write_chars(b"pending").unwrap();
        });

        assert!(panic.is_err());
    }

    #[test]
    fn concrete_c_stdio_close_flushes_the_second_buffering_layer() {
        let path = TempPath::new("close");
        let mut output = OutFileBuf::open(path.as_path(), false).unwrap();
        let record = "x".repeat(TERMINATION_RECORD_SIZE);

        output.write_string(&record).unwrap();
        assert_eq!(fs::metadata(path.as_path()).unwrap().len(), 16_384);

        output.close().unwrap();
        assert_eq!(
            fs::metadata(path.as_path()).unwrap().len(),
            TERMINATION_RECORD_SIZE as u64
        );
    }

    #[test]
    fn shared_metrics_writes_complete_rows_without_interleaving() {
        const THREADS: usize = 8;
        const ROWS_PER_THREAD: usize = 500;

        let path = TempPath::new("shared-metrics-rows");
        let output = Arc::new(SharedMetricsOutFileBuf::open(path.as_path(), false).unwrap());
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut workers = Vec::new();

        for thread_id in 0..THREADS {
            let output = Arc::clone(&output);
            let barrier = Arc::clone(&barrier);
            workers.push(std::thread::spawn(move || {
                barrier.wait();
                for row_id in 0..ROWS_PER_THREAD {
                    let row = format!("thread-{thread_id}:row-{row_id}:{}\n", "x".repeat(96));
                    output.write_metrics_report(row.as_bytes()).unwrap();
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
        output.close().unwrap();

        let contents = fs::read_to_string(path.as_path()).unwrap();
        let mut rows = contents.lines().collect::<Vec<_>>();
        rows.sort_unstable();
        let mut expected = Vec::new();
        for thread_id in 0..THREADS {
            for row_id in 0..ROWS_PER_THREAD {
                expected.push(format!(
                    "thread-{thread_id}:row-{row_id}:{}",
                    "x".repeat(96)
                ));
            }
        }
        expected.sort_unstable();
        assert_eq!(rows, expected);
    }

    #[test]
    fn c_stdio_exit_and_abort_match_cpp_partial_persistence() {
        let exit_path = TempPath::new("exit");
        let exit_status = run_termination_helper("exit", exit_path.as_path());
        assert_eq!(exit_status.code(), Some(71));
        assert_eq!(
            fs::metadata(exit_path.as_path()).unwrap().len(),
            TERMINATION_RECORD_SIZE as u64
        );

        let abort_path = TempPath::new("abort");
        let abort_status = run_termination_helper("abort", abort_path.as_path());
        assert!(!abort_status.success());
        assert_eq!(fs::metadata(abort_path.as_path()).unwrap().len(), 16_384);
    }

    #[test]
    fn c_stdio_termination_helper() {
        let Some(mode) = std::env::var_os(HELPER_MODE_ENV) else {
            return;
        };
        let path = PathBuf::from(
            std::env::var_os(HELPER_PATH_ENV).expect("termination helper path must be set"),
        );
        let mut output = OutFileBuf::open(path, false).unwrap();
        let record = "x".repeat(TERMINATION_RECORD_SIZE);
        output.write_string(&record).unwrap();

        match mode.to_str().unwrap() {
            "exit" => process::exit(71),
            "abort" => process::abort(),
            unexpected => panic!("unexpected termination helper mode: {unexpected}"),
        }
    }

    fn run_termination_helper(mode: &str, path: &Path) -> process::ExitStatus {
        Command::new(std::env::current_exe().unwrap())
            .args(["c_stdio_termination_helper", "--nocapture"])
            .env(HELPER_MODE_ENV, mode)
            .env(HELPER_PATH_ENV, path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .unwrap()
    }

    struct TempPath {
        path: PathBuf,
    }

    impl TempPath {
        fn new(label: &str) -> Self {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            Self {
                path: std::env::temp_dir().join(format!(
                    "hisat2-filebuf-{label}-{}-{timestamp}-{id}",
                    process::id()
                )),
            }
        }

        fn as_path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }
}
