use std::fmt;
use std::io;
use std::process;
use std::sync::{Arc, Mutex, MutexGuard};

pub const NFLUSH_THRESH: usize = 8;

pub trait OutputQueueWriter: Send {
    fn write_record_group(&mut self, record_group: &[u8]) -> io::Result<()>;
    fn close(&mut self) -> io::Result<()>;
}

#[cfg(test)]
trait OutputBytesExt {
    fn push_str(&mut self, value: &str);
}

#[cfg(test)]
impl OutputBytesExt for Vec<u8> {
    fn push_str(&mut self, value: &str) {
        self.extend_from_slice(value.as_bytes());
    }
}

#[derive(Debug)]
pub struct OutputQueue {
    output: Vec<u8>,
    output_record_groups: Vec<Vec<u8>>,
    cur: usize,
    nstarted: usize,
    nfinished: usize,
    nflushed: usize,
    lines: Vec<Vec<u8>>,
    started: Vec<bool>,
    finished: Vec<bool>,
    reorder: bool,
}

impl OutputQueue {
    pub fn new(reorder: bool, rdid: usize) -> Self {
        Self {
            output: Vec::new(),
            output_record_groups: Vec::new(),
            cur: rdid,
            nstarted: 0,
            nfinished: 0,
            nflushed: 0,
            lines: Vec::new(),
            started: Vec::new(),
            finished: Vec::new(),
            reorder,
        }
    }

    pub fn begin_read(&mut self, rdid: usize, _thread_id: usize) {
        self.nstarted += 1;
        if !self.reorder {
            return;
        }

        assert!(rdid >= self.cur);
        assert_eq!(self.lines.len(), self.finished.len());
        assert_eq!(self.lines.len(), self.started.len());
        let offset = rdid - self.cur;
        if offset >= self.lines.len() {
            let new_len = offset + 1;
            self.lines.resize_with(new_len, Vec::new);
            self.started.resize(new_len, false);
            self.finished.resize(new_len, false);
        }
        self.started[offset] = true;
        self.finished[offset] = false;
    }

    pub fn finish_read(&mut self, record_group: impl AsRef<[u8]>, rdid: usize, _thread_id: usize) {
        let record_group = record_group.as_ref().to_vec();
        if self.reorder {
            assert!(rdid >= self.cur);
            assert_eq!(self.lines.len(), self.finished.len());
            assert_eq!(self.lines.len(), self.started.len());
            let offset = rdid - self.cur;
            assert!(offset < self.lines.len());
            assert!(self.started[offset]);
            assert!(!self.finished[offset]);
            self.lines[offset] = record_group;
            self.nfinished += 1;
            self.finished[offset] = true;
            self.flush(false);
        } else {
            self.append_output_record_group(record_group);
            self.nfinished += 1;
            self.nflushed += 1;
        }
    }

    fn finish_read_to_writer(
        &mut self,
        record_group: Vec<u8>,
        rdid: usize,
        _thread_id: usize,
        writer: &mut dyn OutputQueueWriter,
    ) -> io::Result<()> {
        if self.reorder {
            assert!(rdid >= self.cur);
            assert_eq!(self.lines.len(), self.finished.len());
            assert_eq!(self.lines.len(), self.started.len());
            let offset = rdid - self.cur;
            assert!(offset < self.lines.len());
            assert!(self.started[offset]);
            assert!(!self.finished[offset]);
            self.lines[offset] = record_group;
            self.nfinished += 1;
            self.finished[offset] = true;
            self.flush_to_writer(false, writer)
        } else {
            writer.write_record_group(&record_group)?;
            self.nfinished += 1;
            self.nflushed += 1;
            Ok(())
        }
    }

    pub fn flush(&mut self, force: bool) {
        if !self.reorder {
            return;
        }

        let nflush = self
            .finished
            .iter()
            .take_while(|finished| **finished)
            .count();
        if !force && nflush < NFLUSH_THRESH {
            return;
        }

        for index in 0..nflush {
            assert!(self.started[index]);
            assert!(self.finished[index]);
        }
        let record_groups = self.lines.drain(..nflush).collect::<Vec<_>>();
        for record_group in record_groups {
            self.append_output_record_group(record_group);
        }
        self.started.drain(..nflush);
        self.finished.drain(..nflush);
        self.cur += nflush;
        self.nflushed += nflush;
    }

    fn flush_to_writer(
        &mut self,
        force: bool,
        writer: &mut dyn OutputQueueWriter,
    ) -> io::Result<()> {
        if !self.reorder {
            return Ok(());
        }

        let nflush = self
            .finished
            .iter()
            .take_while(|finished| **finished)
            .count();
        if !force && nflush < NFLUSH_THRESH {
            return Ok(());
        }

        for index in 0..nflush {
            assert!(self.started[index]);
            assert!(self.finished[index]);
            writer.write_record_group(&self.lines[index])?;
        }
        self.lines.drain(..nflush);
        self.started.drain(..nflush);
        self.finished.drain(..nflush);
        self.cur += nflush;
        self.nflushed += nflush;
        Ok(())
    }

    pub fn size(&self) -> usize {
        self.lines.len()
    }

    pub fn num_flushed(&self) -> usize {
        self.nflushed
    }

    pub fn num_started(&self) -> usize {
        self.nstarted
    }

    pub fn num_finished(&self) -> usize {
        self.nfinished
    }

    pub fn output(&self) -> &[u8] {
        &self.output
    }

    pub fn take_output(&mut self) -> Vec<u8> {
        self.output_record_groups.clear();
        std::mem::take(&mut self.output)
    }

    #[cfg(test)]
    pub(crate) fn take_output_record_groups(&mut self) -> Vec<Vec<u8>> {
        self.output.clear();
        std::mem::take(&mut self.output_record_groups)
    }

    fn append_output_record_group(&mut self, record_group: Vec<u8>) {
        self.output.extend_from_slice(&record_group);
        self.output_record_groups.push(record_group);
    }
}

pub struct OutputQueueWithWriter {
    queue: OutputQueue,
    writer: Box<dyn OutputQueueWriter>,
}

impl fmt::Debug for OutputQueueWithWriter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OutputQueueWithWriter")
            .field("queue", &self.queue)
            .finish_non_exhaustive()
    }
}

impl OutputQueueWithWriter {
    pub fn flush(&mut self, force: bool) -> io::Result<()> {
        self.queue.flush_to_writer(force, self.writer.as_mut())
    }

    pub fn assert_complete(&self) {
        assert_eq!(self.queue.num_started(), self.queue.num_finished());
        assert_eq!(self.queue.num_started(), self.queue.num_flushed());
    }

    pub fn into_writer(self) -> Box<dyn OutputQueueWriter> {
        self.writer
    }
}

#[must_use = "the mark must stay alive until the record group is complete"]
#[derive(Debug)]
pub struct OutputQueueMark<'queue> {
    queue: Option<&'queue mut OutputQueue>,
    record_group: Vec<u8>,
    rdid: usize,
    thread_id: usize,
}

impl<'queue> OutputQueueMark<'queue> {
    pub fn new(queue: &'queue mut OutputQueue, rdid: usize, thread_id: usize) -> Self {
        queue.begin_read(rdid, thread_id);
        Self {
            queue: Some(queue),
            record_group: Vec::new(),
            rdid,
            thread_id,
        }
    }

    pub fn record_group(&mut self) -> &mut Vec<u8> {
        &mut self.record_group
    }

    pub fn finish(mut self) {
        self.finish_once();
    }

    fn finish_once(&mut self) {
        let Some(queue) = self.queue.take() else {
            return;
        };
        queue.finish_read(
            std::mem::take(&mut self.record_group),
            self.rdid,
            self.thread_id,
        );
    }
}

impl Drop for OutputQueueMark<'_> {
    fn drop(&mut self) {
        self.finish_once();
    }
}

struct SharedOutputQueueState {
    queue: OutputQueue,
    writer: Option<Box<dyn OutputQueueWriter>>,
}

impl fmt::Debug for SharedOutputQueueState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SharedOutputQueueState")
            .field("queue", &self.queue)
            .field("has_writer", &self.writer.is_some())
            .finish()
    }
}

impl SharedOutputQueueState {
    fn finish_read(
        &mut self,
        record_group: Vec<u8>,
        rdid: usize,
        thread_id: usize,
    ) -> io::Result<()> {
        match self.writer.as_mut() {
            Some(writer) => {
                self.queue
                    .finish_read_to_writer(record_group, rdid, thread_id, writer.as_mut())
            }
            None => {
                self.queue.finish_read(record_group, rdid, thread_id);
                Ok(())
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SharedOutputQueue {
    queue: Arc<Mutex<SharedOutputQueueState>>,
}

impl SharedOutputQueue {
    pub(crate) fn new(reorder: bool, rdid: usize) -> Self {
        Self::new_inner(reorder, rdid, None)
    }

    pub(crate) fn new_with_writer(
        reorder: bool,
        rdid: usize,
        writer: Box<dyn OutputQueueWriter>,
    ) -> Self {
        Self::new_inner(reorder, rdid, Some(writer))
    }

    fn new_inner(reorder: bool, rdid: usize, writer: Option<Box<dyn OutputQueueWriter>>) -> Self {
        Self {
            queue: Arc::new(Mutex::new(SharedOutputQueueState {
                queue: OutputQueue::new(reorder, rdid),
                writer,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, SharedOutputQueueState> {
        self.queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn into_inner(self) -> OutputQueue {
        let state = Arc::try_unwrap(self.queue)
            .expect("all shared output queue marks must be dropped before collection")
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(state.writer.is_none());
        state.queue
    }

    pub(crate) fn into_writer_queue(self) -> OutputQueueWithWriter {
        let state = Arc::try_unwrap(self.queue)
            .expect("all shared output queue marks must be dropped before collection")
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        OutputQueueWithWriter {
            queue: state.queue,
            writer: state
                .writer
                .expect("the streaming output queue must retain its writer"),
        }
    }
}

#[must_use = "the mark must stay alive until the record group is complete"]
#[derive(Debug)]
pub(crate) struct SharedOutputQueueMark {
    queue: Option<SharedOutputQueue>,
    record_group: Vec<u8>,
    rdid: usize,
    thread_id: usize,
}

impl SharedOutputQueueMark {
    pub(crate) fn new(queue: &SharedOutputQueue, rdid: usize, thread_id: usize) -> Self {
        queue.lock().queue.begin_read(rdid, thread_id);
        Self {
            queue: Some(queue.clone()),
            record_group: Vec::new(),
            rdid,
            thread_id,
        }
    }

    pub(crate) fn record_group(&mut self) -> &mut Vec<u8> {
        &mut self.record_group
    }

    pub(crate) fn finish(mut self) {
        self.finish_once();
    }

    fn finish_once(&mut self) {
        let Some(queue) = self.queue.take() else {
            return;
        };
        let result = queue.lock().finish_read(
            std::mem::take(&mut self.record_group),
            self.rdid,
            self.thread_id,
        );
        if result.is_err() {
            abort_for_worker_output_error();
        }
    }
}

impl Drop for SharedOutputQueueMark {
    fn drop(&mut self) {
        self.finish_once();
    }
}

fn abort_for_worker_output_error() -> ! {
    eprintln!("terminate called after throwing an instance of 'int'");
    process::abort();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    struct LockCheckingWriter {
        observer: Arc<Mutex<Option<SharedOutputQueue>>>,
        writes: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    impl OutputQueueWriter for LockCheckingWriter {
        fn write_record_group(&mut self, record_group: &[u8]) -> io::Result<()> {
            let observer = self.observer.lock().unwrap();
            assert!(observer.as_ref().unwrap().queue.try_lock().is_err());
            self.writes.lock().unwrap().push(record_group.to_vec());
            Ok(())
        }

        fn close(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn non_reordered_records_are_written_in_finish_order() {
        let mut queue = OutputQueue::new(false, 0);

        queue.begin_read(0, 1);
        queue.begin_read(1, 1);
        queue.finish_read("read-1\n".to_string(), 1, 1);
        queue.finish_read("read-0\n".to_string(), 0, 1);

        assert_eq!(queue.output(), b"read-1\nread-0\n");
        assert_eq!(queue.size(), 0);
        assert_eq!(queue.num_started(), 2);
        assert_eq!(queue.num_finished(), 2);
        assert_eq!(queue.num_flushed(), 2);
    }

    #[test]
    fn reordered_records_flush_only_the_contiguous_finished_prefix() {
        let mut queue = OutputQueue::new(true, 0);
        for rdid in [1, 3, 2, 0] {
            queue.begin_read(rdid, 1);
        }

        queue.finish_read("read-0\n".to_string(), 0, 1);
        assert_eq!(queue.output(), b"");
        queue.flush(true);
        assert_eq!(queue.output(), b"read-0\n");
        assert_eq!(queue.num_flushed(), 1);

        queue.finish_read("read-2\n".to_string(), 2, 1);
        queue.flush(true);
        assert_eq!(queue.output(), b"read-0\n");
        assert_eq!(queue.num_flushed(), 1);

        queue.finish_read("read-1\n".to_string(), 1, 1);
        queue.flush(true);
        assert_eq!(queue.output(), b"read-0\nread-1\nread-2\n");
        assert_eq!(queue.num_started(), 4);
        assert_eq!(queue.num_finished(), 3);
        assert_eq!(queue.num_flushed(), 3);
    }

    #[test]
    fn reordered_records_auto_flush_at_the_cxx_threshold() {
        let mut queue = OutputQueue::new(true, 0);
        for rdid in 0..NFLUSH_THRESH {
            queue.begin_read(rdid, 1);
        }
        for rdid in (1..NFLUSH_THRESH).rev() {
            queue.finish_read(format!("read-{rdid}\n"), rdid, 1);
        }
        assert_eq!(queue.output(), b"");
        assert_eq!(queue.num_flushed(), 0);

        queue.finish_read("read-0\n".to_string(), 0, 1);

        let expected = (0..NFLUSH_THRESH)
            .map(|rdid| format!("read-{rdid}\n"))
            .collect::<String>();
        assert_eq!(queue.output(), expected.as_bytes());
        assert_eq!(queue.size(), 0);
        assert_eq!(queue.num_started(), NFLUSH_THRESH);
        assert_eq!(queue.num_finished(), NFLUSH_THRESH);
        assert_eq!(queue.num_flushed(), NFLUSH_THRESH);
    }

    #[test]
    fn empty_record_group_still_advances_reordered_queue() {
        let mut queue = OutputQueue::new(true, 7);

        queue.begin_read(7, 1);
        queue.finish_read(String::new(), 7, 1);
        queue.flush(true);

        assert_eq!(queue.output(), b"");
        assert_eq!(queue.size(), 0);
        assert_eq!(queue.num_started(), 1);
        assert_eq!(queue.num_finished(), 1);
        assert_eq!(queue.num_flushed(), 1);
    }

    #[test]
    fn mark_explicit_finish_submits_atomic_record_group() {
        let mut queue = OutputQueue::new(false, 0);

        let mut mark = OutputQueueMark::new(&mut queue, 0, 1);
        mark.record_group().push_str("record-1\nrecord-2\n");
        mark.finish();

        assert_eq!(queue.output(), b"record-1\nrecord-2\n");
    }

    #[test]
    fn flushed_record_groups_preserve_cpp_write_string_boundaries() {
        let mut queue = OutputQueue::new(false, 0);

        queue.begin_read(0, 1);
        queue.finish_read("read-0\n".to_string(), 0, 1);
        queue.begin_read(1, 1);
        queue.finish_read("read-1-a\nread-1-b\n".to_string(), 1, 1);

        assert_eq!(queue.output(), b"read-0\nread-1-a\nread-1-b\n");
        assert_eq!(
            queue.take_output_record_groups(),
            vec![b"read-0\n".to_vec(), b"read-1-a\nread-1-b\n".to_vec(),]
        );
        assert_eq!(queue.output(), b"");
    }

    #[test]
    fn mark_implicit_drop_finishes_empty_group_during_unwind() {
        let mut queue = OutputQueue::new(true, 0);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _mark = OutputQueueMark::new(&mut queue, 0, 1);
            panic!("return through Drop");
        }));
        assert!(result.is_err());

        queue.flush(true);
        assert_eq!(queue.output(), b"");
        assert_eq!(queue.num_started(), 1);
        assert_eq!(queue.num_finished(), 1);
        assert_eq!(queue.num_flushed(), 1);
    }

    #[test]
    fn marks_preserve_out_of_order_reordered_completion() {
        let mut queue = OutputQueue::new(true, 0);

        let mut second = OutputQueueMark::new(&mut queue, 1, 1);
        second.record_group().push_str("read-1\n");
        second.finish();
        assert_eq!(queue.output(), b"");

        let mut first = OutputQueueMark::new(&mut queue, 0, 0);
        first.record_group().push_str("read-0\n");
        first.finish();
        queue.flush(true);

        assert_eq!(queue.output(), b"read-0\nread-1\n");
        assert_eq!(queue.num_started(), 2);
        assert_eq!(queue.num_finished(), 2);
        assert_eq!(queue.num_flushed(), 2);
    }

    #[test]
    fn mark_explicit_finish_is_not_repeated_by_drop() {
        let mut queue = OutputQueue::new(false, 0);

        let mark = OutputQueueMark::new(&mut queue, 0, 1);
        mark.finish();

        assert_eq!(queue.num_started(), 1);
        assert_eq!(queue.num_finished(), 1);
        assert_eq!(queue.num_flushed(), 1);
    }

    #[test]
    fn shared_marks_submit_multiline_groups_atomically_from_concurrent_workers() {
        const WORKERS: usize = 16;
        let queue = SharedOutputQueue::new(false, 0);
        let barrier = Barrier::new(WORKERS);

        thread::scope(|scope| {
            for rdid in 0..WORKERS {
                let queue = &queue;
                let barrier = &barrier;
                scope.spawn(move || {
                    let mut mark = SharedOutputQueueMark::new(queue, rdid, rdid + 1);
                    barrier.wait();
                    for line in 0..4 {
                        mark.record_group()
                            .push_str(&format!("read-{rdid}-line-{line}\n"));
                        thread::yield_now();
                    }
                    mark.finish();
                });
            }
        });

        let queue = queue.into_inner();
        let output = std::str::from_utf8(queue.output()).unwrap();
        let groups = output
            .lines()
            .collect::<Vec<_>>()
            .chunks_exact(4)
            .map(|lines| lines.to_vec())
            .collect::<Vec<_>>();
        assert_eq!(groups.len(), WORKERS);
        for lines in groups {
            let prefix = lines[0].rsplit_once("-line-").unwrap().0;
            let prefix = format!("{prefix}-line-");
            assert!(lines.iter().all(|line| line.starts_with(&prefix)));
        }
        assert_eq!(queue.num_started(), WORKERS);
        assert_eq!(queue.num_finished(), WORKERS);
        assert_eq!(queue.num_flushed(), WORKERS);
    }

    #[test]
    fn shared_reordered_marks_flush_by_read_id_after_concurrent_completion() {
        const WORKERS: usize = 16;
        let queue = SharedOutputQueue::new(true, 0);

        thread::scope(|scope| {
            for rdid in (0..WORKERS).rev() {
                let queue = &queue;
                scope.spawn(move || {
                    let mut mark = SharedOutputQueueMark::new(queue, rdid, rdid + 1);
                    mark.record_group().push_str(&format!("read-{rdid}\n"));
                    mark.finish();
                });
            }
        });

        let mut queue = queue.into_inner();
        queue.flush(true);
        let expected = (0..WORKERS)
            .map(|rdid| format!("read-{rdid}\n"))
            .collect::<String>();
        assert_eq!(queue.output(), expected.as_bytes());
        assert_eq!(queue.num_started(), WORKERS);
        assert_eq!(queue.num_finished(), WORKERS);
        assert_eq!(queue.num_flushed(), WORKERS);
    }

    #[test]
    fn automatic_flush_writes_each_group_while_holding_queue_mutex() {
        let observer = Arc::new(Mutex::new(None));
        let writes = Arc::new(Mutex::new(Vec::new()));
        let queue = SharedOutputQueue::new_with_writer(
            true,
            0,
            Box::new(LockCheckingWriter {
                observer: Arc::clone(&observer),
                writes: Arc::clone(&writes),
            }),
        );
        *observer.lock().unwrap() = Some(queue.clone());

        for rdid in 0..NFLUSH_THRESH {
            let mut mark = SharedOutputQueueMark::new(&queue, rdid, rdid + 1);
            mark.record_group().push_str(&format!("read-{rdid}\n"));
            mark.finish();
        }

        let expected = (0..NFLUSH_THRESH)
            .map(|rdid| format!("read-{rdid}\n").into_bytes())
            .collect::<Vec<_>>();
        assert_eq!(*writes.lock().unwrap(), expected);
        *observer.lock().unwrap() = None;
        let queue = queue.into_writer_queue();
        queue.assert_complete();
    }
}
