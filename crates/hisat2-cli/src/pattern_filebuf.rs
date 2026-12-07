use std::io::{self, BufRead, BufReader, Read};

const INPUT_BUFFER_SIZE: usize = 256 * 1024;

/// Raw-byte input helper matching the cursor semantics of C++ `FileBuf`.
pub struct PatternFileBuf<R: Read> {
    reader: BufReader<R>,
    consumed: Vec<u8>,
}

impl<R: Read> PatternFileBuf<R> {
    pub fn new(reader: R) -> Self {
        Self {
            // `filebuf.h:441` fixes the authority's input buffer at 256 KiB.
            reader: BufReader::with_capacity(INPUT_BUFFER_SIZE, reader),
            consumed: Vec::new(),
        }
    }

    /// Returns the current byte without advancing, matching `filebuf.h:181-215`.
    pub fn peek(&mut self) -> io::Result<Option<u8>> {
        Ok(self.reader.fill_buf()?.first().copied())
    }

    /// Returns the current byte and advances, matching `filebuf.h:99-112`.
    pub fn get(&mut self) -> io::Result<Option<u8>> {
        let byte = self.peek()?;
        if let Some(byte) = byte {
            self.reader.consume(1);
            self.consumed.push(byte);
        }
        Ok(byte)
    }

    /// Appends the bytes before the next CR or LF to `line`, then consumes that
    /// byte and every CR or LF directly after it. Returns `false` when the
    /// input was already exhausted.
    ///
    /// This is `get()` in a loop up to a newline followed by `peek()`/`get()`
    /// over the newline run, done a buffer at a time.
    pub fn read_line(&mut self, line: &mut Vec<u8>) -> io::Result<bool> {
        if self.reader.fill_buf()?.is_empty() {
            return Ok(false);
        }
        loop {
            let available = self.reader.fill_buf()?;
            if available.is_empty() {
                return Ok(true);
            }
            let end = available.iter().position(|&byte| is_newline(byte));
            let taken = end.map_or(available.len(), |end| end + 1);
            line.extend_from_slice(&available[..end.unwrap_or(taken)]);
            self.consumed.extend_from_slice(&available[..taken]);
            self.reader.consume(taken);
            if end.is_some() {
                break;
            }
        }
        loop {
            let available = self.reader.fill_buf()?;
            let run = available
                .iter()
                .take_while(|&&byte| is_newline(byte))
                .count();
            let buffer_exhausted = run == available.len();
            self.consumed.extend_from_slice(&available[..run]);
            self.reader.consume(run);
            if run == 0 || !buffer_exhausted {
                return Ok(true);
            }
        }
    }

    /// Matches `FileBuf::resetLastN()` at the PatternSource record boundary.
    pub fn reset_consumed(&mut self) {
        self.consumed.clear();
    }

    /// Returns the exact bytes consumed since `reset_consumed()`.
    pub fn consumed(&self) -> &[u8] {
        &self.consumed
    }

    pub fn replace_consumed(&mut self, consumed: Vec<u8>) {
        self.consumed = consumed;
    }

    /// Matches C++ `FileBuf::gets(char*, size_t)` at `filebuf.h:222-244`.
    ///
    /// `len` is the C buffer length, not the maximum payload length. The byte
    /// that makes `stored == len - 1` is consumed before the capacity check and
    /// is therefore discarded. Only immediately following CR/LF bytes are then
    /// skipped. The retained payload and its trailing NUL remain raw bytes.
    pub fn gets(&mut self, buf: &mut [u8], len: usize) -> io::Result<usize> {
        assert!(len > 0, "C++ FileBuf::gets requires a non-empty buffer");
        assert!(
            len <= buf.len(),
            "C++ FileBuf::gets length exceeds the supplied buffer"
        );

        let mut stored = 0;
        loop {
            // `filebuf.h:225`: consume the current byte before any limit test.
            let Some(byte) = self.get()? else {
                buf[stored] = 0;
                return Ok(stored);
            };

            // `filebuf.h:231`: the byte read at capacity is not retained.
            if stored == len - 1 || is_newline(byte) {
                buf[stored] = 0;

                // `filebuf.h:235-239`: skip only adjacent CR/LF bytes.
                while self.peek()?.is_some_and(is_newline) {
                    let _ = self.get()?;
                }
                return Ok(stored);
            }

            buf[stored] = byte;
            stored += 1;
        }
    }
}

fn is_newline(byte: u8) -> bool {
    byte == b'\r' || byte == b'\n'
}

#[cfg(test)]
mod tests {
    use super::{PatternFileBuf, is_newline};
    use std::io::{Cursor, Read};

    /// Hands out the input a few bytes per call so that buffer boundaries
    /// fall inside lines and inside newline runs.
    struct Trickle<'a> {
        bytes: &'a [u8],
        step: usize,
    }

    impl Read for Trickle<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let count = self.step.min(self.bytes.len()).min(buf.len());
            buf[..count].copy_from_slice(&self.bytes[..count]);
            self.bytes = &self.bytes[count..];
            Ok(count)
        }
    }

    /// The byte-at-a-time line reader that `read_line` replaces.
    fn read_line_by_bytes<R: Read>(input: &mut PatternFileBuf<R>) -> Option<Vec<u8>> {
        input.peek().unwrap()?;
        let mut line = Vec::new();
        while let Some(byte) = input.get().unwrap() {
            if is_newline(byte) {
                while input.peek().unwrap().is_some_and(is_newline) {
                    input.get().unwrap();
                }
                break;
            }
            line.push(byte);
        }
        Some(line)
    }

    #[test]
    fn read_line_matches_the_byte_wise_reader() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut texts: Vec<Vec<u8>> = [
            &b""[..],
            b"\n",
            b"\r\n\r\n",
            b"no newline",
            b"one\ntwo\r\nthree\n\n\nfour\r",
        ]
        .iter()
        .map(|text| text.to_vec())
        .collect();
        for _ in 0..200 {
            let length = next() % 60;
            texts.push(
                (0..length)
                    .map(|_| b"ab\n\n\r"[(next() % 5) as usize])
                    .collect(),
            );
        }
        let mut lines = 0usize;
        for text in &texts {
            for step in [1, 2, 3, 7, 64] {
                let mut fast = PatternFileBuf::new(Trickle { bytes: text, step });
                let mut slow = PatternFileBuf::new(Trickle { bytes: text, step });
                loop {
                    fast.reset_consumed();
                    slow.reset_consumed();
                    let mut line = Vec::new();
                    let found = fast.read_line(&mut line).unwrap();
                    assert_eq!(found.then_some(line), read_line_by_bytes(&mut slow));
                    assert_eq!(fast.consumed(), slow.consumed());
                    assert_eq!(fast.peek().unwrap(), slow.peek().unwrap());
                    if !found {
                        break;
                    }
                    lines += 1;
                }
            }
        }
        assert!(lines > 2000);
    }

    #[test]
    fn ordinary_lines_crlf_and_eof_match_cpp_cursor_semantics() {
        let mut input = PatternFileBuf::new(Cursor::new(b"alpha\r\n\r\nbeta"));
        let mut buf = [0xff; 16];

        assert_eq!(input.peek().unwrap(), Some(b'a'));
        assert_eq!(input.peek().unwrap(), Some(b'a'));
        assert_eq!(input.get().unwrap(), Some(b'a'));
        assert_eq!(input.peek().unwrap(), Some(b'l'));

        let stored = input.gets(&mut buf, 16).unwrap();
        assert_eq!(stored, 4);
        assert_eq!(&buf[..=stored], b"lpha\0");
        assert_eq!(input.peek().unwrap(), Some(b'b'));

        let stored = input.gets(&mut buf, 16).unwrap();
        assert_eq!(stored, 4);
        assert_eq!(&buf[..=stored], b"beta\0");
        assert_eq!(input.peek().unwrap(), None);
        assert_eq!(input.get().unwrap(), None);

        let stored = input.gets(&mut buf, 16).unwrap();
        assert_eq!(stored, 0);
        assert_eq!(buf[0], 0);
    }

    #[test]
    fn full_4096_buffer_discards_byte_4096_and_skips_only_following_newlines() {
        let mut bytes = vec![b'A'; 4095];
        bytes.extend_from_slice(b"X\r\nZ");
        let mut input = PatternFileBuf::new(Cursor::new(bytes));
        let mut buf = [0xff; 4096];

        let stored = input.gets(&mut buf, 4096).unwrap();

        assert_eq!(stored, 4095);
        assert_eq!(&buf[..stored], vec![b'A'; 4095]);
        assert_eq!(buf[stored], 0);
        assert_eq!(input.peek().unwrap(), Some(b'Z'));
        assert_eq!(input.get().unwrap(), Some(b'Z'));
        assert_eq!(input.peek().unwrap(), None);
    }

    #[test]
    fn integer_quality_boundary_exposes_distinct_source_bytes_and_cursor() {
        let mut fits = vec![b' '; 4093];
        fits.extend_from_slice(b"10\nF");
        let mut fits = PatternFileBuf::new(Cursor::new(fits));
        let mut buf = [0xff; 4096];

        let stored = fits.gets(&mut buf, 4096).unwrap();
        assert_eq!(stored, 4095);
        assert_eq!(&buf[4093..=4095], b"10\0");
        assert_eq!(fits.peek().unwrap(), Some(b'F'));

        let mut overflows = vec![b' '; 4094];
        overflows.extend_from_slice(b"10\nO");
        let mut overflows = PatternFileBuf::new(Cursor::new(overflows));

        let stored = overflows.gets(&mut buf, 4096).unwrap();
        assert_eq!(stored, 4095);
        assert_eq!(&buf[4094..=4095], b"1\0");
        assert_eq!(overflows.peek().unwrap(), Some(b'O'));
    }
}
