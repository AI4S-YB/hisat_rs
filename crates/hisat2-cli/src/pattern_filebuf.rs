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
    use super::PatternFileBuf;
    use std::io::Cursor;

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
