use std::collections::BTreeMap;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceRecord {
    pub component: String,
    pub stage: String,
    fields: BTreeMap<String, String>,
    byte_fields: BTreeMap<String, Vec<u8>>,
}

impl TraceRecord {
    pub fn field(&self, key: &str) -> Option<&str> {
        self.fields.get(key).map(String::as_str)
    }

    pub fn field_bytes(&self, key: &str) -> Option<&[u8]> {
        self.byte_fields.get(key).map(Vec::as_slice)
    }

    pub fn fields(&self) -> &BTreeMap<String, String> {
        &self.fields
    }

    pub fn fields_bytes(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.byte_fields
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceParseAudit {
    pub line_count: usize,
    pub parsed_record_count: usize,
    pub malformed_line_count: usize,
    pub records: Vec<TraceRecord>,
}

#[derive(Debug, Clone)]
pub struct TraceWriter {
    file: Option<Arc<Mutex<File>>>,
}

impl TraceWriter {
    pub fn from_env() -> Self {
        let file = env::var("HISAT2_TRACE_FILE")
            .ok()
            .filter(|path| !path.is_empty())
            .and_then(|path| OpenOptions::new().create(true).append(true).open(path).ok())
            .map(|file| Arc::new(Mutex::new(file)));
        Self { file }
    }

    pub fn enabled(&self) -> bool {
        self.file.is_some()
    }

    #[cfg(test)]
    pub(crate) fn from_file(file: File) -> Self {
        Self {
            file: Some(Arc::new(Mutex::new(file))),
        }
    }

    pub fn emit<I, K, V>(&self, component: &str, stage: &str, fields: I)
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let Some(file) = &self.file else {
            return;
        };
        let mut line = Vec::new();
        if write_text_record(&mut line, component, stage, fields).is_err() {
            return;
        }
        write_line_and_flush(file, &line);
    }

    pub fn emit_bytes<I, K, V>(&self, component: &str, stage: &str, fields: I)
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<[u8]>,
    {
        let Some(file) = &self.file else {
            return;
        };
        let mut line = Vec::new();
        if write_byte_record(&mut line, component, stage, fields).is_err() {
            return;
        }
        write_line_and_flush(file, &line);
    }
}

fn write_line_and_flush(file: &Arc<Mutex<File>>, line: &[u8]) {
    let mut file = file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if file.write_all(line).is_ok() {
        let _ = file.flush();
    }
}

fn write_text_record<W, I, K, V>(
    writer: &mut W,
    component: &str,
    stage: &str,
    fields: I,
) -> std::io::Result<()>
where
    W: Write,
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    write_record_start(writer, component.as_bytes(), stage.as_bytes())?;
    for (key, value) in fields {
        write_record_field(writer, key.as_ref().as_bytes(), value.as_ref().as_bytes())?;
    }
    writer.write_all(b"\n")
}

fn write_byte_record<W, I, K, V>(
    writer: &mut W,
    component: &str,
    stage: &str,
    fields: I,
) -> std::io::Result<()>
where
    W: Write,
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<[u8]>,
{
    write_record_start(writer, component.as_bytes(), stage.as_bytes())?;
    for (key, value) in fields {
        write_record_field(writer, key.as_ref().as_bytes(), value.as_ref())?;
    }
    writer.write_all(b"\n")
}

fn write_record_start<W: Write>(
    writer: &mut W,
    component: &[u8],
    stage: &[u8],
) -> std::io::Result<()> {
    writer.write_all(b"component=")?;
    write_sanitized_bytes(writer, component)?;
    writer.write_all(b"\tstage=")?;
    write_sanitized_bytes(writer, stage)
}

fn write_record_field<W: Write>(writer: &mut W, key: &[u8], value: &[u8]) -> std::io::Result<()> {
    writer.write_all(b"\t")?;
    write_sanitized_bytes(writer, key)?;
    writer.write_all(b"=")?;
    write_sanitized_bytes(writer, value)
}

fn write_sanitized_bytes<W: Write>(writer: &mut W, value: &[u8]) -> std::io::Result<()> {
    let mut segment_start = 0;
    for (index, byte) in value.iter().enumerate() {
        if matches!(byte, b'\t' | b'\n' | b'\r') {
            writer.write_all(&value[segment_start..index])?;
            writer.write_all(b" ")?;
            segment_start = index + 1;
        }
    }
    writer.write_all(&value[segment_start..])
}

pub fn bool_field(value: bool) -> &'static str {
    if value { "1" } else { "0" }
}

pub fn sanitize(value: &str) -> String {
    value
        .chars()
        .map(|c| match c {
            '\t' | '\n' | '\r' => ' ',
            _ => c,
        })
        .collect()
}

pub fn parse_trace_line_bytes(line: &[u8]) -> Option<TraceRecord> {
    let mut component = None;
    let mut stage = None;
    let mut byte_fields = BTreeMap::new();

    for part in line.split(|byte| *byte == b'\t') {
        let separator = part.iter().position(|byte| *byte == b'=')?;
        let key = std::str::from_utf8(&part[..separator]).ok()?;
        let value = &part[separator + 1..];
        match key {
            "component" => {
                if component.is_some() {
                    return None;
                }
                component = Some(std::str::from_utf8(value).ok()?.to_string());
            }
            "stage" => {
                if stage.is_some() {
                    return None;
                }
                stage = Some(std::str::from_utf8(value).ok()?.to_string());
            }
            _ => {
                if byte_fields
                    .insert(key.to_string(), value.to_vec())
                    .is_some()
                {
                    return None;
                }
            }
        }
    }

    let fields = byte_fields
        .iter()
        .filter_map(|(key, value)| {
            std::str::from_utf8(value)
                .ok()
                .map(|value| (key.clone(), value.to_string()))
        })
        .collect();

    Some(TraceRecord {
        component: component?,
        stage: stage?,
        fields,
        byte_fields,
    })
}

pub fn parse_trace_line(line: &str) -> Option<TraceRecord> {
    parse_trace_line_bytes(line.as_bytes())
}

pub fn parse_trace_records_bytes(trace: &[u8]) -> Vec<TraceRecord> {
    let mut records = Vec::new();
    for_each_trace_line_bytes(trace, |line| {
        if let Some(record) = parse_trace_line_bytes(line) {
            records.push(record);
        }
    });
    records
}

pub fn parse_trace_records(trace: &str) -> Vec<TraceRecord> {
    parse_trace_records_bytes(trace.as_bytes())
}

pub fn parse_trace_records_bytes_with_audit(trace: &[u8]) -> TraceParseAudit {
    let mut audit = TraceParseAudit::default();
    for_each_trace_line_bytes(trace, |line| {
        audit.line_count += 1;
        if let Some(record) = parse_trace_line_bytes(line) {
            audit.parsed_record_count += 1;
            audit.records.push(record);
        } else {
            audit.malformed_line_count += 1;
        }
    });
    audit
}

pub fn parse_trace_records_with_audit(trace: &str) -> TraceParseAudit {
    parse_trace_records_bytes_with_audit(trace.as_bytes())
}

fn for_each_trace_line_bytes(trace: &[u8], mut visit: impl FnMut(&[u8])) {
    let mut remaining = trace;
    while !remaining.is_empty() {
        let Some(newline) = remaining.iter().position(|byte| *byte == b'\n') else {
            visit(remaining);
            break;
        };

        let mut line = &remaining[..newline];
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        visit(line);
        remaining = &remaining[newline + 1..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "hisat2-trace-{label}-{}-{}",
            std::process::id(),
            NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn writer_for_path(path: &std::path::Path) -> TraceWriter {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        TraceWriter {
            file: Some(Arc::new(Mutex::new(file))),
        }
    }

    #[test]
    fn parses_trace_record_fields() {
        let record = parse_trace_line(
            "component=hisat2-align\tstage=seed_get_anchor_hits_result\trdid=0\treturn_value=1",
        )
        .unwrap();

        assert_eq!(record.component, "hisat2-align");
        assert_eq!(record.stage, "seed_get_anchor_hits_result");
        assert_eq!(record.field("rdid"), Some("0"));
        assert_eq!(record.field("return_value"), Some("1"));
        assert_eq!(record.field("missing"), None);
    }

    #[test]
    fn rejects_duplicate_trace_record_keys() {
        assert!(
            parse_trace_line(
                "component=hisat2-align\tcomponent=other\tstage=seed_get_anchor_hits_result"
            )
            .is_none()
        );
        assert!(
            parse_trace_line(
                "component=hisat2-align\tstage=seed_get_anchor_hits_result\tstage=other"
            )
            .is_none()
        );
        assert!(
			parse_trace_line(
				"component=hisat2-align\tstage=seed_get_anchor_hits_result\treturn_value=0\treturn_value=1"
			)
			.is_none()
		);
    }

    #[test]
    fn parses_trace_records_with_audit_counts_malformed_lines() {
        let audit = parse_trace_records_with_audit(concat!(
            "component=hisat2-align\tstage=ok\n",
            "component=hisat2-align\tcomponent=other\tstage=bad\n",
            "component=hisat2-align\tstage=ok2",
        ));

        assert_eq!(audit.line_count, 3);
        assert_eq!(audit.parsed_record_count, 2);
        assert_eq!(audit.malformed_line_count, 1);
        assert_eq!(audit.records.len(), 2);
        assert_eq!(audit.records[0].stage, "ok");
        assert_eq!(audit.records[1].stage, "ok2");
    }

    #[test]
    fn byte_audit_preserves_text_line_count_semantics() {
        for trace in [
            "",
            "\n",
            "\n\n",
            "component=hisat2-align\tstage=ok\n",
            "component=hisat2-align\tstage=ok\r\n",
            "component=hisat2-align\tstage=ok\n\n",
        ] {
            assert_eq!(
                parse_trace_records_bytes_with_audit(trace.as_bytes()).line_count,
                trace.lines().count(),
                "trace={trace:?}"
            );
        }
    }

    #[test]
    fn byte_record_preserves_non_utf8_and_only_sanitizes_tab_lf_cr() {
        let mut trace = Vec::new();
        write_byte_record(
            &mut trace,
            "hisat2-align",
            "selected_sam_projection_result",
            [("qual", [b'I', 0xff, b'\t', 0x00, b'\n', 0x80, b'\r'])],
        )
        .unwrap();

        assert_eq!(
            trace,
            b"component=hisat2-align\tstage=selected_sam_projection_result\tqual=I\xff \0 \x80 \n"
        );
    }

    #[test]
    fn byte_record_round_trips_non_utf8_nul_and_sanitized_controls() {
        let mut trace = Vec::new();
        write_byte_record(
            &mut trace,
            "hisat2-align",
            "selected_sam_projection_result",
            [("read_name", [b'n', 0xff, 0x00, b'\t', b'\n', b'\r', 0x80])],
        )
        .unwrap();

        let audit = parse_trace_records_bytes_with_audit(&trace);
        assert_eq!(audit.line_count, 1);
        assert_eq!(audit.parsed_record_count, 1);
        assert_eq!(audit.malformed_line_count, 0);

        let record = &audit.records[0];
        assert_eq!(record.component, "hisat2-align");
        assert_eq!(record.stage, "selected_sam_projection_result");
        assert_eq!(
            record.field_bytes("read_name"),
            Some(&[b'n', 0xff, 0x00, b' ', b' ', b' ', 0x80][..])
        );
        assert_eq!(record.field("read_name"), None);
        assert_eq!(
            record.fields_bytes().get("read_name").map(Vec::as_slice),
            record.field_bytes("read_name")
        );
    }

    #[test]
    fn byte_parser_keeps_text_field_compatibility() {
        let record = parse_trace_line_bytes(
            b"component=hisat2-align\tstage=seed_get_anchor_hits_result\trdid=0",
        )
        .unwrap();

        assert_eq!(record.field("rdid"), Some("0"));
        assert_eq!(record.field_bytes("rdid"), Some(&b"0"[..]));
        assert_eq!(record.fields().get("rdid").map(String::as_str), Some("0"));
    }

    #[test]
    fn cloned_trace_writers_append_atomic_flushed_lines() {
        let path = temp_path("atomic");
        let writer = writer_for_path(&path);
        let mut handles = Vec::new();
        for thread_id in 0..4 {
            let writer = writer.clone();
            handles.push(thread::spawn(move || {
                for record_id in 0..32 {
                    writer.emit(
                        "hisat2-align",
                        "atomic",
                        [
                            ("thread", thread_id.to_string()),
                            ("record", record_id.to_string()),
                            ("payload", "x".repeat(4096)),
                        ],
                    );
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let trace = fs::read(&path).unwrap();
        let audit = parse_trace_records_bytes_with_audit(&trace);
        assert_eq!(audit.line_count, 128);
        assert_eq!(audit.parsed_record_count, 128);
        assert_eq!(audit.malformed_line_count, 0);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn trace_writer_reopen_appends_and_flushes_before_drop() {
        let path = temp_path("append");
        let first = writer_for_path(&path);
        first.emit("hisat2-align", "first", [("value", "1")]);
        assert_eq!(
            parse_trace_records_bytes(&fs::read(&path).unwrap()).len(),
            1
        );
        drop(first);

        let second = writer_for_path(&path);
        second.emit("hisat2-align", "second", [("value", "2")]);
        let records = parse_trace_records_bytes(&fs::read(&path).unwrap());
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].stage, "first");
        assert_eq!(records[1].stage, "second");
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn trace_writer_silently_recovers_poison_and_write_failure() {
        let path = temp_path("failure");
        fs::write(&path, b"").unwrap();
        let read_only = File::open(&path).unwrap();
        let writer = TraceWriter {
            file: Some(Arc::new(Mutex::new(read_only))),
        };
        let poison = writer.clone();
        assert!(
            thread::spawn(move || {
                let _guard = poison.file.as_ref().unwrap().lock().unwrap();
                panic!("poison trace mutex");
            })
            .join()
            .is_err()
        );
        writer.emit("hisat2-align", "ignored", [("value", "1")]);
        assert!(fs::read(&path).unwrap().is_empty());
        fs::remove_file(path).unwrap();
    }
}
