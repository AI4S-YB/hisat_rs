use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;

#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

// Capture the exec-inherited disposition before libstd changes SIGPIPE, then restore it at main.
#[cfg(unix)]
mod inherited_sigpipe {
    use std::os::raw::c_int;
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "C" {
        fn signal(signal: c_int, handler: usize) -> usize;
    }

    const SIGPIPE: c_int = 13;
    const SIG_IGN: usize = 1;
    const SIG_ERR: usize = usize::MAX;
    static INHERITED_DISPOSITION: AtomicUsize = AtomicUsize::new(SIG_ERR);

    unsafe extern "C" fn capture() {
        let inherited = unsafe { signal(SIGPIPE, SIG_IGN) };
        if inherited != SIG_ERR {
            let _ = unsafe { signal(SIGPIPE, inherited) };
        }
        INHERITED_DISPOSITION.store(inherited, Ordering::Relaxed);
    }

    #[used]
    #[cfg_attr(
        target_vendor = "apple",
        unsafe(link_section = "__DATA,__mod_init_func")
    )]
    #[cfg_attr(not(target_vendor = "apple"), unsafe(link_section = ".init_array"))]
    static CAPTURE: unsafe extern "C" fn() = capture;

    pub fn restore() {
        let inherited = INHERITED_DISPOSITION.load(Ordering::Relaxed);
        if inherited != SIG_ERR {
            let _ = unsafe { signal(SIGPIPE, inherited) };
        }
    }
}

use hisat2_cli::alt::{IndexWord, RuntimeAltLoadPolicy};
#[cfg(test)]
use hisat2_cli::cli::parse_align_args;
use hisat2_cli::cli::{
    AlignOptions, DIRECT_CALL_WARNING, GraphCliOptions, ParsedAlignOptions, arg_desc,
    parse_align_process_args, usage, version,
};
use hisat2_cli::filebuf::{OutFileBuf, SharedMetricsOutFileBuf};
use hisat2_cli::genome_hit::GraphPolicy;
use hisat2_cli::index::{
    IndexError, IndexInfo, IndexIoOptions, ProductionIndex, TypedProductionIndex,
    load_typed_production_index_with_io_options,
};
use hisat2_cli::input::{InputError, NormalizedInput, PreparedInput};
use hisat2_cli::metrics::{
    PerfMetricsClock, PerfMetricsRenderer, PerfMetricsRow, PeriodicMetricsGate,
    ProcessPerfMetricsClock,
};
use hisat2_cli::output_queue::{OutputQueueWithWriter, OutputQueueWriter};
use hisat2_cli::read_name::ReadNameBytes;
use hisat2_cli::sam::{
    SamOutputConfig, SamReportingMetrics, render_configured_sam_header_with_extra_references,
    render_empty_seed_summary_record_group, render_sam_header_with_extra_references,
};
use hisat2_cli::setup::{
    AlignmentRuntime, CxxReadSeedSource, GfmIndexWord, GlobalGfmIndexWord, RuntimeSpliceSiteConfig,
    SeedAnchorFilterResult, SeedAnchorRetrievalResult, SeedConsumerCandidate, SeedExtensionAttempt,
    SeedExtensionResult, SeedFtabRange, SeedFullReportArtifactAuthority,
    SeedGenomeHitCoordTraceSnapshot, SeedGenomeHitExtensionResult, SeedGenomeHitResult,
    SeedPartialHit, build_runtime_alignment_setup_for_pair_with_paired_end_policy_and_repeat,
    production_search_artifact_history_required_by_env, write_runtime_splice_site_output,
};
use hisat2_cli::trace::{TraceWriter, bool_field};
use hisat2_cli::worker::{
    PhaseASingleWorkerError, PhaseAStreamingMultiWorkerEvent, PhaseAStreamingMultiWorkerOutput,
    PhaseAStreamingSingleWorker, emit_alignment_setup_current, emit_normalized_read_current,
    run_phase_a_streaming_multi_worker_with_trace,
};

fn cxx_log_time(label: &str) {
    #[cfg(unix)]
    unsafe {
        #[repr(C)]
        struct Tm {
            tm_sec: i32,
            tm_min: i32,
            tm_hour: i32,
            tm_mday: i32,
            tm_mon: i32,
            tm_year: i32,
            tm_wday: i32,
            tm_yday: i32,
            tm_isdst: i32,
            tm_gmtoff: i64,
            tm_zone: *const i8,
        }
        unsafe extern "C" {
            fn time(value: *mut i64) -> i64;
            fn localtime_r(value: *const i64, result: *mut Tm) -> *mut Tm;
        }
        let now = time(std::ptr::null_mut());
        let mut local = std::mem::MaybeUninit::<Tm>::uninit();
        if !localtime_r(&now, local.as_mut_ptr()).is_null() {
            let local = local.assume_init();
            eprintln!(
                "{label}{:02}:{:02}:{:02}",
                local.tm_hour, local.tm_min, local.tm_sec
            );
            return;
        }
    }
    eprintln!("{label}00:00:00");
}

fn emit_cxx_verbose_summary(options: &ParsedAlignOptions, index: &Path) {
    if !options.core_diagnostics.verbose {
        return;
    }
    println!("Input bt2 file: \"{}\"", index.display());
    println!(
        "Query inputs (DNA, {}):",
        options.pattern_source.format.trace_name()
    );
    for query in &options.align.unpaired {
        println!("  {query}");
    }
    println!("Quality inputs:");
    for quality in &options.align.qualities {
        println!("  {quality}");
    }
    println!(
        "Output file: \"{}\"",
        options.align.output.as_deref().unwrap_or_default()
    );
    println!(
        "Local endianness: {}",
        if cfg!(target_endian = "big") {
            "big"
        } else {
            "little"
        }
    );
    println!(
        "Sanity checking: {}",
        if options.core_diagnostics.sanity_check {
            "enabled"
        } else {
            "disabled"
        }
    );
    println!("Assertions: disabled");
}

fn emit_cxx_index_verbose<I: GfmIndexWord>(options: &ParsedAlignOptions, index: &IndexInfo<I>) {
    if !(options.core_diagnostics.verbose || options.core_diagnostics.start_verbose) {
        return;
    }
    let word_bytes = std::mem::size_of::<I>() as u64;
    let word_bits = word_bytes * 8;
    let metadata = &index.metadata;
    let len = metadata.len.into_u64();
    let gbwt_len = metadata.gbwt_len.into_u64();
    let nodes = metadata.num_nodes.into_u64();
    let eftab_len = metadata.eftab_len.into_u64();
    let line_sz = 1_u64 << metadata.line_rate;
    let side_sz = line_sz;
    let side_gbwt_sz = side_sz - 6 * word_bytes;
    let side_gbwt_len = side_gbwt_sz * if metadata.linear_fm { 4 } else { 2 };
    let num_sides = gbwt_len.div_ceil(side_gbwt_len);
    let ftab_len = (1_u64 << (metadata.ftab_chars * 2)) + 1;
    let offs_len = (nodes >> metadata.off_rate) + 1;
    let primary = index
        .basename
        .with_extension(format!("1.{}", index.extension));
    let secondary = index
        .basename
        .with_extension(format!("2.{}", index.extension));

    cxx_log_time("  About to open input files: ");
    eprintln!("Opening \"{}\"", primary.display());
    eprintln!("Opening \"{}\"", secondary.display());
    cxx_log_time("  Finished opening input files: ");
    cxx_log_time("  Reading header: ");
    eprintln!("Headers:");
    eprintln!("    len: {len}");
    eprintln!("    gbwtLen: {gbwt_len}");
    eprintln!("    nodes: {nodes}");
    eprintln!("    sz: {}", len.div_ceil(2));
    eprintln!("    gbwtSz: {}", gbwt_len.div_ceil(2));
    eprintln!("    lineRate: {}", metadata.line_rate);
    eprintln!("    offRate: {}", metadata.off_rate);
    eprintln!(
        "    offMask: {:#x}",
        u64::MAX.checked_shl(metadata.off_rate as u32).unwrap_or(0) & I::MAX.into_u64()
    );
    eprintln!("    ftabChars: {}", metadata.ftab_chars);
    eprintln!("    eftabLen: {eftab_len}");
    eprintln!("    eftabSz: {}", eftab_len * word_bytes);
    eprintln!("    ftabLen: {ftab_len}");
    eprintln!("    ftabSz: {}", ftab_len * word_bytes);
    eprintln!("    offsLen: {offs_len}");
    eprintln!("    offsSz: {}", offs_len * word_bytes);
    eprintln!("    lineSz: {line_sz}");
    eprintln!("    sideSz: {side_sz}");
    eprintln!("    sideGbwtSz: {side_gbwt_sz}");
    eprintln!("    sideGbwtLen: {side_gbwt_len}");
    eprintln!("    numSides: {num_sides}");
    eprintln!("    numLines: {num_sides}");
    eprintln!("    gbwtTotLen: {}", num_sides * side_sz);
    eprintln!("    gbwtTotSz: {}", num_sides * side_sz);
    eprintln!("    reverse: 0");
    eprintln!(
        "    linearFM: {}",
        if metadata.linear_fm { "Yes" } else { "No" }
    );
    cxx_log_time(&format!("Reading plen ({}): ", metadata.n_pat.into_u64()));
    eprintln!(
        "Opening \"{}\"",
        index
            .basename
            .with_extension(format!("7.{}", index.extension))
            .display()
    );
    eprintln!(
        "Opening \"{}\"",
        index
            .basename
            .with_extension(format!("8.{}", index.extension))
            .display()
    );
    cxx_log_time("  About to open input files: ");
    eprintln!("Opening \"{}\"", primary.display());
    eprintln!("Opening \"{}\"", secondary.display());
    cxx_log_time("  Finished opening input files: ");
    cxx_log_time("  Reading header: ");
    cxx_log_time(&format!("Reading plen ({}): ", metadata.n_pat.into_u64()));
    cxx_log_time(&format!(
        "Reading rstarts ({}): ",
        metadata.n_frag.into_u64() * 3
    ));
    cxx_log_time(&format!("Reading ebwt ({}): ", num_sides * side_sz));
    eprintln!("Reading fchr (5)");
    cxx_log_time(&format!("Reading ftab ({ftab_len}): "));
    cxx_log_time(&format!("Reading eftab ({eftab_len}): "));
    cxx_log_time(&format!(
        "Reading offs ({offs_len} {word_bits:2}-bit words): "
    ));
    eprintln!("Headers:");
    eprintln!("    len: {len}");
    eprintln!("    gbwtLen: {gbwt_len}");
    eprintln!("    nodes: {nodes}");
    eprintln!("    sz: {}", len.div_ceil(2));
    eprintln!("    gbwtSz: {}", gbwt_len.div_ceil(2));
    eprintln!("    lineRate: {}", metadata.line_rate);
    eprintln!("    offRate: {}", metadata.off_rate);
    eprintln!(
        "    offMask: {:#x}",
        u64::MAX.checked_shl(metadata.off_rate as u32).unwrap_or(0) & I::MAX.into_u64()
    );
    eprintln!("    ftabChars: {}", metadata.ftab_chars);
    eprintln!("    eftabLen: {eftab_len}");
    eprintln!("    eftabSz: {}", eftab_len * word_bytes);
    eprintln!("    ftabLen: {ftab_len}");
    eprintln!("    ftabSz: {}", ftab_len * word_bytes);
    eprintln!("    offsLen: {offs_len}");
    eprintln!("    offsSz: {}", offs_len * word_bytes);
    eprintln!("    lineSz: {line_sz}");
    eprintln!("    sideSz: {side_sz}");
    eprintln!("    sideGbwtSz: {side_gbwt_sz}");
    eprintln!("    sideGbwtLen: {side_gbwt_len}");
    eprintln!("    numSides: {num_sides}");
    eprintln!("    numLines: {num_sides}");
    eprintln!("    gbwtTotLen: {}", num_sides * side_sz);
    eprintln!("    gbwtTotSz: {}", num_sides * side_sz);
    eprintln!("    reverse: 0");
    eprintln!(
        "    linearFM: {}",
        if metadata.linear_fm { "Yes" } else { "No" }
    );
    if let Some(locals) = &index.local_indexes {
        cxx_log_time("  About to open input files: ");
        eprintln!(
            "Opening \"{}\"",
            index
                .basename
                .with_extension(format!("5.{}", index.extension))
                .display()
        );
        eprintln!(
            "Opening \"{}\"",
            index
                .basename
                .with_extension(format!("6.{}", index.extension))
                .display()
        );
        cxx_log_time("  Finished opening input files: ");
        cxx_log_time("  Reading header: ");
        eprintln!("    number of local indexes: {}", locals.count.into_u64());
        eprintln!("    local offRate: {}", locals.off_rate);
        let local_ftab_len = 1_u64 << (locals.ftab_chars * 2);
        eprintln!("    local ftabLen: {local_ftab_len}");
        eprintln!("    local ftabSz: {}", local_ftab_len * 2);
    }
    cxx_log_time(&format!(
        "Read {} reference strings from {} records: ",
        metadata.n_pat.into_u64(),
        metadata.n_frag.into_u64()
    ));
}

trait IntoTraceFieldBytes {
    fn into_trace_field_bytes(self) -> Vec<u8>;
}

impl IntoTraceFieldBytes for String {
    fn into_trace_field_bytes(self) -> Vec<u8> {
        self.into_bytes()
    }
}

impl IntoTraceFieldBytes for ReadNameBytes {
    fn into_trace_field_bytes(self) -> Vec<u8> {
        self.into_vec()
    }
}

macro_rules! trace_byte_fields {
    ($(($key:expr, $value:expr $(,)?)),* $(,)?) => {
        [$(($key, IntoTraceFieldBytes::into_trace_field_bytes($value))),*]
    };
}

struct StageTimer {
    enabled: bool,
    last: std::time::Instant,
}

#[derive(Clone, Copy)]
struct CxxTimer {
    started: std::time::SystemTime,
}

impl CxxTimer {
    fn start() -> Self {
        Self {
            started: std::time::SystemTime::now(),
        }
    }

    fn write(self, label: &str) {
        let elapsed = std::time::SystemTime::now()
            .duration_since(self.started)
            .unwrap_or_default()
            .as_secs();
        eprintln!(
            "{label}{:02}:{:02}:{:02}",
            elapsed / 3600,
            (elapsed / 60) % 60,
            elapsed % 60
        );
    }
}

struct BufferedSamOutput {
    output: OutFileBuf,
}

// The value is moved between threads, and every post-move access is serialized
// by the OutputQueue mutex, matching C++ OutFileBuf's caller-owned locking.
unsafe impl Send for BufferedSamOutput {}

impl BufferedSamOutput {
    fn open(options: &AlignOptions) -> io::Result<Self> {
        let output = if let Some(path) = options.output.as_deref().filter(|path| !path.is_empty()) {
            OutFileBuf::open(path, false)?
        } else {
            OutFileBuf::stdout()
        };
        Ok(Self { output })
    }

    fn write_string(&mut self, value: &str) -> io::Result<()> {
        self.output.write_string(value)
    }
}

impl OutputQueueWriter for BufferedSamOutput {
    fn write_record_group(&mut self, record_group: &[u8]) -> io::Result<()> {
        self.output.write_chars(record_group)
    }

    fn close(&mut self) -> io::Result<()> {
        self.output.close()
    }
}

impl StageTimer {
    fn from_env() -> Self {
        Self {
            enabled: std::env::var_os("HISAT2_RS_STAGE_TIMING").is_some(),
            last: std::time::Instant::now(),
        }
    }

    fn mark(&mut self, stage: &str) {
        if self.enabled {
            let now = std::time::Instant::now();
            eprintln!(
                "stage_timing\tstage={stage}\tdelta_ms={}",
                now.duration_since(self.last).as_millis()
            );
            self.last = now;
        }
    }
}

fn post_consumer_trace_rdid(_rdid: usize, mate: usize) -> usize {
    mate.saturating_sub(1)
}

fn graph_policy_from_cli(options: GraphCliOptions, has_haplotypes: bool) -> GraphPolicy {
    GraphPolicy::new(
        options.max_alts_tried,
        options.use_haplotype,
        options.use_haplotype && has_haplotypes,
        options.enable_codis,
    )
}

fn format_trace_splice_score(value: f64) -> String {
    debug_assert!(value.is_finite());
    if !value.is_finite() {
        return value.to_string();
    }

    // C++ defaultfloat with the default precision uses six significant digits.
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("finite Rust scientific formatting includes an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("Rust scientific formatting emits a decimal exponent");

    if !(-4..6).contains(&exponent) {
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exponent.abs());
    }

    let (sign, unsigned_mantissa) = match mantissa.strip_prefix('-') {
        Some(unsigned) => ("-", unsigned),
        None => ("", mantissa),
    };
    let digits: String = unsigned_mantissa
        .chars()
        .filter(|character| *character != '.')
        .collect();
    let decimal_index = exponent + 1;
    let mut formatted = String::with_capacity(sign.len() + digits.len() + 6);
    formatted.push_str(sign);

    if decimal_index <= 0 {
        formatted.push_str("0.");
        formatted.extend(std::iter::repeat_n('0', (-decimal_index) as usize));
        formatted.push_str(&digits);
    } else {
        let decimal_index = decimal_index as usize;
        if decimal_index >= digits.len() {
            formatted.push_str(&digits);
            formatted.extend(std::iter::repeat_n('0', decimal_index - digits.len()));
        } else {
            formatted.push_str(&digits[..decimal_index]);
            formatted.push('.');
            formatted.push_str(&digits[decimal_index..]);
        }
    }

    if formatted.contains('.') {
        while formatted.ends_with('0') {
            formatted.pop();
        }
        if formatted.ends_with('.') {
            formatted.pop();
        }
    }
    formatted
}

fn main() {
    #[cfg(unix)]
    inherited_sigpipe::restore();

    let args: Vec<String> = std::env::args().collect();
    let mut trace = TraceWriter::from_env();
    let mut stage_timer = StageTimer::from_env();

    trace.emit(
        "hisat2-align",
        "entry",
        [
            ("argc", args.len().to_string()),
            ("argv0", args.first().cloned().unwrap_or_default()),
        ],
    );

    let options = match parse_align_process_args(args.iter().cloned()) {
        Ok(options) => options,
        Err(error) => {
            eprint!("{}", error.render_stderr());
            trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
            process::exit(1);
        }
    };
    stage_timer.mark("parse_options");

    emit_parsed_options(&mut trace, &options);

    // The pinned long-option table stores --pause through a flag pointer.
    // getopt_long therefore returns 0, which parseOption sends to usage/error
    // before the otherwise present getchar() branch can be reached.
    if options.core_diagnostics.pause {
        eprint!("{}", usage(options.wrapper.as_deref()));
        eprintln!("Error: Encountered internal HISAT2 exception (#1)");
        eprint!("Command: ");
        for arg in &args {
            eprint!("{arg} ");
        }
        eprintln!();
        trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
        process::exit(1);
    }

    if options.show_arg_desc {
        print!("{}", arg_desc());
        trace.emit("hisat2-align", "exit", [("code", "0".to_string())]);
        return;
    }
    if options.show_help {
        print!("{}", usage(options.wrapper.as_deref()));
        if options.wrapper.as_deref().unwrap_or_default().is_empty() {
            eprint!("{DIRECT_CALL_WARNING}");
        }
        trace.emit("hisat2-align", "exit", [("code", "0".to_string())]);
        return;
    }

    for preset in &options.unknown_presets {
        eprintln!("Unknown preset: {preset}");
    }

    for warning in options.duplicate_mate_warnings() {
        eprintln!("{warning}");
    }

    if let Some(warning) = options.missing_read_group_id_warning() {
        eprintln!("{warning}");
    }

    if let Some(adjustment) = options.seed_mismatch_adjustment {
        eprintln!("{}", adjustment.warning());
    }

    if options.show_version {
        print!("{}", version(&options.argv0));
        trace.emit("hisat2-align", "exit", [("code", "0".to_string())]);
        return;
    }

    if options.core_diagnostics.verbose {
        for preset in &options.verbose_presets {
            eprintln!("Applying preset: '{preset}' using preset menu 'V0'");
        }
        eprintln!("Final policy string: '{}'", options.final_policy_string);
    }

    if let Err(error) = options.validate() {
        eprint!("{}", error.render_stderr());
        trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
        process::exit(1);
    }

    if let Some(warning) = &options.positional_output_warning {
        eprint!("{warning}");
    }

    let overall_timer = CxxTimer::start();

    if options.core_diagnostics.start_verbose {
        cxx_log_time("Parsing index and read arguments: ");
    }

    emit_inputs_ready(&mut trace, &options);
    emit_driver_start(&mut trace, &options);
    enforce_cxx_original_reference_boundary(&options, &args, &mut trace);
    let prepared_input = match PreparedInput::open(&options) {
        Ok(prepared) => prepared,
        Err(error) => terminate_for_input_error(error, &mut trace),
    };
    let sam_output = match BufferedSamOutput::open(&options) {
        Ok(output) => output,
        Err(_) => terminate_for_output_open_error(&args, &options, &mut trace),
    };
    let runtime_alt_load_policy =
        RuntimeAltLoadPolicy::new(!options.no_spliced_alignment, options.graph.use_haplotype);
    let wrapper_large_index = match std::env::var_os("HISAT2_RS_INDEX_EXTENSION") {
        Some(extension) if extension == "ht2" => Some(false),
        Some(extension) if extension == "ht2l" => Some(true),
        _ => None,
    };
    let requested_index = PathBuf::from(options.index.as_deref().unwrap_or_default());
    let index_basename = adjust_index_basename(&requested_index, wrapper_large_index);
    emit_cxx_verbose_summary(&options, &requested_index);
    if options.core_diagnostics.verbose {
        println!("Trying {}", index_basename.display());
    }
    if options.core_diagnostics.verbose || options.core_diagnostics.start_verbose {
        cxx_log_time("Entered driver(): ");
        cxx_log_time("Creating PatternSource: ");
        cxx_log_time("Opening hit output file: ");
        cxx_log_time("About to initialize fw GFM: ");
    }
    let forward_index_timer = CxxTimer::start();
    let use_shared_memory = options.core_diagnostics.shared_memory;
    let use_mm = if use_shared_memory && options.use_mm {
        if !options.quiet {
            eprintln!("Warning: --shmem overrides --mm...");
        }
        false
    } else {
        options.use_mm
    };
    let runtime_index_context = match load_typed_production_index_with_io_options(
        &index_basename,
        runtime_alt_load_policy,
        options.use_repeat_index,
        &options.read_lengths,
        IndexIoOptions {
            memory_map: use_mm,
            memory_map_sweep: options.mm_sweep,
            large_index: wrapper_large_index,
            shared_memory: use_shared_memory,
            load_names: !options.core_diagnostics.reference_indexes,
        },
    ) {
        Ok(context) => context,
        Err(error) => terminate_for_index_error(error, &args, &mut trace),
    };
    match &runtime_index_context {
        TypedProductionIndex::Small(context) => emit_cxx_index_verbose(&options, context.index()),
        TypedProductionIndex::Large(context) => emit_cxx_index_verbose(&options, context.index()),
    }
    if use_mm
        && match &runtime_index_context {
            TypedProductionIndex::Small(index) => index.repeat().is_some(),
            TypedProductionIndex::Large(index) => index.repeat().is_some(),
        }
    {
        terminate_like_cxx_mmap_segv();
    }
    if options.timing {
        forward_index_timer.write("Time loading forward index: ");
        CxxTimer::start().write("Time loading reference: ");
    }
    match runtime_index_context {
        TypedProductionIndex::Small(runtime_index_context) => run_production_family(
            &args,
            &options,
            prepared_input,
            sam_output,
            runtime_index_context,
            &mut trace,
            &mut stage_timer,
        ),
        TypedProductionIndex::Large(runtime_index_context) => run_production_family(
            &args,
            &options,
            prepared_input,
            sam_output,
            runtime_index_context,
            &mut trace,
            &mut stage_timer,
        ),
    }
    if options.timing {
        overall_timer.write("Overall time: ");
    }
}

fn enforce_cxx_original_reference_boundary(
    options: &ParsedAlignOptions,
    args: &[String],
    trace: &mut TraceWriter,
) {
    if options.core_diagnostics.original_reference.is_empty() {
        return;
    }
    for path in options.core_diagnostics.original_reference.split(',') {
        if fs::File::open(path).is_err() {
            eprintln!("Could not open sequence file");
            eprintln!("Error: Encountered internal HISAT2 exception (#1)");
            eprintln!("Command: {} ", args.join(" "));
            trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
            process::exit(1);
        }
    }
    terminate_like_cxx_mmap_segv();
}

#[cfg(unix)]
fn terminate_like_cxx_mmap_segv() -> ! {
    #[allow(invalid_null_arguments)]
    unsafe {
        std::ptr::write_volatile(std::ptr::null_mut::<u8>(), 0);
    }
    process::abort()
}

#[cfg(not(unix))]
fn terminate_like_cxx_mmap_segv() -> ! {
    process::abort()
}

fn run_production_family<I>(
    args: &[String],
    options: &ParsedAlignOptions,
    prepared_input: PreparedInput,
    mut sam_output: BufferedSamOutput,
    runtime_index_context: ProductionIndex<I>,
    mut trace: &mut TraceWriter,
    stage_timer: &mut StageTimer,
) where
    I: GlobalGfmIndexWord + Send + Sync,
{
    if options.core_diagnostics.verbose || options.core_diagnostics.start_verbose {
        cxx_log_time("Dispatching to search driver: ");
    }
    let search_timer = CxxTimer::start();
    let multiseed_timer = CxxTimer::start();
    stage_timer.mark("load_production_index");
    let graph_policy = graph_policy_from_cli(
        options.graph,
        !runtime_index_context.runtime_alt().haplotypes.is_empty(),
    );
    let index = runtime_index_context.index();
    let repeat_sam_references = if options.repeat {
        runtime_index_context
            .repeat()
            .map(|repeat| {
                repeat
                    .rfm
                    .groups
                    .iter()
                    .map(|group| {
                        let name = group.index.refnames[0].as_str();
                        let len = group.index.ftab.as_ref().unwrap().plen[0]
                            .gfm_usize()
                            .expect("repeat reference length must fit usize");
                        (name, len)
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let thread_rids_mindist = if options.threads > 1 && options.use_temp_splice_site {
        1_000_u64 * u64::from(options.threads)
    } else {
        0
    };
    if options.ignored_end_to_end_match_bonus {
        eprintln!("Warning: Match bonus always = 0 in --end-to-end mode; ignoring user setting");
    }
    let alignment_runtime = AlignmentRuntime::from_production(&runtime_index_context, graph_policy)
        .with_scoring(options.scoring)
        .with_repeat_index(runtime_index_context.repeat())
        .with_report_repeat(options.repeat)
        .with_sam_trunc_qname(options.sam_trunc_qname)
        .with_avoid_pseudogene(options.avoid_pseudogene)
        .with_thread_rids_mindist(thread_rids_mindist)
        .with_template_len_adjustment(options.template_len_adjustment)
        .with_splice_site_config(RuntimeSpliceSiteConfig {
            use_temp: options.use_temp_splice_site,
            known_infile: options.known_splice_site_infile.as_deref(),
            novel_infile: options.novel_splice_site_infile.as_deref(),
            novel_outfile: options.novel_splice_site_outfile.as_deref(),
        });
    emit_index_ready(&mut trace, index);
    emit_sam_header_trace(
        &mut trace,
        &args,
        index,
        &repeat_sam_references,
        options.sam_no_head,
    );
    if options.chromosome_name_transform == hisat2_cli::cli::ChromosomeNameTransform::Conflict {
        eprintln!("Error: --remove-chrname and --add-chrname cannot be used at the same time");
        eprintln!("Error: Encountered internal HISAT2 exception (#1)");
        eprintln!("Command: {} ", args.join(" "));
        process::exit(1);
    }
    if !options.sam_no_head {
        let sam_header = match render_configured_sam_header_with_extra_references(
            &args,
            options,
            index,
            &repeat_sam_references,
        ) {
            Ok(header) => header,
            Err(error) => {
                eprintln!("Error: {error}");
                trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
                process::exit(1);
            }
        };
        if let Err(error) = sam_output.write_string(&sam_header) {
            terminate_for_worker_output_error(error);
        }
    }
    let metrics_path = options
        .metrics_file
        .as_deref()
        .filter(|path| !path.is_empty());
    let shared_metrics_output = if options.threads > 1 && options.metrics_per_read {
        metrics_path.map(|path| {
            SharedMetricsOutFileBuf::open(path, false)
                .map(Arc::new)
                .unwrap_or_else(|_| terminate_for_metrics_open_error(path, args, trace))
        })
    } else {
        None
    };
    let mut metrics_output = match metrics_path.filter(|_| shared_metrics_output.is_none()) {
        Some(path) => match OutFileBuf::open(path, false) {
            Ok(output) => Some(output),
            Err(_) => terminate_for_metrics_open_error(path, args, trace),
        },
        None => None,
    };
    let mut sam_output: Option<Box<dyn OutputQueueWriter>> = Some(Box::new(sam_output));
    let mut metrics_renderer = PerfMetricsRenderer::default();
    trace.emit(
        "hisat2-align",
        "search_start",
        [("threads", options.threads.to_string())],
    );
    let skip_reads = options.pattern_source.skip as usize;
    let q_upto = options.q_upto();
    let retain_projection_history = false;
    let retain_search_artifact_history = production_search_artifact_history_required_by_env();

    let (
        _normalized,
        _setups,
        seed_full_report_artifacts,
        _selected_sam_projection_results,
        metrics,
        mut perf_metrics,
        deferred_output_queue,
    ) = if options.threads == 1 {
        let mut prepared_input = prepared_input;
        let mut read_seed_source =
            CxxReadSeedSource::from_system_time(options.random_seed, options.non_deterministic);
        let mut normalized = NormalizedInput {
            read_format: options.read_format,
            pairs: Vec::new(),
        };
        let mut setups = Vec::new();
        let mut reporting_metrics = SamReportingMetrics::paired(options);
        let mut periodic_metrics = hisat2_cli::metrics::PerfMetricsAuthority::default();
        let mut metrics_clock = ProcessPerfMetricsClock::from_env();
        let mut periodic_gate =
            PeriodicMetricsGate::new(options.metrics_interval, metrics_clock.unix_time());
        let _random_seed_time = metrics_clock.unix_time();
        let mut worker = match PhaseAStreamingSingleWorker::new_with_sam_output_config_and_trace(
            options,
            &alignment_runtime,
            options.input_kind(),
            options.no_unal,
            SamOutputConfig::new(options.rna_strandness, options.omit_sec_seq)
                .with_sam_controls(options),
            retain_projection_history,
            retain_search_artifact_history,
            trace.enabled().then(|| trace.clone()),
            options.seed_summary,
        ) {
            Ok(worker) => worker,
            Err(error) => terminate_for_phase_a_error(error, &mut trace),
        };

        loop {
            let pair = match prepared_input.next_pair() {
                Ok(Some(pair)) => pair,
                Ok(None) => break,
                Err(error) => terminate_for_input_error(error, &mut trace),
            };
            emit_normalized_read_current(trace.enabled().then_some(&trace), &pair);
            let occurrence_key = pair.occurrence_key;
            let rdid = pair.rdid;
            let metrics_read_name = pair.mate1.name.clone();
            let (read_seeds, sample_selected) = worker.acquire_read_seeds_with_sample(
                &pair,
                &mut read_seed_source,
                options.sample_fraction,
            );
            if q_upto.is_some_and(|q_upto| rdid as u64 >= q_upto) {
                break;
            }
            if rdid >= skip_reads && sample_selected {
                if !options.metrics_per_read
                    && options.metrics_interval > 0
                    && (metrics_output.is_some() || options.metrics_stderr)
                    && let Some(should_report) =
                        periodic_gate.before_read(1, || metrics_clock.unix_time())
                {
                    worker.merge_metrics_into(&mut reporting_metrics, &mut periodic_metrics);
                    if should_report {
                        let row = PerfMetricsRow::incremental_from_authority_at(
                            &mut periodic_metrics,
                            metrics_clock.unix_time(),
                        );
                        let rendered = metrics_renderer.render(&row, None);
                        if let Some(output) = metrics_output.as_mut()
                            && let Err(error) = output.write_string(&rendered)
                        {
                            terminate_for_worker_output_error(error);
                        }
                        if options.metrics_stderr {
                            eprint!("{rendered}");
                        }
                    }
                }
                let mut seed_summary_group = Vec::new();
                if options.seed_summary {
                    render_empty_seed_summary_record_group(&mut seed_summary_group, &pair);
                }
                let setup =
                    build_runtime_alignment_setup_for_pair_with_paired_end_policy_and_repeat(
                        options,
                        index,
                        &pair,
                        read_seeds,
                        options.paired_end_policy(),
                        options.repeat,
                    );
                emit_alignment_setup_current(trace.enabled().then_some(&trace), &setup);
                let current_normalized = NormalizedInput {
                    read_format: options.read_format,
                    pairs: vec![pair],
                };
                let current_setups = vec![setup];
                let record_group = match worker.process_prepared_read(
                    &current_normalized,
                    &current_setups,
                    occurrence_key,
                ) {
                    Ok(record_group) => record_group,
                    Err(error) => terminate_for_phase_a_error(error, &mut trace),
                };
                if retain_search_artifact_history {
                    normalized.pairs.push(current_normalized.pairs[0].clone());
                    setups.push(current_setups[0].clone());
                }
                let record_group = if options.seed_summary {
                    &seed_summary_group
                } else {
                    &record_group
                };
                if let Err(error) = sam_output
                    .as_mut()
                    .expect("single-worker SAM output must remain in the driver")
                    .write_record_group(record_group)
                {
                    terminate_for_worker_output_error(error);
                }
            }
            if options.metrics_per_read {
                let mut per_read_metrics = hisat2_cli::metrics::PerfMetricsAuthority::default();
                worker.merge_metrics_into(&mut reporting_metrics, &mut per_read_metrics);
                let row = PerfMetricsRow::total_from_authority_at(
                    &mut per_read_metrics,
                    metrics_clock.unix_time(),
                );
                let rendered = metrics_renderer
                    .render_with_read_name_bytes(&row, metrics_read_name.as_bytes());
                if let Some(output) = metrics_output.as_mut()
                    && let Err(error) = output.write_bytes(&rendered)
                {
                    terminate_for_worker_output_error(error);
                }
                if options.metrics_stderr {
                    let _ = std::io::stderr().write_all(&rendered);
                }
            }
        }
        worker.merge_metrics_into(&mut reporting_metrics, &mut periodic_metrics);
        stage_timer.mark("normalize_inputs");
        stage_timer.mark("build_alignment_setups");
        let output = match worker.finish(&setups) {
            Ok(output) => output,
            Err(error) => terminate_for_phase_a_error(error, &mut trace),
        };
        // C++ keeps every 16-read MERGE_METRICS contribution in the job-wide
        // authority even when tid != 0 prevents an interval row from printing.
        periodic_metrics.merge_pending_authority(output.perf_metrics);
        (
            normalized,
            setups,
            output.artifacts,
            output.projections,
            reporting_metrics,
            periodic_metrics,
            None::<OutputQueueWithWriter>,
        )
    } else {
        let PhaseAStreamingMultiWorkerOutput {
            normalized,
            setups,
            artifacts,
            projections,
            metrics,
            perf_metrics,
            output_queue,
        } = match run_phase_a_streaming_multi_worker_with_trace(
            options,
            &alignment_runtime,
            index,
            prepared_input,
            options.no_unal,
            options.input_kind(),
            sam_output
                .take()
                .expect("multi-worker SAM output must move into the output queue"),
            shared_metrics_output.clone(),
            retain_projection_history,
            retain_search_artifact_history,
            trace.enabled().then(|| trace.clone()),
            |event| match event {
                PhaseAStreamingMultiWorkerEvent::InputError(error) => {
                    terminate_for_input_error(error, &mut trace)
                }
                PhaseAStreamingMultiWorkerEvent::WorkerError(error) => {
                    terminate_for_phase_a_worker_error(error)
                }
                PhaseAStreamingMultiWorkerEvent::PerfMetrics(rendered) => {
                    if !options.metrics_per_read
                        && let Some(output) = metrics_output.as_mut()
                        && let Err(error) = output.write_bytes(&rendered)
                    {
                        terminate_for_worker_output_error(error);
                    }
                    if options.metrics_stderr {
                        let _ = std::io::stderr().write_all(&rendered);
                    }
                    Ok(())
                }
            },
        ) {
            Ok(output) => output,
            Err(error) => terminate_for_phase_a_worker_error(error),
        };
        stage_timer.mark("normalize_inputs");
        stage_timer.mark("build_alignment_setups");
        (
            normalized,
            setups,
            artifacts,
            projections,
            metrics,
            perf_metrics,
            Some(output_queue),
        )
    };

    debug_assert_eq!(
        seed_full_report_artifacts.authority(),
        SeedFullReportArtifactAuthority::Runtime
    );
    stage_timer.mark("build_seed_full_report_artifacts");
    stage_timer.mark("build_selected_sam_projection_results");
    trace.emit(
        "hisat2-align",
        "search_end",
        [("threads", options.threads.to_string())],
    );
    if options.timing {
        multiseed_timer.write("Multiseed full-index search: ");
    }
    if !options.metrics_per_read && (metrics_output.is_some() || options.metrics_stderr) {
        let mut metrics_clock = ProcessPerfMetricsClock::from_env();
        let row =
            PerfMetricsRow::total_from_authority_at(&mut perf_metrics, metrics_clock.unix_time());
        let table = metrics_renderer.render(&row, None);
        if let Some(output) = metrics_output.as_mut()
            && let Err(error) = output.write_string(&table)
        {
            terminate_for_worker_output_error(error);
        }
        if options.metrics_stderr {
            eprint!("{table}");
        }
    }
    write_alignment_summaries(options, &metrics, trace);
    if let Some(path) = options
        .novel_splice_site_outfile
        .as_deref()
        .filter(|path| !path.is_empty())
    {
        let _ = write_runtime_splice_site_output(&seed_full_report_artifacts, index, path);
    }
    if let Some(mut output_queue) = deferred_output_queue {
        if let Err(error) = output_queue.flush(true) {
            terminate_for_worker_output_error(error);
        }
        if !(options.sample_fraction < 1.0) {
            output_queue.assert_complete();
        }
        sam_output = Some(output_queue.into_writer());
    }
    if let Some(output) = metrics_output.as_mut()
        && let Err(error) = output.close()
    {
        terminate_for_worker_output_error(error);
    }
    if let Some(output) = shared_metrics_output.as_ref()
        && let Err(error) = output.close()
    {
        terminate_for_worker_output_error(error);
    }
    if let Err(error) = sam_output
        .as_mut()
        .expect("SAM output must return to the driver before final close")
        .close()
    {
        terminate_for_worker_output_error(error);
    }
    stage_timer.mark("materialize_sam_output");
    emit_driver_end(trace, options);
    trace.emit("hisat2-align", "exit", [("code", "0".to_string())]);
    if options.timing {
        search_timer.write("Time searching: ");
    }
}

fn terminate_for_metrics_open_error(path: &str, args: &[String], trace: &mut TraceWriter) -> ! {
    eprintln!("Error: Could not open alignment output file {path}");
    eprintln!("Error: Encountered internal HISAT2 exception (#1)");
    eprint!("Command: ");
    for arg in args {
        eprint!("{arg} ");
    }
    eprintln!();
    trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
    process::exit(1);
}

fn write_alignment_summaries(
    options: &ParsedAlignOptions,
    metrics: &SamReportingMetrics,
    trace: &mut TraceWriter,
) {
    if options.quiet || options.seed_summary {
        return;
    }

    emit_summary_start(trace, options);
    eprint!(
        "{}",
        metrics.render_summary_with_style_and_hadoop(
            options.new_summary,
            options.core_diagnostics.hadoop_output,
        )
    );
    trace.emit(
        "hisat2-align",
        "summary_end",
        [("target", "stderr".to_string())],
    );

    if let Some(path) = options
        .summary_file
        .as_deref()
        .filter(|path| !path.is_empty())
    {
        if let Ok(mut file) = fs::File::create(path) {
            trace.emit(
                "hisat2-align",
                "summary_file_start",
                [("path", path.to_string())],
            );
            let _ = file.write_all(
                metrics
                    .render_summary_with_style_and_hadoop(
                        options.new_summary,
                        options.core_diagnostics.hadoop_output,
                    )
                    .as_bytes(),
            );
            drop(file);
            trace.emit(
                "hisat2-align",
                "summary_file_end",
                [("path", path.to_string())],
            );
        }
    }
}

fn terminate_for_input_error(error: InputError, trace: &mut TraceWriter) -> ! {
    match error {
        InputError::Format { message, .. } => {
            let stderr = io::stderr();
            let mut stderr = stderr.lock();
            if is_pattern_source_read_pair_diagnostic(&message) {
                let _ = stderr.write_all(&message);
            } else {
                let _ = stderr.write_all(b"Error: ");
                let _ = stderr.write_all(&message);
            }
            let _ = stderr.write_all(b"\nterminate called after throwing an instance of 'int'\n");
            drop(stderr);
            process::abort();
        }
        InputError::MismatchedPairs { left_exhausted, .. } => {
            if left_exhausted {
                eprintln!(
                    "Error, fewer reads in file specified with -1 than in file specified with -2"
                );
            } else {
                eprintln!(
                    "Error, fewer reads in file specified with -2 than in file specified with -1"
                );
            }
            eprintln!("terminate called after throwing an instance of 'int'");
            process::abort();
        }
        error => {
            eprintln!("Error: {error}");
            trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
            process::exit(1);
        }
    }
}

fn adjust_index_basename(requested: &Path, large_index: Option<bool>) -> PathBuf {
    let has_primary = |basename: &Path| match large_index {
        Some(false) => PathBuf::from(format!("{}.1.ht2", basename.display())).is_file(),
        Some(true) => PathBuf::from(format!("{}.1.ht2l", basename.display())).is_file(),
        None => {
            PathBuf::from(format!("{}.1.ht2", basename.display())).is_file()
                || PathBuf::from(format!("{}.1.ht2l", basename.display())).is_file()
        }
    };
    if has_primary(requested) {
        return requested.to_path_buf();
    }
    let Some(indexes) = std::env::var_os("HISAT2_INDEXES") else {
        return requested.to_path_buf();
    };
    let candidate = PathBuf::from(indexes).join(requested);
    if has_primary(&candidate) {
        candidate
    } else {
        requested.to_path_buf()
    }
}

fn terminate_for_index_error(error: IndexError, args: &[String], trace: &mut TraceWriter) -> ! {
    match error {
        IndexError::MissingIndexFiles { basename, missing }
            if missing.contains(&std::path::PathBuf::from(format!(
                "{}.1.ht2",
                basename.display()
            ))) =>
        {
            eprintln!(
                "Could not locate a HISAT2 index corresponding to basename \"{}\"",
                basename.display()
            );
            eprintln!("Error: Encountered internal HISAT2 exception (#1)");
            eprint!("Command: ");
            for arg in args {
                eprint!("{arg} ");
            }
            eprintln!();
        }
        IndexError::MemoryMapStat { path, source } => {
            eprintln!("stat: {}", cxx_errno_text(&source));
            eprintln!(
                "Error: Could not stat index file {} prior to memory-mapping",
                path.display()
            );
            render_internal_index_exception(args);
        }
        IndexError::MemoryMapOpen { path, .. } => {
            eprintln!("Could not open index file {}", path.display());
            terminate_like_cxx_mmap_segv();
        }
        IndexError::MemoryMap { path, source } => {
            eprintln!("mmap: {}", cxx_errno_text(&source));
            eprintln!(
                "Error: Could not memory-map the index file {}",
                path.display()
            );
            render_internal_index_exception(args);
        }
        IndexError::SharedMemory { .. } | IndexError::SharedMemoryAttach { .. } => {
            render_internal_index_exception(args);
        }
        error => eprintln!("Error: {error}"),
    }
    trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
    process::exit(1);
}

fn render_internal_index_exception(args: &[String]) {
    eprintln!("Error: Encountered internal HISAT2 exception (#1)");
    eprint!("Command: ");
    for arg in args {
        eprint!("{arg} ");
    }
    eprintln!();
}

fn cxx_errno_text(source: &std::io::Error) -> String {
    source
        .to_string()
        .split_once(" (os error ")
        .map_or_else(|| source.to_string(), |(message, _)| message.to_string())
}

fn is_pattern_source_read_pair_diagnostic(message: &[u8]) -> bool {
    message == b"In FastaPatternSource.readPair()"
        || message == b"In FastqPatternSource.readPair()"
        || message == b"In RawPatternSource.readPair()"
        || message == b"In QseqPatternSource.readPair()"
}

fn terminate_for_phase_a_error(error: PhaseASingleWorkerError, trace: &mut TraceWriter) -> ! {
    eprintln!("Error: {error}");
    trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
    process::exit(1);
}

fn terminate_for_phase_a_worker_error(error: PhaseASingleWorkerError) -> ! {
    eprintln!("Error: {error}");
    eprintln!("terminate called after throwing an instance of 'int'");
    process::abort();
}

fn terminate_for_worker_output_error(_error: io::Error) -> ! {
    eprintln!("terminate called after throwing an instance of 'int'");
    process::abort();
}

fn terminate_for_output_open_error(
    args: &[String],
    options: &AlignOptions,
    trace: &mut TraceWriter,
) -> ! {
    let output = options.output.as_deref().unwrap_or_default();
    eprintln!("Error: Could not open alignment output file {output}");
    eprintln!("Error: Encountered internal HISAT2 exception (#1)");
    eprint!("Command: ");
    for arg in args {
        eprint!("{arg} ");
    }
    eprintln!();
    trace.emit("hisat2-align", "exit", [("code", "1".to_string())]);
    process::exit(1);
}

fn emit_parsed_options(trace: &mut TraceWriter, options: &ParsedAlignOptions) {
    trace.emit(
        "hisat2-align",
        "parsed_options",
        [
            ("show_version", bool_field(options.show_version).to_string()),
            ("threads", options.threads.to_string()),
            (
                "bt2index",
                options.index.clone().unwrap_or_default().to_string(),
            ),
            ("query_count", options.query_count().to_string()),
            ("mate1_count", options.mate1_count().to_string()),
            ("mate2_count", options.mate2_count().to_string()),
            ("interleaved_count", "0".to_string()),
            (
                "outfile",
                options.output.clone().unwrap_or_default().to_string(),
            ),
            (
                "no_spliced_alignment",
                bool_field(options.no_spliced_alignment).to_string(),
            ),
            ("qc_filter", bool_field(options.qc_filter).to_string()),
            ("nofw", bool_field(options.nofw).to_string()),
            ("norc", bool_field(options.norc).to_string()),
            ("seed", options.random_seed.to_string()),
            (
                "non_deterministic",
                bool_field(options.non_deterministic).to_string(),
            ),
            ("anchor_stop", bool_field(options.anchor_stop).to_string()),
            ("fail_streak", options.seed_policy.fail_streak.to_string()),
            ("seed_rounds", options.seed_policy.seed_rounds.to_string()),
            ("seed_mms", options.seed_policy.seed_mms.to_string()),
            ("seed_len", options.seed_policy.seed_len.to_string()),
        ],
    );
}

fn emit_inputs_ready(trace: &mut TraceWriter, options: &AlignOptions) {
    trace.emit(
        "hisat2-align",
        "inputs_ready",
        [
            (
                "bt2index",
                options.index.clone().unwrap_or_default().to_string(),
            ),
            (
                "outfile",
                options.output.clone().unwrap_or_default().to_string(),
            ),
            ("query_count", options.query_count().to_string()),
            ("mate1_count", options.mate1_count().to_string()),
            ("mate2_count", options.mate2_count().to_string()),
            ("interleaved_count", "0".to_string()),
            ("format", options.read_format.trace_code().to_string()),
            ("queries", options.query_count().to_string()),
            ("mates1", options.mate1_count().to_string()),
            ("mates2", options.mate2_count().to_string()),
            ("interleaved", "0".to_string()),
        ],
    );
}

fn emit_driver_start(trace: &mut TraceWriter, options: &AlignOptions) {
    trace.emit(
        "hisat2-align",
        "driver_start",
        [
            (
                "index",
                options.index.clone().unwrap_or_default().to_string(),
            ),
            (
                "outfile",
                options.output.clone().unwrap_or_default().to_string(),
            ),
        ],
    );
}

fn emit_driver_end(trace: &mut TraceWriter, options: &AlignOptions) {
    trace.emit(
        "hisat2-align",
        "driver_end",
        [
            (
                "index",
                options.index.clone().unwrap_or_default().to_string(),
            ),
            (
                "outfile",
                options.output.clone().unwrap_or_default().to_string(),
            ),
        ],
    );
}

fn emit_sam_header_trace<I: IndexWord>(
    trace: &mut TraceWriter,
    args: &[String],
    index: &IndexInfo<I>,
    extra_references: &[(&str, usize)],
    sam_no_head: bool,
) {
    let print_header = !sam_no_head;
    trace.emit(
        "hisat2-align",
        "sam_header_start",
        [
            ("print_hd", bool_field(print_header).to_string()),
            ("print_sq", bool_field(print_header).to_string()),
        ],
    );
    let bytes = if sam_no_head {
        0
    } else {
        render_sam_header_with_extra_references(args, index, extra_references)
            .map(|header| header.len())
            .unwrap_or(0)
    };
    trace.emit(
        "hisat2-align",
        "sam_header_end",
        [("bytes", bytes.to_string())],
    );
}

fn summary_start_trace_fields(options: &ParsedAlignOptions) -> [(&'static str, String); 4] {
    [
        ("rep_thresh", usize::MAX.to_string()),
        (
            "discordant",
            bool_field(options.report_discordant).to_string(),
        ),
        ("mixed", bool_field(options.report_mixed).to_string()),
        (
            "hadoop",
            bool_field(options.core_diagnostics.hadoop_output).to_string(),
        ),
    ]
}

fn emit_summary_start(trace: &mut TraceWriter, options: &ParsedAlignOptions) {
    trace.emit(
        "hisat2-align",
        "summary_start",
        summary_start_trace_fields(options),
    );
}

fn emit_index_ready<I: GfmIndexWord>(trace: &mut TraceWriter, index: &IndexInfo<I>) {
    let large_index = I::WIDTH == 8;
    debug_assert_eq!(large_index, index.extension == "ht2l");
    trace.emit(
        "hisat2-align",
        "index_ready",
        [
            ("basename", index.basename.display().to_string()),
            ("extension", index.extension.to_string()),
            ("file_count", index.files.len().to_string()),
            ("large_index", bool_field(large_index).to_string()),
            ("len", index.metadata.len.to_string()),
            ("gbwt_len", index.metadata.gbwt_len.to_string()),
            ("num_nodes", index.metadata.num_nodes.to_string()),
            ("line_rate", index.metadata.line_rate.to_string()),
            ("off_rate", index.metadata.off_rate.to_string()),
            ("ftab_chars", index.metadata.ftab_chars.to_string()),
            ("eftab_len", index.metadata.eftab_len.to_string()),
            (
                "linear_fm",
                bool_field(index.metadata.linear_fm).to_string(),
            ),
            ("n_pat", index.metadata.n_pat.to_string()),
            ("n_frag", index.metadata.n_frag.to_string()),
        ],
    );
}

fn emit_seed_ftab_ranges<I: GfmIndexWord>(trace: &mut TraceWriter, ranges: &[SeedFtabRange<I>]) {
    for range in ranges {
        trace.emit_bytes(
            "hisat2-align",
            "seed_ftab_range",
            trace_byte_fields![
                ("rdid", range.rdid.to_string()),
                ("mate", range.mate.to_string()),
                ("read_name", range.read_name.clone()),
                ("fw", bool_field(range.fw).to_string()),
                ("read_len", range.read_len.to_string()),
                ("offset", range.offset.to_string()),
                ("ftab_chars", range.ftab_chars.to_string()),
                ("ftab_offset", range.ftab_offset.to_string()),
                ("ftab_key", range.ftab_key.to_string()),
                ("top", range.top.to_string()),
                ("bot", range.bot.to_string()),
                ("width", range.width.to_string()),
                ("gbwt_len", range.gbwt_len.to_string()),
                ("linear_fm", bool_field(range.linear_fm).to_string()),
            ],
        );
    }
}

fn emit_seed_extension_attempts<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    attempts: &[SeedExtensionAttempt<I>],
) {
    for attempt in attempts {
        trace.emit_bytes(
            "hisat2-align",
            "seed_extension_attempt",
            trace_byte_fields![
                ("rdid", attempt.rdid.to_string()),
                ("mate", attempt.mate.to_string()),
                ("read_name", attempt.read_name.clone()),
                ("fw", bool_field(attempt.fw).to_string()),
                ("read_len", attempt.read_len.to_string()),
                ("offset", attempt.offset.to_string()),
                ("dep", attempt.dep.to_string()),
                ("base", attempt.base.to_string()),
                ("ftab_key", attempt.ftab_key.to_string()),
                ("top", attempt.top.to_string()),
                ("bot", attempt.bot.to_string()),
                ("width", attempt.width.to_string()),
                ("bloc_valid", bool_field(attempt.bloc_valid).to_string()),
                ("linear_fm", bool_field(attempt.linear_fm).to_string()),
                ("map_kind", attempt.map_kind.to_string()),
            ],
        );
    }
}

fn emit_seed_extension_results<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    results: &[SeedExtensionResult<I>],
) {
    for result in results {
        emit_seed_extension_result(trace, "seed_extension_result", result);
    }
}

fn emit_seed_extension_second_results<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    results: &[SeedExtensionResult<I>],
) {
    for result in results {
        emit_seed_extension_result(trace, "seed_extension_second_result", result);
    }
}

fn emit_seed_extension_result<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    stage: &str,
    result: &SeedExtensionResult<I>,
) {
    trace.emit_bytes(
        "hisat2-align",
        stage,
        trace_byte_fields![
            ("rdid", result.rdid.to_string()),
            ("mate", result.mate.to_string()),
            ("read_name", result.read_name.clone()),
            ("fw", bool_field(result.fw).to_string()),
            ("read_len", result.read_len.to_string()),
            ("offset", result.offset.to_string()),
            ("dep", result.dep.to_string()),
            ("base", result.base.to_string()),
            ("ftab_key", result.ftab_key.to_string()),
            ("input_top", result.input_top.to_string()),
            ("input_bot", result.input_bot.to_string()),
            ("input_width", result.input_width.to_string()),
            ("bloc_valid", bool_field(result.bloc_valid).to_string()),
            ("linear_fm", bool_field(result.linear_fm).to_string()),
            ("map_kind", result.map_kind.to_string()),
            ("result_top", result.result_top.to_string()),
            ("result_bot", result.result_bot.to_string()),
            ("result_width", result.result_width.to_string()),
            ("node_top", result.node_top.to_string()),
            ("node_bot", result.node_bot.to_string()),
            ("node_width", result.node_width.to_string()),
            ("inedge_count", result.inedge_count.to_string()),
        ],
    );
}

fn emit_seed_partial_hits<I: GfmIndexWord>(trace: &mut TraceWriter, hits: &[SeedPartialHit<I>]) {
    for hit in hits {
        trace.emit_bytes(
            "hisat2-align",
            "seed_partial_hit",
            trace_byte_fields![
                ("rdid", hit.rdid.to_string()),
                ("mate", hit.mate.to_string()),
                ("read_name", hit.read_name.clone()),
                ("fw", bool_field(hit.fw).to_string()),
                ("read_len", hit.read_len.to_string()),
                ("offset", hit.offset.to_string()),
                ("dep", hit.dep.to_string()),
                ("hit_len", hit.hit_len.to_string()),
                ("ftab_key", hit.ftab_key.to_string()),
                ("top", hit.top.to_string()),
                ("bot", hit.bot.to_string()),
                ("width", hit.width.to_string()),
                ("node_top", hit.node_top.to_string()),
                ("node_bot", hit.node_bot.to_string()),
                ("node_width", hit.node_width.to_string()),
                ("inedge_count", hit.inedge_count.to_string()),
                ("report", bool_field(hit.report).to_string()),
                ("partial_top", hit.partial_top.to_string()),
                ("partial_bot", hit.partial_bot.to_string()),
                ("partial_node_top", hit.partial_node_top.to_string()),
                ("partial_node_bot", hit.partial_node_bot.to_string()),
                ("hit_kind", hit.hit_kind.to_string()),
                ("cur", hit.cur.to_string()),
                ("done", bool_field(hit.done).to_string()),
                ("nelt_add", hit.nelt_add.to_string()),
                (
                    "num_unique_increment",
                    bool_field(hit.num_unique_increment).to_string(),
                ),
            ],
        );
    }
}

fn emit_seed_consumer_candidates<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    candidates: &[SeedConsumerCandidate<I>],
) {
    for candidate in candidates {
        trace.emit_bytes(
            "hisat2-align",
            "seed_consumer_candidate",
            trace_byte_fields![
                (
                    "rdid",
                    post_consumer_trace_rdid(candidate.rdid, candidate.mate).to_string(),
                ),
                ("mate", candidate.mate.to_string()),
                ("read_name", candidate.read_name.clone()),
                ("fw", bool_field(candidate.fw).to_string()),
                ("read_len", candidate.read_len.to_string()),
                ("offset_size", candidate.offset_size.to_string()),
                (
                    "num_partial_search",
                    candidate.num_partial_search.to_string(),
                ),
                (
                    "num_actual_partial_search",
                    candidate.num_actual_partial_search.to_string(),
                ),
                ("num_unique_search", candidate.num_unique_search.to_string()),
                ("min_k", candidate.min_k.to_string()),
                ("min_off", candidate.min_off.to_string()),
                ("min_width", candidate.min_width.to_string()),
                ("partial_top", candidate.partial_top.to_string()),
                ("partial_bot", candidate.partial_bot.to_string()),
                ("partial_width", candidate.partial_width.to_string()),
                ("partial_node_top", candidate.partial_node_top.to_string()),
                ("partial_node_bot", candidate.partial_node_bot.to_string()),
                (
                    "partial_node_width",
                    candidate.partial_node_width.to_string(),
                ),
                ("partial_len", candidate.partial_len.to_string()),
                ("partial_bwoff", candidate.partial_bwoff.to_string()),
                ("partial_fw", bool_field(candidate.partial_fw).to_string()),
                (
                    "partial_inedge_count",
                    candidate.partial_inedge_count.to_string(),
                ),
                (
                    "partial_has_coords",
                    bool_field(candidate.partial_has_coords).to_string(),
                ),
                (
                    "partial_empty",
                    bool_field(candidate.partial_empty).to_string(),
                ),
                ("hit_kind", candidate.hit_kind.to_string()),
                (
                    "anchor_eligible",
                    bool_field(candidate.anchor_eligible).to_string(),
                ),
                ("search_score", candidate.search_score.to_string()),
            ],
        );
    }
}

fn build_seed_anchor_filter_results_from_seed_artifacts<I: GfmIndexWord>(
    candidates: &[SeedConsumerCandidate<I>],
    retrievals: &[SeedAnchorRetrievalResult<I>],
) -> Vec<SeedAnchorFilterResult<I>> {
    let mut results: Vec<_> = candidates
        .iter()
        .cloned()
        .filter_map(seed_anchor_filter_result_from_consumer_candidate)
        .collect();
    results.extend(
        retrievals
            .iter()
            .cloned()
            .filter_map(seed_anchor_filter_result_from_anchor_retrieval),
    );
    results
}

fn seed_anchor_filter_result_from_consumer_candidate<I: GfmIndexWord>(
    candidate: SeedConsumerCandidate<I>,
) -> Option<SeedAnchorFilterResult<I>> {
    let reject_reason = if candidate.partial_empty {
        "empty"
    } else if candidate.partial_has_coords {
        "has_coords"
    } else if candidate.partial_len <= candidate.min_k + 2 {
        "short"
    } else {
        return None;
    };
    let partial_rdoff = candidate
        .read_len
        .checked_sub(candidate.partial_bwoff)?
        .checked_sub(candidate.partial_len)?;
    Some(SeedAnchorFilterResult {
        occurrence_key: candidate.occurrence_key,
        rdid: candidate.rdid,
        mate: candidate.mate,
        read_name: candidate.read_name,
        fw: candidate.fw,
        read_len: candidate.read_len,
        offset_size: candidate.offset_size,
        scan_hi: 0,
        scan_hj: candidate.min_off,
        min_k: candidate.min_k,
        partial_top: candidate.partial_top,
        partial_bot: candidate.partial_bot,
        partial_width: candidate.partial_width,
        partial_node_top: candidate.partial_node_top,
        partial_node_bot: candidate.partial_node_bot,
        partial_node_width: candidate.partial_node_width,
        partial_len: candidate.partial_len,
        partial_bwoff: candidate.partial_bwoff,
        partial_rdoff,
        partial_fw: candidate.partial_fw,
        partial_inedge_count: candidate.partial_inedge_count,
        partial_has_coords: candidate.partial_has_coords,
        partial_empty: candidate.partial_empty,
        hit_kind: candidate.hit_kind,
        anchor_eligible: candidate.anchor_eligible,
        reject_reason,
        filter_result: "no_anchor",
        genome_hits: 0,
    })
}

fn seed_anchor_filter_result_from_anchor_retrieval<I: GfmIndexWord>(
    result: SeedAnchorRetrievalResult<I>,
) -> Option<SeedAnchorFilterResult<I>> {
    if result.hit_kind == "candidate" {
        let trailing_len = result
            .read_len
            .saturating_sub(result.partial_bwoff.saturating_add(result.partial_len));
        if trailing_len == 0 {
            return None;
        }
        return Some(SeedAnchorFilterResult {
            occurrence_key: result.occurrence_key,
            rdid: result.rdid,
            mate: result.mate,
            read_name: result.read_name,
            fw: result.fw,
            read_len: result.read_len,
            offset_size: result.offset_size,
            scan_hi: result.scan_hj.saturating_add(1),
            scan_hj: result.scan_hj.saturating_add(1),
            min_k: min_k_from_read_len(result.read_len),
            partial_top: I::MAX,
            partial_bot: I::MAX,
            partial_width: I::ZERO,
            partial_node_top: I::MAX,
            partial_node_bot: I::MAX,
            partial_node_width: I::ZERO,
            partial_len: trailing_len,
            partial_bwoff: result.read_len.saturating_sub(trailing_len),
            partial_rdoff: 0,
            partial_fw: result.partial_fw,
            partial_inedge_count: 0,
            partial_has_coords: false,
            partial_empty: true,
            hit_kind: result.hit_kind,
            anchor_eligible: false,
            reject_reason: "empty",
            filter_result: "no_anchor",
            genome_hits: result.genome_hits_before + result.coords_added,
        });
    }
    Some(SeedAnchorFilterResult {
        occurrence_key: result.occurrence_key,
        rdid: result.rdid,
        mate: result.mate,
        read_name: result.read_name,
        fw: result.fw,
        read_len: result.read_len,
        offset_size: result.offset_size,
        scan_hi: result.scan_hj,
        scan_hj: result.scan_hj,
        min_k: min_k_from_read_len(result.read_len),
        partial_top: result.partial_top,
        partial_bot: result.partial_bot,
        partial_width: result.partial_width,
        partial_node_top: result.partial_node_top,
        partial_node_bot: result.partial_node_bot,
        partial_node_width: result.partial_node_width,
        partial_len: result.partial_len,
        partial_bwoff: result.partial_bwoff,
        partial_rdoff: result.partial_rdoff,
        partial_fw: result.partial_fw,
        partial_inedge_count: result.partial_inedge_count,
        partial_has_coords: true,
        partial_empty: false,
        hit_kind: result.hit_kind,
        anchor_eligible: false,
        reject_reason: "has_coords",
        filter_result: "no_anchor",
        genome_hits: result.genome_hits_before + result.coords_added,
    })
}

fn min_k_from_read_len(read_len: usize) -> usize {
    let mut len = read_len;
    let mut min_k = 0;
    while len > 0 {
        len >>= 2;
        min_k += 1;
    }
    min_k
}

fn emit_seed_anchor_filter_results<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    results: &[SeedAnchorFilterResult<I>],
) {
    for result in results {
        trace.emit_bytes(
            "hisat2-align",
            "seed_anchor_filter_result",
            trace_byte_fields![
                (
                    "rdid",
                    post_consumer_trace_rdid(result.rdid, result.mate).to_string(),
                ),
                ("mate", result.mate.to_string()),
                ("read_name", result.read_name.clone()),
                ("fw", bool_field(result.fw).to_string()),
                ("read_len", result.read_len.to_string()),
                ("offset_size", result.offset_size.to_string()),
                ("scan_hi", result.scan_hi.to_string()),
                ("scan_hj", result.scan_hj.to_string()),
                ("min_k", result.min_k.to_string()),
                ("partial_top", result.partial_top.to_string()),
                ("partial_bot", result.partial_bot.to_string()),
                ("partial_width", result.partial_width.to_string()),
                ("partial_node_top", result.partial_node_top.to_string()),
                ("partial_node_bot", result.partial_node_bot.to_string()),
                ("partial_node_width", result.partial_node_width.to_string()),
                ("partial_len", result.partial_len.to_string()),
                ("partial_bwoff", result.partial_bwoff.to_string()),
                ("partial_rdoff", result.partial_rdoff.to_string()),
                ("partial_fw", bool_field(result.partial_fw).to_string()),
                (
                    "partial_inedge_count",
                    result.partial_inedge_count.to_string(),
                ),
                (
                    "partial_has_coords",
                    bool_field(result.partial_has_coords).to_string(),
                ),
                (
                    "partial_empty",
                    bool_field(result.partial_empty).to_string(),
                ),
                ("hit_kind", result.hit_kind.to_string()),
                (
                    "anchor_eligible",
                    bool_field(result.anchor_eligible).to_string(),
                ),
                ("reject_reason", result.reject_reason.to_string()),
                ("filter_result", result.filter_result.to_string()),
                ("genome_hits", result.genome_hits.to_string()),
            ],
        );
    }
}

fn emit_seed_anchor_retrieval_results<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    results: &[SeedAnchorRetrievalResult<I>],
) {
    for result in results {
        let partial_inedges = result
            .partial_inedges
            .iter()
            .map(|(node, extra_rows)| format!("{node}:{extra_rows}"))
            .collect::<Vec<_>>()
            .join(",");
        trace.emit_bytes(
            "hisat2-align",
            "seed_anchor_retrieval_result",
            trace_byte_fields![
                (
                    "rdid",
                    post_consumer_trace_rdid(result.rdid, result.mate).to_string(),
                ),
                ("mate", result.mate.to_string()),
                ("read_name", result.read_name.clone()),
                ("fw", bool_field(result.fw).to_string()),
                ("read_len", result.read_len.to_string()),
                ("offset_size", result.offset_size.to_string()),
                ("scan_hi", result.scan_hi.to_string()),
                ("scan_hj", result.scan_hj.to_string()),
                (
                    "max_genome_hit_size",
                    result.max_genome_hit_size.to_string(),
                ),
                (
                    "remained_genome_hit_size",
                    result.remained_genome_hit_size.to_string(),
                ),
                ("partial_top", result.partial_top.to_string()),
                ("partial_bot", result.partial_bot.to_string()),
                ("partial_width", result.partial_width.to_string()),
                ("partial_node_top", result.partial_node_top.to_string()),
                ("partial_node_bot", result.partial_node_bot.to_string()),
                ("partial_node_width", result.partial_node_width.to_string()),
                ("partial_len", result.partial_len.to_string()),
                ("partial_bwoff", result.partial_bwoff.to_string()),
                ("partial_rdoff", result.partial_rdoff.to_string()),
                ("partial_fw", bool_field(result.partial_fw).to_string()),
                (
                    "partial_inedge_count",
                    result.partial_inedge_count.to_string(),
                ),
                ("partial_inedges", partial_inedges),
                ("hit_kind", result.hit_kind.to_string()),
                (
                    "expected_num_coords",
                    result.expected_num_coords.to_string(),
                ),
                ("maxelt", result.maxelt.to_string()),
                ("coords_before", result.coords_before.to_string()),
                ("coords_after", result.coords_after.to_string()),
                ("coords_added", result.coords_added.to_string()),
                (
                    "get_coords_ok",
                    bool_field(result.get_coords_ok).to_string(),
                ),
                ("straddled", bool_field(result.straddled).to_string()),
                ("coord_ref", result.coord_ref.to_string()),
                ("coord_off", result.coord_off.to_string()),
                ("coord_fw", bool_field(result.coord_fw).to_string()),
                ("coord_joined_off", result.coord_joined_off.to_string()),
                ("filter_result", result.filter_result.to_string()),
                ("genome_hits_before", result.genome_hits_before.to_string()),
            ],
        );
    }
}

fn emit_seed_genome_hit_results<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    results: &[SeedGenomeHitResult<I>],
) {
    for result in results {
        trace.emit_bytes(
            "hisat2-align",
            "seed_genome_hit_result",
            trace_byte_fields![
                (
                    "rdid",
                    post_consumer_trace_rdid(result.rdid, result.mate).to_string(),
                ),
                ("mate", result.mate.to_string()),
                ("read_name", result.read_name.clone()),
                ("fw", bool_field(result.fw).to_string()),
                ("read_len", result.read_len.to_string()),
                ("offset_size", result.offset_size.to_string()),
                ("scan_hi", result.scan_hi.to_string()),
                ("scan_hj", result.scan_hj.to_string()),
                ("coord_index", result.coord_index.to_string()),
                ("partial_top", result.partial_top.to_string()),
                ("partial_bot", result.partial_bot.to_string()),
                ("partial_width", result.partial_width.to_string()),
                ("partial_node_top", result.partial_node_top.to_string()),
                ("partial_node_bot", result.partial_node_bot.to_string()),
                ("partial_node_width", result.partial_node_width.to_string()),
                ("partial_len", result.partial_len.to_string()),
                ("partial_bwoff", result.partial_bwoff.to_string()),
                ("partial_rdoff", result.partial_rdoff.to_string()),
                ("partial_fw", bool_field(result.partial_fw).to_string()),
                ("coord_ref", result.coord_ref.to_string()),
                ("coord_off", result.coord_off.to_string()),
                ("coord_fw", bool_field(result.coord_fw).to_string()),
                ("coord_joined_off", result.coord_joined_off.to_string()),
                ("linear_fm", bool_field(result.linear_fm).to_string()),
                ("overlapped", bool_field(result.overlapped).to_string()),
                ("adjust_ok", bool_field(result.adjust_ok).to_string()),
                ("genome_hits_before", result.genome_hits_before.to_string()),
                ("genome_hits_after", result.genome_hits_after.to_string()),
                ("genome_hits_added", result.genome_hits_added.to_string()),
                ("hit_index", result.hit_index.to_string()),
                ("hit_fw", bool_field(result.hit_fw).to_string()),
                ("hit_rdoff", result.hit_rdoff.to_string()),
                ("hit_len", result.hit_len.to_string()),
                ("hit_trim5", result.hit_trim5.to_string()),
                ("hit_trim3", result.hit_trim3.to_string()),
                ("hit_ref", result.hit_ref.to_string()),
                ("hit_refoff", result.hit_refoff.to_string()),
                ("hit_joined_off", result.hit_joined_off.to_string()),
                ("hit_repeat", bool_field(result.hit_repeat).to_string()),
                ("hit_hitcount", result.hit_hitcount.to_string()),
                ("hit_edit_count", result.hit_edit_count.to_string()),
                ("hit_ht_count", result.hit_ht_count.to_string()),
                ("filter_result", result.filter_result.to_string()),
            ],
        );
    }
}

pub(crate) fn emit_seed_genome_hit_coord_trace_snapshots<I: GfmIndexWord>(
    trace: &mut TraceWriter,
    results: &[SeedGenomeHitCoordTraceSnapshot<I>],
) {
    for result in results {
        let first_root = result.first_root.as_ref();
        trace.emit_bytes(
            "hisat2-align",
            "seed_genome_hit_result",
            trace_byte_fields![
                (
                    "rdid",
                    post_consumer_trace_rdid(result.rdid, result.mate).to_string(),
                ),
                ("mate", result.mate.to_string()),
                ("read_name", result.read_name.clone()),
                ("fw", bool_field(result.fw).to_string()),
                ("read_len", result.read_len.to_string()),
                ("offset_size", result.offset_size.to_string()),
                ("scan_hi", result.scan_hi.to_string()),
                ("scan_hj", result.scan_hj.to_string()),
                ("coord_index", result.coord_index.to_string()),
                ("partial_top", result.partial_top.to_string()),
                ("partial_bot", result.partial_bot.to_string()),
                ("partial_width", result.partial_width.to_string()),
                ("partial_node_top", result.partial_node_top.to_string()),
                ("partial_node_bot", result.partial_node_bot.to_string()),
                ("partial_node_width", result.partial_node_width.to_string()),
                ("partial_len", result.partial_len.to_string()),
                ("partial_bwoff", result.partial_bwoff.to_string()),
                ("partial_rdoff", result.partial_rdoff.to_string()),
                ("partial_fw", bool_field(result.partial_fw).to_string()),
                ("coord_ref", result.coord_ref.to_string()),
                ("coord_off", result.coord_off.to_string()),
                ("coord_fw", bool_field(result.coord_fw).to_string()),
                ("coord_joined_off", result.coord_joined_off.to_string()),
                ("linear_fm", bool_field(result.linear_fm).to_string()),
                ("overlapped", "0".to_string()),
                ("adjust_ok", bool_field(result.adjust_ok).to_string()),
                ("genome_hits_before", result.genome_hits_before.to_string()),
                ("genome_hits_after", result.genome_hits_after.to_string()),
                ("genome_hits_added", result.genome_hits_added.to_string()),
                (
                    "hit_index",
                    first_root
                        .map(|root| root.hit_index.to_string())
                        .unwrap_or_else(|| u32::MAX.to_string()),
                ),
                (
                    "hit_fw",
                    first_root
                        .map(|root| bool_field(root.hit_fw).to_string())
                        .unwrap_or_else(|| "0".to_string()),
                ),
                (
                    "hit_rdoff",
                    first_root
                        .map(|root| root.hit_rdoff.to_string())
                        .unwrap_or_else(|| u32::MAX.to_string()),
                ),
                (
                    "hit_len",
                    first_root
                        .map(|root| root.hit_len.to_string())
                        .unwrap_or_else(|| u32::MAX.to_string()),
                ),
                (
                    "hit_trim5",
                    first_root
                        .map(|root| root.hit_trim5.to_string())
                        .unwrap_or_else(|| u32::MAX.to_string()),
                ),
                (
                    "hit_trim3",
                    first_root
                        .map(|root| root.hit_trim3.to_string())
                        .unwrap_or_else(|| u32::MAX.to_string()),
                ),
                (
                    "hit_ref",
                    first_root
                        .map(|root| root.hit_ref.to_string())
                        .unwrap_or_else(|| u32::MAX.to_string()),
                ),
                (
                    "hit_refoff",
                    first_root
                        .map(|root| root.hit_refoff.to_string())
                        .unwrap_or_else(|| i64::MAX.to_string()),
                ),
                (
                    "hit_joined_off",
                    first_root
                        .map(|root| root.hit_joined_off.to_string())
                        .unwrap_or_else(|| i64::MAX.to_string()),
                ),
                (
                    "hit_repeat",
                    first_root
                        .map(|root| bool_field(root.hit_repeat).to_string())
                        .unwrap_or_else(|| "0".to_string()),
                ),
                (
                    "hit_hitcount",
                    first_root
                        .map(|root| root.hit_hitcount.to_string())
                        .unwrap_or_else(|| "0".to_string()),
                ),
                (
                    "hit_edit_count",
                    first_root
                        .map(|root| root.hit_edit_count.to_string())
                        .unwrap_or_else(|| "0".to_string()),
                ),
                (
                    "hit_ht_count",
                    first_root
                        .map(|root| root.hit_ht_count.to_string())
                        .unwrap_or_else(|| "0".to_string()),
                ),
                ("filter_result", result.filter_result.to_string()),
            ],
        );
    }
}

fn emit_seed_genome_hit_extension_results(
    trace: &mut TraceWriter,
    results: &[SeedGenomeHitExtensionResult],
) {
    for result in results {
        trace.emit_bytes(
            "hisat2-align",
            "seed_genome_hit_extension_result",
            trace_byte_fields![
                (
                    "rdid",
                    post_consumer_trace_rdid(result.rdid, result.mate).to_string(),
                ),
                ("mate", result.mate.to_string()),
                ("read_name", result.read_name.clone()),
                ("fw", bool_field(result.fw).to_string()),
                ("read_len", result.read_len.to_string()),
                ("hit_index", result.hit_index.to_string()),
                ("requested_leftext", result.requested_leftext.to_string()),
                ("requested_rightext", result.requested_rightext.to_string()),
                ("leftext", result.leftext.to_string()),
                ("rightext", result.rightext.to_string()),
                ("extend_ok", bool_field(result.extend_ok).to_string()),
                ("before_fw", bool_field(result.before_fw).to_string()),
                ("before_rdoff", result.before_rdoff.to_string()),
                ("before_len", result.before_len.to_string()),
                ("before_trim5", result.before_trim5.to_string()),
                ("before_trim3", result.before_trim3.to_string()),
                ("before_ref", result.before_ref.to_string()),
                ("before_refoff", result.before_refoff.to_string()),
                ("before_right_off", result.before_right_off.to_string()),
                ("before_joined_off", result.before_joined_off.to_string()),
                (
                    "before_repeat",
                    bool_field(result.before_repeat).to_string(),
                ),
                ("before_hitcount", result.before_hitcount.to_string()),
                ("before_edit_count", result.before_edit_count.to_string()),
                ("before_ht_count", result.before_ht_count.to_string()),
                ("before_score", result.before_score.to_string()),
                ("before_local_score", result.before_local_score.to_string()),
                (
                    "before_splice_score",
                    format_trace_splice_score(result.before_splice_score),
                ),
                ("after_fw", bool_field(result.after_fw).to_string()),
                ("after_rdoff", result.after_rdoff.to_string()),
                ("after_len", result.after_len.to_string()),
                ("after_trim5", result.after_trim5.to_string()),
                ("after_trim3", result.after_trim3.to_string()),
                ("after_ref", result.after_ref.to_string()),
                ("after_refoff", result.after_refoff.to_string()),
                ("after_right_off", result.after_right_off.to_string()),
                ("after_joined_off", result.after_joined_off.to_string()),
                ("after_repeat", bool_field(result.after_repeat).to_string()),
                ("after_hitcount", result.after_hitcount.to_string()),
                ("after_edit_count", result.after_edit_count.to_string()),
                ("after_ht_count", result.after_ht_count.to_string()),
                ("after_score", result.after_score.to_string()),
                ("after_local_score", result.after_local_score.to_string()),
                (
                    "after_splice_score",
                    format_trace_splice_score(result.after_splice_score),
                ),
                ("min_score", result.min_score.to_string()),
                ("min_k_local", result.min_k_local.to_string()),
                (
                    "full_alignment",
                    bool_field(result.full_alignment).to_string(),
                ),
                ("filter_result", result.filter_result.to_string()),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_family_runner_monomorphizes_for_both_index_families() {
        let _small = run_production_family::<u32>;
        let _large = run_production_family::<u64>;
    }

    #[test]
    fn trace_splice_score_matches_cpp_default_ostringstream() {
        // Expected strings captured from trace_log.h's default std::ostringstream path.
        let cases = [
            ("zero", 0.0, "0"),
            ("ordinary", 12.3456, "12.3456"),
            ("rounding", 1.23456789, "1.23457"),
            ("small scientific", 0.0000123456789, "1.23457e-05"),
            ("large scientific", 1_234_567.89, "1.23457e+06"),
        ];

        for (case, value, expected) in cases {
            assert_eq!(format_trace_splice_score(value), expected, "{case}");
        }
    }

    #[test]
    fn haplotype_only_requires_loaded_haplotypes() {
        let options = GraphCliOptions {
            max_alts_tried: 16,
            use_haplotype: true,
            enable_codis: false,
        };

        let legacy_policy = graph_policy_from_cli(options, false);
        assert!(legacy_policy.use_haplotype);
        assert!(!legacy_policy.haplotype_only);

        let modern_policy = graph_policy_from_cli(options, true);
        assert!(modern_policy.haplotype_only);
    }

    #[test]
    fn summary_start_trace_uses_cpp_reporting_policy_fields() {
        let cases = [
            (true, true, "1", "1"),
            (false, true, "0", "1"),
            (true, false, "1", "0"),
            (false, false, "0", "0"),
        ];

        for (report_discordant, report_mixed, expected_discordant, expected_mixed) in cases {
            let mut options = parse_align_args(["hisat2-rs"]).unwrap();
            options.align.report_discordant = report_discordant;
            options.align.report_mixed = report_mixed;

            let fields = summary_start_trace_fields(&options);
            assert_eq!(fields[1], ("discordant", expected_discordant.to_string()));
            assert_eq!(fields[2], ("mixed", expected_mixed.to_string()));
        }
    }
}
