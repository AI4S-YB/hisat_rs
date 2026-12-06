use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::process;

use hisat2_cli::alt::RuntimeAltLoadPolicy;
use hisat2_cli::cli::{ParsedAlignOptions, parse_align_args};
use hisat2_cli::genome_hit::GraphPolicy;
use hisat2_cli::hisat2_scoring::Hisat2CliScoring;
use hisat2_cli::index::{
    ProductionIndex, TypedProductionIndex, load_typed_production_index_with_repeat_options,
};
use hisat2_cli::input::normalize_inputs;
use hisat2_cli::setup::{
    AlignmentRuntime, CxxReadSeedSource, GfmIndexWord, GlobalGfmIndexWord,
    RuntimeSeedFullReportArtifacts, RuntimeSpliceSiteConfig,
    SeedGetAnchorHitsTraceComparisonRecord, SeedGetAnchorHitsTraceResult,
    SeedNextBwtCurrentBestSkipRecord,
    build_runtime_alignment_setup_for_pair_with_paired_end_policy_and_repeat,
    build_seed_full_report_artifacts_with_runtime, seed_get_anchor_hits_trace_results_from_trace,
    seed_next_bwt_current_best_skip_records_from_trace,
};

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let (trace_path, align_args) = parse_args(env::args().collect())?;
    let trace = fs::read_to_string(&trace_path)?;
    let options = parse_align_args(align_args)?;
    options.validate()?;
    let index_path = options.index.as_deref().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "missing index after validation",
        )
    })?;
    let runtime_alt_load_policy =
        RuntimeAltLoadPolicy::new(!options.no_spliced_alignment, options.graph.use_haplotype);
    let runtime_index_context = load_typed_production_index_with_repeat_options(
        index_path,
        runtime_alt_load_policy,
        options.use_repeat_index,
        &options.read_lengths,
    )?;
    match runtime_index_context {
        TypedProductionIndex::Small(runtime_index_context) => {
            run_family(&trace, &options, runtime_index_context)
        }
        TypedProductionIndex::Large(runtime_index_context) => {
            run_family(&trace, &options, runtime_index_context)
        }
    }
}

fn run_family<I: GlobalGfmIndexWord>(
    trace: &str,
    options: &ParsedAlignOptions,
    runtime_index_context: ProductionIndex<I>,
) -> Result<(), Box<dyn Error>> {
    let mut normalized = normalize_inputs(options)?;
    let skip_reads = options.pattern_source.skip as usize;
    let q_upto = options.q_upto();
    let mut read_seed_source =
        CxxReadSeedSource::from_system_time(options.random_seed, options.non_deterministic);
    let mut retained_pairs = Vec::new();
    let mut retained_seeds = Vec::new();
    for pair in normalized.pairs.drain(..) {
        let read_seeds = read_seed_source.next_pair(&pair);
        if q_upto.is_some_and(|q_upto| pair.rdid as u64 >= q_upto) {
            break;
        }
        if pair.rdid < skip_reads {
            continue;
        }
        retained_pairs.push(pair);
        retained_seeds.push(read_seeds);
    }
    normalized.pairs = retained_pairs;
    let index = runtime_index_context.index();
    let paired_end_policy = options.paired_end_policy();
    let setups = normalized
        .pairs
        .iter()
        .zip(retained_seeds)
        .map(|(pair, read_seeds)| {
            build_runtime_alignment_setup_for_pair_with_paired_end_policy_and_repeat(
                options,
                index,
                pair,
                read_seeds,
                paired_end_policy,
                options.repeat,
            )
        })
        .collect::<Vec<_>>();
    let graph_policy = GraphPolicy::new(
        options.graph.max_alts_tried,
        options.graph.use_haplotype,
        options.graph.use_haplotype && !runtime_index_context.runtime_alt().haplotypes.is_empty(),
        options.graph.enable_codis,
    );
    let thread_rids_mindist = if options.threads > 1 && options.use_temp_splice_site {
        1_000_u64 * u64::from(options.threads)
    } else {
        0
    };
    let runtime = AlignmentRuntime::from_production(&runtime_index_context, graph_policy)
        .with_scoring(
            Hisat2CliScoring::new(options.n_penalty).with_match_bonus(options.match_bonus),
        )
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
    let artifacts = build_seed_full_report_artifacts_with_runtime(&runtime, &normalized, &setups)?;
    if !artifacts.authority().is_runtime() {
        return Err("seed trace comparison requires runtime-authoritative artifacts".into());
    }
    let cxx_anchor_records = seed_get_anchor_hits_trace_results_from_trace(&trace);
    let rust_anchor_records = artifacts.seed_get_anchor_hits_trace_comparison_records();
    let anchor_comparison = compare_anchor_records(&cxx_anchor_records, &rust_anchor_records);
    let cxx_next_bwt_skip_records = seed_next_bwt_current_best_skip_records_from_trace(&trace);
    let rust_next_bwt_skip_records = artifacts.next_bwt_current_best_skip_records();
    let next_bwt_skip_comparison =
        compare_next_bwt_skip_records(&cxx_next_bwt_skip_records, rust_next_bwt_skip_records);
    debug_report_state_if_enabled(&artifacts, rust_next_bwt_skip_records);

    println!("runtime_authority=1");
    println!(
        "runtime_report_count={}",
        artifacts.runtime_reported_hits.len()
    );
    println!(
        "get_anchor_hits_trace_record_count={}",
        cxx_anchor_records.len()
    );
    println!(
        "get_anchor_hits_runtime_record_count={}",
        rust_anchor_records.len()
    );
    println!(
        "get_anchor_hits_matched_record_count={}",
        anchor_comparison.matched_count
    );
    println!(
        "get_anchor_hits_missing_runtime_record_count={}",
        anchor_comparison.missing_runtime_count
    );
    println!(
        "get_anchor_hits_unmatched_runtime_record_count={}",
        anchor_comparison.unmatched_runtime_count
    );
    println!(
        "get_anchor_hits_records_equal={}",
        usize::from(anchor_comparison.equal())
    );
    println!(
        "next_bwt_skip_trace_record_count={}",
        cxx_next_bwt_skip_records.len()
    );
    println!(
        "next_bwt_skip_predicted_record_count={}",
        rust_next_bwt_skip_records.len()
    );
    println!(
        "next_bwt_skip_matched_record_count={}",
        next_bwt_skip_comparison.matched_count
    );
    println!(
        "next_bwt_skip_missing_predicted_record_count={}",
        next_bwt_skip_comparison.missing_predicted_count
    );
    println!(
        "next_bwt_skip_unmatched_predicted_record_count={}",
        next_bwt_skip_comparison.unmatched_predicted_count
    );
    println!(
        "next_bwt_skip_records_equal={}",
        usize::from(next_bwt_skip_comparison.equal())
    );

    if !anchor_comparison.equal() {
        for record in anchor_comparison.missing_runtime.iter().take(8) {
            eprintln!("missing_runtime_get_anchor_hits\t{record:?}");
        }
        for record in anchor_comparison.unmatched_runtime.iter().take(8) {
            eprintln!("unmatched_runtime_get_anchor_hits\t{record:?}");
        }
        return Err("C++ getAnchorHits trace differs from the Rust live runtime".into());
    }
    if !next_bwt_skip_comparison.equal() {
        for record in next_bwt_skip_comparison.missing_predicted.iter().take(8) {
            eprintln!("missing_predicted_next_bwt_skip\t{record:?}");
        }
        for record in next_bwt_skip_comparison.unmatched_predicted.iter().take(8) {
            eprintln!("unmatched_predicted_next_bwt_skip\t{record:?}");
        }
        return Err("nextBWT current-best skip trace differs from Rust schedule".into());
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AnchorRecord {
    mate: usize,
    read_name: Vec<u8>,
    fw: bool,
    read_len: usize,
    offset_size: usize,
    min_k: usize,
    return_value: usize,
}

impl From<&SeedGetAnchorHitsTraceResult> for AnchorRecord {
    fn from(record: &SeedGetAnchorHitsTraceResult) -> Self {
        Self {
            mate: record.mate,
            read_name: record.read_name.as_bytes().to_vec(),
            fw: record.fw,
            read_len: record.read_len,
            offset_size: record.offset_size,
            min_k: record.min_k,
            return_value: record.return_value,
        }
    }
}

impl From<&SeedGetAnchorHitsTraceComparisonRecord> for AnchorRecord {
    fn from(record: &SeedGetAnchorHitsTraceComparisonRecord) -> Self {
        Self {
            mate: record.mate,
            read_name: record.read_name.as_bytes().to_vec(),
            fw: record.fw,
            read_len: record.read_len,
            offset_size: record.offset_size,
            min_k: record.min_k,
            return_value: record.return_value,
        }
    }
}

#[derive(Debug, Default)]
struct AnchorComparison {
    matched_count: usize,
    missing_runtime_count: usize,
    unmatched_runtime_count: usize,
    missing_runtime: Vec<AnchorRecord>,
    unmatched_runtime: Vec<AnchorRecord>,
}

impl AnchorComparison {
    fn equal(&self) -> bool {
        self.missing_runtime_count == 0 && self.unmatched_runtime_count == 0
    }
}

fn compare_anchor_records(
    cxx: &[SeedGetAnchorHitsTraceResult],
    rust: &[SeedGetAnchorHitsTraceComparisonRecord],
) -> AnchorComparison {
    let cxx = cxx.iter().map(AnchorRecord::from).collect::<Vec<_>>();
    let rust = rust.iter().map(AnchorRecord::from).collect::<Vec<_>>();
    let mut cxx_counts = record_counts(&cxx);
    let mut rust_counts = record_counts(&rust);
    let mut comparison = AnchorComparison::default();
    let keys: Vec<_> = cxx_counts
        .keys()
        .chain(rust_counts.keys())
        .cloned()
        .collect();

    for key in keys {
        let cxx_count = cxx_counts.remove(&key).unwrap_or_default();
        let rust_count = rust_counts.remove(&key).unwrap_or_default();
        comparison.matched_count += cxx_count.min(rust_count);
        if cxx_count > rust_count {
            let missing = cxx_count - rust_count;
            comparison.missing_runtime_count += missing;
            comparison
                .missing_runtime
                .extend(std::iter::repeat_n(key.clone(), missing));
        } else if rust_count > cxx_count {
            let unmatched = rust_count - cxx_count;
            comparison.unmatched_runtime_count += unmatched;
            comparison
                .unmatched_runtime
                .extend(std::iter::repeat_n(key, unmatched));
        }
    }
    comparison
}

#[derive(Debug, Default)]
struct NextBwtSkipComparison {
    matched_count: usize,
    missing_predicted_count: usize,
    unmatched_predicted_count: usize,
    missing_predicted: Vec<SeedNextBwtCurrentBestSkipRecord>,
    unmatched_predicted: Vec<SeedNextBwtCurrentBestSkipRecord>,
}

impl NextBwtSkipComparison {
    fn equal(&self) -> bool {
        self.missing_predicted_count == 0 && self.unmatched_predicted_count == 0
    }
}

fn compare_next_bwt_skip_records(
    cxx: &[SeedNextBwtCurrentBestSkipRecord],
    rust: &[SeedNextBwtCurrentBestSkipRecord],
) -> NextBwtSkipComparison {
    let mut cxx_counts = record_counts(cxx);
    let mut rust_counts = record_counts(rust);
    let mut comparison = NextBwtSkipComparison::default();
    let keys: Vec<_> = cxx_counts
        .keys()
        .chain(rust_counts.keys())
        .cloned()
        .collect();

    for key in keys {
        let cxx_count = cxx_counts.remove(&key).unwrap_or_default();
        let rust_count = rust_counts.remove(&key).unwrap_or_default();
        let matched = cxx_count.min(rust_count);
        comparison.matched_count += matched;
        if cxx_count > rust_count {
            let missing = cxx_count - rust_count;
            comparison.missing_predicted_count += missing;
            for _ in 0..missing {
                comparison.missing_predicted.push(key.clone());
            }
        } else if rust_count > cxx_count {
            let unmatched = rust_count - cxx_count;
            comparison.unmatched_predicted_count += unmatched;
            for _ in 0..unmatched {
                comparison.unmatched_predicted.push(key.clone());
            }
        }
    }
    comparison
}

fn record_counts<T: Clone + Ord>(records: &[T]) -> BTreeMap<T, usize> {
    let mut counts = BTreeMap::new();
    for record in records {
        *counts.entry(record.clone()).or_insert(0) += 1;
    }
    counts
}

fn debug_report_state_if_enabled(
    artifacts: &RuntimeSeedFullReportArtifacts<impl GfmIndexWord>,
    rust_next_bwt_skip_records: &[SeedNextBwtCurrentBestSkipRecord],
) {
    let Ok(filter) = env::var("HISAT2_RS_NEXT_BWT_SKIP_DEBUG") else {
        return;
    };
    if filter.is_empty() {
        return;
    }
    let filter = filter.into_bytes();
    for record in rust_next_bwt_skip_records
        .iter()
        .filter(|record| contains_subslice(record.read_name.as_bytes(), &filter))
    {
        eprintln!("debug_rust_next_bwt_skip\t{record:?}");
    }
    for (idx, reported) in artifacts
        .runtime_reported_hits
        .iter()
        .enumerate()
        .filter(|(_, reported)| contains_subslice(reported.report.read_name.as_bytes(), &filter))
    {
        let report = &reported.report;
        eprintln!(
            "debug_rust_report\tidx={idx}\trdid={}\tmate={}\tread_name={:?}\tfw={}\tread_len={}\ttrim5={}\tlen={}\ttrim3={}\tref={}\trefoff={}\tright_off={}\tjoined_off={}\tscore={}\tlocal_score={}\tsplice_score={}\trepeat={}\thitcount={}\tedits={}\tmin_score={}\tfilter_result={}\tsink_unp_before={}/{}\tsink_pair_before={}\tsink_best_before={}/{}/{}\tsink_unp_after={}/{}\tsink_pair_after={}\tsink_best_after={}/{}/{}",
            report.rdid,
            report.mate,
            report.read_name,
            usize::from(report.fw),
            report.read_len,
            report.hit_trim5,
            report.hit_len,
            report.hit_trim3,
            report.hit_ref,
            report.hit_refoff,
            report.hit_right_off,
            report.hit_joined_off,
            report.hit_score,
            report.hit_local_score,
            report.hit_splice_score,
            usize::from(report.hit_repeat),
            report.hit_hitcount,
            report.hit_edit_count,
            report.min_score,
            report.filter_result,
            report.sink_unp1_before,
            report.sink_unp2_before,
            report.sink_pair_before,
            report.sink_best_unp1_before,
            report.sink_best_unp2_before,
            report.sink_best_pair_before,
            report.sink_unp1_after,
            report.sink_unp2_after,
            report.sink_pair_after,
            report.sink_best_unp1_after,
            report.sink_best_unp2_after,
            report.sink_best_pair_after,
        );
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    needle.is_empty()
        || haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

fn parse_args(args: Vec<String>) -> Result<(String, Vec<String>), Box<dyn Error>> {
    let mut trace_path = None;
    let mut align_args = vec!["hisat2-rs".to_string()];
    let mut index = 1usize;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--" {
            align_args.extend(args[index + 1..].iter().cloned());
            break;
        }
        if arg == "--cxx-trace" {
            index += 1;
            trace_path = Some(
                args.get(index)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "--cxx-trace requires a path")
                    })?
                    .to_string(),
            );
        } else if let Some(value) = arg.strip_prefix("--cxx-trace=") {
            trace_path = Some(value.to_string());
        } else {
            align_args.push(arg.clone());
        }
        index += 1;
    }
    let trace_path = trace_path
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing --cxx-trace <path>"))?;
    Ok((trace_path, align_args))
}
