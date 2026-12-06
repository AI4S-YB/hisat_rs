use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::filebuf::SharedMetricsOutFileBuf;

#[derive(Debug, Clone)]
pub struct PerReadMetrics {
    pub started_at: Instant,
    pub extend_dps: u64,
    pub mate_dps: u64,
    pub extend_ungapped: u64,
    pub mate_ungapped: u64,
    pub dp_fail: u64,
    pub ungapped_fail: u64,
    pub dp_fail_streak: u64,
    pub ungapped_fail_streak: u64,
    pub dp_last_success: u64,
    pub ungapped_last_success: u64,
    pub redundant_seed_hits: u64,
    pub ftab_lookups: u64,
    pub redundant_path_skip: u64,
    pub redundant_path_fail: u64,
    pub redundant_path_insert: u64,
    pub seed_fm_ops: u64,
    pub extend_fm_ops: u64,
    pub extend_iterations: u64,
    pub fm_string: Vec<u8>,
}

impl PerReadMetrics {
    pub fn from_worker_delta(
        started_at: Instant,
        before: &PerfMetricsWorkerLocal,
        after: &PerfMetricsWorkerLocal,
    ) -> Self {
        let delta = |after: u64, before: u64| after.wrapping_sub(before);
        // In pristine `hisat2.cpp`, these legacy Bowtie2 per-read fields are
        // reset for every read but are not updated by the HI_Aligner path.
        // `group_walk.h` is the sole production writer below: it increments
        // `nExFmops` while resolving sampled GFM rows. Do not substitute the
        // populated process-level SSE/seed counters for dormant C++ fields.
        Self {
            started_at,
            extend_dps: 0,
            mate_dps: 0,
            extend_ungapped: 0,
            mate_ungapped: 0,
            dp_fail: 0,
            ungapped_fail: 0,
            dp_fail_streak: 0,
            ungapped_fail_streak: 0,
            dp_last_success: 0,
            ungapped_last_success: 0,
            redundant_seed_hits: 0,
            ftab_lookups: 0,
            redundant_path_skip: 0,
            redundant_path_fail: 0,
            redundant_path_insert: 0,
            seed_fm_ops: 0,
            extend_fm_ops: delta(after.walk.bw_ops, before.walk.bw_ops),
            extend_iterations: 0,
            fm_string: Vec::new(),
        }
    }
}

use crate::memory_tally;
use crate::sam::PerfReportingCounts;

pub type PerfReportingMetrics = PerfReportingCounts;

// The pristine source comments number the final column 136, but skip 32 and 33.
// Consequently the emitted TSV has 134 fields. Keep the actual byte schema.
pub const PERF_METRICS_COLUMNS: [&str; 134] = [
    "Time",
    "Read",
    "Base",
    "SameRead",
    "SameReadBase",
    "UnfilteredRead",
    "UnfilteredBase",
    "Paired",
    "Unpaired",
    "AlConUni",
    "AlConRep",
    "AlConFail",
    "AlDis",
    "AlConFailUni",
    "AlConFailRep",
    "AlConFailFail",
    "AlConRepUni",
    "AlConRepRep",
    "AlConRepFail",
    "AlUnpUni",
    "AlUnpRep",
    "AlUnpFail",
    "SeedSearch",
    "IntraSCacheHit",
    "InterSCacheHit",
    "OutOfMemory",
    "AlBWOp",
    "AlBWBranch",
    "ResBWOp",
    "ResBWBranch",
    "ResResolve",
    "ResReport",
    "RedundantSHit",
    "BestMinEdit0",
    "BestMinEdit1",
    "BestMinEdit2",
    "ExactAttempts",
    "ExactSucc",
    "ExactRanges",
    "ExactRows",
    "ExactOOMs",
    "1mmAttempts",
    "1mmSucc",
    "1mmRanges",
    "1mmRows",
    "1mmOOMs",
    "UngappedSucc",
    "UngappedFail",
    "UngappedNoDec",
    "DPExLt10Gaps",
    "DPExLt5Gaps",
    "DPExLt3Gaps",
    "DPMateLt10Gaps",
    "DPMateLt5Gaps",
    "DPMateLt3Gaps",
    "DP16ExDps",
    "DP16ExDpSat",
    "DP16ExDpFail",
    "DP16ExDpSucc",
    "DP16ExCol",
    "DP16ExCell",
    "DP16ExInner",
    "DP16ExFixup",
    "DP16ExGathSol",
    "DP16ExBt",
    "DP16ExBtFail",
    "DP16ExBtSucc",
    "DP16ExBtCell",
    "DP16ExCoreRej",
    "DP16ExNRej",
    "DP8ExDps",
    "DP8ExDpSat",
    "DP8ExDpFail",
    "DP8ExDpSucc",
    "DP8ExCol",
    "DP8ExCell",
    "DP8ExInner",
    "DP8ExFixup",
    "DP8ExGathSol",
    "DP8ExBt",
    "DP8ExBtFail",
    "DP8ExBtSucc",
    "DP8ExBtCell",
    "DP8ExCoreRej",
    "DP8ExNRej",
    "DP16MateDps",
    "DP16MateDpSat",
    "DP16MateDpFail",
    "DP16MateDpSucc",
    "DP16MateCol",
    "DP16MateCell",
    "DP16MateInner",
    "DP16MateFixup",
    "DP16MateGathSol",
    "DP16MateBt",
    "DP16MateBtFail",
    "DP16MateBtSucc",
    "DP16MateBtCell",
    "DP16MateCoreRej",
    "DP16MateNRej",
    "DP8MateDps",
    "DP8MateDpSat",
    "DP8MateDpFail",
    "DP8MateDpSucc",
    "DP8MateCol",
    "DP8MateCell",
    "DP8MateInner",
    "DP8MateFixup",
    "DP8MateGathSol",
    "DP8MateBt",
    "DP8MateBtFail",
    "DP8MateBtSucc",
    "DP8MateBtCell",
    "DP8MateCoreRej",
    "DP8MateNRej",
    "DPBtFiltStart",
    "DPBtFiltScore",
    "DpBtFiltDom",
    "MemPeak",
    "UncatMemPeak",
    "EbwtMemPeak",
    "CacheMemPeak",
    "ResolveMemPeak",
    "AlignMemPeak",
    "DPMemPeak",
    "MiscMemPeak",
    "DebugMemPeak",
    "LocalSearch",
    "AnchorSearch",
    "LocalIndexSearch",
    "LocalExtSearch",
    "LocalSearchRecur",
    "GlobalGenomeCoords",
    "LocalGenomeCoords",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerfMetricsRow {
    values: [u64; 134],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OuterLoopMetrics {
    pub reads: u64,
    pub bases: u64,
    pub same_reads: u64,
    pub same_read_bases: u64,
    pub filtered_reads: u64,
    pub filtered_bases: u64,
    pub unfiltered_reads: u64,
    pub unfiltered_bases: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeedSearchMetrics {
    pub seed_searches: u64,
    pub intra_cache_hits: u64,
    pub inter_cache_hits: u64,
    pub out_of_memory: u64,
    pub bw_ops: u64,
    pub bw_branches: u64,
    pub best_min_edit: [u64; 3],
    pub exact: [u64; 5],
    pub one_mismatch: [u64; 5],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WalkMetrics {
    pub bw_ops: u64,
    pub branches: u64,
    pub resolves: u64,
    pub reports: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SwMetrics {
    pub redundant_seed_hits: u64,
    pub ungapped_succeeded: u64,
    pub ungapped_failed: u64,
    pub ungapped_no_decision: u64,
    pub gap_buckets: [u64; 3],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SseMetrics {
    pub dp: u64,
    pub saturated: u64,
    pub failed: u64,
    pub succeeded: u64,
    pub columns: u64,
    pub cells: u64,
    pub inner: u64,
    pub fixups: u64,
    pub gathered_solutions: u64,
    pub backtraces: u64,
    pub backtrace_failures: u64,
    pub backtrace_successes: u64,
    pub backtrace_cells: u64,
    pub core_rejections: u64,
    pub n_rejections: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HiMetrics {
    pub local_searches: u64,
    pub anchor_searches: u64,
    pub local_index_searches: u64,
    pub local_extension_searches: u64,
    pub local_search_recursions: u64,
    pub global_genome_coordinates: u64,
    pub local_genome_coordinates: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerfMetricsWorkerLocal {
    pub outer: OuterLoopMetrics,
    pub seed: SeedSearchMetrics,
    pub walk: WalkMetrics,
    pub sw_seed: SwMetrics,
    pub sw_mate: SwMetrics,
    pub sse8_seed: SseMetrics,
    pub sse8_mate: SseMetrics,
    pub sse16_seed: SseMetrics,
    pub sse16_mate: SseMetrics,
    pub backtrace_filters: [u64; 3],
    pub hi: HiMetrics,
    pub reporting: PerfReportingMetrics,
}

impl PerfMetricsWorkerLocal {
    pub fn with_reporting(mut self, reporting: PerfReportingMetrics) -> Self {
        merge_reporting_metrics(&mut self.reporting, reporting);
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PerfMetricsAuthority {
    total: PerfMetricsWorkerLocal,
    incremental: PerfMetricsWorkerLocal,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PerfMetricsWorkerCursor {
    previous: PerfMetricsWorkerLocal,
}

impl PerfMetricsWorkerCursor {
    pub fn take_delta(&mut self, current: PerfMetricsWorkerLocal) -> PerfMetricsWorkerLocal {
        let mut delta = current;
        let mut previous = self.previous;
        negate_worker_metrics(&mut previous);
        merge_worker_metrics(&mut delta, previous, true);
        self.previous = current;
        delta
    }
}

impl PerfMetricsAuthority {
    pub fn merge_worker_local(&mut self, mut local: PerfMetricsWorkerLocal) {
        merge_hi_metrics(&mut self.total.hi, local.hi);
        local.hi = HiMetrics::default();
        merge_worker_metrics(&mut self.incremental, local, true);
    }

    pub fn merge_worker_local_with_reporting(
        &mut self,
        local: PerfMetricsWorkerLocal,
        reporting: PerfReportingCounts,
    ) {
        self.merge_worker_local(local.with_reporting(reporting));
    }

    pub fn merge_pending_authority(&mut self, authority: Self) {
        let mut non_hi_total = authority.total;
        non_hi_total.hi = HiMetrics::default();
        debug_assert_eq!(non_hi_total, PerfMetricsWorkerLocal::default());
        merge_hi_metrics(&mut self.total.hi, authority.total.hi);
        self.merge_worker_local(authority.incremental);
    }

    pub fn merge_incrementals_and_reset(&mut self) {
        // This follows pristine mergeIncrementals(), including its two quirks:
        // reporting metrics are omitted, and HIMetrics already live in the
        // job-wide object rather than in the resettable incremental objects.
        let mut mergeable = self.incremental;
        // Pristine hisat_bp.cpp adds total into incremental for these three
        // counters and immediately resets incremental. Consequently final
        // total rows never acquire worker-local filter counts.
        mergeable.backtrace_filters = [0; 3];
        mergeable.reporting = PerfReportingMetrics::default();
        merge_worker_metrics(&mut self.total, mergeable, false);
        self.incremental = PerfMetricsWorkerLocal::default();
    }

    pub const fn total(&self) -> &PerfMetricsWorkerLocal {
        &self.total
    }

    pub const fn incremental(&self) -> &PerfMetricsWorkerLocal {
        &self.incremental
    }

    pub fn take_incremental(&mut self) -> PerfMetricsWorkerLocal {
        std::mem::take(&mut self.incremental)
    }
}

fn merge_hi_metrics(target: &mut HiMetrics, source: HiMetrics) {
    add(&mut target.local_searches, source.local_searches);
    add(&mut target.anchor_searches, source.anchor_searches);
    add(
        &mut target.local_index_searches,
        source.local_index_searches,
    );
    add(
        &mut target.local_extension_searches,
        source.local_extension_searches,
    );
    add(
        &mut target.local_search_recursions,
        source.local_search_recursions,
    );
    add(
        &mut target.global_genome_coordinates,
        source.global_genome_coordinates,
    );
    add(
        &mut target.local_genome_coordinates,
        source.local_genome_coordinates,
    );
}

fn add(target: &mut u64, value: u64) {
    *target = target.wrapping_add(value);
}

fn merge_reporting_metrics(target: &mut PerfReportingMetrics, source: PerfReportingMetrics) {
    macro_rules! merge_fields {
        ($($field:ident),+ $(,)?) => {
            $(add(&mut target.$field, source.$field);)+
        };
    }
    merge_fields!(
        nread,
        npaired,
        nunpaired,
        nconcord_uni,
        nconcord_uni1,
        nconcord_uni2,
        nconcord_rep,
        nconcord_0,
        ndiscord,
        nunp_0_uni,
        nunp_0_uni1,
        nunp_0_uni2,
        nunp_0_rep,
        nunp_0_0,
        nunp_rep_uni,
        nunp_rep_uni1,
        nunp_rep_uni2,
        nunp_rep_rep,
        nunp_rep_0,
        nunp_uni,
        nunp_uni1,
        nunp_uni2,
        nunp_rep,
        nunp_0,
        sum_best1,
        sum_best2,
        sum_best,
    );
}

fn merge_worker_metrics(
    target: &mut PerfMetricsWorkerLocal,
    source: PerfMetricsWorkerLocal,
    merge_hi: bool,
) {
    macro_rules! merge_fields {
        ($target:expr, $source:expr, [$($field:ident),+ $(,)?]) => {
            $(add(&mut $target.$field, $source.$field);)+
        };
    }
    merge_fields!(
        target.outer,
        source.outer,
        [
            reads,
            bases,
            same_reads,
            same_read_bases,
            filtered_reads,
            filtered_bases,
            unfiltered_reads,
            unfiltered_bases
        ]
    );
    merge_reporting_metrics(&mut target.reporting, source.reporting);
    merge_fields!(
        target.seed,
        source.seed,
        [
            seed_searches,
            intra_cache_hits,
            inter_cache_hits,
            out_of_memory,
            bw_ops,
            bw_branches
        ]
    );
    for index in 0..3 {
        add(
            &mut target.seed.best_min_edit[index],
            source.seed.best_min_edit[index],
        );
        add(
            &mut target.sw_seed.gap_buckets[index],
            source.sw_seed.gap_buckets[index],
        );
        add(
            &mut target.sw_mate.gap_buckets[index],
            source.sw_mate.gap_buckets[index],
        );
        add(
            &mut target.backtrace_filters[index],
            source.backtrace_filters[index],
        );
    }
    for index in 0..5 {
        add(&mut target.seed.exact[index], source.seed.exact[index]);
        add(
            &mut target.seed.one_mismatch[index],
            source.seed.one_mismatch[index],
        );
    }
    merge_fields!(
        target.walk,
        source.walk,
        [bw_ops, branches, resolves, reports]
    );
    for (target_sw, source_sw) in [
        (&mut target.sw_seed, source.sw_seed),
        (&mut target.sw_mate, source.sw_mate),
    ] {
        merge_fields!(
            target_sw,
            source_sw,
            [
                redundant_seed_hits,
                ungapped_succeeded,
                ungapped_failed,
                ungapped_no_decision
            ]
        );
    }
    for (target_sse, source_sse) in [
        (&mut target.sse16_seed, source.sse16_seed),
        (&mut target.sse8_seed, source.sse8_seed),
        (&mut target.sse16_mate, source.sse16_mate),
        (&mut target.sse8_mate, source.sse8_mate),
    ] {
        merge_fields!(
            target_sse,
            source_sse,
            [
                dp,
                saturated,
                failed,
                succeeded,
                columns,
                cells,
                inner,
                fixups,
                gathered_solutions,
                backtraces,
                backtrace_failures,
                backtrace_successes,
                backtrace_cells,
                core_rejections,
                n_rejections
            ]
        );
    }
    if merge_hi {
        merge_fields!(
            target.hi,
            source.hi,
            [
                local_searches,
                anchor_searches,
                local_index_searches,
                local_extension_searches,
                local_search_recursions,
                global_genome_coordinates,
                local_genome_coordinates
            ]
        );
    }
}

fn negate_worker_metrics(metrics: &mut PerfMetricsWorkerLocal) {
    macro_rules! negate_fields {
        ($target:expr, [$($field:ident),+ $(,)?]) => {
            $($target.$field = $target.$field.wrapping_neg();)+
        };
    }
    negate_fields!(
        metrics.outer,
        [
            reads,
            bases,
            same_reads,
            same_read_bases,
            filtered_reads,
            filtered_bases,
            unfiltered_reads,
            unfiltered_bases
        ]
    );
    negate_fields!(
        metrics.reporting,
        [
            nread,
            npaired,
            nunpaired,
            nconcord_uni,
            nconcord_uni1,
            nconcord_uni2,
            nconcord_rep,
            nconcord_0,
            ndiscord,
            nunp_0_uni,
            nunp_0_uni1,
            nunp_0_uni2,
            nunp_0_rep,
            nunp_0_0,
            nunp_rep_uni,
            nunp_rep_uni1,
            nunp_rep_uni2,
            nunp_rep_rep,
            nunp_rep_0,
            nunp_uni,
            nunp_uni1,
            nunp_uni2,
            nunp_rep,
            nunp_0,
            sum_best1,
            sum_best2,
            sum_best
        ]
    );
    negate_fields!(
        metrics.seed,
        [
            seed_searches,
            intra_cache_hits,
            inter_cache_hits,
            out_of_memory,
            bw_ops,
            bw_branches
        ]
    );
    for value in metrics
        .seed
        .best_min_edit
        .iter_mut()
        .chain(metrics.seed.exact.iter_mut())
        .chain(metrics.seed.one_mismatch.iter_mut())
        .chain(metrics.sw_seed.gap_buckets.iter_mut())
        .chain(metrics.sw_mate.gap_buckets.iter_mut())
        .chain(metrics.backtrace_filters.iter_mut())
    {
        *value = value.wrapping_neg();
    }
    negate_fields!(metrics.walk, [bw_ops, branches, resolves, reports]);
    for sw in [&mut metrics.sw_seed, &mut metrics.sw_mate] {
        negate_fields!(
            sw,
            [
                redundant_seed_hits,
                ungapped_succeeded,
                ungapped_failed,
                ungapped_no_decision
            ]
        );
    }
    for sse in [
        &mut metrics.sse16_seed,
        &mut metrics.sse8_seed,
        &mut metrics.sse16_mate,
        &mut metrics.sse8_mate,
    ] {
        negate_fields!(
            sse,
            [
                dp,
                saturated,
                failed,
                succeeded,
                columns,
                cells,
                inner,
                fixups,
                gathered_solutions,
                backtraces,
                backtrace_failures,
                backtrace_successes,
                backtrace_cells,
                core_rejections,
                n_rejections
            ]
        );
    }
    negate_fields!(
        metrics.hi,
        [
            local_searches,
            anchor_searches,
            local_index_searches,
            local_extension_searches,
            local_search_recursions,
            global_genome_coordinates,
            local_genome_coordinates
        ]
    );
}

impl PerfMetricsRow {
    pub fn final_from_reporting(_reporting: PerfReportingCounts) -> Self {
        let mut values = [0; 134];
        values[0] = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        // Pristine mergeIncrementals() omits rpm.merge(rpmu), so total/final
        // reportInterval() emits zero for reporting columns 8 through 22.
        Self { values }
    }

    pub fn final_from_authority(authority: &mut PerfMetricsAuthority) -> Self {
        authority.merge_incrementals_and_reset();
        Self::from_metrics(authority.total(), current_unix_time())
    }

    pub fn total_from_authority_at(authority: &mut PerfMetricsAuthority, unix_time: u64) -> Self {
        authority.merge_incrementals_and_reset();
        Self::from_metrics(authority.total(), unix_time)
    }

    pub fn incremental_from_authority_at(
        authority: &mut PerfMetricsAuthority,
        unix_time: u64,
    ) -> Self {
        let row = Self::from_metrics(authority.incremental(), unix_time);
        authority.merge_incrementals_and_reset();
        row
    }

    pub fn from_worker_local_at(metrics: &PerfMetricsWorkerLocal, unix_time: u64) -> Self {
        Self::from_metrics(metrics, unix_time)
    }

    pub fn from_worker_local_with_reporting_at(
        metrics: &PerfMetricsWorkerLocal,
        reporting: PerfReportingCounts,
        unix_time: u64,
    ) -> Self {
        Self::from_metrics(&(*metrics).with_reporting(reporting), unix_time)
    }

    fn from_metrics(metrics: &PerfMetricsWorkerLocal, unix_time: u64) -> Self {
        let mut values = [0; 134];
        values[0] = unix_time;
        let outer = metrics.outer;
        values[1..7].copy_from_slice(&[
            outer.reads,
            outer.bases,
            outer.same_reads,
            outer.same_read_bases,
            outer.unfiltered_reads,
            outer.unfiltered_bases,
        ]);
        let reporting = metrics.reporting;
        values[7..22].copy_from_slice(&[
            reporting.npaired,
            reporting.nunpaired,
            reporting.nconcord_uni,
            reporting.nconcord_rep,
            reporting.nconcord_0,
            reporting.ndiscord,
            reporting.nunp_0_uni,
            reporting.nunp_0_rep,
            reporting.nunp_0_0,
            reporting.nunp_rep_uni,
            reporting.nunp_rep_rep,
            reporting.nunp_rep_0,
            reporting.nunp_uni,
            reporting.nunp_rep,
            reporting.nunp_0,
        ]);
        let seed = metrics.seed;
        values[22..28].copy_from_slice(&[
            seed.seed_searches,
            seed.intra_cache_hits,
            seed.inter_cache_hits,
            seed.out_of_memory,
            seed.bw_ops,
            seed.bw_branches,
        ]);
        values[28..32].copy_from_slice(&[
            metrics.walk.bw_ops,
            metrics.walk.branches,
            metrics.walk.resolves,
            metrics.walk.reports,
        ]);
        values[32] = metrics.sw_seed.redundant_seed_hits;
        values[33..36].copy_from_slice(&seed.best_min_edit);
        values[36..41].copy_from_slice(&seed.exact);
        values[41..46].copy_from_slice(&seed.one_mismatch);
        values[46..49].copy_from_slice(&[
            metrics.sw_seed.ungapped_succeeded,
            metrics.sw_seed.ungapped_failed,
            metrics.sw_seed.ungapped_no_decision,
        ]);
        values[49..52].copy_from_slice(&metrics.sw_seed.gap_buckets);
        values[52..55].copy_from_slice(&metrics.sw_mate.gap_buckets);
        write_sse_metrics(&mut values[55..70], metrics.sse16_seed);
        write_sse_metrics(&mut values[70..85], metrics.sse8_seed);
        write_sse_metrics(&mut values[85..100], metrics.sse16_mate);
        write_sse_metrics(&mut values[100..115], metrics.sse8_mate);
        values[115..118].copy_from_slice(&metrics.backtrace_filters);
        for (target, bytes) in values[118..127].iter_mut().zip(memory_tally::peaks()) {
            *target = bytes >> 20;
        }
        values[127..134].copy_from_slice(&[
            metrics.hi.local_searches,
            metrics.hi.anchor_searches,
            metrics.hi.local_index_searches,
            metrics.hi.local_extension_searches,
            metrics.hi.local_search_recursions,
            metrics.hi.global_genome_coordinates,
            metrics.hi.local_genome_coordinates,
        ]);
        Self { values }
    }

    pub fn render_header(per_read: bool) -> String {
        let mut output = String::new();
        if per_read {
            output.push_str("Name\t");
        }
        output.push_str(&PERF_METRICS_COLUMNS.join("\t"));
        output.push_str("\t\n");
        output
    }

    pub fn render_row(&self, read_name: Option<&str>) -> String {
        let mut output = String::new();
        if let Some(read_name) = read_name {
            output.push_str(read_name);
            output.push('\t');
        }
        for (index, value) in self.values.iter().enumerate() {
            if index != 0 {
                output.push('\t');
            }
            output.push_str(&value.to_string());
        }
        output.push('\n');
        output
    }

    pub fn render_table(&self) -> String {
        let mut output = Self::render_header(false);
        output.push_str(&self.render_row(None));
        output
    }

    pub const fn values(&self) -> &[u64; 134] {
        &self.values
    }
}

fn current_unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub trait PerfMetricsClock {
    fn unix_time(&mut self) -> u64;
}

#[derive(Debug, Clone)]
pub enum ProcessPerfMetricsClock {
    System,
    Sequence {
        values: Box<[u64]>,
        next: usize,
    },
    SharedSequence {
        values: Arc<[u64]>,
        next: Arc<AtomicUsize>,
    },
}

impl ProcessPerfMetricsClock {
    pub fn from_env() -> Self {
        let Ok(value) = std::env::var("HISAT2_RS_METRICS_CLOCK") else {
            return Self::System;
        };
        let values = value
            .split(',')
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>();
        match values {
            Ok(values) if !values.is_empty() => {
                static SHARED: std::sync::OnceLock<(Arc<[u64]>, Arc<AtomicUsize>)> =
                    std::sync::OnceLock::new();
                let (values, next) = SHARED.get_or_init(|| {
                    (
                        Arc::from(values.into_boxed_slice()),
                        Arc::new(AtomicUsize::new(0)),
                    )
                });
                Self::SharedSequence {
                    values: Arc::clone(values),
                    next: Arc::clone(next),
                }
            }
            _ => Self::System,
        }
    }
}

impl PerfMetricsClock for ProcessPerfMetricsClock {
    fn unix_time(&mut self) -> u64 {
        match self {
            Self::System => current_unix_time(),
            Self::Sequence { values, next } => {
                let value = values[(*next).min(values.len() - 1)];
                *next = next.saturating_add(1);
                value
            }
            Self::SharedSequence { values, next } => {
                let index = next.fetch_add(1, Ordering::Relaxed);
                values[index.min(values.len() - 1)]
            }
        }
    }
}

#[derive(Debug, Default)]
pub struct SystemPerfMetricsClock;

impl PerfMetricsClock for SystemPerfMetricsClock {
    fn unix_time(&mut self) -> u64 {
        current_unix_time()
    }
}

#[derive(Debug, Clone)]
pub struct PeriodicMetricsGate {
    interval_seconds: u64,
    merge_count: u8,
    last_report_time: u64,
}

impl PeriodicMetricsGate {
    pub fn new(interval_seconds: u32, start_time: u64) -> Self {
        Self {
            interval_seconds: u64::from(interval_seconds),
            merge_count: 0,
            last_report_time: start_time,
        }
    }

    /// Mirrors the C++ `++mergei == 16` gate. The caller performs the worker
    /// merge whenever this returns `Some`. Pinned C++ checks `tid == 0` even
    /// though production worker IDs start at 1, so no worker reads the clock.
    pub fn before_read(&mut self, thread_id: usize, now: impl FnOnce() -> u64) -> Option<bool> {
        self.merge_count += 1;
        if self.merge_count != 16 {
            return None;
        }
        self.merge_count = 0;
        if thread_id != 0 {
            return Some(false);
        }
        let current = now();
        if current.wrapping_sub(self.last_report_time) >= self.interval_seconds {
            self.last_report_time = current;
            Some(true)
        } else {
            Some(false)
        }
    }
}

#[derive(Debug, Default)]
pub struct PerfMetricsRenderer {
    first: bool,
}

impl PerfMetricsRenderer {
    pub fn render(&mut self, row: &PerfMetricsRow, read_name: Option<&str>) -> String {
        let mut output = String::new();
        if !self.first {
            output.push_str(&PerfMetricsRow::render_header(read_name.is_some()));
            self.first = true;
        }
        output.push_str(&row.render_row(read_name));
        output
    }

    pub fn render_with_read_name_bytes(
        &mut self,
        row: &PerfMetricsRow,
        read_name: &[u8],
    ) -> Vec<u8> {
        let mut output = Vec::new();
        if !self.first {
            output.extend_from_slice(PerfMetricsRow::render_header(true).as_bytes());
            self.first = true;
        }
        output.extend_from_slice(read_name);
        output.push(b'\t');
        output.extend_from_slice(row.render_row(None).as_bytes());
        output
    }

    pub fn write_shared_with_read_name_bytes(
        &mut self,
        output: &SharedMetricsOutFileBuf,
        row: &PerfMetricsRow,
        read_name: &[u8],
    ) -> std::io::Result<Vec<u8>> {
        let mut rendered = Vec::new();
        if !self.first {
            rendered.extend_from_slice(b"Name\t");
            let header = PerfMetricsRow::render_header(false);
            rendered.extend_from_slice(header.as_bytes());
            self.first = true;
        }
        rendered.extend_from_slice(read_name);
        rendered.push(b'\t');
        for (index, value) in row.values().iter().enumerate() {
            let field = value.to_string();
            rendered.extend_from_slice(field.as_bytes());
            let separator = if index + 1 == row.values().len() {
                b'\n'
            } else {
                b'\t'
            };
            rendered.push(separator);
        }
        output.write_metrics_report(&rendered)?;
        Ok(rendered)
    }
}

fn write_sse_metrics(target: &mut [u64], metrics: SseMetrics) {
    target.copy_from_slice(&[
        metrics.dp,
        metrics.saturated,
        metrics.failed,
        metrics.succeeded,
        metrics.columns,
        metrics.cells,
        metrics.inner,
        metrics.fixups,
        metrics.gathered_solutions,
        metrics.backtraces,
        metrics.backtrace_failures,
        metrics.backtrace_successes,
        metrics.backtrace_cells,
        metrics.core_rejections,
        metrics.n_rejections,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hisat2_per_read_metrics_only_export_live_group_walk_writer() {
        let before = PerfMetricsWorkerLocal::default();
        let mut after = PerfMetricsWorkerLocal::default();
        after.sse8_seed.dp = 7;
        after.sse16_mate.dp = 11;
        after.sw_seed.ungapped_succeeded = 13;
        after.sw_mate.ungapped_failed = 17;
        after.sw_seed.redundant_seed_hits = 19;
        after.seed.bw_ops = 23;
        after.walk.bw_ops = 29;

        let metrics = PerReadMetrics::from_worker_delta(Instant::now(), &before, &after);
        assert_eq!(metrics.extend_dps, 0);
        assert_eq!(metrics.mate_dps, 0);
        assert_eq!(metrics.extend_ungapped, 0);
        assert_eq!(metrics.mate_ungapped, 0);
        assert_eq!(metrics.redundant_seed_hits, 0);
        assert_eq!(metrics.seed_fm_ops, 0);
        assert_eq!(metrics.extend_fm_ops, 29);
        assert!(metrics.fm_string.is_empty());
    }

    #[test]
    fn pristine_schema_has_134_emitted_fields_ending_at_source_column_136() {
        assert_eq!(PERF_METRICS_COLUMNS.len(), 134);
        assert_eq!(PERF_METRICS_COLUMNS[0], "Time");
        assert_eq!(PERF_METRICS_COLUMNS[31], "ResReport");
        assert_eq!(PERF_METRICS_COLUMNS[133], "LocalGenomeCoords");
    }

    #[test]
    fn zero_reporting_row_keeps_all_counter_columns_zero() {
        let row = PerfMetricsRow::final_from_reporting(PerfReportingCounts::default());
        assert!(row.values()[1..].iter().all(|value| *value == 0));
        assert_eq!(row.render_table().lines().count(), 2);
    }

    #[test]
    fn worker_merge_uses_incremental_then_total_reset_semantics() {
        let mut authority = PerfMetricsAuthority::default();
        authority.merge_worker_local(PerfMetricsWorkerLocal {
            outer: OuterLoopMetrics {
                reads: 2,
                bases: 201,
                unfiltered_reads: 2,
                unfiltered_bases: 201,
                ..OuterLoopMetrics::default()
            },
            seed: SeedSearchMetrics {
                seed_searches: 7,
                bw_ops: 11,
                ..SeedSearchMetrics::default()
            },
            sse8_seed: SseMetrics {
                dp: 1,
                succeeded: 1,
                cells: 99,
                ..SseMetrics::default()
            },
            hi: HiMetrics {
                local_index_searches: 3,
                local_extension_searches: 4,
                ..HiMetrics::default()
            },
            ..PerfMetricsWorkerLocal::default()
        });
        assert_eq!(authority.incremental().outer.reads, 2);
        assert_eq!(authority.total().hi.local_index_searches, 3);

        let row = PerfMetricsRow::final_from_authority(&mut authority);
        assert_eq!(row.values()[1], 2);
        assert_eq!(row.values()[2], 201);
        assert_eq!(row.values()[22], 7);
        assert_eq!(row.values()[26], 11);
        assert_eq!(row.values()[70], 1);
        assert_eq!(row.values()[73], 1);
        assert_eq!(row.values()[75], 99);
        assert_eq!(row.values()[129], 3);
        assert_eq!(row.values()[130], 4);
        assert_eq!(authority.incremental(), &PerfMetricsWorkerLocal::default());
    }

    #[test]
    fn reporting_columns_follow_cpp_report_interval_order() {
        let reporting = PerfReportingCounts {
            npaired: 1,
            nunpaired: 2,
            nconcord_uni: 3,
            nconcord_rep: 4,
            nconcord_0: 5,
            ndiscord: 6,
            nunp_0_uni: 7,
            nunp_0_rep: 8,
            nunp_0_0: 9,
            nunp_rep_uni: 10,
            nunp_rep_rep: 11,
            nunp_rep_0: 12,
            nunp_uni: 13,
            nunp_rep: 14,
            nunp_0: 15,
            ..PerfReportingCounts::default()
        };
        let row = PerfMetricsRow::from_worker_local_with_reporting_at(
            &PerfMetricsWorkerLocal::default(),
            reporting,
            123,
        );

        assert_eq!(row.values()[0], 123);
        assert_eq!(
            &row.values()[7..22],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
    }

    #[test]
    fn authority_merges_reporting_into_incremental_and_final_merge_discards_it() {
        let mut authority = PerfMetricsAuthority::default();
        authority.merge_worker_local_with_reporting(
            PerfMetricsWorkerLocal {
                outer: OuterLoopMetrics {
                    reads: 1,
                    ..OuterLoopMetrics::default()
                },
                ..PerfMetricsWorkerLocal::default()
            },
            PerfReportingCounts {
                npaired: 2,
                nconcord_uni: 3,
                ..PerfReportingCounts::default()
            },
        );

        assert_eq!(authority.incremental().reporting.npaired, 2);
        assert_eq!(authority.incremental().reporting.nconcord_uni, 3);
        let interval = PerfMetricsRow::incremental_from_authority_at(&mut authority, 456);
        assert_eq!(interval.values()[1], 1);
        assert_eq!(interval.values()[7], 2);
        assert_eq!(interval.values()[9], 3);
        assert_eq!(authority.total().outer.reads, 1);
        assert_eq!(authority.total().reporting, PerfReportingMetrics::default());
        assert_eq!(authority.incremental(), &PerfMetricsWorkerLocal::default());

        let final_row = PerfMetricsRow::total_from_authority_at(&mut authority, 457);
        assert_eq!(final_row.values()[1], 1);
        assert_eq!(&final_row.values()[7..22], &[0; 15]);
    }

    #[test]
    fn repeated_interval_merge_does_not_double_count_totals_or_reset_hi() {
        let mut authority = PerfMetricsAuthority::default();
        authority.merge_worker_local(PerfMetricsWorkerLocal {
            outer: OuterLoopMetrics {
                reads: 1,
                ..OuterLoopMetrics::default()
            },
            hi: HiMetrics {
                local_searches: 2,
                ..HiMetrics::default()
            },
            ..PerfMetricsWorkerLocal::default()
        });
        authority.merge_incrementals_and_reset();
        authority.merge_incrementals_and_reset();
        assert_eq!(authority.total().outer.reads, 1);
        assert_eq!(authority.total().hi.local_searches, 2);
    }

    #[test]
    fn pristine_backtrace_filter_merge_direction_keeps_final_totals_zero() {
        let mut authority = PerfMetricsAuthority::default();
        authority.merge_worker_local(PerfMetricsWorkerLocal {
            backtrace_filters: [5, 6, 7],
            ..PerfMetricsWorkerLocal::default()
        });
        assert_eq!(authority.incremental().backtrace_filters, [5, 6, 7]);
        let row = PerfMetricsRow::final_from_authority(&mut authority);
        assert_eq!(&row.values()[115..118], &[0, 0, 0]);
    }

    #[test]
    fn periodic_gate_preserves_pristine_unreachable_thread_zero_rule() {
        let mut gate = PeriodicMetricsGate::new(3, 100);
        for _ in 0..15 {
            assert_eq!(
                gate.before_read(1, || panic!("worker reads no clock")),
                None
            );
        }
        assert_eq!(
            gate.before_read(1, || panic!("worker reads no clock")),
            Some(false)
        );
        for _ in 0..15 {
            assert_eq!(
                gate.before_read(2, || panic!("non-master reads no clock")),
                None
            );
        }
        assert_eq!(
            gate.before_read(2, || panic!("non-master reads no clock")),
            Some(false)
        );
        for _ in 0..15 {
            assert_eq!(gate.before_read(0, || 999), None);
        }
        assert_eq!(gate.before_read(0, || 103), Some(true));
    }

    #[test]
    fn process_clock_sequence_is_thread_local_and_holds_last_value() {
        let mut first = ProcessPerfMetricsClock::Sequence {
            values: vec![100, 102].into_boxed_slice(),
            next: 0,
        };
        let mut second = first.clone();
        assert_eq!(
            [first.unix_time(), first.unix_time(), first.unix_time()],
            [100, 102, 102]
        );
        assert_eq!([second.unix_time(), second.unix_time()], [100, 102]);
    }

    #[test]
    fn per_read_cursor_returns_each_read_delta_and_renderer_headers_once() {
        let first = PerfMetricsWorkerLocal {
            outer: OuterLoopMetrics {
                reads: 1,
                bases: 10,
                ..OuterLoopMetrics::default()
            },
            ..PerfMetricsWorkerLocal::default()
        };
        let second = PerfMetricsWorkerLocal {
            outer: OuterLoopMetrics {
                reads: 2,
                bases: 22,
                ..OuterLoopMetrics::default()
            },
            ..PerfMetricsWorkerLocal::default()
        };
        let mut cursor = PerfMetricsWorkerCursor::default();
        let first_delta = cursor.take_delta(first);
        let second_delta = cursor.take_delta(second);
        assert_eq!(first_delta.outer.reads, 1);
        assert_eq!(second_delta.outer.reads, 1);
        assert_eq!(second_delta.outer.bases, 12);

        let mut renderer = PerfMetricsRenderer::default();
        let first_output = renderer.render(
            &PerfMetricsRow::from_worker_local_at(&first_delta, 1000),
            Some("read-a"),
        );
        let second_output = renderer.render(
            &PerfMetricsRow::from_worker_local_at(&second_delta, 1001),
            Some("read-b"),
        );
        assert!(first_output.starts_with("Name\tTime\t"));
        assert!(first_output.contains("\nread-a\t1000\t1\t10\t"));
        assert!(!second_output.contains("Name\tTime\t"));
        assert!(second_output.starts_with("read-b\t1001\t1\t12\t"));
    }
}
