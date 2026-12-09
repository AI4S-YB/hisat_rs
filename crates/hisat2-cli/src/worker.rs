use crate::cli::{AlignOptions, InputKind, ParsedAlignOptions};
use crate::filebuf::SharedMetricsOutFileBuf;
use crate::index::IndexInfo;
use crate::input::{InputError, NormalizedInput, NormalizedPair, OccurrenceKey, PreparedInput};
use crate::metrics::{
    PerfMetricsAuthority, PerfMetricsClock, PerfMetricsRenderer, PerfMetricsRow,
    PerfMetricsWorkerLocal, PeriodicMetricsGate, ProcessPerfMetricsClock,
};
use crate::output_queue::{
    OutputQueue, OutputQueueMark, OutputQueueWithWriter, OutputQueueWriter, SharedOutputQueue,
    SharedOutputQueueMark,
};
use crate::sam::{
    SamOutputConfig, SamOutputError, SamProjectionStackWorkspace, SamReportingMetrics,
    render_empty_seed_summary_record_group,
    render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy,
};
use crate::setup::{
    AlignmentRuntime, AlignmentRuntimeError, AlignmentSetup, CxxReadSeedSource, GlobalGfmIndexWord,
    RuntimeSamProjectionError, RuntimeSeedFullReportArtifacts, RuntimeSeedScheduleCollector,
    RuntimeSeedScheduleShared, RuntimeSeedScheduleStreamWorker, RuntimeSeedScheduleStreamingShared,
    RuntimeSeedScheduleWorker, SelectedSamProjectionResult, alignment_setup_by_occurrence_key,
    build_runtime_alignment_setup_for_pair_with_paired_end_policy_and_repeat,
    build_seed_search_roots,
    build_selected_sam_projection_results_from_runtime_finished_read_and_worker_reads_and_workspace,
    normalized_pair_by_occurrence_key, take_runtime_aligner_update_profile,
};
use crate::trace::{TraceWriter, bool_field};
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread;
use std::time::Instant;

const PHASE_A_WORKER_THREAD_ID: usize = 1;
const NORMALIZED_READ_TRACE_LIMIT: usize = 8;
const ALIGNMENT_SETUP_TRACE_LIMIT: usize = 8;
const SEED_SEARCH_ROOTS_TRACE_LIMIT: usize = 8;
const SELECTED_SAM_PROJECTION_TRACE_LIMIT: usize = 100_000;
static NORMALIZED_READ_TRACE_EMITTED: AtomicUsize = AtomicUsize::new(0);
static ALIGNMENT_SETUP_TRACE_EMITTED: AtomicUsize = AtomicUsize::new(0);
static SEED_SEARCH_ROOTS_TRACE_EMITTED: AtomicUsize = AtomicUsize::new(0);
static SELECTED_SAM_PROJECTION_TRACE_EMITTED: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub struct PhaseASingleWorkerOutput<I: GlobalGfmIndexWord> {
    pub artifacts: RuntimeSeedFullReportArtifacts<I>,
    pub projections: Vec<SelectedSamProjectionResult>,
    pub metrics: SamReportingMetrics,
    pub perf_metrics: PerfMetricsAuthority,
    pub output_queue: OutputQueue,
}

#[derive(Debug)]
pub struct PhaseAStreamingSingleWorkerOutput<I: GlobalGfmIndexWord> {
    pub artifacts: RuntimeSeedFullReportArtifacts<I>,
    pub projections: Vec<SelectedSamProjectionResult>,
    pub metrics: SamReportingMetrics,
    pub perf_metrics: PerfMetricsAuthority,
}

pub struct PhaseAStreamingSingleWorker<'runtime, I: GlobalGfmIndexWord> {
    worker: RuntimeSeedScheduleStreamWorker<'runtime, I>,
    projection_stack_workspace: SamProjectionStackWorkspace,
    projections: Vec<SelectedSamProjectionResult>,
    metrics: SamReportingMetrics,
    render_metrics: SamReportingMetrics,
    no_unal: bool,
    sam_output_config: SamOutputConfig,
    trace: Option<TraceWriter>,
    suppress_alignments: bool,
    retain_projection_history: bool,
    completed_reads: usize,
}

impl<'runtime, I: GlobalGfmIndexWord> PhaseAStreamingSingleWorker<'runtime, I> {
    pub fn perf_metrics_snapshot(&self) -> PerfMetricsWorkerLocal {
        self.worker.perf_metrics_snapshot()
    }

    pub fn take_perf_metrics(&mut self) -> PerfMetricsWorkerLocal {
        self.worker.take_perf_metrics()
    }

    pub fn acquire_read_seeds_with_sample(
        &mut self,
        pair: &NormalizedPair,
        source: &mut CxxReadSeedSource,
        sample_fraction: f32,
    ) -> (crate::setup::CxxReadSeeds, bool) {
        self.worker
            .acquire_read_seeds_with_sample(pair, source, sample_fraction)
    }

    pub fn merge_metrics_into(
        &mut self,
        reporting_metrics: &mut SamReportingMetrics,
        perf_metrics: &mut PerfMetricsAuthority,
    ) {
        let local_reporting = self.metrics.take_reset();
        let reporting = local_reporting.perf_reporting_counts();
        reporting_metrics.merge_from(&local_reporting);
        perf_metrics.merge_worker_local_with_reporting(self.worker.take_perf_metrics(), reporting);
    }

    pub fn new(
        options: &AlignOptions,
        runtime: &'runtime AlignmentRuntime<'runtime, I>,
        input_kind: InputKind,
        no_unal: bool,
    ) -> Result<Self, PhaseASingleWorkerError> {
        Self::new_with_sam_output_config(
            options,
            runtime,
            input_kind,
            no_unal,
            SamOutputConfig::default(),
            true,
            true,
        )
    }

    pub fn new_with_sam_output_config(
        options: &AlignOptions,
        runtime: &'runtime AlignmentRuntime<'runtime, I>,
        input_kind: InputKind,
        no_unal: bool,
        sam_output_config: SamOutputConfig,
        retain_projection_history: bool,
        retain_search_artifact_history: bool,
    ) -> Result<Self, PhaseASingleWorkerError> {
        Self::new_with_sam_output_config_and_trace(
            options,
            runtime,
            input_kind,
            no_unal,
            sam_output_config,
            retain_projection_history,
            retain_search_artifact_history,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_sam_output_config_and_trace(
        options: &AlignOptions,
        runtime: &'runtime AlignmentRuntime<'runtime, I>,
        input_kind: InputKind,
        no_unal: bool,
        sam_output_config: SamOutputConfig,
        retain_projection_history: bool,
        retain_search_artifact_history: bool,
        trace: Option<TraceWriter>,
        suppress_alignments: bool,
    ) -> Result<Self, PhaseASingleWorkerError> {
        let pairing = InputPairing::from_input_kind(input_kind);
        let metrics = reporting_metrics(pairing, options);
        Ok(Self {
            worker: RuntimeSeedScheduleStreamWorker::new_with_trace(
                &runtime,
                retain_search_artifact_history,
                trace.clone(),
                suppress_alignments,
            )?,
            projection_stack_workspace: SamProjectionStackWorkspace::default(),
            projections: Vec::new(),
            render_metrics: metrics.clone(),
            metrics,
            no_unal,
            sam_output_config: sam_output_config.clone(),
            trace,
            suppress_alignments,
            retain_projection_history,
            completed_reads: 0,
        })
    }

    /// Run the same pending-read, finish-selection, SAM-render, and event-commit
    /// lifecycle as `run_phase_a_single_worker` for one newly visible read.
    pub fn process_read(
        &mut self,
        normalized: &NormalizedInput,
        setups: &[AlignmentSetup],
        occurrence_key: OccurrenceKey,
    ) -> Result<Vec<u8>, PhaseASingleWorkerError> {
        self.process_read_core(normalized, setups, occurrence_key, false)
    }

    pub fn process_prepared_read(
        &mut self,
        normalized: &NormalizedInput,
        setups: &[AlignmentSetup],
        occurrence_key: OccurrenceKey,
    ) -> Result<Vec<u8>, PhaseASingleWorkerError> {
        self.process_read_core(normalized, setups, occurrence_key, true)
    }

    fn process_read_core(
        &mut self,
        normalized: &NormalizedInput,
        setups: &[AlignmentSetup],
        occurrence_key: OccurrenceKey,
        prepared: bool,
    ) -> Result<Vec<u8>, PhaseASingleWorkerError> {
        let per_read_metrics_start = self
            .sam_output_config
            .read_times()
            .then(|| (Instant::now(), self.worker.perf_metrics_snapshot()));
        if let Some(setup) = alignment_setup_by_occurrence_key(setups, occurrence_key) {
            emit_seed_search_roots_current_read(self.trace.as_ref(), setup);
        }
        let pending = if prepared {
            self.worker
                .next_pending_prepared_read(normalized, setups, occurrence_key)?
        } else {
            self.worker
                .next_pending_read(normalized, setups, occurrence_key)?
        };
        let rdid = pending.rdid();
        let mut finished = self
            .worker
            .finish_pending_read(normalized, setups, pending)?;
        let read_projections =
            build_selected_sam_projection_results_from_runtime_finished_read_and_worker_reads_and_workspace(
                self.worker.runtime(),
                normalized,
                setups,
                &finished,
                self.worker.active_read_views(),
                &mut self.projection_stack_workspace,
            )?;
        let pair = normalized_pair_by_occurrence_key(normalized, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingPair { rdid })?;
        let setup = alignment_setup_by_occurrence_key(setups, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingSetup { rdid })?;
        let reporting_report = finished.reporting_report().ok_or(
            AlignmentRuntimeError::RuntimeFinishSelectionInvariant {
                rdid,
                reason: "runtime finished read has no authoritative reporting report",
            },
        )?;
        let mut record_group = Vec::new();
        let per_read_sam_output_config = per_read_metrics_start.map(|(started_at, perf_before)| {
            let perf_after = self.worker.perf_metrics_snapshot();
            self.sam_output_config.clone().with_per_read_metrics(
                crate::metrics::PerReadMetrics::from_worker_delta(
                    started_at,
                    &perf_before,
                    &perf_after,
                ),
            )
        });
        let output_config = per_read_sam_output_config
            .as_ref()
            .unwrap_or(&self.sam_output_config);
        let mut render_metrics = self.render_metrics.clone();
        let mut event_commit_error = None;
        render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy(
            &mut record_group,
            pair,
            Some(setup),
            reporting_report,
            &read_projections,
            self.no_unal,
            self.worker.runtime().sam_trunc_qname,
            output_config,
            &mut render_metrics,
            |event_id| {
                if !self.suppress_alignments {
                    emit_selected_sam_projection_result_for_event(
                        self.trace.as_ref(),
                        &read_projections,
                        event_id,
                    );
                }
                if event_commit_error.is_none()
                    && let Err(error) = self.worker.commit_selected_event(&mut finished, event_id)
                {
                    event_commit_error = Some(error);
                }
            },
        )?;
        if let Some(error) = event_commit_error {
            return Err(error.into());
        }
        self.metrics.record_runtime_finish(pair, reporting_report)?;
        self.worker
            .commit_finished_read_after_event_commits(finished, setup)?;
        self.completed_reads += 1;
        if self.retain_projection_history {
            self.projections.extend(read_projections);
        }
        Ok(record_group)
    }

    pub fn finish(
        mut self,
        setups: &[AlignmentSetup],
    ) -> Result<PhaseAStreamingSingleWorkerOutput<I>, PhaseASingleWorkerError> {
        let mut perf_metrics = PerfMetricsAuthority::default();
        perf_metrics.merge_worker_local(self.worker.take_perf_metrics());
        Ok(PhaseAStreamingSingleWorkerOutput {
            artifacts: self
                .worker
                .finish_with_expected_completed_reads(setups, self.completed_reads)?,
            projections: self.projections,
            metrics: self.metrics,
            perf_metrics,
        })
    }
}

#[derive(Debug)]
pub enum PhaseASingleWorkerError {
    Alignment(AlignmentRuntimeError),
    Projection(RuntimeSamProjectionError),
    Sam(SamOutputError),
    Output(std::io::Error),
    WorkerPanicked { thread_id: usize },
}

impl fmt::Display for PhaseASingleWorkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Alignment(source) => source.fmt(formatter),
            Self::Projection(source) => source.fmt(formatter),
            Self::Sam(source) => source.fmt(formatter),
            Self::Output(source) => source.fmt(formatter),
            Self::WorkerPanicked { thread_id } => {
                write!(formatter, "alignment worker thread {thread_id} panicked")
            }
        }
    }
}

impl Error for PhaseASingleWorkerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Alignment(source) => Some(source),
            Self::Projection(source) => Some(source),
            Self::Sam(source) => Some(source),
            Self::Output(source) => Some(source),
            Self::WorkerPanicked { .. } => None,
        }
    }
}

impl From<AlignmentRuntimeError> for PhaseASingleWorkerError {
    fn from(source: AlignmentRuntimeError) -> Self {
        Self::Alignment(source)
    }
}

impl From<RuntimeSamProjectionError> for PhaseASingleWorkerError {
    fn from(source: RuntimeSamProjectionError) -> Self {
        Self::Projection(source)
    }
}

impl From<SamOutputError> for PhaseASingleWorkerError {
    fn from(source: SamOutputError) -> Self {
        Self::Sam(source)
    }
}

impl From<std::io::Error> for PhaseASingleWorkerError {
    fn from(source: std::io::Error) -> Self {
        Self::Output(source)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputPairing {
    Unpaired,
    Paired,
    Mixed,
}

impl InputPairing {
    fn from_input_kind(input_kind: InputKind) -> Self {
        match input_kind {
            InputKind::Paired => Self::Paired,
            InputKind::Mixed => Self::Mixed,
            InputKind::None | InputKind::Unpaired => Self::Unpaired,
        }
    }
}

pub fn run_phase_a_single_worker<'a, I>(
    options: &AlignOptions,
    runtime: &'a AlignmentRuntime<'a, I>,
    normalized: &'a NormalizedInput,
    setups: &'a [AlignmentSetup],
    no_unal: bool,
) -> Result<PhaseASingleWorkerOutput<I>, PhaseASingleWorkerError>
where
    I: GlobalGfmIndexWord + Send + Sync,
{
    let pairing = input_pairing(normalized);
    let sam_output_config = SamOutputConfig::default();
    if multi_worker_phase_a_enabled(options) {
        return run_phase_a_multi_worker(
            options,
            runtime,
            normalized,
            setups,
            no_unal,
            pairing,
            sam_output_config.clone(),
        );
    }

    let mut metrics = reporting_metrics(pairing, options);
    let mut output_queue = OutputQueue::new(output_reordering_enabled(options), 0);
    let mut projections = Vec::new();
    let mut worker = RuntimeSeedScheduleWorker::new(&runtime, normalized, setups)?;
    let mut projection_stack_workspace = SamProjectionStackWorkspace::default();

    while let Some(pending) = worker.next_pending_read()? {
        let per_read_metrics_start = sam_output_config
            .read_times()
            .then(|| (Instant::now(), worker.perf_metrics_snapshot()));
        let occurrence_key = pending.occurrence_key();
        let rdid = pending.rdid();
        let output_ordinal = output_queue.num_started();
        let mut mark =
            OutputQueueMark::new(&mut output_queue, output_ordinal, PHASE_A_WORKER_THREAD_ID);
        let mut finished = worker.finish_pending_read(pending)?;
        let read_projections =
            build_selected_sam_projection_results_from_runtime_finished_read_and_worker_reads_and_workspace(
                &runtime,
                normalized,
                setups,
                &finished,
                worker.active_read_views(),
                &mut projection_stack_workspace,
            )?;
        let pair = normalized_pair_by_occurrence_key(normalized, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingPair { rdid })?;
        let setup = alignment_setup_by_occurrence_key(setups, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingSetup { rdid })?;
        let reporting_report = finished.reporting_report().ok_or(
            AlignmentRuntimeError::RuntimeFinishSelectionInvariant {
                rdid,
                reason: "runtime finished read has no authoritative reporting report",
            },
        )?;
        let mut render_metrics = reporting_metrics(pairing, options);
        let mut event_commit_error = None;
        let per_read_sam_output_config = per_read_metrics_start.map(|(started_at, perf_before)| {
            sam_output_config.clone().with_per_read_metrics(
                crate::metrics::PerReadMetrics::from_worker_delta(
                    started_at,
                    &perf_before,
                    &worker.perf_metrics_snapshot(),
                ),
            )
        });
        let output_config = per_read_sam_output_config
            .as_ref()
            .unwrap_or(&sam_output_config);
        render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy(
            mark.record_group(),
            pair,
            Some(setup),
            reporting_report,
            &read_projections,
            no_unal,
            runtime.sam_trunc_qname,
            output_config,
            &mut render_metrics,
            |event_id| {
                if event_commit_error.is_none()
                    && let Err(error) = worker.commit_selected_event(&mut finished, event_id)
                {
                    event_commit_error = Some(error);
                }
            },
        )?;
        if let Some(error) = event_commit_error {
            return Err(error.into());
        }
        mark.finish();
        metrics.record_runtime_finish(pair, reporting_report)?;
        worker.commit_finished_read_after_event_commits(finished)?;
        projections.extend(read_projections);
    }

    let mut perf_metrics = PerfMetricsAuthority::default();
    perf_metrics.merge_worker_local(worker.perf_metrics_snapshot());
    let artifacts = worker.finish()?;
    Ok(PhaseASingleWorkerOutput {
        artifacts,
        projections,
        metrics,
        perf_metrics,
        output_queue,
    })
}

#[derive(Debug)]
pub struct PhaseAStreamingMultiWorkerOutput<I: GlobalGfmIndexWord> {
    pub normalized: NormalizedInput,
    pub setups: Vec<AlignmentSetup>,
    pub artifacts: RuntimeSeedFullReportArtifacts<I>,
    pub projections: Vec<SelectedSamProjectionResult>,
    pub metrics: SamReportingMetrics,
    pub perf_metrics: PerfMetricsAuthority,
    pub output_queue: OutputQueueWithWriter,
}

#[derive(Debug)]
pub enum PhaseAStreamingMultiWorkerEvent {
    InputError(InputError),
    WorkerError(PhaseASingleWorkerError),
    PerfMetrics(Vec<u8>),
}

struct PhaseAStreamingMultiWorkerEventEnvelope {
    event: PhaseAStreamingMultiWorkerEvent,
    resume: mpsc::SyncSender<()>,
}

struct StreamingReadSource {
    prepared_input: PreparedInput,
    normalized: NormalizedInput,
    setups: Vec<Option<AlignmentSetup>>,
    retained_index_by_occurrence_key: HashMap<OccurrenceKey, usize>,
    retain_input_history: bool,
    aligned_count: usize,
    done: bool,
}

#[derive(Clone, Copy)]
enum StreamingInputHistory<'a> {
    Retained(&'a Mutex<StreamingReadSource>),
    Disabled,
}

impl StreamingInputHistory<'_> {
    fn retain_pair(self, pair: &NormalizedPair) {
        match self {
            Self::Retained(source) => lock_unpoisoned(source).retain_pair(pair),
            Self::Disabled => {}
        }
    }

    fn install_setup(self, occurrence_key: OccurrenceKey, setup: &AlignmentSetup) {
        if let Self::Retained(source) = self {
            lock_unpoisoned(source).install_setup(occurrence_key, setup.clone());
        }
    }
}

#[cfg(test)]
struct StreamingReadWork {
    pair: NormalizedPair,
}

#[cfg(test)]
enum StreamingReadDisposition {
    Align(StreamingReadWork),
    Skipped(NormalizedPair),
    DoneAfterLookahead(NormalizedPair),
    Done,
}

struct StreamingThreadReadProgress {
    slots: Box<[AtomicU64]>,
    mindist: u64,
}

struct StreamingThreadReadProgressSlot<'a> {
    progress: &'a StreamingThreadReadProgress,
    slot: &'a AtomicU64,
}

struct CancelInputPrefetchOnDrop<'a>(&'a AtomicBool);

impl Drop for CancelInputPrefetchOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

impl StreamingThreadReadProgress {
    fn new(worker_count: usize, mindist: u64) -> Self {
        assert!(worker_count > 1);
        Self {
            slots: (0..worker_count)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            mindist,
        }
    }

    fn worker_slot(&self, thread_id: usize) -> StreamingThreadReadProgressSlot<'_> {
        let slot_index = thread_id
            .checked_sub(1)
            .expect("streaming worker thread IDs start at 1");
        let slot = self
            .slots
            .get(slot_index)
            .expect("streaming worker thread ID must have a progress slot");
        StreamingThreadReadProgressSlot {
            progress: self,
            slot,
        }
    }
}

impl StreamingThreadReadProgressSlot<'_> {
    // This sorts above every live position in the minimum. The worker taking
    // that minimum has already written its own live position.
    const RETIRED: u64 = u64::MAX;

    fn update_and_wait(&mut self, occurrence_key: OccurrenceKey) {
        self.update_and_wait_with(occurrence_key, thread::yield_now);
    }

    fn update_and_wait_with<F>(&mut self, OccurrenceKey(position): OccurrenceKey, mut yield_now: F)
    where
        F: FnMut(),
    {
        let previous = self.slot.load(Ordering::Relaxed);
        debug_assert!(
            previous == 0 || position > previous,
            "streaming worker occurrence keys must advance monotonically"
        );
        self.slot
            .store(position.saturating_sub(1), Ordering::Relaxed);

        loop {
            let slowest = self
                .progress
                .slots
                .iter()
                .map(|slot| slot.load(Ordering::Relaxed))
                .min()
                .expect("streaming read progress must have worker slots");
            if position.saturating_sub(slowest) <= self.progress.mindist {
                break;
            }
            yield_now();
        }
    }
}

impl Drop for StreamingThreadReadProgressSlot<'_> {
    fn drop(&mut self) {
        self.slot.store(Self::RETIRED, Ordering::Relaxed);
    }
}

impl StreamingReadSource {
    fn new(
        options: &AlignOptions,
        prepared_input: PreparedInput,
        retain_input_history: bool,
    ) -> Self {
        Self {
            prepared_input,
            normalized: NormalizedInput {
                read_format: options.read_format,
                pairs: Vec::new(),
            },
            setups: Vec::new(),
            retained_index_by_occurrence_key: HashMap::new(),
            retain_input_history,
            aligned_count: 0,
            done: false,
        }
    }

    fn next_physical_pair(&mut self) -> Result<Option<NormalizedPair>, InputError> {
        if self.done {
            return Ok(None);
        }
        let pair = match self.prepared_input.next_pair() {
            Ok(pair) => pair,
            Err(error) => {
                self.done = true;
                return Err(error);
            }
        };
        if pair.is_none() {
            self.done = true;
        }
        Ok(pair)
    }

    #[cfg(test)]
    fn classify_physical_pair(
        pair: NormalizedPair,
        skip_reads: usize,
        q_upto: Option<u64>,
    ) -> StreamingReadDisposition {
        let rdid = pair.rdid;
        if q_upto.is_some_and(|q_upto| rdid as u64 >= q_upto) {
            return StreamingReadDisposition::DoneAfterLookahead(pair);
        }
        if rdid < skip_reads {
            return StreamingReadDisposition::Skipped(pair);
        }
        StreamingReadDisposition::Align(StreamingReadWork { pair })
    }

    fn retain_pair(&mut self, pair: &NormalizedPair) {
        self.aligned_count += 1;
        if !self.retain_input_history {
            return;
        }
        let occurrence_key = pair.occurrence_key;
        let retained_index = self.normalized.pairs.len();
        self.normalized.pairs.push(pair.clone());
        self.setups.push(None);
        assert!(
            self.retained_index_by_occurrence_key
                .insert(occurrence_key, retained_index)
                .is_none(),
            "streaming source retained duplicate occurrence key {occurrence_key:?}"
        );
    }

    fn install_setup(&mut self, occurrence_key: OccurrenceKey, setup: AlignmentSetup) {
        if !self.retain_input_history {
            return;
        }
        assert_eq!(setup.occurrence_key, occurrence_key);
        let rdid = setup.rdid;
        let retained_index = *self
            .retained_index_by_occurrence_key
            .get(&occurrence_key)
            .expect("streaming setup occurrence key must have a retained read pair");
        let pair = self
            .normalized
            .pairs
            .get(retained_index)
            .expect("streaming setup slot must have a retained read pair");
        assert_eq!(pair.occurrence_key, occurrence_key);
        assert_eq!(pair.rdid, rdid);
        let slot = self
            .setups
            .get_mut(retained_index)
            .expect("streaming setup slot must exist");
        assert!(slot.is_none());
        *slot = Some(setup);
    }

    fn finish(self) -> (NormalizedInput, Vec<AlignmentSetup>, usize) {
        let Self {
            normalized,
            setups,
            aligned_count,
            ..
        } = self;
        assert_eq!(normalized.pairs.len(), setups.len());
        let mut retained = normalized
            .pairs
            .into_iter()
            .zip(setups)
            .map(|(pair, setup)| {
                let rdid = pair.rdid;
                let setup = setup
                    .unwrap_or_else(|| panic!("streaming source has no setup for read {rdid}"));
                (pair, setup)
            })
            .collect::<Vec<_>>();
        retained.sort_unstable_by_key(|(pair, _)| pair.occurrence_key);
        let (pairs, setups) = retained.into_iter().unzip();
        let (normalized, setups) = (
            NormalizedInput {
                read_format: normalized.read_format,
                pairs,
            },
            setups,
        );
        (normalized, setups, aligned_count)
    }
}

#[cfg(test)]
fn next_streaming_read_with_progress<F>(
    source: &Mutex<StreamingReadSource>,
    skip_reads: usize,
    q_upto: Option<u64>,
    trace: Option<&TraceWriter>,
    update_progress: &mut F,
) -> Result<StreamingReadDisposition, InputError>
where
    F: FnMut(usize),
{
    let pair = lock_unpoisoned(source).next_physical_pair()?;
    let Some(pair) = pair else {
        return Ok(StreamingReadDisposition::Done);
    };
    emit_normalized_read_current(trace, &pair);
    update_progress(pair.rdid);
    Ok(StreamingReadSource::classify_physical_pair(
        pair, skip_reads, q_upto,
    ))
}

#[cfg(test)]
fn next_streaming_read_without_progress(
    source: &Mutex<StreamingReadSource>,
    skip_reads: usize,
    q_upto: Option<u64>,
    trace: Option<&TraceWriter>,
) -> Result<StreamingReadDisposition, InputError> {
    let Some(pair) = lock_unpoisoned(source).next_physical_pair()? else {
        return Ok(StreamingReadDisposition::Done);
    };
    emit_normalized_read_current(trace, &pair);
    Ok(StreamingReadSource::classify_physical_pair(
        pair, skip_reads, q_upto,
    ))
}

fn next_streaming_physical_pair(
    source: &Mutex<StreamingReadSource>,
    trace: Option<&TraceWriter>,
) -> Result<Option<NormalizedPair>, InputError> {
    let pair = lock_unpoisoned(source).next_physical_pair()?;
    if let Some(pair) = pair.as_ref() {
        emit_normalized_read_current(trace, pair);
    }
    Ok(pair)
}

// Read pairs buffered per worker by the input prefetch thread. The queue must
// outlast one producer sleep even on platforms with coarse sleep granularity.
const INPUT_PREFETCH_PAIRS_PER_WORKER: usize = 256;
const INPUT_PREFETCH_FULL_YIELDS: u32 = 16;
const INPUT_PREFETCH_FULL_SLEEP: std::time::Duration = std::time::Duration::from_micros(200);

/// Workers from which the two files of a paired input are parsed on their own
/// threads. One input thread keeps up with fewer workers than this; there the
/// extra threads only cost time, about 3% on a 96-core server at 8, 16 and 32
/// workers. They paid off from 48 workers on.
const INPUT_READ_AHEAD_MIN_WORKERS: usize = 40;

/// Read pairs handed to a worker at a time, so that the producer and the
/// workers meet at the queue once per batch rather than once per read. A batch
/// is a small fraction of `thread_rids_mindist`, which is 1,000 reads per
/// worker, so a held batch never makes another worker wait.
const INPUT_PREFETCH_BATCH_PAIRS: usize = 32;

/// Consecutive read pairs in input order, or the error that ended the input.
type InputPrefetchBatch = Result<Vec<NormalizedPair>, InputError>;

fn run_streaming_input_prefetch(
    source: &Mutex<StreamingReadSource>,
    sender: mpsc::SyncSender<InputPrefetchBatch>,
    cancelled: &AtomicBool,
) {
    while !cancelled.load(Ordering::Acquire) {
        let mut pairs = Vec::with_capacity(INPUT_PREFETCH_BATCH_PAIRS);
        let mut end = None;
        while pairs.len() < INPUT_PREFETCH_BATCH_PAIRS {
            match lock_unpoisoned(source).next_physical_pair() {
                Ok(Some(pair)) => pairs.push(pair),
                Ok(None) => {
                    end = Some(Ok(()));
                    break;
                }
                Err(error) => {
                    end = Some(Err(error));
                    break;
                }
            }
        }
        // Pairs read before the end or an error reach the workers first.
        if !pairs.is_empty() && !send_input_prefetch_batch(&sender, Ok(pairs), cancelled) {
            return;
        }
        match end {
            Some(Ok(())) => return,
            Some(Err(error)) => {
                send_input_prefetch_batch(&sender, Err(error), cancelled);
                return;
            }
            None => {}
        }
    }
}

/// Queues one batch, waiting while the queue is full. Returns `false` when
/// the workers are gone or the run was cancelled.
fn send_input_prefetch_batch(
    sender: &mpsc::SyncSender<InputPrefetchBatch>,
    batch: InputPrefetchBatch,
    cancelled: &AtomicBool,
) -> bool {
    let mut pending = batch;
    let mut full_polls = 0u32;
    loop {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        match sender.try_send(pending) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Full(batch)) => {
                pending = batch;
                // A full queue already holds milliseconds of work for the
                // consumers, so sleep instead of burning a core on yields.
                // The bounded sleep keeps the cancellation poll prompt.
                if full_polls < INPUT_PREFETCH_FULL_YIELDS {
                    full_polls += 1;
                    thread::yield_now();
                } else {
                    thread::sleep(INPUT_PREFETCH_FULL_SLEEP);
                }
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return false,
        }
    }
}

/// The prefetch queue the workers share, and how many of the pairs each
/// worker has taken from it that worker has not started yet.
///
/// With one pair per message, an input error left the queue only after every
/// pair before it had been started. Batches let a worker hold pairs it has
/// not started when another worker takes the error, so the error is reported
/// only once those are started too, and the SAM written before the abort
/// stays what it was.
struct InputPrefetchQueue {
    receiver: Mutex<mpsc::Receiver<InputPrefetchBatch>>,
    unstarted: Box<[UnstartedPairs]>,
}

/// One worker's count, on a cache line of its own: it changes with every pair.
#[repr(align(128))]
struct UnstartedPairs(AtomicUsize);

impl InputPrefetchQueue {
    fn new(receiver: mpsc::Receiver<InputPrefetchBatch>, worker_count: usize) -> Self {
        Self {
            receiver: Mutex::new(receiver),
            unstarted: (0..worker_count)
                .map(|_| UnstartedPairs(AtomicUsize::new(0)))
                .collect(),
        }
    }

    /// The end of the queue for the worker with this thread ID (from 1).
    fn worker(&self, thread_id: usize) -> PrefetchedPairs<'_> {
        let unstarted = thread_id
            .checked_sub(1)
            .and_then(|slot| self.unstarted.get(slot))
            .expect("every streaming worker has an unstarted-pair count");
        PrefetchedPairs {
            queue: self,
            unstarted: &unstarted.0,
            batch: Vec::new().into_iter(),
        }
    }

    /// Waits until every pair taken from the queue has been started or given up.
    ///
    /// The caller must have taken the error from the queue, so that no more
    /// pairs are taken, and must hold no read progress slot, so that no worker
    /// waits for it.
    fn wait_until_taken_pairs_started(&self) {
        while self
            .unstarted
            .iter()
            .any(|count| count.0.load(Ordering::Acquire) != 0)
        {
            thread::yield_now();
        }
    }
}

/// One worker's end of the prefetch queue: the batch it holds and the queue
/// the next batch comes from.
struct PrefetchedPairs<'a> {
    queue: &'a InputPrefetchQueue,
    unstarted: &'a AtomicUsize,
    batch: std::vec::IntoIter<NormalizedPair>,
}

impl PrefetchedPairs<'_> {
    fn next_pair(&mut self) -> Result<Option<NormalizedPair>, InputError> {
        loop {
            if let Some(pair) = self.batch.next() {
                self.unstarted.store(self.batch.len(), Ordering::Release);
                return Ok(Some(pair));
            }
            let message = {
                let receiver = lock_unpoisoned(&self.queue.receiver);
                let message = receiver.recv();
                // Counted before the lock is released: a worker that takes the
                // error after this batch sees the batch's pairs as unstarted.
                if let Ok(Ok(batch)) = &message {
                    self.unstarted.store(batch.len(), Ordering::Release);
                }
                message
            };
            match message {
                Ok(Ok(batch)) => self.batch = batch.into_iter(),
                Ok(Err(error)) => return Err(error),
                Err(_) => return Ok(None),
            }
        }
    }
}

impl Drop for PrefetchedPairs<'_> {
    /// A worker that stops early never starts the pairs it still holds.
    fn drop(&mut self) {
        self.unstarted.store(0, Ordering::Release);
    }
}

/// C++ `multiseedSearchWorker_hisat2` lifecycle for `-p > 1`: every worker
/// locks the shared pattern source only long enough to acquire one read, then
/// performs setup/search/finish with worker-local state and submits its record
/// group through the shared output queue.
pub fn run_phase_a_streaming_multi_worker<'a, I, F>(
    options: &ParsedAlignOptions,
    runtime: &'a AlignmentRuntime<'a, I>,
    index: &'a IndexInfo<I>,
    prepared_input: PreparedInput,
    no_unal: bool,
    input_kind: InputKind,
    sam_output: Box<dyn OutputQueueWriter>,
    shared_metrics_output: Option<Arc<SharedMetricsOutFileBuf>>,
    retain_projection_history: bool,
    retain_search_artifact_history: bool,
    handle_event: F,
) -> Result<PhaseAStreamingMultiWorkerOutput<I>, PhaseASingleWorkerError>
where
    I: GlobalGfmIndexWord + Send + Sync,
    F: FnMut(PhaseAStreamingMultiWorkerEvent) -> Result<(), PhaseASingleWorkerError>,
{
    run_phase_a_streaming_multi_worker_with_trace(
        options,
        runtime,
        index,
        prepared_input,
        no_unal,
        input_kind,
        sam_output,
        shared_metrics_output,
        retain_projection_history,
        retain_search_artifact_history,
        None,
        handle_event,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_phase_a_streaming_multi_worker_with_trace<'a, I, F>(
    options: &ParsedAlignOptions,
    runtime: &'a AlignmentRuntime<'a, I>,
    index: &'a IndexInfo<I>,
    prepared_input: PreparedInput,
    no_unal: bool,
    input_kind: InputKind,
    sam_output: Box<dyn OutputQueueWriter>,
    shared_metrics_output: Option<Arc<SharedMetricsOutFileBuf>>,
    retain_projection_history: bool,
    retain_search_artifact_history: bool,
    trace: Option<TraceWriter>,
    mut handle_event: F,
) -> Result<PhaseAStreamingMultiWorkerOutput<I>, PhaseASingleWorkerError>
where
    I: GlobalGfmIndexWord + Send + Sync,
    F: FnMut(PhaseAStreamingMultiWorkerEvent) -> Result<(), PhaseASingleWorkerError>,
{
    let pairing = InputPairing::from_input_kind(input_kind);
    let sam_output_config = SamOutputConfig::new(options.rna_strandness, options.omit_sec_seq)
        .with_sam_controls(options);
    let worker_trace = trace.clone();
    let thread_rids_mindist = runtime.thread_rids_mindist;
    let shared_runtime = RuntimeSeedScheduleStreamingShared::new_with_trace(
        runtime,
        retain_search_artifact_history,
        trace,
        options.seed_summary,
    )?;
    let worker_count = usize::try_from(options.threads)
        .expect("the validated HISAT2 thread count must fit in usize");
    let use_input_prefetch = worker_count > 1
        && worker_trace.is_none()
        && !retain_projection_history
        && !retain_search_artifact_history;
    let mut prepared_input = prepared_input;
    if use_input_prefetch && worker_count >= INPUT_READ_AHEAD_MIN_WORKERS {
        prepared_input.read_mate_files_ahead();
    }
    let source = Mutex::new(StreamingReadSource::new(
        options,
        prepared_input,
        retain_search_artifact_history,
    ));
    let output_queue =
        SharedOutputQueue::new_with_writer(output_reordering_enabled(options), 0, sam_output);
    let projections = projection_history_collector(retain_projection_history);
    let metrics = Mutex::new(reporting_metrics(pairing, options));
    let perf_metrics = Mutex::new(PerfMetricsAuthority::default());
    let periodic_metrics_renderer = Mutex::new(PerfMetricsRenderer::default());
    let (mut input_prefetch_sender, input_prefetch_queue) = if use_input_prefetch {
        let capacity = worker_count
            .checked_mul(INPUT_PREFETCH_PAIRS_PER_WORKER / INPUT_PREFETCH_BATCH_PAIRS)
            .expect("streaming input prefetch capacity overflow")
            .max(1);
        let (sender, receiver) = mpsc::sync_channel(capacity);
        (
            Some(sender),
            Some(InputPrefetchQueue::new(receiver, worker_count)),
        )
    } else {
        (None, None)
    };
    let input_prefetch_cancelled = AtomicBool::new(false);
    let thread_read_progress = if worker_count > 1 && options.use_temp_splice_site {
        let expected_mindist = 1_000_u64
            .checked_mul(u64::try_from(worker_count).expect("worker count must fit in u64"))
            .expect("thread read progress distance must fit in u64");
        assert_eq!(thread_rids_mindist, expected_mindist);
        Some(StreamingThreadReadProgress::new(
            worker_count,
            thread_rids_mindist,
        ))
    } else {
        None
    };
    let (event_tx, event_rx) = mpsc::channel();

    thread::scope(|scope| -> Result<(), PhaseASingleWorkerError> {
        let input_prefetch_handle = input_prefetch_sender.take().map(|sender| {
            let source = &source;
            let cancelled = &input_prefetch_cancelled;
            scope.spawn(move || run_streaming_input_prefetch(source, sender, cancelled))
        });
        let mut handles = Vec::with_capacity(worker_count);
        for worker_index in 0..worker_count {
            let thread_id = worker_index + 1;
            let sam_output_config = sam_output_config.clone();
            let event_tx = event_tx.clone();
            let shared_runtime = &shared_runtime;
            let source = &source;
            let input_history = if retain_search_artifact_history {
                StreamingInputHistory::Retained(source)
            } else {
                StreamingInputHistory::Disabled
            };
            let output_queue = &output_queue;
            let projections = projections.as_ref();
            let metrics = &metrics;
            let perf_metrics = &perf_metrics;
            let periodic_metrics_renderer = &periodic_metrics_renderer;
            let shared_metrics_output = shared_metrics_output.clone();
            let thread_read_progress = thread_read_progress.as_ref();
            let sam_output_config = sam_output_config.clone();
            let trace = worker_trace.as_ref();
            let input_prefetch_queue = input_prefetch_queue.as_ref();
            let input_prefetch_cancelled = &input_prefetch_cancelled;
            handles.push((
                thread_id,
                scope.spawn(move || {
                    let cancel_prefetch_on_exit =
                        CancelInputPrefetchOnDrop(input_prefetch_cancelled);
                    let mut prefetched = input_prefetch_queue.map(|queue| queue.worker(thread_id));
                    let before_input_error = || {
                        if let Some(queue) = input_prefetch_queue {
                            queue.wait_until_taken_pairs_started();
                        }
                    };
                    let result = match thread_read_progress {
                        Some(thread_read_progress) => {
                            let mut progress_slot = thread_read_progress.worker_slot(thread_id);
                            run_phase_a_streaming_worker_thread(
                                options,
                                shared_runtime.runtime(),
                                index,
                                no_unal,
                                sam_output_config.clone(),
                                pairing,
                                thread_id,
                                shared_runtime,
                                input_history,
                                output_queue,
                                projections,
                                metrics,
                                perf_metrics,
                                periodic_metrics_renderer,
                                shared_metrics_output.as_ref(),
                                trace,
                                &event_tx,
                                || match prefetched.as_mut() {
                                    Some(prefetched) => prefetched.next_pair(),
                                    None => next_streaming_physical_pair(source, trace),
                                },
                                move |occurrence_key| progress_slot.update_and_wait(occurrence_key),
                                before_input_error,
                            )
                        }
                        None => run_phase_a_streaming_worker_thread(
                            options,
                            shared_runtime.runtime(),
                            index,
                            no_unal,
                            sam_output_config.clone(),
                            pairing,
                            thread_id,
                            shared_runtime,
                            input_history,
                            output_queue,
                            projections,
                            metrics,
                            perf_metrics,
                            periodic_metrics_renderer,
                            shared_metrics_output.as_ref(),
                            trace,
                            &event_tx,
                            || match prefetched.as_mut() {
                                Some(prefetched) => prefetched.next_pair(),
                                None => next_streaming_physical_pair(source, trace),
                            },
                            |_| {},
                            before_input_error,
                        ),
                    };
                    drop(cancel_prefetch_on_exit);
                    if let Err(error) = result {
                        send_streaming_worker_event(
                            &event_tx,
                            PhaseAStreamingMultiWorkerEvent::WorkerError(error),
                        );
                    }
                }),
            ));
        }
        drop(event_tx);

        while let Ok(envelope) = event_rx.recv() {
            let result = handle_event(envelope.event);
            let _ = envelope.resume.send(());
            result?;
        }

        for (thread_id, handle) in handles {
            if handle.join().is_err() {
                return Err(PhaseASingleWorkerError::WorkerPanicked { thread_id });
            }
        }
        if input_prefetch_handle.is_some_and(|handle| handle.join().is_err()) {
            return Err(PhaseASingleWorkerError::WorkerPanicked { thread_id: 0 });
        }
        Ok(())
    })?;

    let output_queue = output_queue.into_writer_queue();

    let source = source
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (normalized, setups, aligned_count) = source.finish();
    let artifacts = shared_runtime.finish(&setups, aligned_count)?;
    let projections = projections
        .map(|projections| {
            projections
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        })
        .unwrap_or_default();
    let metrics = metrics
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let perf_metrics = perf_metrics
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok(PhaseAStreamingMultiWorkerOutput {
        normalized,
        setups,
        artifacts,
        projections,
        metrics,
        perf_metrics,
        output_queue,
    })
}

pub fn emit_normalized_read_current(trace: Option<&TraceWriter>, pair: &NormalizedPair) {
    let Some(trace) = trace.filter(|trace| trace.enabled()) else {
        return;
    };
    if NORMALIZED_READ_TRACE_EMITTED.fetch_add(1, Ordering::Relaxed) >= NORMALIZED_READ_TRACE_LIMIT
    {
        return;
    }
    let mate2 = pair.mate2.as_ref();
    trace.emit_bytes(
        "hisat2-align",
        "normalized_read",
        [
            ("paired", if mate2.is_some() { b"1" } else { b"0" }.to_vec()),
            ("rdid", pair.rdid.to_string().into_bytes()),
            ("endid", pair.endid.to_string().into_bytes()),
            ("mate1_name", pair.mate1.name.as_bytes().to_vec()),
            ("mate1_len", pair.mate1.len().to_string().into_bytes()),
            (
                "mate1_qual_len",
                pair.mate1.qual_len().to_string().into_bytes(),
            ),
            ("mate1_seq", pair.mate1.sequence.as_bytes().to_vec()),
            (
                "mate1_input_filter",
                pair.mate1.filter.to_string().into_bytes(),
            ),
            (
                "mate2_name",
                mate2
                    .map(|read| read.name.as_bytes().to_vec())
                    .unwrap_or_default(),
            ),
            (
                "mate2_len",
                mate2
                    .map(|read| read.len())
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_qual_len",
                mate2
                    .map(|read| read.qual_len())
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_seq",
                mate2
                    .map(|read| read.sequence.as_bytes().to_vec())
                    .unwrap_or_default(),
            ),
            (
                "mate2_input_filter",
                mate2
                    .map(|read| read.filter.to_string().into_bytes())
                    .unwrap_or_default(),
            ),
        ],
    );
}

pub fn emit_alignment_setup_current(trace: Option<&TraceWriter>, setup: &AlignmentSetup) {
    let Some(trace) = trace.filter(|trace| trace.enabled()) else {
        return;
    };
    if ALIGNMENT_SETUP_TRACE_EMITTED.fetch_add(1, Ordering::Relaxed) >= ALIGNMENT_SETUP_TRACE_LIMIT
    {
        return;
    }
    let mate2 = setup.mate2.as_ref();
    trace.emit_bytes(
        "hisat2-align",
        "alignment_setup",
        [
            ("paired", bool_field(setup.paired).as_bytes().to_vec()),
            ("rdid", setup.rdid.to_string().into_bytes()),
            ("mate1_name", setup.mate1.name.as_bytes().to_vec()),
            ("mate1_len", setup.mate1.len.to_string().into_bytes()),
            (
                "mate1_min_score",
                setup.mate1.min_score.to_string().into_bytes(),
            ),
            ("mate1_nceil", setup.mate1.nceil.to_string().into_bytes()),
            ("mate1_ns", setup.mate1.ns.to_string().into_bytes()),
            (
                "mate1_n_filter",
                bool_field(setup.mate1.n_filter).as_bytes().to_vec(),
            ),
            (
                "mate1_score_filter",
                bool_field(setup.mate1.score_filter).as_bytes().to_vec(),
            ),
            (
                "mate1_len_filter",
                bool_field(setup.mate1.len_filter).as_bytes().to_vec(),
            ),
            (
                "mate1_qc_filter",
                bool_field(setup.mate1.qc_filter).as_bytes().to_vec(),
            ),
            (
                "mate1_filter",
                bool_field(setup.mate1.filter).as_bytes().to_vec(),
            ),
            (
                "mate1_random_seed",
                setup.mate1.random_seed.to_string().into_bytes(),
            ),
            (
                "mate1_perfect_score",
                setup.mate1.perfect_score.to_string().into_bytes(),
            ),
            (
                "mate1_nofw",
                bool_field(setup.mate1.nofw).as_bytes().to_vec(),
            ),
            (
                "mate1_norc",
                bool_field(setup.mate1.norc).as_bytes().to_vec(),
            ),
            (
                "mate1_interval",
                setup.mate1.interval.to_string().into_bytes(),
            ),
            ("mate1_streak", setup.mate1.streak.to_string().into_bytes()),
            ("mate1_rounds", setup.mate1.rounds.to_string().into_bytes()),
            ("mate1_max_dp", setup.mate1.max_dp.to_string().into_bytes()),
            ("mate1_max_ug", setup.mate1.max_ug.to_string().into_bytes()),
            (
                "mate1_max_iter",
                setup.mate1.max_iter.to_string().into_bytes(),
            ),
            (
                "mate2_name",
                mate2
                    .map(|mate| mate.name.as_bytes().to_vec())
                    .unwrap_or_default(),
            ),
            (
                "mate2_len",
                mate2
                    .map(|mate| mate.len)
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_min_score",
                mate2
                    .map(|mate| mate.min_score)
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_nceil",
                mate2
                    .map(|mate| mate.nceil)
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_ns",
                mate2
                    .map(|mate| mate.ns)
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_qc_filter",
                mate2
                    .map(|mate| bool_field(mate.qc_filter).as_bytes().to_vec())
                    .unwrap_or_else(|| b"0".to_vec()),
            ),
            (
                "mate2_filter",
                mate2
                    .map(|mate| bool_field(mate.filter).as_bytes().to_vec())
                    .unwrap_or_else(|| b"0".to_vec()),
            ),
            (
                "mate2_random_seed",
                mate2
                    .map(|mate| mate.random_seed)
                    .unwrap_or_default()
                    .to_string()
                    .into_bytes(),
            ),
            (
                "mate2_nofw",
                mate2
                    .map(|mate| bool_field(mate.nofw).as_bytes().to_vec())
                    .unwrap_or_else(|| b"0".to_vec()),
            ),
            (
                "mate2_norc",
                mate2
                    .map(|mate| bool_field(mate.norc).as_bytes().to_vec())
                    .unwrap_or_else(|| b"0".to_vec()),
            ),
            ("khits", setup.khits.to_string().into_bytes()),
            ("max_seeds", setup.max_seeds.to_string().into_bytes()),
            ("seed_mms", setup.seed_mms.to_string().into_bytes()),
            ("seed_len", setup.seed_len.to_string().into_bytes()),
            (
                "local_align",
                bool_field(setup.local_align).as_bytes().to_vec(),
            ),
            (
                "anchor_stop",
                bool_field(setup.anchor_stop).as_bytes().to_vec(),
            ),
            (
                "no_spliced_alignment",
                bool_field(setup.no_spliced_alignment).as_bytes().to_vec(),
            ),
        ],
    );
}

fn emit_seed_search_roots_current_read(trace: Option<&TraceWriter>, setup: &AlignmentSetup) {
    let Some(trace) = trace else {
        return;
    };
    for root in build_seed_search_roots(std::slice::from_ref(setup)) {
        if SEED_SEARCH_ROOTS_TRACE_EMITTED.fetch_add(1, Ordering::Relaxed)
            >= SEED_SEARCH_ROOTS_TRACE_LIMIT
        {
            break;
        }
        trace.emit_bytes(
            "hisat2-align",
            "seed_search_roots",
            [
                ("paired", bool_field(root.paired).as_bytes().to_vec()),
                ("rdid", root.rdid.to_string().into_bytes()),
                ("mate", root.mate.to_string().into_bytes()),
                ("read_name", root.read_name.as_bytes().to_vec()),
                ("read_len", root.read_len.to_string().into_bytes()),
                ("seed_len", root.seed_len.to_string().into_bytes()),
                (
                    "effective_seed_len",
                    root.effective_seed_len.to_string().into_bytes(),
                ),
                ("interval", root.interval.to_string().into_bytes()),
                ("landing", root.landing.to_string().into_bytes()),
                ("nofw", bool_field(root.nofw).as_bytes().to_vec()),
                ("norc", bool_field(root.norc).as_bytes().to_vec()),
                ("root_count", root.root_count.to_string().into_bytes()),
                (
                    "first_root_offset",
                    root.first_root_offset.to_string().into_bytes(),
                ),
                (
                    "first_root_ltr",
                    bool_field(root.first_root_ltr).as_bytes().to_vec(),
                ),
                (
                    "first_root_fw",
                    bool_field(root.first_root_fw).as_bytes().to_vec(),
                ),
                (
                    "last_root_offset",
                    root.last_root_offset.to_string().into_bytes(),
                ),
                (
                    "last_root_ltr",
                    bool_field(root.last_root_ltr).as_bytes().to_vec(),
                ),
                (
                    "last_root_fw",
                    bool_field(root.last_root_fw).as_bytes().to_vec(),
                ),
            ],
        );
    }
}

fn emit_selected_sam_projection_result_for_event(
    trace: Option<&TraceWriter>,
    projections: &[SelectedSamProjectionResult],
    event_id: crate::setup::RuntimeReportEventId,
) {
    let Some(trace) = trace else {
        return;
    };
    if SELECTED_SAM_PROJECTION_TRACE_EMITTED.fetch_add(1, Ordering::Relaxed)
        >= SELECTED_SAM_PROJECTION_TRACE_LIMIT
    {
        return;
    }
    let Some(result) = projections
        .iter()
        .find(|projection| projection.runtime_event_id == Some(event_id))
    else {
        return;
    };
    trace.emit_bytes(
        "hisat2-align",
        "selected_sam_projection_result",
        [
            ("rdid", result.rdid.to_string().into_bytes()),
            ("mate", result.mate.to_string().into_bytes()),
            ("read_name", result.read_name.as_bytes().to_vec()),
            ("qname", result.qname.clone()),
            ("paired", bool_field(result.paired).as_bytes().to_vec()),
            ("primary", bool_field(result.primary).as_bytes().to_vec()),
            ("fw", bool_field(result.fw).as_bytes().to_vec()),
            ("flag", result.flag.to_string().into_bytes()),
            ("ref_id", result.ref_id.to_string().into_bytes()),
            ("rname", result.rname.as_bytes().to_vec()),
            ("ref_off", result.ref_off.to_string().into_bytes()),
            ("pos", result.pos.to_string().into_bytes()),
            ("mapq", result.mapq.to_string().into_bytes()),
            ("cigar", result.cigar.as_bytes().to_vec()),
            ("rnext", result.rnext.as_bytes().to_vec()),
            ("pnext", result.pnext.to_string().into_bytes()),
            ("tlen", result.tlen.to_string().into_bytes()),
            ("seq", result.seq.as_bytes().to_vec()),
            ("qual", result.qual.as_bytes().to_vec()),
            ("as_score", result.as_score.to_string().into_bytes()),
            ("xn", result.xn.to_string().into_bytes()),
            ("xm", result.xm.to_string().into_bytes()),
            ("xo", result.xo.to_string().into_bytes()),
            ("xg", result.xg.to_string().into_bytes()),
            ("nm", result.nm.to_string().into_bytes()),
            ("md", result.md.as_bytes().to_vec()),
            ("yt", result.yt.as_bytes().to_vec()),
            ("nh", result.nh.to_string().into_bytes()),
            ("zs_valid", bool_field(result.zs_valid).as_bytes().to_vec()),
            ("zs_score", result.zs_score.to_string().into_bytes()),
            ("xs_a", result.xs_a.as_bytes().to_vec()),
            ("num_alns1", result.num_alns1.to_string().into_bytes()),
            ("num_alns2", result.num_alns2.to_string().into_bytes()),
            (
                "num_alns_paired",
                result.num_alns_paired.to_string().into_bytes(),
            ),
            ("filter_result", b"sam_projected".to_vec()),
        ],
    );
}

fn send_streaming_worker_event(
    event_tx: &mpsc::Sender<PhaseAStreamingMultiWorkerEventEnvelope>,
    event: PhaseAStreamingMultiWorkerEvent,
) {
    let (resume, wait_for_resume) = mpsc::sync_channel(0);
    if event_tx
        .send(PhaseAStreamingMultiWorkerEventEnvelope { event, resume })
        .is_ok()
    {
        let _ = wait_for_resume.recv();
    }
}

fn merge_thread_reporting_metrics(
    thread_metrics: &mut SamReportingMetrics,
    metrics: &Mutex<SamReportingMetrics>,
) -> crate::sam::PerfReportingCounts {
    let local = thread_metrics.take_reset();
    let reporting = local.perf_reporting_counts();
    lock_unpoisoned(metrics).merge_from(&local);
    reporting
}

#[allow(clippy::too_many_arguments)]
fn merge_and_render_per_read_metrics(
    thread_metrics: &mut SamReportingMetrics,
    worker_metrics: PerfMetricsWorkerLocal,
    metrics: &Mutex<SamReportingMetrics>,
    metrics_enabled: bool,
    metrics_clock: &mut ProcessPerfMetricsClock,
    renderer: &mut PerfMetricsRenderer,
    shared_output: Option<&Arc<SharedMetricsOutFileBuf>>,
    metrics_stderr: bool,
    event_tx: &mpsc::Sender<PhaseAStreamingMultiWorkerEventEnvelope>,
    read_name: &[u8],
) -> Result<(), PhaseASingleWorkerError> {
    let reporting = merge_thread_reporting_metrics(thread_metrics, metrics);
    if !metrics_enabled {
        return Ok(());
    }
    let mut per_read_metrics = PerfMetricsAuthority::default();
    per_read_metrics.merge_worker_local_with_reporting(worker_metrics, reporting);
    let row =
        PerfMetricsRow::total_from_authority_at(&mut per_read_metrics, metrics_clock.unix_time());
    let rendered = if let Some(output) = shared_output {
        renderer.write_shared_with_read_name_bytes(output, &row, read_name)?
    } else {
        renderer.render_with_read_name_bytes(&row, read_name)
    };
    if metrics_stderr {
        send_streaming_worker_event(
            event_tx,
            PhaseAStreamingMultiWorkerEvent::PerfMetrics(rendered),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_phase_a_streaming_worker_thread<'a, I, N, P, E>(
    options: &ParsedAlignOptions,
    runtime: &AlignmentRuntime<'a, I>,
    index: &'a IndexInfo<I>,
    no_unal: bool,
    sam_output_config: SamOutputConfig,
    pairing: InputPairing,
    thread_id: usize,
    shared_runtime: &RuntimeSeedScheduleStreamingShared<'a, I>,
    input_history: StreamingInputHistory<'_>,
    output_queue: &SharedOutputQueue,
    projections: Option<&Mutex<Vec<SelectedSamProjectionResult>>>,
    metrics: &Mutex<SamReportingMetrics>,
    perf_metrics: &Mutex<PerfMetricsAuthority>,
    periodic_metrics_renderer: &Mutex<PerfMetricsRenderer>,
    shared_metrics_output: Option<&Arc<SharedMetricsOutFileBuf>>,
    trace: Option<&TraceWriter>,
    event_tx: &mpsc::Sender<PhaseAStreamingMultiWorkerEventEnvelope>,
    mut next_read: N,
    mut update_progress: P,
    before_input_error: E,
) -> Result<(), PhaseASingleWorkerError>
where
    I: GlobalGfmIndexWord + Send + Sync,
    N: FnMut() -> Result<Option<NormalizedPair>, InputError>,
    P: FnMut(OccurrenceKey),
    E: FnOnce(),
{
    let aligner_profile = std::env::var_os("HISAT2_RS_ALIGNER_PROFILE").is_some();
    let reorder = output_reordering_enabled(options);
    let mut profile_pairs = 0u64;
    let mut profile_input_ns = 0u128;
    let mut profile_prepare_ns = 0u128;
    let mut profile_setup_ns = 0u128;
    let mut profile_pending_ns = 0u128;
    let mut profile_finish_ns = 0u128;
    let mut profile_projection_ns = 0u128;
    let mut profile_render_ns = 0u128;
    let mut profile_commit_ns = 0u128;
    let mut worker = shared_runtime.thread_worker_with_id(thread_id);
    let mut projection_stack_workspace = SamProjectionStackWorkspace::default();
    let mut thread_metrics = reporting_metrics(pairing, options);
    let mut read_seed_source =
        CxxReadSeedSource::from_system_time(options.random_seed, options.non_deterministic);
    let metrics_enabled = options
        .metrics_file
        .as_deref()
        .is_some_and(|path| !path.is_empty())
        || options.metrics_stderr;
    let mut metrics_clock = ProcessPerfMetricsClock::from_env();
    let mut periodic_gate =
        PeriodicMetricsGate::new(options.metrics_interval, metrics_clock.unix_time());
    let _random_seed_time = metrics_clock.unix_time();
    let mut per_read_renderer = PerfMetricsRenderer::default();
    loop {
        let profile_started = aligner_profile.then(Instant::now);
        let pair = {
            match next_read() {
                Ok(Some(pair)) => pair,
                Ok(None) => break,
                Err(error) => {
                    // Retire this worker's read progress first: a worker still
                    // starting the pairs it holds may be waiting for it.
                    drop(update_progress);
                    before_input_error();
                    send_streaming_worker_event(
                        event_tx,
                        PhaseAStreamingMultiWorkerEvent::InputError(error),
                    );
                    return Ok(());
                }
            }
        };
        if let Some(started) = profile_started {
            profile_input_ns += started.elapsed().as_nanos();
        }
        let profile_started = aligner_profile.then(Instant::now);
        worker.prepare_read_seed_owners(&pair, &read_seed_source);
        update_progress(pair.occurrence_key);
        let (read_seeds, sample_selected) =
            worker.override_read_seeds_and_sample(&mut read_seed_source, options.sample_fraction);
        if options
            .q_upto()
            .is_some_and(|q_upto| pair.rdid as u64 >= q_upto)
        {
            break;
        }
        // Source-local read IDs drive skip/upto and seeding. Only occurrence
        // keys advance across all sources, including through the prefetch FIFO.
        let occurrence_key = pair.occurrence_key;
        let rdid = pair.rdid;
        let output_ordinal = if reorder {
            usize::try_from(occurrence_key.0).expect("output occurrence key must fit in usize")
        } else {
            0
        };
        if rdid < options.pattern_source.skip as usize || !sample_selected {
            if options.metrics_per_read {
                merge_and_render_per_read_metrics(
                    &mut thread_metrics,
                    worker.take_perf_metrics(),
                    metrics,
                    metrics_enabled,
                    &mut metrics_clock,
                    &mut per_read_renderer,
                    shared_metrics_output,
                    options.metrics_stderr,
                    event_tx,
                    pair.mate1.name.as_bytes(),
                )?;
            }
            // Complete skipped positions so later occurrences can be flushed.
            if reorder {
                SharedOutputQueueMark::new(output_queue, output_ordinal, thread_id).finish();
            }
            continue;
        }
        if let Some(started) = profile_started {
            profile_prepare_ns += started.elapsed().as_nanos();
        }
        profile_pairs += 1;
        if metrics_enabled
            && !options.metrics_per_read
            && let Some(should_report) =
                periodic_gate.before_read(thread_id, || metrics_clock.unix_time())
        {
            let reporting = merge_thread_reporting_metrics(&mut thread_metrics, metrics);
            lock_unpoisoned(perf_metrics)
                .merge_worker_local_with_reporting(worker.take_perf_metrics(), reporting);
            if should_report {
                let row = {
                    let mut authority = lock_unpoisoned(perf_metrics);
                    PerfMetricsRow::incremental_from_authority_at(
                        &mut authority,
                        metrics_clock.unix_time(),
                    )
                };
                let rendered = lock_unpoisoned(periodic_metrics_renderer)
                    .render(&row, None)
                    .into_bytes();
                send_streaming_worker_event(
                    event_tx,
                    PhaseAStreamingMultiWorkerEvent::PerfMetrics(rendered),
                );
            }
        }
        input_history.retain_pair(&pair);
        let profile_started = aligner_profile.then(Instant::now);
        let setup = build_runtime_alignment_setup_for_pair_with_paired_end_policy_and_repeat(
            options,
            index,
            &pair,
            read_seeds,
            options.paired_end_policy(),
            options.repeat,
        );
        if let Some(started) = profile_started {
            profile_setup_ns += started.elapsed().as_nanos();
        }
        emit_alignment_setup_current(trace, &setup);
        input_history.install_setup(occurrence_key, &setup);
        let normalized = NormalizedInput {
            read_format: options.read_format,
            pairs: vec![pair],
        };
        let setups = vec![setup];
        emit_seed_search_roots_current_read(trace, &setups[0]);
        let per_read_metrics_start = sam_output_config
            .read_times()
            .then(|| (Instant::now(), worker.perf_metrics_snapshot()));
        let profile_started = aligner_profile.then(Instant::now);
        let pending = worker.next_pending_prepared_read(&normalized, &setups, occurrence_key)?;
        if let Some(started) = profile_started {
            profile_pending_ns += started.elapsed().as_nanos();
        }
        let mut mark = SharedOutputQueueMark::new(output_queue, output_ordinal, thread_id);
        let profile_started = aligner_profile.then(Instant::now);
        let mut finished = worker.finish_pending_read(&normalized, &setups, pending)?;
        if let Some(started) = profile_started {
            profile_finish_ns += started.elapsed().as_nanos();
        }
        let profile_started = aligner_profile.then(Instant::now);
        let read_projections =
            build_selected_sam_projection_results_from_runtime_finished_read_and_worker_reads_and_workspace(
                &runtime,
                &normalized,
                &setups,
                &finished,
                worker.active_read_views(),
                &mut projection_stack_workspace,
            )?;
        if let Some(started) = profile_started {
            profile_projection_ns += started.elapsed().as_nanos();
        }
        let pair = normalized_pair_by_occurrence_key(&normalized, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingPair { rdid })?;
        let setup = alignment_setup_by_occurrence_key(&setups, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingSetup { rdid })?;
        let reporting_report = finished.reporting_report().ok_or(
            AlignmentRuntimeError::RuntimeFinishSelectionInvariant {
                rdid,
                reason: "runtime finished read has no authoritative reporting report",
            },
        )?;
        let mut render_metrics = reporting_metrics(pairing, options);
        let mut event_commit_error = None;
        let per_read_sam_output_config = per_read_metrics_start.map(|(started_at, perf_before)| {
            sam_output_config.clone().with_per_read_metrics(
                crate::metrics::PerReadMetrics::from_worker_delta(
                    started_at,
                    &perf_before,
                    &worker.perf_metrics_snapshot(),
                ),
            )
        });
        let output_config = per_read_sam_output_config
            .as_ref()
            .unwrap_or(&sam_output_config);
        let profile_started = aligner_profile.then(Instant::now);
        render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy(
            mark.record_group(),
            pair,
            Some(setup),
            reporting_report,
            &read_projections,
            no_unal,
            runtime.sam_trunc_qname,
            output_config,
            &mut render_metrics,
            |event_id| {
                if !options.seed_summary {
                    emit_selected_sam_projection_result_for_event(
                        trace,
                        &read_projections,
                        event_id,
                    );
                }
                if event_commit_error.is_none()
                    && let Err(error) = worker.commit_selected_event(&mut finished, event_id)
                {
                    event_commit_error = Some(error);
                }
            },
        )?;
        if let Some(started) = profile_started {
            profile_render_ns += started.elapsed().as_nanos();
        }
        if let Some(error) = event_commit_error {
            return Err(error.into());
        }
        if options.seed_summary {
            mark.record_group().clear();
            render_empty_seed_summary_record_group(mark.record_group(), pair);
        }
        mark.finish();
        thread_metrics.record_runtime_finish(pair, reporting_report)?;
        let profile_started = aligner_profile.then(Instant::now);
        worker.commit_finished_read_after_event_commits(finished, setup)?;
        if let Some(started) = profile_started {
            profile_commit_ns += started.elapsed().as_nanos();
        }
        if let Some(projections) = projections {
            lock_unpoisoned(projections).extend(read_projections);
        }
        if options.metrics_per_read {
            merge_and_render_per_read_metrics(
                &mut thread_metrics,
                worker.take_perf_metrics(),
                metrics,
                metrics_enabled,
                &mut metrics_clock,
                &mut per_read_renderer,
                shared_metrics_output,
                options.metrics_stderr,
                event_tx,
                pair.mate1.name.as_bytes(),
            )?;
        }
    }
    drop(update_progress);

    if aligner_profile {
        let update = take_runtime_aligner_update_profile();
        eprintln!(
            "aligner_profile\tthread={thread_id}\tpairs={profile_pairs}\tinput_ns={profile_input_ns}\tprepare_ns={profile_prepare_ns}\tsetup_ns={profile_setup_ns}\tpending_ns={profile_pending_ns}\tfinish_ns={profile_finish_ns}\tprojection_ns={profile_projection_ns}\trender_ns={profile_render_ns}\tcommit_ns={profile_commit_ns}\tupdate_calls={}\tupdate_roots={}\tupdate_total_ns={}\tupdate_build_roots_ns={}\tupdate_anchor_batch_ns={}\tupdate_root_extend_ns={}\tupdate_search_ns={}\tupdate_exact_ns={}\tupdate_exact_root_recur_ns={}\tupdate_exact_worker_ns={}\tupdate_exact_worker_recur_ns={}",
            update.calls,
            update.roots,
            update.total_ns,
            update.build_roots_ns,
            update.anchor_batch_ns,
            update.root_extend_ns,
            update.search_ns,
            update.exact_ns,
            update.exact_root_recur_ns,
            update.exact_worker_ns,
            update.exact_worker_recur_ns,
        );
    }

    let reporting = merge_thread_reporting_metrics(&mut thread_metrics, metrics);
    let worker_perf_metrics = worker.take_perf_metrics();
    worker.finish()?;
    lock_unpoisoned(perf_metrics).merge_worker_local_with_reporting(worker_perf_metrics, reporting);
    Ok(())
}

#[derive(Debug)]
struct SharedReadSource {
    next_ordinal: Mutex<usize>,
    occurrence_keys: Box<[OccurrenceKey]>,
}

impl SharedReadSource {
    fn new(occurrence_keys: impl IntoIterator<Item = OccurrenceKey>) -> Self {
        Self {
            next_ordinal: Mutex::new(0),
            occurrence_keys: occurrence_keys.into_iter().collect(),
        }
    }

    fn next(&self) -> Option<(usize, OccurrenceKey)> {
        let mut next_ordinal = lock_unpoisoned(&self.next_ordinal);
        let ordinal = *next_ordinal;
        let occurrence_key = self.occurrence_keys.get(ordinal).copied()?;
        *next_ordinal += 1;
        Some((ordinal, occurrence_key))
    }
}

struct ParallelPhaseACollector<I: GlobalGfmIndexWord> {
    schedule: RuntimeSeedScheduleCollector<I>,
    projections: Vec<SelectedSamProjectionResult>,
}

fn run_phase_a_multi_worker<'a, I>(
    options: &AlignOptions,
    runtime: &'a AlignmentRuntime<'a, I>,
    normalized: &'a NormalizedInput,
    setups: &'a [AlignmentSetup],
    no_unal: bool,
    pairing: InputPairing,
    sam_output_config: SamOutputConfig,
) -> Result<PhaseASingleWorkerOutput<I>, PhaseASingleWorkerError>
where
    I: GlobalGfmIndexWord + Send + Sync,
{
    let shared = RuntimeSeedScheduleShared::new(runtime, normalized, setups)?;
    let source = SharedReadSource::new(setups.iter().map(|setup| setup.occurrence_key));
    let output_queue = SharedOutputQueue::new(output_reordering_enabled(options), 0);
    let collector = Mutex::new(ParallelPhaseACollector {
        schedule: shared.collector(),
        projections: Vec::new(),
    });
    let metrics = Mutex::new(reporting_metrics(pairing, options));
    let perf_metrics = Mutex::new(PerfMetricsAuthority::default());
    let worker_count = usize::try_from(options.threads)
        .expect("the validated HISAT2 thread count must fit in usize");

    let first_error = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for worker_index in 0..worker_count {
            let thread_id = worker_index + 1;
            let sam_output_config = sam_output_config.clone();
            let shared = &shared;
            let source = &source;
            let output_queue = &output_queue;
            let collector = &collector;
            let metrics = &metrics;
            let perf_metrics = &perf_metrics;
            let sam_output_config = sam_output_config.clone();
            handles.push((
                thread_id,
                scope.spawn(move || {
                    run_phase_a_worker_thread(
                        options,
                        shared.runtime(),
                        normalized,
                        setups,
                        no_unal,
                        sam_output_config.clone(),
                        pairing,
                        thread_id,
                        shared,
                        source,
                        output_queue,
                        collector,
                        metrics,
                        perf_metrics,
                    )
                }),
            ));
        }

        let mut first_error = None;
        for (thread_id, handle) in handles {
            let result = match handle.join() {
                Ok(result) => result,
                Err(_) => Err(PhaseASingleWorkerError::WorkerPanicked { thread_id }),
            };
            if first_error.is_none()
                && let Err(error) = result
            {
                first_error = Some(error);
            }
        }
        first_error
    });
    if let Some(error) = first_error {
        return Err(error);
    }

    let collector = collector
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let artifacts = collector.schedule.finish(setups, setups.len())?;
    let metrics = metrics
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let perf_metrics = perf_metrics
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok(PhaseASingleWorkerOutput {
        artifacts,
        projections: collector.projections,
        metrics,
        perf_metrics,
        output_queue: output_queue.into_inner(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_phase_a_worker_thread<'a, I>(
    options: &AlignOptions,
    runtime: &AlignmentRuntime<'a, I>,
    normalized: &'a NormalizedInput,
    setups: &'a [AlignmentSetup],
    no_unal: bool,
    sam_output_config: SamOutputConfig,
    pairing: InputPairing,
    thread_id: usize,
    shared: &RuntimeSeedScheduleShared<'a, I>,
    source: &SharedReadSource,
    output_queue: &SharedOutputQueue,
    collector: &Mutex<ParallelPhaseACollector<I>>,
    metrics: &Mutex<SamReportingMetrics>,
    perf_metrics: &Mutex<PerfMetricsAuthority>,
) -> Result<(), PhaseASingleWorkerError>
where
    I: GlobalGfmIndexWord + Send + Sync,
{
    let mut worker = shared.thread_worker();
    let mut projection_stack_workspace = SamProjectionStackWorkspace::default();
    let mut thread_metrics = reporting_metrics(pairing, options);
    let metrics_enabled = options
        .metrics_file
        .as_deref()
        .is_some_and(|path| !path.is_empty())
        || options.metrics_stderr;
    let mut periodic_gate = PeriodicMetricsGate::new(options.metrics_interval, 0);

    while let Some((output_ordinal, occurrence_key)) = source.next() {
        if metrics_enabled
            && !options.metrics_per_read
            && periodic_gate.before_read(thread_id, || 0).is_some()
        {
            let reporting = merge_thread_reporting_metrics(&mut thread_metrics, metrics);
            lock_unpoisoned(perf_metrics)
                .merge_worker_local_with_reporting(worker.take_perf_metrics(), reporting);
        }
        let setup = alignment_setup_by_occurrence_key(setups, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingSetup { rdid: 0 })?;
        let rdid = setup.rdid;
        let per_read_metrics_start = sam_output_config
            .read_times()
            .then(|| (Instant::now(), worker.perf_metrics_snapshot()));
        let pending = worker.next_pending_read(occurrence_key)?;
        let mut mark = SharedOutputQueueMark::new(output_queue, output_ordinal, thread_id);
        let mut finished = worker.finish_pending_read(pending)?;
        let read_projections =
            build_selected_sam_projection_results_from_runtime_finished_read_and_worker_reads_and_workspace(
                runtime,
                normalized,
                setups,
                &finished,
                worker.active_read_views(),
                &mut projection_stack_workspace,
            )?;
        let pair = normalized_pair_by_occurrence_key(normalized, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingPair { rdid })?;
        let setup = alignment_setup_by_occurrence_key(setups, occurrence_key)
            .ok_or(AlignmentRuntimeError::MissingSetup { rdid })?;
        let reporting_report = finished.reporting_report().ok_or(
            AlignmentRuntimeError::RuntimeFinishSelectionInvariant {
                rdid,
                reason: "runtime finished read has no authoritative reporting report",
            },
        )?;
        let mut render_metrics = reporting_metrics(pairing, options);
        let mut event_commit_error = None;
        let per_read_sam_output_config = per_read_metrics_start.map(|(started_at, perf_before)| {
            sam_output_config.clone().with_per_read_metrics(
                crate::metrics::PerReadMetrics::from_worker_delta(
                    started_at,
                    &perf_before,
                    &worker.perf_metrics_snapshot(),
                ),
            )
        });
        let output_config = per_read_sam_output_config
            .as_ref()
            .unwrap_or(&sam_output_config);
        render_supported_sam_record_group_into_with_config_and_event_hook_and_qname_policy(
            mark.record_group(),
            pair,
            Some(setup),
            reporting_report,
            &read_projections,
            no_unal,
            runtime.sam_trunc_qname,
            output_config,
            &mut render_metrics,
            |event_id| {
                if event_commit_error.is_none() {
                    let result = worker.commit_selected_event(
                        &mut lock_unpoisoned(collector).schedule,
                        &mut finished,
                        event_id,
                    );
                    if let Err(error) = result {
                        event_commit_error = Some(error);
                    }
                }
            },
        )?;
        if let Some(error) = event_commit_error {
            return Err(error.into());
        }
        mark.finish();
        thread_metrics.record_runtime_finish(pair, reporting_report)?;
        {
            let mut collector = lock_unpoisoned(collector);
            worker.commit_finished_read_after_event_commits(
                &mut collector.schedule,
                finished,
                setup,
            )?;
            collector.projections.extend(read_projections);
        }
        if options.metrics_per_read {
            let _ = merge_thread_reporting_metrics(&mut thread_metrics, metrics);
            let _ = worker.take_perf_metrics();
        }
    }

    let reporting = merge_thread_reporting_metrics(&mut thread_metrics, metrics);
    let worker_perf_metrics = worker.take_perf_metrics();
    worker.finish()?;
    lock_unpoisoned(perf_metrics).merge_worker_local_with_reporting(worker_perf_metrics, reporting);
    Ok(())
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn projection_history_collector(
    retain_projection_history: bool,
) -> Option<Mutex<Vec<SelectedSamProjectionResult>>> {
    retain_projection_history.then(|| Mutex::new(Vec::new()))
}

fn reporting_metrics(_pairing: InputPairing, options: &AlignOptions) -> SamReportingMetrics {
    SamReportingMetrics::paired(options)
}

fn multi_worker_phase_a_enabled(options: &AlignOptions) -> bool {
    options.threads > 1
        && !options.use_temp_splice_site
        && options
            .novel_splice_site_outfile
            .as_deref()
            .filter(|path| !path.is_empty())
            .is_none()
}

fn input_pairing(normalized: &NormalizedInput) -> InputPairing {
    let has_paired = normalized.pairs.iter().any(|pair| pair.mate2.is_some());
    let has_unpaired = normalized.pairs.iter().any(|pair| pair.mate2.is_none());
    match (has_paired, has_unpaired) {
        (true, true) => InputPairing::Mixed,
        (true, false) => InputPairing::Paired,
        (false, true) | (false, false) => InputPairing::Unpaired,
    }
}

fn output_reordering_enabled(options: &AlignOptions) -> bool {
    options.reorder && options.threads > 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::ReadFormat;
    use crate::hisat2_scoring::Hisat2CliScoring;
    use crate::input::{
        NormalizedPair, NormalizedRead, OccurrenceKey, PatternSourceId, PreparedInput,
    };
    use crate::pe::PairedEndPolicy;
    use crate::setup::MateSetup;
    use crate::transcriptome_policy::TranscriptomePolicy;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn read(name: &str, mate: u8) -> NormalizedRead {
        NormalizedRead {
            name: name.into(),
            sequence: "ACGT".to_string(),
            qualities: "IIII".into(),
            source: PathBuf::from("reads.fq"),
            mate,
            filter: '1',
        }
    }

    fn pair(rdid: usize, paired: bool) -> NormalizedPair {
        NormalizedPair {
            occurrence_key: OccurrenceKey(rdid as u64),
            source_id: PatternSourceId(0),
            rdid,
            endid: rdid,
            mate1: read(&format!("read-{rdid}"), 1),
            mate2: paired.then(|| read(&format!("read-{rdid}"), 2)),
        }
    }

    fn normalized(layouts: &[bool]) -> NormalizedInput {
        NormalizedInput {
            read_format: ReadFormat::Fastq,
            pairs: layouts
                .iter()
                .enumerate()
                .map(|(rdid, paired)| pair(rdid, *paired))
                .collect(),
        }
    }

    fn alignment_setup(pair: &NormalizedPair) -> AlignmentSetup {
        AlignmentSetup {
            paired: false,
            occurrence_key: pair.occurrence_key,
            rdid: pair.rdid,
            mate1: MateSetup {
                name: pair.mate1.name.clone(),
                len: pair.mate1.sequence.len(),
                min_score: 0,
                nceil: pair.mate1.sequence.len(),
                ns: 0,
                n_filter: true,
                score_filter: true,
                len_filter: true,
                qc_filter: true,
                filter: true,
                random_seed: 0,
                show_rand_seed: false,
                perfect_score: 0,
                nofw: false,
                norc: false,
                interval: 1,
                streak: 0,
                rounds: 0,
                max_dp: 0,
                max_ug: 0,
                max_iter: 0,
            },
            mate2: None,
            report_secondary: false,
            sort_by_score: true,
            report_repeat: false,
            report_discordant: true,
            report_mixed: true,
            all_hits: false,
            khits: 1,
            max_seeds: 1,
            seed_mms: 0,
            seed_len: 4,
            local_align: false,
            bowtie2_dp: 0,
            scoring: Hisat2CliScoring::default(),
            transcriptome_policy: TranscriptomePolicy::default(),
            anchor_stop: true,
            mapq_version: 2,
            no_spliced_alignment: false,
            min_intron_len: 0,
            max_intron_len: 0,
            paired_end_policy: PairedEndPolicy::default(),
        }
    }

    fn write_temp_fastq(contents: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock must be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "hisat2-worker-progress-{}-{nonce}.fq",
            std::process::id()
        ));
        fs::write(&path, contents).expect("temporary FASTQ must be writable");
        path
    }

    #[test]
    fn input_pairing_accepts_uniform_and_empty_inputs() {
        assert_eq!(
            input_pairing(&normalized(&[false, false])),
            InputPairing::Unpaired
        );
        assert_eq!(
            input_pairing(&normalized(&[true, true])),
            InputPairing::Paired
        );
        assert_eq!(input_pairing(&normalized(&[])), InputPairing::Unpaired);
    }

    #[test]
    fn streaming_worker_classifies_mates12_as_paired_input() {
        for option in ["--12", "--tab5", "--tab6"] {
            let options =
                crate::cli::parse_align_args(["hisat2-rs", "-x", "index", option, "pairs.tab"])
                    .unwrap();

            assert_eq!(
                InputPairing::from_input_kind(options.input_kind()),
                InputPairing::Paired,
                "option: {option}"
            );
        }
    }

    #[test]
    fn input_pairing_accepts_mixed_inputs() {
        assert_eq!(
            input_pairing(&normalized(&[true, false])),
            InputPairing::Mixed
        );
    }

    #[test]
    fn reorder_requires_multiple_threads() {
        let single = crate::cli::parse_align_args([
            "hisat2-rs",
            "--reorder",
            "-p",
            "1",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();
        let multiple = crate::cli::parse_align_args([
            "hisat2-rs",
            "--reorder",
            "-p",
            "2",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert!(!output_reordering_enabled(&single.align));
        assert!(output_reordering_enabled(&multiple.align));
    }

    #[test]
    fn projection_history_mutex_exists_only_when_history_is_retained() {
        assert!(projection_history_collector(false).is_none());
        assert!(
            projection_history_collector(true)
                .unwrap()
                .into_inner()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn shared_read_source_assigns_each_read_once_to_concurrently_live_workers() {
        const WORKERS: usize = 16;
        const READS: usize = 128;
        let keys = (0..READS)
            .map(|index| OccurrenceKey((index as u64 + 1) * 2))
            .collect::<Vec<_>>();
        let source = SharedReadSource::new(keys.iter().copied());
        let start = Barrier::new(WORKERS);
        let active = AtomicUsize::new(0);
        let max_active = AtomicUsize::new(0);
        let seen = Mutex::new(Vec::with_capacity(READS));

        thread::scope(|scope| {
            for _ in 0..WORKERS {
                let source = &source;
                let start = &start;
                let active = &active;
                let max_active = &max_active;
                let seen = &seen;
                scope.spawn(move || {
                    start.wait();
                    while let Some(read) = source.next() {
                        let live = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(live, Ordering::SeqCst);
                        thread::sleep(Duration::from_micros(50));
                        lock_unpoisoned(seen).push(read);
                        active.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });

        let mut seen = seen
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        seen.sort_unstable();
        assert_eq!(seen, keys.into_iter().enumerate().collect::<Vec<_>>());
        assert!(
            max_active.load(Ordering::SeqCst) > 1,
            "workers never held distinct assigned reads concurrently"
        );
    }

    #[test]
    fn skipped_and_qupto_lookahead_reads_update_streaming_progress() {
        let path = write_temp_fastq(
            "@read-0\nACGT\n+\nIIII\n@read-1\nACGT\n+\nIIII\n@read-2\nACGT\n+\nIIII\n",
        );
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-p".to_string(),
            "4".to_string(),
            "-s".to_string(),
            "1".to_string(),
            "-u".to_string(),
            "1".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            true,
        ));
        let mut observed = Vec::new();
        let mut update_progress = |rdid| observed.push(rdid);

        let skipped = next_streaming_read_with_progress(
            &source,
            options.pattern_source.skip as usize,
            options.q_upto(),
            None,
            &mut update_progress,
        )
        .unwrap();
        assert!(matches!(
            skipped,
            StreamingReadDisposition::Skipped(pair) if pair.rdid == 0
        ));

        let aligned = next_streaming_read_with_progress(
            &source,
            options.pattern_source.skip as usize,
            options.q_upto(),
            None,
            &mut update_progress,
        )
        .unwrap();
        assert!(matches!(
            aligned,
            StreamingReadDisposition::Align(StreamingReadWork {
                pair: NormalizedPair { rdid: 1, .. },
                ..
            })
        ));

        let lookahead = next_streaming_read_with_progress(
            &source,
            options.pattern_source.skip as usize,
            options.q_upto(),
            None,
            &mut update_progress,
        )
        .unwrap();
        assert!(matches!(
            lookahead,
            StreamingReadDisposition::DoneAfterLookahead(pair) if pair.rdid == 2
        ));

        let done = next_streaming_read_with_progress(
            &source,
            options.pattern_source.skip as usize,
            options.q_upto(),
            None,
            &mut update_progress,
        )
        .unwrap();
        assert!(matches!(done, StreamingReadDisposition::Done));
        drop(update_progress);
        assert_eq!(observed, [0, 1, 2]);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn streaming_progress_runs_after_the_pattern_source_lock_is_released() {
        let path = write_temp_fastq("@read-0\nACGT\n+\nIIII\n");
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-p".to_string(),
            "2".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            false,
        ));
        let mut progress_calls = 0;
        let mut update_progress = |rdid| {
            assert_eq!(rdid, 0);
            assert!(source.try_lock().is_ok());
            progress_calls += 1;
        };

        let read = next_streaming_read_with_progress(
            &source,
            options.pattern_source.skip as usize,
            options.q_upto(),
            None,
            &mut update_progress,
        )
        .unwrap();

        assert!(matches!(
            read,
            StreamingReadDisposition::Align(StreamingReadWork {
                pair: NormalizedPair { rdid: 0, .. },
            })
        ));
        assert_eq!(progress_calls, 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn blocked_worker_event_handler_does_not_hold_the_output_queue_mutex() {
        let queue = SharedOutputQueue::new(false, 0);
        let (event_tx, event_rx) = mpsc::channel();
        let (finish_tx, finish_rx) = mpsc::sync_channel(0);

        thread::scope(|scope| {
            scope.spawn(|| {
                send_streaming_worker_event(
                    &event_tx,
                    PhaseAStreamingMultiWorkerEvent::PerfMetrics(Vec::new()),
                );
            });
            let envelope = event_rx.recv().unwrap();

            let queue = &queue;
            scope.spawn(move || {
                let mut mark = SharedOutputQueueMark::new(queue, 0, 2);
                mark.record_group().extend_from_slice(b"read-0\n");
                mark.finish();
                finish_tx.send(()).unwrap();
            });

            finish_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("record-group finish must not wait for the event handler");
            envelope.resume.send(()).unwrap();
        });

        assert_eq!(queue.into_inner().output(), b"read-0\n");
    }

    #[test]
    fn production_streaming_source_counts_reads_without_retaining_input_history() {
        let path = write_temp_fastq("@read-0\nACGT\n+\nIIII\n");
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let mut source = StreamingReadSource::new(&options.align, prepared_input, false);
        let pair = source.next_physical_pair().unwrap().unwrap();

        source.retain_pair(&pair);

        assert!(source.normalized.pairs.is_empty());
        assert!(source.setups.is_empty());
        assert!(source.retained_index_by_occurrence_key.is_empty());
        let (normalized, setups, aligned_count) = source.finish();
        assert!(normalized.pairs.is_empty());
        assert!(setups.is_empty());
        assert_eq!(aligned_count, 1);
        fs::remove_file(path).unwrap();
    }

    fn numbered_fastq(read_count: usize) -> String {
        (0..read_count)
            .map(|read| format!("@read-{read}\nACGT\n+\nIIII\n"))
            .collect()
    }

    #[test]
    fn bounded_input_prefetch_preserves_physical_read_order_and_completion() {
        // Two full batches and a partial one.
        let read_count = 2 * INPUT_PREFETCH_BATCH_PAIRS + 6;
        let path = write_temp_fastq(&numbered_fastq(read_count));
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-p".to_string(),
            "4".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            false,
        ));
        let cancelled = AtomicBool::new(false);
        let (sender, receiver) = mpsc::sync_channel(2);

        let observed = thread::scope(|scope| {
            let producer =
                scope.spawn(|| run_streaming_input_prefetch(&source, sender, &cancelled));
            let queue = InputPrefetchQueue::new(receiver, 1);
            let mut prefetched = queue.worker(1);
            let mut observed = Vec::new();
            while let Some(pair) = prefetched.next_pair().unwrap() {
                observed.push(pair.rdid);
            }
            producer.join().unwrap();
            observed
        });

        assert_eq!(observed, (0..read_count).collect::<Vec<_>>());
        fs::remove_file(path).unwrap();
    }

    /// A queue holding three pairs and then an input error, as the producer
    /// leaves it for a malformed fourth record.
    fn prefetch_queue_ending_in_an_error(worker_count: usize) -> InputPrefetchQueue {
        let path = write_temp_fastq(&numbered_fastq(3));
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-p".to_string(),
            worker_count.to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let mut source = StreamingReadSource::new(&options.align, prepared_input, false);
        let pairs = (0..3)
            .map(|_| source.next_physical_pair().unwrap().unwrap())
            .collect();
        fs::remove_file(path).unwrap();
        let (sender, receiver) = mpsc::sync_channel(2);
        sender.send(Ok(pairs)).unwrap();
        sender.send(Err(InputError::NoValidReadFiles)).unwrap();
        InputPrefetchQueue::new(receiver, worker_count)
    }

    #[test]
    fn an_input_error_waits_until_pairs_taken_before_it_are_started() {
        let queue = prefetch_queue_ending_in_an_error(3);
        let mut holder = queue.worker(1);
        let mut reporter = queue.worker(2);
        // A worker that never took a batch holds nothing back.
        let _idle = queue.worker(3);
        assert_eq!(holder.next_pair().unwrap().unwrap().rdid, 0);
        assert!(matches!(
            reporter.next_pair(),
            Err(InputError::NoValidReadFiles)
        ));

        thread::scope(|scope| {
            // Moved in, so a failed assertion drops it and frees the waiter.
            let mut holder = holder;
            let (done_tx, done_rx) = mpsc::channel();
            let queue = &queue;
            scope.spawn(move || {
                queue.wait_until_taken_pairs_started();
                done_tx.send(()).unwrap();
            });
            let still_waiting = || done_rx.recv_timeout(Duration::from_millis(50)).is_err();
            assert!(
                still_waiting(),
                "two pairs taken before the error are unstarted"
            );
            assert_eq!(holder.next_pair().unwrap().unwrap().rdid, 1);
            assert!(
                still_waiting(),
                "one pair taken before the error is unstarted"
            );
            assert_eq!(holder.next_pair().unwrap().unwrap().rdid, 2);
            done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("the error waits no longer once every taken pair is started");
            assert!(holder.next_pair().unwrap().is_none());
        });
    }

    #[test]
    fn a_worker_that_stops_early_does_not_hold_back_an_input_error() {
        let queue = prefetch_queue_ending_in_an_error(2);
        let mut holder = queue.worker(1);
        let mut reporter = queue.worker(2);
        assert_eq!(holder.next_pair().unwrap().unwrap().rdid, 0);
        assert!(reporter.next_pair().is_err());
        // The worker stops (a read limit, a failure) with two pairs unstarted.
        drop(holder);
        queue.wait_until_taken_pairs_started();
    }

    #[test]
    fn bounded_input_prefetch_cancellation_releases_a_full_queue() {
        // More batches than the queue holds, so the producer is left waiting.
        let path = write_temp_fastq(&numbered_fastq(4 * INPUT_PREFETCH_BATCH_PAIRS));
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-p".to_string(),
            "4".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            false,
        ));
        let cancelled = AtomicBool::new(false);
        let (sender, receiver) = mpsc::sync_channel(1);

        thread::scope(|scope| {
            let (done_tx, done_rx) = mpsc::channel();
            let producer_source = &source;
            let producer_cancelled = &cancelled;
            let producer = scope.spawn(move || {
                run_streaming_input_prefetch(producer_source, sender, producer_cancelled);
                done_tx.send(()).unwrap();
            });
            let first = receiver.recv().unwrap().unwrap();
            assert_eq!(first[0].rdid, 0);
            let panic = std::panic::catch_unwind(|| {
                let _cancel_prefetch_on_exit = CancelInputPrefetchOnDrop(&cancelled);
                panic!("worker failed while input was prefetched");
            });
            let stopped = done_rx.recv_timeout(Duration::from_secs(2)).is_ok();
            // Disconnect even on failure so a broken cancellation guard cannot
            // leave the regression test itself waiting forever in scope.join.
            drop(receiver);
            producer.join().unwrap();
            assert!(panic.is_err());
            assert!(cancelled.load(Ordering::Acquire));
            assert!(stopped, "prefetch must stop before its receiver is dropped");
        });

        fs::remove_file(path).unwrap();
    }

    #[test]
    fn disabled_streaming_history_does_not_wait_for_the_source_mutex() {
        let path = write_temp_fastq("@read-0\nACGT\n+\nIIII\n");
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            false,
        ));
        let pair = pair(0, false);
        let setup = alignment_setup(&pair);
        let source_guard = source.lock().unwrap();
        let (done_tx, done_rx) = mpsc::sync_channel(0);

        let completed_without_source_lock = thread::scope(|scope| {
            scope.spawn(move || {
                let history = StreamingInputHistory::Disabled;
                history.retain_pair(&pair);
                history.install_setup(pair.occurrence_key, &setup);
                done_tx.send(()).unwrap();
            });
            let completed = done_rx.recv_timeout(Duration::from_secs(1)).is_ok();
            drop(source_guard);
            completed
        });

        assert!(
            completed_without_source_lock,
            "disabled production history must not acquire the source mutex"
        );
        let source_guard = source.lock().unwrap();
        assert_eq!(source_guard.aligned_count, 0);
        assert!(source_guard.normalized.pairs.is_empty());
        assert!(source_guard.setups.is_empty());
        drop(source_guard);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn retained_streaming_history_preserves_pair_and_setup_compatibility() {
        let path = write_temp_fastq("@read-0\nACGT\n+\nIIII\n");
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            path.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            true,
        ));
        let pair = pair(0, false);
        let setup = alignment_setup(&pair);
        let history = StreamingInputHistory::Retained(&source);

        history.retain_pair(&pair);
        history.install_setup(pair.occurrence_key, &setup);

        let source = source.into_inner().unwrap();
        let (normalized, setups, aligned_count) = source.finish();
        assert_eq!(normalized.pairs, vec![pair]);
        assert_eq!(setups, vec![setup]);
        assert_eq!(aligned_count, 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn terminal_input_error_is_published_before_source_mutex_is_released() {
        #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
        enum Outcome {
            Done,
            MissingInput,
        }

        let first = write_temp_fastq("@read-0\nACGT\n+\nIIII\n");
        let missing = first.with_file_name(format!(
            "{}-missing.fq",
            first
                .file_stem()
                .expect("temporary FASTQ must have a file stem")
                .to_string_lossy()
        ));
        assert!(!missing.exists());
        let options = crate::cli::parse_align_args(vec![
            "hisat2-rs".to_string(),
            "-p".to_string(),
            "4".to_string(),
            "-x".to_string(),
            "idx".to_string(),
            "-U".to_string(),
            format!("{},{}", first.to_string_lossy(), missing.to_string_lossy()),
        ])
        .unwrap();
        let prepared_input = PreparedInput::open(&options).unwrap();
        let source = Mutex::new(StreamingReadSource::new(
            &options.align,
            prepared_input,
            true,
        ));
        let mut no_progress = |_| {};
        let first_read =
            next_streaming_read_with_progress(&source, 0, None, None, &mut no_progress).unwrap();
        assert!(matches!(
            first_read,
            StreamingReadDisposition::Align(StreamingReadWork {
                pair: NormalizedPair { rdid: 0, .. },
                ..
            })
        ));

        let start = Barrier::new(3);
        let outcomes = Mutex::new(Vec::new());
        let progress_calls = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..2 {
                let source = &source;
                let start = &start;
                let outcomes = &outcomes;
                let progress_calls = &progress_calls;
                scope.spawn(move || {
                    start.wait();
                    let mut update_progress = |_| {
                        progress_calls.fetch_add(1, Ordering::Relaxed);
                    };
                    let outcome = match next_streaming_read_with_progress(
                        source,
                        0,
                        None,
                        None,
                        &mut update_progress,
                    ) {
                        Err(InputError::NoValidReadFiles) => Outcome::MissingInput,
                        Err(error) => panic!("unexpected terminal input error: {error}"),
                        Ok(StreamingReadDisposition::Done) => Outcome::Done,
                        Ok(_) => panic!("terminal source returned another physical read"),
                    };
                    lock_unpoisoned(outcomes).push(outcome);
                });
            }
            start.wait();
        });

        let mut outcomes = outcomes
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        outcomes.sort();
        assert_eq!(outcomes, [Outcome::Done, Outcome::MissingInput]);
        assert_eq!(progress_calls.load(Ordering::Relaxed), 0);
        fs::remove_file(first).unwrap();
    }

    #[test]
    fn streaming_progress_yields_until_slowest_slot_enters_mindist() {
        let progress = StreamingThreadReadProgress::new(2, 10);
        assert_eq!(
            progress
                .slots
                .iter()
                .map(|slot| slot.load(Ordering::Relaxed))
                .collect::<Vec<_>>(),
            [0, 0]
        );
        let yields = AtomicUsize::new(0);

        thread::scope(|scope| {
            let (waiting_tx, waiting_rx) = std::sync::mpsc::sync_channel(1);
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
            let progress = &progress;
            let yields = &yields;
            scope.spawn(move || {
                let mut notified = false;
                progress
                    .worker_slot(2)
                    .update_and_wait_with(OccurrenceKey(12), || {
                        yields.fetch_add(1, Ordering::Relaxed);
                        if !notified {
                            waiting_tx.send(()).unwrap();
                            notified = true;
                        }
                        thread::yield_now();
                    });
                done_tx.send(()).unwrap();
            });

            let observed_wait = waiting_rx.recv_timeout(Duration::from_secs(2));
            let mut slow_worker = progress.worker_slot(1);
            slow_worker.update_and_wait(OccurrenceKey(3));
            assert!(
                observed_wait.is_ok(),
                "fast worker did not enter the yield loop"
            );
            assert!(
                done_rx.recv_timeout(Duration::from_secs(2)).is_ok(),
                "fast worker did not leave the yield loop after progress advanced"
            );
        });

        assert!(yields.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn streaming_progress_keeps_advancing_across_a_source_local_reset() {
        let progress = StreamingThreadReadProgress::new(2, 10);
        let mut old_source_worker = progress.worker_slot(1);
        let mut next_source_worker = progress.worker_slot(2);
        old_source_worker.update_and_wait(OccurrenceKey(10));
        next_source_worker.update_and_wait(OccurrenceKey(11));

        let last = pair(12, false);
        let mut first = pair(0, false);
        first.source_id = PatternSourceId(1);
        first.occurrence_key = OccurrenceKey(13);
        // The later acquisition reaches the progress gate first.
        next_source_worker.update_and_wait_with(first.occurrence_key, || {
            panic!("the next source must continue in the same progress window");
        });
        old_source_worker.update_and_wait_with(last.occurrence_key, || {
            panic!("the next source must not pin the prior source's worker");
        });
        assert_eq!(old_source_worker.slot.load(Ordering::Relaxed), 11);
        assert_eq!(next_source_worker.slot.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn streaming_progress_releases_a_waiter_when_a_late_worker_sees_eof() {
        let progress = StreamingThreadReadProgress::new(2, 10);
        let mut active_worker = progress.worker_slot(1);
        active_worker.update_and_wait(OccurrenceKey(10));

        let mut waited = false;
        active_worker.update_and_wait_with(OccurrenceKey(11), || {
            assert!(!waited, "the retired worker still pins progress");
            waited = true;
            // The late worker's first receive returns EOF, so it never updates.
            drop(progress.worker_slot(2));
        });
        assert!(
            waited,
            "a worker that has not exited must still bound progress"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "occurrence keys must advance monotonically")]
    fn streaming_progress_rejects_per_thread_occurrence_regression() {
        let progress = StreamingThreadReadProgress::new(2, 100);
        let mut worker = progress.worker_slot(1);
        worker.update_and_wait(OccurrenceKey(10));
        worker.update_and_wait(OccurrenceKey(9));
    }

    #[test]
    fn multi_worker_boundary_requires_read_only_splice_site_state() {
        let enabled = crate::cli::parse_align_args([
            "hisat2-rs",
            "--no-temp-splicesite",
            "-p",
            "2",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();
        let temp_sites =
            crate::cli::parse_align_args(["hisat2-rs", "-p", "2", "-x", "idx", "-U", "reads.fq"])
                .unwrap();
        let novel_output = crate::cli::parse_align_args([
            "hisat2-rs",
            "--no-temp-splicesite",
            "--novel-splicesite-outfile",
            "sites.txt",
            "-p",
            "2",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert!(multi_worker_phase_a_enabled(&enabled.align));
        assert!(!multi_worker_phase_a_enabled(&temp_sites.align));
        assert!(!multi_worker_phase_a_enabled(&novel_output.align));
    }
}
