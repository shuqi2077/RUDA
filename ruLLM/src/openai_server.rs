//! OpenAI-compatible HTTP/1.1 server over [`ContinuousBatchRunner`].
//!
//! Endpoints: `GET /health`, `GET /metrics`, `GET /v1/models`,
//! `POST /v1/completions` and `POST /v1/chat/completions`, each with optional
//! `"stream": true` (server-sent events), HTTP/1.1 keep-alive connection
//! reuse, bounded worker-pool admission, OpenAI `tools` / `tool_calls`, and
//! `response_format` (`json_object` / `json_schema`) structured output support.
//! Only the standard library is used for networking.
//!
//! Security: there is no TLS. Requests are unauthenticated unless
//! `api_key` is set, in which case `Authorization: Bearer <key>` is required.
//! Bind to a loopback address unless the network is trusted.

use crate::{
    ContinuousBatchConfig, ContinuousBatchRunner, GenerationError, GreedyGenerationConfig,
    JsonGrammarState, JsonRootKind, JsonSchemaSpec, LogitBiasMap, PackedLlamaForCausalLm,
    PagedBatchSnapshot, PagedKvCacheConfig, Qwen2ChatMessage, Qwen2ChatRole, RequestId,
    SamplingConfig, SamplingGenerationConfig, SamplingOptions, SpeculativeConfig,
    render_qwen2_chat_messages,
};
use ruda::runtime::server::ComputeServer;
use ruda_tensor::DeviceOps;
use ruda_tensor_device::{BoolElement, DeviceBackend, DeviceRuntime, FloatElement, IntElement};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{
    self, Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

#[derive(Debug, Clone)]
pub struct OpenAiServerConfig {
    /// For example `127.0.0.1:8000`.
    pub address: String,
    /// Name reported by `/v1/models` and in responses.
    pub model_name: String,
    /// Require `Authorization: Bearer <key>` when set.
    pub api_key: Option<String>,
    pub batching: ContinuousBatchConfig,
    pub kv: PagedKvCacheConfig,
    pub prefix_caching: bool,
    /// Prompt-lookup speculative decoding for greedy (`temperature: 0`) requests.
    pub speculative: Option<SpeculativeConfig>,
    /// Default `max_tokens` when a request omits it.
    pub default_max_tokens: usize,
    pub max_request_bytes: usize,
    /// Bounded HTTP worker thread count serving accepted TCP connections.
    pub max_http_workers: usize,
    /// Maximum accepted TCP connections queued waiting for an HTTP worker before returning `503`.
    pub max_pending_connections: usize,
    /// Per-request bounded SSE/event channel capacity for backpressure.
    pub event_buffer_capacity: usize,
    /// Idle read timeout for persistent HTTP/1.1 `keep-alive` connections.
    pub keep_alive_timeout: Duration,
}

impl OpenAiServerConfig {
    pub fn new(address: impl Into<String>, model_name: impl Into<String>, kv: PagedKvCacheConfig) -> Self {
        Self {
            address: address.into(),
            model_name: model_name.into(),
            api_key: None,
            batching: ContinuousBatchConfig {
                max_active_sequences: 16,
                max_batch_tokens: 512,
            },
            kv,
            prefix_caching: true,
            speculative: None,
            default_max_tokens: 256,
            max_request_bytes: 1 << 20,
            max_http_workers: 64,
            max_pending_connections: 256,
            event_buffer_capacity: 128,
            keep_alive_timeout: Duration::from_secs(15),
        }
    }
}

#[derive(Debug, Default)]
struct ServerMetrics {
    requests_total: AtomicU64,
    requests_completed: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    connections_rejected: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    scheduler_steps_total: AtomicU64,
    pending_requests: AtomicUsize,
    active_requests: AtomicUsize,
    has_in_flight_batch: AtomicBool,
    free_kv_pages: AtomicUsize,
    total_kv_pages: AtomicUsize,
    preemptions_total: AtomicU64,
    prefix_cached_tokens_total: AtomicU64,
    drafted_tokens_total: AtomicU64,
    accepted_draft_tokens_total: AtomicU64,
}

impl ServerMetrics {
    fn update_snapshot(&self, snap: &PagedBatchSnapshot) {
        self.pending_requests.store(snap.pending_requests, Ordering::Relaxed);
        self.active_requests.store(snap.active_requests, Ordering::Relaxed);
        self.has_in_flight_batch.store(snap.has_in_flight_batch, Ordering::Relaxed);
        self.free_kv_pages.store(snap.free_kv_pages, Ordering::Relaxed);
        self.total_kv_pages.store(snap.total_kv_pages, Ordering::Relaxed);
        self.preemptions_total.store(snap.preemptions, Ordering::Relaxed);
        self.prefix_cached_tokens_total.store(snap.prefix_cached_tokens, Ordering::Relaxed);
        self.drafted_tokens_total.store(snap.drafted_tokens, Ordering::Relaxed);
        self.accepted_draft_tokens_total.store(snap.accepted_draft_tokens, Ordering::Relaxed);
    }

    fn render_prometheus(&self, model_name: &str) -> String {
        let escaped_model = model_name.replace('\\', "\\\\").replace('"', "\\\"");
        format!(
            concat!(
                "# HELP rullm_requests_total Total inference requests admitted.\n",
                "# TYPE rullm_requests_total counter\n",
                "rullm_requests_total{{model=\"{model}\"}} {req_total}\n",
                "# HELP rullm_requests_completed_total Total inference requests completed.\n",
                "# TYPE rullm_requests_completed_total counter\n",
                "rullm_requests_completed_total{{model=\"{model}\"}} {req_done}\n",
                "# HELP rullm_requests_failed_total Total inference requests failed.\n",
                "# TYPE rullm_requests_failed_total counter\n",
                "rullm_requests_failed_total{{model=\"{model}\"}} {req_fail}\n",
                "# HELP rullm_requests_cancelled_total Total inference requests cancelled on client disconnect.\n",
                "# TYPE rullm_requests_cancelled_total counter\n",
                "rullm_requests_cancelled_total{{model=\"{model}\"}} {req_cancel}\n",
                "# HELP rullm_connections_rejected_total Total TCP connections rejected due to full queue.\n",
                "# TYPE rullm_connections_rejected_total counter\n",
                "rullm_connections_rejected_total {conn_rej}\n",
                "# HELP rullm_prompt_tokens_total Total prompt tokens processed.\n",
                "# TYPE rullm_prompt_tokens_total counter\n",
                "rullm_prompt_tokens_total{{model=\"{model}\"}} {prompt_tok}\n",
                "# HELP rullm_completion_tokens_total Total completion tokens generated.\n",
                "# TYPE rullm_completion_tokens_total counter\n",
                "rullm_completion_tokens_total{{model=\"{model}\"}} {comp_tok}\n",
                "# HELP rullm_scheduler_steps_total Total continuous batch scheduler steps.\n",
                "# TYPE rullm_scheduler_steps_total counter\n",
                "rullm_scheduler_steps_total {steps}\n",
                "# HELP rullm_pending_requests Requests waiting for KV admission.\n",
                "# TYPE rullm_pending_requests gauge\n",
                "rullm_pending_requests {pending}\n",
                "# HELP rullm_active_requests Active decoding/prefilling requests.\n",
                "# TYPE rullm_active_requests gauge\n",
                "rullm_active_requests {active}\n",
                "# HELP rullm_kv_pages_free Free physical KV cache pages.\n",
                "# TYPE rullm_kv_pages_free gauge\n",
                "rullm_kv_pages_free {free_kv}\n",
                "# HELP rullm_kv_pages_total Total physical KV cache pages.\n",
                "# TYPE rullm_kv_pages_total gauge\n",
                "rullm_kv_pages_total {total_kv}\n",
                "# HELP rullm_kv_preemptions_total Cumulative KV cache preemptions.\n",
                "# TYPE rullm_kv_preemptions_total counter\n",
                "rullm_kv_preemptions_total {preempt}\n",
                "# HELP rullm_prefix_cached_tokens_total Prompt tokens served from prefix cache.\n",
                "# TYPE rullm_prefix_cached_tokens_total counter\n",
                "rullm_prefix_cached_tokens_total {prefix_tok}\n",
                "# HELP rullm_speculative_drafted_tokens_total Speculative draft tokens proposed.\n",
                "# TYPE rullm_speculative_drafted_tokens_total counter\n",
                "rullm_speculative_drafted_tokens_total {draft_tok}\n",
                "# HELP rullm_speculative_accepted_tokens_total Speculative draft tokens accepted.\n",
                "# TYPE rullm_speculative_accepted_tokens_total counter\n",
                "rullm_speculative_accepted_tokens_total {accept_tok}\n",
            ),
            model = escaped_model,
            req_total = self.requests_total.load(Ordering::Relaxed),
            req_done = self.requests_completed.load(Ordering::Relaxed),
            req_fail = self.requests_failed.load(Ordering::Relaxed),
            req_cancel = self.requests_cancelled.load(Ordering::Relaxed),
            conn_rej = self.connections_rejected.load(Ordering::Relaxed),
            prompt_tok = self.prompt_tokens_total.load(Ordering::Relaxed),
            comp_tok = self.completion_tokens_total.load(Ordering::Relaxed),
            steps = self.scheduler_steps_total.load(Ordering::Relaxed),
            pending = self.pending_requests.load(Ordering::Relaxed),
            active = self.active_requests.load(Ordering::Relaxed),
            free_kv = self.free_kv_pages.load(Ordering::Relaxed),
            total_kv = self.total_kv_pages.load(Ordering::Relaxed),
            preempt = self.preemptions_total.load(Ordering::Relaxed),
            prefix_tok = self.prefix_cached_tokens_total.load(Ordering::Relaxed),
            draft_tok = self.drafted_tokens_total.load(Ordering::Relaxed),
            accept_tok = self.accepted_draft_tokens_total.load(Ordering::Relaxed),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Completion,
    Chat,
}

#[derive(Debug)]
enum PromptInput {
    Text(String),
    Chat(Vec<Qwen2ChatMessage>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug)]
struct Job {
    prompt: PromptInput,
    max_tokens: Option<usize>,
    sampling: Option<SamplingConfig>,
    sampling_options: SamplingOptions,
    stop: Vec<String>,
    json_schema: Option<JsonSchemaSpec>,
    logit_bias: Option<LogitBiasMap>,
    tools_enabled: bool,
    events: SyncSender<Event>,
}

#[derive(Debug)]
enum Event {
    Delta(String),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error(u16, String),
}

/// Serve forever on `config.address`. `tokenizer` must match `model`;
/// `eos_token_ids` terminate generation (for Qwen chat, include `<|im_end|>`).
pub fn serve_openai<R, F, I, BT>(
    model: PackedLlamaForCausalLm<DeviceBackend<R, F, I, BT>>,
    tokenizer: Tokenizer,
    eos_token_ids: Vec<i32>,
    config: OpenAiServerConfig,
    device: &R::Device,
) -> Result<(), GenerationError>
where
    R: DeviceRuntime,
    R::Server: ComputeServer,
    R::Device: DeviceOps,
    F: FloatElement,
    I: IntElement,
    BT: BoolElement,
{
    let listener = TcpListener::bind(&config.address)
        .map_err(|error| GenerationError(format!("cannot bind {}: {error}", config.address)))?;
    let (jobs, incoming) = mpsc::channel::<Job>();
    let metrics = Arc::new(ServerMetrics::default());
    let http = HttpSettings {
        model_name: config.model_name.clone(),
        api_key: config.api_key.clone(),
        max_request_bytes: config.max_request_bytes,
        max_http_workers: config.max_http_workers.max(1),
        max_pending_connections: config.max_pending_connections.max(1),
        event_buffer_capacity: config.event_buffer_capacity.max(4),
        keep_alive_timeout: config.keep_alive_timeout,
        metrics: metrics.clone(),
    };
    thread::Builder::new()
        .name("rullm-http-accept".into())
        .spawn(move || accept_loop(listener, jobs, http))
        .map_err(|error| GenerationError(format!("cannot start HTTP thread: {error}")))?;
    let mut runner = ContinuousBatchRunner::new(&model, config.batching, config.kv, device)?;
    runner.set_prefix_caching(config.prefix_caching);
    runner.set_speculative_decoding(config.speculative)?;
    metrics.update_snapshot(&runner.snapshot());
    let mut engine = Engine {
        tokenizer,
        eos_token_ids,
        max_sequence_length: config.kv.max_sequence_length,
        default_max_tokens: config.default_max_tokens,
        jobs: BTreeMap::new(),
        metrics,
    };
    engine.run(&mut runner, &model, &incoming, device)
}

struct HttpSettings {
    model_name: String,
    api_key: Option<String>,
    max_request_bytes: usize,
    max_http_workers: usize,
    max_pending_connections: usize,
    event_buffer_capacity: usize,
    keep_alive_timeout: Duration,
    metrics: Arc<ServerMetrics>,
}

struct JobState {
    events: SyncSender<Event>,
    stop: Vec<String>,
    json_schema: Option<JsonSchemaSpec>,
    prompt_tokens: usize,
    generated: Vec<i32>,
    emitted: usize,
    disconnected: bool,
}

impl JobState {
    fn send_blocking_or_drop(&self, event: Event) -> bool {
        let mut pending = event;
        for _ in 0..25 {
            match self.events.try_send(pending) {
                Ok(()) => return true,
                Err(TrySendError::Full(returned)) => {
                    pending = returned;
                    thread::sleep(Duration::from_millis(1));
                }
                Err(TrySendError::Disconnected(_)) => return false,
            }
        }
        false
    }
}

struct Engine {
    tokenizer: Tokenizer,
    eos_token_ids: Vec<i32>,
    max_sequence_length: usize,
    default_max_tokens: usize,
    jobs: BTreeMap<RequestId, JobState>,
    metrics: Arc<ServerMetrics>,
}

impl Engine {
    fn run<R, F, I, BT>(
        &mut self,
        runner: &mut ContinuousBatchRunner<R>,
        model: &PackedLlamaForCausalLm<DeviceBackend<R, F, I, BT>>,
        incoming: &Receiver<Job>,
        device: &R::Device,
    ) -> Result<(), GenerationError>
    where
        R: DeviceRuntime,
        R::Server: ComputeServer,
        R::Device: DeviceOps,
        F: FloatElement,
        I: IntElement,
        BT: BoolElement,
    {
        loop {
            if self.jobs.is_empty() {
                self.metrics.update_snapshot(&runner.snapshot());
                match incoming.recv_timeout(Duration::from_millis(500)) {
                    Ok(job) => self.admit(runner, job),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            }
            loop {
                match incoming.try_recv() {
                    Ok(job) => self.admit(runner, job),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            }
            self.drop_disconnected(runner);
            match runner.step(model, device) {
                Ok(Some(report)) => {
                    self.metrics.scheduler_steps_total.fetch_add(1, Ordering::Relaxed);
                    for (id, token) in report.selected {
                        self.on_token(runner, id, token);
                    }
                }
                Ok(None) => {
                    if !self.jobs.is_empty() {
                        self.fail_all(runner, 503, "scheduler stalled: KV cache exhausted");
                    }
                }
                Err(error) => self.fail_all(runner, 500, &error.0),
            }
            while let Some(done) = runner.pop_finished() {
                self.finish(done.request_id, if done.stopped_on_eos { "stop" } else { "length" });
            }
            self.metrics.update_snapshot(&runner.snapshot());
        }
    }

    fn encode(&self, prompt: &PromptInput) -> Result<Vec<i32>, String> {
        let text = match prompt {
            PromptInput::Text(text) => text.clone(),
            PromptInput::Chat(messages) => {
                render_qwen2_chat_messages(messages, true).map_err(|error| error.0)?
            }
        };
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|error| format!("tokenizer encode failed: {error}"))?;
        encoding
            .get_ids()
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| "token id exceeds i32".to_string()))
            .collect()
    }

    fn decode(&self, tokens: &[i32]) -> String {
        let ids: Vec<u32> = tokens.iter().map(|&token| token as u32).collect();
        self.tokenizer.decode(&ids, true).unwrap_or_default()
    }

    fn admit<R>(&mut self, runner: &mut ContinuousBatchRunner<R>, job: Job)
    where
        R: DeviceRuntime,
        R::Server: ComputeServer,
        R::Device: DeviceOps,
    {
        let _ = &job.logit_bias;
        let prompt = match self.encode(&job.prompt) {
            Ok(prompt) if !prompt.is_empty() => prompt,
            Ok(_) => {
                self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                let _ = job.events.try_send(Event::Error(400, "prompt is empty".into()));
                return;
            }
            Err(error) => {
                self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                let _ = job.events.try_send(Event::Error(400, error));
                return;
            }
        };
        if prompt.len() >= self.max_sequence_length {
            self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
            let _ = job.events.try_send(Event::Error(
                400,
                format!(
                    "prompt has {} tokens; the context limit is {}",
                    prompt.len(),
                    self.max_sequence_length
                ),
            ));
            return;
        }
        let room = self.max_sequence_length - prompt.len();
        let max_new_tokens = job.max_tokens.unwrap_or(self.default_max_tokens).min(room).max(1);
        let eos_token_ids = self.eos_token_ids.clone();
        let submitted = match job.sampling {
            Some(sampling) => runner.submit_sampled_with_options(
                prompt.clone(),
                SamplingGenerationConfig {
                    max_new_tokens,
                    eos_token_ids,
                    sampling,
                },
                job.sampling_options,
            ),
            None => runner.submit(
                prompt.clone(),
                GreedyGenerationConfig {
                    max_new_tokens,
                    eos_token_ids,
                },
            ),
        };
        match submitted {
            Ok(id) => {
                self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
                self.metrics
                    .prompt_tokens_total
                    .fetch_add(prompt.len() as u64, Ordering::Relaxed);
                self.jobs.insert(
                    id,
                    JobState {
                        events: job.events,
                        stop: job.stop,
                        json_schema: job.json_schema,
                        prompt_tokens: prompt.len(),
                        generated: Vec::new(),
                        emitted: 0,
                        disconnected: false,
                    },
                );
            }
            Err(error) => {
                self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                let _ = job.events.try_send(Event::Error(400, error.0));
            }
        }
    }

    fn on_token<R>(&mut self, runner: &mut ContinuousBatchRunner<R>, id: RequestId, token: i32)
    where
        R: DeviceRuntime,
        R::Server: ComputeServer,
        R::Device: DeviceOps,
    {
        let Some(state) = self.jobs.get_mut(&id) else {
            return;
        };
        state.generated.push(token);
        if self.eos_token_ids.contains(&token) {
            // The finished event follows from the scheduler; EOS text is not emitted.
            return;
        }
        let text = {
            let ids: Vec<u32> = state.generated.iter().map(|&t| t as u32).collect();
            self.tokenizer.decode(&ids, true).unwrap_or_default()
        };
        let json_cut = state
            .json_schema
            .as_ref()
            .and_then(|spec| completed_json_cut(&text, spec));
        let stop_cut = earliest_stop(&text, &state.stop);
        let cut = match (stop_cut, json_cut) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some(cut) = cut {
            if cut > state.emitted {
                let delta = text[state.emitted..cut].to_string();
                if state.send_blocking_or_drop(Event::Delta(delta)) {
                    state.emitted = cut;
                } else {
                    state.disconnected = true;
                }
            }
            // The request may still be running; drop it now and report a stop.
            let _ = runner.cancel(id);
            self.finish(id, "stop");
            return;
        }
        // Hold back an incomplete UTF-8 sequence and any suffix that could be
        // the start of a stop string.
        let mut safe = text.len();
        if text.ends_with('\u{FFFD}') {
            safe = text.trim_end_matches('\u{FFFD}').len();
        }
        safe = safe.saturating_sub(stop_prefix_suffix(&text[..safe], &state.stop));
        while safe > 0 && !text.is_char_boundary(safe) {
            safe -= 1;
        }
        if safe > state.emitted {
            let delta = text[state.emitted..safe].to_string();
            match state.events.try_send(Event::Delta(delta)) {
                Ok(()) => state.emitted = safe,
                Err(TrySendError::Full(_)) => {
                    // Apply non-blocking backpressure: keep `state.emitted` unchanged so
                    // pending bytes coalesce into a future delta without stalling the GPU loop.
                }
                Err(TrySendError::Disconnected(_)) => {
                    state.disconnected = true;
                }
            }
        }
    }

    fn finish(&mut self, id: RequestId, finish_reason: &'static str) {
        let Some(state) = self.jobs.remove(&id) else {
            return;
        };
        let content: Vec<i32> = state
            .generated
            .iter()
            .copied()
            .filter(|token| !self.eos_token_ids.contains(token))
            .collect();
        let text = self.decode(&content);
        let json_end = state
            .json_schema
            .as_ref()
            .and_then(|spec| completed_json_cut(&text, spec));
        let stop_end = earliest_stop(&text, &state.stop);
        let end = match (stop_end, json_end) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => text.len(),
        };
        if end > state.emitted && text.is_char_boundary(state.emitted) {
            let _ = state.send_blocking_or_drop(Event::Delta(text[state.emitted..end].to_string()));
        }
        let completion_tokens = state.generated.len();
        self.metrics
            .completion_tokens_total
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        self.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        let _ = state.send_blocking_or_drop(Event::Done {
            finish_reason,
            prompt_tokens: state.prompt_tokens,
            completion_tokens,
        });
    }

    fn drop_disconnected<R>(&mut self, runner: &mut ContinuousBatchRunner<R>)
    where
        R: DeviceRuntime,
        R::Server: ComputeServer,
        R::Device: DeviceOps,
    {
        let gone: Vec<RequestId> = self
            .jobs
            .iter()
            .filter(|(_, state)| state.disconnected)
            .map(|(&id, _)| id)
            .collect();
        for id in gone {
            let _ = runner.cancel(id);
            self.jobs.remove(&id);
            self.metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn fail_all<R>(&mut self, runner: &mut ContinuousBatchRunner<R>, status: u16, message: &str)
    where
        R: DeviceRuntime,
        R::Server: ComputeServer,
        R::Device: DeviceOps,
    {
        for (id, state) in std::mem::take(&mut self.jobs) {
            let _ = runner.cancel(id);
            self.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
            let _ = state.send_blocking_or_drop(Event::Error(status, message.to_string()));
        }
    }
}

/// If `spec` requires a JSON object or array and `text` has completed a valid root container
/// followed by trailing characters, return the byte index right after the root container closes.
fn completed_json_cut(text: &str, spec: &JsonSchemaSpec) -> Option<usize> {
    if matches!(spec.root, JsonRootKind::AnyValue) {
        return None;
    }
    let mut state = JsonGrammarState::new(spec.clone());
    let mut complete_at = None;
    for (idx, ch) in text.char_indices() {
        if state.advance_char(ch).is_err() {
            return complete_at;
        }
        if complete_at.is_none() && state.is_complete() {
            complete_at = Some(idx + ch.len_utf8());
        } else if let Some(cut) = complete_at
            && !ch.is_ascii_whitespace()
        {
            return Some(cut);
        }
    }
    None
}

fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

/// Length of the longest suffix of `text` that is a proper prefix of a stop string.
fn stop_prefix_suffix(text: &str, stops: &[String]) -> usize {
    let mut longest = 0;
    for stop in stops {
        for length in (1..stop.len()).rev() {
            if length <= text.len()
                && stop.is_char_boundary(length)
                && text.ends_with(&stop[..length])
            {
                longest = longest.max(length);
                break;
            }
        }
    }
    longest
}

// ---------------------------------------------------------------- HTTP side

fn accept_loop(listener: TcpListener, jobs: Sender<Job>, settings: HttpSettings) {
    let settings = Arc::new(settings);
    let (conn_tx, conn_rx) =
        mpsc::sync_channel::<(TcpStream, u64)>(settings.max_pending_connections);
    let shared_rx = Arc::new(Mutex::new(conn_rx));

    for worker_idx in 0..settings.max_http_workers {
        let rx = shared_rx.clone();
        let jobs = jobs.clone();
        let settings = settings.clone();
        let _ = thread::Builder::new()
            .name(format!("rullm-http-worker-{worker_idx}"))
            .spawn(move || {
                loop {
                    let next = {
                        let Ok(guard) = rx.lock() else {
                            break;
                        };
                        guard.recv()
                    };
                    let Ok((stream, conn_id)) = next else {
                        break;
                    };
                    let _ = handle_connection(stream, &jobs, &settings, conn_id);
                }
            });
    }

    let mut next_conn_id = 0u64;
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        next_conn_id += 1;
        match conn_tx.try_send((stream, next_conn_id)) {
            Ok(()) => {}
            Err(TrySendError::Full((mut rejected_stream, _))) => {
                settings
                    .metrics
                    .connections_rejected
                    .fetch_add(1, Ordering::Relaxed);
                let _ = write_error(
                    &mut rejected_stream,
                    503,
                    "server connection queue is full",
                    false,
                );
            }
            Err(TrySendError::Disconnected((mut rejected_stream, _))) => {
                let _ = write_error(&mut rejected_stream, 503, "HTTP worker pool stopped", false);
                break;
            }
        }
    }
}

struct HttpRequest {
    method: String,
    version: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn wants_keep_alive(&self) -> bool {
        let conn = self
            .headers
            .get("connection")
            .map(|v| v.to_ascii_lowercase());
        match conn.as_deref() {
            Some(v) if v.split(',').any(|token| token.trim() == "close") => false,
            Some(v) if v.split(',').any(|token| token.trim() == "keep-alive") => true,
            _ => self.version.eq_ignore_ascii_case("HTTP/1.1"),
        }
    }
}

enum ReadRequestOutcome {
    Request(HttpRequest),
    CleanEof,
    Error(u16, String),
}

fn read_request(
    reader: &mut BufReader<TcpStream>,
    limit: usize,
    timeout: Duration,
    is_reused_connection: bool,
) -> ReadRequestOutcome {
    if let Err(error) = reader.get_ref().set_read_timeout(Some(timeout)) {
        return ReadRequestOutcome::Error(500, error.to_string());
    }
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => return ReadRequestOutcome::CleanEof,
        Ok(_) => {}
        Err(error)
            if is_reused_connection
                && matches!(
                    error.kind(),
                    ErrorKind::WouldBlock
                        | ErrorKind::TimedOut
                        | ErrorKind::ConnectionReset
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::UnexpectedEof
                ) =>
        {
            return ReadRequestOutcome::CleanEof;
        }
        Err(error) => return ReadRequestOutcome::Error(400, error.to_string()),
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();
    if method.is_empty() || path.is_empty() {
        return ReadRequestOutcome::Error(400, "malformed request line".into());
    }
    let mut headers = BTreeMap::new();
    let mut header_bytes = 0usize;
    loop {
        let mut header = String::new();
        let read = match reader.read_line(&mut header) {
            Ok(read) => read,
            Err(error) => return ReadRequestOutcome::Error(400, error.to_string()),
        };
        header_bytes += read;
        if read == 0 || header_bytes > 64 * 1024 {
            return ReadRequestOutcome::Error(400, "headers are truncated or too large".into());
        }
        let header = header.trim_end_matches(['\r', '\n']);
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let length = match headers
        .get("content-length")
        .map(|value| value.parse::<usize>())
        .transpose()
    {
        Ok(length) => length.unwrap_or(0),
        Err(_) => return ReadRequestOutcome::Error(400, "invalid Content-Length".to_string()),
    };
    if length > limit {
        return ReadRequestOutcome::Error(413, format!("request body exceeds {limit} bytes"));
    }
    let mut body = vec![0u8; length];
    if let Err(error) = reader.read_exact(&mut body) {
        return ReadRequestOutcome::Error(400, error.to_string());
    }
    ReadRequestOutcome::Request(HttpRequest {
        method,
        version,
        path,
        headers,
        body,
    })
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn connection_header(keep_alive: bool) -> &'static str {
    if keep_alive {
        "keep-alive"
    } else {
        "close"
    }
}

fn write_raw_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nConnection: {}\r\n\r\n{body}",
        status_text(status),
        body.len(),
        connection_header(keep_alive),
    )?;
    stream.flush()
}

fn write_cors_preflight(stream: &mut TcpStream, keep_alive: bool) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Max-Age: 86400\r\nConnection: {}\r\n\r\n",
        connection_header(keep_alive),
    )?;
    stream.flush()
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    body: &Value,
    keep_alive: bool,
) -> std::io::Result<()> {
    let body = body.to_string();
    write_raw_response(stream, status, "application/json", &body, keep_alive)
}

fn write_error(
    stream: &mut TcpStream,
    status: u16,
    message: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    write_json(
        stream,
        status,
        &json!({"error": {"message": message, "type": "invalid_request_error", "code": status}}),
        keep_alive,
    )
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn handle_connection(
    stream: TcpStream,
    jobs: &Sender<Job>,
    settings: &HttpSettings,
    conn_id: u64,
) -> std::io::Result<()> {
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    let mut seq = 0u64;

    loop {
        let is_reused = seq > 0;
        let timeout = if is_reused {
            settings.keep_alive_timeout
        } else {
            Duration::from_secs(30)
        };
        let request = match read_request(&mut reader, settings.max_request_bytes, timeout, is_reused)
        {
            ReadRequestOutcome::Request(request) => request,
            ReadRequestOutcome::CleanEof => return Ok(()),
            ReadRequestOutcome::Error(status, message) => {
                return write_error(&mut writer, status, &message, false);
            }
        };
        seq += 1;
        let keep_alive = request.wants_keep_alive();
        let path = request.path.split('?').next().unwrap_or_default();

        if request.method == "OPTIONS" {
            write_cors_preflight(&mut writer, keep_alive)?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if let Some(key) = &settings.api_key {
            let expected = format!("Bearer {key}");
            if request.headers.get("authorization") != Some(&expected) {
                write_error(&mut writer, 401, "missing or invalid API key", keep_alive)?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
        }

        let endpoint = match (request.method.as_str(), path) {
            ("GET", "/health") => {
                let health = json!({
                    "status": "ok",
                    "model": settings.model_name,
                    "active_requests": settings.metrics.active_requests.load(Ordering::Relaxed),
                    "pending_requests": settings.metrics.pending_requests.load(Ordering::Relaxed),
                    "free_kv_pages": settings.metrics.free_kv_pages.load(Ordering::Relaxed),
                    "total_kv_pages": settings.metrics.total_kv_pages.load(Ordering::Relaxed),
                });
                write_json(&mut writer, 200, &health, keep_alive)?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
            ("GET", "/metrics") => {
                let body = settings.metrics.render_prometheus(&settings.model_name);
                write_raw_response(
                    &mut writer,
                    200,
                    "text/plain; version=0.0.4; charset=utf-8",
                    &body,
                    keep_alive,
                )?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
            ("GET", "/v1/models") => {
                write_json(
                    &mut writer,
                    200,
                    &json!({"object": "list", "data": [{
                        "id": settings.model_name, "object": "model",
                        "created": unix_seconds(), "owned_by": "ruda",
                    }]}),
                    keep_alive,
                )?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
            ("POST", "/v1/completions") => Endpoint::Completion,
            ("POST", "/v1/chat/completions") => Endpoint::Chat,
            (
                _,
                "/v1/completions" | "/v1/chat/completions" | "/v1/models" | "/health" | "/metrics",
            ) => {
                write_error(&mut writer, 405, "method not allowed", keep_alive)?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
            _ => {
                write_error(&mut writer, 404, "unknown endpoint", keep_alive)?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
        };

        let body: Value = match serde_json::from_slice(&request.body) {
            Ok(body) => body,
            Err(error) => {
                write_error(&mut writer, 400, &format!("invalid JSON: {error}"), keep_alive)?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
        };
        let (job, events, stream_response) =
            match parse_job_with_capacity(endpoint, &body, settings.event_buffer_capacity) {
                Ok(parsed) => parsed,
                Err(message) => {
                    write_error(&mut writer, 400, &message, keep_alive)?;
                    if !keep_alive {
                        return Ok(());
                    }
                    continue;
                }
            };
        let tools_enabled = job.tools_enabled;
        if jobs.send(job).is_err() {
            return write_error(&mut writer, 503, "engine is not running", false);
        }
        let created = unix_seconds();
        let id = match endpoint {
            Endpoint::Completion => format!("cmpl-{conn_id}-{seq}"),
            Endpoint::Chat => format!("chatcmpl-{conn_id}-{seq}"),
        };
        if stream_response {
            // SSE responses are framed by connection close after `[DONE]`.
            return stream_events(
                &mut writer,
                endpoint,
                &id,
                created,
                &settings.model_name,
                &events,
                tools_enabled,
            );
        }
        collect_events(
            &mut writer,
            endpoint,
            &id,
            created,
            &settings.model_name,
            &events,
            tools_enabled,
            keep_alive,
        )?;
        if !keep_alive {
            return Ok(());
        }
    }
}

fn number<T: TryFrom<u64>>(body: &Value, key: &str) -> Result<Option<T>, String> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|value| T::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
    }
}

fn float(body: &Value, key: &str) -> Result<Option<f64>, String> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number")),
    }
}

fn extract_message_text(value: Option<&Value>, allow_null: bool) -> Result<String, String> {
    match value {
        None | Some(Value::Null) if allow_null => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => Ok(parts
            .iter()
            .filter_map(|part| {
                (part.get("type").and_then(Value::as_str) == Some("text"))
                    .then(|| part.get("text").and_then(Value::as_str))
                    .flatten()
            })
            .collect::<Vec<_>>()
            .join("")),
        _ => Err("message content must be text".into()),
    }
}

fn parse_tools_system_block(body: &Value) -> Result<Option<String>, String> {
    let Some(raw_tools) = body.get("tools") else {
        return Ok(None);
    };
    if raw_tools.is_null() {
        return Ok(None);
    }
    let Some(tools) = raw_tools.as_array() else {
        return Err("tools must be an array".into());
    };
    if tools.is_empty() {
        return Ok(None);
    }

    let mut forced_tool: Option<String> = None;
    let mut require_any_tool = false;
    if let Some(choice) = body.get("tool_choice")
        && !choice.is_null()
    {
        match choice {
            Value::String(mode) => match mode.as_str() {
                "none" => return Ok(None),
                "auto" => {}
                "required" => require_any_tool = true,
                other => return Err(format!("unsupported tool_choice {other:?}")),
            },
            Value::Object(obj) => {
                if obj.get("type").and_then(Value::as_str) != Some("function") {
                    return Err("tool_choice.type must be \"function\"".into());
                }
                let Some(name) = obj
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                else {
                    return Err("tool_choice.function.name must be a non-empty string".into());
                };
                forced_tool = Some(name.to_string());
            }
            _ => return Err("tool_choice must be a string or object".into()),
        }
    }

    let mut tool_lines = Vec::with_capacity(tools.len());
    for tool in tools {
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err("each tool must have type \"function\"".into());
        }
        let Some(func) = tool.get("function").and_then(Value::as_object) else {
            return Err("tool.function must be an object".into());
        };
        let Some(name) = func
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err("tool.function.name must be a non-empty string".into());
        };
        if let Some(target) = &forced_tool
            && target != name
        {
            continue;
        }
        tool_lines.push(tool.to_string());
    }
    if tool_lines.is_empty() {
        return Err("tool_choice references a function not present in tools".into());
    }

    let mut block = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for line in &tool_lines {
        block.push_str(line);
        block.push('\n');
    }
    block.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    if let Some(target) = forced_tool {
        block.push_str(&format!(
            "\nYou MUST call function `{target}` using <tool_call></tool_call>."
        ));
    } else if require_any_tool {
        block.push_str("\nYou MUST call at least one provided tool using <tool_call></tool_call>.");
    }
    Ok(Some(block))
}

fn format_assistant_tool_calls(raw_calls: &Value) -> Result<String, String> {
    let Some(calls) = raw_calls.as_array() else {
        return Err("assistant tool_calls must be an array".into());
    };
    let mut rendered = String::new();
    for call in calls {
        let Some(func) = call.get("function").and_then(Value::as_object) else {
            return Err("assistant tool_calls entry missing function object".into());
        };
        let Some(name) = func
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err("assistant tool_calls function.name must be a non-empty string".into());
        };
        let args_value: Value = match func.get("arguments") {
            Some(Value::String(raw)) => {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.clone()))
            }
            Some(other) => other.clone(),
            None => json!({}),
        };
        let payload = json!({
            "name": name,
            "arguments": args_value,
        });
        if !rendered.is_empty() {
            rendered.push('\n');
        }
        rendered.push_str("<tool_call>\n");
        rendered.push_str(&payload.to_string());
        rendered.push_str("\n</tool_call>");
    }
    Ok(rendered)
}

fn inject_system_instruction(messages: &mut Vec<Qwen2ChatMessage>, instruction: &str) {
    if let Some(first_sys) = messages
        .iter_mut()
        .find(|msg| msg.role == Qwen2ChatRole::System)
    {
        if !first_sys.content.is_empty() {
            first_sys.content.push_str("\n\n");
        }
        first_sys.content.push_str(instruction);
    } else {
        messages.insert(
            0,
            Qwen2ChatMessage::new(
                Qwen2ChatRole::System,
                format!("You are a helpful assistant.\n\n{instruction}"),
            ),
        );
    }
}

fn json_schema_instruction(spec: &JsonSchemaSpec) -> String {
    let root_desc = match spec.root {
        JsonRootKind::Object => "a valid JSON object",
        JsonRootKind::Array => "a valid JSON array",
        JsonRootKind::AnyValue => "valid JSON",
    };
    let mut note = format!(
        "Respond ONLY with {root_desc}. Do not wrap the response in markdown code fences or include explanatory prose."
    );
    if !spec.required_keys.is_empty() {
        let keys: Vec<&str> = spec.required_keys.iter().map(String::as_str).collect();
        note.push_str(&format!(" Required properties: {}.", keys.join(", ")));
    }
    note
}

#[cfg(test)]
fn parse_job(endpoint: Endpoint, body: &Value) -> Result<(Job, Receiver<Event>, bool), String> {
    parse_job_with_capacity(endpoint, body, 128)
}

fn parse_job_with_capacity(
    endpoint: Endpoint,
    body: &Value,
    event_buffer_capacity: usize,
) -> Result<(Job, Receiver<Event>, bool), String> {
    let json_schema = match body.get("response_format") {
        None | Some(Value::Null) => None,
        Some(rf) => JsonSchemaSpec::from_openai_response_format(rf)?,
    };
    let logit_bias = match body.get("logit_bias") {
        None | Some(Value::Null) => None,
        Some(lb) => Some(LogitBiasMap::from_json(lb)?),
    };
    let tools_block = match endpoint {
        Endpoint::Chat => parse_tools_system_block(body)?,
        Endpoint::Completion => None,
    };
    let tools_enabled = tools_block.is_some();

    let prompt = match endpoint {
        Endpoint::Completion => match body.get("prompt") {
            Some(Value::String(text)) => PromptInput::Text(text.clone()),
            Some(Value::Array(items)) if items.len() == 1 && items[0].is_string() => {
                PromptInput::Text(items[0].as_str().unwrap_or_default().to_string())
            }
            _ => return Err("prompt must be a string".into()),
        },
        Endpoint::Chat => {
            let Some(Value::Array(messages)) = body.get("messages") else {
                return Err("messages must be an array".into());
            };
            let mut parsed: Vec<Qwen2ChatMessage> = Vec::with_capacity(messages.len());
            let mut pending_tool_responses: Vec<String> = Vec::new();
            let flush_tool_responses =
                |parsed: &mut Vec<Qwen2ChatMessage>, pending: &mut Vec<String>| {
                    if !pending.is_empty() {
                        parsed.push(Qwen2ChatMessage::new(
                            Qwen2ChatRole::User,
                            pending.join("\n"),
                        ));
                        pending.clear();
                    }
                };

            for message in messages {
                match message.get("role").and_then(Value::as_str) {
                    Some("tool") => {
                        let Some(_tool_call_id) = message
                            .get("tool_call_id")
                            .and_then(Value::as_str)
                            .filter(|id| !id.trim().is_empty())
                        else {
                            return Err("tool message requires a non-empty tool_call_id".into());
                        };
                        let content = extract_message_text(message.get("content"), false)?;
                        pending_tool_responses
                            .push(format!("<tool_response>\n{content}\n</tool_response>"));
                    }
                    Some("assistant") => {
                        flush_tool_responses(&mut parsed, &mut pending_tool_responses);
                        let has_tool_calls = message
                            .get("tool_calls")
                            .is_some_and(|v| !v.is_null());
                        let mut content =
                            extract_message_text(message.get("content"), has_tool_calls)?;
                        if let Some(raw_calls) = message.get("tool_calls")
                            && !raw_calls.is_null()
                        {
                            let calls_xml = format_assistant_tool_calls(raw_calls)?;
                            if !calls_xml.is_empty() {
                                if !content.is_empty() {
                                    content.push('\n');
                                }
                                content.push_str(&calls_xml);
                            }
                        }
                        parsed.push(Qwen2ChatMessage::new(Qwen2ChatRole::Assistant, content));
                    }
                    Some(role_str @ ("system" | "user")) => {
                        flush_tool_responses(&mut parsed, &mut pending_tool_responses);
                        let role = if role_str == "system" {
                            Qwen2ChatRole::System
                        } else {
                            Qwen2ChatRole::User
                        };
                        let content = extract_message_text(message.get("content"), false)?;
                        parsed.push(Qwen2ChatMessage::new(role, content));
                    }
                    other => return Err(format!("unsupported message role {other:?}")),
                }
            }
            flush_tool_responses(&mut parsed, &mut pending_tool_responses);
            if parsed.is_empty() {
                return Err("messages must not be empty".into());
            }
            if let Some(block) = &tools_block {
                inject_system_instruction(&mut parsed, block);
            }
            if let Some(spec) = &json_schema {
                let instruction = json_schema_instruction(spec);
                inject_system_instruction(&mut parsed, &instruction);
            }
            PromptInput::Chat(parsed)
        }
    };
    let max_tokens = match endpoint {
        Endpoint::Chat => number::<usize>(body, "max_completion_tokens")?
            .or(number::<usize>(body, "max_tokens")?),
        Endpoint::Completion => number::<usize>(body, "max_tokens")?,
    };
    if body.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
        return Err("only n = 1 is supported".into());
    }
    let temperature = float(body, "temperature")?.unwrap_or(1.0);
    let sampling = if temperature == 0.0 {
        None
    } else {
        let config = SamplingConfig {
            temperature,
            top_k: number::<usize>(body, "top_k")?.unwrap_or(0),
            top_p: float(body, "top_p")?.unwrap_or(1.0),
            seed: number::<u64>(body, "seed")?,
        };
        config.validate().map_err(|error| error.0)?;
        Some(config)
    };
    let sampling_options = if sampling.is_some() {
        let options = SamplingOptions {
            min_p: float(body, "min_p")?.unwrap_or(0.0),
            repetition_penalty: float(body, "repetition_penalty")?.unwrap_or(1.0),
            presence_penalty: float(body, "presence_penalty")?.unwrap_or(0.0),
            frequency_penalty: float(body, "frequency_penalty")?.unwrap_or(0.0),
        };
        options.validate().map_err(|error| error.0)?;
        options
    } else {
        SamplingOptions::default()
    };
    let stop = match body.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(stops)) => stops
            .iter()
            .map(|stop| {
                stop.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "stop entries must be strings".to_string())
            })
            .collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or an array of strings".into()),
    };
    if stop.len() > 4 {
        return Err("at most four stop sequences are supported".into());
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (events, receiver) = mpsc::sync_channel(event_buffer_capacity.max(4));
    Ok((
        Job {
            prompt,
            max_tokens,
            sampling,
            sampling_options,
            stop,
            json_schema,
            logit_bias,
            tools_enabled,
            events,
        },
        receiver,
        stream,
    ))
}

fn extract_tool_calls(text: &str, request_id: &str) -> (String, Vec<ParsedToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut remaining = text;
    let mut visible = String::new();
    let mut calls = Vec::new();

    while let Some(start) = remaining.find(OPEN) {
        visible.push_str(&remaining[..start]);
        let after_open = &remaining[start + OPEN.len()..];
        let Some(end) = after_open.find(CLOSE) else {
            // Unclosed `<tool_call>` block: preserve raw text.
            visible.push_str(&remaining[start..]);
            remaining = "";
            break;
        };
        let raw_inner = after_open[..end].trim();
        if let Ok(parsed) = serde_json::from_str::<Value>(raw_inner)
            && let Some(name) = parsed
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        {
            let arguments = match parsed.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            let idx = calls.len();
            calls.push(ParsedToolCall {
                id: format!("call_{request_id}_{idx}"),
                name: name.to_string(),
                arguments,
            });
        } else {
            visible.push_str(&remaining[start..start + OPEN.len() + end + CLOSE.len()]);
        }
        remaining = &after_open[end + CLOSE.len()..];
    }
    visible.push_str(remaining);
    if !calls.is_empty() {
        visible = visible.trim().to_string();
    }
    (visible, calls)
}

#[allow(clippy::too_many_arguments)]
fn collect_events(
    stream: &mut TcpStream,
    endpoint: Endpoint,
    id: &str,
    created: u64,
    model: &str,
    events: &Receiver<Event>,
    tools_enabled: bool,
    keep_alive: bool,
) -> std::io::Result<()> {
    let mut text = String::new();
    loop {
        match events.recv() {
            Ok(Event::Delta(delta)) => text.push_str(&delta),
            Ok(Event::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            }) => {
                let usage = json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                });
                let body = match endpoint {
                    Endpoint::Completion => json!({
                        "id": id, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish_reason}],
                        "usage": usage,
                    }),
                    Endpoint::Chat => {
                        let (visible_text, tool_calls) = if tools_enabled {
                            extract_tool_calls(&text, id)
                        } else {
                            (text, Vec::new())
                        };
                        if !tool_calls.is_empty() {
                            let calls_json: Vec<Value> = tool_calls
                                .into_iter()
                                .map(|tc| {
                                    json!({
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments,
                                        }
                                    })
                                })
                                .collect();
                            let content_val = if visible_text.is_empty() {
                                Value::Null
                            } else {
                                Value::String(visible_text)
                            };
                            let final_reason = if finish_reason == "stop" {
                                "tool_calls"
                            } else {
                                finish_reason
                            };
                            json!({
                                "id": id, "object": "chat.completion", "created": created, "model": model,
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": content_val,
                                        "tool_calls": calls_json,
                                    },
                                    "finish_reason": final_reason,
                                }],
                                "usage": usage,
                            })
                        } else {
                            json!({
                                "id": id, "object": "chat.completion", "created": created, "model": model,
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": visible_text},
                                             "finish_reason": finish_reason}],
                                "usage": usage,
                            })
                        }
                    }
                };
                return write_json(stream, 200, &body, keep_alive);
            }
            Ok(Event::Error(status, message)) => {
                return write_error(stream, status, &message, keep_alive);
            }
            Err(_) => return write_error(stream, 500, "engine stopped", false),
        }
    }
}

fn stream_events(
    stream: &mut TcpStream,
    endpoint: Endpoint,
    id: &str,
    created: u64,
    model: &str,
    events: &Receiver<Event>,
    tools_enabled: bool,
) -> std::io::Result<()> {
    // Wait for the first event so request errors still get a JSON status.
    let first = match events.recv() {
        Ok(Event::Error(status, message)) => return write_error(stream, status, &message, false),
        Ok(event) => event,
        Err(_) => return write_error(stream, 500, "engine stopped", false),
    };
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    )?;
    let chunk = |delta: Option<&str>,
                 tool_calls: Option<Value>,
                 finish_reason: Option<&str>,
                 role: bool| match endpoint {
        Endpoint::Completion => json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": delta.unwrap_or(""), "logprobs": null,
                         "finish_reason": finish_reason}],
        }),
        Endpoint::Chat => {
            let mut content = serde_json::Map::new();
            if role {
                content.insert("role".into(), json!("assistant"));
            }
            if let Some(delta) = delta {
                content.insert("content".into(), json!(delta));
            }
            if let Some(tc) = tool_calls {
                content.insert("tool_calls".into(), tc);
            }
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": content, "finish_reason": finish_reason}],
            })
        }
    };
    let send = |stream: &mut TcpStream, value: Value| -> std::io::Result<()> {
        write!(stream, "data: {value}\n\n")?;
        stream.flush()
    };
    if endpoint == Endpoint::Chat {
        send(stream, chunk(None, None, None, true))?;
    }
    let tool_stops = [String::from("<tool_call>")];
    let mut tool_buffer = String::new();
    let mut buffering_tool_block = false;
    let mut event = Some(first);
    loop {
        let current = match event.take() {
            Some(event) => event,
            None => match events.recv() {
                Ok(event) => event,
                Err(_) => break,
            },
        };
        match current {
            Event::Delta(delta) => {
                if endpoint == Endpoint::Chat && tools_enabled {
                    tool_buffer.push_str(&delta);
                    if !buffering_tool_block {
                        if let Some(idx) = tool_buffer.find("<tool_call>") {
                            if idx > 0 {
                                let prefix = tool_buffer[..idx].to_string();
                                send(stream, chunk(Some(&prefix), None, None, false))?;
                            }
                            tool_buffer.drain(..idx);
                            buffering_tool_block = true;
                        } else {
                            let hold = stop_prefix_suffix(&tool_buffer, &tool_stops);
                            let safe = tool_buffer.len().saturating_sub(hold);
                            if safe > 0 && tool_buffer.is_char_boundary(safe) {
                                let emit = tool_buffer[..safe].to_string();
                                tool_buffer.drain(..safe);
                                send(stream, chunk(Some(&emit), None, None, false))?;
                            }
                        }
                    }
                } else {
                    send(stream, chunk(Some(&delta), None, None, false))?;
                }
            }
            Event::Done { finish_reason, .. } => {
                if endpoint == Endpoint::Chat && tools_enabled && !tool_buffer.is_empty() {
                    let (visible, calls) = extract_tool_calls(&tool_buffer, id);
                    if !visible.is_empty() {
                        send(stream, chunk(Some(&visible), None, None, false))?;
                    }
                    if !calls.is_empty() {
                        let calls_delta: Vec<Value> = calls
                            .into_iter()
                            .enumerate()
                            .map(|(index, tc)| {
                                json!({
                                    "index": index,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                    }
                                })
                            })
                            .collect();
                        send(stream, chunk(None, Some(Value::Array(calls_delta)), None, false))?;
                        let final_reason = if finish_reason == "stop" {
                            "tool_calls"
                        } else {
                            finish_reason
                        };
                        send(stream, chunk(None, None, Some(final_reason), false))?;
                        break;
                    }
                }
                send(stream, chunk(None, None, Some(finish_reason), false))?;
                break;
            }
            Event::Error(_, message) => {
                send(stream, json!({"error": {"message": message}}))?;
                break;
            }
        }
    }
    write!(stream, "data: [DONE]\n\n")?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_sequences_are_found_and_partial_suffixes_held_back() {
        let stops = vec!["</end>".to_string(), "\n\n".to_string()];
        assert_eq!(earliest_stop("abc</end>x\n\n", &stops), Some(3));
        assert_eq!(earliest_stop("abc", &stops), None);
        assert_eq!(stop_prefix_suffix("abc</e", &stops), 3);
        assert_eq!(stop_prefix_suffix("abc\n", &stops), 1);
        assert_eq!(stop_prefix_suffix("abc", &stops), 0);
    }

    #[test]
    fn requests_are_parsed_with_openai_defaults() {
        let (job, _, stream) = parse_job(
            Endpoint::Chat,
            &json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "stream": true,
                    "max_tokens": 7, "stop": "x"}),
        )
        .unwrap();
        assert!(stream);
        assert!(job.sampling.is_none());
        assert_eq!(job.max_tokens, Some(7));
        assert_eq!(job.stop, vec!["x".to_string()]);
        let (job, _, _) = parse_job(
            Endpoint::Completion,
            &json!({"prompt": "a", "top_p": 0.5, "seed": 3, "repetition_penalty": 1.1}),
        )
        .unwrap();
        let sampling = job.sampling.unwrap();
        assert_eq!(sampling.top_p, 0.5);
        assert_eq!(sampling.seed, Some(3));
        assert!(parse_job(Endpoint::Completion, &json!({"prompt": 3})).is_err());
        assert!(parse_job(Endpoint::Chat, &json!({"messages": [{"role": "tool", "content": "x"}]})).is_err());
        assert!(parse_job(Endpoint::Completion, &json!({"prompt": "a", "top_p": 2.0})).is_err());
    }

    #[test]
    fn tool_calling_and_response_format_contracts_round_trip() {
        let (job, _, _) = parse_job(
            Endpoint::Chat,
            &json!({
                "messages": [
                    {"role": "user", "content": "weather in Tokyo?"},
                    {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 21}"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Fetch current weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                    }
                }],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "weather_reply",
                        "schema": {
                            "type": "object",
                            "properties": {"summary": {"type": "string"}},
                            "required": ["summary"],
                            "additionalProperties": false
                        }
                    }
                },
                "logit_bias": {"42": -100, "7": 1.5}
            }),
        )
        .unwrap();
        assert!(job.tools_enabled);
        assert!(job.json_schema.is_some());
        assert!(job.logit_bias.is_some());
        let PromptInput::Chat(messages) = &job.prompt else {
            panic!("expected chat prompt");
        };
        assert_eq!(messages[0].role, Qwen2ChatRole::System);
        assert!(messages[0].content.contains("<tools>"));
        assert!(messages.last().unwrap().content.contains("<tool_response>"));

        let (visible, extracted) = extract_tool_calls(
            "Checking now.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
            "chatcmpl-1-1",
        );
        assert_eq!(visible, "Checking now.");
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].name, "get_weather");
        assert_eq!(extracted[0].arguments, "{\"city\":\"Tokyo\"}");

        let spec = job.json_schema.unwrap();
        assert_eq!(
            completed_json_cut("{\"summary\":\"Sunny\"}\nextra", &spec),
            Some("{\"summary\":\"Sunny\"}".len())
        );
    }
}
