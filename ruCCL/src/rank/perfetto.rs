//! Chrome Trace Event Format / Perfetto JSON timeline exporter for `ruCCL` collectives,
//! P2P rails, GPUDirect RDMA / NVLink IPC transfers, and co-scheduled GPU compute streams.
//!
//! Output files conform to the Chrome Trace Event JSON Object Format
//! (`{"displayTimeUnit":"ns","traceEvents":[...]}`) and open directly in
//! `https://ui.perfetto.dev` or `chrome://tracing` with per-rank process tracks,
//! per-rail P2P swimlanes, collective control lanes, compute stream lanes, and
//! live throughput / payload byte counter tracks.

use super::{
    CollectiveTransport, TransportTraceEvent, TransportTraceOperation, TransportTraceSink,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const CONTROL_TID: u64 = 1;
const COMPUTE_STREAM_TID_BASE: u64 = 10;
const RAIL_TID_BASE: u64 = 100;

/// Additional non-transport execution span (e.g. GPU kernel launch, stream wait,
/// memory-pool watermark, or RDMA MR registration) co-plotted on the Perfetto timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerfettoCustomSpan {
    pub name: String,
    pub category: String,
    pub rank: u32,
    pub stream_id: u64,
    pub timestamp_unix_ns: u64,
    pub duration_ns: u64,
    pub args: Map<String, Value>,
}

/// Multiplexes every recorded [`TransportTraceEvent`] across two or more sinks
/// (for example simultaneous `.jsonl` machine logs and `.json` Perfetto timelines).
#[derive(Debug)]
pub struct CompositeTraceSink {
    sinks: Vec<Box<dyn TransportTraceSink>>,
}

impl CompositeTraceSink {
    pub fn new(sinks: Vec<Box<dyn TransportTraceSink>>) -> Self {
        Self { sinks }
    }
}

impl TransportTraceSink for CompositeTraceSink {
    fn record(&self, event: &TransportTraceEvent) {
        for sink in &self.sinks {
            sink.record(event);
        }
    }
}

#[derive(Debug)]
struct PerfettoWriterState {
    file: File,
    event_count: usize,
    emitted_processes: HashSet<u32>,
    emitted_threads: HashSet<(u32, u64)>,
    base_timestamp_ns: Option<u64>,
    closed_footer_len: u64,
}

/// Streaming Perfetto / Chrome Trace `.json` sink implementing [`TransportTraceSink`].
///
/// Maintains a valid JSON trailer (`\n]}\n`) after flushes and on [`Drop`], so the
/// trace file is immediately openable in `ui.perfetto.dev` even if inspected mid-run.
#[derive(Debug)]
pub struct PerfettoTraceSink {
    path: PathBuf,
    state: Mutex<PerfettoWriterState>,
    failed: AtomicBool,
}

impl PerfettoTraceSink {
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(&path)?;
        let header = b"{\"displayTimeUnit\":\"ns\",\"traceEvents\":[\n]}\n";
        file.write_all(header)?;
        file.flush()?;
        Ok(Self {
            path,
            state: Mutex::new(PerfettoWriterState {
                file,
                event_count: 0,
                emitted_processes: HashSet::new(),
                emitted_threads: HashSet::new(),
                base_timestamp_ns: None,
                closed_footer_len: 3, // "]}\n"
            }),
            failed: AtomicBool::new(false),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Record a GPU compute kernel, stream synchronization, or memory allocator span
    /// on the same Perfetto timeline as `ruCCL` collectives.
    pub fn record_custom_span(&self, span: &PerfettoCustomSpan) {
        if self.failed.load(Ordering::Relaxed) {
            return;
        }
        let res = self
            .state
            .lock()
            .map_err(|_| io::Error::other("Perfetto trace mutex poisoned"))
            .and_then(|mut st| {
                let pid = rank_pid(span.rank);
                let tid = COMPUTE_STREAM_TID_BASE + span.stream_id;
                let base = *st.base_timestamp_ns.get_or_insert(span.timestamp_unix_ns);
                if st.emitted_processes.insert(span.rank) {
                    let proc_meta = json!({
                        "ph": "M",
                        "pid": pid,
                        "tid": 0,
                        "name": "process_name",
                        "args": { "name": format!("RUDA Rank {}", span.rank) }
                    });
                    append_raw_json_event(&mut st, &proc_meta)?;
                }
                if st.emitted_threads.insert((span.rank, tid)) {
                    let thread_meta = json!({
                        "ph": "M",
                        "pid": pid,
                        "tid": tid,
                        "name": "thread_name",
                        "args": { "name": format!("Compute Stream {}", span.stream_id) }
                    });
                    append_raw_json_event(&mut st, &thread_meta)?;
                }
                let ts_us = span.timestamp_unix_ns.saturating_sub(base) as f64 / 1_000.0;
                let dur_us = (span.duration_ns.max(1)) as f64 / 1_000.0;
                let ev = json!({
                    "ph": "X",
                    "name": span.name,
                    "cat": span.category,
                    "pid": pid,
                    "tid": tid,
                    "ts": ts_us,
                    "dur": dur_us,
                    "args": span.args,
                });
                append_raw_json_event(&mut st, &ev)?;
                close_json_footer(&mut st)
            });
        if let Err(err) = res
            && !self.failed.swap(true, Ordering::Relaxed)
        {
            eprintln!(
                "ruCCL Perfetto custom span write failed for {}: {err}",
                self.path.display()
            );
        }
    }

    pub fn flush(&self) -> io::Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| io::Error::other("Perfetto trace mutex poisoned"))?;
        close_json_footer(&mut st)
    }
}

impl TransportTraceSink for PerfettoTraceSink {
    fn record(&self, event: &TransportTraceEvent) {
        if self.failed.load(Ordering::Relaxed) {
            return;
        }
        let res = self
            .state
            .lock()
            .map_err(|_| io::Error::other("Perfetto trace mutex poisoned"))
            .and_then(|mut st| {
                write_transport_event(&mut st, event)?;
                close_json_footer(&mut st)
            });
        if let Err(err) = res
            && !self.failed.swap(true, Ordering::Relaxed)
        {
            eprintln!(
                "ruCCL Perfetto trace write failed for {}: {err}",
                self.path.display()
            );
        }
    }
}

impl Drop for PerfettoTraceSink {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            let _ = close_json_footer(&mut st);
        }
    }
}

const fn rank_pid(rank: u32) -> u64 {
    1000 + rank as u64
}

fn transport_label(t: CollectiveTransport) -> &'static str {
    match t {
        CollectiveTransport::HostStaged => "host_staged",
        CollectiveTransport::TcpHostStaged => "tcp_host_staged",
        CollectiveTransport::TcpPeer => "tcp_peer",
        CollectiveTransport::PciePeer => "ipc_nvlink_p2p",
        CollectiveTransport::Rdma => "ibverbs_gpudirect_rdma",
        CollectiveTransport::GxLink => "direct_link",
    }
}

fn operation_label(op: TransportTraceOperation) -> &'static str {
    match op {
        TransportTraceOperation::Heartbeat => "heartbeat",
        TransportTraceOperation::Send => "p2p_send",
        TransportTraceOperation::Receive => "p2p_recv",
        TransportTraceOperation::Exchange => "collective_exchange",
        TransportTraceOperation::SetTimeout => "set_timeout",
        TransportTraceOperation::Abort => "abort",
    }
}

fn write_transport_event(
    st: &mut PerfettoWriterState,
    event: &TransportTraceEvent,
) -> io::Result<()> {
    let start_ns = event.timestamp_unix_ns.saturating_sub(event.duration_ns);
    let base = match st.base_timestamp_ns {
        Some(existing) if start_ns < existing => existing,
        Some(existing) => existing,
        None => {
            st.base_timestamp_ns = Some(start_ns);
            start_ns
        }
    };
    let pid = rank_pid(event.rank);
    if st.emitted_processes.insert(event.rank) {
        let proc_name = json!({
            "ph": "M",
            "pid": pid,
            "tid": 0,
            "name": "process_name",
            "args": {
                "name": format!(
                    "ruCCL Rank {}/{} [{}]",
                    event.rank,
                    event.world_size,
                    transport_label(event.transport)
                )
            }
        });
        append_raw_json_event(st, &proc_name)?;
        let proc_sort = json!({
            "ph": "M",
            "pid": pid,
            "tid": 0,
            "name": "process_sort_index",
            "args": { "sort_index": event.rank }
        });
        append_raw_json_event(st, &proc_sort)?;
    }

    let (tid, thread_label, category) = match event.rail {
        Some(rail) => (
            RAIL_TID_BASE + rail as u64,
            format!("P2P Data Rail {rail} ({})", transport_label(event.transport)),
            "ruccl.p2p",
        ),
        None => {
            let cat = match event.operation {
                TransportTraceOperation::Exchange => "ruccl.collective",
                _ => "ruccl.control",
            };
            (CONTROL_TID, "Collective Control".to_owned(), cat)
        }
    };

    if st.emitted_threads.insert((event.rank, tid)) {
        let thread_meta = json!({
            "ph": "M",
            "pid": pid,
            "tid": tid,
            "name": "thread_name",
            "args": { "name": thread_label }
        });
        append_raw_json_event(st, &thread_meta)?;
    }

    let ts_us = start_ns.saturating_sub(base) as f64 / 1_000.0;
    let dur_us = (event.duration_ns.max(1)) as f64 / 1_000.0;
    let total_bytes = event.input_bytes.max(event.output_bytes);
    let gbps = if event.duration_ns > 0 && total_bytes > 0 {
        (total_bytes as f64) / (event.duration_ns as f64)
    } else {
        0.0
    };

    let op_title = match (&event.opcode, event.peer_rank) {
        (Some(op), Some(peer)) => format!("{op} -> rank {peer}"),
        (Some(op), None) => op.clone(),
        (None, Some(peer)) => format!("{} -> rank {peer}", operation_label(event.operation)),
        (None, None) => operation_label(event.operation).to_owned(),
    };

    let span_json = json!({
        "ph": "X",
        "name": op_title,
        "cat": category,
        "pid": pid,
        "tid": tid,
        "ts": ts_us,
        "dur": dur_us,
        "cname": if event.success { "good" } else { "terrible" },
        "args": {
            "rank": event.rank,
            "world_size": event.world_size,
            "transport": transport_label(event.transport),
            "operation": operation_label(event.operation),
            "opcode": event.opcode,
            "element_type": event.element_type,
            "element_count": event.element_count,
            "peer_rank": event.peer_rank,
            "rail": event.rail,
            "tag": event.tag,
            "input_bytes": event.input_bytes,
            "output_bytes": event.output_bytes,
            "bandwidth_gbps": (gbps * 1000.0).round() / 1000.0,
            "success": event.success,
            "error": event.error,
        }
    });
    append_raw_json_event(st, &span_json)?;

    if total_bytes > 0 {
        let counter_start = json!({
            "ph": "C",
            "name": "ruCCL Rail Bandwidth (GB/s)",
            "pid": pid,
            "tid": 0,
            "ts": ts_us,
            "args": {
                "gbps": (gbps * 1000.0).round() / 1000.0,
                "bytes": total_bytes,
            }
        });
        append_raw_json_event(st, &counter_start)?;
        let counter_end = json!({
            "ph": "C",
            "name": "ruCCL Rail Bandwidth (GB/s)",
            "pid": pid,
            "tid": 0,
            "ts": ts_us + dur_us,
            "args": {
                "gbps": 0.0,
                "bytes": 0,
            }
        });
        append_raw_json_event(st, &counter_end)?;
    }

    Ok(())
}

fn append_raw_json_event(st: &mut PerfettoWriterState, value: &Value) -> io::Result<()> {
    if st.closed_footer_len > 0 {
        st.file
            .seek(SeekFrom::End(-(st.closed_footer_len as i64)))?;
        st.closed_footer_len = 0;
    }
    if st.event_count > 0 {
        st.file.write_all(b",\n")?;
    }
    let encoded = serde_json::to_vec(value).map_err(io::Error::other)?;
    st.file.write_all(&encoded)?;
    st.event_count += 1;
    Ok(())
}

fn close_json_footer(st: &mut PerfettoWriterState) -> io::Result<()> {
    if st.closed_footer_len == 0 {
        let footer = b"\n]}\n";
        st.file.write_all(footer)?;
        st.closed_footer_len = footer.len() as u64;
    }
    st.file.flush()
}

/// Export an in-memory batch of [`TransportTraceEvent`]s and optional [`PerfettoCustomSpan`]s
/// into a single Chrome Trace / Perfetto `.json` file sorted chronologically.
pub fn export_events_to_perfetto_json(
    events: &[TransportTraceEvent],
    custom_spans: &[PerfettoCustomSpan],
    output_path: impl AsRef<Path>,
) -> io::Result<()> {
    let mut sorted_events = events.to_vec();
    sorted_events.sort_by_key(|e| e.timestamp_unix_ns.saturating_sub(e.duration_ns));

    let mut sorted_custom = custom_spans.to_vec();
    sorted_custom.sort_by_key(|s| s.timestamp_unix_ns);

    let min_ev = sorted_events
        .first()
        .map(|e| e.timestamp_unix_ns.saturating_sub(e.duration_ns));
    let min_cu = sorted_custom.first().map(|s| s.timestamp_unix_ns);
    let global_base = match (min_ev, min_cu) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let sink = PerfettoTraceSink::create(output_path)?;
    if let Some(base) = global_base
        && let Ok(mut guard) = sink.state.lock()
    {
        guard.base_timestamp_ns = Some(base);
    }
    for ev in &sorted_events {
        sink.record(ev);
    }
    for sp in &sorted_custom {
        sink.record_custom_span(sp);
    }
    sink.flush()
}

/// Merge multiple per-rank `.jsonl` transport trace files from a multi-GPU or multi-node
/// run into a single unified multi-rank Perfetto `.json` timeline.
pub fn merge_jsonl_traces_to_perfetto(
    jsonl_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> io::Result<usize> {
    let mut all_events = Vec::new();
    for path in jsonl_paths {
        let file = File::open(path.as_ref())?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let text = line?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let event: TransportTraceEvent =
                serde_json::from_str(trimmed).map_err(io::Error::other)?;
            all_events.push(event);
        }
    }
    let count = all_events.len();
    export_events_to_perfetto_json(&all_events, &[], output_path)?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::transport::JsonlTransportTraceSink;
    use std::env;
    use std::sync::atomic::AtomicU64;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    #[test]
    fn perfetto_sink_emits_valid_chrome_trace_json_with_rails_and_compute_spans() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "ruccl-perfetto-sink-test-{}-{id}.json",
            std::process::id()
        ));
        let sink = PerfettoTraceSink::create(&path).unwrap();
        let ev1 = TransportTraceEvent {
            schema_version: 1,
            timestamp_unix_ns: 1_000_500_000,
            duration_ns: 250_000,
            rank: 0,
            world_size: 4,
            transport: CollectiveTransport::Rdma,
            operation: TransportTraceOperation::Send,
            opcode: Some("all_reduce".into()),
            element_type: Some("bf16".into()),
            peer_rank: Some(1),
            rail: Some(0),
            tag: 42,
            element_count: 1_048_576,
            input_bytes: 2_097_152,
            output_bytes: 0,
            success: true,
            error: None,
        };
        sink.record(&ev1);

        let mut custom_args = Map::new();
        custom_args.insert("kernel".into(), json!("flash_attn_fwd_bf16"));
        sink.record_custom_span(&PerfettoCustomSpan {
            name: "flash_attn_fwd_bf16".into(),
            category: "ruda.kernel".into(),
            rank: 0,
            stream_id: 0,
            timestamp_unix_ns: 1_000_600_000,
            duration_ns: 120_000,
            args: custom_args,
        });
        drop(sink);

        let parsed: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(parsed["displayTimeUnit"], "ns");
        let events = parsed["traceEvents"].as_array().unwrap();
        assert!(events.iter().any(|e| e["ph"] == "M" && e["name"] == "process_name"));
        assert!(events.iter().any(|e| e["ph"] == "X" && e["cat"] == "ruccl.p2p"));
        assert!(events.iter().any(|e| e["ph"] == "X" && e["cat"] == "ruda.kernel"));
        assert!(events.iter().any(|e| e["ph"] == "C" && e["name"] == "ruCCL Rail Bandwidth (GB/s)"));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn merge_multi_rank_jsonl_traces_into_unified_perfetto_timeline() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let j0 = env::temp_dir().join(format!("ruccl-rank0-{id}.jsonl"));
        let j1 = env::temp_dir().join(format!("ruccl-rank1-{id}.jsonl"));
        let out = env::temp_dir().join(format!("ruccl-merged-{id}.json"));

        let s0 = JsonlTransportTraceSink::create(&j0).unwrap();
        let s1 = JsonlTransportTraceSink::create(&j1).unwrap();
        s0.record(&TransportTraceEvent {
            schema_version: 1,
            timestamp_unix_ns: 2_000_100,
            duration_ns: 50_000,
            rank: 0,
            world_size: 2,
            transport: CollectiveTransport::PciePeer,
            operation: TransportTraceOperation::Send,
            opcode: Some("send".into()),
            element_type: Some("f32".into()),
            peer_rank: Some(1),
            rail: Some(0),
            tag: 7,
            element_count: 4096,
            input_bytes: 16384,
            output_bytes: 0,
            success: true,
            error: None,
        });
        s1.record(&TransportTraceEvent {
            schema_version: 1,
            timestamp_unix_ns: 2_000_120,
            duration_ns: 55_000,
            rank: 1,
            world_size: 2,
            transport: CollectiveTransport::PciePeer,
            operation: TransportTraceOperation::Receive,
            opcode: Some("receive".into()),
            element_type: Some("f32".into()),
            peer_rank: Some(0),
            rail: Some(0),
            tag: 7,
            element_count: 4096,
            input_bytes: 0,
            output_bytes: 16384,
            success: true,
            error: None,
        });

        let merged = merge_jsonl_traces_to_perfetto(&[&j0, &j1], &out).unwrap();
        assert_eq!(merged, 2);
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
        let trace_events = parsed["traceEvents"].as_array().unwrap();
        let pids: HashSet<u64> = trace_events
            .iter()
            .filter_map(|e| e["pid"].as_u64())
            .collect();
        assert!(pids.contains(&1000) && pids.contains(&1001));

        let _ = fs::remove_file(j0);
        let _ = fs::remove_file(j1);
        let _ = fs::remove_file(out);
    }
}
