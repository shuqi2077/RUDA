"""Chrome Trace Event Format / Perfetto JSON profiler and multi-rank `ruCCL` trace merger."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time
from typing import Any, Iterable


_TRANSPORT_LABELS = {
    "host_staged": "host_staged",
    "tcp_host_staged": "tcp_host_staged",
    "tcp_peer": "tcp_peer",
    "pcie_peer": "ipc_nvlink_p2p",
    "rdma": "ibverbs_gpudirect_rdma",
    "gx_link": "direct_link",
}


class PerfettoProfiler:
    """Record ``ruda_torch`` compute regions, memory pool counters, and merge ``ruCCL``
    transport JSONL events into a Chrome Trace / Perfetto ``.json`` timeline openable in
    ``https://ui.perfetto.dev`` or ``chrome://tracing``.
    """

    def __init__(self, output_path: str | Path, *, rank: int = 0, world_size: int = 1):
        self.output_path = Path(output_path)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self._base_ns: int | None = None
        self._events: list[dict[str, Any]] = []
        self._emitted_procs: set[int] = set()
        self._emitted_threads: set[tuple[int, int]] = set()

    def _pid(self, rank: int | None = None) -> int:
        r = self.rank if rank is None else int(rank)
        return 1000 + r

    def _ensure_track(self, rank: int, tid: int, thread_name: str, transport: str = "ruda") -> int:
        pid = self._pid(rank)
        if rank not in self._emitted_procs:
            self._emitted_procs.add(rank)
            self._events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": 0,
                    "name": "process_name",
                    "args": {"name": f"RUDA Rank {rank}/{self.world_size} [{transport}]"},
                }
            )
            self._events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": 0,
                    "name": "process_sort_index",
                    "args": {"sort_index": rank},
                }
            )
        if (rank, tid) not in self._emitted_threads:
            self._emitted_threads.add((rank, tid))
            self._events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "name": "thread_name",
                    "args": {"name": thread_name},
                }
            )
        return pid

    def _rel_us(self, timestamp_ns: int) -> float:
        if self._base_ns is None:
            self._base_ns = timestamp_ns
        return max(0, timestamp_ns - self._base_ns) / 1_000.0

    @contextmanager
    def record_region(
        self,
        name: str,
        *,
        category: str = "ruda.compute",
        stream_id: int = 0,
        synchronize: bool = False,
        **metadata: Any,
    ):
        """Time a Python / ``ruda_torch`` compute region and record memory stats onto Perfetto."""
        import sys
        pkg = sys.modules.get("ruda_torch")
        if synchronize and pkg is not None and hasattr(pkg, "synchronize"):
            pkg.synchronize()
        start_ns = time.time_ns()
        try:
            yield
        finally:
            if synchronize and pkg is not None and hasattr(pkg, "synchronize"):
                pkg.synchronize()
            end_ns = time.time_ns()
            dur_ns = max(1, end_ns - start_ns)
            backend = pkg.active_backend() if (pkg is not None and hasattr(pkg, "active_backend")) else "ruda"
            tid = 10 + int(stream_id)
            pid = self._ensure_track(self.rank, tid, f"Compute Stream {stream_id}", transport=backend)
            ts_us = self._rel_us(start_ns)
            dur_us = dur_ns / 1_000.0
            args = dict(metadata)
            args["backend"] = backend
            self._events.append(
                {
                    "ph": "X",
                    "name": name,
                    "cat": category,
                    "pid": pid,
                    "tid": tid,
                    "ts": ts_us,
                    "dur": dur_us,
                    "cname": "good",
                    "args": args,
                }
            )
            if pkg is not None and hasattr(pkg, "memory_stats"):
                try:
                    mem = pkg.memory_stats()
                    self._events.append(
                        {
                            "ph": "C",
                            "name": "RUDA Memory (Bytes)",
                            "pid": pid,
                            "tid": 0,
                            "ts": ts_us + dur_us,
                            "args": {
                                "allocated": int(mem.get("allocated_bytes.all.current", 0)),
                                "reserved": int(mem.get("reserved_bytes.all.current", 0)),
                            },
                        }
                    )
                except Exception:
                    pass

    def ingest_ruccl_jsonl(self, jsonl_paths: Iterable[str | Path]) -> int:
        """Import one or more ``ruCCL`` ``.jsonl`` rank transport trace files into this timeline."""
        raw_rows: list[dict[str, Any]] = []
        for p in jsonl_paths:
            path = Path(p)
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    raw_rows.append(json.loads(stripped))

        raw_rows.sort(key=lambda r: int(r["timestamp_unix_ns"]) - int(r["duration_ns"]))
        for row in raw_rows:
            rank = int(row["rank"])
            self.world_size = max(self.world_size, int(row.get("world_size", 1)))
            transport_raw = str(row.get("transport", "tcp_peer"))
            transport = _TRANSPORT_LABELS.get(transport_raw, transport_raw)
            rail = row.get("rail")
            op = str(row.get("operation", "exchange"))
            opcode = row.get("opcode") or op
            peer = row.get("peer_rank")
            start_ns = int(row["timestamp_unix_ns"]) - int(row["duration_ns"])
            dur_ns = max(1, int(row["duration_ns"]))
            if self._base_ns is None or start_ns < self._base_ns:
                if self._base_ns is None:
                    self._base_ns = start_ns

            if rail is not None:
                tid = 100 + int(rail)
                tlabel = f"P2P Data Rail {rail} ({transport})"
                cat = "ruccl.p2p"
            else:
                tid = 1
                tlabel = "Collective Control"
                cat = "ruccl.collective" if op == "exchange" else "ruccl.control"

            pid = self._ensure_track(rank, tid, tlabel, transport=transport)
            ts_us = self._rel_us(start_ns)
            dur_us = dur_ns / 1_000.0
            in_b = int(row.get("input_bytes", 0))
            out_b = int(row.get("output_bytes", 0))
            total_b = max(in_b, out_b)
            gbps = round(total_b / dur_ns, 3) if total_b > 0 else 0.0
            title = f"{opcode} -> rank {peer}" if peer is not None else str(opcode)
            ok = bool(row.get("success", True))
            self._events.append(
                {
                    "ph": "X",
                    "name": title,
                    "cat": cat,
                    "pid": pid,
                    "tid": tid,
                    "ts": ts_us,
                    "dur": dur_us,
                    "cname": "good" if ok else "terrible",
                    "args": {
                        "rank": rank,
                        "world_size": int(row.get("world_size", self.world_size)),
                        "transport": transport,
                        "operation": op,
                        "opcode": opcode,
                        "element_type": row.get("element_type"),
                        "element_count": int(row.get("element_count", 0)),
                        "peer_rank": peer,
                        "rail": rail,
                        "tag": int(row.get("tag", 0)),
                        "input_bytes": in_b,
                        "output_bytes": out_b,
                        "bandwidth_gbps": gbps,
                        "success": ok,
                        "error": row.get("error"),
                    },
                }
            )
            if total_b > 0:
                self._events.append(
                    {
                        "ph": "C",
                        "name": "ruCCL Rail Bandwidth (GB/s)",
                        "pid": pid,
                        "tid": 0,
                        "ts": ts_us,
                        "args": {"gbps": gbps, "bytes": total_b},
                    }
                )
                self._events.append(
                    {
                        "ph": "C",
                        "name": "ruCCL Rail Bandwidth (GB/s)",
                        "pid": pid,
                        "tid": 0,
                        "ts": ts_us + dur_us,
                        "args": {"gbps": 0.0, "bytes": 0},
                    }
                )
        return len(raw_rows)

    def export(self) -> Path:
        """Write the Perfetto Chrome Trace JSON document to ``self.output_path``."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "displayTimeUnit": "ns",
            "traceEvents": self._events,
        }
        self.output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.output_path

    def __enter__(self) -> PerfettoProfiler:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.export()


def merge_ruccl_traces_to_perfetto(
    jsonl_paths: Iterable[str | Path],
    output_path: str | Path,
) -> Path:
    """Convert one or more ``ruCCL`` JSONL trace logs into a unified Perfetto ``.json`` file."""
    prof = PerfettoProfiler(output_path)
    prof.ingest_ruccl_jsonl(jsonl_paths)
    return prof.export()
