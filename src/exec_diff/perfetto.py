"""Dual-track Perfetto Chrome-Trace exporter for symmetric A vs B visual inspection.

Generates `.json.gz` files directly openable at https://ui.perfetto.dev showing aligned
Execution A and Execution B canonical CUDA Runtime API timelines (full span or zoom window).
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters.nsys import (
    CANONICAL_CUDA_RUNTIME_APIS,
    _extract_cupti_timed_events,
    canonicalize_cuda_api_name,
    export_nsys_rep_to_sqlite,
)


@dataclass(frozen=True)
class PerfettoExportSummary:
    """Summary metadata for an exported Perfetto dual-track trace."""

    output_path: str
    a_events: int
    b_events: int
    a_span_ms: float
    b_span_ms: float
    zoom_start_idx: int | None = None
    zoom_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "a_events": self.a_events,
            "b_events": self.b_events,
            "a_span_ms": round(self.a_span_ms, 3),
            "b_span_ms": round(self.b_span_ms, 3),
            "zoom_start_idx": self.zoom_start_idx,
            "zoom_count": self.zoom_count,
        }


def _load_timed_canonical_events(
    path: str | Path,
    *,
    rank_index: int = 0,
) -> list[tuple[float, float, str]]:
    """Return chronologically sorted `(rel_start_us, dur_us, canonical_api)` events."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Trace file not found: {p}")

    lower = p.name.lower()
    if lower.endswith((".jsonl", ".jsonl.gz")):
        return _load_timed_jsonl(p)

    if lower.endswith(".nsys-rep"):
        p = export_nsys_rep_to_sqlite(p)

    conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        has_sids = "StringIds" in tables
        cupti_cnt = 0
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and has_sids:
            row = conn.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()
            cupti_cnt = int(row[0]) if row is not None else 0

        raw_timed: list[tuple[int, int, str]] = []
        if cupti_cnt > 0:
            _pid, timed = _extract_cupti_timed_events(
                conn,
                tables=tables,
                target_pid=None,
                rank_index=rank_index,
                allowed_apis=CANONICAL_CUDA_RUNTIME_APIS,
            )
            raw_timed = [(st, dur, cname) for st, dur, _tid, cname in timed]
        elif "NVTX_EVENTS" in tables:
            nv_cols = {r[1] for r in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
            et_filter = "AND eventType = 59" if "eventType" in nv_cols else ""
            pid_rows = conn.execute(
                f"""
                SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
                FROM NVTX_EVENTS
                WHERE globalTid IS NOT NULL AND start IS NOT NULL {et_filter}
                GROUP BY pid
                ORDER BY cnt DESC
                """
            ).fetchall()
            active = sorted(int(r[0]) for r in pid_rows if int(r[1]) > 5)
            if not active and pid_rows:
                active = [int(pid_rows[0][0])]
            if not active:
                return []
            target_pid = active[min(rank_index, len(active) - 1)]

            et_alias = "AND n.eventType = 59" if "eventType" in nv_cols else ""
            end_expr = "COALESCE(n.end, n.start + 1000)" if "end" in nv_cols else "n.start + 1000"
            if has_sids:
                rows = conn.execute(
                    f"""
                    SELECT n.start, {end_expr}, COALESCE(n.text, s.value)
                    FROM NVTX_EVENTS n
                    LEFT JOIN StringIds s ON n.textId = s.id
                    WHERE ((n.globalTid >> 24) & 16777215) = ?
                      AND n.start IS NOT NULL {et_alias}
                    ORDER BY n.start ASC
                    """,
                    (target_pid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT start, {end_expr.replace("n.", "")}, text
                    FROM NVTX_EVENTS
                    WHERE ((globalTid >> 24) & 16777215) = ?
                      AND start IS NOT NULL {et_filter}
                    ORDER BY start ASC
                    """,
                    (target_pid,),
                ).fetchall()
            for st, en, lbl in rows:
                if not lbl:
                    continue
                cname = canonicalize_cuda_api_name(str(lbl))
                if cname in CANONICAL_CUDA_RUNTIME_APIS:
                    dur = max(int(en) - int(st), 1000)
                    raw_timed.append((int(st), dur, cname))
    finally:
        conn.close()

    if not raw_timed:
        return []
    t0 = raw_timed[0][0]
    return [((st - t0) / 1000.0, max(dur / 1000.0, 1.0), cname) for st, dur, cname in raw_timed]


def _load_timed_jsonl(path: Path) -> list[tuple[float, float, str]]:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    raw_items: list[tuple[float, float, str, str | None]] = []
    has_cuda_runtime_stream = False
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            raw_api = obj.get("api") or obj.get("name")
            if not isinstance(raw_api, str) or not raw_api:
                continue
            cname = canonicalize_cuda_api_name(raw_api)
            if cname not in CANONICAL_CUDA_RUNTIME_APIS:
                continue
            t_raw = obj.get("t_us", obj.get("ts", 0.0))
            dur_raw = obj.get("dur_us", obj.get("dur", 5.0))
            t_us = float(t_raw) if isinstance(t_raw, (int, float)) else 0.0
            dur_us = max(float(dur_raw) if isinstance(dur_raw, (int, float)) else 5.0, 1.0)
            stream_raw = obj.get("stream")
            stream_name = str(stream_raw) if isinstance(stream_raw, str) else None
            if stream_name == "cuda_runtime":
                has_cuda_runtime_stream = True
            raw_items.append((t_us, dur_us, cname, stream_name))
    events = [
        (t, d, name)
        for t, d, name, sname in raw_items
        if (not has_cuda_runtime_stream) or sname == "cuda_runtime"
    ]
    if not events:
        return []
    events.sort(key=lambda item: item[0])
    t0 = events[0][0]
    return [(t - t0, d, name) for t, d, name in events]


def export_perfetto_comparison(
    trace_a_path: str | Path,
    trace_b_path: str | Path,
    output_path: str | Path,
    *,
    label_a: str = "Execution A",
    label_b: str = "Execution B",
    zoom_start_idx: int | None = None,
    zoom_count: int | None = None,
    min_visual_dur_us: float = 20.0,
) -> PerfettoExportSummary:
    """Export paired A and B traces into a dual-track Perfetto `.json.gz`."""
    if (zoom_start_idx is None) != (zoom_count is None):
        raise ValueError("zoom_start_idx and zoom_count must be provided together")
    if zoom_start_idx is not None:
        if (
            not isinstance(zoom_start_idx, int)
            or isinstance(zoom_start_idx, bool)
            or zoom_start_idx < 0
        ):
            raise ValueError("zoom_start_idx must be a non-negative integer")
        if not isinstance(zoom_count, int) or isinstance(zoom_count, bool) or zoom_count <= 0:
            raise ValueError("zoom_count must be a positive integer")

    ev_a = _load_timed_canonical_events(trace_a_path)
    ev_b = _load_timed_canonical_events(trace_b_path)

    if zoom_start_idx is not None and zoom_count is not None:
        end_idx = zoom_start_idx + zoom_count
        ev_a = ev_a[zoom_start_idx:end_idx]
        ev_b = ev_b[zoom_start_idx:end_idx]
        if ev_a:
            t0_a = ev_a[0][0]
            ev_a = [(t - t0_a, d, n) for t, d, n in ev_a]
        if ev_b:
            t0_b = ev_b[0][0]
            ev_b = [(t - t0_b, d, n) for t, d, n in ev_b]

    trace_events: list[dict[str, Any]] = [
        {"ph": "M", "pid": 1, "tid": 10, "name": "process_name", "args": {"name": label_a}},
        {
            "ph": "M",
            "pid": 1,
            "tid": 10,
            "name": "thread_name",
            "args": {"name": f"CUDA Runtime API ({len(ev_a):,} calls)"},
        },
        {"ph": "M", "pid": 2, "tid": 10, "name": "process_name", "args": {"name": label_b}},
        {
            "ph": "M",
            "pid": 2,
            "tid": 10,
            "name": "thread_name",
            "args": {"name": f"CUDA Runtime API ({len(ev_b):,} calls)"},
        },
    ]

    for pid, seq in ((1, ev_a), (2, ev_b)):
        for ts_us, dur_us, name in seq:
            trace_events.append(
                {
                    "ph": "X",
                    "pid": pid,
                    "tid": 10,
                    "ts": round(ts_us, 1),
                    "dur": round(max(dur_us, min_visual_dur_us), 1),
                    "name": name,
                    "cat": "cuda_runtime",
                }
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"traceEvents": trace_events}, separators=(",", ":")).encode("utf-8")
    if out.name.lower().endswith(".gz"):
        with gzip.open(out, "wb") as gz:
            gz.write(payload)
    else:
        out.write_bytes(payload)

    a_span_ms = (ev_a[-1][0] / 1000.0) if ev_a else 0.0
    b_span_ms = (ev_b[-1][0] / 1000.0) if ev_b else 0.0
    return PerfettoExportSummary(
        output_path=str(out),
        a_events=len(ev_a),
        b_events=len(ev_b),
        a_span_ms=a_span_ms,
        b_span_ms=b_span_ms,
        zoom_start_idx=zoom_start_idx,
        zoom_count=zoom_count,
    )
