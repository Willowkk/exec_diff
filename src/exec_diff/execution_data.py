"""Core execution data types matching `execution_data.viba`."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass
from typing import Any, Generic, Literal, TypeGuard, TypeVar

T = TypeVar("T")
U = TypeVar("U")
ElementT = str | int
ExecutionIndex = int
ThreadId = tuple[int, int]
NsysTimelineData = tuple[str, ...]
MetricId = str


def is_strict_int(value: Any) -> TypeGuard[int]:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_number(value: Any) -> TypeGuard[int | float]:
    """Return True if value is an int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_valid_element(value: Any) -> bool:
    """Return True if value is a valid set/sequence element (`str | int`, excluding bool)."""
    return isinstance(value, str) or is_strict_int(value)


def is_valid_thread_id(value: Any) -> TypeGuard[ThreadId]:
    """Return True if value is a `(pid, tid)` pair of strict ints."""
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and is_strict_int(value[0])
        and is_strict_int(value[1])
    )


def format_thread_id(thread_id: ThreadId) -> str:
    """Format a `(pid, tid)` tuple as canonical JSON key `'pid:tid'`."""
    if not is_valid_thread_id(thread_id):
        raise TypeError(f"Expected ThreadId (int, int), got {thread_id!r}")
    return f"{thread_id[0]}:{thread_id[1]}"


def parse_thread_id(raw: Any) -> ThreadId:
    """Parse a `ThreadId` from `(pid, tid)`, `[pid, tid]`, `{'pid', 'tid'}`, or `'pid:tid'`."""
    if isinstance(raw, (tuple, list)):
        if len(raw) != 2 or not is_strict_int(raw[0]) or not is_strict_int(raw[1]):
            raise ValueError(f"ThreadId sequence must be [int, int], got {raw!r}")
        return (raw[0], raw[1])
    if isinstance(raw, Mapping):
        pid = raw.get("pid")
        tid = raw.get("tid")
        if not is_strict_int(pid) or not is_strict_int(tid):
            raise ValueError(f"ThreadId mapping must have int 'pid' and 'tid', got {raw!r}")
        return (pid, tid)
    if isinstance(raw, str):
        parts = raw.strip().split(":")
        if len(parts) == 2:
            try:
                return (int(parts[0]), int(parts[1]))
            except ValueError as exc:
                raise ValueError(f"Invalid ThreadId string {raw!r}") from exc
    raise ValueError(f"Invalid ThreadId representation: {raw!r}")


def canonical_value_key(obj: Any) -> str:
    """Deterministic total-order canonical string signature for arbitrary domain objects."""
    if obj is None:
        return "N"
    if isinstance(obj, bool):
        return f"B:{int(obj)}"
    if isinstance(obj, int):
        return f"I:{obj}"
    if isinstance(obj, float):
        if math.isnan(obj):
            return "F:nan"
        return f"F:{obj!r}"
    if isinstance(obj, str):
        return f"S:{len(obj)}:{obj}"
    if isinstance(obj, (list, tuple)):
        inner = ",".join(canonical_value_key(item) for item in obj)
        return f"L:[{inner}]"
    if isinstance(obj, Mapping):
        pairs = sorted((canonical_value_key(k), canonical_value_key(v)) for k, v in obj.items())
        inner = ",".join(f"{k}={v}" for k, v in pairs)
        return f"M:{{{inner}}}"
    if is_dataclass(obj) and not isinstance(obj, type):
        cls_name = f"{type(obj).__module__}.{type(obj).__qualname__}"
        fields_str = ",".join(
            f"{name}={canonical_value_key(getattr(obj, name))}"
            for name in sorted(obj.__dataclass_fields__)
        )
        return f"D:{cls_name}({fields_str})"
    return f"R:{type(obj).__qualname__}:{obj!r}"


@dataclass(frozen=True)
class Pair(Generic[T]):
    """Ordered pair of homogeneous elements (`first`, `second`)."""

    first: T
    second: T

    def to_dict(
        self,
        serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        fn = serializer if serializer is not None else lambda x: x
        return {"first": fn(self.first), "second": fn(self.second)}


@dataclass(frozen=True)
class MultiExecution(Generic[T]):
    """Symmetric A/B multi-execution groups (`len(a) == len(b) >= 2`)."""

    a: tuple[T, ...]
    b: tuple[T, ...]

    def __init__(self, a: Sequence[T], b: Sequence[T]) -> None:
        object.__setattr__(self, "a", tuple(a))
        object.__setattr__(self, "b", tuple(b))

    def swapped(self) -> MultiExecution[T]:
        """Return a new `MultiExecution` with groups `a` and `b` exchanged."""
        return MultiExecution(a=self.b, b=self.a)

    def to_dict(
        self,
        serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        fn = serializer if serializer is not None else lambda x: x
        return {
            "a": [fn(item) for item in self.a],
            "b": [fn(item) for item in self.b],
        }


@dataclass(frozen=True)
class CallwatchThreadData:
    """Prepared per-thread callwatch features (`stack_counts` consistent with `stack_seq`)."""

    stack_counts: Mapping[str, int]
    stack_seq: tuple[str, ...]

    def __init__(
        self,
        stack_counts: Mapping[str, int],
        stack_seq: Sequence[str],
    ) -> None:
        if not isinstance(stack_counts, Mapping):
            raise TypeError("CallwatchThreadData.stack_counts must be a mapping")
        if not isinstance(stack_seq, (list, tuple)):
            raise TypeError("CallwatchThreadData.stack_seq must be a list or tuple")

        clean_counts: dict[str, int] = {}
        for stack_key, count in stack_counts.items():
            if not isinstance(stack_key, str) or not stack_key:
                raise ValueError(
                    f"CallwatchThreadData stack key must be non-empty str, got {stack_key!r}"
                )
            if not is_strict_int(count) or count < 1:
                raise ValueError(
                    f"CallwatchThreadData count for {stack_key!r} must be positive int, "
                    f"got {count!r}"
                )
            clean_counts[stack_key] = count

        clean_seq = tuple(stack_seq)
        for idx, item in enumerate(clean_seq):
            if not isinstance(item, str) or not item:
                raise ValueError(
                    f"CallwatchThreadData.stack_seq[{idx}] must be non-empty str, got {item!r}"
                )

        seq_counter = dict(Counter(clean_seq))
        if seq_counter != clean_counts:
            raise ValueError(
                "CallwatchThreadData invariant violated: stack_seq counts must equal "
                f"stack_counts (seq={seq_counter!r}, counts={clean_counts!r})"
            )

        object.__setattr__(self, "stack_counts", clean_counts)
        object.__setattr__(self, "stack_seq", clean_seq)

    @classmethod
    def from_stack_seq(cls, stack_seq: Sequence[str]) -> CallwatchThreadData:
        """Build `CallwatchThreadData` directly from a full ordered stack sequence."""
        seq_tuple = tuple(stack_seq)
        return cls(stack_counts=dict(Counter(seq_tuple)), stack_seq=seq_tuple)

    @classmethod
    def empty(cls) -> CallwatchThreadData:
        """Represent a genuine empty thread with zero recorded calls."""
        return cls(stack_counts={}, stack_seq=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "stack_counts": dict(self.stack_counts),
            "stack_seq": list(self.stack_seq),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CallwatchThreadData:
        if not isinstance(data, Mapping):
            raise TypeError("CallwatchThreadData must be a mapping")
        if "stack_counts" not in data or "stack_seq" not in data:
            raise ValueError("CallwatchThreadData requires 'stack_counts' and 'stack_seq'")
        return cls(stack_counts=data["stack_counts"], stack_seq=data["stack_seq"])


@dataclass(frozen=True)
class CallwatchData:
    """Prepared per-thread callwatch features for a single execution."""

    thread_id2stack_sets: Mapping[ThreadId, CallwatchThreadData]

    def __init__(
        self,
        thread_id2stack_sets: Mapping[ThreadId, CallwatchThreadData],
    ) -> None:
        if not isinstance(thread_id2stack_sets, Mapping):
            raise TypeError("CallwatchData.thread_id2stack_sets must be a mapping")
        clean: dict[ThreadId, CallwatchThreadData] = {}
        for tid, tdata in thread_id2stack_sets.items():
            if not is_valid_thread_id(tid):
                raise TypeError(f"CallwatchData key must be ThreadId (int, int), got {tid!r}")
            if not isinstance(tdata, CallwatchThreadData):
                raise TypeError(
                    f"CallwatchData value for {tid!r} must be CallwatchThreadData, "
                    f"got {type(tdata).__name__}"
                )
            clean[tid] = tdata
        object.__setattr__(self, "thread_id2stack_sets", clean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id2stack_sets": {
                format_thread_id(tid): self.thread_id2stack_sets[tid].to_dict()
                for tid in sorted(self.thread_id2stack_sets)
            }
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CallwatchData:
        if not isinstance(data, Mapping) or "thread_id2stack_sets" not in data:
            raise ValueError("CallwatchData requires 'thread_id2stack_sets'")
        raw_map = data["thread_id2stack_sets"]
        parsed: dict[ThreadId, CallwatchThreadData] = {}
        if isinstance(raw_map, Mapping):
            for raw_tid, raw_tdata in raw_map.items():
                tid = parse_thread_id(raw_tid)
                if tid in parsed:
                    raise ValueError(f"Duplicate ThreadId {tid!r} in CallwatchData")
                parsed[tid] = CallwatchThreadData.from_dict(raw_tdata)
        elif isinstance(raw_map, list):
            for idx, entry in enumerate(raw_map):
                if not isinstance(entry, Mapping) or "thread_id" not in entry:
                    raise ValueError(f"CallwatchData entry[{idx}] missing 'thread_id'")
                tid = parse_thread_id(entry["thread_id"])
                if tid in parsed:
                    raise ValueError(f"Duplicate ThreadId {tid!r} in CallwatchData")
                parsed[tid] = CallwatchThreadData.from_dict(entry)
        else:
            raise TypeError("CallwatchData.thread_id2stack_sets must be a mapping or list")
        return cls(thread_id2stack_sets=parsed)


@dataclass(frozen=True)
class NsysRowId:
    """Single-execution nsys row identifier (`Oneof`: `$thread_id ThreadId | $raw_row_uid int`)."""

    tag: Literal["thread_id", "raw_row_uid"]
    value: ThreadId | int

    def __post_init__(self) -> None:
        if self.tag == "thread_id":
            if not is_valid_thread_id(self.value):
                raise TypeError(
                    f"NsysRowId('thread_id') requires ThreadId (int, int), got {self.value!r}"
                )
        elif self.tag == "raw_row_uid":
            if not is_strict_int(self.value):
                raise TypeError(f"NsysRowId('raw_row_uid') requires strict int, got {self.value!r}")
        else:
            raise ValueError(f"Unsupported NsysRowId tag: {self.tag!r}")

    @classmethod
    def thread_id(cls, pid: int, tid: int) -> NsysRowId:
        return cls(tag="thread_id", value=(pid, tid))

    @classmethod
    def from_thread_id(cls, tid: ThreadId) -> NsysRowId:
        return cls(tag="thread_id", value=tid)

    @classmethod
    def raw_row_uid(cls, uid: int) -> NsysRowId:
        return cls(tag="raw_row_uid", value=uid)

    def as_thread_id(self) -> ThreadId | None:
        if self.tag == "thread_id" and isinstance(self.value, tuple):
            return self.value
        return None

    def to_key(self) -> str:
        if self.tag == "thread_id":
            assert isinstance(self.value, tuple)
            return f"thread:{self.value[0]}:{self.value[1]}"
        assert isinstance(self.value, int)
        return f"raw:{self.value}"

    def sort_key(self) -> tuple[int, int, int]:
        if self.tag == "thread_id":
            assert isinstance(self.value, tuple)
            return (0, self.value[0], self.value[1])
        assert isinstance(self.value, int)
        return (1, self.value, 0)

    @classmethod
    def from_key(cls, raw: Any) -> NsysRowId:
        if isinstance(raw, NsysRowId):
            return raw
        if isinstance(raw, Mapping):
            has_tid = "thread_id" in raw
            has_raw = "raw_row_uid" in raw
            if has_tid == has_raw:
                raise ValueError(
                    f"NsysRowId object must specify exactly one of 'thread_id' or 'raw_row_uid': "
                    f"{raw!r}"
                )
            if has_tid:
                return cls.from_thread_id(parse_thread_id(raw["thread_id"]))
            uid = raw["raw_row_uid"]
            if not is_strict_int(uid):
                raise ValueError(f"NsysRowId.raw_row_uid must be int, got {uid!r}")
            return cls.raw_row_uid(uid)
        if isinstance(raw, str):
            s = raw.strip()
            if s.startswith("thread:"):
                return cls.from_thread_id(parse_thread_id(s[len("thread:") :]))
            if s.startswith("raw:"):
                try:
                    return cls.raw_row_uid(int(s[len("raw:") :]))
                except ValueError as exc:
                    raise ValueError(f"Invalid NsysRowId raw key: {raw!r}") from exc
            return cls.from_thread_id(parse_thread_id(s))
        raise ValueError(f"Invalid NsysRowId representation: {raw!r}")


@dataclass(frozen=True)
class NsysData:
    """Prepared per-row nsys timeline data for a single execution."""

    row2timeline_data: Mapping[NsysRowId, NsysTimelineData]

    def __init__(
        self,
        row2timeline_data: Mapping[NsysRowId, Sequence[str]],
    ) -> None:
        if not isinstance(row2timeline_data, Mapping):
            raise TypeError("NsysData.row2timeline_data must be a mapping")
        clean: dict[NsysRowId, NsysTimelineData] = {}
        for row_id, seq in row2timeline_data.items():
            if not isinstance(row_id, NsysRowId):
                raise TypeError(f"NsysData key must be NsysRowId, got {type(row_id).__name__}")
            if not isinstance(seq, (list, tuple)):
                raise TypeError(
                    f"NsysData timeline for {row_id!r} must be a list or tuple, "
                    f"got {type(seq).__name__}"
                )
            seq_tuple = tuple(seq)
            for idx, item in enumerate(seq_tuple):
                if not isinstance(item, str) or not item:
                    raise ValueError(
                        f"NsysData timeline[{idx}] for {row_id!r} must be non-empty str, "
                        f"got {item!r}"
                    )
            clean[row_id] = seq_tuple
        object.__setattr__(self, "row2timeline_data", clean)

    def thread_timelines(self) -> dict[ThreadId, NsysTimelineData]:
        """Return only physical `$thread_id` rows (excluding `$raw_row_uid` reference rows)."""
        result: dict[ThreadId, NsysTimelineData] = {}
        for row_id, seq in self.row2timeline_data.items():
            tid = row_id.as_thread_id()
            if tid is not None:
                result[tid] = seq
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "row2timeline_data": {
                row_id.to_key(): list(self.row2timeline_data[row_id])
                for row_id in sorted(self.row2timeline_data, key=lambda r: r.sort_key())
            }
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NsysData:
        if not isinstance(data, Mapping) or "row2timeline_data" not in data:
            raise ValueError("NsysData requires 'row2timeline_data'")
        raw_map = data["row2timeline_data"]
        parsed: dict[NsysRowId, Sequence[str]] = {}
        if isinstance(raw_map, Mapping):
            for raw_key, raw_seq in raw_map.items():
                row_id = NsysRowId.from_key(raw_key)
                if row_id in parsed:
                    raise ValueError(f"Duplicate NsysRowId {row_id!r} in NsysData")
                parsed[row_id] = raw_seq
        elif isinstance(raw_map, list):
            for idx, entry in enumerate(raw_map):
                if (
                    not isinstance(entry, Mapping)
                    or "row_id" not in entry
                    or "timeline" not in entry
                ):
                    raise ValueError(f"NsysData entry[{idx}] requires 'row_id' and 'timeline'")
                row_id = NsysRowId.from_key(entry["row_id"])
                if row_id in parsed:
                    raise ValueError(f"Duplicate NsysRowId {row_id!r} in NsysData")
                parsed[row_id] = entry["timeline"]
        else:
            raise TypeError("NsysData.row2timeline_data must be a mapping or list")
        return cls(row2timeline_data=parsed)


@dataclass(frozen=True)
class ExecResult:
    """Product of execution-data mixins (`CallwatchExecMixin * NsysExecMixin`)."""

    callwatch: CallwatchData
    nsys: NsysData
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.callwatch, CallwatchData):
            raise TypeError(
                f"ExecResult.callwatch must be CallwatchData, got {type(self.callwatch).__name__}"
            )
        if not isinstance(self.nsys, NsysData):
            raise TypeError(f"ExecResult.nsys must be NsysData, got {type(self.nsys).__name__}")
        if not isinstance(self.extra, Mapping):
            raise TypeError("ExecResult.extra must be a mapping")

    def candidate_thread_ids(self) -> tuple[ThreadId, ...]:
        """Return sorted union of callwatch thread keys and nsys `$thread_id` row keys."""
        tids: set[ThreadId] = set(self.callwatch.thread_id2stack_sets.keys())
        tids.update(self.nsys.thread_timelines().keys())
        return tuple(sorted(tids))

    def canonical_signature(self) -> str:
        """Deterministic total-order signature covering callwatch, nsys, and extra fields."""
        return canonical_value_key(
            (
                self.callwatch.to_dict(),
                self.nsys.to_dict(),
                self.extra,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "callwatch": self.callwatch.to_dict(),
            "nsys": self.nsys.to_dict(),
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecResult:
        if not isinstance(data, Mapping):
            raise TypeError("ExecResult must be a mapping")
        for key in ("callwatch", "nsys"):
            if key not in data:
                raise ValueError(f"ExecResult missing required field {key!r}")
        extra_raw = data.get("extra", {})
        if not isinstance(extra_raw, Mapping):
            raise TypeError("ExecResult.extra must be a mapping")
        return cls(
            callwatch=CallwatchData.from_dict(data["callwatch"]),
            nsys=NsysData.from_dict(data["nsys"]),
            extra=dict(extra_raw),
        )


def group_canonical_signature(executions: Sequence[ExecResult]) -> tuple[str, ...]:
    """Deterministic total-order signature of an execution group."""
    return tuple(item.canonical_signature() for item in executions)


def multi_execution_exec_result_from_dict(
    data: Mapping[str, Any],
) -> MultiExecution[ExecResult]:
    """Deserialize `MultiExecution[ExecResult]` from a JSON object with keys `a` and `b`."""
    if not isinstance(data, Mapping):
        raise TypeError("MultiExecution must be a mapping")
    a_raw = data.get("a")
    b_raw = data.get("b")
    if not isinstance(a_raw, list) or not isinstance(b_raw, list):
        raise TypeError("MultiExecution requires list fields 'a' and 'b'")
    return MultiExecution(
        a=[ExecResult.from_dict(item) for item in a_raw],
        b=[ExecResult.from_dict(item) for item in b_raw],
    )


@dataclass(frozen=True)
class EvaluatorSpec:
    """Immutable pre-evaluation metric order and weights."""

    metric_ids: tuple[MetricId, ...]
    weights: tuple[float, ...]

    def __init__(self, metric_ids: Sequence[MetricId], weights: Sequence[float]) -> None:
        object.__setattr__(self, "metric_ids", tuple(metric_ids))
        object.__setattr__(self, "weights", tuple(weights))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_ids": list(self.metric_ids),
            "weights": list(self.weights),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluatorSpec:
        if not isinstance(data, Mapping):
            raise TypeError("EvaluatorSpec must be a mapping")
        metric_ids = data.get("metric_ids")
        weights = data.get("weights")
        if not isinstance(metric_ids, list) or not isinstance(weights, list):
            raise TypeError("EvaluatorSpec requires list fields 'metric_ids' and 'weights'")
        return cls(metric_ids=metric_ids, weights=weights)


@dataclass(frozen=True)
class ValidationResult:
    """Input validation `Oneof`: either `ok` or `error` with the first failure reason."""

    tag: Literal["ok", "error"]
    error: str | None = None

    @classmethod
    def ok(cls) -> ValidationResult:
        return cls(tag="ok", error=None)

    @classmethod
    def err(cls, message: str) -> ValidationResult:
        return cls(tag="error", error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok"
