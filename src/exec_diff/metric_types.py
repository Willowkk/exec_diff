"""Metric values, features, boundaries, cases, and outcome types."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from .execution_data import (
    ElementT,
    ExecResult,
    Pair,
    ThreadId,
    is_strict_int,
    is_strict_number,
    is_valid_element,
)

T = TypeVar("T")
U = TypeVar("U")
T_co = TypeVar("T_co", covariant=True)
ElemT = TypeVar("ElemT", bound=ElementT)
DotResult = float

MetricValueTag = Literal[
    "distance",
    "similarity",
    "bigger_is_better",
    "smaller_is_better",
]
VALID_METRIC_VALUE_TAGS: frozenset[str] = frozenset(
    {"distance", "similarity", "bigger_is_better", "smaller_is_better"}
)

ComparableFeatureTag = Literal[
    "set_feature",
    "seq_feature",
    "int_feature",
    "float_feature",
]
BuiltinCalcMetricName = Literal[
    "FeaturewiseGini",
    "StructuralDiff",
    "ScalarStddev",
    "ScalarCV",
]
BUILTIN_CALC_METRIC_NAMES: frozenset[str] = frozenset(
    {"FeaturewiseGini", "StructuralDiff", "ScalarStddev", "ScalarCV"}
)

BuiltinThreadFeatureSelectorName = Literal[
    "CallwatchStackCounts",
    "CallwatchStackSeq",
    "NsysTimeline",
]
BUILTIN_THREAD_FEATURE_SELECTOR_NAMES: frozenset[str] = frozenset(
    {"CallwatchStackCounts", "CallwatchStackSeq", "NsysTimeline"}
)

ThreadwiseComparableCaseTag = Literal[
    "a_and_b",
    "a",
    "b",
    "to_be_matched_a",
    "to_be_matched_b",
    "to_be_matched_a_and_b",
]
TO_BE_MATCHED_TAGS: frozenset[str] = frozenset(
    {"to_be_matched_a", "to_be_matched_b", "to_be_matched_a_and_b"}
)
ComparableCaseTag = Literal["thread_matched", "thread_unmatched"]


@dataclass(frozen=True)
class MetricValue:
    """Tagged metric value carrying range and optimization direction semantics."""

    tag: MetricValueTag
    value: float
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.tag not in VALID_METRIC_VALUE_TAGS:
            raise ValueError(f"Unsupported MetricValue tag: {self.tag!r}")
        if not is_strict_number(self.value):
            raise TypeError(
                f"MetricValue.value must be a finite number, got {type(self.value).__name__}"
            )
        numeric = float(self.value)
        if not math.isfinite(numeric):
            raise ValueError(f"MetricValue.value must be finite, got {self.value!r}")
        if self.tag in ("distance", "similarity"):
            if numeric < 0.0 or numeric > 1.0:
                raise ValueError(
                    f"MetricValue({self.tag!r}) must be within [0, 1], got {numeric!r}"
                )
        elif numeric < 0.0:
            raise ValueError(f"MetricValue({self.tag!r}) must be >= 0, got {numeric!r}")
        if self.unit is not None and not isinstance(self.unit, str):
            raise TypeError(f"MetricValue.unit must be str or None, got {type(self.unit).__name__}")
        object.__setattr__(self, "value", numeric)

    @property
    def prefers_smaller(self) -> bool:
        return self.tag in ("distance", "smaller_is_better")

    @classmethod
    def distance(cls, value: float) -> MetricValue:
        return cls(tag="distance", value=float(value))

    @classmethod
    def similarity(cls, value: float) -> MetricValue:
        return cls(tag="similarity", value=float(value))

    @classmethod
    def bigger_is_better(cls, value: float, *, unit: str | None = None) -> MetricValue:
        return cls(tag="bigger_is_better", value=float(value), unit=unit)

    @classmethod
    def smaller_is_better(cls, value: float, *, unit: str | None = None) -> MetricValue:
        return cls(tag="smaller_is_better", value=float(value), unit=unit)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"tag": self.tag, "value": self.value}
        if self.unit is not None:
            payload["unit"] = self.unit
        return payload


@dataclass(frozen=True)
class MultiSetFeature(Generic[T_co]):
    """Feature occurrence counts for a single thread; keys provide the feature set view."""

    elem2counts: Mapping[T_co, int]

    def __post_init__(self) -> None:
        if not isinstance(self.elem2counts, Mapping):
            raise TypeError("MultiSetFeature.elem2counts must be a mapping")
        copied_counts: dict[T_co, int] = {}
        for key, count in self.elem2counts.items():
            if not is_valid_element(key):
                raise TypeError(
                    f"MultiSetFeature key must be str or int (not bool), got {type(key).__name__}"
                )
            if not is_strict_int(count) or count < 1:
                raise ValueError(
                    f"MultiSetFeature count for {key!r} must be a positive int, got {count!r}"
                )
            copied_counts[key] = count
        object.__setattr__(self, "elem2counts", copied_counts)

    @property
    def features(self) -> frozenset[T_co]:
        return frozenset(self.elem2counts.keys())

    @staticmethod
    def from_counts(counts: Mapping[T, int]) -> MultiSetFeature[T]:
        return MultiSetFeature(elem2counts=dict(counts))

    @classmethod
    def empty(cls) -> MultiSetFeature[Any]:
        return cls(elem2counts={})


SetFeature = MultiSetFeature
SeqFeature = tuple[ElementT, ...]


@dataclass(frozen=True)
class ComparableFeature:
    """Single-thread intermediate comparable feature (`Oneof`)."""

    tag: ComparableFeatureTag
    value: MultiSetFeature[ElementT] | tuple[ElementT, ...] | int | float
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.unit is not None and not isinstance(self.unit, str):
            raise TypeError("ComparableFeature.unit must be str or None")

        if self.tag == "set_feature":
            if not isinstance(self.value, MultiSetFeature):
                raise TypeError(
                    f"set_feature requires MultiSetFeature, got {type(self.value).__name__}"
                )
        elif self.tag == "seq_feature":
            if not isinstance(self.value, (list, tuple)):
                raise TypeError(
                    f"seq_feature requires list or tuple, got {type(self.value).__name__}"
                )
            seq_tuple = tuple(self.value)
            for idx, item in enumerate(seq_tuple):
                if not is_valid_element(item):
                    raise TypeError(
                        f"seq_feature element at index {idx} must be str or int (not bool), "
                        f"got {type(item).__name__}"
                    )
            object.__setattr__(self, "value", seq_tuple)
        elif self.tag == "int_feature":
            if not is_strict_int(self.value):
                raise TypeError(
                    f"int_feature requires int (not bool), got {type(self.value).__name__}"
                )
            assert isinstance(self.value, int)
            if self.value < 0:
                raise ValueError(f"int_feature must be non-negative, got {self.value!r}")
        elif self.tag == "float_feature":
            if not is_strict_number(self.value):
                raise TypeError(
                    f"float_feature requires finite number, got {type(self.value).__name__}"
                )
            numeric = float(self.value)
            if not math.isfinite(numeric) or numeric < 0.0:
                raise ValueError(
                    f"float_feature must be finite and non-negative, got {self.value!r}"
                )
            object.__setattr__(self, "value", numeric)
        else:
            raise ValueError(f"Unsupported ComparableFeature tag: {self.tag!r}")

    @classmethod
    def set_feature(cls, feature: MultiSetFeature[ElemT]) -> ComparableFeature:
        return cls(tag="set_feature", value=feature)

    @classmethod
    def seq_feature(cls, sequence: Sequence[ElementT]) -> ComparableFeature:
        return cls(tag="seq_feature", value=tuple(sequence))

    @classmethod
    def int_feature(cls, value: int, *, unit: str | None = None) -> ComparableFeature:
        return cls(tag="int_feature", value=value, unit=unit)

    @classmethod
    def float_feature(cls, value: float, *, unit: str | None = None) -> ComparableFeature:
        return cls(tag="float_feature", value=value, unit=unit)


@dataclass(frozen=True)
class ThreadFeatureOutcome:
    """Explicit outcome `Oneof`: `ok ComparableFeature` or `error str`."""

    tag: Literal["ok", "error"]
    feature: ComparableFeature | None = None
    error: str | None = None

    @classmethod
    def ok(cls, feature: ComparableFeature) -> ThreadFeatureOutcome:
        return cls(tag="ok", feature=feature, error=None)

    @classmethod
    def err(cls, message: str) -> ThreadFeatureOutcome:
        return cls(tag="error", feature=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.feature is not None


@dataclass(frozen=True)
class MetricValueOutcome:
    """Explicit outcome `Oneof`: `ok MetricValue` or `error str`."""

    tag: Literal["ok", "error"]
    value: MetricValue | None = None
    error: str | None = None

    @classmethod
    def ok(cls, value: MetricValue) -> MetricValueOutcome:
        return cls(tag="ok", value=value, error=None)

    @classmethod
    def err(cls, message: str) -> MetricValueOutcome:
        return cls(tag="error", value=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.value is not None


@dataclass(frozen=True)
class DotOutcome:
    """Explicit weighted-sum outcome `Oneof`: `ok DotResult` or `error str`."""

    tag: Literal["ok", "error"]
    value: DotResult | None = None
    error: str | None = None

    @classmethod
    def ok(cls, value: DotResult) -> DotOutcome:
        return cls(tag="ok", value=float(value), error=None)

    @classmethod
    def err(cls, message: str) -> DotOutcome:
        return cls(tag="error", value=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.value is not None


@dataclass(frozen=True)
class MetricStatistics:
    """Arithmetic mean and population standard deviation on the metric's original scale."""

    mean: MetricValue
    stddev: float
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.to_dict(),
            "stddev": self.stddev,
            "count": self.count,
        }


@dataclass(frozen=True)
class MetricBoundary:
    """Pre-fixed output tag, empty-thread fallback, and unmatched-thread penalty."""

    empty_value: MetricValue
    unmatched_value: MetricValue | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.empty_value, MetricValue):
            raise TypeError(
                f"MetricBoundary.empty_value must be MetricValue, "
                f"got {type(self.empty_value).__name__}"
            )
        if self.unmatched_value is not None:
            if not isinstance(self.unmatched_value, MetricValue):
                raise TypeError(
                    f"MetricBoundary.unmatched_value must be MetricValue or None, "
                    f"got {type(self.unmatched_value).__name__}"
                )
            if self.unmatched_value.tag != self.empty_value.tag:
                raise ValueError(
                    f"MetricBoundary unmatched_value tag {self.unmatched_value.tag!r} "
                    f"must match empty_value tag {self.empty_value.tag!r}"
                )
            if self.unmatched_value.unit != self.empty_value.unit:
                raise ValueError(
                    f"MetricBoundary unmatched_value unit {self.unmatched_value.unit!r} "
                    f"must match empty_value unit {self.empty_value.unit!r}"
                )

    @classmethod
    def distance(cls, *, unit: str | None = None) -> MetricBoundary:
        return cls(
            empty_value=MetricValue(tag="distance", value=0.0, unit=unit),
            unmatched_value=MetricValue(tag="distance", value=1.0, unit=unit),
        )

    @classmethod
    def similarity(cls, *, unit: str | None = None) -> MetricBoundary:
        return cls(
            empty_value=MetricValue(tag="similarity", value=1.0, unit=unit),
            unmatched_value=MetricValue(tag="similarity", value=0.0, unit=unit),
        )

    @classmethod
    def unbounded(
        cls,
        empty_value: MetricValue,
        unmatched_value: MetricValue | None = None,
    ) -> MetricBoundary:
        return cls(empty_value=empty_value, unmatched_value=unmatched_value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "empty_value": self.empty_value.to_dict(),
            "unmatched_value": (
                self.unmatched_value.to_dict() if self.unmatched_value is not None else None
            ),
        }


SelectThreadFeature = Callable[[ExecResult, ThreadId], ThreadFeatureOutcome]
ThreadFeatureSelector = BuiltinThreadFeatureSelectorName | SelectThreadFeature
CustomMetric = Callable[[Sequence[ComparableFeature]], MetricValueOutcome]
CalcMetric = BuiltinCalcMetricName | CustomMetric
WeightedMetricSum = Callable[[Sequence[MetricValue], Sequence[float]], DotOutcome]


@dataclass(frozen=True)
class MetricFunction:
    """Single scoring metric contract: feature selector, two-sample distance, and boundary."""

    feature_selector: ThreadFeatureSelector
    calc_metric: CalcMetric
    boundary: MetricBoundary = MetricBoundary.distance()

    def to_dict(self) -> dict[str, Any]:
        selector_repr = (
            self.feature_selector
            if isinstance(self.feature_selector, str)
            else f"<custom:{getattr(self.feature_selector, '__name__', 'selector')}>"
        )
        calc_repr = (
            self.calc_metric
            if isinstance(self.calc_metric, str)
            else f"<custom:{getattr(self.calc_metric, '__name__', 'metric')}>"
        )
        return {
            "feature_selector": selector_repr,
            "calc_metric": calc_repr,
            "boundary": self.boundary.to_dict(),
        }


@dataclass(frozen=True)
class ThreadDistanceEvidence:
    """Per-thread distance evidence across K aligned columns for an execution pair."""

    thread_pairs: tuple[Pair[ThreadId | None], ...]
    thread_values: tuple[float | None, ...]

    def __init__(
        self,
        thread_pairs: Sequence[Pair[ThreadId | None]],
        thread_values: Sequence[float | None],
    ) -> None:
        pairs_tuple = tuple(thread_pairs)
        vals_tuple = tuple(None if v is None else float(v) for v in thread_values)
        if len(pairs_tuple) != len(vals_tuple):
            raise ValueError(
                f"ThreadDistanceEvidence length mismatch: {len(pairs_tuple)} != {len(vals_tuple)}"
            )
        object.__setattr__(self, "thread_pairs", pairs_tuple)
        object.__setattr__(self, "thread_values", vals_tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_pairs": [
                p.to_dict(lambda t: list(t) if t is not None else None) for p in self.thread_pairs
            ],
            "thread_values": list(self.thread_values),
        }


@dataclass(frozen=True)
class AAndB(Generic[T]):
    """Symmetric cross-group pair of corresponding thread features (`a`, `b`)."""

    a: T
    b: T

    def swapped(self) -> AAndB[T]:
        return AAndB(a=self.b, b=self.a)


@dataclass(frozen=True)
class ThreadwiseComparableCase(Generic[T]):
    """Per-column or pre-match thread comparison branch (`Oneof`)."""

    tag: ThreadwiseComparableCaseTag
    payload: AAndB[T | None] | tuple[T | None, ...] | Pair[T]

    @classmethod
    def a_and_b(cls, pair: AAndB[T | None]) -> ThreadwiseComparableCase[T]:
        return cls(tag="a_and_b", payload=pair)

    @classmethod
    def a(cls, items: Sequence[T | None]) -> ThreadwiseComparableCase[T]:
        return cls(tag="a", payload=tuple(items))

    @classmethod
    def b(cls, items: Sequence[T | None]) -> ThreadwiseComparableCase[T]:
        return cls(tag="b", payload=tuple(items))

    @classmethod
    def to_be_matched_a(cls, pair: Pair[T]) -> ThreadwiseComparableCase[T]:
        return cls(tag="to_be_matched_a", payload=pair)

    @classmethod
    def to_be_matched_b(cls, pair: Pair[T]) -> ThreadwiseComparableCase[T]:
        return cls(tag="to_be_matched_b", payload=pair)

    @classmethod
    def to_be_matched_a_and_b(cls, pair: Pair[T]) -> ThreadwiseComparableCase[T]:
        return cls(tag="to_be_matched_a_and_b", payload=pair)

    def as_group(self) -> tuple[T | None, ...]:
        if self.tag not in ("a", "b") or not isinstance(self.payload, tuple):
            raise TypeError(f"ThreadwiseComparableCase({self.tag!r}) is not a group branch")
        return self.payload

    def as_a_and_b(self) -> AAndB[T | None]:
        if self.tag != "a_and_b" or not isinstance(self.payload, AAndB):
            raise TypeError(f"ThreadwiseComparableCase({self.tag!r}) is not an a_and_b branch")
        return self.payload

    def as_pair(self) -> Pair[T]:
        if self.tag not in TO_BE_MATCHED_TAGS or not isinstance(self.payload, Pair):
            raise TypeError(
                f"ThreadwiseComparableCase({self.tag!r}) is not a to_be_matched pair branch"
            )
        return self.payload


@dataclass(frozen=True)
class ComparableCase(Generic[T]):
    """Top-level comparable case (`$thread_matched` columns or `$thread_unmatched` pair)."""

    tag: ComparableCaseTag
    payload: Mapping[int, ThreadwiseComparableCase[T]] | ThreadwiseComparableCase[T]

    @classmethod
    def thread_matched(
        cls,
        columns: Mapping[int, ThreadwiseComparableCase[T]],
    ) -> ComparableCase[T]:
        for col_idx, case in columns.items():
            if not is_strict_int(col_idx) or col_idx < 0:
                raise ValueError(f"Matched column index must be non-negative int, got {col_idx!r}")
            if not isinstance(case, ThreadwiseComparableCase):
                raise TypeError("thread_matched values must be ThreadwiseComparableCase")
            if case.tag in TO_BE_MATCHED_TAGS:
                raise ValueError(
                    f"thread_matched column {col_idx} cannot use pre-match branch {case.tag!r}"
                )
        return cls(tag="thread_matched", payload=dict(columns))

    @classmethod
    def thread_unmatched(cls, case: ThreadwiseComparableCase[T]) -> ComparableCase[T]:
        if not isinstance(case, ThreadwiseComparableCase):
            raise TypeError("thread_unmatched requires ThreadwiseComparableCase")
        if case.tag not in TO_BE_MATCHED_TAGS:
            raise ValueError(
                f"thread_unmatched requires a to_be_matched_* branch, got {case.tag!r}"
            )
        return cls(tag="thread_unmatched", payload=case)

    def as_thread_matched(self) -> Mapping[int, ThreadwiseComparableCase[T]]:
        if self.tag != "thread_matched" or not isinstance(self.payload, Mapping):
            raise TypeError(f"ComparableCase({self.tag!r}) is not thread_matched")
        return self.payload

    def as_thread_unmatched(self) -> ThreadwiseComparableCase[T]:
        if self.tag != "thread_unmatched" or not isinstance(self.payload, ThreadwiseComparableCase):
            raise TypeError(f"ComparableCase({self.tag!r}) is not thread_unmatched")
        return self.payload


@dataclass(frozen=True)
class FlattenedComparableCase(Generic[T]):
    """Flattened non-None items plus structural `ComparableCase[int]` index map."""

    data: tuple[T, ...]
    indexes: ComparableCase[int]


def _flatten_threadwise(
    case: ThreadwiseComparableCase[T],
    data: list[T],
) -> ThreadwiseComparableCase[int]:
    if case.tag in ("a", "b"):
        idx_list: list[int | None] = []
        for item in case.as_group():
            if item is None:
                idx_list.append(None)
            else:
                idx_list.append(len(data))
                data.append(item)
        return (
            ThreadwiseComparableCase.a(idx_list)
            if case.tag == "a"
            else ThreadwiseComparableCase.b(idx_list)
        )
    if case.tag == "a_and_b":
        ab = case.as_a_and_b()
        if ab.a is None:
            a_idx: int | None = None
        else:
            a_idx = len(data)
            data.append(ab.a)
        if ab.b is None:
            b_idx: int | None = None
        else:
            b_idx = len(data)
            data.append(ab.b)
        return ThreadwiseComparableCase.a_and_b(AAndB(a=a_idx, b=b_idx))

    pair = case.as_pair()
    first_idx = len(data)
    data.append(pair.first)
    second_idx = len(data)
    data.append(pair.second)
    return ThreadwiseComparableCase(tag=case.tag, payload=Pair(first=first_idx, second=second_idx))


def _unflatten_threadwise(
    data: Sequence[U],
    index_case: ThreadwiseComparableCase[int],
) -> ThreadwiseComparableCase[U]:
    if index_case.tag in ("a", "b"):
        restored: list[U | None] = [
            None if idx is None else data[idx] for idx in index_case.as_group()
        ]
        return (
            ThreadwiseComparableCase.a(restored)
            if index_case.tag == "a"
            else ThreadwiseComparableCase.b(restored)
        )
    if index_case.tag == "a_and_b":
        ab = index_case.as_a_and_b()
        return ThreadwiseComparableCase.a_and_b(
            AAndB(
                a=None if ab.a is None else data[ab.a],
                b=None if ab.b is None else data[ab.b],
            )
        )

    pair = index_case.as_pair()
    return ThreadwiseComparableCase(
        tag=index_case.tag,
        payload=Pair(first=data[pair.first], second=data[pair.second]),
    )


def flatten_comparable_case(case: ComparableCase[T]) -> FlattenedComparableCase[T]:
    """Flatten non-None items from `ComparableCase[T]`, preserving `None` positions in `indexes`."""
    data: list[T] = []
    if case.tag == "thread_matched":
        cols = case.as_thread_matched()
        idx_cols: dict[int, ThreadwiseComparableCase[int]] = {}
        for col_idx in sorted(cols):
            idx_cols[col_idx] = _flatten_threadwise(cols[col_idx], data)
        return FlattenedComparableCase(
            data=tuple(data),
            indexes=ComparableCase.thread_matched(idx_cols),
        )
    unmatched = case.as_thread_unmatched()
    idx_unmatched = _flatten_threadwise(unmatched, data)
    return FlattenedComparableCase(
        data=tuple(data),
        indexes=ComparableCase.thread_unmatched(idx_unmatched),
    )


def unflatten_comparable_case(
    data: Sequence[U],
    indexes: ComparableCase[int],
) -> ComparableCase[U]:
    """Restore a `ComparableCase[U]` from flattened `data` and `indexes`."""
    if indexes.tag == "thread_matched":
        idx_cols = indexes.as_thread_matched()
        restored_cols = {
            col_idx: _unflatten_threadwise(data, idx_cols[col_idx]) for col_idx in sorted(idx_cols)
        }
        return ComparableCase.thread_matched(restored_cols)
    return ComparableCase.thread_unmatched(
        _unflatten_threadwise(data, indexes.as_thread_unmatched())
    )
