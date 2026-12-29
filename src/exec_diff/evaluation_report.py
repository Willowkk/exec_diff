"""Evaluation report structures and `BuildEvaluationReport` verifier (`evaluation_report.viba`)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .execution_data import (
    EvaluatorSpec,
    ExecResult,
    MetricId,
    MultiExecution,
    Pair,
    ThreadId,
    is_strict_number,
)
from .execution_matching import (
    ExecutionDistanceData,
    ExecutionDistanceValue,
    MatchedExecutionMatrix,
    validate_execution_distance_data,
    validate_matched_executions,
)
from .metric_types import (
    DotResult,
    MetricValue,
    ThreadDistanceEvidence,
    WeightedMetricSum,
)
from .metrics import weighted_metric_sum
from .registry import EvaluatorMethods
from .thread_matching import (
    ExecutionPairIndices,
    MatchedThreadMatrix,
    validate_matched_threads,
)

_RECON_TOL = 1e-12


@dataclass(frozen=True)
class ExecutionDistanceOutcome:
    """Outcome containing one distance and thread evidence, or an error."""

    tag: Literal["ok", "error"]
    value: ExecutionDistanceValue[ThreadDistanceEvidence] | None = None
    error: str | None = None

    @classmethod
    def ok(
        cls,
        value: ExecutionDistanceValue[ThreadDistanceEvidence],
    ) -> ExecutionDistanceOutcome:
        return cls(tag="ok", value=value, error=None)

    @classmethod
    def err(cls, message: str) -> ExecutionDistanceOutcome:
        return cls(tag="error", value=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.value is not None


@dataclass(frozen=True)
class ExecutionDistancesOutcome:
    """Outcome containing all execution-pair distances, or an error."""

    tag: Literal["ok", "error"]
    data: ExecutionDistanceData[ThreadDistanceEvidence] | None = None
    error: str | None = None

    @classmethod
    def ok(
        cls,
        data: ExecutionDistanceData[ThreadDistanceEvidence],
    ) -> ExecutionDistancesOutcome:
        return cls(tag="ok", data=data, error=None)

    @classmethod
    def err(cls, message: str) -> ExecutionDistancesOutcome:
        return cls(tag="error", data=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.data is not None


@dataclass(frozen=True)
class MetricComputation:
    """Single-metric computation before cross-metric total score aggregation."""

    metric_id: MetricId
    a_value: MetricValue
    b_value: MetricValue
    ab_value: MetricValue
    matched_threads: MatchedThreadMatrix
    matched_executions: MatchedExecutionMatrix
    distances: ExecutionDistanceData[ThreadDistanceEvidence]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "a_value": self.a_value.to_dict(),
            "b_value": self.b_value.to_dict(),
            "ab_value": self.ab_value.to_dict(),
            "matched_threads": self.matched_threads.to_dict(),
            "matched_executions": self.matched_executions.to_dict(),
            "distances": self.distances.to_dict(),
        }


@dataclass(frozen=True)
class MetricComputationOutcome:
    """Explicit outcome `Oneof`: `ok MetricComputation` or `error str`."""

    tag: Literal["ok", "error"]
    computation: MetricComputation | None = None
    error: str | None = None

    @classmethod
    def ok(cls, computation: MetricComputation) -> MetricComputationOutcome:
        return cls(tag="ok", computation=computation, error=None)

    @classmethod
    def err(cls, message: str) -> MetricComputationOutcome:
        return cls(tag="error", computation=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.computation is not None


@dataclass(frozen=True)
class TotalScores:
    """Three symmetric group-level total scores formed with fixed metric order and weights."""

    a_total_score: DotResult
    b_total_score: DotResult
    ab_total_score: DotResult

    def __post_init__(self) -> None:
        for name in ("a_total_score", "b_total_score", "ab_total_score"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(f"TotalScores.{name} must be finite in [0, 1], got {val!r}")
            object.__setattr__(self, name, val)

    def to_dict(self) -> dict[str, float]:
        return {
            "a_total_score": self.a_total_score,
            "b_total_score": self.b_total_score,
            "ab_total_score": self.ab_total_score,
        }


@dataclass(frozen=True)
class MetricEvaluation(MetricComputation):
    """Complete per-metric results plus shared `TotalScores`."""

    total_scores: TotalScores

    @classmethod
    def from_computation(
        cls,
        comp: MetricComputation,
        *,
        total_scores: TotalScores,
    ) -> MetricEvaluation:
        return cls(
            metric_id=comp.metric_id,
            a_value=comp.a_value,
            b_value=comp.b_value,
            ab_value=comp.ab_value,
            matched_threads=comp.matched_threads,
            matched_executions=comp.matched_executions,
            distances=comp.distances,
            total_scores=total_scores,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "a_value": self.a_value.to_dict(),
            "b_value": self.b_value.to_dict(),
            "ab_value": self.ab_value.to_dict(),
            "matched_threads": self.matched_threads.to_dict(),
            "matched_executions": self.matched_executions.to_dict(),
            "total_scores": self.total_scores.to_dict(),
            "distances": self.distances.to_dict(),
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Full symmetric ExecDiff report with shared matchings, per-metric results, and totals."""

    spec: EvaluatorSpec
    methods: EvaluatorMethods
    matched_threads: MatchedThreadMatrix
    matched_executions: MatchedExecutionMatrix
    metrics: Mapping[MetricId, MetricEvaluation]

    @property
    def total_scores(self) -> TotalScores:
        return self.metrics[self.spec.metric_ids[0]].total_scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "methods": self.methods.to_dict(),
            "total_scores": self.total_scores.to_dict(),
            "matched_threads": self.matched_threads.to_dict(),
            "matched_executions": self.matched_executions.to_dict(),
            "metrics": {
                metric_id: self.metrics[metric_id].to_dict() for metric_id in self.spec.metric_ids
            },
        }


@dataclass(frozen=True)
class EvaluationOutcome:
    """Top-level `Oneof`: either `ok EvaluationReport` or `error str`."""

    tag: Literal["ok", "error"]
    report: EvaluationReport | None = None
    error: str | None = None

    @classmethod
    def ok(cls, report: EvaluationReport) -> EvaluationOutcome:
        return cls(tag="ok", report=report, error=None)

    @classmethod
    def err(cls, message: str) -> EvaluationOutcome:
        return cls(tag="error", report=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.report is not None

    def to_dict(self) -> dict[str, Any]:
        if self.is_ok and self.report is not None:
            return {"ok": self.report.to_dict()}
        return {"error": self.error or "unknown error"}


def _verify_thread_evidence(
    entry: ExecutionDistanceValue[ThreadDistanceEvidence],
    row_1: tuple[ThreadId | None, ...],
    row_2: tuple[ThreadId | None, ...],
    *,
    where: str,
) -> str | None:
    ev = entry.evidence
    if not isinstance(ev, ThreadDistanceEvidence):
        return f"{where}: evidence must be ThreadDistanceEvidence, got {type(ev).__name__}"
    k = len(row_1)
    expected_pairs = tuple(Pair(first=row_1[c], second=row_2[c]) for c in range(k))
    if ev.thread_pairs != expected_pairs:
        return f"{where}: evidence.thread_pairs do not match shared thread_id_matrix rows"
    if len(ev.thread_values) != k:
        return f"{where}: evidence.thread_values length {len(ev.thread_values)} != {k}"

    active: list[float] = []
    for c in range(k):
        t1, t2 = row_1[c], row_2[c]
        val = ev.thread_values[c]
        if t1 is None and t2 is None:
            if val is not None:
                return f"{where} col {c}: both-None column must have None thread_value, got {val!r}"
            continue
        if val is None or not math.isfinite(val) or val < 0.0 or val > 1.0:
            return f"{where} col {c}: active thread_value must be finite in [0, 1], got {val!r}"
        if (t1 is None) != (t2 is None) and abs(val - 1.0) > _RECON_TOL:
            return f"{where} col {c}: one-sided unmatched thread must score 1.0, got {val!r}"
        active.append(val)

    expected_dist = math.fsum(active) / len(active) if active else 0.0
    if abs(entry.distance - expected_dist) > _RECON_TOL:
        return (
            f"{where}: distance {entry.distance!r} != arithmetic mean of active thread values "
            f"{expected_dist!r}"
        )
    return None


def build_evaluation_report(
    input_executions: MultiExecution[ExecResult],
    spec: EvaluatorSpec,
    methods: EvaluatorMethods,
    matched_threads: MatchedThreadMatrix,
    matched_executions: MatchedExecutionMatrix,
    metrics: Mapping[MetricId, MetricComputation],
    *,
    dot_fn: WeightedMetricSum = weighted_metric_sum,
) -> EvaluationOutcome:
    """Verify shared matchings, recompute averages from evidence, and compute `TotalScores`."""
    if not isinstance(input_executions, MultiExecution):
        return EvaluationOutcome.err(
            f"input must be MultiExecution, got {type(input_executions).__name__}"
        )
    if not isinstance(spec, EvaluatorSpec):
        return EvaluationOutcome.err(f"spec must be EvaluatorSpec, got {type(spec).__name__}")
    if not isinstance(methods, EvaluatorMethods):
        return EvaluationOutcome.err(
            f"methods must be EvaluatorMethods, got {type(methods).__name__}"
        )

    n = len(input_executions.a)
    if len(input_executions.b) != n or n < 2:
        return EvaluationOutcome.err(
            f"input must have equal group sizes N >= 2, got {n} and {len(input_executions.b)}"
        )

    if len(spec.metric_ids) == 0 or len(spec.metric_ids) != len(spec.weights):
        return EvaluationOutcome.err("Invalid spec: metric_ids/weights mismatch or empty")
    if len(set(spec.metric_ids)) != len(spec.metric_ids):
        return EvaluationOutcome.err("Invalid spec: metric_ids must be unique")
    clean_weights: list[float] = []
    for idx, weight in enumerate(spec.weights):
        if not is_strict_number(weight):
            return EvaluationOutcome.err(
                f"Invalid spec: weights[{idx}] must be a finite non-negative number"
            )
        fweight = float(weight)
        if not math.isfinite(fweight) or fweight < 0.0:
            return EvaluationOutcome.err(
                f"Invalid spec: weights[{idx}] must be finite and non-negative, got {weight!r}"
            )
        clean_weights.append(fweight)
    try:
        weight_sum = math.fsum(clean_weights)
    except OverflowError:
        return EvaluationOutcome.err("Invalid spec: weight sum is not representable")
    if not math.isclose(weight_sum, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return EvaluationOutcome.err("Invalid spec: weights must sum to 1.0")
    if set(metrics.keys()) != set(spec.metric_ids):
        return EvaluationOutcome.err(
            f"Metric keys {sorted(metrics.keys())} do not match spec.metric_ids "
            f"{sorted(spec.metric_ids)}"
        )

    t_val = validate_matched_threads(input_executions, matched_threads)
    if not t_val.is_ok:
        return EvaluationOutcome.err(t_val.error or "matched_threads validation failed")
    e_val = validate_matched_executions(input_executions, matched_executions)
    if not e_val.is_ok:
        return EvaluationOutcome.err(e_val.error or "matched_executions validation failed")

    tm = matched_threads.thread_id_matrix
    assignment_pairs = matched_executions.assignment.execution_pairs

    for metric_id in spec.metric_ids:
        comp = metrics[metric_id]
        if not isinstance(comp, MetricComputation):
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}] must be MetricComputation, got {type(comp).__name__}"
            )
        if comp.metric_id != metric_id:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].metric_id={comp.metric_id!r} mismatches key"
            )
        if comp.matched_threads != matched_threads:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].matched_threads differs from shared matched_threads"
            )
        if comp.matched_executions != matched_executions:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].matched_executions differs from shared matched_executions"
            )

        for label, mv in (
            ("a_value", comp.a_value),
            ("b_value", comp.b_value),
            ("ab_value", comp.ab_value),
        ):
            if not isinstance(mv, MetricValue) or mv.tag != "distance" or mv.unit is not None:
                return EvaluationOutcome.err(
                    f"metrics[{metric_id!r}].{label} must be unitless distance MetricValue, "
                    f"got {mv!r}"
                )

        d_val = validate_execution_distance_data(comp.distances)
        if not d_val.is_ok:
            return EvaluationOutcome.err(f"metrics[{metric_id!r}].distances invalid: {d_val.error}")
        if comp.distances.a_group.execution_count != n:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].distances execution_count "
                f"{comp.distances.a_group.execution_count} != {n}"
            )

        # Verify every per-thread evidence entry against shared matched_threads
        for i in range(n):
            for j in range(i + 1, n):
                key = ExecutionPairIndices(i, j)
                err_a = _verify_thread_evidence(
                    comp.distances.a_group.values[key],
                    tm.a[i],
                    tm.a[j],
                    where=f"metrics[{metric_id!r}].a_group({i},{j})",
                )
                if err_a is not None:
                    return EvaluationOutcome.err(err_a)
                err_b = _verify_thread_evidence(
                    comp.distances.b_group.values[key],
                    tm.b[i],
                    tm.b[j],
                    where=f"metrics[{metric_id!r}].b_group({i},{j})",
                )
                if err_b is not None:
                    return EvaluationOutcome.err(err_b)

        for i in range(n):
            for j in range(n):
                err_ab = _verify_thread_evidence(
                    comp.distances.cross_values[i][j],
                    tm.a[i],
                    tm.b[j],
                    where=f"metrics[{metric_id!r}].cross({i},{j})",
                )
                if err_ab is not None:
                    return EvaluationOutcome.err(err_ab)

        # Recompute a_value, b_value, and ab_value from distances and shared assignment
        pair_keys = [ExecutionPairIndices(i, j) for i in range(n) for j in range(i + 1, n)]
        expected_a = math.fsum(comp.distances.a_group.values[k].distance for k in pair_keys) / len(
            pair_keys
        )
        expected_b = math.fsum(comp.distances.b_group.values[k].distance for k in pair_keys) / len(
            pair_keys
        )
        expected_ab = (
            math.fsum(
                comp.distances.cross_values[p.first][p.second].distance for p in assignment_pairs
            )
            / n
        )
        if abs(comp.a_value.value - expected_a) > _RECON_TOL:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].a_value={comp.a_value.value!r} != "
                f"recomputed {expected_a!r}"
            )
        if abs(comp.b_value.value - expected_b) > _RECON_TOL:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].b_value={comp.b_value.value!r} != "
                f"recomputed {expected_b!r}"
            )
        if abs(comp.ab_value.value - expected_ab) > _RECON_TOL:
            return EvaluationOutcome.err(
                f"metrics[{metric_id!r}].ab_value={comp.ab_value.value!r} != "
                f"recomputed {expected_ab!r}"
            )

    weights = list(spec.weights)
    a_dot = dot_fn([metrics[mid].a_value for mid in spec.metric_ids], weights)
    if not a_dot.is_ok or a_dot.value is None:
        return EvaluationOutcome.err(a_dot.error or "a_total_score Dot failed")

    b_dot = dot_fn([metrics[mid].b_value for mid in spec.metric_ids], weights)
    if not b_dot.is_ok or b_dot.value is None:
        return EvaluationOutcome.err(b_dot.error or "b_total_score Dot failed")

    ab_dot = dot_fn([metrics[mid].ab_value for mid in spec.metric_ids], weights)
    if not ab_dot.is_ok or ab_dot.value is None:
        return EvaluationOutcome.err(ab_dot.error or "ab_total_score Dot failed")

    try:
        totals = TotalScores(
            a_total_score=a_dot.value,
            b_total_score=b_dot.value,
            ab_total_score=ab_dot.value,
        )
    except Exception as exc:
        return EvaluationOutcome.err(f"{type(exc).__name__}: {exc}")

    final_metrics: dict[MetricId, MetricEvaluation] = {
        metric_id: MetricEvaluation.from_computation(
            metrics[metric_id],
            total_scores=totals,
        )
        for metric_id in spec.metric_ids
    }
    return EvaluationOutcome.ok(
        EvaluationReport(
            spec=spec,
            methods=methods,
            matched_threads=matched_threads,
            matched_executions=matched_executions,
            metrics=final_metrics,
        )
    )
