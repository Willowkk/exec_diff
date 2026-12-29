"""Runtime input validation (`ValidateEvaluationInputs`) per `exec_diff.viba`."""

from __future__ import annotations

import math
import posixpath
from collections import Counter
from pathlib import Path, PurePosixPath

from .execution_data import (
    CallwatchData,
    CallwatchThreadData,
    EvaluatorSpec,
    ExecResult,
    MetricId,
    MultiExecution,
    NsysData,
    NsysRowId,
    ValidationResult,
    is_strict_int,
    is_strict_number,
    is_valid_thread_id,
)
from .execution_matching import (
    BUILTIN_EXECUTION_MATCHER_NAMES,
    DEFAULT_EXECUTION_MATCHER_NAME,
)
from .metric_types import (
    BUILTIN_CALC_METRIC_NAMES,
    BUILTIN_THREAD_FEATURE_SELECTOR_NAMES,
    MetricBoundary,
    MetricFunction,
)
from .registry import EvaluatorMethods
from .thread_matching import (
    BUILTIN_THREAD_MATCHER_NAMES,
    DEFAULT_THREAD_MATCHER_NAME,
)

WEIGHT_SUM_ABS_TOL = 1e-9
_BOUNDARY_TOL = 1e-12


def normalize_relative_path(raw_path: str, *, field_name: str) -> str:
    """Validate and normalize a relative file path without allowing parent traversal."""
    if not isinstance(raw_path, str):
        raise ValueError(f"{field_name} must be a str, got {type(raw_path).__name__}")
    stripped = raw_path.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty relative path")
    if "\\" in raw_path:
        raise ValueError(f"{field_name} must use POSIX '/' separators, got {raw_path!r}")
    if PurePosixPath(raw_path).is_absolute() or Path(raw_path).is_absolute():
        raise ValueError(f"{field_name} must be a relative path, got {raw_path!r}")
    normalized = posixpath.normpath(raw_path)
    if normalized in (".", "..") or normalized.startswith("../") or normalized.startswith("/"):
        raise ValueError(f"{field_name} must stay within root dir, got {raw_path!r}")
    return normalized


def validate_metric_id(metric_id: object, *, position: str) -> str | None:
    """Return an error string if metric_id is invalid, else None."""
    if not isinstance(metric_id, str) or not metric_id.strip():
        return f"{position} must be a non-empty string"
    if metric_id.startswith("$"):
        return f"{position} must not start with '$': {metric_id!r}"
    if metric_id != metric_id.strip():
        return f"{position} must not have leading/trailing whitespace: {metric_id!r}"
    return None


def _validate_metric_function_contract(
    metric_id: MetricId,
    metric_fn: MetricFunction,
) -> tuple[str | None, bool, bool]:
    """Validate a metric function and return `(error, needs_cw, needs_nsys)`."""
    if not isinstance(metric_fn, MetricFunction):
        return (
            f"methods[{metric_id!r}] must be MetricFunction, got {type(metric_fn).__name__}",
            False,
            False,
        )

    selector = metric_fn.feature_selector
    resolved_selector_name: str | None = None
    if isinstance(selector, str):
        if selector not in BUILTIN_THREAD_FEATURE_SELECTOR_NAMES:
            return (
                f"methods[{metric_id!r}].feature_selector {selector!r} is not a valid built-in "
                f"ThreadFeatureSelector ({sorted(BUILTIN_THREAD_FEATURE_SELECTOR_NAMES)})",
                False,
                False,
            )
        resolved_selector_name = selector
    elif not callable(selector):
        return (
            f"methods[{metric_id!r}].feature_selector must be a built-in name or callable",
            False,
            False,
        )

    calc = metric_fn.calc_metric
    if isinstance(calc, str):
        if calc not in BUILTIN_CALC_METRIC_NAMES:
            return (
                f"methods[{metric_id!r}].calc_metric {calc!r} is not a valid built-in "
                f"CalcMetric ({sorted(BUILTIN_CALC_METRIC_NAMES)})",
                False,
                False,
            )
        if calc in ("ScalarStddev", "ScalarCV"):
            return (
                f"methods[{metric_id!r}]: ExecDiff scoring metrics must return distance in [0, 1]; "
                f"scalar statistic {calc!r} is reported independently, not mixed into ExecDiff",
                False,
                False,
            )
    elif not callable(calc):
        return (
            f"methods[{metric_id!r}].calc_metric must be a built-in name or callable",
            False,
            False,
        )

    boundary = metric_fn.boundary
    if not isinstance(boundary, MetricBoundary):
        return (
            f"methods[{metric_id!r}].boundary must be MetricBoundary, "
            f"got {type(boundary).__name__}",
            False,
            False,
        )
    if (
        boundary.empty_value.tag != "distance"
        or boundary.empty_value.unit is not None
        or abs(boundary.empty_value.value - 0.0) > _BOUNDARY_TOL
    ):
        return (
            f"methods[{metric_id!r}]: ExecDiff metrics require unitless distance boundary "
            f"with empty_value=0.0, got {boundary.empty_value!r}",
            False,
            False,
        )
    if (
        boundary.unmatched_value is None
        or boundary.unmatched_value.tag != "distance"
        or boundary.unmatched_value.unit is not None
        or abs(boundary.unmatched_value.value - 1.0) > _BOUNDARY_TOL
    ):
        return (
            f"methods[{metric_id!r}]: ExecDiff metrics require unitless distance boundary "
            f"with unmatched_value=1.0, got {boundary.unmatched_value!r}",
            False,
            False,
        )

    if isinstance(calc, str) and resolved_selector_name is not None:
        if calc == "FeaturewiseGini" and resolved_selector_name != "CallwatchStackCounts":
            return (
                f"methods[{metric_id!r}]: calc_metric 'FeaturewiseGini' is incompatible with "
                f"feature_selector {resolved_selector_name!r}",
                False,
                False,
            )
        if calc == "StructuralDiff" and resolved_selector_name not in (
            "CallwatchStackSeq",
            "NsysTimeline",
        ):
            return (
                f"methods[{metric_id!r}]: calc_metric 'StructuralDiff' is incompatible with "
                f"feature_selector {resolved_selector_name!r}",
                False,
                False,
            )

    needs_cw = resolved_selector_name in ("CallwatchStackCounts", "CallwatchStackSeq")
    needs_nsys = resolved_selector_name == "NsysTimeline"
    return None, needs_cw, needs_nsys


def validate_evaluation_inputs(
    result: MultiExecution[ExecResult],
    spec: EvaluatorSpec,
    methods: EvaluatorMethods,
) -> ValidationResult:
    """Validate `MultiExecution[ExecResult]`, `EvaluatorSpec`, and `EvaluatorMethods`."""
    if not isinstance(result, MultiExecution):
        return ValidationResult.err(
            f"result must be MultiExecution[ExecResult], got {type(result).__name__}"
        )
    if not isinstance(spec, EvaluatorSpec):
        return ValidationResult.err(f"spec must be EvaluatorSpec, got {type(spec).__name__}")
    if not isinstance(methods, EvaluatorMethods):
        return ValidationResult.err(
            f"methods must be EvaluatorMethods, got {type(methods).__name__}"
        )

    n_a = len(result.a)
    n_b = len(result.b)
    if n_a != n_b:
        return ValidationResult.err(f"groups a and b must have equal length, got {n_a} and {n_b}")
    if n_b < 2:
        return ValidationResult.err(
            f"groups a and b must each have at least 2 executions (N >= 2), got N={n_b}"
        )

    if len(spec.metric_ids) == 0:
        return ValidationResult.err("spec.metric_ids must be non-empty")
    if len(spec.metric_ids) != len(spec.weights):
        return ValidationResult.err(
            f"spec.weights length ({len(spec.weights)}) must equal "
            f"spec.metric_ids length ({len(spec.metric_ids)})"
        )

    seen_metric_ids: set[str] = set()
    for idx, metric_id in enumerate(spec.metric_ids):
        err = validate_metric_id(metric_id, position=f"spec.metric_ids[{idx}]")
        if err is not None:
            return ValidationResult.err(err)
        if metric_id in seen_metric_ids:
            return ValidationResult.err(
                f"Duplicate metric_id {metric_id!r} at spec.metric_ids[{idx}]"
            )
        seen_metric_ids.add(metric_id)

    clean_weights: list[float] = []
    for idx, weight in enumerate(spec.weights):
        if not is_strict_number(weight):
            return ValidationResult.err(
                f"spec.weights[{idx}] must be a finite non-negative number, "
                f"got {type(weight).__name__}"
            )
        fweight = float(weight)
        if not math.isfinite(fweight) or fweight < 0.0:
            return ValidationResult.err(
                f"spec.weights[{idx}] must be finite and non-negative, got {weight!r}"
            )
        clean_weights.append(fweight)

    try:
        weight_sum = math.fsum(clean_weights)
    except OverflowError:
        return ValidationResult.err("spec.weights sum is too large to represent as a finite float")
    if not math.isfinite(weight_sum) or not math.isclose(
        weight_sum, 1.0, rel_tol=0.0, abs_tol=WEIGHT_SUM_ABS_TOL
    ):
        return ValidationResult.err(
            f"spec.weights must sum to 1.0 (within {WEIGHT_SUM_ABS_TOL}), got {weight_sum!r}"
        )

    # Validate pre-fixed shared matchers
    resolved_tm: str | None = None
    if methods.thread_matcher is None:
        resolved_tm = DEFAULT_THREAD_MATCHER_NAME
    elif isinstance(methods.thread_matcher, str):
        if methods.thread_matcher not in BUILTIN_THREAD_MATCHER_NAMES:
            return ValidationResult.err(
                f"methods.thread_matcher {methods.thread_matcher!r} is not a valid built-in "
                f"ThreadMatcher ({sorted(BUILTIN_THREAD_MATCHER_NAMES)})"
            )
        resolved_tm = methods.thread_matcher
    elif not callable(methods.thread_matcher):
        return ValidationResult.err(
            "methods.thread_matcher must be built-in name, callable, or None"
        )

    resolved_em: str | None = None
    if methods.execution_matcher is None:
        resolved_em = DEFAULT_EXECUTION_MATCHER_NAME
    elif isinstance(methods.execution_matcher, str):
        if methods.execution_matcher not in BUILTIN_EXECUTION_MATCHER_NAMES:
            return ValidationResult.err(
                f"methods.execution_matcher {methods.execution_matcher!r} is not a valid built-in "
                f"ExecutionMatcher ({sorted(BUILTIN_EXECUTION_MATCHER_NAMES)})"
            )
        resolved_em = methods.execution_matcher
    elif not callable(methods.execution_matcher):
        return ValidationResult.err(
            "methods.execution_matcher must be built-in name, callable, or None"
        )

    needs_cw = resolved_tm in ("MatchThreadByStackSet", "MatchThreadByStackSeq") or (
        resolved_em in ("MatchExecutionByStackSet", "MatchExecutionByStackSeq")
    )
    needs_nsys = (resolved_tm == "MatchThreadByNsysTimeline") or (
        resolved_em == "MatchExecutionByNsysTimeline"
    )

    for metric_id in spec.metric_ids:
        if metric_id not in methods:
            return ValidationResult.err(
                f"spec.metric_ids entry {metric_id!r} is not registered in methods"
            )
        err, m_cw, m_nsys = _validate_metric_function_contract(metric_id, methods[metric_id])
        if err is not None:
            return ValidationResult.err(err)
        needs_cw = needs_cw or m_cw
        needs_nsys = needs_nsys or m_nsys

    for group_name, executions in (("a", result.a), ("b", result.b)):
        for idx, execution in enumerate(executions):
            loc = f"{group_name}[{idx}]"
            if not isinstance(execution, ExecResult):
                return ValidationResult.err(
                    f"{loc} must be ExecResult, got {type(execution).__name__}"
                )
            if not isinstance(execution.callwatch, CallwatchData):
                return ValidationResult.err(
                    f"{loc}.callwatch must be CallwatchData, "
                    f"got {type(execution.callwatch).__name__}"
                )
            if not isinstance(execution.nsys, NsysData):
                return ValidationResult.err(
                    f"{loc}.nsys must be NsysData, got {type(execution.nsys).__name__}"
                )

            if needs_cw:
                for tid, tdata in execution.callwatch.thread_id2stack_sets.items():
                    if not is_valid_thread_id(tid):
                        return ValidationResult.err(
                            f"{loc}.callwatch contains invalid ThreadId {tid!r}"
                        )
                    if not isinstance(tdata, CallwatchThreadData):
                        return ValidationResult.err(
                            f"{loc}.callwatch[{tid!r}] must be CallwatchThreadData"
                        )
                    for skey, cnt in tdata.stack_counts.items():
                        if not isinstance(skey, str) or not skey:
                            return ValidationResult.err(
                                f"{loc}.callwatch[{tid!r}] has invalid stack key {skey!r}"
                            )
                        if not is_strict_int(cnt) or cnt < 1:
                            return ValidationResult.err(
                                f"{loc}.callwatch[{tid!r}][{skey!r}] count must be positive int"
                            )
                    if dict(Counter(tdata.stack_seq)) != dict(tdata.stack_counts):
                        return ValidationResult.err(
                            f"{loc}.callwatch[{tid!r}] stack_seq counts disagree with stack_counts"
                        )

            if needs_nsys:
                for row_id, seq in execution.nsys.row2timeline_data.items():
                    if not isinstance(row_id, NsysRowId):
                        return ValidationResult.err(
                            f"{loc}.nsys contains invalid row key {row_id!r}"
                        )
                    for ev_idx, ev in enumerate(seq):
                        if not isinstance(ev, str) or not ev:
                            return ValidationResult.err(
                                f"{loc}.nsys[{row_id!r}][{ev_idx}] must be non-empty str"
                            )

            candidate_tids = execution.candidate_thread_ids()
            if needs_cw:
                for tid in candidate_tids:
                    if tid not in execution.callwatch.thread_id2stack_sets:
                        return ValidationResult.err(
                            f"{loc}: candidate thread {tid!r} missing required callwatch feature "
                            "(source absence is a contract error, not an unmatched nil thread)"
                        )
            if needs_nsys:
                nsys_tids = execution.nsys.thread_timelines()
                for tid in candidate_tids:
                    if tid not in nsys_tids:
                        return ValidationResult.err(
                            f"{loc}: candidate thread {tid!r} missing required nsys feature "
                            "(source absence is a contract error, not an unmatched nil thread)"
                        )

    return ValidationResult.ok()
