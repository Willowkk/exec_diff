"""Top-level symmetric ExecDiff orchestration (`exec_diff.viba`, `metric_evaluation.viba`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from .evaluation_report import (
    EvaluationOutcome,
    ExecutionDistanceOutcome,
    ExecutionDistancesOutcome,
    MetricComputation,
    MetricComputationOutcome,
    build_evaluation_report,
)
from .execution_data import (
    EvaluatorSpec,
    ExecResult,
    MetricId,
    MultiExecution,
    Pair,
    ThreadId,
    ValidationResult,
)
from .execution_matching import (
    DEFAULT_EXECUTION_MATCHER_NAME,
    ExecutionDistanceData,
    ExecutionDistanceValue,
    ExecutionGroupDistances,
    ExecutionMatcher,
    MatchedExecutionMatrix,
    MatchedExecutionOutcome,
    match_execution_by_nsys_timeline,
    match_execution_by_stack_seq,
    match_execution_by_stack_set,
    validate_execution_distance_data,
    validate_matched_executions,
)
from .metric_types import (
    CalcMetric,
    ComparableFeature,
    MetricFunction,
    MetricValue,
    MetricValueOutcome,
    MultiSetFeature,
    SeqFeature,
    ThreadDistanceEvidence,
    ThreadFeatureOutcome,
)
from .metrics import featurewise_gini, structural_diff, weighted_metric_sum
from .registry import EvaluatorMethods, resolve_thread_feature_selector
from .rp_expr_adapter import LixinqiRpExprAdapter, RpExprAdapter
from .thread_matching import (
    DEFAULT_THREAD_MATCHER_NAME,
    CustomMatcher,
    ExecutionPairIndices,
    MatchedThreadMatrix,
    MatchedThreadOutcome,
    ThreadMatcher,
    match_thread_by_nsys_timeline,
    match_thread_by_stack_seq,
    match_thread_by_stack_set,
    validate_matched_threads,
)
from .validation import validate_evaluation_inputs

_DIST_TOL = 1e-12


def _invoke_two_sample_distance(
    calc_metric: CalcMetric,
    features: tuple[ComparableFeature, ComparableFeature],
    *,
    context: str,
    rp_expr_adapter: RpExprAdapter | None,
) -> MetricValueOutcome:
    f1, f2 = features
    if f1.tag != f2.tag:
        return MetricValueOutcome.err(
            f"{context}: inconsistent ComparableFeature branches ({f1.tag!r} vs {f2.tag!r})"
        )

    if isinstance(calc_metric, str):
        if calc_metric == "FeaturewiseGini":
            if f1.tag != "set_feature":
                return MetricValueOutcome.err(
                    f"{context}: FeaturewiseGini requires 'set_feature', got {f1.tag!r}"
                )
            assert isinstance(f1.value, MultiSetFeature)
            assert isinstance(f2.value, MultiSetFeature)
            return featurewise_gini((f1.value, f2.value))
        if calc_metric == "StructuralDiff":
            if f1.tag != "seq_feature":
                return MetricValueOutcome.err(
                    f"{context}: StructuralDiff requires 'seq_feature', got {f1.tag!r}"
                )
            assert isinstance(f1.value, tuple)
            assert isinstance(f2.value, tuple)
            seqs: tuple[SeqFeature, SeqFeature] = (f1.value, f2.value)
            return structural_diff(seqs, gini=featurewise_gini, adapter=rp_expr_adapter)
        return MetricValueOutcome.err(
            f"{context}: unsupported ExecDiff distance CalcMetric {calc_metric!r}"
        )

    try:
        out_12 = calc_metric((f1, f2))
    except Exception as exc:
        return MetricValueOutcome.err(
            f"{context}: custom metric raised {type(exc).__name__}: {exc}"
        )
    if not isinstance(out_12, MetricValueOutcome):
        return MetricValueOutcome.err(
            f"{context}: custom metric must return MetricValueOutcome, got {type(out_12).__name__}"
        )
    if not out_12.is_ok or out_12.value is None:
        return out_12

    # Enforce symmetry of custom two-sample distance functions
    if f1 != f2:
        try:
            out_21 = calc_metric((f2, f1))
        except Exception as exc:
            return MetricValueOutcome.err(
                f"{context}: custom metric reverse symmetry check raised "
                f"{type(exc).__name__}: {exc}"
            )
        if not isinstance(out_21, MetricValueOutcome) or not out_21.is_ok or out_21.value is None:
            return MetricValueOutcome.err(f"{context}: custom metric failed on reversed input pair")
        if (
            out_12.value.tag != out_21.value.tag
            or out_12.value.unit != out_21.value.unit
            or abs(out_12.value.value - out_21.value.value) > _DIST_TOL
        ):
            return MetricValueOutcome.err(
                f"{context}: custom metric is not symmetric "
                f"({out_12.value!r} vs reversed {out_21.value!r})"
            )

    return out_12


def calculate_execution_distance(
    executions: Pair[ExecResult],
    thread_pairs: Sequence[Pair[ThreadId | None]],
    method: MetricFunction,
    *,
    metric_id: MetricId = "",
    rp_expr_adapter: RpExprAdapter | None = None,
) -> ExecutionDistanceOutcome:
    """Compute per-column distance and `ThreadDistanceEvidence` for two executions."""
    try:
        selector = resolve_thread_feature_selector(metric_id or "<metric>", method)
        boundary = method.boundary
        if boundary.empty_value.tag != "distance" or boundary.empty_value.unit is not None:
            return ExecutionDistanceOutcome.err(
                f"metric {metric_id!r}: ExecDiff requires unitless distance boundary"
            )
        if boundary.empty_value.value != 0.0:
            return ExecutionDistanceOutcome.err(
                f"metric {metric_id!r}: distance empty_value must be 0"
            )
        if boundary.unmatched_value is None or boundary.unmatched_value.tag != "distance":
            return ExecutionDistanceOutcome.err(
                f"metric {metric_id!r}: ExecDiff requires distance unmatched_value"
            )
        if boundary.unmatched_value.value != 1.0 or boundary.unmatched_value.unit is not None:
            return ExecutionDistanceOutcome.err(
                f"metric {metric_id!r}: distance unmatched_value must be 1 and unitless"
            )

        unmatched_score = boundary.unmatched_value.value
        thread_values: list[float | None] = []
        active_values: list[float] = []

        for col_idx, pair in enumerate(thread_pairs):
            t1, t2 = pair.first, pair.second
            if t1 is None and t2 is None:
                thread_values.append(None)
                continue

            feat_1: ComparableFeature | None = None
            feat_2: ComparableFeature | None = None
            if t1 is not None:
                res_1 = selector(executions.first, t1)
                if not isinstance(res_1, ThreadFeatureOutcome):
                    return ExecutionDistanceOutcome.err(
                        f"metric {metric_id!r} col {col_idx}: feature_selector must return "
                        f"ThreadFeatureOutcome, got {type(res_1).__name__}"
                    )
                if not res_1.is_ok or res_1.feature is None:
                    return ExecutionDistanceOutcome.err(
                        res_1.error
                        or f"metric {metric_id!r} col {col_idx}: missing feature for {t1!r}"
                    )
                feat_1 = res_1.feature
            if t2 is not None:
                res_2 = selector(executions.second, t2)
                if not isinstance(res_2, ThreadFeatureOutcome):
                    return ExecutionDistanceOutcome.err(
                        f"metric {metric_id!r} col {col_idx}: feature_selector must return "
                        f"ThreadFeatureOutcome, got {type(res_2).__name__}"
                    )
                if not res_2.is_ok or res_2.feature is None:
                    return ExecutionDistanceOutcome.err(
                        res_2.error
                        or f"metric {metric_id!r} col {col_idx}: missing feature for {t2!r}"
                    )
                feat_2 = res_2.feature

            if feat_1 is None or feat_2 is None:
                thread_values.append(unmatched_score)
                active_values.append(unmatched_score)
                continue

            mv_outcome = _invoke_two_sample_distance(
                method.calc_metric,
                (feat_1, feat_2),
                context=f"metric {metric_id!r} col {col_idx}",
                rp_expr_adapter=rp_expr_adapter,
            )
            if not mv_outcome.is_ok or mv_outcome.value is None:
                return ExecutionDistanceOutcome.err(
                    mv_outcome.error or f"metric {metric_id!r} col {col_idx}: calc_metric failed"
                )
            mv = mv_outcome.value
            if mv.tag != "distance" or mv.unit is not None:
                return ExecutionDistanceOutcome.err(
                    f"metric {metric_id!r} col {col_idx}: expected unitless distance MetricValue, "
                    f"got {mv!r}"
                )
            thread_values.append(mv.value)
            active_values.append(mv.value)

        dist = math.fsum(active_values) / len(active_values) if active_values else 0.0
        if dist < 0.0 and dist > -_DIST_TOL:
            dist = 0.0
        elif dist > 1.0 and dist < 1.0 + _DIST_TOL:
            dist = 1.0

        evidence = ThreadDistanceEvidence(
            thread_pairs=tuple(thread_pairs),
            thread_values=tuple(thread_values),
        )
        return ExecutionDistanceOutcome.ok(ExecutionDistanceValue(distance=dist, evidence=evidence))
    except Exception as exc:
        return ExecutionDistanceOutcome.err(f"{type(exc).__name__}: {exc}")


CalculateExecutionDistanceFn = Callable[
    [Pair[ExecResult], Sequence[Pair[ThreadId | None]], MetricFunction],
    ExecutionDistanceOutcome,
]


def calculate_execution_distances(
    result: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
    method: MetricFunction,
    *,
    metric_id: MetricId = "",
    calculate_distance: CalculateExecutionDistanceFn | None = None,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> ExecutionDistancesOutcome:
    """Compute all intra-group (`i < j`) and cross-group (`N x N`) distances & thread evidence."""
    try:
        n = len(result.a)
        if len(result.b) != n or n < 2:
            return ExecutionDistancesOutcome.err(
                f"CalculateExecutionDistances requires equal group sizes N >= 2, "
                f"got {n} and {len(result.b)}"
            )
        tm = matched_threads.thread_id_matrix
        if len(tm.a) != n or len(tm.b) != n:
            return ExecutionDistancesOutcome.err(
                f"matched_threads row counts ({len(tm.a)}, {len(tm.b)}) != N={n}"
            )
        k = matched_threads.num_columns

        def _calc(
            exec_pair: Pair[ExecResult],
            t_pairs: tuple[Pair[ThreadId | None], ...],
        ) -> ExecutionDistanceOutcome:
            if calculate_distance is not None:
                return calculate_distance(exec_pair, t_pairs, method)
            return calculate_execution_distance(
                exec_pair,
                t_pairs,
                method,
                metric_id=metric_id,
                rp_expr_adapter=rp_expr_adapter,
            )

        def _compute_group(
            execs: tuple[ExecResult, ...],
            rows: tuple[tuple[ThreadId | None, ...], ...],
        ) -> ExecutionGroupDistances[ThreadDistanceEvidence] | str:
            values: dict[ExecutionPairIndices, ExecutionDistanceValue[ThreadDistanceEvidence]] = {}
            mat: list[list[float]] = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    t_pairs = tuple(Pair(first=rows[i][c], second=rows[j][c]) for c in range(k))
                    out = _calc(Pair(first=execs[i], second=execs[j]), t_pairs)
                    if not out.is_ok or out.value is None:
                        return out.error or f"Distance calculation failed for pair ({i}, {j})"
                    values[ExecutionPairIndices(i, j)] = out.value
                    mat[i][j] = out.value.distance
                    mat[j][i] = out.value.distance
            return ExecutionGroupDistances(
                execution_count=n,
                pairwise_distances=mat,
                values=values,
            )

        a_group = _compute_group(result.a, tm.a)
        if isinstance(a_group, str):
            return ExecutionDistancesOutcome.err(a_group)

        b_group = _compute_group(result.b, tm.b)
        if isinstance(b_group, str):
            return ExecutionDistancesOutcome.err(b_group)

        cross_rows: list[list[ExecutionDistanceValue[ThreadDistanceEvidence]]] = []
        for i in range(n):
            c_row: list[ExecutionDistanceValue[ThreadDistanceEvidence]] = []
            for j in range(n):
                t_pairs = tuple(Pair(first=tm.a[i][c], second=tm.b[j][c]) for c in range(k))
                out = _calc(Pair(first=result.a[i], second=result.b[j]), t_pairs)
                if not out.is_ok or out.value is None:
                    return ExecutionDistancesOutcome.err(
                        out.error or f"Cross distance calculation failed for ({i}, {j})"
                    )
                c_row.append(out.value)
            cross_rows.append(c_row)

        return ExecutionDistancesOutcome.ok(
            ExecutionDistanceData(
                a_group=a_group,
                b_group=b_group,
                cross_values=cross_rows,
            )
        )
    except Exception as exc:
        return ExecutionDistancesOutcome.err(f"{type(exc).__name__}: {exc}")


def evaluate_metric(
    result: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
    matched_executions: MatchedExecutionMatrix,
    metric_id: MetricId,
    method: MetricFunction,
    *,
    calculate_distances: Callable[
        [MultiExecution[ExecResult], MatchedThreadMatrix, MetricFunction],
        ExecutionDistancesOutcome,
    ]
    | None = None,
    validate_distances: Callable[
        [ExecutionDistanceData[ThreadDistanceEvidence]],
        ValidationResult,
    ] = validate_execution_distance_data,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MetricComputationOutcome:
    """Evaluate one metric on shared thread columns and shared whole-row assignment."""
    if calculate_distances is not None:
        dist_outcome = calculate_distances(result, matched_threads, method)
    else:
        dist_outcome = calculate_execution_distances(
            result,
            matched_threads,
            method,
            metric_id=metric_id,
            rp_expr_adapter=rp_expr_adapter,
        )
    if not dist_outcome.is_ok or dist_outcome.data is None:
        return MetricComputationOutcome.err(
            dist_outcome.error or f"CalculateExecutionDistances failed for {metric_id!r}"
        )

    distances = dist_outcome.data
    val = validate_distances(distances)
    if not val.is_ok:
        return MetricComputationOutcome.err(
            f"metric {metric_id!r}: distance validation failed: {val.error}"
        )

    n = distances.a_group.execution_count
    pair_keys = [ExecutionPairIndices(i, j) for i in range(n) for j in range(i + 1, n)]
    a_mean = math.fsum(distances.a_group.values[k].distance for k in pair_keys) / len(pair_keys)
    b_mean = math.fsum(distances.b_group.values[k].distance for k in pair_keys) / len(pair_keys)

    assignment_pairs = matched_executions.assignment.execution_pairs
    if len(assignment_pairs) != n:
        return MetricComputationOutcome.err(
            f"metric {metric_id!r}: expected {n} assignment pairs, got {len(assignment_pairs)}"
        )
    ab_mean = (
        math.fsum(distances.cross_values[p.first][p.second].distance for p in assignment_pairs) / n
    )

    def _clamp_dist(x: float) -> float:
        if x < 0.0 and x > -_DIST_TOL:
            return 0.0
        if x > 1.0 and x < 1.0 + _DIST_TOL:
            return 1.0
        return x

    try:
        a_val = MetricValue.distance(_clamp_dist(a_mean))
        b_val = MetricValue.distance(_clamp_dist(b_mean))
        ab_val = MetricValue.distance(_clamp_dist(ab_mean))
    except Exception as exc:
        return MetricComputationOutcome.err(f"{type(exc).__name__}: {exc}")

    return MetricComputationOutcome.ok(
        MetricComputation(
            metric_id=metric_id,
            a_value=a_val,
            b_value=b_val,
            ab_value=ab_val,
            matched_threads=matched_threads,
            matched_executions=matched_executions,
            distances=distances,
        )
    )


def _resolve_thread_matcher(
    matcher: ThreadMatcher,
    result: MultiExecution[ExecResult],
    *,
    thread_matcher_map: Mapping[str, CustomMatcher] | None,
    rp_expr_adapter: RpExprAdapter | None,
) -> MatchedThreadOutcome:
    if matcher is None:
        name: str = DEFAULT_THREAD_MATCHER_NAME
    elif isinstance(matcher, str):
        name = matcher
    else:
        try:
            outcome = matcher(result)
        except Exception as exc:
            return MatchedThreadOutcome.err(f"{type(exc).__name__}: {exc}")
        if not isinstance(outcome, MatchedThreadOutcome):
            return MatchedThreadOutcome.err(
                f"Custom ThreadMatcher must return MatchedThreadOutcome, "
                f"got {type(outcome).__name__}"
            )
        return outcome

    if thread_matcher_map is not None and name in thread_matcher_map:
        try:
            return thread_matcher_map[name](result)
        except Exception as exc:
            return MatchedThreadOutcome.err(f"{type(exc).__name__}: {exc}")
    if name == "MatchThreadByStackSet":
        return match_thread_by_stack_set(result)
    if name == "MatchThreadByStackSeq":
        return match_thread_by_stack_seq(result, rp_expr_adapter=rp_expr_adapter)
    if name == "MatchThreadByNsysTimeline":
        return match_thread_by_nsys_timeline(result, rp_expr_adapter=rp_expr_adapter)
    return MatchedThreadOutcome.err(f"Unsupported built-in ThreadMatcher {name!r}")


def _resolve_execution_matcher(
    matcher: ExecutionMatcher,
    result: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
    *,
    execution_matcher_map: Mapping[
        str,
        Callable[[MultiExecution[ExecResult], MatchedThreadMatrix], MatchedExecutionOutcome],
    ]
    | None,
    rp_expr_adapter: RpExprAdapter | None,
) -> MatchedExecutionOutcome:
    if matcher is None:
        name: str = DEFAULT_EXECUTION_MATCHER_NAME
    elif isinstance(matcher, str):
        name = matcher
    else:
        try:
            outcome = matcher(result, matched_threads)
        except Exception as exc:
            return MatchedExecutionOutcome.err(f"{type(exc).__name__}: {exc}")
        if not isinstance(outcome, MatchedExecutionOutcome):
            return MatchedExecutionOutcome.err(
                f"Custom ExecutionMatcher must return MatchedExecutionOutcome, "
                f"got {type(outcome).__name__}"
            )
        return outcome

    if execution_matcher_map is not None and name in execution_matcher_map:
        try:
            return execution_matcher_map[name](result, matched_threads)
        except Exception as exc:
            return MatchedExecutionOutcome.err(f"{type(exc).__name__}: {exc}")
    if name == "MatchExecutionByStackSet":
        return match_execution_by_stack_set(result, matched_threads)
    if name == "MatchExecutionByStackSeq":
        return match_execution_by_stack_seq(
            result, matched_threads, rp_expr_adapter=rp_expr_adapter
        )
    if name == "MatchExecutionByNsysTimeline":
        return match_execution_by_nsys_timeline(
            result, matched_threads, rp_expr_adapter=rp_expr_adapter
        )
    return MatchedExecutionOutcome.err(f"Unsupported built-in ExecutionMatcher {name!r}")


def evaluate_exec_diff(
    result: MultiExecution[ExecResult],
    spec: EvaluatorSpec,
    methods: EvaluatorMethods,
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
    thread_matcher_map: Mapping[str, CustomMatcher] | None = None,
    execution_matcher_map: Mapping[
        str,
        Callable[[MultiExecution[ExecResult], MatchedThreadMatrix], MatchedExecutionOutcome],
    ]
    | None = None,
) -> EvaluationOutcome:
    """Top-level entry point (`EvaluateExecDiff`): validate, align threads & rows, score, report."""
    validation = validate_evaluation_inputs(result, spec, methods)
    if not validation.is_ok:
        return EvaluationOutcome.err(validation.error or "Input validation failed")

    # Share one canonical-key cached adapter across thread/execution matching and scoring.
    resolved_adapter: RpExprAdapter = (
        rp_expr_adapter if rp_expr_adapter is not None else LixinqiRpExprAdapter()
    )

    thread_outcome = _resolve_thread_matcher(
        methods.thread_matcher,
        result,
        thread_matcher_map=thread_matcher_map,
        rp_expr_adapter=resolved_adapter,
    )
    if not thread_outcome.is_ok or thread_outcome.matrix is None:
        return EvaluationOutcome.err(thread_outcome.error or "Thread matching failed")
    matched_threads = thread_outcome.matrix

    t_val = validate_matched_threads(result, matched_threads)
    if not t_val.is_ok:
        return EvaluationOutcome.err(t_val.error or "MatchedThreadMatrix validation failed")

    exec_outcome = _resolve_execution_matcher(
        methods.execution_matcher,
        result,
        matched_threads,
        execution_matcher_map=execution_matcher_map,
        rp_expr_adapter=resolved_adapter,
    )
    if not exec_outcome.is_ok or exec_outcome.matrix is None:
        return EvaluationOutcome.err(exec_outcome.error or "Execution matching failed")
    matched_executions = exec_outcome.matrix

    e_val = validate_matched_executions(result, matched_executions)
    if not e_val.is_ok:
        return EvaluationOutcome.err(e_val.error or "MatchedExecutionMatrix validation failed")

    computations: dict[MetricId, MetricComputation] = {}
    for metric_id in spec.metric_ids:
        m_outcome = evaluate_metric(
            result=result,
            matched_threads=matched_threads,
            matched_executions=matched_executions,
            metric_id=metric_id,
            method=methods[metric_id],
            rp_expr_adapter=resolved_adapter,
        )
        if not m_outcome.is_ok or m_outcome.computation is None:
            return EvaluationOutcome.err(
                m_outcome.error or f"EvaluateMetric failed for {metric_id!r}"
            )
        computations[metric_id] = m_outcome.computation

    return build_evaluation_report(
        result,
        spec,
        methods,
        matched_threads,
        matched_executions,
        computations,
        dot_fn=weighted_metric_sum,
    )
