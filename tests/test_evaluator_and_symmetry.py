"""Tests for EvaluateExecDiff, EvaluateMetric, BuildEvaluationReport, and A/B symmetry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import pytest

from exec_diff import (
    AAndB,
    CallwatchData,
    CallwatchThreadData,
    ComparableCase,
    ComparableFeature,
    EvaluatorMethods,
    EvaluatorSpec,
    ExecResult,
    ExecutionAssignment,
    MatchedExecutionMatrix,
    MetricBoundary,
    MetricComputation,
    MetricFunction,
    MetricValue,
    MetricValueOutcome,
    MultiExecution,
    MultiSetFeature,
    NsysData,
    NsysRowId,
    Pair,
    ThreadFeatureOutcome,
    ThreadId,
    ThreadwiseComparableCase,
    build_evaluation_report,
    default_evaluator_methods,
    evaluate_exec_diff,
    evaluate_metric,
    featurewise_gini,
    flatten_comparable_case,
    is_rp_expr_available,
    match_execution_by_stack_set,
    match_thread_by_stack_set,
    structural_diff,
    unflatten_comparable_case,
)


def _exec_multi(
    cw_map: dict[ThreadId, list[str]],
    nsys_map: dict[ThreadId, list[str]] | None = None,
    extra: dict[ThreadId, dict[str, ComparableFeature]] | None = None,
) -> ExecResult:
    cw = CallwatchData(
        {tid: CallwatchThreadData.from_stack_seq(seq) for tid, seq in cw_map.items()}
    )
    row_map: dict[NsysRowId, list[str]] = {}
    if nsys_map is not None:
        for tid, seq in nsys_map.items():
            row_map[NsysRowId.from_thread_id(tid)] = seq
    return ExecResult(callwatch=cw, nsys=NsysData(row_map), extra=extra or {})


def _extra_selector(key: str):
    def _select(execution: ExecResult, tid: ThreadId) -> ThreadFeatureOutcome:
        per_tid = execution.extra.get(tid)
        if not isinstance(per_tid, dict) or key not in per_tid:
            return ThreadFeatureOutcome.err(f"Missing extra feature {key!r} for {tid!r}")
        return ThreadFeatureOutcome.ok(per_tid[key])

    return _select


class TestEvaluateExecDiff:
    def test_exact_group_and_cross_formulas_and_shared_matchings(self) -> None:
        # N = 3 executions per group, single thread per execution:
        #   A0: {"s": 1}, A1: {"s": 3}, A2: {"s": 1}
        #   B0: {"s": 3}, B1: {"s": 1}, B2: {"s": 1}
        # Intra-group distances for A:
        #   d(A0, A1) = |1-3|/4 = 0.5
        #   d(A0, A2) = 0.0
        #   d(A1, A2) = 0.5
        #   D_A = (0.5 + 0.0 + 0.5) / 3 = 1/3
        # Intra-group distances for B: identical distribution -> D_B = 1/3
        # Optimal assignment: A0->B1, A1->B0, A2->B2; D_AB = 0.0.
        a = [
            _exec_multi({(1, 1): ["s"] * 1}, {(1, 1): ["e"]}),
            _exec_multi({(2, 1): ["s"] * 3}, {(2, 1): ["e"]}),
            _exec_multi({(3, 1): ["s"] * 1}, {(3, 1): ["e"]}),
        ]
        b = [
            _exec_multi({(10, 1): ["s"] * 3}, {(10, 1): ["e"]}),
            _exec_multi({(11, 1): ["s"] * 1}, {(11, 1): ["e"]}),
            _exec_multi({(12, 1): ["s"] * 1}, {(12, 1): ["e"]}),
        ]
        multi = MultiExecution(a=a, b=b)
        spec = EvaluatorSpec(["callwatch_stack_distance"], [1.0])
        methods = default_evaluator_methods()

        out = evaluate_exec_diff(multi, spec, methods)
        assert out.is_ok and out.report is not None
        rep = out.report
        me = rep.metrics["callwatch_stack_distance"]

        assert math.isclose(me.a_value.value, 1.0 / 3.0, abs_tol=1e-12)
        assert math.isclose(me.b_value.value, 1.0 / 3.0, abs_tol=1e-12)
        assert math.isclose(me.ab_value.value, 0.0, abs_tol=1e-12)
        assert math.isclose(rep.total_scores.a_total_score, 1.0 / 3.0, abs_tol=1e-12)
        assert math.isclose(rep.total_scores.b_total_score, 1.0 / 3.0, abs_tol=1e-12)
        assert math.isclose(rep.total_scores.ab_total_score, 0.0, abs_tol=1e-12)
        assert me.matched_threads == rep.matched_threads
        assert me.matched_executions == rep.matched_executions

    def test_missing_thread_scoring_and_genuine_empty_thread(self) -> None:
        # A has main + genuine empty thread E
        # B0 has main + E; B1 has main + E + extra unmatched thread X!
        # Let's check exact distances:
        #   - d(A0, A1): col 0 = 0.0, col 1 = 0.0, col 2 = None/None (excluded!) -> 0.0
        #   - d(B0, B1): col 0 = 0.0, col 1 = 0.0, col 2 = None/X (1.0) -> 1/3!
        #   - d(A0, B0) = 0.0, d(A0, B1) = 1/3, d(A1, B0) = 0.0, d(A1, B1) = 1/3
        #   - Assignment matches one A to B0 (0.0) and the other A to B1 (1/3) -> D_AB = 1/6!
        a_0 = _exec_multi({(10, 1): ["step"], (10, 2): []})
        a_1 = _exec_multi({(11, 1): ["step"], (11, 2): []})
        b_0 = _exec_multi({(20, 1): ["step"], (20, 2): []})
        b_1 = _exec_multi({(21, 1): ["step"], (21, 2): [], (21, 3): ["rogue"]})
        multi = MultiExecution(a=[a_0, a_1], b=[b_0, b_1])

        out = evaluate_exec_diff(
            multi,
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            default_evaluator_methods(),
        )
        assert out.is_ok and out.report is not None
        me = out.report.metrics["callwatch_stack_distance"]
        assert me.matched_threads.num_columns == 3
        assert me.a_value == MetricValue.distance(0.0)
        assert math.isclose(me.b_value.value, 1.0 / 3.0, abs_tol=1e-12)
        assert math.isclose(me.ab_value.value, 1.0 / 6.0, abs_tol=1e-12)

        # Check exact ThreadDistanceEvidence on B intra-group pair (0, 1)
        b_ev = me.distances.b_group.values[next(iter(me.distances.b_group.values))].evidence
        assert b_ev.thread_values == (0.0, 0.0, 1.0)
        # Check exact A/B swap symmetry!
        out_sw = evaluate_exec_diff(
            multi.swapped(),
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            default_evaluator_methods(),
        )
        assert out_sw.is_ok and out_sw.report is not None
        me_sw = out_sw.report.metrics["callwatch_stack_distance"]
        assert me_sw.a_value == me.b_value
        assert me_sw.b_value == me.a_value
        assert me_sw.ab_value == me.ab_value

    def test_both_sides_zero_threads_returns_zero(self) -> None:
        empty = _exec_multi({}, {})
        out = evaluate_exec_diff(
            MultiExecution([empty, empty], [empty, empty]),
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            default_evaluator_methods(),
        )
        assert out.is_ok and out.report is not None
        me = out.report.metrics["callwatch_stack_distance"]
        assert me.matched_threads.num_columns == 0
        assert me.a_value == MetricValue.distance(0.0)
        assert me.b_value == MetricValue.distance(0.0)
        assert me.ab_value == MetricValue.distance(0.0)

    def test_custom_symmetric_metric_succeeds_and_asymmetric_rejected(self) -> None:
        a = [
            _exec_multi(
                {(1, 1): ["s"]},
                extra={(1, 1): {"x": ComparableFeature.float_feature(0.2)}},
            ),
            _exec_multi(
                {(2, 1): ["s"]},
                extra={(2, 1): {"x": ComparableFeature.float_feature(0.4)}},
            ),
        ]
        b = [
            _exec_multi(
                {(3, 1): ["s"]},
                extra={(3, 1): {"x": ComparableFeature.float_feature(0.8)}},
            ),
            _exec_multi(
                {(4, 1): ["s"]},
                extra={(4, 1): {"x": ComparableFeature.float_feature(1.0)}},
            ),
        ]
        multi = MultiExecution(a=a, b=b)

        def sym_dist(feats: Sequence[ComparableFeature]) -> MetricValueOutcome:
            v0 = float(feats[0].value)  # type: ignore[arg-type]
            v1 = float(feats[1].value)  # type: ignore[arg-type]
            return MetricValueOutcome.ok(MetricValue.distance(min(1.0, abs(v0 - v1))))

        def asym_dist(feats: Sequence[ComparableFeature]) -> MetricValueOutcome:
            v0 = float(feats[0].value)  # type: ignore[arg-type]
            v1 = float(feats[1].value)  # type: ignore[arg-type]
            return MetricValueOutcome.ok(MetricValue.distance(max(0.0, min(1.0, v0 - v1 + 0.5))))

        sym_methods = EvaluatorMethods(
            {
                "custom_d": MetricFunction(
                    feature_selector=_extra_selector("x"),
                    calc_metric=sym_dist,
                    boundary=MetricBoundary.distance(),
                )
            },
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSet",
        )
        ok_out = evaluate_exec_diff(multi, EvaluatorSpec(["custom_d"], [1.0]), sym_methods)
        assert ok_out.is_ok and ok_out.report is not None
        ok_sw = evaluate_exec_diff(multi.swapped(), EvaluatorSpec(["custom_d"], [1.0]), sym_methods)
        assert ok_sw.is_ok and ok_sw.report is not None
        assert (
            ok_out.report.metrics["custom_d"].ab_value == ok_sw.report.metrics["custom_d"].ab_value
        )

        asym_methods = EvaluatorMethods(
            {
                "custom_d": MetricFunction(
                    feature_selector=_extra_selector("x"),
                    calc_metric=asym_dist,
                    boundary=MetricBoundary.distance(),
                )
            },
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSet",
        )
        err_out = evaluate_exec_diff(multi, EvaluatorSpec(["custom_d"], [1.0]), asym_methods)
        assert not err_out.is_ok and err_out.error is not None
        assert "not symmetric" in err_out.error

    def test_build_evaluation_report_rejects_mismatched_matchings_or_tampered_values(self) -> None:
        a = [_exec_multi({(1, 1): ["a", "b"]}), _exec_multi({(2, 1): ["a"]})]
        b = [_exec_multi({(3, 1): ["a"]}), _exec_multi({(4, 1): ["a", "b"]})]
        multi = MultiExecution(a=a, b=b)
        spec = EvaluatorSpec(["callwatch_stack_distance"], [1.0])
        methods = default_evaluator_methods()

        tm = match_thread_by_stack_set(multi).matrix
        assert tm is not None
        em = match_execution_by_stack_set(multi, tm).matrix
        assert em is not None

        comp_out = evaluate_metric(
            multi, tm, em, "callwatch_stack_distance", methods["callwatch_stack_distance"]
        )
        assert comp_out.is_ok and comp_out.computation is not None
        comp = comp_out.computation

        # Tamper ab_value -> BuildEvaluationReport catches recomputation mismatch
        tampered = MetricComputation(
            metric_id=comp.metric_id,
            a_value=comp.a_value,
            b_value=comp.b_value,
            ab_value=MetricValue.distance(0.99),
            matched_threads=comp.matched_threads,
            matched_executions=comp.matched_executions,
            distances=comp.distances,
        )
        bad_rep = build_evaluation_report(
            multi, spec, methods, tm, em, {"callwatch_stack_distance": tampered}
        )
        assert not bad_rep.is_ok and bad_rep.error is not None and "recomputed" in bad_rep.error

        # Different matched_executions on metric vs report -> rejected
        other_em = MatchedExecutionMatrix(
            matching_costs=em.matching_costs,
            assignment=ExecutionAssignment([Pair(0, 0), Pair(1, 1)]),
        )
        diff_em_comp = MetricComputation(
            metric_id=comp.metric_id,
            a_value=comp.a_value,
            b_value=comp.b_value,
            ab_value=comp.ab_value,
            matched_threads=comp.matched_threads,
            matched_executions=other_em,
            distances=comp.distances,
        )
        bad_rep2 = build_evaluation_report(
            multi, spec, methods, tm, em, {"callwatch_stack_distance": diff_em_comp}
        )
        assert not bad_rep2.is_ok and bad_rep2.error is not None
        assert "matched_executions differs" in bad_rep2.error

    @pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
    @pytest.mark.parametrize(
        "thread_matcher",
        ["MatchThreadByStackSet", "MatchThreadByStackSeq", "MatchThreadByNsysTimeline"],
    )
    @pytest.mark.parametrize(
        "execution_matcher",
        ["MatchExecutionByStackSet", "MatchExecutionByStackSeq", "MatchExecutionByNsysTimeline"],
    )
    def test_full_three_metric_ab_symmetry_across_all_matcher_combinations(
        self,
        thread_matcher: str,
        execution_matcher: str,
    ) -> None:
        a = [
            _exec_multi(
                {
                    (100, 1): ["f", "g", "f", "g", "h"],
                    (100, 2): ["w", "w"],
                },
                {
                    (100, 1): ["cudaMalloc", "cudaLaunchKernel", "cudaLaunchKernel", "cudaFree"],
                    (100, 2): ["osrt:pread", "osrt:pread"],
                },
            ),
            _exec_multi(
                {
                    (101, 1): ["f", "g", "f", "h"],
                    (101, 2): ["w", "w", "w"],
                },
                {
                    (101, 1): ["cudaMalloc", "cudaLaunchKernel", "cudaFree"],
                    (101, 2): ["osrt:pread", "osrt:pread", "osrt:pread"],
                },
            ),
            _exec_multi(
                {
                    (102, 1): ["f", "g", "f", "g", "h"],
                    (102, 2): ["w", "w"],
                    (102, 3): ["bg"],
                },
                {
                    (102, 1): ["cudaMalloc", "cudaLaunchKernel", "cudaLaunchKernel", "cudaFree"],
                    (102, 2): ["osrt:pread", "osrt:pread"],
                    (102, 3): ["osrt:sleep"],
                },
            ),
        ]
        b = [
            _exec_multi(
                {
                    (200, 9): ["w", "w"],
                    (200, 8): ["f", "f", "g", "g", "h"],
                },
                {
                    (200, 9): ["osrt:pread", "osrt:pread"],
                    (200, 8): ["cudaMalloc", "cudaMemcpyAsync", "cudaLaunchKernel", "cudaFree"],
                },
            ),
            _exec_multi(
                {
                    (201, 9): ["w", "w"],
                    (201, 8): ["f", "g", "f", "g", "h"],
                },
                {
                    (201, 9): ["osrt:pread", "osrt:pread"],
                    (201, 8): ["cudaMalloc", "cudaLaunchKernel", "cudaLaunchKernel", "cudaFree"],
                },
            ),
            _exec_multi(
                {
                    (202, 9): ["w", "w", "w"],
                    (202, 8): ["f", "g", "h"],
                },
                {
                    (202, 9): ["osrt:pread", "osrt:pread"],
                    (202, 8): ["cudaMalloc", "cudaFree"],
                },
            ),
        ]
        multi = MultiExecution(a=a, b=b)
        spec = EvaluatorSpec(
            [
                "callwatch_stack_distance",
                "callwatch_call_order_distance",
                "nsys_structure_distance",
            ],
            [0.4, 0.3, 0.3],
        )
        methods = default_evaluator_methods(
            thread_matcher=thread_matcher,  # type: ignore[arg-type]
            execution_matcher=execution_matcher,  # type: ignore[arg-type]
        )

        r1 = evaluate_exec_diff(multi, spec, methods)
        r2 = evaluate_exec_diff(multi.swapped(), spec, methods)
        assert r1.is_ok and r1.report is not None
        assert r2.is_ok and r2.report is not None

        rep1, rep2 = r1.report, r2.report
        assert rep2.matched_executions.assignment == rep1.matched_executions.assignment.reversed()
        for mid in spec.metric_ids:
            m1, m2 = rep1.metrics[mid], rep2.metrics[mid]
            assert math.isclose(m1.a_value.value, m2.b_value.value, abs_tol=1e-12)
            assert math.isclose(m1.b_value.value, m2.a_value.value, abs_tol=1e-12)
            assert math.isclose(m1.ab_value.value, m2.ab_value.value, abs_tol=1e-12)

        assert math.isclose(
            rep1.total_scores.a_total_score, rep2.total_scores.b_total_score, abs_tol=1e-12
        )
        assert math.isclose(
            rep1.total_scores.b_total_score, rep2.total_scores.a_total_score, abs_tol=1e-12
        )
        assert math.isclose(
            rep1.total_scores.ab_total_score, rep2.total_scores.ab_total_score, abs_tol=1e-12
        )

    def test_comparable_case_and_flatten_unflatten_roundtrip(self) -> None:
        case = ComparableCase.thread_matched(
            {
                0: ThreadwiseComparableCase.a(["x", None, "y"]),
                1: ThreadwiseComparableCase.a_and_b(AAndB(a="p", b=None)),
                2: ThreadwiseComparableCase.b([None, "q"]),
            }
        )
        flat = flatten_comparable_case(case)
        assert flat.data == ("x", "y", "p", "q")
        transformed = [s.upper() for s in flat.data]
        restored = unflatten_comparable_case(transformed, flat.indexes)
        cols = restored.as_thread_matched()
        assert cols[0].as_group() == ("X", None, "Y")
        assert cols[1].as_a_and_b() == AAndB(a="P", b=None)
        assert cols[2].as_group() == (None, "Q")

        unmatched = ComparableCase.thread_unmatched(
            ThreadwiseComparableCase.to_be_matched_a_and_b(Pair("u", "v"))
        )
        flat_u = flatten_comparable_case(unmatched)
        assert flat_u.data == ("u", "v")
        restored_u = unflatten_comparable_case([1, 2], flat_u.indexes)
        assert restored_u.as_thread_unmatched().as_pair() == Pair(1, 2)

    @pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
    def test_exact_reference_three_run_two_thread_rational_case_and_swap(self) -> None:
        p = "main -> input -> read_chunk"
        q = "main -> input -> decode_chunk"
        r = "main -> output -> encode_block"
        s = "main -> output -> write_block"
        t = "main -> output -> sync_block"
        event_of = {
            p: "read_chunk",
            q: "decode_chunk",
            r: "encode_block",
            s: "write_block",
            t: "sync_block",
        }

        def make_run(pid: int, inp: list[str], out: list[str]) -> ExecResult:
            return _exec_multi(
                {(pid, 1): inp, (pid, 2): out},
                {(pid, 1): [event_of[x] for x in inp], (pid, 2): [event_of[x] for x in out]},
            )

        # Single-thread exact rational checks
        sd_order = structural_diff(([p, q, p, q], [p, p, q, q]))
        assert sd_order.is_ok and sd_order.value is not None
        assert math.isclose(sd_order.value.value, float(Fraction(7, 15)), abs_tol=1e-12)

        gini_out = featurewise_gini(
            [
                MultiSetFeature.from_counts({r: 2, s: 2}),
                MultiSetFeature.from_counts({r: 2, s: 1, t: 1}),
            ]
        )
        assert gini_out.is_ok and gini_out.value is not None
        assert math.isclose(gini_out.value.value, float(Fraction(4, 9)), abs_tol=1e-12)

        sd_out = structural_diff(([r, s, r, s], [r, s, r, t]))
        assert sd_out.is_ok and sd_out.value is not None
        assert math.isclose(sd_out.value.value, float(Fraction(8, 15)), abs_tol=1e-12)

        a_runs = [
            make_run(101, [p, q, p, q], [r, s, r, s]),
            make_run(102, [p, p, q, q], [r, s, r, s]),
            make_run(103, [p, q, p, q], [r, s, r, s]),
        ]
        b_runs = [
            make_run(201, [p, q, p, q], [r, s, r, t]),
            make_run(202, [p, q, p, q], [r, s, r, s]),
            make_run(203, [p, p, q, q], [r, s, r, s]),
        ]
        multi = MultiExecution(a=a_runs, b=b_runs)
        spec = EvaluatorSpec(
            metric_ids=[
                "callwatch_stack_distance",
                "callwatch_call_order_distance",
                "nsys_structure_distance",
            ],
            weights=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        )
        methods = default_evaluator_methods(
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSeq",
        )

        out = evaluate_exec_diff(multi, spec, methods)
        assert out.is_ok and out.report is not None
        rep = out.report
        assert rep.matched_threads.a_star.center_execution_index == 0
        assert rep.matched_threads.b_star.center_execution_index == 1
        assert rep.matched_threads.num_columns == 2

        expected_metrics = {
            "callwatch_stack_distance": (Fraction(0), Fraction(4, 27), Fraction(2, 27)),
            "callwatch_call_order_distance": (Fraction(7, 45), Fraction(1, 3), Fraction(4, 45)),
            "nsys_structure_distance": (Fraction(7, 45), Fraction(1, 3), Fraction(4, 45)),
        }
        for mid, (exp_a, exp_b, exp_ab) in expected_metrics.items():
            m = rep.metrics[mid]
            assert math.isclose(m.a_value.value, float(exp_a), abs_tol=1e-12)
            assert math.isclose(m.b_value.value, float(exp_b), abs_tol=1e-12)
            assert math.isclose(m.ab_value.value, float(exp_ab), abs_tol=1e-12)

        assert math.isclose(rep.total_scores.a_total_score, float(Fraction(14, 135)), abs_tol=1e-12)
        assert math.isclose(rep.total_scores.b_total_score, float(Fraction(22, 81)), abs_tol=1e-12)
        assert math.isclose(
            rep.total_scores.ab_total_score, float(Fraction(34, 405)), abs_tol=1e-12
        )

        out_sw = evaluate_exec_diff(multi.swapped(), spec, methods)
        assert out_sw.is_ok and out_sw.report is not None
        rep_sw = out_sw.report
        assert rep_sw.matched_executions.assignment == rep.matched_executions.assignment.reversed()
        assert math.isclose(
            rep_sw.total_scores.a_total_score, rep.total_scores.b_total_score, abs_tol=1e-12
        )
        assert math.isclose(
            rep_sw.total_scores.b_total_score, rep.total_scores.a_total_score, abs_tol=1e-12
        )
        assert math.isclose(
            rep_sw.total_scores.ab_total_score, rep.total_scores.ab_total_score, abs_tol=1e-12
        )

    def test_shared_assignment_prevents_cherry_picking_conflicting_metrics(self) -> None:
        # 2-run counterexample: m1 prefers diagonal (0,0),(1,1); m2 prefers cross (0,1),(1,0).
        # Under ANY single shared assignment, equal-weight AB total must be 0.5 (never 0.0).
        a = [
            _exec_multi(
                {(1, 1): ["m1_0"]},
                extra={
                    (1, 1): {
                        "m1": ComparableFeature.int_feature(0),
                        "m2": ComparableFeature.int_feature(0),
                    }
                },
            ),
            _exec_multi(
                {(2, 1): ["m1_1"]},
                extra={
                    (2, 1): {
                        "m1": ComparableFeature.int_feature(1),
                        "m2": ComparableFeature.int_feature(1),
                    }
                },
            ),
        ]
        b = [
            _exec_multi(
                {(3, 1): ["m1_0"]},
                extra={
                    (3, 1): {
                        "m1": ComparableFeature.int_feature(0),
                        "m2": ComparableFeature.int_feature(1),
                    }
                },
            ),
            _exec_multi(
                {(4, 1): ["m1_1"]},
                extra={
                    (4, 1): {
                        "m1": ComparableFeature.int_feature(1),
                        "m2": ComparableFeature.int_feature(0),
                    }
                },
            ),
        ]

        def indicator_dist(feats: Sequence[ComparableFeature]) -> MetricValueOutcome:
            return MetricValueOutcome.ok(
                MetricValue.distance(0.0 if feats[0].value == feats[1].value else 1.0)
            )

        methods = EvaluatorMethods(
            {
                "m1": MetricFunction(_extra_selector("m1"), indicator_dist),
                "m2": MetricFunction(_extra_selector("m2"), indicator_dist),
            },
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSet",
        )
        out = evaluate_exec_diff(
            MultiExecution(a=a, b=b),
            EvaluatorSpec(["m1", "m2"], [0.5, 0.5]),
            methods,
        )
        assert out.is_ok and out.report is not None
        rep = out.report
        assert rep.metrics["m1"].matched_executions == rep.metrics["m2"].matched_executions
        assert rep.metrics["m1"].ab_value == MetricValue.distance(0.0)
        assert rep.metrics["m2"].ab_value == MetricValue.distance(1.0)
        assert math.isclose(rep.total_scores.ab_total_score, 0.5, abs_tol=1e-12)
