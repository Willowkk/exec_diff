"""Tests for ValidateEvaluationInputs and execution-data invariants."""

from __future__ import annotations

import pytest

from exec_diff import (
    CallwatchData,
    CallwatchThreadData,
    EvaluatorMethods,
    EvaluatorSpec,
    ExecResult,
    MetricBoundary,
    MetricFunction,
    MetricValue,
    MultiExecution,
    NsysData,
    NsysRowId,
    default_evaluator_methods,
    validate_evaluation_inputs,
)


def _make_exec(pid: int) -> ExecResult:
    return ExecResult(
        callwatch=CallwatchData({(pid, pid): CallwatchThreadData.from_stack_seq(["a", "b"])}),
        nsys=NsysData({NsysRowId.thread_id(pid, pid): ["cudaMalloc", "cudaFree"]}),
    )


def _make_valid(n: int = 2) -> MultiExecution[ExecResult]:
    return MultiExecution(
        a=[_make_exec(100 + i) for i in range(n)],
        b=[_make_exec(200 + i) for i in range(n)],
    )


class TestValidateEvaluationInputs:
    def test_valid_n2_and_zero_weight_on_one_metric(self) -> None:
        result = _make_valid(2)
        spec = EvaluatorSpec(
            metric_ids=["callwatch_stack_distance", "nsys_structure_distance"],
            weights=[0.0, 1.0],
        )
        assert validate_evaluation_inputs(result, spec, default_evaluator_methods()).is_ok

    @pytest.mark.parametrize("n", [0, 1])
    def test_rejects_n_less_than_2(self, n: int) -> None:
        res = validate_evaluation_inputs(
            _make_valid(n),
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            default_evaluator_methods(),
        )
        assert not res.is_ok and res.error is not None and "N >= 2" in res.error

    def test_rejects_unequal_group_lengths(self) -> None:
        result = MultiExecution(
            a=[_make_exec(100 + i) for i in range(2)],
            b=[_make_exec(200 + i) for i in range(3)],
        )
        res = validate_evaluation_inputs(
            result,
            EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
            default_evaluator_methods(),
        )
        assert not res.is_ok and res.error is not None and "equal length" in res.error

    def test_callwatch_and_nsys_invariants(self) -> None:
        empty = CallwatchThreadData.empty()
        assert empty.stack_counts == {} and empty.stack_seq == ()
        with pytest.raises(ValueError, match="stack_seq counts must equal stack_counts"):
            CallwatchThreadData(stack_counts={"a": 2}, stack_seq=["a"])
        with pytest.raises(ValueError, match="positive int"):
            CallwatchThreadData(stack_counts={"a": 0}, stack_seq=[])

        ndata = NsysData.from_dict(
            {"row2timeline_data": {"thread:100:101": ["cudaMalloc"], "raw:42": ["gpu_meta"]}}
        )
        assert ndata.thread_timelines() == {(100, 101): ("cudaMalloc",)}
        assert NsysData.from_dict(ndata.to_dict()) == ndata

    def test_rejects_invalid_specs_scalar_metrics_and_non_distance_boundaries(self) -> None:
        result = _make_valid(2)
        methods = default_evaluator_methods()

        bad_specs = [
            EvaluatorSpec([], []),
            EvaluatorSpec(["callwatch_stack_distance"], [0.5, 0.5]),
            EvaluatorSpec(["$callwatch_stack_distance"], [1.0]),
            EvaluatorSpec(["callwatch_stack_distance", "callwatch_stack_distance"], [0.5, 0.5]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [0.0, 0.0]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [-0.2, 1.2]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [0.4, 0.4]),
            EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [1e308, 1e308]),
            EvaluatorSpec(["callwatch_stack_distance"], [float("nan")]),
            EvaluatorSpec(["callwatch_stack_distance"], [float("inf")]),
            EvaluatorSpec(["unknown_metric"], [1.0]),
        ]
        for spec in bad_specs:
            assert not validate_evaluation_inputs(result, spec, methods).is_ok

        # ScalarStddev / ScalarCV rejected from ExecDiff scoring
        bad_scalar_methods = EvaluatorMethods(
            {
                "lat_std": MetricFunction(
                    feature_selector="CallwatchStackCounts",
                    calc_metric="ScalarStddev",
                    boundary=MetricBoundary.unbounded(
                        MetricValue.smaller_is_better(0.0, unit="ms")
                    ),
                )
            }
        )
        res_scalar = validate_evaluation_inputs(
            result, EvaluatorSpec(["lat_std"], [1.0]), bad_scalar_methods
        )
        assert not res_scalar.is_ok and res_scalar.error is not None
        assert "distance" in res_scalar.error

        # Similarity boundary rejected from ExecDiff
        similarity_methods = EvaluatorMethods(
            {
                "similarity_m": MetricFunction(
                    feature_selector="CallwatchStackCounts",
                    calc_metric="FeaturewiseGini",
                    boundary=MetricBoundary.similarity(),
                )
            }
        )
        res_similarity = validate_evaluation_inputs(
            result, EvaluatorSpec(["similarity_m"], [1.0]), similarity_methods
        )
        assert not res_similarity.is_ok

    def test_rejects_source_absence_for_candidate_thread(self) -> None:
        # Thread (1, 2) present in callwatch ONLY -> missing from nsys is a hard contract error!
        a0 = ExecResult(
            callwatch=CallwatchData(
                {
                    (1, 1): CallwatchThreadData.from_stack_seq(["m"]),
                    (1, 2): CallwatchThreadData.from_stack_seq(["h"]),
                }
            ),
            nsys=NsysData({NsysRowId.thread_id(1, 1): ["cudaMalloc"]}),
        )
        ok_exec = _make_exec(2)
        res = validate_evaluation_inputs(
            MultiExecution([a0, ok_exec], [ok_exec, ok_exec]),
            EvaluatorSpec(["nsys_structure_distance"], [1.0]),
            default_evaluator_methods(),
        )
        assert not res.is_ok and res.error is not None
        assert "missing required nsys feature" in res.error
