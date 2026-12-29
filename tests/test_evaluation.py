from __future__ import annotations

import math
import random

import pytest

from conftest import identity_execution_matcher, make_exec, one_thread_exec
from exec_diff import (
    EvaluatorSpec,
    ExecutionPairIndices,
    MultiExecution,
    default_evaluator_methods,
    evaluate_exec_diff,
)


def _evaluate(result: MultiExecution, *, execution_matcher=None):
    return evaluate_exec_diff(
        result=result,
        spec=EvaluatorSpec(["callwatch_stack_distance"], [1.0]),
        methods=default_evaluator_methods(execution_matcher=execution_matcher),
    )


def test_all_intra_pairs_and_shared_assignment_mean() -> None:
    a_counts = [1, 2, 5]
    b_counts = [3, 4, 6]
    result = MultiExecution(
        [one_thread_exec(count, tid=(10, 1)) for count in a_counts],
        [one_thread_exec(count, tid=(20, 1)) for count in b_counts],
    )
    outcome = _evaluate(result, execution_matcher=identity_execution_matcher(3))
    assert outcome.is_ok, outcome.error
    assert outcome.report is not None
    metric = outcome.report.metrics["callwatch_stack_distance"]

    def distance(x: int, y: int) -> float:
        return abs(x - y) / (x + y)

    expected_a = math.fsum([distance(1, 2), distance(1, 5), distance(2, 5)]) / 3
    expected_b = math.fsum([distance(3, 4), distance(3, 6), distance(4, 6)]) / 3
    expected_ab = math.fsum([distance(x, y) for x, y in zip(a_counts, b_counts, strict=True)]) / 3
    assert metric.a_value.value == pytest.approx(expected_a)
    assert metric.b_value.value == pytest.approx(expected_b)
    assert metric.ab_value.value == pytest.approx(expected_ab)
    assert metric.distances.a_group.values.keys() == {
        ExecutionPairIndices(0, 1),
        ExecutionPairIndices(0, 2),
        ExecutionPairIndices(1, 2),
    }
    serialized_metric = outcome.report.to_dict()["metrics"]["callwatch_stack_distance"]
    assert "matched_threads" in serialized_metric
    assert "matched_executions" in serialized_metric


def test_missing_thread_differs_from_genuine_empty_thread() -> None:
    a0 = make_exec({(10, 1): ["step"], (10, 2): []})
    a1 = make_exec({(11, 1): ["step"], (11, 2): []})
    b0 = make_exec({(20, 1): ["step"], (20, 2): []})
    b1 = make_exec({(21, 1): ["step"], (21, 2): [], (21, 3): ["extra"]})
    outcome = _evaluate(MultiExecution([a0, a1], [b0, b1]))
    assert outcome.is_ok, outcome.error
    assert outcome.report is not None
    metric = outcome.report.metrics["callwatch_stack_distance"]
    assert metric.matched_threads.num_columns == 3
    assert metric.a_value.value == 0.0
    assert metric.b_value.value == pytest.approx(1 / 3)


def test_all_threads_empty_returns_zero() -> None:
    empty = make_exec({})
    outcome = _evaluate(MultiExecution([empty, empty], [empty, empty]))
    assert outcome.is_ok, outcome.error
    assert outcome.report is not None
    metric = outcome.report.metrics["callwatch_stack_distance"]
    assert metric.matched_threads.num_columns == 0
    assert metric.a_value.value == metric.b_value.value == metric.ab_value.value == 0.0


def test_non_thread_nsys_rows_do_not_participate() -> None:
    a = make_exec({(1, 1): ["call"]}, {(1, 1): ["event"]}, {99: ["raw"] * 5})
    b = make_exec({(2, 1): ["call"]}, {(2, 1): ["event"]}, {100: ["other"]})
    outcome = _evaluate(MultiExecution([a, a], [b, b]))
    assert outcome.is_ok, outcome.error
    assert outcome.report is not None
    assert outcome.report.matched_threads.num_columns == 1


def test_swapping_groups_preserves_cross_distance_and_swaps_intrinsic() -> None:
    rng = random.Random(20261229)

    def group(base: int):
        runs = []
        for i in range(3):
            stacks = {}
            for t in range(2):
                stacks[(base + i, t + 1)] = [
                    f"stack_{rng.randrange(4)}" for _ in range(rng.randrange(1, 8))
                ]
            runs.append(make_exec(stacks))
        return runs

    result = MultiExecution(group(100), group(200))
    direct = _evaluate(result)
    swapped = _evaluate(result.swapped())
    assert direct.is_ok, direct.error
    assert swapped.is_ok, swapped.error
    assert direct.report is not None and swapped.report is not None
    x = direct.report.total_scores
    y = swapped.report.total_scores
    assert y.a_total_score == pytest.approx(x.b_total_score)
    assert y.b_total_score == pytest.approx(x.a_total_score)
    assert y.ab_total_score == pytest.approx(x.ab_total_score)

    direct_pairs = [
        (p.first, p.second) for p in direct.report.matched_executions.assignment.execution_pairs
    ]
    swapped_pairs = [
        (p.first, p.second) for p in swapped.report.matched_executions.assignment.execution_pairs
    ]
    assert sorted((b, a) for a, b in direct_pairs) == sorted(swapped_pairs)


def test_invalid_group_size_is_rejected() -> None:
    empty = make_exec({})
    outcome = _evaluate(MultiExecution([empty], [empty]))
    assert not outcome.is_ok
    assert "N >= 2" in (outcome.error or "")
