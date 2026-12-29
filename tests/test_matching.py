from __future__ import annotations

import itertools
import random

import pytest

from conftest import make_exec
from exec_diff import (
    BipartiteMatchingInput,
    ExecResult,
    MatchingDistanceOutcome,
    MultiExecution,
    Pair,
    assign_executions,
    bipartite_match,
    build_execution_matrix,
    match_thread_by_stack_set,
)


def _brute_min_cost(costs: list[list[float]]) -> float:
    m, n = len(costs), len(costs[0])
    best = float("inf")
    if m <= n:
        for cols in itertools.permutations(range(n), m):
            best = min(best, sum(costs[i][cols[i]] for i in range(m)))
    else:
        for rows in itertools.permutations(range(m), n):
            best = min(best, sum(costs[rows[j]][j] for j in range(n)))
    return best


@pytest.mark.parametrize("m,n", [(1, 1), (2, 3), (3, 2), (3, 3)])
def test_bipartite_matching_reaches_max_cardinality_minimum_cost(m: int, n: int) -> None:
    rng = random.Random(m * 10 + n)
    for _ in range(30):
        costs = [[float(rng.randrange(5)) for _ in range(n)] for _ in range(m)]
        outcome = bipartite_match(BipartiteMatchingInput(list(range(m)), list(range(n)), costs))
        assert outcome.is_ok, outcome.error
        result = outcome.result
        assert result is not None
        assert len(result.pairs) == min(m, n)
        assert result.total_cost == pytest.approx(_brute_min_cost(costs))
        assert len(result.unmatched_left) == m - min(m, n)
        assert len(result.unmatched_right) == n - min(m, n)


def test_bipartite_rejects_negative_cost() -> None:
    outcome = bipartite_match(BipartiteMatchingInput([0], [0], [[-1.0]]))
    assert not outcome.is_ok
    assert "non-negative" in (outcome.error or "")


def test_execution_assignment_rejects_non_square_cost_matrix() -> None:
    outcome = assign_executions([[0.0, 1.0]])
    assert outcome.is_ok
    assert outcome.assignment is not None
    assert len(outcome.assignment.execution_pairs) == 1
    assert outcome.assignment.unmatched_b == (1,)


def test_equal_cost_assignment_is_stable_when_ab_is_swapped() -> None:
    costs = [
        [0.5, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ]

    def execution(group: str, index: int) -> ExecResult:
        result = make_exec({})
        return ExecResult(
            callwatch=result.callwatch,
            nsys=result.nsys,
            extra={"group": group, "index": index},
        )

    a = [execution("a", i) for i in range(3)]
    b = [execution("b", j) for j in range(3)]

    def distance(pair: Pair[ExecResult], _thread_pairs: object) -> MatchingDistanceOutcome:
        first = pair.first.extra
        second = pair.second.extra
        if first["group"] == "a":
            i, j = first["index"], second["index"]
        else:
            i, j = second["index"], first["index"]
        return MatchingDistanceOutcome.ok(costs[i][j])

    def solve(result: MultiExecution[ExecResult]):
        threads = match_thread_by_stack_set(result)
        assert threads.is_ok, threads.error
        assert threads.matrix is not None
        outcome = build_execution_matrix(
            result,
            threads.matrix,
            distance=distance,
        )
        assert outcome.is_ok, outcome.error
        assert outcome.matrix is not None
        return list(outcome.matrix.assignment.execution_pairs)

    direct = solve(MultiExecution(a, b))
    swapped = solve(MultiExecution(b, a))
    direct_pairs = sorted((p.second, p.first) for p in direct)
    swapped_pairs = sorted((p.first, p.second) for p in swapped)
    assert direct_pairs == swapped_pairs


def test_bipartite_matching_preserves_sub_scale_cost_difference() -> None:
    costs = [[0.5, 0.5], [0.4999999999999, 0.5]]
    outcome = bipartite_match(BipartiteMatchingInput([0, 1], [0, 1], costs))
    assert outcome.is_ok, outcome.error
    assert outcome.result is not None
    assert {(p.left, p.right) for p in outcome.result.pairs} == {(0, 1), (1, 0)}
    assert outcome.result.total_cost == pytest.approx(0.9999999999999)
