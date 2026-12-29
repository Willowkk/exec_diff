"""Tests for whole-row execution matching and adversarial equal-cost A/B tie symmetry."""

from __future__ import annotations

from exec_diff import (
    CallwatchData,
    CallwatchThreadData,
    EvaluatorSpec,
    ExecResult,
    ExecutionAssignment,
    ExecutionDistanceData,
    ExecutionDistanceValue,
    ExecutionGroupDistances,
    ExecutionPairIndices,
    MatchedExecutionMatrix,
    MatchingDistanceOutcome,
    MultiExecution,
    NsysData,
    NsysRowId,
    Pair,
    assign_executions,
    build_execution_matrix,
    default_evaluator_methods,
    evaluate_exec_diff,
    match_execution_by_nsys_timeline,
    match_execution_by_stack_seq,
    match_execution_by_stack_set,
    match_thread_by_stack_set,
    validate_execution_distance_data,
    validate_matched_executions,
)


def _exec(
    pid: int,
    stacks: list[str],
    nsys_events: list[str],
) -> ExecResult:
    return ExecResult(
        callwatch=CallwatchData({(pid, pid): CallwatchThreadData.from_stack_seq(stacks)}),
        nsys=NsysData({NsysRowId.thread_id(pid, pid): nsys_events}),
    )


class TestExecutionMatching:
    def test_assign_executions_and_validate_matched_executions(self) -> None:
        a = [_exec(100, ["s0"], ["e0"]), _exec(101, ["s1"], ["e1"])]
        b = [_exec(200, ["s1"], ["e1"]), _exec(201, ["s0"], ["e0"])]
        multi = MultiExecution(a=a, b=b)

        tm_out = match_thread_by_stack_set(multi)
        assert tm_out.is_ok and tm_out.matrix is not None

        em_out = match_execution_by_stack_set(multi, tm_out.matrix)
        assert em_out.is_ok and em_out.matrix is not None
        em = em_out.matrix
        assert em.matching_costs == ((1.0, 0.0), (0.0, 1.0))
        assert em.assignment.execution_pairs == (Pair(0, 1), Pair(1, 0))
        assert em.assignment.unmatched_a == ()
        assert em.assignment.unmatched_b == ()
        assert validate_matched_executions(multi, em).is_ok

        # Suboptimal execution assignment is rejected by ValidateMatchedExecutions
        forged = MatchedExecutionMatrix(
            matching_costs=em.matching_costs,
            assignment=ExecutionAssignment(execution_pairs=[Pair(0, 0), Pair(1, 1)]),
        )
        val = validate_matched_executions(multi, forged)
        assert not val.is_ok and val.error is not None and "not minimal" in val.error

    def test_adversarial_3cycle_equal_cost_tie_preserves_ab_symmetry(self) -> None:
        """Adversarial test for equal-cost execution tie when matching and scoring features differ!

        Construct 3 A executions and 3 B executions whose callwatch_stack matching cost matrix is
        the symmetric 3-cycle tie matrix:
            C = [[1, 0, 0],
                 [0, 1, 0],
                 [0, 0, 1]]
        (Wait: with a custom matching cost or callwatch stacks giving cost 1 on diagonal and 0.5
        off-diagonal:
            A0={x,y}, A1={y,z}, A2={z,x}
            B0={z},   B1={x},   B2={y} ->
            Wait: check FeaturewiseGini!
            A0={y,z} vs B0={x}: disjoint -> 1.0
            A0={y,z} vs B1={y}: y matches(0), z only in A0(1) -> 0.5
            A0={y,z} vs B2={z}: z matches(0), y only in A0(1) -> 0.5!
            SO:
            A0={y,z}, A1={z,x}, A2={x,y}
            B0={x},   B1={y},   B2={z}
            gives EXACT matching cost matrix:
                C = [[1.0, 0.5, 0.5],
                     [0.5, 1.0, 0.5],
                     [0.5, 0.5, 1.0]]
        The two optimal assignments are BOTH 3-cycles (M1^T == M2 != M1):
            M1 = [(0,1), (1,2), (2,0)]  (total cost = 1.5)
            M2 = [(0,2), (1,0), (2,1)]  (total cost = 1.5)

        Now give nsys_structure_distance DIFFERENT events so:
            - On M1: A0~B1, A1~B2, A2~B0 match identically (nsys distance = 0.0)!
            - On M2: A0!=B2, A1!=B0, A2!=B1 are completely disjoint (nsys distance = 1.0)!

        Without canonical A/B orientation, naive lexicographic index tie-breaking picks M1 for
        (A, B) -> nsys ab_value = 0.0, and picks M1-in-B-coords = M2 for (B, A) -> nsys ab_value
        = 1.0, BREAKING cross-group symmetry!
        With canonical orientation in BuildExecutionMatrix, (A, B) and (B, A) MUST select exact
        transposed pairs and yield IDENTICAL ab_value and ab_total_score!
        """
        a = [
            _exec(10, ["y", "z"], ["n1", "n1", "n1"]),
            _exec(11, ["z", "x"], ["n2", "n2", "n2"]),
            _exec(12, ["x", "y"], ["n0", "n0", "n0"]),
        ]
        b = [
            _exec(20, ["x"], ["n0", "n0", "n0"]),
            _exec(21, ["y"], ["n1", "n1", "n1"]),
            _exec(22, ["z"], ["n2", "n2", "n2"]),
        ]
        multi_ab = MultiExecution(a=a, b=b)
        multi_ba = multi_ab.swapped()

        spec = EvaluatorSpec(
            metric_ids=["callwatch_stack_distance", "nsys_structure_distance"],
            weights=[0.5, 0.5],
        )
        methods = default_evaluator_methods(
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSet",
        )

        out_ab = evaluate_exec_diff(multi_ab, spec, methods)
        out_ba = evaluate_exec_diff(multi_ba, spec, methods)
        assert out_ab.is_ok and out_ab.report is not None
        assert out_ba.is_ok and out_ba.report is not None

        r_ab = out_ab.report
        r_ba = out_ba.report

        # Verify the matching cost matrix is indeed the exact 3-cycle tie matrix
        expected_c = (
            (1.0, 0.5, 0.5),
            (0.5, 1.0, 0.5),
            (0.5, 0.5, 1.0),
        )
        assert r_ab.matched_executions.matching_costs == expected_c
        assert r_ba.matched_executions.matching_costs == expected_c

        # Verify exact transposed assignment!
        assert r_ba.matched_executions.assignment == r_ab.matched_executions.assignment.reversed()

        # Verify EVERY metric and total score satisfies exact A/B symmetry!
        for mid in spec.metric_ids:
            m_ab = r_ab.metrics[mid]
            m_ba = r_ba.metrics[mid]
            assert m_ab.a_value == m_ba.b_value
            assert m_ab.b_value == m_ba.a_value
            assert m_ab.ab_value == m_ba.ab_value

        assert r_ab.total_scores.a_total_score == r_ba.total_scores.b_total_score
        assert r_ab.total_scores.b_total_score == r_ba.total_scores.a_total_score
        assert r_ab.total_scores.ab_total_score == r_ba.total_scores.ab_total_score

    def test_custom_execution_distance_error_propagates_cleanly(self) -> None:
        a = [_exec(10, ["a"], ["e"]), _exec(11, ["a"], ["e"])]
        b = [_exec(20, ["a"], ["e"]), _exec(21, ["a"], ["e"])]
        multi = MultiExecution(a=a, b=b)
        tm = match_thread_by_stack_set(multi).matrix
        assert tm is not None

        def bad_dist(_pair, _threads) -> MatchingDistanceOutcome:
            return MatchingDistanceOutcome.err("boom")

        out = build_execution_matrix(multi, tm, distance=bad_dist)
        assert not out.is_ok and out.error == "boom"

        def out_of_range(_pair, _threads) -> MatchingDistanceOutcome:
            return MatchingDistanceOutcome.ok(1.5)

        out2 = build_execution_matrix(multi, tm, distance=out_of_range)
        assert not out2.is_ok and out2.error is not None and "out of [0, 1]" in out2.error

        def asymmetric_dist(pair, _threads) -> MatchingDistanceOutcome:
            tid_first = pair.first.candidate_thread_ids()[0][0]
            tid_second = pair.second.candidate_thread_ids()[0][0]
            return MatchingDistanceOutcome.ok(0.1 if tid_first < tid_second else 0.9)

        out3 = build_execution_matrix(multi, tm, distance=asymmetric_dist)
        assert not out3.is_ok and out3.error is not None and "symmetric" in out3.error

    def test_assign_executions_rejects_invalid_matrix(self) -> None:
        assert not assign_executions([]).is_ok
        assert not assign_executions([[]]).is_ok
        assert not assign_executions([[0.1], [0.2, 0.3]]).is_ok
        assert not assign_executions([[-0.1]]).is_ok

    def test_validate_execution_distance_data_catches_inconsistencies(self) -> None:
        v0 = ExecutionDistanceValue(distance=0.2, evidence="ok")
        g_good = ExecutionGroupDistances(
            execution_count=2,
            pairwise_distances=[[0.0, 0.2], [0.2, 0.0]],
            values={ExecutionPairIndices(0, 1): v0},
        )
        d_good = ExecutionDistanceData(
            a_group=g_good,
            b_group=g_good,
            cross_values=[[v0, v0], [v0, v0]],
        )
        assert validate_execution_distance_data(d_good).is_ok

        # Non-zero diagonal
        g_bad_diag = ExecutionGroupDistances(
            execution_count=2,
            pairwise_distances=[[0.1, 0.2], [0.2, 0.0]],
            values={ExecutionPairIndices(0, 1): v0},
        )
        d_bad_diag = ExecutionDistanceData(
            a_group=g_bad_diag,
            b_group=g_good,
            cross_values=[[v0, v0], [v0, v0]],
        )
        assert not validate_execution_distance_data(d_bad_diag).is_ok

        # Matrix disagrees with values
        g_bad_val = ExecutionGroupDistances(
            execution_count=2,
            pairwise_distances=[[0.0, 0.5], [0.5, 0.0]],
            values={ExecutionPairIndices(0, 1): v0},
        )
        d_bad_val = ExecutionDistanceData(
            a_group=g_bad_val,
            b_group=g_good,
            cross_values=[[v0, v0], [v0, v0]],
        )
        assert not validate_execution_distance_data(d_bad_val).is_ok

    def test_seq_and_nsys_execution_matchers(self) -> None:
        a = [
            _exec(10, ["a", "b", "a", "b"], ["cudaMalloc", "cudaFree"]),
            _exec(11, ["a", "a", "b", "b"], ["osrt:read", "osrt:write"]),
        ]
        b = [
            _exec(20, ["a", "a", "b", "b"], ["osrt:read", "osrt:write"]),
            _exec(21, ["a", "b", "a", "b"], ["cudaMalloc", "cudaFree"]),
        ]
        multi = MultiExecution(a=a, b=b)
        tm = match_thread_by_stack_set(multi).matrix
        assert tm is not None

        em_seq = match_execution_by_stack_seq(multi, tm)
        assert em_seq.is_ok and em_seq.matrix is not None
        assert em_seq.matrix.assignment.execution_pairs == (Pair(0, 1), Pair(1, 0))

        em_nsys = match_execution_by_nsys_timeline(multi, tm)
        assert em_nsys.is_ok and em_nsys.matrix is not None
        assert em_nsys.matrix.assignment.execution_pairs == (Pair(0, 1), Pair(1, 0))
