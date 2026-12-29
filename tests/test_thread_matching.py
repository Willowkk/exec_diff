"""Tests for two-star thread matching, validation, and A/B center symmetry."""

from __future__ import annotations

import math

import pytest

from exec_diff import (
    CallwatchData,
    CallwatchThreadData,
    ExecResult,
    ExecutionPairIndices,
    ExecutionPairThreadMatch,
    MatchedThreadMatrix,
    MultiExecution,
    NsysData,
    NsysRowId,
    Pair,
    StarThreadMatrix,
    TwoGroupExecutionPairMatches,
    build_execution_group_matches,
    build_two_star_thread_matrix,
    is_rp_expr_available,
    make_execution_pair_matcher,
    match_thread_by_nsys_timeline,
    match_thread_by_stack_seq,
    match_thread_by_stack_set,
    validate_matched_thread_matrix,
    validate_matched_threads,
)


def _exec(
    cw_threads: dict[tuple[int, int], list[str]],
    nsys_threads: dict[tuple[int, int], list[str]] | None = None,
    raw_rows: dict[int, list[str]] | None = None,
) -> ExecResult:
    cw = CallwatchData(
        {tid: CallwatchThreadData.from_stack_seq(seq) for tid, seq in cw_threads.items()}
    )
    row_map: dict[NsysRowId, list[str]] = {}
    if nsys_threads is not None:
        for tid, seq in nsys_threads.items():
            row_map[NsysRowId.from_thread_id(tid)] = seq
    if raw_rows is not None:
        for uid, seq in raw_rows.items():
            row_map[NsysRowId.raw_row_uid(uid)] = seq
    return ExecResult(callwatch=cw, nsys=NsysData(row_map))


class TestTwoStarThreadMatching:
    def test_pair_distance_formula_empty_and_unmatched(self) -> None:
        empty_exec = _exec({})
        one_thread = _exec({(10, 10): ["a"]})
        two_threads = _exec({(20, 20): ["a"], (20, 21): ["b"]})

        out0 = match_thread_by_stack_set(
            MultiExecution([empty_exec, empty_exec], [empty_exec, empty_exec])
        )
        assert out0.is_ok and out0.matrix is not None
        assert out0.matrix.a_star.pairwise_distances == ((0.0, 0.0), (0.0, 0.0))
        assert out0.matrix.num_columns == 0

        matcher = make_execution_pair_matcher(lambda _a, _ta, _b, _tb: 0.0)
        res_0_vs_1 = matcher(Pair(empty_exec, one_thread))
        assert res_0_vs_1.is_ok and res_0_vs_1.match is not None
        assert res_0_vs_1.match.distance == 1.0
        assert res_0_vs_1.match.unmatched_second == ((10, 10),)

        res_1_vs_2 = matcher(Pair(one_thread, two_threads))
        assert res_1_vs_2.is_ok and res_1_vs_2.match is not None
        assert math.isclose(res_1_vs_2.match.distance, 0.5, abs_tol=1e-12)
        assert len(res_1_vs_2.match.thread_pairs) == 1
        assert len(res_1_vs_2.match.unmatched_second) == 1

    def test_star_center_selection_and_canonical_column_ordering(self) -> None:
        a_0 = _exec({(100, 1): ["A"], (100, 2): ["B"], (100, 3): ["X"]})
        a_1 = _exec({(110, 10): ["A"], (110, 20): ["B"]})
        a_2 = _exec({(120, 10): ["A"], (120, 20): ["B"]})

        b_0 = _exec({(200, 5): ["B"], (200, 6): ["A"], (200, 7): ["C"]})
        b_1 = _exec({(210, 5): ["B"], (210, 6): ["A"], (210, 7): ["C"], (210, 8): ["Y"]})
        b_2 = _exec({(220, 5): ["B"], (220, 6): ["A"], (220, 7): ["C"]})

        multi = MultiExecution(a=[a_0, a_1, a_2], b=[b_0, b_1, b_2])
        outcome = match_thread_by_stack_set(multi)
        assert outcome.is_ok and outcome.matrix is not None
        matched = outcome.matrix
        assert validate_matched_threads(multi, matched).is_ok

        assert matched.a_star.center_execution_index == 1
        assert matched.b_star.center_execution_index == 0
        assert matched.center_thread_pairs == (
            Pair((110, 10), (200, 6)),
            Pair((110, 20), (200, 5)),
        )
        assert matched.num_columns == 5
        tm = matched.thread_id_matrix
        assert tm.a[0] == ((100, 1), (100, 2), None, (100, 3), None)
        assert tm.a[1] == ((110, 10), (110, 20), None, None, None)
        assert tm.a[2] == ((120, 10), (120, 20), None, None, None)
        assert tm.b[0] == ((200, 6), (200, 5), (200, 7), None, None)
        assert tm.b[1] == ((210, 6), (210, 5), (210, 7), None, (210, 8))
        assert tm.b[2] == ((220, 6), (220, 5), (220, 7), None, None)

        # Swapping A and B swaps a_star/b_star and exactly reverses center_thread_pairs
        swapped_out = match_thread_by_stack_set(multi.swapped())
        assert swapped_out.is_ok and swapped_out.matrix is not None
        sw = swapped_out.matrix
        assert sw.a_star == matched.b_star
        assert sw.b_star == matched.a_star
        assert sw.center_thread_pairs == tuple(
            sorted(
                (Pair(p.second, p.first) for p in matched.center_thread_pairs),
                key=lambda p: (p.first, p.second),
            )
        )

    def test_center_thread_match_3cycle_tie_is_symmetric_under_ab_swap(self) -> None:
        # Three threads on A and B with 3-cycle equal-cost thread distance matrix:
        #   cost[i][j] = 1 if i == j else 0
        # Because ExecResult signatures differ (distinct nsys timelines), canonical orientation
        # ensures center_thread_pairs reverses identically when A and B are swapped!
        a_exec = _exec(
            {(1, 0): ["u0"], (1, 1): ["u1"], (1, 2): ["u2"]},
            {(1, 0): ["eA0"], (1, 1): ["eA1"], (1, 2): ["eA2"]},
        )
        b_exec = _exec(
            {(2, 0): ["v0"], (2, 1): ["v1"], (2, 2): ["v2"]},
            {(2, 0): ["eB0"], (2, 1): ["eB1"], (2, 2): ["eB2"]},
        )

        def cycle_cost(
            e1: ExecResult,
            t1: tuple[int, int],
            e2: ExecResult,
            t2: tuple[int, int],
        ) -> float:
            if e1 is e2:
                return 0.0 if t1 == t2 else 1.0
            return 1.0 if t1[1] == t2[1] else 0.0

        pair_matcher = make_execution_pair_matcher(cycle_cost)
        multi = MultiExecution([a_exec, a_exec], [b_exec, b_exec])
        m1 = build_two_star_thread_matrix(multi, match_execution_pair=pair_matcher)
        m2 = build_two_star_thread_matrix(multi.swapped(), match_execution_pair=pair_matcher)
        assert m1.is_ok and m1.matrix is not None
        assert m2.is_ok and m2.matrix is not None
        expected_rev = tuple(
            sorted(
                (Pair(p.second, p.first) for p in m1.matrix.center_thread_pairs),
                key=lambda p: (p.first, p.second),
            )
        )
        assert m2.matrix.center_thread_pairs == expected_rev

    def test_raw_row_uid_excluded_and_missing_feature_returns_error(self) -> None:
        r0 = _exec({(1, 1): ["f"]}, {(1, 1): ["e1"]}, raw_rows={99: ["gpu_summary"]})
        r1 = _exec({(2, 2): ["f"]}, {(2, 2): ["e1"]}, raw_rows={88: ["other_summary"]})
        assert r0.candidate_thread_ids() == ((1, 1),)
        out = match_thread_by_stack_set(MultiExecution([r0, r1], [r0, r1]))
        assert out.is_ok and out.matrix is not None and out.matrix.num_columns == 1

        # Missing callwatch for candidate thread (1, 2) -> error outcome
        bad0 = _exec({(1, 1): ["f"]}, {(1, 1): ["e1"], (1, 2): ["e2"]})
        bad1 = _exec({(2, 1): ["f"]}, {(2, 1): ["e1"], (2, 2): ["e2"]})
        err_out = match_thread_by_stack_set(MultiExecution([bad0, bad1], [bad0, bad1]))
        assert not err_out.is_ok and err_out.error is not None
        assert "Missing required callwatch matching feature" in err_out.error

    @pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
    def test_stack_seq_and_nsys_timeline_matchers(self) -> None:
        r0 = _exec(
            {(10, 1): ["a", "a", "b", "b"], (10, 2): ["a", "b", "a", "b"]},
            {(10, 1): ["cudaMalloc", "cudaFree"], (10, 2): ["osrt:read", "osrt:write"]},
        )
        r1 = _exec(
            {(20, 9): ["a", "b", "a", "b"], (20, 8): ["a", "a", "b", "b"]},
            {(20, 9): ["osrt:read", "osrt:write"], (20, 8): ["cudaMalloc", "cudaFree"]},
        )
        multi = MultiExecution([r0, r1], [r1, r0])

        m_seq = match_thread_by_stack_seq(multi)
        assert m_seq.is_ok and m_seq.matrix is not None
        assert validate_matched_threads(multi, m_seq.matrix).is_ok
        assert m_seq.matrix.a_star.pairwise_distances[0][1] == 0.0

        m_nsys = match_thread_by_nsys_timeline(multi)
        assert m_nsys.is_ok and m_nsys.matrix is not None
        assert validate_matched_threads(multi, m_nsys.matrix).is_ok
        assert m_nsys.matrix.a_star.pairwise_distances[0][1] == 0.0
        assert m_nsys.matrix.center_thread_pairs == (
            Pair((10, 1), (20, 8)),
            Pair((10, 2), (20, 9)),
        )

    def test_validate_matched_threads_catches_forged_matrices(self) -> None:
        r0 = _exec({(1, 1): ["a"], (1, 2): ["b"]})
        r1 = _exec({(2, 1): ["a"], (2, 2): ["b"]})
        multi = MultiExecution([r0, r1], [r0, r1])
        matcher = make_execution_pair_matcher(lambda _a, _ta, _b, _tb: 0.0)

        gm_out = build_execution_group_matches([r0, r1], matcher)
        assert gm_out.is_ok and gm_out.group_matches is not None
        gm = gm_out.group_matches
        two_gm = TwoGroupExecutionPairMatches(a=gm, b=gm)
        assert two_gm.a.execution_count == 2

        # Wrong center index on tie (must pick 0, not 1)
        bad_star = StarThreadMatrix(
            group_matches=gm,
            center_execution_index=1,
            pairwise_distances=[[0.0, 0.0], [0.0, 0.0]],
            execution_thread_ids=[[(1, 1), (1, 2)], [(2, 1), (2, 2)]],
        )
        bad_mat = MatchedThreadMatrix(
            a_star=bad_star,
            b_star=bad_star,
            center_thread_pairs=[Pair((2, 1), (2, 1)), Pair((2, 2), (2, 2))],
            thread_id_matrix=MultiExecution(
                [[(1, 1), (1, 2)], [(2, 1), (2, 2)]],
                [[(1, 1), (1, 2)], [(2, 1), (2, 2)]],
            ),
        )
        with pytest.raises(ValueError, match="does not minimize row sums"):
            validate_matched_thread_matrix(bad_mat, multi)

        # Star column contradicts group_matches (swapped partners in row 1)
        swapped_col_star = StarThreadMatrix(
            group_matches=gm,
            center_execution_index=0,
            pairwise_distances=[[0.0, 0.0], [0.0, 0.0]],
            execution_thread_ids=[[(1, 1), (1, 2)], [(2, 2), (2, 1)]],
        )
        swapped_mat = MatchedThreadMatrix(
            a_star=swapped_col_star,
            b_star=swapped_col_star,
            center_thread_pairs=[Pair((1, 1), (1, 1)), Pair((1, 2), (1, 2))],
            thread_id_matrix=MultiExecution(
                [[(1, 1), (1, 2)], [(2, 2), (2, 1)]],
                [[(1, 1), (1, 2)], [(2, 2), (2, 1)]],
            ),
        )
        with pytest.raises(ValueError, match="from center match"):
            validate_matched_thread_matrix(swapped_mat, multi)

        # Reversed ExecutionPairThreadMatch works cleanly
        m = ExecutionPairThreadMatch(0.25, [Pair((1, 1), (2, 1))], [(1, 2)], [])
        rev = m.reversed()
        assert rev.thread_pairs == (Pair((2, 1), (1, 1)),)
        assert rev.unmatched_first == ()
        assert rev.unmatched_second == ((1, 2),)
        assert ExecutionPairIndices(0, 1).to_key() == "0:1"

    def test_custom_asymmetric_thread_cost_rejected(self) -> None:
        r0 = _exec({(1, 1): ["a"]})
        r1 = _exec({(2, 1): ["b"]})

        def asym_cost(_e1, t1, _e2, t2) -> float:
            return 0.1 if t1 < t2 else 0.9

        pair_matcher = make_execution_pair_matcher(asym_cost)
        out = pair_matcher(Pair(r0, r1))
        assert not out.is_ok and out.error is not None and "symmetric" in out.error
