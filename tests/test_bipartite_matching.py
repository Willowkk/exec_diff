"""Tests for generic BipartiteMatcher and ValidateBipartiteMatching."""

from __future__ import annotations

import math

from exec_diff import (
    BipartiteMatchedPair,
    BipartiteMatchingInput,
    BipartiteMatchingResult,
    bipartite_match,
    validate_bipartite_matching,
)


class TestBipartiteMatcher:
    def test_empty_sides_are_valid(self) -> None:
        in_both_empty: BipartiteMatchingInput[str, str] = BipartiteMatchingInput([], [], [])
        out0 = bipartite_match(in_both_empty)
        assert out0.is_ok and out0.result is not None
        assert out0.result.pairs == ()
        assert out0.result.total_cost == 0.0
        assert validate_bipartite_matching(in_both_empty, out0.result).is_ok

        in_left_empty: BipartiteMatchingInput[str, str] = BipartiteMatchingInput(
            [], ["r0", "r1"], []
        )
        out1 = bipartite_match(in_left_empty)
        assert out1.is_ok and out1.result is not None
        assert out1.result.unmatched_right == ("r0", "r1")
        assert out1.result.total_cost == 0.0
        assert validate_bipartite_matching(in_left_empty, out1.result).is_ok

        in_right_empty: BipartiteMatchingInput[str, str] = BipartiteMatchingInput(
            ["l0", "l1"], [], [[], []]
        )
        out2 = bipartite_match(in_right_empty)
        assert out2.is_ok and out2.result is not None
        assert out2.result.unmatched_left == ("l0", "l1")
        assert out2.result.total_cost == 0.0
        assert validate_bipartite_matching(in_right_empty, out2.result).is_ok

    def test_global_min_cost_beats_greedy(self) -> None:
        inp = BipartiteMatchingInput(["a0", "a1"], ["b0", "b1"], [[0.1, 0.2], [0.2, 0.9]])
        out = bipartite_match(inp)
        assert out.is_ok and out.result is not None
        assert [(p.left, p.right) for p in out.result.pairs] == [("a0", "b1"), ("a1", "b0")]
        assert math.isclose(out.result.total_cost, 0.4, abs_tol=1e-12)
        assert validate_bipartite_matching(inp, out.result).is_ok

    def test_rectangular_both_orientations_and_transpose_invariance(self) -> None:
        costs = [[0.9, 0.1, 0.5], [0.2, 0.8, 0.1]]
        inp_wide = BipartiteMatchingInput([0, 1], [0, 1, 2], costs)
        out_w = bipartite_match(inp_wide)
        assert out_w.is_ok and out_w.result is not None
        assert [(p.left, p.right) for p in out_w.result.pairs] == [(0, 1), (1, 2)]
        assert out_w.result.unmatched_right == (0,)
        assert validate_bipartite_matching(inp_wide, out_w.result).is_ok

        costs_t = [[costs[r][c] for r in range(2)] for c in range(3)]
        inp_tall = BipartiteMatchingInput([0, 1, 2], [0, 1], costs_t)
        out_t = bipartite_match(inp_tall)
        assert out_t.is_ok and out_t.result is not None
        assert [(p.left, p.right) for p in out_t.result.pairs] == [(1, 0), (2, 1)]
        assert out_t.result.unmatched_left == (0,)
        assert math.isclose(out_w.result.total_cost, out_t.result.total_cost, abs_tol=1e-12)
        assert validate_bipartite_matching(inp_tall, out_t.result).is_ok

    def test_exact_lexicographic_tie_breaking_square_and_tall(self) -> None:
        # 3x3 all equal costs -> picks identity (0,0), (1,1), (2,2)
        inp_eq = BipartiteMatchingInput(
            [0, 1, 2],
            [0, 1, 2],
            [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        )
        out_eq = bipartite_match(inp_eq)
        assert out_eq.is_ok and out_eq.result is not None
        assert [(p.left, p.right) for p in out_eq.result.pairs] == [(0, 0), (1, 1), (2, 2)]

        # 3x3 3-cycle ties: optimal matchings are [(0,1),(1,2),(2,0)] and [(0,2),(1,0),(2,1)]
        inp_cyc = BipartiteMatchingInput(
            [0, 1, 2],
            [0, 1, 2],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        out_cyc = bipartite_match(inp_cyc)
        assert out_cyc.is_ok and out_cyc.result is not None
        assert [(p.left, p.right) for p in out_cyc.result.pairs] == [(0, 1), (1, 2), (2, 0)]

        # Both optimal assignments pass ValidateBipartiteMatching
        alt_res = BipartiteMatchingResult(
            pairs=[
                BipartiteMatchedPair(0, 2, 0.0),
                BipartiteMatchedPair(1, 0, 0.0),
                BipartiteMatchedPair(2, 1, 0.0),
            ],
            unmatched_left=[],
            unmatched_right=[],
            total_cost=0.0,
        )
        assert validate_bipartite_matching(inp_cyc, alt_res).is_ok

        # 3x2 tall all-equal -> matches rows 0 and 1 to cols 0 and 1, leaves row 2 unmatched
        inp_tall = BipartiteMatchingInput(
            ["r0", "r1", "r2"],
            ["c0", "c1"],
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        )
        out_tall = bipartite_match(inp_tall)
        assert out_tall.is_ok and out_tall.result is not None
        assert [(p.left, p.right) for p in out_tall.result.pairs] == [("r0", "c0"), ("r1", "c1")]
        assert out_tall.result.unmatched_left == ("r2",)

    def test_general_non_negative_costs_and_extreme_scales(self) -> None:
        inp_large = BipartiteMatchingInput([0, 1], [0, 1], [[1e9, 2.5e9], [3.0e9, 1e9]])
        out_large = bipartite_match(inp_large)
        assert out_large.is_ok and out_large.result is not None
        assert [(p.left, p.right) for p in out_large.result.pairs] == [(0, 0), (1, 1)]
        assert validate_bipartite_matching(inp_large, out_large.result).is_ok

        inp_tiny = BipartiteMatchingInput([0, 1], [0, 1], [[1e-18, 2e-18], [3e-18, 1e-18]])
        out_tiny = bipartite_match(inp_tiny)
        assert out_tiny.is_ok and out_tiny.result is not None
        assert [(p.left, p.right) for p in out_tiny.result.pairs] == [(0, 0), (1, 1)]
        assert validate_bipartite_matching(inp_tiny, out_tiny.result).is_ok

    def test_rejects_invalid_inputs_and_suboptimal_results(self) -> None:
        # Duplicate ids
        assert not bipartite_match(BipartiteMatchingInput([0, 0], [1, 2], [[0, 0], [0, 0]])).is_ok
        # Negative cost
        assert not bipartite_match(BipartiteMatchingInput([0], [0], [[-0.1]])).is_ok
        # NaN cost
        assert not bipartite_match(BipartiteMatchingInput([0], [0], [[float("nan")]])).is_ok
        # Shape mismatch
        assert not bipartite_match(BipartiteMatchingInput([0, 1], [0], [[0.0]])).is_ok

        # Suboptimal matching caught by validate_bipartite_matching
        inp = BipartiteMatchingInput([0, 1], [0, 1], [[0.1, 0.2], [0.2, 0.9]])
        suboptimal = BipartiteMatchingResult(
            pairs=[BipartiteMatchedPair(0, 0, 0.1), BipartiteMatchedPair(1, 1, 0.9)],
            unmatched_left=[],
            unmatched_right=[],
            total_cost=1.0,
        )
        val = validate_bipartite_matching(inp, suboptimal)
        assert not val.is_ok and val.error is not None and "not minimal" in val.error

        # Wrong unmatched order caught by validate_bipartite_matching
        inp_u = BipartiteMatchingInput([0], [10, 20, 30], [[0.0, 1.0, 1.0]])
        bad_order = BipartiteMatchingResult(
            pairs=[BipartiteMatchedPair(0, 10, 0.0)],
            unmatched_left=[],
            unmatched_right=[30, 20],  # reversed order!
            total_cost=0.0,
        )
        val_order = validate_bipartite_matching(inp_u, bad_order)
        assert not val_order.is_ok
