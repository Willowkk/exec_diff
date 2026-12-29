"""Generic minimum-cost maximum-cardinality bipartite matching (`bipartite_matching.viba`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from .execution_data import is_strict_number

L = TypeVar("L", bound=Hashable)
R = TypeVar("R", bound=Hashable)

_COST_TOL = 1e-12


@dataclass(frozen=True)
class BipartiteMatchingInput(Generic[L, R]):
    """Object identifiers on both sides plus complete non-negative cost matrix."""

    left_ids: tuple[L, ...]
    right_ids: tuple[R, ...]
    costs: tuple[tuple[float, ...], ...]

    def __init__(
        self,
        left_ids: Sequence[L],
        right_ids: Sequence[R],
        costs: Sequence[Sequence[float]],
    ) -> None:
        object.__setattr__(self, "left_ids", tuple(left_ids))
        object.__setattr__(self, "right_ids", tuple(right_ids))
        object.__setattr__(self, "costs", tuple(tuple(row) for row in costs))


@dataclass(frozen=True)
class BipartiteMatchedPair(Generic[L, R]):
    """One matched edge `(left, right)` with its original cost."""

    left: L
    right: R
    cost: float

    def to_dict(
        self,
        left_serializer: Callable[[L], Any] | None = None,
        right_serializer: Callable[[R], Any] | None = None,
    ) -> dict[str, Any]:
        l_fn = left_serializer if left_serializer is not None else lambda x: x
        r_fn = right_serializer if right_serializer is not None else lambda x: x
        return {
            "left": l_fn(self.left),
            "right": r_fn(self.right),
            "cost": self.cost,
        }


@dataclass(frozen=True)
class BipartiteMatchingResult(Generic[L, R]):
    """Maximum-cardinality, minimum-total-cost one-to-one assignment."""

    pairs: tuple[BipartiteMatchedPair[L, R], ...]
    unmatched_left: tuple[L, ...]
    unmatched_right: tuple[R, ...]
    total_cost: float

    def __init__(
        self,
        pairs: Sequence[BipartiteMatchedPair[L, R]],
        unmatched_left: Sequence[L],
        unmatched_right: Sequence[R],
        total_cost: float,
    ) -> None:
        object.__setattr__(self, "pairs", tuple(pairs))
        object.__setattr__(self, "unmatched_left", tuple(unmatched_left))
        object.__setattr__(self, "unmatched_right", tuple(unmatched_right))
        object.__setattr__(self, "total_cost", float(total_cost))

    def to_dict(
        self,
        left_serializer: Callable[[L], Any] | None = None,
        right_serializer: Callable[[R], Any] | None = None,
    ) -> dict[str, Any]:
        l_fn = left_serializer if left_serializer is not None else lambda x: x
        r_fn = right_serializer if right_serializer is not None else lambda x: x
        return {
            "pairs": [p.to_dict(l_fn, r_fn) for p in self.pairs],
            "unmatched_left": [l_fn(x) for x in self.unmatched_left],
            "unmatched_right": [r_fn(x) for x in self.unmatched_right],
            "total_cost": self.total_cost,
        }


@dataclass(frozen=True)
class BipartiteMatchingOutcome(Generic[L, R]):
    """Explicit matching outcome `Oneof`: `ok BipartiteMatchingResult` or `error str`."""

    tag: Literal["ok", "error"]
    result: BipartiteMatchingResult[L, R] | None = None
    error: str | None = None

    @classmethod
    def ok(cls, result: BipartiteMatchingResult[L, R]) -> BipartiteMatchingOutcome[L, R]:
        return cls(tag="ok", result=result, error=None)

    @classmethod
    def err(cls, message: str) -> BipartiteMatchingOutcome[L, R]:
        return cls(tag="error", result=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.result is not None


@dataclass(frozen=True)
class BipartiteMatchingValidation:
    """Validation outcome `Oneof`: `ok` or `error str`."""

    tag: Literal["ok", "error"]
    error: str | None = None

    @classmethod
    def ok(cls) -> BipartiteMatchingValidation:
        return cls(tag="ok", error=None)

    @classmethod
    def err(cls, message: str) -> BipartiteMatchingValidation:
        return cls(tag="error", error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok"


BipartiteMatcher = Callable[
    [BipartiteMatchingInput[L, R]],
    BipartiteMatchingOutcome[L, R],
]


def _validate_input_structure(
    input_data: BipartiteMatchingInput[L, R],
) -> tuple[str | None, list[list[float]]]:
    if not isinstance(input_data, BipartiteMatchingInput):
        return (
            f"input must be BipartiteMatchingInput, got {type(input_data).__name__}",
            [],
        )

    m = len(input_data.left_ids)
    n = len(input_data.right_ids)
    if len(set(input_data.left_ids)) != m:
        return "left_ids must not contain duplicate identifiers", []
    if len(set(input_data.right_ids)) != n:
        return "right_ids must not contain duplicate identifiers", []

    if len(input_data.costs) != m:
        return (
            f"costs row count ({len(input_data.costs)}) must equal len(left_ids) ({m})",
            [],
        )

    clean_costs: list[list[float]] = []
    for i, row in enumerate(input_data.costs):
        if len(row) != n:
            return (
                f"costs[{i}] column count ({len(row)}) must equal len(right_ids) ({n})",
                [],
            )
        clean_row: list[float] = []
        for j, raw in enumerate(row):
            if not is_strict_number(raw):
                return (
                    f"costs[{i}][{j}] must be a finite non-negative number, "
                    f"got {type(raw).__name__}",
                    [],
                )
            fval = float(raw)
            if not math.isfinite(fval) or fval < 0.0:
                return (
                    f"costs[{i}][{j}] must be finite and non-negative, got {raw!r}",
                    [],
                )
            clean_row.append(fval)
        clean_costs.append(clean_row)

    return None, clean_costs


def _exact_integer_costs(costs: Sequence[Sequence[float]]) -> list[list[int]]:
    """Scale binary float costs to integers without changing their ordering or ties."""
    ratios = [[value.as_integer_ratio() for value in row] for row in costs]
    max_denominator = max(
        (denominator for row in ratios for _numerator, denominator in row),
        default=1,
    )
    return [
        [numerator * (max_denominator // denominator) for numerator, denominator in row]
        for row in ratios
    ]


def _hungarian_wide(
    int_costs: Sequence[Sequence[int]],
) -> tuple[int, list[int], list[int], list[int]]:
    """Minimum-cost row-covering assignment for `rows <= cols` using exact int arithmetic.

    Returns `(opt_cost, row_to_col, u_1based, v_1based)`.
    Guarantees `u[r+1] + v[c+1] <= int_costs[r][c]` for all `(r, c)`, equality on every
    matched pair, `v[c+1] <= 0` for all `c`, and `v[c+1] == 0` for all unmatched columns.
    """
    rows = len(int_costs)
    cols = len(int_costs[0])
    assert rows <= cols

    max_entry = max((max(row) for row in int_costs), default=0)
    inf = (max_entry + 1) * (rows + 2) * 4

    u = [0] * (rows + 1)
    v = [0] * (cols + 1)
    p = [0] * (cols + 1)
    way = [0] * (cols + 1)

    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_costs = int_costs[i0 - 1]
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = row_costs[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * rows
    for j in range(1, cols + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    opt_cost = sum(int_costs[r][row_to_col[r]] for r in range(rows))
    return opt_cost, row_to_col, u, v


def _solve_lexicographic_optimal(int_costs: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """Return the exact lexicographically smallest optimal maximum-cardinality assignment.

    Represent each maximum-cardinality assignment as a tuple `(a_0, ..., a_{m-1})` where
    `a_i` is the matched right column index `0..n-1` or `n` if left row `i` is unmatched.
    This solver returns the unique optimal assignment minimizing `(a_0, ..., a_{m-1})`.
    """
    m = len(int_costs)
    n = len(int_costs[0])

    # Pad with (m - n) zero-cost dummy columns when m > n so every row matches in a wide matrix
    if m > n:
        pad = m - n
        padded = [list(row) + [0] * pad for row in int_costs]
        cols = m
    else:
        padded = [list(row) for row in int_costs]
        cols = n

    rem_budget, cur_match, u, v = _hungarian_wide(padded)
    # Map local subproblem indices back to original indices
    rem_rows = list(range(m))
    rem_cols = list(range(cols))
    chosen: list[tuple[int, int]] = []

    for step in range(m):
        orig_r = rem_rows[0]
        cur_local_c = cur_match[0]
        cur_orig_c = rem_cols[cur_local_c]
        chosen_local_c = cur_local_c
        chosen_orig_c = cur_orig_c

        # Check whether any strictly smaller original column (in particular real col < dummy)
        # can achieve the exact same remaining optimal cost.
        # Since dummy columns are all indistinguishable (cost 0), only test the first remaining
        # dummy column if cur_orig_c is already a dummy column? No: if cur_orig_c >= n, we only
        # care about real columns j < n!
        limit_orig_c = min(cur_orig_c, n)
        if step == m - 1:
            for local_c, orig_c in enumerate(rem_cols):
                if orig_c >= limit_orig_c:
                    break
                if padded[orig_r][orig_c] == rem_budget:
                    chosen_local_c = local_c
                    chosen_orig_c = orig_c
                    break
            chosen.append((orig_r, chosen_orig_c))
            break

        next_rows = rem_rows[1:]
        sub_match_override: tuple[int, list[int], list[int], list[int]] | None = None
        for local_c, orig_c in enumerate(rem_cols):
            if orig_c >= limit_orig_c:
                break
            # Complementary slackness O(1) pruning: non-tight edges cannot be in any opt matching
            if padded[orig_r][orig_c] != u[1] + v[local_c + 1]:
                continue
            cand_cols = rem_cols[:local_c] + rem_cols[local_c + 1 :]
            sub_matrix = [[padded[r][c] for c in cand_cols] for r in next_rows]
            sub_cost, sub_match, sub_u, sub_v = _hungarian_wide(sub_matrix)
            if padded[orig_r][orig_c] + sub_cost == rem_budget:
                chosen_local_c = local_c
                chosen_orig_c = orig_c
                sub_match_override = (sub_cost, sub_match, sub_u, sub_v)
                break

        chosen.append((orig_r, chosen_orig_c))
        rem_rows = next_rows
        rem_cols = rem_cols[:chosen_local_c] + rem_cols[chosen_local_c + 1 :]

        if sub_match_override is not None:
            rem_budget, cur_match, u, v = sub_match_override
        else:
            rem_budget -= padded[orig_r][chosen_orig_c]
            # Re-solve duals cleanly on remaining subproblem only when needed on subsequent steps
            if len(rem_rows) > 0:
                sub_matrix = [[padded[r][c] for c in rem_cols] for r in rem_rows]
                _sub_c, cur_match, u, v = _hungarian_wide(sub_matrix)

    return [(r, c) for r, c in chosen if c < n]


def bipartite_match(
    input_data: BipartiteMatchingInput[L, R],
) -> BipartiteMatchingOutcome[L, R]:
    """Solve maximum-cardinality minimum-cost bipartite matching (`BipartiteMatcher`)."""
    err, clean_costs = _validate_input_structure(input_data)
    if err is not None:
        return BipartiteMatchingOutcome.err(err)

    m = len(input_data.left_ids)
    n = len(input_data.right_ids)
    if m == 0 or n == 0:
        return BipartiteMatchingOutcome.ok(
            BipartiteMatchingResult(
                pairs=(),
                unmatched_left=input_data.left_ids,
                unmatched_right=input_data.right_ids,
                total_cost=0.0,
            )
        )

    int_costs = _exact_integer_costs(clean_costs)
    matched_idx_pairs = _solve_lexicographic_optimal(int_costs)
    matched_left = {r for r, _ in matched_idx_pairs}
    matched_right = {c for _, c in matched_idx_pairs}

    pairs = tuple(
        BipartiteMatchedPair(
            left=input_data.left_ids[r],
            right=input_data.right_ids[c],
            cost=clean_costs[r][c],
        )
        for r, c in matched_idx_pairs
    )
    unmatched_left = tuple(input_data.left_ids[r] for r in range(m) if r not in matched_left)
    unmatched_right = tuple(input_data.right_ids[c] for c in range(n) if c not in matched_right)
    total_cost = math.fsum(p.cost for p in pairs)
    if not math.isfinite(total_cost):
        return BipartiteMatchingOutcome.err("Bipartite matching produced non-finite total_cost")

    return BipartiteMatchingOutcome.ok(
        BipartiteMatchingResult(
            pairs=pairs,
            unmatched_left=unmatched_left,
            unmatched_right=unmatched_right,
            total_cost=total_cost,
        )
    )


def validate_bipartite_matching(
    input_data: BipartiteMatchingInput[L, R],
    result: BipartiteMatchingResult[L, R],
) -> BipartiteMatchingValidation:
    """Validate `BipartiteMatchingResult` against `BipartiteMatchingInput`."""
    err, clean_costs = _validate_input_structure(input_data)
    if err is not None:
        return BipartiteMatchingValidation.err(err)

    if not isinstance(result, BipartiteMatchingResult):
        return BipartiteMatchingValidation.err(
            f"result must be BipartiteMatchingResult, got {type(result).__name__}"
        )

    m = len(input_data.left_ids)
    n = len(input_data.right_ids)
    left_index = {lid: i for i, lid in enumerate(input_data.left_ids)}
    right_index = {rid: j for j, rid in enumerate(input_data.right_ids)}

    seen_left: set[L] = set()
    seen_right: set[R] = set()
    pair_costs: list[float] = []
    for idx, pair in enumerate(result.pairs):
        if not isinstance(pair, BipartiteMatchedPair):
            return BipartiteMatchingValidation.err(
                f"result.pairs[{idx}] must be BipartiteMatchedPair, got {type(pair).__name__}"
            )
        if pair.left not in left_index:
            return BipartiteMatchingValidation.err(
                f"result.pairs[{idx}].left {pair.left!r} is not in left_ids"
            )
        if pair.right not in right_index:
            return BipartiteMatchingValidation.err(
                f"result.pairs[{idx}].right {pair.right!r} is not in right_ids"
            )
        if pair.left in seen_left:
            return BipartiteMatchingValidation.err(
                f"Duplicate left identifier {pair.left!r} in result.pairs"
            )
        if pair.right in seen_right:
            return BipartiteMatchingValidation.err(
                f"Duplicate right identifier {pair.right!r} in result.pairs"
            )
        if not is_strict_number(pair.cost) or not math.isfinite(float(pair.cost)):
            return BipartiteMatchingValidation.err(
                f"result.pairs[{idx}].cost must be finite number, got {pair.cost!r}"
            )
        expected_cost = clean_costs[left_index[pair.left]][right_index[pair.right]]
        tol = max(_COST_TOL, abs(expected_cost) * _COST_TOL)
        if abs(float(pair.cost) - expected_cost) > tol:
            return BipartiteMatchingValidation.err(
                f"result.pairs[{idx}].cost ({pair.cost!r}) mismatches input cost "
                f"({expected_cost!r})"
            )
        seen_left.add(pair.left)
        seen_right.add(pair.right)
        pair_costs.append(expected_cost)

    expected_unmatched_left = tuple(lid for lid in input_data.left_ids if lid not in seen_left)
    expected_unmatched_right = tuple(rid for rid in input_data.right_ids if rid not in seen_right)
    if result.unmatched_left != expected_unmatched_left:
        return BipartiteMatchingValidation.err(
            f"result.unmatched_left {result.unmatched_left!r} does not match expected "
            f"{expected_unmatched_left!r} in original input order"
        )
    if result.unmatched_right != expected_unmatched_right:
        return BipartiteMatchingValidation.err(
            f"result.unmatched_right {result.unmatched_right!r} does not match expected "
            f"{expected_unmatched_right!r} in original input order"
        )

    expected_card = min(m, n)
    if len(result.pairs) != expected_card:
        return BipartiteMatchingValidation.err(
            f"Matching cardinality {len(result.pairs)} != maximum cardinality {expected_card}"
        )

    if not is_strict_number(result.total_cost) or not math.isfinite(float(result.total_cost)):
        return BipartiteMatchingValidation.err(
            f"result.total_cost must be finite number, got {result.total_cost!r}"
        )
    expected_total = math.fsum(pair_costs)
    total_tol = max(_COST_TOL, abs(expected_total) * 1e-9)
    if abs(float(result.total_cost) - expected_total) > total_tol:
        return BipartiteMatchingValidation.err(
            f"result.total_cost ({result.total_cost!r}) != sum of pair costs ({expected_total!r})"
        )

    if expected_card > 0:
        opt_outcome = bipartite_match(input_data)
        if not opt_outcome.is_ok or opt_outcome.result is None:
            return BipartiteMatchingValidation.err(
                opt_outcome.error or "Failed to compute optimal matching for verification"
            )
        opt_total = opt_outcome.result.total_cost
        opt_tol = max(_COST_TOL, abs(opt_total) * 1e-9)
        if expected_total > opt_total + opt_tol:
            return BipartiteMatchingValidation.err(
                f"result.total_cost ({expected_total!r}) is not minimal "
                f"(optimal total_cost={opt_total!r})"
            )

        transposed = BipartiteMatchingInput(
            input_data.right_ids,
            input_data.left_ids,
            tuple(zip(*input_data.costs, strict=True)),
        )
        transposed_outcome = bipartite_match(transposed)
        if not transposed_outcome.is_ok or transposed_outcome.result is None:
            return BipartiteMatchingValidation.err(
                transposed_outcome.error or "Failed to verify transposed matching"
            )
        transposed_result = transposed_outcome.result
        transposed_total = transposed_result.total_cost
        if len(transposed_result.pairs) != expected_card:
            return BipartiteMatchingValidation.err(
                "Transposed matching cardinality differs from the original assignment"
            )
        if abs(expected_total - transposed_total) > opt_tol:
            return BipartiteMatchingValidation.err(
                f"Transposed optimal cost {transposed_total!r} differs from {expected_total!r}"
            )

    return BipartiteMatchingValidation.ok()
