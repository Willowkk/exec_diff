"""Two-star thread matching built on generic `BipartiteMatcher` (`thread_matching.viba`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from .bipartite_matching import BipartiteMatcher, BipartiteMatchingInput, bipartite_match
from .execution_data import (
    ElementT,
    ExecResult,
    ExecutionIndex,
    MultiExecution,
    Pair,
    ThreadId,
    ValidationResult,
    is_strict_int,
    is_strict_number,
    is_valid_thread_id,
)
from .metric_types import MultiSetFeature
from .metrics import featurewise_gini, structural_diff
from .rp_expr_adapter import LixinqiRpExprAdapter, RpExprAdapter

_DIST_TOL = 1e-12

BuiltinThreadMatcherName = Literal[
    "MatchThreadByStackSet",
    "MatchThreadByStackSeq",
    "MatchThreadByNsysTimeline",
]
BUILTIN_THREAD_MATCHER_NAMES: frozenset[str] = frozenset(
    {
        "MatchThreadByStackSet",
        "MatchThreadByStackSeq",
        "MatchThreadByNsysTimeline",
    }
)
DEFAULT_THREAD_MATCHER_NAME: BuiltinThreadMatcherName = "MatchThreadByStackSet"


@dataclass(frozen=True, order=True)
class ExecutionPairIndices:
    """Canonical intra-group unordered pair key `(first_execution < second_execution)`."""

    first_execution: ExecutionIndex
    second_execution: ExecutionIndex

    def __post_init__(self) -> None:
        if not is_strict_int(self.first_execution) or self.first_execution < 0:
            raise ValueError(
                "ExecutionPairIndices.first_execution must be non-negative int, "
                f"got {self.first_execution!r}"
            )
        if not is_strict_int(self.second_execution) or self.second_execution < 0:
            raise ValueError(
                "ExecutionPairIndices.second_execution must be non-negative int, "
                f"got {self.second_execution!r}"
            )
        if self.first_execution >= self.second_execution:
            raise ValueError(
                "ExecutionPairIndices requires first_execution < second_execution, "
                f"got ({self.first_execution}, {self.second_execution})"
            )

    def to_key(self) -> str:
        return f"{self.first_execution}:{self.second_execution}"

    def to_dict(self) -> dict[str, int]:
        return {
            "first_execution": self.first_execution,
            "second_execution": self.second_execution,
        }


@dataclass(frozen=True)
class ExecutionPairThreadMatch:
    """One-to-one thread matching and overall distance between two executions."""

    distance: float
    thread_pairs: tuple[Pair[ThreadId], ...]
    unmatched_first: tuple[ThreadId, ...]
    unmatched_second: tuple[ThreadId, ...]

    def __init__(
        self,
        distance: float,
        thread_pairs: Sequence[Pair[ThreadId]],
        unmatched_first: Sequence[ThreadId],
        unmatched_second: Sequence[ThreadId],
    ) -> None:
        if not is_strict_number(distance):
            raise TypeError(
                f"ExecutionPairThreadMatch.distance must be numeric, got {type(distance).__name__}"
            )
        fdist = float(distance)
        if not math.isfinite(fdist) or fdist < 0.0 or fdist > 1.0:
            raise ValueError(
                f"ExecutionPairThreadMatch.distance must be within [0, 1], got {distance!r}"
            )
        pairs_tuple = tuple(thread_pairs)
        seen_first: set[ThreadId] = set()
        seen_second: set[ThreadId] = set()
        for pair in pairs_tuple:
            if (
                not isinstance(pair, Pair)
                or not is_valid_thread_id(pair.first)
                or not is_valid_thread_id(pair.second)
            ):
                raise TypeError(
                    f"ExecutionPairThreadMatch pair must be Pair[ThreadId], got {pair!r}"
                )
            if pair.first in seen_first:
                raise ValueError(f"Duplicate first ThreadId {pair.first!r} in thread_pairs")
            if pair.second in seen_second:
                raise ValueError(f"Duplicate second ThreadId {pair.second!r} in thread_pairs")
            seen_first.add(pair.first)
            seen_second.add(pair.second)

        u1_tuple = tuple(unmatched_first)
        for tid in u1_tuple:
            if not is_valid_thread_id(tid):
                raise TypeError(f"unmatched_first element must be ThreadId, got {tid!r}")
            if tid in seen_first:
                raise ValueError(
                    f"ThreadId {tid!r} duplicated between thread_pairs.first and unmatched_first"
                )
            seen_first.add(tid)

        u2_tuple = tuple(unmatched_second)
        for tid in u2_tuple:
            if not is_valid_thread_id(tid):
                raise TypeError(f"unmatched_second element must be ThreadId, got {tid!r}")
            if tid in seen_second:
                raise ValueError(
                    f"ThreadId {tid!r} duplicated between thread_pairs.second and unmatched_second"
                )
            seen_second.add(tid)

        object.__setattr__(self, "distance", fdist)
        object.__setattr__(self, "thread_pairs", pairs_tuple)
        object.__setattr__(self, "unmatched_first", u1_tuple)
        object.__setattr__(self, "unmatched_second", u2_tuple)

    def reversed(self) -> ExecutionPairThreadMatch:
        """Return exact reversed match without re-solving."""
        return ExecutionPairThreadMatch(
            distance=self.distance,
            thread_pairs=tuple(
                sorted(
                    (Pair(first=p.second, second=p.first) for p in self.thread_pairs),
                    key=lambda p: (p.first, p.second),
                )
            ),
            unmatched_first=self.unmatched_second,
            unmatched_second=self.unmatched_first,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance": self.distance,
            "thread_pairs": [p.to_dict(list) for p in self.thread_pairs],
            "unmatched_first": [list(t) for t in self.unmatched_first],
            "unmatched_second": [list(t) for t in self.unmatched_second],
        }


@dataclass(frozen=True)
class GroupExecutionPairMatches:
    """Complete intra-group pairwise thread-matching table for `execution_count >= 2`."""

    execution_count: int
    matches: Mapping[ExecutionPairIndices, ExecutionPairThreadMatch]

    def __init__(
        self,
        execution_count: int,
        matches: Mapping[ExecutionPairIndices, ExecutionPairThreadMatch],
    ) -> None:
        if not is_strict_int(execution_count) or execution_count < 2:
            raise ValueError(
                f"GroupExecutionPairMatches.execution_count must be int >= 2, "
                f"got {execution_count!r}"
            )
        if not isinstance(matches, Mapping):
            raise TypeError("GroupExecutionPairMatches.matches must be a mapping")
        expected_keys = {
            ExecutionPairIndices(i, j)
            for i in range(execution_count)
            for j in range(i + 1, execution_count)
        }
        clean: dict[ExecutionPairIndices, ExecutionPairThreadMatch] = {}
        for key, val in matches.items():
            if not isinstance(key, ExecutionPairIndices):
                raise TypeError(
                    f"GroupExecutionPairMatches key must be ExecutionPairIndices, "
                    f"got {type(key).__name__}"
                )
            if key.second_execution >= execution_count:
                raise ValueError(
                    f"ExecutionPairIndices {key!r} out of range for "
                    f"execution_count={execution_count}"
                )
            if not isinstance(val, ExecutionPairThreadMatch):
                raise TypeError(
                    f"GroupExecutionPairMatches[{key!r}] must be ExecutionPairThreadMatch, "
                    f"got {type(val).__name__}"
                )
            clean[key] = val
        actual_keys = set(clean.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"GroupExecutionPairMatches keys mismatch for execution_count={execution_count} "
                f"(missing={missing}, extra={extra})"
            )
        object.__setattr__(self, "execution_count", execution_count)
        object.__setattr__(self, "matches", clean)

    def get_oriented(
        self,
        first_execution: ExecutionIndex,
        second_execution: ExecutionIndex,
    ) -> ExecutionPairThreadMatch:
        """Return match oriented from `first_execution` to `second_execution`."""
        if first_execution == second_execution:
            raise ValueError("Cannot orient pair match for identical execution index")
        if first_execution < second_execution:
            return self.matches[ExecutionPairIndices(first_execution, second_execution)]
        return self.matches[ExecutionPairIndices(second_execution, first_execution)].reversed()

    def to_pairwise_distances(self) -> tuple[tuple[float, ...], ...]:
        """Derive the `N x N` symmetric distance matrix with 0 diagonal."""
        n = self.execution_count
        mat: list[list[float]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = self.matches[ExecutionPairIndices(i, j)].distance
                mat[i][j] = d
                mat[j][i] = d
        return tuple(tuple(row) for row in mat)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_count": self.execution_count,
            "matches": {key.to_key(): self.matches[key].to_dict() for key in sorted(self.matches)},
        }


@dataclass(frozen=True)
class TwoGroupExecutionPairMatches:
    """Intra-group pairwise thread matches for groups `a` and `b`."""

    a: GroupExecutionPairMatches
    b: GroupExecutionPairMatches

    def __post_init__(self) -> None:
        if not isinstance(self.a, GroupExecutionPairMatches):
            raise TypeError("TwoGroupExecutionPairMatches.a must be GroupExecutionPairMatches")
        if not isinstance(self.b, GroupExecutionPairMatches):
            raise TypeError("TwoGroupExecutionPairMatches.b must be GroupExecutionPairMatches")
        if self.a.execution_count != self.b.execution_count:
            raise ValueError(
                "TwoGroupExecutionPairMatches requires equal execution_count, got "
                f"a={self.a.execution_count} vs b={self.b.execution_count}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"a": self.a.to_dict(), "b": self.b.to_dict()}


@dataclass(frozen=True)
class StarThreadMatrix:
    """Intra-group pairwise matches and star-aligned thread matrix for N executions."""

    group_matches: GroupExecutionPairMatches
    center_execution_index: ExecutionIndex
    pairwise_distances: tuple[tuple[float, ...], ...]
    execution_thread_ids: tuple[tuple[ThreadId | None, ...], ...]

    def __init__(
        self,
        group_matches: GroupExecutionPairMatches,
        center_execution_index: ExecutionIndex,
        pairwise_distances: Sequence[Sequence[float]],
        execution_thread_ids: Sequence[Sequence[ThreadId | None]],
    ) -> None:
        if not isinstance(group_matches, GroupExecutionPairMatches):
            raise TypeError(
                f"StarThreadMatrix.group_matches must be GroupExecutionPairMatches, "
                f"got {type(group_matches).__name__}"
            )
        if not is_strict_int(center_execution_index) or center_execution_index < 0:
            raise ValueError(
                "StarThreadMatrix.center_execution_index must be non-negative int, "
                f"got {center_execution_index!r}"
            )
        object.__setattr__(self, "group_matches", group_matches)
        object.__setattr__(self, "center_execution_index", center_execution_index)
        object.__setattr__(
            self,
            "pairwise_distances",
            tuple(tuple(float(v) for v in row) for row in pairwise_distances),
        )
        object.__setattr__(
            self,
            "execution_thread_ids",
            tuple(tuple(row) for row in execution_thread_ids),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_matches": self.group_matches.to_dict(),
            "center_execution_index": self.center_execution_index,
            "pairwise_distances": [list(row) for row in self.pairwise_distances],
            "execution_thread_ids": [
                [list(tid) if tid is not None else None for tid in row]
                for row in self.execution_thread_ids
            ],
        }


@dataclass(frozen=True)
class MatchedThreadMatrix:
    """Merged two-star thread matrix across groups `a` and `b`."""

    a_star: StarThreadMatrix
    b_star: StarThreadMatrix
    center_thread_pairs: tuple[Pair[ThreadId], ...]
    thread_id_matrix: MultiExecution[tuple[ThreadId | None, ...]]

    def __init__(
        self,
        a_star: StarThreadMatrix,
        b_star: StarThreadMatrix,
        center_thread_pairs: Sequence[Pair[ThreadId]],
        thread_id_matrix: MultiExecution[Sequence[ThreadId | None]],
    ) -> None:
        object.__setattr__(self, "a_star", a_star)
        object.__setattr__(self, "b_star", b_star)
        object.__setattr__(self, "center_thread_pairs", tuple(center_thread_pairs))
        object.__setattr__(
            self,
            "thread_id_matrix",
            MultiExecution(
                a=[tuple(r) for r in thread_id_matrix.a],
                b=[tuple(r) for r in thread_id_matrix.b],
            ),
        )

    @property
    def num_columns(self) -> int:
        if not self.thread_id_matrix.a:
            return 0
        return len(self.thread_id_matrix.a[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "a_star": self.a_star.to_dict(),
            "b_star": self.b_star.to_dict(),
            "center_thread_pairs": [p.to_dict(list) for p in self.center_thread_pairs],
            "thread_id_matrix": {
                "a": [
                    [list(tid) if tid is not None else None for tid in row]
                    for row in self.thread_id_matrix.a
                ],
                "b": [
                    [list(tid) if tid is not None else None for tid in row]
                    for row in self.thread_id_matrix.b
                ],
            },
        }


@dataclass(frozen=True)
class ThreadPairMatchOutcome:
    """Explicit outcome `Oneof`: `ok ExecutionPairThreadMatch` or `error str`."""

    tag: Literal["ok", "error"]
    match: ExecutionPairThreadMatch | None = None
    error: str | None = None

    @classmethod
    def ok(cls, match: ExecutionPairThreadMatch) -> ThreadPairMatchOutcome:
        return cls(tag="ok", match=match, error=None)

    @classmethod
    def err(cls, message: str) -> ThreadPairMatchOutcome:
        return cls(tag="error", match=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.match is not None


@dataclass(frozen=True)
class GroupThreadMatchOutcome:
    """Explicit outcome `Oneof`: `ok GroupExecutionPairMatches` or `error str`."""

    tag: Literal["ok", "error"]
    group_matches: GroupExecutionPairMatches | None = None
    error: str | None = None

    @classmethod
    def ok(cls, group_matches: GroupExecutionPairMatches) -> GroupThreadMatchOutcome:
        return cls(tag="ok", group_matches=group_matches, error=None)

    @classmethod
    def err(cls, message: str) -> GroupThreadMatchOutcome:
        return cls(tag="error", group_matches=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.group_matches is not None


@dataclass(frozen=True)
class MatchedThreadOutcome:
    """Explicit outcome `Oneof`: `ok MatchedThreadMatrix` or `error str`."""

    tag: Literal["ok", "error"]
    matrix: MatchedThreadMatrix | None = None
    error: str | None = None

    @classmethod
    def ok(cls, matrix: MatchedThreadMatrix) -> MatchedThreadOutcome:
        return cls(tag="ok", matrix=matrix, error=None)

    @classmethod
    def err(cls, message: str) -> MatchedThreadOutcome:
        return cls(tag="error", matrix=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.matrix is not None


ThreadPairCostFn = Callable[[ExecResult, ThreadId, ExecResult, ThreadId], float]
MatchExecutionPair = Callable[[Pair[ExecResult]], ThreadPairMatchOutcome]
BuildExecutionGroupMatches = Callable[
    [Sequence[ExecResult], MatchExecutionPair],
    GroupThreadMatchOutcome,
]
CustomMatcher = Callable[[MultiExecution[ExecResult]], MatchedThreadOutcome]
ThreadMatcher = BuiltinThreadMatcherName | CustomMatcher | None


def make_execution_pair_matcher(
    thread_cost_fn: ThreadPairCostFn,
    *,
    match_objects: BipartiteMatcher[ThreadId, ThreadId] = bipartite_match,
    verify_symmetry: bool = True,
) -> MatchExecutionPair:
    """Bind a symmetric thread-pair distance into an orientation-symmetric `MatchExecutionPair`."""

    def _solve_oriented(first_exec: ExecResult, second_exec: ExecResult) -> ThreadPairMatchOutcome:
        first_tids = list(first_exec.candidate_thread_ids())
        second_tids = list(second_exec.candidate_thread_ids())
        m = len(first_tids)
        n = len(second_tids)

        if m == 0 and n == 0:
            return ThreadPairMatchOutcome.ok(
                ExecutionPairThreadMatch(
                    distance=0.0,
                    thread_pairs=(),
                    unmatched_first=(),
                    unmatched_second=(),
                )
            )
        if m == 0:
            return ThreadPairMatchOutcome.ok(
                ExecutionPairThreadMatch(
                    distance=1.0,
                    thread_pairs=(),
                    unmatched_first=(),
                    unmatched_second=tuple(second_tids),
                )
            )
        if n == 0:
            return ThreadPairMatchOutcome.ok(
                ExecutionPairThreadMatch(
                    distance=1.0,
                    thread_pairs=(),
                    unmatched_first=tuple(first_tids),
                    unmatched_second=(),
                )
            )

        cost_matrix: list[list[float]] = []
        for tid_a in first_tids:
            row: list[float] = []
            for tid_b in second_tids:
                c = float(thread_cost_fn(first_exec, tid_a, second_exec, tid_b))
                if not math.isfinite(c) or c < 0.0 or c > 1.0:
                    return ThreadPairMatchOutcome.err(
                        f"Thread pair cost for ({tid_a!r}, {tid_b!r}) must be in [0, 1], got {c!r}"
                    )
                if verify_symmetry:
                    c_rev = float(thread_cost_fn(second_exec, tid_b, first_exec, tid_a))
                    if (
                        not math.isfinite(c_rev)
                        or c_rev < 0.0
                        or c_rev > 1.0
                        or abs(c - c_rev) > _DIST_TOL
                    ):
                        return ThreadPairMatchOutcome.err(
                            f"Thread pair cost must be symmetric for ({tid_a!r}, {tid_b!r}): "
                            f"{c!r} vs {c_rev!r}"
                        )
                row.append(c)
            cost_matrix.append(row)

        bm_outcome = match_objects(
            BipartiteMatchingInput(
                left_ids=first_tids,
                right_ids=second_tids,
                costs=cost_matrix,
            )
        )
        if not bm_outcome.is_ok or bm_outcome.result is None:
            return ThreadPairMatchOutcome.err(
                bm_outcome.error or "BipartiteMatcher failed during thread matching"
            )
        bm_res = bm_outcome.result

        pairs = tuple(
            sorted(
                (Pair(first=p.left, second=p.right) for p in bm_res.pairs),
                key=lambda p: (p.first, p.second),
            )
        )
        unmatched_count = len(bm_res.unmatched_left) + len(bm_res.unmatched_right)
        denom = len(pairs) + unmatched_count
        overall_dist = (bm_res.total_cost + unmatched_count) / denom if denom > 0 else 0.0
        if overall_dist < 0.0 and overall_dist > -_DIST_TOL:
            overall_dist = 0.0
        elif overall_dist > 1.0 and overall_dist < 1.0 + _DIST_TOL:
            overall_dist = 1.0

        return ThreadPairMatchOutcome.ok(
            ExecutionPairThreadMatch(
                distance=overall_dist,
                thread_pairs=pairs,
                unmatched_first=bm_res.unmatched_left,
                unmatched_second=bm_res.unmatched_right,
            )
        )

    def _match_execution_pair(executions: Pair[ExecResult]) -> ThreadPairMatchOutcome:
        try:
            first_exec = executions.first
            second_exec = executions.second
            # Canonical orientation ensures exact reversal under A/B exchange even on ties.
            if first_exec.canonical_signature() > second_exec.canonical_signature():
                rev = _solve_oriented(second_exec, first_exec)
                if not rev.is_ok or rev.match is None:
                    return rev
                return ThreadPairMatchOutcome.ok(rev.match.reversed())
            return _solve_oriented(first_exec, second_exec)
        except Exception as exc:
            return ThreadPairMatchOutcome.err(f"{type(exc).__name__}: {exc}")

    return _match_execution_pair


def _validate_execution_pair_match_coverage(
    match: ExecutionPairThreadMatch,
    first_exec: ExecResult,
    second_exec: ExecResult,
    *,
    context: str,
) -> None:
    if not isinstance(match, ExecutionPairThreadMatch):
        raise TypeError(f"{context}: expected ExecutionPairThreadMatch, got {type(match).__name__}")
    expected_first = set(first_exec.candidate_thread_ids())
    expected_second = set(second_exec.candidate_thread_ids())

    actual_first = {p.first for p in match.thread_pairs} | set(match.unmatched_first)
    actual_second = {p.second for p in match.thread_pairs} | set(match.unmatched_second)
    if actual_first != expected_first:
        raise ValueError(
            f"{context}: first-execution threads {sorted(actual_first)} do not exactly cover "
            f"candidate threads {sorted(expected_first)}"
        )
    if actual_second != expected_second:
        raise ValueError(
            f"{context}: second-execution threads {sorted(actual_second)} do not exactly cover "
            f"candidate threads {sorted(expected_second)}"
        )


def build_execution_group_matches(
    executions: Sequence[ExecResult],
    match_execution_pair: MatchExecutionPair,
) -> GroupThreadMatchOutcome:
    """Compute and cache all `i < j` intra-group pairwise thread matches."""
    try:
        n = len(executions)
        if n < 2:
            return GroupThreadMatchOutcome.err(
                f"BuildExecutionGroupMatches requires at least 2 executions, got {n}"
            )
        matches: dict[ExecutionPairIndices, ExecutionPairThreadMatch] = {}
        for i in range(n):
            for j in range(i + 1, n):
                key = ExecutionPairIndices(i, j)
                pair_outcome = match_execution_pair(Pair(first=executions[i], second=executions[j]))
                if not isinstance(pair_outcome, ThreadPairMatchOutcome):
                    return GroupThreadMatchOutcome.err(
                        f"pair ({i}, {j}): match_execution_pair returned "
                        f"{type(pair_outcome).__name__}, expected ThreadPairMatchOutcome"
                    )
                if not pair_outcome.is_ok or pair_outcome.match is None:
                    return GroupThreadMatchOutcome.err(
                        pair_outcome.error or f"pair ({i}, {j}) thread match failed"
                    )
                _validate_execution_pair_match_coverage(
                    pair_outcome.match,
                    executions[i],
                    executions[j],
                    context=f"pair ({i}, {j})",
                )
                matches[key] = pair_outcome.match
        return GroupThreadMatchOutcome.ok(
            GroupExecutionPairMatches(execution_count=n, matches=matches)
        )
    except Exception as exc:
        return GroupThreadMatchOutcome.err(f"{type(exc).__name__}: {exc}")


def _build_star_matrix_for_group(
    executions: Sequence[ExecResult],
    group_matches: GroupExecutionPairMatches,
    *,
    group_name: str,
) -> tuple[
    StarThreadMatrix,
    dict[ThreadId, tuple[ThreadId | None, ...]],
    list[tuple[int, ThreadId, tuple[ThreadId | None, ...]]],
]:
    n = len(executions)
    if n < 2:
        raise ValueError(f"{group_name}: requires at least 2 executions, got {n}")
    if group_matches.execution_count != n:
        raise ValueError(
            f"{group_name}: group_matches.execution_count={group_matches.execution_count} != {n}"
        )

    for i in range(n):
        for j in range(i + 1, n):
            match = group_matches.matches[ExecutionPairIndices(i, j)]
            _validate_execution_pair_match_coverage(
                match,
                executions[i],
                executions[j],
                context=f"{group_name} pair ({i}, {j})",
            )

    dist_matrix = group_matches.to_pairwise_distances()

    row_sums = [math.fsum(sorted(dist_matrix[i])) for i in range(n)]
    center_idx = 0
    best_sum = row_sums[0]
    for i in range(1, n):
        if row_sums[i] < best_sum:
            best_sum = row_sums[i]
            center_idx = i

    center_tids = list(executions[center_idx].candidate_thread_ids())

    center_to_other: dict[int, dict[ThreadId, ThreadId]] = {}
    unmatched_other: dict[int, tuple[ThreadId, ...]] = {}
    for r in range(n):
        if r == center_idx:
            continue
        m = group_matches.get_oriented(center_idx, r)
        center_to_other[r] = {p.first: p.second for p in m.thread_pairs}
        unmatched_other[r] = tuple(sorted(m.unmatched_second))

    center_col_vectors: dict[ThreadId, tuple[ThreadId | None, ...]] = {}
    all_columns: list[tuple[ThreadId | None, ...]] = []
    for c_tid in center_tids:
        col_vec = tuple(
            c_tid if r == center_idx else center_to_other[r].get(c_tid) for r in range(n)
        )
        center_col_vectors[c_tid] = col_vec
        all_columns.append(col_vec)

    independent_cols: list[tuple[int, ThreadId, tuple[ThreadId | None, ...]]] = []
    for r in range(n):
        if r == center_idx:
            continue
        for u_tid in unmatched_other[r]:
            col_vec = tuple(u_tid if row_i == r else None for row_i in range(n))
            independent_cols.append((r, u_tid, col_vec))
            all_columns.append(col_vec)

    width = len(all_columns)
    exec_rows = tuple(
        tuple(all_columns[col_idx][row_idx] for col_idx in range(width)) for row_idx in range(n)
    )
    star = StarThreadMatrix(
        group_matches=group_matches,
        center_execution_index=center_idx,
        pairwise_distances=dist_matrix,
        execution_thread_ids=exec_rows,
    )
    return star, center_col_vectors, independent_cols


def build_two_star_thread_matrix(
    input_executions: MultiExecution[ExecResult],
    *,
    match_execution_pair: MatchExecutionPair,
    build_group_matches: BuildExecutionGroupMatches = build_execution_group_matches,
) -> MatchedThreadOutcome:
    """Common two-star thread matrix constructor (`BuildTwoStarThreadMatrix`).

    1. Independently builds `StarThreadMatrix` for groups `a` and `b`.
    2. Matches the two star centers using the same `match_execution_pair`.
    3. Merges only matched center columns; retains unmatched center columns and
       independent non-center columns in canonical deterministic order:
         - A center columns sorted by A center `ThreadId`
         - Unmatched B center columns sorted by B center `ThreadId`
         - A independent columns sorted by `(execution_index, ThreadId)`
         - B independent columns sorted by `(execution_index, ThreadId)`
    """
    try:
        n_a = len(input_executions.a)
        n_b = len(input_executions.b)
        if n_a != n_b or n_a < 2:
            return MatchedThreadOutcome.err(
                f"BuildTwoStarThreadMatrix requires equal group sizes N >= 2, got {n_a} and {n_b}"
            )

        a_group_outcome = build_group_matches(input_executions.a, match_execution_pair)
        if not a_group_outcome.is_ok or a_group_outcome.group_matches is None:
            return MatchedThreadOutcome.err(
                a_group_outcome.error or "Group A thread matching failed"
            )
        b_group_outcome = build_group_matches(input_executions.b, match_execution_pair)
        if not b_group_outcome.is_ok or b_group_outcome.group_matches is None:
            return MatchedThreadOutcome.err(
                b_group_outcome.error or "Group B thread matching failed"
            )

        two_group = TwoGroupExecutionPairMatches(
            a=a_group_outcome.group_matches,
            b=b_group_outcome.group_matches,
        )

        a_star, a_center_cols, a_indep = _build_star_matrix_for_group(
            input_executions.a,
            two_group.a,
            group_name="a",
        )
        b_star, b_center_cols, b_indep = _build_star_matrix_for_group(
            input_executions.b,
            two_group.b,
            group_name="b",
        )

        a_center_exec = input_executions.a[a_star.center_execution_index]
        b_center_exec = input_executions.b[b_star.center_execution_index]
        center_outcome = match_execution_pair(Pair(first=a_center_exec, second=b_center_exec))
        if not center_outcome.is_ok or center_outcome.match is None:
            return MatchedThreadOutcome.err(
                center_outcome.error or "Center-to-center thread matching failed"
            )
        center_match = center_outcome.match
        _validate_execution_pair_match_coverage(
            center_match,
            a_center_exec,
            b_center_exec,
            context="center_match",
        )

        center_pairs = tuple(sorted(center_match.thread_pairs, key=lambda p: (p.first, p.second)))
        a_to_b_center = {p.first: p.second for p in center_pairs}
        matched_b_centers = {p.second for p in center_pairs}

        none_col: tuple[ThreadId | None, ...] = (None,) * n_a
        merged_a_cols: list[tuple[ThreadId | None, ...]] = []
        merged_b_cols: list[tuple[ThreadId | None, ...]] = []

        for a_tid in sorted(a_center_cols):
            merged_a_cols.append(a_center_cols[a_tid])
            b_tid = a_to_b_center.get(a_tid)
            if b_tid is not None:
                merged_b_cols.append(b_center_cols[b_tid])
            else:
                merged_b_cols.append(none_col)

        for b_tid in sorted(b_center_cols):
            if b_tid not in matched_b_centers:
                merged_a_cols.append(none_col)
                merged_b_cols.append(b_center_cols[b_tid])

        for _exec_idx, _tid, col_vec in sorted(a_indep, key=lambda x: (x[0], x[1])):
            merged_a_cols.append(col_vec)
            merged_b_cols.append(none_col)

        for _exec_idx, _tid, col_vec in sorted(b_indep, key=lambda x: (x[0], x[1])):
            merged_a_cols.append(none_col)
            merged_b_cols.append(col_vec)

        k = len(merged_a_cols)
        a_rows = tuple(tuple(merged_a_cols[c][r] for c in range(k)) for r in range(n_a))
        b_rows = tuple(tuple(merged_b_cols[c][r] for c in range(k)) for r in range(n_b))

        return MatchedThreadOutcome.ok(
            MatchedThreadMatrix(
                a_star=a_star,
                b_star=b_star,
                center_thread_pairs=center_pairs,
                thread_id_matrix=MultiExecution(a=a_rows, b=b_rows),
            )
        )
    except Exception as exc:
        return MatchedThreadOutcome.err(f"{type(exc).__name__}: {exc}")


def _require_callwatch_thread(
    execution: ExecResult,
    tid: ThreadId,
) -> tuple[dict[str, int], tuple[str, ...]]:
    tdata = execution.callwatch.thread_id2stack_sets.get(tid)
    if tdata is None:
        raise ValueError(
            f"Missing required callwatch matching feature for candidate thread {tid!r}"
        )
    return dict(tdata.stack_counts), tdata.stack_seq


def _require_nsys_thread(execution: ExecResult, tid: ThreadId) -> tuple[str, ...]:
    timelines = execution.nsys.thread_timelines()
    if tid not in timelines:
        raise ValueError(
            f"Missing required nsys timeline matching feature for candidate thread {tid!r}"
        )
    return timelines[tid]


def match_thread_by_stack_set(
    input_executions: MultiExecution[ExecResult],
) -> MatchedThreadOutcome:
    """Built-in matcher `MatchThreadByStackSet`: FeaturewiseGini over per-thread stack counts."""

    def _cost(
        exec_1: ExecResult,
        tid_1: ThreadId,
        exec_2: ExecResult,
        tid_2: ThreadId,
    ) -> float:
        counts_1, _ = _require_callwatch_thread(exec_1, tid_1)
        counts_2, _ = _require_callwatch_thread(exec_2, tid_2)
        outcome = featurewise_gini(
            (
                MultiSetFeature(elem2counts=cast(Mapping[ElementT, int], counts_1)),
                MultiSetFeature(elem2counts=cast(Mapping[ElementT, int], counts_2)),
            )
        )
        if not outcome.is_ok or outcome.value is None:
            raise ValueError(outcome.error or "FeaturewiseGini failed")
        return outcome.value.value

    pair_matcher = make_execution_pair_matcher(_cost, verify_symmetry=False)
    return build_two_star_thread_matrix(input_executions, match_execution_pair=pair_matcher)


def match_thread_by_stack_seq(
    input_executions: MultiExecution[ExecResult],
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MatchedThreadOutcome:
    """Built-in matcher `MatchThreadByStackSeq`: StructuralDiff over full per-thread stack seqs."""

    def _cost(
        exec_1: ExecResult,
        tid_1: ThreadId,
        exec_2: ExecResult,
        tid_2: ThreadId,
    ) -> float:
        _, seq_1 = _require_callwatch_thread(exec_1, tid_1)
        _, seq_2 = _require_callwatch_thread(exec_2, tid_2)
        outcome = structural_diff((seq_1, seq_2), adapter=rp_expr_adapter)
        if not outcome.is_ok or outcome.value is None:
            raise ValueError(outcome.error or "StructuralDiff failed")
        return outcome.value.value

    is_custom_adapter = rp_expr_adapter is not None and not isinstance(
        rp_expr_adapter, LixinqiRpExprAdapter
    )
    pair_matcher = make_execution_pair_matcher(
        _cost,
        verify_symmetry=is_custom_adapter,
    )
    return build_two_star_thread_matrix(input_executions, match_execution_pair=pair_matcher)


def match_thread_by_nsys_timeline(
    input_executions: MultiExecution[ExecResult],
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MatchedThreadOutcome:
    """Built-in matcher `MatchThreadByNsysTimeline`: StructuralDiff over nsys thread timelines."""

    def _cost(
        exec_1: ExecResult,
        tid_1: ThreadId,
        exec_2: ExecResult,
        tid_2: ThreadId,
    ) -> float:
        seq_1 = _require_nsys_thread(exec_1, tid_1)
        seq_2 = _require_nsys_thread(exec_2, tid_2)
        outcome = structural_diff((seq_1, seq_2), adapter=rp_expr_adapter)
        if not outcome.is_ok or outcome.value is None:
            raise ValueError(outcome.error or "StructuralDiff failed")
        return outcome.value.value

    is_custom_adapter = rp_expr_adapter is not None and not isinstance(
        rp_expr_adapter, LixinqiRpExprAdapter
    )
    pair_matcher = make_execution_pair_matcher(
        _cost,
        verify_symmetry=is_custom_adapter,
    )
    return build_two_star_thread_matrix(input_executions, match_execution_pair=pair_matcher)


def validate_star_thread_matrix(
    star: StarThreadMatrix,
    executions: Sequence[ExecResult],
    *,
    group_name: str,
) -> None:
    """Validate symmetry, center-selection optimality, star column mapping, and thread coverage."""
    n = len(executions)
    if not isinstance(star, StarThreadMatrix):
        raise TypeError(f"{group_name}: expected StarThreadMatrix, got {type(star).__name__}")
    if not isinstance(star.group_matches, GroupExecutionPairMatches):
        raise TypeError(
            f"{group_name}: star.group_matches must be GroupExecutionPairMatches, "
            f"got {type(star.group_matches).__name__}"
        )
    if star.group_matches.execution_count != n:
        raise ValueError(
            f"{group_name}: group_matches.execution_count="
            f"{star.group_matches.execution_count} != {n}"
        )
    if star.center_execution_index < 0 or star.center_execution_index >= n:
        raise ValueError(
            f"{group_name}: center_execution_index {star.center_execution_index} "
            f"out of range [0, {n})"
        )
    if len(star.pairwise_distances) != n:
        raise ValueError(
            f"{group_name}: pairwise_distances must have {n} rows, "
            f"got {len(star.pairwise_distances)}"
        )
    for i in range(n):
        row = star.pairwise_distances[i]
        if len(row) != n:
            raise ValueError(
                f"{group_name}: pairwise_distances[{i}] must have length {n}, got {len(row)}"
            )
        for j in range(n):
            val = row[j]
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(
                    f"{group_name}: pairwise_distances[{i}][{j}]={val!r} out of [0, 1]"
                )
        if abs(row[i]) > _DIST_TOL:
            raise ValueError(
                f"{group_name}: pairwise_distances[{i}][{i}] must be 0, got {row[i]!r}"
            )
    for i in range(n):
        for j in range(i + 1, n):
            pair_match = star.group_matches.matches[ExecutionPairIndices(i, j)]
            _validate_execution_pair_match_coverage(
                pair_match,
                executions[i],
                executions[j],
                context=f"{group_name}.group_matches ({i}, {j})",
            )
            if abs(star.pairwise_distances[i][j] - star.pairwise_distances[j][i]) > _DIST_TOL:
                raise ValueError(f"{group_name}: pairwise_distances not symmetric at ({i}, {j})")
            if abs(star.pairwise_distances[i][j] - pair_match.distance) > _DIST_TOL:
                raise ValueError(
                    f"{group_name}: pairwise_distances[{i}][{j}]={star.pairwise_distances[i][j]} "
                    f"!= group_matches distance {pair_match.distance}"
                )

    row_sums = [math.fsum(sorted(star.pairwise_distances[i])) for i in range(n)]
    expected_center = 0
    best_sum = row_sums[0]
    for i in range(1, n):
        if row_sums[i] < best_sum:
            best_sum = row_sums[i]
            expected_center = i
    if star.center_execution_index != expected_center:
        raise ValueError(
            f"{group_name}: center_execution_index={star.center_execution_index} does not "
            f"minimize row sums (expected {expected_center}, row_sums={row_sums})"
        )

    if len(star.execution_thread_ids) != n:
        raise ValueError(
            f"{group_name}: execution_thread_ids must have {n} rows, "
            f"got {len(star.execution_thread_ids)}"
        )
    width = len(star.execution_thread_ids[0]) if n > 0 else 0
    for r in range(n):
        if len(star.execution_thread_ids[r]) != width:
            raise ValueError(
                f"{group_name}: execution_thread_ids[{r}] width "
                f"{len(star.execution_thread_ids[r])} != {width}"
            )
        seen: set[ThreadId] = set()
        for tid in star.execution_thread_ids[r]:
            if tid is None:
                continue
            if not is_valid_thread_id(tid):
                raise TypeError(f"{group_name}: invalid ThreadId {tid!r} at row {r}")
            if tid in seen:
                raise ValueError(f"{group_name}: duplicate ThreadId {tid!r} in row {r}")
            seen.add(tid)
        expected_tids = set(executions[r].candidate_thread_ids())
        if seen != expected_tids:
            raise ValueError(
                f"{group_name}: row {r} threads {sorted(seen)} != candidate threads "
                f"{sorted(expected_tids)}"
            )

    # Verify star column correspondence against group_matches
    center_idx = star.center_execution_index
    oriented_pair_maps: dict[int, dict[ThreadId, ThreadId]] = {}
    oriented_unmatched: dict[int, set[ThreadId]] = {}
    for r in range(n):
        if r == center_idx:
            continue
        oriented = star.group_matches.get_oriented(center_idx, r)
        oriented_pair_maps[r] = {p.first: p.second for p in oriented.thread_pairs}
        oriented_unmatched[r] = set(oriented.unmatched_second)

    for c in range(width):
        col = tuple(star.execution_thread_ids[r][c] for r in range(n))
        if all(tid is None for tid in col):
            raise ValueError(f"{group_name}: StarThreadMatrix column {c} is all-None")
        c_tid = col[center_idx]
        if c_tid is not None:
            for r in range(n):
                if r == center_idx:
                    continue
                expected_partner = oriented_pair_maps[r].get(c_tid)
                if col[r] != expected_partner:
                    raise ValueError(
                        f"{group_name}: star column {c} row {r} has {col[r]!r}, expected "
                        f"{expected_partner!r} from center match of {c_tid!r}"
                    )
        else:
            present = [(r, tid) for r, tid in enumerate(col) if tid is not None]
            if len(present) != 1:
                raise ValueError(
                    f"{group_name}: non-center column {c} must contain exactly one unmatched "
                    f"thread, got {present!r}"
                )
            r_only, u_tid = present[0]
            if u_tid not in oriented_unmatched[r_only]:
                raise ValueError(
                    f"{group_name}: independent column {c} thread {u_tid!r} in row {r_only} "
                    "was matched to the center execution"
                )


def validate_matched_thread_matrix(
    matrix: MatchedThreadMatrix,
    input_executions: MultiExecution[ExecResult],
) -> None:
    """Validate all invariants of `MatchedThreadMatrix`."""
    if not isinstance(matrix, MatchedThreadMatrix):
        raise TypeError(f"Expected MatchedThreadMatrix, got {type(matrix).__name__}")
    n = len(input_executions.a)
    if len(input_executions.b) != n or n < 2:
        raise ValueError(
            f"MatchedThreadMatrix validation requires equal group sizes N >= 2, "
            f"got {n} and {len(input_executions.b)}"
        )
    validate_star_thread_matrix(matrix.a_star, input_executions.a, group_name="a_star")
    validate_star_thread_matrix(matrix.b_star, input_executions.b, group_name="b_star")

    a_c = matrix.a_star.center_execution_index
    b_c = matrix.b_star.center_execution_index
    a_center_set = set(input_executions.a[a_c].candidate_thread_ids())
    b_center_set = set(input_executions.b[b_c].candidate_thread_ids())

    seen_a_c: set[ThreadId] = set()
    seen_b_c: set[ThreadId] = set()
    center_pair_set: set[tuple[ThreadId, ThreadId]] = set()
    for pair in matrix.center_thread_pairs:
        if (
            not isinstance(pair, Pair)
            or not is_valid_thread_id(pair.first)
            or not is_valid_thread_id(pair.second)
        ):
            raise TypeError(f"center_thread_pairs entry must be Pair[ThreadId], got {pair!r}")
        if pair.first not in a_center_set:
            raise ValueError(f"center_thread_pairs first {pair.first!r} not in A center execution")
        if pair.second not in b_center_set:
            raise ValueError(
                f"center_thread_pairs second {pair.second!r} not in B center execution"
            )
        if pair.first in seen_a_c or pair.second in seen_b_c:
            raise ValueError(f"Duplicate thread in center_thread_pairs: {pair!r}")
        seen_a_c.add(pair.first)
        seen_b_c.add(pair.second)
        center_pair_set.add((pair.first, pair.second))

    tm = matrix.thread_id_matrix
    if len(tm.a) != n or len(tm.b) != n:
        raise ValueError(
            f"thread_id_matrix must have {n} rows per group, got ({len(tm.a)}, {len(tm.b)})"
        )
    k = len(tm.a[0]) if n > 0 else 0
    for group_name, rows, execs in (
        ("a", tm.a, input_executions.a),
        ("b", tm.b, input_executions.b),
    ):
        for r in range(n):
            if len(rows[r]) != k:
                raise ValueError(f"thread_id_matrix.{group_name}[{r}] length {len(rows[r])} != {k}")
            seen: set[ThreadId] = set()
            for tid in rows[r]:
                if tid is None:
                    continue
                if not is_valid_thread_id(tid):
                    raise TypeError(f"Invalid ThreadId {tid!r} in thread_id_matrix")
                if tid in seen:
                    raise ValueError(
                        f"Duplicate ThreadId {tid!r} in thread_id_matrix.{group_name}[{r}]"
                    )
                seen.add(tid)
            expected = set(execs[r].candidate_thread_ids())
            if seen != expected:
                raise ValueError(
                    f"thread_id_matrix.{group_name}[{r}] threads {sorted(seen)} != "
                    f"candidate threads {sorted(expected)}"
                )

    a_star_w = len(matrix.a_star.execution_thread_ids[0]) if n > 0 else 0
    b_star_w = len(matrix.b_star.execution_thread_ids[0]) if n > 0 else 0
    a_star_cols = {
        tuple(matrix.a_star.execution_thread_ids[r][c] for r in range(n)) for c in range(a_star_w)
    }
    b_star_cols = {
        tuple(matrix.b_star.execution_thread_ids[r][c] for r in range(n)) for c in range(b_star_w)
    }
    seen_a_cols: set[tuple[ThreadId | None, ...]] = set()
    seen_b_cols: set[tuple[ThreadId | None, ...]] = set()

    observed_merged_pairs: set[tuple[ThreadId, ThreadId]] = set()
    for c in range(k):
        col_a = tuple(tm.a[r][c] for r in range(n))
        col_b = tuple(tm.b[r][c] for r in range(n))
        a_has_any = any(tid is not None for tid in col_a)
        b_has_any = any(tid is not None for tid in col_b)
        if not a_has_any and not b_has_any:
            raise ValueError(f"thread_id_matrix column {c} has no real threads (all-None)")
        if a_has_any:
            if col_a not in a_star_cols:
                raise ValueError(
                    f"thread_id_matrix column {c} A-side vector does not match any a_star column"
                )
            seen_a_cols.add(col_a)
        if b_has_any:
            if col_b not in b_star_cols:
                raise ValueError(
                    f"thread_id_matrix column {c} B-side vector does not match any b_star column"
                )
            seen_b_cols.add(col_b)
        if a_has_any and b_has_any:
            a_c_tid = col_a[a_c]
            b_c_tid = col_b[b_c]
            if a_c_tid is None or b_c_tid is None:
                raise ValueError(
                    f"thread_id_matrix column {c} merges non-center columns across groups"
                )
            if (a_c_tid, b_c_tid) not in center_pair_set:
                raise ValueError(
                    f"thread_id_matrix column {c} merges ({a_c_tid!r}, {b_c_tid!r}) "
                    "which is not in center_thread_pairs"
                )
            observed_merged_pairs.add((a_c_tid, b_c_tid))

    if seen_a_cols != a_star_cols:
        raise ValueError("thread_id_matrix A-side columns do not cover a_star columns 1-to-1")
    if seen_b_cols != b_star_cols:
        raise ValueError("thread_id_matrix B-side columns do not cover b_star columns 1-to-1")
    if observed_merged_pairs != center_pair_set:
        raise ValueError(
            "thread_id_matrix merged columns do not match center_thread_pairs: "
            f"missing {sorted(center_pair_set - observed_merged_pairs)}"
        )


def validate_matched_threads(
    result: MultiExecution[ExecResult],
    matrix: MatchedThreadMatrix,
) -> ValidationResult:
    """Validate a generated `MatchedThreadMatrix`, returning explicit `ValidationResult`."""
    try:
        validate_matched_thread_matrix(matrix, result)
    except Exception as exc:
        return ValidationResult.err(f"{type(exc).__name__}: {exc}")
    return ValidationResult.ok()


THREAD_MATCHER_MAP: dict[str, CustomMatcher] = {
    "MatchThreadByStackSet": match_thread_by_stack_set,
    "MatchThreadByStackSeq": match_thread_by_stack_seq,
    "MatchThreadByNsysTimeline": match_thread_by_nsys_timeline,
}
