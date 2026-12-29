"""Whole-row A/B execution matching and execution distance data."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar, cast

from .bipartite_matching import (
    BipartiteMatchedPair,
    BipartiteMatcher,
    BipartiteMatchingInput,
    BipartiteMatchingResult,
    bipartite_match,
    validate_bipartite_matching,
)
from .execution_data import (
    ElementT,
    ExecResult,
    ExecutionIndex,
    MultiExecution,
    Pair,
    ThreadId,
    ValidationResult,
    group_canonical_signature,
    is_strict_int,
    is_strict_number,
)
from .metric_types import MultiSetFeature
from .metrics import featurewise_gini, structural_diff
from .rp_expr_adapter import LixinqiRpExprAdapter, RpExprAdapter
from .thread_matching import ExecutionPairIndices, MatchedThreadMatrix

T = TypeVar("T")

_DIST_TOL = 1e-12

BuiltinExecutionMatcherName = Literal[
    "MatchExecutionByStackSet",
    "MatchExecutionByStackSeq",
    "MatchExecutionByNsysTimeline",
]
BUILTIN_EXECUTION_MATCHER_NAMES: frozenset[str] = frozenset(
    {
        "MatchExecutionByStackSet",
        "MatchExecutionByStackSeq",
        "MatchExecutionByNsysTimeline",
    }
)
DEFAULT_EXECUTION_MATCHER_NAME: BuiltinExecutionMatcherName = "MatchExecutionByStackSet"


@dataclass(frozen=True)
class MatchingDistanceOutcome:
    """Explicit outcome `Oneof`: `ok float` (in `[0, 1]`) or `error str`."""

    tag: Literal["ok", "error"]
    distance: float | None = None
    error: str | None = None

    @classmethod
    def ok(cls, distance: float) -> MatchingDistanceOutcome:
        return cls(tag="ok", distance=float(distance), error=None)

    @classmethod
    def err(cls, message: str) -> MatchingDistanceOutcome:
        return cls(tag="error", distance=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.distance is not None


@dataclass(frozen=True)
class ExecutionAssignment:
    """Shared one-to-one execution-row assignment between groups A and B."""

    execution_pairs: tuple[Pair[ExecutionIndex], ...]
    unmatched_a: tuple[ExecutionIndex, ...]
    unmatched_b: tuple[ExecutionIndex, ...]

    def __init__(
        self,
        execution_pairs: Sequence[Pair[ExecutionIndex]],
        unmatched_a: Sequence[ExecutionIndex] = (),
        unmatched_b: Sequence[ExecutionIndex] = (),
    ) -> None:
        object.__setattr__(self, "execution_pairs", tuple(execution_pairs))
        object.__setattr__(self, "unmatched_a", tuple(unmatched_a))
        object.__setattr__(self, "unmatched_b", tuple(unmatched_b))

    def reversed(self) -> ExecutionAssignment:
        """Return the exact transposed assignment for swapped A/B groups."""
        return ExecutionAssignment(
            execution_pairs=tuple(
                sorted(
                    (Pair(first=p.second, second=p.first) for p in self.execution_pairs),
                    key=lambda p: (p.first, p.second),
                )
            ),
            unmatched_a=self.unmatched_b,
            unmatched_b=self.unmatched_a,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_pairs": [p.to_dict() for p in self.execution_pairs],
            "unmatched_a": list(self.unmatched_a),
            "unmatched_b": list(self.unmatched_b),
        }


@dataclass(frozen=True)
class ExecutionAssignmentOutcome:
    """Explicit outcome `Oneof`: `ok ExecutionAssignment` or `error str`."""

    tag: Literal["ok", "error"]
    assignment: ExecutionAssignment | None = None
    error: str | None = None

    @classmethod
    def ok(cls, assignment: ExecutionAssignment) -> ExecutionAssignmentOutcome:
        return cls(tag="ok", assignment=assignment, error=None)

    @classmethod
    def err(cls, message: str) -> ExecutionAssignmentOutcome:
        return cls(tag="error", assignment=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.assignment is not None


@dataclass(frozen=True)
class MatchedExecutionMatrix:
    """Pre-scoring whole-row matching costs and shared A/B execution assignment."""

    matching_costs: tuple[tuple[float, ...], ...]
    assignment: ExecutionAssignment

    def __init__(
        self,
        matching_costs: Sequence[Sequence[float]],
        assignment: ExecutionAssignment,
    ) -> None:
        object.__setattr__(
            self,
            "matching_costs",
            tuple(tuple(float(v) for v in row) for row in matching_costs),
        )
        object.__setattr__(self, "assignment", assignment)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matching_costs": [list(row) for row in self.matching_costs],
            "assignment": self.assignment.to_dict(),
        }


@dataclass(frozen=True)
class MatchedExecutionOutcome:
    """Explicit outcome `Oneof`: `ok MatchedExecutionMatrix` or `error str`."""

    tag: Literal["ok", "error"]
    matrix: MatchedExecutionMatrix | None = None
    error: str | None = None

    @classmethod
    def ok(cls, matrix: MatchedExecutionMatrix) -> MatchedExecutionOutcome:
        return cls(tag="ok", matrix=matrix, error=None)

    @classmethod
    def err(cls, message: str) -> MatchedExecutionOutcome:
        return cls(tag="error", matrix=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.matrix is not None


@dataclass(frozen=True)
class ExecutionDistanceValue(Generic[T]):
    """Per-execution-pair metric distance (in `[0, 1]`) and thread-level evidence."""

    distance: float
    evidence: T

    def __post_init__(self) -> None:
        if not is_strict_number(self.distance):
            raise TypeError(
                f"ExecutionDistanceValue.distance must be numeric, "
                f"got {type(self.distance).__name__}"
            )
        fval = float(self.distance)
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            raise ValueError(
                f"ExecutionDistanceValue.distance must be finite in [0, 1], got {self.distance!r}"
            )
        object.__setattr__(self, "distance", fval)

    def to_dict(
        self,
        evidence_serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        ev_fn = (
            evidence_serializer
            if evidence_serializer is not None
            else (lambda x: x.to_dict() if hasattr(x, "to_dict") else x)
        )
        return {
            "distance": self.distance,
            "evidence": ev_fn(self.evidence),
        }


@dataclass(frozen=True)
class ExecutionGroupDistances(Generic[T]):
    """Intra-group pairwise scoring distances and evidence for all `i < j`."""

    execution_count: int
    pairwise_distances: tuple[tuple[float, ...], ...]
    values: Mapping[ExecutionPairIndices, ExecutionDistanceValue[T]]

    def __init__(
        self,
        execution_count: int,
        pairwise_distances: Sequence[Sequence[float]],
        values: Mapping[ExecutionPairIndices, ExecutionDistanceValue[T]],
    ) -> None:
        object.__setattr__(self, "execution_count", execution_count)
        object.__setattr__(
            self,
            "pairwise_distances",
            tuple(tuple(float(v) for v in row) for row in pairwise_distances),
        )
        object.__setattr__(self, "values", dict(values))

    def to_dict(
        self,
        evidence_serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "execution_count": self.execution_count,
            "pairwise_distances": [list(row) for row in self.pairwise_distances],
            "values": {
                key.to_key(): self.values[key].to_dict(evidence_serializer)
                for key in sorted(self.values)
            },
        }


@dataclass(frozen=True)
class ExecutionDistanceData(Generic[T]):
    """Complete intra-group and cross-group scoring distances & evidence for one metric."""

    a_group: ExecutionGroupDistances[T]
    b_group: ExecutionGroupDistances[T]
    cross_values: tuple[tuple[ExecutionDistanceValue[T], ...], ...]

    def __init__(
        self,
        a_group: ExecutionGroupDistances[T],
        b_group: ExecutionGroupDistances[T],
        cross_values: Sequence[Sequence[ExecutionDistanceValue[T]]],
    ) -> None:
        object.__setattr__(self, "a_group", a_group)
        object.__setattr__(self, "b_group", b_group)
        object.__setattr__(
            self,
            "cross_values",
            tuple(tuple(row) for row in cross_values),
        )

    def to_dict(
        self,
        evidence_serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "a_group": self.a_group.to_dict(evidence_serializer),
            "b_group": self.b_group.to_dict(evidence_serializer),
            "cross_values": [
                [cell.to_dict(evidence_serializer) for cell in row] for row in self.cross_values
            ],
        }


ExecutionMatchingDistance = Callable[
    [Pair[ExecResult], Sequence[Pair[ThreadId | None]]],
    MatchingDistanceOutcome,
]
AssignExecutionsFn = Callable[[Sequence[Sequence[float]]], ExecutionAssignmentOutcome]
ValidateMatchedExecutionsFn = Callable[
    [MultiExecution[ExecResult], MatchedExecutionMatrix],
    ValidationResult,
]
CustomExecutionMatcher = Callable[
    [MultiExecution[ExecResult], MatchedThreadMatrix],
    MatchedExecutionOutcome,
]
ExecutionMatcher = BuiltinExecutionMatcherName | CustomExecutionMatcher | None


def assign_executions(
    distances: Sequence[Sequence[float]],
    *,
    match_objects: BipartiteMatcher[ExecutionIndex, ExecutionIndex] = bipartite_match,
) -> ExecutionAssignmentOutcome:
    """Assign executions one-to-one using `BipartiteMatcher` (`AssignExecutions`)."""
    try:
        m = len(distances)
        if m == 0:
            return ExecutionAssignmentOutcome.err(
                "AssignExecutions requires non-empty distance matrix"
            )
        n = len(distances[0])
        if n == 0:
            return ExecutionAssignmentOutcome.err(
                "AssignExecutions requires non-empty distance matrix columns"
            )
        for i, row in enumerate(distances):
            if len(row) != n:
                return ExecutionAssignmentOutcome.err(
                    f"AssignExecutions row {i} length {len(row)} != {n}"
                )
            for j, val in enumerate(row):
                if not is_strict_number(val) or not math.isfinite(float(val)) or float(val) < 0.0:
                    return ExecutionAssignmentOutcome.err(
                        f"AssignExecutions cost[{i}][{j}]={val!r} must be finite and non-negative"
                    )

        bm_outcome = match_objects(
            BipartiteMatchingInput(
                left_ids=list(range(m)),
                right_ids=list(range(n)),
                costs=distances,
            )
        )
        if not bm_outcome.is_ok or bm_outcome.result is None:
            return ExecutionAssignmentOutcome.err(
                bm_outcome.error or "BipartiteMatcher failed during execution assignment"
            )
        bm_res = bm_outcome.result
        pairs = tuple(
            sorted(
                (Pair(first=p.left, second=p.right) for p in bm_res.pairs),
                key=lambda p: (p.first, p.second),
            )
        )
        return ExecutionAssignmentOutcome.ok(
            ExecutionAssignment(
                execution_pairs=pairs,
                unmatched_a=bm_res.unmatched_left,
                unmatched_b=bm_res.unmatched_right,
            )
        )
    except Exception as exc:
        return ExecutionAssignmentOutcome.err(f"{type(exc).__name__}: {exc}")


def validate_matched_executions(
    input_executions: MultiExecution[ExecResult],
    matrix: MatchedExecutionMatrix,
) -> ValidationResult:
    """Validate `MatchedExecutionMatrix` shape, range, coverage, and optimality."""
    if not isinstance(input_executions, MultiExecution):
        return ValidationResult.err(
            f"input must be MultiExecution, got {type(input_executions).__name__}"
        )
    if not isinstance(matrix, MatchedExecutionMatrix):
        return ValidationResult.err(
            f"matrix must be MatchedExecutionMatrix, got {type(matrix).__name__}"
        )

    n_a = len(input_executions.a)
    n_b = len(input_executions.b)
    if n_a != n_b or n_a < 2:
        return ValidationResult.err(
            f"ValidateMatchedExecutions requires equal group sizes N >= 2, got {n_a} and {n_b}"
        )
    n = n_a

    if len(matrix.matching_costs) != n:
        return ValidationResult.err(f"matching_costs row count {len(matrix.matching_costs)} != {n}")
    for i, row in enumerate(matrix.matching_costs):
        if len(row) != n:
            return ValidationResult.err(f"matching_costs[{i}] length {len(row)} != {n}")
        for j, val in enumerate(row):
            if not is_strict_number(val):
                return ValidationResult.err(
                    f"matching_costs[{i}][{j}] must be numeric, got {type(val).__name__}"
                )
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                return ValidationResult.err(
                    f"matching_costs[{i}][{j}]={val!r} must be finite in [0, 1]"
                )

    assignment = matrix.assignment
    if not isinstance(assignment, ExecutionAssignment):
        return ValidationResult.err(
            f"matrix.assignment must be ExecutionAssignment, got {type(assignment).__name__}"
        )
    if len(assignment.unmatched_a) != 0 or len(assignment.unmatched_b) != 0:
        return ValidationResult.err(
            "Equal-sized groups must have empty unmatched_a and unmatched_b, got "
            f"unmatched_a={assignment.unmatched_a!r}, unmatched_b={assignment.unmatched_b!r}"
        )
    if len(assignment.execution_pairs) != n:
        return ValidationResult.err(
            f"Equal-sized groups require exactly {n} execution_pairs, "
            f"got {len(assignment.execution_pairs)}"
        )

    bm_pairs: list[BipartiteMatchedPair[ExecutionIndex, ExecutionIndex]] = []
    for idx, pair in enumerate(assignment.execution_pairs):
        if (
            not isinstance(pair, Pair)
            or not is_strict_int(pair.first)
            or not is_strict_int(pair.second)
        ):
            return ValidationResult.err(
                f"assignment.execution_pairs[{idx}] must be Pair[int], got {pair!r}"
            )
        if not (0 <= pair.first < n) or not (0 <= pair.second < n):
            return ValidationResult.err(
                f"assignment.execution_pairs[{idx}]={pair!r} out of range [0, {n})"
            )
        bm_pairs.append(
            BipartiteMatchedPair(
                left=pair.first,
                right=pair.second,
                cost=matrix.matching_costs[pair.first][pair.second],
            )
        )

    bm_input = BipartiteMatchingInput(
        left_ids=list(range(n)),
        right_ids=list(range(n)),
        costs=matrix.matching_costs,
    )
    bm_result = BipartiteMatchingResult(
        pairs=bm_pairs,
        unmatched_left=assignment.unmatched_a,
        unmatched_right=assignment.unmatched_b,
        total_cost=math.fsum(p.cost for p in bm_pairs),
    )
    bm_val = validate_bipartite_matching(bm_input, bm_result)
    if not bm_val.is_ok:
        return ValidationResult.err(bm_val.error or "Execution assignment failed bipartite check")
    return ValidationResult.ok()


def validate_execution_distance_data(
    input_data: ExecutionDistanceData[T],
) -> ValidationResult:
    """Validate `ExecutionDistanceData` shapes, symmetry, zero diagonals, and ranges."""
    if not isinstance(input_data, ExecutionDistanceData):
        return ValidationResult.err(
            f"input must be ExecutionDistanceData, got {type(input_data).__name__}"
        )
    if not isinstance(input_data.a_group, ExecutionGroupDistances) or not isinstance(
        input_data.b_group, ExecutionGroupDistances
    ):
        return ValidationResult.err("a_group and b_group must be ExecutionGroupDistances")

    n_a = input_data.a_group.execution_count
    n_b = input_data.b_group.execution_count
    if not is_strict_int(n_a) or not is_strict_int(n_b) or n_a != n_b or n_a < 2:
        return ValidationResult.err(
            f"a_group and b_group must have equal execution_count >= 2, got {n_a} and {n_b}"
        )
    n = n_a

    expected_keys = {ExecutionPairIndices(i, j) for i in range(n) for j in range(i + 1, n)}
    for gname, grp in (("a_group", input_data.a_group), ("b_group", input_data.b_group)):
        if len(grp.pairwise_distances) != n:
            return ValidationResult.err(
                f"{gname}.pairwise_distances must have {n} rows, got {len(grp.pairwise_distances)}"
            )
        for i in range(n):
            row = grp.pairwise_distances[i]
            if len(row) != n:
                return ValidationResult.err(
                    f"{gname}.pairwise_distances[{i}] length {len(row)} != {n}"
                )
            for j, val in enumerate(row):
                if not is_strict_number(val) or not math.isfinite(float(val)):
                    return ValidationResult.err(
                        f"{gname}.pairwise_distances[{i}][{j}]={val!r} is not finite"
                    )
                fval = float(val)
                if fval < 0.0 or fval > 1.0:
                    return ValidationResult.err(
                        f"{gname}.pairwise_distances[{i}][{j}]={fval!r} out of [0, 1]"
                    )
            if abs(float(row[i])) > _DIST_TOL:
                return ValidationResult.err(
                    f"{gname}.pairwise_distances[{i}][{i}] must be 0, got {row[i]!r}"
                )

        if set(grp.values.keys()) != expected_keys:
            return ValidationResult.err(
                f"{gname}.values keys must cover all {len(expected_keys)} i < j pairs"
            )
        for key in sorted(expected_keys):
            entry = grp.values[key]
            if not isinstance(entry, ExecutionDistanceValue):
                return ValidationResult.err(
                    f"{gname}.values[{key!r}] must be ExecutionDistanceValue"
                )
            i, j = key.first_execution, key.second_execution
            if abs(grp.pairwise_distances[i][j] - grp.pairwise_distances[j][i]) > _DIST_TOL:
                return ValidationResult.err(
                    f"{gname}.pairwise_distances not symmetric at ({i}, {j})"
                )
            if abs(grp.pairwise_distances[i][j] - entry.distance) > _DIST_TOL:
                return ValidationResult.err(
                    f"{gname}.pairwise_distances[{i}][{j}]={grp.pairwise_distances[i][j]} "
                    f"!= values[{key!r}].distance={entry.distance}"
                )

    if len(input_data.cross_values) != n:
        return ValidationResult.err(
            f"cross_values must have {n} rows, got {len(input_data.cross_values)}"
        )
    for i, cross_row in enumerate(input_data.cross_values):
        if len(cross_row) != n:
            return ValidationResult.err(f"cross_values[{i}] length {len(cross_row)} != {n}")
        for j, cross_entry in enumerate(cross_row):
            if not isinstance(cross_entry, ExecutionDistanceValue):
                return ValidationResult.err(
                    f"cross_values[{i}][{j}] must be ExecutionDistanceValue"
                )
            if (
                not math.isfinite(cross_entry.distance)
                or cross_entry.distance < 0.0
                or cross_entry.distance > 1.0
            ):
                return ValidationResult.err(
                    f"cross_values[{i}][{j}].distance={cross_entry.distance!r} out of [0, 1]"
                )

    return ValidationResult.ok()


def build_execution_matrix(
    input_executions: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
    *,
    distance: ExecutionMatchingDistance,
    assign_executions_fn: AssignExecutionsFn = assign_executions,
    validate_matrix: ValidateMatchedExecutionsFn = validate_matched_executions,
    verify_symmetry: bool = True,
) -> MatchedExecutionOutcome:
    """Build and validate the shared whole-row A/B assignment (`BuildExecutionMatrix`).

    Canonicalizes A/B orientation by group signature before solving the bipartite assignment
    so that equal-cost ties always select exact transposed pairings when groups A and B are
    swapped, preserving strict cross-group symmetry even when scoring and matching features differ.
    """
    try:
        n_a = len(input_executions.a)
        n_b = len(input_executions.b)
        if n_a != n_b or n_a < 2:
            return MatchedExecutionOutcome.err(
                f"BuildExecutionMatrix requires equal group sizes N >= 2, got {n_a} and {n_b}"
            )
        n = n_a
        tm = matched_threads.thread_id_matrix
        if len(tm.a) != n or len(tm.b) != n:
            return MatchedExecutionOutcome.err(
                f"matched_threads row counts ({len(tm.a)}, {len(tm.b)}) != N={n}"
            )
        k = matched_threads.num_columns

        matching_costs: list[list[float]] = []
        for i in range(n):
            row: list[float] = []
            for j in range(n):
                thread_pairs = tuple(Pair(first=tm.a[i][c], second=tm.b[j][c]) for c in range(k))
                d_outcome = distance(
                    Pair(first=input_executions.a[i], second=input_executions.b[j]),
                    thread_pairs,
                )
                if not isinstance(d_outcome, MatchingDistanceOutcome):
                    return MatchedExecutionOutcome.err(
                        f"distance({i}, {j}) returned {type(d_outcome).__name__}, "
                        "expected MatchingDistanceOutcome"
                    )
                if not d_outcome.is_ok or d_outcome.distance is None:
                    return MatchedExecutionOutcome.err(
                        d_outcome.error or f"Execution matching distance failed at ({i}, {j})"
                    )
                fval = float(d_outcome.distance)
                if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                    return MatchedExecutionOutcome.err(
                        f"Execution matching distance[{i}][{j}]={fval!r} out of [0, 1]"
                    )

                if verify_symmetry:
                    reverse_pairs = tuple(
                        Pair(first=tm.b[j][c], second=tm.a[i][c]) for c in range(k)
                    )
                    reverse_outcome = distance(
                        Pair(first=input_executions.b[j], second=input_executions.a[i]),
                        reverse_pairs,
                    )
                    if (
                        not isinstance(reverse_outcome, MatchingDistanceOutcome)
                        or not reverse_outcome.is_ok
                        or reverse_outcome.distance is None
                    ):
                        reverse_err = (
                            reverse_outcome.error
                            if isinstance(reverse_outcome, MatchingDistanceOutcome)
                            and reverse_outcome.error
                            else f"Reverse execution distance failed at ({i}, {j})"
                        )
                        return MatchedExecutionOutcome.err(reverse_err)
                    reverse_value = float(reverse_outcome.distance)
                    if (
                        not math.isfinite(reverse_value)
                        or reverse_value < 0.0
                        or reverse_value > 1.0
                        or abs(fval - reverse_value) > _DIST_TOL
                    ):
                        return MatchedExecutionOutcome.err(
                            f"Execution matching distance must be symmetric at ({i}, {j}): "
                            f"{fval!r} vs {reverse_value!r}"
                        )
                row.append(fval)
            matching_costs.append(row)

        # Canonical A/B orientation guarantees exact tie-break symmetry when A and B are swapped.
        sig_a = group_canonical_signature(input_executions.a)
        sig_b = group_canonical_signature(input_executions.b)
        if sig_a > sig_b:
            transposed = [[matching_costs[r][c] for r in range(n)] for c in range(n)]
            assign_outcome = assign_executions_fn(transposed)
            if not assign_outcome.is_ok or assign_outcome.assignment is None:
                return MatchedExecutionOutcome.err(
                    assign_outcome.error or "AssignExecutions failed"
                )
            assignment = assign_outcome.assignment.reversed()
        else:
            assign_outcome = assign_executions_fn(matching_costs)
            if not assign_outcome.is_ok or assign_outcome.assignment is None:
                return MatchedExecutionOutcome.err(
                    assign_outcome.error or "AssignExecutions failed"
                )
            assignment = assign_outcome.assignment

        matrix = MatchedExecutionMatrix(
            matching_costs=matching_costs,
            assignment=assignment,
        )
        validation = validate_matrix(input_executions, matrix)
        if not validation.is_ok:
            return MatchedExecutionOutcome.err(
                validation.error or "MatchedExecutionMatrix validation failed"
            )
        return MatchedExecutionOutcome.ok(matrix)
    except Exception as exc:
        return MatchedExecutionOutcome.err(f"{type(exc).__name__}: {exc}")


def _row_distance_by_stack_set(
    executions: Pair[ExecResult],
    thread_pairs: Sequence[Pair[ThreadId | None]],
) -> MatchingDistanceOutcome:
    active: list[float] = []
    for pair in thread_pairs:
        t1, t2 = pair.first, pair.second
        if t1 is None and t2 is None:
            continue
        if t1 is not None and t1 not in executions.first.callwatch.thread_id2stack_sets:
            return MatchingDistanceOutcome.err(
                f"Missing required callwatch feature for thread {t1!r}"
            )
        if t2 is not None and t2 not in executions.second.callwatch.thread_id2stack_sets:
            return MatchingDistanceOutcome.err(
                f"Missing required callwatch feature for thread {t2!r}"
            )
        if t1 is None or t2 is None:
            active.append(1.0)
            continue
        c1 = executions.first.callwatch.thread_id2stack_sets[t1].stack_counts
        c2 = executions.second.callwatch.thread_id2stack_sets[t2].stack_counts
        outcome = featurewise_gini(
            (
                MultiSetFeature(elem2counts=cast(Mapping[ElementT, int], c1)),
                MultiSetFeature(elem2counts=cast(Mapping[ElementT, int], c2)),
            )
        )
        if not outcome.is_ok or outcome.value is None:
            return MatchingDistanceOutcome.err(outcome.error or "FeaturewiseGini failed")
        active.append(outcome.value.value)
    if not active:
        return MatchingDistanceOutcome.ok(0.0)
    dist = math.fsum(active) / len(active)
    if dist < 0.0 and dist > -_DIST_TOL:
        dist = 0.0
    elif dist > 1.0 and dist < 1.0 + _DIST_TOL:
        dist = 1.0
    return MatchingDistanceOutcome.ok(dist)


def _make_row_distance_by_stack_seq(
    rp_expr_adapter: RpExprAdapter | None,
) -> ExecutionMatchingDistance:
    def _dist(
        executions: Pair[ExecResult],
        thread_pairs: Sequence[Pair[ThreadId | None]],
    ) -> MatchingDistanceOutcome:
        active: list[float] = []
        for pair in thread_pairs:
            t1, t2 = pair.first, pair.second
            if t1 is None and t2 is None:
                continue
            if t1 is not None and t1 not in executions.first.callwatch.thread_id2stack_sets:
                return MatchingDistanceOutcome.err(
                    f"Missing required callwatch feature for thread {t1!r}"
                )
            if t2 is not None and t2 not in executions.second.callwatch.thread_id2stack_sets:
                return MatchingDistanceOutcome.err(
                    f"Missing required callwatch feature for thread {t2!r}"
                )
            if t1 is None or t2 is None:
                active.append(1.0)
                continue
            s1 = executions.first.callwatch.thread_id2stack_sets[t1].stack_seq
            s2 = executions.second.callwatch.thread_id2stack_sets[t2].stack_seq
            outcome = structural_diff((s1, s2), adapter=rp_expr_adapter)
            if not outcome.is_ok or outcome.value is None:
                return MatchingDistanceOutcome.err(outcome.error or "StructuralDiff failed")
            active.append(outcome.value.value)
        if not active:
            return MatchingDistanceOutcome.ok(0.0)
        dist = math.fsum(active) / len(active)
        if dist < 0.0 and dist > -_DIST_TOL:
            dist = 0.0
        elif dist > 1.0 and dist < 1.0 + _DIST_TOL:
            dist = 1.0
        return MatchingDistanceOutcome.ok(dist)

    return _dist


def _make_row_distance_by_nsys_timeline(
    rp_expr_adapter: RpExprAdapter | None,
) -> ExecutionMatchingDistance:
    def _dist(
        executions: Pair[ExecResult],
        thread_pairs: Sequence[Pair[ThreadId | None]],
    ) -> MatchingDistanceOutcome:
        nsys_1 = executions.first.nsys.thread_timelines()
        nsys_2 = executions.second.nsys.thread_timelines()
        active: list[float] = []
        for pair in thread_pairs:
            t1, t2 = pair.first, pair.second
            if t1 is None and t2 is None:
                continue
            if t1 is not None and t1 not in nsys_1:
                return MatchingDistanceOutcome.err(
                    f"Missing required nsys feature for thread {t1!r}"
                )
            if t2 is not None and t2 not in nsys_2:
                return MatchingDistanceOutcome.err(
                    f"Missing required nsys feature for thread {t2!r}"
                )
            if t1 is None or t2 is None:
                active.append(1.0)
                continue
            outcome = structural_diff((nsys_1[t1], nsys_2[t2]), adapter=rp_expr_adapter)
            if not outcome.is_ok or outcome.value is None:
                return MatchingDistanceOutcome.err(outcome.error or "StructuralDiff failed")
            active.append(outcome.value.value)
        if not active:
            return MatchingDistanceOutcome.ok(0.0)
        dist = math.fsum(active) / len(active)
        if dist < 0.0 and dist > -_DIST_TOL:
            dist = 0.0
        elif dist > 1.0 and dist < 1.0 + _DIST_TOL:
            dist = 1.0
        return MatchingDistanceOutcome.ok(dist)

    return _dist


def match_execution_by_stack_set(
    input_executions: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
) -> MatchedExecutionOutcome:
    """Built-in matcher `MatchExecutionByStackSet`: FeaturewiseGini over aligned stack counts."""
    return build_execution_matrix(
        input_executions,
        matched_threads,
        distance=_row_distance_by_stack_set,
        verify_symmetry=False,
    )


def match_execution_by_stack_seq(
    input_executions: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MatchedExecutionOutcome:
    """Built-in matcher `MatchExecutionByStackSeq`: StructuralDiff over aligned stack seqs."""
    is_custom_adapter = rp_expr_adapter is not None and not isinstance(
        rp_expr_adapter, LixinqiRpExprAdapter
    )
    return build_execution_matrix(
        input_executions,
        matched_threads,
        distance=_make_row_distance_by_stack_seq(rp_expr_adapter),
        verify_symmetry=is_custom_adapter,
    )


def match_execution_by_nsys_timeline(
    input_executions: MultiExecution[ExecResult],
    matched_threads: MatchedThreadMatrix,
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MatchedExecutionOutcome:
    """Built-in matcher `MatchExecutionByNsysTimeline`: StructuralDiff over aligned nsys rows."""
    is_custom_adapter = rp_expr_adapter is not None and not isinstance(
        rp_expr_adapter, LixinqiRpExprAdapter
    )
    return build_execution_matrix(
        input_executions,
        matched_threads,
        distance=_make_row_distance_by_nsys_timeline(rp_expr_adapter),
        verify_symmetry=is_custom_adapter,
    )


EXECUTION_MATCHER_MAP: dict[str, CustomExecutionMatcher] = {
    "MatchExecutionByStackSet": match_execution_by_stack_set,
    "MatchExecutionByStackSeq": match_execution_by_stack_seq,
    "MatchExecutionByNsysTimeline": match_execution_by_nsys_timeline,
}
