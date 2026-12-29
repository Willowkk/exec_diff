"""Built-in metric algorithms and aggregation helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from .execution_data import ElementT, is_strict_int, is_strict_number, is_valid_element
from .metric_types import (
    VALID_METRIC_VALUE_TAGS,
    ComparableFeature,
    DotOutcome,
    DotResult,
    MetricStatistics,
    MetricValue,
    MetricValueOutcome,
    MultiSetFeature,
    SeqFeature,
)
from .rp_expr_adapter import (
    RP_EXPR_INSTALL_HINT,
    LixinqiRpExprAdapter,
    RpExprAdapter,
    is_rp_expr_available,
)


def featurewise_gini(features: Sequence[MultiSetFeature[ElementT]]) -> MetricValueOutcome:
    """Equal-weighted per-feature normalized Gini distance across N >= 2 multisets.

    Formula:
        P = (1 / |U|) * sum_{x in U} [ sum_{1 <= i < j <= N} |c_i(x) - c_j(x)|
                                       / ((N - 1) * sum_{i=1}^N c_i(x)) ]
    Missing features have count 0. When all feature sets are empty (|U| == 0), returns distance 0.0.
    """
    try:
        n = len(features)
        if n < 2:
            return MetricValueOutcome.err(f"FeaturewiseGini requires at least 2 samples, got {n}")

        validated: list[MultiSetFeature[ElementT]] = []
        for idx, feat in enumerate(features):
            if not isinstance(feat, MultiSetFeature):
                return MetricValueOutcome.err(
                    f"FeaturewiseGini sample {idx} must be MultiSetFeature, "
                    f"got {type(feat).__name__}"
                )
            validated.append(feat)

        union: set[ElementT] = set()
        for feat in validated:
            union.update(feat.elem2counts.keys())

        if not union:
            return MetricValueOutcome.ok(MetricValue.distance(0.0))

        contributions: list[float] = []
        for elem in union:
            counts = sorted(feat.elem2counts.get(elem, 0) for feat in validated)
            total = sum(counts)
            if total <= 0:
                return MetricValueOutcome.err(
                    f"Feature {elem!r} in union has non-positive total count {total}"
                )
            pairwise_abs_diff = sum((2 * idx - n + 1) * c for idx, c in enumerate(counts))
            contributions.append(pairwise_abs_diff / ((n - 1) * total))

        distance = math.fsum(contributions) / len(union)
        if distance < 0.0 and distance > -1e-12:
            distance = 0.0
        elif distance > 1.0 and distance < 1.0 + 1e-12:
            distance = 1.0
        return MetricValueOutcome.ok(MetricValue.distance(distance))
    except Exception as exc:
        return MetricValueOutcome.err(f"{type(exc).__name__}: {exc}")


def structural_diff(
    features: Sequence[SeqFeature],
    *,
    gini: Callable[[Sequence[MultiSetFeature[ElementT]]], MetricValueOutcome] = featurewise_gini,
    adapter: RpExprAdapter | None = None,
) -> MetricValueOutcome:
    """Structural difference across N >= 2 ordered sequences via joint rp_expr folding."""
    try:
        n = len(features)
        if n < 2:
            return MetricValueOutcome.err(f"StructuralDiff requires at least 2 sequences, got {n}")

        normalized_seqs: list[SeqFeature] = []
        for idx, seq in enumerate(features):
            if not isinstance(seq, (list, tuple)):
                return MetricValueOutcome.err(
                    f"StructuralDiff sample {idx} must be a sequence (list or tuple), "
                    f"got {type(seq).__name__}"
                )
            normalized_seqs.append(tuple(seq))

        is_default_adapter = adapter is None or isinstance(adapter, LixinqiRpExprAdapter)
        if is_default_adapter and all(not seq for seq in normalized_seqs):
            multisets = [MultiSetFeature.empty() for _ in normalized_seqs]
        elif (
            is_default_adapter
            and gini is featurewise_gini
            and all(seq == normalized_seqs[0] for seq in normalized_seqs)
        ):
            for seq_idx, seq in enumerate(normalized_seqs):
                for elem_idx, elem in enumerate(seq):
                    if not is_valid_element(elem):
                        return MetricValueOutcome.err(
                            f"TypeError: Sequence {seq_idx} element {elem_idx} must be str or int "
                            f"(not bool), got {type(elem).__name__}"
                        )
            if not is_rp_expr_available():
                return MetricValueOutcome.err(f"RpExprUnavailableError: {RP_EXPR_INSTALL_HINT}")
            return MetricValueOutcome.ok(MetricValue.distance(0.0))
        else:
            resolved_adapter = adapter if adapter is not None else LixinqiRpExprAdapter()
            multisets = resolved_adapter.sequences_to_multisets(normalized_seqs)
        if len(multisets) != n:
            return MetricValueOutcome.err(
                f"RpExprAdapter returned {len(multisets)} multisets for {n} input sequences"
            )
        outcome = gini(multisets)
        if not isinstance(outcome, MetricValueOutcome):
            return MetricValueOutcome.err(
                "StructuralDiff gini returned "
                f"{type(outcome).__name__}, expected MetricValueOutcome"
            )
        return outcome
    except Exception as exc:
        return MetricValueOutcome.err(f"{type(exc).__name__}: {exc}")


def _extract_scalar_values(
    features: Sequence[ComparableFeature],
    *,
    metric_name: str,
) -> tuple[list[float], str | None]:
    n = len(features)
    if n < 2:
        raise ValueError(f"{metric_name} requires at least 2 scalar samples, got {n}")

    expected_tag: str | None = None
    expected_unit: str | None = None
    values: list[float] = []

    for idx, feat in enumerate(features):
        if not isinstance(feat, ComparableFeature):
            raise TypeError(
                f"{metric_name} sample {idx} must be ComparableFeature, got {type(feat).__name__}"
            )
        if feat.tag not in ("int_feature", "float_feature"):
            raise ValueError(
                f"{metric_name} requires int_feature or float_feature, "
                f"got {feat.tag!r} at index {idx}"
            )
        if expected_tag is None:
            expected_tag = feat.tag
            expected_unit = feat.unit
        else:
            if feat.tag != expected_tag:
                raise ValueError(
                    f"{metric_name} requires homogeneous scalar feature branch: "
                    f"expected {expected_tag!r}, got {feat.tag!r} at index {idx}"
                )
            if feat.unit != expected_unit:
                raise ValueError(
                    f"{metric_name} requires consistent scalar unit: "
                    f"expected {expected_unit!r}, got {feat.unit!r} at index {idx}"
                )
        raw = feat.value
        if feat.tag == "int_feature":
            if not is_strict_int(raw):
                raise TypeError(f"{metric_name} int_feature must be int at index {idx}")
            val = float(raw)
        else:
            if not is_strict_number(raw):
                raise TypeError(f"{metric_name} float_feature must be number at index {idx}")
            val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"{metric_name} requires non-negative finite scalar, got {raw!r} at index {idx}"
            )
        values.append(val)

    return values, expected_unit


def _mean(values: Sequence[float]) -> float:
    return math.fsum(value / len(values) for value in values)


def _stddev(values: Sequence[float], mean: float) -> float:
    deviations = [value - mean for value in values]
    scale = max(abs(deviation) for deviation in deviations)
    if scale == 0.0:
        return 0.0
    variance = math.fsum((deviation / scale) ** 2 for deviation in deviations) / len(values)
    return scale * math.sqrt(variance)


def scalar_mean(features: Sequence[ComparableFeature]) -> MetricValueOutcome:
    """Arithmetic mean of N >= 2 non-negative finite scalars (`smaller_is_better`)."""
    try:
        values, unit = _extract_scalar_values(features, metric_name="ScalarMean")
        mean = _mean(values)
        return MetricValueOutcome.ok(MetricValue.smaller_is_better(mean, unit=unit))
    except Exception as exc:
        return MetricValueOutcome.err(f"{type(exc).__name__}: {exc}")


def scalar_stddev(features: Sequence[ComparableFeature]) -> MetricValueOutcome:
    """Population standard deviation of N >= 2 non-negative finite scalars."""
    try:
        values, unit = _extract_scalar_values(features, metric_name="ScalarStddev")
        mean = _mean(values)
        stddev = _stddev(values, mean)
        return MetricValueOutcome.ok(MetricValue.smaller_is_better(stddev, unit=unit))
    except Exception as exc:
        return MetricValueOutcome.err(f"{type(exc).__name__}: {exc}")


def scalar_cv(features: Sequence[ComparableFeature]) -> MetricValueOutcome:
    """Coefficient of variation (population stddev / mean) of N >= 2 non-negative finite scalars."""
    try:
        values, _unit = _extract_scalar_values(features, metric_name="ScalarCV")
        mean = _mean(values)
        if mean == 0.0:
            return MetricValueOutcome.ok(MetricValue.smaller_is_better(0.0, unit=None))
        stddev = _stddev(values, mean)
        return MetricValueOutcome.ok(MetricValue.smaller_is_better(stddev / mean, unit=None))
    except Exception as exc:
        return MetricValueOutcome.err(f"{type(exc).__name__}: {exc}")


def summarize_metric_values(values: Sequence[MetricValue]) -> MetricStatistics:
    """Compute arithmetic mean (preserving tag & unit) and population stddev over MetricValues."""
    n = len(values)
    if n == 0:
        raise ValueError("SummarizeMetricValues requires a non-empty list of MetricValue")

    first = values[0]
    if not isinstance(first, MetricValue):
        raise TypeError(
            f"SummarizeMetricValues item 0 must be MetricValue, got {type(first).__name__}"
        )

    tag = first.tag
    unit = first.unit
    nums: list[float] = []
    for idx, item in enumerate(values):
        if not isinstance(item, MetricValue):
            raise TypeError(
                f"SummarizeMetricValues item {idx} must be MetricValue, got {type(item).__name__}"
            )
        if item.tag != tag:
            raise ValueError(
                f"SummarizeMetricValues requires homogeneous tags: "
                f"expected {tag!r}, got {item.tag!r} at index {idx}"
            )
        if item.unit != unit:
            raise ValueError(
                f"SummarizeMetricValues requires homogeneous units: "
                f"expected {unit!r}, got {item.unit!r} at index {idx}"
            )
        nums.append(item.value)

    mean_raw = _mean(nums)
    if tag in ("distance", "similarity"):
        if mean_raw < 0.0 and mean_raw > -1e-12:
            mean_raw = 0.0
        elif mean_raw > 1.0 and mean_raw < 1.0 + 1e-12:
            mean_raw = 1.0
    stddev = _stddev(nums, mean_raw)
    if not math.isfinite(stddev):
        raise ValueError(f"SummarizeMetricValues produced non-finite stddev: {stddev!r}")

    return MetricStatistics(
        mean=MetricValue(tag=tag, value=mean_raw, unit=unit),
        stddev=stddev,
        count=n,
    )


def dot_outcome(values: Sequence[MetricValue], weights: Sequence[float]) -> DotOutcome:
    """Validate homogeneous values and weights, then compute their normalized dot product."""
    if len(values) == 0:
        return DotOutcome.err("Dot requires a non-empty MetricValue sequence")
    if len(values) != len(weights):
        return DotOutcome.err(
            f"Dot requires values and weights of equal length, got {len(values)} and {len(weights)}"
        )

    expected_tag: str | None = None
    clean_values: list[float] = []
    for idx, item in enumerate(values):
        if not isinstance(item, MetricValue):
            return DotOutcome.err(
                f"Dot values[{idx}] must be MetricValue (wrap bare scalars explicitly), "
                f"got {type(item).__name__}"
            )
        if item.tag not in VALID_METRIC_VALUE_TAGS:
            return DotOutcome.err(f"Dot values[{idx}] has unsupported tag {item.tag!r}")
        if expected_tag is None:
            expected_tag = item.tag
        elif item.tag != expected_tag:
            return DotOutcome.err(
                f"Dot requires all MetricValue items to share the same tag: "
                f"expected {expected_tag!r}, got {item.tag!r} at index {idx}"
            )
        fval = float(item.value)
        if not math.isfinite(fval):
            return DotOutcome.err(f"Dot values[{idx}] must be finite, got {item.value!r}")
        if expected_tag in ("distance", "similarity"):
            if fval < 0.0 or fval > 1.0:
                return DotOutcome.err(
                    f"Dot values[{idx}] ({expected_tag!r}) must be within [0, 1], got {fval!r}"
                )
        elif fval < 0.0:
            return DotOutcome.err(
                f"Dot values[{idx}] ({expected_tag!r}) must be >= 0, got {fval!r}"
            )
        clean_values.append(fval)

    assert expected_tag is not None

    clean_weights: list[float] = []
    for idx, weight in enumerate(weights):
        if not is_strict_number(weight):
            return DotOutcome.err(
                f"Dot weights[{idx}] must be a finite number, got {type(weight).__name__}"
            )
        fweight = float(weight)
        if not math.isfinite(fweight) or fweight < 0.0:
            return DotOutcome.err(
                f"Dot weights[{idx}] must be finite and non-negative, got {weight!r}"
            )
        clean_weights.append(fweight)

    max_weight = max(clean_weights)
    if max_weight <= 0.0:
        return DotOutcome.err("Dot weight sum must be strictly positive, got 0.0")
    scaled_weights = [weight / max_weight for weight in clean_weights]
    total_weight = math.fsum(scaled_weights)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        return DotOutcome.err(f"Dot weight normalization produced invalid sum {total_weight!r}")

    try:
        result = math.fsum(
            value * (weight / total_weight)
            for value, weight in zip(clean_values, scaled_weights, strict=True)
        )
    except OverflowError as exc:
        return DotOutcome.err(f"Dot produced non-finite result: {exc}")
    if not math.isfinite(result):
        return DotOutcome.err(f"Dot produced non-finite result: {result!r}")
    if expected_tag in ("distance", "similarity"):
        if result < 0.0 and result > -1e-12:
            result = 0.0
        elif result > 1.0 and result < 1.0 + 1e-12:
            result = 1.0
        if result < 0.0 or result > 1.0:
            return DotOutcome.err(
                f"Dot ({expected_tag!r}) produced out-of-range result: {result!r}"
            )
    elif result < 0.0:
        if result > -1e-12:
            result = 0.0
        else:
            return DotOutcome.err(f"Dot ({expected_tag!r}) produced negative result: {result!r}")
    return DotOutcome.ok(result)


def dot(values: Sequence[MetricValue], weights: Sequence[float]) -> DotResult:
    """Convenience wrapper returning `DotResult` or raising `ValueError` on failure."""
    outcome = dot_outcome(values, weights)
    if not outcome.is_ok or outcome.value is None:
        raise ValueError(outcome.error or "Dot failed")
    return outcome.value


weighted_metric_sum = dot_outcome


METRIC_VALUE_CALC_MAP: dict[str, Callable[..., MetricValueOutcome]] = {
    "FeaturewiseGini": featurewise_gini,
    "StructuralDiff": structural_diff,
    "ScalarStddev": scalar_stddev,
    "ScalarCV": scalar_cv,
}
