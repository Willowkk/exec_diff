"""Tests for FeaturewiseGini, StructuralDiff symmetry, Scalar stats, and Dot."""

from __future__ import annotations

import math

import pytest

from exec_diff import (
    ComparableFeature,
    LixinqiRpExprAdapter,
    MetricValue,
    MultiSetFeature,
    dot,
    dot_outcome,
    featurewise_gini,
    is_rp_expr_available,
    scalar_cv,
    scalar_mean,
    scalar_stddev,
    structural_diff,
    summarize_metric_values,
)


class TestFeaturewiseGini:
    def test_identical_and_empty_and_disjoint(self) -> None:
        empty = MultiSetFeature.empty()
        out0 = featurewise_gini([empty, empty])
        assert out0.is_ok and out0.value == MetricValue.distance(0.0)

        same = MultiSetFeature.from_counts({"a": 3, "b": 1})
        out1 = featurewise_gini([same, same, same])
        assert out1.is_ok and out1.value == MetricValue.distance(0.0)

        d1 = MultiSetFeature.from_counts({"a": 5})
        d2 = MultiSetFeature.from_counts({"b": 1})
        out2 = featurewise_gini([d1, d2])
        assert out2.is_ok and out2.value == MetricValue.distance(1.0)

    def test_equal_feature_weight_and_symmetry(self) -> None:
        # High-frequency feature "hot" matches (0.0); low-frequency "rare" differs (1.0) -> 0.5
        f1 = MultiSetFeature.from_counts({"hot": 10000, "rare": 1})
        f2 = MultiSetFeature.from_counts({"hot": 10000})
        o12 = featurewise_gini([f1, f2])
        o21 = featurewise_gini([f2, f1])
        assert o12.is_ok and o12.value is not None
        assert o21.is_ok and o21.value is not None
        assert math.isclose(o12.value.value, 0.5, abs_tol=1e-12)
        assert o12.value == o21.value

    def test_rejects_fewer_than_2_samples(self) -> None:
        out = featurewise_gini([MultiSetFeature.from_counts({"a": 1})])
        assert not out.is_ok


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
class TestStructuralDiff:
    def test_exact_swap_and_permutation_symmetry_including_long_sequences(self) -> None:
        cases = [
            (("a", "b", "c", "a", "b"), ("b", "c", "a", "b", "d")),
            (("x", "y", "x", "y", "z"), ("z", "x", "y", "z", "x", "y")),
            (
                ("cudaMalloc", "cudaLaunchKernel", "cudaLaunchKernel", "cudaFree"),
                (
                    "cudaMalloc",
                    "cudaMemcpyAsync",
                    "cudaLaunchKernel",
                    "cudaLaunchKernel",
                    "cudaStreamSynchronize",
                ),
            ),
            # Long repetitive sequences that previously exposed body-order asymmetry in rp_expr
            (
                tuple(f"e{i % 7}" for i in range(40)),
                tuple(f"e{(i * 3 + 1) % 7}" for i in range(45)),
            ),
            ((), ("a", "b", "a", "b")),
            ((), ()),
        ]
        for s1, s2 in cases:
            o12 = structural_diff((s1, s2))
            o21 = structural_diff((s2, s1))
            assert o12.is_ok and o12.value is not None
            assert o21.is_ok and o21.value is not None
            assert o12.value.value == o21.value.value

    def test_distinguishes_order_even_with_equal_counts(self) -> None:
        s1 = ("a", "b", "a", "b", "a", "b")
        s2 = ("a", "a", "a", "b", "b", "b")
        o_same = structural_diff((s1, s1))
        o_diff = structural_diff((s1, s2))
        assert o_same.is_ok and o_same.value == MetricValue.distance(0.0)
        assert o_diff.is_ok and o_diff.value is not None and o_diff.value.value > 0.0

    def test_reflexivity_and_adapter_canonical_cache(self) -> None:
        # Identical long sequences must always yield exact distance 0.0 (reflexivity),
        # while invalid element types (bool) are still rejected even on identical inputs.
        long_seq = tuple(f"op_{(i * 7 + i // 3) % 5}" for i in range(150))
        same = structural_diff((long_seq, long_seq))
        assert same.is_ok and same.value == MetricValue.distance(0.0)

        bad_identical = structural_diff(((True,), (True,)))
        assert not bad_identical.is_ok

        # Canonical LRU cache reuses the exact folding for reversed/repeated pairs.
        adapter = LixinqiRpExprAdapter(cache_size=8)
        s1 = ("a", "b", "a", "b", "c")
        s2 = ("a", "a", "b", "b", "c")
        r1 = structural_diff((s1, s2), adapter=adapter)
        r2 = structural_diff((s2, s1), adapter=adapter)
        assert r1.is_ok and r2.is_ok and r1.value == r2.value
        assert len(adapter._cache) == 1

    def test_upstream_rp_expr_int64_native_reflexivity_without_fast_path(self) -> None:
        # Directly invoke LixinqiRpExprAdapter (bypassing structural_diff's identical fast path)
        # to verify upstream lixinqi/rp_expr >= f17de53f natively yields 0.0 on the minimal
        # 10-element ARM64 1-ULP reproducer and on longer identical sequences.
        adapter = LixinqiRpExprAdapter(cache_size=0)
        for seq in (
            (3, 1, 1, 3, 4, 1, 4, 4, 2, 0),
            tuple(f"op_{(i * 7 + i // 3) % 5}" for i in range(150)),
        ):
            multisets = adapter.sequences_to_multisets((seq, seq))
            outcome = featurewise_gini(multisets)
            assert outcome.is_ok and outcome.value == MetricValue.distance(0.0)


class TestScalarAndDotHelpers:
    def test_scalar_stats_and_summarize(self) -> None:
        feats = [
            ComparableFeature.float_feature(10.0, unit="ms"),
            ComparableFeature.float_feature(20.0, unit="ms"),
        ]
        m = scalar_mean(feats)
        sd = scalar_stddev(feats)
        cv = scalar_cv(feats)
        assert m.is_ok and m.value == MetricValue.smaller_is_better(15.0, unit="ms")
        assert sd.is_ok and sd.value == MetricValue.smaller_is_better(5.0, unit="ms")
        assert cv.is_ok and cv.value is not None
        assert math.isclose(cv.value.value, 5.0 / 15.0, abs_tol=1e-12)
        assert cv.value.unit is None

        zero_cv = scalar_cv(
            [ComparableFeature.float_feature(0.0), ComparableFeature.float_feature(0.0)]
        )
        assert zero_cv.is_ok and zero_cv.value == MetricValue.smaller_is_better(0.0)

        stats = summarize_metric_values([MetricValue.distance(0.2), MetricValue.distance(0.6)])
        assert stats.count == 2
        assert math.isclose(stats.mean.value, 0.4, abs_tol=1e-12)
        assert math.isclose(stats.stddev, 0.2, abs_tol=1e-12)

    def test_dot_general_tag_contract_and_error_branches(self) -> None:
        assert math.isclose(
            dot([MetricValue.distance(0.2), MetricValue.distance(0.8)], [1.0, 3.0]),
            0.65,
            abs_tol=1e-12,
        )
        assert math.isclose(
            dot([MetricValue.similarity(0.5), MetricValue.similarity(1.0)], [0.5, 0.5]),
            0.75,
            abs_tol=1e-12,
        )
        assert math.isclose(
            dot(
                [
                    MetricValue.bigger_is_better(100.0, unit="tok/s"),
                    MetricValue.bigger_is_better(300.0, unit="tok/s"),
                ],
                [0.25, 0.75],
            ),
            250.0,
            abs_tol=1e-12,
        )

        # Mixed tags rejected
        mixed = dot_outcome(
            [MetricValue.distance(0.2), MetricValue.similarity(0.8)],
            [0.5, 0.5],
        )
        assert not mixed.is_ok

        # Zero weight sum rejected
        zero_w = dot_outcome([MetricValue.distance(0.2)], [0.0])
        assert not zero_w.is_ok

        # Negative weight rejected
        neg_w = dot_outcome([MetricValue.distance(0.2), MetricValue.distance(0.3)], [-0.5, 1.5])
        assert not neg_w.is_ok

    def test_dot_normalizes_large_finite_weights_without_overflow(self) -> None:
        outcome = dot_outcome(
            [MetricValue.distance(0.2), MetricValue.distance(0.8)],
            [1e308, 1e308],
        )
        assert outcome.is_ok, outcome.error
        assert outcome.value == pytest.approx(0.5)
