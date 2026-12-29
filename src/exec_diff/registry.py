"""Shared matcher + extensible metric registry (`EvaluatorMethods`) and built-in selectors."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from .execution_data import ExecResult, MetricId, ThreadId
from .execution_matching import (
    BUILTIN_EXECUTION_MATCHER_NAMES,
    DEFAULT_EXECUTION_MATCHER_NAME,
    ExecutionMatcher,
)
from .metric_types import (
    BUILTIN_CALC_METRIC_NAMES,
    BUILTIN_THREAD_FEATURE_SELECTOR_NAMES,
    ComparableFeature,
    MetricBoundary,
    MetricFunction,
    MultiSetFeature,
    SelectThreadFeature,
    ThreadFeatureOutcome,
)
from .thread_matching import (
    BUILTIN_THREAD_MATCHER_NAMES,
    DEFAULT_THREAD_MATCHER_NAME,
    ThreadMatcher,
)


def select_callwatch_stack_counts(
    execution: ExecResult,
    thread_id: ThreadId,
) -> ThreadFeatureOutcome:
    """Built-in selector `CallwatchStackCounts`: strict lookup returning `set_feature`."""
    tdata = execution.callwatch.thread_id2stack_sets.get(thread_id)
    if tdata is None:
        return ThreadFeatureOutcome.err(
            f"Missing required CallwatchStackCounts feature for thread {thread_id!r}"
        )
    return ThreadFeatureOutcome.ok(
        ComparableFeature.set_feature(MultiSetFeature.from_counts(tdata.stack_counts))
    )


def select_callwatch_stack_seq(
    execution: ExecResult,
    thread_id: ThreadId,
) -> ThreadFeatureOutcome:
    """Built-in selector `CallwatchStackSeq`: strict lookup returning `seq_feature`."""
    tdata = execution.callwatch.thread_id2stack_sets.get(thread_id)
    if tdata is None:
        return ThreadFeatureOutcome.err(
            f"Missing required CallwatchStackSeq feature for thread {thread_id!r}"
        )
    return ThreadFeatureOutcome.ok(ComparableFeature.seq_feature(tdata.stack_seq))


def select_nsys_timeline(
    execution: ExecResult,
    thread_id: ThreadId,
) -> ThreadFeatureOutcome:
    """Built-in selector `NsysTimeline`: strict lookup of `$thread_id` returning `seq_feature`."""
    timelines = execution.nsys.thread_timelines()
    seq = timelines.get(thread_id)
    if seq is None:
        return ThreadFeatureOutcome.err(
            f"Missing required NsysTimeline feature for thread {thread_id!r}"
        )
    return ThreadFeatureOutcome.ok(ComparableFeature.seq_feature(seq))


THREAD_FEATURE_SELECTOR_MAP: dict[str, SelectThreadFeature] = {
    "CallwatchStackCounts": select_callwatch_stack_counts,
    "CallwatchStackSeq": select_callwatch_stack_seq,
    "NsysTimeline": select_nsys_timeline,
}


def resolve_thread_feature_selector(
    metric_id: MetricId,
    metric_fn: MetricFunction,
) -> SelectThreadFeature:
    """Resolve `MetricFunction.feature_selector` to a strict `SelectThreadFeature` callable."""
    selector = metric_fn.feature_selector
    if isinstance(selector, str):
        if selector not in THREAD_FEATURE_SELECTOR_MAP:
            raise ValueError(
                f"metric {metric_id!r}: unknown built-in feature_selector {selector!r}; "
                f"expected one of {sorted(BUILTIN_THREAD_FEATURE_SELECTOR_NAMES)}"
            )
        return THREAD_FEATURE_SELECTOR_MAP[selector]
    if callable(selector):
        return selector
    raise TypeError(
        f"metric {metric_id!r}: feature_selector must be a built-in selector name or callable"
    )


def _check_metric_id(metric_id: object) -> None:
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError("metric_id must be a non-empty string")
    if metric_id.startswith("$"):
        raise ValueError(f"metric_id must not start with '$': {metric_id!r}")
    if metric_id != metric_id.strip():
        raise ValueError(f"metric_id must not have leading/trailing whitespace: {metric_id!r}")


class EvaluatorMethods(Mapping[MetricId, MetricFunction]):
    """Pre-fixed shared thread/execution matchers plus scoring metric registry."""

    def __init__(
        self,
        metrics: Mapping[MetricId, MetricFunction] | None = None,
        *,
        thread_matcher: ThreadMatcher = None,
        execution_matcher: ExecutionMatcher = None,
    ) -> None:
        if thread_matcher is not None:
            if isinstance(thread_matcher, str):
                if thread_matcher not in BUILTIN_THREAD_MATCHER_NAMES:
                    raise ValueError(
                        f"Unknown built-in thread_matcher {thread_matcher!r}; expected one of "
                        f"{sorted(BUILTIN_THREAD_MATCHER_NAMES)}"
                    )
            elif not callable(thread_matcher):
                raise TypeError("thread_matcher must be built-in name, callable, or None")
        if execution_matcher is not None:
            if isinstance(execution_matcher, str):
                if execution_matcher not in BUILTIN_EXECUTION_MATCHER_NAMES:
                    raise ValueError(
                        f"Unknown built-in execution_matcher {execution_matcher!r}; expected one "
                        f"of {sorted(BUILTIN_EXECUTION_MATCHER_NAMES)}"
                    )
            elif not callable(execution_matcher):
                raise TypeError("execution_matcher must be built-in name, callable, or None")

        self._thread_matcher: ThreadMatcher = thread_matcher
        self._execution_matcher: ExecutionMatcher = execution_matcher
        self._methods: dict[MetricId, MetricFunction] = {}
        if metrics is not None:
            for metric_id, metric_fn in metrics.items():
                self.register(metric_id, metric_fn)

    @property
    def thread_matcher(self) -> ThreadMatcher:
        return self._thread_matcher

    @property
    def execution_matcher(self) -> ExecutionMatcher:
        return self._execution_matcher

    @property
    def callwatch_stack_distance(self) -> MetricFunction:
        return self._methods["callwatch_stack_distance"]

    @property
    def callwatch_call_order_distance(self) -> MetricFunction:
        return self._methods["callwatch_call_order_distance"]

    @property
    def nsys_structure_distance(self) -> MetricFunction:
        return self._methods["nsys_structure_distance"]

    def register(
        self,
        metric_id: MetricId,
        metric_fn: MetricFunction,
        *,
        overwrite: bool = False,
    ) -> EvaluatorMethods:
        _check_metric_id(metric_id)
        if not isinstance(metric_fn, MetricFunction):
            raise TypeError(f"metric_fn must be MetricFunction, got {type(metric_fn).__name__}")
        selector = metric_fn.feature_selector
        if isinstance(selector, str):
            if selector not in BUILTIN_THREAD_FEATURE_SELECTOR_NAMES:
                raise ValueError(
                    f"Unknown built-in feature_selector {selector!r}; expected one of "
                    f"{sorted(BUILTIN_THREAD_FEATURE_SELECTOR_NAMES)}"
                )
        elif not callable(selector):
            raise TypeError(
                "metric_fn.feature_selector must be a built-in selector name or callable"
            )
        calc = metric_fn.calc_metric
        if isinstance(calc, str):
            if calc not in BUILTIN_CALC_METRIC_NAMES:
                raise ValueError(
                    f"Unknown built-in calc_metric {calc!r}; expected one of "
                    f"{sorted(BUILTIN_CALC_METRIC_NAMES)}"
                )
        elif not callable(calc):
            raise TypeError("metric_fn.calc_metric must be a built-in name or callable")
        if not isinstance(metric_fn.boundary, MetricBoundary):
            raise TypeError("metric_fn.boundary must be MetricBoundary")
        if not overwrite and metric_id in self._methods:
            raise ValueError(f"Metric {metric_id!r} is already registered")
        self._methods[metric_id] = metric_fn
        return self

    def __getitem__(self, metric_id: MetricId) -> MetricFunction:
        return self._methods[metric_id]

    def __iter__(self) -> Iterator[MetricId]:
        return iter(self._methods)

    def __len__(self) -> int:
        return len(self._methods)

    def copy(self) -> EvaluatorMethods:
        return EvaluatorMethods(
            self._methods,
            thread_matcher=self._thread_matcher,
            execution_matcher=self._execution_matcher,
        )

    def to_dict(self) -> dict[str, Any]:
        tm = (
            DEFAULT_THREAD_MATCHER_NAME
            if self._thread_matcher is None
            else (
                self._thread_matcher
                if isinstance(self._thread_matcher, str)
                else f"<custom:{getattr(self._thread_matcher, '__name__', 'thread_matcher')}>"
            )
        )
        em = (
            DEFAULT_EXECUTION_MATCHER_NAME
            if self._execution_matcher is None
            else (
                self._execution_matcher
                if isinstance(self._execution_matcher, str)
                else f"<custom:{getattr(self._execution_matcher, '__name__', 'execution_matcher')}>"
            )
        )
        return {
            "thread_matcher": tm,
            "execution_matcher": em,
            "metrics": {mid: fn.to_dict() for mid, fn in self._methods.items()},
        }


def default_evaluator_methods(
    *,
    thread_matcher: ThreadMatcher = None,
    execution_matcher: ExecutionMatcher = None,
) -> EvaluatorMethods:
    """Return `EvaluatorMethods` with shared matchers and all 3 built-in distance metrics."""
    return EvaluatorMethods(
        {
            "callwatch_stack_distance": MetricFunction(
                feature_selector="CallwatchStackCounts",
                calc_metric="FeaturewiseGini",
                boundary=MetricBoundary.distance(),
            ),
            "callwatch_call_order_distance": MetricFunction(
                feature_selector="CallwatchStackSeq",
                calc_metric="StructuralDiff",
                boundary=MetricBoundary.distance(),
            ),
            "nsys_structure_distance": MetricFunction(
                feature_selector="NsysTimeline",
                calc_metric="StructuralDiff",
                boundary=MetricBoundary.distance(),
            ),
        },
        thread_matcher=thread_matcher,
        execution_matcher=execution_matcher,
    )
