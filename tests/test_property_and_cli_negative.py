"""Property-based symmetry/lexicographic fuzz tests and negative CLI error-contract tests."""

from __future__ import annotations

import itertools
import json
import math
import random
from pathlib import Path

import pytest

from exec_diff import (
    BipartiteMatchingInput,
    CallwatchData,
    CallwatchThreadData,
    EvaluatorSpec,
    ExecResult,
    MultiExecution,
    NsysData,
    NsysRowId,
    bipartite_match,
    default_evaluator_methods,
    evaluate_exec_diff,
    is_rp_expr_available,
    structural_diff,
    validate_bipartite_matching,
)
from exec_diff.cli import main


def _brute_exact_lex_optimal(costs: list[list[float]]) -> tuple[int, tuple[int, ...]]:
    m, n = len(costs), len(costs[0])
    ratios = [[v.as_integer_ratio() for v in row] for row in costs]
    max_den = max(den for row in ratios for _num, den in row)
    ic = [[num * (max_den // den) for num, den in row] for row in ratios]

    best_cost: int | None = None
    best_vec: tuple[int, ...] | None = None
    if m <= n:
        for cols in itertools.permutations(range(n), m):
            c = sum(ic[r][cols[r]] for r in range(m))
            vec = tuple(cols)
            if best_cost is None or c < best_cost or (c == best_cost and vec < best_vec):  # type: ignore[operator]
                best_cost = c
                best_vec = vec
    else:
        for rows in itertools.combinations(range(m), n):
            for perm_cols in itertools.permutations(range(n)):
                c = sum(ic[rows[idx]][perm_cols[idx]] for idx in range(n))
                vec_list = [n] * m
                for idx in range(n):
                    vec_list[rows[idx]] = perm_cols[idx]
                vec = tuple(vec_list)
                if best_cost is None or c < best_cost or (c == best_cost and vec < best_vec):  # type: ignore[operator]
                    best_cost = c
                    best_vec = vec
    assert best_cost is not None and best_vec is not None
    return best_cost, best_vec


def test_bipartite_exact_lexicographic_oracle_fuzz() -> None:
    rng = random.Random(2026122901)
    for case_i in range(60):
        m = rng.randint(1, 4)
        n = rng.randint(1, 4)
        mode = case_i % 4
        if mode == 0:
            costs = [[rng.choice([0.0, 0.5, 1.0]) for _ in range(n)] for _ in range(m)]
        elif mode == 1:
            val = rng.choice([0.0, 0.25, 1.0])
            costs = [[val for _ in range(n)] for _ in range(m)]
        elif mode == 2:
            costs = [
                [rng.choice([0.0, 1e-15, 0.5, 0.5 + 1e-15, 1.0]) for _ in range(n)]
                for _ in range(m)
            ]
        else:
            costs = [[rng.random() * 10.0 for _ in range(n)] for _ in range(m)]

        inp = BipartiteMatchingInput(list(range(m)), list(range(n)), costs)
        out = bipartite_match(inp)
        assert out.is_ok and out.result is not None, out.error
        assert validate_bipartite_matching(inp, out.result).is_ok
        _, exp_vec = _brute_exact_lex_optimal(costs)
        got_map = {p.left: p.right for p in out.result.pairs}
        got_vec = tuple(got_map.get(r, n) for r in range(m))
        assert got_vec == exp_vec


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
def test_randomized_multithread_ab_symmetry_across_all_nine_matcher_combos() -> None:
    rng = random.Random(2026122902)
    tm_names = ("MatchThreadByStackSet", "MatchThreadByStackSeq", "MatchThreadByNsysTimeline")
    em_names = (
        "MatchExecutionByStackSet",
        "MatchExecutionByStackSeq",
        "MatchExecutionByNsysTimeline",
    )

    def random_exec(pid_base: int) -> ExecResult:
        n_threads = rng.randint(0, 3)
        cw_map: dict[tuple[int, int], CallwatchThreadData] = {}
        ns_map: dict[NsysRowId, tuple[str, ...]] = {}
        for t_idx in range(n_threads):
            pid = pid_base + rng.randint(0, 1)
            tid = pid * 10 + t_idx
            if rng.random() < 0.2:
                cw_map[(pid, tid)] = CallwatchThreadData.empty()
                ns_map[NsysRowId.thread_id(pid, tid)] = ()
            else:
                stacks = [f"fn_{rng.randint(0, 3)}" for _ in range(rng.randint(1, 8))]
                events = [f"ev_{rng.randint(0, 3)}" for _ in range(rng.randint(1, 8))]
                cw_map[(pid, tid)] = CallwatchThreadData.from_stack_seq(stacks)
                ns_map[NsysRowId.thread_id(pid, tid)] = tuple(events)
        if rng.random() < 0.5:
            ns_map[NsysRowId.raw_row_uid(rng.randint(1, 5))] = ("raw_meta",)
        return ExecResult(CallwatchData(cw_map), NsysData(ns_map))

    for tm_name in tm_names:
        for em_name in em_names:
            n_runs = rng.choice([2, 3])
            multi = MultiExecution(
                a=[random_exec(100 + i * 10) for i in range(n_runs)],
                b=[random_exec(500 + i * 10) for i in range(n_runs)],
            )
            w_raw = [rng.random() for _ in range(3)]
            w_sum = sum(w_raw)
            spec = EvaluatorSpec(
                [
                    "callwatch_stack_distance",
                    "callwatch_call_order_distance",
                    "nsys_structure_distance",
                ],
                [x / w_sum for x in w_raw],
            )
            methods = default_evaluator_methods(
                thread_matcher=tm_name,  # type: ignore[arg-type]
                execution_matcher=em_name,  # type: ignore[arg-type]
            )
            r1 = evaluate_exec_diff(multi, spec, methods)
            r2 = evaluate_exec_diff(multi.swapped(), spec, methods)
            assert r1.is_ok and r1.report is not None, r1.error
            assert r2.is_ok and r2.report is not None, r2.error
            rep1, rep2 = r1.report, r2.report
            assert (
                rep2.matched_executions.assignment == rep1.matched_executions.assignment.reversed()
            )
            json.dumps(r1.to_dict(), allow_nan=False)
            for mid in spec.metric_ids:
                assert math.isclose(
                    rep1.metrics[mid].a_value.value,
                    rep2.metrics[mid].b_value.value,
                    abs_tol=1e-12,
                )
                assert math.isclose(
                    rep1.metrics[mid].b_value.value,
                    rep2.metrics[mid].a_value.value,
                    abs_tol=1e-12,
                )
                assert math.isclose(
                    rep1.metrics[mid].ab_value.value,
                    rep2.metrics[mid].ab_value.value,
                    abs_tol=1e-12,
                )
            assert math.isclose(
                rep1.total_scores.ab_total_score,
                rep2.total_scores.ab_total_score,
                abs_tol=1e-12,
            )


@pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
def test_equal_cost_factorial_tie_symmetry_and_multisample_permutation() -> None:
    rng = random.Random(2026122903)
    for n in (3, 4):
        a_runs = [
            ExecResult(
                CallwatchData(
                    {(100 + i, 1): CallwatchThreadData.from_stack_seq(["same", "stack"])}
                ),
                NsysData(
                    {
                        NsysRowId.thread_id(100 + i, 1): tuple(
                            f"ev_{rng.randint(0, 4)}" for _ in range(6)
                        )
                    }
                ),
            )
            for i in range(n)
        ]
        b_runs = [
            ExecResult(
                CallwatchData(
                    {(200 + i, 1): CallwatchThreadData.from_stack_seq(["same", "stack"])}
                ),
                NsysData(
                    {
                        NsysRowId.thread_id(200 + i, 1): tuple(
                            f"ev_{rng.randint(0, 4)}" for _ in range(6)
                        )
                    }
                ),
            )
            for i in range(n)
        ]
        multi = MultiExecution(a=a_runs, b=b_runs)
        spec = EvaluatorSpec(["callwatch_stack_distance", "nsys_structure_distance"], [0.5, 0.5])
        methods = default_evaluator_methods(
            thread_matcher="MatchThreadByStackSet",
            execution_matcher="MatchExecutionByStackSet",
        )
        r1 = evaluate_exec_diff(multi, spec, methods)
        r2 = evaluate_exec_diff(multi.swapped(), spec, methods)
        assert r1.is_ok and r1.report is not None
        assert r2.is_ok and r2.report is not None
        assert (
            r2.report.matched_executions.assignment
            == r1.report.matched_executions.assignment.reversed()
        )
        assert (
            r1.report.metrics["nsys_structure_distance"].ab_value
            == r2.report.metrics["nsys_structure_distance"].ab_value
        )

    seqs = [
        ("a", "b", "a", "b", "c"),
        ("a", "a", "b", "b", "c"),
        ("c", "a", "b", "a", "b"),
        (),
    ]
    ref = structural_diff(seqs)
    assert ref.is_ok and ref.value is not None
    for _ in range(6):
        perm = list(seqs)
        rng.shuffle(perm)
        got = structural_diff(perm)
        assert got.is_ok and got.value is not None
        assert math.isclose(got.value.value, ref.value.value, abs_tol=1e-12)


def test_cli_negative_inputs_return_exit_1_and_structured_json_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    empty_obj = tmp_path / "empty.json"
    empty_obj.write_text("{}", encoding="utf-8")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    cases: list[list[str]] = [
        [str(bad_json)],
        [str(empty_obj)],
        [str(tmp_path / "missing.json")],
        ["from-dir", str(empty_dir)],
        ["from-dir", str(tmp_path / "no_dir")],
        [
            "perfetto",
            str(tmp_path / "a.sqlite"),
            str(tmp_path / "b.sqlite"),
            "-o",
            str(tmp_path / "o.json.gz"),
        ],
        [
            "perfetto",
            str(tmp_path / "a.sqlite"),
            str(tmp_path / "b.sqlite"),
            "-o",
            str(tmp_path / "o.json.gz"),
            "--zoom-start",
            "10",
        ],
    ]
    for argv in cases:
        rc = main(argv)
        captured = capsys.readouterr()
        assert rc == 1
        assert "Traceback" not in captured.err and "Traceback" not in captured.out
        payload = json.loads(captured.out)
        assert "error" in payload and isinstance(payload["error"], str) and payload["error"]
