from __future__ import annotations

from collections.abc import Mapping, Sequence

from exec_diff import (
    CallwatchData,
    CallwatchThreadData,
    ExecResult,
    ExecutionAssignment,
    MatchedExecutionMatrix,
    MatchedExecutionOutcome,
    MultiExecution,
    NsysData,
    NsysRowId,
    Pair,
    ThreadId,
)


def make_exec(
    stacks: Mapping[ThreadId, Sequence[str]],
    timelines: Mapping[ThreadId, Sequence[str]] | None = None,
    raw_rows: Mapping[int, Sequence[str]] | None = None,
) -> ExecResult:
    callwatch = CallwatchData(
        {
            tid: CallwatchThreadData.from_stack_seq(list(stack_seq))
            for tid, stack_seq in stacks.items()
        }
    )
    rows: dict[NsysRowId, Sequence[str]] = {
        NsysRowId.from_thread_id(tid): list(events) for tid, events in (timelines or {}).items()
    }
    rows.update(
        {NsysRowId.raw_row_uid(uid): list(events) for uid, events in (raw_rows or {}).items()}
    )
    return ExecResult(callwatch=callwatch, nsys=NsysData(rows))


def one_thread_exec(count: int, *, tid: ThreadId = (1, 1), name: str = "call") -> ExecResult:
    return make_exec({tid: [name] * count}, {tid: ["event"] * count})


def identity_execution_matcher(n: int):
    def match(result: MultiExecution[ExecResult], threads: object) -> MatchedExecutionOutcome:
        matrix = MatchedExecutionMatrix(
            matching_costs=[[0.0] * n for _ in range(n)],
            assignment=ExecutionAssignment(
                execution_pairs=[Pair(first=i, second=i) for i in range(n)]
            ),
        )
        return MatchedExecutionOutcome.ok(matrix)

    return match
