# AGENTS.md

## Scope

`exec_diff` compares symmetric A/B execution data. Do not introduce privileged reference groups, best-of-N cross-group selection, or group-specific scoring names.

## Invariants

- A and B have equal length N >= 2.
- Thread columns and the whole-row execution assignment are computed once before metric scoring and shared by every metric.
- A and B intra-group means use every unordered pair within the corresponding group.
- The A/B mean uses the shared execution assignment.
- Missing thread columns follow the configured boundary; a missing feature for a real thread is a data error.
- A/B swap exchanges only the two intrinsic totals. The cross-group total must remain unchanged.

## Checks

Run before committing:

```bash
ruff check src tests
mypy src
pytest -v
```

Keep code, examples, commits, and documentation free of private endpoints, credentials, and internal document links.
