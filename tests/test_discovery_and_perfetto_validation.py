from __future__ import annotations

import pytest

from exec_diff import discover_request_from_dir, export_perfetto_comparison


def _touch_pair(root, group: str, index: int, *, nsys: bool = True) -> None:
    (root / f"{group}_{index}_callwatch.json").write_text("{}")
    if nsys:
        (root / f"{group}_{index}_nsys.json").write_text("{}")


def test_directory_discovery_rejects_unequal_execution_counts(tmp_path) -> None:
    _touch_pair(tmp_path, "a", 0)
    _touch_pair(tmp_path, "a", 1)
    _touch_pair(tmp_path, "b", 0)
    with pytest.raises(ValueError, match="same number of complete executions"):
        discover_request_from_dir(tmp_path)


def test_directory_discovery_rejects_incomplete_pair(tmp_path) -> None:
    _touch_pair(tmp_path, "a", 0)
    _touch_pair(tmp_path, "a", 1, nsys=False)
    _touch_pair(tmp_path, "b", 0)
    _touch_pair(tmp_path, "b", 1)
    with pytest.raises(ValueError, match="incomplete callwatch/nsys"):
        discover_request_from_dir(tmp_path)


@pytest.mark.parametrize(
    "start,count",
    [(-1, 1), (0, 0), (0, -1), (1, None), (None, 1), (True, 1), (0, True)],
)
def test_perfetto_rejects_invalid_zoom_without_reading_traces(tmp_path, start, count) -> None:
    with pytest.raises(ValueError, match="zoom"):
        export_perfetto_comparison(
            tmp_path / "missing_a.jsonl",
            tmp_path / "missing_b.jsonl",
            tmp_path / "out.json.gz",
            zoom_start_idx=start,
            zoom_count=count,
        )
