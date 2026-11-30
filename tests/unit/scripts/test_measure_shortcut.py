"""Tests of the pure part of scripts/measure_shortcut.py on hand-made measurements."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("measure_shortcut")


def query(search_time: float, raw: float, shortened: dict[int, tuple]) -> dict:
    return {
        "search_time": search_time,
        "raw_length_ratio": raw,
        "shortened": {
            str(count): {
                "length_ratio": ratio,
                "time": seconds,
                "waypoints": waypoints,
                "class_changed": changed,
            }
            for count, (ratio, seconds, waypoints, changed) in shortened.items()
        },
    }


QUERIES = [
    query(0.10, 1.5, {0: (1.2, 0.01, 4, False), 50: (1.05, 0.2, 3, True)}),
    query(0.20, 1.4, {0: (1.3, 0.03, 5, False), 50: (1.02, 0.4, 3, False)}),
    query(0.30, 2.0, {0: (1.1, 0.02, 3, False), 50: (1.01, 0.3, 2, False)}),
]


def test_table_has_a_row_per_number_of_iterations(script: ModuleType) -> None:
    metrics = script.summarize(QUERIES, [50, 0])

    assert metrics["queries"] == 3
    assert metrics["search_time_s"]["median"] == pytest.approx(0.2)
    assert metrics["raw_length_ratio"]["median"] == pytest.approx(1.5)
    fifty, zero = metrics["by_iterations"]
    assert (fifty["iterations"], zero["iterations"]) == (50, 0)
    assert zero["length_ratio"]["median"] == pytest.approx(1.2)
    assert zero["length_ratio"]["mean"] == pytest.approx(1.2)
    assert zero["time_s"]["median"] == pytest.approx(0.02)
    # The median time of the step as a multiple of the median search time.
    assert zero["time_over_search_time"] == pytest.approx(0.1)
    assert fifty["time_over_search_time"] == pytest.approx(1.5)
    assert fifty["length_ratio"]["median"] == pytest.approx(1.02)
    assert fifty["length_ratio"]["p95"] == pytest.approx(1.047)
    assert (zero["waypoints_median"], fifty["waypoints_median"]) == (4.0, 3.0)
    # One of three paths changed its class with 50 shortcuts, none without.
    assert zero["class_changed_fraction"] == 0.0
    assert fifty["class_changed_fraction"] == pytest.approx(1 / 3)
    json.dumps(metrics, allow_nan=False)


def test_table_without_queries_has_no_statistics(script: ModuleType) -> None:
    metrics = script.summarize([], [0, 50])

    assert metrics["queries"] == 0
    assert metrics["search_time_s"] is None
    assert [row["iterations"] for row in metrics["by_iterations"]] == [0, 50]
    assert all(row["length_ratio"] is None for row in metrics["by_iterations"])
    assert all(row["time_over_search_time"] is None for row in metrics["by_iterations"])
    json.dumps(metrics, allow_nan=False)


def measured_by(script: ModuleType, counts: list[int]) -> tuple[dict, list]:
    raw = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    asked = []

    def shorten(path: np.ndarray, count: int) -> np.ndarray:
        # More iterations cut more waypoints off the end of the path they are given.
        asked.append((path.tolist(), count))
        return path[: len(path) - count]

    def classify(path: np.ndarray) -> str:
        return "long" if len(path) == 4 else f"{len(path)} waypoints"

    return script.measure_counts(raw, counts, shorten, classify, straight=2.0), asked


def test_every_number_of_iterations_starts_from_the_raw_path(script: ModuleType) -> None:
    measured, asked = measured_by(script, [0, 1, 2])

    # Each number was given the raw path, not what the number before it returned.
    raw = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
    assert asked == [(raw, 0), (raw, 1), (raw, 2)]
    assert list(measured) == ["0", "1", "2"]
    assert [entry["waypoints"] for entry in measured.values()] == [4, 3, 2]
    # Lengths 6, 4 and 2 against the straight line of 2.
    assert [entry["length_ratio"] for entry in measured.values()] == [3.0, 2.0, 1.0]
    # The class of every result is compared with that of the raw path.
    assert [entry["class_changed"] for entry in measured.values()] == [False, True, True]
    assert all(entry["time"] >= 0.0 for entry in measured.values())


def test_order_of_the_numbers_does_not_change_what_is_measured(script: ModuleType) -> None:
    forward, _ = measured_by(script, [0, 1, 2])
    backward, _ = measured_by(script, [2, 1, 0])

    without_time = [
        {
            count: {name: value for name, value in entry.items() if name != "time"}
            for count, entry in measured.items()
        }
        for measured in (forward, backward)
    ]
    assert without_time[0] == without_time[1]
