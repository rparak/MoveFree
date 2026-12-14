"""Tests of scripts/compare_runs.py on hand-made evaluation runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml

from movefree.bench.report import VERDICT_FIELDS
from movefree.bench.stored import PathStore
from movefree.optim import PathSpline, Trajectory

COMMIT = "a" * 40
LATER_COMMIT = "b" * 40
PATH = np.array([[0.0, 0.0], [0.5, 0.25], [1.0, 2.0]])


def trajectory(knots: np.ndarray = PATH) -> Trajectory:
    """A timed trajectory of 2 s through the knots."""
    spline = PathSpline(parameters=np.linspace(0.0, 2.0, len(knots)), knots=knots)
    return Trajectory(spline, np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 0.0]))


def record(seed: int, **changes: object) -> dict:
    """A query record of a solved query, with every verdict of the judge."""
    verdicts = dict.fromkeys(VERDICT_FIELDS, True) | {"over_time_limit": False}
    return {"scene_seed": seed, **verdicts, "clock_cut": False} | changes


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("compare_runs")


def write_run(
    run_dir: Path,
    *,
    commit: str = COMMIT,
    records: list[dict] | None = None,
    paths: dict[int, np.ndarray | None] | None = None,
    config: dict | None = None,
    metrics: object = None,
) -> Path:
    """A hand-made finished run of evaluate.py with two solved queries, 0 and 1."""
    run_dir.mkdir(parents=True)
    resolved = {"script": "evaluate.py", "method": "il", "setting": "il_n16", "model": "s0"}
    resolved |= {"max_load": 1.5} | (config or {})
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(f"{commit}\nwork tree clean\n", encoding="utf-8")
    if metrics is None:
        metrics = {
            "planning_time_s": {"median": 0.015},
            "load_average": {"start": {"1_min": 1.2}, "end": {"1_min": 0.9}},
        }
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    records = records if records is not None else [record(0), record(1)]
    (run_dir / "queries.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in records), encoding="utf-8"
    )
    store = PathStore(dof=2)
    for seed, path in (paths if paths is not None else {0: PATH, 1: PATH}).items():
        timed = None if path is None else trajectory(path)
        store.add(seed, SimpleNamespace(path=path, trajectory=timed))
    store.write(run_dir / "paths.npz")
    return run_dir


def test_check_of_a_repeat_from_a_later_commit_writes_its_run(
    script: ModuleType, tmp_path: Path
) -> None:
    stored = write_run(tmp_path / "runs" / "2026-01-01_0000_stored")
    repeat = write_run(
        tmp_path / "runs" / "2026-02-01_0000_repeat", commit=LATER_COMMIT, config={"max_load": 2.0}
    )
    checks = tmp_path / "checks"

    assert (
        script.main(
            ["--name", "check", "--runs-dir", str(checks), "--pair", str(stored), str(repeat)]
        )
        == 0
    )

    (run_dir,) = checks.iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    (pair,) = metrics["pairs"]
    assert metrics["passed"] is True
    assert (pair["method"], pair["setting"], pair["model"]) == ("il", "il_n16", "s0")
    assert pair["stored"]["git_commit"] == COMMIT and pair["repeat"]["git_commit"] == LATER_COMMIT
    assert pair["repeat"]["planning_time_median_s"] == 0.015
    assert pair["repeat"]["load_1_min"] == {"start": 1.2, "end": 0.9}
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["pairs"] == [{"stored": stored.name, "repeat": repeat.name}]


def test_repeat_with_another_path_fails_the_check(script: ModuleType, tmp_path: Path) -> None:
    stored = write_run(tmp_path / "stored")
    repeat = write_run(tmp_path / "repeat", paths={0: PATH, 1: np.nextafter(PATH, 3.0)})
    checks = tmp_path / "checks"

    assert (
        script.main(
            ["--name", "check", "--runs-dir", str(checks), "--pair", str(stored), str(repeat)]
        )
        == 1
    )

    (run_dir,) = checks.iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["passed"] is False
    assert metrics["pairs"][0]["paths_differ_without_a_cut"] == [1]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"config": {"setting": "il_n8"}}, "their configs differ in setting"),
        ({"config": {"script": "train.py"}}, "is not a run of evaluate.py"),
        ({"metrics": [1, 2]}, "metrics.json is not an object"),
        ({"records": [record(0), [1]]}, "is no query with a scene seed"),
        ({"records": [record(0), {"scene_seed": "1"}]}, "is no query with a scene seed"),
        (
            {"records": [record(0), record(2)], "paths": {0: PATH, 2: PATH}},
            "must ask the same queries",
        ),
        (
            {"records": [record(0), {"scene_seed": 1}]},
            "a record of a reproduction run has no",
        ),
    ],
)
def test_runs_that_measured_other_things_are_refused_and_no_run_is_written(
    script: ModuleType,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    change: dict,
    message: str,
) -> None:
    stored = write_run(tmp_path / "stored")
    repeat = write_run(tmp_path / "repeat", **change)
    checks = tmp_path / "checks"

    assert (
        script.main(
            ["--name", "check", "--runs-dir", str(checks), "--pair", str(stored), str(repeat)]
        )
        == 1
    )

    assert message in caplog.text
    assert not checks.exists()


def test_query_cut_by_the_clock_is_exempt_from_the_paths_but_not_from_the_verdicts(
    script: ModuleType, tmp_path: Path
) -> None:
    moved = np.nextafter(PATH, 3.0)
    stored = write_run(tmp_path / "stored")
    cut = write_run(
        tmp_path / "cut", records=[record(0), record(1, clock_cut=True)], paths={0: PATH, 1: moved}
    )
    judged_otherwise = write_run(
        tmp_path / "judged_otherwise",
        records=[record(0), record(1, clock_cut=True, success=False)],
        paths={0: PATH, 1: None},
    )

    def check(repeat: Path) -> dict:
        checks = tmp_path / f"checks_{repeat.name}"
        arguments = ["--name", "check", "--runs-dir", str(checks)]
        script.main([*arguments, "--pair", str(stored), str(repeat)])
        (run_dir,) = checks.iterdir()
        (pair,) = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["pairs"]
        return pair

    exempt = check(cut)
    assert exempt["clock_cut"] == [1] and exempt["paths_differ_without_a_cut"] == []
    assert exempt["passed"] is True
    failed = check(judged_otherwise)
    assert failed["verdicts_differ"] == [1] and failed["passed"] is False
