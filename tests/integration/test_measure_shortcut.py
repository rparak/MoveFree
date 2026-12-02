"""The shortcut measurement script end to end, on the UR5e with the shipped configs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from movefree.config import RobotConfig


def run_script(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "measure_shortcut.py"), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def test_measurement_is_written_to_a_run(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    done = run_script(
        repo_root,
        *("--runs-dir", str(tmp_path), "--name", "shortcut", "--scene-count", "4"),
        *("--planner-seeds", "2", "--iterations", "0", "40"),
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = tmp_path.iterdir()
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
        "measurements.json",
        "metrics.json",
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["script"] == "measure_shortcut.py"
    assert config["iterations"] == [0, 40]
    assert config["scene_seeds"] == {"first": 0, "count": 4}

    queries = json.loads((run_dir / "measurements.json").read_text(encoding="utf-8"))
    assert [(query["scene_seed"], query["planner_seed"]) for query in queries] == [
        (seed, planner_seed) for seed in range(4) for planner_seed in (0, 1)
    ]
    for query in queries:
        pruned, shortened = query["shortened"]["0"], query["shortened"]["40"]
        # The box is on the direct motion: no path is as short as the straight line, and
        # shortcuts never make a pruned path longer.
        assert 1.0 < shortened["length_ratio"] <= pruned["length_ratio"] + 1e-12
        assert pruned["length_ratio"] <= query["raw_length_ratio"] + 1e-12
        assert shortened["waypoints"] >= 3
        assert query["search_time"] > 0.0 and shortened["time"] > 0.0
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["queries"] == 8 and metrics["unsolved_queries"] == 0
    assert metrics["seeds_without_scene"] == 0
    without, with_shortcuts = metrics["by_iterations"]
    assert with_shortcuts["length_ratio"]["median"] <= without["length_ratio"]["median"]
    assert with_shortcuts["time_s"]["median"] > without["time_s"]["median"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--scene-count", "0", "--iterations", "0"), "counts must be at least 1"),
        (("--scene-count", "2", "--iterations", "10", "10"), "must be different numbers"),
        (("--scene-count", "2", "--iterations", "-5"), "must be different numbers"),
    ],
)
def test_arguments_that_do_not_fit_are_refused_before_a_run_exists(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path, arguments: tuple[str, ...], message: str
) -> None:
    done = run_script(
        repo_root,
        "--runs-dir",
        str(tmp_path / "runs"),
        "--name",
        "shortcut",
        *arguments,
        "--planner-seeds",
        "1",
    )

    assert done.returncode == 1
    assert message in done.stderr
    assert not (tmp_path / "runs").exists()
