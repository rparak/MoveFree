"""The scene survey script end to end, on the UR5e with the shipped configs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from movefree.config import RobotConfig, SceneConfig, from_dict, load_config


def run_script(repo_root: Path, runs_dir: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "survey_scenes.py"),
            "--runs-dir",
            str(runs_dir),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_survey_writes_a_complete_run(ur5e: RobotConfig, repo_root: Path, tmp_path: Path) -> None:
    completed = run_script(
        repo_root,
        tmp_path,
        *("--name", "survey_test", "--scene-count", "4", "--first-scene-seed", "3"),
        *("--planner-seeds", "2", "--workers", "2", "--obstacle-count", "2", "2"),
    )

    assert completed.returncode == 0, completed.stderr
    (run_dir,) = tmp_path.iterdir()
    assert run_dir.name.endswith("_survey_test")
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
        "metrics.json",
        "scenes.json",
    ]

    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["scene_seeds"] == {"first": 3, "count": 4}
    assert config["planner_seeds"] == [0, 1]
    assert config["time_limit_applied"] is False
    assert from_dict(RobotConfig, config["robot"]) == ur5e
    # The stored scene config is the shipped one with the obstacle count that was asked for.
    shipped = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)
    stored = from_dict(SceneConfig, config["scenes"])
    assert (stored.obstacle_count.min, stored.obstacle_count.max) == (2, 2)
    assert stored.obstacle == shipped.obstacle

    scenes = json.loads((run_dir / "scenes.json").read_text(encoding="utf-8"))
    assert [scene["scene_seed"] for scene in scenes] == [3, 4, 5, 6]
    assert all(scene["obstacle_count"] == 2 for scene in scenes)
    assert all(len(scene["queries"]) == 2 for scene in scenes)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["scenes"] == {"seeds": 4, "not_generated": 0, "by_obstacle_count": {"2": 4}}
    assert metrics["queries"]["count"] == 8
    solved = metrics["queries"]["by_status"].get("success", 0)
    assert solved >= 6
    # Two labels per solved path, one per obstacle.
    labels = metrics["passages"]["all_obstacles"]
    assert sum(label["count"] for label in labels.values()) == 2 * solved
    assert sum(metrics["classes"].values()) == solved


def test_survey_refuses_a_malformed_run_name(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    completed = run_script(
        repo_root, tmp_path, "--name", "Bad Name", "--scene-count", "1", "--planner-seeds", "1"
    )

    assert completed.returncode == 1
    assert "run name must consist of" in completed.stderr
    assert list(tmp_path.iterdir()) == []
