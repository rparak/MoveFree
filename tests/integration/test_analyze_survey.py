"""The survey analysis script end to end, on the UR5e with OOD scenes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from movefree.config import RobotConfig

# With the shipped limit an unsolved query takes several seconds; the first six OOD scenes
# are solved within 300 samples or not at all.
MAX_ITERATIONS = 1000
# Near and far range of the OOD scenes.
EDGES = ("0.25", "0.35", "0.60", "0.70")


def run(repo_root: Path, script: str, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / script), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def test_analysis_of_an_ood_survey(ur5e: RobotConfig, repo_root: Path, tmp_path: Path) -> None:
    planner = yaml.safe_load(
        (repo_root / "configs" / "planners" / "rrt_connect.yaml").read_text(encoding="utf-8")
    )
    planner["rrt_connect"]["max_iterations"] = MAX_ITERATIONS
    planner_file = tmp_path / "planner.yaml"
    planner_file.write_text(yaml.safe_dump(planner), encoding="utf-8")
    # Scenes as they are without the reachability test of the generator, so that the
    # survey holds goals that cannot be reached; and a coarser search, which is faster.
    scenes = yaml.safe_load(
        (repo_root / "configs" / "scenes" / "ood.yaml").read_text(encoding="utf-8")
    )
    scenes["reject_unreachable_goal"] = False
    scenes_file = tmp_path / "scenes.yaml"
    scenes_file.write_text(yaml.safe_dump(scenes), encoding="utf-8")
    robot = yaml.safe_load(
        (repo_root / "configs" / "robots" / "ur5e.yaml").read_text(encoding="utf-8")
    )
    robot["reachability"]["max_cell_size"] = 0.035
    robot_file = tmp_path / "robot.yaml"
    robot_file.write_text(yaml.safe_dump(robot), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    surveyed = run(
        repo_root,
        "survey_scenes.py",
        *("--runs-dir", str(runs_dir), "--name", "survey", "--workers", "2"),
        *("--scenes", str(scenes_file), "--robot", str(robot_file)),
        *("--planner", str(planner_file), "--scene-count", "6", "--planner-seeds", "2"),
    )
    assert surveyed.returncode == 0, surveyed.stderr
    (survey_dir,) = runs_dir.iterdir()

    analyzed = run(
        repo_root,
        "analyze_survey.py",
        *("--runs-dir", str(runs_dir), "--run", str(survey_dir), "--name", "analysis"),
        *("--distance-edges", *EDGES, "--reachability", "all", "--workers", "2"),
    )

    assert analyzed.returncode == 0, analyzed.stderr
    (run_dir,) = (path for path in runs_dir.iterdir() if path.name.endswith("_analysis"))
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
        "metrics.json",
        "scene_facts.json",
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["survey_run"] == survey_dir.name
    assert config["survey"]["scene_seeds"] == {"first": 0, "count": 6}
    assert config["reachability"] == "all"
    assert config["survey"]["robot"]["reachability"] == {"joint_count": 2, "max_cell_size": 0.035}

    scenes = json.loads((run_dir / "scene_facts.json").read_text(encoding="utf-8"))
    assert [scene["scene_seed"] for scene in scenes] == [0, 1, 2, 3, 4, 5]
    for scene in scenes:
        distance = scene["nearest_obstacle_distance"]
        assert 0.25 <= distance <= 0.35 or 0.60 <= distance <= 0.70
        # Start and goal of a generated scene keep the safety margin of 1 cm.
        assert scene["start_obstacle_clearance"] >= 0.01 - 1e-9
        assert scene["goal_obstacle_clearance"] >= 0.01 - 1e-9
        assert scene["rejections"]["pairs_unreachable_goal"] == 0

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    near, gap, far = metrics["by_distance"]["bins"]
    assert near["scenes"]["seeds"] + far["scenes"]["seeds"] == 6
    assert gap["scenes"]["seeds"] == 0
    assert metrics["by_distance"]["outside_bins"]["scenes"]["seeds"] == 0
    # No scene that the planner solved may be called unreachable.
    table = metrics["feasibility"]
    assert table["every_seed"]["not_connected"] == table["some_seed"]["not_connected"] == 0
    assert sum(row["not_connected"] + row["connected"] for row in table.values()) == 6
    # Scenes 2 and 5 have a large plate 0.25 m from the base: the base and the upper arm
    # cannot get past it to the goal angles, and the planner does not solve them. With the
    # base joint a full turn further the same pose lies on the side of the start.
    unreachable = [scene["scene_seed"] for scene in scenes if not scene["prefix_connected"]]
    assert unreachable == [2, 5]
    assert table["no_seed"] == {
        "not_connected": 2,
        "not_connected_but_by_full_turns": 2,
        "connected": 0,
        "not_tested": 0,
    }
    assert metrics["smallest_start_goal_obstacle_clearance"]["all_scenes"] >= 0.01 - 1e-9


def test_unfinished_survey_is_not_analyzed(repo_root: Path, tmp_path: Path) -> None:
    survey_dir = tmp_path / "2026-01-01_0000_survey"
    survey_dir.mkdir()
    (survey_dir / "config.yaml").write_text("script: survey_scenes.py\n", encoding="utf-8")

    analyzed = run(
        repo_root,
        "analyze_survey.py",
        *("--runs-dir", str(tmp_path), "--run", str(survey_dir), "--name", "analysis"),
        *("--distance-edges", *EDGES, "--reachability", "none"),
    )

    assert analyzed.returncode == 1
    assert "is not a finished run: metrics.json is missing" in analyzed.stderr
    assert [path.name for path in tmp_path.iterdir()] == [survey_dir.name]
