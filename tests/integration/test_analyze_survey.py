"""The survey analysis script end to end, on the UR5e with OOD scenes."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from movefree.config import RobotConfig

# The first OOD scenes are solved within 525 samples.
MAX_ITERATIONS = 1000
# The box of a scene lies within the reach of the tool, 0.85 m, of the base axis.
EDGES = ("0.0", "0.45", "0.9")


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
    runs_dir = tmp_path / "runs"
    surveyed = run(
        repo_root,
        "survey_scenes.py",
        *("--runs-dir", str(runs_dir), "--name", "survey", "--workers", "2"),
        *("--scenes", str(repo_root / "configs" / "scenes" / "ood.yaml")),
        *("--planner", str(planner_file), "--scene-count", "6", "--planner-seeds", "2"),
    )
    assert surveyed.returncode == 0, surveyed.stderr
    (survey_dir,) = runs_dir.iterdir()

    analyzed = run(
        repo_root,
        "analyze_survey.py",
        *("--runs-dir", str(runs_dir), "--run", str(survey_dir), "--name", "analysis"),
        *("--distance-edges", *EDGES, "--reachability", "all", "--workers", "2"),
        *("--size-bins", "4"),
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
    assert config["size_bins"] == 4
    assert config["survey"]["robot"]["reachability"] == {"joint_count": 2, "max_cell_size": 0.0175}

    survey_queries = [
        json.loads(line)
        for line in (survey_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rejections = {query["scene_seed"]: query["rejections"] for query in survey_queries}
    scenes = json.loads((run_dir / "scene_facts.json").read_text(encoding="utf-8"))
    assert [scene["scene_seed"] for scene in scenes] == [0, 1, 2, 3, 4, 5]
    for scene in scenes:
        assert 0.0 <= scene["nearest_obstacle_distance"] <= 0.9
        # Start and goal of a generated scene keep the safety margin of 1 cm.
        assert scene["start_obstacle_clearance"] >= 0.01 - 1e-9
        assert scene["goal_obstacle_clearance"] >= 0.01 - 1e-9
        # The scene of the analysis is the scene of the survey, rejections included.
        assert scene["rejections"] == rejections[scene["scene_seed"]]
        # The generator has replaced goals that are proven unreachable.
        assert scene["prefix_connected"] is True
        assert scene["prefix_measured_cells"] < scene["prefix_cells"] / 20

        # The box and its place on the motion, from the OOD ranges.
        thickness, width, height = scene["obstacle_size"]
        assert 0.10 <= thickness <= 0.20 and 0.50 <= width <= 0.70 and 0.50 <= height <= 0.70
        assert 0.2 <= scene["path_fraction"] <= 0.8
        assert math.pi / 6 - 1e-9 <= abs(scene["relative_yaw"]) <= math.pi / 3 + 1e-9
        assert all(abs(offset) <= 0.5 for offset in scene["center_offset"])

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    sizes = metrics["box_sizes"]
    assert sizes["width"]["configured"] == [{"min": 0.5, "max": 0.7}]
    assert sizes["width"]["configured_mean"] == pytest.approx(0.6)
    for extent, index in (("thickness", 0), ("width", 1), ("height", 2)):
        kept = [scene["obstacle_size"][index] for scene in scenes]
        assert sizes[extent]["mean"] == pytest.approx(sum(kept) / 6)
        assert sum(sizes[extent]["histogram"]["counts"]) == 6
        assert len(sizes[extent]["histogram"]["counts"]) == 4
    # Scene 3 is solved by no seed (nor with 20,000 samples); its first joints can reach
    # the goal past the box, so nothing proves it unsolvable. The others are solved.
    (unsolved,) = metrics["scenes_solved_by_no_seed"]
    assert unsolved["scene_seed"] == 3
    assert unsolved["prefix_connected"] is True
    near, far = metrics["by_distance"]["bins"]
    assert near["scenes"]["seeds"] + far["scenes"]["seeds"] == 6
    assert metrics["by_distance"]["outside_bins"]["scenes"]["seeds"] == 0
    table = metrics["feasibility"]
    assert sum(row["connected"] for row in table.values()) == 6
    assert sum(row["not_connected"] + row["not_tested"] for row in table.values()) == 0
    assert table["every_seed"]["connected"] == 5
    assert table["no_seed"]["connected"] == 1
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
