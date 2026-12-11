"""The benchmark script end to end, on the UR5e with the shipped configs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from movefree.bench import read_paths
from movefree.config import RobotConfig

# Six scenes of the development test set; the times of the first two are left out.
EVALUATION = {
    "method": "rrt_connect",
    "robot": "robots/ur5e.yaml",
    "scenes": "scenes/train.yaml",
    "collision": "collision/checker.yaml",
    "planner": "planners/rrt_connect.yaml",
    "postprocessing": "planners/postprocessing.yaml",
    "first_scene_seed": 800,
    "scene_count": 6,
    "planner_seed": 0,
    "warmup_queries": 2,
    "goal_tolerance": 1e-9,
    "trajectory_check_time_step": 0.00037,
}


def run_script(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "evaluate.py"), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def write_config(path: Path, **changes: object) -> Path:
    path.write_text(yaml.safe_dump(EVALUATION | changes), encoding="utf-8")
    return path


def test_benchmark_writes_a_run_with_judged_queries_and_metrics(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    config_file = write_config(tmp_path / "evaluation.yaml")
    runs_dir = tmp_path / "runs"

    done = run_script(
        repo_root, "--config", str(config_file), "--name", "evaluation", "--runs-dir", str(runs_dir)
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = runs_dir.iterdir()
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
        "metrics.json",
        "paths.npz",
        "queries.jsonl",
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["script"] == "evaluate.py"
    assert config["evaluation"]["scene_count"] == 6
    # The limit of every query is that of the planner config, and the configs that the
    # evaluation names are stored with their content.
    assert config["time_limit"] == config["planner"]["time_limit"] == 5.0
    # Started without a limit on the load of the machine.
    assert config["max_load"] is None
    assert config["collision"]["safety_margin"] == 0.01
    assert config["postprocessing"]["time_parametrization"]["discretization"] == "interpolation"
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    assert environment["cpu"] and environment["libraries"]["toppra"]
    # How many threads numerical libraries may use is stored, set or not.
    assert set(config["thread_environment"]) >= {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"}

    queries = [
        json.loads(line)
        for line in (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [query["scene_seed"] for query in queries] == [800, 801, 802, 803, 804, 805]
    assert [query["warmup"] for query in queries] == [True, True, False, False, False, False]
    for query in queries:
        assert query["method"] == "rrt_connect" and query["planner_seed"] == 0
        assert query["status"] == "success" and query["success"] is True
        assert query["path_valid"] is True and query["over_time_limit"] is False
        # Every scene is solved well within the limit: the clock cut nothing.
        assert query["clock_cut"] is False
        assert query["error"] is None
        # The planning time is the search and shortcut and prune; the post-processing and
        # the scene model have their own times and are not part of it.
        steps = dict(query["step_times"])
        assert list(steps) == ["search", "shortcut_and_prune"]
        assert query["planning_time"] == pytest.approx(sum(steps.values()))
        assert 0.0 < query["planning_time"] < 5.0
        assert query["scene_model_time"] > 0.0
        assert query["wall_time"] >= query["planning_time"] + query["spline_time"]
        # The path keeps the safety margin of the evaluation, 1 cm.
        assert query["path_min_clearance"] >= 0.01
        assert query["waypoints"] >= 3 and query["path_length"] > 0.0
        if query["postprocessing_status"] == "success":
            # The evaluation checks the motion itself: for collisions with the same
            # margin at samples of its spline, and against the limits of the UR5e at its
            # own samples in time, where it also measures the clearance for information.
            assert query["trajectory_valid"] is True
            assert query["trajectory_collision_free"] is True
            assert query["trajectory_within_limits"] is True
            assert query["trajectory_min_clearance"] >= 0.01
            assert isinstance(query["trajectory_free_in_time"], bool)
            assert query["trajectory_min_clearance_in_time"] > 0.0
            assert query["duration"] > 0.3
            assert query["spline_time"] > 0.0 and query["time_parametrization_time"] > 0.0
            assert query["velocity_usage"] <= 1.0 + 1e-9
            assert query["acceleration_usage"] <= 1.0 + 1e-9
        else:
            assert query["duration"] is None and query["trajectory_valid"] is None

    # The run stores the path and the timed trajectory of every query.
    stored = read_paths(run_dir / "paths.npz")
    assert sorted(stored) == [query["scene_seed"] for query in queries]
    for query in queries:
        kept = stored[query["scene_seed"]]
        if query["waypoints"] is None:
            assert kept.path is None
        else:
            assert len(kept.path) == query["waypoints"]
        if query["duration"] is None:
            assert kept.trajectory is None
        else:
            # The stored motion runs along the stored path, from its start to its goal.
            assert kept.trajectory.duration == query["duration"]
            ends = kept.trajectory.position(np.array([0.0, kept.trajectory.duration]))
            assert np.max(np.abs(ends - kept.path[[0, -1]])) <= 1e-9

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["queries"]["count"] == 6
    assert metrics["queries"]["success_rate"] == 1.0
    assert metrics["claimed_but_rejected"] == 0
    assert metrics["timed_queries"] == {"count": 4, "successes": 4}
    timed = [query["planning_time"] for query in queries[2:]]
    assert metrics["planning_time_s"]["mean"] == pytest.approx(sum(timed) / 4)
    assert metrics["step_time_s"]["search"]["median"] > 0.0
    assert metrics["step_time_s"]["shortcut_and_prune"]["median"] > 0.0
    assert metrics["postprocessing_time_s"]["median"] > 0.0
    assert metrics["scene_model_time_s"]["median"] > 0.0
    trajectories = metrics["trajectories"]
    assert trajectories["count"] == trajectories["valid"] >= 5
    assert trajectories["within_limits"] == trajectories["collision_free"] == trajectories["count"]
    assert metrics["trajectory_duration_s"]["median"] > 0.3
    assert metrics["queries"]["errors"] == 0 and metrics["queries"]["over_time_limit"] == 0
    # The load of the machine at the start and at the end of the run.
    for moment in ("start", "end"):
        load = metrics["load_average"][moment]
        assert set(load) == {"1_min", "5_min", "15_min"}
        assert all(value >= 0.0 for value in load.values())


def test_queries_that_find_no_path_are_failures(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    # One sample cannot solve a scene whose direct motion is blocked.
    planner = yaml.safe_load(
        (repo_root / "configs" / "planners" / "rrt_connect.yaml").read_text(encoding="utf-8")
    )
    planner["rrt_connect"]["max_iterations"] = 1
    planner_file = tmp_path / "planner.yaml"
    planner_file.write_text(yaml.safe_dump(planner), encoding="utf-8")
    config_file = write_config(
        tmp_path / "evaluation.yaml", planner=str(planner_file), scene_count=3, warmup_queries=0
    )

    done = run_script(
        repo_root,
        *("--config", str(config_file), "--name", "unsolved", "--runs-dir", str(tmp_path / "runs")),
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["queries"]["by_status"] == {"iteration_limit": 3}
    assert metrics["queries"]["successes"] == 0 and metrics["queries"]["success_rate"] == 0.0
    # Failures have a planning time, and nothing else to report.
    assert metrics["planning_time_s"]["mean"] > 0.0
    assert metrics["planning_time_solved_s"] is None
    assert metrics["trajectories"]["count"] == 0


def test_existing_run_is_not_overwritten_and_bad_input_writes_nothing(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    config_file = write_config(tmp_path / "evaluation.yaml", scene_count=1, warmup_queries=0)
    runs_dir = tmp_path / "runs"
    arguments = ("--config", str(config_file), "--runs-dir", str(runs_dir))

    malformed = run_script(repo_root, *arguments, "--name", "Evaluation")
    missing = run_script(
        repo_root,
        "--config",
        str(tmp_path / "none.yaml"),
        "--name",
        "x",
        "--runs-dir",
        str(runs_dir),
    )
    unknown = run_script(
        repo_root,
        *("--config", str(write_config(tmp_path / "other.yaml", method="prm"))),
        *("--name", "x", "--runs-dir", str(runs_dir)),
    )

    assert (malformed.returncode, missing.returncode, unknown.returncode) == (1, 1, 1)
    assert "run name must consist" in malformed.stderr
    assert "cannot read file" in missing.stderr
    assert "expected one of 'rrt_connect', 'il', 'il_hybrid'" in unknown.stderr
    assert not runs_dir.exists()

    first = run_script(repo_root, *arguments, "--name", "evaluation")
    assert first.returncode == 0, first.stderr
    (run_dir,) = runs_dir.iterdir()
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    again = run_script(repo_root, *arguments, "--name", "evaluation")
    if again.returncode == 1:
        # The same name within the same minute: refused, and nothing is touched.
        assert "already exists; runs are never overwritten" in again.stderr
        assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == before
    else:
        # A minute later the run gets a folder of its own.
        assert len(list(runs_dir.iterdir())) == 2
        assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == before


def test_setting_and_model_are_chosen_by_name_and_a_loaded_machine_starts_nothing(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    settings = [
        {"name": "rrt", "method": "rrt_connect", "planner": "planners/rrt_connect.yaml"},
        {"name": "il_n4", "method": "il", "planner": "planners/il.yaml", "candidates": 4},
        {
            "name": "rrt_p2",
            "method": "rrt_connect",
            "planner": "planners/rrt_connect.yaml",
            "planner_seed": 2,
        },
    ]
    models = [{"name": "s0", "training_run": "runs/no_such_run"}]
    # A planner seed other than 0, so that a setting without one keeps it visibly.
    config_file = write_config(
        tmp_path / "evaluation.yaml",
        scene_count=1,
        warmup_queries=0,
        planner_seed=5,
        settings=settings,
        models=models,
    )
    runs_dir = tmp_path / "runs"

    def evaluate(*arguments: str) -> subprocess.CompletedProcess:
        return run_script(
            repo_root, "--config", str(config_file), "--runs-dir", str(runs_dir), *arguments
        )

    # A load above the largest one allowed starts nothing and has an exit code of its own.
    loaded = evaluate("--name", "loaded", "--max-load", "-1")
    unknown_setting = evaluate("--name", "x", "--setting", "prm")
    unknown_model = evaluate("--name", "x", "--setting", "il_n4", "--model", "s9")
    model_of_rrt = evaluate("--name", "x", "--setting", "rrt", "--model", "s0")
    missing_run = evaluate("--name", "x", "--setting", "il_n4", "--model", "s0")
    no_model = evaluate("--name", "x", "--setting", "il_n4")

    assert loaded.returncode == 3
    assert "not started: the 1-minute load average" in loaded.stderr
    assert unknown_setting.returncode == unknown_model.returncode == 1
    assert "no planner setting 'prm'" in unknown_setting.stderr
    assert "no model 's9'" in unknown_model.stderr
    assert model_of_rrt.returncode == 1 and "a learned method only" in model_of_rrt.stderr
    assert missing_run.returncode == 1 and "not a finished run" in missing_run.stderr
    assert no_model.returncode == 1 and "il needs one, given by --model" in no_model.stderr
    assert not runs_dir.exists()

    # A setting replaces the method and the planner of the config, and the run says so.
    done = evaluate("--name", "rrt", "--setting", "rrt", "--max-load", "1000")

    assert done.returncode == 0, done.stderr
    (run_dir,) = runs_dir.iterdir()
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert (config["setting"], config["model"], config["method"]) == ("rrt", None, "rrt_connect")
    # A setting without a planner seed keeps that of the config.
    assert config["evaluation"]["planner_seed"] == 5
    (kept,) = (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(kept)["planner_seed"] == 5
    # The largest load at which the run was allowed to start is stored with it.
    assert config["max_load"] == 1000.0
    assert config["evaluation"]["settings"][1]["candidates"] == 4
    assert config["evaluation"]["method"] == "rrt_connect"
    # PyTorch plays no part in RRT-Connect.
    assert config["torch_threads"] is None
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["repairs"] is None

    # A setting with a planner seed of its own replaces the seed of the config.
    seeded = evaluate("--name", "seeded", "--setting", "rrt_p2")
    assert seeded.returncode == 0, seeded.stderr
    (seeded_dir,) = (path for path in runs_dir.iterdir() if path.name.endswith("_seeded"))
    stored = yaml.safe_load((seeded_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored["evaluation"]["planner_seed"] == 2
    (record,) = (seeded_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(record)["planner_seed"] == 2
