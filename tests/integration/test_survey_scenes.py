"""The scene survey script end to end, on the UR5e.

The surveys use the shipped configs, except that the scene generator does not
test goals for reachability: that test costs several seconds per scene, and
these tests are about the script.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from movefree.config import RobotConfig, SceneConfig, from_dict, load_config

# A survey long enough to be caught while it runs: about 10 s with two workers.
LONG_SURVEY = ("--name", "a", "--scene-count", "200", "--planner-seeds", "2", "--workers", "2")
STARTUP_TIMEOUT_S = 60.0
# An interrupted survey has to end within this time; it would otherwise run for seconds more.
STOP_TIMEOUT_S = 5.0
# "--scenes" with the scene config of the tests, filled in by the fixture below.
SCENES: list[str] = []


@pytest.fixture(scope="module", autouse=True)
def scenes_without_goal_test(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Writes the shipped in-distribution scene config without the reachability test."""
    shipped = repo_root / "configs" / "scenes" / "train.yaml"
    data = yaml.safe_load(shipped.read_text(encoding="utf-8"))
    assert data["reject_unreachable_goal"] is True
    data["reject_unreachable_goal"] = False
    path = tmp_path_factory.mktemp("configs") / "train_without_goal_test.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    SCENES[:] = ["--scenes", str(path)]


def run_script(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "survey_scenes.py"), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def start_script(repo_root: Path, *arguments: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(repo_root / "scripts" / "survey_scenes.py"), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_for_queries(runs_dir: Path, count: int, process: subprocess.Popen) -> Path:
    """Waits until a running survey has written some queries and returns its run folder."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        assert process.poll() is None, "the survey ended before it could be interrupted"
        logs = list(runs_dir.glob("*/queries.jsonl"))
        if logs and len(logs[0].read_bytes().splitlines()) >= count:
            return logs[0].parent
        time.sleep(0.02)
    raise AssertionError("the survey wrote no queries in time")


def worker_processes(process: subprocess.Popen) -> list[int]:
    listed = subprocess.run(
        ["pgrep", "-P", str(process.pid), "-f", "multiprocessing.spawn"],
        capture_output=True,
        text=True,
        check=False,
    )
    return [int(pid) for pid in listed.stdout.split()]


def outcomes(run_dir: Path) -> list[dict]:
    """The queries of a run in a fixed order, without their planning times."""
    lines = (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    queries = [json.loads(line) | {"planning_time": None} for line in lines]
    return sorted(queries, key=lambda query: (query["scene_seed"], query["planner_seed"]))


def test_survey_writes_a_complete_run(ur5e: RobotConfig, repo_root: Path, tmp_path: Path) -> None:
    completed = run_script(
        repo_root,
        *("--runs-dir", str(tmp_path)),
        *("--name", "survey_test", "--scene-count", "4", "--first-scene-seed", "3"),
        *("--planner-seeds", "2", "--workers", "2", "--obstacle-count", "2", "2"),
        *SCENES,
    )

    assert completed.returncode == 0, completed.stderr
    (run_dir,) = tmp_path.iterdir()
    assert run_dir.name.endswith("_survey_test")
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
        "metrics.json",
        "queries.jsonl",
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
    assert stored.reject_unreachable_goal is False

    queries = outcomes(run_dir)
    assert [(query["scene_seed"], query["planner_seed"]) for query in queries] == [
        (scene_seed, planner_seed) for scene_seed in (3, 4, 5, 6) for planner_seed in (0, 1)
    ]
    assert all(query["obstacle_count"] == 2 for query in queries)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["scenes"] == {"seeds": 4, "not_generated": 0, "by_obstacle_count": {"2": 4}}
    assert metrics["queries"]["count"] == 8
    solved = metrics["queries"]["by_status"].get("success", 0)
    assert solved >= 6
    # Two labels per solved path, one per obstacle.
    labels = metrics["passages"]["all_obstacles"]
    assert sum(label["count"] for label in labels.values()) == 2 * solved
    assert sum(metrics["classes"].values()) == solved


def test_interrupted_survey_is_resumed_from_its_run_folder(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    arguments = ("--name", "a", "--scene-count", "4", "--planner-seeds", "2", "--workers", "2")
    reference_dir, runs_dir = tmp_path / "reference", tmp_path / "runs"
    for directory in (reference_dir, runs_dir):
        completed = run_script(repo_root, "--runs-dir", str(directory), *arguments, *SCENES)
        assert completed.returncode == 0, completed.stderr
    (reference,) = reference_dir.iterdir()
    (run_dir,) = runs_dir.iterdir()

    # A finished run is not resumed.
    refused = run_script(repo_root, "--resume", str(run_dir))
    assert refused.returncode == 1
    assert "is finished" in refused.stderr

    # Make the run look as if it had been killed while it wrote its fourth query.
    (run_dir / "metrics.json").unlink()
    log = run_dir / "queries.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = "".join(lines[:3])
    log.write_text(kept + lines[3][:25], encoding="utf-8")

    resumed = run_script(repo_root, "--resume", str(run_dir), "--workers", "2")

    assert resumed.returncode == 0, resumed.stderr
    assert "3 of 8 queries are finished, planning 5" in resumed.stderr
    # The three finished queries were kept as they were, the others were planned again.
    assert log.read_text(encoding="utf-8").startswith(kept)
    assert outcomes(run_dir) == outcomes(reference)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    expected = json.loads((reference / "metrics.json").read_text(encoding="utf-8"))
    assert metrics | {"planning_time_s": None} == expected | {"planning_time_s": None}
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == (
        reference / "config.yaml"
    ).read_text(encoding="utf-8")


def test_ctrl_c_stops_a_running_survey_at_once_and_it_can_be_resumed(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    process = start_script(repo_root, "--runs-dir", str(tmp_path), *LONG_SURVEY, *SCENES)
    run_dir = wait_for_queries(tmp_path, 5, process)

    process.send_signal(signal.SIGINT)
    _, errors = process.communicate(timeout=STOP_TIMEOUT_S)

    assert process.returncode == 1
    assert f"interrupted; continue with: python scripts/survey_scenes.py --resume {run_dir}" in (
        errors
    )
    assert not (run_dir / "metrics.json").exists()
    before = (run_dir / "queries.jsonl").read_bytes()
    assert 5 <= len(before.splitlines()) < 400
    assert worker_processes(process) == []

    resumed = run_script(repo_root, "--resume", str(run_dir), "--workers", "2")

    assert resumed.returncode == 0, resumed.stderr
    # What was on disk is kept, and every query is there exactly once.
    assert (run_dir / "queries.jsonl").read_bytes().startswith(before)
    assert [(query["scene_seed"], query["planner_seed"]) for query in outcomes(run_dir)] == [
        (scene_seed, planner_seed) for scene_seed in range(200) for planner_seed in (0, 1)
    ]
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["queries"]["count"] == 400


def test_killed_worker_ends_the_survey_with_an_error(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    process = start_script(repo_root, "--runs-dir", str(tmp_path), *LONG_SURVEY, *SCENES)
    run_dir = wait_for_queries(tmp_path, 5, process)
    workers = worker_processes(process)
    assert len(workers) == 2

    subprocess.run(["kill", "-KILL", str(workers[0])], check=True)
    _, errors = process.communicate(timeout=STOP_TIMEOUT_S)

    assert process.returncode == 1
    assert "error: a worker died with exit code -9" in errors
    assert f"--resume {run_dir}" in errors
    assert not (run_dir / "metrics.json").exists()
    assert worker_processes(process) == []


def test_running_survey_cannot_be_resumed_by_a_second_process(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    process = start_script(repo_root, "--runs-dir", str(tmp_path), *LONG_SURVEY, *SCENES)
    try:
        run_dir = wait_for_queries(tmp_path, 5, process)

        second = run_script(repo_root, "--resume", str(run_dir))

        assert second.returncode == 1
        assert "is in use by another survey" in second.stderr
        assert process.poll() is None
    finally:
        process.send_signal(signal.SIGINT)
        process.communicate(timeout=STOP_TIMEOUT_S)
    # The first survey was not disturbed: its log is a valid log.
    lines = (run_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(
        {(json.loads(line)["scene_seed"], json.loads(line)["planner_seed"]) for line in lines}
    ) == len(lines)


def test_resumed_survey_takes_no_arguments_of_a_new_one(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    arguments = ("--name", "a", "--scene-count", "1", "--planner-seeds", "1", "--workers", "1")
    assert run_script(repo_root, "--runs-dir", str(tmp_path), *arguments, *SCENES).returncode == 0
    (run_dir,) = tmp_path.iterdir()
    (run_dir / "metrics.json").unlink()

    refused = run_script(
        repo_root, "--resume", str(run_dir), "--scene-count", "7", "--scenes", "x.yaml"
    )

    assert refused.returncode == 1
    assert "--scene-count, --scenes cannot be combined with --resume" in refused.stderr
    assert not (run_dir / "metrics.json").exists()


def test_run_started_from_other_code_is_not_resumed(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    arguments = ("--name", "a", "--scene-count", "1", "--planner-seeds", "1", "--workers", "1")
    assert run_script(repo_root, "--runs-dir", str(tmp_path), *arguments, *SCENES).returncode == 0
    (run_dir,) = tmp_path.iterdir()
    (run_dir / "metrics.json").unlink()
    commit_file = run_dir / "git_commit.txt"
    _, *state = commit_file.read_text(encoding="utf-8").splitlines(keepends=True)
    commit_file.write_text(f"{'0' * 40}\n" + "".join(state), encoding="utf-8")
    log_before = (run_dir / "queries.jsonl").read_bytes()

    refused = run_script(repo_root, "--resume", str(run_dir))

    assert refused.returncode == 1
    assert "a run must be finished by the code that started it" in refused.stderr
    assert (run_dir / "queries.jsonl").read_bytes() == log_before
    assert not (run_dir / "metrics.json").exists()


def test_survey_refuses_a_malformed_run_name(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    completed = run_script(
        repo_root,
        *("--runs-dir", str(tmp_path)),
        *("--name", "Bad Name", "--scene-count", "1", "--planner-seeds", "1"),
    )

    assert completed.returncode == 1
    assert "run name must consist of" in completed.stderr
    assert list(tmp_path.iterdir()) == []


def test_new_survey_needs_its_name_and_counts(repo_root: Path, tmp_path: Path) -> None:
    completed = run_script(repo_root, "--runs-dir", str(tmp_path), "--name", "a")

    assert completed.returncode == 1
    assert "a new run needs --name and --planner-seeds" in completed.stderr
    assert list(tmp_path.iterdir()) == []


def test_unsolved_scenes_of_a_survey_are_searched_again_with_another_limit(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path
) -> None:
    # OOD scenes without the reachability test of the generator: the goals of scenes 2
    # and 5 cannot be reached, so no limit solves them, and they stay to be searched again.
    configs = repo_root / "configs"
    scenes = yaml.safe_load((configs / "scenes" / "ood.yaml").read_text(encoding="utf-8"))
    scenes["reject_unreachable_goal"] = False
    (tmp_path / "scenes.yaml").write_text(yaml.safe_dump(scenes), encoding="utf-8")
    planner = yaml.safe_load(
        (configs / "planners" / "rrt_connect.yaml").read_text(encoding="utf-8")
    )
    planner["rrt_connect"]["max_iterations"] = 500
    (tmp_path / "planner.yaml").write_text(yaml.safe_dump(planner), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    first = run_script(
        repo_root,
        *("--runs-dir", str(runs_dir), "--name", "first", "--workers", "2"),
        *("--scenes", str(tmp_path / "scenes.yaml"), "--planner", str(tmp_path / "planner.yaml")),
        *("--scene-count", "6", "--planner-seeds", "2"),
    )
    assert first.returncode == 0, first.stderr
    (first_dir,) = runs_dir.iterdir()

    refused = run_script(
        repo_root,
        *("--runs-dir", str(runs_dir), "--name", "again", "--planner-seeds", "1"),
        *("--unsolved-scenes-of", str(first_dir), "--scene-count", "3"),
    )
    again = run_script(
        repo_root,
        *("--runs-dir", str(runs_dir), "--name", "again", "--planner-seeds", "1", "--workers", "2"),
        *("--unsolved-scenes-of", str(first_dir), "--max-iterations", "800"),
    )

    assert refused.returncode == 1
    assert "--scene-count cannot be combined with --unsolved-scenes-of" in refused.stderr
    assert again.returncode == 0, again.stderr
    (again_dir,) = (path for path in runs_dir.iterdir() if path.name.endswith("_again"))
    config = yaml.safe_load((again_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["scene_seeds"] == {"list": [2, 5], "unsolved_scenes_of": first_dir.name}
    assert config["planner_seeds"] == [0]
    assert config["planner"]["rrt_connect"]["max_iterations"] == 800
    # Everything else is the configuration of the first survey.
    earlier = yaml.safe_load((first_dir / "config.yaml").read_text(encoding="utf-8"))
    assert earlier["planner"]["rrt_connect"]["max_iterations"] == 500
    assert all(config[key] == earlier[key] for key in ("robot", "scenes", "collision"))
    queries = outcomes(again_dir)
    assert [(query["scene_seed"], query["planner_seed"]) for query in queries] == [(2, 0), (5, 0)]
    assert all(query["status"] == "iteration_limit" for query in queries)
    assert all(query["iterations"] == 800 for query in queries)

    # A follow-up survey is resumed like any other.
    (again_dir / "metrics.json").unlink()
    log = again_dir / "queries.jsonl"
    log.write_text(log.read_text(encoding="utf-8").splitlines(keepends=True)[0], encoding="utf-8")
    resumed = run_script(repo_root, "--resume", str(again_dir), "--workers", "1")
    assert resumed.returncode == 0, resumed.stderr
    assert "1 of 2 queries are finished, planning 1" in resumed.stderr
    assert outcomes(again_dir) == queries
