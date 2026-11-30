"""Tests of the run folders."""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from movefree.bench.runs import RunError, create_run, environment, git_commit, write_json

NOW = datetime.datetime(2026, 11, 30, 9, 5, 59)


def git(repo: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    return subprocess.run(
        ["git", "-C", str(repo), *identity, *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A git repository with one commit and nothing else."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "--quiet")
    (repo / "file.txt").write_text("content\n", encoding="utf-8")
    git(repo, "add", "file.txt")
    git(repo, "commit", "--quiet", "-m", "first")
    return repo


CONFIG = {"scene_seeds": {"first": 0, "count": 3}, "planner": {"time_limit": 5.0}}


def test_run_folder_is_named_by_minute_and_name(repository: Path, tmp_path: Path) -> None:
    run_dir = create_run(tmp_path / "runs", "survey_train", NOW, CONFIG, repository)

    assert run_dir == tmp_path / "runs" / "2026-11-30_0905_survey_train"
    assert run_dir.is_dir()


def test_run_holds_config_commit_and_environment(repository: Path, tmp_path: Path) -> None:
    run_dir = create_run(tmp_path / "runs", "test", NOW, CONFIG, repository)

    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
    ]
    assert yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) == CONFIG
    # Key order is kept, so the file reads like the configuration.
    assert (run_dir / "config.yaml").read_text(encoding="utf-8").startswith("scene_seeds:")
    head = git(repository, "rev-parse", "HEAD")
    assert (run_dir / "git_commit.txt").read_text(encoding="utf-8") == f"{head}\nwork tree clean\n"
    stored = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    assert stored == environment()


def test_run_marks_a_modified_work_tree(repository: Path, tmp_path: Path) -> None:
    (repository / "file.txt").write_text("changed\n", encoding="utf-8")

    run_dir = create_run(tmp_path / "runs", "test", NOW, {}, repository)

    lines = (run_dir / "git_commit.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [git(repository, "rev-parse", "HEAD"), "work tree differs from the commit"]


def test_existing_run_is_never_reused(repository: Path, tmp_path: Path) -> None:
    run_dir = create_run(tmp_path, "survey", NOW, {"a": 1}, repository)
    (run_dir / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RunError, match="already exists; runs are never overwritten"):
        create_run(tmp_path, "survey", NOW, {"a": 2}, repository)
    assert (run_dir / "metrics.json").read_text(encoding="utf-8") == "{}"
    assert yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) == {"a": 1}


@pytest.mark.parametrize("name", ["", "Survey", "a b", "../x", "a/b", "_a", "a__b", "a-"])
def test_malformed_run_name_is_rejected(repository: Path, tmp_path: Path, name: str) -> None:
    runs_dir = tmp_path / "runs"

    with pytest.raises(RunError, match="run name must consist of"):
        create_run(runs_dir, name, NOW, CONFIG, repository)
    assert not runs_dir.exists()


def test_run_outside_a_repository_leaves_nothing_behind(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"

    with pytest.raises(RunError, match="git rev-parse HEAD failed"):
        create_run(runs_dir, "test", NOW, CONFIG, tmp_path)
    assert not runs_dir.exists()


def test_git_commit_of_a_clean_and_of_a_modified_work_tree(repository: Path) -> None:
    head = git(repository, "rev-parse", "HEAD")

    assert git_commit(repository) == (head, False)

    (repository / "file.txt").write_text("changed\n", encoding="utf-8")
    assert git_commit(repository) == (head, True)

    git(repository, "checkout", "--quiet", "file.txt")
    (repository / "new.txt").write_text("untracked\n", encoding="utf-8")
    assert git_commit(repository) == (head, True)


def test_git_commit_outside_a_repository_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="git rev-parse HEAD failed"):
        git_commit(tmp_path)


def test_environment_names_machine_and_libraries() -> None:
    described = environment()

    assert set(described) == {
        "os",
        "machine",
        "cpu",
        "cpu_count",
        "ram_gib",
        "gpu",
        "python",
        "libraries",
    }
    assert described["cpu"] and described["cpu_count"] >= 1 and described["ram_gib"] > 0
    assert described["python"].count(".") == 2
    assert set(described["libraries"]) == {
        "movefree",
        "mujoco",
        "numpy",
        "scipy",
        "toppra",
        "torch",
        "PyYAML",
    }
    # All of them are dependencies of the project.
    assert all(described["libraries"].values())
    json.dumps(described, allow_nan=False)


def test_json_is_written_once_and_refuses_numbers_json_cannot_hold(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"

    write_json(path, {"success_rate": 0.5, "labels": ["left", "over"]})

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "success_rate": 0.5,
        "labels": ["left", "over"],
    }
    with pytest.raises(FileExistsError):
        write_json(path, {})
    with pytest.raises(ValueError, match="Out of range float values"):
        write_json(tmp_path / "other.json", {"mean": float("nan")})
