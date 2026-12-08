"""Tests of the run folders."""

from __future__ import annotations

import datetime
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from movefree.bench.runs import (
    GitState,
    RunError,
    create_run,
    environment,
    git_state,
    load_average,
    runs_named,
    stored_git_state,
    write_json,
)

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
    assert lines[:2] == [git(repository, "rev-parse", "HEAD"), "work tree differs from the commit"]
    assert lines[2] == f"digest of the differences: {git_state(repository).digest}"
    assert len(lines) == 3


def test_state_of_a_run_is_read_back_as_git_reported_it(repository: Path, tmp_path: Path) -> None:
    clean = create_run(tmp_path / "runs", "clean", NOW, {}, repository)
    (repository / "file.txt").write_text("changed\n", encoding="utf-8")
    modified = create_run(tmp_path / "runs", "modified", NOW, {}, repository)
    head = git(repository, "rev-parse", "HEAD")

    assert stored_git_state(clean) == GitState(commit=head, modified=False, digest=None)
    assert stored_git_state(modified) == git_state(repository)
    assert stored_git_state(modified).modified


def test_run_made_before_digests_were_stored_has_none(tmp_path: Path) -> None:
    (tmp_path / "git_commit.txt").write_text(
        "abc\nwork tree differs from the commit\n", encoding="utf-8"
    )

    assert stored_git_state(tmp_path) == GitState(commit="abc", modified=True, digest=None)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "abc\n",
        "abc\nsomething else\n",
        "abc\nwork tree clean\nextra\n",
        "abc\nwork tree clean\ndigest of the differences: 12\n",
        "abc\nwork tree differs from the commit\ndigest of the differences: 12\nmore\n",
    ],
)
def test_unreadable_commit_of_a_run_is_an_error(tmp_path: Path, content: str | None) -> None:
    if content is not None:
        (tmp_path / "git_commit.txt").write_text(content, encoding="utf-8")

    with pytest.raises(RunError, match="git commit of the run|not the commit file of a run"):
        stored_git_state(tmp_path)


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


def test_git_state_of_a_clean_and_of_a_modified_work_tree(repository: Path) -> None:
    head = git(repository, "rev-parse", "HEAD")

    assert git_state(repository) == GitState(commit=head, modified=False, digest=None)

    (repository / "file.txt").write_text("changed\n", encoding="utf-8")
    changed = git_state(repository)
    assert (changed.commit, changed.modified) == (head, True)
    assert len(changed.digest) == 64

    git(repository, "checkout", "--quiet", "file.txt")
    (repository / "new.txt").write_text("untracked\n", encoding="utf-8")
    untracked = git_state(repository)
    assert (untracked.commit, untracked.modified) == (head, True)
    assert untracked.digest != changed.digest


def test_digest_tells_two_modified_work_trees_apart(repository: Path) -> None:
    digests = []
    for content in ("one\n", "two\n", "one\n"):
        (repository / "file.txt").write_text(content, encoding="utf-8")
        digests.append(git_state(repository).digest)
    (repository / "new.txt").write_text("a\n", encoding="utf-8")
    digests.append(git_state(repository).digest)
    (repository / "new.txt").write_text("b\n", encoding="utf-8")
    digests.append(git_state(repository).digest)

    # The same changes give the same digest; other content of a tracked or of an
    # untracked file gives another one.
    assert digests[0] == digests[2]
    assert len(set(digests)) == 4


def test_untracked_links_and_nested_repositories_do_not_break_the_digest(
    repository: Path, tmp_path: Path
) -> None:
    (repository / "broken").symlink_to(repository / "missing")
    first = git_state(repository).digest
    (repository / "broken").unlink()
    (repository / "broken").symlink_to(repository / "elsewhere")
    second = git_state(repository).digest
    (repository / "to_directory").symlink_to(tmp_path)
    nested = repository / "nested"
    nested.mkdir()
    git(nested, "init", "--quiet")
    (nested / "file.txt").write_text("x\n", encoding="utf-8")
    git(nested, "add", "file.txt")
    git(nested, "commit", "--quiet", "-m", "nested")
    third = git_state(repository).digest

    # Another target of a link and a new entry both change the digest.
    assert len({first, second, third}) == 3


def test_git_state_outside_a_repository_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="git rev-parse HEAD failed"):
        git_state(tmp_path)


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


def test_runs_are_found_by_their_exact_name_whatever_their_time_stamp(tmp_path: Path) -> None:
    for folder in (
        "2026-12-03_1000_grid",
        "2026-12-02_0900_grid",
        "2026-12-03_1000_analysis_grid",
        "2026-12-03_1000_grid_beta0p1",
        "grid",
        "20261203_grid",
    ):
        (tmp_path / folder).mkdir()
    (tmp_path / "2026-12-03_1100_grid").write_text("a file, not a run", encoding="utf-8")

    # Only the folders with a time stamp and exactly this name, the oldest first.
    assert [path.name for path in runs_named(tmp_path, "grid")] == [
        "2026-12-02_0900_grid",
        "2026-12-03_1000_grid",
    ]
    assert [path.name for path in runs_named(tmp_path, "analysis_grid")] == [
        "2026-12-03_1000_analysis_grid"
    ]
    assert runs_named(tmp_path, "other") == []
    assert runs_named(tmp_path / "missing", "grid") == []


def test_load_average_names_the_three_spans_of_the_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert all(value >= 0.0 for value in load_average().values())
    monkeypatch.setattr(os, "getloadavg", lambda: (1.0, 2.0, 3.0))

    assert load_average() == {"1_min": 1.0, "5_min": 2.0, "15_min": 3.0}
