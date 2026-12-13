"""Tests of scripts/evaluate.py, the command line of movefree.bench.evaluation_run; the
benchmark itself is run in tests/integration/test_evaluate.py."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from movefree.bench.evaluation_run import MachineLoadedError


@pytest.fixture(scope="module")
def evaluate(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("evaluate")


def test_a_loaded_machine_ends_with_its_own_exit_code(
    evaluate: ModuleType, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def loaded(*arguments: object, **options: object) -> None:
        raise MachineLoadedError("not started: the 1-minute load average 2.01 is above 2.00")

    monkeypatch.setattr(evaluate, "run_evaluation", loaded)
    config = repo_root / "configs" / "examples" / "benchmark.yaml"

    code = evaluate.main(["--config", str(config), "--name", "loaded", "--max-load", "2.0"])

    assert code == evaluate.EXIT_LOADED == 3


def test_the_command_passes_its_arguments_on(
    evaluate: ModuleType, repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        evaluate, "run_evaluation", lambda *arguments, **options: calls.append((arguments, options))
    )
    config = repo_root / "configs" / "examples" / "benchmark.yaml"

    code = evaluate.main(
        [
            *("--config", str(config), "--name", "run", "--runs-dir", str(tmp_path)),
            *("--setting", "il", "--model", "cvae", "--max-load", "2.5"),
        ]
    )

    assert code == 0
    ((evaluation, name), options) = calls[0]
    assert (evaluation.scene_count, name) == (20, "run")
    assert options == {
        "runs_dir": tmp_path,
        "root": repo_root,
        "setting": "il",
        "model": "cvae",
        "max_load": 2.5,
        "configs_dir": repo_root / "configs",
    }


def test_a_config_that_cannot_be_read_ends_with_exit_code_1(
    evaluate: ModuleType, tmp_path: Path
) -> None:
    code = evaluate.main(
        ["--config", str(tmp_path / "none.yaml"), "--name", "run", "--runs-dir", str(tmp_path)]
    )

    assert code == 1
