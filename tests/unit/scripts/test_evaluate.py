"""Tests of the load check of scripts/evaluate.py; the benchmark itself is run in
tests/integration/test_evaluate.py."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest


@pytest.mark.parametrize(("load", "started"), [(2.0, True), (2.01, False)])
def test_run_starts_at_a_load_up_to_the_largest_one_allowed(
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    load: float,
    started: bool,
) -> None:
    evaluate = load_script("evaluate")
    monkeypatch.setattr(
        evaluate, "load_average", lambda: {"1_min": load, "5_min": 0.0, "15_min": 0.0}
    )
    # A config that cannot be read: a run that starts ends there, with exit code 1.
    arguments = ["--config", str(tmp_path / "none.yaml"), "--name", "loaded"]
    arguments += ["--runs-dir", str(tmp_path / "runs"), "--max-load", "2.0"]

    code = evaluate.main(arguments)

    assert code == (1 if started else evaluate.EXIT_LOADED)
    assert evaluate.EXIT_LOADED == 3
    assert not (tmp_path / "runs").exists()
