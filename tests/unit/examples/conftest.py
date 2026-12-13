"""Fixtures of the tests of examples/: the example scripts and one small trained model."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from movefree.config import RobotConfig


@pytest.fixture(scope="session")
def load_example(repo_root: Path) -> Callable[[str], ModuleType]:
    """Returns a function that imports a file from ``examples/`` as a module."""
    loaded: dict[str, ModuleType] = {}

    def _load(name: str) -> ModuleType:
        if name not in loaded:
            module_name = f"movefree_examples.{name}"
            spec = importlib.util.spec_from_file_location(
                module_name, repo_root / "examples" / f"{name}.py"
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            # Dataclasses resolve their annotations through sys.modules.
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        return loaded[name]

    return _load


@pytest.fixture(scope="session")
def example_run(
    ur5e: RobotConfig,
    load_example: Callable[[str], ModuleType],
    tmp_path_factory: pytest.TempPathFactory,
) -> SimpleNamespace:
    """The dataset and the model of examples/dataset_and_training.py, made once.

    Its attributes: ``data_dir``, ``runs_dir``, ``dataset``, ``training_run`` (paths)
    and ``output``, what the example printed.

    The other examples use the model in place of the released one, which CI does
    not have.
    """
    root = tmp_path_factory.mktemp("example_run")
    data_dir, runs_dir = root / "data", root / "runs"
    example = load_example("dataset_and_training")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = example.main(["--data-dir", str(data_dir), "--runs-dir", str(runs_dir)])
    assert code == 0
    (dataset,) = data_dir.glob("*_example")
    (training_run,) = runs_dir.glob("*_example")
    return SimpleNamespace(
        data_dir=data_dir,
        runs_dir=runs_dir,
        dataset=dataset,
        training_run=training_run,
        output=output.getvalue(),
    )
