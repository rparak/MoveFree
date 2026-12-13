"""Fixtures of the tests of examples/: the example scripts and a small dataset and models."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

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


@contextlib.contextmanager
def torch_state_kept() -> Iterator[None]:
    """Puts back the process-wide settings of PyTorch that a training or a learned planner
    changes: deterministic algorithms and the number of threads."""
    deterministic, threads = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)


@pytest.fixture(scope="module", autouse=True)
def _torch_state_of_each_module() -> Iterator[None]:
    """The examples run in this process; the tests after them see PyTorch as before."""
    with torch_state_kept():
        yield


def run_example(example: ModuleType, argv: list[str]) -> str:
    """Runs an example that must succeed; returns what it printed."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = example.main(argv)
    assert code == 0
    return output.getvalue()


@pytest.fixture(scope="session")
def example_run(
    ur5e: RobotConfig,
    load_example: Callable[[str], ModuleType],
    tmp_path_factory: pytest.TempPathFactory,
) -> SimpleNamespace:
    """The dataset of examples/make_dataset.py and the models of examples/train_model.py,
    with their defaults, made once.

    Its attributes: ``data_dir``, ``runs_dir``, ``dataset``, ``training_run`` (the
    CVAE), ``mse_run`` (an MSE model of 10 epochs), and ``dataset_output`` and
    ``training_output``, what the examples printed for the dataset and the CVAE.

    The other examples use these models in place of the released ones, which CI
    does not have.
    """
    root = tmp_path_factory.mktemp("example_run")
    data_dir, runs_dir = root / "data", root / "runs"
    folders = ["--data-dir", str(data_dir)]
    dataset_output = run_example(load_example("make_dataset"), folders)
    train_model = load_example("train_model")
    with torch_state_kept():
        training_output = run_example(train_model, [*folders, "--runs-dir", str(runs_dir)])
        run_example(
            train_model,
            [*folders, "--runs-dir", str(runs_dir), "--model", "mse", "--epochs", "10"],
        )
    (dataset,) = data_dir.glob("*_example")
    (training_run,) = runs_dir.glob("*_example_cvae")
    (mse_run,) = runs_dir.glob("*_example_mse")
    return SimpleNamespace(
        data_dir=data_dir,
        runs_dir=runs_dir,
        dataset=dataset,
        training_run=training_run,
        mse_run=mse_run,
        dataset_output=dataset_output,
        training_output=training_output,
    )
