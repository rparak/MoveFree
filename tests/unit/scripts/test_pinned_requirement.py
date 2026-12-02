"""Tests of scripts/pinned_requirement.py, which CI asks for the pinned torch version."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("pinned_requirement")


def pyproject(tmp_path: Path, *dependencies: str) -> Path:
    listed = ", ".join(f'"{dependency}"' for dependency in dependencies)
    path = tmp_path / "pyproject.toml"
    path.write_text(f"[project]\ndependencies = [{listed}]\n", encoding="utf-8")
    return path


def test_exact_pin_is_printed_as_it_is_written(tmp_path: Path, script: ModuleType) -> None:
    path = pyproject(tmp_path, "numpy>=1.26,<3", "torch==2.15.0", "torchvision==0.30.0")

    assert script.pinned_requirement(path, "torch") == "torch==2.15.0"
    assert script.pinned_requirement(path, "torchvision") == "torchvision==0.30.0"


@pytest.mark.parametrize(
    ("dependencies", "message"),
    [
        (("numpy>=1.26,<3",), "names 'torch' in 0 of its dependencies"),
        # Another package whose name starts the same way is not the package.
        (("torchvision==0.30.0",), "names 'torch' in 0 of its dependencies"),
        (("torch==2.15.0", "torch==2.14.0"), "names 'torch' in 2 of its dependencies"),
        (("torch>=2.2,<3",), "does not pin 'torch' to one exact version"),
        (("torch==2.15.*",), "does not pin 'torch' to one exact version"),
        (("torch==2.15.0,<3",), "does not pin 'torch' to one exact version"),
        (("torch",), "does not pin 'torch' to one exact version"),
    ],
)
def test_what_is_not_one_exact_pin_is_an_error(
    tmp_path: Path, script: ModuleType, dependencies: tuple[str, ...], message: str
) -> None:
    with pytest.raises(script.PinError, match=message):
        script.pinned_requirement(pyproject(tmp_path, *dependencies), "torch")


def test_command_prints_the_pin_of_the_project_and_fails_without_one(
    script: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["torch"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed.startswith("torch==")

    assert script.main(["numpy"]) == 1
    assert "does not pin 'numpy' to one exact version" in capsys.readouterr().err


def test_installed_torch_is_the_pinned_version(script: ModuleType, repo_root: Path) -> None:
    pinned = script.pinned_requirement(repo_root / "pyproject.toml", "torch").split("==")[1]

    # A build tag such as +cpu, which the CPU-only wheel of CI has, is not part of the pin.
    assert importlib.metadata.version("torch").split("+")[0] == pinned
