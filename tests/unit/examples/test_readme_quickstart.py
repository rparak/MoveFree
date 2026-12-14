"""The Python quickstart of README.md, run exactly as the README writes it.

CI has no released model, so the quickstart runs on a copy of the configs whose
root holds the released run's folder name, linked to the small CVAE of the
training example, and the repository's robot model. ``load_setup()`` finds that
copy because the test points ``movefree.setup.REPOSITORY_CONFIGS`` at it; the
code of the README is not changed.
"""

from __future__ import annotations

import re
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

import movefree.setup
from movefree.config import ILHybridPlannerConfig, load_config

README = "README.md"
SECTION = "## Quickstart"


def quickstart(repo_root: Path, language: str) -> list[str]:
    """The code blocks of one language in the quickstart section of the README."""
    text = (repo_root / README).read_text(encoding="utf-8")
    section = text.split(SECTION, 1)[1].split("\n## ", 1)[0]
    return re.findall(rf"```{language}\n(.*?)```", section, re.S)


def test_the_quickstart_has_one_python_block_of_about_ten_lines(repo_root: Path) -> None:
    (code,) = quickstart(repo_root, "python")
    lines = [line for line in code.splitlines() if line.strip()]
    assert 5 <= len(lines) <= 12  # about 10 lines


def test_the_python_quickstart_plans_a_query_as_written(
    repo_root: Path,
    example_run: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (code,) = quickstart(repo_root, "python")
    configs = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", configs)
    (tmp_path / "third_party").symlink_to(repo_root / "third_party", target_is_directory=True)
    released = load_config(configs / "planners" / "il_hybrid.yaml", ILHybridPlannerConfig)
    assert not Path(released.training_run).is_absolute()
    model = tmp_path / released.training_run
    model.parent.mkdir(parents=True)
    model.symlink_to(example_run.training_run, target_is_directory=True)
    monkeypatch.setattr(movefree.setup, "REPOSITORY_CONFIGS", configs)
    monkeypatch.chdir(tmp_path)

    exec(compile(code, README, "exec"), {})  # noqa: S102 - the README's own code

    # Status, planning time and trajectory duration, as the README describes them; the
    # scene is solved, with the small model at the latest by the fallback.
    (line,) = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"success \d+ ms \d+\.\d\d s", line)


def test_the_shell_quickstart_fetches_the_robot_and_the_released_models(repo_root: Path) -> None:
    install, download = quickstart(repo_root, "bash")
    assert "pip install -e ." in install
    assert re.search(r"^python scripts/fetch_models\.py\s*(#.*)?$", install, re.M)
    release = re.fullmatch(
        r"python scripts/fetch_models\.py --release (\S+) --assets models\n", download
    )
    assert release is not None
    version = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert release.group(1) == f"configs/release/v{version['project']['version']}.yaml"
    assert (repo_root / release.group(1)).is_file()
