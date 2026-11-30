"""Run folders: where every experiment stores its outputs and where they came from.

A run is a new folder ``runs/<YYYY-MM-DD_HHMM>_<name>/`` that holds the resolved
configuration, the git commit, the environment and the results
(docs/PROJECT_STRUCTURE.md). An existing run is never overwritten. A script
writes ``metrics.json`` last; a run without it did not finish.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILE = "config.yaml"
GIT_COMMIT_FILE = "git_commit.txt"
ENVIRONMENT_FILE = "environment.json"
METRICS_FILE = "metrics.json"

# Libraries whose versions can change a result.
_LIBRARIES = ("movefree", "mujoco", "numpy", "scipy", "toppra", "torch", "PyYAML")
_RUN_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
_LINUX_CPU_INFO = Path("/proc/cpuinfo")
_BYTES_PER_GIB = 2**30


class RunError(RuntimeError):
    """Raised when a run folder cannot be created or its provenance cannot be read."""


def create_run(
    runs_dir: Path,
    name: str,
    now: datetime.datetime,
    config: Mapping[str, Any],
    repo_root: Path,
) -> Path:
    """Creates the folder of a new run and stores what is needed to repeat it.

    The folder holds the configuration, the git commit with a note whether the
    work tree differed from it, and the environment. Everything is read before
    the folder is created, so a failure leaves nothing behind.

    Args:
        runs_dir: Directory that holds all runs, normally ``runs/``.
        name: Short name of the run: lowercase letters, digits and underscores.
        now: Start time of the run, in local time.
        config: Resolved configuration as plain data: every parameter and seed
            of the run.
        repo_root: Root directory of the repository.

    Returns:
        The new folder ``<runs_dir>/<YYYY-MM-DD_HHMM>_<name>``.

    Raises:
        RunError: If the name is malformed, the folder already exists or the
            git commit cannot be read.
    """
    if not _RUN_NAME.fullmatch(name):
        raise RunError(
            f"run name must consist of lowercase letters, digits and underscores, got {name!r}"
        )
    commit, modified = git_commit(repo_root)
    state = "work tree differs from the commit" if modified else "work tree clean"
    config_text = yaml.safe_dump(dict(config), sort_keys=False)
    described = environment()

    run_dir = Path(runs_dir) / f"{now.strftime('%Y-%m-%d_%H%M')}_{name}"
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as err:
        raise RunError(f"run {run_dir} already exists; runs are never overwritten") from err
    _write_new(run_dir / CONFIG_FILE, config_text)
    _write_new(run_dir / GIT_COMMIT_FILE, f"{commit}\n{state}\n")
    write_json(run_dir / ENVIRONMENT_FILE, described)
    return run_dir


def git_commit(repo_root: Path) -> tuple[str, bool]:
    """Reads the commit of a repository and whether its work tree differs from it.

    Args:
        repo_root: Root directory of the repository.

    Returns:
        The full commit hash, and True if tracked files are modified or
        untracked files exist, so that the commit alone does not describe the
        code.

    Raises:
        RunError: If git is not available or the directory is not a repository.
    """
    return _git(repo_root, "rev-parse", "HEAD"), bool(_git(repo_root, "status", "--porcelain"))


def environment() -> dict[str, Any]:
    """Describes the machine and the installed libraries.

    Returns:
        Operating system, machine type, CPU model and core count, RAM, GPU and
        the versions of Python and of the libraries that can change a result.
        A library that is not installed is listed as ``None``.
    """
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gib": round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / _BYTES_PER_GIB, 1
        ),
        "gpu": _gpu_model(),
        "python": platform.python_version(),
        "libraries": {name: _version(name) for name in _LIBRARIES},
    }


def write_json(path: Path, data: object) -> None:
    """Writes data as JSON to a file that must not exist yet.

    Args:
        path: File to create.
        data: JSON-serializable data; ``NaN`` and infinity are refused.

    Raises:
        FileExistsError: If the file exists.
        ValueError: If the data holds a number that JSON cannot represent.
    """
    _write_new(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _write_new(path: Path, text: str) -> None:
    """Creates a text file; an existing file is an error, not overwritten."""
    with path.open("x", encoding="utf-8") as file:
        file.write(text)


def _git(repo_root: Path, *arguments: str) -> str:
    """Runs a git command in a repository and returns its output."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *arguments],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as err:
        detail = err.stderr.strip() if isinstance(err, subprocess.CalledProcessError) else err
        raise RunError(f"git {' '.join(arguments)} failed in {repo_root}: {detail}") from err
    return completed.stdout.strip()


def _version(library: str) -> str | None:
    """Installed version of a library, or ``None`` if it is not installed."""
    try:
        return metadata.version(library)
    except metadata.PackageNotFoundError:
        return None


def _cpu_model() -> str:
    """Model name of the CPU, as the operating system reports it."""
    if _LINUX_CPU_INFO.is_file():
        for line in _LINUX_CPU_INFO.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if platform.system() == "Darwin":
        try:
            return subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or "unknown"


def _gpu_model() -> str | None:
    """Name of the GPU that PyTorch can use, or ``None`` without one."""
    import torch  # Slow import, needed only here.

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "Apple MPS"
    return None
