"""Run folders: where every experiment stores its outputs and where they came from.

A run is a new folder ``runs/<YYYY-MM-DD_HHMM>_<name>/`` that holds the resolved
configuration, the git commit, the environment and the results
(AGENTS.md, "Runs and results"). An existing run is never overwritten. A script
writes ``metrics.json`` last; a run without it did not finish.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
from collections.abc import Mapping, Set
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILE = "config.yaml"
GIT_COMMIT_FILE = "git_commit.txt"
ENVIRONMENT_FILE = "environment.json"
METRICS_FILE = "metrics.json"
EXIT_LOADED = 3
"""Exit code of a script that does not start a run because the machine is loaded above its limit."""

DATASET_VERSION_FILE = "dataset_version.txt"

# Libraries whose versions can change a result.
_LIBRARIES = ("movefree", "mujoco", "numpy", "scipy", "toppra", "torch", "PyYAML")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
"""Environment variables that set how many threads numerical libraries use; a timed run
stores their values."""
_RUN_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
# A run folder is named by the minute it was started in and the name of the run.
_STAMP_FORMAT = "%Y-%m-%d_%H%M"
# What _STAMP_FORMAT writes.
_STAMP_PATTERN = r"\d{4}-\d{2}-\d{2}_\d{4}"
_LINUX_CPU_INFO = Path("/proc/cpuinfo")
_BYTES_PER_GIB = 2**30
_WORK_TREE_CLEAN = "work tree clean"
_WORK_TREE_MODIFIED = "work tree differs from the commit"
_DIGEST_PREFIX = "digest of the differences: "


class RunError(RuntimeError):
    """Raised when a run folder cannot be created or its provenance cannot be read."""


def new_run_dir(runs_dir: Path, before: Set[Path], name: str) -> Path:
    """Finds the folder that a script has just made for a run of a name.

    For a caller that starts a script in another process: the script names its
    folder by the minute it starts, which the caller does not know.

    Args:
        runs_dir: Directory that holds all runs.
        before: The entries of ``runs_dir`` before the script started.
        name: Name of the run.

    Returns:
        The one new folder ``<runs_dir>/<YYYY-MM-DD_HHMM>_<name>``.

    Raises:
        RunError: If there is not exactly one such new folder, for example
            because another process made one of the same name meanwhile.
    """
    pattern = re.compile(f"{_STAMP_PATTERN}_{re.escape(name)}")
    found = sorted(
        path
        for path in set(Path(runs_dir).iterdir()) - set(before)
        if path.is_dir() and pattern.fullmatch(path.name)
    )
    if len(found) != 1:
        raise RunError(
            f"expected one new folder <YYYY-MM-DD_HHMM>_{name} in {runs_dir}, "
            f"found {[path.name for path in found]}"
        )
    return found[0]


def create_run(
    runs_dir: Path,
    name: str,
    now: datetime.datetime,
    config: Mapping[str, Any],
    repo_root: Path,
) -> Path:
    """Creates the folder of a new run and stores what is needed to repeat it.

    The folder holds the configuration, the git commit with a note whether the
    work tree differed from it (and then a hash of the differences), and the
    environment. Everything is read before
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
    code = git_state(repo_root)
    commit_text = f"{code.commit}\n{_WORK_TREE_CLEAN}\n"
    if code.modified:
        commit_text = f"{code.commit}\n{_WORK_TREE_MODIFIED}\n{_DIGEST_PREFIX}{code.digest}\n"
    config_text = yaml.safe_dump(dict(config), sort_keys=False)
    described = environment()

    run_dir = Path(runs_dir) / f"{now.strftime(_STAMP_FORMAT)}_{name}"
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as err:
        raise RunError(f"run {run_dir} already exists; runs are never overwritten") from err
    _write_new(run_dir / CONFIG_FILE, config_text)
    _write_new(run_dir / GIT_COMMIT_FILE, commit_text)
    write_json(run_dir / ENVIRONMENT_FILE, described)
    return run_dir


@dataclass(frozen=True)
class GitState:
    """The code a run was made with.

    Attributes:
        commit: Full hash of the checked-out commit.
        modified: True if tracked files are modified or untracked files exist,
            so that the commit alone does not describe the code.
        digest: Hash of those modifications, which tells two modified work
            trees apart; ``None`` for a clean work tree, and for a modified
            one of a run that was made before digests were stored. It covers
            the changes of tracked files against the commit and the content
            of untracked files that git does not ignore. It also changes when
            an untracked file is added to the index, although the code is
            the same.
    """

    commit: str
    modified: bool
    digest: str | None


def git_state(repo_root: Path) -> GitState:
    """Reads the commit of a repository and how its work tree differs from it.

    Args:
        repo_root: Root directory of the repository.

    Returns:
        The state of the code.

    Raises:
        RunError: If git is not available or the directory is not a repository.
    """
    commit = _git(repo_root, "rev-parse", "HEAD").decode().strip()
    if not _git(repo_root, "status", "--porcelain"):
        return GitState(commit=commit, modified=False, digest=None)
    # Without the diff tools of the user, so that the digest depends on the files only.
    changes = _git(repo_root, "diff", "HEAD", "--binary", "--no-ext-diff", "--no-textconv")
    digest = hashlib.sha256(changes)
    untracked = _git(repo_root, "ls-files", "--others", "--exclude-standard", "-z")
    for name in sorted(filter(None, untracked.split(b"\0"))):
        digest.update(name + b"\0")
        digest.update(_untracked_content(Path(repo_root) / os.fsdecode(name)))
    return GitState(commit=commit, modified=True, digest=digest.hexdigest())


def _untracked_content(path: Path) -> bytes:
    """Hash of what an untracked entry holds: a file, a link or a nested repository."""
    try:
        if path.is_symlink():
            return hashlib.sha256(b"link:" + os.fsencode(os.readlink(path))).digest()
        if path.is_dir():
            # git lists a nested repository by its directory; its name stands for it.
            return hashlib.sha256(b"directory").digest()
        return hashlib.sha256(path.read_bytes()).digest()
    except OSError as err:
        raise RunError(f"cannot read the untracked file {path}: {err}") from err


def commit_is_ancestor(repo_root: Path, commit: str) -> bool:
    """Tells whether a commit is in the history of the checked-out commit.

    Args:
        repo_root: Root of the repository.
        commit: Full hash of the commit.

    Returns:
        True if the commit is ``HEAD`` or one of its ancestors; False if it is
        not, if the repository does not hold it, or if git cannot be asked.
    """
    try:
        _git(repo_root, "merge-base", "--is-ancestor", commit, "HEAD")
    except RunError:
        return False
    return True


def stored_git_state(run_dir: Path) -> GitState:
    """Reads the state of the code a run was started from.

    Args:
        run_dir: Folder of the run.

    Returns:
        The state that ``git_state`` reported when the run was created.

    Raises:
        RunError: If the run has no readable commit file.
    """
    path = Path(run_dir) / GIT_COMMIT_FILE
    try:
        commit, state, *rest = path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as err:
        raise RunError(f"cannot read the git commit of the run from {path}: {err}") from err
    digest = rest[0].removeprefix(_DIGEST_PREFIX) if rest else None
    known_state = state in (_WORK_TREE_CLEAN, _WORK_TREE_MODIFIED)
    well_formed = len(rest) <= 1 and (not rest or rest[0].startswith(_DIGEST_PREFIX))
    if not (known_state and well_formed) or (digest and state == _WORK_TREE_CLEAN):
        raise RunError(f"{path}: not the commit file of a run")
    return GitState(commit=commit, modified=state == _WORK_TREE_MODIFIED, digest=digest)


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


def thread_environment() -> dict[str, str | None]:
    """The values of ``THREAD_VARIABLES`` in the environment, ``None`` where one is not set."""
    return {name: os.environ.get(name) for name in THREAD_VARIABLES}


def load_average() -> dict[str, float]:
    """Reads the load average of the machine.

    The timing protocol (docs/SPEC.md, "Evaluation protocol") asks for the load
    of the machine to be noted with every reported time.

    Returns:
        The average number of processes that ran or waited to run over the
        last 1, 5 and 15 minutes, by ``1_min``, ``5_min`` and ``15_min``.
    """
    one, five, fifteen = os.getloadavg()
    return {"1_min": one, "5_min": five, "15_min": fifteen}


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


def _git(repo_root: Path, *arguments: str) -> bytes:
    """Runs a git command in a repository and returns its output."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *arguments], capture_output=True, check=True
        )
    except (OSError, subprocess.CalledProcessError) as err:
        failed = isinstance(err, subprocess.CalledProcessError)
        detail = err.stderr.decode(errors="replace").strip() if failed else err
        raise RunError(f"git {' '.join(arguments)} failed in {repo_root}: {detail}") from err
    return completed.stdout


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
