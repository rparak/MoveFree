"""The archives of a release of stored runs: what each holds, how it is written and unpacked.

Every member of an archive is a file of a run, at its path under the folder of
all runs (``<run>/<file>``), with the bytes of the run, so that an unpacked
archive gives back the runs as they were made. The archives are written so that
the same files always give the same bytes, are scanned for anything that names
the machine they were packed on, and are unpacked without leaving the folder of
all runs and without overwriting a file.
"""

from __future__ import annotations

import getpass
import hashlib
import io
import socket
import stat
import zipfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from movefree.bench.runs import CONFIG_FILE
from movefree.bench.stored import PATHS_FILE
from movefree.config.release import ASSET_NAMES, RUN_FOLDER, ReleaseConfig

TRAINING_RUN_KEY = "training_run"
"""The key under which a run's config names a training run, as ``runs/<run>`` or ``<run>``."""

ZIP_DATE = (1980, 1, 1, 0, 0, 0)
"""The time stamp of every member: the earliest one a ZIP file holds, so that the bytes
of an archive depend on its files alone."""

ZIP_COMPRESSION_LEVEL = 9
"""The level of the deflate compression of the members."""

_FILE_MODE = 0o644
# The system of origin of every member: Unix, whatever the system that packs it.
_UNIX_SYSTEM = 3
# The suffix of an archive while it is written.
_DRAFT_SUFFIX = ".part"
# A member of an archive: the run folder, then at least one name in it.
_RUN_PATH_PARTS = 2
_RUNS_FOLDER = "runs"
_ZIP_ARCHIVES = (".pt", ".npz")
_MIN_MARKER_LENGTH = 3
_READ_CHUNK = 2**20
# What reading a damaged member of an archive can raise, besides an OSError.
_READ_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError)


class ReleaseError(RuntimeError):
    """Raised when the archives of a release cannot be planned, written, checked or unpacked."""


@dataclass(frozen=True)
class Member:
    """One file of an archive.

    Attributes:
        name: Its path in the archive, ``<run>/<file>`` with forward slashes.
        source: The file it is read from.
    """

    name: str
    source: Path


def training_runs_of(run_dir: Path) -> set[str]:
    """The training runs that the config of a run names, anywhere in it.

    Args:
        run_dir: Folder of the run.

    Returns:
        The run folders of the training runs, without the leading ``runs/``.

    Raises:
        ReleaseError: If the config cannot be read, or a training run is not
            named as ``runs/<run>`` or ``<run>``.
    """
    try:
        config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise ReleaseError(f"cannot read the config of {run_dir.name}: {err}") from err
    found: set[str] = set()

    def visit(value: Any) -> None:  # noqa: ANN401
        if isinstance(value, dict):
            for key, item in value.items():
                if key == TRAINING_RUN_KEY and item is not None:
                    parts = PurePosixPath(str(item)).parts
                    # As runs/<run>, or as the run folder alone.
                    if (
                        not parts
                        or parts[:-1] not in ((), (_RUNS_FOLDER,))
                        or not RUN_FOLDER.fullmatch(parts[-1])
                    ):
                        raise ReleaseError(f"{run_dir.name} names the training run {item!r}")
                    found.add(parts[-1])
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(config)
    return found


def asset_members(
    config: ReleaseConfig,
    runs_dir: Path,
    report_runs: Sequence[str],
    reproduction_runs: Iterable[str],
) -> dict[str, list[Member]]:
    """What every archive of a release holds.

    * ``models``: every file of the training runs of the models;
    * ``runs``: every file of the runs that the report names and of the
      training runs they name that are not models, without the stored paths
      of the evaluation runs other than those of the reproduction check;
    * ``paths``: those stored paths, and every file of the analysis of path
      quality;
    * ``report``: every file of the runs of the report and of its figures.

    No archive holds a file of ``left_out``, and no file is in two archives.

    Args:
        config: The release.
        runs_dir: Folder of all runs.
        report_runs: The runs that the report config names.
        reproduction_runs: Those of them whose paths the report compares.

    Returns:
        The members of every archive by its name, in ``ASSET_NAMES`` order,
        each sorted by its name.

    Raises:
        ReleaseError: If a run is missing or holds anything but plain files,
            a model is not a training run that the report reads, or a run
            would go into two archives.
    """
    reproduction = set(reproduction_runs)
    unknown = reproduction - set(report_runs)
    if unknown:
        raise ReleaseError(f"the reproduction runs {sorted(unknown)} are not runs of the report")
    training: set[str] = set()
    for run in report_runs:
        training |= training_runs_of(_run_dir(runs_dir, run))
    models = set(config.models)
    if not models <= training:
        raise ReleaseError(f"the models {sorted(models - training)} are no runs the report reads")
    special = {config.report_run, config.figures_run, config.path_quality_run}
    overlap = (special & (set(report_runs) | training)) | (training & set(report_runs))
    if overlap:
        raise ReleaseError(f"the runs {sorted(overlap)} would go into two archives")
    left_out = set(config.left_out)

    def files(run: str) -> list[Member]:
        run_dir = _run_dir(runs_dir, run)
        members = []
        for path in sorted(run_dir.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ReleaseError(f"{path} is not a plain file")
            if path.is_file() and path.name not in left_out:
                members.append(Member(path.relative_to(runs_dir).as_posix(), path))
        return members

    others = [*report_runs, *sorted(training - models)]
    members = {
        "models": [member for run in config.models for member in files(run)],
        "runs": [
            member
            for run in others
            for member in files(run)
            if not _is_paths(member) or run in reproduction
        ],
        "paths": [
            *(
                member
                for run in report_runs
                if run not in reproduction
                for member in files(run)
                if _is_paths(member)
            ),
            *files(config.path_quality_run),
        ],
        "report": [*files(config.report_run), *files(config.figures_run)],
    }
    every = [member.name for name in ASSET_NAMES for member in members[name]]
    if len(set(every)) != len(every):
        raise ReleaseError("a file would go into two archives")
    return {name: sorted(members[name], key=lambda member: member.name) for name in ASSET_NAMES}


def private_markers() -> tuple[str, ...]:
    """What names the machine and the user that packs a release.

    Returns:
        The host name (also without its domain), the user name and the home
        folder; none shorter than three characters, which would match by chance.
    """
    host = socket.gethostname()
    found = {host, host.split(".")[0], getpass.getuser(), str(Path.home())}
    return tuple(sorted(marker for marker in found if len(marker) >= _MIN_MARKER_LENGTH))


def find_markers(name: str, data: bytes, markers: Sequence[str]) -> list[str]:
    """The markers that a file holds, also inside the members of a model or a path store.

    Args:
        name: The file name; a ``.pt`` or ``.npz`` file is a ZIP archive whose
            members are scanned unpacked, as well as its raw bytes.
        data: The bytes of the file.
        markers: What to look for, matched without regard to case.

    Returns:
        Every marker found, as ``"<marker> in <where>"``, in order.

    Raises:
        ReleaseError: If a ``.pt`` or ``.npz`` file is not a readable archive.

    Note:
        The match is on the UTF-8 bytes, without regard to ASCII case only;
        text stored otherwise, such as a NumPy string array (UTF-32) or a
        compressed stream inside a PDF or PNG, is not seen. The stored runs
        hold such text only in their JSON, YAML and text files.
    """
    wanted = [(marker, marker.lower().encode()) for marker in markers]
    blobs = [(name, data)]
    if name.endswith(_ZIP_ARCHIVES):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                blobs += [(f"{name}:{inner}", archive.read(inner)) for inner in archive.namelist()]
        except (zipfile.BadZipFile, OSError) as err:
            raise ReleaseError(f"cannot read {name} as an archive: {err}") from err
    return [
        f"{marker} in {where}"
        for where, blob in blobs
        for marker, needle in wanted
        if needle in blob.lower()
    ]


def write_archive(path: Path, members: Sequence[Member]) -> None:
    """Writes an archive whose bytes depend on its members alone.

    The members are written in the order of their names, with one time stamp,
    one file mode and one system of origin, deflated at a fixed level; the
    same files give the same bytes with the same version of zlib. The archive
    is written next to its place and moved there once it is complete, so a
    failure leaves nothing.

    Args:
        path: The archive to write; it must not exist.
        members: Its files.

    Raises:
        ReleaseError: If the archive exists already, it would be empty, or
            two members share a name.
    """
    if path.exists():
        raise ReleaseError(f"{path} exists already; an archive is never overwritten")
    names = [member.name for member in members]
    if not names or len(set(names)) != len(names):
        raise ReleaseError(f"{path.name}: an archive holds at least one file, each once")
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f"{path.name}{_DRAFT_SUFFIX}")
    try:
        with zipfile.ZipFile(
            draft, "x", zipfile.ZIP_DEFLATED, compresslevel=ZIP_COMPRESSION_LEVEL
        ) as archive:
            for member in sorted(members, key=lambda member: member.name):
                info = zipfile.ZipInfo(member.name, date_time=ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = _UNIX_SYSTEM
                info.external_attr = (stat.S_IFREG | _FILE_MODE) << 16
                archive.writestr(
                    info, member.source.read_bytes(), compresslevel=ZIP_COMPRESSION_LEVEL
                )
        if path.exists():
            raise ReleaseError(f"{path} exists already; an archive is never overwritten")
        draft.rename(path)
    except FileExistsError as err:
        raise ReleaseError(f"{draft} exists already: an earlier packing did not finish") from err
    except BaseException:
        draft.unlink(missing_ok=True)
        raise


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file, in hex."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unpack_archive(path: Path, runs_dir: Path) -> list[Path]:
    """Unpacks an archive of a release into the folder of all runs.

    Every member must be a plain file at ``<run>/<file>``, inside a folder
    named like a run, with no absolute part, no ``..`` and no backslash; an
    archive of a release holds no folder entries and at least one file. A
    member whose file exists already is refused, so a run is never
    overwritten; files are added to a run folder that exists. Two members
    that would be one file on a disk that ignores case, or a member inside
    another, are refused, and so is a member whose place lies outside the
    folder of all runs, through a link. Nothing is written unless every
    member passes, and a failure while writing, an interruption included,
    deletes the files written so far.

    Args:
        path: The archive.
        runs_dir: Folder of all runs.

    Returns:
        The files written, in the order of the archive.

    Raises:
        ReleaseError: If the archive cannot be read, a member is refused, or
            its file exists already.
    """
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, *_READ_ERRORS) as err:
        raise ReleaseError(f"cannot read {path} as an archive: {err}") from err
    with archive:
        infos = archive.infolist()
        members = [_member_path(info) for info in infos]
        if not members:
            raise ReleaseError(f"{path.name} holds no file")
        keys = [member.as_posix().casefold() for member in members]
        if len(set(keys)) != len(keys):
            raise ReleaseError(f"{path.name} holds a file twice, also if case is ignored")
        inside = {parent.as_posix().casefold() for member in members for parent in member.parents}
        if inside & set(keys):
            raise ReleaseError(f"{path.name} holds a file inside another file")
        root = runs_dir.resolve()
        targets = []
        for info, member in zip(infos, members, strict=True):
            target = runs_dir / member
            if not target.resolve().is_relative_to(root):
                raise ReleaseError(f"{target} lies outside {runs_dir} through a link")
            blocked = [parent for parent in target.parents if parent.is_file()]
            if target.exists() or target.is_symlink() or blocked:
                raise ReleaseError(
                    f"{target} or a folder of it exists already in {runs_dir}, and a run is "
                    f"never overwritten; if an earlier unpacking was cut off, delete the run "
                    f"folder {target.relative_to(runs_dir).parts[0]} and fetch again"
                )
            targets.append((info, target))
        written: list[Path] = []
        try:
            for info, target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                # Opened only if it does not exist: from here on the file is this call's own.
                with target.open("xb") as sink:
                    written.append(target)
                    with archive.open(info) as source:
                        while chunk := source.read(_READ_CHUNK):
                            sink.write(chunk)
        except BaseException as err:
            # The files of this call go again, so that the runs are as they were.
            for target in written:
                target.unlink(missing_ok=True)
            if isinstance(err, (OSError, *_READ_ERRORS)):
                raise ReleaseError(
                    f"unpacking {path.name} failed, nothing was kept: {err}"
                ) from err
            raise
    return written


def archive_present(path: Path, runs_dir: Path) -> bool:
    """Whether every file of an archive of a release is in the runs already, with its bytes.

    The members are checked as ``unpack_archive`` checks them, before any is
    compared.

    Args:
        path: The archive.
        runs_dir: Folder of all runs.

    Returns:
        True if every member is a file in the runs with the same bytes.

    Raises:
        ReleaseError: If the archive cannot be read, holds no file, or a
            member is refused.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            members = [_member_path(info) for info in infos]
            if not members:
                raise ReleaseError(f"{path.name} holds no file")
            for info, member in zip(infos, members, strict=True):
                target = runs_dir / member
                if target.is_symlink() or not target.is_file():
                    return False
                if target.stat().st_size != info.file_size:
                    return False
                if archive.read(info) != target.read_bytes():
                    return False
    except (OSError, *_READ_ERRORS) as err:
        raise ReleaseError(f"cannot read {path} as an archive: {err}") from err
    return True


def manifest(members: Mapping[str, Sequence[Member]]) -> dict[str, list[dict[str, Any]]]:
    """Every member of every archive with its size and SHA-256, for the record of a release."""
    return {
        name: [
            {
                "path": member.name,
                "bytes": member.source.stat().st_size,
                "sha256": sha256_of(member.source),
            }
            for member in archive_members
        ]
        for name, archive_members in members.items()
    }


def _run_dir(runs_dir: Path, run: str) -> Path:
    if not RUN_FOLDER.fullmatch(run):
        raise ReleaseError(f"{run!r} is not the name of a run folder")
    run_dir = runs_dir / run
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ReleaseError(f"the run {run} is not a folder in {runs_dir}")
    return run_dir


def _is_paths(member: Member) -> bool:
    return PurePosixPath(member.name).name == PATHS_FILE


def _member_path(info: zipfile.ZipInfo) -> PurePosixPath:
    name = info.filename
    if info.is_dir():
        raise ReleaseError(f"the member {name!r} is a folder; an archive holds files only")
    mode = info.external_attr >> 16
    path = PurePosixPath(name)
    if (
        "\\" in name
        or path.is_absolute()
        or ".." in path.parts
        or len(path.parts) < _RUN_PATH_PARTS
        or not RUN_FOLDER.fullmatch(path.parts[0])
        or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
    ):
        raise ReleaseError(f"the member {name!r} is not a plain file of a run")
    return path
