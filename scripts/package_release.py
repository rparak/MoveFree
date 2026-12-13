"""Packs the stored runs of a release into the archives that are attached to it on GitHub.

Reads a release config (``configs/release/*.yaml``) and the report config it
names, and writes into ``data/release/v<version>/``:

* one ZIP archive per asset (models, runs, paths, report), whose members are
  the files of the runs at ``<run>/<file>``, with the bytes of the runs;
* ``SHA256SUMS``, the digest of every archive, in the format of ``sha256sum``;
* ``manifest.json``, every file of every archive with its size and digest,
  and the commit of the repository that packed them.

Before anything is written, every file is scanned for the host name, the user
name and the home folder of this machine (also inside models and path stores);
a match stops the packing. The folder of the release is never overwritten,
and a failure leaves no part of it. If the config pins the digest of an
archive already, the new archive must match it.

Usage:
    python scripts/package_release.py --config configs/release/v1.0.0.yaml
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from movefree.bench.release import (
    ReleaseError,
    asset_members,
    find_markers,
    manifest,
    private_markers,
    sha256_of,
    write_archive,
)
from movefree.bench.report import named_runs
from movefree.bench.runs import RunError, git_state, write_json
from movefree.config import (
    ASSET_NAMES,
    ConfigError,
    FinalReportConfig,
    ReleaseConfig,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
RELEASE_DIR = REPO_ROOT / "data" / "release"
SUMS_FILE = "SHA256SUMS"
MANIFEST_FILE = "manifest.json"
DRAFT_SUFFIX = ".part"

logger = logging.getLogger("package_release")


def package(
    config: ReleaseConfig,
    report_runs: Sequence[str],
    reproduction_runs: Sequence[str],
    runs_dir: Path,
    release_dir: Path,
    markers: Sequence[str],
    commit: str,
    modified: bool,
    digest: str | None,
) -> Path:
    """Writes the archives of a release, their digests and their manifest.

    Args:
        config: The release.
        report_runs: The runs that the report config names.
        reproduction_runs: Those of them whose paths the report compares.
        runs_dir: Folder of all runs.
        release_dir: Folder of all releases; the release goes into
            ``v<version>`` in it.
        markers: What no file may hold (``private_markers``).
        commit: The commit of the repository that packs the release.
        modified: Whether its work tree differs from the commit.
        digest: The hash of those differences (``GitState.digest``), so that
            a release of a modified tree still names its code; ``None`` for a
            clean one.

    Returns:
        The folder of the release.

    Raises:
        ReleaseError: If the folder exists already, the runs do not fit the
            release, a file holds a marker, or an archive differs from the
            digest that the config pins.
    """
    target = release_dir / f"v{config.version}"
    draft = target.with_name(f"{target.name}{DRAFT_SUFFIX}")
    if target.exists():
        raise ReleaseError(f"{target} exists already; a release is never overwritten")
    if draft.exists():
        raise ReleaseError(f"{draft} exists: an earlier packing did not finish; delete it")
    members = asset_members(config, runs_dir, report_runs, reproduction_runs)
    found = [
        hit
        for name in ASSET_NAMES
        for member in members[name]
        for hit in find_markers(member.name, member.source.read_bytes(), markers)
    ]
    if found:
        raise ReleaseError(
            f"{len(found)} files name this machine or its user, e.g. {found[0]}; nothing is packed"
        )
    draft.mkdir(parents=True)
    try:
        assets = {}
        for name in ASSET_NAMES:
            asset = getattr(config.assets, name)
            path = draft / asset.file
            write_archive(path, members[name])
            archive_digest = sha256_of(path)
            if asset.sha256 is not None and asset.sha256 != archive_digest:
                raise ReleaseError(
                    f"{asset.file}: the config pins {asset.sha256}, the archive is {archive_digest}"
                )
            assets[name] = {
                "file": asset.file,
                "sha256": archive_digest,
                "bytes": path.stat().st_size,
            }
            logger.info("%s: %d files, %s", asset.file, len(members[name]), archive_digest)
        (draft / SUMS_FILE).write_text(
            "".join(f"{entry['sha256']}  {entry['file']}\n" for entry in assets.values()),
            encoding="utf-8",
        )
        files = manifest(members)
        write_json(
            draft / MANIFEST_FILE,
            {
                "version": config.version,
                "git_commit": commit,
                "work_tree_modified": modified,
                "work_tree_digest": digest,
                "report_run": config.report_run,
                "figures_run": config.figures_run,
                "path_quality_run": config.path_quality_run,
                "models": list(config.models),
                "left_out": list(config.left_out),
                "assets": {name: assets[name] | {"members": files[name]} for name in ASSET_NAMES},
            },
        )
        draft.rename(target)
    except BaseException:
        shutil.rmtree(draft, ignore_errors=True)
        raise
    return target


def main(argv: list[str] | None = None) -> int:
    """Packs one release.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="release config")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="folder of all runs (default: runs/)"
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=RELEASE_DIR,
        help="folder of all releases (default: data/release/)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, ReleaseConfig)
        report = load_config(REPO_ROOT / config.report_config, FinalReportConfig)
        state = git_state(REPO_ROOT)
        target = package(
            config,
            named_runs(report),
            [run for pair in report.reproduction for run in (pair.first, pair.repeat)],
            args.runs_dir,
            args.release_dir,
            private_markers(),
            state.commit,
            state.modified,
            state.digest,
        )
    except (ConfigError, ReleaseError, RunError, OSError) as err:
        logger.error("error: %s", err)
        return 1
    logger.info("wrote %s", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
