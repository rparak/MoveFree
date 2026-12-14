"""Configuration schema of a release of the stored runs (``configs/release/*.yaml``).

A release ships the runs that the published results come from, as archives
of a GitHub release: the trained models, the runs that the final report
reads, the stored paths, and the report with its figures. What goes into
each archive follows from the report config and the runs named here
(``movefree.bench.release``); the config pins the SHA-256 of every archive
once it has been packaged, so that a download is checked against it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

RUN_FOLDER = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}_[a-z0-9]+(_[a-z0-9]+)*")
"""The name of a run folder: the date and time of its start, then its name."""

ASSET_NAMES = ("models", "runs", "paths", "report")
"""The archives of a release, in the order in which they are packaged."""

_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_ARCHIVE = re.compile(r"[a-z0-9][a-z0-9.-]*\.zip")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FILE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class ReleaseAsset:
    """One archive of a release.

    Attributes:
        file: File name of the archive, as it is attached to the release.
        sha256: SHA-256 of the archive in hex; ``None`` until it is packaged.
    """

    file: str
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not _ARCHIVE.fullmatch(self.file):
            raise ValueError(f"an archive is a lower-case .zip file name, got {self.file!r}")
        if self.sha256 is not None and not _SHA256.fullmatch(self.sha256):
            raise ValueError(f"{self.file}: sha256 must be 64 lower-case hex digits or null")


@dataclass(frozen=True)
class ReleaseAssets:
    """The archives of a release, by what they hold.

    Attributes:
        models: The trained models: the training runs of ``models``.
        runs: Every other run that the final report reads, without the
            stored paths of its evaluation runs, except those of the
            reproduction check, which the report compares.
        paths: The stored paths of the other evaluation runs, and the run of
            the analysis of path quality, which reads them.
        report: The run of the final report and the run of its figures.
    """

    models: ReleaseAsset
    runs: ReleaseAsset
    paths: ReleaseAsset
    report: ReleaseAsset

    def __post_init__(self) -> None:
        files = [getattr(self, name).file for name in ASSET_NAMES]
        if len(set(files)) != len(files):
            raise ValueError(f"two archives have one file name: {files}")


@dataclass(frozen=True)
class ReleaseConfig:
    """A release of the stored runs.

    Attributes:
        version: The version of the release, as ``MAJOR.MINOR.PATCH``.
        download_url: Where the archives of the release are downloaded
            from; it ends in the tag of the version, ``v<version>``.
        report_config: The config of the final report, relative to the
            repository; it names the runs that the report reads.
        report_run: The run of the final report.
        figures_run: The run of the figures of the results.
        path_quality_run: The run of the analysis of path quality.
        models: The training runs of the trained models.
        left_out: Names of files that no archive holds, such as the model
            after the last epoch of a training run, which no result reads.
        assets: The archives.
    """

    version: str
    download_url: str
    report_config: str
    report_run: str
    figures_run: str
    path_quality_run: str
    models: tuple[str, ...]
    left_out: tuple[str, ...]
    assets: ReleaseAssets

    def __post_init__(self) -> None:
        if not _VERSION.fullmatch(self.version):
            raise ValueError(f"version must be MAJOR.MINOR.PATCH, got {self.version!r}")
        if not (
            self.download_url.startswith("https://")
            and self.download_url.endswith(f"/v{self.version}")
        ):
            raise ValueError(
                f"download_url must be an https URL that ends in /v{self.version}, "
                f"got {self.download_url!r}"
            )
        if (
            not self.report_config.endswith(".yaml")
            or self.report_config.startswith("/")
            or ".." in self.report_config.split("/")
        ):
            raise ValueError(f"report_config must be a relative YAML path: {self.report_config}")
        runs = (self.report_run, self.figures_run, self.path_quality_run, *self.models)
        for run in runs:
            if not RUN_FOLDER.fullmatch(run):
                raise ValueError(f"{run!r} is not the name of a run folder")
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("models must name at least one training run, and none twice")
        if len(set(runs)) != len(runs):
            raise ValueError("a run is named twice among the report, figures, analysis and models")
        for name in self.left_out:
            if not _FILE_NAME.fullmatch(name) or name in (".", ".."):
                raise ValueError(f"left_out holds file names, got {name!r}")
