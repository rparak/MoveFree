"""Downloads the robot model into ``third_party/``, or the archives of a release into ``runs/``.

The robot model is not part of this repository: it keeps its own license and
is fetched from its upstream GitHub repository at the commit pinned in the
robot config (``model_source``). Every file is verified against the git blob
hash reported by GitHub, and files that are already present and intact are
skipped, so the script is safe to run repeatedly.

With ``--release``, it downloads archives of a release instead: by default the
trained models, or any of ``models``, ``runs``, ``paths`` and ``report``
(``configs/release/*.yaml``). Each archive is kept in
``data/release/v<version>/``, checked against the SHA-256 that the release
config pins, and unpacked into ``runs/``, next to the runs there; a file that
exists already is never overwritten, and an archive unpacked before is
skipped. ``--from-dir`` takes the archives from a folder instead of the web.

Usage:
    python scripts/fetch_models.py [--robot-config configs/robots/ur5e.yaml]
    python scripts/fetch_models.py --release configs/release/v1.0.0.yaml [--assets models runs]

Set the ``GITHUB_TOKEN`` environment variable to raise the GitHub API rate limit
(useful in CI).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from movefree.bench.release import ReleaseError, archive_present, sha256_of, unpack_archive
from movefree.config import (
    ASSET_NAMES,
    ConfigError,
    ModelSourceConfig,
    ReleaseConfig,
    RobotConfig,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
DEFAULT_ROBOT_CONFIG = REPO_ROOT / "configs" / "robots" / "ur5e.yaml"
RUNS_DIR = REPO_ROOT / "runs"
RELEASE_DIR = REPO_ROOT / "data" / "release"
DEFAULT_RELEASE_ASSETS = ("models",)
DOWNLOAD_CHUNK = 2**20

GITHUB_API_URL = "https://api.github.com"
GITHUB_RAW_URL = "https://raw.githubusercontent.com"
TOKEN_ENV_VAR = "GITHUB_TOKEN"
USER_AGENT = "movefree-fetch-models"
HTTP_TIMEOUT_S = 30.0
MAX_ATTEMPTS = 3
RETRY_DELAY_S = 2.0
HTTP_SERVER_ERROR_MIN = 500
HTTP_RATE_LIMIT_CODES = (403, 429)

logger = logging.getLogger("fetch_models")


class FetchError(RuntimeError):
    """Raised when a model file cannot be listed, downloaded or verified."""


@dataclass(frozen=True)
class RemoteFile:
    """One file of the model in the upstream repository.

    Attributes:
        path: Path inside the repository, with forward slashes.
        blob_sha1: Git blob hash of the file content, as reported by GitHub.
    """

    path: str
    blob_sha1: str


def git_blob_sha1(content: bytes) -> str:
    """Computes the git blob hash of a file content.

    Args:
        content: Raw bytes of the file.

    Returns:
        The 40-character hex hash git assigns to a blob with this content.
    """
    header = f"blob {len(content)}\0".encode()
    # Git object IDs are SHA-1 by definition; this is an integrity check, not a signature.
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def model_directory(source: ModelSourceConfig, third_party_dir: Path) -> Path:
    """Returns the local directory that mirrors the upstream model directory.

    Args:
        source: Origin of the model files.
        third_party_dir: Root directory for downloaded third-party files.

    Returns:
        ``<third_party_dir>/<repository name>/<directory>``.
    """
    repository_name = source.repository.split("/")[1]
    return third_party_dir / repository_name / source.directory


def destination_for(remote_path: str, source: ModelSourceConfig, third_party_dir: Path) -> Path:
    """Maps a repository path to a local path inside the model directory.

    Args:
        remote_path: Path of a file inside the upstream repository.
        source: Origin of the model files.
        third_party_dir: Root directory for downloaded third-party files.

    Returns:
        The local path the file is written to.

    Raises:
        FetchError: If the path lies outside the model directory.
    """
    remote = PurePosixPath(remote_path)
    base = PurePosixPath(source.directory)
    if remote.is_absolute() or ".." in remote.parts or not remote.is_relative_to(base):
        raise FetchError(f"refusing path outside {source.directory!r}: {remote_path!r}")
    relative = remote.relative_to(base)
    if not relative.parts:
        raise FetchError(f"expected a file inside {source.directory!r}, got {remote_path!r}")
    return model_directory(source, third_party_dir).joinpath(*relative.parts)


def _http_get(url: str, *, token: str | None = None) -> bytes:
    """Downloads a URL with a timeout and a bounded number of retries.

    Client errors (HTTP 4xx) fail at once; server errors and connection
    problems are retried.

    Args:
        url: HTTPS URL to download.
        token: Optional GitHub token, sent as a bearer token to the first host
            only, never to the target of a redirect.

    Returns:
        The response body.

    Raises:
        FetchError: If the request fails for good.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code in HTTP_RATE_LIMIT_CODES:
                raise FetchError(
                    f"{url}: HTTP {err.code}; this is usually the GitHub API rate limit, "
                    f"set {TOKEN_ENV_VAR} to raise it"
                ) from err
            if err.code < HTTP_SERVER_ERROR_MIN or attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: HTTP {err.code} {err.reason}") from err
            logger.warning("%s: HTTP %d, retrying (%d/%d)", url, err.code, attempt, MAX_ATTEMPTS)
        except (OSError, http.client.HTTPException) as err:
            # Covers refused and dropped connections, timeouts and truncated bodies.
            if attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: {type(err).__name__}: {err}") from err
            logger.warning("%s: %r, retrying (%d/%d)", url, err, attempt, MAX_ATTEMPTS)
        time.sleep(RETRY_DELAY_S)
    raise AssertionError("unreachable: the loop returns or raises")


def _parse_listing(body: bytes, url: str) -> list[tuple[str, str, str]]:
    """Parses a GitHub directory listing into ``(type, path, sha)`` entries.

    Raises:
        FetchError: If the response is not a list of entries with string fields.
    """
    try:
        entries = json.loads(body)
    except ValueError as err:
        raise FetchError(f"{url}: response is not valid JSON") from err
    if not isinstance(entries, list):
        raise FetchError(f"{url}: expected a directory listing")
    parsed = []
    for entry in entries:
        fields = (
            tuple(entry.get(key) for key in ("type", "path", "sha"))
            if isinstance(entry, dict)
            else (None,)
        )
        if not all(isinstance(value, str) for value in fields):
            raise FetchError(f"{url}: malformed entry in the directory listing: {entry!r}")
        parsed.append(fields)
    return parsed


def list_remote_files(source: ModelSourceConfig, *, token: str | None = None) -> list[RemoteFile]:
    """Lists all files of the model directory at the pinned commit.

    Args:
        source: Origin of the model files.
        token: Optional GitHub token for the API calls.

    Returns:
        The files of the directory and its subdirectories, sorted by path.

    Raises:
        FetchError: If the listing fails, is malformed or holds an unsupported entry.
    """
    files: list[RemoteFile] = []
    pending = [source.directory]
    while pending:
        directory = pending.pop()
        url = (
            f"{GITHUB_API_URL}/repos/{source.repository}/contents/"
            f"{urllib.parse.quote(directory)}?ref={source.commit}"
        )
        for entry_type, path, sha in _parse_listing(_http_get(url, token=token), url):
            if entry_type == "dir":
                pending.append(path)
            elif entry_type == "file":
                files.append(RemoteFile(path=path, blob_sha1=sha))
            else:
                raise FetchError(f"unsupported entry type {entry_type!r}: {path}")
    return sorted(files, key=lambda file: file.path)


def _write_atomically(path: Path, content: bytes) -> None:
    """Writes a file through a temporary file so no partial file is left behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _warn_about_stale_files(directory: Path, expected: set[Path]) -> None:
    """Warns about local files that are not part of the pinned commit."""
    stale = sorted(path for path in directory.rglob("*") if path.is_file() and path not in expected)
    for path in stale:
        logger.warning("not part of the pinned commit, remove it by hand: %s", path)


def fetch_model(
    source: ModelSourceConfig, third_party_dir: Path, *, token: str | None = None
) -> Path:
    """Downloads the model directory and verifies every file.

    Files that exist locally but not in the pinned commit are reported with a
    warning and left in place.

    Args:
        source: Origin of the model files.
        third_party_dir: Root directory for downloaded third-party files.
        token: Optional GitHub token for the API calls.

    Returns:
        The local model directory.

    Raises:
        FetchError: If a file cannot be downloaded or fails verification.
    """
    remote_files = list_remote_files(source, token=token)
    if not remote_files:
        raise FetchError(f"{source.repository}@{source.commit}: {source.directory} has no files")

    downloaded = 0
    destinations: set[Path] = set()
    for remote in remote_files:
        destination = destination_for(remote.path, source, third_party_dir)
        destinations.add(destination)
        if destination.is_file() and git_blob_sha1(destination.read_bytes()) == remote.blob_sha1:
            continue
        url = (
            f"{GITHUB_RAW_URL}/{source.repository}/{source.commit}/"
            f"{urllib.parse.quote(remote.path)}"
        )
        content = _http_get(url)
        actual = git_blob_sha1(content)
        if actual != remote.blob_sha1:
            raise FetchError(
                f"{remote.path}: hash mismatch, expected {remote.blob_sha1}, got {actual}"
            )
        _write_atomically(destination, content)
        downloaded += 1
        logger.info("downloaded %s", remote.path)

    logger.info(
        "%d file(s) downloaded, %d already up to date", downloaded, len(remote_files) - downloaded
    )
    directory = model_directory(source, third_party_dir)
    _warn_about_stale_files(directory, destinations)
    return directory


def _download_to(url: str, target: Path, sha256: str) -> None:
    """Downloads a URL into a file, in chunks, with the retries of ``_http_get``.

    The file is written next to its place and moved there only once its
    SHA-256 is the one expected, so that a failure, a body cut short among
    them, leaves no file; a body with another digest is fetched again.

    Args:
        url: HTTPS URL to download.
        target: The file to write.
        sha256: The SHA-256 that the file must have, in hex.

    Raises:
        FetchError: If the download fails for good, or its digest differs
            in every attempt.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with (
                urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response,
                temporary.open("wb") as sink,
            ):
                while chunk := response.read(DOWNLOAD_CHUNK):
                    sink.write(chunk)
            # A connection that drops may end the body early without an error.
            actual = sha256_of(temporary)
            if actual == sha256:
                os.replace(temporary, target)
                return
            temporary.unlink()
            if attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: sha256 {actual} in every attempt, expected {sha256}")
            logger.warning("%s: sha256 %s, retrying (%d/%d)", url, actual, attempt, MAX_ATTEMPTS)
        except urllib.error.HTTPError as err:
            temporary.unlink(missing_ok=True)
            if err.code < HTTP_SERVER_ERROR_MIN or attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: HTTP {err.code} {err.reason}") from err
            logger.warning("%s: HTTP %d, retrying (%d/%d)", url, err.code, attempt, MAX_ATTEMPTS)
        except (OSError, http.client.HTTPException) as err:
            temporary.unlink(missing_ok=True)
            if attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: {type(err).__name__}: {err}") from err
            logger.warning("%s: %r, retrying (%d/%d)", url, err, attempt, MAX_ATTEMPTS)
        except FetchError:
            raise
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        time.sleep(RETRY_DELAY_S)
    raise AssertionError("unreachable: the loop returns or raises")


def fetch_release(
    config: ReleaseConfig,
    assets: Sequence[str],
    runs_dir: Path,
    release_dir: Path,
    from_dir: Path | None = None,
) -> list[Path]:
    """Downloads archives of a release, checks them and unpacks them into the runs.

    Args:
        config: The release.
        assets: The archives, among ``ASSET_NAMES``.
        runs_dir: Folder of all runs.
        release_dir: Folder of all releases; an archive is kept in
            ``v<version>`` in it, and taken from there if it is there.
        from_dir: A folder to take the archives from instead of the web.

    Returns:
        The files written into the runs.

    Raises:
        FetchError: If the config pins no digest for an archive, an archive
            cannot be had, or its digest differs.
        ReleaseError: If an archive cannot be unpacked, such as when one of
            its files exists already with other bytes.
    """
    written: list[Path] = []
    for name in assets:
        asset = getattr(config.assets, name)
        if asset.sha256 is None:
            raise FetchError(f"{asset.file}: the release config pins no sha256 yet")
        if from_dir is not None:
            path = from_dir / asset.file
            if not path.is_file():
                raise FetchError(f"{path} does not exist")
        else:
            path = release_dir / f"v{config.version}" / asset.file
            if not path.is_file():
                logger.info("downloading %s", asset.file)
                _download_to(f"{config.download_url}/{asset.file}", path, asset.sha256)
        actual = sha256_of(path)
        if actual != asset.sha256:
            raise FetchError(
                f"{path}: sha256 {actual}, the release pins {asset.sha256}; "
                f"delete the file and fetch it again"
            )
        if archive_present(path, runs_dir):
            logger.info("%s: every file is in %s already", asset.file, runs_dir)
            continue
        files = unpack_archive(path, runs_dir)
        logger.info("%s: %d files unpacked into %s", asset.file, len(files), runs_dir)
        written += files
    return written


def main(argv: list[str] | None = None) -> int:
    """Fetches the model of one robot config, or archives of a release.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--robot-config",
        type=Path,
        default=DEFAULT_ROBOT_CONFIG,
        help="robot config with the model_source to fetch (default: %(default)s)",
    )
    source.add_argument("--release", type=Path, help="release config: fetch its archives")
    parser.add_argument(
        "--assets",
        nargs="+",
        choices=ASSET_NAMES,
        help="with --release: archives of the release to fetch (default: models)",
    )
    parser.add_argument("--from-dir", type=Path, help="with --release: folder of the archives")
    parser.add_argument("--runs-dir", type=Path, help="with --release: folder of all runs (runs/)")
    args = parser.parse_args(argv)
    release_options = [args.assets, args.from_dir, args.runs_dir]
    if args.release is None and any(option is not None for option in release_options):
        parser.error("--assets, --from-dir and --runs-dir go with --release")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.release is not None:
        assets = args.assets or list(DEFAULT_RELEASE_ASSETS)
        runs_dir = args.runs_dir or RUNS_DIR
        try:
            release = load_config(args.release, ReleaseConfig)
            fetch_release(release, assets, runs_dir, RELEASE_DIR, args.from_dir)
        except (ConfigError, FetchError, ReleaseError, OSError) as err:
            logger.error("error: %s", err)
            return 1
        logger.info("release %s ready in %s", release.version, runs_dir)
        return 0

    try:
        robot = load_config(args.robot_config, RobotConfig)
        directory = fetch_model(
            robot.model_source, THIRD_PARTY_DIR, token=os.environ.get(TOKEN_ENV_VAR)
        )
    except (ConfigError, FetchError, OSError) as err:
        logger.error("error: %s", err)
        return 1

    mjcf_path = REPO_ROOT / robot.mjcf_path
    if not mjcf_path.is_file():
        logger.error("error: %s was fetched but %s does not exist", directory, mjcf_path)
        return 1
    logger.info("model ready: %s", mjcf_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
