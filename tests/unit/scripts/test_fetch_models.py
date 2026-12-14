"""Tests of scripts/fetch_models.py with the network replaced by a fake."""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from movefree.bench.release import Member, sha256_of, write_archive
from movefree.config import ModelSourceConfig, ReleaseConfig, load_config

COMMIT = "0123456789abcdef0123456789abcdef01234567"
SOURCE = ModelSourceConfig(repository="owner/models", commit=COMMIT, directory="arm")

REMOTE_CONTENT = {
    "arm/arm.xml": b"<mujoco/>\n",
    "arm/LICENSE": b"license text\n",
    "arm/assets/link.obj": b"v 0 0 0\n",
}


@pytest.fixture(scope="module")
def fetch_models(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("fetch_models")


class FakeGitHub:
    """Serves the contents API and raw files of one small repository."""

    def __init__(self, module: ModuleType, content: dict[str, bytes]) -> None:
        self._module = module
        self.content = dict(content)
        self.requested: list[str] = []
        self.api_tokens: list[str | None] = []

    def get(self, url: str, *, token: str | None = None) -> bytes:
        self.requested.append(url)
        api_prefix = f"{self._module.GITHUB_API_URL}/repos/{SOURCE.repository}/contents/"
        raw_prefix = f"{self._module.GITHUB_RAW_URL}/{SOURCE.repository}/{COMMIT}/"
        if url.startswith(api_prefix):
            directory, _, query = url.removeprefix(api_prefix).partition("?")
            assert query == f"ref={COMMIT}"
            self.api_tokens.append(token)
            return json.dumps(self._listing(directory)).encode()
        assert url.startswith(raw_prefix), url
        assert token is None, "the token must not be sent to the raw file host"
        return self.content[url.removeprefix(raw_prefix)]

    def _listing(self, directory: str) -> list[dict[str, str]]:
        entries: dict[str, dict[str, str]] = {}
        for path, content in self.content.items():
            if not path.startswith(f"{directory}/"):
                continue
            child = path.removeprefix(f"{directory}/").split("/")[0]
            child_path = f"{directory}/{child}"
            if child_path == path:
                sha = self._module.git_blob_sha1(content)
                entries[child] = {"type": "file", "path": path, "sha": sha}
            else:
                entries[child] = {"type": "dir", "path": child_path, "sha": "tree"}
        return list(entries.values())


@pytest.fixture
def github(fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    fake = FakeGitHub(fetch_models, REMOTE_CONTENT)
    monkeypatch.setattr(fetch_models, "_http_get", fake.get)
    return fake


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"", "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
        (b"hello\n", "ce013625030ba8dba906f756967f9e9ca394464a"),
    ],
)
def test_git_blob_sha1_matches_git(fetch_models: ModuleType, content: bytes, expected: str) -> None:
    assert fetch_models.git_blob_sha1(content) == expected


def test_destination_mirrors_the_repository_layout(
    fetch_models: ModuleType, tmp_path: Path
) -> None:
    destination = fetch_models.destination_for("arm/assets/link.obj", SOURCE, tmp_path)

    assert destination == tmp_path / "models" / "arm" / "assets" / "link.obj"


@pytest.mark.parametrize(
    "remote_path",
    ["other/file.xml", "arm/../../escape.xml", "/etc/passwd", "arm", "armature/file.xml"],
)
def test_destination_outside_the_model_directory_is_refused(
    fetch_models: ModuleType, tmp_path: Path, remote_path: str
) -> None:
    with pytest.raises(fetch_models.FetchError):
        fetch_models.destination_for(remote_path, SOURCE, tmp_path)


def test_list_remote_files_walks_subdirectories(
    fetch_models: ModuleType, github: FakeGitHub
) -> None:
    files = fetch_models.list_remote_files(SOURCE)

    assert [file.path for file in files] == sorted(REMOTE_CONTENT)
    assert all(
        file.blob_sha1 == fetch_models.git_blob_sha1(REMOTE_CONTENT[file.path]) for file in files
    )


def test_fetch_model_downloads_every_file(
    fetch_models: ModuleType, github: FakeGitHub, tmp_path: Path
) -> None:
    directory = fetch_models.fetch_model(SOURCE, tmp_path, token="secret")

    assert directory == tmp_path / "models" / "arm"
    for path, content in REMOTE_CONTENT.items():
        assert (tmp_path / "models" / path).read_bytes() == content
    assert github.api_tokens == ["secret", "secret"]
    assert not list(tmp_path.rglob("*.tmp"))


def test_downloaded_files_get_the_default_permissions(
    fetch_models: ModuleType, github: FakeGitHub, tmp_path: Path
) -> None:
    previous = os.umask(0o022)
    try:
        fetch_models.fetch_model(SOURCE, tmp_path)
    finally:
        os.umask(previous)

    mode = (tmp_path / "models" / "arm" / "arm.xml").stat().st_mode & 0o777
    assert mode == 0o644


def test_fetch_model_warns_about_files_outside_the_pinned_commit(
    fetch_models: ModuleType,
    github: FakeGitHub,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stale = tmp_path / "models" / "arm" / "assets" / "old.obj"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")

    with caplog.at_level(logging.WARNING, logger="fetch_models"):
        fetch_models.fetch_model(SOURCE, tmp_path)

    warnings = [record.getMessage() for record in caplog.records]
    assert warnings == [f"not part of the pinned commit, remove it by hand: {stale}"]
    assert stale.exists()


def test_fetch_model_skips_intact_files_and_restores_changed_ones(
    fetch_models: ModuleType, github: FakeGitHub, tmp_path: Path
) -> None:
    fetch_models.fetch_model(SOURCE, tmp_path)
    (tmp_path / "models" / "arm" / "arm.xml").write_bytes(b"corrupted")
    github.requested.clear()

    fetch_models.fetch_model(SOURCE, tmp_path)

    raw_requests = [url for url in github.requested if fetch_models.GITHUB_RAW_URL in url]
    assert raw_requests == [f"{fetch_models.GITHUB_RAW_URL}/owner/models/{COMMIT}/arm/arm.xml"]
    assert (tmp_path / "models" / "arm" / "arm.xml").read_bytes() == REMOTE_CONTENT["arm/arm.xml"]


def test_fetch_model_rejects_content_with_a_wrong_hash(
    fetch_models: ModuleType, github: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tampered(url: str, *, token: str | None = None) -> bytes:
        body = github.get(url, token=token)
        return b"tampered" if url.endswith("arm.xml") else body

    monkeypatch.setattr(fetch_models, "_http_get", tampered)

    with pytest.raises(fetch_models.FetchError, match="arm/arm.xml: hash mismatch"):
        fetch_models.fetch_model(SOURCE, tmp_path)
    assert not (tmp_path / "models" / "arm" / "arm.xml").exists()


def test_fetch_model_rejects_an_empty_directory(
    fetch_models: ModuleType, github: FakeGitHub, tmp_path: Path
) -> None:
    github.content.clear()

    with pytest.raises(fetch_models.FetchError, match="has no files"):
        fetch_models.fetch_model(SOURCE, tmp_path)


def test_unsupported_entry_type_is_rejected(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing = [{"type": "symlink", "path": "arm/link", "sha": "x"}]
    monkeypatch.setattr(
        fetch_models, "_http_get", lambda url, *, token=None: json.dumps(listing).encode()
    )

    with pytest.raises(fetch_models.FetchError, match="unsupported entry type 'symlink'"):
        fetch_models.list_remote_files(SOURCE)


@pytest.mark.parametrize(
    "body",
    [
        b"<html>not json</html>",
        b'{"message": "not a list"}',
        b'["just a string"]',
        b'[{"type": "file", "path": "arm/arm.xml"}]',
        b'[{"type": "file", "path": 5, "sha": "x"}]',
    ],
)
def test_malformed_listing_is_rejected(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    monkeypatch.setattr(fetch_models, "_http_get", lambda url, *, token=None: body)

    with pytest.raises(fetch_models.FetchError):
        fetch_models.list_remote_files(SOURCE)


class FakeResponse:
    """Stands in for the object returned by ``urllib.request.urlopen``."""

    def __init__(self, body: bytes | Exception) -> None:
        self._body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeUrlopen:
    """Replays a list of outcomes: an exception to raise or a response."""

    def __init__(self, outcomes: list[FakeResponse | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[urllib.request.Request] = []
        self.timeouts: list[float] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        self.requests.append(request)
        self.timeouts.append(timeout)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "reason", None, None)


@pytest.fixture
def sleeps(fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(fetch_models.time, "sleep", recorded.append)
    return recorded


def install_urlopen(
    fetch_models: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[FakeResponse | Exception],
) -> FakeUrlopen:
    fake = FakeUrlopen(outcomes)
    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", fake)
    return fake


def test_http_get_returns_the_body_and_keeps_the_token_off_redirects(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    urlopen = install_urlopen(fetch_models, monkeypatch, [FakeResponse(b"body")])

    assert fetch_models._http_get("https://example.invalid/x", token="secret") == b"body"

    (request,) = urlopen.requests
    assert request.get_header("User-agent") == fetch_models.USER_AGENT
    assert request.unredirected_hdrs == {"Authorization": "Bearer secret"}
    assert "Authorization" not in request.headers
    assert urlopen.timeouts == [fetch_models.HTTP_TIMEOUT_S]
    assert sleeps == []


def test_http_get_sends_no_authorization_without_a_token(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    urlopen = install_urlopen(fetch_models, monkeypatch, [FakeResponse(b"body")])

    fetch_models._http_get("https://example.invalid/x")

    assert not urlopen.requests[0].has_header("Authorization")


@pytest.mark.parametrize(
    "failure",
    [
        http_error(500),
        urllib.error.URLError("connection refused"),
        TimeoutError("timed out"),
        http.client.RemoteDisconnected("closed without a response"),
        FakeResponse(http.client.IncompleteRead(b"partial", 90)),
    ],
)
def test_http_get_retries_transient_failures(
    fetch_models: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    sleeps: list[float],
    failure: FakeResponse | Exception,
) -> None:
    urlopen = install_urlopen(fetch_models, monkeypatch, [failure, failure, FakeResponse(b"ok")])

    assert fetch_models._http_get("https://example.invalid/x") == b"ok"
    assert len(urlopen.requests) == fetch_models.MAX_ATTEMPTS
    assert sleeps == [fetch_models.RETRY_DELAY_S] * (fetch_models.MAX_ATTEMPTS - 1)


@pytest.mark.parametrize(
    "failure",
    [http_error(503), FakeResponse(http.client.IncompleteRead(b"partial", 90))],
)
def test_http_get_gives_up_after_the_last_attempt(
    fetch_models: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    sleeps: list[float],
    failure: FakeResponse | Exception,
) -> None:
    urlopen = install_urlopen(fetch_models, monkeypatch, [failure] * fetch_models.MAX_ATTEMPTS)

    with pytest.raises(fetch_models.FetchError, match=r"https://example\.invalid/x: "):
        fetch_models._http_get("https://example.invalid/x")
    assert len(urlopen.requests) == fetch_models.MAX_ATTEMPTS


def test_http_get_does_not_retry_a_client_error(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    urlopen = install_urlopen(fetch_models, monkeypatch, [http_error(404)])

    with pytest.raises(fetch_models.FetchError, match="HTTP 404"):
        fetch_models._http_get("https://example.invalid/x")
    assert len(urlopen.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("code", [403, 429])
def test_http_get_explains_the_rate_limit(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, sleeps: list[float], code: int
) -> None:
    urlopen = install_urlopen(fetch_models, monkeypatch, [http_error(code)])

    with pytest.raises(fetch_models.FetchError, match=f"HTTP {code}.*set GITHUB_TOKEN"):
        fetch_models._http_get("https://example.invalid/x")
    assert len(urlopen.requests) == 1


ROBOT_YAML = f"""\
name: arm
mjcf_path: third_party/models/arm/{{mjcf_name}}
model_source:
  repository: {SOURCE.repository}
  commit: {COMMIT}
  directory: {SOURCE.directory}
base_body: base
mount_bodies: []
collision:
  cylinders_as_capsules: false
reachability:
  joint_count: 1
  max_cell_size: 0.02
end_effector_site: tool
joints:
  - name: joint_1
    position_min: -1.0
    position_max: 1.0
    velocity_max: 2.0
    acceleration_max: 4.0
    start_goal_min: -1.0
    start_goal_max: 1.0
"""


@pytest.fixture
def workspace(fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Points the script at an empty repository root."""
    monkeypatch.setattr(fetch_models, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_models, "THIRD_PARTY_DIR", tmp_path / "third_party")
    monkeypatch.delenv(fetch_models.TOKEN_ENV_VAR, raising=False)
    return tmp_path


def write_robot_config(workspace: Path, mjcf_name: str = "arm.xml") -> Path:
    path = workspace / "robot.yaml"
    path.write_text(ROBOT_YAML.format(mjcf_name=mjcf_name), encoding="utf-8")
    return path


def test_main_fetches_the_model_of_the_given_config(
    fetch_models: ModuleType, github: FakeGitHub, workspace: Path
) -> None:
    config = write_robot_config(workspace)

    assert fetch_models.main(["--robot-config", str(config)]) == 0
    model_dir = workspace / "third_party" / "models" / "arm"
    assert (model_dir / "arm.xml").read_bytes() == REMOTE_CONTENT["arm/arm.xml"]
    assert (model_dir / "LICENSE").is_file()
    assert github.api_tokens == [None, None]


def test_main_passes_the_token_from_the_environment(
    fetch_models: ModuleType,
    github: FakeGitHub,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(fetch_models.TOKEN_ENV_VAR, "from-env")

    assert fetch_models.main(["--robot-config", str(write_robot_config(workspace))]) == 0
    assert github.api_tokens == ["from-env", "from-env"]


def test_main_fails_when_the_configured_mjcf_is_not_in_the_model(
    fetch_models: ModuleType, github: FakeGitHub, workspace: Path
) -> None:
    config = write_robot_config(workspace, mjcf_name="other.xml")

    assert fetch_models.main(["--robot-config", str(config)]) == 1


def test_main_fails_on_a_fetch_error(
    fetch_models: ModuleType, github: FakeGitHub, workspace: Path
) -> None:
    github.content.clear()

    assert fetch_models.main(["--robot-config", str(write_robot_config(workspace))]) == 1


def test_main_fails_on_an_invalid_config(fetch_models: ModuleType, workspace: Path) -> None:
    config = workspace / "robot.yaml"
    config.write_text("name: arm\n", encoding="utf-8")

    assert fetch_models.main(["--robot-config", str(config)]) == 1


# The archives of a release.

RUN = "2026-01-01_0000_final_cvae_s0"
RELEASE_FILES = {f"{RUN}/checkpoint.pt": b"model" * 1000, f"{RUN}/config.yaml": b"script: x\n"}


def write_archive_of(folder: Path, files: dict[str, bytes]) -> Path:
    source = folder / "source"
    for name, data in files.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(data)
    archive = folder / "assets" / "models.zip"
    write_archive(archive, [Member(name, source / name) for name in files])
    return archive


def write_release(tmp_path: Path, pinned: bool = True) -> tuple[Path, Path]:
    """An archive of models in a folder, and a release config that pins it (or not)."""
    archive = write_archive_of(tmp_path, RELEASE_FILES)
    digest = sha256_of(archive) if pinned else None
    assets = {
        name: {"file": f"{name}.zip", "sha256": digest if name == "models" else None}
        for name in ("models", "runs", "paths", "report")
    }
    config = {
        "version": "1.0.0",
        "download_url": "https://example.invalid/download/v1.0.0",
        "report_config": "configs/report/final.yaml",
        "report_run": "2026-01-03_0000_final_report",
        "figures_run": "2026-01-03_0100_results_figures",
        "path_quality_run": "2026-01-03_0200_path_quality",
        "models": [RUN],
        "left_out": ["checkpoint_last.pt"],
        "assets": assets,
    }
    path = tmp_path / "release.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path, archive.parent


def release_args(config: Path, runs: Path, *more: str) -> list[str]:
    return ["--release", str(config), "--runs-dir", str(runs), *more]


@pytest.fixture
def release_dir(fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    folder = tmp_path / "data" / "release"
    monkeypatch.setattr(fetch_models, "RELEASE_DIR", folder)
    return folder


def test_main_unpacks_the_models_of_a_release_from_a_folder_and_skips_them_after(
    fetch_models: ModuleType, release_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config, folder = write_release(tmp_path)
    runs = tmp_path / "runs"

    assert fetch_models.main(release_args(config, runs, "--from-dir", str(folder))) == 0
    for name, data in RELEASE_FILES.items():
        assert (runs / name).read_bytes() == data
    # The archive taken from a folder is not copied; a second fetch finds the files there.
    assert not release_dir.exists()
    with caplog.at_level(logging.INFO):
        assert fetch_models.main(release_args(config, runs, "--from-dir", str(folder))) == 0
    assert "already" in caplog.text


def test_an_archive_that_is_not_pinned_is_refused(
    fetch_models: ModuleType, release_dir: Path, tmp_path: Path
) -> None:
    config, folder = write_release(tmp_path, pinned=False)

    with pytest.raises(fetch_models.FetchError, match="pins no sha256"):
        fetch_models.fetch_release(
            load_config(config, ReleaseConfig), ["models"], tmp_path / "runs", release_dir, folder
        )


def test_a_valid_archive_with_another_digest_is_refused_and_not_unpacked(
    fetch_models: ModuleType, release_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config, _ = write_release(tmp_path / "pinned")
    other = write_archive_of(tmp_path / "other", RELEASE_FILES | {f"{RUN}/config.yaml": b"y"})
    runs = tmp_path / "runs"

    with caplog.at_level(logging.ERROR):
        assert fetch_models.main(release_args(config, runs, "--from-dir", str(other.parent))) == 1
    assert "sha256" in caplog.text
    assert not runs.exists()
    assert fetch_models.main(release_args(config, runs, "--from-dir", str(tmp_path))) == 1


def test_a_kept_archive_with_another_digest_is_refused_without_a_download(
    fetch_models: ModuleType,
    release_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, _ = write_release(tmp_path / "pinned")
    other = write_archive_of(tmp_path / "other", RELEASE_FILES | {f"{RUN}/config.yaml": b"y"})
    (release_dir / "v1.0.0").mkdir(parents=True)
    (release_dir / "v1.0.0" / "models.zip").write_bytes(other.read_bytes())
    monkeypatch.setattr(fetch_models, "_download_to", pytest.fail)

    assert fetch_models.main(release_args(config, tmp_path / "runs")) == 1
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("mine", [b"mine", b"script: y\n"], ids=["other size", "same size"])
def test_main_never_overwrites_a_file_of_a_run(
    fetch_models: ModuleType, release_dir: Path, tmp_path: Path, mine: bytes
) -> None:
    config, folder = write_release(tmp_path)
    runs = tmp_path / "runs"
    (runs / RUN).mkdir(parents=True)
    (runs / RUN / "config.yaml").write_bytes(mine)

    assert fetch_models.main(release_args(config, runs, "--from-dir", str(folder))) == 1
    assert (runs / RUN / "config.yaml").read_bytes() == mine
    assert not (runs / RUN / "checkpoint.pt").exists()


def test_main_downloads_an_archive_once_and_keeps_it(
    fetch_models: ModuleType,
    release_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, folder = write_release(tmp_path)
    calls: list[tuple[str, str]] = []

    def download(url: str, target: Path, sha256: str) -> None:
        calls.append((url, sha256))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((folder / "models.zip").read_bytes())

    monkeypatch.setattr(fetch_models, "_download_to", download)

    assert fetch_models.main(release_args(config, tmp_path / "runs")) == 0
    assert fetch_models.main(release_args(config, tmp_path / "again")) == 0
    assert calls == [
        ("https://example.invalid/download/v1.0.0/models.zip", sha256_of(folder / "models.zip"))
    ]
    assert (release_dir / "v1.0.0" / "models.zip").is_file()
    assert (tmp_path / "again" / RUN / "checkpoint.pt").is_file()


class StreamResponse:
    """A response that is read in chunks, then ends early or fails if told so."""

    def __init__(self, body: bytes, failure: BaseException | None = None) -> None:
        self._body = body
        self._failure = failure

    def __enter__(self) -> StreamResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, size: int) -> bytes:
        chunk, self._body = self._body[:size], self._body[size:]
        if not chunk and self._failure is not None:
            raise self._failure
        return chunk


BODY = b"x" * (2 * 2**20 + 5)
BODY_SHA256 = hashlib.sha256(BODY).hexdigest()


def test_download_retries_a_failed_or_cut_short_body_and_keeps_only_the_whole_one(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, sleeps: list[float], tmp_path: Path
) -> None:
    broken = StreamResponse(b"partial", http.client.IncompleteRead(b"", 10))
    # A connection that drops may end a body early without an error.
    short = StreamResponse(BODY[:100])
    urlopen = install_urlopen(
        fetch_models, monkeypatch, [http_error(503), broken, short, StreamResponse(BODY)]
    )
    monkeypatch.setattr(fetch_models, "MAX_ATTEMPTS", 4)
    target = tmp_path / "v1" / "models.zip"

    fetch_models._download_to("https://example.invalid/models.zip", target, BODY_SHA256)

    assert target.read_bytes() == BODY
    assert sorted(path.name for path in target.parent.iterdir()) == ["models.zip"]
    assert len(urlopen.requests) == 4
    assert len(sleeps) == 3


def test_download_that_never_has_the_digest_leaves_nothing(
    fetch_models: ModuleType, monkeypatch: pytest.MonkeyPatch, sleeps: list[float], tmp_path: Path
) -> None:
    attempts = fetch_models.MAX_ATTEMPTS
    install_urlopen(fetch_models, monkeypatch, [StreamResponse(b"short")] * attempts)
    target = tmp_path / "v1" / "models.zip"

    with pytest.raises(fetch_models.FetchError, match="in every attempt"):
        fetch_models._download_to("https://example.invalid/models.zip", target, BODY_SHA256)
    assert list(target.parent.iterdir()) == []


@pytest.mark.parametrize(
    "outcome",
    [http_error(404), StreamResponse(b"part", KeyboardInterrupt())],
    ids=["client error", "interrupted"],
)
def test_download_that_stops_leaves_nothing(
    fetch_models: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    sleeps: list[float],
    tmp_path: Path,
    outcome: object,
) -> None:
    install_urlopen(fetch_models, monkeypatch, [outcome])
    target = tmp_path / "v1" / "models.zip"

    with pytest.raises((fetch_models.FetchError, KeyboardInterrupt)):
        fetch_models._download_to("https://example.invalid/models.zip", target, BODY_SHA256)
    assert list(target.parent.iterdir()) == []
    assert sleeps == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--release", "a.yaml", "--robot-config", "b.yaml"],
        ["--from-dir", "x"],
        ["--assets", "runs"],
        ["--runs-dir", "runs"],
    ],
)
def test_release_options_go_with_release_only(
    fetch_models: ModuleType, arguments: list[str]
) -> None:
    with pytest.raises(SystemExit):
        fetch_models.main(arguments)
