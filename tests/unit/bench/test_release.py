"""Tests of the archives of a release: their members, their bytes, the scan and the unpacking."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from movefree.bench.release import (
    ZIP_DATE,
    Member,
    ReleaseError,
    archive_present,
    asset_members,
    find_markers,
    manifest,
    private_markers,
    sha256_of,
    training_runs_of,
    unpack_archive,
    write_archive,
)
from movefree.config import ASSET_NAMES, ReleaseConfig, from_dict

MODEL = "2026-01-01_0000_final_cvae_s0"
ABLATION = "2026-01-01_0100_final_cvae_scenes5000_s0"
EVALUATION = "2026-01-02_0000_final_test_il_s0"
FIRST = "2026-01-02_0100_reproduction_il"
REPEAT = "2026-01-02_0200_reproduction_repeat_il"
REPORT = "2026-01-03_0000_final_report"
FIGURES = "2026-01-03_0100_results_figures"
QUALITY = "2026-01-03_0200_path_quality"


def release(**changes: object) -> ReleaseConfig:
    data = {
        "version": "1.0.0",
        "download_url": "https://example.org/download/v1.0.0",
        "report_config": "configs/report/final.yaml",
        "report_run": REPORT,
        "figures_run": FIGURES,
        "path_quality_run": QUALITY,
        "models": [MODEL],
        "left_out": ["checkpoint_last.pt"],
        "assets": {name: {"file": f"{name}.zip"} for name in ASSET_NAMES},
    }
    return from_dict(ReleaseConfig, data | changes)


def make_run(runs_dir: Path, name: str, config: object, *files: str) -> None:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    for file in files:
        (run_dir / file).write_bytes(f"{name}/{file}".encode())


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    """A folder of all runs: two training runs, three evaluation runs and the outputs."""
    runs = tmp_path / "runs"
    for training in (MODEL, ABLATION):
        make_run(runs, training, {"script": "train.py"}, "checkpoint.pt", "checkpoint_last.pt")
    # The planner names its model as runs/<run>, an analysis as the run folder alone.
    make_run(
        runs,
        EVALUATION,
        {"planner": {"training_run": f"runs/{MODEL}"}, "models": [{"training_run": ABLATION}]},
        "metrics.json",
        "queries.jsonl",
        "paths.npz",
    )
    for name in (FIRST, REPEAT):
        make_run(runs, name, {"training_run": MODEL}, "queries.jsonl", "paths.npz")
    for name in (REPORT, FIGURES, QUALITY):
        make_run(runs, name, {"script": name}, "metrics.json")
    return runs


def names(members: list[Member]) -> list[str]:
    return [member.name for member in members]


def test_every_archive_holds_its_runs_and_no_file_twice(runs_dir: Path) -> None:
    members = asset_members(release(), runs_dir, [EVALUATION, FIRST, REPEAT], [FIRST, REPEAT])

    assert list(members) == list(ASSET_NAMES)
    assert names(members["models"]) == [f"{MODEL}/checkpoint.pt", f"{MODEL}/config.yaml"]
    # The runs of the report and the training runs that are not models; the stored paths
    # only of the reproduction pair, which the report compares.
    assert names(members["runs"]) == sorted(
        [
            f"{ABLATION}/checkpoint.pt",
            f"{ABLATION}/config.yaml",
            *(f"{EVALUATION}/{file}" for file in ("config.yaml", "metrics.json", "queries.jsonl")),
            *(f"{run}/{file}" for run in (FIRST, REPEAT) for file in ("config.yaml", "paths.npz")),
            *(f"{run}/queries.jsonl" for run in (FIRST, REPEAT)),
        ]
    )
    assert names(members["paths"]) == [
        f"{EVALUATION}/paths.npz",
        f"{QUALITY}/config.yaml",
        f"{QUALITY}/metrics.json",
    ]
    assert names(members["report"]) == [
        f"{REPORT}/config.yaml",
        f"{REPORT}/metrics.json",
        f"{FIGURES}/config.yaml",
        f"{FIGURES}/metrics.json",
    ]
    every = [name for archive in members.values() for name in names(archive)]
    assert len(every) == len(set(every))
    assert not any(name.endswith("checkpoint_last.pt") for name in every)
    member = members["models"][0]
    assert member.source == runs_dir / member.name


def test_a_release_whose_runs_do_not_fit_together_is_refused(runs_dir: Path) -> None:
    runs = [EVALUATION, FIRST, REPEAT]
    with pytest.raises(ReleaseError, match="no runs the report reads"):
        asset_members(release(models=[EVALUATION]), runs_dir, runs, [])
    with pytest.raises(ReleaseError, match="not runs of the report"):
        asset_members(release(), runs_dir, [EVALUATION], [FIRST])
    with pytest.raises(ReleaseError, match="two archives"):
        asset_members(release(report_run=EVALUATION), runs_dir, runs, [])
    with pytest.raises(ReleaseError, match="not a folder"):
        asset_members(release(), runs_dir, [*runs, "2026-01-09_0000_missing"], [])
    # A training run that the report also names itself, a model or not.
    for training in (MODEL, ABLATION):
        with pytest.raises(ReleaseError, match="two archives"):
            asset_members(release(), runs_dir, [*runs, training], [])
    (runs_dir / EVALUATION / "link").symlink_to(runs_dir / MODEL / "checkpoint.pt")
    with pytest.raises(ReleaseError, match="not a plain file"):
        asset_members(release(), runs_dir, runs, [])


def test_a_run_folder_that_is_a_link_is_refused(runs_dir: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    (runs_dir / FIRST).rename(elsewhere)
    (runs_dir / FIRST).symlink_to(elsewhere)

    with pytest.raises(ReleaseError, match="not a folder"):
        asset_members(release(), runs_dir, [EVALUATION, FIRST, REPEAT], [])


@pytest.mark.parametrize(
    "named", ["models/2026-01-01_0000_x", "runs/x", "/runs/2026-01-01_0000_x", ""]
)
def test_a_training_run_is_named_as_a_run_folder(tmp_path: Path, named: str) -> None:
    make_run(tmp_path, EVALUATION, {"planner": {"training_run": named}})
    with pytest.raises(ReleaseError, match="names the training run"):
        training_runs_of(tmp_path / EVALUATION)


def test_a_training_run_may_be_left_unnamed(tmp_path: Path) -> None:
    make_run(tmp_path, EVALUATION, {"planner": {"training_run": None}, "seed": 0})
    assert training_runs_of(tmp_path / EVALUATION) == set()


def test_an_archive_has_the_same_bytes_for_the_same_files(runs_dir: Path, tmp_path: Path) -> None:
    members = [
        Member(f"{MODEL}/checkpoint.pt", runs_dir / MODEL / "checkpoint.pt"),
        Member(f"{MODEL}/config.yaml", runs_dir / MODEL / "config.yaml"),
    ]
    first, second = tmp_path / "a" / "models.zip", tmp_path / "b" / "models.zip"
    write_archive(first, members)
    (runs_dir / MODEL / "config.yaml").touch()  # a newer time stamp changes nothing
    write_archive(second, list(reversed(members)))

    assert first.read_bytes() == second.read_bytes()
    assert sha256_of(first) == sha256_of(second)
    with zipfile.ZipFile(first) as archive:
        infos = archive.infolist()
    assert [info.filename for info in infos] == [member.name for member in members]
    assert {info.date_time for info in infos} == {ZIP_DATE}
    assert {stat.S_IMODE(info.external_attr >> 16) for info in infos} == {0o644}
    assert {info.create_system for info in infos} == {3}


def test_an_archive_gives_back_its_files_byte_for_byte(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run_dir = runs / MODEL
    run_dir.mkdir(parents=True)
    # More than one chunk of reading, and bytes that do not compress.
    data = np.random.default_rng(0).bytes(3 * 2**20 + 17)
    (run_dir / "checkpoint.pt").write_bytes(data)
    path = tmp_path / "models.zip"
    write_archive(path, [Member(f"{MODEL}/checkpoint.pt", run_dir / "checkpoint.pt")])
    unpacked = tmp_path / "unpacked"

    (target,) = unpack_archive(path, unpacked)

    assert target.read_bytes() == data
    assert sha256_of(target) == hashlib.sha256(data).hexdigest()
    assert sha256_of(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_manifest_names_every_file_with_its_size_and_digest(runs_dir: Path) -> None:
    source = runs_dir / MODEL / "config.yaml"
    record = manifest({"models": [Member(f"{MODEL}/config.yaml", source)], "runs": []})

    assert record == {
        "models": [
            {
                "path": f"{MODEL}/config.yaml",
                "bytes": len(source.read_bytes()),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        ],
        "runs": [],
    }


def test_an_archive_is_never_overwritten_nor_empty(runs_dir: Path, tmp_path: Path) -> None:
    member = Member(f"{MODEL}/config.yaml", runs_dir / MODEL / "config.yaml")
    path = tmp_path / "models.zip"
    write_archive(path, [member])
    before = path.read_bytes()
    with pytest.raises(ReleaseError, match="never overwritten"):
        write_archive(path, [member])
    assert path.read_bytes() == before
    with pytest.raises(ReleaseError, match="at least one file"):
        write_archive(tmp_path / "empty.zip", [])
    with pytest.raises(ReleaseError, match="each once"):
        write_archive(tmp_path / "twice.zip", [member, member])
    # A failure while writing leaves nothing; a draft left over is not overwritten.
    missing = Member(f"{MODEL}/gone.txt", runs_dir / MODEL / "gone.txt")
    with pytest.raises(FileNotFoundError):
        write_archive(tmp_path / "failed.zip", [member, missing])
    assert sorted(os.listdir(tmp_path)) == ["models.zip", "runs"]
    (tmp_path / "late.zip.part").write_bytes(b"draft")
    with pytest.raises(ReleaseError, match="did not finish"):
        write_archive(tmp_path / "late.zip", [member])
    assert (tmp_path / "late.zip.part").read_bytes() == b"draft"


def test_markers_are_found_in_a_file_and_inside_a_model_or_a_path_store() -> None:
    store = io.BytesIO()
    np.savez_compressed(store, note=np.array(b"written by Alice on Hostname"))

    assert find_markers("a.json", b'{"home": "/Users/alice/x"}', ["/Users/alice"]) == [
        "/Users/alice in a.json"
    ]
    # Compressed, the marker is only seen unpacked; the case does not matter.
    found = find_markers("run/paths.npz", store.getvalue(), ["alice", "hostname"])
    assert found == ["alice in run/paths.npz:note.npy", "hostname in run/paths.npz:note.npy"]
    assert find_markers("a.txt", b"nothing here", ["alice"]) == []
    with pytest.raises(ReleaseError, match="as an archive"):
        find_markers("model.pt", b"not a zip", ["alice"])


def test_the_markers_name_this_machine_and_its_user() -> None:
    markers = private_markers()

    assert str(Path.home()) in markers
    assert all(len(marker) >= 3 for marker in markers)


def archive_of(path: Path, files: dict[str, bytes], mode: int = 0o644) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(info, data)
    return path


def test_an_archive_is_unpacked_next_to_the_runs_there(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / EVALUATION).mkdir(parents=True)
    (runs / EVALUATION / "config.yaml").write_text("x", encoding="utf-8")
    path = archive_of(
        tmp_path / "a.zip", {f"{EVALUATION}/paths.npz": b"p", f"{MODEL}/checkpoint.pt": b"m"}
    )

    written = unpack_archive(path, runs)

    assert written == [runs / EVALUATION / "paths.npz", runs / MODEL / "checkpoint.pt"]
    assert (runs / MODEL / "checkpoint.pt").read_bytes() == b"m"
    assert (runs / EVALUATION / "config.yaml").read_text(encoding="utf-8") == "x"


def test_an_existing_file_is_never_overwritten_and_nothing_is_written(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / MODEL).mkdir(parents=True)
    (runs / MODEL / "checkpoint.pt").write_bytes(b"old")
    path = archive_of(
        tmp_path / "a.zip", {f"{EVALUATION}/paths.npz": b"p", f"{MODEL}/checkpoint.pt": b"new"}
    )

    with pytest.raises(ReleaseError, match="never overwritten"):
        unpack_archive(path, runs)
    assert (runs / MODEL / "checkpoint.pt").read_bytes() == b"old"
    assert not (runs / EVALUATION).exists()


@pytest.mark.parametrize(
    "name",
    [
        f"../{MODEL}/checkpoint.pt",
        f"{MODEL}/../../escape.txt",
        f"/{MODEL}/checkpoint.pt",
        f"{MODEL}\\checkpoint.pt",
        f"{MODEL}/sub\\x.pt",
        "checkpoint.pt",
        "not_a_run/checkpoint.pt",
    ],
)
def test_a_member_outside_a_run_folder_is_refused(tmp_path: Path, name: str) -> None:
    path = archive_of(tmp_path / "a.zip", {f"{MODEL}/config.yaml": b"c", name: b"x"})
    runs = tmp_path / "runs"

    with pytest.raises(ReleaseError, match="not a plain file of a run"):
        unpack_archive(path, runs)
    assert not runs.exists()


def test_a_link_in_an_archive_is_refused(tmp_path: Path) -> None:
    path = archive_of(tmp_path / "a.zip", {f"{MODEL}/link": b"/etc/passwd"}, stat.S_IFLNK | 0o777)

    with pytest.raises(ReleaseError, match="not a plain file of a run"):
        unpack_archive(path, tmp_path / "runs")


def test_a_file_twice_or_no_archive_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "twice.zip"
    with zipfile.ZipFile(path, "w") as archive, pytest.warns(UserWarning, match="Duplicate"):
        archive.writestr(f"{MODEL}/a.txt", b"1")
        archive.writestr(f"{MODEL}/a.txt", b"2")
    with pytest.raises(ReleaseError, match="twice"):
        unpack_archive(path, tmp_path / "runs")
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(ReleaseError, match="as an archive"):
        unpack_archive(tmp_path / "bad.zip", tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({f"{MODEL}/A.txt": b"1", f"{MODEL}/a.txt": b"2"}, "case is ignored"),
        ({f"{MODEL}/a": b"1", f"{MODEL}/a/b": b"2"}, "inside another"),
        ({}, "holds no file"),
    ],
)
def test_members_that_cannot_all_be_written_are_refused_before_any_is(
    tmp_path: Path, files: dict[str, bytes], message: str
) -> None:
    path = archive_of(tmp_path / "a.zip", files)

    with pytest.raises(ReleaseError, match=message):
        unpack_archive(path, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_a_folder_entry_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{MODEL}/", b"")
        archive.writestr(f"{MODEL}/a.txt", b"1")

    with pytest.raises(ReleaseError, match="is a folder"):
        unpack_archive(path, tmp_path / "runs")


def test_a_file_where_a_folder_of_a_member_goes_is_never_overwritten(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / MODEL).mkdir(parents=True)
    (runs / MODEL / "sub").write_bytes(b"old")
    path = archive_of(tmp_path / "a.zip", {f"{MODEL}/a.txt": b"1", f"{MODEL}/sub/b.txt": b"2"})

    with pytest.raises(ReleaseError, match="never overwritten"):
        unpack_archive(path, runs)
    assert not (runs / MODEL / "a.txt").exists()


def test_a_run_folder_that_links_out_of_the_runs_is_not_written_through(tmp_path: Path) -> None:
    runs, outside = tmp_path / "runs", tmp_path / "outside"
    runs.mkdir()
    outside.mkdir()
    (runs / MODEL).symlink_to(outside)
    path = archive_of(tmp_path / "a.zip", {f"{MODEL}/a.txt": b"1"})

    with pytest.raises(ReleaseError, match="outside"):
        unpack_archive(path, runs)
    assert list(outside.iterdir()) == []


def damaged(path: Path) -> Path:
    """The archive with a byte of the deflated data of its last member flipped."""
    with zipfile.ZipFile(path) as archive:
        info = archive.infolist()[-1]
    data = bytearray(path.read_bytes())
    start = info.header_offset + 30 + len(info.filename.encode())
    data[start + info.compress_size // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    return path


def written_archive(tmp_path: Path) -> Path:
    source = tmp_path / "source" / MODEL
    source.mkdir(parents=True)
    members = []
    for name in ("a.txt", "b.txt"):
        (source / name).write_bytes(np.random.default_rng(len(name)).bytes(4096) + name.encode())
        members.append(Member(f"{MODEL}/{name}", source / name))
    path = tmp_path / "models.zip"
    write_archive(path, members)
    return path


def test_a_damaged_member_keeps_nothing_of_the_archive(tmp_path: Path) -> None:
    path = damaged(written_archive(tmp_path))
    runs = tmp_path / "runs"

    with pytest.raises(ReleaseError, match="nothing was kept"):
        unpack_archive(path, runs)
    assert list((runs / MODEL).iterdir()) == []
    with pytest.raises(ReleaseError, match="as an archive"):
        archive_present(path, tmp_path / "source")


def test_an_interrupted_unpacking_keeps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = written_archive(tmp_path)
    runs = tmp_path / "runs"
    opened = zipfile.ZipFile.open

    def open_member(self: zipfile.ZipFile, name: object, *args: object, **kwargs: object) -> object:
        if getattr(name, "filename", name).endswith("b.txt"):
            raise KeyboardInterrupt
        return opened(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", open_member)

    with pytest.raises(KeyboardInterrupt):
        unpack_archive(path, runs)
    assert list((runs / MODEL).iterdir()) == []


def test_an_archive_is_present_only_if_every_file_is_there_with_its_bytes(tmp_path: Path) -> None:
    path = written_archive(tmp_path)
    runs = tmp_path / "runs"

    assert not archive_present(path, runs)
    unpack_archive(path, runs)
    assert archive_present(path, runs)
    data = (runs / MODEL / "a.txt").read_bytes()
    (runs / MODEL / "a.txt").write_bytes(bytes([data[0] ^ 1]) + data[1:])
    assert not archive_present(path, runs)
    (runs / MODEL / "a.txt").unlink()
    assert not archive_present(path, runs)


@pytest.mark.parametrize(
    ("files", "message"),
    [({"/etc/passwd": b"x"}, "not a plain file of a run"), ({}, "holds no file")],
)
def test_an_archive_is_checked_before_it_is_compared(
    tmp_path: Path, files: dict[str, bytes], message: str
) -> None:
    path = archive_of(tmp_path / "a.zip", files)

    with pytest.raises(ReleaseError, match=message):
        archive_present(path, tmp_path / "runs")
