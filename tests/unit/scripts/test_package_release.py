"""Tests of scripts/package_release.py on a small folder of runs."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from movefree.bench.release import ReleaseError, sha256_of
from movefree.bench.runs import GitState
from movefree.config import ASSET_NAMES, FinalReportConfig, ReleaseConfig, from_dict

MODEL = "2026-01-01_0000_final_cvae_s0"
EVALUATION = "2026-01-02_0000_final_test_il_s0"
REPORT = "2026-01-03_0000_final_report"
FIGURES = "2026-01-03_0100_results_figures"
QUALITY = "2026-01-03_0200_path_quality"


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("package_release")


def release(**pins: str) -> ReleaseConfig:
    return from_dict(
        ReleaseConfig,
        {
            "version": "1.0.0",
            "download_url": "https://example.org/download/v1.0.0",
            "report_config": "configs/report/final.yaml",
            "report_run": REPORT,
            "figures_run": FIGURES,
            "path_quality_run": QUALITY,
            "models": [MODEL],
            "left_out": ["checkpoint_last.pt"],
            "assets": {
                name: {"file": f"movefree-{name}.zip", "sha256": pins.get(name)}
                for name in ASSET_NAMES
            },
        },
    )


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    contents = {
        MODEL: ({"script": "train.py"}, ("checkpoint.pt", "checkpoint_last.pt")),
        EVALUATION: ({"planner": {"training_run": f"runs/{MODEL}"}}, ("paths.npz", "x.json")),
        REPORT: ({"script": "report"}, ("report.md",)),
        FIGURES: ({"script": "figures"}, ("success.png",)),
        QUALITY: ({"script": "quality"}, ("metrics.json",)),
    }
    for run, (config, files) in contents.items():
        (runs / run).mkdir(parents=True)
        (runs / run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        for file in files:
            path = runs / run / file
            if path.suffix in (".pt", ".npz"):
                # A model and a path store are ZIP archives, which the scan unpacks.
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr("data.pkl", f"{run}/{file}")
            else:
                path.write_bytes(f"{run}/{file}".encode())
    return runs


def package(
    script: ModuleType,
    runs_dir: Path,
    folder: Path,
    config: ReleaseConfig,
    modified: bool = False,
) -> Path:
    digest = "d1ff" if modified else None
    return script.package(
        config, [EVALUATION], [], runs_dir, folder, ["alice"], "c0ffee", modified, digest
    )


def test_a_release_holds_its_archives_their_digests_and_a_manifest(
    script: ModuleType, runs_dir: Path, tmp_path: Path
) -> None:
    target = package(script, runs_dir, tmp_path / "release", release())

    assert target == tmp_path / "release" / "v1.0.0"
    files = {f"movefree-{name}.zip" for name in ASSET_NAMES}
    assert {path.name for path in target.iterdir()} == files | {"SHA256SUMS", "manifest.json"}
    sums = dict(
        reversed(line.split("  "))
        for line in (target / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    )
    assert sums == {file: sha256_of(target / file) for file in files}
    record = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert record["git_commit"] == "c0ffee"
    assert (record["work_tree_modified"], record["work_tree_digest"]) == (False, None)
    assert [entry["path"] for entry in record["assets"]["models"]["members"]] == [
        f"{MODEL}/checkpoint.pt",
        f"{MODEL}/config.yaml",
    ]
    assert record["assets"]["paths"]["sha256"] == sums["movefree-paths.zip"]
    with zipfile.ZipFile(target / "movefree-paths.zip") as archive:
        assert archive.namelist() == [
            f"{EVALUATION}/paths.npz",
            f"{QUALITY}/config.yaml",
            f"{QUALITY}/metrics.json",
        ]


def test_the_same_runs_give_the_same_archives_and_match_their_pins(
    script: ModuleType, runs_dir: Path, tmp_path: Path
) -> None:
    first = package(script, runs_dir, tmp_path / "a", release())
    pins = {name: sha256_of(first / f"movefree-{name}.zip") for name in ASSET_NAMES}

    second = package(script, runs_dir, tmp_path / "b", release(**pins))

    assert (first / "SHA256SUMS").read_bytes() == (second / "SHA256SUMS").read_bytes()


def test_an_archive_that_differs_from_its_pin_leaves_no_release(
    script: ModuleType, runs_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ReleaseError, match="pins"):
        package(script, runs_dir, tmp_path / "release", release(models="0" * 64))
    assert list((tmp_path / "release").iterdir()) == []


def test_a_file_that_names_the_machine_stops_the_packing(
    script: ModuleType, runs_dir: Path, tmp_path: Path
) -> None:
    (runs_dir / EVALUATION / "x.json").write_text('{"home": "/Users/Alice"}', encoding="utf-8")

    with pytest.raises(ReleaseError, match="alice in"):
        package(script, runs_dir, tmp_path / "release", release())
    assert not (tmp_path / "release").exists()


def test_a_release_is_never_overwritten(script: ModuleType, runs_dir: Path, tmp_path: Path) -> None:
    target = package(script, runs_dir, tmp_path / "release", release())
    before = (target / "SHA256SUMS").read_bytes()

    with pytest.raises(ReleaseError, match="never overwritten"):
        package(script, runs_dir, tmp_path / "release", release())
    assert (target / "SHA256SUMS").read_bytes() == before
    (tmp_path / "other" / "v1.0.0.part").mkdir(parents=True)
    with pytest.raises(ReleaseError, match="did not finish"):
        package(script, runs_dir, tmp_path / "other", release())


def test_a_release_of_a_modified_tree_names_the_digest_of_its_changes(
    script: ModuleType, runs_dir: Path, tmp_path: Path
) -> None:
    target = package(script, runs_dir, tmp_path / "release", release(), modified=True)

    record = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert (record["work_tree_modified"], record["work_tree_digest"]) == (True, "d1ff")


def test_main_packs_the_runs_of_the_report_with_its_reproduction_pairs(
    script: ModuleType, runs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, repeat = "2026-01-02_0100_reproduction_il", "2026-01-02_0200_reproduction_repeat_il"
    for run in (first, repeat):
        (runs_dir / run).mkdir()
        (runs_dir / run / "config.yaml").write_text("seed: 0\n", encoding="utf-8")
        with zipfile.ZipFile(runs_dir / run / "paths.npz", "w") as archive:
            archive.writestr("data.npy", run)
    report = SimpleNamespace(reproduction=[SimpleNamespace(first=first, repeat=repeat)])
    loaded = {ReleaseConfig: release(), FinalReportConfig: report}
    monkeypatch.setattr(script, "load_config", lambda path, cls: loaded[cls])
    monkeypatch.setattr(script, "named_runs", lambda _: [EVALUATION, first, repeat])
    monkeypatch.setattr(script, "private_markers", lambda: ("alice",))
    state = GitState(commit="c0ffee", modified=True, digest="d1ff")
    monkeypatch.setattr(script, "git_state", lambda _: state)
    arguments = ["--config", "release.yaml", "--runs-dir", str(runs_dir)]

    assert script.main([*arguments, "--release-dir", str(tmp_path / "release")]) == 0
    target = tmp_path / "release" / "v1.0.0"
    record = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    # The paths of the reproduction pair go with the runs, the others with the paths.
    runs = [entry["path"] for entry in record["assets"]["runs"]["members"]]
    assert {f"{first}/paths.npz", f"{repeat}/paths.npz"} <= set(runs)
    assert f"{EVALUATION}/paths.npz" not in runs
    assert (record["git_commit"], record["work_tree_digest"]) == ("c0ffee", "d1ff")


def test_main_fails_and_writes_nothing_without_the_runs(
    script: ModuleType, repo_root: Path, tmp_path: Path
) -> None:
    arguments = [
        *("--config", str(repo_root / "configs" / "release" / "v1.0.0.yaml")),
        *("--runs-dir", str(tmp_path / "runs"), "--release-dir", str(tmp_path / "release")),
    ]

    assert script.main(arguments) == 1
    assert not (tmp_path / "release").exists()
