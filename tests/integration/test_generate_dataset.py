"""The dataset generation script end to end, on the UR5e with the shipped scene config."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from movefree.config import RobotConfig
from movefree.learning import load_split

# Six training scenes and three test scenes with two planner seeds each: 18 queries.
# The scenes are those of before phase 3, step 7, with the box at the middle of the
# direct motion: with the expert at the margin of the evaluation, every target of
# these scenes passes the check, which the test relies on (in the scenes of today one
# of the 18 does not, which is why datasets are planned at 0.02 m).
DATASET = {
    "robot": "robots/ur5e.yaml",
    "scenes": str(Path(__file__).resolve().parents[1] / "fixtures" / "scenes_middle.yaml"),
    "collision": "collision/checker.yaml",
    "planner": "planners/rrt_connect.yaml",
    "planner_seeds": 2,
    "checked_waypoints": 16,
    "expert_safety_margin": None,
    "splits": [
        {"name": "train", "first_scene_seed": 0, "scene_count": 6},
        {"name": "test", "first_scene_seed": 10, "scene_count": 3},
    ],
}


def run_script(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "generate_dataset.py"), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "dataset.yaml"
    path.write_text(yaml.safe_dump(DATASET), encoding="utf-8")
    return path


def test_dataset_is_generated_with_a_manifest_and_can_be_loaded(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path, config_file: Path
) -> None:
    data_dir = tmp_path / "data"

    done = run_script(
        repo_root,
        *("--config", str(config_file), "--name", "tiny", "--data-dir", str(data_dir)),
        *("--workers", "2"),
    )

    assert done.returncode == 0, done.stderr
    (dataset_dir,) = data_dir.iterdir()
    assert dataset_dir.name.endswith("_tiny")
    assert sorted(path.name for path in dataset_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "git_commit.txt",
        "manifest.json",
        "queries.jsonl",
        "test.npz",
        "train.npz",
    ]
    config = yaml.safe_load((dataset_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["script"] == "generate_dataset.py"
    assert config["dataset"]["checked_waypoints"] == 16
    assert config["dataset"]["expert_safety_margin"] is None
    assert config["planner_seeds"] == [0, 1]
    assert config["time_limit_applied"] is False
    # The configs that the dataset config names are stored with their content.
    assert config["scenes"]["obstacle"]["path_fraction"] == [{"min": 0.5, "max": 0.5}]
    assert config["planner"]["rrt_connect"]["max_iterations"] == 20000

    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["name"] == dataset_dir.name
    assert manifest["config"] == config
    assert manifest["git_commit"] == (dataset_dir / "git_commit.txt").read_text().split()[0]
    assert manifest["generation"]["resumed"] is False
    assert manifest["generation"]["wall_time_s"] > 0.0
    statistics = manifest["statistics"]
    assert statistics["queries"] == {"count": 18, "by_status": {"success": 18}, "paths": 18}
    assert sum(share["count"] for share in statistics["passages"].values()) == 18
    assert statistics["targets_free"]["fraction"] == 1.0
    # The expert planned with the margin of the evaluation, 1 cm, and its paths keep it.
    assert manifest["expert_safety_margin"] == manifest["evaluation_safety_margin"] == 0.01
    assert manifest["checked_waypoints"] == 16
    assert statistics["min_clearance_m"]["min"] >= 0.01
    assert statistics["path_length_ratio"]["median"] > 1.0
    assert 0.0 <= statistics["target_fraction_deviation"]["median"] <= 0.5
    assert manifest["splits"]["train"]["paths"] == 12
    assert manifest["splits"]["test"]["scene_seeds"] == {"first": 10, "count": 3}

    train = load_split(dataset_dir, "train", waypoints=16)
    test = load_split(dataset_dir, "test", waypoints=12, selection="one_per_class")
    assert train.inputs.shape == (12, 39)
    assert train.targets.shape == (12, 16, 6)
    assert test.targets.shape[1:] == (12, 6)
    # The files hold the waypoints of the paths, not targets of a fixed size.
    with np.load(dataset_dir / "train.npz") as stored:
        assert "targets" not in stored.files
        assert stored["waypoint_offsets"][-1] == len(stored["waypoints"])
    assert train.dataset_version == manifest["content_hash"]
    assert train.scene_seeds.tolist() == [seed for seed in range(6) for _ in range(2)]
    assert set(test.scene_seeds.tolist()) == {10, 11, 12}
    # A target runs from the start to the goal of its scene, which its input begins with.
    assert np.array_equal(train.targets[:, 0], train.inputs[:, :6])
    assert np.array_equal(train.targets[:, -1], train.inputs[:, 6:12])
    # No scene is in both splits.
    assert not set(train.scene_seeds.tolist()) & set(test.scene_seeds.tolist())


def test_expert_margin_changes_the_paths_but_not_the_scenes(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path, config_file: Path
) -> None:
    careful_file = tmp_path / "careful.yaml"
    careful_file.write_text(
        yaml.safe_dump(DATASET | {"expert_safety_margin": 0.02}), encoding="utf-8"
    )
    folders = {}
    for name, file in (("plain", config_file), ("careful", careful_file)):
        data_dir = tmp_path / name
        done = run_script(
            repo_root, "--config", str(file), "--name", name, "--data-dir", str(data_dir)
        )
        assert done.returncode == 0, done.stderr
        (folders[name],) = data_dir.iterdir()
    manifests = {
        name: json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for name, folder in folders.items()
    }
    plain, careful = manifests["plain"], manifests["careful"]

    assert (careful["expert_safety_margin"], careful["evaluation_safety_margin"]) == (0.02, 0.01)
    assert careful["content_hash"] != plain["content_hash"]
    # The paths of the careful expert keep 2 cm, those of the plain one come closer; every
    # target of the careful expert passes the check at the evaluation margin of 1 cm.
    assert careful["statistics"]["min_clearance_m"]["min"] >= 0.02
    assert plain["statistics"]["min_clearance_m"]["min"] < 0.02
    assert careful["statistics"]["targets_free"]["fraction"] == 1.0
    # The scenes are the same: every query that both solved has the same scene input.
    inputs = {}
    for name, folder in folders.items():
        lines = (folder / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        inputs[name] = {
            (query["scene_seed"], query["planner_seed"]): query["scene_input"]
            for query in map(json.loads, lines)
        }
    assert inputs["careful"] == inputs["plain"]
    # The scenes keep 2 cm at start and goal, so the careful expert refuses no query.
    assert set(careful["statistics"]["queries"]["by_status"]) == {"success"}


def test_interrupted_generation_is_resumed_and_gives_the_same_dataset(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path, config_file: Path
) -> None:
    arguments = ("--config", str(config_file), "--name", "tiny", "--workers", "2")
    reference_dir, data_dir = tmp_path / "reference", tmp_path / "data"
    for directory in (reference_dir, data_dir):
        done = run_script(repo_root, "--data-dir", str(directory), *arguments)
        assert done.returncode == 0, done.stderr
    (reference,) = reference_dir.iterdir()
    (dataset_dir,) = data_dir.iterdir()
    expected = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    first = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    # Two generations give the same paths: the content hash does not depend on the run.
    assert first["content_hash"] == expected["content_hash"]

    # A finished dataset is neither resumed nor overwritten.
    refused = run_script(repo_root, "--resume", str(dataset_dir))
    assert refused.returncode == 1
    assert "is finished: it has manifest.json" in refused.stderr

    # Make the folder look as if the generation had been killed while it wrote its sixth query.
    for name in ("manifest.json", "train.npz", "test.npz"):
        (dataset_dir / name).unlink()
    log = dataset_dir / "queries.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = "".join(lines[:5])
    log.write_text(kept + lines[5][:40], encoding="utf-8")

    resumed = run_script(repo_root, "--resume", str(dataset_dir), "--workers", "2")

    assert resumed.returncode == 0, resumed.stderr
    assert "5 of 18 queries are finished, planning 13" in resumed.stderr
    assert log.read_text(encoding="utf-8").startswith(kept)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generation"]["resumed"] is True
    assert manifest["content_hash"] == expected["content_hash"]
    assert (
        manifest["splits"]["train"]["content_hash"] == (expected["splits"]["train"]["content_hash"])
    )


def test_generation_killed_while_it_wrote_its_arrays_is_resumed(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path, config_file: Path
) -> None:
    data_dir = tmp_path / "data"
    done = run_script(
        repo_root, "--config", str(config_file), "--name", "tiny", "--data-dir", str(data_dir)
    )
    assert done.returncode == 0, done.stderr
    (dataset_dir,) = data_dir.iterdir()
    manifest_file = dataset_dir / "manifest.json"
    expected = json.loads(manifest_file.read_text(encoding="utf-8"))["content_hash"]
    log = (dataset_dir / "queries.jsonl").read_bytes()

    # Every query is logged and one split is written, but there is no manifest.
    manifest_file.unlink()
    (dataset_dir / "test.npz").unlink()
    (dataset_dir / "train.npz").write_bytes(b"half written")

    resumed = run_script(repo_root, "--resume", str(dataset_dir))

    assert resumed.returncode == 0, resumed.stderr
    assert "18 of 18 queries are finished, planning 0" in resumed.stderr
    assert "train.npz, which has no manifest" in resumed.stderr
    assert json.loads(manifest_file.read_text(encoding="utf-8"))["content_hash"] == expected
    assert (dataset_dir / "queries.jsonl").read_bytes() == log
    assert load_split(dataset_dir, "train", waypoints=16).targets.shape == (12, 16, 6)


def test_dataset_started_from_other_code_is_not_resumed(
    ur5e: RobotConfig, repo_root: Path, tmp_path: Path, config_file: Path
) -> None:
    data_dir = tmp_path / "data"
    done = run_script(
        repo_root, "--config", str(config_file), "--name", "tiny", "--data-dir", str(data_dir)
    )
    assert done.returncode == 0, done.stderr
    (dataset_dir,) = data_dir.iterdir()
    for name in ("manifest.json", "train.npz", "test.npz"):
        (dataset_dir / name).unlink()
    # As if the dataset had been started from another commit.
    (dataset_dir / "git_commit.txt").write_text(f"{'0' * 40}\nwork tree clean\n", encoding="utf-8")
    before = sorted(path.name for path in dataset_dir.iterdir())

    refused = run_script(repo_root, "--resume", str(dataset_dir))

    assert refused.returncode == 1
    assert "the dataset was started from commit 0000000, but the code is at" in refused.stderr
    assert "a dataset must be finished by the code that started it" in refused.stderr
    assert sorted(path.name for path in dataset_dir.iterdir()) == before


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--name", "tiny"), "a new dataset needs --config and --name"),
        (("--config", "CONFIG"), "a new dataset needs --config and --name"),
        (("--config", "CONFIG", "--name", "Tiny"), "run name must consist"),
        (
            ("--config", "CONFIG", "--name", "tiny", "--workers", "0"),
            "--workers must be at least 1",
        ),
        (("--config", "missing.yaml", "--name", "tiny"), "cannot read file"),
        (("--resume", "MISSING", "--name", "tiny"), "cannot be combined with --resume"),
        (("--resume", "MISSING"), "is not a dataset folder: config.yaml is missing"),
    ],
)
def test_arguments_that_do_not_fit_are_refused_before_anything_is_written(
    ur5e: RobotConfig,
    repo_root: Path,
    tmp_path: Path,
    config_file: Path,
    arguments: tuple[str, ...],
    message: str,
) -> None:
    replaced = {"CONFIG": str(config_file), "MISSING": str(tmp_path / "missing")}
    data_dir = tmp_path / "data"

    done = run_script(
        repo_root,
        "--data-dir",
        str(data_dir),
        *(replaced.get(argument, argument) for argument in arguments),
    )

    assert done.returncode == 1
    assert message in done.stderr
    assert not data_dir.exists()
