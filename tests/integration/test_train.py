"""The training script end to end, on a small UR5e dataset made by the dataset script."""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from movefree.bench.evaluation import path_is_valid
from movefree.config import (
    CollisionConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    ModelAnalysisConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    load_config,
)
from movefree.hybrid import ILPlannerError, load_il_hybrid_planner, load_il_planner
from movefree.learning import (
    DERIVED_SIZE,
    PASSAGE_NAMES,
    CheckpointError,
    TrainedRunError,
    Validator,
    base_position_of,
    diagnose_pass,
    load_checkpoint,
    load_expert_paths,
    load_split,
    load_trained_run,
    stream_seed,
    summarize_failures,
)
from movefree.planning import PlanStatus, build_planning_scene
from movefree.scenes import decode_scene

# Eight training scenes and three validation scenes with two planner seeds each. The
# expert plans at 0.02 m, as for the development dataset, so that every target passes
# the check at the margin of the evaluation when it is loaded. The scenes are those of
# before phase 3, step 7, with the box at the middle of the direct motion: the test of
# the picture of the MSE problem relies on the classes of their validation scenes.
DATASET = {
    "robot": "robots/ur5e.yaml",
    "scenes": str(Path(__file__).resolve().parents[1] / "fixtures" / "scenes_middle.yaml"),
    "collision": "collision/checker.yaml",
    "planner": "planners/rrt_connect.yaml",
    "planner_seeds": 2,
    "checked_waypoints": 16,
    "expert_safety_margin": 0.02,
    "splits": [
        {"name": "train", "first_scene_seed": 0, "scene_count": 8},
        {"name": "validation", "first_scene_seed": 20, "scene_count": 3},
    ],
}
EPOCHS = 4
SAMPLES = 5


def run_script(repo_root: Path, script: str, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / script), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def data_dir(ur5e: RobotConfig, repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data directory with one small dataset, made by ``scripts/generate_dataset.py``."""
    root = tmp_path_factory.mktemp("train_script")
    config = root / "dataset.yaml"
    config.write_text(yaml.safe_dump(DATASET), encoding="utf-8")
    done = run_script(
        repo_root,
        "generate_dataset.py",
        *("--config", str(config), "--name", "tiny", "--data-dir", str(root / "data")),
        *("--workers", "2"),
    )
    assert done.returncode == 0, done.stderr
    return root / "data"


def dataset_of(data_dir: Path) -> Path:
    """The one dataset of a data directory, which may also hold records of target checks."""
    (dataset_dir,) = (path for path in data_dir.iterdir() if (path / "manifest.json").is_file())
    return dataset_dir


def training_config(tmp_path: Path, dataset: str, **changes: object) -> Path:
    config = {
        "model": "mse",
        "robot": "robots/ur5e.yaml",
        "collision": "collision/checker.yaml",
        "data": {
            "dataset": dataset,
            "train_split": "train",
            "validation_split": "validation",
            "waypoints": 16,
            "selection": "one_per_class",
            "train_scene_fraction": 1.0,
        },
        "seed": 1,
        "device": "cpu",
        "network": {"hidden_sizes": [32, 32]},
        "optimization": {"learning_rate": 1.0e-3, "batch_size": 4, "epochs": EPOCHS},
        "validation": {"samples": SAMPLES, "every_epochs": 3},
    } | changes
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_run_holds_the_model_the_dataset_version_and_the_losses(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    dataset_dir = dataset_of(data_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    config_file = training_config(tmp_path, dataset_dir.name)
    arguments = (
        *("--config", str(config_file), "--name", "train_tiny"),
        *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir)),
    )

    done = run_script(repo_root, "train.py", *arguments)

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("_train_tiny")
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "checkpoint.pt",
        "checkpoint_last.pt",
        "config.yaml",
        "dataset_version.txt",
        "environment.json",
        "git_commit.txt",
        "metrics.json",
    ]
    # The run records the dataset it used: content hash and folder.
    assert (run_dir / "dataset_version.txt").read_text(encoding="utf-8").split() == [
        manifest["content_hash"],
        dataset_dir.name,
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["script"] == "train.py"
    assert config["dataset"] == {
        "name": dataset_dir.name,
        "content_hash": manifest["content_hash"],
    }
    assert config["training"]["data"]["waypoints"] == 16
    assert config["training"]["seed"] == 1
    assert config["collision"]["safety_margin"] == 0.01
    assert config["robot"]["name"] == "ur5e"
    assert config["torch_threads"] >= 1
    train = load_split(dataset_dir, "train", waypoints=16, selection="one_per_class")
    validation = load_split(dataset_dir, "validation", waypoints=16, selection="one_per_class")
    assert config["paths"] == {
        "train": {
            "paths": len(train.targets),
            "scenes": 8,
            "planner_seeds": sorted(set(train.planner_seeds.tolist())),
        },
        "validation": {
            "paths": len(validation.targets),
            "scenes": 3,
            "planner_seeds": sorted(set(validation.planner_seeds.tolist())),
        },
        # The passes of the training run on all three validation scenes; none is held out.
        "validation_passes": {"scenes": 3, "held_out": False},
    }

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    history = metrics["history"]
    assert metrics["epochs"] == EPOCHS
    assert [record["epoch"] for record in history] == list(range(1, EPOCHS + 1))
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert metrics["parameters"] == (39 * 32 + 32) + (32 * 32 + 32) + (32 * 14 * 6 + 14 * 6)
    assert metrics["loading_time_s"] > 0.0
    assert metrics["training_time_s"] > 0.0
    # A validation pass after every third epoch and after the last one.
    assert [record["epoch"] for record in history if record["validation"]] == [3, EPOCHS]
    assert metrics["validation_passes"]["count"] == 2
    assert 0.0 < metrics["validation_passes"]["total_time_s"] < metrics["training_time_s"]
    assert metrics["last_epoch"] == history[-1]

    # The selected epoch: the best any-of-N rate, then the best per-sample rate, then the
    # earlier epoch. The baseline has one path per scene, so the two rates coincide.
    selected = metrics["selected"]
    passes = {record["epoch"]: record["validation"] for record in history if record["validation"]}
    best = max(
        passes,
        key=lambda epoch: (
            passes[epoch]["any_of_n_success"],
            passes[epoch]["per_sample_success"],
            -epoch,
        ),
    )
    assert selected["epoch"] == best
    validation_metrics = selected["validation"]
    assert validation_metrics["requested_samples"] == SAMPLES
    assert validation_metrics["scenes"] == 3
    assert validation_metrics["returned_samples"] == 1.0
    assert validation_metrics["any_of_n_success"] == validation_metrics["per_sample_success"]
    assert validation_metrics["any_of_n_success"] == passes[best]["any_of_n_success"]
    assert 0.0 <= validation_metrics["class_coverage"] <= validation_metrics["any_of_n_success"]
    # Every validation scene once, with the classes that the expert found in it among all
    # its stored paths.
    everything = load_expert_paths(dataset_dir, "validation")
    assert [scene["scene_seed"] for scene in selected["scenes"]] == [20, 21, 22]
    for scene in selected["scenes"]:
        rows = everything.scene_seeds == scene["scene_seed"]
        found = sorted({PASSAGE_NAMES[code] for code in everything.passages[rows, 0]})
        assert scene["expert_classes"] == found
        assert len(scene["sample_success"]) == len(scene["sample_classes"]) == 1
    assert sum(entry["expert_scenes"] for entry in validation_metrics["classes"].values()) == sum(
        len(scene["expert_classes"]) for scene in selected["scenes"]
    )

    # The stored model is the selected one, with where it came from.
    checkpoint = load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu"))
    assert checkpoint.epoch == selected["epoch"]
    assert checkpoint.validation == passes[best]
    assert checkpoint.dataset_version == manifest["content_hash"]
    assert checkpoint.dataset_name == dataset_dir.name
    assert checkpoint.training_config == config["training"]
    commit, state = (run_dir / "git_commit.txt").read_text(encoding="utf-8").split("\n")[:2]
    assert checkpoint.git_commit == commit
    assert checkpoint.work_tree_modified == (state != "work tree clean")
    assert checkpoint.torch_version == str(torch.__version__)
    # The model after the last epoch is stored next to it, with the pass of that epoch.
    last = load_checkpoint(run_dir / "checkpoint_last.pt", torch.device("cpu"))
    assert last.epoch == EPOCHS
    assert last.validation == passes[EPOCHS]
    assert last.training_config == checkpoint.training_config
    assert last.git_commit == checkpoint.git_commit
    if selected["epoch"] != EPOCHS:
        assert any(
            not torch.equal(values, last.model.state_dict()[name])
            for name, values in checkpoint.model.state_dict().items()
        )
    x = validation.inputs[0]
    paths = checkpoint.model.sample(x, 4, seed=0)
    assert paths.shape == (1, 16, 6)
    assert np.array_equal(paths[0, 0], x[:6])
    assert np.array_equal(paths[0, -1], x[6:12])
    # A run as the release ships it, without the model after the last epoch, still gives
    # its selected model; only the last one is missing.
    released = tmp_path / "released" / run_dir.name
    shutil.copytree(run_dir, released)
    (released / "checkpoint_last.pt").unlink()
    loaded = load_trained_run(released)
    assert loaded.checkpoint.epoch == checkpoint.epoch
    assert loaded.recorded["any_of_n_success"] == selected["validation"]["any_of_n_success"]
    with pytest.raises(CheckpointError, match="does not exist"):
        load_trained_run(released, "last")


def test_two_runs_of_one_config_give_the_same_model(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    dataset_dir = dataset_of(data_dir)
    config_file = training_config(tmp_path, dataset_dir.name)
    states = []
    histories = []
    for name in ("first", "second"):
        done = run_script(
            repo_root,
            "train.py",
            *("--config", str(config_file), "--name", name),
            *("--runs-dir", str(tmp_path / name), "--data-dir", str(data_dir)),
        )
        assert done.returncode == 0, done.stderr
        (run_dir,) = (tmp_path / name).iterdir()
        states.append(load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu")).model)
        stored = json.loads((run_dir / "metrics.json").read_text())
        histories.append(
            (stored["history"], stored["selected"]["epoch"], stored["selected"]["scenes"])
        )

    for name, values in states[0].state_dict().items():
        assert torch.equal(values, states[1].state_dict()[name])
    assert histories[0] == histories[1]


def test_run_that_cannot_load_its_data_leaves_no_folder(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    dataset_dir = dataset_of(data_dir)
    runs = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))

    missing = run_script(
        repo_root,
        "train.py",
        *("--config", str(training_config(tmp_path, "no_such_dataset")), "--name", "missing"),
        *runs,
    )
    assert missing.returncode == 1
    assert "is not a finished dataset" in missing.stderr

    # A path of the dataset has more waypoints than a target of three can keep.
    data = yaml.safe_load(training_config(tmp_path, dataset_dir.name).read_text())["data"]
    too_few = run_script(
        repo_root,
        "train.py",
        *("--name", "too_few"),
        *(
            "--config",
            str(training_config(tmp_path, dataset_dir.name, data=data | {"waypoints": 3})),
        ),
        *runs,
    )
    assert too_few.returncode == 1
    assert "which a target of 3 cannot keep" in too_few.stderr

    assert not (tmp_path / "runs").exists()


def test_run_trains_and_validates_on_the_paths_of_the_first_planner_seeds(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    dataset_dir = dataset_of(data_dir)
    cvae = {"latent_size": 2, "encoder_hidden_sizes": [32], "beta": 0.02, "beta_warmup_epochs": 2}
    config_file = training_config(tmp_path, dataset_dir.name, model="cvae", cvae=cvae)
    training = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    training["data"] |= {"selection": "all", "planner_seeds": 1}
    config_file.write_text(yaml.safe_dump(training), encoding="utf-8")
    directories = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))

    done = run_script(
        repo_root, "train.py", *("--config", str(config_file), "--name", "first_seed"), *directories
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    # The run records k and the paths of planner seed 0 alone, in both splits.
    assert config["training"]["data"]["planner_seeds"] == 1
    for name in ("train", "validation"):
        stored = load_split(dataset_dir, name, waypoints=16)
        assert config["paths"][name]["planner_seeds"] == [0]
        assert config["paths"][name]["paths"] == int((stored.planner_seeds == 0).sum())
    assert config["paths"]["train"]["paths"] < len(
        load_split(dataset_dir, "train", waypoints=16).targets
    )


def test_cvae_is_trained_stored_and_checked_for_posterior_collapse(
    repo_root: Path, tmp_path: Path, data_dir: Path, ur5e: RobotConfig
) -> None:
    dataset_dir = dataset_of(data_dir)
    cvae = {
        "latent_size": 2,
        "encoder_hidden_sizes": [32],
        "beta": 0.02,
        "beta_warmup_epochs": 2,
    }
    config_file = training_config(tmp_path, dataset_dir.name, model="cvae", cvae=cvae)
    directories = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))

    trained = run_script(
        repo_root, "train.py", *("--config", str(config_file), "--name", "cvae"), *directories
    )

    assert trained.returncode == 0, trained.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored["training"]["model"] == "cvae" and stored["training"]["cvae"] == cvae
    # Every epoch records what its loss is made of, with the weight of the warm-up.
    history = metrics["history"]
    assert [record["kl_weight"] for record in history] == pytest.approx([0.01, 0.02, 0.02, 0.02])
    values = 14 * 6
    for record in history:
        assert record["train_kl"] > 0.0 and record["validation_kl"] > 0.0
        assert record["train_loss"] == pytest.approx(
            record["train_reconstruction"] + record["kl_weight"] * record["train_kl"] / values,
            rel=1e-4,
        )
    # The model returns as many paths as it is asked for, each from its own draw of z.
    assert metrics["selected"]["validation"]["returned_samples"] == SAMPLES
    checkpoint = load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu"))
    assert checkpoint.model.kind == "cvae" and checkpoint.model.latent_size == 2
    assert checkpoint.training_config["cvae"] == cvae
    x = load_expert_paths(dataset_dir, "validation").inputs[0]
    paths = checkpoint.model.sample(x, SAMPLES, seed=1)
    assert paths.shape == (SAMPLES, 16, 6)
    assert np.array_equal(paths[:, 0], np.repeat(x[None, :6], SAMPLES, axis=0))
    assert not np.allclose(paths[0], paths[1], atol=1e-6)

    # The stored model plans as pure IL in the scenes of the validation split, whose
    # encodings the planner makes again from the scenes.
    collision = load_config(repo_root / "configs" / "collision" / "checker.yaml", CollisionConfig)
    planner_config = ILPlannerConfig(
        time_limit=5.0,
        training_run=run_dir,
        checkpoint="selected",
        candidates=SAMPLES,
        torch_threads=torch.get_num_threads(),
    )
    planner = load_il_planner(ur5e, collision, planner_config, repo_root)
    base_position = base_position_of(ur5e, repo_root)
    pure = []
    for scene_input in load_expert_paths(dataset_dir, "validation").inputs:
        scene = decode_scene(scene_input, base_position)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        # No time limit: the test is not about timing.
        result = planner.plan(q_start, q_goal, scene, math.inf, seed=0)
        pure.append(result)
        assert list(result.step_times) == ["sampling", "check"]
        if result.status is PlanStatus.SUCCESS:
            assert 1 <= result.iterations <= SAMPLES
            checker = build_planning_scene(ur5e, collision, scene.obstacles, repo_root).checker
            assert path_is_valid(result.path, q_start, q_goal, checker, 0.0)
        else:
            assert result.status is PlanStatus.NO_FREE_CANDIDATE
            assert result.iterations == SAMPLES and result.path is None
    # IL-Hybrid with the same model and seed draws the same candidates: it returns the
    # path of pure IL where that has one, and repairs or falls back elsewhere, so it
    # finds a path in every scene that the check of a path of the judge accepts.
    rrt = load_config(
        repo_root / "configs" / "planners" / "rrt_connect.yaml", RRTConnectPlannerConfig
    )
    hybrid = load_il_hybrid_planner(
        ur5e,
        collision,
        ILHybridPlannerConfig(
            time_limit=5.0,
            training_run=run_dir,
            checkpoint="selected",
            candidates=SAMPLES,
            torch_threads=torch.get_num_threads(),
            repair_budget=0.1,
            rrt_connect=rrt.rrt_connect,
            shortcut=rrt.shortcut,
        ),
        repo_root,
    )
    inputs = load_expert_paths(dataset_dir, "validation").inputs
    for scene_input, alone in zip(inputs, pure, strict=True):
        scene = decode_scene(scene_input, base_position)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        result = hybrid.plan(q_start, q_goal, scene, math.inf, seed=0)
        assert result.status is PlanStatus.SUCCESS
        if alone.status is PlanStatus.SUCCESS:
            assert result.details["stage"] == "check"
            assert np.array_equal(result.path, alone.path)
        else:
            assert result.details["stage"] in ("repair", "fallback")
        checker = build_planning_scene(ur5e, collision, scene.obstacles, repo_root).checker
        assert path_is_valid(result.path, q_start, q_goal, checker, 0.0)
    # Both learned methods through the benchmark script, with the model of the run and
    # their N in place of those of the planner configs, on the validation scenes.
    benchmark = {
        "method": "rrt_connect",
        "robot": "robots/ur5e.yaml",
        "scenes": DATASET["scenes"],
        "collision": "collision/checker.yaml",
        "planner": "planners/rrt_connect.yaml",
        "postprocessing": "planners/postprocessing.yaml",
        "first_scene_seed": 20,
        "scene_count": 3,
        "planner_seed": 0,
        "warmup_queries": 1,
        "goal_tolerance": 1e-9,
        "trajectory_check_time_step": 0.00037,
        "models": [{"name": "tiny", "training_run": str(run_dir)}],
        "settings": [
            {"name": "il", "method": "il", "planner": "planners/il.yaml", "candidates": SAMPLES},
            {
                "name": "hybrid",
                "method": "il_hybrid",
                "planner": "planners/il_hybrid.yaml",
                "candidates": SAMPLES,
                "repair_budget": 0.2,
            },
        ],
    }
    benchmark_file = tmp_path / "evaluation.yaml"
    benchmark_file.write_text(yaml.safe_dump(benchmark), encoding="utf-8")
    evaluations = tmp_path / "evaluations"
    for setting in ("il", "hybrid"):
        evaluated = subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts" / "evaluate.py"),
                *("--config", str(benchmark_file), "--setting", setting, "--model", "tiny"),
                *("--name", setting, "--runs-dir", str(evaluations)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert evaluated.returncode == 0, evaluated.stderr
    runs = {path.name.split("_", 2)[2]: path for path in evaluations.iterdir()}
    stored = {
        name: yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        for name, path in runs.items()
    }
    measured = {
        name: json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        for name, path in runs.items()
    }
    for name, method in (("il", "il"), ("hybrid", "il_hybrid")):
        assert (stored[name]["method"], stored[name]["model"]) == (method, "tiny")
        # The stored evaluation config and every query name the method that was measured.
        assert stored[name]["evaluation"]["method"] == method
        assert stored[name]["evaluation"]["planner"] == f"planners/{method}.yaml"
        lines = (runs[name] / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        assert {json.loads(line)["method"] for line in lines} == {method}
        assert stored[name]["planner"]["training_run"] == str(run_dir)
        assert stored[name]["planner"]["candidates"] == SAMPLES
        assert stored[name]["torch_threads"] == 1
    assert stored["hybrid"]["planner"]["repair_budget"] == 0.2
    assert list(measured["il"]["step_time_s"]) in ([], ["sampling", "check"])
    assert measured["il"]["repairs"] is None
    # IL-Hybrid solves every scene, and says how: by a candidate, a repair or a fallback.
    assert measured["hybrid"]["queries"]["success_rate"] == 1.0
    repairs = measured["hybrid"]["repairs"]
    assert repairs["queries"] == 3 and sum(repairs["by_stage"].values()) == 3
    assert repairs["by_stage"]["check"] == measured["il"]["queries"]["successes"]
    assert list(measured["hybrid"]["step_time_s"]) == ["sampling", "check", "repair", "fallback"]

    # The inference of the model timed on the CPU, on the GPU of a Mac where there is one,
    # and on a device this machine lacks; N and the seed come from the setting.
    timing_file = tmp_path / "inference.yaml"
    timing_file.write_text(
        yaml.safe_dump({"devices": ["cpu", "mps", "cuda"], "cpu_threads": 1}), encoding="utf-8"
    )
    timing_arguments = (
        *("--config", str(benchmark_file), "--setting", "il", "--model", "tiny"),
        *("--timing", str(timing_file), "--runs-dir", str(evaluations)),
    )
    loaded = run_script(
        repo_root, "measure_inference.py", *timing_arguments, "--name", "loaded", "--max-load", "-1"
    )
    assert loaded.returncode == 3 and "not started" in loaded.stderr
    assert not any(path.name.endswith("_loaded") for path in evaluations.iterdir())
    timed = run_script(repo_root, "measure_inference.py", *timing_arguments, "--name", "inference")
    assert timed.returncode == 0, timed.stderr
    (timing_run,) = (path for path in evaluations.iterdir() if path.name.endswith("_inference"))
    timing = json.loads((timing_run / "metrics.json").read_text(encoding="utf-8"))
    assert timing["scenes"] == 3
    # The warm-up query of the evaluation config is left out on every device.
    on_cpu = timing["devices"]["cpu"]
    assert on_cpu["available"] is True and on_cpu["timed_calls"] == 2
    assert 0.0 < on_cpu["time_s"]["min"] <= on_cpu["time_s"]["median"] <= on_cpu["time_s"]["max"]
    if torch.backends.mps.is_available():
        on_gpu = timing["devices"]["mps"]
        assert on_gpu["available"] is True and on_gpu["timed_calls"] == 2
        assert 0.0 <= on_gpu["max_difference_from_cpu_rad"] < 1e-4
    else:
        assert timing["devices"]["mps"] == {"available": False}
    if not torch.cuda.is_available():
        assert timing["devices"]["cuda"] == {"available": False}
    stored_timing = yaml.safe_load((timing_run / "config.yaml").read_text(encoding="utf-8"))
    assert (stored_timing["setting"], stored_timing["model"]) == ("il", "tiny")
    assert stored_timing["samples"] == SAMPLES
    assert stored_timing["candidate_seed"] == stream_seed(benchmark["planner_seed"], "candidates")
    assert stored_timing["torch_threads"] == 1
    assert set(stored_timing["thread_environment"]) >= {"OMP_NUM_THREADS"}

    # A model of another robot config is refused.
    renamed = dataclasses.replace(ur5e, name="ur5e_copy")
    with pytest.raises(ILPlannerError, match="trained with another robot config"):
        load_il_planner(renamed, collision, planner_config, repo_root)


def test_second_run_on_the_same_data_does_not_check_the_targets_again(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    # A data directory of its own, without a record of a check.
    own = tmp_path / "data"
    shutil.copytree(dataset_of(data_dir), own / dataset_of(data_dir).name)
    config_file = training_config(tmp_path, dataset_of(own).name)
    checks = []
    for name in ("first", "second"):
        done = run_script(
            repo_root,
            "train.py",
            *("--config", str(config_file), "--name", name),
            *("--runs-dir", str(tmp_path / name), "--data-dir", str(own)),
        )
        assert done.returncode == 0, done.stderr
        (run_dir,) = (tmp_path / name).iterdir()
        checks.append(json.loads((run_dir / "metrics.json").read_text())["target_checks"])

    # The first run checks both splits and leaves a record of each; the second finds them.
    assert [check["reused"] for check in checks[0].values()] == [False, False]
    assert [check["reused"] for check in checks[1].values()] == [True, True]
    assert list(checks[0]) == ["train", "validation"]
    keys = [check["key"] for check in checks[0].values()]
    assert keys == [check["key"] for check in checks[1].values()]
    assert sorted(path.name for path in (own / "target_checks").iterdir()) == sorted(
        f"{key}.json" for key in keys
    )
    record = json.loads((own / "target_checks" / f"{keys[0]}.json").read_text())
    assert record["split"] == "train" and record["waypoints"] == 16
    assert record["safety_margin"] == 0.01
    # The dataset folder itself is not written to.
    assert sorted(path.name for path in dataset_of(own).iterdir()) == sorted(
        path.name for path in dataset_of(data_dir).iterdir()
    )


def test_model_is_selected_on_the_validation_scenes_that_the_config_sets_apart(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    dataset_dir = dataset_of(data_dir)
    validation = {"samples": SAMPLES, "every_epochs": 3, "scenes": 1}
    config_file = training_config(tmp_path, dataset_dir.name, validation=validation)
    directories = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))

    trained = run_script(
        repo_root, "train.py", *("--config", str(config_file), "--name", "model"), *directories
    )

    assert trained.returncode == 0, trained.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    # The passes of the training ran on the validation scene with the lowest seed only.
    assert stored["paths"]["validation_passes"] == {"scenes": 1, "held_out": True}
    assert stored["paths"]["validation"]["scenes"] == 3
    assert [scene["scene_seed"] for scene in metrics["selected"]["scenes"]] == [20]
    assert metrics["selected"]["validation"]["scenes"] == 1

    # More scenes for the selection than the split can spare: no training run is made.
    validation["scenes"] = 3
    refused = run_script(
        repo_root,
        "train.py",
        *("--config", str(training_config(tmp_path, dataset_dir.name, validation=validation))),
        *("--name", "none"),
        *directories,
    )
    assert refused.returncode == 1
    assert "leave none of the 3 scenes" in refused.stderr
    assert not any(path.name.endswith("_none") for path in (tmp_path / "runs").iterdir())


def test_cvae_shown_no_obstacle_stores_it_and_is_read_back_only_with_its_config(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    cvae = {"latent_size": 2, "encoder_hidden_sizes": [32], "beta": 0.1, "beta_warmup_epochs": 2}
    data = yaml.safe_load(training_config(tmp_path, dataset_of(data_dir).name).read_text())["data"]
    config_file = training_config(
        tmp_path,
        dataset_of(data_dir).name,
        model="cvae",
        cvae=cvae,
        data=data | {"hide_obstacles": True},
    )
    directories = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))
    trained = run_script(
        repo_root, "train.py", *("--config", str(config_file), "--name", "no_box"), *directories
    )
    assert trained.returncode == 0, trained.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    model = load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu")).model
    assert model.normalization.hide_obstacles
    # A run whose config and model disagree on what the model is shown is refused.
    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    stored["training"]["data"]["hide_obstacles"] = False
    (run_dir / "config.yaml").write_text(yaml.safe_dump(stored), encoding="utf-8")
    with pytest.raises(TrainedRunError, match="disagree on whether the model is shown"):
        load_trained_run(run_dir)


def test_cvae_of_the_tool_frame_encoding_is_trained_and_read_back(
    repo_root: Path, tmp_path: Path, data_dir: Path, ur5e: RobotConfig
) -> None:
    cvae = {"latent_size": 2, "encoder_hidden_sizes": [32], "beta": 0.1, "beta_warmup_epochs": 2}
    data = yaml.safe_load(training_config(tmp_path, dataset_of(data_dir).name).read_text())["data"]
    config_file = training_config(
        tmp_path,
        dataset_of(data_dir).name,
        model="cvae",
        cvae=cvae,
        data=data | {"encoding": "tool_frame", "tool_frame_min_horizontal_distance": 0.01},
    )
    directories = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))
    trained = run_script(
        repo_root, "train.py", *("--config", str(config_file), "--name", "frame"), *directories
    )
    assert trained.returncode == 0, trained.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    sources = metrics["tool_frame_sources"]
    for split in ("train", "validation"):
        counts = sources[split]
        assert counts["scenes"] == sum(
            counts[name] for name in ("start_to_goal", "base_to_middle", "world_x")
        )
        assert counts["scenes"] > 0
    model = load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu"), ur5e, repo_root).model
    assert model.normalization.encoding == "tool_frame"
    assert model.normalization.input_size == 39 + DERIVED_SIZE
    # A run is read back with the robot it was trained for, and its config must agree.
    assert (
        load_trained_run(run_dir, root=repo_root).checkpoint.model.normalization.encoding
        == "tool_frame"
    )
    with pytest.raises(CheckpointError, match="read with the config of its robot"):
        load_trained_run(run_dir)
    config_text = (run_dir / "config.yaml").read_text(encoding="utf-8")
    for change, message in (
        ({"tool_frame_min_horizontal_distance": 0.05}, "distance 0.05 m of the tool frame"),
        ({"encoding": "base"}, "has the encoding 'base', the model 'tool_frame'"),
    ):
        stored = yaml.safe_load(config_text)
        stored["training"]["data"] |= change
        (run_dir / "config.yaml").write_text(yaml.safe_dump(stored), encoding="utf-8")
        with pytest.raises(TrainedRunError, match=message):
            load_trained_run(run_dir, root=repo_root)


def test_model_is_judged_on_the_scenes_of_a_dataset_split(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    cvae = {"latent_size": 2, "encoder_hidden_sizes": [32], "beta": 0.1, "beta_warmup_epochs": 2}
    dataset_dir = dataset_of(data_dir)
    config_file = training_config(tmp_path, dataset_dir.name, model="cvae", cvae=cvae)
    directories = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))
    trained = run_script(
        repo_root, "train.py", *("--config", str(config_file), "--name", "cvae"), *directories
    )
    assert trained.returncode == 0, trained.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    split = ("--dataset", dataset_dir.name, "--split", "validation")

    evaluated = run_script(
        repo_root,
        "evaluate_model.py",
        *("--run", str(run_dir), *split, "--name", "evaluation"),
        *directories,
    )

    assert evaluated.returncode == 0, evaluated.stderr
    runs = {path.name.split("_", 2)[2]: path for path in (tmp_path / "runs").iterdir()}
    metrics = json.loads((runs["evaluation"] / "metrics.json").read_text(encoding="utf-8"))
    # The model draws the samples of a validation pass with the seed and the N of its
    # training config, and the reasons of its failures are those of that pass made here.
    # The tiny model fails every sample, so the rates alone would not show the seed.
    stored = load_trained_run(run_dir)
    analysis = load_config(repo_root / "configs" / "analysis" / "model.yaml", ModelAnalysisConfig)

    def failures_with(seed: int) -> dict:
        validator = Validator(
            load_expert_paths(dataset_dir, "validation"),
            stored.robot,
            stored.collision,
            repo_root,
            SAMPLES,
            seed,
        )
        model = stored.checkpoint.model
        diagnoses = diagnose_pass(validator, model, validator(model))
        found = summarize_failures(
            diagnoses, analysis.clearance_edges, stored.collision.safety_margin
        )
        return json.loads(json.dumps(found))

    assert metrics["failures"] == failures_with(stored.training.seed)
    assert metrics["failures"] != failures_with(stored.training.seed + 1)
    assert metrics["samples"] == SAMPLES
    expert = load_expert_paths(dataset_dir, "validation")
    scenes = len(np.unique(expert.scene_seeds))
    assert metrics["scenes"] == {
        "of_the_split": DATASET["splits"][1]["scene_count"],
        "judged": scenes,
        "without_an_expert_path": sorted(
            set(range(20, 20 + DATASET["splits"][1]["scene_count"]))
            - {int(seed) for seed in expert.scene_seeds}
        ),
    }
    assert metrics["any_of_n_success_of_all_scenes"]["total"] == 3
    config = yaml.safe_load((runs["evaluation"] / "config.yaml").read_text(encoding="utf-8"))
    assert config["dataset"]["content_hash"] == expert.dataset_version
    assert config["dataset"]["split"] == "validation"

    # Another N, as for the coverage of the candidates of a planner, is stored with the run.
    more = run_script(
        repo_root,
        "evaluate_model.py",
        *("--run", str(run_dir), *split, "--name", "more", "--samples", str(2 * SAMPLES)),
        *directories,
    )
    assert more.returncode == 0, more.stderr
    (more_dir,) = (path for path in (tmp_path / "runs").iterdir() if path.name.endswith("_more"))
    assert json.loads((more_dir / "metrics.json").read_text(encoding="utf-8"))["samples"] == (
        2 * SAMPLES
    )
    assert yaml.safe_load((more_dir / "config.yaml").read_text(encoding="utf-8"))["samples"] == (
        2 * SAMPLES
    )
    zero = run_script(
        repo_root,
        "evaluate_model.py",
        *("--run", str(run_dir), *split, "--name", "zero", "--samples", "0"),
        *directories,
    )
    assert zero.returncode == 1 and "--samples must be at least 1" in zero.stderr

    # A dataset of another robot config is refused before a folder is made.
    other = tmp_path / "other_data" / dataset_dir.name
    shutil.copytree(dataset_dir, other)
    manifest = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["robot"]["name"] = "another"
    (other / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = sorted((tmp_path / "runs").iterdir())
    refused = run_script(
        repo_root,
        "evaluate_model.py",
        *("--run", str(run_dir), *split, "--name", "refused"),
        *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(other.parent)),
    )
    assert refused.returncode == 1
    assert "another robot config" in refused.stderr
    assert sorted((tmp_path / "runs").iterdir()) == before

    # So is a dataset whose evaluation margin is not the safety margin of the model.
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["evaluation_safety_margin"] *= 2
    (other / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    refused = run_script(
        repo_root,
        "evaluate_model.py",
        *("--run", str(run_dir), *split, "--name", "refused"),
        *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(other.parent)),
    )
    assert refused.returncode == 1
    assert "is not the evaluation margin" in refused.stderr
    assert sorted((tmp_path / "runs").iterdir()) == before
