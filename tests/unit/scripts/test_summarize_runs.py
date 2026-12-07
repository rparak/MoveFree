"""Tests of scripts/summarize_runs.py on stand-in runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import yaml

COMMIT = "a" * 40


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("summarize_runs")


def tuning_row(name: str, any_of_n: float, box_swap: float) -> dict:
    """The row of one model in a tuning run, as far as the summary reads it."""
    covered = {"left": 3, "right": 2, "over": 1, "under": 0}
    expert = {"left": 4, "right": 4, "over": 2, "under": 1}
    return {
        "name": "base_s0",
        "training_run": f"2026-01-01_0000_{name}_base_s0",
        "analysis_run": f"2026-01-01_0001_analysis_{name}_base_s0",
        "validation_any_of_n": any_of_n,
        "validation_any_of_n_interval": [any_of_n - 0.1, any_of_n + 0.1],
        "validation_per_sample": any_of_n / 2,
        "box_swap_any_of_n": box_swap,
        "kl_training_nats": 6.0,
        "scenes_with_one_path": 0,
        **{f"covered_{key}": value for key, value in covered.items()},
        **{f"expert_scenes_{key}": value for key, value in expert.items()},
    }


def write_run(runs: Path, name: str, metrics: dict, clean: bool = True) -> None:
    run = runs / name
    run.mkdir(parents=True)
    state = "work tree clean" if clean else "work tree differs from the commit"
    (run / "git_commit.txt").write_text(f"{COMMIT}\n{state}\n", encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def write_tuning_run(
    runs: Path, name: str, any_of_n: float, box_swap: float, epoch: int, clean: bool = True
) -> str:
    """A finished tuning run with one model, its training run and its analysis run."""
    row = tuning_row(name, any_of_n, box_swap)
    write_run(
        runs,
        row["training_run"],
        {
            "epochs": 75,
            "selected": {"epoch": epoch, "kl_weight": 0.1},
            "validation_passes": {"count": 25},
            "loading_time_s": 60.0,
            "training_time_s": 900.0,
            "target_checks": {"train": {"reused": True}, "validation": {"reused": False}},
        },
    )
    failures = {
        "paths": 80,
        "failed": 40,
        "by_reason": {"obstacle": 39, "floor": 2, "robot": 0},
        "obstacle": {
            "paths": 39,
            "link_through_obstacle": 13,
            "without_a_link_through": {"paths": 26, "not_touching": 13},
        },
    }
    write_run(runs, row["analysis_run"], {"validation_scenes": {"failures": failures}})
    tuning = f"2026-01-01_0000_{name}"
    write_run(runs, tuning, {"models": [row]}, clean=clean)
    return tuning


def test_models_are_summarized_by_setting_with_derived_numbers(
    script: ModuleType, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    first = write_tuning_run(runs, "k5_s0", 0.8, 0.4, epoch=30)
    second = write_tuning_run(runs, "k5_s1", 0.7, 0.4, epoch=60, clean=False)
    other = write_tuning_run(runs, "k20_s0", 0.9, 0.3, epoch=48)

    code = script.main(
        [
            *("--name", "summary", "--runs-dir", str(runs)),
            *("--setting", "k5", first, second),
            *("--setting", "k20", other),
        ]
    )

    assert code == 0
    (run,) = runs.glob("*_summary")
    settings = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["settings"]
    assert list(settings) == ["k5", "k20"]
    k5 = settings["k5"]
    assert k5["tuning_runs"] == [first, second]
    model = k5["models"][0]
    assert model["tuning_run"] == first
    assert model["training"] == {
        "epochs": 75,
        "selected_epoch": 30,
        "kl_weight_at_selection": 0.1,
        "validation_passes": 25,
        "loading_time_s": 60.0,
        "training_time_s": 900.0,
        "target_checks_reused": {"train": True, "validation": False},
    }
    assert model["failures"]["link_through_share_of_obstacle_failures"] == pytest.approx(1 / 3)
    assert model["failures"]["margin_only_share_without_a_link_through"] == pytest.approx(0.5)
    assert model["coverage_left"] == pytest.approx(0.75)
    assert model["coverage_under"] == 0.0
    assert model["box_swap_drop_any_of_n"] == pytest.approx(0.4)
    assert model["git"]["tuning"] == {"commit": COMMIT, "clean": True}
    assert k5["models"][1]["git"]["tuning"] == {"commit": COMMIT, "clean": False}
    any_of_n = k5["summary"]["validation_any_of_n"]
    assert any_of_n["values"] == [0.8, 0.7]
    assert any_of_n["mean"] == pytest.approx(0.75)
    assert any_of_n["spread"] == pytest.approx(0.1)
    assert (any_of_n["min"], any_of_n["max"]) == (0.7, 0.8)
    assert k5["summary"]["training.selected_epoch"]["values"] == [30.0, 60.0]
    assert k5["summary"]["failures.by_reason.floor"]["mean"] == 2.0
    # Lists and flags are not summarized.
    assert "validation_any_of_n_interval" not in k5["summary"]
    assert "training.target_checks_reused.train" not in k5["summary"]
    assert settings["k20"]["summary"]["validation_any_of_n"]["spread"] == 0.0
    config = (run / "config.yaml").read_text(encoding="utf-8")
    assert first in config and other in config


def test_a_number_that_one_model_lacks_is_not_summarized(script: ModuleType) -> None:
    summary = script.summarize_setting([{"a": 1.0, "b": 2}, {"a": 3.0, "b": None}])

    assert list(summary) == ["a"]
    assert summary["a"]["mean"] == 2.0


SCENE_CONFIGS = {"scenes": {"obstacle": "ood"}, "robot": {"name": "ur5e"}, "collision": {"m": 1}}


def write_config(directory: Path, config: dict) -> None:
    (directory / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def evaluation_metrics(any_of_n: int, without: list[int]) -> dict:
    """The metrics of a run of scripts/evaluate_model.py on 4 scenes, as far as they are read."""
    judged = 4 - len(without)
    rate = {"count": any_of_n, "total": judged, "rate": any_of_n / judged}
    return {
        "scenes": {"of_the_split": 4, "judged": judged, "without_an_expert_path": without},
        "any_of_n_success_of_all_scenes": {"count": any_of_n, "total": 4, "rate": any_of_n / 4},
        "judged_scenes": {
            "any_of_n_success": rate,
            "per_sample_success": {"rate": 0.25},
            "class_coverage": {"rate": 0.5},
            "classes": {"left": {"coverage": {"rate": 0.5}}},
        },
        "failures": {
            "paths": 16,
            "failed": 12,
            "by_reason": {"obstacle": 12, "floor": 1},
            "obstacle": {
                "paths": 12,
                "link_through_obstacle": 4,
                "without_a_link_through": {"paths": 8, "not_touching": 2},
            },
        },
    }


def write_evaluations(
    tmp_path: Path, without: tuple[int, ...] = (2, 3), rrt_first_seed: int = 0
) -> tuple[Path, Path, str, list[str]]:
    """Two model evaluations on a dataset split of 4 scenes and the RRT run on the scenes."""
    runs, data = tmp_path / "runs", tmp_path / "data"
    dataset = "2026-01-01_0000_ood_development"
    (data / dataset).mkdir(parents=True)
    write_config(data / dataset, {"script": "generate_dataset.py", **SCENE_CONFIGS})
    evaluations = []
    for seed, any_of_n in enumerate((2, 1)):
        name = f"2026-01-01_010{seed}_evaluation_s{seed}"
        write_run(runs, name, evaluation_metrics(any_of_n, list(without)))
        write_config(
            runs / name,
            {
                "training_run": f"2026-01-01_0000_train_s{seed}",
                "dataset": {
                    "name": dataset,
                    "content_hash": "h",
                    "split": "development",
                    "first_scene_seed": 0,
                    "scene_count": 4,
                },
                "model": {"checkpoint": "checkpoint.pt", "epoch": 30 + seed},
                "robot": SCENE_CONFIGS["robot"],
                "collision": SCENE_CONFIGS["collision"],
            },
        )
        evaluations.append(name)
    rrt = "2026-01-01_0200_evaluation_rrt_connect"
    write_run(runs, rrt, {"queries": {"success_rate": 0.75}})
    evaluation = {"method": "rrt_connect", "first_scene_seed": rrt_first_seed, "scene_count": 4}
    write_config(runs / rrt, {"evaluation": evaluation, **SCENE_CONFIGS})
    queries = [{"scene_seed": seed, "success": seed != 3} for seed in range(4)]
    (runs / rrt / "queries.jsonl").write_text(
        "".join(json.dumps(query) + "\n" for query in queries), encoding="utf-8"
    )
    return runs, data, rrt, evaluations


def test_model_evaluations_are_summarized_with_the_caps_against_the_rrt_run(
    script: ModuleType, tmp_path: Path
) -> None:
    runs, data, rrt, evaluations = write_evaluations(tmp_path)

    code = script.main(
        [
            *("--name", "summary", "--runs-dir", str(runs), "--data-dir", str(data)),
            *("--evaluations", "ood_base", rrt, *evaluations),
        ]
    )

    assert code == 0
    (run,) = runs.glob("*_summary")
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["settings"] == {}
    group = metrics["evaluations"]["ood_base"]
    assert group["caps"] == {
        "scenes": 4,
        "without_an_expert_path": 2,
        "without_an_expert_path_seeds": [2, 3],
        "solved_by_rrt_without_an_expert_path": 1,
        "solved_by_rrt_without_an_expert_path_seeds": [2],
        "model_cap": 0.5,
        "rrt_success_rate": 0.75,
        "rrt_git": {"commit": COMMIT, "clean": True},
    }
    model = group["models"][0]
    assert model["evaluation_run"] == evaluations[0]
    assert model["training_run"] == "2026-01-01_0000_train_s0"
    assert (model["any_of_n_of_all_scenes"], model["any_of_n"]) == (0.5, 1.0)
    assert (model["coverage_left"], model["coverage_under"]) == (0.5, None)
    assert model["share_of_samples_with_a_link_through_the_box"] == 0.25
    assert model["failures"]["margin_only_share_without_a_link_through"] == 0.25
    assert model["git"] == {"commit": COMMIT, "clean": True}
    summary = group["summary"]["any_of_n_of_all_scenes"]
    assert summary["values"] == [0.5, 0.25]
    assert summary["spread"] == 0.25
    assert "coverage_under" not in group["summary"]
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert config["evaluations"]["ood_base"] == {"rrt_run": rrt, "evaluation_runs": evaluations}


def change_config(run: Path, key: str, value: object) -> None:
    """Sets one top-level entry of the stored config of a run."""
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    config[key] = value
    write_config(run, config)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("rrt_seeds", "scene seeds"),
        ("rrt_scenes", "another scenes config"),
        ("rrt_method", "is a run of"),
        ("model_collision", "another collision config"),
        ("model_robot", "another robot config"),
        ("other_split", "not on the same split"),
        ("disagree", "disagree on the scenes without a path"),
        ("missing_query", "no query for the scenes"),
        ("without_outside_the_split", "outside the split"),
    ],
)
def test_evaluations_that_do_not_match_their_rrt_run_leave_no_run(
    script: ModuleType,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    change: str,
    message: str,
) -> None:
    runs, data, rrt, evaluations = write_evaluations(
        tmp_path,
        without=(2, 9) if change == "without_outside_the_split" else (2, 3),
        rrt_first_seed=1 if change == "rrt_seeds" else 0,
    )
    if change == "rrt_scenes":
        change_config(runs / rrt, "scenes", {"obstacle": "train"})
    if change == "rrt_method":
        evaluation = {"method": "il", "first_scene_seed": 0, "scene_count": 4}
        change_config(runs / rrt, "evaluation", evaluation)
    if change == "model_collision":
        change_config(runs / evaluations[1], "collision", {"m": 2})
    if change == "model_robot":
        change_config(runs / evaluations[0], "robot", {"name": "another"})
    if change == "other_split":
        dataset = yaml.safe_load((runs / evaluations[1] / "config.yaml").read_text())["dataset"]
        change_config(runs / evaluations[1], "dataset", {**dataset, "split": "test"})
    if change == "disagree":
        metrics = evaluation_metrics(1, [2])
        (runs / evaluations[1] / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if change == "missing_query":
        queries = runs / rrt / "queries.jsonl"
        lines = queries.read_text(encoding="utf-8").splitlines(keepends=True)
        queries.write_text("".join(lines[:-1]), encoding="utf-8")
    before = sorted(runs.iterdir())

    code = script.main(
        [
            *("--name", "summary", "--runs-dir", str(runs), "--data-dir", str(data)),
            *("--evaluations", "ood_base", rrt, *evaluations),
        ]
    )

    assert code == 1
    assert sorted(runs.iterdir()) == before
    assert message in caplog.text


@pytest.mark.parametrize(
    ("group", "message"),
    [(["ood_base", "rrt"], "an RRT run and an evaluation run"), (["ood_base"], "an RRT run")],
)
def test_evaluations_without_an_evaluation_run_leave_no_run(
    script: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture, group: list, message: str
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()

    assert script.main(["--name", "summary", "--runs-dir", str(runs), "--evaluations", *group]) == 1
    assert list(runs.iterdir()) == []
    assert message in caplog.text


@pytest.mark.parametrize(
    "settings",
    [
        [["k5", "2026-01-01_0000_missing"]],
        [["k5"]],
        [["k5", "2026-01-01_0000_k5_s0"], ["k5", "2026-01-01_0000_k5_s0"]],
        [["k5", "2026-01-01_0000_k5_s0", "2026-01-01_0000_k5_s0"]],
        [],
    ],
    ids=["missing run", "no run", "same name twice", "same run twice", "nothing to summarize"],
)
def test_unreadable_settings_leave_no_run(
    script: ModuleType, tmp_path: Path, settings: list[list[str]]
) -> None:
    runs = tmp_path / "runs"
    write_tuning_run(runs, "k5_s0", 0.8, 0.4, epoch=30)
    before = sorted(runs.iterdir())

    arguments = ["--name", "summary", "--runs-dir", str(runs)]
    for setting in settings:
        arguments += ["--setting", *setting]

    assert script.main(arguments) == 1
    assert sorted(runs.iterdir()) == before
