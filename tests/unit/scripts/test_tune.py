"""Tests of scripts/tune.py with stand-ins for the training and the analysis script."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import yaml

TRAINING_METRICS = {"selected": {"epoch": 20}, "validation_passes": {"mean_time_s": 1.5}}


def analysis_metrics(any_of_n: float) -> dict:
    """The metrics of an analysis of the baseline, as far as a row of the table reads them."""
    rate = {"rate": any_of_n, "count": 0, "total": 10, "interval": [0.0, 1.0]}
    return {
        "validation_scenes": {
            "scenes": 10,
            "held_out": False,
            "obstacle_of_another_scene": {
                "other_obstacle": {"any_of_n_success": rate, "per_sample_success": rate},
                "largest_waypoint_shift_rad": {"median": 0.3},
            },
            "any_of_n_success": rate,
            "per_sample_success": rate,
            "class_coverage": rate,
            "classes": {},
            "deviation_from_the_straight_motion": {
                "all": {"ratio_to_the_mean_of_the_expert": {"median": 0.7}}
            },
            "failures": {"paths": 10, "obstacle": {"link_through_obstacle": 5}},
        },
        "training_scenes": {"scenes": 20, "any_of_n_success": rate, "per_sample_success": rate},
    }


# A stand-in for a script that writes a run: a folder with a time stamp and the name,
# holding the arguments it was given and the metrics that the test prepared for its name.
STAND_IN = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path

    arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    name, runs = arguments["--name"], Path(arguments["--runs-dir"])
    prepared = json.loads((Path(__file__).parent / "prepared.json").read_text())
    if name in prepared["fail"]:
        print("error: this run was told to fail", file=sys.stderr)
        sys.exit(1)
    print(f"a warning of {name}", file=sys.stderr)
    run = runs / f"2026-01-01_0000_{name}"
    run.mkdir(parents=True)
    (run / "arguments.json").write_text(json.dumps(arguments))
    if name not in prepared["unfinished"]:
        metrics = prepared["analysis"] if name.startswith("analysis_") else prepared["training"]
        if name.startswith("analysis_"):
            metrics = metrics[name]
        (run / "metrics.json").write_text(json.dumps(metrics))
    """
)


@pytest.fixture
def script(
    load_script: Callable[[str], ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ModuleType:
    module = load_script("tune")
    stand_ins = tmp_path / "scripts"
    stand_ins.mkdir()
    for name in ("train.py", "analyze_model.py"):
        (stand_ins / name).write_text(STAND_IN, encoding="utf-8")
    monkeypatch.setattr(module, "SCRIPTS_DIR", stand_ins)
    return module


def prepare(tmp_path: Path, rates: dict[str, float], **marked: list[str]) -> None:
    prepared = {
        "training": TRAINING_METRICS,
        "analysis": {f"analysis_{name}": analysis_metrics(rate) for name, rate in rates.items()},
        "fail": marked.get("fail", []),
        "unfinished": marked.get("unfinished", []),
    }
    (tmp_path / "scripts" / "prepared.json").write_text(json.dumps(prepared), encoding="utf-8")


def tuning_config(tmp_path: Path, **changes: object) -> Path:
    config = {
        "base": "training/mse.yaml",
        "analysis": "analysis/model.yaml",
        "fixed": [{"key": "optimization.epochs", "value": 20}],
        "grid": [{"key": "optimization.batch_size", "values": [32, 64]}],
        "seeds": [0, 1],
    } | changes
    path = tmp_path / "tuning.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def arguments(tmp_path: Path, name: str = "grid") -> list[str]:
    return [
        *("--config", str(tmp_path / "tuning.yaml"), "--name", name),
        *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(tmp_path / "data")),
    ]


def test_every_setting_and_seed_is_trained_and_analyzed_as_a_run_of_its_own(
    script: ModuleType, repo_root: Path, tmp_path: Path
) -> None:
    names = [f"grid_batch_size{size}_s{seed}" for size in (32, 64) for seed in (0, 1)]
    prepare(tmp_path, dict(zip(names, (0.2, 0.4, 0.5, 0.9), strict=True)))
    tuning_config(tmp_path)

    code = script.main(arguments(tmp_path))

    assert code == 0
    runs = tmp_path / "runs"
    (run_dir,) = (path for path in runs.iterdir() if path.name.endswith("_grid"))
    # The training config of every model is written into the folder of the tuning run:
    # the base config with the fixed value, the value of its setting and its seed.
    written = sorted(path.name for path in (run_dir / "configs").iterdir())
    assert written == sorted(f"{name.removeprefix('grid_')}.yaml" for name in names)
    last = yaml.safe_load((run_dir / "configs" / "batch_size64_s1.yaml").read_text())
    base = yaml.safe_load((repo_root / "configs" / "training" / "mse.yaml").read_text())
    assert last["optimization"] == base["optimization"] | {"epochs": 20, "batch_size": 64}
    assert last["seed"] == 1
    # Everything else is the base config, with the values that it leaves to their defaults.
    changed = ("optimization", "seed")
    assert {key: value for key, value in last.items() if key not in changed} == {
        key: value for key, value in base.items() if key not in changed
    } | {"cvae": None, "data": base["data"] | {"target": "absolute"}}
    # Every model is trained from its config and its training run is then analyzed.
    for name in names:
        trained = json.loads((runs / f"2026-01-01_0000_{name}" / "arguments.json").read_text())
        assert trained["--config"] == str(
            run_dir / "configs" / f"{name.removeprefix('grid_')}.yaml"
        )
        assert trained["--data-dir"] == str(tmp_path / "data")
        analyzed = json.loads(
            (runs / f"2026-01-01_0000_analysis_{name}" / "arguments.json").read_text()
        )
        assert analyzed["--run"] == str(runs / f"2026-01-01_0000_{name}")
        assert analyzed["--config"] == str(repo_root / "configs" / "analysis" / "model.yaml")
    # The table: a row per model with its two runs, and mean and range per setting.
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert [model["name"] for model in metrics["models"]] == [
        name.removeprefix("grid_") for name in names
    ]
    first = metrics["models"][0]
    assert first["training_run"] == f"2026-01-01_0000_{names[0]}"
    assert first["analysis_run"] == f"2026-01-01_0000_analysis_{names[0]}"
    assert (first["values"], first["seed"]) == ({"optimization.batch_size": 32}, 0)
    assert (first["validation_any_of_n"], first["selected_epoch"]) == (0.2, 20)
    assert list(metrics["settings"]) == ["batch_size32", "batch_size64"]
    assert metrics["settings"]["batch_size64"]["validation_any_of_n"] == {
        "mean": pytest.approx(0.7),
        "min": 0.5,
        "max": 0.9,
        "values": [0.5, 0.9],
    }
    # What the scripts print is kept with the tuning run, one file per script and model.
    logs = sorted(path.name for path in (run_dir / "logs").iterdir())
    assert logs == sorted(
        f"{name.removeprefix('grid_')}_{script_name}.log"
        for name in names
        for script_name in ("train", "analyze_model")
    )
    assert (run_dir / "logs" / "batch_size32_s0_train.log").read_text() == (
        f"a warning of {names[0]}\n"
    )
    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored["script"] == "tune.py"
    assert [model["name"] for model in stored["models"]] == [
        name.removeprefix("grid_") for name in names
    ]


def test_failed_training_or_analysis_stops_the_tuning_run_without_metrics(
    script: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    names = [f"stop_batch_size{size}_s0" for size in (32, 64)]
    tuning_config(tmp_path, seeds=[0])
    cases = {
        "the training fails": {"fail": [names[1]]},
        "the analysis fails": {"fail": [f"analysis_{names[1]}"]},
        "the training leaves no finished run": {"unfinished": [names[0]]},
    }
    for index, (case, marked) in enumerate(cases.items()):
        prepare(tmp_path, dict.fromkeys(names, 0.5), **marked)
        name = f"stop{index}"
        prepared = json.loads((tmp_path / "scripts" / "prepared.json").read_text())
        # The names of the runs follow the name of the tuning run.
        renamed = json.dumps(prepared).replace("stop_", f"{name}_")
        (tmp_path / "scripts" / "prepared.json").write_text(renamed, encoding="utf-8")

        code = script.main(arguments(tmp_path, name))

        assert code == 1, case
        (run_dir,) = (path for path in (tmp_path / "runs").iterdir() if path.name.endswith(name))
        assert not (run_dir / "metrics.json").exists(), case
    assert "this run was told to fail" in caplog.text
    assert "new finished run folder(s)" in caplog.text


def test_tuning_config_that_makes_no_settings_leaves_no_folder(
    script: ModuleType, tmp_path: Path
) -> None:
    prepare(tmp_path, {})
    for changes in (
        {"grid": [{"key": "optimization.batch_sizes", "values": [32]}]},
        {"base": "training/none.yaml"},
        {"analysis": "analysis/none.yaml"},
        {"grid": [{"key": "optimization.batch_size", "values": [0]}]},
    ):
        tuning_config(tmp_path, **changes)

        assert script.main(arguments(tmp_path)) == 1
    assert not (tmp_path / "runs").exists()


def test_runs_of_an_earlier_attempt_with_the_same_names_are_not_taken_for_new_ones(
    script: ModuleType, tmp_path: Path
) -> None:
    names = [f"again_batch_size{size}_s0" for size in (32, 64)]
    prepare(tmp_path, dict(zip(names, (0.25, 0.75), strict=True)))
    tuning_config(tmp_path, seeds=[0])
    runs = tmp_path / "runs"
    # Finished runs of the same names from another day, with other numbers.
    for name in names:
        for stale in (name, f"analysis_{name}"):
            folder = runs / f"2025-06-01_1200_{stale}"
            folder.mkdir(parents=True)
            metrics = analysis_metrics(0.0) if stale.startswith("analysis_") else TRAINING_METRICS
            (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    assert script.main(arguments(tmp_path, "again")) == 0

    (run_dir,) = (path for path in runs.iterdir() if path.name.endswith("_again"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for model, name, rate in zip(metrics["models"], names, (0.25, 0.75), strict=True):
        assert model["training_run"] == f"2026-01-01_0000_{name}"
        assert model["analysis_run"] == f"2026-01-01_0000_analysis_{name}"
        assert model["validation_any_of_n"] == rate
    # A second attempt in the same minute would write the same folders again: the
    # stand-in cannot, the real scripts refuse, and the tuning run stops.
    assert script.main(arguments(tmp_path, "again")) == 1


def test_metrics_that_are_not_those_of_an_analysis_stop_the_run_with_their_names(
    script: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    name = "broken_batch_size32_s0"
    prepare(tmp_path, {name: 0.5})
    prepared = json.loads((tmp_path / "scripts" / "prepared.json").read_text())
    del prepared["analysis"][f"analysis_{name}"]["training_scenes"]
    (tmp_path / "scripts" / "prepared.json").write_text(json.dumps(prepared), encoding="utf-8")
    tuning_config(tmp_path, seeds=[0], grid=[{"key": "optimization.batch_size", "values": [32]}])

    assert script.main(arguments(tmp_path, "broken")) == 1
    assert f"2026-01-01_0000_analysis_{name} are not those of a training and of its analysis" in (
        caplog.text
    )
    assert "KeyError: 'training_scenes'" in caplog.text


def test_dataset_of_all_runs_can_be_named_when_the_tuning_run_is_started(
    script: ModuleType, tmp_path: Path
) -> None:
    name = "other_batch_size32_s0"
    prepare(tmp_path, {name: 0.5})
    tuning_config(tmp_path, seeds=[0], grid=[{"key": "optimization.batch_size", "values": [32]}])

    code = script.main([*arguments(tmp_path, "other"), "--dataset", "2026-12-03_2100_large"])

    assert code == 0
    (run_dir,) = (path for path in (tmp_path / "runs").iterdir() if path.name.endswith("_other"))
    # The folder replaces that of the base config in every training config, and the
    # tuning run records it.
    written = yaml.safe_load((run_dir / "configs" / "batch_size32_s0.yaml").read_text())
    assert written["data"]["dataset"] == "2026-12-03_2100_large"
    assert written["data"]["train_split"] == "train"
    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored["dataset"] == "2026-12-03_2100_large"
    # A name that is no folder name is refused before anything is made, and so is a dataset
    # that the tuning config names as well.
    assert script.main([*arguments(tmp_path, "bad"), "--dataset", "../elsewhere"]) == 1
    tuning_config(tmp_path, seeds=[0], grid=[{"key": "data.dataset", "values": ["a", "b"]}])
    assert script.main([*arguments(tmp_path, "twice"), "--dataset", "c"]) == 1
    assert not any(path.name.endswith(("_bad", "_twice")) for path in (tmp_path / "runs").iterdir())
