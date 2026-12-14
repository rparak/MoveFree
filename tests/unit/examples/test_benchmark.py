"""Tests of examples/benchmark.py on a few scenes with the models of examples/train_model.py."""

from __future__ import annotations

import contextlib
import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from movefree.config import EvaluationConfig, ReleaseConfig, load_config

SCENES = 3
# The stages of MoveFree-IL-Hybrid in the table: passed, repaired, fell back.
STAGE_LABELS = 3


@pytest.fixture(scope="module")
def example(load_example: Callable[[str], ModuleType]) -> ModuleType:
    return load_example("benchmark")


@pytest.fixture(scope="module")
def benchmark(
    example: ModuleType,
    example_run: SimpleNamespace,
    repo_root: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, str]:
    """The example on the first scenes of its config, with the two models of the examples."""
    root = tmp_path_factory.mktemp("benchmark")
    data = yaml.safe_load((repo_root / "configs/examples/benchmark.yaml").read_text("utf-8"))
    data |= {"scene_count": SCENES, "warmup_queries": 1}
    config = root / "benchmark.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    runs_dir = root / "runs"
    output = _run(
        example,
        [
            *("--config", str(config), "--runs-dir", str(runs_dir)),
            *("--training-run", str(example_run.training_run)),
            *("--training-run", str(example_run.mse_run)),
        ],
    )
    return runs_dir, output


def _run(example: ModuleType, argv: list[str]) -> str:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert example.main(argv) == 0
    return output.getvalue()


def test_every_setting_and_model_is_a_stored_run_of_the_evaluation(
    benchmark: tuple[Path, str], example_run: SimpleNamespace
) -> None:
    runs_dir, _ = benchmark
    runs = {run.name.split("_benchmark_")[1]: run for run in runs_dir.iterdir()}
    # RRT-Connect once; each learned method once per model.
    assert sorted(runs) == [
        "il_hybrid_model_1",
        "il_hybrid_model_2",
        "il_model_1",
        "il_model_2",
        "rrt_connect",
    ]
    for name, run in runs.items():
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["queries"]["count"] == SCENES
        assert (run / "queries.jsonl").is_file()
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        # Recorded as the published runs are, with the model it used.
        assert config["script"] == "evaluate.py"
        if name.endswith("model_2"):
            assert config["planner"]["training_run"] == str(example_run.mse_run.resolve())


def test_the_table_shows_the_models_side_by_side_with_the_display_names(
    benchmark: tuple[Path, str], example_run: SimpleNamespace
) -> None:
    _, output = benchmark
    table = output.split("\n\n")[-1].splitlines()
    rows = [re.split(r"\s{2,}", line) for line in table]
    assert rows[0][:4] == ["Setting", "Method", "Model", "Success"]
    cvae, mse = example_run.training_run.name, example_run.mse_run.name
    assert [row[:3] for row in rows[1:]] == [
        ["rrt_connect", "RRT-Connect (baseline)", "-"],
        ["il", "MoveFree-IL (CVAE)", cvae],
        ["il", "MoveFree-IL (MSE)", mse],
        ["il_hybrid", "MoveFree-IL-Hybrid (CVAE)", cvae],
        ["il_hybrid", "MoveFree-IL-Hybrid (MSE)", mse],
    ]
    assert rows[1][3] == f"{SCENES} of {SCENES}"
    # Every query of the hybrid ends at one of its three stages.
    for row in rows[4:]:
        counts = [int(part.split()[0]) for part in row[6].split(" / ")]
        assert len(counts) == STAGE_LABELS
        assert sum(counts) == SCENES


def test_a_summary_without_a_value_is_a_dash(example: ModuleType) -> None:
    metrics = {
        "queries": {"count": 4, "no_scene": 1, "successes": 0},
        "planning_time_s": None,
        "trajectory_duration_s": None,
        "repairs": None,
    }

    (_, row) = example.table([("il_n16", "MoveFree-IL (MSE)", "run", metrics)]).splitlines()

    # Successes are counted of the queries with a scene, as the success rate of the run.
    assert re.split(r"\s{2,}", row) == [
        "il_n16",
        "MoveFree-IL (MSE)",
        "run",
        "0 of 3",
        "-",
        "-",
        "-",
    ]


def test_the_default_config_uses_the_released_model(repo_root: Path) -> None:
    config = load_config(repo_root / "configs/examples/benchmark.yaml", EvaluationConfig)
    release = load_config(repo_root / "configs/release/v1.0.0.yaml", ReleaseConfig)
    (model,) = config.models
    assert Path(model.training_run).name in {Path(run).name for run in release.models}
    assert [setting.method for setting in config.settings] == ["rrt_connect", "il", "il_hybrid"]
    final_test = load_config(repo_root / "configs/evaluation/final_test.yaml", EvaluationConfig)
    assert config.scenes == final_test.scenes
    assert config.first_scene_seed == final_test.first_scene_seed


def _config(example: ModuleType, tmp_path: Path, **changes: object) -> Path:
    data = yaml.safe_load(Path(example.DEFAULT_CONFIG).read_text(encoding="utf-8"))
    data |= {"scene_count": 1, "warmup_queries": 0} | changes
    config = tmp_path / "benchmark.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


def test_the_model_of_the_config_is_the_default(
    example: ModuleType, example_run: SimpleNamespace, tmp_path: Path
) -> None:
    models = [{"name": "cvae", "training_run": str(example_run.training_run)}]
    config = _config(example, tmp_path, models=models)
    runs_dir = tmp_path / "runs"

    output = _run(example, ["--config", str(config), "--runs-dir", str(runs_dir)])

    # One model: the runs are named by their setting alone.
    assert sorted(run.name.split("_benchmark_")[1] for run in runs_dir.iterdir()) == [
        "il",
        "il_hybrid",
        "rrt_connect",
    ]
    assert re.search(rf"MoveFree-IL \(CVAE\)\s+{example_run.training_run.name}", output)


def test_a_missing_released_model_stops_the_example_before_any_run(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A released run that was not fetched, named by the config or on the command line.
    released = str(tmp_path / "2026-12-06_1632_final_cvae_s0_base_s0")
    config = _config(example, tmp_path, models=[{"name": "cvae", "training_run": released}])

    for extra in ([], ["--training-run", released]):
        code = example.main(["--config", str(config), "--runs-dir", str(tmp_path / "runs"), *extra])

        assert code == 1
        assert not (tmp_path / "runs").exists()
        error = capsys.readouterr().err
        assert "is not a finished run" in error
        assert "fetch_models.py --release" in error


def test_a_missing_named_model_stops_the_example_before_any_run(
    example: ModuleType,
    example_run: SimpleNamespace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = example.main(
        [
            *("--config", str(_config(example, tmp_path)), "--runs-dir", str(tmp_path / "runs")),
            *("--training-run", str(example_run.training_run)),
            *("--training-run", str(tmp_path / "missing")),
        ]
    )

    assert code == 1
    assert not (tmp_path / "runs").exists()
    error = capsys.readouterr().err
    assert "missing is not a finished run" in error
    # A model the user names is not one to fetch.
    assert "fetch_models.py" not in error


def test_a_failing_run_stops_the_example(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = [
        {"name": "rrt_connect", "method": "rrt_connect", "planner": "planners/missing.yaml"}
    ]
    config = _config(example, tmp_path, settings=settings, models=[])

    code = example.main(["--config", str(config), "--runs-dir", str(tmp_path / "runs")])

    assert code == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ")
    assert "missing.yaml" in error


def test_the_help_lists_the_released_training_runs(
    example: ModuleType, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        example.main(["--help"])

    shown = capsys.readouterr().out
    release = load_config(repo_root / "configs/release/v1.0.0.yaml", ReleaseConfig)
    assert len(release.models) == 6
    for run in release.models:
        assert f"runs/{run}" in shown


def test_a_config_that_does_not_fit_is_refused_in_one_line(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(example, tmp_path, scene_count="many")

    with pytest.raises(SystemExit) as refused:
        example.main(["--config", str(config), "--runs-dir", str(tmp_path / "runs")])

    assert refused.value.code == 2
    assert "scene_count" in capsys.readouterr().err
