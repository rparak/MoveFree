"""Tests of examples/benchmark.py on a few scenes with the model of the training example."""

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
    """The example on the first scenes of its config, with the model of the training example."""
    root = tmp_path_factory.mktemp("benchmark")
    data = yaml.safe_load((repo_root / "configs/examples/benchmark.yaml").read_text("utf-8"))
    data |= {"scene_count": SCENES, "warmup_queries": 1}
    data["models"] = [{"name": "example", "training_run": str(example_run.training_run)}]
    config = root / "benchmark.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    runs_dir = root / "runs"
    output = _run(example, ["--config", str(config), "--runs-dir", str(runs_dir)])
    return runs_dir, output


def _run(example: ModuleType, argv: list[str]) -> str:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert example.main(argv) == 0
    return output.getvalue()


def test_every_setting_is_a_stored_run_of_the_evaluation_script(
    benchmark: tuple[Path, str],
) -> None:
    runs_dir, _ = benchmark
    runs = sorted(runs_dir.iterdir())
    assert sorted(run.name.split("_benchmark_")[1] for run in runs) == [
        "il",
        "il_hybrid",
        "rrt_connect",
    ]
    for run in runs:
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["queries"]["count"] == SCENES
        assert (run / "queries.jsonl").is_file()


def test_the_table_shows_every_setting_with_the_display_name_of_its_method(
    benchmark: tuple[Path, str],
) -> None:
    _, output = benchmark
    table = output.split("\n\n", 1)[1].splitlines()
    rows = [re.split(r"\s{2,}", line) for line in table]
    assert rows[0][:3] == ["Setting", "Method", "Success"]
    assert [row[:2] for row in rows[1:]] == [
        ["rrt_connect", "RRT-Connect (baseline)"],
        ["il", "MoveFree-IL (CVAE)"],
        ["il_hybrid", "MoveFree-IL-Hybrid (CVAE)"],
    ]
    assert rows[1][2] == f"{SCENES} of {SCENES}"
    # Every query of the hybrid ends at one of its three stages.
    counts = [int(part.split()[0]) for part in rows[3][5].split(" / ")]
    assert len(counts) == STAGE_LABELS
    assert sum(counts) == SCENES


def test_a_summary_without_a_value_is_a_dash(example: ModuleType) -> None:
    metrics = {
        "queries": {"count": 4, "no_scene": 1, "successes": 0},
        "planning_time_s": None,
        "trajectory_duration_s": None,
        "repairs": None,
    }

    (_, row) = example.table([("il_n16", "MoveFree-IL (MSE)", metrics)]).splitlines()

    # Successes are counted of the queries with a scene, as the success rate of the run.
    assert re.split(r"\s{2,}", row) == ["il_n16", "MoveFree-IL (MSE)", "0 of 3", "-", "-", "-"]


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


def test_a_missing_model_stops_the_example_before_any_run(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = [{"name": "missing", "training_run": str(tmp_path / "missing")}]
    config = _config(example, tmp_path, models=missing)

    code = example.main(["--config", str(config), "--runs-dir", str(tmp_path / "runs")])

    assert code == 1
    assert not (tmp_path / "runs").exists()
    error = capsys.readouterr().err
    assert "is not a finished run" in error
    assert "fetch_models.py --release" in error


def test_a_failing_run_stops_the_example(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = [
        {"name": "rrt_connect", "method": "rrt_connect", "planner": "planners/missing.yaml"}
    ]
    config = _config(example, tmp_path, settings=settings, models=[])

    code = example.main(["--config", str(config), "--runs-dir", str(tmp_path / "runs")])

    assert code == 1
    assert "the run of setting rrt_connect failed: see the error above" in capsys.readouterr().err
