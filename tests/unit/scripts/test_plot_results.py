"""Tests of scripts/plot_results.py on a report and runs written by hand."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from movefree.learning import rate_with_interval


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("plot_results")


def write(folder: Path, config: dict[str, Any], metrics: dict[str, Any]) -> Path:
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return folder


def row(run: str, method: str, count: int, **values: object) -> dict[str, Any]:
    return {
        "run": run,
        "method": method,
        "setting": None,
        "model": values.get("model"),
        "planner_seed": values.get("planner_seed", 0),
        "candidates": values.get("candidates"),
        "training_scene_fraction": values.get("fraction"),
        "success": rate_with_interval(count, 100, 0.95),
        "planning_time_s": {"median": values.get("median", 0.01), "p95": 0.05},
        "repairs": values.get("repairs"),
    }


def evaluation_run(runs_dir: Path, name: str, steps: dict[str, float]) -> None:
    """The query log and the step times of an evaluation run."""
    queries = [{"warmup": index == 0, "planning_time": 0.01 * (index + 1)} for index in range(5)]
    queries.append({"warmup": False, "planning_time": None})
    metrics = {
        "step_time_s": {step: {"mean": mean} for step, mean in steps.items()},
        "postprocessing_time_s": {"mean": 0.03},
    }
    folder = write(runs_dir / name, {"script": "evaluate.py"}, metrics)
    lines = "\n".join(json.dumps(query) for query in queries)
    (folder / "queries.jsonl").write_text(lines + "\n", encoding="utf-8")


@pytest.fixture
def report(tmp_path: Path) -> Path:
    runs_dir = tmp_path / "runs"
    stages = {"by_stage": {"check": 70, "repair": 22, "fallback": 8}}
    final = [
        row("rrt", "rrt_connect", 99, planner_seed=1),
        row("il", "il", 85, model="s0", candidates=16, fraction=1.0),
        row("hybrid", "il_hybrid", 99, model="s0", candidates=16, fraction=1.0, repairs=stages),
    ]
    ablation = [
        row("il8", "il", 80, model="s0", candidates=8, fraction=1.0),
        row("il_n1_mse", "il", 20, model="mse_s0", candidates=1, fraction=1.0),
    ]
    evaluation_run(runs_dir, "rrt", {"search": 0.08, "shortcut_and_prune": 0.2})
    evaluation_run(runs_dir, "il", {"sampling": 0.0004, "check": 0.02})
    evaluation_run(runs_dir, "hybrid", {"sampling": 0.0004, "check": 0.02, "repair": 0.0})
    tables = {"final_test": final, "n_ablation": ablation, "coverage": [], "inference": []}
    return write(
        runs_dir / "2026-12-09_1200_final_report",
        {"script": "report_final.py", "report": {"roles": {"mse_models": ["mse_s0"]}}},
        {"tables": tables},
    )


def test_figures_are_drawn_from_the_report_and_those_without_runs_left_out(
    script: ModuleType, report: Path, repo_root: Path
) -> None:
    config = repo_root / "configs" / "viz" / "results.yaml"

    code = script.main(
        [
            *("--report", str(report), "--config", str(config), "--name", "figures"),
            *("--runs-dir", str(report.parent)),
        ]
    )

    assert code == 0
    (run_dir,) = report.parent.glob("*_figures")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["figures"]) == {
        "success",
        "planning_time",
        "step_time",
        "stages",
        "candidates",
    }
    for name in metrics["figures"]:
        assert (run_dir / f"{name}.pdf").is_file() and (run_dir / f"{name}.png").is_file()
    # The OOD sets and the dataset-size table are not in the report yet.
    assert metrics["skipped"] == {"training_scenes": "no table dataset_size"}
    assert metrics["figures"]["stages"]["runs"] == ["hybrid"]
    # The MSE model as a planner (N = 1) stands on no curve of the CVAE.
    assert metrics["figures"]["candidates"]["runs"] == ["il8", "il", "hybrid"]
    assert metrics["report_run"] == report.name


def test_the_numbers_of_the_figures_come_from_the_runs(
    script: ModuleType, report: Path, repo_root: Path
) -> None:
    config = script.load_config(
        repo_root / "configs" / "viz" / "results.yaml", script.ResultsFiguresConfig
    )
    runs_dir = report.parent
    tables, mse_models = script.read_report(report)
    assert mse_models == ("mse_s0",)

    # The warm-up and a query without a time are left out.
    assert script.timed_planning_times(runs_dir / "rrt") == pytest.approx([0.02, 0.03, 0.04, 0.05])
    steps = dict(script.step_means(tables["final_test"], runs_dir, config))
    assert steps["search"] == {"rrt_connect": 0.08}
    assert steps["post-processing"] == {"rrt_connect": 0.03, "il": 0.03, "il_hybrid": 0.03}
    # A step never run (mean 0) is left out.
    assert steps["repair"] == {}
    assert script.run_label(tables["final_test"][0]) == "p1"
    rows = script.curve_rows(tables, ["n_ablation", "final_test", "final_test"], mse_models)
    assert [row["run"] for row in rows] == ["il8", "il", "hybrid"]
    points = dict(script.curve_points(rows, "training_scene_fraction", 100.0))
    assert [point.x for point in points["il"]] == [100.0, 100.0]
    assert [point.median_time for point in points["il_hybrid"]] == [0.01]


def test_a_run_that_is_not_a_report_is_refused_and_nothing_is_written(
    script: ModuleType, report: Path, repo_root: Path
) -> None:
    config = repo_root / "configs" / "viz" / "results.yaml"
    before = sorted(report.parent.iterdir())

    def run(report_dir: Path, runs_dir: Path) -> int:
        return script.main(
            [
                *("--report", str(report_dir), "--config", str(config), "--name", "figures"),
                *("--runs-dir", str(runs_dir)),
            ]
        )

    other = run(report.parent / "rrt", report.parent)
    # A report outside the folder of all runs is refused: the figures would be written there.
    outside = run(report, report.parent / "rrt")
    (report.parent / "il" / "queries.jsonl").unlink()
    lost = run(report, report.parent)

    assert other == 1 and outside == 1 and lost == 1
    assert sorted(report.parent.iterdir()) == before
