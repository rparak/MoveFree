"""Tests of scripts/plot_results.py on a report and runs written by hand."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.image as mpl_image
import numpy as np
import pytest
import yaml
from matplotlib.colors import to_hex

from movefree.learning import rate_with_interval
from movefree.viz.plots import plot_style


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
    assert metrics["styles"] == ["light", "dark"]
    for name in metrics["figures"]:
        files = [f"{name}.pdf", f"{name}.png", f"{name}_dark.pdf", f"{name}_dark.png"]
        assert metrics["figures"][name]["files"] == files
        assert all((run_dir / file).is_file() for file in files)
        # The same figure on the background of its style.
        light = mpl_image.imread(run_dir / f"{name}.png")
        dark = mpl_image.imread(run_dir / f"{name}_dark.png")
        assert light.shape == dark.shape
        assert light[0, 0, :3] == pytest.approx([1.0, 1.0, 1.0])
        assert dark[0, 0, :3] == pytest.approx([0x0B / 255, 0x0F / 255, 0x17 / 255], abs=1e-3)

    def has_color(image: Path, color: str) -> bool:
        pixels = np.round(255 * mpl_image.imread(image)[..., :3]).astype(int)
        wanted = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        return bool(np.all(pixels == wanted, axis=-1).any())

    # The stages take the ramp of their style: the fallback of each ramp.
    assert has_color(run_dir / "stages.png", "#005446")
    assert not has_color(run_dir / "stages.png", "#a3ead4")
    assert has_color(run_dir / "stages_dark.png", "#a3ead4")
    assert not has_color(run_dir / "stages_dark.png", "#005446")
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


def test_stages_take_the_ramp_of_their_style(
    script: ModuleType, report: Path, repo_root: Path
) -> None:
    config = script.load_config(
        repo_root / "configs" / "viz" / "results.yaml", script.ResultsFiguresConfig
    )
    tables, mse_models = script.read_report(report)
    drawn, _ = script.figures(tables, mse_models, config, report.parent)
    draw, _ = drawn["stages"]

    def colours(dark: bool) -> set[str]:
        with plot_style(dark=dark):
            figure = draw(dark)
        return {to_hex(patch.get_facecolor()) for panel in figure.axes for patch in panel.patches}

    light_ramp = {config.stages.check, config.stages.repair, config.stages.fallback}
    dark_ramp = {config.dark_stages.check, config.dark_stages.repair, config.dark_stages.fallback}
    assert light_ramp <= colours(False) and not dark_ramp & colours(False)
    assert dark_ramp <= colours(True) and not light_ramp & colours(True)


def test_the_success_figure_carries_the_note_of_the_config(
    script: ModuleType, report: Path, repo_root: Path
) -> None:
    config = script.load_config(
        repo_root / "configs" / "viz" / "results.yaml", script.ResultsFiguresConfig
    )
    tables, mse_models = script.read_report(report)
    drawn, _ = script.figures(tables, mse_models, config, report.parent)
    draw, _ = drawn["success"]
    with plot_style():
        figure = draw(False)
    assert figure.get_supxlabel() == config.success_note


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
