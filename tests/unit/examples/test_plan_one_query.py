"""Tests of examples/plan_one_query.py with the model of the training example."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from movefree.config import ILHybridPlannerConfig, load_config
from movefree.planning import PlanResult, PlanStatus
from movefree.scenes import Scene

Planned = tuple[Any, Scene, dict[str, PlanResult]]

# Every method solves it with the published model; RRT-Connect also without one.
SCENE_SEED = 121006


@pytest.fixture(scope="module")
def example(load_example: Callable[[str], ModuleType]) -> ModuleType:
    return load_example("plan_one_query")


@pytest.fixture(scope="module")
def planned(example: ModuleType, example_run: SimpleNamespace) -> Planned:
    configs = example.load_configs(example_run.training_run)
    scene = example.SceneGenerator(
        configs.robot, configs.scenes, configs.collision, example.REPO_ROOT
    ).generate(SCENE_SEED)
    return configs, scene, example.plan_all(configs, scene, planner_seed=0)


def test_the_released_model_is_the_default(example: ModuleType, repo_root: Path) -> None:
    configs = example.load_configs()
    published = load_config(repo_root / "configs/planners/il_hybrid.yaml", ILHybridPlannerConfig)
    assert configs.il.training_run == configs.il_hybrid.training_run == published.training_run


def test_every_method_plans_the_query(
    example: ModuleType, planned: Planned, example_run: SimpleNamespace
) -> None:
    configs, scene, results = planned
    assert list(results) == list(example.METHODS)
    assert configs.model_kind == "cvae"
    assert configs.il_hybrid.training_run == example_run.training_run
    # The expert solves it, and the hybrid at the latest by its fallback.
    for method in ("rrt_connect", "il_hybrid"):
        result = results[method]
        assert result.status is PlanStatus.SUCCESS
        np.testing.assert_array_equal(result.path[0], scene.q_start)
        np.testing.assert_array_equal(result.path[-1], scene.q_goal)
        assert result.trajectory is not None
    assert results["il_hybrid"].details["stage"] in example.STAGES


def test_the_table_has_a_row_per_method_by_its_display_name(
    example: ModuleType, planned: Planned
) -> None:
    configs, _, results = planned
    lines = example.table(configs, results).splitlines()
    assert lines[0].split()[:2] == ["Method", "Outcome"]
    assert [line.split("  ")[0] for line in lines[1:]] == [
        "RRT-Connect (baseline)",
        "MoveFree-IL (CVAE)",
        "MoveFree-IL-Hybrid (CVAE)",
    ]
    hybrid = lines[3]
    assert any(label in hybrid for label in example.STAGES.values())


def test_replay_plays_the_timed_motion_with_the_goal_as_ghost(
    example: ModuleType, planned: Planned, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs, scene, results = planned
    played = {}

    def fake_play(
        renderer: object,
        frames: np.ndarray,
        ghost: np.ndarray,
        overlays: list,
        frames_per_second: int,
        loops: int | None = None,
    ) -> None:
        played.update(frames=frames, ghost=ghost, overlays=overlays, fps=frames_per_second)

    monkeypatch.setattr(example, "play_in_window", fake_play)
    example.replay(configs, scene, results["il_hybrid"], planner_seed=0)

    np.testing.assert_array_equal(played["ghost"], scene.q_goal)
    np.testing.assert_allclose(played["frames"][0], scene.q_start)
    np.testing.assert_allclose(played["frames"][-1], scene.q_goal)
    assert len(played["overlays"]) == 1
    # Real time: the motion lasts as long as the trajectory, plus the rests at its ends.
    assert len(played["frames"]) >= results["il_hybrid"].duration * played["fps"]


def test_main_prints_the_table_and_replays_on_request(
    example: ModuleType,
    example_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    replayed = []
    monkeypatch.setattr(example, "replay", lambda *arguments: replayed.append(arguments))

    code = example.main(
        [
            *("--scene-seed", str(SCENE_SEED), "--training-run", str(example_run.training_run)),
            *("--replay", "rrt_connect"),
        ]
    )

    assert code == 0
    output = capsys.readouterr().out
    assert output.startswith(f"Scene {SCENE_SEED}, planner seed 0")
    assert "RRT-Connect (baseline)" in output
    (arguments,) = replayed
    assert arguments[2].status is PlanStatus.SUCCESS


def test_main_refuses_to_replay_a_method_without_a_path(
    example: ModuleType,
    planned: Planned,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configs, _, results = planned
    failed = {**results, "il": _without_path(results["il"])}
    monkeypatch.setattr(example, "plan_all", lambda *arguments: failed)
    monkeypatch.setattr(example, "replay", lambda *arguments: pytest.fail("replayed"))

    code = example.main(["--training-run", str(configs.il.training_run), "--replay", "il"])

    assert code == 1
    assert "MoveFree-IL (CVAE) found no path" in capsys.readouterr().err


def _without_path(result: PlanResult) -> PlanResult:
    return dataclasses.replace(
        result, status=PlanStatus.NO_FREE_CANDIDATE, path=None, trajectory=None, duration=None
    )


def test_the_learned_methods_are_named_by_the_kind_of_their_model(
    example: ModuleType, planned: Planned
) -> None:
    configs, _, _ = planned
    mse = dataclasses.replace(configs, model_kind="mse")
    assert [mse.name(method) for method in example.METHODS] == [
        "RRT-Connect (baseline)",
        "MoveFree-IL (MSE)",
        "MoveFree-IL-Hybrid (MSE)",
    ]


def test_a_missing_model_gives_an_error_message(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = example.main(["--training-run", str(tmp_path / "missing")])

    assert code == 1
    assert "is not a finished run" in capsys.readouterr().err


def test_the_released_model_is_named_when_it_is_missing(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(run_dir: Path) -> None:
        raise example.TrainedRunError(f"{run_dir} is not a finished run")

    monkeypatch.setattr(example, "load_trained_run", missing)

    assert example.main([]) == 1
    assert "fetch_models.py --release configs/release/v1.0.0.yaml" in capsys.readouterr().err


def test_a_relative_training_run_is_taken_from_the_working_directory(
    example: ModuleType,
    example_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = []
    monkeypatch.setattr(example, "load_configs", lambda run: loaded.append(run) or 1 / 0)
    monkeypatch.chdir(example_run.training_run.parent)

    with pytest.raises(ZeroDivisionError):
        example.main(["--training-run", example_run.training_run.name])

    assert loaded == [example_run.training_run.resolve()]


def test_no_viewer_window_gives_an_error_message(
    example: ModuleType,
    example_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_window(*arguments: object) -> None:
        raise example.ViewerWindowError("cannot open a viewer window: no display")

    monkeypatch.setattr(example, "replay", no_window)

    code = example.main(
        [
            *("--scene-seed", str(SCENE_SEED), "--training-run", str(example_run.training_run)),
            *("--replay", "rrt_connect"),
        ]
    )

    assert code == 1
    assert "start the example with mjpython" in capsys.readouterr().err
