"""Tests of examples/plan_scene.py with the model of the training example."""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from movefree.config import CollisionConfig, ReleaseConfig, RenderConfig, RobotConfig, load_config
from movefree.learning import TrainedRunError
from movefree.planning import PlanResult, PlanStatus, build_planning_scene
from movefree.scenes import Obstacle, SceneGenerationError
from movefree.setup import Setup
from movefree.viz import ViewerWindowError

# A scene of the final test that every method solves with the published model.
SCENE_SEED = "121006"


@pytest.fixture(scope="module")
def example(load_example: Callable[[str], ModuleType]) -> ModuleType:
    return load_example("plan_scene")


def run(example: ModuleType, capsys: pytest.CaptureFixture[str], *argv: str) -> list[str]:
    """Runs the example; returns the lines it printed."""
    assert example.main(list(argv)) == 0
    return capsys.readouterr().out.splitlines()


def rows(lines: list[str]) -> list[str]:
    """The result lines of the output: one per method, by its display name."""
    return [line for line in lines if " planning " in line]


def test_a_random_scene_is_planned_with_every_method(
    example: ModuleType, example_run: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = run(
        example, capsys, "--seed", SCENE_SEED, "--training-run", str(example_run.training_run)
    )

    columns = [re.split(r"\s{2,}", line) for line in rows(lines)]
    assert [column[0] for column in columns] == [
        "RRT-Connect (baseline)",
        "MoveFree-IL (CVAE)",
        "MoveFree-IL-Hybrid (CVAE)",
    ]
    # The expert solves it, and the hybrid at the latest by its fallback.
    assert columns[0][1] == "success"
    hybrid = columns[2][1]
    assert hybrid.startswith("success, ")
    assert any(stage in hybrid for stage in example.STAGES.values())
    assert "outside the training scenes" not in "\n".join(lines)


def test_the_learned_methods_are_named_by_the_kind_of_their_model(
    example: ModuleType,
    example_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The kind comes from the training run of the method: here it says MSE.
    monkeypatch.setattr(
        example,
        "load_trained_run",
        lambda run: SimpleNamespace(training=SimpleNamespace(model="mse")),
    )

    lines = run(
        example, capsys, "--seed", SCENE_SEED, "--training-run", str(example_run.training_run)
    )

    assert [re.split(r"\s{2,}", line)[0] for line in rows(lines)] == [
        "RRT-Connect (baseline)",
        "MoveFree-IL (MSE)",
        "MoveFree-IL-Hybrid (MSE)",
    ]


def test_the_own_scene_is_planned_with_a_note_on_the_training_scenes(
    example: ModuleType, example_run: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = run(
        example,
        capsys,
        *("--own-scene", "--method", "il-hybrid", "--training-run", str(example_run.training_run)),
    )

    assert "Your own scene may lie outside the training scenes" in lines[0]
    (hybrid,) = rows(lines)
    assert hybrid.startswith("MoveFree-IL-Hybrid (CVAE)")
    assert " success, " in hybrid


def test_the_own_scene_is_valid_and_its_direct_motion_is_blocked(
    example: ModuleType, ur5e: RobotConfig, repo_root: Path
) -> None:
    collision = load_config(repo_root / "configs/collision/checker.yaml", CollisionConfig)
    scene = example.OWN_SCENE
    checked = build_planning_scene(ur5e, collision, scene.obstacles, repo_root)
    q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
    assert checked.checker.is_free(q_start)
    assert checked.checker.is_free(q_goal)
    assert not checked.checker.is_segment_free(q_start, q_goal)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"q_start": (0.0, -1.0, 7.0, -2.47, -1.57, 0.0)}, "the start is outside the joint limits"),
        (
            {"obstacles": (Obstacle(position=(-0.57, 0.16, 0.11), size=(0.1, 0.1, 0.1), yaw=0.0),)},
            "the start is in collision",
        ),
    ],
)
def test_an_invalid_start_is_refused_in_one_line(
    example: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    change: dict,
    message: str,
) -> None:
    monkeypatch.setattr(example, "OWN_SCENE", dataclasses.replace(example.OWN_SCENE, **change))

    with pytest.raises(SystemExit, match=f"^error: {message}"):
        example.main(["--own-scene", "--method", "rrt-connect"])


def test_replay_plays_the_timed_motion_of_the_result(
    example: ModuleType,
    example_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    played = {}

    def fake_play(
        renderer: object,
        frames: np.ndarray,
        ghost: np.ndarray,
        overlays: tuple,
        frames_per_second: int,
    ) -> None:
        played.update(frames=frames, ghost=ghost, overlays=overlays, fps=frames_per_second)

    monkeypatch.setattr(example, "play_in_window", fake_play)
    run(example, capsys, "--seed", SCENE_SEED, "--method", "rrt-connect", "--replay")

    assert len(played["overlays"]) == 1
    np.testing.assert_array_equal(played["frames"][-1], played["ghost"])
    assert len(played["frames"]) > played["fps"]


def test_the_image_shows_the_scene_without_a_display(
    example: ModuleType,
    offscreen_rendering: None,
    repo_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image = tmp_path / "scene.png"

    run(example, capsys, "--seed", SCENE_SEED, "--method", "rrt-connect", "--image", str(image))

    render = load_config(repo_root / "configs/viz/render.yaml", RenderConfig)
    with Image.open(image) as saved:
        assert saved.format == "PNG"
        assert saved.size == (render.image.width, render.image.height)
        pixels = np.asarray(saved)
    # A rendered scene, not a blank picture.
    assert np.ptp(pixels) > 0


class NoPath:
    """A stand-in for RRT-Connect that finds no path."""

    def __init__(self, *arguments: object) -> None:
        pass

    def plan(self, *arguments: object, seed: int) -> PlanResult:
        return PlanResult(
            status=PlanStatus.TIMEOUT,
            path=None,
            raw_path=None,
            planning_time=0.5,
            iterations=10,
            min_clearance=None,
            step_times={},
        )


def test_a_result_without_a_path_is_not_shown(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Setup, "planner", lambda self, method, training_run: NoPath())

    with pytest.raises(SystemExit, match="^error: RRT-Connect \\(baseline\\) found no path"):
        example.main(["--method", "rrt-connect", "--image", str(tmp_path / "scene.png")])

    assert not (tmp_path / "scene.png").exists()


def test_a_viewer_that_cannot_open_ends_with_a_one_line_error(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*arguments: object) -> None:
        raise ViewerWindowError("the viewer needs mjpython on macOS")

    monkeypatch.setattr(example, "play_in_window", fail)

    with pytest.raises(SystemExit, match="^error: the viewer needs mjpython on macOS$"):
        example.main(["--seed", SCENE_SEED, "--method", "rrt-connect", "--replay"])


def test_a_missing_model_ends_with_a_one_line_error(example: ModuleType, tmp_path: Path) -> None:
    # A run that the user names: the error, without the hint to fetch the released models.
    with pytest.raises(SystemExit) as named:
        example.main(["--method", "il", "--training-run", str(tmp_path / "missing")])

    assert re.fullmatch(
        r"error: \S+ is not a finished run: metrics.json is missing", str(named.value)
    )


def test_a_missing_released_model_ends_with_how_to_fetch_it(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(*arguments: object, training_run: Path | None) -> None:
        raise TrainedRunError("runs/released is not a finished run: metrics.json is missing")

    monkeypatch.setattr(Setup, "planner", missing)

    with pytest.raises(SystemExit) as released:
        example.main(["--method", "il"])

    assert str(released.value).startswith("error: runs/released is not a finished run")
    assert str(released.value).endswith(
        "fetch the released models with: "
        "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models"
    )


@pytest.mark.parametrize(
    ("image", "message"),
    [("missing/scene.png", "the folder .* does not exist"), ("scene.gif", "must end in .png")],
)
def test_an_image_file_that_cannot_be_written_is_refused_before_planning(
    example: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    image: str,
    message: str,
) -> None:
    with pytest.raises(SystemExit) as refused:
        example.main(["--method", "rrt-connect", "--image", str(tmp_path / image)])

    assert refused.value.code == 2
    assert re.search(message, capsys.readouterr().err)


def test_the_help_lists_the_released_training_runs(
    example: ModuleType, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        example.main(["--help"])

    shown = capsys.readouterr().out
    release = load_config(repo_root / "configs/release/v1.0.0.yaml", ReleaseConfig)
    for run in release.models:
        assert run in shown


@pytest.mark.parametrize(
    "error",
    [
        SceneGenerationError("no valid scene for seed 7 in 100 attempts", rejections=None),
        ValueError("the robot model third_party/ur5e.xml is missing"),
    ],
)
def test_a_scene_or_robot_that_cannot_be_made_ends_in_one_line(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def fail(*arguments: object) -> None:
        raise error

    # The scene generator, which also reads the robot model.
    monkeypatch.setattr(Setup, "random_scene", fail)

    with pytest.raises(SystemExit) as refused:
        example.main(["--seed", "7", "--method", "rrt-connect"])

    assert str(refused.value) == f"error: {error}"


def test_a_relative_training_run_is_read_from_the_repository_root_not_the_cwd(
    example: ModuleType,
    example_run: SimpleNamespace,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    relative = Path(os.path.relpath(example_run.training_run, repo_root))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    lines = run(
        example, capsys, "--seed", SCENE_SEED, "--method", "il", "--training-run", str(relative)
    )

    assert len(rows(lines)) == 1
