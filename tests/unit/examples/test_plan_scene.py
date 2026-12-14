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

from movefree.config import (
    CollisionConfig,
    DatasetConfig,
    EvaluationConfig,
    ReleaseConfig,
    RenderConfig,
    RobotConfig,
    load_config,
)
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
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    played = {}

    def fake_play(renderer: object, clips: list, frames_per_second: int) -> None:
        played.update(clips=clips, fps=frames_per_second)

    monkeypatch.setattr(example, "play_clips_in_window", fake_play)
    run(example, capsys, "--seed", SCENE_SEED, "--method", "rrt-connect", "--replay")

    (clip,) = played["clips"]
    assert clip.label == "RRT-Connect (baseline)"
    assert len(clip.overlays) == 1
    np.testing.assert_array_equal(clip.frames[-1], clip.ghost)
    assert len(clip.frames) > played["fps"]


def test_all_methods_play_one_after_another_labelled_in_their_colours_without_markers(
    example: ModuleType,
    example_run: SimpleNamespace,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    played = {}
    monkeypatch.setattr(
        example, "play_clips_in_window", lambda renderer, clips, fps: played.update(clips=clips)
    )

    lines = run(
        example,
        capsys,
        *("--seed", SCENE_SEED, "--replay", "--training-run", str(example_run.training_run)),
    )

    render = load_config(repo_root / "configs/viz/render.yaml", RenderConfig)
    methods = render.palette.methods
    solved = {
        "RRT-Connect (baseline)": methods.rrt_connect,
        "MoveFree-IL (CVAE)": methods.il,
        "MoveFree-IL-Hybrid (CVAE)": methods.il_hybrid,
    }
    # The small model of the example may find no free candidate: MoveFree-IL is then
    # left out, and says so.
    if any("MoveFree-IL (CVAE) found no path" in line for line in lines):
        del solved["MoveFree-IL (CVAE)"]
    clips = played["clips"]
    assert [clip.label for clip in clips] == list(solved)
    for clip, color in zip(clips, solved.values(), strict=True):
        (overlay,) = clip.overlays
        assert overlay.color == color
        # A line with a ring at its start and a marker at its goal; nothing at the
        # waypoints, which an overlay no longer has.
        assert overlay.direction.color == render.palette.marks
        assert not hasattr(overlay, "waypoints")
        np.testing.assert_array_equal(clip.ghost, clip.frames[-1])


def test_the_shipped_render_config_has_the_look_of_the_readme_media(repo_root: Path) -> None:
    render = load_config(repo_root / "configs/viz/render.yaml", RenderConfig)

    palette = render.palette
    assert (palette.methods.rrt_connect, palette.methods.il, palette.methods.il_hybrid) == (
        "#257de0",
        "#f47230",
        "#00b894",
    )
    assert (palette.obstacle, palette.obstacle_edge) == ("#9aa3ad", "#f2f5f8")
    assert palette.marks == "#e6e9ef"
    assert palette.ghost_opacity < 0.5


def test_without_a_seed_a_random_scene_is_drawn_and_its_seed_printed(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drawn = iter([417, 52_300])
    monkeypatch.setattr(example.secrets, "randbelow", lambda bound: next(drawn))

    first = run(example, capsys, "--method", "rrt-connect")
    second = run(example, capsys, "--method", "rrt-connect")
    again = run(example, capsys, "--method", "rrt-connect", "--seed", "900417")

    assert first[0] == "scene seed 900417, rerun with --seed 900417"
    assert second[0] == "scene seed 952300, rerun with --seed 952300"
    assert again[0] == first[0]
    # The same scene by its seed: the same path, so the same motion.
    motion = [line.split("motion")[-1] for line in (*rows(first), *rows(again))]
    assert motion[0] == motion[1]
    assert rows(first) != [] and rows(second) != []


def test_a_random_seed_without_a_valid_scene_is_skipped(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drawn = iter([1, 2])
    monkeypatch.setattr(example.secrets, "randbelow", lambda bound: next(drawn))
    made = Setup.random_scene

    def first_fails(self: Setup, seed: int) -> object:
        if seed == 900_001:
            raise SceneGenerationError("no valid scene for seed 900001", rejections=None)
        return made(self, seed)

    monkeypatch.setattr(Setup, "random_scene", first_fails)

    lines = run(example, capsys, "--method", "rrt-connect")

    assert lines[0] == "scene seed 900002, rerun with --seed 900002"


def test_the_output_ends_with_how_to_watch_or_save_the_motion(
    example: ModuleType, example_run: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = run(example, capsys, "--seed", SCENE_SEED, "--method", "rrt-connect")

    again = f"examples/plan_scene.py --seed {SCENE_SEED} --method rrt-connect"
    assert lines[-2] == f"Watch it in the viewer: mjpython {again} --replay   (python on Linux)"
    assert lines[-1] == f"Save it as an image: python {again} --image scene.png"
    own = run(example, capsys, "--own-scene", "--method", "rrt-connect")
    assert "mjpython examples/plan_scene.py --own-scene --method rrt-connect --replay" in own[-2]
    # With a model of its own and every method: the same model again, and one image each.
    model = str(example_run.training_run)
    every = run(example, capsys, "--seed", SCENE_SEED, "--training-run", model)
    again = f"examples/plan_scene.py --seed {SCENE_SEED} --training-run {model}"
    assert every[-2] == f"Watch them in the viewer: mjpython {again} --replay   (python on Linux)"
    assert every[-1] == f"Save them as images: python {again} --image scene.png"


def test_when_no_method_finds_a_path_nothing_is_shown(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Setup, "planner", lambda self, method, training_run: NoPath())
    monkeypatch.setattr(
        example,
        "load_trained_run",
        lambda run: SimpleNamespace(training=SimpleNamespace(model="cvae")),
    )

    with pytest.raises(SystemExit, match="^error: no method found a path to show$"):
        example.main(["--seed", SCENE_SEED, "--image", str(tmp_path / "scene.png")])

    assert list(tmp_path.iterdir()) == []


def test_the_image_of_every_method_is_its_own_file(
    example: ModuleType,
    example_run: SimpleNamespace,
    offscreen_rendering: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = run(
        example,
        capsys,
        *("--seed", SCENE_SEED, "--image", str(tmp_path / "scene.png")),
        *("--training-run", str(example_run.training_run)),
    )

    written = sorted(path.name for path in tmp_path.iterdir())
    assert "scene_rrt_connect.png" in written
    assert "scene_il_hybrid.png" in written
    assert set(written) <= {"scene_rrt_connect.png", "scene_il.png", "scene_il_hybrid.png"}
    assert any(line.endswith("scene_rrt_connect.png (RRT-Connect (baseline))") for line in lines)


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
        example.main(
            [
                "--seed",
                SCENE_SEED,
                "--method",
                "rrt-connect",
                "--image",
                str(tmp_path / "scene.png"),
            ]
        )

    assert not (tmp_path / "scene.png").exists()


def test_a_viewer_that_cannot_open_ends_with_a_one_line_error(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*arguments: object) -> None:
        raise ViewerWindowError("the viewer needs mjpython on macOS")

    monkeypatch.setattr(example, "play_clips_in_window", fail)

    with pytest.raises(SystemExit, match="^error: the viewer needs mjpython on macOS$"):
        example.main(["--seed", SCENE_SEED, "--method", "rrt-connect", "--replay"])


def test_a_missing_model_ends_with_a_one_line_error(example: ModuleType, tmp_path: Path) -> None:
    # A run that the user names: the error, without the hint to fetch the released models.
    with pytest.raises(SystemExit) as named:
        example.main(
            ["--seed", SCENE_SEED, "--method", "il", "--training-run", str(tmp_path / "missing")]
        )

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
        example.main(["--seed", SCENE_SEED, "--method", "il"])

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


def test_random_scenes_lie_above_every_published_set(example: ModuleType, repo_root: Path) -> None:
    configs = repo_root / "configs"
    published = [
        split.scene_seeds
        for path in sorted((configs / "datasets").glob("*.yaml"))
        for split in load_config(path, DatasetConfig).splits
    ] + [
        load_config(path, EvaluationConfig).scene_seeds
        for path in sorted((configs / "evaluation").glob("*.yaml"))
    ]

    assert max(seeds.stop - 1 for seeds in published) < min(example.RANDOM_SEEDS)
