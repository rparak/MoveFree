"""The replay script end to end, on the UR5e with the shipped scene configs."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import yaml
from matplotlib import image as mpl_image

from movefree.config import CollisionConfig, RobotConfig, SceneConfig, load_config
from movefree.scenes import SceneGenerator

RunScript = Callable[..., subprocess.CompletedProcess]

# Two renders of the same scene can differ by one of 255 levels in a few pixels; a
# visible change is far above that.
ROUNDING = 2 / 255
VISIBLE = 8 / 255


def difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Largest difference of a channel in every pixel of two images read from files."""
    return np.abs(first[..., :3] - second[..., :3]).max(axis=2)


@pytest.fixture
def replay(repo_root: Path, tmp_path: Path, render_config_data: Callable[[], dict]) -> RunScript:
    """Runs scripts/replay.py with a small render config and runs under ``tmp_path``."""
    render_file = tmp_path / "render.yaml"
    render_file.write_text(yaml.safe_dump(render_config_data()), encoding="utf-8")

    def run(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(repo_root / "scripts" / "replay.py"),
                *("--runs-dir", str(tmp_path / "runs"), "--render", str(render_file)),
                *arguments,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    return run


@pytest.mark.usefixtures("offscreen_rendering")
def test_direct_motion_of_a_scene_is_drawn_and_reported(
    ur5e: RobotConfig, replay: RunScript, tmp_path: Path
) -> None:
    arguments = ("--mode", "image", "--scene-seeds", "0", "1", "--planner-seed", "0")
    plain = replay(*arguments, "--name", "plain")
    done = replay(*arguments, "--name", "direct", "--direct-path")

    assert plain.returncode == 0, plain.stderr
    assert done.returncode == 0, done.stderr
    plain_dir, run_dir = (
        next(path for path in (tmp_path / "runs").iterdir() if path.name.endswith(name))
        for name in ("_plain", "_direct")
    )
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["direct_path"] is True
    # The box is see-through in this mode, and the run says so.
    assert config["render"]["palette"]["obstacle_opacity"] == 0.45
    plain_metrics = json.loads((plain_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for scene, plain_scene in zip(metrics["scenes"], plain_metrics["scenes"], strict=True):
        assert "direct_path" not in plain_scene
        direct = scene["direct_path"]
        # What the generator promises (configs/scenes/train.yaml): the box is placed on
        # the tool position half way along the direct motion, which lies inside it, at
        # most half of a half extent from its center, and the robot there collides.
        assert direct["s"] == 0.5
        assert direct["tool_position_inside_box"] is True
        assert np.abs(direct["tool_position_in_box"]).max() <= 0.5 + 1e-9
        assert direct["robot_collides_with_box"] is True
        assert direct["robot_to_box_distance"] <= 0.0
        assert f"scene {scene['scene_seed']}: direct path: s = 0.500" in done.stderr
        # The planned path is the same; the picture is not.
        assert scene["shortened_path"] == plain_scene["shortened_path"]
        images = [
            mpl_image.imread(directory / scene["image"]) for directory in (plain_dir, run_dir)
        ]
        assert (difference(*images) > VISIBLE).mean() > 0.002


@pytest.mark.usefixtures("offscreen_rendering")
def test_direct_motion_is_measured_where_the_generator_placed_the_box(
    ur5e: RobotConfig, replay: RunScript, repo_root: Path, tmp_path: Path
) -> None:
    # Scenes of the OOD config, in which the box is not placed half way along the motion.
    scenes_file = repo_root / "configs" / "scenes" / "ood.yaml"
    seeds = (0, 1, 2)

    done = replay(
        *("--mode", "image", "--name", "direct", "--scenes", str(scenes_file)),
        *("--scene-seeds", *(str(seed) for seed in seeds), "--planner-seed", "0", "--direct-path"),
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    generator = SceneGenerator(
        ur5e,
        load_config(scenes_file, SceneConfig),
        load_config(repo_root / "configs" / "collision" / "checker.yaml", CollisionConfig),
        repo_root,
    )
    fractions = []
    for seed, scene in zip(seeds, metrics["scenes"], strict=True):
        _, _, placement = generator.generate_with_placement(seed)
        direct = scene["direct_path"]
        fractions.append(direct["s"])
        # The fraction is the one the generator drew, and the tool position lies in the
        # box where the generator put it: measured from the finished scene, it is the
        # offset that was drawn, up to the half turn by which a box may be stored.
        assert direct["s"] == placement.path_fraction
        measured, drawn = np.array(direct["tool_position_in_box"]), placement.center_offset
        assert measured[2] == pytest.approx(drawn[2], abs=1e-9)
        assert measured[:2] == pytest.approx(drawn[:2], abs=1e-9) or measured[:2] == (
            pytest.approx([-drawn[0], -drawn[1]], abs=1e-9)
        )
        assert direct["tool_position_inside_box"] is True
        assert direct["tool_position_within_center_offset"] is True
        assert direct["robot_collides_with_box"] is True
        assert f"scene {seed}: direct path: s = {placement.path_fraction:.3f};" in done.stderr
        assert "(inside the box, within the configured offset of 0.5)" in done.stderr
    assert all(0.2 <= fraction <= 0.8 for fraction in fractions)
    assert any(abs(fraction - 0.5) > 0.1 for fraction in fractions)
    assert not any(word in done.stderr for word in ("OUTSIDE", "BEYOND", "NO COLLISION"))


@pytest.mark.usefixtures("offscreen_rendering")
def test_images_of_scenes_are_written_to_a_run(
    ur5e: RobotConfig, replay: RunScript, tmp_path: Path
) -> None:
    done = replay(
        *("--mode", "image", "--name", "render", "--scene-seeds", "0", "1"),
        *("--planner-seed", "0", "--raw-path"),
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("_render")
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.yaml",
        "environment.json",
        "figures",
        "git_commit.txt",
        "metrics.json",
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["script"] == "replay.py"
    assert (config["mode"], config["scene_seeds"], config["planner_seed"]) == ("image", [0, 1], 0)
    assert config["raw_path"] is True
    assert config["render"]["overlay"]["color_path_by_class"] is False
    assert config["render"]["image"] == {
        "width": 160,
        "height": 120,
        "antialiasing_samples": 0,
        "supersampling": 1,
        "shadow_map_size": 512,
    }
    assert config["scenes"]["obstacle"]["path_fraction"] == [{"min": 0.5, "max": 0.5}]

    assert config["postprocessing"]["time_parametrization"]["discretization"] == "interpolation"

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert [scene["scene_seed"] for scene in metrics["scenes"]] == [0, 1]
    for scene in metrics["scenes"]:
        assert scene["status"] == "success"
        assert scene["postprocessing"] in ("success", "no_spline", "not_timed")
        assert scene["shortened_path"]["length"] <= scene["raw_path"]["length"]
        assert scene["shortened_path"]["waypoints"] <= scene["raw_path"]["waypoints"]
        assert scene["shortened_path"]["passages"][0] in ("left", "right", "over", "under")
        assert scene["image"] == f"figures/scene_{scene['scene_seed']:04d}.png"
        image = mpl_image.imread(run_dir / scene["image"])
        assert image.shape[:2] == (120, 160)
        # Not an empty picture: a dark scene with a lit floor, the robot and the box in it.
        brightest = image[..., :3].max(axis=2)
        assert (brightest < 0.25).mean() > 0.05
        assert 0.05 < (brightest > 0.4).mean() < 0.9
    first, second = (mpl_image.imread(run_dir / scene["image"]) for scene in metrics["scenes"])
    assert (difference(first, second) > VISIBLE).any()


@pytest.mark.usefixtures("offscreen_rendering")
def test_frames_show_the_timed_trajectory_in_real_time(
    ur5e: RobotConfig, replay: RunScript, tmp_path: Path
) -> None:
    done = replay(
        *("--mode", "frames", "--name", "frames", "--scene-seeds", "0", "--planner-seed", "0")
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    (scene,) = metrics["scenes"]
    assert scene["postprocessing"] == "success"
    assert "timed trajectory" in scene["motion"] and "not a" not in scene["motion"]
    frames = sorted((run_dir / scene["frames"]["directory"]).iterdir())
    assert [path.name for path in frames[:2]] == ["frame_0000.png", "frame_0001.png"]
    # 10 frames per second, plus 0.2 s at rest at each end: the duration of the
    # trajectory decides the number of frames, the last of which shows the goal.
    duration = scene["trajectory_duration"]
    assert duration > 0.5
    whole = math.floor(duration * 10)
    assert scene["frames"]["count"] == len(frames)
    assert len(frames) in (whole + 1 + 4, whole + 2 + 4)
    assert (scene["line"], scene["spline_passages"]) == (
        "spline",
        scene["shortened_path"]["passages"],
    )
    # At rest at the start, then moving, and at rest at the goal: the robot stands
    # where its ghost is, and no longer where it started.
    first, second, middle, before_last, last = (
        mpl_image.imread(frames[index]) for index in (0, 1, len(frames) // 2, -2, -1)
    )
    assert difference(first, second).max() <= ROUNDING
    assert (difference(first, middle) > VISIBLE).any()
    assert difference(before_last, last).max() <= ROUNDING
    assert (difference(first, last) > VISIBLE).any()
    assert (difference(middle, last) > VISIBLE).any()


@pytest.mark.usefixtures("offscreen_rendering")
def test_frame_rate_of_a_run_can_be_set_for_that_run(
    ur5e: RobotConfig, replay: RunScript, tmp_path: Path
) -> None:
    arguments = ("--mode", "frames", "--scene-seeds", "0", "--planner-seed", "0")
    done = replay(*arguments, "--name", "slow", "--frames-per-second", "5")

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    # The run records the rate it was made with, not the 10 of the render config.
    assert config["render"]["playback"]["frames_per_second"] == 5
    (scene,) = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["scenes"]
    # Five frames per second, and 0.2 s at rest at each end, which is one frame.
    whole = math.floor(scene["trajectory_duration"] * 5)
    assert scene["frames"]["count"] in (whole + 1 + 2, whole + 2 + 2)


@pytest.mark.usefixtures("offscreen_rendering")
def test_images_of_survey_scenes_are_written_into_the_survey(
    ur5e: RobotConfig, replay: RunScript, repo_root: Path, tmp_path: Path
) -> None:
    # A finished survey, as far as replay looks at it: its configs and its metrics.
    survey = tmp_path / "runs" / "2026-01-01_0000_survey_ood"
    survey.mkdir(parents=True)
    stored = {"script": "survey_scenes.py"}
    for option, file in (
        ("robot", "robots/ur5e.yaml"),
        ("scenes", "scenes/ood.yaml"),
        ("collision", "collision/checker.yaml"),
    ):
        stored[option] = yaml.safe_load((repo_root / "configs" / file).read_text(encoding="utf-8"))
    (survey / "config.yaml").write_text(yaml.safe_dump(stored), encoding="utf-8")
    (survey / "metrics.json").write_text("{}", encoding="utf-8")
    (survey / "queries.jsonl").write_text("", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in survey.iterdir()}
    arguments = ("--mode", "image", "--scene-seeds", "0", "1", "--planner-seed", "0")

    done = replay(*arguments, "--survey-run", str(survey))

    assert done.returncode == 0, done.stderr
    # Nothing of the survey changed, and it gained its figures; no other run was made.
    assert [path.name for path in (tmp_path / "runs").iterdir()] == [survey.name]
    assert {path.name: path.read_bytes() for path in survey.iterdir() if path.is_file()} == before
    assert sorted(path.name for path in (survey / "figures").iterdir()) == [
        "replay.json",
        "scene_0000.png",
        "scene_0001.png",
    ]
    record = json.loads((survey / "figures" / "replay.json").read_text(encoding="utf-8"))
    assert len(record["git_commit"]) == 40 and isinstance(record["work_tree_modified"], bool)
    # The scenes are those of the survey: its OOD scene config, not the default one.
    assert record["config"]["scenes"] == stored["scenes"]
    assert record["config"]["scenes"]["obstacle"]["path_fraction"] != [{"min": 0.5, "max": 0.5}]
    assert [scene["scene_seed"] for scene in record["scenes"]] == [0, 1]
    assert [scene["image"] for scene in record["scenes"]] == [
        "figures/scene_0000.png",
        "figures/scene_0001.png",
    ]
    # A second time the survey is left as it is.
    figures = {path.name: path.read_bytes() for path in (survey / "figures").iterdir()}
    again = replay(*arguments, "--survey-run", str(survey))
    assert again.returncode == 1
    assert "already has figures/" in again.stderr
    assert {path.name: path.read_bytes() for path in (survey / "figures").iterdir()} == figures
    # A folder that is not a finished survey is refused, and so are options that do not fit.
    unfinished = tmp_path / "runs" / "2026-01-01_0001_survey_train"
    unfinished.mkdir()
    (unfinished / "config.yaml").write_text(yaml.safe_dump(stored), encoding="utf-8")
    for extra, message in (
        (("--survey-run", str(unfinished)), "is not finished"),
        (("--survey-run", str(tmp_path)), "cannot read the survey run"),
        (("--survey-run", str(survey), "--name", "x"), "cannot be combined with --name"),
    ):
        refused = replay(*arguments, *extra)
        assert refused.returncode == 1 and message in refused.stderr
    assert not (unfinished / "figures").exists()


@pytest.mark.usefixtures("offscreen_rendering")
def test_class_colours_are_an_option_that_the_run_records(
    ur5e: RobotConfig, replay: RunScript, tmp_path: Path
) -> None:
    scene = ("--mode", "image", "--scene-seeds", "0", "--planner-seed", "0")

    plain = replay(*scene, "--name", "plain")
    by_class = replay(*scene, "--name", "classes", "--class-colors")

    assert (plain.returncode, by_class.returncode) == (0, 0), plain.stderr + by_class.stderr
    runs = {path.name.split("_", 2)[2]: path for path in (tmp_path / "runs").iterdir()}
    config = yaml.safe_load((runs["classes"] / "config.yaml").read_text(encoding="utf-8"))
    assert config["render"]["overlay"]["color_path_by_class"] is True
    # Scene 0 is passed on the right, whose colour is an orange: the path changes from
    # green to orange, and nothing else in the picture changes.
    green, orange = (
        mpl_image.imread(runs[name] / "figures" / "scene_0000.png")[..., :3]
        for name in ("plain", "classes")
    )
    changed = difference(green, orange) > VISIBLE
    assert 10 < changed.sum() < 0.05 * changed.size
    assert green[changed][:, 1].mean() > green[changed][:, 0].mean()
    assert orange[changed][:, 0].mean() > orange[changed][:, 1].mean()


@pytest.mark.usefixtures("offscreen_rendering")
def test_unsolved_scene_is_drawn_without_a_path_and_reported(
    ur5e: RobotConfig, replay: RunScript, repo_root: Path, tmp_path: Path
) -> None:
    # One sample cannot solve a scene whose direct motion is blocked.
    planner = yaml.safe_load(
        (repo_root / "configs" / "planners" / "rrt_connect.yaml").read_text(encoding="utf-8")
    )
    planner["rrt_connect"]["max_iterations"] = 1
    planner_file = tmp_path / "planner.yaml"
    planner_file.write_text(yaml.safe_dump(planner), encoding="utf-8")
    scene = ("--scene-seeds", "0", "--planner-seed", "0")
    one_sample = (*scene, "--planner", str(planner_file))

    solved = replay("--mode", "image", "--name", "solved", *scene)
    unsolved = replay("--mode", "image", "--name", "unsolved", "--raw-path", *one_sample)
    frames = replay("--mode", "frames", "--name", "still", *one_sample)

    assert (solved.returncode, unsolved.returncode, frames.returncode) == (0, 0, 0)
    assert "warning: scene 0: no path (iteration_limit after 1 samples)" in unsolved.stderr
    assert "warning" not in solved.stderr
    # A run folder is named <date>_<time>_<name>.
    runs = {path.name.split("_", 2)[2]: path for path in (tmp_path / "runs").iterdir()}
    (drawn,) = json.loads((runs["unsolved"] / "metrics.json").read_text(encoding="utf-8"))["scenes"]
    assert drawn["status"] == "iteration_limit"
    assert drawn["raw_path"] is None and drawn["shortened_path"] is None
    # The same scene with and without its path: the pictures differ where the path is.
    with_path = mpl_image.imread(runs["solved"] / "figures" / "scene_0000.png")
    without_path = mpl_image.imread(runs["unsolved"] / drawn["image"])
    assert (difference(with_path, without_path) > VISIBLE).any()
    # No motion: the start at rest for the two hold times of 0.2 s at 10 frames per second.
    (still,) = json.loads((runs["still"] / "metrics.json").read_text(encoding="utf-8"))["scenes"]
    assert still["frames"]["count"] == 5
    first, last = (
        mpl_image.imread(runs["still"] / still["frames"]["directory"] / f"frame_{index:04d}.png")
        for index in (0, 4)
    )
    assert difference(first, last).max() <= ROUNDING


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--mode", "image", "--scene-seeds", "0"), "the image mode writes a run and needs --name"),
        (("--mode", "frames", "--scene-seeds", "0"), "the frames mode writes a run"),
        (
            ("--mode", "image", "--name", "render", "--scene-seeds", "0", "--loops", "2"),
            "--loops belongs to the window mode",
        ),
        (("--mode", "window", "--scene-seeds", "0", "1"), "the window mode shows one scene"),
        (
            ("--mode", "window", "--scene-seeds", "0", "--name", "render"),
            "the window mode stores nothing",
        ),
        (("--mode", "window", "--scene-seeds", "0", "--loops", "0"), "--loops must be at least 1"),
        (("--mode", "image", "--name", "render", "--scene-seeds", "2", "2"), "names a seed twice"),
        (("--mode", "image", "--name", "render", "--scene-seeds", "-1"), "must not be negative"),
        (("--mode", "image", "--name", "Render", "--scene-seeds", "0"), "run name must consist"),
    ],
)
def test_arguments_that_do_not_fit_are_refused_before_anything_is_written(
    ur5e: RobotConfig, replay: RunScript, tmp_path: Path, arguments: tuple[str, ...], message: str
) -> None:
    done = replay(*arguments, "--planner-seed", "0")

    assert done.returncode == 1
    assert message in done.stderr
    assert not (tmp_path / "runs").exists()
