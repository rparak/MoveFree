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
        # the tool position at a place from 0.2 to 0.8 along the direct motion, which
        # lies inside it, at most half of a half extent from its center, and the robot
        # there collides.
        assert 0.2 <= direct["s"] <= 0.8
        assert direct["tool_position_inside_box"] is True
        assert np.abs(direct["tool_position_in_box"]).max() <= 0.5 + 1e-9
        assert direct["robot_collides_with_box"] is True
        assert direct["robot_to_box_distance"] <= 0.0
        assert f"scene {scene['scene_seed']}: direct path: s = {direct['s']:.3f}" in done.stderr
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
    assert config["scenes"]["obstacle"]["path_fraction"] == [{"min": 0.2, "max": 0.8}]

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
    # A small survey of OOD scenes, made by the survey script itself.
    runs_dir = tmp_path / "runs"
    surveyed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "survey_scenes.py"),
            *("--name", "survey_ood", "--scenes", str(repo_root / "configs/scenes/ood.yaml")),
            *("--scene-count", "2", "--planner-seeds", "1", "--workers", "1"),
            *("--runs-dir", str(runs_dir)),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert surveyed.returncode == 0, surveyed.stderr
    (survey,) = runs_dir.iterdir()
    before = {path.name: path.read_bytes() for path in survey.iterdir()}
    stored = yaml.safe_load((survey / "config.yaml").read_text(encoding="utf-8"))
    arguments = ("--mode", "image", "--scene-seeds", "0", "1", "--planner-seed", "0")

    done = replay(*arguments, "--raw-path", "--survey-run", str(survey))

    assert done.returncode == 0, done.stderr
    # Nothing of the survey changed, and it gained its figures; no other run was made.
    assert [path.name for path in runs_dir.iterdir()] == [survey.name]
    assert {path.name: path.read_bytes() for path in survey.iterdir() if path.is_file()} == before
    assert sorted(path.name for path in survey.iterdir() if path.is_dir()) == ["figures"]
    assert sorted(path.name for path in (survey / "figures").iterdir()) == [
        "replay.json",
        "scene_0000.png",
        "scene_0001.png",
    ]
    record = json.loads((survey / "figures" / "replay.json").read_text(encoding="utf-8"))
    assert len(record["git_commit"]) == 40 and isinstance(record["work_tree_modified"], bool)
    assert record["survey_git_commit"] == (survey / "git_commit.txt").read_text().split()[0]
    assert "raw search path" in record["note"]
    # The scenes and the searches are those of the survey: its OOD scene config and its
    # planner config, and every search ended as the survey recorded it.
    assert record["config"]["scenes"] == stored["scenes"]
    assert record["config"]["planner"] == stored["planner"]
    assert record["config"]["scenes"]["obstacle"]["path_fraction"] != [{"min": 0.5, "max": 0.5}]
    queries = {
        query["scene_seed"]: query
        for query in map(json.loads, (survey / "queries.jsonl").read_text().splitlines())
    }
    assert [scene["scene_seed"] for scene in record["scenes"]] == [0, 1]
    for scene in record["scenes"]:
        query = queries[scene["scene_seed"]]
        assert scene["image"] == f"figures/scene_{scene['scene_seed']:04d}.png"
        assert scene["survey_query"] == {
            "status": query["status"],
            "iterations": query["iterations"],
            "raw_path_passages": query["passages"],
        }
        assert (scene["status"], scene["iterations"]) == (query["status"], query["iterations"])
        assert scene["raw_path"]["passages"] == query["passages"]
    # A second time the survey is left as it is.
    figures = {path.name: path.read_bytes() for path in (survey / "figures").iterdir()}
    again = replay(*arguments, "--survey-run", str(survey))
    assert again.returncode == 1
    assert "already has figures/" in again.stderr
    assert {path.name: path.read_bytes() for path in (survey / "figures").iterdir()} == figures


@pytest.mark.usefixtures("offscreen_rendering")
def test_survey_that_a_replay_does_not_reproduce_gets_no_figures(
    ur5e: RobotConfig, replay: RunScript, repo_root: Path, tmp_path: Path
) -> None:
    runs_dir = tmp_path / "runs"
    surveyed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "survey_scenes.py"),
            *("--name", "survey_train", "--scene-count", "2", "--planner-seeds", "1"),
            *("--workers", "1", "--runs-dir", str(runs_dir)),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert surveyed.returncode == 0, surveyed.stderr
    (survey,) = runs_dir.iterdir()
    arguments = ("--mode", "image", "--planner-seed", "0")

    def files() -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in survey.iterdir()}

    before = files()
    # Seeds that the survey does not hold, and options that would draw other scenes.
    for extra, message in (
        (("--scene-seeds", "0", "5"), "holds no query of scene seed(s) [5]"),
        (("--scene-seeds", "0", "--name", "x"), "cannot be combined with --name"),
        (("--scene-seeds", "0", "--planner", "planner.yaml"), "cannot be combined with"),
        (("--scene-seeds", "0", "--direct-path"), "takes plain images"),
    ):
        refused = replay(*arguments, *extra, "--survey-run", str(survey))
        assert refused.returncode == 1 and message in refused.stderr, refused.stderr
        assert files() == before
    # A survey whose log says that the second search took another number of samples: the
    # first scene is drawn, the second one is refused, and nothing of it all is kept.
    lines = (survey / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    changed = [json.loads(line) for line in lines]
    for query in changed:
        if query["scene_seed"] == 1:
            query["iterations"] += 1
    (survey / "queries.jsonl").write_text(
        "".join(json.dumps(query) + "\n" for query in changed), encoding="utf-8"
    )
    tampered = files()

    refused = replay(*arguments, "--scene-seeds", "0", "1", "--survey-run", str(survey))

    assert refused.returncode == 1
    assert "scene 1 is not the scene of the survey" in refused.stderr
    assert files() == tampered
    assert [path.name for path in survey.iterdir() if path.is_dir()] == []
    # A folder that is no finished survey is refused as well.
    for folder, message in ((tmp_path, "cannot read the survey run"),):
        refused = replay(*arguments, "--scene-seeds", "0", "--survey-run", str(folder))
        assert refused.returncode == 1 and message in refused.stderr
