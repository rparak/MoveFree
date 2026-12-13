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
from PIL import Image

from movefree.config import RobotConfig

RunScript = Callable[..., subprocess.CompletedProcess]

# Two renders of the same scene can differ by one of 255 levels in a few pixels; a
# visible change is far above that.
ROUNDING = 2 / 255
VISIBLE = 8 / 255


def read_image(path: Path) -> np.ndarray:
    """Reads a PNG, which replay writes as RGB, as values within [0, 1]."""
    with Image.open(path) as image:
        assert image.mode == "RGB"
        return np.asarray(image, dtype=float) / 255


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
        image = read_image(run_dir / scene["image"])
        assert image.shape[:2] == (120, 160)
        # Not an empty picture: a dark scene with a lit floor, the robot and the box in it.
        brightest = image[..., :3].max(axis=2)
        assert (brightest < 0.25).mean() > 0.05
        assert 0.05 < (brightest > 0.4).mean() < 0.9
    first, second = (read_image(run_dir / scene["image"]) for scene in metrics["scenes"])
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
        read_image(frames[index]) for index in (0, 1, len(frames) // 2, -2, -1)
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
