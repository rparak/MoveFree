"""Regenerates every figure of the README from stored runs.

Which runs the assets are made from is listed in ``configs/viz/readme_assets.yaml``.
The assets are written to ``docs/assets/`` and are committed; existing ones are
replaced. ``docs/assets/assets.json`` records for every asset the runs it came
from, the git commit each of those runs was made with, and the numbers that
the asset shows.

Assets today:

* ``survey_passage_shares``: the shares of the homotopy classes among the
  paths of the training and the OOD scene survey;
* ``survey_distinct_classes``: the number of scenes whose paths fall into 0,
  1, 2, ... different classes, for the same two surveys;
* ``motion``, if the config names a run for it: an animated picture (GIF) of
  one planned motion, made from the frames of a run of ``scripts/replay.py
  --mode frames``. It plays in real time, holds its last frame and starts
  again.

Each figure is written as a vector file (PDF) and as a PNG image, in the plot
style of the project (``movefree.viz.plots``). ``--usetex`` sets the text with
a real LaTeX installation; by default none is needed. The animation is written
with Pillow through matplotlib.

Usage:
    python scripts/make_readme_assets.py
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from matplotlib import animation, figure
from matplotlib import image as mpl_image

from movefree.bench.homotopy import Passage
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, stored_git_state
from movefree.config import (
    ConfigError,
    MotionGifConfig,
    ReadmeAssetsConfig,
    RenderConfig,
    load_config,
)
from movefree.viz.plots import (
    PlotStyleError,
    figure_files,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ASSETS_CONFIG = Path("viz") / "readme_assets.yaml"
RENDER_CONFIG = Path("viz") / "render.yaml"
PROVENANCE_FILE = "assets.json"
SURVEY_SCRIPT = "survey_scenes.py"
REPLAY_SCRIPT = "replay.py"
FRAMES_MODE = "frames"
MOTION = "motion"
MOTION_FILE = "motion.gif"
# A GIF holds the time of a frame in hundredths of a second.
GIF_TIME_UNIT = 0.01
# Pixels per inch of the figure that the frames are drawn into; only its product with
# the size of the figure matters.
GIF_DPI = 100
BYTES_PER_MEGABYTE = 1_000_000
PASSAGE_SHARES = "survey_passage_shares"
DISTINCT_CLASSES = "survey_distinct_classes"
TRAIN_TITLE = "Training scenes"
OOD_TITLE = "OOD scenes"

logger = logging.getLogger("make_readme_assets")


class AssetError(RuntimeError):
    """Raised when an asset cannot be made from its runs."""


def read_run(
    runs_dir: Path, name: str, script: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Reads the configuration and the metrics of a finished run and where it came from.

    Args:
        runs_dir: Directory of all runs.
        name: Name of the run folder.
        script: Name of the script that must have made the run.

    Returns:
        The configuration and the metrics of the run, and its provenance: the
        name of the run, the git commit it was made with and whether the work
        tree differed from that commit.

    Raises:
        AssetError: If the run is missing, is not a finished run of the
            script, or does not say which code made it.
    """
    run_dir = runs_dir / name
    try:
        config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
        code = stored_git_state(run_dir)
    except FileNotFoundError as err:
        raise AssetError(
            f"{run_dir} is not a finished run: {Path(err.filename).name} is missing"
        ) from err
    except (OSError, RunError, ValueError, yaml.YAMLError) as err:
        raise AssetError(f"cannot read the run {run_dir}: {err}") from err
    if not isinstance(config, dict) or config.get("script") != script:
        raise AssetError(f"{run_dir} is not a run of {script}")
    provenance = {
        "run": name,
        "git_commit": code.commit,
        "work_tree_modified": code.modified,
    }
    return config, metrics, provenance


def read_survey(runs_dir: Path, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reads the metrics of a finished scene survey and where it came from.

    Args:
        runs_dir: Directory of all runs.
        name: Name of the run folder.

    Returns:
        The metrics of the survey, and its provenance (``read_run``).

    Raises:
        AssetError: If the run is missing, is not a finished scene survey, or
            does not say which code made it.
    """
    _, metrics, provenance = read_run(runs_dir, name, SURVEY_SCRIPT)
    return metrics, provenance


def read_motion(
    runs_dir: Path, motion: MotionGifConfig
) -> tuple[list[Path], dict[str, Any], dict[str, Any]]:
    """Finds the frames of the motion that the animation shows.

    Args:
        runs_dir: Directory of all runs.
        motion: Which run and which scene of it.

    Returns:
        The files of the frames that are shown, in their order: every
        ``frame_step``-th frame of the scene, and its last frame. With them
        what the animation shows (the scene seed, the planner seed, the
        frames per second, what kind of motion the run played and the
        duration of the trajectory) and the provenance of the run.

    Raises:
        AssetError: If the run is not a finished frames run of
            ``scripts/replay.py``, does not hold the scene, or its frame
            rate and the frame step give a frame time that a GIF cannot hold.
    """
    config, metrics, provenance = read_run(runs_dir, motion.frames_run, REPLAY_SCRIPT)
    run_dir = runs_dir / motion.frames_run
    try:
        if config["mode"] != FRAMES_MODE:
            raise AssetError(f"{run_dir} is not a run of the {FRAMES_MODE} mode")
        run_rate = int(config["render"]["playback"]["frames_per_second"])
        scenes = [scene for scene in metrics["scenes"] if scene["scene_seed"] == motion.scene_seed]
        if len(scenes) != 1:
            raise AssetError(f"{run_dir} does not hold scene {motion.scene_seed}")
        (scene,) = scenes
        directory = run_dir / scene["frames"]["directory"]
        count = int(scene["frames"]["count"])
        shown = {
            "scene_seed": motion.scene_seed,
            "planner_seed": scene["planner_seed"],
            "frames_per_second": run_rate / motion.frame_step,
            "motion": scene.get("motion"),
            "trajectory_duration_s": scene.get("trajectory_duration"),
        }
    except (KeyError, TypeError, ValueError) as err:
        raise AssetError(
            f"{run_dir} does not describe the frames of a motion ({type(err).__name__}: {err})"
        ) from err
    frame_time = motion.frame_step / run_rate / GIF_TIME_UNIT
    if not math.isclose(frame_time, round(frame_time)) or round(frame_time) < 1:
        raise AssetError(
            f"every {motion.frame_step}. frame of a run at {run_rate} frames per second lasts "
            f"{motion.frame_step / run_rate:.4f} s, which is not a whole number of hundredths "
            "of a second: a GIF cannot play it in real time"
        )
    indices = list(range(0, count, motion.frame_step))
    if indices[-1] != count - 1:
        # The last frame shows the goal at rest.
        indices.append(count - 1)
    frames = [directory / f"frame_{index:04d}.png" for index in indices]
    missing = [frame.name for frame in frames if not frame.is_file()]
    if missing:
        raise AssetError(f"{directory} has no {missing[0]}")
    return frames, shown, provenance


def write_motion(
    frames: list[Path], target: Path, *, width: int, frames_per_second: float, final_hold: float
) -> tuple[int, int, int]:
    """Writes frames as an animation that plays in a loop.

    Args:
        frames: Image files of the frames, all of one shape.
        target: File of the animation.
        width: Width of the animation [px].
        frames_per_second: Frames per second of the animation.
        final_hold: Time for which the last frame is repeated before the
            animation starts again [s].

    Returns:
        Width and height of the animation [px] and its number of frames,
        the repeated last frame included.

    Raises:
        OSError: If a frame cannot be read or the animation cannot be written.
        ValueError: If the frames do not have one shape.
    """
    images = [mpl_image.imread(frame)[..., :3] for frame in frames]
    if len({image.shape for image in images}) != 1:
        raise ValueError("the frames of the motion do not have one shape")
    rows, columns = images[0].shape[:2]
    height = round(width * rows / columns)
    canvas = figure.Figure(figsize=(width / GIF_DPI, height / GIF_DPI), dpi=GIF_DPI)
    axes = canvas.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_axis_off()
    shown = axes.imshow(images[0], interpolation="lanczos", aspect="auto")
    held = round(final_hold * frames_per_second)
    writer = animation.PillowWriter(fps=frames_per_second)
    with writer.saving(canvas, str(target), dpi=GIF_DPI):
        for image in [*images, *([images[-1]] * held)]:
            shown.set_data(image)
            writer.grab_frame()
    return width, height, len(images) + held


def survey_data(run: str, metrics: dict[str, Any]) -> tuple[dict[Passage, float], dict[int, int]]:
    """Takes from the metrics of a scene survey what the survey plots show.

    Args:
        run: Name of the run, for error messages.
        metrics: Metrics of the survey.

    Returns:
        The share of every homotopy class among the paths, as fractions for
        the obstacle of the scene, and the number of scenes per number of
        different classes among their paths.

    Raises:
        AssetError: If the metrics do not hold these numbers.
    """
    try:
        fractions = metrics["passages"]["nearest_obstacle"]
        shares = {passage: float(fractions[passage.value]["fraction"]) for passage in Passage}
        classes = {
            int(number): int(count)
            for number, count in metrics["distinct_classes_per_scene"].items()
        }
    except (AttributeError, KeyError, TypeError, ValueError) as err:
        raise AssetError(
            f"{run}: {METRICS_FILE} does not hold the passages and the distinct classes of "
            f"a scene survey ({type(err).__name__}: {err})"
        ) from err
    return shares, classes


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIGS_DIR / ASSETS_CONFIG,
        help=f"runs the assets are made from (default: configs/{ASSETS_CONFIG})",
    )
    parser.add_argument(
        "--render",
        type=Path,
        default=CONFIGS_DIR / RENDER_CONFIG,
        help=f"render config with the palette (default: configs/{RENDER_CONFIG})",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ASSETS_DIR,
        help="directory the assets are written to (default: docs/assets/)",
    )
    parser.add_argument("--usetex", action="store_true", help="set text with a LaTeX installation")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Regenerates the assets.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        assets = load_config(args.config, ReadmeAssetsConfig)
        palette = load_config(args.render, RenderConfig).plots
        shares, classes, sources = [], [], []
        for title, run in (
            (TRAIN_TITLE, assets.survey_plots.train_run),
            (OOD_TITLE, assets.survey_plots.ood_run),
        ):
            metrics, provenance = read_survey(args.runs_dir, run)
            run_shares, run_classes = survey_data(run, metrics)
            shares.append((title, run_shares))
            classes.append((title, run_classes))
            sources.append(provenance)
        shown = {
            PASSAGE_SHARES: {
                title: {passage.value: share for passage, share in values.items()}
                for title, values in shares
            },
            DISTINCT_CLASSES: {
                title: {str(number): values[number] for number in sorted(values)}
                for title, values in classes
            },
        }
        record = {
            "assets": {
                stem: {
                    "files": [file.name for file in figure_files(args.assets_dir / stem)],
                    "runs": sources,
                    "data": data,
                }
                for stem, data in shown.items()
            }
        }
        args.assets_dir.mkdir(parents=True, exist_ok=True)
        draft = args.assets_dir / f".draft_{MOTION_FILE}"
        if assets.motion is not None:
            # The animation is written beside its place first: it replaces the one that
            # exists only if it is small enough and the record of the assets can be written.
            frames, motion_data, motion_source = read_motion(args.runs_dir, assets.motion)
            width, height, count = write_motion(
                frames,
                draft,
                width=assets.motion.width,
                frames_per_second=motion_data["frames_per_second"],
                final_hold=assets.motion.final_hold,
            )
            size = draft.stat().st_size
            if size > assets.motion.max_megabytes * BYTES_PER_MEGABYTE:
                draft.unlink()
                raise AssetError(
                    f"the animation would have {size / BYTES_PER_MEGABYTE:.2f} MB, more than "
                    f"the {assets.motion.max_megabytes:g} MB that the config allows; take "
                    "fewer frames or a smaller width"
                )
            record["assets"][MOTION] = {
                "files": [MOTION_FILE],
                "runs": [motion_source],
                "data": {
                    **motion_data,
                    "width": width,
                    "height": height,
                    "frames": count,
                    "final_hold_s": assets.motion.final_hold,
                    "bytes": size,
                },
            }
        # The record of the assets first: if it cannot be written, no figure is replaced.
        record_text = json.dumps(record, indent=2, allow_nan=False) + "\n"
        with plot_style(usetex=args.usetex):
            for stem, figure in (
                (PASSAGE_SHARES, plot_passage_shares(shares, palette)),
                (DISTINCT_CLASSES, plot_distinct_classes(classes, palette)),
            ):
                files = save_figure(figure, args.assets_dir / stem)
                logger.info("wrote %s", ", ".join(str(file) for file in files))
        if assets.motion is not None:
            os.replace(draft, args.assets_dir / MOTION_FILE)
            logger.info("wrote %s", args.assets_dir / MOTION_FILE)
        provenance_file = args.assets_dir / PROVENANCE_FILE
        provenance_file.write_text(record_text, encoding="utf-8")
    # A number that JSON cannot hold (NaN) is a ValueError.
    except (AssetError, ConfigError, OSError, PlotStyleError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    logger.info("wrote %s", provenance_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
