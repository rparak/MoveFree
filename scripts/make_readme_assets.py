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
  again. A GIF has 256 colours; all frames share one palette, which is built
  from the colours of the scene so that the few saturated ones keep their
  hue, and the record of the assets says how far its colours are from those
  of the frames.

Each figure is written as a vector file (PDF) and as a PNG image, in the plot
style of the project (``movefree.viz.plots``). ``--usetex`` sets the text with
a real LaTeX installation; by default none is needed. The animation is written
with Pillow.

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

import numpy as np
import yaml
from PIL import Image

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
# What a frames run of replay says of a scene whose line and motion are the timed spline.
SPLINE_LINE = "spline"
MOTION = "motion"
MOTION_FILE = "motion.gif"
# A GIF holds the time of a frame in hundredths of a second.
GIF_TIME_UNIT = 0.01
MILLISECONDS = 1000
MILLISECONDS_PER_UNIT = 10
# A GIF has at most this many colours.
GIF_COLORS = 256
# The palette of an animation is built from about this many of its frames, from every
# so-many-th of their pixels, and from their saturated pixels: those whose largest and
# smallest colour channel differ by more than this many of 255 levels. The blue of the
# robot differs by about 50, the blue-grey of the floor by less than 40.
PALETTE_FRAMES = 10
PALETTE_PIXEL_STEP = 4
SATURATED_SPREAD = 40
BYTES_PER_MEGABYTE = 1_000_000
# Red, green and blue of a frame; a fourth channel, its opacity, is left out.
_COLOR_CHANNELS = 3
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
            ``scripts/replay.py``, does not hold the scene, shows a motion
            that is not a timed trajectory, or its frame rate and the frame
            step give a frame time that the animation cannot play exactly.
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
        if run_rate < 1 or count < 1:
            raise AssetError(f"{run_dir} has no frames of scene {motion.scene_seed} to show")
        if scene.get("line") != SPLINE_LINE:
            raise AssetError(
                f"{run_dir}: scene {motion.scene_seed} has no timed trajectory "
                f"({scene.get('motion')}); the animation shows a motion in real time"
            )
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


def motion_palette(frames: list[Image.Image], saturated_share: float) -> Image.Image:
    """Builds the one palette of an animation from the colours of its frames.

    A palette that follows the pixel counts alone gives nearly all of its
    colours to the large, dark floor and too few to the small saturated
    things in the scene: the blue of the robot, the green of the path, the
    coral of the box. The palette is therefore built from a sample of all
    pixels to which the saturated pixels are added so often that they make
    up a given share of it.

    Args:
        frames: The frames of the animation, in RGB.
        saturated_share: Share of the pixels that the palette is built from
            that are saturated ones, within [0, 1).

    Returns:
        An image in palette mode whose palette has ``GIF_COLORS`` colours.
    """
    sampled = frames[:: max(1, len(frames) // PALETTE_FRAMES)]
    pixels = np.concatenate([np.asarray(frame).reshape(-1, _COLOR_CHANNELS) for frame in sampled])
    spread = pixels.max(axis=1).astype(int) - pixels.min(axis=1)
    saturated, rest = pixels[spread > SATURATED_SPREAD], pixels[::PALETTE_PIXEL_STEP]
    if len(saturated) and saturated_share > 0.0:
        repeats = round(saturated_share / (1.0 - saturated_share) * len(rest) / len(saturated))
        rest = np.concatenate([rest, np.repeat(saturated, max(1, repeats), axis=0)])
    # Median cut takes an image: the pixels as a square, filled up with the last one.
    side = math.ceil(math.sqrt(len(rest)))
    square = np.concatenate([rest, np.repeat(rest[-1:], side * side - len(rest), axis=0)])
    return Image.fromarray(square.reshape(side, side, _COLOR_CHANNELS)).quantize(
        colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )


def write_motion(
    frames: list[Path],
    target: Path,
    *,
    width: int,
    frame_time: float,
    final_hold: float,
    dither: bool,
    saturated_share: float,
) -> dict[str, Any]:
    """Writes frames as an animation that plays in a loop, with one palette for all frames.

    Args:
        frames: Image files of the frames, all of one shape.
        target: File of the animation.
        width: Width of the animation [px].
        frame_time: Time for which a frame is shown [s], a whole number of
            hundredths of a second.
        final_hold: Time for which the last frame is shown longer than the
            others before the animation starts again [s]; rounded to
            hundredths of a second.
        dither: Spread the error of the palette over neighbouring pixels,
            which hides the steps of a colour gradient.
        saturated_share: Share of saturated pixels among those that the
            palette is built from (``motion_palette``).

    Returns:
        What was written: ``width`` and ``height`` [px], the number of
        ``frames``, the ``duration_s`` of one pass with the hold, the
        ``final_hold_s`` as it is played, and how far the colours of the
        animation are from those of the frames, as the mean difference of a
        colour channel in levels of 255 over all pixels
        (``mean_color_error``) and over the saturated ones
        (``saturated_color_error``).

    Raises:
        OSError: If a frame cannot be read or the animation cannot be written.
        ValueError: If the frames do not have one shape.
    """
    images, first_size = [], None
    for frame in frames:
        with Image.open(frame) as image:
            if first_size is None:
                first_size = image.size
                height = round(width * image.height / image.width)
            if image.size != first_size:
                raise ValueError(
                    f"{frame.name} has the size {image.size}, the first frame {first_size}"
                )
            images.append(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
    palette = motion_palette(images, saturated_share)
    mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    quantized = [image.quantize(palette=palette, dither=mode) for image in images]
    errors, saturated_errors = [], []
    for image, written in zip(images, quantized, strict=True):
        source = np.asarray(image).astype(int)
        difference = np.abs(np.asarray(written.convert("RGB")).astype(int) - source)
        errors.append(difference.mean())
        saturated = source.max(axis=2) - source.min(axis=2) > SATURATED_SPREAD
        if saturated.any():
            saturated_errors.append(difference[saturated].mean())
    frame_ms = round(frame_time / GIF_TIME_UNIT) * MILLISECONDS_PER_UNIT
    hold_ms = round(final_hold / GIF_TIME_UNIT) * MILLISECONDS_PER_UNIT
    durations = [frame_ms] * len(quantized)
    durations[-1] += hold_ms
    quantized[0].save(
        target, save_all=True, append_images=quantized[1:], duration=durations, loop=0
    )
    return {
        "width": width,
        "height": height,
        "frames": len(quantized),
        "duration_s": sum(durations) / MILLISECONDS,
        "final_hold_s": hold_ms / MILLISECONDS,
        "mean_color_error": float(np.mean(errors)),
        "saturated_color_error": float(np.mean(saturated_errors)) if saturated_errors else None,
    }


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
        motion_file = args.assets_dir / MOTION_FILE
        provenance_file = args.assets_dir / PROVENANCE_FILE
        drafts = [
            args.assets_dir / f".draft_{MOTION_FILE}",
            args.assets_dir / f".draft_{PROVENANCE_FILE}",
        ]
        motion_draft, record_draft = drafts
        try:
            if assets.motion is not None:
                # The animation is written beside its place first: it replaces the one
                # that exists only if it is small enough and everything else was written.
                frames, motion_data, motion_source = read_motion(args.runs_dir, assets.motion)
                written = write_motion(
                    frames,
                    motion_draft,
                    width=assets.motion.width,
                    frame_time=1.0 / motion_data["frames_per_second"],
                    final_hold=assets.motion.final_hold,
                    dither=assets.motion.dither,
                    saturated_share=assets.motion.saturated_share,
                )
                size = motion_draft.stat().st_size
                if size > assets.motion.max_megabytes * BYTES_PER_MEGABYTE:
                    raise AssetError(
                        f"the animation would have {size / BYTES_PER_MEGABYTE:.2f} MB, more "
                        f"than the {assets.motion.max_megabytes:g} MB that the config allows; "
                        "take fewer frames or a smaller width"
                    )
                record["assets"][MOTION] = {
                    "files": [MOTION_FILE],
                    "runs": [motion_source],
                    "data": {**motion_data, **written, "bytes": size},
                }
            # The record of the assets before any asset is replaced: a number that it
            # cannot hold stops the script here.
            record_draft.write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            with plot_style(usetex=args.usetex):
                for stem, figure_of_stem in (
                    (PASSAGE_SHARES, plot_passage_shares(shares, palette)),
                    (DISTINCT_CLASSES, plot_distinct_classes(classes, palette)),
                ):
                    files = save_figure(figure_of_stem, args.assets_dir / stem)
                    logger.info("wrote %s", ", ".join(str(file) for file in files))
            if assets.motion is not None:
                os.replace(motion_draft, motion_file)
                logger.info("wrote %s", motion_file)
            elif motion_file.exists():
                # No animation is asked for any more: one that is left from an earlier
                # config would lie in the assets without a record of where it came from.
                motion_file.unlink()
                logger.info("removed %s, which the config no longer asks for", motion_file)
            os.replace(record_draft, provenance_file)
        finally:
            for draft in drafts:
                draft.unlink(missing_ok=True)
    # A number that JSON cannot hold (NaN) is a ValueError.
    except (AssetError, ConfigError, OSError, PlotStyleError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    logger.info("wrote %s", provenance_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
