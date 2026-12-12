"""Regenerates every figure of the README from stored runs.

Which runs the assets are made from is listed in ``configs/viz/readme_assets.yaml``.
The assets are written to ``docs/assets/`` and are committed; existing ones are
replaced. ``docs/assets/assets.json`` records for every asset the runs it came
from, the git commit each of those runs was made with, and the numbers that
the asset shows.

Assets today:

* ``survey_passage_shares``, if the config names surveys for it: the shares
  of the homotopy classes among the paths of the training and the OOD scene
  survey;
* ``survey_distinct_classes``, with the same surveys: the number of scenes
  whose paths fall into 0, 1, 2, ... different classes;
* ``motion``, if the config names a run for it: an animated picture (GIF) of
  one planned motion, made from the frames of a run of ``scripts/replay.py
  --mode frames``. It plays in real time, holds its last frame and starts
  again. A GIF has 256 colours; all frames share one palette, which is built
  from the colours of the scene so that small things keep their colour, and
  every pixel gets the palette entry that is exactly nearest to it. A fixed
  pattern of small offsets hides the steps that the palette leaves in the
  gradient of the floor; it depends on the place of a pixel only, so what
  stands still does not flicker. The record of the assets says how far the
  colours are from those of the frames;
* ``results_<figure>``, if the config names a run for it: the figures of the
  results, copied as they are from a run of ``scripts/plot_results.py``, as
  PNG images in every style that the run drew them in (``results_<figure>.png``
  and ``results_<figure>_dark.png``);
* ``path_quality``, if the config names a run for it: the trajectory duration
  and the TCP path length of RRT-Connect and MoveFree-IL-Hybrid on paired
  queries, by the stage of MoveFree-IL-Hybrid, from a run of
  ``scripts/analyze_path_quality.py``, as a PNG image in every style of the config;
* ``how_it_works_<image>``, if the config names a run for it: the four-panel
  images of "How it works", copied as they are (PNG, or JPEG where a PNG was
  over the size budget) from a run of ``scripts/render_how_it_works.py``;
* ``training_history``, if the config names runs for it: the loss and the
  validation any-of-N rate over the epochs of a CVAE and an MSE model, with
  the selected epoch, as a PNG image in every style of the config;
* ``methods``, if the config names clips for it: the three methods side by
  side on the same scenes, as a GIF, made from frames runs of
  ``scripts/replay.py --mode frames --evaluation-run``, with the title of each
  clip and, above each panel, the method and the outcome that its evaluation
  run recorded;
* ``hero``, if the config names a run for it: the hero animation of the
  README, MoveFree-IL-Hybrid on nine scenes at once, as a GIF made from the
  frames of a run of ``scripts/render_hero.py``.

Every animation is a GIF within the size limit of its config. A frame stores
only the pixels that differ from the frame before; the others are
transparent, so that the frame before shows through them. An animation that
is larger than its limit at the size and the frame rate of its frames is made
once more at the smaller width and the lower frame rate of its config; if it
is still larger, it is not written.

The survey figures are written as a vector file (PDF) and as a PNG image, the
other figures as PNG images, in the plot style of the project
(``movefree.viz.plots``): the light style, and the dark one as ``<figure>_dark``.
An asset that the config no longer asks for is removed. ``--usetex`` sets the text with
a real LaTeX installation; by default none is needed. The GIFs are written
with Pillow.

Usage:
    python scripts/make_readme_assets.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from movefree.bench.homotopy import Passage
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, stored_git_state
from movefree.config import (
    GIF_MAX_FRAMES_PER_SECOND,
    METHODS,
    ConfigError,
    HeroAssetConfig,
    HowItWorksAssetConfig,
    MethodClip,
    MethodsAnimationConfig,
    MotionGifConfig,
    PathQualityFigureConfig,
    ReadmeAssetsConfig,
    RenderConfig,
    ResultFiguresAssetConfig,
    TrainingCurvesConfig,
    display_name,
    hex_to_rgb,
    load_config,
)
from movefree.viz.how_it_works import JPEG as FOUR_PANEL_JPEG
from movefree.viz.how_it_works import PNG as FOUR_PANEL_PNG
from movefree.viz.plots import (
    FORMATS,
    RASTER_FORMAT,
    STYLES,
    PlotStyleError,
    figure_files,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
    variant_stem,
)
from movefree.viz.results import (
    QUALITY_METRICS,
    QualityRow,
    TrainingHistory,
    plot_path_quality,
    plot_training_history,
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
UNITS_PER_SECOND = MILLISECONDS // MILLISECONDS_PER_UNIT
# A GIF has at most this many colours, and shows a frame for at most 65,535 hundredths
# of a second.
GIF_COLORS = 256
GIF_MAX_FRAME_TIME_MS = 655_350
# The dither pattern is a cell of 2 x 2 offsets, doubled this often: 8 x 8 pixels.
_DITHER_DOUBLINGS = 2
# The largest value of a colour channel.
_WHITE = 255
# The nearest palette entries are looked up for this many colours at a time.
_NEAREST_CHUNK = 4096
_P99 = 99.0
# A tint shows on a patch of about this many pixels a side.
_PATCH = 9
BYTES_PER_MEGABYTE = 1_000_000
# Red, green and blue of a frame; a fourth channel, its opacity, is left out.
_COLOR_CHANNELS = 3
PASSAGE_SHARES = "survey_passage_shares"
DISTINCT_CLASSES = "survey_distinct_classes"
PLOT_RESULTS_SCRIPT = "plot_results.py"
TRAIN_SCRIPT = "train.py"
QUALITY_SCRIPT = "analyze_path_quality.py"
PATH_QUALITY = "path_quality"
HOW_IT_WORKS_SCRIPT = "render_how_it_works.py"
HOW_IT_WORKS = "how_it_works"
# The formats that a four-panel image is written in.
HOW_IT_WORKS_SUFFIXES = tuple(f".{suffix}" for suffix in (FOUR_PANEL_PNG, FOUR_PANEL_JPEG))
EVALUATION_SCRIPT = "evaluate.py"
RESULTS_PREFIX = "results_"
TRAINING = "training_history"
METHODS_ANIMATION = "methods"
METHODS_GIF = "methods.gif"
# The video of the methods that earlier configs asked for; it is removed where it is left.
METHODS_VIDEO = "methods.mp4"
HERO_SCRIPT = "render_hero.py"
HERO = "hero"
HERO_GIF = "hero.gif"
# The folder of the frames in a run of render_hero.py.
HERO_FRAMES = "frames"
# What the record of the hero animation keeps of every panel.
HERO_PANEL_KEYS = (
    "set",
    "scene_seed",
    "stage",
    "passage",
    "planning_time",
    "duration",
    "azimuth",
    "elevation",
)
FIGURE_SUFFIXES = tuple(f".{suffix}" for suffix in FORMATS)
# The two styles of a figure. A run of plot_results.py from before the dark style names
# no styles; its figures are those of the light style.
LIGHT, DARK = STYLES
# The names of the stages at which IL-Hybrid ends a query, in the labels of the animation.
STAGE_WORDS = {"check": "candidate passed", "repair": "repaired", "fallback": "fell back"}
# Below this planning time a label shows a tenth of a millisecond [ms].
_FINE_MILLISECONDS = 100.0
# Space between the text and the edge of its row, as a share of the font size.
_TEXT_INSET = 0.5
# Lines of text in the label of a panel: the method and its outcome.
_LABEL_LINES = 2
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


def motion_palette(
    frames: list[np.ndarray],
    motion: MotionGifConfig | MethodsAnimationConfig | HeroAssetConfig,
    colors: int = GIF_COLORS,
) -> np.ndarray:
    """Builds the one palette of an animation from the colours of its frames.

    A palette that follows the pixel counts gives nearly all of its colours
    to the large, dark floor and none to small things: the blue of the robot,
    its grey links, the box in a shadow. Three things are done about that.
    The colours are weighted by their pixel counts to a power below 1, so
    that a rare colour counts for more; a median cut of that gives most of
    the palette. The rest of the palette is filled with the colours of the
    sampled frames that are furthest from every entry so far, one after the
    other. Then every entry is moved to the weighted mean of the colours that
    are nearest to it, several times (the iteration of Lloyd): a median cut
    leaves entries between two groups of colours, a teal between the blues of
    a joint cap, where no colour is.

    Args:
        frames: The frames of the animation, each of shape ``(rows, columns,
            3)`` with 8 bits per channel; at least one.
        motion: Settings of the animation: from how many frames the palette
            is built, the power of the pixel counts, the number of entries
            for the furthest colours and the number of refinements.
        colors: Largest number of entries of the palette; more than
            ``motion.palette_outlier_colors``.

    Returns:
        The colours of the palette, shape ``(n, 3)`` with ``n <= colors``;
        fewer if the frames hold fewer colours.
    """
    sampled = frames[:: max(1, len(frames) // motion.palette_frames)]
    pixels = np.concatenate([frame.reshape(-1, _COLOR_CHANNELS) for frame in sampled])
    found, counts = np.unique(pixels, axis=0, return_counts=True)
    if len(found) <= colors:
        return found
    weights = np.maximum(1, np.rint(counts**motion.palette_count_exponent)).astype(int)
    weighted = np.repeat(found, weights, axis=0)
    # Median cut takes an image: the colours as a square, filled up with the last one.
    side = math.ceil(math.sqrt(len(weighted)))
    square = np.concatenate(
        [weighted, np.repeat(weighted[-1:], side * side - len(weighted), axis=0)]
    )
    cut = Image.fromarray(square.reshape(side, side, _COLOR_CHANNELS)).quantize(
        colors=colors - motion.palette_outlier_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    used = len(cut.getcolors())
    palette = np.array(cut.getpalette()[: used * _COLOR_CHANNELS]).reshape(-1, _COLOR_CHANNELS)
    # The colour that is furthest from the palette joins it, until the palette is full.
    points = found.astype(np.int64)
    distance = _squared_distances(points, palette).min(axis=1)
    while len(palette) < colors and distance.max() > 0:
        furthest = int(distance.argmax())
        palette = np.concatenate([palette, points[furthest : furthest + 1]])
        distance = np.minimum(distance, ((points - points[furthest]) ** 2).sum(axis=1))
    palette = palette.astype(float)
    for _ in range(motion.palette_refinements):
        nearest = np.concatenate(
            [
                _squared_distances(points[start : start + _NEAREST_CHUNK], np.rint(palette)).argmin(
                    axis=1
                )
                for start in range(0, len(points), _NEAREST_CHUNK)
            ]
        )
        weight = np.bincount(nearest, weights=weights, minlength=len(palette))
        for channel in range(_COLOR_CHANNELS):
            total = np.bincount(
                nearest, weights=weights * points[:, channel], minlength=len(palette)
            )
            # An entry that is nearest to no colour stays where it is.
            palette[:, channel] = np.where(
                weight > 0, total / np.maximum(weight, 1), palette[:, channel]
            )
    return np.rint(palette).astype(np.uint8)


def nearest_palette_indices(picture: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Gives every pixel of a picture the entry of a palette that is nearest to its colour.

    Nearest by the sum of the squared differences of the three channels,
    exactly: the lookup of Pillow does not tell entries apart that lie within
    a few levels of each other, which leaves steps in a gradient.

    Args:
        picture: Shape ``(rows, columns, 3)``, 8 bits per channel.
        palette: Colours of shape ``(n, 3)`` with ``n <= 256``.

    Returns:
        The index of the nearest entry for every pixel, shape ``(rows,
        columns)``, 8 bits.
    """
    colors, inverse = np.unique(picture.reshape(-1, _COLOR_CHANNELS), axis=0, return_inverse=True)
    nearest = np.empty(len(colors), dtype=np.uint8)
    for start in range(0, len(colors), _NEAREST_CHUNK):
        chunk = colors[start : start + _NEAREST_CHUNK]
        nearest[start : start + _NEAREST_CHUNK] = _squared_distances(chunk, palette).argmin(axis=1)
    return nearest[inverse.reshape(-1)].reshape(picture.shape[:2])


def _squared_distances(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Squared distance of every colour to every entry of a palette, shape ``(m, n)``."""
    difference = colors.astype(np.int64)[:, None, :] - palette.astype(np.int64)[None, :, :]
    return (difference**2).sum(axis=2)


def dither_pattern(height: int, width: int) -> np.ndarray:
    """A fixed pattern of offsets that hides the steps of a colour gradient.

    The pattern depends on the place of a pixel only (an ordered dither): two
    frames that show the same at a pixel get the same colour there, so the
    still parts of an animation do not flicker, as they do when the error of
    the palette is carried from pixel to pixel.

    Args:
        height: Height of the picture [px].
        width: Width of the picture [px].

    Returns:
        Offsets within (-0.5, 0.5) with a mean of zero over every cell of 8 x
        8 pixels, shape ``(height, width, 1)``; the same for every colour
        channel, so that they change brightness, not hue.
    """
    cell = np.array([[0, 2], [3, 1]])
    for _ in range(_DITHER_DOUBLINGS):
        cell = np.block([[4 * cell, 4 * cell + 2], [4 * cell + 3, 4 * cell + 1]])
    offsets = (cell + 0.5) / cell.size - 0.5
    repeats = (math.ceil(height / len(cell)), math.ceil(width / len(cell)))
    return np.tile(offsets, repeats)[:height, :width, None]


def write_motion(
    frames: list[Path], target: Path, motion: MotionGifConfig, frame_time: float
) -> dict[str, Any]:
    """Writes frames as an animation that plays in a loop, with one palette for all frames.

    Args:
        frames: Image files of the frames, all of one size; at least one.
            They are taken as opaque.
        target: File of the animation.
        motion: Settings of the animation: its width, the hold of the last
            frame, the palette and the dither.
        frame_time: Time for which a frame is shown [s], a whole number of
            hundredths of a second.

    Returns:
        What was written: ``width`` and ``height`` [px]; the number of
        ``frames`` that are shown and of ``stored_frames`` in the file, which
        are fewer where frames that follow each other are the same; the
        ``duration_s`` of one pass with the hold; the ``final_hold_s`` as it
        is played, rounded to hundredths of a second; the number of
        ``palette_colors``; and how far the colours of the animation are from
        those of the frames, in levels of 255. For single pixels, as the
        largest difference of a colour channel: its mean
        (``mean_color_error``), its 99th percentile (``p99_color_error``) and
        its maximum (``max_color_error``) over all pixels of all frames. For
        patches, which is what the eye sees as a tint:
        ``max_patch_color_error`` is the largest shift of the mean colour of
        any patch of 9 x 9 pixels in any frame, in the channel that shifts
        most.

    Raises:
        OSError: If a frame cannot be read or the animation cannot be written.
        ValueError: If there is no frame, the frames do not have one size,
            the animation would have no height, or a frame would be shown for
            longer than a GIF can hold.
    """
    if not frames:
        raise ValueError("an animation needs at least one frame")
    frame_ms = round(frame_time / GIF_TIME_UNIT) * MILLISECONDS_PER_UNIT
    hold_ms = round(motion.final_hold / GIF_TIME_UNIT) * MILLISECONDS_PER_UNIT
    durations = [frame_ms] * len(frames)
    durations[-1] += hold_ms
    if max(durations) > GIF_MAX_FRAME_TIME_MS:
        raise ValueError(
            f"a frame of the animation would be shown for {max(durations) / MILLISECONDS} s; "
            f"a GIF holds at most {GIF_MAX_FRAME_TIME_MS / MILLISECONDS} s"
        )
    pictures, first_size = [], None
    for frame in frames:
        with Image.open(frame) as image:
            if first_size is None:
                first_size = image.size
                height = round(motion.width * image.height / image.width)
                if height < 1:
                    raise ValueError(
                        f"at a width of {motion.width} px the animation would have no height"
                    )
            if image.size != first_size:
                raise ValueError(
                    f"{frame.name} has the size {image.size}, the first frame {first_size}"
                )
            resized = image.convert("RGB").resize((motion.width, height), Image.Resampling.LANCZOS)
            pictures.append(np.asarray(resized))
    written = write_gif(pictures, durations, target, motion)
    return {"final_hold_s": hold_ms / MILLISECONDS, **written}


def write_gif(
    pictures: list[np.ndarray],
    durations: list[int],
    target: Path,
    settings: MotionGifConfig | MethodsAnimationConfig | HeroAssetConfig,
) -> dict[str, Any]:
    """Writes pictures as an animated picture that plays in a loop, with one palette for all.

    The palette has one entry fewer than a GIF can hold: the free entry is
    transparent. Every frame after the first stores only the pixels whose
    palette entry differs from that of the frame before, and the others as
    transparent; a frame is drawn over the one before (disposal 1), so the
    picture that is shown is the same, and the file is much smaller where most
    of the picture stands still. A frame that shows exactly what the frame
    before shows is not stored: the frame before is shown for longer.

    Args:
        pictures: The frames, RGB arrays of one size; at least one.
        durations: Time for which every frame is shown [ms], whole hundredths
            of a second; one for every frame.
        target: File of the animation.
        settings: The palette and the dither.

    Returns:
        ``width``, ``height``, ``frames``, ``stored_frames``, ``duration_s``,
        ``palette_colors`` (the colours that the frames are drawn with) and
        the colour errors, as ``write_motion`` describes them.

    Raises:
        OSError: If the animation cannot be written.
        ValueError: If the frames and their times differ in number, or a frame
            would be shown for longer than a GIF can hold.
    """
    height, width = pictures[0].shape[:2]
    palette = motion_palette(pictures, settings, colors=GIF_COLORS - 1)
    clear = len(palette)
    entries = np.concatenate([palette, np.zeros((1, _COLOR_CHANNELS), dtype=np.uint8)])
    offsets = settings.dither_strength * dither_pattern(height, width)
    written, times, errors, patch_error, previous = [], [], [], 0.0, None
    for picture, duration in zip(pictures, durations, strict=True):
        dithered = np.clip(np.rint(picture + offsets), 0, _WHITE).astype(np.uint8)
        indices = nearest_palette_indices(dithered, palette)
        # Against the frame itself, not against the frame with the pattern on it.
        difference = palette[indices].astype(int) - picture
        errors.append(np.abs(difference).max(axis=2).ravel().astype(np.uint8))
        patch_error = max(patch_error, _largest_patch_shift(difference))
        if previous is not None and np.array_equal(indices, previous):
            # A frame that shows what the one before shows lengthens it.
            times[-1] += duration
            continue
        stored = (
            indices
            if previous is None
            else np.where(indices == previous, clear, indices).astype(np.uint8)
        )
        previous = indices
        image = Image.frombytes("P", (width, height), stored.tobytes())
        image.putpalette(entries.tobytes())
        image.info["transparency"] = clear
        written.append(image)
        times.append(duration)
    if max(times) > GIF_MAX_FRAME_TIME_MS:
        raise ValueError(
            f"a frame of the animation would be shown for {max(times) / MILLISECONDS} s; "
            f"a GIF holds at most {GIF_MAX_FRAME_TIME_MS / MILLISECONDS} s"
        )
    # optimize=False keeps the palette as it is, with the transparent entry where it is.
    written[0].save(
        target,
        save_all=True,
        append_images=written[1:],
        duration=times,
        loop=0,
        disposal=1,
        transparency=clear,
        optimize=False,
    )
    with Image.open(target) as stored:
        stored_frames = stored.n_frames
    errors = np.concatenate(errors)
    return {
        "width": width,
        "height": height,
        "frames": len(pictures),
        "stored_frames": stored_frames,
        "duration_s": sum(durations) / MILLISECONDS,
        # The colours that the frames are drawn with, without the transparent entry.
        "palette_colors": len(palette),
        "mean_color_error": float(errors.mean()),
        "p99_color_error": float(np.percentile(errors, _P99)),
        "max_color_error": int(errors.max()),
        "max_patch_color_error": patch_error,
    }


def frame_durations(count: int, frames_per_second: int) -> list[int]:
    """Times for which frames at a frame rate are shown in a GIF, in real time.

    A GIF holds whole hundredths of a second. Frame ``k`` starts at
    ``k / frames_per_second``, rounded to hundredths, so that no error adds
    up: at 12 frames per second the frames last 8 and 9 hundredths in turn,
    and every second holds 12 frames. Up to ``GIF_MAX_FRAMES_PER_SECOND``
    every frame lasts at least two hundredths: browsers show a frame of one
    hundredth for ten.

    Args:
        count: Number of frames; at least one.
        frames_per_second: The frame rate.

    Returns:
        The time of every frame [ms], whole hundredths of a second, each at least one.

    Raises:
        ValueError: If there is no frame, or the frame rate is below one or
            above ``GIF_MAX_FRAMES_PER_SECOND``.
    """
    if count < 1:
        raise ValueError("an animation needs at least one frame")
    if not 1 <= frames_per_second <= GIF_MAX_FRAMES_PER_SECOND:
        raise ValueError(
            f"a GIF plays 1 to {GIF_MAX_FRAMES_PER_SECOND} frames per second in real time, "
            f"not {frames_per_second}"
        )
    starts = [round(k * UNITS_PER_SECOND / frames_per_second) for k in range(count + 1)]
    return [int(step) * MILLISECONDS_PER_UNIT for step in np.diff(starts)]


def resample(
    pictures: list[np.ndarray], durations: list[int], frames_per_second: int
) -> tuple[list[np.ndarray], list[int]]:
    """Shows an animation at a lower frame rate, in real time and with its holds.

    The frames of the result start where ``frame_durations`` puts them, and
    each shows the picture that the animation shows at its start. Frames that
    show the same picture one after the other become one, so that a picture
    that is held keeps its whole hold, and one pass lasts as long as before.

    Args:
        pictures: The frames of the animation; at least one.
        durations: Time for which every frame is shown [ms], whole hundredths of a second.
        frames_per_second: The frame rate of the result.

    Returns:
        The pictures of the result (the same arrays, not copies) and their times [ms].

    Raises:
        ValueError: If the pictures and their times do not match, a time is
            not a positive whole number of hundredths of a second, or the
            frame rate is one that ``frame_durations`` refuses.
    """
    if not pictures or len(pictures) != len(durations):
        raise ValueError(
            f"{len(pictures)} pictures need as many times, got {len(durations)}; at least one"
        )
    if any(time < MILLISECONDS_PER_UNIT or time % MILLISECONDS_PER_UNIT for time in durations):
        raise ValueError("every time must be a positive whole number of hundredths of a second")
    starts = np.cumsum([0, *durations])
    total = int(starts[-1])
    count = math.ceil(total // MILLISECONDS_PER_UNIT * frames_per_second / UNITS_PER_SECOND)
    shown, kept, begin = [], [], 0
    for time in frame_durations(count, frames_per_second):
        if begin >= total:
            break
        index = int(np.searchsorted(starts, begin, side="right")) - 1
        length = min(time, total - begin)
        if shown and shown[-1] == index:
            kept[-1] += length
        else:
            shown.append(index)
            kept.append(length)
        begin += time
    return [pictures[index] for index in shown], kept


def scaled(pictures: list[np.ndarray], width: int) -> list[np.ndarray]:
    """Scales pictures to a width, their aspect kept.

    Args:
        pictures: RGB arrays of one size; at least one.
        width: The new width [px].

    Returns:
        The scaled pictures.

    Raises:
        ValueError: If the pictures would have no height.
    """
    height = round(width * pictures[0].shape[0] / pictures[0].shape[1])
    if height < 1:
        raise ValueError(f"at a width of {width} px the animation would have no height")
    return [
        np.asarray(Image.fromarray(picture).resize((width, height), Image.Resampling.LANCZOS))
        for picture in pictures
    ]


def write_budgeted_gif(
    pictures: list[np.ndarray],
    durations: list[int],
    frames_per_second: int,
    target: Path,
    settings: MethodsAnimationConfig | HeroAssetConfig,
    name: str,
) -> dict[str, Any]:
    """Writes an animation as a GIF within the size limit of its config.

    The GIF is made at the size and the frame rate of the pictures first. If
    it is larger than ``settings.max_megabytes``, it is made once more at
    ``settings.reduced_width`` and ``settings.reduced_frames_per_second``.

    Args:
        pictures: The frames, RGB arrays of one size; at least one.
        durations: Time for which every frame is shown [ms], whole hundredths of a second.
        frames_per_second: The frame rate that the pictures were made at.
        target: File of the animation.
        settings: The size limit, the smaller size, the palette and the dither.
        name: What the animation is, for the error.

    Returns:
        What ``write_gif`` returns, with the ``bytes`` of the file, the
        ``frames_per_second`` it was made at, whether it was ``reduced``, and,
        if so, the ``full_size_bytes`` of the first attempt.

    Raises:
        AssetError: If the GIF is larger than the limit at the smaller size
            too, or the smaller width is not smaller than that of the pictures.
        OSError: If the GIF cannot be written.
        ValueError: If the pictures, their times or the settings do not fit.
    """
    limit = settings.max_megabytes * BYTES_PER_MEGABYTE
    written = write_gif(pictures, durations, target, settings)
    size = target.stat().st_size
    if size <= limit:
        return {**written, "bytes": size, "frames_per_second": frames_per_second, "reduced": False}
    logger.info(
        "%s: %.2f MB at %d px and %d frames per second, more than %g MB; made again at %d px "
        "and %d frames per second",
        name,
        size / BYTES_PER_MEGABYTE,
        written["width"],
        frames_per_second,
        settings.max_megabytes,
        settings.reduced_width,
        settings.reduced_frames_per_second,
    )
    if settings.reduced_width >= written["width"]:
        raise AssetError(
            f"{name} would have {size / BYTES_PER_MEGABYTE:.2f} MB at {written['width']} px, "
            f"more than the {settings.max_megabytes:g} MB that the config allows, and its "
            f"reduced_width of {settings.reduced_width} px is not smaller"
        )
    fewer, times = resample(pictures, durations, settings.reduced_frames_per_second)
    written = write_gif(scaled(fewer, settings.reduced_width), times, target, settings)
    reduced = target.stat().st_size
    if reduced > limit:
        raise AssetError(
            f"{name} would have {reduced / BYTES_PER_MEGABYTE:.2f} MB at "
            f"{settings.reduced_width} px and {settings.reduced_frames_per_second} frames per "
            f"second, more than the {settings.max_megabytes:g} MB that the config allows"
        )
    return {
        **written,
        "bytes": reduced,
        "frames_per_second": settings.reduced_frames_per_second,
        "reduced": True,
        "full_size_bytes": size,
    }


def _largest_patch_shift(difference: np.ndarray) -> float:
    """Largest shift of the mean of a colour channel over any patch of a picture.

    Args:
        difference: Signed difference of two pictures, shape ``(rows, columns, 3)``.

    Returns:
        The largest absolute mean of a channel of the difference over a
        square of ``_PATCH`` pixels a side; over the whole picture if it is
        smaller than that.
    """
    rows, columns = difference.shape[:2]
    high, wide = min(_PATCH, rows), min(_PATCH, columns)
    # Sums over every patch, from the sums over every rectangle that starts at a corner.
    corner = np.zeros((rows + 1, columns + 1, difference.shape[2]))
    corner[1:, 1:] = difference.cumsum(axis=0).cumsum(axis=1)
    sums = (
        corner[high:, wide:]
        - corner[:-high, wide:]
        - corner[high:, :-wide]
        + corner[:-high, :-wide]
    )
    return float(np.abs(sums).max() / (high * wide))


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


def read_result_figures(
    runs_dir: Path, results: ResultFiguresAssetConfig
) -> tuple[list[tuple[Path, str]], dict[str, Any], dict[str, Any]]:
    """Finds the figures of the results that the README shows.

    Args:
        runs_dir: Directory of all runs.
        results: Which run of ``scripts/plot_results.py`` and which of its figures.

    Returns:
        Every file that is copied with the name it gets in the assets
        (``results_<figure>.png`` and, if the run drew the dark style,
        ``results_<figure>_dark.png``), what the figures show (the report run,
        the styles and the runs of every figure) and the provenance of the run.

    Raises:
        AssetError: If the run is not a finished run of the script, or lacks a figure.
    """
    config, metrics, provenance = read_run(runs_dir, results.run, PLOT_RESULTS_SCRIPT)
    run_dir = runs_dir / results.run
    drawn = metrics.get("figures") if isinstance(metrics, dict) else None
    if not isinstance(drawn, dict):
        raise AssetError(f"{run_dir} does not list its figures")
    styles = metrics.get("styles", [LIGHT])
    if (
        not isinstance(styles, list)
        or not styles
        or not all(isinstance(style, str) and style in STYLES for style in styles)
        or len(set(styles)) != len(styles)
    ):
        raise AssetError(f"{run_dir} must name styles among {STYLES}, none twice, got {styles}")
    files = []
    shown = {"report_run": config.get("report_run"), "styles": styles, "figures": {}}
    for figure in results.figures:
        if figure not in drawn:
            raise AssetError(f"{run_dir} did not draw the figure {figure}")
        for style in styles:
            source = variant_stem(run_dir / figure, style).with_suffix(f".{RASTER_FORMAT}")
            if not source.is_file():
                raise AssetError(f"{run_dir} has no {source.name}")
            name = variant_stem(Path(f"{RESULTS_PREFIX}{figure}"), style).name
            files.append((source, f"{name}.{RASTER_FORMAT}"))
        shown["figures"][figure] = drawn[figure]
    return files, shown, provenance


def read_how_it_works(
    runs_dir: Path, how_it_works: HowItWorksAssetConfig
) -> tuple[list[tuple[Path, str]], dict[str, Any], dict[str, Any]]:
    """Finds the four-panel images of "How it works" that the README and SPEC.md show.

    Args:
        runs_dir: Directory of all runs.
        how_it_works: Which run of ``scripts/render_how_it_works.py`` and which of its images.

    Returns:
        Every file that is copied with the name it keeps in the assets, what
        the run recorded of every image (its scene, the level of the rule that
        found it and what the rule saw), and the provenance of the run.

    Raises:
        AssetError: If the run is not a finished run of the script, or lacks an image.
    """
    _, metrics, provenance = read_run(runs_dir, how_it_works.run, HOW_IT_WORKS_SCRIPT)
    run_dir = runs_dir / how_it_works.run
    made = metrics.get("images") if isinstance(metrics, dict) else None
    if not isinstance(made, dict):
        raise AssetError(f"{run_dir} does not list its images")
    files, shown = [], {}
    for image in how_it_works.images:
        entry = made.get(image)
        name = entry.get("file") if isinstance(entry, dict) else None
        if not isinstance(name, str) or Path(name).name != name:
            raise AssetError(f"{run_dir} did not make the image {image}")
        source = run_dir / name
        if source.suffix not in HOW_IT_WORKS_SUFFIXES or source.stem != image:
            raise AssetError(f"{run_dir}: {name} is not a file of the image {image}")
        # A link could copy a file from outside the run.
        if source.is_symlink() or not source.is_file():
            raise AssetError(f"{run_dir} has no {name}")
        files.append((source, name))
        shown[image] = entry
    return files, shown, provenance


def read_training(
    runs_dir: Path, training: TrainingCurvesConfig
) -> tuple[list[TrainingHistory], dict[str, Any], list[dict[str, Any]]]:
    """Reads the histories of the training runs that the figure of the training shows.

    Args:
        runs_dir: Directory of all runs.
        training: Which runs, and their colours.

    Returns:
        The history of every run, CVAE first; what the figure shows of each
        (the selected epoch, its any-of-N rate, the epochs); and the
        provenance of the runs.

    Raises:
        AssetError: If a run is not a finished training run of its kind, or
            its record lacks the history or the selection.
    """
    histories, shown, sources = [], {}, []
    for kind, run, color in (
        ("cvae", training.cvae_run, training.cvae_color),
        ("mse", training.mse_run, training.mse_color),
    ):
        config, metrics, provenance = read_run(runs_dir, run, TRAIN_SCRIPT)
        try:
            if config["training"]["model"] != kind:
                raise AssetError(f"{run} is not a training run of the {kind.upper()} model")
            history = metrics["history"]
            passes = [entry for entry in history if entry["validation"] is not None]
            selected = metrics["selected"]
            label = "MSE baseline" if kind == "mse" else kind.upper()
            histories.append(
                TrainingHistory(
                    label=label,
                    color=color,
                    epochs=np.array([entry["epoch"] for entry in history]),
                    train_loss=np.array([entry["train_loss"] for entry in history], dtype=float),
                    validation_loss=np.array(
                        [entry["validation_loss"] for entry in history], dtype=float
                    ),
                    validation_epochs=np.array([entry["epoch"] for entry in passes]),
                    any_of_n=np.array(
                        [entry["validation"]["any_of_n_success"] for entry in passes], dtype=float
                    ),
                    samples=int(selected["validation"]["requested_samples"]),
                    selected_epoch=int(selected["epoch"]),
                )
            )
            shown[label] = {
                "run": run,
                "epochs": len(history),
                "validation_passes": len(passes),
                "selected_epoch": int(selected["epoch"]),
                "selected_any_of_n_success": selected["validation"]["any_of_n_success"],
                "samples": int(selected["validation"]["requested_samples"]),
            }
        except (KeyError, TypeError, ValueError) as err:
            raise AssetError(
                f"{run} does not record a history and a selection ({type(err).__name__}: {err})"
            ) from err
        sources.append(provenance)
    return histories, shown, sources


def read_path_quality(
    runs_dir: Path, figure: PathQualityFigureConfig
) -> tuple[list[tuple[str, list[QualityRow]]], dict[str, Any], dict[str, Any]]:
    """Reads what the figure of the path quality shows from a run of the analysis.

    Every row is a stage of MoveFree-IL-Hybrid in the two-way comparison with
    RRT-Connect, as the mean over the pairings of a set.

    Args:
        runs_dir: Directory of all runs.
        figure: Which run, its sets and its colours.

    Returns:
        The rows of every set with its title; what the figure shows (the
        rows of every set, with the high percentile); and the provenance of the run.

    Raises:
        AssetError: If the run is not a finished run of the analysis, or lacks a set.
    """
    _, metrics, provenance = read_run(runs_dir, figure.run, QUALITY_SCRIPT)
    try:
        high = f"p{metrics['percentile']:g}"
        sets, shown = [], {"percentile": metrics["percentile"], "sets": {}}
        for result in figure.sets:
            if result.table not in metrics["sets"]:
                raise AssetError(f"{figure.run} has no set {result.table}")
            stages = metrics["sets"][result.table]["mean"]["two_way_by_stage"]
            rows = [
                QualityRow(
                    stage=stage,
                    queries=split["paired"],
                    values={
                        method: {
                            metric: (numbers[metric]["median"], numbers[metric][high])
                            for metric, _ in QUALITY_METRICS
                        }
                        for method, numbers in split["methods"].items()
                    },
                )
                for stage, split in stages.items()
                if split["pairings"]
            ]
            sets.append((result.title, rows))
            shown["sets"][result.table] = stages
    except (KeyError, TypeError, ValueError) as err:
        raise AssetError(
            f"{figure.run} does not record the path quality by stage ({type(err).__name__}: {err})"
        ) from err
    return sets, shown, provenance


@dataclasses.dataclass(frozen=True)
class MethodPanel:
    """The frames of one method in one clip of the animation of the methods.

    Attributes:
        method: The method.
        name: Its name for readers.
        outcome: What its query gave, for the label: the planning time and,
            for IL-Hybrid, the stage; or that it found no path.
        frames: The image files of its frames, in their order.
        frames_per_second: The frame rate of its run.
    """

    method: str
    name: str
    outcome: str
    frames: list[Path]
    frames_per_second: int


def outcome_text(query: dict[str, Any]) -> str:
    """The second line of the label of a panel, from what the evaluation run recorded.

    Raises:
        AssetError: If the record says that a valid path within the time limit
            failed, which the judge never records.
    """
    milliseconds = MILLISECONDS * float(query["planning_time"])
    time = (
        f"{milliseconds:.1f} ms" if milliseconds < _FINE_MILLISECONDS else f"{milliseconds:.0f} ms"
    )
    if query.get("success"):
        stage = query.get("stage")
        return f"planned in {time}" + (f", {STAGE_WORDS[stage]}" if stage in STAGE_WORDS else "")
    if query.get("status") != "success":
        return f"no path ({str(query.get('status')).replace('_', ' ')}) after {time}"
    # The planner returned a path, but the judge did not accept the query.
    if query.get("over_time_limit"):
        return f"over the time limit after {time}"
    if not query.get("path_valid"):
        return f"path rejected by the judge after {time}"
    # A valid path within the time limit is a success, so this record cannot be.
    raise AssetError("the record contradicts itself")


def read_method_panel(
    runs_dir: Path, run: str, method: str, scene_seed: int
) -> tuple[MethodPanel, dict[str, Any], dict[str, Any]]:
    """Reads the frames of one method in one scene from a frames run of a stored query.

    Args:
        runs_dir: Directory of all runs.
        run: Run folder of ``scripts/replay.py --mode frames --evaluation-run``.
        method: The method that the run must show.
        scene_seed: The scene.

    Returns:
        The panel; what it shows (the evaluation run, setting, model, scene
        and the recorded outcome of the query); and the provenance of the
        frames run and of its evaluation run.

    Raises:
        AssetError: If the run is not such a frames run of the method, does
            not hold the scene, or lacks a frame.
    """
    config, metrics, provenance = read_run(runs_dir, run, REPLAY_SCRIPT)
    run_dir = runs_dir / run
    try:
        if config["mode"] != FRAMES_MODE or "evaluation_run" not in config:
            raise AssetError(f"{run_dir} is not a frames run of an evaluation run")
        measured = config["evaluation_run"]
        if measured["method"] != method:
            raise AssetError(f"{run_dir} shows {measured['method']}, not {method}")
        kind = None
        if method != "rrt_connect":
            evaluation, _, _ = read_run(runs_dir, measured["run"], EVALUATION_SCRIPT)
            training_run = Path(evaluation["planner"]["training_run"]).name
            training, _, _ = read_run(runs_dir, training_run, TRAIN_SCRIPT)
            kind = training["training"]["model"]
        _, _, evaluation_source = read_run(runs_dir, measured["run"], EVALUATION_SCRIPT)
        scenes = [scene for scene in metrics["scenes"] if scene["scene_seed"] == scene_seed]
        if len(scenes) != 1:
            raise AssetError(f"{run_dir} does not hold scene {scene_seed}")
        (scene,) = scenes
        rate = int(config["render"]["playback"]["frames_per_second"])
        directory = run_dir / scene["frames"]["directory"]
        count = int(scene["frames"]["count"])
        query = scene["evaluation_query"]
        outcome = outcome_text(query)
    except (KeyError, TypeError, ValueError) as err:
        raise AssetError(
            f"{run_dir} does not describe the frames of a stored query "
            f"({type(err).__name__}: {err})"
        ) from err
    frames = [directory / f"frame_{index:04d}.png" for index in range(count)]
    missing = [frame.name for frame in frames if not frame.is_file()]
    if count < 1 or missing:
        raise AssetError(f"{directory} lacks frames")
    panel = MethodPanel(method, display_name(method, kind), outcome, frames, rate)
    shown = {
        "frames_run": run,
        "evaluation_run": measured["run"],
        "setting": measured.get("setting"),
        "model": measured.get("model"),
        "name": panel.name,
        "query": query,
        "frames": count,
    }
    return panel, shown, {"frames": provenance, "evaluation": evaluation_source}


def read_methods(
    runs_dir: Path, methods: MethodsAnimationConfig
) -> tuple[list[tuple[MethodClip, list[MethodPanel]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Reads the panels of every clip of the animation of the methods.

    Returns:
        Every clip with its panels in the order of the methods; what every
        clip shows; and the provenance of every run.

    Raises:
        AssetError: If a run does not fit, or the runs differ in frame rate.
    """
    clips, shown, sources, rates = [], [], [], set()
    for clip in methods.clips:
        panels, clip_shown = [], {"title": clip.title, "scene_seed": clip.scene_seed, "panels": []}
        for method in METHODS:
            panel, panel_shown, source = read_method_panel(
                runs_dir, getattr(clip.frames_runs, method), method, clip.scene_seed
            )
            panels.append(panel)
            clip_shown["panels"].append(panel_shown)
            sources += [source["frames"], source["evaluation"]]
            rates.add(panel.frames_per_second)
        clips.append((clip, panels))
        shown.append(clip_shown)
    if len(rates) != 1:
        raise AssetError(f"the frames runs differ in their frame rate: {sorted(rates)}")
    unique = {(source["run"]): source for source in sources}
    return clips, shown, list(unique.values())


def _text_row(
    width: int, height: int, texts: list[tuple[int, list[str]]], methods: MethodsAnimationConfig
) -> np.ndarray:
    """A row of text: every block of lines starts at its left edge [px]."""
    image = Image.new("RGB", (width, height), _rgb(methods.background))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=methods.font_size)
    inset = round(_TEXT_INSET * methods.font_size)
    line_height = (height - 2 * inset) / max(len(lines) for _, lines in texts)
    for left, lines in texts:
        for number, line in enumerate(lines):
            top = inset + number * line_height
            draw.text((left + inset, top), line, font=font, fill=_rgb(methods.text_color))
    return np.asarray(image)


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(round(_WHITE * channel) for channel in hex_to_rgb(color))


def methods_pictures(
    clips: list[tuple[MethodClip, list[MethodPanel]]], methods: MethodsAnimationConfig
) -> tuple[list[np.ndarray], list[int]]:
    """Builds the frames of the animation of the methods and the frame of every clip end.

    Every frame holds the title of its clip, the label of every method and
    the pictures of the methods side by side, at the same moment of their
    motions; a motion that has ended shows its last frame.

    Returns:
        The frames, RGB arrays of one size, and the index of the last frame
        of every clip.

    Raises:
        OSError: If a frame cannot be read.
        AssetError: If a frame has another size than the first frame of the animation.
    """
    pictures, ends, panel_height, first_size = [], [], None, (0, 0)
    width = methods.panel_width * len(METHODS)
    for clip, panels in clips:
        loaded = []
        for panel in panels:
            frames = []
            for frame in panel.frames:
                with Image.open(frame) as image:
                    if panel_height is None:
                        first_size = image.size
                        panel_height = round(methods.panel_width * image.height / image.width)
                    elif image.size != first_size:
                        raise AssetError(
                            f"{frame} is {image.size[0]} x {image.size[1]} px, the first frame "
                            f"of the animation {first_size[0]} x {first_size[1]} px"
                        )
                    frames.append(
                        np.asarray(
                            image.convert("RGB").resize(
                                (methods.panel_width, panel_height), Image.Resampling.LANCZOS
                            )
                        )
                    )
            loaded.append(frames)
        title = _text_row(width, methods.title_height, [(0, [clip.title])], methods)
        labels = _text_row(
            width,
            methods.label_height,
            [
                (index * methods.panel_width, [panel.name, panel.outcome])
                for index, panel in enumerate(panels)
            ],
            methods,
        )
        height = methods.title_height + methods.label_height + panel_height
        for index in range(max(len(frames) for frames in loaded)):
            canvas = np.empty((height, width, 3), dtype=np.uint8)
            canvas[:] = _rgb(methods.background)
            canvas[: methods.title_height] = title
            canvas[methods.title_height : methods.title_height + methods.label_height] = labels
            top = methods.title_height + methods.label_height
            for column, frames in enumerate(loaded):
                left = column * methods.panel_width
                canvas[top : top + panel_height, left : left + methods.panel_width] = frames[
                    min(index, len(frames) - 1)
                ]
            pictures.append(canvas)
        ends.append(len(pictures) - 1)
    return pictures, ends


def write_methods_animation(
    runs_dir: Path,
    assets_dir: Path,
    methods: MethodsAnimationConfig,
    drafts: list[Path],
    staged: list[tuple[Path, Path]],
) -> dict[str, Any]:
    """Writes the animation of the methods as the draft of a GIF.

    Args:
        runs_dir: Directory of all runs.
        assets_dir: Directory of the assets.
        methods: The clips and the settings of the animation.
        drafts: The drafts of the script, which this extends.
        staged: The drafts with their places, which this extends.

    Returns:
        The record of the asset: its files, runs and what it shows.

    Raises:
        AssetError: If a run does not fit, or the GIF is larger than the
            config allows at the smaller size too.
        OSError: If a frame cannot be read or a draft cannot be written.
        ValueError: If the frame rate of the runs is one that a GIF cannot play.
    """
    clips, shown, sources = read_methods(runs_dir, methods)
    pictures, ends = methods_pictures(clips, methods)
    rate = clips[0][1][0].frames_per_second
    hold_ms = round(methods.clip_hold / GIF_TIME_UNIT) * MILLISECONDS_PER_UNIT
    durations = [
        time + (hold_ms if index in ends else 0)
        for index, time in enumerate(frame_durations(len(pictures), rate))
    ]
    draft = assets_dir / f".draft_{METHODS_GIF}"
    drafts.append(draft)
    gif = write_budgeted_gif(
        pictures, durations, rate, draft, methods, "the animation of the methods"
    )
    staged.append((draft, assets_dir / METHODS_GIF))
    return {
        "files": [METHODS_GIF],
        "runs": sources,
        "data": {"clips": shown, "gif": {**gif, "clip_hold_s": hold_ms / MILLISECONDS}},
    }


def read_hero(
    runs_dir: Path, hero: HeroAssetConfig
) -> tuple[list[Path], int, list[dict[str, Any]], dict[str, Any]]:
    """Finds the frames of the hero animation and what its panels show.

    Args:
        runs_dir: Directory of all runs.
        hero: Which run of ``scripts/render_hero.py``.

    Returns:
        The files of the frames in their order, the frame rate of the run,
        what the run recorded of every panel (its set, scene, stage, passage,
        planning time, trajectory duration and view) and the provenance of the run.

    Raises:
        AssetError: If the run is not a finished run of the script, does not
            describe its frames and panels, or its frames are not those it recorded.
    """
    _, metrics, provenance = read_run(runs_dir, hero.run, HERO_SCRIPT)
    run_dir = runs_dir / hero.run
    try:
        count, rate = metrics["frames"], metrics["frames_per_second"]
        if not (isinstance(count, int) and isinstance(rate, int)):
            raise TypeError(
                f"frames {count!r} and frames_per_second {rate!r} must be whole numbers"
            )
        panels = [{key: panel[key] for key in HERO_PANEL_KEYS} for panel in metrics["panels"]]
    except (KeyError, TypeError, ValueError) as err:
        raise AssetError(
            f"{run_dir} does not describe its frames and panels ({type(err).__name__}: {err})"
        ) from err
    if count < 1 or rate < 1 or not panels:
        raise AssetError(f"{run_dir} has no frames or no panels to show")
    directory = run_dir / HERO_FRAMES
    frames = [directory / f"frame_{index:04d}.png" for index in range(count)]
    missing = [frame.name for frame in frames if not frame.is_file()]
    if missing:
        raise AssetError(f"{directory} has no {missing[0]}")
    found = len(list(directory.glob("frame_*.png")))
    if found != count:
        raise AssetError(f"{directory} holds {found} frames, the run recorded {count}")
    return frames, rate, panels, provenance


def write_hero_animation(
    runs_dir: Path,
    assets_dir: Path,
    hero: HeroAssetConfig,
    drafts: list[Path],
    staged: list[tuple[Path, Path]],
) -> dict[str, Any]:
    """Writes the hero animation as the draft of a GIF.

    Args:
        runs_dir: Directory of all runs.
        assets_dir: Directory of the assets.
        hero: The run and the settings of the GIF.
        drafts: The drafts of the script, which this extends.
        staged: The drafts with their places, which this extends.

    Returns:
        The record of the asset: its file, its run, the panels and what was written.

    Raises:
        AssetError: If the run does not fit, a frame has another size than
            the first, or the GIF is larger than the config allows at the
            smaller size too.
        OSError: If a frame cannot be read or the draft cannot be written.
        ValueError: If the frame rate of the run is one that a GIF cannot play.
    """
    frames, rate, panels, provenance = read_hero(runs_dir, hero)
    pictures, first_size = [], None
    for frame in frames:
        with Image.open(frame) as image:
            if first_size is None:
                first_size = image.size
            elif image.size != first_size:
                raise AssetError(
                    f"{frame} is {image.size[0]} x {image.size[1]} px, the first frame "
                    f"{first_size[0]} x {first_size[1]} px"
                )
            pictures.append(np.asarray(image.convert("RGB")))
    draft = assets_dir / f".draft_{HERO_GIF}"
    drafts.append(draft)
    gif = write_budgeted_gif(
        pictures, frame_durations(len(pictures), rate), rate, draft, hero, "the hero animation"
    )
    staged.append((draft, assets_dir / HERO_GIF))
    return {"files": [HERO_GIF], "runs": [provenance], "data": {"panels": panels, "gif": gif}}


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
        surveys = assets.survey_plots
        for title, run in (
            ()
            if surveys is None
            else ((TRAIN_TITLE, surveys.train_run), (OOD_TITLE, surveys.ood_run))
        ):
            metrics, provenance = read_survey(args.runs_dir, run)
            run_shares, run_classes = survey_data(run, metrics)
            shares.append((title, run_shares))
            classes.append((title, run_classes))
            sources.append(provenance)
        shown = (
            {}
            if surveys is None
            else {
                PASSAGE_SHARES: {
                    title: {passage.value: share for passage, share in values.items()}
                    for title, values in shares
                },
                DISTINCT_CLASSES: {
                    title: {str(number): values[number] for number in sorted(values)}
                    for title, values in classes
                },
            }
        )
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
                    frames, motion_draft, assets.motion, 1.0 / motion_data["frames_per_second"]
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
            # The other assets are written beside their places too; staged maps every
            # draft to its place.
            staged: list[tuple[Path, Path]] = []
            if assets.results is not None:
                result_files, results_data, results_source = read_result_figures(
                    args.runs_dir, assets.results
                )
                for source, name in result_files:
                    draft = args.assets_dir / f".draft_{name}"
                    drafts.append(draft)
                    # The figure as the run holds it, byte for byte.
                    shutil.copyfile(source, draft)
                    staged.append((draft, args.assets_dir / name))
                record["assets"]["results"] = {
                    "files": [name for _, name in result_files],
                    "runs": [results_source],
                    "data": results_data,
                }
            if assets.how_it_works is not None:
                image_files, images_data, images_source = read_how_it_works(
                    args.runs_dir, assets.how_it_works
                )
                for source, name in image_files:
                    draft = args.assets_dir / f".draft_{name}"
                    drafts.append(draft)
                    # The image as the run holds it, byte for byte.
                    shutil.copyfile(source, draft)
                    staged.append((draft, args.assets_dir / name))
                record["assets"][HOW_IT_WORKS] = {
                    "files": [name for _, name in image_files],
                    "runs": [images_source],
                    "data": images_data,
                }
            histories = None
            if assets.training is not None:
                histories, training_data, training_sources = read_training(
                    args.runs_dir, assets.training
                )
                record["assets"][TRAINING] = {
                    "files": [
                        f"{variant_stem(Path(TRAINING), style).name}.{RASTER_FORMAT}"
                        for style in assets.training.styles
                    ],
                    "runs": training_sources,
                    "data": training_data,
                }
            quality = None
            if assets.path_quality is not None:
                quality, quality_data, quality_source = read_path_quality(
                    args.runs_dir, assets.path_quality
                )
                record["assets"][PATH_QUALITY] = {
                    "files": [
                        f"{variant_stem(Path(PATH_QUALITY), style).name}.{RASTER_FORMAT}"
                        for style in assets.path_quality.styles
                    ],
                    "runs": [quality_source],
                    "data": quality_data,
                }
            if assets.methods is not None:
                record["assets"][METHODS_ANIMATION] = write_methods_animation(
                    args.runs_dir, args.assets_dir, assets.methods, drafts, staged
                )
            if assets.hero is not None:
                record["assets"][HERO] = write_hero_animation(
                    args.runs_dir, args.assets_dir, assets.hero, drafts, staged
                )
            # The record of the assets before any asset is replaced: a number that it
            # cannot hold stops the script here.
            record_draft.write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if surveys is not None:
                with plot_style(usetex=args.usetex):
                    for stem, figure_of_stem in (
                        (PASSAGE_SHARES, plot_passage_shares(shares, palette)),
                        (DISTINCT_CLASSES, plot_distinct_classes(classes, palette)),
                    ):
                        files = save_figure(figure_of_stem, args.assets_dir / stem)
                        logger.info("wrote %s", ", ".join(str(file) for file in files))
            for style in () if histories is None else assets.training.styles:
                with plot_style(usetex=args.usetex, dark=style == DARK):
                    files = save_figure(
                        plot_training_history(histories),
                        variant_stem(args.assets_dir / TRAINING, style),
                        formats=(RASTER_FORMAT,),
                    )
                logger.info("wrote %s", ", ".join(str(file) for file in files))
            for style in () if quality is None else assets.path_quality.styles:
                with plot_style(usetex=args.usetex, dark=style == DARK):
                    files = save_figure(
                        plot_path_quality(
                            quality,
                            assets.path_quality.methods,
                            percentile=quality_data["percentile"],
                        ),
                        variant_stem(args.assets_dir / PATH_QUALITY, style),
                        formats=(RASTER_FORMAT,),
                    )
                logger.info("wrote %s", ", ".join(str(file) for file in files))
            if assets.motion is not None:
                os.replace(motion_draft, motion_file)
                logger.info("wrote %s", motion_file)
            elif motion_file.exists():
                # No animation is asked for any more: one that is left from an earlier
                # config would lie in the assets without a record of where it came from.
                motion_file.unlink()
                logger.info("removed %s, which the config no longer asks for", motion_file)
            for draft, place in staged:
                os.replace(draft, place)
                logger.info("wrote %s", place)
            # An asset that the config no longer asks for would lie in the assets without a
            # record of where it came from.
            kept = {place.name for _, place in staged}
            if histories is not None:
                kept |= set(record["assets"][TRAINING]["files"])
            if quality is not None:
                kept |= set(record["assets"][PATH_QUALITY]["files"])
            if surveys is not None:
                kept |= {
                    file.name
                    for stem in (PASSAGE_SHARES, DISTINCT_CLASSES)
                    for file in figure_files(args.assets_dir / stem)
                }
            stale = [
                *args.assets_dir.glob(f"{RESULTS_PREFIX}*"),
                *(
                    file
                    for file in args.assets_dir.glob(f"{HOW_IT_WORKS}_*")
                    if file.suffix in HOW_IT_WORKS_SUFFIXES
                ),
                *(
                    variant_stem(args.assets_dir / stem, style).with_suffix(suffix)
                    for stem in (TRAINING, PATH_QUALITY, PASSAGE_SHARES, DISTINCT_CLASSES)
                    for style in STYLES
                    for suffix in FIGURE_SUFFIXES
                ),
                args.assets_dir / METHODS_GIF,
                args.assets_dir / METHODS_VIDEO,
                args.assets_dir / HERO_GIF,
            ]
            for file in stale:
                if file.name not in kept and file.is_file():
                    file.unlink()
                    logger.info("removed %s, which the config no longer asks for", file)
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
