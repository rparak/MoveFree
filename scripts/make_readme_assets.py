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
* ``direct_path``, if the config names a run for it: the image of one scene
  with the straight joint-space motion on which the generator placed its box,
  copied as it is from a run of ``scripts/replay.py --mode image
  --direct-path``, with what that run measured about the scene;
* ``motion``, if the config names a run for it: an animated picture (GIF) of
  one planned motion, made from the frames of a run of ``scripts/replay.py
  --mode frames``. It plays in real time, holds its last frame and starts
  again. A GIF has 256 colours; all frames share one palette, which is built
  from the colours of the scene so that small things keep their colour, and
  every pixel gets the palette entry that is exactly nearest to it. A fixed
  pattern of small offsets hides the steps that the palette leaves in the
  gradient of the floor; it depends on the place of a pixel only, so what
  stands still does not flicker. The record of the assets says how far the
  colours are from those of the frames.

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
import shutil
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
    DirectPathFigureConfig,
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
IMAGE_MODE = "image"
DIRECT_PATH = "direct_path"
DIRECT_PATH_FILE = "direct_path.png"
# A GIF holds the time of a frame in hundredths of a second.
GIF_TIME_UNIT = 0.01
MILLISECONDS = 1000
MILLISECONDS_PER_UNIT = 10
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


def read_direct_path(
    runs_dir: Path, figure: DirectPathFigureConfig
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Finds the image of the direct motion of a scene and what its run measured.

    Args:
        runs_dir: Directory of all runs.
        figure: Which run and which scene of it.

    Returns:
        The file of the image; what the figure shows: the scene seed, the
        planner seed and what the run reports about the direct motion (the
        fraction ``s``, where the box lies from the tool position at q(s),
        and the distance between the robot at q(s) and the box); and the
        provenance of the run.

    Raises:
        AssetError: If the run is not a finished image run of
            ``scripts/replay.py`` with the direct motion drawn, or does not
            hold the scene or its image.
    """
    config, metrics, provenance = read_run(runs_dir, figure.run, REPLAY_SCRIPT)
    run_dir = runs_dir / figure.run
    try:
        if config["mode"] != IMAGE_MODE or config["direct_path"] is not True:
            raise AssetError(f"{run_dir} is not a run of the image mode with --direct-path")
        scenes = [scene for scene in metrics["scenes"] if scene["scene_seed"] == figure.scene_seed]
        if len(scenes) != 1:
            raise AssetError(f"{run_dir} does not hold scene {figure.scene_seed}")
        (scene,) = scenes
        image = run_dir / scene["image"]
        shown = {
            "scene_seed": figure.scene_seed,
            "planner_seed": scene["planner_seed"],
            **scene["direct_path"],
        }
    except (KeyError, TypeError) as err:
        raise AssetError(
            f"{run_dir} does not describe the direct motion of a scene "
            f"({type(err).__name__}: {err})"
        ) from err
    if not image.is_file():
        raise AssetError(f"{run_dir} has no {scene['image']}")
    return image, shown, provenance


def motion_palette(frames: list[np.ndarray], motion: MotionGifConfig) -> np.ndarray:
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

    Returns:
        The colours of the palette, shape ``(n, 3)`` with ``n <= GIF_COLORS``;
        fewer if the frames hold fewer colours.
    """
    sampled = frames[:: max(1, len(frames) // motion.palette_frames)]
    pixels = np.concatenate([frame.reshape(-1, _COLOR_CHANNELS) for frame in sampled])
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    if len(colors) <= GIF_COLORS:
        return colors
    weights = np.maximum(1, np.rint(counts**motion.palette_count_exponent)).astype(int)
    weighted = np.repeat(colors, weights, axis=0)
    # Median cut takes an image: the colours as a square, filled up with the last one.
    side = math.ceil(math.sqrt(len(weighted)))
    square = np.concatenate(
        [weighted, np.repeat(weighted[-1:], side * side - len(weighted), axis=0)]
    )
    cut = Image.fromarray(square.reshape(side, side, _COLOR_CHANNELS)).quantize(
        colors=GIF_COLORS - motion.palette_outlier_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    used = len(cut.getcolors())
    palette = np.array(cut.getpalette()[: used * _COLOR_CHANNELS]).reshape(-1, _COLOR_CHANNELS)
    # The colour that is furthest from the palette joins it, until the palette is full.
    points = colors.astype(np.int64)
    distance = _squared_distances(points, palette).min(axis=1)
    while len(palette) < GIF_COLORS and distance.max() > 0:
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
    palette = motion_palette(pictures, motion)
    offsets = motion.dither_strength * dither_pattern(height, motion.width)
    written, errors, patch_error = [], [], 0.0
    for picture in pictures:
        dithered = np.clip(np.rint(picture + offsets), 0, _WHITE).astype(np.uint8)
        indices = nearest_palette_indices(dithered, palette)
        image = Image.frombytes("P", (motion.width, height), indices.tobytes())
        image.putpalette(palette.tobytes())
        written.append(image)
        # Against the frame itself, not against the frame with the pattern on it.
        difference = palette[indices].astype(int) - picture
        errors.append(np.abs(difference).max(axis=2).ravel())
        patch_error = max(patch_error, _largest_patch_shift(difference))
    written[0].save(target, save_all=True, append_images=written[1:], duration=durations, loop=0)
    with Image.open(target) as stored:
        stored_frames = stored.n_frames
    errors = np.concatenate(errors)
    return {
        "width": motion.width,
        "height": height,
        "frames": len(written),
        "stored_frames": stored_frames,
        "duration_s": sum(durations) / MILLISECONDS,
        "final_hold_s": hold_ms / MILLISECONDS,
        "palette_colors": len(palette),
        "mean_color_error": float(errors.mean()),
        "p99_color_error": float(np.percentile(errors, _P99)),
        "max_color_error": int(errors.max()),
        "max_patch_color_error": patch_error,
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
        direct_file = args.assets_dir / DIRECT_PATH_FILE
        direct_draft = args.assets_dir / f".draft_{DIRECT_PATH_FILE}"
        drafts = [
            args.assets_dir / f".draft_{MOTION_FILE}",
            args.assets_dir / f".draft_{PROVENANCE_FILE}",
        ]
        motion_draft, record_draft = drafts
        drafts.append(direct_draft)
        try:
            if assets.direct_path is not None:
                # The image as the run holds it, byte for byte.
                image, direct_data, direct_source = read_direct_path(
                    args.runs_dir, assets.direct_path
                )
                shutil.copyfile(image, direct_draft)
                record["assets"][DIRECT_PATH] = {
                    "files": [DIRECT_PATH_FILE],
                    "runs": [direct_source],
                    "data": direct_data,
                }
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
            if assets.direct_path is not None:
                os.replace(direct_draft, direct_file)
                logger.info("wrote %s", direct_file)
            elif direct_file.exists():
                direct_file.unlink()
                logger.info("removed %s, which the config no longer asks for", direct_file)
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
