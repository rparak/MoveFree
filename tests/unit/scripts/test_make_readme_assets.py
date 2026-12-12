"""Tests of scripts/make_readme_assets.py on hand-made survey runs."""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml
from matplotlib import image as mpl_image
from PIL import Image

from movefree.config import HeroAssetConfig, MethodsAnimationConfig, MotionGifConfig, from_dict

TRAIN_COMMIT = "1" * 40
OOD_COMMIT = "2" * 40


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("make_readme_assets")


def survey_metrics(counts: dict[str, int], distinct: dict[str, int]) -> dict:
    total = sum(counts.values())
    shares = {label: {"count": count, "fraction": count / total} for label, count in counts.items()}
    # For scenes with several obstacles the two differ; the plots show the nearest one.
    every_obstacle = {label: {"count": 1, "fraction": 0.25} for label in counts}
    return {
        "passages": {"all_obstacles": every_obstacle, "nearest_obstacle": shares},
        "distinct_classes_per_scene": distinct,
    }


def write_run(runs_dir: Path, name: str, commit: str, metrics: dict | None) -> None:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("script: survey_scenes.py\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(f"{commit}\nwork tree clean\n", encoding="utf-8")
    if metrics is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.fixture
def arguments(tmp_path: Path, render_config_data: Callable[[], dict]) -> list[str]:
    """Arguments that point the script at runs, configs and assets under ``tmp_path``."""
    runs_dir = tmp_path / "runs"
    write_run(
        runs_dir,
        "2026-01-01_0000_survey_train",
        TRAIN_COMMIT,
        survey_metrics({"left": 30, "right": 40, "over": 20, "under": 10}, {"1": 4, "2": 16}),
    )
    write_run(
        runs_dir,
        "2026-01-01_0001_survey_ood",
        OOD_COMMIT,
        survey_metrics({"left": 5, "right": 5, "over": 8, "under": 2}, {"0": 1, "1": 2, "3": 1}),
    )
    config = tmp_path / "readme_assets.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "survey_plots": {
                    "train_run": "2026-01-01_0000_survey_train",
                    "ood_run": "2026-01-01_0001_survey_ood",
                },
                "motion": None,
            }
        ),
        encoding="utf-8",
    )
    render = tmp_path / "render.yaml"
    render.write_text(yaml.safe_dump(render_config_data()), encoding="utf-8")
    return [
        *("--config", str(config), "--render", str(render)),
        *("--runs-dir", str(runs_dir), "--assets-dir", str(tmp_path / "assets")),
    ]


def test_assets_are_made_from_the_runs_and_say_where_they_came_from(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    assert script.main(arguments) == 0

    assets_dir = tmp_path / "assets"
    assert sorted(path.name for path in assets_dir.iterdir()) == [
        "assets.json",
        "survey_distinct_classes.pdf",
        "survey_distinct_classes.png",
        "survey_passage_shares.pdf",
        "survey_passage_shares.png",
    ]
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    runs = [
        {
            "run": "2026-01-01_0000_survey_train",
            "git_commit": TRAIN_COMMIT,
            "work_tree_modified": False,
        },
        {
            "run": "2026-01-01_0001_survey_ood",
            "git_commit": OOD_COMMIT,
            "work_tree_modified": False,
        },
    ]
    assert recorded["survey_passage_shares"] == {
        "files": ["survey_passage_shares.pdf", "survey_passage_shares.png"],
        "runs": runs,
        "data": {
            "Training scenes": {"left": 0.3, "right": 0.4, "over": 0.2, "under": 0.1},
            "OOD scenes": {"left": 0.25, "right": 0.25, "over": 0.4, "under": 0.1},
        },
    }
    assert recorded["survey_distinct_classes"]["runs"] == runs
    assert recorded["survey_distinct_classes"]["data"] == {
        "Training scenes": {"1": 4, "2": 16},
        "OOD scenes": {"0": 1, "1": 2, "3": 1},
    }


def test_regenerating_replaces_the_assets_with_the_same_files(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    assert script.main(arguments) == 0
    first = {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()}

    assert script.main(arguments) == 0

    assert {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()} == first


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("no_run", "is not a finished run: config.yaml is missing"),
        ("no_metrics", "is not a finished run: metrics.json is missing"),
        ("other_script", "is not a run of survey_scenes.py"),
        ("no_commit", "cannot read the git commit of the run"),
    ],
)
def test_run_that_is_not_a_finished_survey_gives_no_assets(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    damage: str,
    message: str,
) -> None:
    run_dir = tmp_path / "runs" / "2026-01-01_0001_survey_ood"
    if damage == "no_run":
        for path in run_dir.iterdir():
            path.unlink()
        run_dir.rmdir()
    elif damage == "no_metrics":
        (run_dir / "metrics.json").unlink()
    elif damage == "other_script":
        (run_dir / "config.yaml").write_text("script: analyze_survey.py\n", encoding="utf-8")
    else:
        (run_dir / "git_commit.txt").unlink()

    assert script.main(arguments) == 1

    assert message in caplog.text
    assert not (tmp_path / "assets" / "assets.json").exists()


@pytest.mark.parametrize(
    ("metrics", "message"),
    [
        ({"distinct_classes_per_scene": {"1": 2}}, "KeyError: 'passages'"),
        ({"passages": {"nearest_obstacle": None}, "distinct_classes_per_scene": {}}, "TypeError"),
        (
            survey_metrics({"left": 1, "right": 1, "over": 1, "under": 1}, {"two": 4}),
            "ValueError",
        ),
        (survey_metrics({"left": 1, "right": 1, "over": 1}, {"1": 3}), "KeyError: 'under'"),
        ([], "TypeError"),
    ],
)
def test_metrics_that_are_not_those_of_a_survey_name_their_run(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    metrics: object,
    message: str,
) -> None:
    run_dir = tmp_path / "runs" / "2026-01-01_0000_survey_train"
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    assert script.main(arguments) == 1

    assert "2026-01-01_0000_survey_train: metrics.json does not hold" in caplog.text
    assert message in caplog.text
    assert not (tmp_path / "assets").exists()


def test_number_that_cannot_be_recorded_leaves_the_existing_assets_alone(
    script: ModuleType, arguments: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert script.main(arguments) == 0
    before = {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()}
    damaged = survey_metrics({"left": 30, "right": 40, "over": 20, "under": 10}, {"1": 4})
    damaged["passages"]["nearest_obstacle"]["left"]["fraction"] = float("nan")
    (tmp_path / "runs" / "2026-01-01_0000_survey_train" / "metrics.json").write_text(
        json.dumps(damaged), encoding="utf-8"
    )

    assert script.main(arguments) == 1

    assert "error:" in caplog.text
    # Neither a figure nor the record was replaced.
    assert {path.name: path.read_bytes() for path in (tmp_path / "assets").iterdir()} == before


FRAMES_RUN = "2026-01-01_0002_readme_motion"
FRAMES_COMMIT = "3" * 40
MOTION = {
    "frames_run": FRAMES_RUN,
    "scene_seed": 8,
    "width": 32,
    "frame_step": 2,
    "final_hold": 0.5,
    "max_megabytes": 1.0,
    "dither_strength": 0.0,
    "palette_frames": 10,
    "palette_count_exponent": 0.5,
    "palette_outlier_colors": 64,
    "palette_refinements": 10,
}


def write_frames_run(
    runs_dir: Path,
    *,
    frames: int = 7,
    rate: int = 20,
    mode: str = "frames",
    seed: int = 8,
    line: str | None = "spline",
    missing: int | None = None,
) -> None:
    """A hand-made frames run of replay: a bright bar that moves across a dark picture."""
    run_dir = runs_dir / FRAMES_RUN
    directory = run_dir / "frames" / f"scene_{seed:04d}"
    directory.mkdir(parents=True)
    for index in range(frames):
        image = np.full((36, 64, 3), 0.1)
        image[:, 8 * index : 8 * index + 8] = (0.2, 0.9, 0.4)
        if index != missing:
            mpl_image.imsave(directory / f"frame_{index:04d}.png", image)
    config = {
        "script": "replay.py",
        "mode": mode,
        "render": {"playback": {"frames_per_second": rate}},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(f"{FRAMES_COMMIT}\nwork tree clean\n", encoding="utf-8")
    scene = {
        "scene_seed": seed,
        "planner_seed": 0,
        "line": line,
        "motion": "timed trajectory along the spline, played in real time",
        "trajectory_duration": 0.3,
        "frames": {"directory": f"frames/scene_{seed:04d}", "count": frames},
    }
    (run_dir / "metrics.json").write_text(json.dumps({"scenes": [scene]}), encoding="utf-8")


def with_motion(arguments: list[str], **changes: object) -> list[str]:
    """The arguments with a config that also asks for the animation."""
    config = Path(arguments[arguments.index("--config") + 1])
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["motion"] = MOTION | changes
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return arguments


def test_motion_is_an_animation_of_the_frames_that_loops_and_holds_its_end(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_frames_run(tmp_path / "runs")

    assert script.main(with_motion(arguments)) == 0

    assets_dir = tmp_path / "assets"
    assert "motion.gif" in {path.name for path in assets_dir.iterdir()}
    assert not any("draft" in path.name for path in assets_dir.iterdir())
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert recorded["motion"]["files"] == ["motion.gif"]
    assert recorded["motion"]["runs"] == [
        {"run": FRAMES_RUN, "git_commit": FRAMES_COMMIT, "work_tree_modified": False}
    ]
    data = recorded["motion"]["data"]
    # Every second of the seven frames at 20 frames per second: frames 0, 2, 4 and 6 at
    # 10 frames per second, and the last one for half a second longer.
    color_errors = [data.pop(f"{name}_color_error") for name in ("mean", "p99", "max")]
    assert data.pop("max_patch_color_error") == 0.0
    assert data == {
        "scene_seed": 8,
        "planner_seed": 0,
        "frames_per_second": 10.0,
        "motion": "timed trajectory along the spline, played in real time",
        "trajectory_duration_s": 0.3,
        "width": 32,
        "height": 18,
        "frames": 4,
        "stored_frames": 4,
        "duration_s": 0.9,
        "final_hold_s": 0.5,
        "palette_colors": data["palette_colors"],
        "bytes": (assets_dir / "motion.gif").stat().st_size,
    }
    # Two colours in the frames, a dark grey and a green, and the few between them where
    # the smaller picture blurs the rim of the bar: the palette holds them all, so the
    # animation shows the frames as they are.
    assert color_errors == [0.0, 0.0, 0]
    assert 2 <= data["palette_colors"] <= 256
    with Image.open(assets_dir / "motion.gif") as animation:
        assert animation.size == (32, 18)
        assert animation.info["loop"] == 0
        durations, bars, colors = [], [], []
        for index in range(animation.n_frames):
            animation.seek(index)
            durations.append(animation.info["duration"])
            picture = np.asarray(animation.convert("RGB")).astype(int)
            bars.append(int(np.argmax(picture[..., 1].mean(axis=0))))
            colors.append(
                (picture[9, bars[-1]].tolist(), picture[9, (bars[-1] + 16) % 32].tolist())
            )
    # A tenth of a second per frame, and the last one for half a second longer.
    assert durations == [100, 100, 100, 600]
    # The bar moves to the right from frame to frame and ends where the last frame has it.
    assert bars == sorted(bars) and bars[0] < bars[3]
    assert bars[3] >= 24
    # The colours are those of the frames in every frame of the animation: the green of
    # the bar (51, 230, 102) and the dark grey beside it (26, 26, 26).
    for bar, beside in colors:
        assert np.abs(np.array(bar) - [51, 230, 102]).max() <= 6
        assert np.abs(np.array(beside) - [26, 26, 26]).max() <= 6


def test_last_frame_of_the_run_is_shown_also_when_the_step_skips_it(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_frames_run(tmp_path / "runs", frames=6)

    assert script.main(with_motion(arguments, final_hold=0.0)) == 0

    data = json.loads((tmp_path / "assets" / "assets.json").read_text(encoding="utf-8"))
    # Frames 0, 2 and 4, and frame 5, which shows the goal.
    assert data["assets"]["motion"]["data"]["frames"] == 4
    assert data["assets"]["motion"]["data"]["final_hold_s"] == 0.0
    with Image.open(tmp_path / "assets" / "motion.gif") as animation:
        animation.seek(animation.n_frames - 1)
        green = np.asarray(animation.convert("RGB"))[..., 1]
    # The bar of frame 5 of the run, which lies at columns 40 to 47 of 64: at 20 to 23
    # of the 32 columns of the animation, and not where frame 4 or 6 would have it.
    assert 20 <= int(np.argmax(green.mean(axis=0))) <= 23


def test_hold_is_recorded_as_it_is_played(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_frames_run(tmp_path / "runs", rate=25)

    # Every second frame of a run at 25 per second: 12.5 frames per second, 80 ms each.
    assert script.main(with_motion(arguments, final_hold=1.0)) == 0

    data = json.loads((tmp_path / "assets" / "assets.json").read_text(encoding="utf-8"))
    motion = data["assets"]["motion"]["data"]
    # Four frames of 80 ms, and the last one for a whole second longer.
    assert motion["frames_per_second"] == 12.5
    assert (motion["final_hold_s"], motion["duration_s"]) == (1.0, pytest.approx(1.32))
    with Image.open(tmp_path / "assets" / "motion.gif") as animation:
        durations = []
        for index in range(animation.n_frames):
            animation.seek(index)
            durations.append(animation.info["duration"])
    assert durations == [80, 80, 80, 1080]


def test_frame_time_of_a_whole_number_of_hundredths_is_written_exactly(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_frames_run(tmp_path / "runs", rate=25)

    # Every third frame of a run at 25 per second: 120 ms.
    assert script.main(with_motion(arguments, frame_step=3, final_hold=0.0)) == 0

    with Image.open(tmp_path / "assets" / "motion.gif") as animation:
        durations = []
        for index in range(animation.n_frames):
            animation.seek(index)
            durations.append(animation.info["duration"])
    assert durations == [120, 120, 120]


def gradient_frames(
    tmp_path: Path, last_patch: tuple[int, int, int] | None = None, count: int = 4
) -> list[Path]:
    """Frames of a dark gradient with thousands of shades, like the floor of a scene.

    Three small patches have the colours of the robot, the path and the box.
    A bar moves across the top from frame to frame; below it nothing moves.
    """
    rows, columns = np.mgrid[0:90, 0:160]
    base = 20 + 0.8 * rows + 0.3 * columns
    frames = []
    for index in range(count):
        image = np.stack([base, base + columns % 16, base + 10 + rows % 16], axis=2)
        image[0:6, 30 * index : 30 * index + 20] = (230, 230, 230)
        image[10:13, 20:23] = (99, 127, 149)
        image[30:33, 60:63] = (125, 221, 157)
        image[50:53, 100:103] = (184, 101, 91)
        if last_patch is not None and index == count - 1:
            # A patch of many shades of one colour, which only the last frame has.
            shades = 3 * (rows[60:90, 100:160] - 60) + (columns[60:90, 100:160] - 100)
            image[60:90, 100:160] = np.clip(np.array(last_patch) - shades[..., None], 0, 255)
        file = tmp_path / f"frame_{index:04d}.png"
        mpl_image.imsave(file, image.astype(np.uint8))
        frames.append(file)
    return frames


def settings(**changes: object) -> MotionGifConfig:
    return MotionGifConfig(**(MOTION | {"width": 160, "final_hold": 0.0} | changes))


def frames_of(file: Path) -> list[np.ndarray]:
    """Every stored frame of an animation as RGB."""
    pictures = []
    with Image.open(file) as animation:
        for index in range(animation.n_frames):
            animation.seek(index)
            pictures.append(np.asarray(animation.convert("RGB")).astype(int))
    return pictures


def sources_of(frames: list[Path]) -> list[np.ndarray]:
    return [np.asarray(Image.open(frame).convert("RGB")).astype(int) for frame in frames]


def test_small_things_of_a_dark_scene_keep_their_colours(
    script: ModuleType, tmp_path: Path
) -> None:
    frames = gradient_frames(tmp_path)

    data = script.write_motion(frames, tmp_path / "motion.gif", settings(), 0.05)
    by_counts = script.write_motion(
        frames,
        tmp_path / "counts.gif",
        settings(palette_count_exponent=1.0, palette_outlier_colors=0, palette_refinements=0),
        0.05,
    )

    # The three patches of nine pixels each are in the animation in their own colours,
    # although the gradient around them has thousands of shades.
    picture = frames_of(tmp_path / "motion.gif")[0]
    for (row, column), color in (
        ((11, 21), (99, 127, 149)),
        ((31, 61), (125, 221, 157)),
        ((51, 101), (184, 101, 91)),
    ):
        assert np.abs(picture[row, column] - color).max() <= 2
    # No colour of the frames is far from the palette; a palette that follows the pixel
    # counts alone leaves the rare colours far away.
    assert data["max_color_error"] <= 8
    assert by_counts["max_color_error"] > 2 * data["max_color_error"]
    # One entry of the 256 is the transparent one.
    assert data["palette_colors"] == 255
    assert (data["width"], data["height"], data["frames"]) == (160, 90, 4)
    assert data["duration_s"] == pytest.approx(0.2)


def test_colour_errors_are_those_of_the_animation_against_its_frames(
    script: ModuleType, tmp_path: Path
) -> None:
    frames = gradient_frames(tmp_path)

    # With a pattern on it, so that the picture that is mapped is not the frame itself.
    data = script.write_motion(
        frames, tmp_path / "motion.gif", settings(dither_strength=12.0), 0.05
    )

    errors = np.concatenate(
        [
            np.abs(shown - source).max(axis=2).ravel()
            for shown, source in zip(
                frames_of(tmp_path / "motion.gif"), sources_of(frames), strict=True
            )
        ]
    )
    assert data["mean_color_error"] == pytest.approx(errors.mean())
    assert data["p99_color_error"] == pytest.approx(np.percentile(errors, 99))
    assert data["max_color_error"] == errors.max()
    # The pattern is in these numbers: without it they are smaller.
    plain = script.write_motion(frames, tmp_path / "plain.gif", settings(), 0.05)
    assert plain["mean_color_error"] < data["mean_color_error"]


def test_refined_palette_leaves_no_tint_on_a_patch(script: ModuleType, tmp_path: Path) -> None:
    # Two groups of blues, lighter and darker, as on a joint cap of the robot, next to a
    # floor of many shades: a median cut puts an entry between the two groups, and a
    # patch of one group is then drawn in a colour that it does not have.
    rows, columns = np.mgrid[0:90, 0:160]
    base = 20 + 0.8 * rows + 0.3 * columns
    image = np.stack([base, base + columns % 16, base + 10 + rows % 16], axis=2)
    image[10:25, 20:40] = np.array([84, 118, 139]) + (columns[10:25, 20:40] % 5)[..., None]
    image[40:55, 20:40] = np.array([104, 138, 163]) + (rows[40:55, 20:40] % 5)[..., None]
    image[60:75, 60:80] = 150 + (columns[60:75, 60:80] % 4)[..., None]
    frame = tmp_path / "frame.png"
    mpl_image.imsave(frame, image.astype(np.uint8))
    few = {"palette_outlier_colors": 0, "palette_count_exponent": 0.5}

    cut = script.write_motion(
        [frame], tmp_path / "cut.gif", settings(palette_refinements=0, **few), 0.05
    )
    refined = script.write_motion([frame], tmp_path / "refined.gif", settings(**few), 0.05)

    # Refining moves the entries onto the colours: every patch of 9 x 9 pixels keeps its
    # mean colour, and the errors of single pixels get smaller on the whole.
    assert refined["max_patch_color_error"] < cut["max_patch_color_error"]
    assert refined["max_patch_color_error"] < 3.0
    assert refined["mean_color_error"] < cut["mean_color_error"]
    picture = frames_of(tmp_path / "refined.gif")[0]
    source = sources_of([frame])[0]
    # The grey patch stays grey: no channel leads another by more than its own steps.
    grey = picture[62:73, 62:78]
    assert np.abs(grey[..., 0] - grey[..., 2]).max() <= 3
    for block in ((slice(12, 23), slice(22, 38)), (slice(42, 53), slice(22, 38))):
        assert (
            np.abs(picture[block].mean(axis=(0, 1)) - source[block].mean(axis=(0, 1))).max() < 1.5
        )


def test_patch_error_is_the_largest_shift_of_the_mean_colour_of_a_patch(script: ModuleType) -> None:
    difference = np.zeros((30, 40, 3))
    # Noise that cancels out over a patch, and one patch of 9 x 9 with a tint of -6 in blue.
    difference[::2, :, 0], difference[1::2, :, 0] = 4.0, -4.0
    difference[10:19, 20:29, 2] = -6.0

    assert script._largest_patch_shift(difference) == pytest.approx(6.0)
    assert script._largest_patch_shift(np.zeros((30, 40, 3))) == 0.0
    # A picture smaller than a patch is one patch.
    assert script._largest_patch_shift(np.full((4, 5, 3), 2.0)) == pytest.approx(2.0)


def test_pattern_is_added_to_all_channels_alike_before_the_colours_are_reduced(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = gradient_frames(tmp_path)
    handed_over = []
    nearest = script.nearest_palette_indices

    def recording(picture: np.ndarray, palette: np.ndarray) -> np.ndarray:
        handed_over.append(picture.astype(int))
        return nearest(picture, palette)

    monkeypatch.setattr(script, "nearest_palette_indices", recording)

    script.write_motion(frames, tmp_path / "motion.gif", settings(dither_strength=6.0), 0.05)

    source = sources_of(frames)[0]
    added = handed_over[0] - source
    # The same offset in red, green and blue, so that the pattern changes brightness and
    # not hue; six levels from its lowest to its highest; the same in every frame.
    assert np.array_equal(added[..., 0], added[..., 1])
    assert np.array_equal(added[..., 0], added[..., 2])
    assert (added.min(), added.max()) == (-3, 3)
    assert np.array_equal(handed_over[1][6:] - sources_of(frames)[1][6:], added[6:])
    # Without a pattern the frame itself is handed over.
    handed_over.clear()
    script.write_motion(frames, tmp_path / "plain.gif", settings(), 0.05)
    assert np.array_equal(handed_over[0], source)


def test_frames_are_scaled_down_smoothly(script: ModuleType, tmp_path: Path) -> None:
    # A frame of twice the size of the animation: white with a black line one pixel wide.
    image = np.ones((180, 320, 3))
    image[:, 101] = 0.0
    frame = tmp_path / "large.png"
    mpl_image.imsave(frame, image)

    script.write_motion([frame], tmp_path / "motion.gif", settings(), 0.05)

    picture = frames_of(tmp_path / "motion.gif")[0]
    assert picture.shape == (90, 160, 3)
    # The line is neither lost nor kept at full strength: it is a grey between the two.
    line = picture[45].min(axis=1)
    assert 60 < line.min() < 200
    assert (line < 250).sum() <= 4


def test_weight_of_the_pixel_counts_changes_the_palette(script: ModuleType) -> None:
    # A dark gradient that fills nearly the whole picture, and a field of many colours
    # that takes a twentieth of it.
    rows, columns = np.mgrid[0:120, 0:160]
    # Few hundred shades, each on many pixels; every colour of the field is on one pixel.
    base = 20 + 2 * ((0.8 * rows + 0.3 * columns) // 2)
    picture = np.stack([base, base + 2 * (columns % 8), base + 10 + 2 * (rows % 8)], axis=2)
    field = (slice(40, 70), slice(60, 92))
    picture[field] = np.stack(
        [60 + 6 * (rows[field] - 40), 250 - 5 * (columns[field] - 60), 90 + 3 * (rows[field] - 40)],
        axis=2,
    )
    picture = picture.astype(np.uint8)

    def error_of_the_field(exponent: float) -> float:
        palette = script.motion_palette(
            [picture],
            settings(
                palette_count_exponent=exponent, palette_outlier_colors=0, palette_refinements=0
            ),
        )
        shown = palette[script.nearest_palette_indices(picture, palette)].astype(int)
        return float(np.abs(shown[field] - picture[field]).mean())

    # By pixel counts the gradient takes nearly the whole palette; with the counts damped
    # the field gets more entries and is drawn closer to its colours.
    by_counts, damped, once = (error_of_the_field(exponent) for exponent in (1.0, 0.5, 0.0))
    assert once < damped < by_counts


def test_all_frames_of_an_animation_share_one_palette(script: ModuleType, tmp_path: Path) -> None:
    # A magenta patch of many shades that only the last frame has.
    frames = gradient_frames(tmp_path, last_patch=(230, 40, 200))

    data = script.write_motion(frames, tmp_path / "motion.gif", settings(), 0.05)

    pictures = frames_of(tmp_path / "motion.gif")
    assert len(pictures) == data["stored_frames"] == 4
    # All frames together show no more colours than one palette holds, although the
    # last frame needs colours that the others do not: a palette per frame would give
    # each frame up to 256 colours of its own.
    colors = np.unique(np.concatenate([picture.reshape(-1, 3) for picture in pictures]), axis=0)
    assert len(colors) <= 256
    magenta = (colors[:, 0] > 150) & (colors[:, 1] < 60) & (colors[:, 2] > 120)
    assert magenta.sum() >= 4
    assert np.abs(pictures[3][60, 100] - (230, 40, 200)).max() <= 8
    # The patches that every frame has keep one colour through the whole animation.
    for row, column in ((11, 21), (31, 61), (51, 101)):
        assert len({tuple(picture[row, column]) for picture in pictures}) == 1


def test_palette_is_built_from_frames_spread_over_the_animation(
    script: ModuleType, tmp_path: Path
) -> None:
    frames = gradient_frames(tmp_path, last_patch=(230, 40, 200), count=6)
    pictures = [picture.astype(np.uint8) for picture in sources_of(frames)]

    every_frame = script.motion_palette(pictures, settings(palette_frames=6))
    one_frame = script.motion_palette(pictures, settings(palette_frames=1))
    # Two frames are the first and the fourth of the six, not the first two: a patch
    # that only the fourth frame has is known to the palette.
    with_fourth = [picture.copy() for picture in pictures[:6]]
    with_fourth[3][60:90, 0:60] = (40, 200, 230)
    spread = script.motion_palette(with_fourth, settings(palette_frames=2))
    assert int(((spread[:, 0] < 80) & (spread[:, 1] > 170) & (spread[:, 2] > 200)).sum()) >= 1

    def magenta(palette: np.ndarray) -> int:
        return int(((palette[:, 0] > 150) & (palette[:, 1] < 60) & (palette[:, 2] > 120)).sum())

    # From every frame the palette knows the patch of the last one; from one frame, the
    # first, it does not.
    assert magenta(every_frame) >= 4 and magenta(one_frame) == 0
    assert every_frame.shape == (256, 3) and every_frame.dtype == np.uint8

    # Entries for the furthest colours bring the worst-covered colour closer.
    def worst(palette: np.ndarray) -> int:
        colors = np.unique(np.concatenate([p.reshape(-1, 3) for p in pictures]), axis=0)
        return int(script._squared_distances(colors, palette).min(axis=1).max())

    without = script.motion_palette(pictures, settings(palette_frames=6, palette_outlier_colors=0))
    assert worst(every_frame) < worst(without)


def test_every_pixel_gets_the_palette_entry_that_is_nearest(script: ModuleType) -> None:
    rng = np.random.default_rng(0)
    # Entries that lie a level or two apart, which a coarse lookup would mix up.
    base = rng.integers(0, 250, size=(64, 3))
    palette = np.concatenate([base, base + [1, 0, 2], base + [3, 2, 0], base + [0, 4, 1]]).astype(
        np.uint8
    )
    picture = rng.integers(0, 256, size=(40, 50, 3)).astype(np.uint8)
    picture[0, :20] = palette[:20]

    indices = script.nearest_palette_indices(picture, palette)

    assert indices.shape == (40, 50) and indices.dtype == np.uint8
    distances = ((picture[:, :, None, :].astype(int) - palette[None, None].astype(int)) ** 2).sum(
        axis=3
    )
    chosen = np.take_along_axis(distances, indices[..., None].astype(int), axis=2)[..., 0]
    assert np.array_equal(chosen, distances.min(axis=2))
    # A colour that is in the palette is shown as itself.
    assert np.array_equal(palette[indices[0, :20]], palette[:20])


def test_dither_pattern_is_fixed_zero_mean_and_the_same_for_every_channel(
    script: ModuleType,
) -> None:
    pattern = script.dither_pattern(20, 37)

    assert pattern.shape == (20, 37, 1)
    cell = pattern[:8, :8, 0]
    # A cell of 8 x 8 with 64 different offsets within (-0.5, 0.5) and a mean of zero,
    # repeated over the picture, also where the picture is not a whole number of cells.
    assert len(np.unique(cell)) == 64
    assert cell.min() > -0.5 and cell.max() < 0.5
    assert cell.mean() == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(pattern[8:16, 8:16, 0], cell)
    assert np.array_equal(pattern[16:20, 32:37, 0], cell[:4, :5])
    # Neighbours differ: it is a pattern across the picture, not a slope.
    assert np.abs(np.diff(cell, axis=1)).min() > 0.0
    assert np.array_equal(script.dither_pattern(20, 37), pattern)


def test_dither_hides_the_steps_of_a_gradient_and_does_not_flicker(
    script: ModuleType, tmp_path: Path
) -> None:
    frames = gradient_frames(tmp_path)
    # Few colours, so that the gradient has steps to hide.
    few = {"palette_outlier_colors": 0, "palette_count_exponent": 1.0}
    rows, columns = np.mgrid[0:90, 0:160]
    for index, frame in enumerate(frames):
        shade = 60 + columns // 2
        image = np.stack([shade, shade, shade], axis=2)
        image[:, :16] = 0
        image[:, 144:] = 255
        image[0:6, 30 * index : 30 * index + 20] = (230, 40, 40)
        mpl_image.imsave(frame, image.astype(np.uint8))
    source = sources_of(frames)[0]

    script.write_motion(frames, tmp_path / "plain.gif", settings(**few), 0.05)
    script.write_motion(
        frames, tmp_path / "dithered.gif", settings(dither_strength=16.0, **few), 0.05
    )

    plain, dithered = frames_of(tmp_path / "plain.gif"), frames_of(tmp_path / "dithered.gif")
    grey = (slice(20, 90), slice(16, 144))
    # The pattern is a pattern of brightness: grey stays grey.
    assert np.array_equal(dithered[0][grey][..., 0], dithered[0][grey][..., 1])
    assert np.array_equal(dithered[0][grey][..., 0], dithered[0][grey][..., 2])
    # It changes the picture, and leaves its brightness as it is on average.
    assert not np.array_equal(dithered[0], plain[0])
    assert abs(dithered[0][grey].mean() - source[grey].mean()) < 1.0
    # Black stays black and white stays white up to the size of the pattern: nothing
    # wraps around at the ends of the range.
    assert dithered[0][20:, :16].max() <= 8 and dithered[0][20:, 144:].min() >= 247
    # Only the bar at the top moves; everything below it is the same in every frame,
    # with the pattern as without it: what stands still does not flicker.
    for pictures in (plain, dithered):
        for picture in pictures[1:]:
            assert np.array_equal(picture[6:], pictures[0][6:])


def test_frames_that_repeat_are_stored_once_and_shown_for_their_whole_time(
    script: ModuleType, tmp_path: Path
) -> None:
    frames = gradient_frames(tmp_path)
    # The robot rests at the start: the first frame three times.
    resting = [frames[0], frames[0], frames[0], *frames[1:]]

    data = script.write_motion(resting, tmp_path / "motion.gif", settings(final_hold=0.2), 0.05)

    assert (data["frames"], data["stored_frames"]) == (6, 4)
    assert (data["duration_s"], data["final_hold_s"]) == (pytest.approx(0.5), 0.2)
    with Image.open(tmp_path / "motion.gif") as animation:
        durations = []
        for index in range(animation.n_frames):
            animation.seek(index)
            durations.append(animation.info["duration"])
    assert durations == [150, 50, 50, 250]


def test_animation_that_cannot_be_written_is_an_error(script: ModuleType, tmp_path: Path) -> None:
    frames = gradient_frames(tmp_path)

    with pytest.raises(ValueError, match="a GIF holds at most 655.35 s"):
        script.write_motion(frames, tmp_path / "motion.gif", settings(final_hold=700.0), 0.05)
    with pytest.raises(ValueError, match="at least one frame"):
        script.write_motion([], tmp_path / "motion.gif", settings(), 0.05)
    wide = tmp_path / "wide.png"
    mpl_image.imsave(wide, np.zeros((2, 400, 3)))
    with pytest.raises(ValueError, match="would have no height"):
        script.write_motion([wide], tmp_path / "motion.gif", settings(width=3), 0.05)
    mpl_image.imsave(frames[2], np.zeros((40, 50, 3)))
    with pytest.raises(ValueError, match="frame_0002.png has the size"):
        script.write_motion(frames, tmp_path / "motion.gif", settings(), 0.05)

    assert not (tmp_path / "motion.gif").exists()


@pytest.mark.parametrize(
    ("run", "motion", "message"),
    [
        ({"mode": "image"}, {}, "is not a run of the frames mode"),
        ({"seed": 9}, {}, "does not hold scene 8"),
        ({"rate": 30}, {}, "not a whole number of hundredths of a second"),
        ({"line": "path after shortcut and prune"}, {}, "has no timed trajectory"),
        ({"line": None}, {}, "has no timed trajectory"),
        ({"frames": 0}, {}, "has no frames of scene 8 to show"),
        ({"missing": 4}, {}, "has no frame_0004.png"),
        ({}, {"max_megabytes": 1e-5}, "more than the 1e-05 MB that the config allows"),
    ],
)
def test_motion_that_cannot_be_made_leaves_the_assets_as_they_are(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    run: dict,
    motion: dict,
    message: str,
) -> None:
    # Assets with an animation exist already, made from a good run under another name.
    write_frames_run(tmp_path / "runs")
    good = tmp_path / "runs" / FRAMES_RUN
    good.rename(tmp_path / "runs" / "2026-01-01_0003_readme_motion")
    assert script.main(with_motion(arguments, frames_run="2026-01-01_0003_readme_motion")) == 0
    assets_dir = tmp_path / "assets"
    before = {path.name: path.read_bytes() for path in assets_dir.iterdir()}
    assert "motion.gif" in before
    write_frames_run(tmp_path / "runs", **run)

    assert script.main(with_motion(arguments, **motion)) == 1

    # The animation, the figures and their record are as they were, byte for byte, and
    # no draft is left beside them.
    assert message in caplog.text
    assert {path.name: path.read_bytes() for path in assets_dir.iterdir()} == before


def test_number_that_cannot_be_recorded_leaves_no_draft_of_the_animation(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_frames_run(tmp_path / "runs")
    assert script.main(with_motion(arguments)) == 0
    assets_dir = tmp_path / "assets"
    before = {path.name: path.read_bytes() for path in assets_dir.iterdir()}
    # The share of a class in the training survey is not a number.
    metrics_file = tmp_path / "runs" / "2026-01-01_0000_survey_train" / "metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    metrics["passages"]["nearest_obstacle"]["left"]["fraction"] = float("nan")
    metrics_file.write_text(json.dumps(metrics), encoding="utf-8")

    assert script.main(arguments) == 1

    assert {path.name: path.read_bytes() for path in assets_dir.iterdir()} == before


def write_config_run(runs_dir: Path, name: str, config: dict, metrics: dict) -> Path:
    """A hand-made finished run with a config, a commit and metrics."""
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(f"{FRAMES_COMMIT}\nwork tree clean\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def with_assets(arguments: list[str], **assets: object) -> list[str]:
    """The arguments with a config that also asks for these assets."""
    config = Path(arguments[arguments.index("--config") + 1])
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    config.write_text(yaml.safe_dump(data | assets), encoding="utf-8")
    return arguments


FIGURES_RUN = "2026-01-01_0003_results_figures"


def test_figures_of_the_results_are_copied_from_their_run_byte_for_byte(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = write_config_run(
        runs_dir,
        FIGURES_RUN,
        {"script": "plot_results.py", "report_run": "2026-01-01_0004_final_report"},
        {
            "styles": ["light", "dark"],
            "figures": {"success": {"runs": ["a", "b"]}, "stages": {"runs": ["b"]}},
        },
    )
    for name in ("success", "stages"):
        for stem, shade in ((name, 0.9), (f"{name}_dark", 0.1)):
            mpl_image.imsave(run_dir / f"{stem}.png", np.full((4, 6, 3), shade))
            (run_dir / f"{stem}.pdf").write_bytes(f"%PDF {stem}".encode())
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    # A vector file of an earlier version of the assets.
    (assets_dir / "results_success.pdf").write_bytes(b"%PDF earlier")

    results = {"run": FIGURES_RUN, "figures": ["success"]}
    assert script.main(with_assets(arguments, results=results)) == 0

    for name in ("success", "success_dark"):
        copied = assets_dir / f"results_{name}.png"
        assert copied.read_bytes() == (run_dir / f"{name}.png").read_bytes()
    assert not list(assets_dir.glob("results_*.pdf"))
    assert not list(assets_dir.glob("results_stages*"))
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert recorded["results"] == {
        "files": ["results_success.png", "results_success_dark.png"],
        "runs": [{"run": FIGURES_RUN, "git_commit": FRAMES_COMMIT, "work_tree_modified": False}],
        "data": {
            "report_run": "2026-01-01_0004_final_report",
            "styles": ["light", "dark"],
            "figures": {"success": {"runs": ["a", "b"]}},
        },
    }

    # A figure that the config no longer asks for leaves the assets.
    assert script.main(with_assets(arguments, results=None)) == 0
    assert not list(assets_dir.glob("results_*"))

    # A figure that the run did not draw makes no assets.
    asked = {"run": FIGURES_RUN, "figures": ["candidates"]}
    assert script.main(with_assets(arguments, results=asked)) == 1


def test_figures_of_a_run_from_before_the_dark_style_are_those_of_the_light_style(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    run_dir = write_config_run(
        tmp_path / "runs",
        FIGURES_RUN,
        {"script": "plot_results.py", "report_run": "2026-01-01_0004_final_report"},
        {"figures": {"success": {"runs": ["a"]}}},
    )
    mpl_image.imsave(run_dir / "success.png", np.full((4, 6, 3), 0.9))

    results = {"run": FIGURES_RUN, "figures": ["success"]}
    assert script.main(with_assets(arguments, results=results)) == 0

    assets_dir = tmp_path / "assets"
    assert sorted(path.name for path in assets_dir.glob("results_*")) == ["results_success.png"]
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert recorded["results"]["data"]["styles"] == ["light"]


@pytest.mark.parametrize(
    "styles", [[], ["light", "sepia"], "dark", [["light"]], ["light", "light"]]
)
def test_figures_of_a_run_with_unknown_styles_make_no_assets(
    styles: object, script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    run_dir = write_config_run(
        tmp_path / "runs",
        FIGURES_RUN,
        {"script": "plot_results.py", "report_run": "2026-01-01_0004_final_report"},
        {"styles": styles, "figures": {"success": {"runs": ["a"]}}},
    )
    mpl_image.imsave(run_dir / "success.png", np.full((4, 6, 3), 0.9))

    results = {"run": FIGURES_RUN, "figures": ["success"]}
    assert script.main(with_assets(arguments, results=results)) == 1
    assert not list((tmp_path / "assets").glob("results_*"))


def test_dark_figure_that_the_run_lacks_makes_no_assets(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    run_dir = write_config_run(
        tmp_path / "runs",
        FIGURES_RUN,
        {"script": "plot_results.py", "report_run": "2026-01-01_0004_final_report"},
        {"styles": ["light", "dark"], "figures": {"success": {"runs": ["a"]}}},
    )
    mpl_image.imsave(run_dir / "success.png", np.full((4, 6, 3), 0.9))

    results = {"run": FIGURES_RUN, "figures": ["success"]}
    assert script.main(with_assets(arguments, results=results)) == 1
    assert not list((tmp_path / "assets").glob("results_*"))


def training_run(runs_dir: Path, name: str, kind: str, selected: int) -> None:
    history = [
        {
            "epoch": epoch,
            "train_loss": 1.0 / epoch,
            "validation_loss": 1.2 / epoch,
            "validation": None if epoch % 2 else {"any_of_n_success": 0.1 * epoch},
        }
        for epoch in range(1, 7)
    ]
    write_config_run(
        runs_dir,
        name,
        {"script": "train.py", "training": {"model": kind}},
        {
            "history": history,
            "selected": {
                "epoch": selected,
                "validation": {"any_of_n_success": 0.1 * selected, "requested_samples": 8},
            },
        },
    )


def test_figure_of_the_training_is_drawn_from_the_histories_of_its_runs(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    runs_dir = tmp_path / "runs"
    training_run(runs_dir, "2026-01-01_0005_cvae", "cvae", 4)
    training_run(runs_dir, "2026-01-01_0006_mse", "mse", 6)
    training = {
        "cvae_run": "2026-01-01_0005_cvae",
        "mse_run": "2026-01-01_0006_mse",
        "cvae_color": "#f47230",
        "mse_color": "#8a63d2",
        "styles": ["light", "dark"],
    }
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    # A vector file of an earlier version of the assets.
    (assets_dir / "training_history.pdf").write_bytes(b"%PDF earlier")

    assert script.main(with_assets(arguments, training=training)) == 0

    assert not (assets_dir / "training_history.pdf").exists()
    light = mpl_image.imread(assets_dir / "training_history.png")
    dark = mpl_image.imread(assets_dir / "training_history_dark.png")
    assert light.shape == dark.shape
    # The light figure has a white background, the dark one that of the renders.
    assert light[0, 0, :3] == pytest.approx([1.0, 1.0, 1.0])
    assert dark[0, 0, :3] == pytest.approx([0x0B / 255, 0x0F / 255, 0x17 / 255], abs=1e-3)
    record = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert record["training_history"]["files"] == [
        "training_history.png",
        "training_history_dark.png",
    ]
    data = record["training_history"]["data"]
    assert data["CVAE"]["selected_epoch"] == 4 and data["CVAE"]["validation_passes"] == 3
    assert data["MSE baseline"]["selected_any_of_n_success"] == pytest.approx(0.6)
    assert [run["run"] for run in record["training_history"]["runs"]] == [
        "2026-01-01_0005_cvae",
        "2026-01-01_0006_mse",
    ]

    # The runs must be of the kinds that they stand for.
    swapped = training | {"cvae_run": "2026-01-01_0006_mse"}
    assert script.main(with_assets(arguments, training=swapped)) == 1

    # Only the light style: the dark figure leaves the assets.
    assert script.main(with_assets(arguments, training=training | {"styles": ["light"]})) == 0
    assert sorted(path.name for path in assets_dir.glob("training_history*")) == [
        "training_history.png"
    ]


@pytest.mark.parametrize(
    ("query", "text"),
    [
        ({"success": True, "planning_time": 0.3083}, "planned in 308 ms"),
        (
            {"success": True, "planning_time": 0.01706, "stage": "check"},
            "planned in 17.1 ms, candidate passed",
        ),
        (
            {"success": True, "planning_time": 0.054, "stage": "repair"},
            "planned in 54.0 ms, repaired",
        ),
        (
            {"success": True, "planning_time": 0.2, "stage": "fallback"},
            "planned in 200 ms, fell back",
        ),
        (
            {"success": False, "planning_time": 0.0027, "status": "no_free_candidate"},
            "no path (no free candidate) after 2.7 ms",
        ),
        (
            {"success": False, "planning_time": 5.2, "status": "success", "over_time_limit": True},
            "over the time limit after 5200 ms",
        ),
        (
            {"success": False, "planning_time": 0.3, "status": "success", "path_valid": False},
            "path rejected by the judge after 300 ms",
        ),
    ],
)
def test_label_of_a_panel_says_what_its_query_gave(
    script: ModuleType, query: dict, text: str
) -> None:
    assert script.outcome_text(query) == text


def test_a_record_that_contradicts_itself_has_no_label(script: ModuleType) -> None:
    # A valid path within the time limit is a success; a record that says it failed is wrong.
    query = {
        "success": False,
        "planning_time": 0.3,
        "status": "success",
        "path_valid": True,
        "over_time_limit": False,
    }
    with pytest.raises(script.AssetError, match="the record contradicts itself"):
        script.outcome_text(query)


METHOD_RUNS = {
    "rrt_connect": ("2026-01-01_0010_frames_rrt", "2026-01-01_0020_eval_rrt", None),
    "il": ("2026-01-01_0011_frames_il", "2026-01-01_0021_eval_il", "2026-01-01_0030_cvae"),
    "il_hybrid": (
        "2026-01-01_0012_frames_hybrid",
        "2026-01-01_0022_eval_hybrid",
        "2026-01-01_0030_cvae",
    ),
}


def write_method_runs(
    runs_dir: Path,
    frames: dict[str, int],
    seed: int = 121005,
    rates: dict[str, int] | None = None,
    sizes: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Hand-made frames runs of stored queries of the three methods, of one scene.

    ``rates`` and ``sizes`` change the frame rate and the frame size (height,
    width) of a method from 20 per second and 36 x 64 px.
    """
    rates, sizes = rates or {}, sizes or {}
    write_config_run(
        runs_dir, "2026-01-01_0030_cvae", {"script": "train.py", "training": {"model": "cvae"}}, {}
    )
    for method, (frames_run, evaluation_run, training) in METHOD_RUNS.items():
        planner = {} if training is None else {"training_run": f"runs/{training}"}
        write_config_run(
            runs_dir, evaluation_run, {"script": "evaluate.py", "planner": planner}, {}
        )
        run_dir = write_config_run(
            runs_dir,
            frames_run,
            {
                "script": "replay.py",
                "mode": "frames",
                "render": {"playback": {"frames_per_second": rates.get(method, 20)}},
                "evaluation_run": {
                    "run": evaluation_run,
                    "method": method,
                    "setting": method,
                    "model": None if training is None else "s0",
                },
            },
            {
                "scenes": [
                    {
                        "scene_seed": seed,
                        "frames": {"directory": "frames/scene", "count": frames[method]},
                        "evaluation_query": {
                            "success": method != "il",
                            "status": "success" if method != "il" else "no_free_candidate",
                            "planning_time": 0.2 if method == "rrt_connect" else 0.01,
                            "stage": "repair" if method == "il_hybrid" else None,
                        },
                    }
                ]
            },
        )
        directory = run_dir / "frames" / "scene"
        directory.mkdir(parents=True)
        for index in range(frames[method]):
            image = np.full((*sizes.get(method, (36, 64)), 3), 0.1)
            image[:, 8 * index : 8 * index + 8] = (0.2, 0.9, 0.4)
            mpl_image.imsave(directory / f"frame_{index:04d}.png", image)


def methods_asset(**changes: object) -> dict:
    clip = {
        "title": "Final test, scene 121005",
        "scene_seed": 121005,
        "frames_runs": {method: runs[0] for method, runs in METHOD_RUNS.items()},
    }
    values = {
        "clips": [clip],
        "panel_width": 64,
        "title_height": 12,
        "label_height": 25,
        "font_size": 8,
        "background": "#0b0f17",
        "text_color": "#e6e9ef",
        "clip_hold": 0.5,
        "max_megabytes": 5.0,
        "reduced_width": 96,
        "reduced_frames_per_second": 12,
        "dither_strength": 3.0,
        "palette_frames": 4,
        "palette_count_exponent": 0.5,
        "palette_outlier_colors": 16,
        "palette_refinements": 2,
    }
    return values | changes


def test_methods_play_side_by_side_with_their_names_and_outcomes(
    script: ModuleType, tmp_path: Path
) -> None:
    write_method_runs(tmp_path / "runs", {"rrt_connect": 6, "il": 1, "il_hybrid": 4})
    settings = from_dict(MethodsAnimationConfig, methods_asset())

    clips, shown, sources = script.read_methods(tmp_path / "runs", settings)

    ((_, panels),) = clips
    assert [panel.name for panel in panels] == [
        "RRT-Connect (baseline)",
        "MoveFree-IL (CVAE)",
        "MoveFree-IL-Hybrid (CVAE)",
    ]
    assert [panel.outcome for panel in panels] == [
        "planned in 200 ms",
        "no path (no free candidate) after 10.0 ms",
        "planned in 10.0 ms, repaired",
    ]
    assert shown[0]["panels"][2]["evaluation_run"] == "2026-01-01_0022_eval_hybrid"
    # Every frames run and every evaluation run once.
    assert len(sources) == 6
    pictures, ends = script.methods_pictures(clips, settings)
    # As long as the longest motion; a shorter one holds its last frame.
    assert len(pictures) == 6 and ends == [5]
    height, width = pictures[0].shape[:2]
    assert (width, height) == (3 * 64, 12 + 25 + 36)
    panel_top = 12 + 25
    assert np.array_equal(
        pictures[5][panel_top : panel_top + 36, 128:], pictures[3][panel_top : panel_top + 36, 128:]
    )
    assert not np.array_equal(pictures[5][panel_top:, :64], pictures[3][panel_top:, :64])


def test_animation_of_the_methods_is_a_gif_that_holds_the_end_of_a_clip(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_method_runs(tmp_path / "runs", {"rrt_connect": 6, "il": 1, "il_hybrid": 4})
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    # The video that an earlier config asked for.
    (assets_dir / "methods.mp4").write_bytes(b"video")

    assert script.main(with_assets(arguments, methods=methods_asset())) == 0

    with Image.open(assets_dir / "methods.gif") as gif:
        durations = []
        for index in range(gif.n_frames):
            gif.seek(index)
            durations.append(gif.info["duration"])
    # 50 ms a frame; the last one of the clip held for 0.5 s more. Frames that do not
    # change are merged by the writer, so only the total is fixed.
    assert sum(durations) == 6 * 50 + 500
    record = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    data = record["methods"]["data"]["gif"]
    assert record["methods"]["files"] == ["methods.gif"]
    assert (data["frames"], data["clip_hold_s"], data["frames_per_second"]) == (6, 0.5, 20)
    assert data["reduced"] is False
    assert (assets_dir / "methods.gif").stat().st_size == data["bytes"]
    assert not (assets_dir / "methods.mp4").exists()

    # Without the asset in the config the file leaves the assets.
    assert script.main(with_assets(arguments, methods=None)) == 0
    assert not (assets_dir / "methods.gif").exists()


def test_a_frames_run_of_another_method_makes_no_animation(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_method_runs(tmp_path / "runs", {"rrt_connect": 2, "il": 2, "il_hybrid": 2})
    clip = methods_asset()["clips"][0]
    clip["frames_runs"] = clip["frames_runs"] | {"il": METHOD_RUNS["il_hybrid"][0]}

    assert script.main(with_assets(arguments, methods=methods_asset(clips=[clip]))) == 1
    assert not (tmp_path / "assets" / "methods.gif").exists()


@pytest.mark.parametrize(
    "rates",
    [
        # One clip at two frame rates.
        {"il": 25},
        # A GIF shows a frame for at least a hundredth of a second.
        {"rrt_connect": 120, "il": 120, "il_hybrid": 120},
    ],
)
def test_frames_at_a_rate_that_a_gif_cannot_play_make_no_animation(
    script: ModuleType, arguments: list[str], tmp_path: Path, rates: dict[str, int]
) -> None:
    write_method_runs(tmp_path / "runs", {"rrt_connect": 2, "il": 2, "il_hybrid": 2}, rates=rates)

    assert script.main(with_assets(arguments, methods=methods_asset())) == 1
    assert not (tmp_path / "assets" / "methods.gif").exists()


def test_frames_of_another_size_make_no_animation(script: ModuleType, tmp_path: Path) -> None:
    write_method_runs(
        tmp_path / "runs", {"rrt_connect": 2, "il": 2, "il_hybrid": 2}, sizes={"il": (40, 64)}
    )
    settings = from_dict(MethodsAnimationConfig, methods_asset())
    clips, _, _ = script.read_methods(tmp_path / "runs", settings)

    with pytest.raises(script.AssetError, match="the first frame of the animation 64 x 36 px"):
        script.methods_pictures(clips, settings)


def test_animation_over_its_limit_also_when_reduced_leaves_the_assets_as_they_are(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_method_runs(tmp_path / "runs", {"rrt_connect": 2, "il": 2, "il_hybrid": 2})
    assert script.main(arguments) == 0
    assets_dir = tmp_path / "assets"
    before = {path.name: path.read_bytes() for path in assets_dir.iterdir()}

    assert script.main(with_assets(arguments, methods=methods_asset(max_megabytes=1e-4))) == 1

    assert {path.name: path.read_bytes() for path in assets_dir.iterdir()} == before


def test_survey_plots_and_motion_leave_the_assets_when_the_config_names_none(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_frames_run(tmp_path / "runs")
    assert script.main(with_motion(arguments)) == 0
    assets_dir = tmp_path / "assets"
    assert (assets_dir / "motion.gif").is_file()
    assert (assets_dir / "survey_passage_shares.png").is_file()

    assert script.main(with_assets(arguments, survey_plots=None, motion=None)) == 0

    assert sorted(path.name for path in assets_dir.iterdir()) == ["assets.json"]
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))
    assert recorded["assets"] == {}


QUALITY_RUN = "2026-01-01_0007_path_quality"


def quality_split(paired: float, duration: tuple[float, float]) -> dict:
    numbers = {
        "duration": {"median": duration[0], "p95": duration[1]},
        "tcp_length": {"median": 1.2, "p95": 2.2},
        "joint_length": {"median": 3.9, "p95": 5.9},
        "waypoints": {"median": 16.0, "p95": 16.0},
    }
    return {
        "pairings": 3 if paired else 0,
        "paired": paired,
        "methods": {
            "rrt_connect": numbers,
            # The hybrid differs, so that a swap of the methods shows.
            "il_hybrid": numbers | {"duration": {"median": duration[0] + 0.1, "p95": duration[1]}},
        }
        if paired
        else {},
    }


def test_figure_of_the_path_quality_is_drawn_from_its_analysis_run(
    script: ModuleType, arguments: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stages = {
        "check": quality_split(861.0, (1.7, 2.3)),
        "repair": quality_split(83.0, (2.6, 5.2)),
        "fallback": quality_split(0.0, (0.0, 0.0)),
    }
    write_config_run(
        tmp_path / "runs",
        QUALITY_RUN,
        {"script": "analyze_path_quality.py"},
        {"percentile": 95, "sets": {"final_test": {"mean": {"two_way_by_stage": stages}}}},
    )
    figure = {
        "run": QUALITY_RUN,
        "methods": {"rrt_connect": "#257de0", "il": "#f47230", "il_hybrid": "#00b894"},
        "sets": [{"table": "final_test", "title": "Final test"}],
        "styles": ["dark"],
    }
    assets_dir = tmp_path / "assets"
    drawn = []
    plot = script.plot_path_quality

    def record_plot(sets: list, colors: object, *, percentile: float) -> object:
        drawn.append((sets, percentile))
        return plot(sets, colors, percentile=percentile)

    monkeypatch.setattr(script, "plot_path_quality", record_plot)

    assert script.main(with_assets(arguments, path_quality=figure)) == 0

    # The rows of the stages that hold paired queries, each method with its own numbers.
    ((sets, percentile),) = drawn
    assert percentile == 95
    ((title, rows),) = sets
    assert title == "Final test"
    assert [(row.stage, row.queries) for row in rows] == [("check", 861.0), ("repair", 83.0)]
    assert rows[1].values["rrt_connect"]["duration"] == (2.6, 5.2)
    assert rows[1].values["il_hybrid"]["duration"] == pytest.approx((2.7, 5.2))
    assert rows[1].values["il_hybrid"]["tcp_length"] == (1.2, 2.2)
    assert not (assets_dir / "path_quality.png").exists()
    image = mpl_image.imread(assets_dir / "path_quality_dark.png")
    assert image.shape[1] == 1600
    assert image[0, 0, :3] == pytest.approx([0x0B / 255, 0x0F / 255, 0x17 / 255], abs=1e-3)
    record = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert record["path_quality"]["files"] == ["path_quality_dark.png"]
    assert record["path_quality"]["runs"][0]["run"] == QUALITY_RUN
    assert record["path_quality"]["data"]["sets"]["final_test"] == stages

    # A set that the run does not hold makes no asset and leaves the others as they are.
    missing = figure | {"sets": [{"table": "ood_place", "title": "OOD place"}]}
    assert script.main(with_assets(arguments, path_quality=missing)) == 1
    assert (assets_dir / "path_quality_dark.png").is_file()

    # A run of another script is refused.
    write_config_run(tmp_path / "runs", "2026-01-01_0008_other", {"script": "train.py"}, {})
    other = figure | {"run": "2026-01-01_0008_other"}
    assert script.main(with_assets(arguments, path_quality=other)) == 1

    # The figure that the config no longer asks for leaves the assets.
    assert script.main(with_assets(arguments, path_quality=None)) == 0
    assert not list(assets_dir.glob("path_quality*"))


IMAGES_RUN = "2026-01-01_0005_how_it_works"


def test_four_panel_images_are_copied_from_their_run_byte_for_byte(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    runs_dir = tmp_path / "runs"
    shown = {
        "how_it_works_sides": {"file": "how_it_works_sides.png", "scene_seed": 121006, "level": 0},
        "how_it_works_over": {"file": "how_it_works_over.jpg", "scene_seed": 121580, "level": 3},
    }
    run_dir = write_config_run(
        runs_dir, IMAGES_RUN, {"script": "render_how_it_works.py"}, {"images": shown}
    )
    Image.new("RGB", (8, 6), (10, 20, 30)).save(run_dir / "how_it_works_sides.png")
    Image.new("RGB", (8, 6), (30, 20, 10)).save(run_dir / "how_it_works_over.jpg")
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    # The image of an earlier version, as a PNG where the run now has a JPEG.
    (assets_dir / "how_it_works_over.png").write_bytes(b"earlier")

    asked = {"run": IMAGES_RUN, "images": ["how_it_works_sides", "how_it_works_over"]}
    assert script.main(with_assets(arguments, how_it_works=asked)) == 0

    for name in ("how_it_works_sides.png", "how_it_works_over.jpg"):
        assert (assets_dir / name).read_bytes() == (run_dir / name).read_bytes()
    assert not (assets_dir / "how_it_works_over.png").exists()
    recorded = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    assert recorded["how_it_works"] == {
        "files": ["how_it_works_sides.png", "how_it_works_over.jpg"],
        "runs": [{"run": IMAGES_RUN, "git_commit": FRAMES_COMMIT, "work_tree_modified": False}],
        "data": shown,
    }

    # Only the images that the config asks for are kept.
    one = {"run": IMAGES_RUN, "images": ["how_it_works_sides"]}
    assert script.main(with_assets(arguments, how_it_works=one)) == 0
    assert sorted(file.name for file in assets_dir.glob("how_it_works_*")) == [
        "how_it_works_sides.png"
    ]
    assert script.main(with_assets(arguments, how_it_works=None)) == 0
    assert not list(assets_dir.glob("how_it_works_*"))


@pytest.mark.parametrize(
    ("images", "message"),
    [
        ({}, "did not make the image how_it_works_sides"),
        ({"how_it_works_sides": {"file": "../how_it_works_sides.png"}}, "did not make the image"),
        ({"how_it_works_sides": {"file": "other.png"}}, "not a file of the image"),
        ({"how_it_works_sides": {"file": "how_it_works_sides.gif"}}, "not a file of the image"),
        ({"how_it_works_sides": {"file": "how_it_works_sides.png"}}, "has no how_it_works_sides"),
    ],
)
def test_image_that_the_run_did_not_make_makes_no_assets(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    images: dict,
    message: str,
) -> None:
    write_config_run(
        tmp_path / "runs", IMAGES_RUN, {"script": "render_how_it_works.py"}, {"images": images}
    )
    asked = {"run": IMAGES_RUN, "images": ["how_it_works_sides"]}

    assert script.main(with_assets(arguments, how_it_works=asked)) == 1
    assert message in caplog.text
    assert not list((tmp_path / "assets").glob("how_it_works_*"))


def test_image_that_is_a_link_out_of_its_run_makes_no_assets(
    script: ModuleType, arguments: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    outside = tmp_path / "elsewhere.png"
    Image.new("RGB", (8, 6)).save(outside)
    images = {"how_it_works_sides": {"file": "how_it_works_sides.png"}}
    run_dir = write_config_run(
        tmp_path / "runs", IMAGES_RUN, {"script": "render_how_it_works.py"}, {"images": images}
    )
    (run_dir / "how_it_works_sides.png").symlink_to(outside)
    asked = {"run": IMAGES_RUN, "images": ["how_it_works_sides"]}

    assert script.main(with_assets(arguments, how_it_works=asked)) == 1
    assert "has no how_it_works_sides.png" in caplog.text


def moving_bar(count: int, rows: int = 90, columns: int = 160) -> list[np.ndarray]:
    """Pictures of a dark gradient with a bright bar that moves and leaves its place."""
    grid_rows, grid_columns = np.mgrid[0:rows, 0:columns]
    base = 20 + 0.8 * grid_rows + 0.3 * grid_columns
    pictures = []
    for index in range(count):
        image = np.stack([base, base + 5, base + 12], axis=2)
        image[30:50, 12 * index : 12 * index + 20] = (230, 120, 40)
        pictures.append(np.clip(image, 0, 255).astype(np.uint8))
    return pictures


HERO_RUN = "2026-01-01_0040_hero"


def hero_settings(**changes: object) -> HeroAssetConfig:
    values = {
        "run": HERO_RUN,
        "max_megabytes": 5.0,
        "reduced_width": 80,
        "reduced_frames_per_second": 12,
        "dither_strength": 3.0,
        "palette_frames": 10,
        "palette_count_exponent": 0.5,
        "palette_outlier_colors": 16,
        "palette_refinements": 2,
    }
    return HeroAssetConfig(**(values | changes))


def test_frames_store_only_what_changed_and_show_exactly_the_dithered_pictures(
    script: ModuleType, tmp_path: Path
) -> None:
    pictures = moving_bar(5)
    settings = hero_settings()

    data = script.write_gif(pictures, [50] * 5, tmp_path / "bar.gif", settings)

    # What the encoder means to show: the nearest entry of the palette of at most 255
    # colours to every dithered pixel. The frames as a viewer shows them, the bar's old
    # place included.
    palette = script.motion_palette(pictures, settings, colors=255)
    offsets = settings.dither_strength * script.dither_pattern(90, 160)
    shown = frames_of(tmp_path / "bar.gif")
    assert len(shown) == 5 and data["stored_frames"] == 5
    for picture, frame in zip(pictures, shown, strict=True):
        dithered = np.clip(np.rint(picture + offsets), 0, 255).astype(np.uint8)
        expected = palette[script.nearest_palette_indices(dithered, palette)]
        assert np.array_equal(frame, expected)
    with Image.open(tmp_path / "bar.gif") as gif:
        # The free entry after the colours of the frames is transparent, and a frame
        # is drawn over the one before.
        assert gif.info["transparency"] == len(palette) == data["palette_colors"]
        gif.seek(1)
        assert gif.disposal_method == 1
    # Most of the picture stands still: a frame after the first costs far less.
    one = script.write_gif(pictures[:1], [50], tmp_path / "one.gif", settings)
    assert one["frames"] == 1
    assert (tmp_path / "bar.gif").stat().st_size < 2 * (tmp_path / "one.gif").stat().st_size


def test_frames_and_their_times_must_match_in_number(script: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        script.write_gif(moving_bar(3), [50, 50], tmp_path / "bar.gif", hero_settings())


def test_merged_frames_longer_than_a_gif_can_hold_are_refused(
    script: ModuleType, tmp_path: Path
) -> None:
    picture = moving_bar(1)[0]

    with pytest.raises(ValueError, match="a GIF holds at most"):
        script.write_gif([picture, picture], [655_350, 10], tmp_path / "rest.gif", hero_settings())


@pytest.mark.parametrize(
    ("count", "rate", "times"),
    [
        (4, 20, [50, 50, 50, 50]),
        # Whole hundredths that keep real time: 8 and 9 in turn, 12 frames a second.
        (12, 12, [80, 90, 80, 80, 90, 80, 80, 90, 80, 80, 90, 80]),
        (3, 30, [30, 40, 30]),
        (2, 50, [20, 20]),
    ],
)
def test_frames_at_a_rate_are_shown_in_real_time(
    script: ModuleType, count: int, rate: int, times: list[int]
) -> None:
    assert script.frame_durations(count, rate) == times


# Above 50 per second some frames would last one hundredth, which browsers show for ten.
@pytest.mark.parametrize(("count", "rate"), [(0, 20), (3, 0), (3, 51), (3, 101)])
def test_frame_rate_that_a_gif_cannot_play_is_refused(
    script: ModuleType, count: int, rate: int
) -> None:
    with pytest.raises(ValueError):
        script.frame_durations(count, rate)


def test_resampled_animation_keeps_its_length_its_holds_and_its_pictures(
    script: ModuleType,
) -> None:
    pictures = moving_bar(6)
    # 20 frames per second; the last frame held for half a second more.
    durations = [50, 50, 50, 50, 50, 550]

    shown, times = script.resample(pictures, durations, 12)

    # Frames start at 0, 80, 170 and 250 ms and show the picture shown then; the rest
    # of the pass is the held last picture.
    indices = [next(i for i, p in enumerate(pictures) if p is picture) for picture in shown]
    assert indices == [0, 1, 3, 5]
    assert times == [80, 90, 80, 550]
    assert sum(times) == sum(durations)


@pytest.mark.parametrize(
    ("durations", "rate"),
    [([50, 50], 12), ([50, 50, 55], 12), ([50, 50, 0], 12), ([50, 50, 50], 0)],
)
def test_resampling_refuses_times_it_cannot_keep(
    script: ModuleType, durations: list[int], rate: int
) -> None:
    with pytest.raises(ValueError):
        script.resample(moving_bar(3), durations, rate)


def test_animation_over_its_limit_is_made_again_smaller_and_slower(
    script: ModuleType, tmp_path: Path
) -> None:
    pictures = moving_bar(8)
    durations = [50] * 7 + [550]
    full = script.write_budgeted_gif(
        pictures, durations, 20, tmp_path / "a.gif", hero_settings(), "a"
    )
    assert full["reduced"] is False and full["width"] == 160 and full["frames_per_second"] == 20
    limit = (full["bytes"] - 1) / 1e6

    small = script.write_budgeted_gif(
        pictures, durations, 20, tmp_path / "b.gif", hero_settings(max_megabytes=limit), "b"
    )

    assert small["reduced"] is True and small["full_size_bytes"] == full["bytes"]
    assert (small["width"], small["height"], small["frames_per_second"]) == (80, 45, 12)
    assert small["bytes"] == (tmp_path / "b.gif").stat().st_size < full["bytes"]
    assert small["duration_s"] == pytest.approx(0.9)
    # The file holds the frames of the lower rate: at 0, 80, 170, 250, 330 and 420 ms,
    # the last one held to the end of the pass.
    with Image.open(tmp_path / "b.gif") as gif:
        times = []
        for index in range(gif.n_frames):
            gif.seek(index)
            times.append(gif.info["duration"])
    assert times == [80, 90, 80, 80, 90, 480] and small["frames"] == 6
    with pytest.raises(script.AssetError, match="is not smaller"):
        script.write_budgeted_gif(
            pictures,
            durations,
            20,
            tmp_path / "d.gif",
            hero_settings(max_megabytes=limit, reduced_width=160),
            "d",
        )
    with pytest.raises(script.AssetError, match="the hero animation would have"):
        script.write_budgeted_gif(
            pictures,
            durations,
            20,
            tmp_path / "c.gif",
            hero_settings(max_megabytes=1e-6),
            "the hero animation",
        )


HERO_PANEL = {
    "set": "final_test",
    "scene_seed": 121006,
    "stage": "check",
    "passage": "left",
    "planning_time": 0.012,
    "duration": 1.45,
    "azimuth": -1.75,
    "elevation": -0.52,
    "hidden": 0.0,
    "views": [[-1.75, -0.52, 0.0, 0.0, 0.0]],
}


def write_hero_run(runs_dir: Path, count: int = 5, rate: int = 20) -> Path:
    """A hand-made run of render_hero.py with ``count`` frames of a moving bar."""
    run_dir = write_config_run(
        runs_dir,
        HERO_RUN,
        {"script": "render_hero.py"},
        {"frames": count, "frames_per_second": rate, "panels": [HERO_PANEL]},
    )
    (run_dir / "frames").mkdir()
    for index, picture in enumerate(moving_bar(count)):
        Image.fromarray(picture).save(run_dir / "frames" / f"frame_{index:04d}.png")
    return run_dir


def hero_asset(**changes: object) -> dict:
    return dataclasses.asdict(hero_settings(**changes))


def test_hero_animation_is_a_gif_of_its_frames_with_its_panels_recorded(
    script: ModuleType, arguments: list[str], tmp_path: Path
) -> None:
    write_hero_run(tmp_path / "runs")

    assert script.main(with_assets(arguments, hero=hero_asset())) == 0

    assets_dir = tmp_path / "assets"
    record = json.loads((assets_dir / "assets.json").read_text(encoding="utf-8"))["assets"]
    hero = record["hero"]
    assert hero["files"] == ["hero.gif"]
    assert hero["runs"] == [
        {"run": HERO_RUN, "git_commit": FRAMES_COMMIT, "work_tree_modified": False}
    ]
    # The panels as the run recorded them, without the scores of the views it tried.
    (panel,) = hero["data"]["panels"]
    assert panel == {key: HERO_PANEL[key] for key in script.HERO_PANEL_KEYS}
    gif = hero["data"]["gif"]
    assert (gif["frames"], gif["frames_per_second"], gif["reduced"]) == (5, 20, False)
    assert gif["duration_s"] == pytest.approx(0.25)
    assert (assets_dir / "hero.gif").stat().st_size == gif["bytes"]
    assert len(frames_of(assets_dir / "hero.gif")) == 5

    assert script.main(with_assets(arguments, hero=None)) == 0
    assert not (assets_dir / "hero.gif").exists()


def _write_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.mark.parametrize(
    "spoil",
    [
        lambda run: (run / "frames" / "frame_0003.png").unlink(),
        lambda run: shutil.copyfile(
            run / "frames" / "frame_0000.png", run / "frames" / "frame_0005.png"
        ),
        lambda run: Image.new("RGB", (160, 80)).save(run / "frames" / "frame_0002.png"),
        lambda run: (run / "config.yaml").write_text("script: replay.py\n", encoding="utf-8"),
        lambda run: _write_metrics(
            run, {"frames": 5, "frames_per_second": 20, "panels": [{"set": "x"}]}
        ),
        lambda run: _write_metrics(run, {"frames": 5, "frames_per_second": 20, "panels": []}),
        lambda run: _write_metrics(
            run, {"frames": 5, "frames_per_second": 120, "panels": [HERO_PANEL]}
        ),
        lambda run: _write_metrics(
            run, {"frames": 5, "frames_per_second": 20.5, "panels": [HERO_PANEL]}
        ),
    ],
    ids=[
        "missing frame",
        "extra frame",
        "frame size",
        "other script",
        "panel keys",
        "no panel",
        "frame rate",
        "rate not whole",
    ],
)
def test_hero_run_that_does_not_fit_leaves_the_assets_as_they_are(
    script: ModuleType,
    arguments: list[str],
    tmp_path: Path,
    spoil: Callable[[Path], object],
) -> None:
    run_dir = write_hero_run(tmp_path / "runs")
    assert script.main(arguments) == 0
    assets_dir = tmp_path / "assets"
    before = {path.name: path.read_bytes() for path in assets_dir.iterdir()}
    spoil(run_dir)

    assert script.main(with_assets(arguments, hero=hero_asset())) == 1

    assert {path.name: path.read_bytes() for path in assets_dir.iterdir()} == before
