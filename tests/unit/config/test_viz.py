"""Tests of the visualization config schemas and of the shipped visualization configs."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from movefree.config import (
    CURVE_COLUMNS,
    ConfigError,
    MethodsAnimationConfig,
    MseProblemFigureConfig,
    PlaybackConfig,
    ReadmeAssetsConfig,
    RenderConfig,
    ResultFiguresAssetConfig,
    ResultsFiguresConfig,
    TrainingCurvesConfig,
    from_dict,
    hex_to_rgb,
    load_config,
    to_data,
)


def with_value(data: dict, path: tuple[str, ...], value: object) -> dict:
    data = copy.deepcopy(data)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_render_config_is_loaded(render_config_data: Callable[[], dict]) -> None:
    config = from_dict(RenderConfig, render_config_data())

    assert (config.image.width, config.image.height) == (160, 120)
    assert config.camera.lookat == (0.0, 0.0, 0.35)
    assert config.camera.auto_frame is False
    assert config.lighting.key_position == (0.6, -0.6, 3.2)
    assert config.palette.passages.over == "#00a888"
    assert config.plots.passages.over == "#00b894"
    assert config.floor.tile_size == 0.5
    assert config.overlay.color_path_by_class is False
    assert config.playback.frames_per_second == 10
    assert from_dict(RenderConfig, to_data(config)) == config


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("image", "width"), 0, "width must be positive"),
        (("image", "antialiasing_samples"), -1, "antialiasing_samples must not be negative"),
        (("image", "shadow_map_size"), 0, "shadow_map_size must be positive"),
        (("image", "supersampling"), 0, "supersampling must be positive"),
        (("lighting", "shadow_cone"), 0.0, "shadow_cone must lie within (0, 1]"),
        (("lighting", "shadow_cone"), 1.2, "shadow_cone must lie within (0, 1]"),
        (("palette", "obstacle_edge"), "pink", "obstacle_edge: expected a colour"),
        (("floor", "view_distance"), 0.0, "view_distance must be positive"),
        (("overlay", "obstacle_edge_radius"), 0.0, "obstacle_edge_radius must be positive"),
        (("camera", "distance"), 0.0, "distance must be positive"),
        (("camera", "azimuth"), 4.0, "azimuth must lie within [-pi, pi]"),
        (("camera", "elevation"), -2.0, "elevation must lie within [-pi/2, pi/2]"),
        (("camera", "field_of_view"), 0.0, "field_of_view must lie within (0, pi)"),
        (("camera", "lookat"), [0.0, 0.0], "expected a sequence of 3 item(s)"),
        (("lighting", "ambient"), 1.5, "ambient must lie within [0, 1]"),
        (("lighting", "key_target"), [0.0, 0.0, 3.2], "key_target must lie below key_position"),
        (("lighting", "key_cutoff"), 0.0, "key_cutoff must lie within (0, pi/2]"),
        (("lighting", "key_cutoff"), 1.6, "key_cutoff must lie within (0, pi/2]"),
        (("lighting", "key_exponent"), -1.0, "key_exponent must not be negative"),
        (("camera", "margin"), 0.9, "margin must be at least 1"),
        (("camera", "auto_frame"), 1, "expected bool, got int"),
        (("palette", "background"), "white", "background: expected a colour of the form #rrggbb"),
        (("palette", "obstacle"), "#12345", "obstacle: expected a colour of the form #rrggbb"),
        (("palette", "ghost_opacity"), 1.2, "ghost_opacity must lie within [0, 1]"),
        (("palette", "direct_path"), "yellow", "direct_path: expected a colour"),
        (("palette", "direct_ghost_opacity"), -0.1, "direct_ghost_opacity must lie within"),
        (("palette", "direct_obstacle_opacity"), 1.1, "direct_obstacle_opacity must lie within"),
        (("overlay", "direct_path_radius"), 0.0, "direct_path_radius must be positive"),
        (("overlay", "direct_path_dash"), -0.01, "direct_path_dash must be positive"),
        (("palette", "path"), "green", "path: expected a colour of the form #rrggbb"),
        (("palette", "floor_alternate"), "#55", "floor_alternate: expected a colour"),
        (("floor", "tile_size"), 0.0, "tile_size must be positive"),
        (("floor", "haze"), -0.1, "haze must lie within [0, 1]"),
        (("plots", "neutral"), "grey", "neutral: expected a colour of the form #rrggbb"),
        (("plots", "passages", "left"), "#12", "left: expected a colour"),
        (("palette", "passages", "under"), "#gg0000", "under: expected a colour"),
        (("palette", "passages", "around"), "#000000", "unknown key"),
        (("overlay", "path_radius"), 0.0, "path_radius must be positive"),
        (("overlay", "emission"), 1.5, "emission must lie within [0, 1]"),
        (("overlay", "start_ring_radius"), 0.0, "start_ring_radius must be positive"),
        (("overlay", "arrow_length"), -0.1, "arrow_length must be positive"),
        (("overlay", "color_path_by_class"), "no", "expected bool, got str"),
        (("playback", "joint_speed"), 0.0, "joint_speed must be positive"),
        (("playback", "frames_per_second"), 0, "frames_per_second must be positive"),
        (("playback", "frames_per_second"), 30.0, "expected int, got float"),
        (("playback", "hold_time"), -0.1, "hold_time must be finite and not negative"),
    ],
)
def test_invalid_render_values_are_rejected(
    render_config_data: Callable[[], dict], path: tuple[str, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError) as error:
        from_dict(RenderConfig, with_value(render_config_data(), path, value))

    assert message in str(error.value)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hold_time": math.inf}, "hold_time must be finite and not negative"),
        ({"hold_time": math.nan}, "hold_time must be finite and not negative"),
        ({"joint_speed": math.inf}, "joint_speed must be finite"),
    ],
)
def test_playback_values_that_are_not_finite_are_rejected(changes: dict, message: str) -> None:
    # The loader refuses such numbers in a file; a config built in code is checked too.
    valid = {"joint_speed": 1.0, "frames_per_second": 30, "hold_time": 0.5}

    with pytest.raises(ValueError, match=message):
        PlaybackConfig(**(valid | changes))


def test_hex_colours_become_channels_between_zero_and_one() -> None:
    assert hex_to_rgb("#000000") == (0.0, 0.0, 0.0)
    assert hex_to_rgb("#ffFF00") == (1.0, 1.0, 0.0)
    assert hex_to_rgb("#336699") == pytest.approx((0.2, 0.4, 0.6))


@pytest.mark.parametrize("color", ["336699", "#369", "#3366999", "#33669g", ""])
def test_malformed_colours_are_rejected(color: str) -> None:
    with pytest.raises(ValueError, match="expected a colour of the form #rrggbb"):
        hex_to_rgb(color)


def test_readme_assets_config_names_run_folders(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "readme_assets.yaml", ReadmeAssetsConfig)

    assert config.survey_plots.train_run.endswith("_survey_train")
    assert config.survey_plots.ood_run.endswith("_survey_ood")
    # The animation and the figure of the direct motion show the same scene.
    assert config.motion.scene_seed == config.direct_path.scene_seed


@pytest.mark.parametrize(
    "run", ["survey_train", "runs/2026-11-30_2030_survey_train", "2026-11-30_survey", ""]
)
def test_run_that_is_not_a_run_folder_name_is_rejected(run: str) -> None:
    data = {
        "survey_plots": {"train_run": run, "ood_run": "2026-11-30_2031_survey_ood"},
        "motion": None,
        "direct_path": None,
    }

    with pytest.raises(ConfigError, match="train_run must be the name of a run folder"):
        from_dict(ReadmeAssetsConfig, data)


def motion_gif(**changes: object) -> dict:
    surveys = {"train_run": "2026-11-30_2030_survey_train", "ood_run": "2026-11-30_2031_survey_ood"}
    motion = {
        "frames_run": "2026-12-01_1500_readme_motion",
        "scene_seed": 8,
        "width": 800,
        "frame_step": 1,
        "final_hold": 1.0,
        "max_megabytes": 5.0,
        "dither_strength": 3.0,
        "palette_frames": 10,
        "palette_count_exponent": 0.5,
        "palette_outlier_colors": 64,
        "palette_refinements": 10,
    }
    return {"survey_plots": surveys, "motion": motion | changes, "direct_path": None}


def test_direct_path_figure_of_the_readme_names_a_run_and_a_scene() -> None:
    data = motion_gif() | {
        "direct_path": {"run": "2026-12-01_1728_direct_path_train", "scene_seed": 8}
    }

    config = from_dict(ReadmeAssetsConfig, data)

    assert config.direct_path.run == "2026-12-01_1728_direct_path_train"
    assert config.direct_path.scene_seed == 8
    for figure, message in (
        ({"run": "direct_path", "scene_seed": 8}, "run must be the name of a run folder"),
        (
            {"run": "2026-12-01_1728_direct_path_train", "scene_seed": -1},
            "scene_seed must not be negative",
        ),
    ):
        with pytest.raises(ConfigError, match=message):
            from_dict(ReadmeAssetsConfig, motion_gif() | {"direct_path": figure})


def test_motion_of_the_readme_names_a_run_a_scene_and_the_size_of_the_animation() -> None:
    config = from_dict(ReadmeAssetsConfig, motion_gif())

    assert config.motion.frames_run == "2026-12-01_1500_readme_motion"
    assert (config.motion.scene_seed, config.motion.width, config.motion.frame_step) == (8, 800, 1)
    assert (config.motion.final_hold, config.motion.max_megabytes) == (1.0, 5.0)
    assert (config.motion.dither_strength, config.motion.palette_frames) == (3.0, 10)
    assert config.motion.palette_count_exponent == 0.5
    assert config.motion.palette_outlier_colors == 64
    assert config.motion.palette_refinements == 10


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"frames_run": "readme_motion"}, "frames_run must be the name of a run folder"),
        ({"scene_seed": -1}, "scene_seed must not be negative"),
        ({"width": 0}, "width and frame_step must be at least 1"),
        ({"frame_step": 0}, "width and frame_step must be at least 1"),
        ({"final_hold": -0.5}, "final_hold must be finite and not negative"),
        ({"max_megabytes": 0.0}, "max_megabytes must be positive and finite"),
        ({"dither_strength": -1.0}, "dither_strength must lie within"),
        ({"dither_strength": 300.0}, "dither_strength must lie within"),
        ({"palette_frames": 0}, "palette_frames must be at least 1"),
        ({"palette_count_exponent": 1.5}, "palette_count_exponent must lie within"),
        ({"palette_outlier_colors": 256}, "palette_outlier_colors must lie within"),
        ({"palette_refinements": -1}, "palette_refinements must not be negative"),
    ],
)
def test_invalid_motion_of_the_readme_is_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ReadmeAssetsConfig, motion_gif(**changes))


def test_shipped_render_config_is_valid(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "render.yaml", RenderConfig)

    palette = config.palette
    for passages in (palette.passages, config.plots.passages):
        colours = {passages.left, passages.right, passages.over, passages.under}
        assert len(colours) == 4
    # By default a path has one colour, the box hides what is behind it, and the ghost is
    # see-through.
    assert config.overlay.color_path_by_class is False
    assert palette.obstacle_opacity == 1.0
    assert palette.ghost_opacity < 0.5
    # The scene is dark, and the path is clearly lighter than the box: by the relative
    # luminance of the two colours.
    assert luminance(palette.background) < 0.02
    assert luminance(palette.path) > 2.0 * luminance(palette.obstacle)
    # The markers are in the green of the path, not white: green is their strongest
    # channel by far, and they are deeper than the path.
    red, green, blue = hex_to_rgb(palette.waypoint)
    assert green > 1.3 * max(red, blue)
    assert luminance(palette.waypoint) < luminance(palette.path)
    # The edges of the box are a lighter tint of the box.
    assert luminance(palette.obstacle_edge) > luminance(palette.obstacle)


def luminance(color: str) -> float:
    """Relative luminance of a colour (sRGB, as in the contrast formula of WCAG)."""
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in hex_to_rgb(color)
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def mse_problem(**changes: object) -> dict:
    return {
        "render": "viz/render.yaml",
        "expert_classes": ["left", "right"],
        "obstacle_opacity": 0.45,
        "collision_ghost_opacity": 0.5,
    } | changes


def test_shipped_figure_of_the_mse_problem_chooses_its_scene_by_left_and_right(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"

    config = load_config(configs / "viz" / "mse_problem.yaml", MseProblemFigureConfig)

    # The rule of the owner: a scene in which the expert passes the box on both sides.
    assert config.expert_classes == ("left", "right")
    assert (configs / config.render).is_file()
    # The box is see-through, so the path inside it is seen.
    assert 0.0 < config.obstacle_opacity < 1.0
    assert from_dict(MseProblemFigureConfig, to_data(config)) == config


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"expert_classes": ["left"]}, "at least 2 different classes"),
        ({"expert_classes": ["left", "left"]}, "at least 2 different classes"),
        ({"expert_classes": ["left", "middle"]}, "of left, right, over, under, got"),
        ({"obstacle_opacity": 1.5}, "obstacle_opacity must lie within"),
        ({"collision_ghost_opacity": -0.1}, "collision_ghost_opacity must lie within"),
    ],
)
def test_invalid_figure_of_the_mse_problem_is_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(MseProblemFigureConfig, mse_problem(**changes))


def test_shipped_results_figures_use_the_validated_colours(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "results.yaml", ResultsFiguresConfig)

    # The colours that passed the checks of the dataviz skill (configs/viz/results.yaml).
    assert (config.methods.rrt_connect, config.methods.il, config.methods.il_hybrid) == (
        "#257de0",
        "#f47230",
        "#00b894",
    )
    assert (config.stages.check, config.stages.repair, config.stages.fallback) == (
        "#36c4a0",
        "#008f73",
        "#005446",
    )
    assert [result.table for result in config.sets][0] == "final_test"
    assert [step.key for step in config.steps][-1] == "postprocessing"
    assert {curve.column for curve in config.curves} == set(CURVE_COLUMNS)


RESULTS = {
    "methods": {"rrt_connect": "#257de0", "il": "#f47230", "il_hybrid": "#00b894"},
    "stages": {"check": "#36c4a0", "repair": "#008f73", "fallback": "#005446"},
    "sets": [{"table": "final_test", "title": "final test"}],
    "time_table": "final_test",
    "steps": [{"key": "search", "label": "search"}],
    "stage_table": "final_test",
}
CURVE = {
    "name": "candidates",
    "title": "N",
    "tables": ["final_test"],
    "column": "candidates",
    "label": "N",
}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"methods": RESULTS["methods"] | {"il": "orange"}}, "il"),
        ({"sets": []}, "at least one set"),
        ({"stages": RESULTS["stages"] | {"repair": "#00785"}}, "repair"),
        ({"time_table": ""}, "time_table must name"),
        ({"sets": RESULTS["sets"] * 2}, "sets must name"),
        ({"curves": [CURVE | {"tables": ["final_test", "final_test"]}]}, "none twice"),
        ({"steps": [{"key": "a", "label": "a"}, {"key": "a", "label": "b"}]}, "none twice"),
        ({"curves": [CURVE | {"column": "planner_seed"}]}, "expected one of"),
        ({"curves": [CURVE | {"tables": []}]}, "at least one table"),
        ({"curves": [CURVE | {"scale": 0.0}]}, "scale must be positive"),
        ({"curves": [CURVE | {"name": "Candidates N"}]}, "must be a name"),
        ({"curves": [CURVE, CURVE]}, "one name"),
    ],
)
def test_invalid_results_figures_are_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ResultsFiguresConfig, RESULTS | changes)


RUN = "2026-01-01_0000_frames"


def methods_animation(**changes: object) -> dict:
    clip = {
        "title": "Final test, scene 5",
        "scene_seed": 5,
        "frames_runs": {"rrt_connect": RUN, "il": RUN, "il_hybrid": RUN},
    }
    values = {
        "clips": [clip],
        "panel_width": 480,
        "title_height": 30,
        "label_height": 46,
        "font_size": 16,
        "background": "#0b0f17",
        "text_color": "#e6e9ef",
        "clip_hold": 1.0,
        "max_megabytes": 8.0,
        "video_crf": 20,
        "dither_strength": 3.0,
        "palette_frames": 10,
        "palette_count_exponent": 0.5,
        "palette_outlier_colors": 64,
        "palette_refinements": 10,
    }
    return values | changes


def test_animation_of_the_methods_is_read_from_its_config() -> None:
    config = from_dict(MethodsAnimationConfig, methods_animation())

    (clip,) = config.clips
    assert clip.scene_seed == 5 and clip.frames_runs.il_hybrid == RUN
    assert config.panel_width == 480 and config.video_crf == 20


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"clips": []}, "at least one clip"),
        ({"panel_width": 481}, "even"),
        ({"font_size": 0}, "at least 1"),
        ({"background": "black"}, "background"),
        ({"clip_hold": -1.0}, "clip_hold"),
        ({"video_crf": 52}, "video_crf"),
        ({"max_megabytes": 0.0}, "max_megabytes"),
        ({"palette_outlier_colors": 256}, "palette_outlier_colors"),
        (
            {
                "clips": [
                    {
                        "title": " ",
                        "scene_seed": 5,
                        "frames_runs": {"rrt_connect": RUN, "il": RUN, "il_hybrid": RUN},
                    }
                ]
            },
            "title",
        ),
        (
            {
                "clips": [
                    {
                        "title": "t",
                        "scene_seed": 5,
                        "frames_runs": {"rrt_connect": "frames", "il": RUN, "il_hybrid": RUN},
                    }
                ]
            },
            "run folder",
        ),
    ],
)
def test_animation_of_the_methods_refuses_values_it_cannot_play(
    changes: dict, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(MethodsAnimationConfig, methods_animation(**changes))


def test_figures_of_the_results_and_of_the_training_name_their_runs() -> None:
    results = ResultFiguresAssetConfig(run=RUN, figures=("success", "candidates"))
    assert results.figures == ("success", "candidates")
    training = TrainingCurvesConfig(
        cvae_run=RUN, mse_run=RUN, cvae_color="#f47230", mse_color="#8a63d2"
    )
    assert training.mse_color == "#8a63d2"
    for bad in ((), ("success", "success"), ("Success",)):
        with pytest.raises(ValueError, match="figure"):
            ResultFiguresAssetConfig(run=RUN, figures=bad)
    with pytest.raises(ValueError, match="run folder"):
        ResultFiguresAssetConfig(run="figures", figures=("success",))
    with pytest.raises(ValueError, match="mse_color"):
        TrainingCurvesConfig(cvae_run=RUN, mse_run=RUN, cvae_color="#f47230", mse_color="purple")
