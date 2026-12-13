"""Tests of the visualization config schemas and of the shipped visualization configs."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from movefree.config import (
    CURVE_COLUMNS,
    AnimationAssetConfig,
    ConfigError,
    DiagramAssetConfig,
    DiagramConfig,
    FourPanelImage,
    FourPanelLook,
    HeroConfig,
    HowItWorksAssetConfig,
    HowItWorksConfig,
    MethodsRenderConfig,
    PathQualityConfig,
    PathQualityFigureConfig,
    PlaybackConfig,
    ReadmeAssetsConfig,
    RenderConfig,
    ResultFiguresAssetConfig,
    ResultsFiguresConfig,
    SceneRuleLevel,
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

    # The survey plots and the motion show scenes of an earlier design.
    assert config.survey_plots is None
    assert config.motion is None
    assert config.results.run.endswith("_figures")
    assert config.training.styles == ("light", "dark")


@pytest.mark.parametrize(
    "run", ["survey_train", "runs/2026-11-30_2030_survey_train", "2026-11-30_survey", ""]
)
def test_run_that_is_not_a_run_folder_name_is_rejected(run: str) -> None:
    data = {
        "survey_plots": {"train_run": run, "ood_run": "2026-11-30_2031_survey_ood"},
        "motion": None,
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
    return {"survey_plots": surveys, "motion": motion | changes}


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
    # The note names the level of the intervals of the final report.
    report = yaml.safe_load(
        (repo_root / "configs" / "report" / "final.yaml").read_text(encoding="utf-8")
    )
    level = 100.0 * report["criteria"]["confidence_level"]
    assert f"Wilson {level:g}" in config.success_note


RESULTS = {
    "methods": {"rrt_connect": "#257de0", "il": "#f47230", "il_hybrid": "#00b894"},
    "stages": {"check": "#36c4a0", "repair": "#008f73", "fallback": "#005446"},
    "dark_stages": {"check": "#00866b", "repair": "#2fb896", "fallback": "#a3ead4"},
    "styles": ["light", "dark"],
    "sets": [{"table": "final_test", "title": "final test"}],
    "success_note": "p: planner seed",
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
        ({"success_note": " "}, "success_note"),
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
        ({"dark_stages": RESULTS["dark_stages"] | {"fallback": "mint"}}, "fallback"),
        ({"styles": []}, "at least one"),
        ({"styles": ["dark", "dark"]}, "none twice"),
        ({"styles": ["light", "sepia"]}, "among"),
    ],
)
def test_invalid_results_figures_are_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ResultsFiguresConfig, RESULTS | changes)


RUN = "2026-01-01_0000_frames"


def methods_data(repo_root: Path) -> dict:
    """The shipped config of the animation of the methods as plain data."""
    return to_data(
        load_config(repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig)
    )


def test_animation_of_the_methods_shows_the_example_scenes_of_the_final_runs_of_seed_0(
    repo_root: Path,
) -> None:
    config = load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )

    runs = {entry.table: to_data(entry.runs) for entry in config.sets}
    assert runs == {
        "final_test": {
            "rrt_connect": "2026-12-08_1220_final_test_rrt_connect_p0",
            "il": "2026-12-08_1250_final_test_il_n16_s0",
            "il_hybrid": "2026-12-08_1306_final_test_il_hybrid_n16_b0p05_s0",
        },
        "ood_size_yaw": {
            "rrt_connect": "2026-12-10_2244_final_ood_size_yaw_rrt_connect_p0",
            "il": "2026-12-10_2259_final_ood_size_yaw_il_n16_s0",
            "il_hybrid": "2026-12-10_2318_final_ood_size_yaw_il_hybrid_n16_b0p05_s0",
        },
    }
    clips = [
        (
            clip.example,
            clip.scene_seed,
            round(math.degrees(clip.azimuth_offset)),
            round(math.degrees(-clip.elevation)),
        )
        for clip in config.clips
    ]
    # The views approved from the contact sheets (2026-12-12).
    assert clips == [
        ("left", 121007, 100, 50),
        ("right", 121010, -40, 40),
        ("over", 121018, 60, 12),
        ("under", 121143, 100, 12),
        # The scene of the phase-5 animation that was added, its view of 2026-12-13.
        ("phase_5_animation", 121006, -20, 40),
        ("ood_size_yaw", 130006, 40, 60),
    ]
    (added,) = config.added_scenes
    assert (added.name, added.table, added.scene_seed) == (
        "phase_5_animation",
        "final_test",
        121006,
    )
    assert "8b21b55" in added.origin and "2026-12-11_1224_readme_frames_test" in added.origin
    look, timing, static = config.look, config.timing, config.static
    # Three 4:3 panels of 500 x 375 px; text of 23 px, about 12.7 px at 830 px wide.
    assert (look.panel_width, look.panel_height, look.gap) == (500, 375, 4)
    assert (look.font_size, look.row_height, look.camera_margin) == (23, 38, 1.06)
    assert to_data(look.names) == {
        "rrt_connect": "RRT-Connect",
        "il": "MoveFree-IL",
        "il_hybrid": "MoveFree-IL-Hybrid",
    }
    assert (look.repaired, look.fell_back) == ("repaired", "fell back")
    assert look.no_path == "no path ({status})"
    assert (timing.frames_per_second, timing.ghost_fade) == (20, 0.3)
    assert (static.width, static.max_kilobytes, static.jpeg_quality) == (1500, 1500.0, 90)


def test_animation_of_the_methods_applies_the_rule_of_the_path_quality_analysis(
    repo_root: Path,
) -> None:
    methods = load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )
    quality = load_config(
        repo_root / "configs" / "analysis" / "path_quality.yaml", PathQualityConfig
    )

    assert methods.examples == quality.examples


def test_animation_of_the_methods_uses_the_runs_of_the_final_report(repo_root: Path) -> None:
    report = yaml.safe_load(
        (repo_root / "configs" / "report" / "final.yaml").read_text(encoding="utf-8")
    )
    config = load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )

    def strings(value: object) -> set[str]:
        if isinstance(value, dict):
            return set().union(*(strings(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(strings(item) for item in value))
        return {value} if isinstance(value, str) else set()

    listed = strings(report)
    for entry in config.sets:
        assert set(to_data(entry.runs).values()) <= listed


def test_animation_of_the_methods_draws_the_colours_of_the_result_figures(
    repo_root: Path,
) -> None:
    methods = load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )
    results = load_config(repo_root / "configs" / "viz" / "results.yaml", ResultsFiguresConfig)

    assert methods.look.colors == results.methods


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("sets", 0, "table"), "Final test", "table"),
        (("sets", 0, "runs", "il"), "final_test_il", "run folder"),
        (("sets", 1, "table"), "final_test", "table of its own"),
        (("sets", 1, "table"), "ood_place", "which sets lack"),
        (("clips", 0, "example"), "right", "in order"),
        (("clips", 0, "scene_seed"), -1, "scene_seed"),
        (("clips", 0, "azimuth_offset"), 3.5, "azimuth_offset"),
        (("clips", 0, "elevation"), 0.1, "elevation"),
        (("clips", 0, "caption"), " ", "caption"),
        (("clips", 4, "scene_seed"), 121005, "the added scene is 121006"),
        (("clips", 4, "example"), "left", "in order"),
        (("added_scenes", 0, "name"), "Phase 5", "name"),
        (("added_scenes", 0, "name"), "left", "name of its own"),
        (("added_scenes", 0, "table"), "ood_place", "which sets lack"),
        (("added_scenes", 0, "scene_seed"), -1, "scene_seed"),
        (("added_scenes", 0, "origin"), " ", "origin"),
        (("look", "panel_width"), 0, "panel_width"),
        (("look", "gap"), -1, "gap"),
        (("look", "font_size"), 38, "smaller than row_height"),
        (("look", "camera_margin"), 0.9, "camera_margin"),
        (("look", "box"), "grey", "box"),
        (("look", "colors", "il"), "orange", "il"),
        (("look", "names", "il"), " ", "name of il"),
        (("look", "fell_back"), "", "fell_back"),
        (("look", "no_path"), "no path", "status"),
        (("look", "no_path"), "no path ({status}) {x}", "no other field"),
        (("look", "no_path"), "no path ({status}) {0}", "no other field"),
        (("scoring", "end_distance"), 0.0, "end_distance"),
        (("static", "max_kilobytes"), 0.0, "max_kilobytes"),
        (("static", "jpeg_quality"), 96, "jpeg_quality"),
        (("timing", "ghost_fade"), -0.1, "must not be negative"),
    ],
)
def test_animation_of_the_methods_refuses_values_out_of_its_schema(
    repo_root: Path, path: tuple, value: object, message: str
) -> None:
    data = methods_data(repo_root)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ConfigError, match=message):
        from_dict(MethodsRenderConfig, data)


def test_animation_of_the_methods_shows_every_added_scene_once(repo_root: Path) -> None:
    data = methods_data(repo_root)
    clips = data["clips"]
    unshown = data | {"clips": [clip for clip in clips if clip["example"] != "phase_5_animation"]}
    twice = data | {"clips": [*clips[:5], clips[4], clips[5]]}
    named_twice = data | {"added_scenes": data["added_scenes"] * 2}

    for changed, message in (
        (unshown, "every added scene once"),
        (twice, "every added scene once"),
        (named_twice, "name of its own"),
    ):
        with pytest.raises(ConfigError, match=message):
            from_dict(MethodsRenderConfig, changed)
    # Without added scenes the clips are those of the rule alone.
    plain = data | {"added_scenes": [], "clips": [*clips[:4], clips[5]]}
    assert [clip.example for clip in from_dict(MethodsRenderConfig, plain).clips] == [
        "left",
        "right",
        "over",
        "under",
        "ood_size_yaw",
    ]


def test_figure_of_the_path_quality_names_its_run_sets_and_styles() -> None:
    data = {
        "run": "2026-01-01_0000_path_quality",
        "methods": RESULTS["methods"],
        "sets": [{"table": "final_test", "title": "Final test"}],
        "styles": ["dark"],
    }
    figure = from_dict(PathQualityFigureConfig, data)
    assert figure.styles == ("dark",) and figure.sets[0].title == "Final test"
    for changes, message in (
        ({"run": "path_quality"}, "run folder"),
        ({"sets": []}, "at least one set"),
        ({"sets": data["sets"] * 2}, "none twice"),
        ({"styles": []}, "styles"),
        ({"methods": RESULTS["methods"] | {"il": "green"}}, "il"),
    ):
        with pytest.raises(ConfigError, match=message):
            from_dict(PathQualityFigureConfig, data | changes)


def test_figures_of_the_results_and_of_the_training_name_their_runs() -> None:
    results = ResultFiguresAssetConfig(run=RUN, figures=("success", "candidates"))
    assert results.figures == ("success", "candidates")
    training = TrainingCurvesConfig(
        cvae_run=RUN, mse_run=RUN, cvae_color="#f47230", mse_color="#8a63d2", styles=("dark",)
    )
    assert training.mse_color == "#8a63d2"
    assert training.styles == ("dark",)
    for bad in ((), ("success", "success"), ("Success",)):
        with pytest.raises(ValueError, match="figure"):
            ResultFiguresAssetConfig(run=RUN, figures=bad)
    with pytest.raises(ValueError, match="run folder"):
        ResultFiguresAssetConfig(run="figures", figures=("success",))
    with pytest.raises(ValueError, match="mse_color"):
        TrainingCurvesConfig(
            cvae_run=RUN, mse_run=RUN, cvae_color="#f47230", mse_color="purple", styles=("light",)
        )
    for bad in ((), ("light", "light"), ("night",)):
        with pytest.raises(ValueError, match="styles"):
            TrainingCurvesConfig(
                cvae_run=RUN, mse_run=RUN, cvae_color="#f47230", mse_color="#8a63d2", styles=bad
            )


def test_shipped_four_panel_config_names_its_scenes_and_their_rules(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "how_it_works.yaml", HowItWorksConfig)
    images = {image.name: image for image in config.images}
    assert set(images) == {"how_it_works_over", "how_it_works_sides"}
    # The SPEC image: the rule asks for a move over the box and relaxes in the order
    # that was decided, the tool angle, then the height, then the box height.
    over = images["how_it_works_over"]
    assert over.scene_seed == 121580
    assert [level.start_tool_angle_max for level in over.levels] == pytest.approx(
        [math.radians(45)] + [math.radians(60)] * 3
    )
    assert [level.start_height_max for level in over.levels] == [0.3, 0.3, 0.4, 0.4]
    assert [level.box_bottom is None for level in over.levels] == [False, False, False, True]
    assert {level.chosen_passage for level in over.levels} == {"over"}
    assert all(level.opposite_sides for level in over.levels)
    assert over.see_through_start
    # The README image: only the fixed conditions.
    sides = images["how_it_works_sides"]
    assert sides.scene_seed == 121006
    assert sides.levels == (
        SceneRuleLevel(
            start_height_max=None,
            start_tool_angle_max=None,
            opposite_sides=False,
            box_bottom=None,
            chosen_passage=None,
        ),
    )
    look = config.look
    # 1600 x 1200 px, at most 600 KB, in the colours of the methods.
    assert (2 * look.panel_width, 2 * look.panel_height) == (1600, 1200)
    assert look.max_kilobytes == 600
    assert (look.mse, look.candidates) == ("#8a63d2", "#f47230")
    assert look.captions == (
        "The task",
        "MSE: the average collides",
        "CVAE: 16 different candidates",
        "Shortest free candidate is used",
    )
    assert look.labels == (
        "",
        "MoveFree-IL (MSE)",
        "MoveFree-IL (CVAE)",
        "MoveFree-IL / MoveFree-IL-Hybrid (CVAE)",
    )
    # No text calls the move pick and place, nor pick-and-place-like.
    text = (repo_root / "configs" / "viz" / "how_it_works.yaml").read_text(encoding="utf-8")
    assert not re.search(r"pick.?and.?place", text, re.IGNORECASE)
    # The chosen candidate is drawn thicker than the others, and they fainter than all.
    assert look.chosen_radius > look.candidate_radius > look.other_radius


LEVEL = {
    "start_height_max": 0.3,
    "start_tool_angle_max": 1.0,
    "opposite_sides": True,
    "box_bottom": [0.0, 0.1],
    "chosen_passage": "over",
}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"start_height_max": 0.0}, "start_height_max"),
        ({"start_tool_angle_max": 0.0}, "start_tool_angle_max"),
        ({"start_tool_angle_max": 4.0}, "start_tool_angle_max"),
        ({"box_bottom": [0.1, 0.1]}, "box_bottom"),
        ({"chosen_passage": "through"}, "chosen_passage"),
    ],
)
def test_level_of_a_scene_rule_refuses_conditions_no_scene_can_meet(
    changes: dict, message: str
) -> None:
    assert from_dict(SceneRuleLevel, LEVEL).box_bottom == (0.0, 0.1)
    with pytest.raises(ConfigError, match=message):
        from_dict(SceneRuleLevel, LEVEL | changes)


IMAGE = {
    "name": "how_it_works_over",
    "scene_seed": 121580,
    "levels": [LEVEL],
    "azimuth_offset": 1.5,
    "elevation": -0.7,
    "see_through_start": True,
}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "How it works"}, "name"),
        # Every image name begins with how_it_works_, by which the assets know it.
        ({"name": "pipeline"}, "how_it_works_"),
        ({"scene_seed": -1}, "scene_seed"),
        ({"levels": []}, "at least one level"),
        ({"azimuth_offset": 3.2}, "azimuth_offset"),
        ({"elevation": 0.0}, "elevation"),
        ({"elevation": -math.pi / 2}, "elevation"),
    ],
)
def test_four_panel_image_refuses_a_camera_or_rule_it_cannot_use(
    changes: dict, message: str
) -> None:
    assert from_dict(FourPanelImage, IMAGE).levels[0].chosen_passage == "over"
    with pytest.raises(ConfigError, match=message):
        from_dict(FourPanelImage, IMAGE | changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"panel_width": 0}, "panel_width"),
        ({"chosen_radius": 0.0}, "chosen_radius"),
        ({"box": "grey"}, "box"),
        ({"box_opacity": 1.5}, "box_opacity"),
        ({"labels": ["", "a", "b"]}, "one entry per panel"),
        ({"captions": ["a", "b", "", "d"]}, "caption"),
        ({"jpeg_quality": 96}, "jpeg_quality"),
        ({"jpeg_quality": 0}, "jpeg_quality"),
    ],
)
def test_four_panel_look_refuses_values_it_cannot_draw(
    repo_root: Path, changes: dict, message: str
) -> None:
    data = load_yaml_look(repo_root)
    assert from_dict(FourPanelLook, data).jpeg_quality == 90
    with pytest.raises(ConfigError, match=message):
        from_dict(FourPanelLook, data | changes)


def load_yaml_look(repo_root: Path) -> dict:
    """The look of the shipped four-panel config as plain data."""
    config = load_config(repo_root / "configs" / "viz" / "how_it_works.yaml", HowItWorksConfig)
    return to_data(config.look)


def test_four_panel_config_names_run_folders_and_images_once(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "how_it_works.yaml", HowItWorksConfig)
    data = to_data(config)
    with pytest.raises(ConfigError, match="mse_run"):
        from_dict(HowItWorksConfig, data | {"mse_run": "final_test_mse"})
    with pytest.raises(ConfigError, match="at least one image"):
        from_dict(HowItWorksConfig, data | {"images": []})
    with pytest.raises(ConfigError, match="name of its own"):
        from_dict(HowItWorksConfig, data | {"images": [data["images"][0]] * 2})


def test_four_panel_asset_names_its_run_and_images() -> None:
    asset = HowItWorksAssetConfig(run=RUN, images=("how_it_works_sides",))
    assert asset.images == ("how_it_works_sides",)
    for bad in ((), ("how_it_works_a", "how_it_works_a"), ("How",), ("results_success",)):
        with pytest.raises(ValueError, match="image"):
            HowItWorksAssetConfig(run=RUN, images=bad)
    with pytest.raises(ValueError, match="run folder"):
        HowItWorksAssetConfig(run="how_it_works", images=("how_it_works_sides",))


def hero_data(repo_root: Path) -> dict:
    """The shipped config of the hero animation as plain data."""
    return to_data(load_config(repo_root / "configs" / "viz" / "hero.yaml", HeroConfig))


def test_hero_config_plays_the_nine_approved_scenes_of_the_hybrid_runs_of_seed_0(
    repo_root: Path,
) -> None:
    config = load_config(repo_root / "configs" / "viz" / "hero.yaml", HeroConfig)

    runs = {entry.key: entry.run for entry in config.sets}
    assert runs == {
        "final_test": "2026-12-08_1306_final_test_il_hybrid_n16_b0p05_s0",
        "ood_size_yaw": "2026-12-10_2318_final_ood_size_yaw_il_hybrid_n16_b0p05_s0",
        "ood_place": "2026-12-11_0019_final_ood_place_il_hybrid_n16_b0p05_s0",
    }
    panels = [(p.set, p.stage, p.passage, p.scene_seed) for p in config.panels]
    assert panels == [
        ("final_test", "check", "left", 121006),
        ("final_test", "check", "right", 121010),
        ("final_test", "check", "over", 121008),
        ("final_test", "check", "under", 121143),
        ("final_test", "repair", None, 121005),
        ("ood_size_yaw", "check", None, 130005),
        ("ood_size_yaw", "repair", None, 130006),
        ("ood_place", "check", None, 140005),
        ("ood_place", "fallback", None, 140014),
    ]
    look, timing = config.look, config.timing
    # A grid of 3 x 3 panels of 400 px, the line in the green of MoveFree-IL-Hybrid.
    assert (look.columns, look.panel_size) == (3, 400)
    assert look.path == "#00b894"
    # 0.5 s at the start, real time, 2.5 s at the end, at 20 fps; a fade of 0.3 s.
    assert (timing.frames_per_second, timing.start_hold, timing.end_hold) == (20, 0.5, 2.5)
    assert timing.ghost_fade == 0.3
    # The low views come last, after the views from 20 to 50 deg above.
    degrees = [round(math.degrees(-elevation)) for elevation in config.views.elevations]
    assert degrees == [30, 20, 40, 50, 12, 8]
    assert config.views.azimuth_offsets[0] == 0.0


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("sets", 0, "key"), "Final test", "key"),
        (("sets", 0, "run"), "final_test_hybrid", "run folder"),
        (("panels", 0, "stage"), "candidate", "stage"),
        (("panels", 0, "passage"), "around", "passage"),
        (("panels", 0, "set"), "ood_far", "unknown sets"),
        (("panels", 1, "scene_seed"), 121006, "scene of its own"),
        (("look", "columns"), 4, "whole rows of 4"),
        (("look", "gap"), -1, "gap"),
        (("look", "camera_margin"), 0.9, "camera_margin"),
        (("look", "box"), "grey", "box"),
        (("look", "path_radius"), 0.0, "path_radius"),
        (("views", "elevations"), [0.1], "from above"),
        (("views", "elevations"), [], "at least one"),
        (("views", "azimuth_offsets"), [3.5], "azimuth"),
        (("views", "tolerance"), 1.0, "tolerance"),
        (("views", "depth_tolerance"), 0.0, "depth_tolerance"),
        (("timing", "frames_per_second"), 0, "frames_per_second"),
        (("timing", "end_hold"), -0.5, "must not be negative"),
        (("timing", "ghost_fade"), -0.1, "must not be negative"),
    ],
)
def test_hero_config_refuses_values_out_of_its_schema(
    repo_root: Path, path: tuple, value: object, message: str
) -> None:
    data = hero_data(repo_root)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ConfigError, match=message):
        from_dict(HeroConfig, data)


def test_hero_config_refuses_two_sets_with_one_key(repo_root: Path) -> None:
    data = hero_data(repo_root)
    data["sets"][1]["key"] = "final_test"
    with pytest.raises(ConfigError, match="key of its own"):
        from_dict(HeroConfig, data)


def hero_asset(**changes: object) -> dict:
    values = {
        "run": "2026-01-01_0000_hero",
        "max_megabytes": 5.0,
        "reductions": [
            {"width": 960, "frames_per_second": 20},
            {"width": 960, "frames_per_second": 12},
        ],
        "dither_strength": 3.0,
        "palette_frames": 10,
        "palette_count_exponent": 0.5,
        "palette_outlier_colors": 64,
        "palette_refinements": 10,
    }
    return values | changes


def test_gif_of_the_hero_names_its_run_and_its_size_limit() -> None:
    config = from_dict(AnimationAssetConfig, hero_asset())

    assert config.run == "2026-01-01_0000_hero" and config.max_megabytes == 5.0
    assert [(step.width, step.frames_per_second) for step in config.reductions] == [
        (960, 20),
        (960, 12),
    ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"run": "hero"}, "run folder"),
        ({"max_megabytes": 0.0}, "max_megabytes"),
        ({"reductions": []}, "at least one step"),
        ({"reductions": [{"width": 0, "frames_per_second": 20}]}, "width"),
        ({"reductions": [{"width": 960, "frames_per_second": 0}]}, "frames_per_second"),
        ({"reductions": [{"width": 960, "frames_per_second": 51}]}, "frames_per_second"),
        (
            {
                "reductions": [
                    {"width": 960, "frames_per_second": 12},
                    {"width": 960, "frames_per_second": 12},
                ]
            },
            "must differ from the one before",
        ),
        (
            {
                "reductions": [
                    {"width": 960, "frames_per_second": 12},
                    {"width": 800, "frames_per_second": 20},
                ]
            },
            "must not be larger",
        ),
        # A wider step after a narrower one, at a lower frame rate.
        (
            {
                "reductions": [
                    {"width": 960, "frames_per_second": 12},
                    {"width": 1200, "frames_per_second": 10},
                ]
            },
            "must not be larger",
        ),
        # Every pair of steps is checked, not only the first.
        (
            {
                "reductions": [
                    {"width": 1200, "frames_per_second": 20},
                    {"width": 960, "frames_per_second": 20},
                    {"width": 960, "frames_per_second": 25},
                ]
            },
            "must not be larger",
        ),
        # One entry of the palette is the transparent one.
        ({"palette_outlier_colors": 255}, "palette_outlier_colors"),
    ],
)
def test_gif_of_the_hero_refuses_values_it_cannot_write(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(AnimationAssetConfig, hero_asset(**changes))


def diagram_data(repo_root: Path) -> dict:
    """The data of the shipped diagram config."""
    return yaml.safe_load((repo_root / "configs" / "viz" / "diagram.yaml").read_text("utf-8"))


def test_shipped_diagram_config_is_valid(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "diagram.yaml", DiagramConfig)
    assert [style.name for style in config.styles] == ["dark", "light"]
    assert len(config.boxes) == 9  # noqa: PLR2004 - the approved mock-up
    # At most three words on a box; its detail says what the step does.
    assert all(len(box.label.split()) <= 3 for box in config.boxes)  # noqa: PLR2004
    details = {box.key: box.detail for box in config.boxes if box.detail is not None}
    assert details == {
        "repair": "RRT-Connect, colliding stretch",
        "fallback": "start to goal",
    }
    assert [end.text for end in config.ends] == ["no path"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data["boxes"].append(dict(data["boxes"][0])), "every key once"),
        (lambda data: data["boxes"][0].update(accent="purple"), "accent must be one of"),
        (lambda data: data["boxes"][0].update(label=" "), "needs a label"),
        (lambda data: data["boxes"][0].update(width=0), "width must be positive"),
        (lambda data: data["arrows"][0].update(points=[[1, 2]]), "at least two points"),
        (lambda data: data["arrows"][0].update(points=[[1, 2], [1, 2]]), "are equal"),
        (lambda data: data["arrows"][0].update(label="x"), "given together"),
        (lambda data: data["arrows"][2].update(align="top"), "align must be one of"),
        (lambda data: data["brackets"][0].update(end=100), "end must be right of start"),
        (lambda data: data.update(corner_radius=60), "at most half of box_height"),
        (lambda data: data.update(font_size=0), "font_size must be positive"),
        (lambda data: data["styles"][1].update(name="dark"), "none twice"),
        (lambda data: data["styles"][0].update(name="sepia"), "name must be one of"),
        (lambda data: data["styles"][0]["accents"].update(cvae="orange"), "cvae"),
        (lambda data: data["notes"][0].update(text=""), "must not be empty"),
        (lambda data: data["styles"][0].update(background="black"), "background"),
        (lambda data: data["styles"][1].update(line="#12345"), "line"),
        (lambda data: data["titles"][0].update(text=" "), "a text must not be empty"),
        (lambda data: data["boxes"][0].update(key="Model 1"), "key must be a name"),
        (lambda data: data["boxes"][0].update(detail=" "), "detail of the box"),
        (lambda data: data["ends"][0].update(text=""), "a text must not be empty"),
        (
            lambda data: data["arrows"][2].update(label=" "),
            "a label of an arrow must not be empty",
        ),
        (
            lambda data: data["arrows"][2].pop("label_y"),
            "given together",
        ),
        (lambda data: data["brackets"][0].update(text=""), "a bracket needs a text"),
        (lambda data: data.update(styles=[]), "at least one variant"),
        (lambda data: data.update(boxes=[]), "at least one box"),
        *(
            (lambda data, name=name: data.update({name: 0}), f"{name} must be positive")
            for name in (
                "width",
                "height",
                "font_size",
                "box_font_size",
                "title_font_size",
                "box_height",
                "corner_radius",
                "line_width",
                "accent_height",
                "arrow_head",
                "label_gap",
            )
        ),
    ],
)
def test_invalid_diagram_config_is_rejected(
    repo_root: Path, change: Callable[[dict], None], message: str
) -> None:
    data = diagram_data(repo_root)
    change(data)
    with pytest.raises(ConfigError, match=message):
        from_dict(DiagramConfig, data)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"config": "/etc/diagram.yaml"}, "below the directory"),
        ({"config": "../diagram.yaml"}, "below the directory"),
        ({"config": "diagram.json"}, "below the directory"),
        ({"styles": ["light", "light"]}, "styles"),
        ({"styles": ["sepia"]}, "styles"),
        ({"max_kilobytes": 0}, "max_kilobytes must be positive"),
    ],
)
def test_invalid_diagram_of_the_readme_is_rejected(changes: dict, message: str) -> None:
    data = {"config": "diagram.yaml", "styles": ["light", "dark"], "max_kilobytes": 60} | changes
    with pytest.raises(ConfigError, match=message):
        from_dict(DiagramAssetConfig, data)
