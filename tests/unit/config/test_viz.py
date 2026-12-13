"""Tests of the render config schema and of the shipped render config."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from movefree.config import (
    ConfigError,
    PlaybackConfig,
    RenderConfig,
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
        (("palette", "methods", "il"), "green", "il: expected a colour of the form #rrggbb"),
        (("palette", "methods", "mse"), "#000000", "unknown key"),
        (("palette", "marks"), "white", "marks: expected a colour of the form #rrggbb"),
        (("palette", "floor_alternate"), "#55", "floor_alternate: expected a colour"),
        (("floor", "tile_size"), 0.0, "tile_size must be positive"),
        (("floor", "haze"), -0.1, "haze must lie within [0, 1]"),
        (("palette", "passages", "under"), "#gg0000", "under: expected a colour"),
        (("palette", "passages", "around"), "#000000", "unknown key"),
        (("overlay", "path_radius"), 0.0, "path_radius must be positive"),
        (("overlay", "emission"), 1.5, "emission must lie within [0, 1]"),
        (("overlay", "start_ring_radius"), 0.0, "start_ring_radius must be positive"),
        (("overlay", "goal_marker_radius"), 0.0, "goal_marker_radius must be positive"),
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


def test_shipped_render_config_is_valid(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "viz" / "render.yaml", RenderConfig)

    palette = config.palette
    passages = palette.passages
    assert len({passages.left, passages.right, passages.over, passages.under}) == 4
    # By default a path has the colour of its method, the box hides what is behind it,
    # and the ghost is see-through.
    assert config.overlay.color_path_by_class is False
    assert palette.obstacle_opacity == 1.0
    assert palette.ghost_opacity < 0.5
    # The colours of the README media: the three methods as in the result figures, and a
    # neutral grey box, so that only the paths carry colour.
    methods = palette.methods
    assert (methods.rrt_connect, methods.il, methods.il_hybrid) == ("#257de0", "#f47230", "#00b894")
    red, green, blue = hex_to_rgb(palette.obstacle)
    assert max(red, green, blue) - min(red, green, blue) < 0.1
    # The scene is dark, and every path and the marks are clearly lighter than it.
    assert luminance(palette.background) < 0.02
    for color in (methods.rrt_connect, methods.il, methods.il_hybrid, palette.marks):
        assert luminance(color) > 10 * luminance(palette.background)
    # The edges of the box are a lighter tint of the box.
    assert luminance(palette.obstacle_edge) > luminance(palette.obstacle)


def luminance(color: str) -> float:
    """Relative luminance of a colour (sRGB, as in the contrast formula of WCAG)."""
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in hex_to_rgb(color)
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
