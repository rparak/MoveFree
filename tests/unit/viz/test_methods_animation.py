"""Tests of the parts of the animation of the methods that need no rendering."""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from movefree.config import (
    MethodsLook,
    MethodsRenderConfig,
    MethodsStatic,
    RenderConfig,
    from_dict,
    hex_to_rgb,
    load_config,
)
from movefree.viz.methods_animation import (
    JPEG,
    PNG,
    compose_frame,
    compose_still,
    encode_still,
    panel_label,
    panel_lefts,
    panel_render_config,
    panels_width,
    path_overlays,
    text_row,
)


@pytest.fixture(scope="module")
def shipped(repo_root: Path) -> MethodsRenderConfig:
    return load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )


@pytest.fixture(scope="module")
def look(shipped: MethodsRenderConfig) -> MethodsLook:
    # Small panels and text, so that the tests stay fast.
    return dataclasses.replace(
        shipped.look, panel_width=40, panel_height=30, gap=4, font_size=8, row_height=12
    )


def rgb(color: str) -> np.ndarray:
    return np.rint(255.0 * np.array(hex_to_rgb(color))).astype(np.uint8)


@pytest.mark.parametrize(
    ("method", "record", "label"),
    [
        ("rrt_connect", {"success": True, "planning_time": 0.5834}, r"RRT-Connect $\cdot$ 583 ms"),
        ("il", {"success": True, "planning_time": 0.0206}, r"MoveFree-IL $\cdot$ 21 ms"),
        # The stage only where the candidate did not pass directly.
        (
            "il_hybrid",
            {"success": True, "planning_time": 0.012, "stage": "check"},
            r"MoveFree-IL-Hybrid $\cdot$ 12 ms",
        ),
        (
            "il_hybrid",
            {"success": True, "planning_time": 0.0571, "stage": "repair"},
            r"MoveFree-IL-Hybrid $\cdot$ 57 ms $\cdot$ repaired",
        ),
        (
            "il_hybrid",
            {"success": True, "planning_time": 0.312, "stage": "fallback"},
            r"MoveFree-IL-Hybrid $\cdot$ 312 ms $\cdot$ fell back",
        ),
        (
            "il",
            {"success": False, "planning_time": 0.01, "status": "no_free_candidate"},
            r"MoveFree-IL $\cdot$ no path (no free candidate)",
        ),
    ],
)
def test_label_names_the_method_and_its_planning_time_or_that_it_found_no_path(
    look: MethodsLook, method: str, record: dict, label: str
) -> None:
    assert panel_label(method, record, look) == label


def test_label_of_an_unknown_stage_is_refused(look: MethodsLook) -> None:
    record = {"success": True, "planning_time": 0.01, "stage": "guess"}
    with pytest.raises(ValueError, match="unknown stage 'guess'"):
        panel_label("il_hybrid", record, look)


def test_label_of_a_path_that_the_judge_rejected_is_refused(look: MethodsLook) -> None:
    # The planner returned a path, but it collided at the samples of the judge or came
    # after the time limit: not "no path".
    record = {"success": False, "planning_time": 0.3, "status": "success"}
    with pytest.raises(ValueError, match="the judge did not accept"):
        panel_label("rrt_connect", record, look)


def test_panels_have_the_size_of_the_look_and_its_opaque_box(
    look: MethodsLook, render_config_data: Callable[[], dict]
) -> None:
    config = panel_render_config(from_dict(RenderConfig, render_config_data()), look)

    assert (config.image.width, config.image.height) == (40, 30)
    assert config.camera.auto_frame and config.camera.margin == look.camera_margin
    assert (config.palette.obstacle, config.palette.obstacle_opacity) == (look.box, 1.0)
    assert config.palette.obstacle_edge == look.box_edge


def test_path_is_a_line_in_its_colour_with_a_ring_at_the_start_and_a_marker_at_the_goal(
    look: MethodsLook,
) -> None:
    tool = np.linspace([0.4, -0.3, 0.3], [0.4, 0.3, 0.5], 9)

    line, ring, goal = path_overlays(tool, look.colors.il, look)

    np.testing.assert_array_equal(line.tool_positions, tool)
    assert line.color == look.colors.il and line.radius == look.path_radius
    # The line has no waypoint markers.
    assert len(line.waypoints) == 0
    # A closed ring around the start: its points without the repeated last one.
    np.testing.assert_allclose(ring.tool_positions[:-1].mean(axis=0), tool[0], atol=1e-9)
    np.testing.assert_allclose(goal.waypoints, tool[-1:])
    assert ring.color == goal.color == look.marks
    assert path_overlays(None, look.colors.il, look) == []


def test_panels_stand_side_by_side_with_gaps_between_them(look: MethodsLook) -> None:
    assert panel_lefts(3, look) == [0, 44, 88]
    assert panels_width(3, look) == 128
    assert panels_width(4, look) == 172


def test_row_of_text_has_its_height_and_its_background(look: MethodsLook) -> None:
    row = text_row(128, [(0, "RRT-Connect"), (44, r"a $\cdot$ b")], look)

    assert row.shape == (12, 128, 3) and row.dtype == np.uint8
    # The background where there is no text, and some bright text.
    np.testing.assert_array_equal(row[:, -1], np.tile(rgb(look.background), (12, 1)))
    assert row.max() > 150
    # Nothing is drawn left of the inset of the first text.
    np.testing.assert_array_equal(row[:, :3], np.tile(rgb(look.background), (12, 3, 1)))


def test_frame_stacks_the_caption_and_the_labels_over_the_panels(look: MethodsLook) -> None:
    width = panels_width(3, look)
    caption = np.full((12, width, 3), 1, dtype=np.uint8)
    labels = np.full((12, width, 3), 2, dtype=np.uint8)
    panels = [np.full((30, 40, 3), 100 + index, dtype=np.uint8) for index in range(3)]

    frame = compose_frame(caption, labels, panels, look)

    assert frame.shape == (12 + 12 + 30, 128, 3)
    assert (frame[:12] == 1).all() and (frame[12:24] == 2).all()
    for index, left in enumerate(panel_lefts(3, look)):
        assert (frame[24:, left : left + 40] == 100 + index).all()
    # The gaps in their colour.
    np.testing.assert_array_equal(frame[24:, 40:44], np.tile(rgb(look.gap_color), (30, 4, 1)))


@pytest.mark.parametrize(
    ("panel_shape", "row_width", "message"),
    [
        ((30, 41, 3), 128, "every panel"),
        ((30, 40, 3), 127, "a row of text"),
    ],
)
def test_frame_of_parts_of_another_size_is_refused(
    look: MethodsLook, panel_shape: tuple, row_width: int, message: str
) -> None:
    row = np.zeros((12, row_width, 3), dtype=np.uint8)
    panels = [np.zeros((30, 40, 3), dtype=np.uint8), np.zeros(panel_shape, dtype=np.uint8)]
    panels.append(panels[0])
    with pytest.raises(ValueError, match=message):
        compose_frame(row, row, panels, look)


def static(**changes: object) -> MethodsStatic:
    values = {
        "top_elevation": -1.5,
        "top_label": "Seen from above",
        "width": 64,
        "max_kilobytes": 1500.0,
        "jpeg_quality": 90,
    }
    return MethodsStatic(**(values | changes))


def test_still_image_stacks_the_rows_with_gaps_and_is_scaled_to_its_width(
    look: MethodsLook,
) -> None:
    rows = [np.full((54, 128, 3), 50 * (index + 1), dtype=np.uint8) for index in range(2)]

    image = compose_still(rows, look, static(width=64))

    # Two rows of 54 px and a gap of 4 px, scaled by one half.
    assert image.size == (64, 56)
    pixels = np.asarray(image)
    assert abs(int(pixels[5, 30, 0]) - 50) <= 1 and abs(int(pixels[50, 30, 0]) - 100) <= 1


def test_still_image_of_rows_of_other_widths_is_refused(look: MethodsLook) -> None:
    rows = [np.zeros((54, 128, 3), dtype=np.uint8), np.zeros((54, 120, 3), dtype=np.uint8)]
    with pytest.raises(ValueError, match="rows of one width"):
        compose_still(rows, look, static())
    with pytest.raises(ValueError, match="rows of one width"):
        compose_still([], look, static())


def test_still_image_is_not_scaled_up(look: MethodsLook) -> None:
    rows = [np.zeros((54, 128, 3), dtype=np.uint8)]
    assert compose_still(rows, look, static(width=128)).size == (128, 54)
    with pytest.raises(ValueError, match="scaled up to 129 px"):
        compose_still(rows, look, static(width=129))


def noise(seed: int = 0) -> Image.Image:
    generator = np.random.default_rng(seed)
    return Image.fromarray(generator.integers(0, 256, (120, 160, 3), dtype=np.uint8))


def test_still_image_is_a_png_within_its_limit() -> None:
    flat = Image.new("RGB", (160, 120), (11, 15, 23))

    kind, data = encode_still(flat, static())

    assert kind == PNG
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG"
        np.testing.assert_array_equal(np.asarray(image.convert("RGB")), np.asarray(flat))


def test_still_image_over_its_limit_as_a_png_is_a_jpeg_within_it() -> None:
    picture = noise()
    png = io.BytesIO()
    picture.save(png, format="PNG", optimize=True)
    jpeg = io.BytesIO()
    picture.save(jpeg, format="JPEG", quality=20, optimize=True, subsampling=0)
    # Between the size of the JPEG and that of the PNG.
    limit = (len(jpeg.getvalue()) + len(png.getvalue())) / 2 / 1000

    kind, data = encode_still(picture, static(max_kilobytes=limit, jpeg_quality=20))

    assert kind == JPEG
    assert data == jpeg.getvalue()


def test_still_image_over_its_limit_also_as_a_jpeg_is_refused() -> None:
    with pytest.raises(ValueError, match="more than the 0.1 kB of its limit"):
        encode_still(noise(), static(max_kilobytes=0.1))
