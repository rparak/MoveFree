r"""The animation of the three methods in the README: one example scene after another.

Each clip shows RRT-Connect, MoveFree-IL and MoveFree-IL-Hybrid side by side on
one scene, from one fixed view: each panel plays the stored timed trajectory of
its method in real time, with the path of the tool center point as a line in the
colour of the method, a ring at the start, a marker at the goal and the robot at
the goal as a see-through ghost, which fades out as the robot arrives. A method
without a path stays at its start, with the ghost at the goal. Above the panels
are a row with the caption of the scene and a row with the label of every panel:
its method and planning time, and for MoveFree-IL-Hybrid the stage where it did
not use a candidate that passed directly.

The still image shows every clip at its end, as its last frame shows it. It has
no view from above: there a path that passes beside the box at another height is
drawn across the box and reads as a collision.

Text is set in the dark plot style of the project (``movefree.viz.plots``), in
which ``$\cdot$`` sets a middle dot. This module draws; the scenes and their
trajectories come from ``scripts/render_methods.py``. It makes media only.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from movefree.config import MethodsLook, MethodsStatic, RenderConfig
from movefree.config.viz import hex_to_rgb
from movefree.viz.how_it_works import JPEG, KILO, PNG, dot_overlay, line_overlay, ring_overlay
from movefree.viz.plots import plot_style
from movefree.viz.scene import PathOverlay

HYBRID = "il_hybrid"
# The stages of MoveFree-IL-Hybrid: the candidate passed, it was repaired, or the
# planner fell back to RRT-Connect.
CHECK, REPAIR, FALLBACK = "check", "repair", "fallback"
# The status of a query whose planner returned a path.
SUCCESS = "success"
MILLISECONDS_PER_SECOND = 1000.0
# A middle dot between the parts of a label, as the plot style sets it.
SEPARATOR = r" $\cdot$ "
# Matplotlib draws text of a size in points; at this resolution a point is a pixel.
_POINTS_PER_INCH = 72
# Space between the text and the left edge of its panel, as a share of the font size.
_INSET_SHARE = 0.5
_RGB = 3
_WHITE = 255


def panel_label(method: str, record: Mapping[str, Any], look: MethodsLook) -> str:
    r"""The label of a panel: its method and planning time, or that it found no path.

    Args:
        method: The method of the panel.
        record: The stored record of its query.
        look: The short names and the words of the labels.

    Returns:
        The label, e.g. ``MoveFree-IL-Hybrid $\cdot$ 57 ms $\cdot$ repaired``.

    Raises:
        ValueError: If MoveFree-IL-Hybrid solved the query at an unknown stage,
            or the query failed although its planner returned a path: the
            judge rejected the path or it came after the time limit, which no
            label of the look names.
    """
    name = getattr(look.names, method)
    if not record.get("success"):
        status = record.get("status")
        if status == SUCCESS:
            raise ValueError(
                f"{name}: the planner returned a path that the judge did not accept; "
                "the animation has no label for it"
            )
        return name + SEPARATOR + look.no_path.format(status=str(status).replace("_", " "))
    milliseconds = MILLISECONDS_PER_SECOND * float(record["planning_time"])
    text = f"{name}{SEPARATOR}{milliseconds:.0f} ms"
    if method != HYBRID:
        return text
    stage = record.get("stage")
    words = {CHECK: None, REPAIR: look.repaired, FALLBACK: look.fell_back}
    if stage not in words:
        raise ValueError(f"MoveFree-IL-Hybrid solved a query at the unknown stage {stage!r}")
    return text if words[stage] is None else text + SEPARATOR + words[stage]


def panel_render_config(render: RenderConfig, look: MethodsLook) -> RenderConfig:
    """The render config of a panel: its size, the framing margin and the box of the look."""
    return dataclasses.replace(
        render,
        image=dataclasses.replace(render.image, width=look.panel_width, height=look.panel_height),
        camera=dataclasses.replace(render.camera, auto_frame=True, margin=look.camera_margin),
        palette=dataclasses.replace(
            render.palette, obstacle=look.box, obstacle_opacity=1.0, obstacle_edge=look.box_edge
        ),
    )


def path_overlays(
    tool_positions: np.ndarray | None, color: str, look: MethodsLook
) -> list[PathOverlay]:
    """The path, the ring at the start and the marker at the goal; none without a path."""
    if tool_positions is None:
        return []
    return [
        line_overlay(tool_positions, color, look.path_radius),
        ring_overlay(tool_positions[0], look.marks, look.start_ring_radius, look.path_radius),
        dot_overlay(tool_positions[-1], look.marks, look.goal_radius),
    ]


def _color(color: str) -> np.ndarray:
    return np.rint(_WHITE * np.array(hex_to_rgb(color))).astype(np.uint8)


def text_row(width: int, texts: Sequence[tuple[int, str]], look: MethodsLook) -> np.ndarray:
    """A row of text in the dark plot style.

    Args:
        width: Width of the row [px].
        texts: Every text with the left edge of the place it stands in [px];
            it starts a little to the right of that edge.
        look: Height of the row, size and colour of the text and the background.

    Returns:
        The row, ``uint8`` of shape ``(look.row_height, width, 3)``.

    Raises:
        ValueError: If the row would not have that shape.
    """
    inset = _INSET_SHARE * look.font_size
    with plot_style(dark=True):
        figure = Figure(
            figsize=(width / _POINTS_PER_INCH, look.row_height / _POINTS_PER_INCH),
            dpi=_POINTS_PER_INCH,
            facecolor=look.background,
        )
        for left, text in texts:
            figure.text(
                (left + inset) / width,
                0.5,
                text,
                ha="left",
                va="center",
                color=look.text,
                fontsize=look.font_size,
            )
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        row = np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[..., :_RGB])
    if row.shape != (look.row_height, width, _RGB):
        raise ValueError(f"a row of text has the shape {row.shape}, not {(look.row_height, width)}")
    return row


def panels_width(count: int, look: MethodsLook) -> int:
    """Width of ``count`` panels side by side with the gaps between them [px]."""
    return count * look.panel_width + (count - 1) * look.gap


def panel_lefts(count: int, look: MethodsLook) -> list[int]:
    """The left edge of each of ``count`` panels side by side [px]."""
    return [index * (look.panel_width + look.gap) for index in range(count)]


def compose_frame(
    caption: np.ndarray, labels: np.ndarray, panels: Sequence[np.ndarray], look: MethodsLook
) -> np.ndarray:
    """Puts the rows of text above the panels, side by side with gaps between them.

    Args:
        caption: The row of the caption, as wide as the panels with their gaps.
        labels: The row of the labels, as wide.
        panels: The panels, each ``(look.panel_height, look.panel_width, 3)``.
        look: The size of the panels, the gap and its colour.

    Returns:
        The frame, ``uint8`` of shape ``(2 * row_height + panel_height, width, 3)``.

    Raises:
        ValueError: If a panel or a row has another size.
    """
    width = panels_width(len(panels), look)
    shape = (look.panel_height, look.panel_width, _RGB)
    if not panels or any(panel.shape != shape for panel in panels):
        raise ValueError(f"every panel must have the shape {shape}")
    for row in (caption, labels):
        if row.shape != (look.row_height, width, _RGB):
            raise ValueError(f"a row of text must have the shape {(look.row_height, width, _RGB)}")
    picture = np.empty((look.panel_height, width, _RGB), dtype=np.uint8)
    picture[:] = _color(look.gap_color)
    for left, panel in zip(panel_lefts(len(panels), look), panels, strict=True):
        picture[:, left : left + look.panel_width] = panel
    return np.concatenate([caption, labels, picture])


def compose_still(
    rows: Sequence[np.ndarray], look: MethodsLook, static: MethodsStatic
) -> Image.Image:
    """Stacks the rows of the still image, one per clip, and scales them to its width.

    Args:
        rows: The frame of every clip as ``compose_frame`` makes it, all of one width.
        look: The gap between the rows and its colour.
        static: The width of the image.

    Returns:
        The image.

    Raises:
        ValueError: If there is no row, the rows differ in width, or they are
            narrower than the image.
    """
    if not rows or len({row.shape[1] for row in rows}) != 1:
        raise ValueError("the still image needs rows of one width")
    if static.width > rows[0].shape[1]:
        raise ValueError(
            f"the still image of {rows[0].shape[1]} px would be scaled up to {static.width} px"
        )
    gap = np.empty((look.gap, rows[0].shape[1], _RGB), dtype=np.uint8)
    gap[:] = _color(look.gap_color)
    parts = [rows[0]]
    for row in rows[1:]:
        parts += [gap, row]
    image = Image.fromarray(np.concatenate(parts))
    height = round(static.width * image.height / image.width)
    return image.resize((static.width, height), Image.Resampling.LANCZOS)


def encode_still(image: Image.Image, static: MethodsStatic) -> tuple[str, bytes]:
    """Encodes the still image within its size limit: PNG if it fits, else JPEG.

    Returns:
        The format (``PNG`` or ``JPEG`` of ``movefree.viz.how_it_works``) and the bytes.

    Raises:
        ValueError: If even the JPEG is over the limit.
    """
    budget = static.max_kilobytes * KILO
    encoded = io.BytesIO()
    image.save(encoded, format="PNG", optimize=True)
    if len(encoded.getvalue()) <= budget:
        return PNG, encoded.getvalue()
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=static.jpeg_quality, optimize=True, subsampling=0)
    size = len(encoded.getvalue())
    if size > budget:
        raise ValueError(
            f"the still image has {size / KILO:.0f} kB at JPEG quality {static.jpeg_quality}, "
            f"more than the {static.max_kilobytes:g} kB of its limit"
        )
    return JPEG, encoded.getvalue()
