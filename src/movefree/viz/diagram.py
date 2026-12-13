"""The diagram of "How it works", drawn as SVG with its text stored as outlines.

The diagram shows the training offline and one query of MoveFree-IL-Hybrid
(CVAE). Its layout and colours come from ``configs/viz/diagram.yaml``
(``DiagramConfig``). It is drawn with matplotlib in the plot style of the
project, so its text is set in Computer Modern like every other figure, and
saved with the outlines of the glyphs instead of text, so a browser needs no
font. One unit of the drawing is one SVG unit: the figure is ``width / 72`` by
``height / 72`` inches, and a point is 1/72 inch.

The same config and the same matplotlib give the same bytes: the SVG holds no
date and its element ids come from a fixed salt.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from movefree.config import DiagramArrow, DiagramBox, DiagramConfig, DiagramStyle
from movefree.viz.plots import plot_style

SVG = "svg"
"""The format of the diagram."""

POINTS_PER_INCH = 72.0
"""Points per inch, so that one point of matplotlib is one SVG unit."""

# The salt of the ids of the SVG elements, so that the same drawing gives the same
# file.
_HASH_SALT = "movefree-diagram"

# What is left out of the SVG, so that the same drawing gives the same file.
_NO_STAMP = {"Date": None, "Creator": None}

# The path data of an SVG element, the space around a command of path data, and the
# indentation of a line.
_PATH_DATA = re.compile(r' d="([^"]*)"')
_COMMAND_SPACE = re.compile(r" ?([MLQCZz]) ?")
_INDENT = re.compile(r"\n +")
# A glyph placed by a translation, which the x and y of the use element say in fewer
# bytes.
_GLYPH_PLACE = re.compile(
    r'<use xlink:href="(#[^"]+)" transform="translate\(([-0-9.]+)(?: ([-0-9.]+))?\)"/>'
)

# Space between the lines of a label, in multiples of the font size.
_LINE_SPACING = 1.15

# How far the baseline of a line of text lies below the middle of its line, in
# multiples of the font size: about half the height of a capital of Computer Modern,
# so that a line looks centred in its space.
_BASELINE_DROP = 0.3

# Length of the dashes and gaps of the line of a note [SVG units].
_DASHES = (6.0, 5.0)

# Height of the ends of a bracket, in multiples of the line width.
_BRACKET_END = 7.0

# The layers, from the bottom: boxes over the arrows, text over both.
_LINE_LAYER = 1
_BOX_LAYER = 2
_TEXT_LAYER = 3


def draw_diagram(config: DiagramConfig, variant: str) -> Figure:
    """Draws the diagram in one colour variant.

    Call it inside ``plot_style``, which sets the font; ``write_diagram`` does.

    Args:
        config: The layout and the colours.
        variant: Name of the colour variant, one of the styles of the config.

    Returns:
        The figure; the caller closes it.

    Raises:
        ValueError: If the config has no variant of that name.
    """
    style = _variant(config, variant)
    figure = plt.figure(
        figsize=(config.width / POINTS_PER_INCH, config.height / POINTS_PER_INCH),
        dpi=POINTS_PER_INCH,
        facecolor=style.background,
        layout="none",
    )
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_xlim(0.0, config.width)
    axes.set_ylim(0.0, config.height)
    axes.set_axis_off()
    axes.set_facecolor(style.background)
    for arrow in config.arrows:
        _draw_arrow(axes, config, style, arrow)
    for box in config.boxes:
        _draw_box(axes, config, style, box)
    for title in config.titles:
        axes.text(
            title.x,
            title.y,
            title.text,
            color=style.text,
            fontsize=config.title_font_size,
            ha="left",
            va="baseline",
            zorder=_TEXT_LAYER,
            clip_on=False,
        )
    for end in config.ends:
        axes.text(
            end.x,
            end.y,
            end.text,
            color=style.text,
            fontsize=config.font_size,
            ha="left",
            va="baseline",
            zorder=_TEXT_LAYER,
            clip_on=False,
        )
    for note in config.notes:
        (x0, y0), (x1, y1) = note.line
        axes.add_line(
            Line2D(
                (x0, x1),
                (y0, y1),
                color=style.muted,
                linewidth=config.line_width,
                linestyle=(0, _DASHES),
                zorder=_LINE_LAYER,
                clip_on=False,
            )
        )
        axes.text(
            note.x,
            note.y,
            note.text,
            color=style.muted,
            fontsize=config.font_size,
            ha="left",
            va="baseline",
            zorder=_TEXT_LAYER,
            clip_on=False,
        )
    for bracket in config.brackets:
        end = _BRACKET_END * config.line_width
        axes.add_line(
            Line2D(
                (bracket.start, bracket.start, bracket.end, bracket.end),
                (bracket.y + end, bracket.y, bracket.y, bracket.y + end),
                color=style.line,
                linewidth=config.line_width,
                solid_joinstyle="miter",
                zorder=_LINE_LAYER,
                clip_on=False,
            )
        )
        axes.text(
            (bracket.start + bracket.end) / 2.0,
            bracket.y - config.label_gap,
            bracket.text,
            color=style.muted,
            fontsize=config.font_size,
            ha="center",
            va="top",
            zorder=_TEXT_LAYER,
            clip_on=False,
        )
    return figure


def write_diagram(config: DiagramConfig, variant: str, path: Path) -> int:
    """Draws the diagram in one colour variant and writes it as SVG.

    Args:
        config: The layout and the colours.
        variant: Name of the colour variant, one of the styles of the config.
        path: The SVG file; its directory must exist.

    Returns:
        The size of the file [bytes].

    Raises:
        ValueError: If the config has no variant of that name.
    """
    with (
        plot_style(dark=variant == "dark"),
        mpl.rc_context({"svg.hashsalt": _HASH_SALT, "svg.fonttype": "path"}),
    ):
        figure = draw_diagram(config, variant)
        try:
            buffer = io.BytesIO()
            figure.savefig(buffer, format=SVG, metadata=_NO_STAMP, facecolor=figure.get_facecolor())
        finally:
            plt.close(figure)
    data = compact_svg(buffer.getvalue().decode("utf-8")).encode("utf-8")
    path.write_bytes(data)
    return len(data)


def compact_svg(svg: str) -> str:
    """Removes the whitespace of an SVG of matplotlib that does not change the drawing.

    The path data are written with single spaces and no space around their
    commands, a glyph placed by a translation is placed by the ``x`` and ``y``
    of its ``use`` element, which is the same, and the indentation of the
    lines is dropped. The outlines of the glyphs take most of the file, so this
    keeps the diagram small.

    Args:
        svg: The SVG.

    Returns:
        The same drawing in fewer bytes.
    """

    def compact(match: re.Match[str]) -> str:
        data = _COMMAND_SPACE.sub(r"\1", " ".join(match.group(1).split()))
        return f' d="{data}"'

    def place(match: re.Match[str]) -> str:
        x, y = match.group(2), match.group(3)
        offset = f' x="{x}"' + ("" if y in (None, "0") else f' y="{y}"')
        return f'<use xlink:href="{match.group(1)}"{offset}/>'

    return _INDENT.sub("\n", _GLYPH_PLACE.sub(place, _PATH_DATA.sub(compact, svg)))


def _variant(config: DiagramConfig, variant: str) -> DiagramStyle:
    """The colour variant of the given name."""
    for style in config.styles:
        if style.name == variant:
            return style
    names = [style.name for style in config.styles]
    raise ValueError(f"the diagram has the variants {names}, got {variant!r}")


def _draw_box(axes: plt.Axes, config: DiagramConfig, style: DiagramStyle, box: DiagramBox) -> None:
    """Draws a box with its accent bar on top and its label."""
    left = box.x - box.width / 2.0
    bottom = box.y - config.box_height / 2.0
    outline = FancyBboxPatch(
        (left, bottom),
        box.width,
        config.box_height,
        boxstyle=f"round,pad=0,rounding_size={config.corner_radius}",
        facecolor=style.box_face,
        edgecolor=style.box_edge,
        linewidth=config.line_width,
        zorder=_BOX_LAYER,
        clip_on=False,
    )
    axes.add_patch(outline)
    if box.accent is not None:
        bar = Rectangle(
            (left, bottom + config.box_height - config.accent_height),
            box.width,
            config.accent_height,
            facecolor=getattr(style.accents, box.accent),
            edgecolor="none",
            zorder=_BOX_LAYER,
        )
        axes.add_patch(bar)
        # The bar follows the rounded corners of its box: it is clipped to the box,
        # the only artist that is clipped at all.
        bar.set_clip_path(outline)
    # The label and the detail under it, one text per line on a baseline of its own, so
    # that the lines are spaced alike whatever their letters: one block centred in the box.
    lines = [(line, config.box_font_size, style.text) for line in box.label.split("\n")]
    if box.detail is not None:
        lines += [(line, config.font_size, style.muted) for line in box.detail.split("\n")]
    top = box.y + sum(_LINE_SPACING * size for _, size, _ in lines) / 2.0
    for line, size, color in lines:
        middle = top - _LINE_SPACING * size / 2.0
        axes.text(
            box.x,
            middle - _BASELINE_DROP * size,
            line,
            color=color,
            fontsize=size,
            ha="center",
            va="baseline",
            zorder=_TEXT_LAYER,
            clip_on=False,
        )
        top -= _LINE_SPACING * size


def _draw_arrow(
    axes: plt.Axes, config: DiagramConfig, style: DiagramStyle, arrow: DiagramArrow
) -> None:
    """Draws an arrow as a polyline that ends in a filled head, and its label."""
    *body, (x_tip, y_tip) = arrow.points
    x_last, y_last = body[-1]
    dx, dy = x_tip - x_last, y_tip - y_last
    length = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / length, dy / length
    head = min(config.arrow_head, length)
    # The line ends where the head begins, so it does not show through the tip.
    x_base, y_base = x_tip - ux * head, y_tip - uy * head
    xs = [x for x, _ in body] + [x_base]
    ys = [y for _, y in body] + [y_base]
    axes.add_line(
        Line2D(
            xs,
            ys,
            color=style.line,
            linewidth=config.line_width,
            solid_joinstyle="miter",
            solid_capstyle="butt",
            zorder=_LINE_LAYER,
            clip_on=False,
        )
    )
    half = head / 2.0
    axes.add_patch(
        Polygon(
            (
                (x_tip, y_tip),
                (x_base - uy * half, y_base + ux * half),
                (x_base + uy * half, y_base - ux * half),
            ),
            closed=True,
            facecolor=style.line,
            edgecolor="none",
            zorder=_LINE_LAYER,
            clip_on=False,
        )
    )
    if arrow.label is not None:
        axes.text(
            arrow.label_x,
            arrow.label_y,
            arrow.label,
            color=style.muted,
            fontsize=config.font_size,
            ha=arrow.align,
            va="baseline",
            zorder=_TEXT_LAYER,
            clip_on=False,
        )
