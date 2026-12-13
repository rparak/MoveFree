"""Tests of the diagram of "How it works" (movefree.viz.diagram)."""

from __future__ import annotations

import dataclasses
import itertools
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from movefree.config import (
    DiagramArrow,
    DiagramConfig,
    ReadmeAssetsConfig,
    ResultsFiguresConfig,
    load_config,
)
from movefree.viz.diagram import compact_svg, draw_diagram, write_diagram
from movefree.viz.plots import plot_style

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "viz"

# The smallest text of the diagram [SVG units]: at the width of the README, about 830 px
# for 1600 units, it is at least 13 px high.
SMALLEST_TEXT = 26.0


@pytest.fixture(scope="module")
def config() -> DiagramConfig:
    return load_config(CONFIGS / "diagram.yaml", DiagramConfig)


def variant(config: DiagramConfig, name: str) -> object:
    return next(style for style in config.styles if style.name == name)


def test_text_of_the_diagram_is_readable_at_the_width_of_the_readme(config: DiagramConfig) -> None:
    assert config.font_size >= SMALLEST_TEXT
    assert config.box_font_size >= SMALLEST_TEXT
    assert config.title_font_size >= SMALLEST_TEXT
    assert (config.width, config.height) == (1600, 900)


def test_accents_are_the_colours_of_the_methods_and_stages_of_the_figures(
    config: DiagramConfig,
) -> None:
    results = load_config(CONFIGS / "results.yaml", ResultsFiguresConfig)
    for name, stages in (("light", results.stages), ("dark", results.dark_stages)):
        accents = variant(config, name).accents
        assert accents.expert == results.methods.rrt_connect
        assert accents.cvae == results.methods.il
        assert (accents.check, accents.repair, accents.fallback) == (
            stages.check,
            stages.repair,
            stages.fallback,
        )


def test_dark_background_is_that_of_the_renders_and_the_dark_figures(
    config: DiagramConfig,
) -> None:
    assert variant(config, "dark").background == "#0b0f17"
    assert variant(config, "light").background == "#ffffff"


def test_readme_asks_for_both_styles_within_the_size_limit() -> None:
    assets = load_config(CONFIGS / "readme_assets.yaml", ReadmeAssetsConfig)
    assert assets.diagram is not None
    assert assets.diagram.config == "diagram.yaml"
    assert set(assets.diagram.styles) == {"light", "dark"}
    assert assets.diagram.max_kilobytes <= 60  # noqa: PLR2004 - the approved limit


@pytest.mark.parametrize("name", ["light", "dark"])
def test_svg_holds_outlines_not_text_and_is_within_its_limit(
    config: DiagramConfig, name: str, tmp_path: Path
) -> None:
    file = tmp_path / f"{name}.svg"
    size = write_diagram(config, name, file)
    svg = file.read_text(encoding="utf-8")
    assert size == file.stat().st_size
    assert size <= 60_000  # noqa: PLR2004 - the approved limit
    # A browser needs no font: the glyphs are paths, and no element is text.
    assert "<text" not in svg
    assert "font-family" not in svg
    assert re.search(r'<path id="Cmr10-', svg)
    assert 'viewBox="0 0 1600 900"' in svg
    assert variant(config, name).background in svg


def test_same_config_gives_the_same_bytes(config: DiagramConfig, tmp_path: Path) -> None:
    write_diagram(config, "dark", tmp_path / "a.svg")
    write_diagram(config, "dark", tmp_path / "b.svg")
    svg = (tmp_path / "a.svg").read_bytes()
    assert svg == (tmp_path / "b.svg").read_bytes()
    assert b"<dc:date>" not in svg


def test_the_two_variants_differ_in_their_colours_only(
    config: DiagramConfig, tmp_path: Path
) -> None:
    light = write_diagram(config, "light", tmp_path / "light.svg")
    dark = write_diagram(config, "dark", tmp_path / "dark.svg")
    assert light == dark
    hexes = re.compile(rb"#[0-9a-f]{6}")
    shape = hexes.sub(b"#000000", (tmp_path / "light.svg").read_bytes())
    assert shape == hexes.sub(b"#000000", (tmp_path / "dark.svg").read_bytes())


def test_unknown_variant_is_refused(config: DiagramConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="variants"):
        write_diagram(config, "sepia", tmp_path / "x.svg")
    assert not (tmp_path / "x.svg").exists()


def test_every_box_title_and_label_is_drawn(config: DiagramConfig) -> None:
    with plot_style(dark=True):
        figure = draw_diagram(config, "dark")
    try:
        (axes,) = figure.axes
        texts = [text.get_text() for text in axes.texts]
        boxes = [patch for patch in axes.patches if isinstance(patch, FancyBboxPatch)]
        bars = [patch for patch in axes.patches if isinstance(patch, Rectangle)]
    finally:
        plt.close(figure)
    for box in config.boxes:
        assert set(box.label.split("\n")) <= set(texts)
    for title in config.titles:
        assert title.text in texts
    for arrow in config.arrows:
        assert arrow.label is None or arrow.label in texts
    for item in (*config.notes, *config.ends, *config.brackets):
        assert item.text in texts
    for box in config.boxes:
        assert box.detail is None or set(box.detail.split("\n")) <= set(texts)
    assert len(boxes) == len(config.boxes)
    assert len(bars) == sum(box.accent is not None for box in config.boxes)


def test_accent_bar_is_clipped_to_its_box_and_nothing_else_is_clipped(
    config: DiagramConfig,
) -> None:
    with plot_style():
        figure = draw_diagram(config, "light")
    try:
        (axes,) = figure.axes
        for patch in axes.patches:
            if isinstance(patch, Rectangle) and not isinstance(patch, FancyBboxPatch):
                assert patch.get_clip_on()
                assert patch.get_clip_path() is not None
            else:
                assert not patch.get_clip_on()
        assert not any(line.get_clip_on() for line in axes.lines)
        assert not any(text.get_clip_on() for text in axes.texts)
    finally:
        plt.close(figure)


def test_arrow_line_ends_where_its_head_begins(config: DiagramConfig) -> None:
    arrow = DiagramArrow(points=((100.0, 200.0), (100.0, 300.0), (400.0, 300.0)))
    one = dataclasses.replace(
        config, arrows=(arrow,), boxes=config.boxes[:1], notes=(), brackets=()
    )
    with plot_style():
        figure = draw_diagram(one, "light")
    try:
        (axes,) = figure.axes
        lines = [line for line in axes.lines if isinstance(line, Line2D)]
        heads = [patch for patch in axes.patches if isinstance(patch, Polygon)]
    finally:
        plt.close(figure)
    (line,) = lines
    xs, ys = line.get_data()
    assert list(zip(xs, ys, strict=True)) == [
        (100.0, 200.0),
        (100.0, 300.0),
        (400.0 - config.arrow_head, 300.0),
    ]
    (head,) = heads
    tip, *base = head.get_xy()[:3]
    assert tuple(tip) == (400.0, 300.0)
    assert {tuple(point) for point in base} == {
        (400.0 - config.arrow_head, 300.0 + config.arrow_head / 2),
        (400.0 - config.arrow_head, 300.0 - config.arrow_head / 2),
    }


def test_compacting_drops_only_whitespace_of_path_data_and_indentation() -> None:
    svg = '<g id="patch_1">\n  <path d="M 0 900 \nL 16 9 \nQ 1 2 3 4 \nz\n" id="x"/>\n</g>'
    assert compact_svg(svg) == '<g id="patch_1">\n<path d="M0 900L16 9Q1 2 3 4z" id="x"/>\n</g>'


def test_compacting_places_a_glyph_by_the_x_and_y_of_its_use_element() -> None:
    svg = (
        '<use xlink:href="#Cmr10-4d"/>'
        '<use xlink:href="#Cmr10-61" transform="translate(38.8125 0)"/>'
        '<use xlink:href="#Cmr10-62" transform="translate(-2.5 7.25)"/>'
        '<use xlink:href="#Cmr10-63" transform="scale(0.5)"/>'
    )
    assert compact_svg(svg) == (
        '<use xlink:href="#Cmr10-4d"/>'
        '<use xlink:href="#Cmr10-61" x="38.8125"/>'
        '<use xlink:href="#Cmr10-62" x="-2.5" y="7.25"/>'
        '<use xlink:href="#Cmr10-63" transform="scale(0.5)"/>'
    )


def test_compacting_leaves_an_id_alone() -> None:
    svg = '<use xlink:href="#Cmr10-4d"/><path id="Cmr10-4d" d="M 1 2 \nL 3 4"/>'
    assert compact_svg(svg) == '<use xlink:href="#Cmr10-4d"/><path id="Cmr10-4d" d="M1 2L3 4"/>'


def box_lines(config: DiagramConfig, variant_name: str) -> dict[str, list[object]]:
    """The texts of the lines of every box, from the top, by the key of the box."""
    with plot_style(dark=variant_name == "dark"):
        figure = draw_diagram(config, variant_name)
    try:
        (axes,) = figure.axes
        texts = list(axes.texts)
    finally:
        plt.close(figure)
    lines = {}
    for box in config.boxes:
        wanted = box.label.split("\n") + ([] if box.detail is None else box.detail.split("\n"))
        found = []
        for line in wanted:
            # A line is the text of that content nearest to the centre of its box.
            candidates = [text for text in texts if text.get_text() == line]
            found.append(
                min(
                    candidates,
                    key=lambda text: (
                        abs(text.get_position()[1] - box.y) + abs(text.get_position()[0] - box.x)
                    ),
                )
            )
        lines[box.key] = found
    return lines


def test_detail_of_a_box_is_smaller_and_muted_under_its_label(config: DiagramConfig) -> None:
    (box,) = [box for box in config.boxes if box.key == "repair"]
    assert box.detail is not None
    style = variant(config, "dark")
    label, detail = box_lines(config, "dark")["repair"]

    assert label.get_fontsize() == config.box_font_size
    assert detail.get_fontsize() == config.font_size < config.box_font_size
    assert label.get_color() == style.text
    assert detail.get_color() == style.muted
    assert label.get_position()[1] > box.y > detail.get_position()[1]


def test_lines_of_every_box_are_evenly_spaced_and_centred_in_it(config: DiagramConfig) -> None:
    lines = box_lines(config, "light")
    for box in config.boxes:
        texts = lines[box.key]
        assert all(text.get_verticalalignment() == "baseline" for text in texts)
        assert all(text.get_position()[0] == box.x for text in texts)
        sizes = [text.get_fontsize() for text in texts]
        baselines = [text.get_position()[1] for text in texts]
        # From one baseline to the next: half a line of each, 1.15 font sizes a line, and
        # the drop of the baseline below the middle of its line, 0.3 font sizes.
        for (above, below), (size_above, size_below) in zip(
            itertools.pairwise(baselines), itertools.pairwise(sizes), strict=True
        ):
            expected = 1.15 * (size_above + size_below) / 2 + 0.3 * (size_below - size_above)
            assert above - below == pytest.approx(expected)
        # The middles of the first and the last line lie as far above as below the centre.
        top = baselines[0] + 0.3 * sizes[0] + 1.15 * sizes[0] / 2
        bottom = baselines[-1] + 0.3 * sizes[-1] - 1.15 * sizes[-1] / 2
        assert (top + bottom) / 2 == pytest.approx(box.y)


def test_end_of_a_query_without_a_path_is_drawn_in_the_text_colour(config: DiagramConfig) -> None:
    (end,) = config.ends
    with plot_style():
        figure = draw_diagram(config, "light")
    try:
        (axes,) = figure.axes
        (text,) = [text for text in axes.texts if text.get_text() == end.text]
    finally:
        plt.close(figure)
    assert text.get_color() == variant(config, "light").text
    assert text.get_position() == (end.x, end.y)
