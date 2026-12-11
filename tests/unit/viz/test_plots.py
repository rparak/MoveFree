"""Tests of the plot style and of the survey plots; no display and no TeX needed."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import matplotlib
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from movefree.bench.homotopy import Passage
from movefree.config import PlotPaletteConfig, RenderConfig, from_dict
from movefree.viz import plots
from movefree.viz.plots import (
    PlotStyleError,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
    variant_stem,
)

TRAIN = {Passage.LEFT: 0.34, Passage.RIGHT: 0.36, Passage.OVER: 0.24, Passage.UNDER: 0.06}
OOD = {Passage.LEFT: 0.24, Passage.RIGHT: 0.26, Passage.OVER: 0.40, Passage.UNDER: 0.10}


@pytest.fixture(scope="module")
def palette(render_config_data: Callable[[], dict]) -> PlotPaletteConfig:
    return from_dict(RenderConfig, render_config_data()).plots


def texts_of(figure: Figure) -> list[str]:
    return [text.get_text() for panel in figure.axes for text in panel.texts]


def test_style_is_computer_modern_without_tex_and_is_undone_afterwards() -> None:
    before = dict(matplotlib.rcParams)

    with plot_style():
        assert matplotlib.rcParams["font.family"] == ["serif"]
        assert matplotlib.rcParams["font.serif"][0] == "cmr10"
        assert matplotlib.rcParams["mathtext.fontset"] == "cm"
        assert matplotlib.rcParams["text.usetex"] is False
        assert matplotlib.rcParams["axes.facecolor"] == "white"
        assert matplotlib.rcParams["savefig.facecolor"] == "white"
        # The fonts come with matplotlib: nothing has to be installed.
        found = matplotlib.font_manager.findfont("cmr10", fallback_to_default=False)
        assert Path(found).name == "cmr10.ttf"

    assert dict(matplotlib.rcParams) == before


def test_style_is_undone_when_the_plot_fails() -> None:
    before = dict(matplotlib.rcParams)

    with pytest.raises(RuntimeError, match="the plot failed"), plot_style():
        assert matplotlib.rcParams["mathtext.fontset"] == "cm"
        raise RuntimeError("the plot failed")

    assert dict(matplotlib.rcParams) == before


def test_real_latex_is_an_optional_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    with plot_style(usetex=True):
        assert matplotlib.rcParams["text.usetex"] is True
    assert matplotlib.rcParams["text.usetex"] is False


def test_real_latex_without_an_installation_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda program: None)

    with (
        pytest.raises(PlotStyleError, match="no `latex` program was found"),
        plot_style(usetex=True),
    ):
        pass


def test_class_shares_are_bars_in_the_class_colours(palette: PlotPaletteConfig) -> None:
    with plot_style():
        figure = plot_passage_shares([("Training scenes", TRAIN), ("OOD scenes", OOD)], palette)

    train, ood = figure.axes
    assert (train.get_title(), ood.get_title()) == ("Training scenes", "OOD scenes")
    assert [tick.get_text() for tick in train.get_xticklabels()] == [
        "left",
        "right",
        "over",
        "under",
    ]
    for panel, shares in ((train, TRAIN), (ood, OOD)):
        assert [bar.get_height() for bar in panel.patches] == pytest.approx(
            [100.0 * shares[passage] for passage in Passage]
        )
        assert [to_hex(bar.get_facecolor()) for bar in panel.patches] == [
            "#257de0",
            "#f47230",
            "#00b894",
            "#f2a600",
        ]
    # Every bar carries its value, in the colour of the text, not of the bar. The unit
    # is named once: in the label of the axis, and not again on every bar.
    assert texts_of(figure)[:4] == ["$34.0$", "$36.0$", "$24.0$", "$6.0$"]
    assert not any("%" in text for text in texts_of(figure))
    assert train.get_ylabel().count("%") == 1
    assert {to_hex(text.get_color()) for panel in figure.axes for text in panel.texts} == {
        "#1a1a1a"
    }
    # One shared axis from zero, with room for the label of the tallest bar.
    assert train.get_ylim() == ood.get_ylim()
    assert train.get_ylim()[0] == 0.0
    assert train.get_ylim()[1] > 40.0
    assert "share of paths" in train.get_ylabel()


def test_class_share_must_be_given_for_every_class(palette: PlotPaletteConfig) -> None:
    incomplete = {Passage.LEFT: 0.5, Passage.RIGHT: 0.5}

    with plot_style(), pytest.raises(ValueError, match="Training scenes: no share for over, under"):
        plot_passage_shares([("Training scenes", incomplete)], palette)
    with plot_style(), pytest.raises(ValueError, match="Empty: no share for left, right"):
        plot_passage_shares([("Empty", {})], palette)
    with plot_style(), pytest.raises(ValueError, match="no scene set"):
        plot_passage_shares([], palette)


def test_panels_share_the_axis_of_the_tallest_bar_whatever_their_order(
    palette: PlotPaletteConfig,
) -> None:
    # The set with the tallest bar first: the later, lower set must not shrink the axis.
    with plot_style():
        figure = plot_passage_shares([("OOD scenes", OOD), ("Training scenes", TRAIN)], palette)
        counts = plot_distinct_classes([("Many", {2: 900}), ("Few", {1: 10})], palette)

    assert [panel.get_ylim()[1] for panel in figure.axes] == pytest.approx([46.0, 46.0])
    assert [panel.get_ylim()[1] for panel in counts.axes] == pytest.approx([1035.0, 1035.0])


def test_distinct_classes_highlight_the_scenes_with_several(palette: PlotPaletteConfig) -> None:
    train = {1: 305, 2: 555, 3: 136, 4: 4}
    ood = {0: 12, 1: 406, 2: 545, 3: 37}

    with plot_style():
        figure = plot_distinct_classes([("Training scenes", train), ("OOD scenes", ood)], palette)

    first, second = figure.axes
    assert first.get_xticks().tolist() == [0, 1, 2, 3, 4]
    assert [bar.get_x() + bar.get_width() / 2 for bar in first.patches] == [0, 1, 2, 3, 4]
    assert [bar.get_height() for bar in first.patches] == [0, 305, 555, 136, 4]
    assert [bar.get_height() for bar in second.patches] == [12, 406, 545, 37, 0]
    # Two or more classes in the dark neutral colour, fewer in the light one.
    assert [to_hex(bar.get_facecolor()) for bar in first.patches] == [
        "#9aa0a6",
        "#9aa0a6",
        "#5f6368",
        "#5f6368",
        "#5f6368",
    ]
    assert first.get_title() == "Training scenes\n695 of 1,000 scenes with ${\\geq}\\,2$ classes"
    assert second.get_title() == "OOD scenes\n582 of 1,000 scenes with ${\\geq}\\,2$ classes"
    assert texts_of(figure)[:5] == ["$0$", "$305$", "$555$", "$136$", "$4$"]
    # The figure itself says what the bar at 0 is.
    assert "(0 = unsolved by every seed)" in figure.get_supxlabel()
    assert first.get_ylim() == second.get_ylim()


def test_scene_set_without_scenes_is_drawn_empty(palette: PlotPaletteConfig) -> None:
    with plot_style():
        figure = plot_distinct_classes([("No scenes", {})], palette)

    (panel,) = figure.axes
    assert [bar.get_height() for bar in panel.patches] == [0, 0, 0, 0, 0]
    assert panel.get_title().startswith("No scenes\n0 of 0 scenes")


def test_figure_is_saved_as_a_vector_file_and_an_image(
    palette: PlotPaletteConfig, tmp_path: Path
) -> None:
    files = []
    for directory in ("first", "second"):
        (tmp_path / directory).mkdir()
        with plot_style():
            figure = plot_passage_shares([("Training scenes", TRAIN)], palette)
            files.append(save_figure(figure, tmp_path / directory / "shares"))

    assert [file.name for file in files[0]] == ["shares.pdf", "shares.png"]
    assert files[0][0].read_bytes().startswith(b"%PDF")
    assert b"CreationDate" not in files[0][0].read_bytes()
    assert files[0][1].read_bytes().startswith(b"\x89PNG")
    # The README width of the style, at its resolution.
    image = matplotlib.image.imread(files[0][1])
    assert image.shape[:2] == (675, 1600)
    # The same figure gives the same files: no date inside.
    for first, second in zip(*files, strict=True):
        assert first.read_bytes() == second.read_bytes()


def test_figure_can_be_saved_as_an_image_alone(palette: PlotPaletteConfig, tmp_path: Path) -> None:
    with plot_style():
        figure = plot_passage_shares([("Training scenes", TRAIN)], palette)
        files = save_figure(figure, tmp_path / "shares", formats=(plots.RASTER_FORMAT,))

    assert files == [tmp_path / "shares.png"]
    assert [file.name for file in tmp_path.iterdir()] == ["shares.png"]


@pytest.mark.parametrize("formats", [(), ("svg",), ("png", "jpg")])
def test_figure_is_not_saved_in_an_unknown_format(
    formats: tuple[str, ...], palette: PlotPaletteConfig, tmp_path: Path
) -> None:
    with plot_style():
        figure = plot_passage_shares([("Training scenes", TRAIN)], palette)
        with pytest.raises(ValueError, match="saved in some of"):
            save_figure(figure, tmp_path / "shares", formats=formats)

    assert list(tmp_path.iterdir()) == []


def test_dark_style_changes_the_colours_only_and_is_undone_afterwards() -> None:
    before = dict(matplotlib.rcParams)
    with plot_style():
        light = dict(matplotlib.rcParams)

    with plot_style(dark=True):
        dark = dict(matplotlib.rcParams)
        assert to_hex(matplotlib.rcParams["figure.facecolor"]) == "#0b0f17"
        assert to_hex(matplotlib.rcParams["savefig.facecolor"]) == "#0b0f17"
        assert to_hex(matplotlib.rcParams["axes.facecolor"]) == "#0b0f17"
        assert to_hex(matplotlib.rcParams["text.color"]) == "#e6e9ef"
        assert to_hex(matplotlib.rcParams["axes.edgecolor"]) == "#8a93a3"
        assert matplotlib.rcParams["axes.grid"] is False

    assert dict(matplotlib.rcParams) == before
    changed = {key for key in light if light[key] != dark[key]}
    # Fonts, sizes, lines and the colour cycle are those of the light style.
    assert changed
    assert all("color" in key or key == "axes.grid" for key in changed), changed
    assert light["axes.grid"] is True


def test_dark_text_and_axes_stand_out_from_the_dark_background() -> None:
    def luminance(color: str) -> float:
        channels = [
            value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
            for value in matplotlib.colors.to_rgb(color)
        ]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    def contrast(first: str, second: str) -> float:
        high, low = sorted((luminance(first), luminance(second)), reverse=True)
        return (high + 0.05) / (low + 0.05)

    with plot_style(dark=True):
        background = matplotlib.rcParams["axes.facecolor"]
        assert contrast(matplotlib.rcParams["text.color"], background) >= 7.0
        assert contrast(matplotlib.rcParams["xtick.labelcolor"], background) >= 7.0
        assert contrast(matplotlib.rcParams["axes.edgecolor"], background) >= 3.0
        assert contrast(matplotlib.rcParams["ytick.color"], background) >= 3.0


def test_variant_of_a_figure_names_its_files(tmp_path: Path) -> None:
    stem = tmp_path / "results_success"

    assert variant_stem(stem, "light") == stem
    assert variant_stem(stem, "dark") == tmp_path / "results_success_dark"
    with pytest.raises(ValueError, match="styles"):
        variant_stem(stem, "sepia")


def test_style_file_is_the_one_next_to_the_module() -> None:
    assert plots.STYLE_FILE.name == "movefree.mplstyle"
    assert plots.STYLE_FILE.is_file()
    assert plots.DARK_STYLE_FILE.name == "movefree_dark.mplstyle"
    assert plots.DARK_STYLE_FILE.is_file()
