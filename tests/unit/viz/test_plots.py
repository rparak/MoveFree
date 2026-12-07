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
    plot_deviations,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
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
    assert image.shape[:2] == (540, 1300)
    # The same figure gives the same files: no date inside.
    for first, second in zip(*files, strict=True):
        assert first.read_bytes() == second.read_bytes()


def test_style_file_is_the_one_next_to_the_module() -> None:
    assert plots.STYLE_FILE.name == "movefree.mplstyle"
    assert plots.STYLE_FILE.is_file()


def test_deviations_are_points_against_the_expert_with_the_diagonal(
    palette: PlotPaletteConfig,
) -> None:
    one = ("One class", [0.5, 0.6, 0.8, 1.0], [0.2, 0.7, 0.4, 1.0], [False, True, False, False])
    several = ("Several classes", [0.4, 1.4], [0.3, 0.9], [True, False])

    with plot_style():
        figure = plot_deviations(
            [one, several], palette, model_name="MSE baseline", scenes="6 scenes"
        )

    first, second = figure.axes
    failed, successful = first.collections
    assert failed.get_offsets().tolist() == [[0.5, 0.2], [0.8, 0.4], [1.0, 1.0]]
    assert successful.get_offsets().tolist() == [[0.6, 0.7]]
    assert [group.get_offsets().tolist() for group in second.collections] == [
        [[1.4, 0.9]],
        [[0.4, 0.3]],
    ]
    # Failed paths are filled, successful ones open; no colour of a class is used.
    assert [to_hex(color) for color in failed.get_facecolor()] == ["#5f6368"]
    assert [to_hex(color) for color in successful.get_facecolor()] == ["#ffffff"]
    assert [to_hex(color) for color in successful.get_edgecolor()] == ["#5f6368"]
    assert [text.get_text() for text in first.get_legend().get_texts()] == [
        "failed",
        "successful",
    ]
    assert second.get_legend() is None
    # The diagonal from the origin in every panel, on axes of one scale and with the same
    # ticks, which start at 0 and hold the largest value of all panels.
    for panel in (first, second):
        (diagonal,) = panel.lines
        assert diagonal.get_xdata().tolist() == diagonal.get_ydata().tolist()
        assert diagonal.get_xdata()[0] == 0.0
        assert panel.get_xlim() == panel.get_ylim() == first.get_xlim()
        assert panel.get_aspect() == 1.0
        assert panel.get_xticks().tolist() == panel.get_yticks().tolist()
    assert first.get_xlim()[0] == 0.0 and first.get_xlim()[1] > 1.4
    assert texts_of(figure) == ["as far as the expert"]
    # What the plot is about, panel by panel: the paths strictly below the diagonal.
    assert first.get_title().splitlines() == ["One class", "2 of 4 paths below the diagonal"]
    assert second.get_title().splitlines() == [
        "Several classes",
        "2 of 2 paths below the diagonal",
    ]
    assert figure.get_suptitle() == (
        "Largest distance of a path from the straight joint-space motion, 6 scenes"
    )
    assert "MSE baseline" in first.get_ylabel() and "rad" in first.get_ylabel()
    assert "expert" in figure.get_supxlabel() and "rad" in figure.get_supxlabel()


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ([], "no group of paths"),
        ([("a", [], [], [])], "a: .*at least one path"),
        ([("a", [0.5, 0.6], [0.2], [True, False])], "one verdict per path"),
        ([("a", [0.5], [-0.1], [True])], "finite and not negative"),
        ([("a", [float("nan")], [0.1], [True])], "finite and not negative"),
        ([("a", [0.5], [0.1], [True]), ("b", [0.5], [float("inf")], [False])], "b: .*finite"),
    ],
)
def test_deviations_that_cannot_be_plotted_are_rejected(
    palette: PlotPaletteConfig, groups: list, message: str
) -> None:
    with pytest.raises(ValueError, match=message), plot_style():
        plot_deviations(groups, palette, model_name="model", scenes="scenes")
