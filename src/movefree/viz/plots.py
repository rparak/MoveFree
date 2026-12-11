"""Plots in the style of a LaTeX document, from one style file.

Every plot of the project is drawn inside ``plot_style``, which applies
``movefree.mplstyle``: Computer Modern for text and math from the fonts that
matplotlib ships, so no TeX installation is needed and plots are the same in
CI. ``plot_style(usetex=True)`` uses a real LaTeX installation instead.

Figures are made without ``pyplot`` and need no display. The colours of the
homotopy classes and the neutral colours come from the plot palette of the
render config (``configs/viz/render.yaml``, section ``plots``).
"""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import matplotlib
from matplotlib import style
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.container import BarContainer
from matplotlib.figure import Figure

from movefree.bench.homotopy import Passage
from movefree.config import PlotPaletteConfig

STYLE_FILE = Path(__file__).with_name("movefree.mplstyle")
"""The one matplotlib style file of the project."""

VECTOR_FORMAT = "pdf"
RASTER_FORMAT = "png"
_LATEX = "latex"
_PERCENT = 100.0
# Width of a bar as a share of the distance between two bars: thin, with air between.
_BAR_WIDTH = 0.5
# Head room above the tallest bar for its value label, as a share of its height.
_HEAD_ROOM = 0.15
# Distance of a value label from the top of its bar [points].
_LABEL_OFFSET = 2.0
# A count of classes from which a scene has paths that a generative model can tell apart.
SEVERAL_CLASSES = 2
# Width of the ring in the colour of the surface around a point, which keeps two points
# that overlap apart [points].
_POINT_RING = 0.8


class PlotStyleError(RuntimeError):
    """Raised when the plot style cannot be applied."""


@contextlib.contextmanager
def plot_style(*, usetex: bool = False) -> Iterator[None]:
    """Applies the plot style of the project for the duration of a ``with`` block.

    Figures must be created and saved inside the block.

    Args:
        usetex: Set text with a real LaTeX installation instead of the fonts
            that matplotlib ships. Off by default, so that plots need no TeX.

    Raises:
        PlotStyleError: If ``usetex`` is set and no ``latex`` program is found.
    """
    if usetex and shutil.which(_LATEX) is None:
        raise PlotStyleError(
            "usetex needs a LaTeX installation, but no `latex` program was found; "
            "plot without it, the default style needs no TeX"
        )
    with style.context([str(STYLE_FILE), {"text.usetex": usetex}]):
        yield


def new_figure(*, height: float | None = None) -> Figure:
    """Creates a figure of the README width that needs no display.

    Args:
        height: Height of the figure [in]; the height of the style by default.

    Returns:
        The figure, with a canvas that can save it.
    """
    width, default_height = matplotlib.rcParams["figure.figsize"]
    figure = Figure(figsize=(width, default_height if height is None else height))
    FigureCanvasAgg(figure)
    return figure


def figure_files(stem: Path) -> list[Path]:
    """The files that ``save_figure`` writes for a figure.

    Args:
        stem: Path of the files without their suffix.

    Returns:
        The vector file ``<stem>.pdf`` and the image ``<stem>.png``.
    """
    return [stem.with_name(f"{stem.name}.{suffix}") for suffix in (VECTOR_FORMAT, RASTER_FORMAT)]


def save_figure(figure: Figure, stem: Path) -> list[Path]:
    """Saves a figure as a vector file and as a PNG image.

    The files hold no creation date, so the same figure gives the same files.

    Args:
        figure: The figure.
        stem: Path of the files without their suffix; the directory must exist.

    Returns:
        The two files, as ``figure_files`` names them.
    """
    vector, raster = figure_files(stem)
    figure.savefig(vector, format=VECTOR_FORMAT, metadata={"CreationDate": None})
    figure.savefig(raster, format=RASTER_FORMAT, metadata={"Software": None})
    return [vector, raster]


def plot_passage_shares(
    surveys: Sequence[tuple[str, Mapping[Passage, float]]], palette: PlotPaletteConfig
) -> Figure:
    """Plots the shares of the homotopy classes of several scene sets, one panel per set.

    Args:
        surveys: For every scene set its title and the share of each class
            among its paths, as fractions that sum to 1.
        palette: Palette that holds the colour of each class.

    Returns:
        The figure: one bar per class in the colour of the class, in the fixed
        order left, right, over, under, with its share on top. The unit,
        percent, is named once, in the label of the axis.

    Raises:
        ValueError: If there is no scene set, or a class has no share.
    """
    if not surveys:
        raise ValueError("there is no scene set to plot")
    for title, shares in surveys:
        missing = [passage.value for passage in Passage if passage not in shares]
        if missing:
            raise ValueError(f"{title}: no share for {', '.join(missing)}")
    figure = new_figure()
    panels = figure.subplots(1, len(surveys), sharey=True, squeeze=False)[0]
    highest = max(shares[passage] for _, shares in surveys for passage in Passage)
    for panel, (title, shares) in zip(panels, surveys, strict=True):
        percents = [_PERCENT * shares[passage] for passage in Passage]
        bars = panel.bar(
            [passage.value for passage in Passage],
            percents,
            width=_BAR_WIDTH,
            color=[getattr(palette.passages, passage.value) for passage in Passage],
        )
        _label_bars(panel, bars, [f"${percent:.1f}$" for percent in percents])
        panel.set_title(title)
        panel.set_ylim(0.0, _PERCENT * highest * (1.0 + _HEAD_ROOM))
        panel.tick_params(axis="x", length=0)
    panels[0].set_ylabel(r"share of paths $[\%]$")
    return figure


def plot_distinct_classes(
    surveys: Sequence[tuple[str, Mapping[int, int]]], palette: PlotPaletteConfig
) -> Figure:
    """Plots how many scenes have paths of 0, 1, 2, ... different homotopy classes.

    Args:
        surveys: For every scene set its title and, for every number of
            different classes among the paths of a scene, the number of such
            scenes. A scene that no planner seed solved has 0 classes.
        palette: Palette; scenes with several classes are drawn in its dark
            neutral colour, the others in its light one.

    Returns:
        The figure: one panel per scene set with a bar per number of classes
        and the count on top. The second line of a panel title states the
        number of scenes with ``SEVERAL_CLASSES`` or more classes, which is
        what the plot is about, and the label of the axis says what the bar
        at 0 is: the scenes that no planner seed solved.

    Raises:
        ValueError: If there is no scene set.
    """
    if not surveys:
        raise ValueError("there is no scene set to plot")
    figure = new_figure()
    panels = figure.subplots(1, len(surveys), sharey=True, squeeze=False)[0]
    most_classes = max((max(counts, default=0) for _, counts in surveys), default=0)
    numbers = list(range(max(most_classes, len(Passage)) + 1))
    highest = max((count for _, counts in surveys for count in counts.values()), default=0)
    for panel, (title, counts) in zip(panels, surveys, strict=True):
        scenes = [counts.get(number, 0) for number in numbers]
        bars = panel.bar(
            numbers,
            scenes,
            width=_BAR_WIDTH,
            color=[
                palette.neutral if number >= SEVERAL_CLASSES else palette.neutral_light
                for number in numbers
            ],
        )
        _label_bars(panel, bars, [f"${count}$" for count in scenes])
        several = sum(count for number, count in counts.items() if number >= SEVERAL_CLASSES)
        total = sum(counts.values())
        # The second line is what the plot is about.
        panel.set_title(
            f"{title}\n{several:,} of {total:,} scenes with "
            rf"${{\geq}}\,{SEVERAL_CLASSES}$ classes"
        )
        panel.set_xticks(numbers)
        panel.set_ylim(0.0, max(highest, 1) * (1.0 + _HEAD_ROOM))
        panel.tick_params(axis="x", length=0)
    panels[0].set_ylabel("scenes")
    figure.supxlabel(
        "number of different homotopy classes among the paths of a scene "
        "(0 = unsolved by every seed)",
        fontsize=matplotlib.rcParams["axes.labelsize"],
    )
    return figure


def _label_bars(panel: Axes, bars: BarContainer, labels: Sequence[str]) -> None:
    """Writes a label on top of every bar, in the colour of the text."""
    for bar, label in zip(bars, labels, strict=True):
        panel.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0.0, _LABEL_OFFSET),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=matplotlib.rcParams["xtick.labelsize"],
        )
