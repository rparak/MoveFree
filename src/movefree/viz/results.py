"""The figures of the results of phase 5, from plain numbers of the final report.

Each function takes numbers that ``scripts/plot_results.py`` reads from the
final report and the runs it names, and returns a figure in the plot style of
the project (``movefree.viz.plots``); it is drawn and saved inside
``plot_style``. The methods keep their colour in every figure
(``configs/viz/results.yaml``), and a legend names them, so that no mark is
told apart by its colour alone; its points also have a shape of their own:

* the success rate of every run on every scene set, with its Wilson interval;
* the distribution of the planning times of the runs, on a logarithmic axis;
* the mean time of every step of every method;
* the success rate of the learned methods along a column of their runs, such
  as the number of candidates or the size of the training set, with their
  median planning time where it is asked for;
* the stage at which IL-Hybrid ended its queries.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogLocator,
    NullFormatter,
    NullLocator,
    PercentFormatter,
)

from movefree.config import LEARNED_METHODS, METHODS, MethodColors, StageColors, display_name
from movefree.viz.plots import new_figure

METHOD_NAMES = {
    method: display_name(method, "cvae" if method in LEARNED_METHODS else None)
    for method in METHODS
}
"""The name of every method in the figures, whose learned runs are those of the CVAE."""

METHOD_MARKERS = {"rrt_connect": "o", "il": "s", "il_hybrid": "^"}
"""The shape of the points of every method, so that a method is not told by its colour alone."""

STAGES = ("check", "repair", "fallback")
"""The stages at which IL-Hybrid ends a query, in the order it tries them."""

_STAGE_NAMES = {"check": "candidate passed", "repair": "repaired", "fallback": "fallback"}
_PERCENT = 100.0
_MILLISECONDS = 1e3
# Size of a point [points]: about 8 pixels across on a figure at the width of the README.
_POINT_SIZE = 6.0
# Thickness of a whisker and the width of its caps [points].
_WHISKER_WIDTH = 1.0
_CAP_SIZE = 2.5
# The surface ring around a point that keeps overlapping points apart [points].
_POINT_RING = 0.8
# Distance between two methods in a panel of runs, in run positions.
_METHOD_GAP = 0.8
# Room below the lowest interval and above the highest of a panel of rates, as a
# share of the range of the panel.
_RATE_ROOM = 0.1
# Height of a figure with one row of panels [in], and of a row of the figure of steps.
_PANEL_HEIGHT = 2.9
_STEP_ROW_HEIGHT = 0.32
_STEP_HEIGHT_BASE = 1.0
# Spread of the points of the methods around the row of a step, in rows.
_STEP_SPREAD = 0.22
# Height of a bar of the figure of stages, and the height of a row [in].
_STAGE_BAR = 0.6
_STAGE_ROW_HEIGHT = 0.35
_STAGE_HEIGHT_BASE = 1.1
# The surface gap between two segments of a bar [points].
_SEGMENT_GAP = 1.5
# Decimals of a share in the text right of a bar of the figure of stages.
_SHARE_DECIMALS = 1
# Gap between the end of a bar of the figure of stages and its text [points].
_SHARES_OFFSET = 6.0
# A whole of percent, as a whole number, so that the shares sum to it exactly.
_WHOLE_PERCENT = 100
# Thickness of the line through the means of a curve [points], and that of an ECDF.
_CURVE_WIDTH = 1.5
_ECDF_WIDTH = 1.0
# The smallest range of an axis of rates that its room is a share of [percentage points].
_MIN_RATE_SPAN = 1.0
# Space above the first and below the last row of a figure of rows, in rows.
_ROW_PAD = 0.5
# The labelled ticks of a logarithmic axis, as multiples of a power of ten.
_LOG_TICKS = (1.0, 2.0, 5.0)
# Transparency of the points of single runs on a curve, under the line of the means.
_RUN_ALPHA = 0.55
# The line of the validation loss, against the solid line of the training loss.
_VALIDATION_STYLE = "--"
# The line that marks the selected epoch.
_SELECTED_STYLE = ":"
# The note in the panel of the losses of the training history.
_LOSS_NOTE = "losses not comparable\nbetween models"
# Where the note stands in the panel of the losses, in axes coordinates: right, a little
# below the middle of the height, clear of the selected-epoch line of the MSE model.
_LOSS_NOTE_PLACE = (0.97, 0.45)


@dataclass(frozen=True)
class RunRate:
    """The success rate of one run with its Wilson interval.

    Attributes:
        label: Short name of the run in a figure, such as its seed.
        method: Its method.
        count: Solved queries.
        total: Queries with a scene.
        low: Lower bound of the interval.
        high: Upper bound of the interval.
    """

    label: str
    method: str
    count: int
    total: int
    low: float
    high: float

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method: expected one of {list(METHODS)}, got {self.method!r}")
        if not (_is_count(self.count) and _is_count(self.total)):
            raise ValueError(f"{self.label}: the counts must be whole numbers")
        if self.total < 1 or not 0 <= self.count <= self.total:
            raise ValueError(f"{self.label}: {self.count} of {self.total} is not a rate")
        if not 0.0 <= self.low <= self.rate <= self.high <= 1.0:
            raise ValueError(f"{self.label}: the interval must hold the rate within [0, 1]")

    @property
    def rate(self) -> float:
        """The success rate."""
        return self.count / self.total


@dataclass(frozen=True)
class CurvePoint:
    """A run of a learned method at one value of the column of a curve.

    Attributes:
        x: The value of the column, scaled as the figure shows it.
        run: Its success rate.
        median_time: Its median planning time [s], where the figure shows it.
    """

    x: float
    run: RunRate
    median_time: float | None = None


def _is_count(value: object) -> bool:
    """Whether a value is a count: a whole number, not a truth value."""
    return isinstance(value, int) and not isinstance(value, bool)


def _color(colors: MethodColors, method: str) -> str:
    return getattr(colors, method)


def _legend(figure: Figure, colors: MethodColors, methods: Sequence[str]) -> None:
    """One legend for the methods of a figure, above its panels, in the order of the methods."""
    shown = [method for method in METHODS if method in methods]
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=METHOD_MARKERS[method],
            markersize=_POINT_SIZE,
            color=_color(colors, method),
            label=METHOD_NAMES[method],
        )
        for method in shown
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=len(handles))


def _plain_numbers(panel: Axes, axis: str) -> None:
    """Labels a logarithmic axis at 1, 2 and 5 times a power of ten, as plain numbers."""
    scale = getattr(panel, f"{axis}axis")
    scale.set_major_locator(LogLocator(base=10.0, subs=_LOG_TICKS))
    scale.set_major_formatter(FuncFormatter(lambda value, _: f"${value:g}$"))
    scale.set_minor_formatter(NullFormatter())


def _points_with_whiskers(
    panel: Axes,
    xs: Sequence[float],
    runs: Sequence[RunRate],
    color: str,
    alpha: float = 1.0,
) -> None:
    """Points at the success rates of runs [%] with whiskers to the bounds of their intervals."""
    rates = [_PERCENT * run.rate for run in runs]
    below = [_PERCENT * (run.rate - run.low) for run in runs]
    above = [_PERCENT * (run.high - run.rate) for run in runs]
    panel.errorbar(
        xs,
        rates,
        yerr=[below, above],
        linestyle="none",
        marker=METHOD_MARKERS[runs[0].method],
        markersize=_POINT_SIZE,
        markeredgewidth=_POINT_RING,
        markeredgecolor=matplotlib.rcParams["axes.facecolor"],
        color=color,
        ecolor=color,
        elinewidth=_WHISKER_WIDTH,
        capsize=_CAP_SIZE,
        alpha=alpha,
    )


def _rate_limits(runs: Sequence[RunRate]) -> tuple[float, float]:
    """The range of an axis of rates [%]: the intervals with room, from 0 at the least.

    The room above may pass 100 %, so that a point at 100 % is not cut.
    """
    low = min(run.low for run in runs) * _PERCENT
    high = max(run.high for run in runs) * _PERCENT
    room = max(high - low, _MIN_RATE_SPAN) * _RATE_ROOM
    return max(low - room, 0.0), high + room


def plot_success_rates(
    sets: Sequence[tuple[str, Sequence[RunRate]]],
    colors: MethodColors,
    note: str | None = None,
) -> Figure:
    """Plots the success rate of every run of every scene set with its Wilson interval.

    Args:
        sets: For every scene set its title and its runs, in the order in
            which they are shown; the runs of one method stand together.
        colors: Colour of each method.
        note: A note under the panels, in the grey of the axes, such as what
            the labels of the runs and the bars mean; none if ``None``.

    Returns:
        The figure: one panel per set, with a point per run at its rate and
        whiskers to the bounds of its interval and the label of the run below
        it; the runs of a method stand together, with a gap to the next.

    Raises:
        ValueError: If there is no set, or a set has no run.
    """
    if not sets:
        raise ValueError("there is no scene set to plot")
    for title, runs in sets:
        if not runs:
            raise ValueError(f"{title}: there is no run to plot")
    figure = new_figure(height=_PANEL_HEIGHT)
    panels = figure.subplots(1, len(sets), sharey=True, squeeze=False)[0]
    every = [run for _, runs in sets for run in runs]
    for panel, (title, runs) in zip(panels, sets, strict=True):
        positions, groups, position = [], {}, 0.0
        for index, run in enumerate(runs):
            if index and run.method != runs[index - 1].method:
                position += _METHOD_GAP
            positions.append(position)
            groups.setdefault(run.method, []).append(position)
            position += 1.0
        for method, places in groups.items():
            chosen = [run for run in runs if run.method == method]
            _points_with_whiskers(panel, places, chosen, _color(colors, method))
        panel.set_xticks(positions, [run.label for run in runs])
        panel.tick_params(axis="x", length=0)
        panel.set_xlim(-_METHOD_GAP, position - 1.0 + _METHOD_GAP)
        panel.set_title(title)
    panels[0].set_ylim(*_rate_limits(every))
    panels[0].set_ylabel(r"success rate $[\%]$")
    if note is not None:
        figure.supxlabel(
            note,
            fontsize=matplotlib.rcParams["xtick.labelsize"],
            color=matplotlib.rcParams["axes.edgecolor"],
        )
    _legend(figure, colors, [run.method for run in every])
    return figure


def plot_planning_time_ecdf(
    runs: Sequence[tuple[str, Sequence[float]]], colors: MethodColors
) -> Figure:
    """Plots the share of queries planned within a time, for every run.

    Args:
        runs: For every run its method and the planning times of its timed
            queries [s], solved or not.
        colors: Colour of each method.

    Returns:
        The figure: one step curve per run in the colour of its method, on a
        logarithmic axis of time [ms]; the runs of one method share a colour,
        named once in the legend.

    Raises:
        ValueError: If there is no run, a run has no time, or a time is not
            positive and finite.
    """
    if not runs:
        raise ValueError("there is no run to plot")
    for method, times in runs:
        if method not in METHODS:
            raise ValueError(f"method: expected one of {list(METHODS)}, got {method!r}")
        if not times or not all(math.isfinite(time) and time > 0.0 for time in times):
            raise ValueError(f"a run of {method} needs planning times that are positive")
    figure = new_figure(height=_PANEL_HEIGHT)
    panel = figure.subplots()
    for method, times in runs:
        panel.ecdf(
            [_MILLISECONDS * time for time in times],
            color=_color(colors, method),
            linewidth=_ECDF_WIDTH,
        )
    panel.set_xscale("log")
    _plain_numbers(panel, "x")
    panel.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, symbol=""))
    panel.set_ylim(0.0, 1.0)
    # A grid on both axes where the style has one; the dark style has none.
    panel.grid(visible=matplotlib.rcParams["axes.grid"], axis="both")
    panel.set_xlabel(r"planning time $[\mathrm{ms}]$")
    panel.set_ylabel(r"queries planned within it $[\%]$")
    _legend(figure, colors, [method for method, _ in runs])
    return figure


def plot_step_times(
    steps: Sequence[tuple[str, Mapping[str, float]]], colors: MethodColors
) -> Figure:
    """Plots the mean time of every step of every method.

    Args:
        steps: For every step, from top to bottom, its name and the mean time
            of the step [s] of every method that has it.
        colors: Colour of each method.

    Returns:
        The figure: a row per step with a point per method at its mean time,
        on a logarithmic axis [ms]; a step that a method has not is left out
        of its row.

    Raises:
        ValueError: If there is no step, no time, or a time is not positive
            and finite.
    """
    if not steps or not any(times for _, times in steps):
        raise ValueError("there is no step time to plot")
    for name, times in steps:
        for method, time in times.items():
            if method not in METHODS:
                raise ValueError(f"method: expected one of {list(METHODS)}, got {method!r}")
            if not (math.isfinite(time) and time > 0.0):
                raise ValueError(f"{name}: the time of {method} must be positive, got {time}")
    height = _STEP_HEIGHT_BASE + _STEP_ROW_HEIGHT * len(steps)
    figure = new_figure(height=height)
    panel = figure.subplots()
    shown = [method for method in METHODS if any(method in times for _, times in steps)]
    offsets = {
        method: _STEP_SPREAD * (index - (len(shown) - 1) / 2.0)
        for index, method in enumerate(shown)
    }
    for row, (_, times) in enumerate(steps):
        for method, time in times.items():
            panel.plot(
                _MILLISECONDS * time,
                row + offsets[method],
                linestyle="none",
                marker=METHOD_MARKERS[method],
                markersize=_POINT_SIZE,
                markeredgewidth=_POINT_RING,
                markeredgecolor=matplotlib.rcParams["axes.facecolor"],
                color=_color(colors, method),
            )
    panel.set_yticks(range(len(steps)), [name for name, _ in steps])
    panel.set_ylim(len(steps) - 1 + _ROW_PAD, -_ROW_PAD)
    panel.tick_params(axis="y", length=0)
    panel.set_xscale("log")
    _plain_numbers(panel, "x")
    # A grid along the times where the style has one; the dark style has none.
    panel.grid(visible=matplotlib.rcParams["axes.grid"], axis="x")
    panel.grid(visible=False, axis="y")
    panel.set_xlabel(r"mean time of the step per query $[\mathrm{ms}]$")
    _legend(figure, colors, shown)
    return figure


def plot_rate_curve(
    curves: Sequence[tuple[str, Sequence[CurvePoint]]],
    colors: MethodColors,
    *,
    label: str,
    log_scale: bool,
    with_time: bool,
) -> Figure:
    """Plots the success rate of the learned methods along a column of their runs.

    Args:
        curves: For every method its runs, each at the value of the column.
        colors: Colour of each method.
        label: Label of the axis of the column.
        log_scale: Whether that axis is logarithmic.
        with_time: Whether a second panel shows the median planning time of
            every run, which then every run must have.

    Returns:
        The figure: a point per run with whiskers to the bounds of its Wilson
        interval, light, and a line through the mean rate of the runs at every
        value; with the time, a second panel with the median planning time of
        every run [ms] and a line through their mean, on a logarithmic axis.

    Raises:
        ValueError: If there is no curve, a curve is not of a learned method,
            is given twice, has no run or a run of another method, a value of
            the column is not finite (or not positive on a logarithmic axis),
            or a time is missing, not finite or not positive.
    """
    if not curves or not all(points for _, points in curves):
        raise ValueError("every curve needs at least one run")
    methods = [method for method, _ in curves]
    if len(set(methods)) != len(methods):
        raise ValueError(f"a method has two curves: {methods}")
    for method, points in curves:
        if method not in LEARNED_METHODS:
            raise ValueError(f"method: expected one of {list(LEARNED_METHODS)}, got {method!r}")
        if any(point.run.method != method for point in points):
            raise ValueError(f"the curve of {method} holds a run of another method")
        for point in points:
            if not math.isfinite(point.x) or (log_scale and point.x <= 0.0):
                raise ValueError(f"{point.run.label}: {point.x} cannot be shown on the axis")
            if with_time and not (
                point.median_time is not None
                and math.isfinite(point.median_time)
                and point.median_time > 0.0
            ):
                raise ValueError(f"{point.run.label}: the median planning time must be positive")
    figure = new_figure(height=_PANEL_HEIGHT)
    panels = figure.subplots(1, 2 if with_time else 1, squeeze=False)[0]
    values = sorted({point.x for _, points in curves for point in points})
    for method, points in curves:
        color = _color(colors, method)
        _points_with_whiskers(
            panels[0], [point.x for point in points], [p.run for p in points], color, _RUN_ALPHA
        )
        xs = sorted({point.x for point in points})
        means = [_PERCENT * _mean([point.run.rate for point in points if point.x == x]) for x in xs]
        panels[0].plot(xs, means, color=color, linewidth=_CURVE_WIDTH)
        if with_time:
            times = [_MILLISECONDS * point.median_time for point in points]
            panels[1].plot(
                [point.x for point in points],
                times,
                linestyle="none",
                marker=METHOD_MARKERS[method],
                markersize=_POINT_SIZE,
                markeredgewidth=_POINT_RING,
                markeredgecolor=matplotlib.rcParams["axes.facecolor"],
                color=color,
                alpha=_RUN_ALPHA,
            )
            mean_times = [
                _MILLISECONDS * _mean([p.median_time for p in points if p.x == x]) for x in xs
            ]
            panels[1].plot(xs, mean_times, color=color, linewidth=_CURVE_WIDTH)
    panels[0].set_ylim(*_rate_limits([point.run for _, points in curves for point in points]))
    panels[0].set_ylabel(r"success rate $[\%]$")
    if with_time:
        panels[1].set_yscale("log")
        _plain_numbers(panels[1], "y")
        panels[1].set_ylabel(r"median planning time $[\mathrm{ms}]$")
    for panel in panels:
        if log_scale:
            panel.set_xscale("log")
        panel.xaxis.set_major_locator(FixedLocator(values))
        panel.xaxis.set_minor_locator(NullLocator())
        panel.set_xticklabels([f"{value:g}" for value in values])
        panel.set_xlabel(label)
    _legend(figure, colors, [method for method, _ in curves])
    return figure


def rounded_shares(counts: Sequence[int], decimals: int) -> list[float]:
    """Rounds the shares of counts in percent so that they sum to exactly 100.

    Every share is rounded down to its decimals, and the units of the last
    decimal still missing go to the shares with the largest remainders, the
    first of equal ones first (the largest-remainder method). No share moves
    by a full unit of its last decimal.

    Args:
        counts: The counts, whole numbers, not all zero, none negative.
        decimals: Decimals of a share, a whole number, not negative.

    Returns:
        The shares [%], in the order of the counts, summing to 100.

    Raises:
        ValueError: If a count is not a whole number, negative, or all are
            zero, or decimals is not a whole number or negative.
    """
    if not _is_count(decimals) or decimals < 0:
        raise ValueError(f"expected a whole number of decimals, not negative, got {decimals!r}")
    if any(not _is_count(count) or count < 0 for count in counts) or not sum(counts):
        raise ValueError("expected counts that are whole numbers, not negative and not all zero")
    units = _WHOLE_PERCENT * 10**decimals
    total = sum(counts)
    floors = [count * units // total for count in counts]
    order = sorted(range(len(counts)), key=lambda index: -(counts[index] * units % total))
    for index in order[: units - sum(floors)]:
        floors[index] += 1
    return [value / 10**decimals for value in floors]


def plot_stage_shares(runs: Sequence[tuple[str, Mapping[str, int]]], colors: StageColors) -> Figure:
    """Plots the share of the queries of every run of IL-Hybrid that ended at each stage.

    Args:
        runs: For every run, from top to bottom, its name and the number of
            its queries that ended at every stage of ``STAGES``.
        colors: Colour of each stage, light to dark in the order of the stages.

    Returns:
        The figure: a bar of 100 % per run, split into the stages in their
        order with a gap of the surface between them, the shares of every stage
        right of the bar in the order of the legend (``rounded_shares``), and a
        legend that names the stages.

    Raises:
        ValueError: If there is no run, a run lacks a stage, a count is not
            a whole number or negative, or a run has no query.
    """
    if not runs:
        raise ValueError("there is no run to plot")
    for name, counts in runs:
        if set(counts) != set(STAGES) or any(
            not _is_count(count) or count < 0 for count in counts.values()
        ):
            raise ValueError(f"{name}: expected a count of queries for each of {list(STAGES)}")
        if not sum(counts.values()):
            raise ValueError(f"{name}: there is no query")
    height = _STAGE_HEIGHT_BASE + _STAGE_ROW_HEIGHT * len(runs)
    figure = new_figure(height=height)
    panel = figure.subplots()
    surface = matplotlib.rcParams["axes.facecolor"]
    for row, (_, counts) in enumerate(runs):
        total = sum(counts.values())
        left = 0.0
        for stage in STAGES:
            share = counts[stage] / total
            if share > 0.0:
                panel.barh(
                    row,
                    _PERCENT * share,
                    left=_PERCENT * left,
                    height=_STAGE_BAR,
                    color=getattr(colors, stage),
                    edgecolor=surface,
                    linewidth=_SEGMENT_GAP,
                )
            left += share
        shares = rounded_shares([counts[stage] for stage in STAGES], _SHARE_DECIMALS)
        panel.annotate(
            "$" + r" \cdot ".join(f"{value:.{_SHARE_DECIMALS}f}" for value in shares) + r"\,\%$",
            (1.0, row),
            xycoords=("axes fraction", "data"),
            xytext=(_SHARES_OFFSET, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=matplotlib.rcParams["xtick.labelsize"],
        )
    panel.set_yticks(range(len(runs)), [name for name, _ in runs])
    panel.set_ylim(len(runs) - 1 + _ROW_PAD, -_ROW_PAD)
    panel.tick_params(axis="y", length=0)
    panel.set_xlim(0.0, _PERCENT)
    panel.grid(visible=False, axis="both")
    panel.set_xlabel(r"share of the queries $[\%]$")
    figure.legend(
        handles=[
            Patch(color=getattr(colors, stage), label=_STAGE_NAMES[stage]) for stage in STAGES
        ],
        loc="outside upper center",
        ncols=len(STAGES),
    )
    return figure


def _mean(values: Sequence[float | None]) -> float:
    present = [value for value in values if value is not None]
    return sum(present) / len(present)


@dataclass(frozen=True, eq=False)
class TrainingHistory:
    """What a training run recorded over its epochs, for the figure of the training.

    Attributes:
        label: Name of the model in the figure.
        color: Its colour, hex.
        epochs: The epochs, from 1.
        train_loss: The training loss of every epoch, in normalized units.
        validation_loss: The validation loss of every epoch, in normalized units.
        validation_epochs: The epochs with a validation pass.
        any_of_n: The any-of-N success rate of every validation pass, within [0, 1].
        samples: N, the candidates per scene of the validation.
        selected_epoch: The epoch of the stored model.
    """

    label: str
    color: str
    epochs: np.ndarray
    train_loss: np.ndarray
    validation_loss: np.ndarray
    validation_epochs: np.ndarray
    any_of_n: np.ndarray
    samples: int
    selected_epoch: int

    def __post_init__(self) -> None:
        if not len(self.epochs) == len(self.train_loss) == len(self.validation_loss) > 0:
            raise ValueError(f"{self.label}: every epoch needs a training and a validation loss")
        if len(self.validation_epochs) != len(self.any_of_n) or not len(self.any_of_n):
            raise ValueError(f"{self.label}: every validation pass needs a rate")
        losses = np.concatenate([self.train_loss, self.validation_loss])
        if not (np.isfinite(losses).all() and (losses > 0.0).all()):
            raise ValueError(f"{self.label}: a loss must be positive and finite on a log axis")
        if not ((self.any_of_n >= 0.0) & (self.any_of_n <= 1.0)).all():
            raise ValueError(f"{self.label}: a rate must lie within [0, 1]")
        if not set(self.validation_epochs.tolist()) <= set(self.epochs.tolist()):
            raise ValueError(f"{self.label}: every validation pass needs an epoch")
        if self.selected_epoch not in set(self.validation_epochs.tolist()):
            raise ValueError(f"{self.label}: the selected epoch has no validation pass")


def plot_training_history(histories: Sequence[TrainingHistory]) -> Figure:
    """Plots the losses and the any-of-N success rate of training runs over their epochs.

    Args:
        histories: The training runs, one per model; all with the same N.

    Returns:
        The figure: on the left the training loss (solid) and the validation
        loss (dashed) on a logarithmic axis, with a note that the losses of
        different models are not comparable; on the right the any-of-N
        success rate of every validation pass. The selected epoch of each
        model is ringed on its own curves, its validation loss and its rate,
        and a dotted line in its colour runs from each ring toward the better
        end of the axis (down for the loss, up for the rate), so that it stays
        clear of the curves on the other side of the ring.

    Raises:
        ValueError: If there is no run, or the runs differ in N.
    """
    if not histories:
        raise ValueError("there is no training run to plot")
    samples = {history.samples for history in histories}
    if len(samples) != 1:
        raise ValueError(f"the runs must share N, got {sorted(samples)}")
    figure = new_figure(height=_PANEL_HEIGHT)
    losses, rates = figure.subplots(1, 2)
    for history in histories:
        losses.plot(history.epochs, history.train_loss, color=history.color, linewidth=_CURVE_WIDTH)
        losses.plot(
            history.epochs,
            history.validation_loss,
            color=history.color,
            linewidth=_CURVE_WIDTH,
            linestyle=_VALIDATION_STYLE,
        )
        rates.plot(
            history.validation_epochs,
            _PERCENT * history.any_of_n,
            color=history.color,
            linewidth=_CURVE_WIDTH,
            marker=METHOD_MARKERS["il"],
            markersize=_POINT_SIZE / 2,
        )
    losses.set_yscale("log")
    # The limits of the curves alone, fixed before the marks of the selected epochs,
    # each of which runs to an edge of its panel.
    for panel in (losses, rates):
        panel.set_ylim(*panel.get_ylim())
    for history in histories:
        chosen = list(history.validation_epochs).index(history.selected_epoch)
        epoch = list(history.epochs).index(history.selected_epoch)
        loss = history.validation_loss[epoch]
        rate = _PERCENT * history.any_of_n[chosen]
        # Better is a lower loss and a higher rate.
        for panel, value, edge in (
            (losses, loss, losses.get_ylim()[0]),
            (rates, rate, rates.get_ylim()[1]),
        ):
            panel.vlines(
                history.selected_epoch,
                min(value, edge),
                max(value, edge),
                color=history.color,
                linewidth=_ECDF_WIDTH,
                linestyle=_SELECTED_STYLE,
            )
            panel.plot(
                history.selected_epoch,
                value,
                linestyle="none",
                marker="o",
                markersize=_POINT_SIZE * 2,
                markerfacecolor="none",
                markeredgecolor=history.color,
                markeredgewidth=_CURVE_WIDTH,
            )
    losses.set_xlabel("epoch")
    losses.set_ylabel("loss (normalized)")
    # The note and the keys of the line styles belong to no model: in the grey of the
    # axes of the style.
    muted = matplotlib.rcParams["axes.edgecolor"]
    losses.text(
        *_LOSS_NOTE_PLACE,
        _LOSS_NOTE,
        transform=losses.transAxes,
        ha="right",
        va="center",
        color=muted,
        fontsize=matplotlib.rcParams["xtick.labelsize"],
    )
    rates.set_xlabel("epoch")
    rates.set_ylabel(f"validation success,\nany of {samples.pop()} candidates $[\\%]$")
    rates.yaxis.set_major_formatter(PercentFormatter(decimals=0, symbol=""))
    handles = [
        Line2D([], [], color=history.color, linewidth=_CURVE_WIDTH, label=history.label)
        for history in histories
    ]
    key = muted
    handles += [
        Line2D([], [], color=key, linewidth=_CURVE_WIDTH, label="training loss"),
        Line2D(
            [],
            [],
            color=key,
            linewidth=_CURVE_WIDTH,
            linestyle=_VALIDATION_STYLE,
            label="validation loss",
        ),
        Line2D(
            [],
            [],
            color=key,
            linewidth=_ECDF_WIDTH,
            linestyle=_SELECTED_STYLE,
            # A smaller ring than in the panels, to fit the height of a legend row.
            marker="o",
            markersize=_POINT_SIZE,
            markerfacecolor="none",
            markeredgecolor=key,
            label="selected epoch",
        ),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    return figure


QUALITY_METRICS = (
    ("duration", r"trajectory duration $[\mathrm{s}]$"),
    ("tcp_length", r"TCP path length $[\mathrm{m}]$"),
)
"""The numbers of the figure of the path quality, one row of panels each, with their axis label."""

_QUALITY_STAGE_NAMES = {
    "check": "candidate passed\n(MoveFree-IL path)",
    "repair": "repaired",
    "fallback": "fell back\n(RRT-Connect path)",
}
# Height of the figure of the path quality [in]: one row of panels per number.
_QUALITY_HEIGHT = 3.6
# Distance of the two methods from the middle of a row, in rows.
_QUALITY_SPREAD = 0.16
# The tick at the end of the line from the median to the high percentile.
_QUALITY_CAP = "|"
# Where the count of a row stands: above the points of the row, in rows.
_QUALITY_COUNT_LIFT = 0.38
# The end of the axis of a row of panels, as a multiple of its largest high percentile.
_QUALITY_ROOM = 1.08
# The space between two panels of a row, as a share of the width of a panel.
_QUALITY_PANEL_GAP = 0.08


@dataclass(frozen=True)
class QualityRow:
    """One stage of MoveFree-IL-Hybrid in the figure of the path quality.

    Attributes:
        stage: The stage, one of ``STAGES``.
        queries: The number of paired queries that ended at the stage, as a
            mean over the pairings of the set.
        values: For every method, for every number of ``QUALITY_METRICS``, its
            median and its high percentile on these queries.
    """

    stage: str
    queries: float
    values: Mapping[str, Mapping[str, tuple[float, float]]]

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"stage: expected one of {list(STAGES)}, got {self.stage!r}")
        if not self.queries > 0.0:
            raise ValueError(f"{self.stage}: a row needs paired queries, got {self.queries}")
        for method, numbers in self.values.items():
            if method not in METHODS:
                raise ValueError(f"method: expected one of {list(METHODS)}, got {method!r}")
            for metric, _ in QUALITY_METRICS:
                median, high = numbers[metric]
                if not (math.isfinite(median) and math.isfinite(high) and 0.0 <= median <= high):
                    raise ValueError(
                        f"{self.stage}, {method}, {metric}: the median {median} and the high "
                        f"percentile {high} must be finite, with the median not above it"
                    )


def plot_path_quality(
    sets: Sequence[tuple[str, Sequence[QualityRow]]],
    colors: MethodColors,
    *,
    percentile: float,
) -> Figure:
    """Plots the path quality of RRT-Connect and MoveFree-IL-Hybrid on paired queries.

    Args:
        sets: For every scene set, one column of panels, its title and its rows.
        colors: Colour of each method.
        percentile: The high percentile of the rows, such as 95, for the key.

    Returns:
        The figure: a row of panels per number of ``QUALITY_METRICS``, with
        one axis title, and a column per set; in each panel, a row per stage
        of MoveFree-IL-Hybrid in the order of ``STAGES``, labelled with its
        number of paired queries, and for each method a marker at the median
        with a bar up to the high percentile. A key next to the legend says so.

    Raises:
        ValueError: If there is no set, a set has no row, or rows repeat a stage.
    """
    if not sets or not all(rows for _, rows in sets):
        raise ValueError("every set of the figure of the path quality needs a row")
    for title, rows in sets:
        stages = [row.stage for row in rows]
        if len(set(stages)) != len(stages):
            raise ValueError(f"{title}: a stage is shown twice")
    figure = new_figure(height=_QUALITY_HEIGHT)
    figure.get_layout_engine().set(wspace=_QUALITY_PANEL_GAP)
    present = {method for _, rows in sets for row in rows for method in row.values}
    methods = [method for method in METHODS if method in present]
    offsets = {
        method: _QUALITY_SPREAD * (index - (len(methods) - 1) / 2.0)
        for index, method in enumerate(methods)
    }
    surface = matplotlib.rcParams["axes.facecolor"]
    muted = matplotlib.rcParams["axes.edgecolor"]
    rows_of_figure = figure.subfigures(len(QUALITY_METRICS), 1)
    for line, ((metric, label), part) in enumerate(
        zip(QUALITY_METRICS, rows_of_figure, strict=True)
    ):
        panels = part.subplots(1, len(sets), squeeze=False, sharey=True, sharex=True)[0]
        for panel, (title, rows) in zip(panels, sets, strict=True):
            by_stage = {row.stage: row for row in rows}
            for position, stage in enumerate(STAGES):
                row = by_stage.get(stage)
                if row is None:
                    continue
                for method, numbers in row.values.items():
                    median, top = numbers[metric]
                    y = position + offsets[method]
                    color = _color(colors, method)
                    panel.plot(
                        [median, top],
                        [y, y],
                        color=color,
                        linewidth=_WHISKER_WIDTH,
                        marker=_QUALITY_CAP,
                        markevery=[1],
                        markersize=_POINT_SIZE,
                    )
                    panel.plot(
                        median,
                        y,
                        linestyle="none",
                        marker=METHOD_MARKERS[method],
                        markersize=_POINT_SIZE,
                        markeredgewidth=_POINT_RING,
                        markeredgecolor=surface,
                        color=color,
                    )
                panel.annotate(
                    f"$n = {row.queries:.0f}$",
                    (1.0, position - _QUALITY_COUNT_LIFT),
                    xycoords=("axes fraction", "data"),
                    ha="right",
                    va="center",
                    fontsize=matplotlib.rcParams["xtick.labelsize"],
                    color=muted,
                )
            panel.set_ylim(len(STAGES) - 1 + _ROW_PAD, -_ROW_PAD)
            panel.tick_params(axis="y", length=0)
            panel.grid(visible=matplotlib.rcParams["axes.grid"], axis="x")
            panel.grid(visible=False, axis="y")
            if line == 0:
                panel.set_title(title)
        # The panels of a row share their axis, from 0 to past the largest high percentile.
        largest = max(
            numbers[metric][1]
            for _, rows in sets
            for row in rows
            for numbers in row.values.values()
        )
        panels[0].set_xlim(0.0, _QUALITY_ROOM * largest)
        panels[0].set_yticks(range(len(STAGES)), [_QUALITY_STAGE_NAMES[stage] for stage in STAGES])
        part.supxlabel(label, fontsize=matplotlib.rcParams["axes.labelsize"])
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=METHOD_MARKERS[method],
            markersize=_POINT_SIZE,
            color=_color(colors, method),
            label=METHOD_NAMES[method],
        )
        for method in methods
    ]
    # The key above the methods: on one line with them it is wider than the figure.
    legend = figure.legend(
        handles=handles,
        loc="outside upper center",
        ncols=len(handles),
        title=rf"marker: median $\cdot$ bar: up to the {percentile:g}th percentile",
        title_fontsize=matplotlib.rcParams["xtick.labelsize"],
    )
    legend.get_title().set_color(muted)
    return figure
