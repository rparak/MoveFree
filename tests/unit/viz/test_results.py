"""Tests of the figures of the results of phase 5; no display and no TeX needed."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.text import Text

from movefree.config import MethodColors, StageColors
from movefree.learning import rate_with_interval
from movefree.viz.plots import plot_style, save_figure
from movefree.viz.results import (
    METHOD_MARKERS,
    CurvePoint,
    QualityRow,
    RunRate,
    TrainingHistory,
    plot_path_quality,
    plot_planning_time_ecdf,
    plot_rate_curve,
    plot_stage_shares,
    plot_step_times,
    plot_success_rates,
    plot_training_history,
    rounded_shares,
)

COLORS = MethodColors(rrt_connect="#257de0", il="#f47230", il_hybrid="#00b894")
STAGES = StageColors(check="#36c4a0", repair="#008f73", fallback="#005446")


def rate(label: str, method: str, count: int, total: int = 1000) -> RunRate:
    low, high = rate_with_interval(count, total, 0.95)["interval"]
    return RunRate(label, method, count, total, low, high)


def legend_labels(figure: Figure) -> list[str]:
    (legend,) = figure.legends
    return [text.get_text() for text in legend.get_texts()]


def test_a_run_rate_must_be_a_rate_inside_its_interval() -> None:
    assert rate("s0", "il", 850).rate == 0.85
    with pytest.raises(ValueError, match="expected one of"):
        RunRate("s0", "prm", 1, 2, 0.1, 0.9)
    with pytest.raises(ValueError, match="is not a rate"):
        RunRate("s0", "il", 3, 2, 0.1, 0.9)
    with pytest.raises(ValueError, match="must hold the rate"):
        RunRate("s0", "il", 1, 2, 0.6, 0.9)
    with pytest.raises(ValueError, match="whole numbers"):
        RunRate("s0", "il", 1.0, 2, 0.1, 0.9)


def test_success_rates_show_every_run_of_every_set_by_its_method() -> None:
    final = [rate("p0", "rrt_connect", 1000), rate("s0", "il", 850), rate("s0", "il_hybrid", 995)]
    ood = [rate("p0", "rrt_connect", 980), rate("s0", "il_hybrid", 960)]

    with plot_style():
        figure = plot_success_rates([("final test", final), ("OOD place", ood)], COLORS)

    panels = figure.axes
    assert [panel.get_title() for panel in panels] == ["final test", "OOD place"]
    assert [label.get_text() for label in panels[0].get_xticklabels()] == ["p0", "s0", "s0"]
    # One mark per run, in the colour and shape of its method.
    marks = [line for line in panels[0].lines if line.get_marker() != "_"]
    assert [to_hex(line.get_color()) for line in marks] == ["#257de0", "#f47230", "#00b894"]
    assert [line.get_marker() for line in marks] == [
        METHOD_MARKERS[method] for method in ("rrt_connect", "il", "il_hybrid")
    ]
    assert legend_labels(figure) == [
        "RRT-Connect (baseline)",
        "MoveFree-IL (CVAE)",
        "MoveFree-IL-Hybrid (CVAE)",
    ]
    # A point at 100 % is not cut, and the axes are shared.
    low, high = panels[0].get_ylim()
    assert high > 100.0 and low < 85.0
    assert panels[1].get_ylim() == (low, high)
    # The whiskers end at the bounds of the interval, also for a skewed one.
    skewed = rate("s0", "il", 1, 20)
    with plot_style():
        single = plot_success_rates([("skewed", [skewed])], COLORS)
    (whiskers,) = [c for c in single.axes[0].collections if len(c.get_segments())]
    ((_, bottom), (_, top)) = whiskers.get_segments()[0]
    assert (bottom, top) == pytest.approx((100.0 * skewed.low, 100.0 * skewed.high))
    assert top - 100.0 * skewed.rate > 2.0 * (100.0 * skewed.rate - bottom)
    # No note unless one is given; a given note stands under the panels, in the grey
    # of the axes.
    assert figure.get_supxlabel() == ""
    with plot_style():
        noted = plot_success_rates([("skewed", [skewed])], COLORS, "p: planner seed")
        grey = to_hex(matplotlib.rcParams["axes.edgecolor"])
        size = matplotlib.rcParams["xtick.labelsize"]
    assert noted.get_supxlabel() == "p: planner seed"
    (text,) = [t for t in noted.findobj(Text) if t.get_text() == "p: planner seed"]
    assert to_hex(text.get_color()) == grey
    assert text.get_fontsize() == pytest.approx(size)
    with pytest.raises(ValueError, match="no scene set"):
        plot_success_rates([], COLORS)
    with pytest.raises(ValueError, match="no run"):
        plot_success_rates([("empty", [])], COLORS)


def test_planning_times_are_one_curve_per_run_on_a_logarithmic_axis() -> None:
    runs = [("rrt_connect", [0.2, 0.3, 0.5]), ("rrt_connect", [0.25]), ("il_hybrid", [0.01, 0.02])]

    with plot_style():
        figure = plot_planning_time_ecdf(runs, COLORS)

    (panel,) = figure.axes
    assert panel.get_xscale() == "log"
    assert len(panel.lines) == len(runs)
    # In milliseconds, in the colour of the method; the legend names each method once.
    assert max(panel.lines[0].get_xdata()) == pytest.approx(500.0)
    assert [to_hex(line.get_color()) for line in panel.lines] == [
        "#257de0",
        "#257de0",
        "#00b894",
    ]
    assert legend_labels(figure) == ["RRT-Connect (baseline)", "MoveFree-IL-Hybrid (CVAE)"]
    with pytest.raises(ValueError, match="positive"):
        plot_planning_time_ecdf([("il", [0.0])], COLORS)
    with pytest.raises(ValueError, match="expected one of"):
        plot_planning_time_ecdf([("prm", [0.1])], COLORS)


def test_step_times_are_a_row_per_step_with_a_point_per_method() -> None:
    steps = [
        ("search", {"rrt_connect": 0.08}),
        ("check", {"il": 0.02, "il_hybrid": 0.017}),
        ("post-processing", {"rrt_connect": 0.03, "il": 0.034, "il_hybrid": 0.034}),
    ]

    with plot_style():
        figure = plot_step_times(steps, COLORS)

    (panel,) = figure.axes
    assert [label.get_text() for label in panel.get_yticklabels()] == [
        "search",
        "check",
        "post-processing",
    ]
    assert len(panel.lines) == 6
    # Every method in its colour, the methods of a row apart, around the row.
    row = {to_hex(line.get_color()): line.get_ydata()[0] for line in panel.lines[3:]}
    assert set(row) == {"#257de0", "#f47230", "#00b894"}
    assert row["#257de0"] < row["#f47230"] < row["#00b894"]
    assert sum(row.values()) / 3.0 == pytest.approx(2.0)
    assert [to_hex(line.get_color()) for line in panel.lines[1:3]] == [
        "#f47230",
        "#00b894",
    ]  # The first step on top.
    bottom, top = panel.get_ylim()
    assert top < bottom
    assert panel.get_xscale() == "log"
    with pytest.raises(ValueError, match="must be positive"):
        plot_step_times([("repair", {"il_hybrid": 0.0})], COLORS)
    with pytest.raises(ValueError, match="no step time"):
        plot_step_times([("repair", {})], COLORS)


def curve(method: str, with_time: bool) -> list[CurvePoint]:
    return [
        CurvePoint(n, rate(f"s{seed}", method, 800 + n + seed), 0.001 * n if with_time else None)
        for n in (8, 16, 32)
        for seed in (0, 1)
    ]


def test_a_rate_curve_has_a_point_per_run_and_a_line_through_the_means() -> None:
    curves = [("il", curve("il", True)), ("il_hybrid", curve("il_hybrid", True))]

    with plot_style():
        figure = plot_rate_curve(curves, COLORS, label="$N$", log_scale=True, with_time=True)
        single = plot_rate_curve(curves, COLORS, label="$N$", log_scale=False, with_time=False)

    rates, times = figure.axes
    assert rates.get_xscale() == "log" and times.get_yscale() == "log"
    assert [tick.get_text() for tick in rates.get_xticklabels()] == ["8", "16", "32"]
    means = [line for line in rates.lines if line.get_linestyle() == "-"]
    (pure, _) = means
    # The mean of the two seeds at every N, in percent.
    assert list(pure.get_ydata()) == pytest.approx([80.85, 81.65, 83.25])
    assert legend_labels(figure) == ["MoveFree-IL (CVAE)", "MoveFree-IL-Hybrid (CVAE)"]
    # The line through the mean median planning times, in milliseconds.
    (pure_time, _) = [line for line in times.lines if line.get_linestyle() == "-"]
    assert list(pure_time.get_ydata()) == pytest.approx([8.0, 16.0, 32.0])
    assert len(single.axes) == 1
    with pytest.raises(ValueError, match="median planning time"):
        plot_rate_curve(
            [("il", curve("il", False))], COLORS, label="N", log_scale=False, with_time=True
        )
    with pytest.raises(ValueError, match="at least one run"):
        plot_rate_curve([("il", [])], COLORS, label="N", log_scale=False, with_time=False)


@pytest.mark.parametrize(
    ("curves", "log_scale", "message"),
    [
        ([("il", curve("il_hybrid", True))], False, "a run of another method"),
        ([("il", curve("il", True)), ("il", curve("il", True))], False, "two curves"),
        ([("rrt_connect", curve("rrt_connect", True))], False, "expected one of"),
        ([("il", [CurvePoint(0.0, rate("s0", "il", 900), 0.01)])], True, "cannot be shown"),
        (
            [("il", [CurvePoint(math.inf, rate("s0", "il", 900), 0.01)])],
            False,
            "cannot be shown",
        ),
        ([("il", [CurvePoint(8.0, rate("s0", "il", 900), math.inf)])], False, "must be positive"),
    ],
)
def test_a_curve_that_would_be_drawn_wrongly_is_refused(
    curves: list, log_scale: bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        plot_rate_curve(curves, COLORS, label="N", log_scale=log_scale, with_time=True)


def test_stage_shares_split_a_bar_per_run_and_write_every_share_right_of_it() -> None:
    runs = [
        ("s0", {"check": 700, "repair": 221, "fallback": 79}),
        ("s1", {"check": 900, "repair": 100, "fallback": 0}),
        ("s2", {"check": 1, "repair": 1, "fallback": 1}),
    ]

    with plot_style():
        figure = plot_stage_shares(runs, STAGES)

    (panel,) = figure.axes
    # A segment per stage with queries; no segment of width 0.
    assert len(panel.patches) == 8
    assert [to_hex(patch.get_facecolor()) for patch in panel.patches[:3]] == [
        "#36c4a0",
        "#008f73",
        "#005446",
    ]
    # No label inside a bar, however wide its segment: one text per row, right of the
    # bar, with all three shares in the order of the legend, a share of 0 included and
    # the shares of a third rounded so that they sum to 100.
    assert [text.get_text() for text in panel.texts] == [
        r"$70.0 \cdot 22.1 \cdot 7.9\,\%$",
        r"$90.0 \cdot 10.0 \cdot 0.0\,\%$",
        r"$33.4 \cdot 33.3 \cdot 33.3\,\%$",
    ]
    assert [text.xy[1] for text in panel.texts] == [0, 1, 2]
    # Every text lies right of the bars, outside the panel, and inside the figure.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for text in panel.texts:
        assert text.xycoords == ("axes fraction", "data")
        extent = text.get_window_extent(renderer)
        assert extent.x0 > panel.get_window_extent(renderer).x1
        assert extent.x1 <= figure.bbox.x1
    assert legend_labels(figure) == ["candidate passed", "repaired", "fallback"]
    with pytest.raises(ValueError, match="expected a count"):
        plot_stage_shares([("s0", {"check": 1})], STAGES)
    with pytest.raises(ValueError, match="expected a count"):
        plot_stage_shares([("s0", {"check": 0.5, "repair": 0, "fallback": 0})], STAGES)
    with pytest.raises(ValueError, match="no query"):
        plot_stage_shares([("s0", {"check": 0, "repair": 0, "fallback": 0})], STAGES)


@pytest.mark.parametrize(
    ("counts", "decimals", "shares"),
    [
        ([871, 83, 46], 1, [87.1, 8.3, 4.6]),
        ([1, 1, 1], 1, [33.4, 33.3, 33.3]),
        ([2, 1], 0, [67.0, 33.0]),
        ([1, 0, 0], 1, [100.0, 0.0, 0.0]),
        ([1, 2, 3, 4, 5, 6], 1, [4.8, 9.5, 14.3, 19.0, 23.8, 28.6]),
        ([1, 1, 1], 2, [33.34, 33.33, 33.33]),
    ],
)
def test_rounded_shares_sum_to_exactly_100(
    counts: list[int], decimals: int, shares: list[float]
) -> None:
    rounded = rounded_shares(counts, decimals)

    assert rounded == shares
    assert round(sum(rounded), decimals) == 100.0
    # No share is more than one unit of its last decimal from its exact value.
    exact = [100.0 * count / sum(counts) for count in counts]
    assert all(abs(a - b) < 10**-decimals for a, b in zip(rounded, exact, strict=True))


@pytest.mark.parametrize(
    ("counts", "decimals"),
    [
        ([0, 0], 1),
        ([1, -1, 2], 1),
        ([1.5, 1.5], 1),
        ([True, 1], 1),
        ([], 1),
        ([1, 1], -1),
        ([1, 2], 1.5),
        ([1, 2], True),
    ],
)
def test_rounded_shares_refuse_what_has_no_share(counts: list, decimals: object) -> None:
    with pytest.raises(ValueError, match="not negative"):
        rounded_shares(counts, decimals)


@pytest.mark.parametrize("dark", [False, True])
def test_time_figures_have_a_grid_in_the_light_style_only(dark: bool) -> None:
    def visible_gridlines(figure: Figure) -> int:
        panel = figure.axes[0]
        lines = [*panel.xaxis.get_gridlines(), *panel.yaxis.get_gridlines()]
        return sum(line.get_visible() for line in lines)

    with plot_style(dark=dark):
        ecdf = plot_planning_time_ecdf([("il", [0.01, 0.02, 0.05])], COLORS)
        steps = plot_step_times([("check", {"il": 0.002})], COLORS)

    for figure in (ecdf, steps):
        assert (visible_gridlines(figure) == 0) == dark


def test_every_figure_saves_in_the_plot_style(tmp_path: Path) -> None:
    with plot_style():
        figure = plot_stage_shares([("s0", {"check": 1, "repair": 1, "fallback": 1})], STAGES)
        files = save_figure(figure, tmp_path / "stages")

    assert all(file.stat().st_size > 0 for file in files)


def history(label: str = "CVAE", color: str = "#f47230", **changes: object) -> TrainingHistory:
    values = {
        "label": label,
        "color": color,
        "epochs": np.arange(1, 7),
        "train_loss": np.array([1.0, 0.5, 0.3, 0.2, 0.15, 0.1]),
        "validation_loss": np.array([1.1, 0.6, 0.4, 0.3, 0.3, 0.35]),
        "validation_epochs": np.array([2, 4, 6]),
        "any_of_n": np.array([0.5, 0.8, 0.7]),
        "samples": 8,
        "selected_epoch": 4,
    }
    return TrainingHistory(**(values | changes))


def test_training_figure_shows_the_losses_the_rate_and_the_selected_epoch() -> None:
    mse = history(
        "MSE baseline",
        "#8a63d2",
        validation_loss=np.array([2.0, 1.5, 1.2, 1.1, 1.0, 1.05]),
        any_of_n=np.array([0.1, 0.3, 0.2]),
        selected_epoch=4,
    )
    with plot_style():
        figure = plot_training_history([history(selected_epoch=6), mse])

    losses, rates = figure.axes
    assert losses.get_yscale() == "log"
    assert rates.get_ylabel() == "validation success,\nany of 8 candidates $[\\%]$"
    assert [text.get_text() for text in losses.texts] == ["losses not comparable\nbetween models"]
    assert legend_labels(figure) == [
        "CVAE",
        "MSE baseline",
        "training loss",
        "validation loss",
        "selected epoch",
    ]
    # Per model: the training and the validation loss.
    cvae = [line for line in losses.get_lines() if to_hex(line.get_color()) == "#f47230"]
    assert [line.get_linestyle() for line in cvae[:2]] == ["-", "--"]
    assert list(cvae[0].get_ydata()) == [1.0, 0.5, 0.3, 0.2, 0.15, 0.1]
    # The rate of every pass in percent.
    marked = [line for line in rates.get_lines() if to_hex(line.get_color()) == "#f47230"]
    assert list(marked[0].get_ydata()) == pytest.approx([50.0, 80.0, 70.0])

    def rings(panel: object, color: str) -> list[tuple[float, float]]:
        return [
            (float(line.get_xdata()[0]), float(line.get_ydata()[0]))
            for line in panel.get_lines()
            if line.get_markerfacecolor() == "none" and to_hex(line.get_markeredgecolor()) == color
        ]

    def drops(panel: object, color: str) -> list[list[list[float]]]:
        return [
            segment.tolist()
            for collection in panel.collections
            if to_hex(collection.get_colors()[0]) == color
            for segment in collection.get_segments()
        ]

    low, high = losses.get_ylim()[0], rates.get_ylim()[1]
    # The selected epoch of each model is ringed on its own curves, its validation loss
    # and its rate, and its dotted line runs from the ring to the better end of the axis:
    # down to the bottom for the loss, up to the top for the rate.
    for color, epoch, loss, rate in (("#f47230", 6, 0.35, 70.0), ("#8a63d2", 4, 1.1, 30.0)):
        assert rings(losses, color) == [(epoch, pytest.approx(loss))]
        assert rings(rates, color) == [(epoch, pytest.approx(rate))]
        assert drops(losses, color) == [[[epoch, low], [epoch, pytest.approx(loss)]]]
        assert drops(rates, color) == [[[epoch, pytest.approx(rate)], [epoch, high]]]
    # The limits still hold every curve; the exact ends of the lines above show that the
    # marks did not move them.
    assert low < 0.1 and high > 80.0
    # The key of the selected epoch carries the ring of the panels.
    (legend,) = figure.legends
    key = legend.legend_handles[-1]
    assert key.get_marker() == "o" and key.get_markerfacecolor() == "none"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"train_loss": np.array([1.0, 0.5])}, "every epoch"),
        ({"any_of_n": np.array([0.5])}, "every validation pass"),
        ({"validation_loss": np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0])}, "positive"),
        ({"any_of_n": np.array([0.5, 1.2, 0.7])}, "within"),
        ({"selected_epoch": 3}, "selected epoch"),
        ({"validation_epochs": np.array([2, 4, 7])}, "needs an epoch"),
    ],
)
def test_a_training_history_must_fit_its_figure(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        history(**changes)


def test_training_figure_needs_runs_of_one_n() -> None:
    with pytest.raises(ValueError, match="no training run"):
        plot_training_history([])
    with pytest.raises(ValueError, match="share N"):
        plot_training_history([history(), history("MSE baseline", samples=16)])


def quality_row(stage: str, queries: float = 80.0, hybrid: float = 3.0) -> QualityRow:
    return QualityRow(
        stage=stage,
        queries=queries,
        values={
            "rrt_connect": {"duration": (1.7, 2.4), "tcp_length": (1.2, 2.2)},
            "il_hybrid": {"duration": (hybrid, 5.1), "tcp_length": (1.3, 2.3)},
        },
    )


def test_path_quality_is_a_panel_per_number_and_set_with_a_row_per_stage() -> None:
    sets = [
        ("Final test", [quality_row("check", 861.0), quality_row("repair", 83.0)]),
        ("OOD place", [quality_row("fallback", 96.0), quality_row("check", 687.0)]),
    ]
    with plot_style(dark=True):
        figure = plot_path_quality(sets, COLORS, percentile=95)

    rows = figure.subfigs
    assert len(rows) == 2
    duration, length = (row.axes for row in rows)
    assert [panel.get_title() for panel in duration] == ["Final test", "OOD place"]
    # One axis title per row, none under the panels.
    assert "duration" in rows[0].get_supxlabel()
    assert "TCP" in rows[1].get_supxlabel()
    assert all(panel.get_xlabel() == "" for panel in (*duration, *length))
    # The stages in their order on every panel, named on the first of a row.
    for panel in (duration[0], length[0]):
        labels = [label.get_text().split("\n")[0] for label in panel.get_yticklabels()]
        assert labels == ["candidate passed", "repaired", "fell back"]
    # The rows in the order of the stages, whatever the order of the set.
    assert [text.get_text() for text in duration[1].texts] == ["$n = 687$", "$n = 96$"]
    # Every method: a bar from the median to the high percentile and a marker at the median.
    lines = duration[0].get_lines()
    assert len(lines) == 2 * 2 * 2
    assert {to_hex(line.get_color()) for line in lines} == {"#257de0", "#00b894"}
    bars = sorted(list(line.get_xdata()) for line in lines if len(line.get_xdata()) == 2)
    assert bars == [[1.7, 2.4], [1.7, 2.4], [3.0, 5.1], [3.0, 5.1]]
    tcp_bars = sorted(list(line.get_xdata()) for line in length[0].get_lines())
    assert [1.2, 2.2] in tcp_bars and [1.3, 2.3] in tcp_bars
    # The panels of a row share their axis, which shows every high percentile.
    assert duration[0].get_xlim() == duration[1].get_xlim()
    assert duration[0].get_xlim()[0] == 0.0 and duration[0].get_xlim()[1] > 5.1
    assert length[0].get_xlim()[1] < duration[0].get_xlim()[1]
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        "RRT-Connect (baseline)",
        "MoveFree-IL-Hybrid (CVAE)",
    ]
    assert "95th percentile" in legend.get_title().get_text()
    assert "median" in legend.get_title().get_text()


def test_path_quality_that_would_be_drawn_wrongly_is_refused() -> None:
    with pytest.raises(ValueError, match="needs a row"):
        plot_path_quality([], COLORS, percentile=95)
    with pytest.raises(ValueError, match="needs a row"):
        plot_path_quality([("Final test", [])], COLORS, percentile=95)
    twice = [("Final test", [quality_row("check"), quality_row("check")])]
    with pytest.raises(ValueError, match="shown twice"):
        plot_path_quality(twice, COLORS, percentile=95)
    with pytest.raises(ValueError, match="stage"):
        quality_row("sampling")
    with pytest.raises(ValueError, match="paired queries"):
        quality_row("check", queries=0.0)
    with pytest.raises(ValueError, match="not above it"):
        quality_row("check", hybrid=6.0)
    with pytest.raises(ValueError, match="method"):
        QualityRow("check", 1.0, {"prm": {"duration": (1.0, 2.0), "tcp_length": (1.0, 2.0)}})
