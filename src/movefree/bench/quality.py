"""The quality of the planned paths, compared between methods from stored runs.

Every solved query of a run of ``scripts/evaluate.py`` stored its geometric
path and its timed trajectory (``paths.npz``). From them, with no new
planning, this module computes four numbers per query:

* **duration:** the duration of the timed trajectory [s];
* **TCP length:** the arc length of the tool center point along the spline of
  the trajectory, the motion that the robot executes, by forward kinematics
  at the samples at which the judge checks the spline [m];
* **joint length:** the arc length in joint space along the same samples [rad];
* **waypoints:** the number of waypoints of the geometric path. The learned
  methods return K waypoints by construction, RRT-Connect the waypoints that
  shortcut and prune leave, so the count shows how a path is built more than
  how good it is.

Next to them, from the record of the query, the parts of its end-to-end time:

* **planning time:** from the query to the geometric path [s];
* **post-processing time:** the spline and its timing with TOPP-RA [s];
* **end-to-end time:** planning time + post-processing time + duration, the
  time from the query to the robot at the goal [s]. It is summed per query
  before any statistic is taken, so its median is not the sum of the medians
  of its parts. The build of the collision model of the scene (about 1 ms) is
  not included, as in the planning time of the benchmark.

Methods are compared on paired queries: the scenes that every compared
method solved. For every set and every pairing the median and a high
percentile of each number are reported per method, and their mean over the
pairings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from movefree.bench.stored import StoredQuery
from movefree.config import HYBRID_STAGES
from movefree.optim import spline_configurations
from movefree.planning import path_length

METRICS = ("duration", "tcp_length", "joint_length", "waypoints")
"""The numbers of the path quality of a query, in the order in which they are reported."""

TIMES = ("planning_time", "postprocessing_time", "duration", "end_to_end")
"""The parts of the end-to-end time of a query and the time itself, in their order."""

NUMBERS = (*METRICS, *(time for time in TIMES if time not in METRICS))
"""Every number of a query that is compared."""

MEDIAN = 50.0
"""The percentile of the median."""

# The percentile of the largest value.
_ALL = 100.0
# An arc needs two samples; a tool position has three coordinates.
_MIN_SAMPLES = 2
_POSITION = 3


class QualityError(ValueError):
    """Raised when a stored query does not match its record, or a comparison cannot be made."""


@dataclass(frozen=True)
class PathQuality:
    """The quality of the path and the trajectory of one solved query.

    Attributes:
        duration: Duration of the timed trajectory [s].
        tcp_length: Arc length of the tool center point along the spline [m].
        joint_length: Arc length in joint space along the spline [rad].
        waypoints: Number of waypoints of the geometric path.
        planning_time: Planning time of the query [s].
        postprocessing_time: Time of the spline and its timing [s].
    """

    duration: float
    tcp_length: float
    joint_length: float
    waypoints: int
    planning_time: float
    postprocessing_time: float

    @property
    def end_to_end(self) -> float:
        """Planning time + post-processing time + duration of the query [s]."""
        return self.planning_time + self.postprocessing_time + self.duration

    def value(self, metric: str) -> float:
        """One number of the query.

        Args:
            metric: One of ``NUMBERS``.

        Returns:
            The number, as a float.

        Raises:
            QualityError: If the metric is not one of ``NUMBERS``.
        """
        if metric not in NUMBERS:
            raise QualityError(f"a query has the numbers {NUMBERS}, not {metric!r}")
        return float(getattr(self, metric))


def executed_samples(stored: StoredQuery, max_joint_step: float) -> np.ndarray:
    """The configurations at which the judge checks the executed motion of a query.

    Args:
        stored: What the run stored of the query.
        max_joint_step: Largest change of any joint between two samples of
            the spline, that of the judge of the run [rad].

    Returns:
        Configurations of shape ``(m, dof)`` along the spline of the trajectory.

    Raises:
        QualityError: If the query has no stored trajectory.
    """
    if stored.trajectory is None:
        raise QualityError("a query without a stored trajectory has no executed motion")
    return spline_configurations(stored.trajectory.spline, max_joint_step)


def path_quality(
    record: Mapping[str, Any],
    stored: StoredQuery,
    samples: np.ndarray,
    tool_positions: np.ndarray,
) -> PathQuality:
    """Computes the quality of one solved query and checks it against its record.

    Args:
        record: The record of the query in ``queries.jsonl``.
        stored: What the run stored of the query.
        samples: The configurations of ``executed_samples`` of the query,
            shape ``(m, dof)`` [rad].
        tool_positions: The tool center point at each of them, shape ``(m, 3)`` [m].

    Returns:
        The quality of the query.

    Raises:
        QualityError: If the query has no stored path or trajectory, if the
            stored path or trajectory is not the one that the record
            describes (another length, number of waypoints or duration), if
            the record has no finite, non-negative planning, spline or timing
            time, or if the samples and the tool positions do not fit each
            other.
    """
    seed = record.get("scene_seed")
    if stored.path is None or stored.trajectory is None:
        raise QualityError(f"scene {seed}: a solved query without a stored path and trajectory")
    checks = (
        ("path_length", path_length(stored.path)),
        ("waypoints", len(stored.path)),
        ("duration", stored.trajectory.duration),
    )
    for key, value in checks:
        if record.get(key) != value:
            raise QualityError(
                f"scene {seed}: the stored path gives {key} {value}, its record {record.get(key)}"
            )
    times: dict[str, float] = {}
    for key in ("planning_time", "spline_time", "time_parametrization_time"):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise QualityError(f"scene {seed}: the record has no {key}, got {value!r}")
        if not (np.isfinite(value) and value >= 0.0):
            raise QualityError(f"scene {seed}: {key} {value} is not a time")
        times[key] = float(value)
    if len(samples) < _MIN_SAMPLES or tool_positions.shape != (len(samples), _POSITION):
        raise QualityError(
            f"scene {seed}: {len(samples)} samples with tool positions of shape "
            f"{tool_positions.shape}"
        )
    return PathQuality(
        duration=float(stored.trajectory.duration),
        tcp_length=_arc_length(tool_positions),
        joint_length=_arc_length(samples),
        waypoints=len(stored.path),
        planning_time=times["planning_time"],
        # As the benchmark sums it: the spline and the timing.
        postprocessing_time=times["spline_time"] + times["time_parametrization_time"],
    )


def _arc_length(points: np.ndarray) -> float:
    """Sum of the Euclidean lengths of the steps between consecutive points."""
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def paired_seeds(runs: Iterable[Mapping[int, object]]) -> list[int]:
    """The scene seeds that every run solved, in ascending order.

    Args:
        runs: For every run, its solved queries by scene seed.

    Returns:
        The seeds solved in every run.

    Raises:
        QualityError: If no run is given.
    """
    solved = [set(run) for run in runs]
    if not solved:
        raise QualityError("a pairing needs at least one run")
    return sorted(set.intersection(*solved))


def statistics(values: Sequence[float], percentile: float) -> dict[str, float]:
    """The median and a high percentile of some numbers.

    Args:
        values: The numbers, at least one.
        percentile: The high percentile, in (50, 100).

    Returns:
        ``{"median": ..., "p<percentile>": ...}``, both linearly interpolated.

    Raises:
        QualityError: If there is no number or the percentile is not in (50, 100).
    """
    if not values:
        raise QualityError("statistics need at least one number")
    if not MEDIAN < percentile < _ALL:
        raise QualityError(f"the high percentile must lie in (50, 100), got {percentile}")
    median, high = np.percentile(np.asarray(values, dtype=float), [MEDIAN, percentile])
    return {"median": float(median), percentile_key(percentile): float(high)}


def percentile_key(percentile: float) -> str:
    """The key of a percentile in the statistics, ``p95`` for 95."""
    return f"p{percentile:g}"


def compare(
    runs: Mapping[str, Mapping[int, PathQuality]],
    percentile: float,
) -> dict[str, Any]:
    """Compares methods on the queries that all of them solved.

    Args:
        runs: For every method, the quality of its solved queries by scene seed.
        percentile: The high percentile that is reported next to the median.

    Returns:
        ``{"paired": <number of queries>, "seeds": [...], "methods": {method:
        {metric: statistics}}}``; without a paired query, the methods are empty.
    """
    seeds = paired_seeds(runs.values())
    methods: dict[str, Any] = {}
    if seeds:
        methods = {
            method: {
                metric: statistics([solved[seed].value(metric) for seed in seeds], percentile)
                for metric in NUMBERS
            }
            for method, solved in runs.items()
        }
    return {"paired": len(seeds), "seeds": seeds, "methods": methods}


def mean_over_pairings(comparisons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The mean of every statistic over the pairings of a set.

    Args:
        comparisons: The results of ``compare`` for every pairing, all of the
            same methods; a pairing without a paired query is left out.

    Returns:
        ``{"pairings": <number averaged>, "paired": <mean number of queries>,
        "methods": {method: {metric: {statistic: mean}}}}``; if no pairing has
        a paired query, no pairing is averaged and the methods are empty.
    """
    kept = [comparison for comparison in comparisons if comparison["paired"]]
    if not kept:
        return {"pairings": 0, "paired": 0.0, "methods": {}}
    first = kept[0]["methods"]
    methods = {
        method: {
            metric: {
                statistic: float(
                    np.mean([pairing["methods"][method][metric][statistic] for pairing in kept])
                )
                for statistic in first[method][metric]
            }
            for metric in first[method]
        }
        for method in first
    }
    return {
        "pairings": len(kept),
        "paired": float(np.mean([comparison["paired"] for comparison in kept])),
        "methods": methods,
    }


def by_stage(
    hybrid: Mapping[int, PathQuality],
    stages: Mapping[int, str],
    others: Mapping[str, Mapping[int, PathQuality]],
    seeds: Sequence[int],
    percentile: float,
) -> dict[str, Any]:
    """Splits paired queries by the stage at which MoveFree-IL-Hybrid ended them.

    Args:
        hybrid: Quality of the queries of MoveFree-IL-Hybrid by scene seed.
        stages: Stage of every query of MoveFree-IL-Hybrid by scene seed.
        others: Quality of the queries of the methods it is compared with.
        seeds: The paired scene seeds.
        percentile: The high percentile that is reported next to the median.

    Returns:
        For every stage that occurs, in the order of ``HYBRID_STAGES``:
        ``{"queries": n, "methods": {method: {metric: statistics}}}`` with
        MoveFree-IL-Hybrid under ``"il_hybrid"``.

    Raises:
        QualityError: If a paired query has no stage or an unknown one.
    """
    groups: dict[str, list[int]] = {stage: [] for stage in HYBRID_STAGES}
    for seed in seeds:
        stage = stages.get(seed)
        if stage not in groups:
            raise QualityError(
                f"scene {seed}: a query of MoveFree-IL-Hybrid at the stage {stage!r}, "
                f"not one of {HYBRID_STAGES}"
            )
        groups[stage].append(seed)
    split = {}
    for stage, group in groups.items():
        if not group:
            continue
        runs = {**others, "il_hybrid": hybrid}
        split[stage] = {
            "queries": len(group),
            "methods": {
                method: {
                    metric: statistics([solved[seed].value(metric) for seed in group], percentile)
                    for metric in NUMBERS
                }
                for method, solved in runs.items()
            },
        }
    return split


def scene_of_class(
    seeds: Sequence[int],
    passages: Callable[[int], Mapping[str, str]],
    passage: str,
    levels: Sequence[Sequence[str]],
) -> tuple[int, int] | None:
    """Chooses the scene that shows a homotopy class, by a rule with fallbacks.

    The rule takes the first level whose methods all pass the box in the
    class in some scene, and of those scenes the one with the lowest seed.

    Args:
        seeds: The candidate scene seeds, in ascending order.
        passages: How every method passes the box in a scene, by its seed.
        passage: The class, for example ``"under"``.
        levels: The levels in order: for each, the methods that must pass the
            box in the class.

    Returns:
        The seed and the index of the level, or ``None`` if no level fits.

    Raises:
        QualityError: If no level is given or a level names no method.
    """
    if not levels or not all(levels):
        raise QualityError("the rule needs at least one level, each with a method")
    for level, methods in enumerate(levels):
        for seed in seeds:
            classes = passages(seed)
            if all(classes.get(method) == passage for method in methods):
                return seed, level
    return None
