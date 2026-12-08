"""The paths and timed trajectories of the queries of an evaluation run, stored with it.

A run of ``scripts/evaluate.py`` keeps, for every query, the waypoints of the
path that the planner returned and its timed trajectory, so that the run can
be judged again, compared with a repetition of it and rendered without
planning again (``docs/DECISIONS.md``, 2026-12-08, "Evaluation runs store the
paths and the timed trajectories of their queries"). A trajectory is
stored in a compact form: the knots of its spline with their path parameters,
the gridpoints of the path parameter, the velocity along the path at each of
them and the factor by which it was slowed down. From these the trajectory is
built again, bit for bit, without the scene or a collision checker.

Everything goes into one compressed NumPy file next to ``queries.jsonl``,
written at the end of the run, before ``metrics.json``. A query without a path
or without a trajectory has empty arrays and a time scale of NaN. A path that
is not an array of waypoints of the robot, which the judge refuses, is stored
as no path: a malformed result fails its query, not the run.

Units: angles in radians, path velocities in radians per second.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.optim import PathSpline, Trajectory
from movefree.planning import PlanResult

PATHS_FILE = "paths.npz"
"""Name of the file of a run that holds the paths and trajectories of its queries."""

# The arrays of the file; a variable-length array of one query is a slice of a flat
# array, given by the counts of all queries before it.
_SEEDS = "scene_seeds"
_DOF = "dof"
_PATH_COUNTS, _PATHS = "path_counts", "paths"
_KNOT_COUNTS, _KNOT_PARAMETERS, _KNOTS = "knot_counts", "knot_parameters", "knots"
_GRID_COUNTS, _GRIDPOINTS, _VELOCITIES = "grid_counts", "gridpoints", "path_velocities"
_TIME_SCALES = "time_scales"
# A path is an array of shape (n, dof).
_PATH_NDIM = 2


class StoredPathsError(ValueError):
    """Raised when the paths of a run cannot be stored or read back."""


@dataclass(frozen=True, eq=False)
class StoredQuery:
    """What a run stored of one query.

    Attributes:
        path: Waypoints of the returned path, shape ``(n, dof)`` [rad];
            ``None`` without a path.
        trajectory: The timed trajectory, built again; ``None`` without one.
    """

    path: np.ndarray | None
    trajectory: Trajectory | None


class PathStore:
    """Collects the paths and trajectories of the queries of a run and writes them once."""

    def __init__(self, dof: int) -> None:
        """Prepares an empty store.

        Args:
            dof: Number of joints of the robot.
        """
        self._dof = dof
        self._seeds: list[int] = []
        self._paths: list[np.ndarray] = []
        self._knot_parameters: list[np.ndarray] = []
        self._knots: list[np.ndarray] = []
        self._gridpoints: list[np.ndarray] = []
        self._velocities: list[np.ndarray] = []
        self._time_scales: list[float] = []

    def add(self, scene_seed: int, result: PlanResult | None) -> None:
        """Keeps what a query returned.

        Args:
            scene_seed: Seed of the scene of the query.
            result: The result of the planner; ``None`` for a query without
                one (no scene, or the planner raised).

        Raises:
            StoredPathsError: If the scene seed was added before.
        """
        if scene_seed in self._seeds:
            raise StoredPathsError(f"scene {scene_seed} is stored twice")
        empty = np.zeros((0, self._dof))
        path = empty
        if result is not None and result.path is not None:
            # A copy, so that what is stored is what was judged.
            returned = np.array(result.path, dtype=float)
            if returned.ndim == _PATH_NDIM and returned.shape[1] == self._dof:
                path = returned
        trajectory = None if result is None else result.trajectory
        self._seeds.append(scene_seed)
        self._paths.append(path)
        if trajectory is None:
            self._knot_parameters.append(np.zeros(0))
            self._knots.append(empty)
            self._gridpoints.append(np.zeros(0))
            self._velocities.append(np.zeros(0))
            self._time_scales.append(float("nan"))
        else:
            self._knot_parameters.append(np.array(trajectory.spline.parameters, dtype=float))
            self._knots.append(np.array(trajectory.spline.knots, dtype=float))
            self._gridpoints.append(trajectory.gridpoints)
            self._velocities.append(trajectory.path_velocities)
            self._time_scales.append(trajectory.time_scale)

    def write(self, path: Path) -> None:
        """Writes everything that was added to a file that must not exist yet.

        Args:
            path: The file, normally ``<run>/paths.npz``.

        Raises:
            FileExistsError: If the file exists; it is never overwritten.
        """
        arrays = {
            _SEEDS: np.array(self._seeds, dtype=np.int64),
            _DOF: np.array(self._dof),
            _PATH_COUNTS: _counts(self._paths),
            _PATHS: _joined(self._paths, (0, self._dof)),
            _KNOT_COUNTS: _counts(self._knots),
            _KNOT_PARAMETERS: _joined(self._knot_parameters, (0,)),
            _KNOTS: _joined(self._knots, (0, self._dof)),
            _GRID_COUNTS: _counts(self._gridpoints),
            _GRIDPOINTS: _joined(self._gridpoints, (0,)),
            _VELOCITIES: _joined(self._velocities, (0,)),
            _TIME_SCALES: np.array(self._time_scales, dtype=float),
        }
        with Path(path).open("xb") as file:
            np.savez_compressed(file, **arrays)


def read_paths(path: Path) -> dict[int, StoredQuery]:
    """Reads the paths and trajectories that a run stored.

    Args:
        path: The file, normally ``<run>/paths.npz``.

    Returns:
        What was stored of every query, by its scene seed, with every
        trajectory built again from its compact form.

    Raises:
        StoredPathsError: If the file cannot be read or its arrays do not fit
            each other.
    """
    try:
        loaded = np.load(Path(path), allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise StoredPathsError(f"{path} is not a file of stored paths: not an archive")
        with loaded as data:
            arrays = {name: data[name] for name in data.files}
    except (OSError, ValueError, zipfile.BadZipFile) as err:
        raise StoredPathsError(f"cannot read {path}: {err}") from err
    try:
        dof = int(arrays[_DOF])
        seeds = arrays[_SEEDS]
        paths = _split(arrays[_PATHS], arrays[_PATH_COUNTS])
        parameters = _split(arrays[_KNOT_PARAMETERS], arrays[_KNOT_COUNTS])
        knots = _split(arrays[_KNOTS], arrays[_KNOT_COUNTS])
        gridpoints = _split(arrays[_GRIDPOINTS], arrays[_GRID_COUNTS])
        velocities = _split(arrays[_VELOCITIES], arrays[_GRID_COUNTS])
        time_scales = arrays[_TIME_SCALES]
    except KeyError as err:
        raise StoredPathsError(f"{path} is not a file of stored paths: {err} is missing") from err
    if not len(seeds) == len(paths) == len(knots) == len(gridpoints) == len(time_scales):
        raise StoredPathsError(f"{path}: the arrays of the queries do not fit each other")
    if arrays[_PATHS].shape[1:] != (dof,) or arrays[_KNOTS].shape[1:] != (dof,):
        raise StoredPathsError(f"{path}: the paths or knots do not have {dof} joints")
    stored = {}
    for index, seed in enumerate(seeds):
        trajectory = None
        if len(gridpoints[index]):
            try:
                spline = PathSpline(parameters=parameters[index], knots=knots[index])
                trajectory = Trajectory(
                    spline, gridpoints[index], velocities[index], float(time_scales[index])
                )
            except ValueError as err:
                raise StoredPathsError(f"{path}: scene {seed}: {err}") from err
        stored[int(seed)] = StoredQuery(
            path=paths[index] if len(paths[index]) else None, trajectory=trajectory
        )
    return stored


def _counts(pieces: list[np.ndarray]) -> np.ndarray:
    return np.array([len(piece) for piece in pieces], dtype=np.int64)


def _joined(pieces: list[np.ndarray], empty_shape: tuple[int, ...]) -> np.ndarray:
    return np.concatenate(pieces) if pieces else np.zeros(empty_shape)


def _split(joined: np.ndarray, counts: np.ndarray) -> list[np.ndarray]:
    if int(counts.sum()) != len(joined):
        raise StoredPathsError("the counts of the queries do not add up to the stored values")
    return np.split(joined, np.cumsum(counts)[:-1]) if len(counts) else []
