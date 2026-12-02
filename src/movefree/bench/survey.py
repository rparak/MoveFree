"""Survey of a scene distribution with the RRT-Connect search.

Answers two questions about a scene config before a dataset is generated from
it: are the scenes solvable, and how are the paths spread over the homotopy
classes (left, right, over, under). Every scene is planned with several planner
seeds; the paths are the raw output of the search, before any shortcut.

The searches run without a time limit and end at the iteration limit of the
planner config, so a survey gives the same statuses and labels on every
machine, also when its queries run in parallel.

Every finished query is one line of a ``QueryLog``. An interrupted survey is
resumed by reading the log and planning only the queries that are missing.

Units: time in seconds.
"""

from __future__ import annotations

import collections
import dataclasses
import fcntl
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    ConfigError,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    from_dict,
)
from movefree.planning import PlanStatus, rrt_connect
from movefree.robots import RobotModel
from movefree.scenes import (
    SceneGenerationError,
    SceneGenerator,
    SceneRejections,
    build_scene_model,
)

NO_SCENE = "no_scene"
"""Status of a query whose scene seed gave no valid scene."""

_P95 = 95.0


class QueryLogError(ValueError):
    """Raised when a query log is damaged or does not belong to the survey."""


@dataclass(frozen=True)
class QueryRecord:
    """Outcome of one planning query.

    Attributes:
        scene_seed: Seed of the scene.
        planner_seed: Seed of the search.
        obstacle_count: Number of obstacles of the scene, or ``None`` if the
            generator found no valid scene for the seed.
        status: Value of the ``PlanStatus`` of the search, or ``NO_SCENE``.
        planning_time: Wall-clock time of the search [s].
        iterations: Number of samples the search used.
        passages: How the path passes every obstacle of the scene, as values of
            ``Passage`` in the order of the obstacles; ``None`` without a path.
        rejections: What the scene generator rejected before it found the
            scene, or before it gave up; the same for every query of a scene.
        scene_generation_time: Wall-clock time the generator took for the
            scene before this query [s]. A survey that is resumed in the
            middle of a scene generates the scene again, so the queries of
            one scene can hold two times.
    """

    scene_seed: int
    planner_seed: int
    obstacle_count: int | None
    status: str
    planning_time: float
    iterations: int
    passages: tuple[str, ...] | None
    rejections: SceneRejections
    scene_generation_time: float


class QueryLog:
    """File of finished queries, one JSON object per line, that only grows.

    A query is a dataclass with a ``scene_seed`` and a ``planner_seed``, which
    together identify it: a ``QueryRecord`` of a survey, or the record type of
    another job, which is then named when the log is opened.

    A line is written and synced to disk as a whole when its query has
    finished. If a survey is killed while it writes, the last line can be
    incomplete; such a line is cut off when the log is opened, and its query
    counts as not finished.

    An open log holds an exclusive lock on its file, so two surveys can never
    write to the same run. Use it as a context manager, or close it.
    """

    def __init__(self, path: Path, record_type: type | None = None) -> None:
        """Opens a log for writing, creating the file if it does not exist.

        Args:
            path: File of the log.
            record_type: Dataclass of the records; ``QueryRecord`` by default.

        Raises:
            QueryLogError: If another open log, of this or of another process,
                holds the file.
        """
        self._path = Path(path)
        self._record_type = QueryRecord if record_type is None else record_type
        self._file = self._path.open("ab")
        try:
            try:
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                raise QueryLogError(f"{self._path} is in use by another survey") from err
            content = self._path.read_bytes()
            complete = content.rfind(b"\n") + 1
            if complete < len(content):
                os.truncate(self._path, complete)
        except BaseException:
            self._file.close()
            raise

    def __enter__(self) -> QueryLog:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def close(self) -> None:
        """Closes the file and gives up the lock."""
        self._file.close()

    def read(self) -> list[Any]:
        """Reads all finished queries.

        Returns:
            The records in the order in which they were written.

        Raises:
            QueryLogError: If a line is not a query record, or a query occurs twice.
        """
        return read_queries(self._path, self._record_type)

    def append(self, record: object) -> None:
        """Adds a finished query and makes sure it is on disk.

        Args:
            record: The record of the query.
        """
        line = json.dumps(dataclasses.asdict(record), allow_nan=False)
        self._file.write(line.encode("utf-8") + b"\n")
        self._file.flush()
        os.fsync(self._file.fileno())


def read_queries(path: Path, record_type: type | None = None) -> list[Any]:
    """Reads the finished queries of a query log without opening it for writing.

    Args:
        path: File of the log.
        record_type: Dataclass of the records; ``QueryRecord`` by default.

    Returns:
        The records in the order in which they were written.

    Raises:
        QueryLogError: If the file cannot be read, a line is not a query
            record, or a query occurs twice.
    """
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as err:
        raise QueryLogError(f"cannot read {path}: {err}") from err
    record_type = QueryRecord if record_type is None else record_type
    records = []
    seen = set()
    for number, line in enumerate(lines, start=1):
        try:
            record = from_dict(record_type, json.loads(line), source=str(path))
        except (json.JSONDecodeError, ConfigError) as err:
            raise QueryLogError(f"{path}: line {number} is not a query: {err}") from err
        key = (record.scene_seed, record.planner_seed)
        if key in seen:
            raise QueryLogError(
                f"{path}: line {number} repeats the query of scene seed {key[0]} "
                f"and planner seed {key[1]}"
            )
        seen.add(key)
        records.append(record)
    return records


def pending_queries(
    scene_seeds: Iterable[int], planner_seeds: Sequence[int], finished: Iterable[Any]
) -> list[tuple[int, tuple[int, ...]]]:
    """Lists the queries of a survey that are not finished yet.

    Args:
        scene_seeds: Scene seeds of the survey.
        planner_seeds: Planner seeds of every scene.
        finished: Records of the finished queries, for example from a ``QueryLog``.

    Returns:
        For every scene with a missing query, in the order of ``scene_seeds``:
        the scene seed and its missing planner seeds.

    Raises:
        QueryLogError: If a finished query is not a query of this survey.
    """
    scene_seeds = list(scene_seeds)
    known_scenes, known_planner_seeds = set(scene_seeds), set(planner_seeds)
    done = collections.defaultdict(set)
    for record in finished:
        done[record.scene_seed].add(record.planner_seed)
    foreign = [
        (scene_seed, planner_seed)
        for scene_seed, seeds in done.items()
        for planner_seed in seeds
        if scene_seed not in known_scenes or planner_seed not in known_planner_seeds
    ]
    if foreign:
        raise QueryLogError(
            f"{len(foreign)} finished queries do not belong to this survey, "
            f"the first is scene seed {foreign[0][0]}, planner seed {foreign[0][1]}"
        )
    pending = []
    for scene_seed in scene_seeds:
        missing = tuple(seed for seed in planner_seeds if seed not in done[scene_seed])
        if missing:
            pending.append((scene_seed, missing))
    return pending


class SceneSurveyor:
    """Generates scenes of one distribution and plans in them."""

    def __init__(
        self,
        robot: RobotConfig,
        scenes: SceneConfig,
        collision: CollisionConfig,
        planner: RRTConnectPlannerConfig,
        root: Path,
    ) -> None:
        """Prepares the surveyor.

        Args:
            robot: Robot config.
            scenes: Distribution of the scenes.
            collision: Parameters of the shared collision checker.
            planner: Parameters of the planner; its time limit is not used.
            root: Directory that ``robot.mjcf_path`` is relative to.
        """
        self._robot = robot
        self._collision = collision
        self._planner = planner
        self._root = Path(root)
        self._generator = SceneGenerator(robot, scenes, collision, self._root)

    def survey(
        self,
        scene_seed: int,
        planner_seeds: Sequence[int],
        on_query: Callable[[QueryRecord], None] | None = None,
    ) -> list[QueryRecord]:
        """Generates the scene of a seed and plans in it once per planner seed.

        Args:
            scene_seed: Seed of the scene.
            planner_seeds: Seeds of the searches.
            on_query: Called with the record of every query as soon as it has
                finished, before the next search starts.

        Returns:
            One record per planner seed, in their order.
        """
        records = []

        def finish(record: QueryRecord) -> None:
            records.append(record)
            if on_query is not None:
                on_query(record)

        started = time.perf_counter()
        try:
            scene, rejections = self._generator.generate_with_rejections(scene_seed)
        except SceneGenerationError as err:
            generation_time = time.perf_counter() - started
            for planner_seed in planner_seeds:
                finish(
                    QueryRecord(
                        scene_seed=scene_seed,
                        planner_seed=planner_seed,
                        obstacle_count=None,
                        status=NO_SCENE,
                        planning_time=0.0,
                        iterations=0,
                        passages=None,
                        rejections=err.rejections,
                        scene_generation_time=generation_time,
                    )
                )
            return records
        generation_time = time.perf_counter() - started
        model = build_scene_model(self._robot, scene.obstacles, self._root)
        robot = RobotModel.from_model(model, self._robot)
        checker = CollisionChecker(model, robot, self._collision)
        for planner_seed in planner_seeds:
            result = rrt_connect(
                checker,
                robot,
                np.array(scene.q_start),
                np.array(scene.q_goal),
                self._planner.rrt_connect,
                seed=planner_seed,
                time_budget=math.inf,
            )
            passages = None
            if result.path is not None:
                tool = tool_path(model, robot, checker.path_configurations(result.path))
                passages = tuple(passage.value for passage in homotopy_class(tool, scene.obstacles))
            finish(
                QueryRecord(
                    scene_seed=scene_seed,
                    planner_seed=planner_seed,
                    obstacle_count=len(scene.obstacles),
                    status=result.status.value,
                    planning_time=result.planning_time,
                    iterations=result.iterations,
                    passages=passages,
                    rejections=rejections,
                    scene_generation_time=generation_time,
                )
            )
        return records


def survey_worker(
    robot: RobotConfig,
    scenes: SceneConfig,
    collision: CollisionConfig,
    planner: RRTConnectPlannerConfig,
    root: Path,
) -> Callable[..., list[QueryRecord]]:
    """Makes the function with which a worker process surveys one scene.

    Args:
        robot: Robot config.
        scenes: Distribution of the scenes.
        collision: Parameters of the shared collision checker.
        planner: Parameters of the planner.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        ``SceneSurveyor.survey`` of a new surveyor, for ``movefree.bench.workers``.
    """
    return SceneSurveyor(robot, scenes, collision, planner, root).survey


def summarize(records: Iterable[QueryRecord]) -> dict[str, Any]:
    """Condenses the queries of a survey into its metrics.

    The metrics do not depend on the order of the records: they are sorted by
    scene seed and planner seed first, also for the sums behind the mean time.

    Args:
        records: The records of all queries.

    Returns:
        JSON-serializable metrics:

        * ``scenes``: number of scene seeds, how many gave no scene, and the
          scenes by obstacle count;
        * ``queries``: number of queries in generated scenes, their status
          counts and the fraction that succeeded;
        * ``solvability``: scenes solved by every planner seed, by some but
          not every seed, and by no seed;
        * ``planning_time_s``: mean, median, 95th percentile and maximum over
          the successful queries;
        * ``scene_generation_time_s``: mean, median, 95th percentile and
          maximum of the time the generator took per generated scene;
        * ``passages``: counts and fractions of left, right, over and under, over
          all obstacles of all paths, and the same for the nearest obstacle only.
          A scene has one obstacle now, so the two are the same; they differ
          for scenes with several obstacles;
        * ``classes``: counts of the homotopy classes (label tuples) of all paths;
        * ``distinct_classes_per_scene``: number of scenes whose paths fall
          into 1, 2, ... different classes;
        * ``rejections``: what the scene generator rejected: the sum of every
          count of ``SceneRejections`` over all scene seeds, also those
          without a scene, and the number of seeds with at least one pair
          rejected for an unreachable goal. ``None`` without any record.
    """
    by_scene = collections.defaultdict(list)
    for record in sorted(records, key=lambda record: (record.scene_seed, record.planner_seed)):
        by_scene[record.scene_seed].append(record)
    generated = {
        seed: queries for seed, queries in by_scene.items() if queries[0].status != NO_SCENE
    }
    queries = [query for scene in generated.values() for query in scene]
    solved = [query for query in queries if _is_solved(query)]

    solved_seeds = {
        seed: sum(_is_solved(query) for query in scene) for seed, scene in generated.items()
    }
    all_passages = [passage for query in solved for passage in query.passages]
    nearest = [query.passages[0] for query in solved if query.passages]
    distinct = collections.Counter(
        len({query.passages for query in scene if _is_solved(query)})
        for scene in generated.values()
    )
    times = np.array([query.planning_time for query in solved])
    generation_times = np.array([scene[0].scene_generation_time for scene in generated.values()])
    return {
        "scenes": {
            "seeds": len(by_scene),
            "not_generated": len(by_scene) - len(generated),
            "by_obstacle_count": _sorted_counts(
                collections.Counter(str(scene[0].obstacle_count) for scene in generated.values())
            ),
        },
        "queries": {
            "count": len(queries),
            "by_status": _sorted_counts(collections.Counter(query.status for query in queries)),
            "success_rate": len(solved) / len(queries) if queries else None,
        },
        "solvability": {
            "solved_by_every_seed": sum(
                solved_seeds[seed] == len(scene) for seed, scene in generated.items()
            ),
            "solved_by_some_seed": sum(
                0 < solved_seeds[seed] < len(scene) for seed, scene in generated.items()
            ),
            "solved_by_no_seed": sum(solved_seeds[seed] == 0 for seed in generated),
        },
        "planning_time_s": _time_statistics(times),
        "scene_generation_time_s": _time_statistics(generation_times),
        "passages": {
            "all_obstacles": _shares(all_passages),
            "nearest_obstacle": _shares(nearest),
        },
        "classes": _sorted_counts(
            collections.Counter(",".join(query.passages) for query in solved)
        ),
        "distinct_classes_per_scene": {str(count): distinct[count] for count in sorted(distinct)},
        "rejections": _rejections([scene[0].rejections for scene in by_scene.values()]),
    }


def _rejections(per_scene: Sequence[SceneRejections]) -> dict[str, int] | None:
    """Sums the rejection counts of the scene seeds; ``None`` without any."""
    if not per_scene:
        return None
    totals = {
        field.name: sum(getattr(rejections, field.name) for rejections in per_scene)
        for field in dataclasses.fields(SceneRejections)
    }
    return {
        **totals,
        "scenes_with_an_unreachable_goal_rejected": sum(
            rejections.pairs_unreachable_goal > 0 for rejections in per_scene
        ),
    }


def _time_statistics(times: np.ndarray) -> dict[str, float] | None:
    """Mean, median, 95th percentile and maximum of some times; ``None`` without any."""
    if not len(times):
        return None
    return {
        "mean": float(times.mean()),
        "median": float(np.median(times)),
        "p95": float(np.percentile(times, _P95)),
        "max": float(times.max()),
    }


def _is_solved(query: QueryRecord) -> bool:
    """True if the query found a path; only such a query has passages."""
    return query.status == PlanStatus.SUCCESS.value


def _sorted_counts(counter: collections.Counter[str]) -> dict[str, int]:
    """Counts as a dictionary with sorted keys, independent of the order of the records."""
    return {key: counter[key] for key in sorted(counter)}


def _shares(labels: Sequence[str]) -> dict[str, dict[str, float | int]]:
    """Count and fraction of every passage label, also of those that never occur."""
    counter = collections.Counter(labels)
    return {
        passage.value: {
            "count": counter[passage.value],
            "fraction": counter[passage.value] / len(labels) if labels else 0.0,
        }
        for passage in Passage
    }
