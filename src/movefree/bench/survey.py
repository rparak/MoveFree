"""Survey of a scene distribution with the RRT-Connect search.

Answers two questions about a scene config before a dataset is generated from
it: are the scenes solvable, and how are the paths spread over the homotopy
classes (left, right, over). Every scene is planned with several planner
seeds; the paths are the raw output of the search, before any shortcut.

The searches run without a time limit and end at the iteration limit of the
planner config, so a survey gives the same statuses and labels on every
machine, also when its queries run in parallel.

Units: time in seconds.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, RRTConnectPlannerConfig, SceneConfig
from movefree.planning import PlanStatus, rrt_connect
from movefree.robots import RobotModel
from movefree.scenes import SceneGenerationError, SceneGenerator, build_scene_model

_P95 = 95.0


@dataclass(frozen=True)
class QueryRecord:
    """Outcome of one planning query.

    Attributes:
        planner_seed: Seed of the search.
        status: Value of the ``PlanStatus`` of the search.
        planning_time: Wall-clock time of the search [s].
        iterations: Number of samples the search used.
        passages: How the path passes every obstacle of the scene, as values of
            ``Passage`` in the order of the obstacles; ``None`` without a path.
    """

    planner_seed: int
    status: str
    planning_time: float
    iterations: int
    passages: tuple[str, ...] | None


@dataclass(frozen=True)
class SceneRecord:
    """Outcome of all queries of one scene.

    Attributes:
        scene_seed: Seed of the scene.
        obstacle_count: Number of obstacles, or ``None`` if the generator found
            no valid scene for the seed.
        queries: One record per planner seed; empty without a scene.
    """

    scene_seed: int
    obstacle_count: int | None
    queries: tuple[QueryRecord, ...]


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

    def survey(self, scene_seed: int, planner_seeds: Sequence[int]) -> SceneRecord:
        """Generates the scene of a seed and plans in it once per planner seed.

        Args:
            scene_seed: Seed of the scene.
            planner_seeds: Seeds of the searches.

        Returns:
            The record of the scene.
        """
        try:
            scene = self._generator.generate(scene_seed)
        except SceneGenerationError:
            return SceneRecord(scene_seed=scene_seed, obstacle_count=None, queries=())
        model = build_scene_model(self._robot, scene.obstacles, self._root)
        robot = RobotModel.from_model(model, self._robot)
        checker = CollisionChecker(model, robot, self._collision)
        queries = []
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
            queries.append(
                QueryRecord(
                    planner_seed=planner_seed,
                    status=result.status.value,
                    planning_time=result.planning_time,
                    iterations=result.iterations,
                    passages=passages,
                )
            )
        return SceneRecord(
            scene_seed=scene_seed, obstacle_count=len(scene.obstacles), queries=tuple(queries)
        )


def summarize(records: Sequence[SceneRecord]) -> dict[str, Any]:
    """Condenses the records of a survey into its metrics.

    Args:
        records: One record per scene seed.

    Returns:
        JSON-serializable metrics:

        * ``scenes``: number of scene seeds, how many gave no scene, and the
          scenes by obstacle count;
        * ``queries``: number of queries, their status counts and the fraction
          that succeeded;
        * ``solvability``: scenes solved by every planner seed, by some but
          not every seed, and by no seed;
        * ``planning_time_s``: mean, median, 95th percentile and maximum over
          the successful queries;
        * ``passages``: counts and fractions of left, right and over, over all
          obstacles of all paths, and the same for the nearest obstacle only.
          An obstacle that does not lie between start and goal gets the same
          label from nearly every seed, so the labels of all obstacles mostly
          reflect the scene; the nearest obstacle is the one that start and
          goal are placed around, and its labels show what the planner chose;
        * ``classes``: counts of the homotopy classes (label tuples) of all paths;
        * ``distinct_classes_per_scene``: number of scenes whose paths fall
          into 1, 2, ... different classes.
    """
    generated = [record for record in records if record.obstacle_count is not None]
    queries = [query for record in generated for query in record.queries]
    solved = [query for query in queries if _is_solved(query)]

    def solved_seeds(record: SceneRecord) -> int:
        return sum(_is_solved(query) for query in record.queries)

    with_queries = [record for record in generated if record.queries]
    all_passages = [passage for query in solved for passage in query.passages]
    nearest = [query.passages[0] for query in solved if query.passages]
    distinct = collections.Counter(
        len({query.passages for query in record.queries if _is_solved(query)})
        for record in with_queries
    )
    times = np.array([query.planning_time for query in solved])
    return {
        "scenes": {
            "seeds": len(records),
            "not_generated": len(records) - len(generated),
            "by_obstacle_count": _sorted_counts(
                collections.Counter(str(record.obstacle_count) for record in generated)
            ),
        },
        "queries": {
            "count": len(queries),
            "by_status": _sorted_counts(collections.Counter(query.status for query in queries)),
            "success_rate": len(solved) / len(queries) if queries else None,
        },
        "solvability": {
            "solved_by_every_seed": sum(
                solved_seeds(record) == len(record.queries) for record in with_queries
            ),
            "solved_by_some_seed": sum(
                0 < solved_seeds(record) < len(record.queries) for record in with_queries
            ),
            "solved_by_no_seed": sum(solved_seeds(record) == 0 for record in with_queries),
        },
        "planning_time_s": {
            "mean": float(times.mean()),
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, _P95)),
            "max": float(times.max()),
        }
        if len(times)
        else None,
        "passages": {
            "all_obstacles": _shares(all_passages),
            "nearest_obstacle": _shares(nearest),
        },
        "classes": _sorted_counts(
            collections.Counter(",".join(query.passages) for query in solved)
        ),
        "distinct_classes_per_scene": {str(count): distinct[count] for count in sorted(distinct)},
    }


def records_to_data(records: Sequence[SceneRecord]) -> list[dict[str, Any]]:
    """Converts survey records to JSON-serializable data."""
    return [dataclasses.asdict(record) for record in records]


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
