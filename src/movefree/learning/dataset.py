"""Datasets of expert paths: generation, files, statistics and loading.

A dataset is made from the scenes of one scene config. Every scene is planned
with several planner seeds by the RRT-Connect planner, without a time limit,
and **every** solved path is stored with its homotopy label, its scene seed
and its planner seed. Nothing is selected at generation time; which paths a
model trains on (all of them, or one per homotopy class and scene: the one of
the lowest planner seed, or the shortest) and how many waypoints K a target
has are chosen when a split is loaded.

The expert can plan with a larger safety margin than the one that paths are
evaluated with (``expert_safety_margin`` of the dataset config), so that its
paths keep some distance from the obstacle. The scenes are the same either
way: they are generated with the evaluation margin.

Files of a dataset folder:

* ``queries.jsonl``: one line per finished query, written at once, so that an
  interrupted generation can be resumed (``movefree.bench.QueryLog``);
* ``<split>.npz``: the arrays of one split, written from the log at the end;
* ``manifest.json``: written last. It holds the content hash of the arrays,
  the configuration, the git commit and the statistics of the dataset. A
  folder without it is not a finished dataset.

Arrays of a split, one row per path, ordered by scene seed and planner seed:

* ``inputs`` ``(n, 39)``: the encoding of the scene (``movefree.scenes.encode_scene``);
* ``waypoints`` ``(m, dof)`` and ``waypoint_offsets`` ``(n + 1,)``: the
  waypoints of all paths after shortcut and prune, one path after the other;
  path ``i`` is ``waypoints[waypoint_offsets[i]:waypoint_offsets[i + 1]]`` [rad].
  A target of K waypoints is made from them when the split is loaded
  (``movefree.planning.resample_path``);
* ``passages`` and ``raw_passages`` ``(n, 3)``: the homotopy label of the path
  and of its raw search path against every obstacle slot, as an index into
  ``PASSAGE_NAMES``, ``-1`` for an empty slot. A scene has one obstacle now;
  with several, the labels would have to follow the order of the input slots,
  which are sorted by distance from the base, and the shares in the
  statistics, which are those of the first obstacle, would need a definition;
* ``scene_seeds``, ``planner_seeds`` ``(n,)``;
* ``min_clearance`` ``(n,)``: smallest obstacle clearance along the path [m];
* ``target_free`` ``(n,)``: whether the collision checker with the evaluation
  margin accepts the target of the path at the number of waypoints that the
  dataset config names for this check: 1 yes, 0 no, ``-1`` for a path with
  more waypoints than that, which was not checked;
* ``target_min_clearance`` ``(n,)``: smallest obstacle clearance along that
  target [m]; not a number where it was not checked. It is the distance to
  the obstacle only, while ``target_free`` also looks at the floor and at the
  robot itself.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.bench.survey import NO_SCENE
from movefree.collision import CollisionChecker
from movefree.config import (
    MAX_OBSTACLES,
    CollisionConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    Selection,
    SplitConfig,
)
from movefree.planning import (
    RRTConnectPlanner,
    fraction_deviation,
    path_length,
    resample_path,
)
from movefree.scenes import (
    SceneGenerationError,
    SceneGenerator,
    SceneRejections,
    encode_scene,
)

QUERIES_FILE = "queries.jsonl"
MANIFEST_FILE = "manifest.json"
PASSAGE_NAMES = tuple(passage.value for passage in Passage)
"""Names of the homotopy labels; a stored label is an index into them."""

EMPTY_SLOT = -1
"""Stored label of an obstacle slot without an obstacle."""

NOT_CHECKED = -1
"""Stored ``target_free`` of a path whose target was not checked."""

SELECTIONS: tuple[Selection, ...] = get_args(Selection)
"""The ways to select the paths of a scene, as the training config names them."""

# A target keeps the two ends of its path.
_MIN_WAYPOINTS = 2
_P05 = 5.0
_P95 = 95.0
_HASH_SEPARATOR = b"\0"


class DatasetError(ValueError):
    """Raised when a dataset cannot be written, or a stored dataset cannot be loaded."""


@dataclass(frozen=True)
class DatasetRecord:
    """Outcome of one planning query of a dataset: a line of ``queries.jsonl``.

    Attributes:
        scene_seed: Seed of the scene.
        planner_seed: Seed of the search and of the shortcut.
        status: Value of the ``PlanStatus`` of the query, or ``NO_SCENE`` if
            the generator found no valid scene for the seed.
        planning_time: Wall-clock time of the search and of shortcut and
            prune [s]; the queries run in parallel, so it is no benchmark timing.
        iterations: Number of samples the search used.
        scene_generation_time: Wall-clock time the generator took for the
            scene before this query [s].
        rejections: What the scene generator rejected before it found the scene.
        scene_input: The encoding of the scene, the input of a model; ``None``
            without a scene.
        waypoints: The path after shortcut and prune [rad]; ``None`` without a path.
        passages: Homotopy label of that path against every obstacle of the
            scene, as values of ``Passage``; ``None`` without a path.
        raw_waypoint_count: Number of waypoints of the raw search path.
        raw_length: Length of the raw search path in joint space [rad].
        raw_passages: Homotopy label of the raw search path.
        min_clearance: Smallest distance between the robot and the obstacles
            along the path [m].
        target_free: Whether the collision checker with the evaluation margin
            accepts the segments between the waypoints of the target that was
            checked. ``None`` without a path, and for a path with more
            waypoints than the checked target has, which was not checked.
        target_min_clearance: Smallest distance between the robot and the
            obstacles along that target [m]; ``None`` where ``target_free`` is.
    """

    scene_seed: int
    planner_seed: int
    status: str
    planning_time: float
    iterations: int
    scene_generation_time: float
    rejections: SceneRejections
    scene_input: tuple[float, ...] | None
    waypoints: tuple[tuple[float, ...], ...] | None
    passages: tuple[str, ...] | None
    raw_waypoint_count: int | None
    raw_length: float | None
    raw_passages: tuple[str, ...] | None
    min_clearance: float | None
    target_free: bool | None
    target_min_clearance: float | None


def check_expert_margin(
    scenes: SceneConfig, collision: CollisionConfig, expert_safety_margin: float | None
) -> None:
    """Checks that an expert can plan in every scene of a scene config.

    A planner refuses a query whose start or goal is closer to something than
    its safety margin, so the scenes must keep at least the margin of the
    expert there.

    Args:
        scenes: Distribution of the scenes.
        collision: Parameters of the shared collision checker.
        expert_safety_margin: Safety margin with which the expert plans [m];
            ``None`` for the margin of ``collision``.

    Raises:
        ValueError: If the margin of the expert is larger than the endpoint
            clearance of the scenes.
    """
    margin = collision.safety_margin if expert_safety_margin is None else expert_safety_margin
    if margin > scenes.endpoint_clearance:
        raise ValueError(
            f"the expert plans with a safety margin of {margin} m, but the scenes keep only "
            f"{scenes.endpoint_clearance} m at start and goal (endpoint_clearance of the scene "
            "config): the expert would refuse scenes"
        )


class DatasetWorker:
    """Generates scenes of one distribution and plans the queries of a dataset in them."""

    def __init__(
        self,
        robot: RobotConfig,
        scenes: SceneConfig,
        collision: CollisionConfig,
        planner: RRTConnectPlannerConfig,
        checked_waypoints: int,
        expert_safety_margin: float | None,
        root: Path,
    ) -> None:
        """Prepares the worker.

        Args:
            robot: Robot config.
            scenes: Distribution of the scenes.
            collision: Parameters of the shared collision checker, with the
                safety margin of the evaluation. Scenes are generated and
                targets are checked with it.
            planner: Parameters of the planner; its time limit is not used.
            checked_waypoints: Number of waypoints of the target of every
                path that is checked with the evaluation margin.
            expert_safety_margin: Safety margin with which the expert plans
                [m]; ``None`` for the margin of ``collision``.
            root: Directory that ``robot.mjcf_path`` is relative to.

        Raises:
            ValueError: If the expert plans with a larger margin than the
                clearance that the scenes keep at start and goal.
        """
        check_expert_margin(scenes, collision, expert_safety_margin)
        self._collision = collision
        self._checked_waypoints = checked_waypoints
        self._generator = SceneGenerator(robot, scenes, collision, Path(root))
        expert = collision
        if expert_safety_margin is not None:
            expert = dataclasses.replace(collision, safety_margin=expert_safety_margin)
        self._planner = RRTConnectPlanner(robot, expert, planner, Path(root))

    def generate(
        self,
        scene_seed: int,
        planner_seeds: Sequence[int],
        on_query: Callable[[DatasetRecord], None] | None = None,
    ) -> list[DatasetRecord]:
        """Generates the scene of a seed and plans in it once per planner seed.

        Args:
            scene_seed: Seed of the scene.
            planner_seeds: Seeds of the queries.
            on_query: Called with the record of every query as soon as it has
                finished, before the next one starts.

        Returns:
            One record per planner seed, in their order.
        """
        records = []

        def finish(**fields: Any) -> None:  # noqa: ANN401
            record = DatasetRecord(scene_seed=scene_seed, **fields)
            records.append(record)
            if on_query is not None:
                on_query(record)

        no_path = {
            "waypoints": None,
            "passages": None,
            "raw_waypoint_count": None,
            "raw_length": None,
            "raw_passages": None,
            "min_clearance": None,
            "target_free": None,
            "target_min_clearance": None,
        }
        started = time.perf_counter()
        try:
            scene, rejections = self._generator.generate_with_rejections(scene_seed)
        except SceneGenerationError as err:
            generation_time = time.perf_counter() - started
            for planner_seed in planner_seeds:
                finish(
                    planner_seed=planner_seed,
                    status=NO_SCENE,
                    planning_time=0.0,
                    iterations=0,
                    scene_generation_time=generation_time,
                    rejections=err.rejections,
                    scene_input=None,
                    **no_path,
                )
            return records
        generation_time = time.perf_counter() - started
        scene_input = tuple(
            float(value) for value in encode_scene(scene, self._generator.base_position)
        )
        prepared = self._planner.prepare(scene)
        # The checker of the evaluation: the same model, with the evaluation margin.
        evaluation = CollisionChecker(prepared.model, prepared.robot, self._collision)

        def passages_of(path: np.ndarray) -> tuple[str, ...]:
            tool = tool_path(
                prepared.model, prepared.robot, prepared.checker.path_configurations(path)
            )
            return tuple(passage.value for passage in homotopy_class(tool, scene.obstacles))

        for planner_seed in planner_seeds:
            result = self._planner.plan(
                np.array(scene.q_start), np.array(scene.q_goal), scene, math.inf, seed=planner_seed
            )
            path_fields = dict(no_path)
            if result.path is not None and result.raw_path is not None:
                # A path with more waypoints than the checked target has is recorded
                # without that check.
                target_free = target_min_clearance = None
                if len(result.path) <= self._checked_waypoints:
                    target = resample_path(result.path, self._checked_waypoints)
                    target_free = all(
                        evaluation.is_segment_free(start, end)
                        for start, end in zip(target[:-1], target[1:], strict=True)
                    )
                    target_min_clearance = float(
                        min(
                            evaluation.obstacle_clearance(q)
                            for q in evaluation.path_configurations(target)
                        )
                    )
                path_fields = {
                    "waypoints": tuple(tuple(float(q) for q in point) for point in result.path),
                    "passages": passages_of(result.path),
                    "raw_waypoint_count": len(result.raw_path),
                    "raw_length": path_length(result.raw_path),
                    "raw_passages": passages_of(result.raw_path),
                    "min_clearance": result.min_clearance,
                    "target_free": target_free,
                    "target_min_clearance": target_min_clearance,
                }
            finish(
                planner_seed=planner_seed,
                status=result.status.value,
                planning_time=result.planning_time,
                iterations=result.iterations,
                scene_generation_time=generation_time,
                rejections=rejections,
                scene_input=scene_input,
                **path_fields,
            )
        return records


def dataset_worker(
    robot: RobotConfig,
    scenes: SceneConfig,
    collision: CollisionConfig,
    planner: RRTConnectPlannerConfig,
    checked_waypoints: int,
    expert_safety_margin: float | None,
    root: Path,
) -> Callable[..., list[DatasetRecord]]:
    """Makes the function with which a worker process plans the queries of one scene.

    Args:
        robot: Robot config.
        scenes: Distribution of the scenes.
        collision: Parameters of the shared collision checker, with the
            safety margin of the evaluation.
        planner: Parameters of the planner.
        checked_waypoints: Number of waypoints of the targets that are checked.
        expert_safety_margin: Safety margin with which the expert plans [m],
            or ``None`` for the margin of ``collision``.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        ``DatasetWorker.generate`` of a new worker, for ``movefree.bench.workers``.
    """
    worker = DatasetWorker(
        robot, scenes, collision, planner, checked_waypoints, expert_safety_margin, root
    )
    return worker.generate


def split_arrays(records: Sequence[DatasetRecord], split: SplitConfig) -> dict[str, np.ndarray]:
    """Builds the arrays of one split from the records of a dataset.

    Args:
        records: Records of the dataset, of all its splits. Those of other
            splits and those without a path are left out.
        split: The split.

    Returns:
        The arrays that the module docstring lists, one row per path of the
        split, ordered by scene seed and planner seed. A split without a path
        has arrays without rows, with the row shapes of the other splits.
    """
    solved = [record for record in records if record.waypoints is not None]
    rows = sorted(
        (record for record in solved if record.scene_seed in split.scene_seeds),
        key=lambda record: (record.scene_seed, record.planner_seed),
    )
    paths = [np.array(record.waypoints, dtype=float) for record in rows]
    # The sizes of a row from any path of the dataset, so that a split without paths
    # has arrays of the same row shape.
    dof = len(solved[0].waypoints[0]) if solved else 0
    input_size = len(solved[0].scene_input) if solved else 0
    checked = [record.target_free is not None for record in rows]
    return {
        "inputs": np.array([record.scene_input for record in rows], dtype=float).reshape(
            len(rows), input_size
        ),
        "waypoints": np.concatenate(paths) if paths else np.empty((0, dof)),
        "waypoint_offsets": np.cumsum([0, *(len(path) for path in paths)]),
        "passages": _passage_codes([record.passages for record in rows]),
        "raw_passages": _passage_codes([record.raw_passages for record in rows]),
        "scene_seeds": np.array([record.scene_seed for record in rows], dtype=np.int64),
        "planner_seeds": np.array([record.planner_seed for record in rows], dtype=np.int64),
        "min_clearance": np.array([record.min_clearance for record in rows], dtype=float),
        "target_free": np.array(
            [
                int(record.target_free) if was_checked else NOT_CHECKED
                for record, was_checked in zip(rows, checked, strict=True)
            ],
            dtype=np.int8,
        ),
        "target_min_clearance": np.array(
            [
                record.target_min_clearance if was_checked else math.nan
                for record, was_checked in zip(rows, checked, strict=True)
            ],
            dtype=float,
        ),
    }


def content_hash(arrays: Mapping[str, np.ndarray]) -> str:
    """Hash of the content of a set of arrays: their names, types, shapes and values.

    It does not depend on the file the arrays are stored in, so the same data
    gives the same hash on every machine.

    Args:
        arrays: The arrays by name.

    Returns:
        The SHA-256 hash as hexadecimal digits.
    """
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        for part in (name, array.dtype.str, str(array.shape)):
            digest.update(part.encode() + _HASH_SEPARATOR)
        digest.update(array.tobytes())
    return digest.hexdigest()


def summarize_paths(records: Iterable[DatasetRecord], checked_waypoints: int) -> dict[str, Any]:
    """Condenses the queries of a dataset, or of one of its splits, into statistics.

    Args:
        records: The records of the queries.
        checked_waypoints: Number of waypoints of the targets that were
            checked at generation; the statistics of targets are for it.

    Returns:
        JSON-serializable statistics:

        * ``scenes``: number of scene seeds, how many gave no scene, and how
          many have no path at all;
        * ``queries``: number of queries in generated scenes, their status
          counts and the number of paths;
        * ``passages`` and ``raw_passages``: counts and fractions of left,
          right, over and under among the paths after shortcut and prune, and
          among their raw search paths, for the obstacle of the scene;
        * ``class_changed_by_shortcut``: the number and the fraction of paths
          whose class differs from that of their raw search path, and the
          count of every change as ``"<raw> to <shortened>"``;
        * ``distinct_classes_per_scene`` and ``raw_distinct_classes_per_scene``:
          number of scenes whose paths fall into 0, 1, 2, ... classes;
        * ``path_length_rad`` and ``path_length_ratio``: mean, median and 95th
          percentile of the length of a path in joint space, and of that
          length divided by the straight line from its start to its goal;
        * ``min_clearance_m`` and ``target_min_clearance_m``: minimum, 5th
          percentile, median and 95th percentile of the smallest obstacle
          clearance along the paths, and along their checked targets;
        * ``targets_free``: number and fraction of the checked targets that
          the collision checker accepts with the evaluation margin, and
          ``targets_not_checked``: paths with more waypoints than a checked
          target has;
        * ``target_fraction_deviation``: how far the waypoints of the checked
          targets are from equal spacing: the median and the maximum, over all
          waypoints of all targets but their two ends, of the difference
          between the fraction of the path length at which a waypoint lies
          and the fraction at which it would lie with equal spacing;
        * ``waypoints_per_path``: mean, median and maximum;
        * ``work_time_s``: the summed planning time of all queries and the
          summed generation time of all scenes, which do not depend on the
          number of workers or on a resume;
        * ``planning_time_s`` and ``scene_generation_time_s``: mean, median,
          95th percentile and maximum, per path and per generated scene.

        A statistic of several values is ``None`` without any.
    """
    by_scene = collections.defaultdict(list)
    for record in sorted(records, key=lambda record: (record.scene_seed, record.planner_seed)):
        by_scene[record.scene_seed].append(record)
    generated = {seed: scene for seed, scene in by_scene.items() if scene[0].status != NO_SCENE}
    queries = [record for scene in generated.values() for record in scene]
    paths = [record for record in queries if record.waypoints is not None]
    checked = [record for record in paths if record.target_free is not None]
    changes = collections.Counter(
        f"{','.join(record.raw_passages)} to {','.join(record.passages)}"
        for record in paths
        if record.passages != record.raw_passages
    )
    waypoints = [np.array(record.waypoints, dtype=float) for record in paths]
    counts = np.array([len(path) for path in waypoints])
    lengths = np.array([path_length(path) for path in waypoints])
    straight = np.array([float(np.linalg.norm(path[-1] - path[0])) for path in waypoints])
    # Without the two ends of a target, which lie where they would with equal spacing.
    deviations = [
        fraction_deviation(resample_path(np.array(record.waypoints), checked_waypoints))[1:-1]
        for record in checked
    ]
    return {
        "scenes": {
            "seeds": len(by_scene),
            "not_generated": len(by_scene) - len(generated),
            "without_a_path": sum(
                all(record.waypoints is None for record in scene) for scene in generated.values()
            ),
        },
        "queries": {
            "count": len(queries),
            "by_status": _sorted_counts(collections.Counter(record.status for record in queries)),
            "paths": len(paths),
        },
        "passages": _shares([record.passages[0] for record in paths if record.passages]),
        "raw_passages": _shares(
            [record.raw_passages[0] for record in paths if record.raw_passages]
        ),
        "class_changed_by_shortcut": {
            "count": sum(changes.values()),
            "fraction": sum(changes.values()) / len(paths) if paths else 0.0,
            "changes": _sorted_counts(changes),
        },
        "distinct_classes_per_scene": _distinct(generated.values(), "passages"),
        "raw_distinct_classes_per_scene": _distinct(generated.values(), "raw_passages"),
        "path_length_rad": _statistics(lengths),
        "path_length_ratio": _statistics(lengths[straight > 0.0] / straight[straight > 0.0]),
        "min_clearance_m": _clearance_statistics(
            np.array([record.min_clearance for record in paths])
        ),
        "target_min_clearance_m": _clearance_statistics(
            np.array([record.target_min_clearance for record in checked])
        ),
        "targets_free": {
            "count": sum(bool(record.target_free) for record in checked),
            "fraction": sum(bool(record.target_free) for record in checked) / len(checked)
            if checked
            else 0.0,
        },
        "targets_not_checked": len(paths) - len(checked),
        "target_fraction_deviation": {
            "median": float(np.median(np.concatenate(deviations))),
            "max": float(np.max(np.concatenate(deviations))),
        }
        if deviations and len(np.concatenate(deviations))
        else None,
        "waypoints_per_path": {
            "mean": float(counts.mean()),
            "median": float(np.median(counts)),
            "max": int(counts.max()),
        }
        if paths
        else None,
        "work_time_s": {
            "planning": float(sum(record.planning_time for record in queries)),
            "scene_generation": float(
                sum(scene[0].scene_generation_time for scene in by_scene.values())
            ),
        },
        "planning_time_s": _time_statistics(np.array([record.planning_time for record in paths])),
        "scene_generation_time_s": _time_statistics(
            np.array([scene[0].scene_generation_time for scene in generated.values()])
        ),
    }


def write_dataset(
    dataset_dir: Path,
    records: Sequence[DatasetRecord],
    splits: Sequence[SplitConfig],
    checked_waypoints: int,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Writes the arrays of every split and, last, the manifest of a dataset.

    Args:
        dataset_dir: Folder of the dataset; it holds the query log already.
        records: The records of all queries.
        splits: The splits of the dataset.
        checked_waypoints: Number of waypoints of the targets that were
            checked at generation.
        provenance: What the manifest says about the origin of the dataset:
            its configuration, git commit and generation time, as plain data.

    Returns:
        The manifest: ``content_hash`` of the whole dataset, the provenance,
        ``checked_waypoints``, ``passage_names``, the statistics of all
        queries, and per split its file, its hash, its number of paths and
        its statistics.

    Raises:
        FileExistsError: If the manifest or the arrays of a split exist
            already; a dataset is never overwritten. Nothing is written then.
        ValueError: If the statistics hold a number that JSON cannot represent.
    """
    dataset_dir = Path(dataset_dir)
    files = {split.name: dataset_dir / f"{split.name}.npz" for split in splits}
    existing = [path for path in (dataset_dir / MANIFEST_FILE, *files.values()) if path.exists()]
    if existing:
        raise FileExistsError(
            f"{existing[0]} exists already; a dataset is never overwritten "
            "(discard_unfinished_arrays removes arrays that have no manifest)"
        )
    entries = {}
    hashes = hashlib.sha256()
    # In the order of the names, so that the hash of the dataset does not depend on the
    # order in which the config lists its splits.
    for split in sorted(splits, key=lambda split: split.name):
        arrays = split_arrays(records, split)
        # Under another name until all arrays are written.
        with _partial(files[split.name]).open("wb") as file:
            np.savez(file, **arrays)
        split_hash = content_hash(arrays)
        hashes.update(split.name.encode() + _HASH_SEPARATOR + split_hash.encode())
        entries[split.name] = {
            "file": files[split.name].name,
            "content_hash": split_hash,
            "scene_seeds": {"first": split.first_scene_seed, "count": split.scene_count},
            "paths": len(arrays["scene_seeds"]),
            "statistics": summarize_paths(
                (record for record in records if record.scene_seed in split.scene_seeds),
                checked_waypoints,
            ),
        }
    manifest = {
        "content_hash": hashes.hexdigest(),
        **provenance,
        "checked_waypoints": checked_waypoints,
        "passage_names": list(PASSAGE_NAMES),
        "statistics": summarize_paths(records, checked_waypoints),
        "splits": {split.name: entries[split.name] for split in splits},
    }
    manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    for path in files.values():
        _partial(path).rename(path)
    with (dataset_dir / MANIFEST_FILE).open("x", encoding="utf-8") as file:
        file.write(manifest_text)
    return manifest


def discard_unfinished_arrays(dataset_dir: Path, splits: Sequence[SplitConfig]) -> list[Path]:
    """Removes the arrays of a dataset that has no manifest.

    A generation that was killed while it wrote its arrays leaves some of them
    behind. They are made from the query log, which is kept, so they are
    written again when the generation is resumed.

    Args:
        dataset_dir: Folder of the dataset.
        splits: The splits of the dataset.

    Returns:
        The files that were removed.

    Raises:
        DatasetError: If the dataset has a manifest: it is finished, and
            nothing of it is removed.
    """
    dataset_dir = Path(dataset_dir)
    if (dataset_dir / MANIFEST_FILE).exists():
        raise DatasetError(f"{dataset_dir} is finished: it has {MANIFEST_FILE}")
    removed = []
    for split in splits:
        final = dataset_dir / f"{split.name}.npz"
        for path in (final, _partial(final)):
            if path.exists():
                path.unlink()
                removed.append(path)
    return removed


@dataclass(frozen=True, eq=False)
class DatasetSplit:
    """The paths of one split of a dataset, as they are loaded for training or evaluation.

    Attributes:
        inputs: Scene encodings, shape ``(n, 39)``.
        targets: Paths as K waypoints, shape ``(n, K, dof)`` [rad]: every
            waypoint of a path, with waypoints added on its segments.
        passages: Homotopy labels as indices into ``PASSAGE_NAMES``, shape
            ``(n, 3)``; ``EMPTY_SLOT`` for an obstacle slot without an obstacle.
        scene_seeds: Scene seed of every path, shape ``(n,)``.
        planner_seeds: Planner seed of every path, shape ``(n,)``.
        dataset_version: Content hash of the dataset the split belongs to.
    """

    inputs: np.ndarray
    targets: np.ndarray
    passages: np.ndarray
    scene_seeds: np.ndarray
    planner_seeds: np.ndarray
    dataset_version: str


def load_split(
    dataset_dir: Path,
    split: str,
    *,
    waypoints: int,
    selection: Selection = "all",
    planner_seeds: int | None = None,
) -> DatasetSplit:
    """Loads one split of a finished dataset and makes the targets of its paths.

    Args:
        dataset_dir: Folder of the dataset.
        split: Name of the split.
        waypoints: Number K of waypoints of a target. The dataset stores the
            waypoints of every path; a target keeps them and gets waypoints
            added on its segments until it has K
            (``movefree.planning.resample_path``).
        selection: ``"all"`` loads every path. ``"one_per_class"`` keeps, for
            every scene, one path per homotopy class: the one with the lowest
            planner seed. ``"shortest_per_class"`` keeps the path of the class
            that is shortest in joint space (the length of its stored
            waypoints), and on a tie the one with the lowest planner seed.
        planner_seeds: ``None`` uses the paths of every stored planner seed.
            A number k uses those of the planner seeds 0 to k - 1 of every
            scene, whichever of them were solved, and the selection chooses
            among them. k must not exceed the planner seeds of the dataset.

    Returns:
        The paths, ordered by scene seed and planner seed.

    Raises:
        DatasetError: If the folder is not a finished dataset, it has no such
            split, the selection is unknown, ``waypoints`` is not an integer
            of at least 2, the file of the split does not have the content
            that the manifest records, or a selected path has more than
            ``waypoints`` waypoints, or ``planner_seeds`` is not a whole
            number from 1 to the number of planner seeds of the dataset.
    """
    if selection not in SELECTIONS:
        raise DatasetError(f"selection must be one of {', '.join(SELECTIONS)}, got {selection!r}")
    if isinstance(waypoints, bool) or not isinstance(waypoints, int) or waypoints < _MIN_WAYPOINTS:
        raise DatasetError(
            f"waypoints must be an integer of at least {_MIN_WAYPOINTS}, got {waypoints!r}"
        )
    arrays, version = _read_split(dataset_dir, split)
    offsets = arrays["waypoint_offsets"]
    keep = np.ones(len(arrays["scene_seeds"]), dtype=bool)
    if planner_seeds is not None:
        _check_planner_seeds(dataset_dir, planner_seeds)
        keep &= arrays["planner_seeds"] < planner_seeds
    if selection != "all":
        lengths = np.zeros(len(keep))
        if selection == "shortest_per_class":
            lengths = np.array(
                [
                    path_length(arrays["waypoints"][offsets[row] : offsets[row + 1]])
                    for row in range(len(keep))
                ]
            )
        # The rows are ordered by scene seed and planner seed: the first row of a scene
        # with a class is the one with the lowest planner seed. A later row replaces it
        # only if its path is strictly shorter, so a tie keeps the lowest planner seed;
        # without lengths no row is ever replaced.
        chosen: dict[tuple[int, tuple[int, ...]], int] = {}
        for row, (scene_seed, passages) in enumerate(
            zip(arrays["scene_seeds"], arrays["passages"], strict=True)
        ):
            if not keep[row]:
                continue
            key = (int(scene_seed), tuple(int(code) for code in passages))
            if key not in chosen or lengths[row] < lengths[chosen[key]]:
                chosen[key] = row
        keep[:] = False
        keep[list(chosen.values())] = True
    selected = np.flatnonzero(keep)
    longest = max((int(offsets[row + 1] - offsets[row]) for row in selected), default=0)
    if longest > waypoints:
        raise DatasetError(
            f"a path of the split {split!r} has {longest} waypoints, which a target of "
            f"{waypoints} cannot keep: load it with at least {longest}"
        )
    dof = arrays["waypoints"].shape[1]
    targets = np.array(
        [
            resample_path(arrays["waypoints"][offsets[row] : offsets[row + 1]], waypoints)
            for row in selected
        ]
    ).reshape(len(selected), waypoints, dof)
    return DatasetSplit(
        inputs=arrays["inputs"][keep],
        targets=targets,
        passages=arrays["passages"][keep],
        scene_seeds=arrays["scene_seeds"][keep],
        planner_seeds=arrays["planner_seeds"][keep],
        dataset_version=version,
    )


def _check_planner_seeds(dataset_dir: Path, planner_seeds: object) -> None:
    """Refuses a number of first planner seeds that the dataset does not have.

    Raises:
        DatasetError: If the number is not a whole number of at least 1, the
            manifest does not record the planner seeds 0 to n - 1 of the
            dataset, or the number exceeds n.
    """
    if (
        isinstance(planner_seeds, bool)
        or not isinstance(planner_seeds, int | np.integer)
        or planner_seeds < 1
    ):
        raise DatasetError(
            f"planner_seeds must be a whole number of at least 1, got {planner_seeds!r}"
        )
    try:
        manifest = json.loads((Path(dataset_dir) / MANIFEST_FILE).read_text(encoding="utf-8"))
        stored = manifest["config"]["planner_seeds"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise DatasetError(
            f"the manifest of {dataset_dir} does not record the planner seeds of the dataset"
        ) from err
    if not isinstance(stored, list) or stored != list(range(len(stored))):
        raise DatasetError(
            f"the manifest of {dataset_dir} records the planner seeds {stored!r}, not 0 to n - 1"
        )
    if planner_seeds > len(stored):
        raise DatasetError(
            f"{dataset_dir} has the planner seeds 0 to {len(stored) - 1}; the first "
            f"{planner_seeds} are asked for"
        )


def _read_split(dataset_dir: Path, split: str) -> tuple[dict[str, np.ndarray], str]:
    """Reads the arrays of one split of a finished dataset and checks them against the manifest.

    Returns:
        The arrays by name, and the content hash of the dataset.

    Raises:
        DatasetError: If the folder is not a finished dataset, it has no such
            split, or the file of the split does not have the content that the
            manifest records.
    """
    dataset_dir = Path(dataset_dir)
    try:
        manifest = json.loads((dataset_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise DatasetError(
            f"{dataset_dir} is not a finished dataset: {MANIFEST_FILE} is missing"
        ) from err
    except (OSError, ValueError) as err:
        raise DatasetError(f"cannot read the manifest of {dataset_dir}: {err}") from err
    try:
        entries, version = manifest["splits"], manifest["content_hash"]
        if split not in entries:
            raise DatasetError(f"{dataset_dir} has no split {split!r}; it has {', '.join(entries)}")
        entry = entries[split]
        split_file, split_hash = dataset_dir / entry["file"], entry["content_hash"]
    except (KeyError, TypeError) as err:
        raise DatasetError(f"the manifest of {dataset_dir} is not that of a dataset") from err
    try:
        with np.load(split_file) as stored:
            arrays = {name: stored[name] for name in stored.files}
    except (OSError, ValueError) as err:
        raise DatasetError(f"cannot read {split_file}: {err}") from err
    if content_hash(arrays) != split_hash:
        raise DatasetError(f"{split_file} does not have the content that the manifest records")
    return arrays, version


@dataclass(frozen=True, eq=False)
class ExpertPaths:
    """Every stored path of one split, without targets: what the expert found in each scene.

    Attributes:
        inputs: Scene encodings, shape ``(n, 39)``; the rows of one scene are equal.
        passages: Homotopy labels as indices into ``PASSAGE_NAMES``, shape
            ``(n, 3)``; ``EMPTY_SLOT`` for an obstacle slot without an obstacle.
        scene_seeds: Scene seed of every path, shape ``(n,)``.
        planner_seeds: Planner seed of every path, shape ``(n,)``.
        lengths: Length of every path in joint space, shape ``(n,)`` [rad].
        dataset_version: Content hash of the dataset the split belongs to.
    """

    inputs: np.ndarray
    passages: np.ndarray
    scene_seeds: np.ndarray
    planner_seeds: np.ndarray
    lengths: np.ndarray
    dataset_version: str


def load_expert_paths(dataset_dir: Path, split: str) -> ExpertPaths:
    """Loads every stored path of one split of a finished dataset, with its label and length.

    Nothing is selected and no target is made, so the result does not depend
    on a number of waypoints: it is what the paths of a model are compared
    with, the homotopy classes that the expert found in each scene and the
    lengths of its paths.

    Args:
        dataset_dir: Folder of the dataset.
        split: Name of the split.

    Returns:
        The paths, ordered by scene seed and planner seed.

    Raises:
        DatasetError: If the folder is not a finished dataset, it has no such
            split, or the file of the split does not have the content that the
            manifest records.
    """
    arrays, version = _read_split(dataset_dir, split)
    offsets = arrays["waypoint_offsets"]
    lengths = np.array(
        [
            path_length(arrays["waypoints"][offsets[row] : offsets[row + 1]])
            for row in range(len(offsets) - 1)
        ]
    )
    return ExpertPaths(
        inputs=arrays["inputs"],
        passages=arrays["passages"],
        scene_seeds=arrays["scene_seeds"],
        planner_seeds=arrays["planner_seeds"],
        lengths=lengths,
        dataset_version=version,
    )


def paths_of_scenes(expert: ExpertPaths, scene_seeds: Sequence[int]) -> ExpertPaths:
    """Keeps the stored paths of some scenes.

    Args:
        expert: Every stored path of a split.
        scene_seeds: Seeds of the scenes to keep.

    Returns:
        The paths of those scenes, in their order.
    """
    keep = np.isin(expert.scene_seeds, np.asarray(scene_seeds))
    return ExpertPaths(
        inputs=expert.inputs[keep],
        passages=expert.passages[keep],
        scene_seeds=expert.scene_seeds[keep],
        planner_seeds=expert.planner_seeds[keep],
        lengths=expert.lengths[keep],
        dataset_version=expert.dataset_version,
    )


def selection_and_held_out(expert: ExpertPaths, scenes: int) -> tuple[ExpertPaths, ExpertPaths]:
    """Divides the scenes of a validation split into those a model is selected on and the rest.

    Args:
        expert: Every stored path of the validation split.
        scenes: Number of scenes for the selection, at least 1 and fewer than
            the split has.

    Returns:
        The stored paths of the ``scenes`` scenes with the lowest seeds, on
        which the validation passes of a training run and its model is
        selected, and those of the other scenes, which the selection never
        sees and on which the selected model is reported.

    Raises:
        DatasetError: If the split has no scene left to hold out.
    """
    seeds = np.unique(expert.scene_seeds)
    if not 1 <= scenes < len(seeds):
        raise DatasetError(
            f"{scenes} validation scenes for the selection leave none of the {len(seeds)} "
            "scenes of the split to report on"
        )
    return paths_of_scenes(expert, seeds[:scenes]), paths_of_scenes(expert, seeds[scenes:])


def _partial(path: Path) -> Path:
    """Name of a file while it is being written."""
    return path.with_name(path.name + ".partial")


def _passage_codes(labels: Sequence[tuple[str, ...] | None]) -> np.ndarray:
    """Labels of paths as indices into ``PASSAGE_NAMES``, one column per obstacle slot."""
    codes = np.full((len(labels), MAX_OBSTACLES), EMPTY_SLOT, dtype=np.int8)
    for row, passages in enumerate(labels):
        for slot, passage in enumerate(passages or ()):
            codes[row, slot] = PASSAGE_NAMES.index(passage)
    return codes


def _distinct(scenes: Iterable[Sequence[DatasetRecord]], field: str) -> dict[str, int]:
    """Number of scenes by the number of different classes among their paths."""
    counter = collections.Counter(
        len({getattr(record, field) for record in scene if record.waypoints is not None})
        for scene in scenes
    )
    return {str(count): counter[count] for count in sorted(counter)}


def _shares(labels: Sequence[str]) -> dict[str, dict[str, float | int]]:
    """Count and fraction of every passage label, also of those that never occur."""
    counter = collections.Counter(labels)
    return {
        name: {
            "count": counter[name],
            "fraction": counter[name] / len(labels) if labels else 0.0,
        }
        for name in PASSAGE_NAMES
    }


def _sorted_counts(counter: collections.Counter[str]) -> dict[str, int]:
    """Counts as a dictionary with sorted keys, independent of the order of the records."""
    return {key: counter[key] for key in sorted(counter)}


def _statistics(values: np.ndarray) -> dict[str, float] | None:
    """Mean, median and 95th percentile of some values; ``None`` without any."""
    if not len(values):
        return None
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, _P95)),
    }


def _clearance_statistics(values: np.ndarray) -> dict[str, float] | None:
    """Minimum, 5th percentile, median and 95th percentile; ``None`` without any value."""
    if not len(values):
        return None
    return {
        "min": float(values.min()),
        "p05": float(np.percentile(values, _P05)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, _P95)),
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
