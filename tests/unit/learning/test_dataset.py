"""Tests of dataset records, arrays, statistics and loading, on the analytic test arm."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.survey import NO_SCENE, QueryLog
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    SplitConfig,
    from_dict,
)
from movefree.learning import (
    EMPTY_SLOT,
    PASSAGE_NAMES,
    DatasetError,
    DatasetRecord,
    DatasetWorker,
    content_hash,
    discard_unfinished_arrays,
    load_split,
    split_arrays,
    summarize_paths,
    write_dataset,
)
from movefree.planning import path_length
from movefree.scenes import SceneRejections

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
PLANNER = RRTConnectPlannerConfig(
    time_limit=5.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
    shortcut=ShortcutConfig(max_iterations=20),
)
WAYPOINTS = 12
TRAIN = SplitConfig("train", 0, 4)
TEST = SplitConfig("test", 4, 2)
NO_REJECTIONS = SceneRejections(0, 0, 0, 0)


@pytest.fixture(scope="module")
def worker(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> DatasetWorker:
    scenes = from_dict(SceneConfig, arm3_scenes())
    return DatasetWorker(arm3, scenes, COLLISION, PLANNER, WAYPOINTS, fixtures_root)


@pytest.fixture(scope="module")
def generated(worker: DatasetWorker) -> list[DatasetRecord]:
    """The records of six scenes with three planner seeds each."""
    return [record for seed in range(6) for record in worker.generate(seed, (0, 1, 2))]


def record(
    scene_seed: int,
    planner_seed: int,
    passage: str | None,
    raw_passage: str | None = None,
    waypoints: tuple[tuple[float, ...], ...] = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
) -> DatasetRecord:
    """A hand-made record of a query in a scene with one obstacle."""
    solved = passage is not None
    return DatasetRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        status="success" if solved else "iteration_limit",
        planning_time=0.2,
        iterations=10,
        scene_generation_time=0.1,
        rejections=NO_REJECTIONS,
        scene_input=(float(scene_seed), 0.5),
        waypoints=waypoints if solved else None,
        passages=(passage,) if solved else None,
        raw_waypoint_count=9 if solved else None,
        raw_length=3.0 if solved else None,
        raw_passages=(raw_passage or passage,) if solved else None,
        min_clearance=0.02 if solved else None,
        target_free=True if solved else None,
    )


# Scene 0: left, left, over (raw: left). Scene 1: one path, right. Scene 2: unsolved.
# Scene 3 gave no scene. Scene 5 belongs to the other split.
RECORDS = [
    record(0, 0, "left"),
    record(0, 1, "left"),
    record(0, 2, "over", raw_passage="left"),
    record(1, 0, "right"),
    record(1, 1, None),
    record(2, 0, None),
    dataclasses.replace(record(3, 0, None), status=NO_SCENE, scene_input=None),
    record(5, 0, "under", waypoints=((0.0, 0.0), (2.0, 0.0))),
]


def test_worker_records_every_query_with_its_path_and_labels(
    generated: list[DatasetRecord],
) -> None:
    assert [(item.scene_seed, item.planner_seed) for item in generated] == [
        (seed, planner_seed) for seed in range(6) for planner_seed in (0, 1, 2)
    ]
    for item in generated:
        assert item.status == "success"
        path = np.array(item.waypoints)
        # From the start to the goal of the scene, which the scene input begins with.
        assert path[0].tolist() == list(item.scene_input[:3])
        assert path[-1].tolist() == list(item.scene_input[3:6])
        assert len(item.passages) == len(item.raw_passages) == 1
        assert item.passages[0] in PASSAGE_NAMES
        assert item.raw_waypoint_count >= len(path)
        assert item.raw_length >= path_length(path) - 1e-12
        assert item.min_clearance >= COLLISION.safety_margin
        # A target is the same curve as its path, which the checker accepted.
        assert item.target_free is True
    # The raw label is that of the raw search path, not of the shortened one: for some
    # paths the two differ.
    assert any(item.passages != item.raw_passages for item in generated)
    # The queries of a scene share the scene, and the seeds give different paths.
    assert generated[0].scene_input == generated[1].scene_input
    assert generated[0].scene_input != generated[3].scene_input
    assert len({item.waypoints for item in generated}) > 6


def test_worker_calls_back_after_every_query_and_is_reproducible(
    worker: DatasetWorker, generated: list[DatasetRecord]
) -> None:
    handed_over = []

    again = worker.generate(2, (1, 2), handed_over.append)

    assert handed_over == again
    # Apart from the two times, the records are those of the first generation.
    for new, old in zip(again, generated[7:9], strict=True):
        timeless = {"planning_time": 0.0, "scene_generation_time": 0.0}
        assert dataclasses.replace(new, **timeless) == dataclasses.replace(old, **timeless)


def test_seed_without_a_scene_is_recorded_without_paths(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> None:
    # A box as large as the reach of the arm leaves no start and goal free.
    data = arm3_scenes()
    data["obstacle"] |= {
        "thickness": [{"min": 3.0, "max": 3.0}],
        "width": [{"min": 3.0, "max": 3.0}],
        "height": [{"min": 3.0, "max": 3.0}],
    }
    data["max_pair_attempts"] = 3
    blocked = DatasetWorker(
        arm3, from_dict(SceneConfig, data), COLLISION, PLANNER, WAYPOINTS, fixtures_root
    )

    records = blocked.generate(0, (0, 1))

    assert [item.status for item in records] == [NO_SCENE, NO_SCENE]
    assert all(item.waypoints is None and item.scene_input is None for item in records)
    assert records[0].rejections.pairs_without_obstacle > 0


def test_records_survive_the_query_log(tmp_path: Path, generated: list[DatasetRecord]) -> None:
    with QueryLog(tmp_path / "queries.jsonl", DatasetRecord) as log:
        for item in generated[:4]:
            log.append(item)
        # Every float comes back exactly as it was written.
        assert log.read() == generated[:4]


def test_arrays_hold_the_solved_paths_of_a_split_in_order() -> None:
    arrays = split_arrays(reversed(RECORDS), TRAIN, 5)

    assert arrays["scene_seeds"].tolist() == [0, 0, 0, 1]
    assert arrays["planner_seeds"].tolist() == [0, 1, 2, 0]
    assert arrays["inputs"].tolist() == [[0.0, 0.5], [0.0, 0.5], [0.0, 0.5], [1.0, 0.5]]
    # The three waypoints of a path with one more on each of its two equal segments.
    assert arrays["targets"].shape == (4, 5, 2)
    assert arrays["targets"][0].tolist() == [
        [0.0, 0.0],
        [0.5, 0.0],
        [1.0, 0.0],
        [1.0, 0.5],
        [1.0, 1.0],
    ]
    # The waypoints themselves, one path after the other.
    assert arrays["waypoint_offsets"].tolist() == [0, 3, 6, 9, 12]
    assert arrays["waypoints"][3:6].tolist() == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    # Labels as indices into left, right, over, under; two obstacle slots are empty.
    assert PASSAGE_NAMES == ("left", "right", "over", "under")
    assert arrays["passages"].tolist() == [
        [0, EMPTY_SLOT, EMPTY_SLOT],
        [0, EMPTY_SLOT, EMPTY_SLOT],
        [2, EMPTY_SLOT, EMPTY_SLOT],
        [1, EMPTY_SLOT, EMPTY_SLOT],
    ]
    assert arrays["raw_passages"][:, 0].tolist() == [0, 0, 0, 1]
    assert arrays["min_clearance"].tolist() == [0.02] * 4
    assert arrays["target_free"].tolist() == [True] * 4


def test_split_without_paths_has_arrays_without_rows_in_the_shape_of_the_others() -> None:
    arrays = split_arrays(RECORDS, SplitConfig("empty", 2, 2), 5)

    assert arrays["targets"].shape == (0, 5, 2)
    assert arrays["inputs"].shape == (0, 2)
    assert arrays["waypoints"].shape == (0, 2)
    assert arrays["passages"].shape == (0, 3)
    assert arrays["waypoint_offsets"].tolist() == [0]
    # A dataset without any path has nothing to take a shape from.
    assert split_arrays([], TRAIN, 5)["targets"].shape == (0, 5, 0)


def test_path_without_a_target_is_left_out_of_the_arrays_and_counted() -> None:
    # A path with more waypoints than a target holds is recorded without a target.
    long_path = tuple((0.1 * index, 0.0) for index in range(7))
    without_target = dataclasses.replace(
        record(1, 2, "over", waypoints=long_path), target_free=None
    )
    records = [*RECORDS, without_target]

    arrays = split_arrays(records, TRAIN, 5)
    statistics = summarize_paths(records)

    assert arrays["scene_seeds"].tolist() == [0, 0, 0, 1]
    assert arrays["planner_seeds"].tolist() == [0, 1, 2, 0]
    # It is a path of the dataset all the same: it has a class and counts as solved.
    assert statistics["queries"]["paths"] == 6
    assert statistics["paths_without_target"] == 1
    assert statistics["passages"]["over"]["count"] == 2
    assert statistics["targets_free"] == {"count": 5, "fraction": 5 / 6}
    assert summarize_paths(RECORDS)["paths_without_target"] == 0


def test_worker_records_a_path_that_is_too_long_for_a_target_without_one(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> None:
    # Two waypoints hold only a straight path, and the box is on the direct motion.
    scenes = from_dict(SceneConfig, arm3_scenes())
    short = DatasetWorker(arm3, scenes, COLLISION, PLANNER, 2, fixtures_root)

    records = short.generate(0, (0, 1))

    assert all(item.status == "success" and len(item.waypoints) > 2 for item in records)
    assert all(item.target_free is None for item in records)
    assert all(item.passages is not None for item in records)
    assert len(split_arrays(records, SplitConfig("all", 0, 1), 2)["scene_seeds"]) == 0


def test_content_hash_depends_on_names_values_shapes_and_types_only() -> None:
    arrays = {"a": np.arange(6.0).reshape(2, 3), "b": np.array([1, 2], dtype=np.int64)}
    same = {"b": arrays["b"].copy(), "a": np.asfortranarray(arrays["a"])}

    assert content_hash(arrays) == content_hash(same)
    assert len(content_hash(arrays)) == 64
    changed = [
        {**arrays, "a": arrays["a"] + 1e-12},
        {**arrays, "a": arrays["a"].reshape(3, 2)},
        # The same bytes read as another type.
        {**arrays, "b": arrays["b"].view(np.uint64)},
        {"a": arrays["a"], "c": arrays["b"]},
    ]
    assert len({content_hash(other) for other in changed} | {content_hash(arrays)}) == 5


def test_statistics_count_paths_classes_and_changes() -> None:
    statistics = summarize_paths(RECORDS)

    assert statistics["scenes"] == {"seeds": 5, "not_generated": 1, "without_a_path": 1}
    assert statistics["queries"] == {
        "count": 7,
        "by_status": {"iteration_limit": 2, "success": 5},
        "paths": 5,
    }
    assert statistics["passages"] == {
        "left": {"count": 2, "fraction": 0.4},
        "right": {"count": 1, "fraction": 0.2},
        "over": {"count": 1, "fraction": 0.2},
        "under": {"count": 1, "fraction": 0.2},
    }
    assert statistics["raw_passages"]["left"] == {"count": 3, "fraction": 0.6}
    assert statistics["raw_passages"]["over"] == {"count": 0, "fraction": 0.0}
    # One of five paths changed its class when it was shortened.
    assert statistics["class_changed_by_shortcut"] == {
        "count": 1,
        "fraction": 0.2,
        "changes": {"left to over": 1},
    }
    # Scene 0 has two classes after the shortcut and one before; scenes 1 and 5 have one
    # path; scene 2 has none.
    assert statistics["distinct_classes_per_scene"] == {"0": 1, "1": 2, "2": 1}
    assert statistics["raw_distinct_classes_per_scene"] == {"0": 1, "1": 3}
    assert statistics["targets_free"] == {"count": 5, "fraction": 1.0}
    # Seven queries of 0.2 s, and the five scene seeds took 0.1 s each to generate.
    assert statistics["work_time_s"] == {
        "planning": pytest.approx(1.4),
        "scene_generation": pytest.approx(0.5),
    }
    assert statistics["waypoints_per_path"] == {"mean": 2.8, "median": 3.0, "max": 3}
    assert statistics["planning_time_s"]["median"] == pytest.approx(0.2)
    assert statistics["scene_generation_time_s"]["max"] == pytest.approx(0.1)
    json.dumps(statistics, allow_nan=False)


def test_statistics_of_no_query_are_empty() -> None:
    statistics = summarize_paths([])

    assert statistics["queries"] == {"count": 0, "by_status": {}, "paths": 0}
    assert statistics["class_changed_by_shortcut"]["fraction"] == 0.0
    assert statistics["waypoints_per_path"] is None
    assert statistics["planning_time_s"] is None
    json.dumps(statistics, allow_nan=False)


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    write_dataset(tmp_path, RECORDS, (TRAIN, TEST), 5, {"name": "hand_made"})
    return tmp_path


def test_dataset_is_written_with_a_manifest_and_never_overwritten(dataset_dir: Path) -> None:
    assert sorted(path.name for path in dataset_dir.iterdir()) == [
        "manifest.json",
        "test.npz",
        "train.npz",
    ]
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "hand_made"
    assert manifest["waypoints"] == 5
    assert manifest["passage_names"] == ["left", "right", "over", "under"]
    assert manifest["statistics"]["queries"]["paths"] == 5
    assert manifest["splits"]["train"]["paths"] == 4
    assert manifest["splits"]["train"]["scene_seeds"] == {"first": 0, "count": 4}
    # The statistics of a split are those of its own scenes.
    train, test = (manifest["splits"][name]["statistics"] for name in ("train", "test"))
    assert train == summarize_paths(item for item in RECORDS if item.scene_seed < 4)
    assert (train["queries"]["count"], train["queries"]["paths"]) == (6, 4)
    assert train["passages"]["under"]["count"] == 0
    assert (test["queries"]["paths"], test["passages"]["under"]["count"]) == (1, 1)
    # The hash of a split is that of its arrays, and the dataset has its own.
    assert manifest["splits"]["train"]["content_hash"] == content_hash(
        split_arrays(RECORDS, TRAIN, 5)
    )
    assert manifest["content_hash"] not in (
        manifest["splits"]["train"]["content_hash"],
        manifest["splits"]["test"]["content_hash"],
    )

    before = {path.name: path.read_bytes() for path in dataset_dir.iterdir()}
    with pytest.raises(FileExistsError, match="a dataset is never overwritten"):
        write_dataset(dataset_dir, RECORDS[:3], (TRAIN, TEST), 5, {"name": "again"})
    assert {path.name: path.read_bytes() for path in dataset_dir.iterdir()} == before


def test_nothing_is_written_next_to_a_file_that_exists(tmp_path: Path) -> None:
    # Only the manifest is there, or only the arrays of one split: neither is replaced,
    # and no other file is added.
    for name in ("manifest.json", "test.npz"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / name).write_bytes(b"kept")

        with pytest.raises(FileExistsError, match=name):
            write_dataset(folder, RECORDS, (TRAIN, TEST), 5, {"name": "x"})

        assert [(path.name, path.read_bytes()) for path in folder.iterdir()] == [(name, b"kept")]


def test_arrays_without_a_manifest_are_discarded_and_written_again(
    tmp_path: Path, dataset_dir: Path
) -> None:
    # What a generation leaves behind that was killed while it wrote its arrays.
    folder = tmp_path / "killed"
    folder.mkdir()
    (folder / "train.npz").write_bytes(b"half written")
    (folder / "test.npz.partial").write_bytes(b"half written")
    (folder / "queries.jsonl").write_bytes(b"kept")

    removed = discard_unfinished_arrays(folder, (TRAIN, TEST))

    assert sorted(path.name for path in removed) == ["test.npz.partial", "train.npz"]
    assert [path.name for path in folder.iterdir()] == ["queries.jsonl"]
    manifest = write_dataset(folder, RECORDS, (TRAIN, TEST), 5, {"name": "x"})
    stored = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["content_hash"] == stored["content_hash"]
    # No temporary file stays behind.
    assert sorted(path.name for path in folder.iterdir()) == [
        "manifest.json",
        "queries.jsonl",
        "test.npz",
        "train.npz",
    ]
    # A finished dataset keeps its arrays.
    with pytest.raises(DatasetError, match="is finished: it has manifest.json"):
        discard_unfinished_arrays(folder, (TRAIN, TEST))
    assert (folder / "train.npz").exists()


def test_same_records_give_the_same_content_hash(tmp_path: Path, dataset_dir: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()

    # The records and the splits in another order.
    manifest = write_dataset(other, list(reversed(RECORDS)), (TEST, TRAIN), 5, {"name": "x"})

    stored = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["content_hash"] == stored["content_hash"]
    assert list(manifest["splits"]) == ["test", "train"]
    # Other data gives another hash.
    different = tmp_path / "different"
    different.mkdir()
    assert (
        write_dataset(different, RECORDS[1:], (TRAIN, TEST), 5, {"name": "x"})["content_hash"]
        != stored["content_hash"]
    )


def test_every_path_of_a_split_is_loaded_by_default(dataset_dir: Path) -> None:
    split = load_split(dataset_dir, "train")

    assert split.scene_seeds.tolist() == [0, 0, 0, 1]
    assert split.planner_seeds.tolist() == [0, 1, 2, 0]
    assert split.targets.shape == (4, 5, 2)
    assert split.inputs.shape == (4, 2)
    assert split.passages[:, 0].tolist() == [0, 0, 2, 1]
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert split.dataset_version == manifest["content_hash"]


def test_one_path_per_class_and_scene_can_be_selected_at_load_time(dataset_dir: Path) -> None:
    split = load_split(dataset_dir, "train", selection="one_per_class")

    # Scene 0 has two paths on the left: the one of the lowest planner seed is kept.
    assert split.scene_seeds.tolist() == [0, 0, 1]
    assert split.planner_seeds.tolist() == [0, 2, 0]
    assert split.passages[:, 0].tolist() == [0, 2, 1]
    assert split.targets.shape == (3, 5, 2)
    assert len(split.inputs) == 3


def test_what_is_not_a_finished_dataset_is_not_loaded(dataset_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="has no split 'validation'; it has train, test"):
        load_split(dataset_dir, "validation")
    with pytest.raises(DatasetError, match="selection must be one of all, one_per_class"):
        load_split(dataset_dir, "train", selection="shortest")
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    with pytest.raises(DatasetError, match="is not a finished dataset: manifest.json is missing"):
        load_split(unfinished, "train")
    (unfinished / "manifest.json").write_text('{"content_hash": "0"}', encoding="utf-8")
    with pytest.raises(DatasetError, match="is not that of a dataset"):
        load_split(unfinished, "train")


def test_file_that_was_changed_after_the_manifest_is_refused(dataset_dir: Path) -> None:
    with np.load(dataset_dir / "train.npz") as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["targets"][0, 0, 0] += 1e-9
    np.savez(dataset_dir / "train.npz", **arrays)

    with pytest.raises(DatasetError, match="does not have the content that the manifest records"):
        load_split(dataset_dir, "train")
    # The other split is untouched.
    assert load_split(dataset_dir, "test").planner_seeds.tolist() == [0]
