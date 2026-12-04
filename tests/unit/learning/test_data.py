"""Tests of the data of a training run: selection, target check, normalization, tensors."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from movefree.collision import CollisionChecker
from movefree.config import (
    MAX_OBSTACLES,
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    SplitConfig,
    TrainingDataConfig,
    from_dict,
)
from movefree.learning import (
    DERIVED_SIZE,
    DatasetError,
    DatasetSplit,
    DatasetWorker,
    Normalization,
    TargetCheck,
    ToolFrame,
    TrainingData,
    check_targets,
    check_targets_once,
    code_fingerprint,
    first_scenes,
    load_expert_paths,
    load_memorization_data,
    load_split,
    load_training_data,
    paths_from_outputs,
    target_check_key,
    write_dataset,
)
from movefree.learning import data as data_module
from movefree.scenes import (
    SLOT_FLAG,
    SLOT_GEOMETRY,
    SLOT_SIZE,
    SLOT_YAW,
    SceneGenerator,
    encode_scene,
    encoding_size,
)

EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
EXPERT_MARGIN = 0.02
PLANNER = RRTConnectPlannerConfig(
    time_limit=5.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
    shortcut=ShortcutConfig(max_iterations=20),
)
WAYPOINTS = 12
TRAIN = SplitConfig("train", 0, 6)
VALIDATION = SplitConfig("validation", 6, 2)
DATASET = "arm3_paths"
# The same paths, but one of the validation split goes straight through its box.
BAD_VALIDATION = "arm3_paths_bad_validation"
CPU = torch.device("cpu")

# The same validation scenes with training scenes 8 to 11, in two of which (9 and 11) all
# three paths of the expert are of one class, and in the other two of two classes.
MIXED = "arm3_paths_mixed"
MIXED_TRAIN = SplitConfig("train", 8, 4)

DOF = 2
SLOTS = slice(2 * DOF, None)
# The obstacle slots in an encoding of the test arm, which has three joints.
SLOTS_OF_ARM3 = slice(2 * 3, None)


def hand_made_split() -> DatasetSplit:
    """Three paths of a two-joint robot in two scenes, each scene with one obstacle."""
    inputs = np.zeros((3, encoding_size(DOF)))
    targets = np.array(
        [
            [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0], [3.0, 1.0], [3.0, 1.0]],
            [[4.0, 1.0], [5.0, 1.0], [6.0, 1.0], [7.0, 1.0]],
        ]
    )
    inputs[:, :DOF] = targets[:, 0]
    inputs[:, DOF : 2 * DOF] = targets[:, -1]
    # Slot 0: position, size, sine and cosine of the yaw, flag. The other slots are empty.
    inputs[:2, 2 * DOF : 2 * DOF + SLOT_SIZE] = [0.5, 0.0, 0.3, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    inputs[2, 2 * DOF : 2 * DOF + SLOT_SIZE] = [0.8, 0.0, 0.3, 0.1, 0.5, 0.4, 0.0, 1.0, 1.0]
    return DatasetSplit(
        inputs=inputs,
        targets=targets,
        passages=np.array([[0, -1, -1], [1, -1, -1], [0, -1, -1]], dtype=np.int8),
        scene_seeds=np.array([4, 4, 9]),
        planner_seeds=np.array([0, 1, 0]),
        dataset_version="hand_made",
    )


def slots(inputs: np.ndarray) -> np.ndarray:
    return inputs[..., SLOTS].reshape(*inputs.shape[:-1], MAX_OBSTACLES, SLOT_SIZE)


def arm3_slots(inputs: np.ndarray) -> np.ndarray:
    return inputs[..., SLOTS_OF_ARM3].reshape(*inputs.shape[:-1], MAX_OBSTACLES, SLOT_SIZE)


@pytest.fixture(scope="module")
def data_dir(
    arm3: RobotConfig,
    arm3_scenes: Callable[[], dict],
    fixtures_root: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """A data directory with one dataset of the test arm: 8 scenes, 3 planner seeds each.

    The expert plans at twice the margin of the evaluation, as for a real dataset.
    """
    scenes = from_dict(SceneConfig, arm3_scenes())
    worker = DatasetWorker(
        arm3, scenes, EVALUATION, PLANNER, WAYPOINTS, EXPERT_MARGIN, fixtures_root
    )
    records = [record for seed in range(12) for record in worker.generate(seed, (0, 1, 2))]
    directory = tmp_path_factory.mktemp("data")
    last = max(
        index for index, record in enumerate(records) if record.scene_seed in VALIDATION.scene_seeds
    )
    straight = dataclasses.replace(
        records[last], waypoints=(records[last].waypoints[0], records[last].waypoints[-1])
    )
    for name, stored in ((DATASET, records), (BAD_VALIDATION, [*records[:last], straight])):
        (directory / name).mkdir()
        # The manifest records the planner seeds, as that of a generated dataset does.
        provenance = {"name": name, "config": {"planner_seeds": [0, 1, 2]}}
        write_dataset(directory / name, stored, (TRAIN, VALIDATION), WAYPOINTS, provenance)
    (directory / MIXED).mkdir()
    provenance = {"name": MIXED, "config": {"planner_seeds": [0, 1, 2]}}
    write_dataset(directory / MIXED, records, (MIXED_TRAIN, VALIDATION), WAYPOINTS, provenance)
    return directory


def data_config(**changes: object) -> TrainingDataConfig:
    values = {
        "dataset": DATASET,
        "train_split": "train",
        "validation_split": "validation",
        "waypoints": WAYPOINTS,
        "selection": "all",
        "train_scene_fraction": 1.0,
    }
    return TrainingDataConfig(**(values | changes))


def test_normalization_is_measured_on_all_waypoints_and_on_the_obstacles() -> None:
    split = hand_made_split()

    normalization = Normalization.fit(split)

    waypoints = split.targets.reshape(-1, DOF)
    assert normalization.dof == DOF
    assert normalization.joint_mean.tolist() == pytest.approx([waypoints[:, 0].mean(), 1.0])
    assert normalization.joint_std[0] == pytest.approx(waypoints[:, 0].std())
    # One obstacle per path: two at x = 0.5, one at x = 0.8; widths 0.2, 0.2 and 0.5.
    assert normalization.obstacle_mean.tolist() == pytest.approx([0.6, 0.0, 0.3, 0.1, 0.3, 0.4])
    assert normalization.obstacle_std[[0, 4]].tolist() == pytest.approx(
        [np.std([0.5, 0.5, 0.8]), np.std([0.2, 0.2, 0.5])]
    )


def test_value_that_does_not_vary_is_only_shifted() -> None:
    split = hand_made_split()

    normalization = Normalization.fit(split)

    # The second joint is 1 everywhere; height, thickness and y of the obstacles are equal.
    # The standard deviation of three times 0.1 is not exactly zero (1.4e-17), and a
    # division by it would turn rounding noise into values of the order of 1.
    assert np.std([0.1, 0.1, 0.1]) > 0.0
    assert normalization.joint_std[1] == 1.0
    assert normalization.obstacle_std[[1, 2, 3, 5]].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert normalization.normalize_joints(split.targets)[..., 1].tolist() == [[0.0] * 4] * 3
    normalized = normalization.normalize_inputs(split.inputs)
    constant = normalized[:, SLOTS].reshape(3, MAX_OBSTACLES, SLOT_SIZE)[:, 0, [1, 2, 3, 5]]
    assert constant == pytest.approx(np.zeros((3, 4)), abs=1e-15)


def test_values_that_differ_by_rounding_only_do_not_vary() -> None:
    split = hand_made_split()
    inputs = split.inputs.copy()
    targets = split.targets.copy()
    # The height of one box and one waypoint of the second joint, one step of float64 off.
    inputs[1, 2 * DOF + 5] = np.nextafter(0.4, 1.0)
    targets[0, 1, 1] = np.nextafter(1.0, 2.0)

    normalization = Normalization.fit(dataclasses.replace(split, inputs=inputs, targets=targets))

    assert normalization.obstacle_std[5] == 1.0
    assert normalization.joint_std[1] == 1.0
    assert np.abs(normalization.normalize_joints(targets)[..., 1]).max() < 1e-15
    # A small spread that is real is kept as it is: a width that varies by a micrometer.
    inputs[1, 2 * DOF + 5] = 0.4 + 1e-6
    fitted = Normalization.fit(dataclasses.replace(split, inputs=inputs))
    assert fitted.obstacle_std[5] == pytest.approx(np.std([0.4, 0.4 + 1e-6, 0.4]))


def test_joint_angles_are_normalized_and_turned_back() -> None:
    split = hand_made_split()
    normalization = Normalization.fit(split)

    normalized = normalization.normalize_joints(split.targets)

    assert normalized.shape == split.targets.shape
    assert normalized.reshape(-1, DOF)[:, 0].mean() == pytest.approx(0.0, abs=1e-12)
    assert normalized.reshape(-1, DOF)[:, 0].std() == pytest.approx(1.0)
    assert normalization.denormalize_joints(normalized) == pytest.approx(split.targets, abs=1e-12)


def test_inputs_are_normalized_but_yaw_flag_and_empty_slots_are_kept() -> None:
    split = hand_made_split()
    normalization = Normalization.fit(split)

    normalized = normalization.normalize_inputs(split.inputs)

    # Start and goal are joint angles, normalized like the waypoints of a target.
    assert normalized[:, :DOF] == pytest.approx(normalization.normalize_joints(split.targets[:, 0]))
    assert normalized[:, DOF : 2 * DOF] == pytest.approx(
        normalization.normalize_joints(split.targets[:, -1])
    )
    first = slots(normalized)[:, 0]
    assert first[:, SLOT_GEOMETRY] == pytest.approx(
        (slots(split.inputs)[:, 0, SLOT_GEOMETRY] - normalization.obstacle_mean)
        / normalization.obstacle_std
    )
    assert first[:, SLOT_GEOMETRY].mean(axis=0) == pytest.approx(np.zeros(6), abs=1e-12)
    assert np.array_equal(first[:, SLOT_YAW], slots(split.inputs)[:, 0, SLOT_YAW])
    assert first[:, SLOT_FLAG].tolist() == [1.0, 1.0, 1.0]
    # An empty slot stays all zeros, although the mean of a present obstacle is not zero.
    assert not slots(normalized)[:, 1:].any()
    # The raw inputs are not changed.
    assert np.array_equal(split.inputs, hand_made_split().inputs)
    # One encoding is normalized like a row of many.
    assert np.array_equal(normalization.normalize_inputs(split.inputs[2]), normalized[2])


def test_normalization_that_hides_the_obstacles_empties_every_slot() -> None:
    split = hand_made_split()
    seen = Normalization.fit(split)

    hidden = Normalization.fit(split, hide_obstacles=True)

    assert hidden.hide_obstacles and not seen.hide_obstacles
    # The statistics are measured as before; only what the model is shown differs.
    for field in ("joint_mean", "joint_std", "obstacle_mean", "obstacle_std"):
        assert np.array_equal(getattr(hidden, field), getattr(seen, field))
    normalized = hidden.normalize_inputs(split.inputs)
    assert np.array_equal(
        normalized[:, : 2 * DOF], seen.normalize_inputs(split.inputs)[:, : 2 * DOF]
    )
    assert not normalized[:, SLOTS].any()
    # Every scene looks like the same scene without an obstacle.
    without = split.inputs.copy()
    without[:, SLOTS] = 0.0
    assert np.array_equal(normalized, seen.normalize_inputs(without))
    assert np.array_equal(hidden.denormalize_inputs(normalized)[:, SLOTS], without[:, SLOTS])
    # The raw inputs and the targets are not changed.
    assert np.array_equal(split.inputs, hand_made_split().inputs)
    assert np.array_equal(
        hidden.normalize_targets(split.inputs, split.targets),
        seen.normalize_targets(split.inputs, split.targets),
    )


def test_training_data_that_hides_the_obstacles_keeps_the_true_scenes_beside_the_tensors(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    arguments = (data_dir, arm3, EVALUATION, fixtures_root, CPU)
    seen = load_training_data(data_config(), *arguments)

    hidden = load_training_data(data_config(hide_obstacles=True), *arguments)

    assert hidden.normalization.hide_obstacles
    for split, reference in ((hidden.train, seen.train), (hidden.validation, seen.validation)):
        # The model is shown no obstacle in either split...
        assert not split.inputs[:, SLOTS_OF_ARM3].any()
        assert torch.equal(split.inputs[:, :6], reference.inputs[:, :6])
        assert torch.equal(split.targets, reference.targets)
        # ...while the paths keep their true scenes, for the judgment of the validation.
        assert split.paths.inputs[:, SLOTS_OF_ARM3].any()
        assert np.array_equal(split.paths.inputs, reference.paths.inputs)
    memorized = load_memorization_data(
        data_config(dataset=MIXED, hide_obstacles=True), *arguments, scenes=1, expert_classes=1
    )
    assert memorized.normalization.hide_obstacles
    assert not memorized.train.inputs[:, SLOTS_OF_ARM3].any()


def test_normalization_needs_paths_obstacles_and_encodings_of_its_robot() -> None:
    split = hand_made_split()
    empty = dataclasses.replace(split, inputs=split.inputs[:0], targets=split.targets[:0])
    with pytest.raises(DatasetError, match="cannot be fitted to a split without paths"):
        Normalization.fit(empty)
    no_obstacle = split.inputs.copy()
    no_obstacle[:, SLOTS] = 0.0
    with pytest.raises(DatasetError, match="without an obstacle in any scene"):
        Normalization.fit(dataclasses.replace(split, inputs=no_obstacle))
    with pytest.raises(DatasetError, match="a robot with 2 joints have 31 values"):
        Normalization.fit(dataclasses.replace(split, inputs=split.inputs[:, :-1]))
    with pytest.raises(DatasetError, match="a robot with 2 joints have 31 values"):
        Normalization.fit(split).normalize_inputs(np.zeros(encoding_size(3)))


def test_paths_are_the_denormalized_outputs_between_the_start_and_goal_of_the_input() -> None:
    split = hand_made_split()
    normalization = Normalization.fit(split)
    outputs = normalization.normalize_joints(split.targets[:, 1:-1]).astype(np.float32)

    paths = paths_from_outputs(normalization, split.inputs, outputs)

    assert paths.shape == split.targets.shape
    assert paths.dtype == np.float64
    assert paths[:, 1:-1] == pytest.approx(split.targets[:, 1:-1], abs=1e-6)
    # The ends are copied bit for bit, whatever the model computes in.
    odd = split.inputs.copy()
    odd[:, :DOF] += 1.0 / 3.0
    odd[:, DOF : 2 * DOF] -= 1e-13
    paths = paths_from_outputs(normalization, odd, outputs)
    assert np.array_equal(paths[:, 0], odd[:, :DOF])
    assert np.array_equal(paths[:, -1], odd[:, DOF : 2 * DOF])


def test_paths_are_built_for_one_scene_and_for_several_samples_of_many() -> None:
    split = hand_made_split()
    normalization = Normalization.fit(split)
    outputs = normalization.normalize_joints(split.targets[:, 1:-1])

    one = paths_from_outputs(normalization, split.inputs[0], outputs[0])
    assert one.shape == (4, DOF)
    assert one == pytest.approx(split.targets[0])
    # Five samples per scene: inputs (3, 5, size) with outputs (3, 5, K - 2, dof).
    many = paths_from_outputs(
        normalization,
        np.repeat(split.inputs[:, None], 5, axis=1),
        np.repeat(outputs[:, None], 5, axis=1),
    )
    assert many.shape == (3, 5, 4, DOF)
    assert many[:, 3] == pytest.approx(split.targets)

    with pytest.raises(DatasetError, match="do not belong to inputs"):
        paths_from_outputs(normalization, split.inputs, outputs[:2])
    with pytest.raises(DatasetError, match="do not belong to inputs"):
        paths_from_outputs(normalization, split.inputs, outputs[..., :1])
    # One waypoint is not a path: the outputs of one scene have two dimensions.
    with pytest.raises(DatasetError, match="do not belong to inputs"):
        paths_from_outputs(normalization, split.inputs[0], outputs[0, 0])
    with pytest.raises(DatasetError, match="do not belong to inputs"):
        paths_from_outputs(normalization, split.inputs[0], np.float64(0.0))


def test_share_of_the_scenes_keeps_the_lowest_seeds_with_all_their_paths() -> None:
    split = hand_made_split()

    half = first_scenes(split, 0.5)

    assert half.scene_seeds.tolist() == [4, 4]
    assert half.planner_seeds.tolist() == [0, 1]
    assert np.array_equal(half.inputs, split.inputs[:2])
    assert np.array_equal(half.targets, split.targets[:2])
    assert np.array_equal(half.passages, split.passages[:2])
    assert half.dataset_version == split.dataset_version
    assert first_scenes(split, 1.0).scene_seeds.tolist() == [4, 4, 9]
    # Half a scene is rounded up: a quarter of two scenes is one scene, 0.75 are both.
    assert first_scenes(split, 0.25).scene_seeds.tolist() == [4, 4]
    assert first_scenes(split, 0.75).scene_seeds.tolist() == [4, 4, 9]
    with pytest.raises(DatasetError, match="a share of 0.2 of the 2 scenes .* leaves no scene"):
        first_scenes(split, 0.2)


def test_shares_of_the_scenes_are_nested(data_dir: Path) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)

    counts = {}
    for fraction in (0.25, 0.5, 1.0):
        kept = first_scenes(split, fraction)
        counts[fraction] = sorted(set(kept.scene_seeds.tolist()))
        # A scene keeps all of its paths.
        assert len(kept.targets) == np.isin(split.scene_seeds, counts[fraction]).sum()
    # 6 scenes: 0.25 of them are 1.5 scenes, rounded to 2.
    assert counts == {0.25: [0, 1], 0.5: [0, 1, 2], 1.0: [0, 1, 2, 3, 4, 5]}


def test_targets_of_the_expert_pass_the_check_of_the_evaluation(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    for waypoints in (WAYPOINTS, 2 * WAYPOINTS):
        for name in ("train", "validation"):
            split = load_split(data_dir / DATASET, name, waypoints=waypoints)
            assert len(split.targets)
            check_targets(split, name, arm3, EVALUATION, fixtures_root)


def test_target_that_comes_too_close_ends_the_loading(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    # The expert kept 0.02 m: a checker that asks for 0.05 m refuses its paths.
    strict = dataclasses.replace(EVALUATION, safety_margin=0.05)

    with pytest.raises(DatasetError) as error:
        check_targets(split, "train", arm3, strict, fixtures_root)

    message = str(error.value)
    assert f"of the {len(split.targets)} targets of the split 'train' with 12 waypoints" in message
    assert "do not pass the check of the evaluation at a safety margin of 0.05 m" in message
    assert "scene seed 0, planner seed 0 (collides or leaves the joint limits)" in message


def test_one_colliding_target_among_free_ones_is_found_and_named(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    targets = split.targets.copy()
    row = len(targets) - 1
    # The straight motion from start to goal passes through the box of every scene.
    targets[row] = np.linspace(targets[row, 0], targets[row, -1], WAYPOINTS)

    with pytest.raises(DatasetError) as error:
        check_targets(
            dataclasses.replace(split, targets=targets), "train", arm3, EVALUATION, fixtures_root
        )

    seeds = f"scene seed {split.scene_seeds[row]}, planner seed {split.planner_seeds[row]}"
    assert f"1 of the {len(targets)} targets" in str(error.value)
    assert f"{seeds} (collides or leaves the joint limits)" in str(error.value)


def test_target_outside_the_joint_limits_ends_the_loading(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    narrow = dataclasses.replace(
        arm3,
        joints=tuple(
            dataclasses.replace(
                joint,
                position_min=-0.01,
                position_max=0.01,
                start_goal_min=-0.005,
                start_goal_max=0.005,
            )
            for joint in arm3.joints
        ),
    )

    with pytest.raises(DatasetError, match="collides or leaves the joint limits"):
        check_targets(split, "train", narrow, EVALUATION, fixtures_root)


def test_target_that_does_not_end_at_the_start_and_goal_of_its_input_ends_the_loading(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    dof = len(arm3.joints)
    # The start or the goal of the second path differs in the last bits: a model would
    # copy another start or goal than the one its target has.
    for column in (0, dof - 1, dof, 2 * dof - 1):
        inputs = split.inputs.copy()
        inputs[1, column] += 1e-12

        with pytest.raises(DatasetError) as error:
            check_targets(
                dataclasses.replace(split, inputs=inputs), "train", arm3, EVALUATION, fixtures_root
            )

        seeds = f"scene seed {split.scene_seeds[1]}, planner seed {split.planner_seeds[1]}"
        assert f"1 of the {len(split.targets)} targets" in str(error.value)
        assert f"{seeds} (has other ends)" in str(error.value)


def test_every_segment_of_a_target_is_checked_from_its_start_to_its_goal(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    one = dataclasses.replace(
        split,
        inputs=split.inputs[:1],
        targets=split.targets[:1],
        passages=split.passages[:1],
        scene_seeds=split.scene_seeds[:1],
        planner_seeds=split.planner_seeds[:1],
    )
    checked = []
    is_segment_free = CollisionChecker.is_segment_free

    def record(checker: CollisionChecker, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        checked.append((q_from.copy(), q_to.copy()))
        return is_segment_free(checker, q_from, q_to)

    monkeypatch.setattr(CollisionChecker, "is_segment_free", record)

    check_targets(one, "train", arm3, EVALUATION, fixtures_root)

    target = one.targets[0]
    assert len(checked) == WAYPOINTS - 1
    for index, (q_from, q_to) in enumerate(checked):
        assert np.array_equal(q_from, target[index])
        assert np.array_equal(q_to, target[index + 1])


def test_target_with_a_value_that_is_not_a_number_is_named_as_a_failure(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    # In an inner waypoint, and in the goal, where the ends differ as well.
    for waypoint in (5, WAYPOINTS - 1):
        targets = split.targets.copy()
        targets[2, waypoint, 1] = np.nan

        with pytest.raises(DatasetError) as error:
            check_targets(
                dataclasses.replace(split, targets=targets),
                "train",
                arm3,
                EVALUATION,
                fixtures_root,
            )

        seeds = f"scene seed {split.scene_seeds[2]}, planner seed {split.planner_seeds[2]}"
        assert f"1 of the {len(targets)} targets" in str(error.value)
        assert f"{seeds} (has values that are not finite)" in str(error.value)


def test_input_that_is_not_the_encoding_of_a_scene_is_named(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    inputs = split.inputs.copy()
    inputs[1:, 2 * len(arm3.joints) + SLOT_FLAG] = 0.5

    with pytest.raises(DatasetError) as error:
        check_targets(
            dataclasses.replace(split, inputs=inputs), "train", arm3, EVALUATION, fixtures_root
        )

    # The first path whose input is refused is named, not the first path of the split.
    seeds = f"scene seed {split.scene_seeds[1]}, planner seed {split.planner_seeds[1]}"
    assert "is not the encoding of a scene" in str(error.value)
    assert seeds in str(error.value)
    assert "presence flag of a slot must be 0 or 1" in str(error.value)


def test_targets_are_checked_in_the_world_frame_of_a_robot_whose_base_is_off_the_origin(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], arm3_offset_root: Path
) -> None:
    # An input holds the box relative to the base. With the base 3.6 m from the origin, a
    # box that is placed without the offset is out of reach of the arm, and nothing collides.
    scenes = from_dict(SceneConfig, arm3_scenes())
    generator = SceneGenerator(arm3, scenes, EVALUATION, arm3_offset_root)
    generated = [generator.generate(seed) for seed in range(4)]
    inputs = np.array([encode_scene(scene, generator.base_position) for scene in generated])
    # The straight motion from start to goal passes through the box of every scene.
    straight = np.array(
        [np.linspace(scene.q_start, scene.q_goal, WAYPOINTS) for scene in generated]
    )
    split = DatasetSplit(
        inputs=inputs,
        targets=straight,
        passages=np.zeros((4, MAX_OBSTACLES), dtype=np.int8),
        scene_seeds=np.arange(4),
        planner_seeds=np.zeros(4, dtype=np.int64),
        dataset_version="offset_base",
    )

    with pytest.raises(DatasetError) as error:
        check_targets(split, "train", arm3, EVALUATION, arm3_offset_root)

    assert "4 of the 4 targets" in str(error.value)
    assert "scene seed 3, planner seed 0 (collides or leaves the joint limits)" in str(error.value)
    # Without their boxes the same motions are free: it is the box that they hit.
    no_box = inputs.copy()
    no_box[:, SLOTS_OF_ARM3] = 0.0
    check_targets(
        dataclasses.replace(split, inputs=no_box), "train", arm3, EVALUATION, arm3_offset_root
    )


def test_check_refuses_paths_of_another_robot(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    two_joints = dataclasses.replace(split, targets=split.targets[..., :2])

    with pytest.raises(DatasetError, match="have 2 joints, the robot 'arm3' has 3"):
        check_targets(two_joints, "train", arm3, EVALUATION, fixtures_root)
    with pytest.raises(DatasetError, match="a robot with 3 joints have 33 values"):
        check_targets(
            dataclasses.replace(split, inputs=split.inputs[:, :-1]),
            "train",
            arm3,
            EVALUATION,
            fixtures_root,
        )


def test_training_data_holds_normalized_tensors_of_both_splits(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    data = load_training_data(data_config(), data_dir, arm3, EVALUATION, fixtures_root, CPU)

    dof = len(arm3.joints)
    train = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    validation = load_split(data_dir / DATASET, "validation", waypoints=WAYPOINTS)
    assert data.dataset_version == train.dataset_version
    # Every stored path of the validation split, for the validation of generated paths.
    expert = load_expert_paths(data_dir / DATASET, "validation")
    assert np.array_equal(data.validation_expert.inputs, expert.inputs)
    assert np.array_equal(data.validation_expert.lengths, expert.lengths)
    assert data.validation_expert.scene_seeds.tolist() == validation.scene_seeds.tolist()
    assert np.array_equal(data.train.paths.targets, train.targets)
    assert np.array_equal(data.validation.paths.inputs, validation.inputs)
    for split in (data.train, data.validation):
        count = len(split.paths.targets)
        assert count
        assert split.inputs.shape == (count, encoding_size(dof))
        # A model predicts the inner waypoints only.
        assert split.targets.shape == (count, WAYPOINTS - 2, dof)
        assert split.inputs.dtype == split.targets.dtype == torch.float32
        assert split.inputs.device == split.targets.device == CPU
        # The tensors are the normalized arrays, and they lead back to the targets.
        assert split.inputs.numpy() == pytest.approx(
            data.normalization.normalize_inputs(split.paths.inputs), abs=1e-6
        )
        paths = paths_from_outputs(data.normalization, split.paths.inputs, split.targets.numpy())
        assert paths == pytest.approx(split.paths.targets, abs=1e-5)
        assert np.array_equal(paths[:, 0], split.paths.inputs[:, :dof])
        assert np.array_equal(paths[:, -1], split.paths.inputs[:, dof : 2 * dof])
    # The normalization comes from the training paths alone.
    fitted = Normalization.fit(train)
    assert np.array_equal(data.normalization.joint_mean, fitted.joint_mean)
    assert np.array_equal(data.normalization.obstacle_std, fitted.obstacle_std)
    assert data.train.targets.reshape(-1, dof).mean(dim=0).numpy() != pytest.approx(
        data.validation.targets.reshape(-1, dof).mean(dim=0).numpy(), abs=1e-3
    )


def test_training_data_follows_the_selection_the_share_and_the_number_of_waypoints(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    everything = load_training_data(data_config(), data_dir, arm3, EVALUATION, fixtures_root, CPU)
    config = data_config(selection="one_per_class", train_scene_fraction=0.5, waypoints=20)

    data = load_training_data(config, data_dir, arm3, EVALUATION, fixtures_root, CPU)

    selected = load_split(data_dir / DATASET, "train", waypoints=20, selection="one_per_class")
    assert sorted(set(data.train.paths.scene_seeds.tolist())) == [0, 1, 2]
    assert len(data.train.targets) == (selected.scene_seeds <= 2).sum()
    # The normalization is that of the paths that are used: the kept scenes, the selected
    # paths and this number of waypoints, not the whole split.
    used = Normalization.fit(data.train.paths)
    whole = Normalization.fit(selected)
    assert np.array_equal(data.normalization.joint_mean, used.joint_mean)
    assert np.array_equal(data.normalization.obstacle_std, used.obstacle_std)
    assert not np.allclose(data.normalization.joint_mean, whole.joint_mean, atol=1e-6)
    assert not np.allclose(data.normalization.joint_mean, everything.normalization.joint_mean)
    assert len(data.train.targets) < len(everything.train.targets)
    assert data.train.targets.shape[1] == 18
    # The expert paths of the validation scenes are all stored ones, whatever the selection.
    assert len(data.validation_expert.scene_seeds) == len(everything.validation.paths.targets)
    assert len(data.validation_expert.scene_seeds) >= len(data.validation.targets)
    # The validation split is selected the same way but used whole.
    assert sorted(set(data.validation.paths.scene_seeds.tolist())) == [6, 7]
    assert len(data.validation.targets) == len(
        load_split(
            data_dir / DATASET, "validation", waypoints=20, selection="one_per_class"
        ).targets
    )


def test_training_data_uses_the_paths_of_the_first_planner_seeds_in_both_splits(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    everything = load_training_data(data_config(), data_dir, arm3, EVALUATION, fixtures_root, CPU)

    first = load_training_data(
        data_config(planner_seeds=1), data_dir, arm3, EVALUATION, fixtures_root, CPU
    )
    two = load_training_data(
        data_config(planner_seeds=2, selection="one_per_class"),
        data_dir,
        arm3,
        EVALUATION,
        fixtures_root,
        CPU,
    )

    # Planner seed 0 alone, in training and in validation alike, from every scene it solved.
    for split, whole in (
        (first.train, everything.train),
        (first.validation, everything.validation),
    ):
        assert set(split.paths.planner_seeds.tolist()) == {0}
        assert len(split.targets) == (whole.paths.planner_seeds == 0).sum()
    # The selection chooses among the paths of the first k planner seeds.
    assert set(two.train.paths.planner_seeds.tolist()) <= {0, 1}
    assert len(two.train.targets) == len(
        load_split(
            data_dir / DATASET,
            "train",
            waypoints=WAYPOINTS,
            selection="one_per_class",
            planner_seeds=2,
        ).targets
    )
    # The classes of the expert stay those of every stored path.
    assert len(first.validation_expert.scene_seeds) == len(everything.validation.paths.targets)
    # Other paths, so another check: the check of one k is not reused for another.
    keys = {
        target_check_key(split, arm3, EVALUATION, fixtures_root)
        for split in (everything.train.paths, first.train.paths)
    }
    assert len(keys) == 2


def test_training_data_is_not_loaded_when_a_target_fails_or_the_dataset_is_missing(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    strict = dataclasses.replace(EVALUATION, safety_margin=0.05)
    with pytest.raises(DatasetError, match="targets of the split 'train' .* do not pass"):
        load_training_data(data_config(), data_dir, arm3, strict, fixtures_root, CPU)
    # The targets of the validation split are checked like those of the training split.
    with pytest.raises(DatasetError, match="1 of the .* targets of the split 'validation'"):
        load_training_data(
            data_config(dataset=BAD_VALIDATION), data_dir, arm3, EVALUATION, fixtures_root, CPU
        )
    with pytest.raises(DatasetError, match="is not a finished dataset"):
        load_training_data(
            data_config(dataset="missing"), data_dir, arm3, EVALUATION, fixtures_root, CPU
        )
    with pytest.raises(DatasetError, match="has no split 'held_out'"):
        load_training_data(
            data_config(validation_split="held_out"),
            data_dir,
            arm3,
            EVALUATION,
            fixtures_root,
            CPU,
        )


def test_memorization_data_is_a_few_scenes_of_one_class_validated_on_themselves(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = load_expert_paths(data_dir / MIXED, "train")
    classes = {
        int(seed): {
            tuple(labels) for labels in expert.passages[expert.scene_seeds == seed].tolist()
        }
        for seed in np.unique(expert.scene_seeds)
    }
    one_class = [seed for seed, found in classes.items() if len(found) == 1]
    two_classes = [seed for seed, found in classes.items() if len(found) == 2]
    # The dataset has scenes of both kinds, or the test would show nothing.
    assert (one_class, two_classes) == ([9, 11], [8, 10])
    config = data_config(dataset=MIXED)
    arguments = (data_dir, arm3, EVALUATION, fixtures_root, CPU)

    data = load_memorization_data(config, *arguments, scenes=2, expert_classes=1)

    # The scenes in which the expert found one class, with all their paths.
    assert sorted(set(data.train.paths.scene_seeds.tolist())) == [9, 11]
    # Training and validation are the same paths, and the expert paths are those scenes'.
    assert data.validation is data.train
    assert sorted(set(data.validation_expert.scene_seeds.tolist())) == [9, 11]
    assert len(data.validation_expert.scene_seeds) == 6
    everything = load_split(data_dir / MIXED, "train", waypoints=WAYPOINTS)
    rows = np.isin(everything.scene_seeds, [9, 11])
    assert np.array_equal(data.train.paths.targets, everything.targets[rows])
    assert data.dataset_version == everything.dataset_version
    # The normalization is that of the learned paths alone.
    assert np.array_equal(
        data.normalization.joint_mean, Normalization.fit(data.train.paths).joint_mean
    )
    assert data.train.targets.shape == (6, WAYPOINTS - 2, len(arm3.joints))
    # Fewer scenes: those with the lowest seeds.
    first = load_memorization_data(config, *arguments, scenes=1, expert_classes=1)
    assert set(first.train.paths.scene_seeds.tolist()) == {9}
    # The validation is on the learned scenes only, not on all that qualify.
    assert set(first.validation_expert.scene_seeds.tolist()) == {9}
    # Scenes of two classes can be asked for as well.
    other = load_memorization_data(config, *arguments, scenes=2, expert_classes=2)
    assert sorted(set(other.train.paths.scene_seeds.tolist())) == [8, 10]
    # With one path per class, a scene of one class has one path.
    selected = load_memorization_data(
        data_config(dataset=MIXED, selection="one_per_class"),
        *arguments,
        scenes=2,
        expert_classes=1,
    )
    assert selected.train.paths.scene_seeds.tolist() == [9, 11]
    # The expert paths are all stored ones, whatever the selection.
    assert len(selected.validation_expert.scene_seeds) == 6


def test_memorization_data_of_the_first_planner_seed_has_a_path_in_every_scene(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    config = data_config(dataset=MIXED, selection="one_per_class", planner_seeds=1)

    data = load_memorization_data(
        config, data_dir, arm3, EVALUATION, fixtures_root, CPU, scenes=2, expert_classes=1
    )

    # Scenes in which the expert found one class among all its paths and planner seed 0
    # found a path: two scenes with one path each, of seed 0.
    assert len(set(data.train.paths.scene_seeds.tolist())) == 2
    assert len(data.train.targets) == 2
    assert set(data.train.paths.planner_seeds.tolist()) == {0}
    assert set(data.validation_expert.scene_seeds.tolist()) == set(
        data.train.paths.scene_seeds.tolist()
    )


def test_memorization_data_refuses_what_the_split_does_not_have(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    arguments = (data_config(dataset=MIXED), data_dir, arm3, EVALUATION, fixtures_root, CPU)

    with pytest.raises(DatasetError, match=r"has 2 scenes in which the expert found 1 class"):
        load_memorization_data(*arguments, scenes=3, expert_classes=1)
    with pytest.raises(DatasetError, match="has 0 scenes in which the expert found 3"):
        load_memorization_data(*arguments, scenes=1, expert_classes=3)
    with pytest.raises(ValueError, match="scenes and expert_classes must be at least 1"):
        load_memorization_data(*arguments, scenes=0, expert_classes=1)
    strict = dataclasses.replace(EVALUATION, safety_margin=0.05)
    with pytest.raises(DatasetError, match="do not pass the check of the evaluation"):
        load_memorization_data(
            arguments[0], data_dir, arm3, strict, fixtures_root, CPU, scenes=1, expert_classes=1
        )


def test_normalized_inputs_are_turned_back_into_the_encodings() -> None:
    split = hand_made_split()
    normalization = Normalization.fit(split)

    back = normalization.denormalize_inputs(normalization.normalize_inputs(split.inputs))

    assert back == pytest.approx(split.inputs, abs=1e-12)
    # An empty slot stays all zeros on the way back as well.
    assert not slots(back)[:, 1:].any()
    assert np.array_equal(slots(back)[:, 0, SLOT_FLAG], slots(split.inputs)[:, 0, SLOT_FLAG])
    # One encoding, and what a network is given: the values after float32.
    assert normalization.denormalize_inputs(
        normalization.normalize_inputs(split.inputs[1])
    ) == pytest.approx(split.inputs[1], abs=1e-12)
    as_tensor = normalization.normalize_inputs(split.inputs).astype(np.float32)
    assert normalization.denormalize_inputs(as_tensor) == pytest.approx(split.inputs, abs=1e-6)
    with pytest.raises(DatasetError, match="inputs of this normalization have 31 values"):
        normalization.denormalize_inputs(np.zeros(encoding_size(3)))


def test_check_that_passed_is_not_made_again_for_the_same_key(
    data_dir: Path,
    arm3: RobotConfig,
    fixtures_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    cache = tmp_path / "data" / "target_checks"
    calls: list[str] = []
    original = check_targets

    def counted(paths: DatasetSplit, name: str, *arguments: object) -> None:
        calls.append(name)
        original(paths, name, *arguments)

    monkeypatch.setattr("movefree.learning.data.check_targets", counted)

    first = check_targets_once(split, "train", arm3, EVALUATION, fixtures_root, cache)
    second = check_targets_once(split, "train", arm3, EVALUATION, fixtures_root, cache)

    # Checked once; the second call finds the record, which the first one left.
    assert calls == ["train"]
    key = target_check_key(split, arm3, EVALUATION, fixtures_root)
    assert first == TargetCheck(key, reused=False)
    assert second == TargetCheck(key, reused=True)
    (record_file,) = cache.iterdir()
    assert record_file.name == f"{key}.json"
    record = json.loads(record_file.read_text(encoding="utf-8"))
    assert record["key"] == key
    assert (record["split"], record["targets"], record["waypoints"]) == (
        "train",
        len(split.targets),
        WAYPOINTS,
    )
    assert record["dataset_version"] == split.dataset_version
    assert record["safety_margin"] == EVALUATION.safety_margin
    assert record["code"] == code_fingerprint()
    # A record that cannot be read, or is that of another key, counts as missing.
    for broken in ("{", json.dumps({"key": "another"}), json.dumps([key])):
        record_file.write_text(broken, encoding="utf-8")
        assert not check_targets_once(split, "train", arm3, EVALUATION, fixtures_root, cache).reused
        assert json.loads(record_file.read_text(encoding="utf-8"))["key"] == key
    assert calls == ["train"] * 4
    assert [path.name for path in cache.iterdir()] == [f"{key}.json"]


def test_check_that_fails_leaves_no_record_and_fails_every_time(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    strict = dataclasses.replace(EVALUATION, safety_margin=0.05)
    cache = tmp_path / "target_checks"

    for _ in range(2):
        with pytest.raises(DatasetError, match="do not pass the check of the evaluation"):
            check_targets_once(split, "train", arm3, strict, fixtures_root, cache)
    assert not cache.exists() or not list(cache.iterdir())
    # The record of the same paths at the margin of the evaluation does not help either.
    check_targets_once(split, "train", arm3, EVALUATION, fixtures_root, cache)
    with pytest.raises(DatasetError, match="safety margin of 0.05 m"):
        check_targets_once(split, "train", arm3, strict, fixtures_root, cache)


def test_key_of_a_check_holds_everything_its_result_depends_on(
    data_dir: Path,
    arm3: RobotConfig,
    fixtures_root: Path,
    arm3_offset_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    key = target_check_key(split, arm3, EVALUATION, fixtures_root)

    assert len(key) == 64
    assert target_check_key(split, arm3, EVALUATION, fixtures_root) == key
    others = {
        # Other paths: another split, another number of waypoints, another selection, fewer
        # scenes, and one target moved by a hair.
        "split": load_split(data_dir / DATASET, "validation", waypoints=WAYPOINTS),
        "waypoints": load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS + 1),
        "selection": load_split(
            data_dir / DATASET, "train", waypoints=WAYPOINTS, selection="one_per_class"
        ),
        "scenes": first_scenes(split, 0.5),
        "planner_seeds": load_split(
            data_dir / DATASET, "train", waypoints=WAYPOINTS, planner_seeds=2
        ),
    }
    moved = split.targets.copy()
    moved[0, 3, 0] = np.nextafter(moved[0, 3, 0], 1.0)
    others["target"] = dataclasses.replace(split, targets=moved)
    keys = {
        name: target_check_key(o, arm3, EVALUATION, fixtures_root) for name, o in others.items()
    }
    # Other configs, and the same robot from another model file.
    keys["margin"] = target_check_key(
        split, arm3, dataclasses.replace(EVALUATION, safety_margin=0.011), fixtures_root
    )
    keys["joint_step"] = target_check_key(
        split, arm3, dataclasses.replace(EVALUATION, max_joint_step=0.02), fixtures_root
    )
    limited = dataclasses.replace(
        arm3, joints=(dataclasses.replace(arm3.joints[0], velocity_max=1.9), *arm3.joints[1:])
    )
    keys["robot"] = target_check_key(split, limited, EVALUATION, fixtures_root)
    keys["model"] = target_check_key(split, arm3, EVALUATION, arm3_offset_root)
    # Other code, and another version of MuJoCo or of NumPy alone.
    with monkeypatch.context() as patch:
        patch.setattr("movefree.learning.data.code_fingerprint", lambda: "other code")
        keys["code"] = target_check_key(split, arm3, EVALUATION, fixtures_root)
    for name in ("mujoco", "numpy"):
        libraries = tuple(
            (library, SimpleNamespace(__version__="9.9.9") if library == name else module)
            for library, module in data_module._KEY_LIBRARIES
        )
        with monkeypatch.context() as patch:
            patch.setattr(data_module, "_KEY_LIBRARIES", libraries)
            keys[name] = target_check_key(split, arm3, EVALUATION, fixtures_root)
    assert len({key, *keys.values()}) == len(keys) + 1, keys
    # Seeds and labels are not part of the result of a check: the same paths, the same key.
    relabelled = dataclasses.replace(split, planner_seeds=split.planner_seeds + 7)
    assert target_check_key(relabelled, arm3, EVALUATION, fixtures_root) == key
    # The key is of the model that MuJoCo compiles, not of the folder of its file: the same
    # robot in another folder has the same key, with a file of no meaning next to it too.
    copy = tmp_path / "copy"
    shutil.copytree(fixtures_root / "arm3", copy / "arm3")
    (copy / "arm3" / "README.txt").write_text("not part of the model", encoding="utf-8")
    assert target_check_key(split, arm3, EVALUATION, copy) == key
    # A model whose body is in a file outside the folder of its model file: a change
    # there changes the key.
    included = tmp_path / "included"
    (included / "arm3").mkdir(parents=True)
    (included / "shared").mkdir()
    body = (fixtures_root / "arm3" / "arm3.xml").read_text(encoding="utf-8")
    (included / "shared" / "body.xml").write_text(body, encoding="utf-8")
    (included / "arm3" / "arm3.xml").write_text(
        '<mujoco model="arm3"><include file="../shared/body.xml"/></mujoco>', encoding="utf-8"
    )
    assert target_check_key(split, arm3, EVALUATION, included) == key
    size = re.search(r'size="([0-9. ]+)"', body)
    assert size is not None
    changed = body.replace(size.group(0), 'size="0.3"', 1)
    (included / "shared" / "body.xml").write_text(changed, encoding="utf-8")
    assert target_check_key(split, arm3, EVALUATION, included) != key
    # A robot model that is not there cannot be hashed.
    with pytest.raises(DatasetError, match="cannot read the robot model"):
        target_check_key(
            split,
            dataclasses.replace(arm3, mjcf_path=Path("none/arm.xml")),
            EVALUATION,
            fixtures_root,
        )


def test_fingerprint_of_the_code_follows_every_source_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "movefree"
    (package / "learning").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "learning" / "data.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr("movefree.learning.data.movefree.__file__", str(package / "__init__.py"))

    def fingerprint() -> str:
        code_fingerprint.cache_clear()
        return code_fingerprint()

    try:
        first = fingerprint()
        assert fingerprint() == first and len(first) == 64
        # A changed file, a new file and a renamed file each change it; other files do not.
        (package / "learning" / "data.py").write_text("x = 2\n", encoding="utf-8")
        changed = fingerprint()
        (package / "learning" / "new.py").write_text("", encoding="utf-8")
        added = fingerprint()
        (package / "learning" / "new.py").rename(package / "learning" / "newer.py")
        renamed = fingerprint()
        (package / "learning" / "notes.txt").write_text("not code", encoding="utf-8")
        assert fingerprint() == renamed
        assert len({first, changed, added, renamed}) == 4
    finally:
        code_fingerprint.cache_clear()
    # A package without source files has nothing to take a hash of.
    empty = tmp_path / "compiled" / "movefree"
    empty.mkdir(parents=True)
    monkeypatch.setattr("movefree.learning.data.movefree.__file__", str(empty / "__init__.pyc"))
    code_fingerprint.cache_clear()
    try:
        with pytest.raises(DatasetError, match="no source files"):
            code_fingerprint()
    finally:
        code_fingerprint.cache_clear()
    # The real package: its own hash, which is not that of the small one above.
    monkeypatch.undo()
    assert len(code_fingerprint()) == 64
    assert code_fingerprint() not in (first, changed, added, renamed)


def test_training_data_remembers_which_checks_were_reused(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    cache = tmp_path / "target_checks"

    def load(**changes: object) -> dict[str, TargetCheck]:
        return load_training_data(
            data_config(**changes), data_dir, arm3, EVALUATION, fixtures_root, CPU, cache
        ).target_checks

    first, second = load(), load()

    assert list(first) == ["train", "validation"]
    assert [check.reused for check in first.values()] == [False, False]
    assert [check.reused for check in second.values()] == [True, True]
    assert {name: check.key for name, check in first.items()} == {
        name: check.key for name, check in second.items()
    }
    # Half of the training scenes are other paths, with a check of their own; the
    # validation split is the same and is not checked again.
    half = load(train_scene_fraction=0.5)
    assert (half["train"].reused, half["validation"].reused) == (False, True)
    assert half["train"].key != first["train"].key
    # Without a cache directory every load checks, and nothing is remembered.
    plain = load_training_data(data_config(), data_dir, arm3, EVALUATION, fixtures_root, CPU)
    assert plain.target_checks == {}
    # The memorization data of the overfit check uses the same records.
    kept = [
        load_memorization_data(
            data_config(dataset=MIXED),
            data_dir,
            arm3,
            EVALUATION,
            fixtures_root,
            CPU,
            scenes=2,
            expert_classes=1,
            cache_dir=cache,
        ).target_checks["train"]
        for _ in range(2)
    ]
    assert [check.reused for check in kept] == [False, True]


def test_two_runs_that_finish_the_same_check_at_once_both_succeed(
    data_dir: Path,
    arm3: RobotConfig,
    fixtures_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = load_split(data_dir / DATASET, "validation", waypoints=WAYPOINTS)
    cache = tmp_path / "target_checks"
    key = target_check_key(split, arm3, EVALUATION, fixtures_root)
    replace = os.replace

    def another_run_was_first(source: Path, target: Path) -> None:
        # The other run has left the record; the step of this run then fails.
        replace(source, target)
        raise FileNotFoundError(source)

    monkeypatch.setattr("movefree.learning.data.os.replace", another_run_was_first)
    assert check_targets_once(split, "validation", arm3, EVALUATION, fixtures_root, cache) == (
        TargetCheck(key, reused=False)
    )
    assert [path.name for path in cache.iterdir()] == [f"{key}.json"]

    # No record after a failed step: the run says so, and leaves no partial file behind.
    def never(source: Path, target: Path) -> None:
        raise PermissionError(target)

    monkeypatch.setattr("movefree.learning.data.os.replace", never)
    other = load_split(data_dir / DATASET, "train", waypoints=WAYPOINTS)
    with pytest.raises(DatasetError, match="cannot write the record of a target check"):
        check_targets_once(other, "train", arm3, EVALUATION, fixtures_root, cache)
    assert [path.name for path in cache.iterdir()] == [f"{key}.json"]
    # A cache directory that cannot be made is found before the check.
    monkeypatch.undo()
    blocked = tmp_path / "a_file"
    blocked.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError, match="cannot make the directory"):
        check_targets_once(other, "train", arm3, EVALUATION, fixtures_root, blocked / "checks")


def test_offsets_are_measured_from_the_straight_motion_and_turned_back() -> None:
    split = hand_made_split()
    dof = split.targets.shape[-1]
    waypoints = split.targets.shape[1]

    absolute = Normalization.fit(split)
    normalization = Normalization.fit(split, "offsets")

    assert (absolute.target, normalization.target) == ("absolute", "offsets")
    assert absolute.offset_mean is None and absolute.offset_std is None
    # The statistics of the joint angles and of the obstacles are those of every model.
    for field in ("joint_mean", "joint_std", "obstacle_mean", "obstacle_std"):
        assert np.array_equal(getattr(normalization, field), getattr(absolute, field))
    # By hand: the inner waypoints against the points at the fractions k / (K - 1) of the
    # straight motion from the start to the goal of the input.
    start, goal = split.inputs[:, None, :dof], split.inputs[:, None, dof : 2 * dof]
    fractions = (np.arange(1, waypoints - 1) / (waypoints - 1))[:, None]
    away = split.targets[:, 1:-1] - (start + fractions * (goal - start))
    assert normalization.offset_mean == pytest.approx(away.reshape(-1, dof).mean(axis=0))
    # A joint whose offset does not vary is only shifted: its divisor is 1.
    deviation = away.reshape(-1, dof).std(axis=0)
    assert normalization.offset_std == pytest.approx(np.where(deviation > 1e-12, deviation, 1.0))
    targets = normalization.normalize_targets(split.inputs, split.targets)
    assert targets.shape == (len(split.targets), waypoints - 2, dof)
    assert targets == pytest.approx((away - normalization.offset_mean) / normalization.offset_std)
    # There and back, for all paths and for one.
    back = normalization.denormalize_targets(split.inputs, targets)
    assert back == pytest.approx(split.targets[:, 1:-1], abs=1e-12)
    one = normalization.denormalize_targets(split.inputs[0], targets[0])
    assert one == pytest.approx(split.targets[0, 1:-1], abs=1e-12)
    # A path on the straight motion has no offset: it is the mean, normalized.
    straight = np.linspace(split.inputs[0, :dof], split.inputs[0, dof : 2 * dof], waypoints)
    on_the_line = normalization.normalize_targets(split.inputs[0], straight)
    expected = np.broadcast_to(
        -normalization.offset_mean / normalization.offset_std, on_the_line.shape
    )
    assert on_the_line == pytest.approx(expected, abs=1e-9)
    # A model that predicts joint angles normalizes its targets as joint angles.
    assert np.array_equal(
        absolute.normalize_targets(split.inputs, split.targets),
        absolute.normalize_joints(split.targets[:, 1:-1]),
    )
    assert np.array_equal(
        absolute.denormalize_targets(split.inputs, targets), absolute.denormalize_joints(targets)
    )


def test_paths_of_a_model_of_offsets_are_built_around_the_straight_motion() -> None:
    split = hand_made_split()
    dof = split.targets.shape[-1]
    waypoints = split.targets.shape[1]
    normalization = Normalization.fit(split, "offsets")
    targets = normalization.normalize_targets(split.inputs, split.targets)

    paths = paths_from_outputs(normalization, split.inputs, targets)

    # The targets come back as the paths they were made from, with the ends bit for bit.
    assert paths == pytest.approx(split.targets, abs=1e-12)
    assert np.array_equal(paths[:, 0], split.inputs[:, :dof])
    assert np.array_equal(paths[:, -1], split.inputs[:, dof : 2 * dof])
    # An output that stands for an offset of zero is the straight motion.
    zero = np.broadcast_to(-normalization.offset_mean / normalization.offset_std, targets.shape)
    straight = paths_from_outputs(normalization, split.inputs, zero)
    for path, x in zip(straight, split.inputs, strict=True):
        assert path == pytest.approx(np.linspace(x[:dof], x[dof : 2 * dof], waypoints), abs=1e-12)


def test_normalization_of_offsets_needs_both_statistics_and_a_known_target() -> None:
    split = hand_made_split()
    fitted = Normalization.fit(split, "offsets")

    with pytest.raises(DatasetError, match="target must be one of absolute, offsets"):
        Normalization.fit(split, "relative")
    with pytest.raises(DatasetError, match="the mean and the deviation of the offsets, or neither"):
        dataclasses.replace(fitted, offset_std=None)
    with pytest.raises(DatasetError, match="scene encodings of a robot"):
        fitted.normalize_targets(split.inputs[:, :-1], split.targets)
    with pytest.raises(DatasetError, match="scene encodings of a robot"):
        fitted.denormalize_targets(split.inputs[:, :-1], split.targets[:, 1:-1])


def test_training_data_of_a_model_of_offsets_has_offsets_as_its_targets(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    offsets = load_training_data(
        data_config(target="offsets"), data_dir, arm3, EVALUATION, fixtures_root, CPU
    )
    absolute = load_training_data(data_config(), data_dir, arm3, EVALUATION, fixtures_root, CPU)

    assert (offsets.normalization.target, absolute.normalization.target) == ("offsets", "absolute")
    # The same paths and the same inputs for the model; other targets.
    assert np.array_equal(offsets.train.paths.targets, absolute.train.paths.targets)
    assert torch.equal(offsets.train.inputs, absolute.train.inputs)
    assert not torch.allclose(offsets.train.targets, absolute.train.targets)
    for split in (offsets.train, offsets.validation):
        expected = offsets.normalization.normalize_targets(split.paths.inputs, split.paths.targets)
        assert torch.equal(split.targets, torch.as_tensor(expected, dtype=torch.float32))
        # The paths come back from the tensors up to the precision of float32.
        paths = paths_from_outputs(offsets.normalization, split.paths.inputs, split.targets.numpy())
        assert paths == pytest.approx(split.paths.targets, abs=1e-5)
    # The offsets are fitted to the training paths: normalized, they have mean 0 and
    # deviation 1 there.
    flat = offsets.train.targets.reshape(-1, len(arm3.joints)).numpy()
    assert flat.mean(axis=0) == pytest.approx(0.0, abs=1e-5)
    assert flat.std(axis=0) == pytest.approx(1.0, abs=1e-4)


def test_tool_frame_encoding_appends_the_derived_values_normalized_by_the_training_paths(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    arguments = (data_dir, arm3, EVALUATION, fixtures_root, CPU)
    base = load_training_data(data_config(), *arguments)

    data = load_training_data(data_config(encoding="tool_frame"), *arguments)

    normalization = data.normalization
    assert (base.normalization.encoding, normalization.encoding) == ("base", "tool_frame")
    size = encoding_size(3)
    assert (base.normalization.input_size, normalization.input_size) == (size, size + DERIVED_SIZE)
    derive = ToolFrame(arm3, fixtures_root, 0.01).derive
    for split, reference in ((data.train, base.train), (data.validation, base.validation)):
        assert split.inputs.shape == (len(split.paths.targets), size + DERIVED_SIZE)
        # The encoding as before, then its derived values; the raw paths keep 33 values.
        assert torch.equal(split.inputs[:, :size], reference.inputs[:, :size])
        assert split.paths.inputs.shape[-1] == size
        raw = derive(split.paths.inputs).values
        tools = (raw[:, :9] - normalization.tool_mean) / normalization.tool_std
        assert split.inputs[:, size : size + 9].numpy() == pytest.approx(tools, abs=1e-5)
        in_frame = split.inputs[:, size + 9 :].numpy().reshape(-1, MAX_OBSTACLES, 5)
        raw_slots = raw[:, 9:].reshape(-1, MAX_OBSTACLES, 5)
        present = arm3_slots(split.paths.inputs)[..., SLOT_FLAG] == 1.0
        # Sine and cosine of the relative yaw as they are, empty slots all zeros.
        assert in_frame[..., 3:] == pytest.approx(raw_slots[..., 3:], abs=1e-6)
        assert not in_frame[~present].any()
        centres = (raw_slots[..., :3] - normalization.frame_mean) / normalization.frame_std
        assert in_frame[present][:, :3] == pytest.approx(centres[present], abs=1e-5)
    # The statistics come from the training paths alone: there the values are centred.
    train_tools = data.train.inputs[:, size : size + 9].numpy()
    assert train_tools.mean(axis=0) == pytest.approx(np.zeros(9), abs=1e-5)
    train_present = arm3_slots(data.train.paths.inputs)[..., SLOT_FLAG] == 1.0
    train_frame = data.train.inputs[:, size + 9 :].numpy().reshape(-1, MAX_OBSTACLES, 5)
    assert train_frame[train_present][:, :3].mean(axis=0) == pytest.approx(np.zeros(3), abs=1e-5)
    # The way back gives the encoding, without the derived values.
    back = normalization.denormalize_inputs(normalization.normalize_inputs(data.train.paths.inputs))
    assert back == pytest.approx(data.train.paths.inputs, abs=1e-12)


def test_tool_frame_with_hidden_obstacles_keeps_only_the_tool(
    data_dir: Path, arm3: RobotConfig, fixtures_root: Path
) -> None:
    arguments = (data_dir, arm3, EVALUATION, fixtures_root, CPU)
    seen = load_training_data(data_config(encoding="tool_frame"), *arguments)

    hidden = load_training_data(data_config(encoding="tool_frame", hide_obstacles=True), *arguments)

    size = encoding_size(3)
    assert not hidden.train.inputs[:, SLOTS_OF_ARM3.start : size].any()
    assert not hidden.train.inputs[:, size + 9 :].any()
    assert torch.equal(
        hidden.train.inputs[:, size : size + 9], seen.train.inputs[:, size : size + 9]
    )


def test_normalization_of_the_tool_frame_has_all_its_statistics_or_none(
    arm3: RobotConfig, fixtures_root: Path, arm3_training_data: TrainingData
) -> None:
    fitted = Normalization.fit(
        arm3_training_data.train.paths, tool_frame=ToolFrame(arm3, fixtures_root, 0.01)
    )
    with pytest.raises(DatasetError, match="has its derivation and all four statistics"):
        dataclasses.replace(fitted, frame_std=None)
    with pytest.raises(DatasetError, match="has its derivation and all four statistics"):
        dataclasses.replace(fitted, tool_frame=None)
    with pytest.raises(DatasetError, match="has its derivation and all four statistics"):
        dataclasses.replace(arm3_training_data.normalization, tool_mean=fitted.tool_mean)
    two_joints = Normalization.fit(hand_made_split())
    with pytest.raises(
        DatasetError, match="a robot with 3 joints, the normalization of one with 2"
    ):
        dataclasses.replace(
            two_joints,
            tool_frame=fitted.tool_frame,
            tool_mean=fitted.tool_mean,
            tool_std=fitted.tool_std,
            frame_mean=fitted.frame_mean,
            frame_std=fitted.frame_std,
        )
