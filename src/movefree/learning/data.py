"""The data of a training run: selected paths, checked targets, normalization, tensors.

One module for both models. ``load_training_data`` reads the training and the
validation split of a dataset as the training config asks, checks every
target, fits the normalization on the training paths and puts the inputs and
the targets on the device as tensors.

What a model sees and predicts:

* its input is the encoding of a scene (``movefree.scenes.encode_scene``),
  normalized;
* its output is the K - 2 inner waypoints of a path, normalized. The first
  and the last waypoint of a path are the start and the goal, which are
  copied from the input and never predicted (``paths_from_outputs``). By
  default an inner waypoint is predicted as joint angles; as an option of the
  training config it is predicted as its offset from the straight joint-space
  motion from start to goal, with a normalization of its own.

Normalization: a joint angle is shifted and scaled by the mean and the
standard deviation of that joint over all waypoints of the training targets,
in the input (start and goal) and in the output alike. The position and the
size of an obstacle are shifted and scaled by their mean and standard
deviation over the obstacles of the training inputs, pooled over the slots
that hold an obstacle: one mean and one deviation per value, not one per slot.
The sine and cosine of its yaw and the presence flag stay as they are, and an
empty slot stays all zeros and is never divided by anything. A value that
does not vary in the training data is only shifted.

As an option of the training config, a model is shown no obstacle: the
normalization of a model that hides the obstacles empties every slot of every
input, so the model sees every scene as one without an obstacle wherever it
is given one, in training, in the selection and in every evaluation. Its
targets, their check and the judgment of its paths keep the true scene.

As another option, the ``tool_frame`` encoding, a normalization appends to
every input the values that ``movefree.learning.features`` derives from it:
the tool positions, normalized by their mean and deviation over the training
paths, one per value; and every obstacle in a frame at the middle tool
position, whose centre is normalized by its mean and deviation over the
obstacles of the training paths, pooled over the slots, while the sine and
cosine of its relative yaw stay as they are and an empty slot stays all zeros.
The derived values are computed from the raw encoding wherever a model is
given one, so the datasets and everything that judges paths keep the encoding
of 39 values; with hidden obstacles the derived slots are empty as well.

The check of the targets is the slow part of loading. Its result can be kept
in a cache directory (``check_targets_once``): a record per check, named by a
key that holds everything the result depends on, so that a later run with the
same paths, configs, robot model and code does not check again.

Units: angles in radians, lengths in meters. Arrays are float64; tensors are
float32, which is what a model computes in.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

import movefree
from movefree.collision import CollisionChecker
from movefree.config import (
    MAX_OBSTACLES,
    CollisionConfig,
    Encoding,
    RobotConfig,
    Target,
    TrainingDataConfig,
    to_data,
)
from movefree.learning.dataset import (
    DatasetError,
    DatasetSplit,
    ExpertPaths,
    load_expert_paths,
    load_split,
    paths_of_scenes,
)
from movefree.learning.features import (
    DERIVED_SIZE,
    FRAME_POSITION,
    FRAME_SLOT_SIZE,
    TOOL_VALUES,
    ToolFrame,
)
from movefree.robots import RobotModel
from movefree.scenes import (
    SLOT_FLAG,
    SLOT_GEOMETRY,
    SLOT_SIZE,
    Scene,
    build_scene_model,
    decode_scene,
    encoding_size,
)

ABSOLUTE: Target = "absolute"
OFFSETS: Target = "offsets"
TARGETS = (ABSOLUTE, OFFSETS)
"""What a model predicts for an inner waypoint: its joint angles, or its offset from the
straight joint-space motion from start to goal."""

BASE: Encoding = "base"
TOOL_FRAME: Encoding = "tool_frame"
ENCODINGS = (BASE, TOOL_FRAME)
"""What a model is given of a scene: its encoding, or its encoding with the derived tool and
frame values appended."""

TARGET_CHECKS_DIR = "target_checks"
"""Name of the folder in the data directory that holds the records of passed target checks."""

TARGET_CHECK_FORMAT = 1
"""Version of what a key of a target check is made of; part of the key."""

# Failed targets that an error names; their number is always given.
_NAMED_FAILURES = 5
# The libraries whose version is part of the key of a target check, as they are
# imported: the collision distances come from MuJoCo, the arithmetic of a check from NumPy.
_KEY_LIBRARIES = (("mujoco", mujoco), ("numpy", np))
_SOURCE_PATTERN = "*.py"
_PARTIAL_SUFFIX = ".partial"
# Values of a column that are this many steps of float64 apart, at their size, or
# closer, differ by rounding only: the column counts as one that does not vary.
_ROUNDING_STEPS = 16


@dataclass(frozen=True, eq=False)
class Normalization:
    """Shift and scale of the joint angles and of the obstacle geometry.

    Attributes:
        joint_mean: Mean of every joint over the waypoints of the training
            targets, shape ``(dof,)`` [rad].
        joint_std: Their standard deviation, shape ``(dof,)`` [rad]; 1 for a
            joint that does not vary.
        obstacle_mean: Mean of the position (3) and the size (3) of the
            obstacles of the training inputs, shape ``(6,)`` [m].
        obstacle_std: Their standard deviation, shape ``(6,)`` [m]; 1 for a
            value that does not vary.
        offset_mean: Only for a model that predicts offsets from the straight
            motion (``target``): mean of the offset of every joint over the
            inner waypoints of the training targets, shape ``(dof,)`` [rad];
            ``None`` for a model that predicts joint angles.
        offset_std: Their standard deviation, shape ``(dof,)`` [rad]; 1 for a
            joint whose offset does not vary. ``None`` with ``offset_mean``.
        hide_obstacles: Whether every obstacle slot of a normalized input is
            empty, all zeros, whatever the scene holds: the model is shown no
            obstacle. The obstacle statistics are measured all the same.
        tool_frame: Only for the ``tool_frame`` encoding: what derives the
            tool and frame values of an encoding; ``None`` for the base
            encoding. Not a statistic: it is built again from the robot config.
        tool_mean: Only with ``tool_frame``: mean of every derived tool
            position value over the training paths, shape ``(9,)`` [m].
        tool_std: Their standard deviation, shape ``(9,)`` [m]; 1 for a value
            that does not vary.
        frame_mean: Only with ``tool_frame``: mean of the centre of an
            obstacle in the frame, over the obstacles of the training paths,
            pooled over the slots, shape ``(3,)`` [m].
        frame_std: Their standard deviation, shape ``(3,)`` [m].
    """

    joint_mean: np.ndarray
    joint_std: np.ndarray
    obstacle_mean: np.ndarray
    obstacle_std: np.ndarray
    offset_mean: np.ndarray | None = None
    offset_std: np.ndarray | None = None
    hide_obstacles: bool = False
    tool_frame: ToolFrame | None = None
    tool_mean: np.ndarray | None = None
    tool_std: np.ndarray | None = None
    frame_mean: np.ndarray | None = None
    frame_std: np.ndarray | None = None

    def __post_init__(self) -> None:
        if (self.offset_mean is None) != (self.offset_std is None):
            raise DatasetError(
                "a normalization has the mean and the deviation of the offsets, or neither"
            )
        frame_values = (self.tool_mean, self.tool_std, self.frame_mean, self.frame_std)
        if any((value is None) != (self.tool_frame is None) for value in frame_values):
            raise DatasetError(
                "a normalization of the tool_frame encoding has its derivation and all four "
                "statistics of the derived values; one of the base encoding has none of them"
            )
        if self.tool_frame is not None and self.tool_frame.dof != self.dof:
            raise DatasetError(
                f"the tool frame is of a robot with {self.tool_frame.dof} joints, the "
                f"normalization of one with {self.dof}"
            )

    @classmethod
    def fit(
        cls,
        split: DatasetSplit,
        target: Target = "absolute",
        *,
        hide_obstacles: bool = False,
        tool_frame: ToolFrame | None = None,
    ) -> Normalization:
        """Measures the normalization on the paths of a split, the training paths.

        Args:
            split: The paths; at least one, with an obstacle in its scene.
            target: What the model predicts for an inner waypoint: its joint
                angles (``absolute``) or its offset from the straight motion
                from start to goal (``offsets``), whose statistics are then
                measured too.
            hide_obstacles: Whether the model is shown every obstacle slot empty.
            tool_frame: For the ``tool_frame`` encoding, what derives its
                values; their statistics are then measured too. ``None`` for
                the base encoding.

        Returns:
            The normalization.

        Raises:
            DatasetError: If the split has no path or no scene with an
                obstacle, or the target is not one of the two.
        """
        if target not in TARGETS:
            raise DatasetError(f"target must be one of {', '.join(TARGETS)}, got {target!r}")
        dof = split.targets.shape[-1]
        _require_encoding(split.inputs, dof)
        if not len(split.targets):
            raise DatasetError("a normalization cannot be fitted to a split without paths")
        slots = _slots(split.inputs, dof)
        present = slots[slots[..., SLOT_FLAG] == 1.0]
        if not len(present):
            raise DatasetError(
                "a normalization cannot be fitted to a split without an obstacle in any scene"
            )
        waypoints = split.targets.reshape(-1, dof)
        geometry = present[:, SLOT_GEOMETRY]
        offsets = {}
        if target == OFFSETS:
            inner = split.targets[:, 1:-1]
            away = (inner - _straight_motion(split.inputs, dof, inner.shape[1])).reshape(-1, dof)
            offsets = {"offset_mean": away.mean(axis=0), "offset_std": _scale(away)}
        derived = {}
        if tool_frame is not None:
            values = tool_frame.derive(split.inputs).values
            tools = values[:, :TOOL_VALUES]
            in_frame = _frame_slots(values)[slots[..., SLOT_FLAG] == 1.0][:, FRAME_POSITION]
            derived = {
                "tool_frame": tool_frame,
                "tool_mean": tools.mean(axis=0),
                "tool_std": _scale(tools),
                "frame_mean": in_frame.mean(axis=0),
                "frame_std": _scale(in_frame),
            }
        return cls(
            joint_mean=waypoints.mean(axis=0),
            joint_std=_scale(waypoints),
            obstacle_mean=geometry.mean(axis=0),
            obstacle_std=_scale(geometry),
            **offsets,
            hide_obstacles=hide_obstacles,
            **derived,
        )

    @property
    def encoding(self) -> Encoding:
        """What a model with this normalization is given of a scene: ``base`` or ``tool_frame``."""
        return BASE if self.tool_frame is None else TOOL_FRAME

    @property
    def input_size(self) -> int:
        """Number of values of a normalized input: of a model's scene input."""
        derived = DERIVED_SIZE if self.tool_frame is not None else 0
        return encoding_size(self.dof) + derived

    @property
    def target(self) -> Target:
        """What a model with this normalization predicts: ``absolute`` angles or ``offsets``."""
        return ABSOLUTE if self.offset_mean is None else OFFSETS

    def normalize_targets(self, inputs: np.ndarray, paths: np.ndarray) -> np.ndarray:
        """Turns paths into what a model is trained to predict for their inner waypoints.

        Args:
            inputs: Raw scene encodings of the paths, shape ``(..., encoding size)``.
            paths: Paths of K waypoints from the start to the goal of their
                input, shape ``(..., K, dof)`` [rad].

        Returns:
            Shape ``(..., K - 2, dof)``: the normalized joint angles of the
            inner waypoints, or, for a model that predicts offsets, their
            normalized offsets from the point at the same fraction of the
            straight joint-space motion from the start to the goal of the input.

        Raises:
            DatasetError: If the encodings do not have the size of this robot.
        """
        inner = np.asarray(paths, dtype=float)[..., 1:-1, :]
        if self.offset_mean is None:
            return self.normalize_joints(inner)
        inputs = np.asarray(inputs, dtype=float)
        _require_encoding(inputs, self.dof)
        straight = _straight_motion(inputs, self.dof, inner.shape[-2])
        return (inner - straight - self.offset_mean) / self.offset_std

    def denormalize_targets(self, inputs: np.ndarray, outputs: np.ndarray) -> np.ndarray:
        """Turns outputs of a model into inner waypoints; the inverse of ``normalize_targets``.

        Args:
            inputs: Raw scene encodings, shape ``(..., encoding size)``.
            outputs: What a model predicts, shape ``(..., K - 2, dof)``.

        Returns:
            The inner waypoints, of the same shape [rad].

        Raises:
            DatasetError: If the encodings do not have the size of this robot.
        """
        outputs = np.asarray(outputs, dtype=float)
        if self.offset_mean is None:
            return self.denormalize_joints(outputs)
        inputs = np.asarray(inputs, dtype=float)
        _require_encoding(inputs, self.dof)
        straight = _straight_motion(inputs, self.dof, outputs.shape[-2])
        return straight + outputs * self.offset_std + self.offset_mean

    @property
    def dof(self) -> int:
        """Number of joints."""
        return len(self.joint_mean)

    def normalize_joints(self, q: np.ndarray) -> np.ndarray:
        """Normalizes joint angles.

        Args:
            q: Joint angles of shape ``(..., dof)`` [rad].

        Returns:
            The normalized angles, of the same shape.
        """
        return (np.asarray(q, dtype=float) - self.joint_mean) / self.joint_std

    def denormalize_joints(self, normalized: np.ndarray) -> np.ndarray:
        """Turns normalized joint angles back into angles; the inverse of ``normalize_joints``.

        Args:
            normalized: Normalized angles of shape ``(..., dof)``.

        Returns:
            Joint angles of the same shape [rad].
        """
        return np.asarray(normalized, dtype=float) * self.joint_std + self.joint_mean

    def normalize_inputs(self, inputs: np.ndarray) -> np.ndarray:
        """Normalizes scene encodings into what a model is given.

        Args:
            inputs: Raw scene encodings of shape ``(..., encoding_size(dof))``.

        Returns:
            Shape ``(..., input_size)``. First the encoding, normalized: start
            and goal as joint angles; the position and the size of every
            obstacle are normalized, the sine and cosine of its yaw and its
            flag are kept, and an empty slot stays all zeros. With
            ``hide_obstacles`` every slot is all zeros. Then, for the
            ``tool_frame`` encoding, its derived values, normalized; with
            ``hide_obstacles`` their slots are all zeros as well.

        Raises:
            DatasetError: If the encodings do not have the size of this robot.
        """
        inputs = np.asarray(inputs, dtype=float)
        dof = self.dof
        _require_encoding(inputs, dof)
        normalized = inputs.copy()
        normalized[..., :dof] = self.normalize_joints(inputs[..., :dof])
        normalized[..., dof : 2 * dof] = self.normalize_joints(inputs[..., dof : 2 * dof])
        slots = _slots(normalized, dof)
        if self.hide_obstacles:
            slots[...] = 0.0
        else:
            present = slots[..., SLOT_FLAG : SLOT_FLAG + 1]
            slots[..., SLOT_GEOMETRY] = (
                (slots[..., SLOT_GEOMETRY] - self.obstacle_mean) / self.obstacle_std * present
            )
        if self.tool_frame is None:
            return normalized
        return np.concatenate([normalized, self._normalized_derived(inputs)], axis=-1)

    def _normalized_derived(self, inputs: np.ndarray) -> np.ndarray:
        """The derived values of raw encodings of the tool_frame encoding, normalized."""
        if self.tool_frame is None:
            raise DatasetError("the base encoding has no derived values")
        derived = self.tool_frame.derive(inputs).values
        derived[..., :TOOL_VALUES] = (derived[..., :TOOL_VALUES] - self.tool_mean) / self.tool_std
        in_frame = _frame_slots(derived)
        if self.hide_obstacles:
            in_frame[...] = 0.0
            return derived
        present = _slots(inputs, self.dof)[..., SLOT_FLAG : SLOT_FLAG + 1]
        in_frame[..., FRAME_POSITION] = (
            (in_frame[..., FRAME_POSITION] - self.frame_mean) / self.frame_std * present
        )
        return derived

    def denormalize_inputs(self, normalized: np.ndarray) -> np.ndarray:
        """Turns what a model is given back into encodings; the inverse of ``normalize_inputs``.

        Args:
            normalized: Normalized inputs of shape ``(..., input_size)``.

        Returns:
            Scene encodings, shape ``(..., encoding_size(dof))``: derived
            values are left out, since they follow from the encoding. An
            empty slot stays all zeros: with ``hide_obstacles`` the encodings
            are those of the scenes that the model was shown, without obstacles.

        Raises:
            DatasetError: If the inputs do not have the size of this normalization.
        """
        normalized = np.asarray(normalized, dtype=float)
        dof = self.dof
        if normalized.shape[-1] != self.input_size:
            raise DatasetError(
                f"inputs of this normalization have {self.input_size} values, "
                f"got arrays of shape {normalized.shape}"
            )
        inputs = normalized[..., : encoding_size(dof)].copy()
        inputs[..., :dof] = self.denormalize_joints(normalized[..., :dof])
        inputs[..., dof : 2 * dof] = self.denormalize_joints(normalized[..., dof : 2 * dof])
        slots = _slots(inputs, dof)
        present = slots[..., SLOT_FLAG : SLOT_FLAG + 1]
        slots[..., SLOT_GEOMETRY] = (
            slots[..., SLOT_GEOMETRY] * self.obstacle_std + self.obstacle_mean
        ) * present
        return inputs


@dataclass(frozen=True, eq=False)
class TensorSplit:
    """The paths of one split, as arrays and as the tensors a model is trained with.

    Attributes:
        paths: The paths as they were loaded: raw inputs, targets of K
            waypoints, labels and seeds.
        inputs: Normalized scene encodings, shape ``(n, encoding size)``.
        targets: What a model is to predict for the inner waypoints of the
            targets (``Normalization.normalize_targets``), shape
            ``(n, K - 2, dof)``.
    """

    paths: DatasetSplit
    inputs: torch.Tensor
    targets: torch.Tensor


@dataclass(frozen=True)
class TargetCheck:
    """How the targets of a split were found to pass their check.

    Attributes:
        key: The key of the check: a hash of everything its result depends on.
        reused: True if a record of an earlier check with this key was found
            and the targets were not checked again.
    """

    key: str
    reused: bool


@dataclass(frozen=True, eq=False)
class TrainingData:
    """Everything a training run reads from its dataset.

    Attributes:
        train: The paths the model is fitted to.
        validation: The paths of the validation split that are selected like
            the training paths; the validation loss is measured on them.
        validation_expert: Every stored path of the validation split, whatever
            the selection: the scenes that the validation metrics are measured
            on, with the homotopy classes that the expert found in each and
            the lengths of its paths.
        normalization: The normalization, fitted to the training paths.
        dataset_version: Content hash of the dataset.
        target_checks: For every split that was loaded with a cache
            directory, by its name: the key of the check of its targets and
            whether the result was reused. Empty without a cache directory.
    """

    train: TensorSplit
    validation: TensorSplit
    validation_expert: ExpertPaths
    normalization: Normalization
    dataset_version: str
    target_checks: Mapping[str, TargetCheck] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class RebuiltScene:
    """A scene that is rebuilt from its encoding, with what is needed to check paths in it.

    Attributes:
        scene: The scene: start, goal and obstacles, in the order of the slots.
        model: The collision model of the scene.
        robot: Binding of the robot to that model.
        checker: Collision checker of the evaluation for the scene.
    """

    scene: Scene
    model: mujoco.MjModel
    robot: RobotModel
    checker: CollisionChecker


def base_position_of(robot: RobotConfig, root: Path) -> np.ndarray:
    """Origin of the base of a robot in the world frame [m], which encodings are relative to.

    Args:
        robot: Robot config.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The position, shape ``(3,)``.
    """
    empty = build_scene_model(robot, (), root)
    data = mujoco.MjData(empty)
    mujoco.mj_kinematics(empty, data)
    return data.xpos[RobotModel.from_model(empty, robot).base_body_id].copy()


def rebuild_scene(
    scene_input: np.ndarray,
    base_position: np.ndarray,
    robot: RobotConfig,
    collision: CollisionConfig,
    root: Path,
) -> RebuiltScene:
    """Rebuilds the scene of an encoding, the scene that a model is given.

    Args:
        scene_input: Raw scene encoding, shape ``(encoding size,)``.
        base_position: Origin of the robot base in the world frame [m]
            (``base_position_of``).
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The scene with its collision model and checker.

    Raises:
        ValueError: If the array is not the encoding of a scene.
    """
    scene = decode_scene(scene_input, base_position)
    model = build_scene_model(robot, scene.obstacles, root)
    binding = RobotModel.from_model(model, robot)
    return RebuiltScene(scene, model, binding, CollisionChecker(model, binding, collision))


def paths_from_outputs(
    normalization: Normalization, inputs: np.ndarray, outputs: np.ndarray
) -> np.ndarray:
    """Builds the paths that outputs of a model describe.

    The inner waypoints are the denormalized outputs: joint angles, or offsets
    from the straight motion from start to goal, as the normalization says
    (``Normalization.denormalize_targets``). The first and the last
    waypoint are the start and the goal of the raw input, copied bit for bit,
    so a path starts and ends exactly where its query does.

    Args:
        normalization: The normalization the model was trained with.
        inputs: Raw scene encodings, shape ``(..., encoding size)``; not normalized.
        outputs: What a model predicts for the inner waypoints
            (``Normalization.normalize_targets``), shape ``(..., K - 2, dof)``,
            with the same leading shape as ``inputs``.

    Returns:
        Paths of shape ``(..., K, dof)`` [rad].

    Raises:
        DatasetError: If the shapes do not fit each other or the robot.
    """
    inputs = np.asarray(inputs, dtype=float)
    outputs = np.asarray(outputs)
    dof = normalization.dof
    _require_encoding(inputs, dof)
    if (
        outputs.ndim != inputs.ndim + 1
        or outputs.shape[-1] != dof
        or outputs.shape[:-2] != inputs.shape[:-1]
    ):
        raise DatasetError(
            f"outputs of shape {outputs.shape} do not belong to inputs of shape {inputs.shape} "
            f"of a robot with {dof} joints"
        )
    start = inputs[..., None, :dof]
    goal = inputs[..., None, dof : 2 * dof]
    inner = normalization.denormalize_targets(inputs, outputs)
    return np.concatenate([start, inner, goal], axis=-2)


def first_scenes(split: DatasetSplit, fraction: float) -> DatasetSplit:
    """Keeps the paths of a share of the scenes of a split: those with the lowest seeds.

    The subsets of two shares are nested, and a scene keeps all of its paths.

    Args:
        split: The paths.
        fraction: Share of the scenes that are kept, in (0, 1]; their number
            is rounded to the nearest whole scene, a half up.

    Returns:
        The paths of the kept scenes, in their order.

    Raises:
        DatasetError: If the share leaves no scene.
    """
    seeds = np.unique(split.scene_seeds)
    count = math.floor(fraction * len(seeds) + 0.5)
    if count < 1:
        raise DatasetError(
            f"a share of {fraction} of the {len(seeds)} scenes of the split leaves no scene"
        )
    return split_of_scenes(split, seeds[:count])


def check_targets(
    split: DatasetSplit, name: str, robot: RobotConfig, collision: CollisionConfig, root: Path
) -> None:
    """Checks every target of a split as the evaluation would check it as a path.

    A target must start at the start and end at the goal of its input, bit for
    bit, since a model copies them from there. And every segment between two
    of its waypoints must be free for the collision checker of the evaluation:
    within the joint limits and no closer to the obstacle, the floor or the
    robot itself than the safety margin. The scene of a path is rebuilt from
    its input, so what is checked is the scene that a model is given.

    Args:
        split: The paths, with their targets of K waypoints.
        name: Name of the split, for the error message.
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Raises:
        DatasetError: If a target fails; the message gives the number of
            failed targets and names the first of them by their seeds. Also if
            the input of a path is not the encoding of a scene.
    """
    dof = len(robot.joints)
    _require_encoding(split.inputs, dof)
    if split.targets.shape[-1] != dof:
        raise DatasetError(
            f"the targets of the split {name!r} have {split.targets.shape[-1]} joints, "
            f"the robot {robot.name!r} has {dof}"
        )
    base_position = base_position_of(robot, root)

    failures = []
    checked_input = checker = None
    for row, (scene_input, target) in enumerate(zip(split.inputs, split.targets, strict=True)):
        ends_match = np.array_equal(target[0], scene_input[:dof]) and np.array_equal(
            target[-1], scene_input[dof : 2 * dof]
        )
        seeds = (
            f"scene seed {int(split.scene_seeds[row])}, "
            f"planner seed {int(split.planner_seeds[row])}"
        )
        # The rows of a scene follow one another: its checker is built once.
        if checker is None or not np.array_equal(scene_input, checked_input):
            try:
                checker = rebuild_scene(scene_input, base_position, robot, collision, root).checker
            except ValueError as err:
                raise DatasetError(
                    f"the input of a path of the split {name!r} is not the encoding of a "
                    f"scene ({seeds}): {err}"
                ) from err
            checked_input = scene_input
        if not np.all(np.isfinite(target)):
            reason = "has values that are not finite"
        elif not ends_match:
            reason = "has other ends"
        elif not all(
            checker.is_segment_free(start, end)
            for start, end in zip(target[:-1], target[1:], strict=True)
        ):
            reason = "collides or leaves the joint limits"
        else:
            continue
        failures.append(f"{seeds} ({reason})")
    if failures:
        named = "; ".join(failures[:_NAMED_FAILURES])
        more = (
            f"; and {len(failures) - _NAMED_FAILURES} more"
            if len(failures) > _NAMED_FAILURES
            else ""
        )
        raise DatasetError(
            f"{len(failures)} of the {len(split.targets)} targets of the split {name!r} with "
            f"{split.targets.shape[1]} waypoints do not pass the check of the evaluation at a "
            f"safety margin of {collision.safety_margin} m: {named}{more}"
        )


@functools.cache
def code_fingerprint() -> str:
    """A hash of the source code of this package, as it is installed.

    Returns:
        The SHA-256 hash of every Python file of the package ``movefree``,
        by its path within the package and its content. Any change of the
        code changes it, also one that the check of the targets does not
        depend on: a record of a check is reused by the same code only.

    Raises:
        DatasetError: If the package has no source files, as an installation
            of compiled files only: there is nothing to take a hash of.
    """
    package = Path(movefree.__file__).resolve().parent
    sources = sorted(package.rglob(_SOURCE_PATTERN))
    if not sources:
        raise DatasetError(f"the package in {package} has no source files to take a hash of")
    digest = hashlib.sha256()
    for path in sources:
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def target_check_key(
    split: DatasetSplit, robot: RobotConfig, collision: CollisionConfig, root: Path
) -> str:
    """The key of the check of the targets of some paths: everything its result depends on.

    Args:
        split: The paths, with their targets of K waypoints.
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        A SHA-256 hash of: the inputs and the targets of the paths, with
        their shapes, which stand for the dataset, the split, the number of
        waypoints, the first planner seeds, the selection of the paths and
        the share of the scenes;
        the collision and the robot config; the robot model as MuJoCo
        compiles it for a scene without an obstacle, serialized, which holds
        what was read from the model file and from every file that it
        includes, wherever they lie; the versions of MuJoCo and NumPy that are
        imported; and the source code of this package (``code_fingerprint``).
        Not part of it: the name of the split and the seeds and labels of the
        paths, which do not enter a verdict.

    Raises:
        DatasetError: If the robot model cannot be loaded.
    """
    digest = hashlib.sha256()

    def add(name: str, content: bytes) -> None:
        # Name and length before the content: no two lists of parts give the same bytes.
        digest.update(f"{name}:{len(content)}:".encode())
        digest.update(content)

    add("format", str(TARGET_CHECK_FORMAT).encode())
    for name in ("inputs", "targets"):
        values = np.ascontiguousarray(getattr(split, name), dtype=np.float64)
        add(f"{name}_shape", json.dumps(values.shape).encode())
        add(name, values.tobytes())
    for name, config in (("collision", collision), ("robot", robot)):
        add(name, json.dumps(to_data(config), sort_keys=True).encode())
    try:
        # The model that a check is made with, but for the obstacles, which are in the inputs.
        model = build_scene_model(robot, (), root)
    except ValueError as err:
        raise DatasetError(f"cannot read the robot model: {err}") from err
    compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, compiled)
    add("model", compiled.tobytes())
    for name, library in _KEY_LIBRARIES:
        add(name, library.__version__.encode())
    add("code", code_fingerprint().encode())
    return digest.hexdigest()


def check_targets_once(
    split: DatasetSplit,
    name: str,
    robot: RobotConfig,
    collision: CollisionConfig,
    root: Path,
    cache_dir: Path,
) -> TargetCheck:
    """Checks the targets of a split unless a record says that this very check has passed.

    The record of a check is the file ``<key>.json`` in the cache directory,
    with the key of ``target_check_key``. Only a check that passes leaves a
    record; a split with a target that fails is checked, and refused, every
    time. A record that cannot be read, or is that of another key, counts as
    missing and is replaced.

    Args:
        split: The paths, with their targets of K waypoints.
        name: Name of the split, for the error message and the record.
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation.
        root: Directory that ``robot.mjcf_path`` is relative to.
        cache_dir: Directory of the records; it is created if it is missing.

    Returns:
        The key of the check and whether a record was reused.

    Raises:
        DatasetError: If a target fails (``check_targets``), the robot model
            cannot be loaded, or the cache directory or the record cannot be
            written.
    """
    key = target_check_key(split, robot, collision, root)
    cache_dir = Path(cache_dir)
    record_file = cache_dir / f"{key}.json"
    if _has_record(record_file, key):
        return TargetCheck(key, reused=True)
    try:
        # Before the check: a directory that cannot be written to is found at once.
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        raise DatasetError(
            f"cannot make the directory {cache_dir} for target checks: {err}"
        ) from err
    started = time.perf_counter()
    check_targets(split, name, robot, collision, root)
    record = {
        "key": key,
        "format": TARGET_CHECK_FORMAT,
        # The split and the dataset of the first check with this key; the same paths
        # under another name reuse the record.
        "split": name,
        "dataset_version": split.dataset_version,
        "targets": len(split.targets),
        "waypoints": int(split.targets.shape[1]),
        "safety_margin": collision.safety_margin,
        "robot": robot.name,
        "code": code_fingerprint(),
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "check_time_s": time.perf_counter() - started,
    }
    partial = None
    try:
        # A file of its own name, so that two runs that finish the same check at once do
        # not write into each other; then in one step, so that no run reads half a record.
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=cache_dir, suffix=_PARTIAL_SUFFIX, delete=False
        ) as file:
            partial = Path(file.name)
            file.write(json.dumps(record, indent=2) + "\n")
        os.replace(partial, record_file)
    except OSError as err:
        if partial is not None:
            partial.unlink(missing_ok=True)
        # The targets passed; another run may have left the record in the meantime.
        if not _has_record(record_file, key):
            raise DatasetError(
                f"cannot write the record of a target check to {record_file}: {err}"
            ) from err
    return TargetCheck(key, reused=False)


def _has_record(record_file: Path, key: str) -> bool:
    """Whether a file is the readable record of the check with a key."""
    try:
        return json.loads(record_file.read_text(encoding="utf-8")).get("key") == key
    except (OSError, ValueError, AttributeError):
        return False


def fit_normalization(
    config: TrainingDataConfig, split: DatasetSplit, robot: RobotConfig, root: Path
) -> Normalization:
    """Fits the normalization that a training config asks for to the training paths.

    Args:
        config: The data of the training config: its target, whether it
            hides the obstacles, and its encoding.
        split: The training paths.
        robot: Robot config, whose end-effector site is the tool of the
            ``tool_frame`` encoding.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The normalization.

    Raises:
        DatasetError: If the normalization cannot be fitted to the paths.
    """
    tool_frame = None
    if config.encoding == TOOL_FRAME:
        tool_frame = ToolFrame(robot, root, config.tool_frame_min_horizontal_distance)
    return Normalization.fit(
        split, config.target, hide_obstacles=config.hide_obstacles, tool_frame=tool_frame
    )


def load_training_data(
    config: TrainingDataConfig,
    data_dir: Path,
    robot: RobotConfig,
    collision: CollisionConfig,
    root: Path,
    device: torch.device,
    cache_dir: Path | None = None,
) -> TrainingData:
    """Loads the data of a training run.

    Args:
        config: Which dataset, splits, number of waypoints and paths.
        data_dir: Directory that holds the datasets, normally ``data/``.
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation, for
            the check of the targets.
        root: Directory that ``robot.mjcf_path`` is relative to.
        device: Device that the tensors are put on.
        cache_dir: Directory of the records of passed target checks
            (``check_targets_once``), or ``None`` to check every time.

    Returns:
        The training and the validation paths with their tensors, and the
        normalization, which is fitted to the training paths.

    Raises:
        DatasetError: If the dataset or a split cannot be loaded, a split has
            no path, or a target does not pass the check of the evaluation.
    """
    dataset_dir = Path(data_dir) / config.dataset
    splits = {}
    checks: dict[str, TargetCheck] = {}
    for name in (config.train_split, config.validation_split):
        split = load_split(
            dataset_dir,
            name,
            waypoints=config.waypoints,
            selection=config.selection,
            planner_seeds=config.planner_seeds,
        )
        if name == config.train_split:
            split = first_scenes(split, config.train_scene_fraction)
        if not len(split.targets):
            raise DatasetError(f"the split {name!r} of {dataset_dir} has no path")
        if cache_dir is None:
            check_targets(split, name, robot, collision, root)
        else:
            checks[name] = check_targets_once(split, name, robot, collision, root, cache_dir)
        splits[name] = split
    train, validation = splits[config.train_split], splits[config.validation_split]
    normalization = fit_normalization(config, train, robot, root)
    return TrainingData(
        train=_tensors(train, normalization, device),
        validation=_tensors(validation, normalization, device),
        validation_expert=load_expert_paths(dataset_dir, config.validation_split),
        normalization=normalization,
        dataset_version=train.dataset_version,
        target_checks=checks,
    )


def load_memorization_data(
    config: TrainingDataConfig,
    data_dir: Path,
    robot: RobotConfig,
    collision: CollisionConfig,
    root: Path,
    device: torch.device,
    *,
    scenes: int,
    expert_classes: int,
    cache_dir: Path | None = None,
) -> TrainingData:
    """Loads the data of a memorization check: a few training scenes, validated on themselves.

    The scenes are the training scenes in which the expert found exactly
    ``expert_classes`` homotopy classes among all its stored paths, of them
    those with the lowest seeds. Their selected paths are the training paths
    and, unchanged, the validation paths, and the validation metrics are
    measured on the same scenes. A model that learns these paths by heart must
    pass the validation there; if it does not, something between the dataset
    and the judge is wrong, not the model.

    Args:
        config: Which dataset, training split, number of waypoints and paths;
            the validation split and the share of the scenes are not used.
        data_dir: Directory that holds the datasets, normally ``data/``.
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation.
        root: Directory that ``robot.mjcf_path`` is relative to.
        device: Device that the tensors are put on.
        scenes: Number of scenes, at least 1.
        expert_classes: Number of classes that the expert found in each of
            them, at least 1.
        cache_dir: Directory of the records of passed target checks
            (``check_targets_once``), or ``None`` to check every time.

    Returns:
        The data, with the same paths for training and validation.

    Raises:
        DatasetError: If the dataset cannot be loaded, the training split has
            fewer such scenes, or a target does not pass the check of the
            evaluation.
        ValueError: If ``scenes`` or ``expert_classes`` is below 1.
    """
    if scenes < 1 or expert_classes < 1:
        raise ValueError(
            f"scenes and expert_classes must be at least 1, got {scenes} and {expert_classes}"
        )
    dataset_dir = Path(data_dir) / config.dataset
    split = load_split(
        dataset_dir,
        config.train_split,
        waypoints=config.waypoints,
        selection=config.selection,
        planner_seeds=config.planner_seeds,
    )
    expert = load_expert_paths(dataset_dir, config.train_split)
    # Of these scenes, those that keep a path among the first planner seeds of the config.
    with_paths = set(np.unique(split.scene_seeds).tolist())
    seeds = [
        int(seed)
        for seed in np.unique(expert.scene_seeds)
        if len({tuple(labels) for labels in expert.passages[expert.scene_seeds == seed].tolist()})
        == expert_classes
        and int(seed) in with_paths
    ]
    if len(seeds) < scenes:
        raise DatasetError(
            f"the split {config.train_split!r} of {dataset_dir} has {len(seeds)} scenes in which "
            f"the expert found {expert_classes} class(es), {scenes} are asked for"
        )
    paths = split_of_scenes(split, seeds[:scenes])
    checks: dict[str, TargetCheck] = {}
    if cache_dir is None:
        check_targets(paths, config.train_split, robot, collision, root)
    else:
        checks[config.train_split] = check_targets_once(
            paths, config.train_split, robot, collision, root, cache_dir
        )
    normalization = fit_normalization(config, paths, robot, root)
    tensors = _tensors(paths, normalization, device)
    return TrainingData(
        train=tensors,
        validation=tensors,
        validation_expert=paths_of_scenes(expert, seeds[:scenes]),
        normalization=normalization,
        dataset_version=paths.dataset_version,
        target_checks=checks,
    )


def split_of_scenes(split: DatasetSplit, scene_seeds: Sequence[int] | np.ndarray) -> DatasetSplit:
    """Keeps the paths of some scenes of a split.

    Args:
        split: The paths of a split.
        scene_seeds: Seeds of the scenes to keep.

    Returns:
        The paths of those scenes, in their order.
    """
    keep = np.isin(split.scene_seeds, np.asarray(scene_seeds))
    return dataclasses.replace(
        split,
        inputs=split.inputs[keep],
        targets=split.targets[keep],
        passages=split.passages[keep],
        scene_seeds=split.scene_seeds[keep],
        planner_seeds=split.planner_seeds[keep],
    )


def _tensors(
    split: DatasetSplit, normalization: Normalization, device: torch.device
) -> TensorSplit:
    """Normalizes the inputs and the inner waypoints of a split and puts them on a device."""
    inputs = normalization.normalize_inputs(split.inputs)
    targets = normalization.normalize_targets(split.inputs, split.targets)
    return TensorSplit(
        paths=split,
        inputs=torch.as_tensor(inputs, dtype=torch.float32).to(device),
        targets=torch.as_tensor(targets, dtype=torch.float32).to(device),
    )


def _require_encoding(inputs: np.ndarray, dof: int) -> None:
    """Refuses arrays that are not scene encodings of a robot with ``dof`` joints."""
    if inputs.shape[-1] != encoding_size(dof):
        raise DatasetError(
            f"scene encodings of a robot with {dof} joints have {encoding_size(dof)} values, "
            f"got arrays of shape {inputs.shape}"
        )


def _slots(inputs: np.ndarray, dof: int) -> np.ndarray:
    """The obstacle slots of scene encodings as a view of shape ``(..., slots, values)``."""
    return inputs[..., 2 * dof :].reshape(*inputs.shape[:-1], MAX_OBSTACLES, SLOT_SIZE)


def _frame_slots(derived: np.ndarray) -> np.ndarray:
    """The derived obstacle slots of derived values as a view of shape ``(..., slots, values)``."""
    return derived[..., TOOL_VALUES:].reshape(*derived.shape[:-1], MAX_OBSTACLES, FRAME_SLOT_SIZE)


def _straight_motion(inputs: np.ndarray, dof: int, inner_waypoints: int) -> np.ndarray:
    """The inner waypoints of the straight joint-space motion from start to goal of encodings.

    Returns:
        Shape ``(..., inner_waypoints, dof)`` [rad]: for a path of
        ``inner_waypoints + 2`` waypoints, the points at the fractions
        ``k / (inner_waypoints + 1)`` of the way, for k from 1.
    """
    start = inputs[..., None, :dof]
    goal = inputs[..., None, dof : 2 * dof]
    fractions = np.arange(1, inner_waypoints + 1)[:, None] / (inner_waypoints + 1)
    return start + fractions * (goal - start)


def _scale(values: np.ndarray) -> np.ndarray:
    """Standard deviation of every column as a divisor: 1 where a column does not vary.

    Whether a column varies is read from its smallest and largest value, not
    from its standard deviation, which is not exactly zero for equal numbers.
    Values that are only a few steps of float64 apart count as equal: they
    differ by rounding, and a division by their deviation would turn that
    rounding into values of the order of 1. The step is that of the largest
    magnitude of the column, so rounding noise around zero is not recognized;
    it does not arise while the base of the robot is at the world origin,
    where an encoded position is exact.
    """
    spread = values.max(axis=0) - values.min(axis=0)
    rounding = _ROUNDING_STEPS * np.spacing(np.abs(values).max(axis=0))
    return np.where(spread > rounding, values.std(axis=0), 1.0)
