"""Binding of a robot config to a compiled MuJoCo model.

Units: angles in radians.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from movefree.config import RobotConfig

# MJCF files store joint ranges rounded to a few decimals, so a config limit
# such as pi can exceed the model range by less than this.
_RANGE_TOLERANCE_RAD = 1e-3


class RobotModelError(ValueError):
    """Raised when a robot config does not match the MuJoCo model."""


def robot_mjcf_path(config: RobotConfig, root: Path) -> Path:
    """Resolves the MJCF file of a robot.

    Args:
        config: Robot config.
        root: Directory that ``config.mjcf_path`` is relative to, normally the
            repository root.

    Returns:
        The absolute path of the MJCF file.

    Raises:
        RobotModelError: If the file does not exist.
    """
    path = Path(root) / config.mjcf_path
    if not path.is_file():
        raise RobotModelError(
            f"robot model {path} is missing; run `python scripts/fetch_models.py`"
        )
    return path


def _read_only(values: list[float] | list[int], dtype: type) -> np.ndarray:
    """Builds an array that cannot be modified by callers."""
    array = np.array(values, dtype=dtype)
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class RobotModel:
    """Indices and limits of a robot inside one compiled model.

    All arrays are ordered as ``config.joints`` and are read-only.

    Attributes:
        config: The robot config the binding was made from.
        qpos_indices: Index of every joint in ``MjData.qpos``.
        position_lower: Lower position limits [rad].
        position_upper: Upper position limits [rad].
        velocity_max: Maximum absolute joint velocities [rad/s].
        acceleration_max: Maximum absolute joint accelerations [rad/s^2].
        start_goal_lower: Lower bounds for sampled start and goal configurations [rad].
        start_goal_upper: Upper bounds for sampled start and goal configurations [rad].
        base_body_id: Id of the base body.
        mount_body_ids: Ids of the bodies that are not checked against the floor.
        end_effector_site_id: Id of the tool center point site.
    """

    config: RobotConfig
    qpos_indices: np.ndarray
    position_lower: np.ndarray
    position_upper: np.ndarray
    velocity_max: np.ndarray
    acceleration_max: np.ndarray
    start_goal_lower: np.ndarray
    start_goal_upper: np.ndarray
    base_body_id: int
    mount_body_ids: tuple[int, ...]
    end_effector_site_id: int

    @classmethod
    def from_model(cls, model: mujoco.MjModel, config: RobotConfig) -> RobotModel:
        """Binds a robot config to a model and checks that they agree.

        Args:
            model: Compiled model that contains the robot.
            config: Robot config.

        Returns:
            The binding.

        Raises:
            RobotModelError: If a joint, body or site of the config is missing
                in the model, a joint is not a hinge, the model has other
                degrees of freedom, or a position limit of the config lies
                outside the joint range of the model.
        """
        qpos_indices = []
        for joint in config.joints:
            joint_id = _find(model, mujoco.mjtObj.mjOBJ_JOINT, joint.name, "joint")
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise RobotModelError(f"joint {joint.name!r} is not a hinge joint")
            if model.jnt_limited[joint_id]:
                lower, upper = model.jnt_range[joint_id]
                if (
                    joint.position_min < lower - _RANGE_TOLERANCE_RAD
                    or joint.position_max > upper + _RANGE_TOLERANCE_RAD
                ):
                    raise RobotModelError(
                        f"joint {joint.name!r}: config limits [{joint.position_min}, "
                        f"{joint.position_max}] exceed the model range [{lower}, {upper}]"
                    )
            qpos_indices.append(int(model.jnt_qposadr[joint_id]))
        if model.nq != len(config.joints):
            raise RobotModelError(
                f"model has {model.nq} position coordinates but the config lists "
                f"{len(config.joints)} joints"
            )

        return cls(
            config=config,
            qpos_indices=_read_only(qpos_indices, int),
            position_lower=_read_only([joint.position_min for joint in config.joints], float),
            position_upper=_read_only([joint.position_max for joint in config.joints], float),
            velocity_max=_read_only([joint.velocity_max for joint in config.joints], float),
            acceleration_max=_read_only([joint.acceleration_max for joint in config.joints], float),
            start_goal_lower=_read_only([joint.start_goal_min for joint in config.joints], float),
            start_goal_upper=_read_only([joint.start_goal_max for joint in config.joints], float),
            base_body_id=_find(model, mujoco.mjtObj.mjOBJ_BODY, config.base_body, "body"),
            mount_body_ids=tuple(
                _find(model, mujoco.mjtObj.mjOBJ_BODY, body, "body") for body in config.mount_bodies
            ),
            end_effector_site_id=_find(
                model, mujoco.mjtObj.mjOBJ_SITE, config.end_effector_site, "site"
            ),
        )

    @property
    def dof(self) -> int:
        """Number of joints."""
        return len(self.qpos_indices)

    def as_configuration(self, q: np.ndarray | tuple[float, ...] | list[float]) -> np.ndarray:
        """Converts a configuration to a float array and checks its shape.

        Args:
            q: Joint angles, one per joint [rad].

        Returns:
            The configuration as an array of shape ``(dof,)``.

        Raises:
            ValueError: If the shape is wrong or a value is not finite.
        """
        array = np.asarray(q, dtype=float)
        if array.shape != (self.dof,):
            raise ValueError(f"expected a configuration of shape ({self.dof},), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"configuration has non-finite values: {array}")
        return array

    def within_limits(self, q: np.ndarray) -> bool:
        """Tells whether a configuration respects the position limits.

        Args:
            q: Joint angles of shape ``(dof,)`` [rad].

        Returns:
            True if every joint lies within its limits, bounds included.
        """
        return bool(np.all(q >= self.position_lower) and np.all(q <= self.position_upper))

    def set_configuration(self, data: mujoco.MjData, q: np.ndarray) -> None:
        """Writes a configuration into ``data.qpos`` without running kinematics.

        Args:
            data: Data to modify.
            q: Joint angles of shape ``(dof,)`` [rad].
        """
        data.qpos[self.qpos_indices] = q


def _find(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str, label: str) -> int:
    """Returns the id of a named model element or raises a clear error."""
    element_id = mujoco.mj_name2id(model, kind, name)
    if element_id < 0:
        raise RobotModelError(f"{label} {name!r} does not exist in the model")
    return int(element_id)
