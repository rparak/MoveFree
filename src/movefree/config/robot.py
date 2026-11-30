"""Configuration schema of a robot arm (``configs/robots/*.yaml``).

Units: angles in radians, angular velocity in rad/s, angular acceleration in
rad/s^2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_DIRECTORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_DOT_COMPONENTS = (".", "..")
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class ModelSourceConfig:
    """Where the robot model is downloaded from, pinned to one commit.

    Attributes:
        repository: GitHub repository as ``owner/name``.
        commit: Full 40-character commit hash, so the download is reproducible.
        directory: Directory inside the repository that holds the model.
    """

    repository: str
    commit: str
    directory: str

    def __post_init__(self) -> None:
        if not _REPOSITORY_PATTERN.fullmatch(self.repository) or any(
            part in _DOT_COMPONENTS for part in self.repository.split("/")
        ):
            raise ValueError(f"repository must look like 'owner/name', got {self.repository!r}")
        if not _COMMIT_PATTERN.fullmatch(self.commit):
            raise ValueError(
                f"commit must be a full 40-character lowercase hex hash, got {self.commit!r}"
            )
        if not _DIRECTORY_PATTERN.fullmatch(self.directory) or any(
            part in _DOT_COMPONENTS for part in self.directory.split("/")
        ):
            raise ValueError(
                "directory must be a normalized relative path inside the repository, "
                f"got {self.directory!r}"
            )


@dataclass(frozen=True)
class JointConfig:
    """Limits of one revolute joint.

    Attributes:
        name: Joint name in the MJCF model.
        position_min: Lower position limit [rad].
        position_max: Upper position limit [rad].
        velocity_max: Maximum absolute velocity [rad/s].
        acceleration_max: Maximum absolute acceleration [rad/s^2].
        start_goal_min: Lower bound for sampled start and goal configurations [rad].
        start_goal_max: Upper bound for sampled start and goal configurations [rad].
    """

    name: str
    position_min: float
    position_max: float
    velocity_max: float
    acceleration_max: float
    start_goal_min: float
    start_goal_max: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must not be empty")
        if self.position_min >= self.position_max:
            raise ValueError(
                f"position_min ({self.position_min}) must be lower than "
                f"position_max ({self.position_max})"
            )
        if self.velocity_max <= 0.0:
            raise ValueError(f"velocity_max must be positive, got {self.velocity_max}")
        if self.acceleration_max <= 0.0:
            raise ValueError(f"acceleration_max must be positive, got {self.acceleration_max}")
        if not (
            self.position_min <= self.start_goal_min < self.start_goal_max <= self.position_max
        ):
            raise ValueError(
                f"start_goal range [{self.start_goal_min}, {self.start_goal_max}] must be a "
                f"non-empty range within [{self.position_min}, {self.position_max}]"
            )


@dataclass(frozen=True)
class RobotCollisionConfig:
    """How the collision model of a robot is derived from its MJCF.

    Attributes:
        cylinders_as_capsules: Treat every collision cylinder of the robot as a
            capsule with the same radius and half length. The capsule contains
            the cylinder, so the model becomes slightly conservative, and all
            robot geoms are then of a shape whose distances are verified
            against independent geometry.
    """

    cylinders_as_capsules: bool


@dataclass(frozen=True)
class RobotReachabilityConfig:
    """How to test whether a goal can be reached at all (``movefree.collision.reachability``).

    Attributes:
        joint_count: Number of joints, counted from the base, whose free space
            is searched completely. Their links should be the large ones that
            an obstacle can stop for good; the cost grows with the power of
            this number.
        max_cell_size: Largest edge of a cell of the search grid [rad]. Smaller
            cells prove more goals unreachable and cost more.
    """

    joint_count: int
    max_cell_size: float

    def __post_init__(self) -> None:
        if self.joint_count < 1:
            raise ValueError(f"joint_count must be at least 1, got {self.joint_count}")
        if self.max_cell_size <= 0.0:
            raise ValueError(f"max_cell_size must be positive, got {self.max_cell_size}")


@dataclass(frozen=True)
class RobotConfig:
    """Everything robot-specific that the library needs.

    Attributes:
        name: Short robot identifier, e.g. ``ur5e``.
        mjcf_path: Path to the MJCF file, relative to the repository root.
        model_source: Origin of the model files, used by ``scripts/fetch_models.py``.
        base_body: Name of the MJCF body at the robot base; distances "from the
            base" are measured from its origin.
        mount_bodies: Bodies that stay next to the mounting surface and occupy
            the same space in every configuration, such as a link that only
            turns about its own axis. They are not checked against the floor,
            and an obstacle that touches them makes a scene layout invalid.
        collision: How the collision model is derived from the MJCF.
        reachability: How to test whether a goal can be reached at all.
        end_effector_site: Name of the MJCF site that marks the tool center point.
        joints: Joints in kinematic order, from the base to the flange.
    """

    name: str
    mjcf_path: Path
    model_source: ModelSourceConfig
    base_body: str
    mount_bodies: tuple[str, ...]
    collision: RobotCollisionConfig
    reachability: RobotReachabilityConfig
    end_effector_site: str
    joints: tuple[JointConfig, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must not be empty")
        if self.mjcf_path.is_absolute() or ".." in self.mjcf_path.parts:
            raise ValueError(
                f"mjcf_path must be relative to the repository root, got {self.mjcf_path}"
            )
        if not self.base_body:
            raise ValueError("base_body must not be empty")
        if any(not body for body in self.mount_bodies):
            raise ValueError("mount_bodies must not contain empty names")
        if len(set(self.mount_bodies)) != len(self.mount_bodies):
            raise ValueError("mount_bodies must not contain duplicates")
        if not self.end_effector_site:
            raise ValueError("end_effector_site must not be empty")
        if not self.joints:
            raise ValueError("joints must list at least one joint")
        if self.reachability.joint_count > len(self.joints):
            raise ValueError(
                f"reachability.joint_count ({self.reachability.joint_count}) must not exceed "
                f"the number of joints ({len(self.joints)})"
            )
        names = self.joint_names
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"joint names must be unique, duplicated: {', '.join(duplicates)}")

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in kinematic order."""
        return tuple(joint.name for joint in self.joints)
