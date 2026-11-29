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
    """

    name: str
    position_min: float
    position_max: float
    velocity_max: float
    acceleration_max: float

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


@dataclass(frozen=True)
class RobotConfig:
    """Everything robot-specific that the library needs.

    Attributes:
        name: Short robot identifier, e.g. ``ur5e``.
        mjcf_path: Path to the MJCF file, relative to the repository root.
        model_source: Origin of the model files, used by ``scripts/fetch_models.py``.
        end_effector_site: Name of the MJCF site that marks the tool center point.
        joints: Joints in kinematic order, from the base to the flange.
    """

    name: str
    mjcf_path: Path
    model_source: ModelSourceConfig
    end_effector_site: str
    joints: tuple[JointConfig, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must not be empty")
        if self.mjcf_path.is_absolute() or ".." in self.mjcf_path.parts:
            raise ValueError(
                f"mjcf_path must be relative to the repository root, got {self.mjcf_path}"
            )
        if not self.end_effector_site:
            raise ValueError("end_effector_site must not be empty")
        if not self.joints:
            raise ValueError("joints must list at least one joint")
        names = self.joint_names
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"joint names must be unique, duplicated: {', '.join(duplicates)}")

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in kinematic order."""
        return tuple(joint.name for joint in self.joints)
