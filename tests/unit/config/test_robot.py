"""Tests of the robot config schema and of the shipped UR5e config."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from movefree.config import ConfigError, RobotConfig, from_dict, load_config

VALID_COMMIT = "0123456789abcdef0123456789abcdef01234567"

UR5E_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def valid_robot() -> dict:
    return {
        "name": "arm",
        "mjcf_path": "third_party/models/arm/arm.xml",
        "model_source": {
            "repository": "owner/models",
            "commit": VALID_COMMIT,
            "directory": "arm",
        },
        "base_body": "base",
        "mount_bodies": ["link_1"],
        "collision": {"cylinders_as_capsules": True},
        "reachability": {"joint_count": 1, "max_cell_size": 0.02},
        "end_effector_site": "tool",
        "joints": [
            {
                "name": "joint_1",
                "position_min": -1.0,
                "position_max": 1.0,
                "velocity_max": 2.0,
                "acceleration_max": 4.0,
                "start_goal_min": -0.5,
                "start_goal_max": 1.0,
            },
            {
                "name": "joint_2",
                "position_min": -2.0,
                "position_max": 2.0,
                "velocity_max": 2.0,
                "acceleration_max": 4.0,
                "start_goal_min": -2.0,
                "start_goal_max": 0.0,
            },
        ],
    }


def with_value(path: tuple[str | int, ...], value: object) -> dict:
    """Returns a valid robot mapping with one nested entry replaced."""
    data = copy.deepcopy(valid_robot())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_robot_is_loaded() -> None:
    robot = from_dict(RobotConfig, valid_robot())

    assert robot.name == "arm"
    assert robot.mjcf_path == Path("third_party/models/arm/arm.xml")
    assert robot.model_source.commit == VALID_COMMIT
    assert robot.joint_names == ("joint_1", "joint_2")
    assert robot.joints[1].position_max == 2.0
    assert robot.base_body == "base"
    assert robot.mount_bodies == ("link_1",)
    assert robot.collision.cylinders_as_capsules is True
    assert (robot.reachability.joint_count, robot.reachability.max_cell_size) == (1, 0.02)
    assert (robot.joints[0].start_goal_min, robot.joints[0].start_goal_max) == (-0.5, 1.0)


def test_nested_model_directory_is_accepted() -> None:
    robot = from_dict(RobotConfig, with_value(("model_source", "directory"), "robots/arm_v2.1"))

    assert robot.model_source.directory == "robots/arm_v2.1"


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("name",), "", "name must not be empty"),
        (("mjcf_path",), "/abs/arm.xml", "mjcf_path must be relative"),
        (("mjcf_path",), "../arm.xml", "mjcf_path must be relative"),
        (("end_effector_site",), "", "end_effector_site must not be empty"),
        (("base_body",), "", "base_body must not be empty"),
        (("collision", "cylinders_as_capsules"), "yes", "expected bool, got str"),
        (("collision", "cylinders_as_capsules"), 1, "expected bool, got int"),
        (("collision",), {}, r"collision: missing key\(s\) cylinders_as_capsules"),
        (
            ("collision",),
            {"cylinders_as_capsules": True, "spheres": 1},
            r"unknown key\(s\) spheres",
        ),
        (("reachability", "joint_count"), 0, "joint_count must be at least 1"),
        (("reachability", "joint_count"), 7, r"joint_count \(7\) must not exceed the number"),
        (("reachability", "joint_count"), 1.0, "expected int, got float"),
        (("reachability", "max_cell_size"), 0.0, "max_cell_size must be positive"),
        (("reachability",), {"joint_count": 1}, r"missing key\(s\) max_cell_size"),
        (("mount_bodies",), ["link_1", ""], "mount_bodies must not contain empty names"),
        (("mount_bodies",), ["link_1", "link_1"], "mount_bodies must not contain duplicates"),
        (("joints", 0, "start_goal_min"), -1.5, r"joints\[0\]: start_goal range .* within"),
        (("joints", 0, "start_goal_max"), 1.5, r"joints\[0\]: start_goal range .* within"),
        (("joints", 0, "start_goal_min"), 1.0, r"joints\[0\]: start_goal range .* non-empty"),
        (("joints", 0, "start_goal_min"), 1.2, r"joints\[0\]: start_goal range .* non-empty"),
        (("joints",), [], "joints must list at least one joint"),
        (("joints", 1, "name"), "joint_1", "joint names must be unique, duplicated: joint_1"),
        (("joints", 0, "name"), "", r"joints\[0\]: name must not be empty"),
        (("joints", 0, "position_min"), 1.0, r"joints\[0\]: position_min .* must be lower"),
        (("joints", 0, "position_min"), 1.5, r"joints\[0\]: position_min .* must be lower"),
        (("joints", 1, "velocity_max"), 0.0, r"joints\[1\]: velocity_max must be positive"),
        (("joints", 1, "velocity_max"), -2.0, r"joints\[1\]: velocity_max must be positive"),
        (("joints", 1, "acceleration_max"), 0.0, r"joints\[1\]: acceleration_max must be"),
        (("joints", 1, "acceleration_max"), -4.0, r"joints\[1\]: acceleration_max must be"),
        (("model_source", "repository"), "no-slash", "repository must look like"),
        (("model_source", "repository"), "a/b/c", "repository must look like"),
        (("model_source", "repository"), "owner/..", "repository must look like"),
        (("model_source", "repository"), "./models", "repository must look like"),
        (("model_source", "repository"), "owner/models\n", "repository must look like"),
        (("model_source", "commit"), "main", "commit must be a full 40-character"),
        (("model_source", "commit"), VALID_COMMIT.upper(), "commit must be a full 40-character"),
        (("model_source", "commit"), VALID_COMMIT + "0", "commit must be a full 40-character"),
        (("model_source", "directory"), "", "directory must be a normalized relative path"),
        (("model_source", "directory"), "/etc", "directory must be a normalized relative path"),
        (("model_source", "directory"), "arm/../..", "directory must be a normalized relative"),
        (("model_source", "directory"), ".", "directory must be a normalized relative path"),
        (("model_source", "directory"), "./arm", "directory must be a normalized relative path"),
        (("model_source", "directory"), "arm/", "directory must be a normalized relative path"),
        (("model_source", "directory"), "arm//x", "directory must be a normalized relative path"),
        (("model_source", "directory"), " ", "directory must be a normalized relative path"),
        (("model_source", "directory"), "arm\n", "directory must be a normalized relative path"),
    ],
)
def test_invalid_robot_value_is_rejected(
    path: tuple[str | int, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(RobotConfig, with_value(path, value))


def test_shipped_ur5e_config_matches_the_documented_limits(repo_root: Path) -> None:
    robot = load_config(repo_root / "configs" / "robots" / "ur5e.yaml", RobotConfig)

    assert robot.name == "ur5e"
    assert robot.joint_names == UR5E_JOINT_NAMES
    for joint in robot.joints:
        range_deg = 180.0 if joint.name == "elbow_joint" else 360.0
        assert joint.position_min == pytest.approx(-math.radians(range_deg))
        assert joint.position_max == pytest.approx(math.radians(range_deg))
        assert joint.velocity_max == pytest.approx(math.radians(180.0))
        assert joint.acceleration_max == pytest.approx(5.0)
        assert joint.position_min <= joint.start_goal_min < joint.start_goal_max
        assert joint.start_goal_max <= joint.position_max
    start_goal_deg = {
        joint.name: (math.degrees(joint.start_goal_min), math.degrees(joint.start_goal_max))
        for joint in robot.joints
    }
    assert start_goal_deg == {
        "shoulder_pan_joint": pytest.approx((-180.0, 180.0)),
        "shoulder_lift_joint": pytest.approx((-90.0, 0.0)),
        "elbow_joint": pytest.approx((0.0, 150.0)),
        "wrist_1_joint": pytest.approx((-90.0, 90.0)),
        "wrist_2_joint": pytest.approx((-90.0, 90.0)),
        "wrist_3_joint": pytest.approx((-90.0, 90.0)),
    }
    assert robot.base_body == "base"
    assert robot.mount_bodies == ("shoulder_link",)
    assert robot.collision.cylinders_as_capsules is True
    # The base and the shoulder joint, in cells of at most 1 degree.
    assert robot.reachability.joint_count == 2
    assert robot.reachability.max_cell_size == pytest.approx(math.radians(1.0), rel=0.01)


def test_mount_bodies_may_be_empty() -> None:
    robot = from_dict(RobotConfig, with_value(("mount_bodies",), []))

    assert robot.mount_bodies == ()
