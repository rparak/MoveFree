"""Tests of the scene description and of the scene model builder."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.config import ConfigError, RobotConfig, from_dict
from movefree.robots import RobotModelError
from movefree.scenes import (
    FLOOR_GEOM_NAME,
    Obstacle,
    Scene,
    build_scene_model,
    obstacle_geom_name,
)

BOX = Obstacle(position=(0.5, 0.1, 0.2), size=(0.04, 0.3, 0.4), yaw=0.5)


def test_scene_can_be_loaded_from_plain_data() -> None:
    scene = from_dict(
        Scene,
        {
            "q_start": [0.0, 0.1, 0.2],
            "q_goal": [1, 1.1, 1.2],
            "obstacles": [{"position": [0.5, 0.1, 0.2], "size": [0.04, 0.3, 0.4], "yaw": 0.5}],
            "seed": 7,
        },
    )

    assert scene == Scene(q_start=(0.0, 0.1, 0.2), q_goal=(1.0, 1.1, 1.2), obstacles=(BOX,), seed=7)


def test_scene_seed_is_optional() -> None:
    assert Scene(q_start=(0.0,), q_goal=(1.0,), obstacles=()).seed is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"position": [0, 0, 0], "size": [0.1, 0.0, 0.1], "yaw": 0.0}, "size must be positive"),
        ({"position": [0, 0, 0], "size": [0.1, -0.1, 0.1], "yaw": 0.0}, "size must be positive"),
        ({"position": [0, 0, 0], "size": [0.1, 0.1, 0.1], "yaw": 4.0}, r"yaw must lie within"),
        ({"position": [0, 0], "size": [0.1, 0.1, 0.1], "yaw": 0.0}, "expected a sequence of 3"),
    ],
)
def test_invalid_obstacle_is_rejected(data: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(Obstacle, data)


@pytest.mark.parametrize(
    ("q_start", "q_goal", "count", "message"),
    [
        ((), (), 0, "q_start must not be empty"),
        ((0.0, 0.0), (0.0,), 0, "q_start has 2 joints but q_goal has 1"),
        ((0.0,), (1.0,), 4, "a scene holds at most 3 obstacles, got 4"),
    ],
)
def test_invalid_scene_is_rejected(
    q_start: tuple[float, ...], q_goal: tuple[float, ...], count: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Scene(q_start=q_start, q_goal=q_goal, obstacles=(BOX,) * count)


def test_scene_model_has_a_floor_plane_at_z_zero(arm3: RobotConfig, fixtures_root: Path) -> None:
    model = build_scene_model(arm3, (), fixtures_root)

    floor = model.geom(FLOOR_GEOM_NAME)
    assert floor.type[0] == mujoco.mjtGeom.mjGEOM_PLANE
    assert floor.pos.tolist() == [0.0, 0.0, 0.0]
    assert model.geom_bodyid[floor.id] == 0
    assert model.nq == len(arm3.joints)


def test_obstacles_become_named_static_boxes(arm3: RobotConfig, fixtures_root: Path) -> None:
    second = Obstacle(position=(-0.4, 0.0, 0.1), size=(0.1, 0.2, 0.2), yaw=-math.pi / 2)

    model = build_scene_model(arm3, (BOX, second), fixtures_root)

    first_geom = model.geom(obstacle_geom_name(0))
    assert first_geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert model.geom_bodyid[first_geom.id] == 0
    assert first_geom.pos.tolist() == pytest.approx([0.5, 0.1, 0.2])
    # MuJoCo stores half extents.
    assert first_geom.size.tolist() == pytest.approx([0.02, 0.15, 0.2])
    assert first_geom.quat.tolist() == pytest.approx([math.cos(0.25), 0.0, 0.0, math.sin(0.25)])
    assert model.geom(obstacle_geom_name(1)).pos.tolist() == pytest.approx([-0.4, 0.0, 0.1])
    assert model.ngeom == build_scene_model(arm3, (), fixtures_root).ngeom + 2


def test_obstacle_yaw_rotates_about_the_vertical_axis(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    model = build_scene_model(arm3, (BOX,), fixtures_root)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    rotation = data.geom_xmat[model.geom(obstacle_geom_name(0)).id].reshape(3, 3)

    assert rotation[:, 0] == pytest.approx([math.cos(0.5), math.sin(0.5), 0.0])
    assert rotation[:, 2] == pytest.approx([0.0, 0.0, 1.0])


def test_build_does_not_change_the_robot(arm3: RobotConfig, fixtures_root: Path) -> None:
    plain = mujoco.MjModel.from_xml_path(str(fixtures_root / arm3.mjcf_path))

    model = build_scene_model(arm3, (BOX,), fixtures_root)

    assert model.njnt == plain.njnt
    assert np.array_equal(model.jnt_range, plain.jnt_range)
    assert np.array_equal(model.body_pos[1:], plain.body_pos[1:])


def test_missing_robot_model_is_reported(arm3: RobotConfig, tmp_path: Path) -> None:
    with pytest.raises(RobotModelError, match="is missing"):
        build_scene_model(arm3, (), tmp_path)


@pytest.mark.parametrize(
    ("position", "size", "yaw", "message"),
    [
        ((math.nan, 0.0, 0.0), (0.1, 0.1, 0.1), 0.0, "position must be finite"),
        ((0.0, math.inf, 0.0), (0.1, 0.1, 0.1), 0.0, "position must be finite"),
        ((0.0, 0.0, 0.0), (math.nan, 0.1, 0.1), 0.0, "size must be positive and finite"),
        ((0.0, 0.0, 0.0), (0.1, math.inf, 0.1), 0.0, "size must be positive and finite"),
        ((0.0, 0.0, 0.0), (0.1, 0.1, 0.1), math.nan, "yaw must lie within"),
    ],
)
def test_obstacle_built_in_code_must_have_finite_values(
    position: tuple[float, float, float], size: tuple[float, float, float], yaw: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Obstacle(position=position, size=size, yaw=yaw)


CYLINDER_ARM_XML = """
<mujoco model="cylinder_arm">
  <compiler angle="radian" autolimits="true"/>
  <worldbody>
    <body name="base">
      <body name="link_1" pos="0 0 0.5">
        <joint name="joint_1" axis="0 0 1" range="-3 3"/>
        <geom name="shell" type="cylinder" size="0.2 0.3" contype="0" conaffinity="0"/>
        <geom name="link" type="capsule" fromto="0 0 0 0.4 0 0" size="0.05"/>
        <geom name="flange" type="cylinder" size="0.04 0.02" pos="0.45 0 0"/>
        <site name="tcp" pos="0.5 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def cylinder_arm(root: Path, *, cylinders_as_capsules: bool) -> RobotConfig:
    (root / "cylinder_arm.xml").write_text(CYLINDER_ARM_XML, encoding="utf-8")
    return from_dict(
        RobotConfig,
        {
            "name": "cylinder_arm",
            "mjcf_path": "cylinder_arm.xml",
            "model_source": {
                "repository": "movefree/tests",
                "commit": "0" * 40,
                "directory": "arm",
            },
            "base_body": "base",
            "mount_bodies": [],
            "collision": {"cylinders_as_capsules": cylinders_as_capsules},
            "reachability": {"joint_count": 1, "max_cell_size": 0.02},
            "end_effector_site": "tcp",
            "joints": [
                {
                    "name": "joint_1",
                    "position_min": -3.0,
                    "position_max": 3.0,
                    "velocity_max": 2.0,
                    "acceleration_max": 4.0,
                    "start_goal_min": -3.0,
                    "start_goal_max": 3.0,
                }
            ],
        },
    )


def test_collision_cylinders_become_capsules_when_the_robot_config_asks(tmp_path: Path) -> None:
    robot = cylinder_arm(tmp_path, cylinders_as_capsules=True)

    model = build_scene_model(robot, (), tmp_path, with_visuals=True)

    flange = model.geom("flange")
    assert flange.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
    # Same radius and half length, so the capsule contains the cylinder.
    assert flange.size[:2].tolist() == [0.04, 0.02]
    assert flange.pos.tolist() == pytest.approx([0.45, 0.0, 0.0])
    # The visual cylinder is not a collision geom and keeps its shape.
    assert model.geom("shell").type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert model.geom("link").type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE


def test_collision_cylinders_are_kept_when_the_robot_config_says_so(tmp_path: Path) -> None:
    robot = cylinder_arm(tmp_path, cylinders_as_capsules=False)

    model = build_scene_model(robot, (), tmp_path, with_visuals=True)

    assert model.geom("flange").type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert model.geom("shell").type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER


def test_capsule_replacement_is_conservative(tmp_path: Path) -> None:
    # The flange cylinder stands upright at z = 0.5 with its flat top at z = 0.52. A box whose
    # bottom face is at z = 0.53 clears the cylinder by 0.01, but lies inside the rounded top
    # of the capsule that replaces it, which reaches z = 0.56.
    above_the_flange = Obstacle(position=(0.45, 0.0, 0.63), size=(0.2, 0.2, 0.2), yaw=0.0)
    distances = {}
    for as_capsules in (False, True):
        model = build_scene_model(
            cylinder_arm(tmp_path, cylinders_as_capsules=as_capsules), (above_the_flange,), tmp_path
        )
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        distances[as_capsules] = mujoco.mj_geomDistance(
            model, data, model.geom("flange").id, model.geom("obstacle_0").id, 1.0, None
        )

    assert distances[False] == pytest.approx(0.01, abs=1e-6)
    assert distances[True] == pytest.approx(-0.03, abs=1e-6)
