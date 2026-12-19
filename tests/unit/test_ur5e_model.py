"""The downloaded UR5e model loads in MuJoCo, matches its config and its published kinematics.

The model is not committed. Run ``python scripts/fetch_models.py`` first; without
the model these tests are skipped locally and fail in CI.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.config import RobotConfig
from movefree.robots import RobotModel
from movefree.scenes import FLOOR_GEOM_NAME, build_scene_model

# The MJCF stores joint ranges rounded to about four decimals.
RANGE_TOLERANCE_RAD = 1e-3


@pytest.fixture(scope="module")
def model(repo_root: Path, ur5e: RobotConfig) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(repo_root / ur5e.mjcf_path))


def test_model_has_exactly_the_configured_joints(model: mujoco.MjModel, ur5e: RobotConfig) -> None:
    model_joint_names = tuple(model.joint(index).name for index in range(model.njnt))

    assert model_joint_names == ur5e.joint_names
    assert model.nq == len(ur5e.joints)
    assert model.nv == len(ur5e.joints)
    assert all(joint_type == mujoco.mjtJoint.mjJNT_HINGE for joint_type in model.jnt_type)


def test_configured_position_limits_lie_within_the_model_ranges(
    model: mujoco.MjModel, ur5e: RobotConfig
) -> None:
    for joint in ur5e.joints:
        model_joint = model.joint(joint.name)
        lower, upper = model_joint.range

        assert model_joint.limited, joint.name
        assert joint.position_min >= lower - RANGE_TOLERANCE_RAD, joint.name
        assert joint.position_max <= upper + RANGE_TOLERANCE_RAD, joint.name


def test_end_effector_site_exists(model: mujoco.MjModel, ur5e: RobotConfig) -> None:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ur5e.end_effector_site)

    assert site_id >= 0


def test_forward_kinematics_runs_on_a_separate_data(
    model: mujoco.MjModel, ur5e: RobotConfig
) -> None:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    position = data.site(ur5e.end_effector_site).xpos
    assert position.shape == (3,)
    assert np.all(np.isfinite(position))
    # At the zero configuration the tool is away from the base origin.
    assert np.linalg.norm(position) > 0.0


def test_scene_model_binds_to_the_robot_config(repo_root: Path, ur5e: RobotConfig) -> None:
    scene_model = build_scene_model(ur5e, (), repo_root)

    robot = RobotModel.from_model(scene_model, ur5e)

    assert robot.dof == len(ur5e.joints)
    assert scene_model.geom(FLOOR_GEOM_NAME).type[0] == mujoco.mjtGeom.mjGEOM_PLANE
    assert scene_model.body(robot.base_body_id).name == ur5e.base_body
    assert [scene_model.body(body).name for body in robot.mount_body_ids] == ["shoulder_link"]


def test_scene_model_without_visuals_keeps_only_collision_geoms(
    repo_root: Path, ur5e: RobotConfig
) -> None:
    collision_only = build_scene_model(ur5e, (), repo_root)
    with_visuals = build_scene_model(ur5e, (), repo_root, with_visuals=True)

    assert collision_only.nmesh == 0
    assert with_visuals.nmesh > 0
    assert collision_only.ngeom < with_visuals.ngeom
    assert collision_only.nq == with_visuals.nq


def test_all_robot_collision_geoms_are_capsules(repo_root: Path, ur5e: RobotConfig) -> None:
    # The wrist_3 flange is a cylinder in the MJCF; the robot config turns it into a capsule.
    scene_model = build_scene_model(ur5e, (), repo_root)
    robot_geoms = [g for g in range(scene_model.ngeom) if scene_model.geom_bodyid[g] != 0]

    assert len(robot_geoms) == 9
    assert all(scene_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE for g in robot_geoms)
    flange = [
        g
        for g in robot_geoms
        if scene_model.body(scene_model.geom_bodyid[g]).name == "wrist_3_link"
    ]
    assert scene_model.geom_size[flange[0]][:2].tolist() == [0.04, 0.02]


def test_visual_meshes_are_not_changed_by_the_collision_setting(
    repo_root: Path, ur5e: RobotConfig
) -> None:
    plain = mujoco.MjModel.from_xml_path(str(repo_root / ur5e.mjcf_path))

    with_visuals = build_scene_model(ur5e, (), repo_root, with_visuals=True)

    assert with_visuals.nmesh == plain.nmesh
    visual = [
        g
        for g in range(with_visuals.ngeom)
        if with_visuals.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]
    assert len(visual) == sum(plain.geom_type == mujoco.mjtGeom.mjGEOM_MESH)


# The DH parameters of the UR5e as Universal Robots publishes them, "DH parameters
# for calculations of kinematics and dynamics":
# https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
UR5E_DH_D_M = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
UR5E_DH_A_M = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
UR5E_DH_ALPHA_RAD = (np.pi / 2.0, 0.0, 0.0, np.pi / 2.0, -np.pi / 2.0, 0.0)
# The Menagerie MJCF states the link offsets in whole millimeters: d1 0.163, a3 0.392,
# d4 the sum of three offsets 0.138 - 0.131 + 0.127 = 0.134, d5 0.1 and d6 0.1
# against the values above. The rotations agree exactly, so each difference moves
# the tool by at most its own size, and the tool lies within their sum of the DH
# position: 0.5 + 0.2 + 0.7 + 0.3 + 0.4 mm.
MJCF_ROUNDING_BOUND_M = 0.0021
# Both sides give exact rotations, so only floating-point round-off remains.
ROTATION_TOLERANCE = 1e-9
FK_CONFIGURATIONS = 50
FK_SEED = 20261219


def ur5e_dh_tool_pose(q: np.ndarray) -> np.ndarray:
    """The pose of the tool flange in the base frame from the published DH table."""
    pose = np.eye(4)
    for theta, d, a, alpha in zip(q, UR5E_DH_D_M, UR5E_DH_A_M, UR5E_DH_ALPHA_RAD, strict=True):
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        pose = pose @ np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    return pose


def test_tool_pose_matches_the_published_dh_parameters(
    model: mujoco.MjModel, ur5e: RobotConfig
) -> None:
    # The world frame is the DH base frame: z up, the base at the origin. The joint
    # order of the config is the order of the DH table, and the TCP site is the
    # DH tool flange, in position and orientation.
    robot = RobotModel.from_model(model, ur5e)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(FK_SEED)
    configurations = [np.zeros(robot.dof)] + [
        rng.uniform(robot.position_lower, robot.position_upper) for _ in range(FK_CONFIGURATIONS)
    ]

    for q in configurations:
        robot.set_configuration(data, q)
        mujoco.mj_kinematics(model, data)
        expected = ur5e_dh_tool_pose(q)

        position = data.site_xpos[robot.end_effector_site_id]
        rotation = data.site_xmat[robot.end_effector_site_id].reshape(3, 3)
        assert np.linalg.norm(position - expected[:3, 3]) <= MJCF_ROUNDING_BOUND_M, q
        assert rotation == pytest.approx(expected[:3, :3], abs=ROTATION_TOLERANCE), q
