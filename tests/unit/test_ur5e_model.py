"""Smoke test: the downloaded UR5e model loads in MuJoCo and matches its config.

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
