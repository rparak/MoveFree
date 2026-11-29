"""Smoke test: the downloaded UR5e model loads in MuJoCo and matches its config.

The model is not committed. Run ``python scripts/fetch_models.py`` first; without
the model these tests are skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.config import RobotConfig, load_config

# The MJCF stores joint ranges rounded to about four decimals.
RANGE_TOLERANCE_RAD = 1e-3
# Set by GitHub Actions; there the model must be present, so a skip would hide a failure.
CI_ENV_VAR = "CI"


@pytest.fixture(scope="module")
def robot(repo_root: Path) -> RobotConfig:
    return load_config(repo_root / "configs" / "robots" / "ur5e.yaml", RobotConfig)


@pytest.fixture(scope="module")
def model(repo_root: Path, robot: RobotConfig) -> mujoco.MjModel:
    mjcf_path = repo_root / robot.mjcf_path
    if not mjcf_path.is_file():
        message = f"{robot.mjcf_path} is missing; run `python scripts/fetch_models.py`"
        if os.environ.get(CI_ENV_VAR):
            pytest.fail(message)
        pytest.skip(message)
    return mujoco.MjModel.from_xml_path(str(mjcf_path))


def test_model_has_exactly_the_configured_joints(model: mujoco.MjModel, robot: RobotConfig) -> None:
    model_joint_names = tuple(model.joint(index).name for index in range(model.njnt))

    assert model_joint_names == robot.joint_names
    assert model.nq == len(robot.joints)
    assert model.nv == len(robot.joints)
    assert all(joint_type == mujoco.mjtJoint.mjJNT_HINGE for joint_type in model.jnt_type)


def test_configured_position_limits_lie_within_the_model_ranges(
    model: mujoco.MjModel, robot: RobotConfig
) -> None:
    for joint in robot.joints:
        model_joint = model.joint(joint.name)
        lower, upper = model_joint.range

        assert model_joint.limited, joint.name
        assert joint.position_min >= lower - RANGE_TOLERANCE_RAD, joint.name
        assert joint.position_max <= upper + RANGE_TOLERANCE_RAD, joint.name


def test_end_effector_site_exists(model: mujoco.MjModel, robot: RobotConfig) -> None:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, robot.end_effector_site)

    assert site_id >= 0


def test_forward_kinematics_runs_on_a_separate_data(
    model: mujoco.MjModel, robot: RobotConfig
) -> None:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    position = data.site(robot.end_effector_site).xpos
    assert position.shape == (3,)
    assert np.all(np.isfinite(position))
    # At the zero configuration the tool is away from the base origin.
    assert np.linalg.norm(position) > 0.0
