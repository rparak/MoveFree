"""Tests of the binding between a robot config and a MuJoCo model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.config import RobotConfig, from_dict
from movefree.robots import RobotModel, RobotModelError, robot_mjcf_path
from movefree.scenes import build_scene_model


@pytest.fixture(scope="module")
def model(arm3: RobotConfig, fixtures_root: Path) -> mujoco.MjModel:
    return build_scene_model(arm3, (), fixtures_root)


def test_binding_exposes_indices_and_limits_in_joint_order(
    model: mujoco.MjModel, arm3: RobotConfig
) -> None:
    robot = RobotModel.from_model(model, arm3)

    assert robot.dof == 3
    assert robot.qpos_indices.tolist() == [0, 1, 2]
    assert robot.position_lower.tolist() == [-3.0, -2.5, -3.0]
    assert robot.position_upper.tolist() == [3.0, 2.5, 3.0]
    assert robot.velocity_max.tolist() == [2.0, 2.0, 2.0]
    assert robot.acceleration_max.tolist() == [4.0, 4.0, 4.0]
    assert robot.start_goal_lower.tolist() == [-3.0, -1.5, -2.0]
    assert robot.start_goal_upper.tolist() == [3.0, 1.0, 2.0]
    assert model.body(robot.base_body_id).name == "base"
    assert robot.mount_body_ids == ()
    assert model.site(robot.end_effector_site_id).name == "tcp"


def test_limit_arrays_are_read_only(model: mujoco.MjModel, arm3: RobotConfig) -> None:
    robot = RobotModel.from_model(model, arm3)

    with pytest.raises(ValueError, match="read-only"):
        robot.position_lower[0] = 0.0


def test_within_limits_includes_the_bounds(model: mujoco.MjModel, arm3: RobotConfig) -> None:
    robot = RobotModel.from_model(model, arm3)

    assert robot.within_limits(np.array([3.0, -2.5, 0.0]))
    assert not robot.within_limits(np.array([3.0 + 1e-9, 0.0, 0.0]))
    assert not robot.within_limits(np.array([0.0, -2.5 - 1e-9, 0.0]))


def test_set_configuration_writes_only_the_joint_positions(
    model: mujoco.MjModel, arm3: RobotConfig
) -> None:
    robot = RobotModel.from_model(model, arm3)
    data = mujoco.MjData(model)

    robot.set_configuration(data, np.array([0.1, 0.2, 0.3]))

    assert data.qpos.tolist() == [0.1, 0.2, 0.3]


@pytest.mark.parametrize(
    ("q", "message"),
    [
        ([0.0, 0.0], r"expected a configuration of shape \(3,\), got \(2,\)"),
        ([[0.0, 0.0, 0.0]], r"expected a configuration of shape \(3,\), got \(1, 3\)"),
        ([0.0, float("nan"), 0.0], "non-finite"),
        ([0.0, float("inf"), 0.0], "non-finite"),
    ],
)
def test_malformed_configuration_is_rejected(
    model: mujoco.MjModel, arm3: RobotConfig, q: list, message: str
) -> None:
    robot = RobotModel.from_model(model, arm3)

    with pytest.raises(ValueError, match=message):
        robot.as_configuration(q)


def test_as_configuration_accepts_a_tuple(model: mujoco.MjModel, arm3: RobotConfig) -> None:
    robot = RobotModel.from_model(model, arm3)

    assert robot.as_configuration((1, 2, 3)).tolist() == [1.0, 2.0, 3.0]


def edit_first_joint(data: dict, key: str, value: object) -> None:
    data["joints"][0][key] = value


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda data: edit_first_joint(data, "name", "missing"), "joint 'missing' does not exist"),
        (lambda data: data.update(base_body="pedestal"), "body 'pedestal' does not exist"),
        (lambda data: data.update(mount_bodies=["link_9"]), "body 'link_9' does not exist"),
        (lambda data: data.update(end_effector_site="tool"), "site 'tool' does not exist"),
        (
            lambda data: (
                edit_first_joint(data, "position_max", 3.1),
                edit_first_joint(data, "start_goal_max", 3.0),
            ),
            "joint 'joint_1': config limits .* exceed the model range",
        ),
        (
            lambda data: edit_first_joint(data, "position_min", -3.2),
            "joint 'joint_1': config limits .* exceed the model range",
        ),
        (lambda data: data["joints"].pop(), "model has 3 position coordinates but the config"),
    ],
)
def test_config_that_does_not_match_the_model_is_rejected(
    model: mujoco.MjModel,
    arm3_data: Callable[[], dict],
    edit: Callable[[dict], object],
    message: str,
) -> None:
    data = arm3_data()
    edit(data)

    with pytest.raises(RobotModelError, match=message):
        RobotModel.from_model(model, from_dict(RobotConfig, data))


def test_config_limit_may_exceed_the_model_range_by_the_mjcf_rounding(
    model: mujoco.MjModel, arm3_data: Callable[[], dict]
) -> None:
    data = arm3_data()
    edit_first_joint(data, "position_max", 3.0 + 5e-4)

    assert RobotModel.from_model(model, from_dict(RobotConfig, data)).position_upper[0] > 3.0


def test_joint_that_is_not_a_hinge_is_rejected(arm3: RobotConfig) -> None:
    slide_model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body name="base">
              <body name="link_1">
                <joint name="joint_1" type="slide" range="-3 3"/>
                <geom size="0.1"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    with pytest.raises(RobotModelError, match="joint 'joint_1' is not a hinge joint"):
        RobotModel.from_model(slide_model, arm3)


def test_mjcf_path_is_resolved_against_the_root(arm3: RobotConfig, fixtures_root: Path) -> None:
    assert robot_mjcf_path(arm3, fixtures_root) == fixtures_root / "arm3" / "arm3.xml"


def test_missing_mjcf_names_the_fetch_script(arm3: RobotConfig, tmp_path: Path) -> None:
    with pytest.raises(RobotModelError, match="is missing; run `python scripts/fetch_models.py`"):
        robot_mjcf_path(arm3, tmp_path)
