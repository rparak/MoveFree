"""Permanent oracle test: the collision checker against independent geometry.

Random scenes and random poses of the UR5e, with a fixed seed. Every result of
the checker is compared with geometry from ``tests/conftest.py`` that uses
neither ``mj_geomDistance`` nor ``movefree.collision``. The tests fail if a link
that passes through an obstacle is ever called free again.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

SEED = 0
SCENE_COUNT = 25
OBSTACLES_PER_SCENE = 3
POSES_PER_SCENE = 100
SKEWERED_POSES = 400
# Results of the two computations agree to rounding; a decision this close to the margin
# could go either way and is not compared.
TOLERANCE = 1e-7

Oracle = Callable[[mujoco.MjModel, np.ndarray, Sequence[str]], object]


def random_obstacle(rng: np.random.Generator) -> Obstacle:
    """A box anywhere around the base: thin plates and thick blocks, standing or floating."""
    distance = rng.uniform(0.25, 0.8)
    azimuth = rng.uniform(-math.pi, math.pi)
    thickness = rng.uniform(0.01, 0.05) if rng.random() < 0.7 else rng.uniform(0.05, 0.3)
    return Obstacle(
        position=(
            float(distance * math.cos(azimuth)),
            float(distance * math.sin(azimuth)),
            float(rng.uniform(0.1, 0.8)),
        ),
        size=(float(thickness), float(rng.uniform(0.1, 0.7)), float(rng.uniform(0.1, 0.7))),
        yaw=float(rng.uniform(-math.pi, math.pi)),
    )


def robot_capsules(model: mujoco.MjModel) -> list[int]:
    return [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] != 0 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE
    ]


def plain_mujoco_obstacle_clearance(model: mujoco.MjModel, q: np.ndarray, cutoff: float) -> float:
    """What MuJoCo alone reports as the robot-to-obstacle distance.

    Used only to count how many sampled poses MuJoCo would misjudge; no expected value
    comes from it.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    boxes = [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] == 0 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    return min(
        mujoco.mj_geomDistance(model, data, capsule, box, cutoff, None)
        for capsule in robot_capsules(model)
        for box in boxes
    )


def plate_across_a_link(model: mujoco.MjModel, q: np.ndarray, rng: np.random.Generator) -> Obstacle:
    """A thin plate centered on a random link of a pose and turned across its axis.

    The plate reaches a little further to the sides than the link is long, which is when
    MuJoCo misjudges the pair, but not much further, so that it rarely touches other links.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    capsule = int(rng.choice(robot_capsules(model)))
    center = data.geom_xpos[capsule]
    axis = data.geom_xmat[capsule].reshape(3, 3)[:, 2]
    half_length = float(model.geom_size[capsule][1])
    return Obstacle(
        position=(float(center[0]), float(center[1]), float(center[2])),
        size=(
            0.02,
            2.0 * (half_length + float(rng.uniform(0.08, 0.2))),
            2.0 * (half_length + float(rng.uniform(0.08, 0.2))),
        ),
        # The thickness axis follows the link axis, seen from above.
        yaw=math.atan2(float(axis[1]), float(axis[0])),
    )


def test_every_shape_in_the_scene_is_covered_by_the_oracle(
    ur5e: RobotConfig, repo_root: Path
) -> None:
    # The oracle knows capsules, boxes and the floor plane. A new shape in the collision
    # model must first get independent geometry here.
    model = build_scene_model(ur5e, [random_obstacle(np.random.default_rng(SEED))], repo_root)
    collision_geoms = [
        geom
        for geom in range(model.ngeom)
        if model.geom_contype[geom] or model.geom_conaffinity[geom]
    ]

    robot_types = {int(model.geom_type[g]) for g in collision_geoms if model.geom_bodyid[g] != 0}
    world_types = {int(model.geom_type[g]) for g in collision_geoms if model.geom_bodyid[g] == 0}

    assert robot_types == {int(mujoco.mjtGeom.mjGEOM_CAPSULE)}
    assert world_types == {int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_PLANE)}


def test_checker_agrees_with_independent_geometry(
    ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path, oracle: Oracle
) -> None:
    rng = np.random.default_rng(SEED)
    margin, cutoff = collision_config.safety_margin, collision_config.clearance_cutoff
    seen = {"free": 0, "obstacle": 0, "floor": 0, "self": 0, "axis_crossing": 0}
    for _ in range(SCENE_COUNT):
        obstacles = [random_obstacle(rng) for _ in range(OBSTACLES_PER_SCENE)]
        model = build_scene_model(ur5e, obstacles, repo_root)
        robot = RobotModel.from_model(model, ur5e)
        checker = CollisionChecker(model, robot, collision_config)
        # Mostly poses from the start and goal ranges, which are often free, and some from
        # the full joint limits.
        poses = np.vstack(
            [
                rng.uniform(
                    robot.start_goal_lower, robot.start_goal_upper, (POSES_PER_SCENE - 20, 6)
                ),
                rng.uniform(robot.position_lower, robot.position_upper, (20, 6)),
            ]
        )
        for q in poses:
            expected = oracle(model, q, ur5e.mount_bodies)

            check = checker.check_config(q)

            assert check.obstacle_clearance == pytest.approx(
                min(expected.obstacles, cutoff), abs=TOLERANCE
            )
            assert check.min_distance == pytest.approx(
                min(expected.smallest, cutoff), abs=TOLERANCE
            )
            if abs(expected.smallest - margin) > TOLERANCE:
                expected_free = bool(expected.smallest >= margin)
                assert checker.is_free(q) is expected_free
                assert check.free is expected_free
                seen["free"] += expected_free
            seen["obstacle"] += expected.obstacles < margin
            seen["floor"] += expected.floor < margin
            seen["self"] += expected.self_collision < margin
            seen["axis_crossing"] += expected.axis_crossings > 0

    # The sample must contain every kind of outcome.
    assert seen["free"] > 200
    assert seen["obstacle"] > 200
    assert seen["floor"] > 200
    assert seen["self"] > 20
    assert seen["axis_crossing"] > 100


def test_checker_blocks_links_that_plain_mujoco_calls_free(
    ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path, oracle: Oracle
) -> None:
    # The defect this project found: a link skewered through a thin plate, which
    # mj_geomDistance alone reports as clear. A plate is put across a link of every pose.
    rng = np.random.default_rng(SEED)
    margin, cutoff = collision_config.safety_margin, collision_config.clearance_cutoff
    empty = build_scene_model(ur5e, (), repo_root)
    binding = RobotModel.from_model(empty, ur5e)
    crossings = misjudged_by_mujoco = 0
    for q in rng.uniform(binding.start_goal_lower, binding.start_goal_upper, (SKEWERED_POSES, 6)):
        model = build_scene_model(ur5e, [plate_across_a_link(empty, q, rng)], repo_root)
        checker = CollisionChecker(model, RobotModel.from_model(model, ur5e), collision_config)
        expected = oracle(model, q, ur5e.mount_bodies)

        # The plate is centered on a link axis, so that axis is inside it.
        assert expected.axis_crossings > 0
        assert not checker.is_free(q)
        assert checker.obstacle_clearance(q) == pytest.approx(expected.obstacles, abs=TOLERANCE)
        assert checker.obstacle_clearance(q) < 0.0
        crossings += expected.axis_crossings
        nothing_else_blocks = min(expected.floor, expected.self_collision) >= margin
        if nothing_else_blocks and plain_mujoco_obstacle_clearance(model, q, cutoff) >= margin:
            misjudged_by_mujoco += 1

    # Enough of the poses must be ones that only the crossing test catches: free of the
    # floor and of the robot itself, and reported as clear by MuJoCo alone.
    assert crossings >= SKEWERED_POSES
    assert misjudged_by_mujoco >= 30
