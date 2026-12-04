"""Full scene pipeline on the UR5e with the shipped configs.

Generates scenes from the in-distribution and the OOD config, then verifies
them with a checker built independently of the generator, and encodes them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker, prefix_reachability
from movefree.config import CollisionConfig, Interval, RobotConfig, SceneConfig, load_config
from movefree.robots import RobotModel
from movefree.scenes import (
    Scene,
    SceneGenerator,
    SceneRejections,
    build_scene_model,
    canonical_yaw,
    decode_scene,
    encode_scene,
    encoding_size,
    obstacle_geom_name,
)

SEEDS = range(12)
SCENE_CONFIGS = ("train", "ood")

Generated = tuple[SceneConfig, SceneGenerator, list[tuple[Scene, SceneRejections]]]


def in_any(value: float, intervals: tuple[Interval, ...]) -> bool:
    return any(interval.min - 1e-9 <= value <= interval.max + 1e-9 for interval in intervals)


@pytest.fixture(scope="module", params=SCENE_CONFIGS)
def generated(
    request: pytest.FixtureRequest,
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> Generated:
    config = load_config(repo_root / "configs" / "scenes" / f"{request.param}.yaml", SceneConfig)
    generator = SceneGenerator(ur5e, config, collision_config, repo_root)
    return config, generator, [generator.generate_with_rejections(seed) for seed in SEEDS]


def test_generation_is_reproducible(
    generated: Generated, ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> None:
    config, _, scenes = generated

    again = SceneGenerator(ur5e, config, collision_config, repo_root)

    assert [again.generate_with_rejections(seed) for seed in (11, 0, 5)] == [
        scenes[11],
        scenes[0],
        scenes[5],
    ]


def test_scene_has_one_box_from_the_configured_ranges(generated: Generated) -> None:
    config, generator, scenes = generated
    ranges = config.obstacle
    for scene, _ in scenes:
        (obstacle,) = scene.obstacles
        thickness, width, height = obstacle.size
        assert in_any(thickness, ranges.thickness)
        assert in_any(width, ranges.width)
        assert in_any(height, ranges.height)
        assert obstacle.yaw == canonical_yaw(obstacle, generator.base_position)


def test_scenes_are_valid_for_an_independent_checker(
    generated: Generated, ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> None:
    config, _, scenes = generated
    empty_model = build_scene_model(ur5e, (), repo_root)
    empty = CollisionChecker(
        empty_model, RobotModel.from_model(empty_model, ur5e), collision_config
    )
    for scene, _ in scenes:
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        robot = RobotModel.from_model(model, ur5e)
        checker = CollisionChecker(model, robot, collision_config)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)

        for q in (q_start, q_goal):
            assert np.all(q >= robot.start_goal_lower) and np.all(q <= robot.start_goal_upper)
            measured = checker.check_config(q)
            assert measured.free
            # At start and goal the robot keeps 2 cm from the box, the floor and itself:
            # the margin with which the expert of a dataset plans.
            assert measured.min_distance >= config.endpoint_clearance - 1e-9
            assert config.endpoint_clearance == 0.02
        # Without the box the direct motion is free; the box blocks it, and not by a hair.
        assert empty.is_segment_free(q_start, q_goal)
        direct = checker.check_segment(q_start, q_goal)
        assert not direct.free
        assert direct.obstacle_clearance < 0.0


def test_start_and_goal_clear_the_obstacle_by_independent_geometry(
    generated: Generated,
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    # Not through CollisionChecker: no capsule link may pass through or come near the box.
    config, _, scenes = generated
    for scene, _ in scenes:
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        for q in (np.array(scene.q_start), np.array(scene.q_goal)):
            assert capsule_obstacle_clearance(model, q) >= config.endpoint_clearance - 1e-9


def test_box_holds_the_tool_position_of_the_direct_motion(
    generated: Generated, ur5e: RobotConfig, repo_root: Path
) -> None:
    config, _, scenes = generated
    model = build_scene_model(ur5e, (), repo_root)
    data = mujoco.MjData(model)
    for scene, _ in scenes:
        (obstacle,) = scene.obstacles
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        # The tool passes through the box somewhere within the configured part of the
        # motion: look for the fraction at which it is deepest inside.
        deepest = math.inf
        # A step of at most 0.005 of the motion, whatever the length of an interval.
        fractions = [
            fraction
            for interval in config.obstacle.path_fraction
            for fraction in np.linspace(
                interval.min, interval.max, max(2, math.ceil(interval.length / 0.005) + 1)
            )
        ]
        for fraction in fractions:
            data.qpos[:] = q_start + fraction * (q_goal - q_start)
            mujoco.mj_kinematics(model, data)
            offset = data.site(ur5e.end_effector_site).xpos - np.array(obstacle.position)
            cos_yaw, sin_yaw = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
            local = np.array(
                [
                    cos_yaw * offset[0] + sin_yaw * offset[1],
                    -sin_yaw * offset[0] + cos_yaw * offset[1],
                    offset[2],
                ]
            )
            deepest = min(deepest, float(np.max(np.abs(local) / (np.array(obstacle.size) / 2))))
        # Within the configured share of the half extents, up to the step of the search.
        assert deepest <= config.obstacle.max_center_offset + 0.15


def test_goals_are_not_proven_unreachable(
    generated: Generated, ur5e: RobotConfig, repo_root: Path
) -> None:
    config, _, scenes = generated
    assert config.reject_unreachable_goal
    for scene, _ in scenes:
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        result = prefix_reachability(
            model,
            RobotModel.from_model(model, ur5e),
            np.array(scene.q_start),
            np.array(scene.q_goal),
            joint_count=ur5e.reachability.joint_count,
            max_cell_size=ur5e.reachability.max_cell_size,
        )
        assert result.connected
        # A reachable goal is found long before the grid of 721 x 721 cells is measured.
        assert result.measured_cells < result.cells / 20


def test_rejections_are_counted(generated: Generated) -> None:
    _, _, scenes = generated
    counts = [rejections for _, rejections in scenes]

    # Some direct motions hit the floor or the robot itself, and some boxes the start
    # or the goal.
    assert sum(rejections.pairs_blocked_without_obstacle for rejections in counts) > 0
    assert sum(rejections.obstacles_at_start_or_goal for rejections in counts) > 0
    for rejections in counts:
        assert rejections.pairs_without_obstacle <= rejections.obstacles_at_start_or_goal


def test_checker_never_calls_a_configuration_free_that_independent_geometry_blocks(
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    # The thin plates of the in-distribution scenes, with random poses of the robot.
    train = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)
    generator = SceneGenerator(ur5e, train, collision_config, repo_root)
    rng = np.random.default_rng(0)
    blocked = pierced = 0
    for seed in range(30):
        scene = generator.generate(seed)
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        robot = RobotModel.from_model(model, ur5e)
        checker = CollisionChecker(model, robot, collision_config)
        # Poses around the start and the goal, where the plate is.
        around = np.array(scene.q_start if seed % 2 else scene.q_goal)
        poses = around + rng.uniform(-1.0, 1.0, size=(60, len(ur5e.joints)))
        for q in np.clip(poses, robot.position_lower, robot.position_upper):
            independent = capsule_obstacle_clearance(model, q)
            if independent < collision_config.safety_margin:
                blocked += 1
                pierced += independent <= -0.03
                assert not checker.is_free(q)
                assert checker.obstacle_clearance(q) < collision_config.safety_margin
    # The sample must contain links that pass through a plate, the case MuJoCo misreports.
    assert blocked > 50
    assert pierced > 10


def test_scenes_encode_to_the_fixed_input_size(generated: Generated, ur5e: RobotConfig) -> None:
    _, generator, scenes = generated
    dof = len(ur5e.joints)
    for scene, _ in scenes:
        encoding = encode_scene(scene, generator.base_position)

        assert encoding.shape == (encoding_size(dof),) == (39,)
        assert np.all(np.isfinite(encoding))
        assert encoding[:dof].tolist() == list(scene.q_start)
        # One of the three obstacle slots is in use.
        flags = encoding[2 * dof + 8 :: 9]
        assert flags.tolist() == [1.0, 0.0, 0.0]


def test_scene_rebuilt_from_its_encoding_is_the_scene_generated_from_its_seed(
    generated: Generated, ur5e: RobotConfig, repo_root: Path
) -> None:
    # The targets of a dataset are checked in the scene that is rebuilt from the stored
    # input of a path (movefree.learning.check_targets), not in the scene generated from
    # its seed. Box pose and size must agree far below anything a collision check sees.
    _, generator, scenes = generated
    base = generator.base_position
    for scene, _ in scenes:
        rebuilt = decode_scene(encode_scene(scene, base), base)

        assert rebuilt.q_start == scene.q_start
        assert rebuilt.q_goal == scene.q_goal
        assert len(rebuilt.obstacles) == len(scene.obstacles) == 1
        box, generated_box = rebuilt.obstacles[0], scene.obstacles[0]
        assert box.size == generated_box.size
        assert box.position == pytest.approx(generated_box.position, abs=1e-12)
        assert box.yaw == pytest.approx(generated_box.yaw, abs=1e-12)
        # The box as the collision checker gets it: center, half extents, orientation.
        geoms = [
            build_scene_model(ur5e, obstacles, repo_root).geom(obstacle_geom_name(0))
            for obstacles in (scene.obstacles, rebuilt.obstacles)
        ]
        assert geoms[1].pos == pytest.approx(geoms[0].pos, abs=1e-12)
        assert geoms[1].size == pytest.approx(geoms[0].size, abs=1e-12)
        assert geoms[1].quat == pytest.approx(geoms[0].quat, abs=1e-12)
