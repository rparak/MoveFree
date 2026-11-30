"""Full scene pipeline on the UR5e with the shipped configs.

Generates scenes from the in-distribution and the OOD config, then verifies
them with a checker built independently of the generator, and encodes them.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    CountRange,
    Interval,
    RobotConfig,
    SceneConfig,
    load_config,
)
from movefree.robots import RobotModel
from movefree.scenes import (
    Scene,
    SceneGenerator,
    build_scene_model,
    encode_scene,
    encoding_size,
    sort_obstacles,
)
from movefree.scenes.encoding import horizontal_distance, wrap_angle

SEEDS = range(12)
SCENE_CONFIGS = ("train", "ood")


def in_any(value: float, intervals: tuple[Interval, ...]) -> bool:
    return any(interval.min - 1e-9 <= value <= interval.max + 1e-9 for interval in intervals)


@pytest.fixture(scope="module", params=SCENE_CONFIGS)
def generated(
    request: pytest.FixtureRequest,
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> tuple[SceneConfig, SceneGenerator, list[Scene]]:
    config = load_config(repo_root / "configs" / "scenes" / f"{request.param}.yaml", SceneConfig)
    generator = SceneGenerator(ur5e, config, collision_config, repo_root)
    return config, generator, [generator.generate(seed) for seed in SEEDS]


def test_generation_is_reproducible(
    generated: tuple[SceneConfig, SceneGenerator, list[Scene]],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> None:
    config, _, scenes = generated

    again = SceneGenerator(ur5e, config, collision_config, repo_root)

    assert [again.generate(seed) for seed in (0, 5, 11)] == [scenes[0], scenes[5], scenes[11]]


def test_obstacles_follow_the_configured_ranges(
    generated: tuple[SceneConfig, SceneGenerator, list[Scene]],
) -> None:
    config, generator, scenes = generated
    ranges = config.obstacle
    for scene in scenes:
        assert config.obstacle_count.min <= len(scene.obstacles) <= config.obstacle_count.max
        assert scene.obstacles == sort_obstacles(scene.obstacles, generator.base_position)
        for obstacle in scene.obstacles:
            thickness, width, height = obstacle.size
            assert in_any(thickness, ranges.thickness)
            assert in_any(width, ranges.width)
            assert in_any(height, ranges.height)
            assert obstacle.position[2] == pytest.approx(height / 2.0)
            distance = horizontal_distance(obstacle, generator.base_position)
            assert in_any(distance, ranges.distance_from_base)
            azimuth = math.atan2(obstacle.position[1], obstacle.position[0])
            assert in_any(wrap_angle(obstacle.yaw - azimuth), ranges.yaw)


def test_scenes_are_valid_for_an_independent_checker(
    generated: tuple[SceneConfig, SceneGenerator, list[Scene]],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> None:
    _, _, scenes = generated
    for scene in scenes:
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        robot = RobotModel.from_model(model, ur5e)
        checker = CollisionChecker(model, robot, collision_config)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)

        assert np.all(q_start >= robot.start_goal_lower) and np.all(
            q_start <= robot.start_goal_upper
        )
        assert np.all(q_goal >= robot.start_goal_lower) and np.all(q_goal <= robot.start_goal_upper)
        assert checker.check_config(q_start).free
        assert checker.check_config(q_goal).free
        # The direct motion comes closer to an obstacle than the safety margin.
        direct = checker.check_segment(q_start, q_goal)
        assert not direct.free
        assert direct.obstacle_clearance < collision_config.safety_margin


def test_start_and_goal_clear_the_obstacles_by_independent_geometry(
    generated: tuple[SceneConfig, SceneGenerator, list[Scene]],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    # Not through CollisionChecker: no capsule link may pass through or come near a plate.
    _, _, scenes = generated
    for scene in scenes:
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        for q in (np.array(scene.q_start), np.array(scene.q_goal)):
            assert capsule_obstacle_clearance(model, q) >= collision_config.safety_margin - 1e-9


def test_checker_never_calls_a_configuration_free_that_independent_geometry_blocks(
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    ood = load_config(repo_root / "configs" / "scenes" / "ood.yaml", SceneConfig)
    generator = SceneGenerator(
        ur5e,
        dataclasses.replace(ood, obstacle_count=CountRange(min=3, max=3)),
        collision_config,
        repo_root,
    )
    rng = np.random.default_rng(0)
    blocked = pierced = 0
    for seed in range(15):
        model = build_scene_model(ur5e, generator.generate(seed).obstacles, repo_root)
        robot = RobotModel.from_model(model, ur5e)
        checker = CollisionChecker(model, robot, collision_config)
        for q in rng.uniform(
            robot.position_lower, robot.position_upper, size=(60, len(ur5e.joints))
        ):
            independent = capsule_obstacle_clearance(model, q)
            if independent < collision_config.safety_margin:
                blocked += 1
                pierced += independent <= -0.03
                assert not checker.is_free(q)
                assert checker.obstacle_clearance(q) < collision_config.safety_margin
    # The sample must contain links that pass through a plate, the case MuJoCo misreports.
    assert blocked > 50
    assert pierced > 10


def test_tool_positions_lie_on_opposite_sides_of_the_nearest_obstacle(
    generated: tuple[SceneConfig, SceneGenerator, list[Scene]],
    ur5e: RobotConfig,
    repo_root: Path,
) -> None:
    config, _, scenes = generated
    for scene in scenes:
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        data = mujoco.MjData(model)
        nearest = scene.obstacles[0]
        obstacle_azimuth = math.atan2(nearest.position[1], nearest.position[0])
        sides = []
        for q in (scene.q_start, scene.q_goal):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            tcp = data.site(ur5e.end_effector_site).xpos
            sides.append(wrap_angle(math.atan2(tcp[1], tcp[0]) - obstacle_azimuth))
        assert sides[0] * sides[1] < 0.0
        assert max(abs(side) for side in sides) <= config.max_tool_angle_from_obstacle


def test_scenes_encode_to_the_fixed_input_size(
    generated: tuple[SceneConfig, SceneGenerator, list[Scene]], ur5e: RobotConfig
) -> None:
    _, generator, scenes = generated
    dof = len(ur5e.joints)
    for scene in scenes:
        encoding = encode_scene(scene, generator.base_position)

        assert encoding.shape == (encoding_size(dof),) == (39,)
        assert np.all(np.isfinite(encoding))
        assert encoding[:dof].tolist() == list(scene.q_start)
        flags = encoding[2 * dof + 8 :: 9]
        assert flags.tolist() == [1.0] * len(scene.obstacles) + [0.0] * (3 - len(scene.obstacles))


def test_easy_scenes_can_be_generated_with_the_free_filter(
    ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> None:
    train = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)
    easy = dataclasses.replace(train, direct_path="free")
    generator = SceneGenerator(ur5e, easy, collision_config, repo_root)

    for seed in range(4):
        scene = generator.generate(seed)
        model = build_scene_model(ur5e, scene.obstacles, repo_root)
        checker = CollisionChecker(model, RobotModel.from_model(model, ur5e), collision_config)
        assert checker.is_segment_free(np.array(scene.q_start), np.array(scene.q_goal))


def test_obstacle_counts_are_balanced_over_one_to_three(
    ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> None:
    train = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)
    config = dataclasses.replace(train, obstacle_count=CountRange(min=1, max=3))
    generator = SceneGenerator(ur5e, config, collision_config, repo_root)

    counts = np.bincount([len(generator.generate(seed).obstacles) for seed in range(150)])

    # 50 of each count are expected.
    assert counts[0] == 0
    assert all(35 <= count <= 65 for count in counts[1:])
