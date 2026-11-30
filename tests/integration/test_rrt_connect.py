"""RRT-Connect on the UR5e with the shipped configs.

Plans in generated in-distribution and OOD scenes and verifies every path with
geometry that uses neither ``mj_geomDistance`` nor ``movefree.collision``.

The searches run without a time limit and end at an iteration limit, so the
outcome of every scene is the same on every machine.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    load_config,
)
from movefree.planning import PlanStatus, RRTConnectResult, rrt_connect
from movefree.robots import RobotModel
from movefree.scenes import Scene, SceneGenerator, build_scene_model

SCENE_SEEDS = range(8)
# Scene config and the number of its scenes that must be solved. Two of the OOD scenes
# have a large plate 0.25 m from the base and are not solved within the iteration limit.
SCENE_CONFIGS = (("train", 8), ("ood", 6))
# Solved scenes need at most 300 samples; an unsolved one costs about half a second.
MAX_ITERATIONS = 1000
PLANNER_SEED = 0
# The checker and the independent geometry agree to rounding.
TOLERANCE = 1e-7

Oracle = Callable[[mujoco.MjModel, np.ndarray, Sequence[str]], object]


@pytest.fixture(scope="module")
def planner_config(repo_root: Path) -> RRTConnectPlannerConfig:
    shipped = load_config(
        repo_root / "configs" / "planners" / "rrt_connect.yaml", RRTConnectPlannerConfig
    )
    search = dataclasses.replace(shipped.rrt_connect, max_iterations=MAX_ITERATIONS)
    return dataclasses.replace(shipped, rrt_connect=search)


@pytest.fixture(scope="module", params=SCENE_CONFIGS, ids=lambda param: param[0])
def scenes(
    request: pytest.FixtureRequest,
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> tuple[list[Scene], int]:
    """Generated scenes of one scene config and how many of them must be solved."""
    name, must_be_solved = request.param
    config = load_config(repo_root / "configs" / "scenes" / f"{name}.yaml", SceneConfig)
    # The search is tested here, also on goals it cannot reach; the test of the scene
    # generator that replaces such goals costs several seconds per scene.
    config = dataclasses.replace(config, reject_unreachable_goal=False)
    generator = SceneGenerator(ur5e, config, collision_config, repo_root)
    return [generator.generate(seed) for seed in SCENE_SEEDS], must_be_solved


def plan(
    scene: Scene,
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    planner_config: RRTConnectPlannerConfig,
    repo_root: Path,
    seed: int = PLANNER_SEED,
) -> tuple[mujoco.MjModel, CollisionChecker, RRTConnectResult]:
    model = build_scene_model(ur5e, scene.obstacles, repo_root)
    robot = RobotModel.from_model(model, ur5e)
    checker = CollisionChecker(model, robot, collision_config)
    result = rrt_connect(
        checker,
        robot,
        np.array(scene.q_start),
        np.array(scene.q_goal),
        planner_config.rrt_connect,
        seed=seed,
        time_budget=math.inf,
    )
    return model, checker, result


def test_generated_scenes_are_solved_with_paths_that_independent_geometry_accepts(
    scenes: tuple[list[Scene], int],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    planner_config: RRTConnectPlannerConfig,
    repo_root: Path,
    oracle: Oracle,
) -> None:
    generated, must_be_solved = scenes
    solved = 0
    for scene in generated:
        model, checker, result = plan(scene, ur5e, collision_config, planner_config, repo_root)

        if result.status is not PlanStatus.SUCCESS:
            assert result.status is PlanStatus.ITERATION_LIMIT, f"scene seed {scene.seed}"
            assert result.path is None
            continue
        solved += 1
        path = result.path
        assert path[0].tolist() == list(scene.q_start)
        assert path[-1].tolist() == list(scene.q_goal)
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        assert np.all(steps <= planner_config.rrt_connect.max_extension + 1e-12)
        # Every configuration the collision checker would test along the path keeps the
        # safety margin to obstacles, floor and the robot itself, by independent geometry.
        for q_from, q_to in zip(path[:-1], path[1:], strict=True):
            for q in checker.segment_configurations(q_from, q_to):
                distances = oracle(model, q, ur5e.mount_bodies)
                assert distances.smallest >= collision_config.safety_margin - TOLERANCE
    assert solved >= must_be_solved


def test_planning_is_reproducible_and_seeds_give_different_paths(
    scenes: tuple[list[Scene], int],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    planner_config: RRTConnectPlannerConfig,
    repo_root: Path,
) -> None:
    scene = scenes[0][0]

    _, _, first = plan(scene, ur5e, collision_config, planner_config, repo_root, seed=1)
    _, _, again = plan(scene, ur5e, collision_config, planner_config, repo_root, seed=1)
    _, _, other = plan(scene, ur5e, collision_config, planner_config, repo_root, seed=2)

    assert first.status is again.status is other.status is PlanStatus.SUCCESS
    assert np.array_equal(first.path, again.path)
    assert first.path.shape != other.path.shape or not np.array_equal(first.path, other.path)
