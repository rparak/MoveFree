"""Tests of movefree.viz.motion on a path that RRT-Connect plans for the UR5e."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RenderConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    load_config,
)
from movefree.planning import PlanResult, PlanStatus, RRTConnectPlanner
from movefree.scenes import Scene, SceneGenerator
from movefree.viz import result_motion

SCENE_SEED = 121006


@pytest.fixture(scope="module")
def planned(
    ur5e: RobotConfig, collision_config: CollisionConfig, repo_root: Path
) -> tuple[Scene, PlanResult, RenderConfig]:
    configs = repo_root / "configs"
    scenes = load_config(configs / "scenes/train.yaml", SceneConfig)
    scene = SceneGenerator(ur5e, scenes, collision_config, repo_root).generate(SCENE_SEED)
    config = load_config(configs / "planners/rrt_connect.yaml", RRTConnectPlannerConfig)
    planner = RRTConnectPlanner(
        ur5e,
        collision_config,
        config,
        repo_root,
        load_config(configs / "planners/postprocessing.yaml", PostProcessingConfig),
    )
    q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
    result = planner.plan(q_start, q_goal, scene, config.time_limit, seed=0)
    assert result.status is PlanStatus.SUCCESS and result.trajectory is not None
    return scene, result, load_config(configs / "viz/render.yaml", RenderConfig)


def test_the_motion_plays_the_trajectory_from_the_start_to_the_goal(
    planned: tuple[Scene, PlanResult, RenderConfig],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> None:
    scene, result, render = planned

    motion = result_motion(ur5e, scene, collision_config, render, result, "rrt_connect", repo_root)

    np.testing.assert_allclose(motion.frames[0], scene.q_start)
    np.testing.assert_allclose(motion.frames[-1], scene.q_goal)
    np.testing.assert_array_equal(motion.goal, scene.q_goal)
    # Real time: at least as many frames as the trajectory lasts at the frame rate.
    assert len(motion.frames) >= result.duration * render.playback.frames_per_second
    (overlay,) = motion.overlays
    # The line is the dense tool path of the spline, in the colour of the method.
    assert len(overlay.tool_positions) > len(result.path)
    assert overlay.color == render.palette.methods.rrt_connect
    assert len(motion.shown) == len(motion.frames) + 2
    np.testing.assert_array_equal(motion.shown[1], motion.goal)


def test_a_result_without_a_path_is_refused(
    planned: tuple[Scene, PlanResult, RenderConfig],
    ur5e: RobotConfig,
    collision_config: CollisionConfig,
    repo_root: Path,
) -> None:
    scene, result, render = planned
    failed = dataclasses.replace(
        result, status=PlanStatus.TIMEOUT, path=None, trajectory=None, duration=None
    )

    with pytest.raises(ValueError, match=r"no path to show \(timeout\)"):
        result_motion(ur5e, scene, collision_config, render, failed, "rrt_connect", repo_root)
    with pytest.raises(ValueError, match="method must be one of"):
        result_motion(ur5e, scene, collision_config, render, result, "rrt-connect", repo_root)
