"""Tests of planning a scene for display, on the analytic test arm."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.homotopy import Passage
from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    ShortcutConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.optim import PostProcessStatus
from movefree.planning import PlanStatus
from movefree.scenes import Obstacle, Scene
from movefree.viz import plan_for_display, stored_for_display

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
PLANNER = RRTConnectPlannerConfig(
    time_limit=5.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=3000),
    shortcut=ShortcutConfig(max_iterations=30),
)
# A plate in front of link_3 (tests/unit/planning/test_rrt_connect.py): turning joint_1
# from one side to the other is blocked, the outer links must pitch around it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
SCENE = Scene(q_start=(-0.5, 0.0, 0.0), q_goal=(0.5, 0.0, 0.0), obstacles=(PLATE,), seed=7)
# A wall that link_1 cannot pass.
WALL = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)


def test_solved_scene_has_a_raw_and_a_shortened_path(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planned = plan_for_display(arm3, SCENE, COLLISION, PLANNER, fixtures_root, planner_seed=0)

    assert planned.status is PlanStatus.SUCCESS
    assert planned.planner_seed == 0
    assert planned.scene is SCENE
    assert planned.raw is not None and planned.shortened is not None
    for path in (planned.raw, planned.shortened):
        assert path.waypoints[0].tolist() == list(SCENE.q_start)
        assert path.waypoints[-1].tolist() == list(SCENE.q_goal)
        assert path.length == pytest.approx(
            np.linalg.norm(np.diff(path.waypoints, axis=0), axis=1).sum()
        )
        # The tool positions run from the tool at the start to the tool at the goal, densely.
        assert path.tool_positions[0] == pytest.approx([math.cos(0.5), -math.sin(0.5), 0.5])
        assert path.tool_positions[-1] == pytest.approx([math.cos(0.5), math.sin(0.5), 0.5])
        assert np.linalg.norm(np.diff(path.tool_positions, axis=0), axis=1).max() < 0.03
        assert path.waypoint_positions.shape == (len(path.waypoints), 3)
        assert path.waypoint_positions[0] == pytest.approx(path.tool_positions[0])
        # The tool cannot go around the plate at its own height: it passes over or under.
        assert path.passages in ((Passage.OVER,), (Passage.UNDER,))
    assert planned.shortened.length <= planned.raw.length
    assert len(planned.shortened.waypoints) <= len(planned.raw.waypoints)
    # More than the straight line, which the plate blocks.
    assert planned.shortened.length > 1.0


POSTPROCESSING = PostProcessingConfig(
    spline=SplineConfig(max_refit_rounds=12, min_waypoint_distance=1e-4),
    time_parametrization=TimeParametrizationConfig(
        discretization="interpolation",
        gridpoints=300,
        limit_margin=0.02,
        check_time_step=0.001,
        max_slow_downs=5,
    ),
)


def test_post_processing_adds_the_spline_and_the_timed_trajectory(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    postprocessing = POSTPROCESSING
    plain = plan_for_display(arm3, SCENE, COLLISION, PLANNER, fixtures_root, planner_seed=0)

    planned = plan_for_display(
        arm3,
        SCENE,
        COLLISION,
        PLANNER,
        fixtures_root,
        planner_seed=0,
        postprocessing=postprocessing,
    )

    # Without the config the geometric path only; with it the same path, and more.
    assert plain.postprocessing is None and plain.trajectory is None
    assert plain.spline_positions is None
    assert np.array_equal(planned.shortened.waypoints, plain.shortened.waypoints)
    assert planned.postprocessing is PostProcessStatus.SUCCESS
    # The tool path of the spline: from the tool at the start to the tool at the goal,
    # densely, through the tool positions of the waypoints, and not along the straight
    # segments between them.
    line = planned.spline_positions
    assert line[0] == pytest.approx(planned.shortened.tool_positions[0])
    assert line[-1] == pytest.approx(planned.shortened.tool_positions[-1])
    assert np.linalg.norm(np.diff(line, axis=0), axis=1).max() < 0.03
    for waypoint in planned.shortened.waypoint_positions:
        assert np.linalg.norm(line - waypoint, axis=1).min() < 1e-3
    corners = planned.shortened.tool_positions
    away = [np.linalg.norm(corners - position, axis=1).min() for position in line]
    assert max(away) > 0.005
    # The timed trajectory runs from the start to the goal.
    trajectory = planned.trajectory
    assert trajectory.duration > 0.3
    assert trajectory.position(0.0) == pytest.approx(SCENE.q_start, abs=1e-9)
    assert trajectory.position(trajectory.duration) == pytest.approx(SCENE.q_goal, abs=1e-6)


def test_planning_is_a_pure_function_of_the_seeds(arm3: RobotConfig, fixtures_root: Path) -> None:
    first = plan_for_display(arm3, SCENE, COLLISION, PLANNER, fixtures_root, planner_seed=3)
    again = plan_for_display(arm3, SCENE, COLLISION, PLANNER, fixtures_root, planner_seed=3)
    other = plan_for_display(arm3, SCENE, COLLISION, PLANNER, fixtures_root, planner_seed=4)

    assert np.array_equal(first.raw.waypoints, again.raw.waypoints)
    assert np.array_equal(first.shortened.waypoints, again.shortened.waypoints)
    assert not np.array_equal(first.raw.waypoints, other.raw.waypoints)


def test_unsolved_scene_has_no_paths(arm3: RobotConfig, fixtures_root: Path) -> None:
    blocked = Scene(q_start=SCENE.q_start, q_goal=SCENE.q_goal, obstacles=(WALL,), seed=1)
    planner = RRTConnectPlannerConfig(
        time_limit=5.0,
        rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=50),
        shortcut=ShortcutConfig(max_iterations=30),
    )

    planned = plan_for_display(arm3, blocked, COLLISION, planner, fixtures_root, planner_seed=0)

    assert planned.status is PlanStatus.ITERATION_LIMIT
    assert planned.iterations == 50
    assert planned.raw is None and planned.shortened is None


def test_a_stored_path_is_drawn_as_it_was_evaluated(arm3: RobotConfig, fixtures_root: Path) -> None:
    planned = plan_for_display(
        arm3,
        SCENE,
        COLLISION,
        PLANNER,
        fixtures_root,
        planner_seed=0,
        postprocessing=POSTPROCESSING,
    )

    stored = stored_for_display(
        arm3,
        SCENE,
        COLLISION,
        fixtures_root,
        path=planned.shortened.waypoints,
        trajectory=planned.trajectory,
        status=PlanStatus.SUCCESS,
        postprocessing=PostProcessStatus.SUCCESS,
        planner_seed=5,
    )

    # The path and the trajectory as given, with the lines that the planned scene had;
    # no search, so no raw path.
    assert stored.raw is None and stored.iterations == 0
    assert stored.planner_seed == 5 and stored.status is PlanStatus.SUCCESS
    assert stored.postprocessing is PostProcessStatus.SUCCESS
    assert stored.trajectory is planned.trajectory
    assert np.array_equal(stored.shortened.waypoints, planned.shortened.waypoints)
    assert np.array_equal(stored.shortened.tool_positions, planned.shortened.tool_positions)
    assert np.array_equal(stored.shortened.waypoint_positions, planned.shortened.waypoint_positions)
    assert stored.shortened.passages == planned.shortened.passages
    assert stored.shortened.length == planned.shortened.length
    assert np.array_equal(stored.spline_positions, planned.spline_positions)
    assert stored.spline_passages == planned.spline_passages


def test_a_stored_path_without_a_trajectory_has_no_spline(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planned = plan_for_display(arm3, SCENE, COLLISION, PLANNER, fixtures_root, planner_seed=0)

    stored = stored_for_display(
        arm3,
        SCENE,
        COLLISION,
        fixtures_root,
        path=planned.shortened.waypoints,
        trajectory=None,
        status=PlanStatus.SUCCESS,
        postprocessing=PostProcessStatus.NOT_TIMED,
        planner_seed=0,
    )

    assert np.array_equal(stored.shortened.tool_positions, planned.shortened.tool_positions)
    assert stored.spline_positions is None and stored.spline_passages is None
    assert stored.trajectory is None
    assert stored.postprocessing is PostProcessStatus.NOT_TIMED


def test_a_query_without_a_stored_path_shows_the_scene_alone(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    stored = stored_for_display(
        arm3,
        SCENE,
        COLLISION,
        fixtures_root,
        path=None,
        trajectory=None,
        status=PlanStatus.NO_FREE_CANDIDATE,
        postprocessing=None,
        planner_seed=0,
    )

    assert stored.status is PlanStatus.NO_FREE_CANDIDATE
    assert stored.raw is None and stored.shortened is None and stored.trajectory is None


@pytest.mark.parametrize(
    "path",
    [
        np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        np.array([[-0.5, 0.0], [0.5, 0.0]]),
        np.array([-0.5, 0.0, 0.0]),
    ],
)
def test_a_stored_path_must_be_one_of_the_scene(
    arm3: RobotConfig, fixtures_root: Path, path: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="path"):
        stored_for_display(
            arm3,
            SCENE,
            COLLISION,
            fixtures_root,
            path=path,
            trajectory=None,
            status=PlanStatus.SUCCESS,
            postprocessing=None,
            planner_seed=0,
        )


def test_a_stored_trajectory_must_start_at_the_start(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planned = plan_for_display(
        arm3,
        SCENE,
        COLLISION,
        PLANNER,
        fixtures_root,
        planner_seed=0,
        postprocessing=POSTPROCESSING,
    )
    reversed_scene = Scene(
        q_start=SCENE.q_goal, q_goal=SCENE.q_start, obstacles=SCENE.obstacles, seed=7
    )

    with pytest.raises(ValueError, match="trajectory"):
        stored_for_display(
            arm3,
            reversed_scene,
            COLLISION,
            fixtures_root,
            path=planned.shortened.waypoints[::-1],
            trajectory=planned.trajectory,
            status=PlanStatus.SUCCESS,
            postprocessing=PostProcessStatus.SUCCESS,
            planner_seed=0,
        )
