"""Tests of the reachability search of the first joints, on the analytic test arm.

Geometry (tests/fixtures/arm3/arm3.xml): link_1 is horizontal at z = 0.5, from
the base axis to x = 0.4 at the zero configuration, with radius 0.05; joint_1
turns it about the vertical axis within +-3.0 rad. link_2 (0.3 m, radius
0.04) follows and pitches with joint_2.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker, prefix_free_space, prefix_reachability
from movefree.config import CollisionConfig, RobotConfig, RRTConnectConfig, SceneConfig, from_dict
from movefree.planning import PlanStatus, rrt_connect
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, SceneGenerator, build_scene_model

CELL = 0.02
LEFT = np.array([-0.5, 0.0, 0.0])
RIGHT = np.array([0.5, 0.0, 0.0])
# A wall in the plane y = 0 from the floor to z = 1.5, for x in [0.2, 1.4]: link_1 cannot
# turn through it, and the limits of joint_1 do not let it go around the back.
WALL = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)
# The same wall from x = 0.5 on: link_1 passes in front of it, the outer links do not.
WALL_BEYOND_LINK_1 = Obstacle(position=(0.95, 0.0, 0.75), size=(0.01, 0.9, 1.5), yaw=math.pi / 2)
# A low wall, up to z = 0.3: link_1 passes above it.
LOW_WALL = Obstacle(position=(0.8, 0.0, 0.15), size=(0.01, 1.2, 0.3), yaw=math.pi / 2)

Build = Callable[..., tuple[mujoco.MjModel, RobotModel]]


@pytest.fixture
def build(arm3: RobotConfig, fixtures_root: Path) -> Build:
    def _build(*obstacles: Obstacle) -> tuple[mujoco.MjModel, RobotModel]:
        model = build_scene_model(arm3, obstacles, fixtures_root)
        return model, RobotModel.from_model(model, arm3)

    return _build


def test_wall_across_the_first_link_proves_that_no_path_exists(build: Build) -> None:
    result = prefix_reachability(*build(WALL), LEFT, RIGHT, joint_count=1, max_cell_size=CELL)

    assert not result.connected
    # The limits of joint_1 leave no room for a full turn either.
    assert not result.connected_by_full_turns
    # 6 rad in 300 cells of 0.02 rad, with a center at either limit.
    assert result.cells == 301
    # A cell is blocked if the axis of link_1 is within its radius minus the slack of the
    # wall at the cell center: 0.05 - 0.01 * 0.4 = 0.046 m. The nearest point of the wall
    # is its corner at (0.2, 0.005), which is 0.2 sin(a) - 0.005 cos(a) from the axis at a
    # joint angle a: within 0.046 m up to a = 0.258 rad. The centers are multiples of
    # 0.02 rad, so the 25 cells from -0.24 to 0.24 rad are blocked.
    assert result.blocked_cells == 25


def test_same_side_of_the_wall_is_connected(build: Build) -> None:
    model, robot = build(WALL)

    result = prefix_reachability(
        model, robot, LEFT, np.array([-2.5, 0.3, 0.1]), joint_count=1, max_cell_size=CELL
    )

    assert result.connected
    assert result.blocked_cells > 0


@pytest.mark.parametrize("obstacles", [(), (WALL_BEYOND_LINK_1,), (LOW_WALL,)])
def test_obstacles_that_the_first_link_does_not_touch_block_nothing(
    build: Build, obstacles: tuple[Obstacle, ...]
) -> None:
    result = prefix_reachability(*build(*obstacles), LEFT, RIGHT, joint_count=1, max_cell_size=CELL)

    assert result.connected
    assert result.blocked_cells == 0


def test_second_joint_finds_what_the_first_one_cannot_see(
    arm3_data: Callable[[], dict], fixtures_root: Path
) -> None:
    # link_1 passes in front of this wall, which starts 0.5 m from the base axis. link_2
    # could pass too, pitched steeply up or down; limited to a pitch of 1 rad it still
    # reaches 0.4 + 0.3 cos(1) = 0.56 m from the axis, into the wall.
    data = arm3_data()
    data["joints"][1] |= {"position_min": -1.0, "position_max": 1.0, "start_goal_min": -1.0}
    limited = from_dict(RobotConfig, data)
    model = build_scene_model(limited, (WALL_BEYOND_LINK_1,), fixtures_root)
    robot = RobotModel.from_model(model, limited)

    one = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=1, max_cell_size=0.05)
    two = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=2, max_cell_size=0.05)

    assert one.connected
    assert not two.connected
    # 6 rad and 2 rad in cells of 0.05 rad, with centers at the limits.
    assert two.cells == 121 * 41


def test_steep_pitch_of_the_second_link_gets_past_the_wall(build: Build) -> None:
    # With its full range of 2.5 rad link_2 can stand upright, 0.4 m from the base axis.
    model, robot = build(WALL_BEYOND_LINK_1)

    two = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=2, max_cell_size=0.05)

    assert two.connected
    assert two.blocked_cells > 0


def test_goal_a_full_turn_away_can_lie_on_the_reachable_side(
    arm3_data: Callable[[], dict], fixtures_root: Path
) -> None:
    # joint_1 may turn a full turn to either side. The wall blocks it at 0 and at
    # +-2 pi, so the goal at 0.5 rad cannot be reached from -0.5 rad, but the same pose
    # at 0.5 - 2 pi rad lies on the side of the start.
    data = arm3_data()
    data["joints"][0] |= {"position_min": -2.0 * math.pi, "position_max": 2.0 * math.pi}
    wide = from_dict(RobotConfig, data)
    model = build_scene_model(wide, (WALL,), fixtures_root)
    model.jnt_range[0] = (-2.0 * math.pi, 2.0 * math.pi)
    robot = RobotModel.from_model(model, wide)

    result = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=1, max_cell_size=CELL)
    narrow = prefix_reachability(
        model, robot, LEFT, np.array([-2.5, 0.0, 0.0]), joint_count=1, max_cell_size=CELL
    )

    assert not result.connected
    assert result.connected_by_full_turns
    # A whole number of cells per turn: 315 for cells of at most 0.02 rad, twice.
    assert result.cells == 2 * 315 + 1
    # The wall is met three times, at -2 pi, 0 and 2 pi. Around 0 the 25 cells within
    # 0.258 rad are blocked, as in the test above; at each limit the 13 cells of that band
    # that lie inside the range.
    assert result.blocked_cells == 25 + 2 * 13
    # A goal on the side of the start is connected; its full turns are not within reach.
    assert narrow.connected
    assert not narrow.connected_by_full_turns


def test_every_configuration_of_a_blocked_cell_is_in_contact(
    arm3_data: Callable[[], dict],
    fixtures_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    # Not through the code under test: independent geometry at the corners of the cells
    # and at random configurations in them, with the third joint anywhere.
    data = arm3_data()
    data["joints"][1] |= {"position_min": -1.0, "position_max": 1.0, "start_goal_min": -1.0}
    limited = from_dict(RobotConfig, data)
    model = build_scene_model(limited, (WALL_BEYOND_LINK_1, LOW_WALL), fixtures_root)
    robot = RobotModel.from_model(model, limited)

    space = prefix_free_space(model, robot, joint_count=2, max_cell_size=0.02)

    rng = np.random.default_rng(0)
    half = [(angles[1] - angles[0]) / 2.0 for angles in space.centers]
    blocked = np.argwhere(space.blocked)
    assert 100 < len(blocked) < space.blocked.size
    worst = -math.inf
    for first, second in blocked[rng.choice(len(blocked), size=60, replace=False)]:
        center = np.array([space.centers[0][first], space.centers[1][second]])
        offsets = [(-1, -1), (-1, 1), (1, -1), (1, 1), *rng.uniform(-1.0, 1.0, size=(2, 2))]
        for offset in offsets:
            q = np.array([*(center + np.array(offset) * half), rng.uniform(-3.0, 3.0)])
            worst = max(worst, capsule_obstacle_clearance(model, q))
    assert worst <= 0.0


def test_free_cells_are_not_blocked_by_the_search(build: Build) -> None:
    model, robot = build(WALL)

    space = prefix_free_space(model, robot, joint_count=1, max_cell_size=CELL)

    (centers,) = space.centers
    assert centers[0] == -3.0 and centers[-1] == 3.0
    assert space.slack == pytest.approx(0.01 * 0.4)
    # Blocked around the wall only, symmetrically.
    assert space.blocked.tolist() == (np.abs(centers) < 0.25).tolist()


def test_slack_follows_from_the_link_lengths(build: Build) -> None:
    model, robot = build()

    one = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=1, max_cell_size=CELL)
    two = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=2, max_cell_size=CELL)

    # Half a cell of joint_1 moves the end of link_1 (0.4 m from the axis) ...
    assert one.slack == pytest.approx(0.01 * 0.4)
    # ... and the end of link_2 (0.7 m), which half a cell of joint_2 moves by 0.3 m more.
    assert two.slack == pytest.approx(0.01 * 0.7 + 0.01 * 0.3)


def test_coarse_grid_proves_less_but_never_something_wrong(build: Build) -> None:
    model, robot = build(WALL)

    # With cells of 0.3 rad the end of link_1 moves 6 cm within a cell, more than its
    # radius: no cell is in contact everywhere, and nothing can be proven.
    coarse = prefix_reachability(model, robot, LEFT, RIGHT, joint_count=1, max_cell_size=0.3)

    assert coarse.connected
    assert coarse.blocked_cells == 0
    assert coarse.slack > 0.05


def test_scene_that_the_planner_solves_is_never_called_unreachable(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    scenes = from_dict(
        SceneConfig,
        {
            "obstacle_count": {"min": 1, "max": 2},
            "obstacle": {
                "thickness": [{"min": 0.02, "max": 0.08}],
                "width": [{"min": 0.2, "max": 0.4}],
                "height": [{"min": 0.5, "max": 0.7}],
                "distance_from_base": [{"min": 0.55, "max": 0.85}],
                "azimuth": [{"min": -math.pi, "max": math.pi}],
                "yaw": [{"min": -0.5, "max": 0.5}],
            },
            "direct_path": "blocked",
            "reject_unreachable_goal": False,
            "max_tool_angle_from_obstacle": 2.0,
            "max_layout_attempts": 20,
            "max_start_goal_attempts": 500,
        },
    )
    collision = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
    generator = SceneGenerator(arm3, scenes, collision, fixtures_root)
    solved = blocked_cells = 0
    for seed in range(6):
        scene = generator.generate(seed)
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        robot = RobotModel.from_model(model, arm3)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        found = rrt_connect(
            CollisionChecker(model, robot, collision),
            robot,
            q_start,
            q_goal,
            RRTConnectConfig(max_extension=0.2, max_iterations=1000),
            seed=0,
            time_budget=math.inf,
        )
        if found.status is not PlanStatus.SUCCESS:
            continue
        solved += 1
        for joint_count, cell in ((1, 0.01), (2, 0.06)):
            result = prefix_reachability(
                model, robot, q_start, q_goal, joint_count=joint_count, max_cell_size=cell
            )
            assert result.connected, f"scene seed {seed}, {joint_count} joints"
            blocked_cells += result.blocked_cells
    # The test needs solved scenes whose obstacles block a part of the searched space.
    assert solved >= 5
    assert blocked_cells > 0


@pytest.mark.parametrize(
    ("joint_count", "max_cell_size", "message"),
    [
        (0, CELL, "joint_count must lie within 1 and 3"),
        (4, CELL, "joint_count must lie within 1 and 3"),
        (1, 0.0, "max_cell_size must be positive and finite"),
        (1, math.inf, "max_cell_size must be positive and finite"),
    ],
)
def test_parameters_out_of_range_are_rejected(
    build: Build, joint_count: int, max_cell_size: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        prefix_reachability(
            *build(), LEFT, RIGHT, joint_count=joint_count, max_cell_size=max_cell_size
        )
