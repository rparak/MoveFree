"""Tests of the collision checker on the analytic test arm.

Geometry of the arm at the zero configuration (see tests/fixtures/arm3/arm3.xml):
all links lie along the world x-axis at z = 0.5; link_1 spans x in [0, 0.4] with
radius 0.05, link_2 [0.4, 0.7] with radius 0.04, link_3 [0.7, 1.0] with radius
0.03. The expected distances below follow from these numbers by hand.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker, UnsupportedGeometryError
from movefree.config import CollisionConfig, RobotConfig, from_dict
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

ZERO = np.zeros(3)
CUTOFF = 1.0
DISTANCE_TOLERANCE = 1e-9

MakeChecker = Callable[..., CollisionChecker]


@pytest.fixture
def make_checker(arm3: RobotConfig, fixtures_root: Path) -> MakeChecker:
    """Builds a checker for the test arm among the given obstacles."""

    def _make(
        obstacles: Sequence[Obstacle] = (),
        *,
        safety_margin: float = 0.01,
        max_joint_step: float = 0.01,
        robot: RobotConfig = arm3,
    ) -> CollisionChecker:
        model = build_scene_model(robot, obstacles, fixtures_root)
        config = CollisionConfig(
            max_joint_step=max_joint_step, safety_margin=safety_margin, clearance_cutoff=CUTOFF
        )
        return CollisionChecker(model, RobotModel.from_model(model, robot), config)

    return _make


# A box beside link_2: its near face is the plane y = 0.15, in front of x in [0.5, 0.6].
BOX_BESIDE_LINK_2 = Obstacle(position=(0.55, 0.2, 0.5), size=(0.1, 0.1, 0.1), yaw=0.0)
# Distance from the axis of link_2 (y = 0) to that face, minus the radius of link_2.
CLEARANCE_BESIDE_LINK_2 = 0.15 - 0.04

# A plate in the plane y = 0 that crosses the path of link_3 when joint_1 turns.
PLATE_ACROSS_THE_SWEEP = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
SWEEP_FROM = np.array([-0.5, 0.0, 0.0])
SWEEP_TO = np.array([0.5, 0.0, 0.0])


def test_pairs_are_obstacles_floor_and_non_adjacent_links(make_checker: MakeChecker) -> None:
    # Three robot geoms: 3 floor pairs and the one non-adjacent self pair (link_1, link_3).
    assert make_checker().pair_count == 3 + 1
    # Every obstacle adds one pair per robot geom.
    assert make_checker([BOX_BESIDE_LINK_2, PLATE_ACROSS_THE_SWEEP]).pair_count == 3 + 1 + 2 * 3


def test_zero_configuration_in_an_empty_scene(make_checker: MakeChecker) -> None:
    check = make_checker().check_config(ZERO)

    # Closest pair: the facing ends of link_1 (x = 0.4) and link_3 (x = 0.7), minus both radii.
    assert check.min_distance == pytest.approx(0.3 - 0.05 - 0.03, abs=DISTANCE_TOLERANCE)
    assert check.closest_pair == ("link_1_geom", "link_3_geom")
    assert check.obstacle_clearance == CUTOFF
    assert check.in_limits
    assert check.free


def test_obstacle_clearance_matches_the_geometry(make_checker: MakeChecker) -> None:
    checker = make_checker([BOX_BESIDE_LINK_2])

    check = checker.check_config(ZERO)

    assert check.obstacle_clearance == pytest.approx(
        CLEARANCE_BESIDE_LINK_2, abs=DISTANCE_TOLERANCE
    )
    assert check.min_distance == pytest.approx(CLEARANCE_BESIDE_LINK_2, abs=DISTANCE_TOLERANCE)
    assert check.closest_pair == ("link_2_geom", "obstacle_0")
    assert checker.obstacle_clearance(ZERO) == check.obstacle_clearance
    assert check.free


def test_obstacle_yaw_turns_the_box(make_checker: MakeChecker) -> None:
    # Thickness 0.2 and width 0.1: turned by 90 deg, the box is 0.1 long in x and 0.2 in y.
    turned = Obstacle(position=(0.55, 0.3, 0.5), size=(0.2, 0.1, 0.1), yaw=math.pi / 2)
    straight = Obstacle(position=turned.position, size=turned.size, yaw=0.0)

    # Turned: near face at y = 0.2 beside link_2.
    assert make_checker([turned]).obstacle_clearance(ZERO) == pytest.approx(0.2 - 0.04, abs=1e-9)
    # Straight: near face at y = 0.25 over x in [0.45, 0.65]; the closest robot point is the
    # end of link_1 at x = 0.4, a corner distance away.
    assert make_checker([straight]).obstacle_clearance(ZERO) == pytest.approx(
        math.hypot(0.05, 0.25) - 0.05, abs=1e-9
    )


def test_obstacle_height_and_position_are_applied(make_checker: MakeChecker) -> None:
    # A box under link_3 whose top face is at z = 0.3: the gap is 0.5 - 0.3 - radius.
    below = Obstacle(position=(0.85, 0.0, 0.2), size=(0.1, 0.1, 0.2), yaw=0.0)

    assert make_checker([below]).obstacle_clearance(ZERO) == pytest.approx(
        0.2 - 0.03, abs=DISTANCE_TOLERANCE
    )


@pytest.mark.parametrize(
    ("safety_margin", "expected_free"),
    [
        (0.0, True),
        (CLEARANCE_BESIDE_LINK_2 - 1e-6, True),
        (CLEARANCE_BESIDE_LINK_2 + 1e-6, False),
        (0.2, False),
    ],
)
def test_safety_margin_decides_at_the_exact_distance(
    make_checker: MakeChecker, safety_margin: float, expected_free: bool
) -> None:
    checker = make_checker([BOX_BESIDE_LINK_2], safety_margin=safety_margin)

    assert checker.is_free(ZERO) is expected_free
    assert checker.check_config(ZERO).free is expected_free


def test_penetrating_obstacle_blocks_the_configuration(make_checker: MakeChecker) -> None:
    # A box centered on the axis of link_2.
    inside = Obstacle(position=(0.55, 0.0, 0.5), size=(0.1, 0.1, 0.1), yaw=0.0)
    checker = make_checker([inside], safety_margin=0.0)

    check = checker.check_config(ZERO)

    assert check.min_distance < 0.0
    assert check.obstacle_clearance < 0.0
    assert check.closest_pair == ("link_2_geom", "obstacle_0")
    assert not check.free
    assert not checker.is_free(ZERO)


# A wide, thin plate that link_2 passes straight through, with both ends of the link outside.
PLATE_AROUND_LINK_2 = Obstacle(position=(0.55, 0.0, 0.5), size=(0.02, 0.5, 0.5), yaw=0.0)


@pytest.mark.parametrize("safety_margin", [0.0, 0.01])
def test_link_through_a_wide_thin_plate_is_blocked(
    make_checker: MakeChecker, safety_margin: float
) -> None:
    # MuJoCo reports a positive distance for this pair; the checker must not.
    checker = make_checker([PLATE_AROUND_LINK_2], safety_margin=safety_margin)

    check = checker.check_config(ZERO)

    assert not checker.is_free(ZERO)
    assert not check.free
    # Reported as minus the radius of link_2.
    assert check.obstacle_clearance == pytest.approx(-0.04)
    assert check.min_distance == pytest.approx(-0.04)
    assert check.closest_pair == ("link_2_geom", "obstacle_0")
    assert checker.obstacle_clearance(ZERO) == pytest.approx(-0.04)


def test_link_beside_the_same_plate_is_measured_exactly(make_checker: MakeChecker) -> None:
    # Turned by 90 deg the arm lies along y, 0.54 in front of the near face of the plate.
    checker = make_checker([PLATE_AROUND_LINK_2])
    turned = np.array([math.pi / 2, 0.0, 0.0])

    # Nearest: the surface of link_1 (radius 0.05) at the base, 0.54 from the face at x = 0.54.
    assert checker.obstacle_clearance(turned) == pytest.approx(0.54 - 0.05, abs=DISTANCE_TOLERANCE)
    assert checker.is_free(turned)


def test_obstacle_clearance_agrees_with_independent_geometry(
    arm3: RobotConfig,
    fixtures_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    rng = np.random.default_rng(0)
    config = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=CUTOFF)
    pierced = separated = 0
    for _ in range(40):
        plates = [
            Obstacle(
                position=tuple(rng.uniform([-0.9, -0.9, 0.2], [0.9, 0.9, 0.8])),
                size=tuple(rng.uniform([0.01, 0.2, 0.2], [0.06, 0.7, 0.7])),
                yaw=float(rng.uniform(-math.pi, math.pi)),
            )
            for _ in range(2)
        ]
        model = build_scene_model(arm3, plates, fixtures_root)
        robot = RobotModel.from_model(model, arm3)
        checker = CollisionChecker(model, robot, config)
        for q in rng.uniform(robot.position_lower, robot.position_upper, size=(25, 3)):
            expected = capsule_obstacle_clearance(model, q)

            measured = checker.obstacle_clearance(q)

            # All links of the test arm are capsules, so the independent value is complete.
            assert measured == pytest.approx(min(expected, CUTOFF), abs=1e-7)
            if expected < config.safety_margin:
                assert not checker.is_free(q)
            pierced += expected <= -0.03
            separated += expected > 0.0
    assert pierced > 30
    assert separated > 300


def test_floor_blocks_an_arm_that_points_down(make_checker: MakeChecker) -> None:
    checker = make_checker(safety_margin=0.0)
    pointing_down = np.array([0.0, math.pi / 2, 0.0])

    check = checker.check_config(pointing_down)

    # link_2 and link_3 hang from z = 0.5: the tip of link_3 is 0.6 lower, at z = -0.1.
    assert check.min_distance == pytest.approx(-0.1 - 0.03, abs=DISTANCE_TOLERANCE)
    assert check.closest_pair == ("link_3_geom", "floor")
    assert not check.free
    assert not checker.is_free(pointing_down)


def test_floor_clearance_of_a_free_configuration(make_checker: MakeChecker) -> None:
    # link_2 hangs down to z = 0.2 and link_3 is level again at z = 0.2.
    check = make_checker().check_config(np.array([0.0, math.pi / 2, -math.pi / 2]))

    # Closest to the floor: the lower end of link_2, radius 0.04.
    assert check.min_distance == pytest.approx(0.2 - 0.04, abs=DISTANCE_TOLERANCE)
    assert check.closest_pair == ("link_2_geom", "floor")
    assert check.free


def test_mount_bodies_are_not_checked_against_the_floor(
    make_checker: MakeChecker, arm3_data: Callable[[], dict]
) -> None:
    data = arm3_data()
    data["mount_bodies"] = ["link_2", "link_3"]
    checker = make_checker(robot=from_dict(RobotConfig, data), safety_margin=0.0)

    # Only link_1 is checked against the floor, and it stays at z = 0.5.
    assert checker.pair_count == 1 + 1
    assert checker.is_free(np.array([0.0, math.pi / 2, 0.0]))


def test_self_collision_of_non_adjacent_links(make_checker: MakeChecker) -> None:
    checker = make_checker(safety_margin=0.0)
    # link_3 folded back over link_2 by 2.8 rad. It starts 0.3 beyond the end of link_1 and
    # runs back past it, so the end of link_1 is 0.3 * sin 2.8 away from the axis of link_3.
    nearly_folded = np.array([0.0, 0.0, 2.8])
    expected = 0.3 * math.sin(2.8) - 0.05 - 0.03
    # Folded by 3.0 rad that distance, 0.3 * sin 3.0 = 0.042, is less than the two radii.
    folded = np.array([0.0, 0.0, 3.0])

    assert checker.check_config(nearly_folded).min_distance == pytest.approx(expected, abs=1e-9)
    assert checker.is_free(nearly_folded)
    check = checker.check_config(folded)
    assert check.min_distance < 0.0
    assert check.closest_pair == ("link_1_geom", "link_3_geom")
    assert not checker.is_free(folded)


def test_clearances_tell_the_obstacle_the_floor_and_the_robot_itself_apart(
    make_checker: MakeChecker,
) -> None:
    measured = make_checker([BOX_BESIDE_LINK_2]).clearances(ZERO)

    assert measured.in_limits
    assert measured.obstacles == pytest.approx(CLEARANCE_BESIDE_LINK_2, abs=DISTANCE_TOLERANCE)
    # All links are level at z = 0.5; the thickest, link_1 with radius 0.05, is lowest.
    assert measured.floor == pytest.approx(0.5 - 0.05, abs=DISTANCE_TOLERANCE)
    # link_1 ends at x = 0.4 and link_3 starts at x = 0.7: 0.3 apart, minus both radii.
    assert measured.robot == pytest.approx(0.3 - 0.05 - 0.03, abs=DISTANCE_TOLERANCE)
    assert not measured.link_through_obstacle
    # Without an obstacle the distance to the obstacles is the cutoff.
    assert make_checker().clearances(ZERO).obstacles == CUTOFF


def test_clearance_of_a_kind_without_pairs_is_the_cutoff(
    make_checker: MakeChecker, arm3_data: Callable[[], dict]
) -> None:
    data = arm3_data()
    # Every link is a mount body: nothing is checked against the floor.
    data["mount_bodies"] = ["link_1", "link_2", "link_3"]
    checker = make_checker(robot=from_dict(RobotConfig, data), safety_margin=0.0)

    measured = checker.clearances(np.array([0.0, math.pi / 2, 0.0]))

    # The arm points down through the floor, and the floor is not measured.
    assert measured.floor == CUTOFF
    assert measured.obstacles == CUTOFF
    assert measured.robot < CUTOFF
    assert checker.is_free(np.array([0.0, math.pi / 2, 0.0]))


def test_clearances_name_what_blocks_a_configuration(make_checker: MakeChecker) -> None:
    margin = 0.0
    # The arm points down through the floor; no obstacle, the links are apart.
    down = make_checker(safety_margin=margin).clearances(np.array([0.0, math.pi / 2, 0.0]))
    assert down.floor == pytest.approx(-0.1 - 0.03, abs=DISTANCE_TOLERANCE)
    assert down.robot >= margin
    assert down.obstacles == CUTOFF
    # link_3 folded back onto link_1: the robot itself, far above the floor.
    folded = make_checker(safety_margin=margin).clearances(np.array([0.0, 0.0, 3.0]))
    assert folded.robot < margin <= folded.floor
    # A box beside link_2 that the turned arm enters: the obstacle only.
    box = Obstacle(position=(0.55, 0.0, 0.5), size=(0.1, 0.1, 0.1), yaw=0.0)
    inside = make_checker([box], safety_margin=margin).clearances(ZERO)
    assert inside.obstacles < margin <= min(inside.floor, inside.robot)
    # Outside the limit of joint_1, 3 rad, and touching nothing.
    outside = make_checker(safety_margin=margin).clearances(np.array([3.1, 0.0, 0.0]))
    assert not outside.in_limits
    assert min(outside.obstacles, outside.floor, outside.robot) >= margin


def test_clearances_say_when_a_link_passes_through_an_obstacle(make_checker: MakeChecker) -> None:
    through = make_checker([PLATE_AROUND_LINK_2]).clearances(ZERO)
    beside = make_checker([BOX_BESIDE_LINK_2]).clearances(ZERO)

    assert through.link_through_obstacle
    # Minus the radius of link_2, the lower bound that the checker reports for the depth.
    assert through.obstacles == pytest.approx(-0.04, abs=DISTANCE_TOLERANCE)
    assert not beside.link_through_obstacle


@pytest.mark.parametrize("safety_margin", [0.0, 0.01, 0.05])
def test_clearances_agree_with_the_verdict_of_the_checker(
    make_checker: MakeChecker, safety_margin: float
) -> None:
    obstacles = [BOX_BESIDE_LINK_2, PLATE_ACROSS_THE_SWEEP]
    checker = make_checker(obstacles, safety_margin=safety_margin)
    rng = np.random.default_rng(7)
    # Beyond the joint limits as well, so that every reason occurs.
    configurations = rng.uniform(-3.3, 3.3, size=(400, 3))
    verdicts = set()

    for q in configurations:
        measured = checker.clearances(q)
        check = checker.check_config(q)
        smallest = min(measured.obstacles, measured.floor, measured.robot)

        assert smallest == pytest.approx(check.min_distance, abs=DISTANCE_TOLERANCE)
        assert measured.obstacles == check.obstacle_clearance == checker.obstacle_clearance(q)
        assert measured.in_limits == check.in_limits
        free = measured.in_limits and smallest >= safety_margin
        assert free == check.free == checker.is_free(q)
        verdicts.add((measured.in_limits, measured.obstacles >= safety_margin, free))
    # Free and blocked configurations, inside and outside the limits, with and without
    # the obstacles in the way.
    assert len(verdicts) >= 4


def test_adjacent_links_are_not_checked_against_each_other(make_checker: MakeChecker) -> None:
    # link_2 and link_3 always overlap at their shared joint, and so do link_1 and link_2.
    assert make_checker(safety_margin=0.0).is_free(ZERO)


def test_configuration_outside_the_joint_limits_is_not_free(make_checker: MakeChecker) -> None:
    checker = make_checker()
    beyond_limit = np.array([3.0 + 1e-6, 0.0, 0.0])

    check = checker.check_config(beyond_limit)

    assert not checker.is_free(beyond_limit)
    assert not check.in_limits
    assert not check.free
    assert check.min_distance > checker.config.safety_margin


@pytest.mark.parametrize("q", [[0.0, 0.0], [0.0, float("nan"), 0.0]])
def test_malformed_configuration_raises(make_checker: MakeChecker, q: list[float]) -> None:
    checker = make_checker()

    with pytest.raises(ValueError, match="configuration"):
        checker.is_free(np.array(q))
    with pytest.raises(ValueError, match="configuration"):
        checker.check_config(np.array(q))


def test_segment_is_sampled_within_the_joint_step(make_checker: MakeChecker) -> None:
    checker = make_checker(max_joint_step=0.03)
    q_from = np.array([0.0, 0.2, -0.1])
    q_to = np.array([0.1, 0.2, -0.05])

    configurations = checker.segment_configurations(q_from, q_to)

    # The largest change is 0.1 rad: four steps of 0.025 rad, five configurations.
    assert configurations.shape == (5, 3)
    assert configurations[0].tolist() == q_from.tolist()
    assert configurations[-1].tolist() == q_to.tolist()
    assert np.max(np.abs(np.diff(configurations, axis=0))) <= 0.03 + 1e-12
    assert np.allclose(np.diff(configurations, axis=0), (q_to - q_from) / 4)


def test_segment_whose_length_is_a_multiple_of_the_step(make_checker: MakeChecker) -> None:
    checker = make_checker(max_joint_step=0.25)

    assert len(checker.segment_configurations(ZERO, np.array([0.5, 0.0, 0.0]))) == 3


def test_segment_of_zero_length_checks_its_configuration(make_checker: MakeChecker) -> None:
    checker = make_checker()

    assert len(checker.segment_configurations(ZERO, ZERO)) == 2
    assert checker.is_segment_free(ZERO, ZERO)
    assert not checker.is_segment_free(np.array([0.0, math.pi / 2, 0.0]), np.array([0.0, 1.57, 0]))


def test_path_is_sampled_segment_by_segment_without_repeating_waypoints(
    make_checker: MakeChecker,
) -> None:
    checker = make_checker(max_joint_step=0.1)
    waypoints = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.25, -0.1, 0.05], [0.25, -0.1, 0.05]]
    )

    configurations = checker.path_configurations(waypoints)

    # Three steps for 0.25 rad, one for 0.1 rad and one for the repeated waypoint.
    assert configurations.shape == (1 + 3 + 1 + 1, 3)
    assert configurations[[0, 3, 4, 5]].tolist() == waypoints.tolist()
    assert configurations[:4, 0] == pytest.approx([0.0, 0.25 / 3, 0.5 / 3, 0.25])
    assert np.max(np.abs(np.diff(configurations, axis=0))) <= 0.1 + 1e-12


def test_path_of_one_segment_is_sampled_like_the_segment(make_checker: MakeChecker) -> None:
    checker = make_checker()

    configurations = checker.path_configurations(np.array([SWEEP_FROM, SWEEP_TO]))

    assert np.array_equal(configurations, checker.segment_configurations(SWEEP_FROM, SWEEP_TO))


@pytest.mark.parametrize(
    "waypoints", [np.zeros((1, 3)), np.zeros(3), np.zeros((2, 2)), np.zeros((2, 2, 3))]
)
def test_malformed_path_is_rejected(make_checker: MakeChecker, waypoints: np.ndarray) -> None:
    with pytest.raises(ValueError, match="expected a (path|configuration) of shape"):
        make_checker().path_configurations(waypoints)


def test_segment_through_a_thin_plate_is_blocked(make_checker: MakeChecker) -> None:
    checker = make_checker([PLATE_ACROSS_THE_SWEEP])

    assert checker.is_free(SWEEP_FROM)
    assert checker.is_free(SWEEP_TO)
    assert not checker.is_segment_free(SWEEP_FROM, SWEEP_TO)
    assert not checker.is_segment_free(SWEEP_TO, SWEEP_FROM)


def test_blocked_at_is_the_first_blocked_sample(make_checker: MakeChecker) -> None:
    checker = make_checker([PLATE_ACROSS_THE_SWEEP])

    check = checker.check_segment(SWEEP_FROM, SWEEP_TO)

    configurations = checker.segment_configurations(SWEEP_FROM, SWEEP_TO)
    free = [checker.is_free(q) for q in configurations]
    assert check.checked == len(configurations) == 101
    assert not check.free
    assert check.blocked_at == pytest.approx(free.index(False) / 100)
    # The end of link_2 (radius 0.04) is 0.7 from the axis, level with the near edge of the
    # plate. It comes within the margin of the plate (half thickness 0.005, margin 0.01) at
    # asin(0.055 / 0.7) = 0.079 rad before the middle, between the samples 0.42 and 0.43.
    assert check.blocked_at == pytest.approx(0.43)
    assert check.obstacle_clearance == min(checker.obstacle_clearance(q) for q in configurations)
    assert check.obstacle_clearance < 0.0


def test_segment_blocked_only_at_its_last_sample(make_checker: MakeChecker) -> None:
    checker = make_checker()
    inside = np.array([2.995, 0.0, 0.0])
    beyond_limit = np.array([3.0 + 1e-9, 0.0, 0.0])

    # One step, two samples: only the end beyond the joint limit is blocked.
    assert len(checker.segment_configurations(inside, beyond_limit)) == 2
    assert not checker.is_segment_free(inside, beyond_limit)
    assert checker.check_segment(inside, beyond_limit).blocked_at == 1.0
    assert not checker.is_segment_free(beyond_limit, inside)
    assert checker.check_segment(beyond_limit, inside).blocked_at == 0.0


def test_segment_that_ends_at_the_first_blocked_configuration(make_checker: MakeChecker) -> None:
    checker = make_checker([PLATE_ACROSS_THE_SWEEP])
    configurations = checker.segment_configurations(SWEEP_FROM, SWEEP_TO)
    free = [checker.is_free(q) for q in configurations]
    first_blocked = configurations[free.index(False)]
    last_free = configurations[free.index(False) - 1]

    assert checker.is_segment_free(SWEEP_FROM, last_free)
    assert not checker.is_segment_free(SWEEP_FROM, first_blocked)
    assert checker.check_segment(SWEEP_FROM, first_blocked).blocked_at == 1.0
    assert not checker.is_segment_free(first_blocked, SWEEP_FROM)
    assert checker.check_segment(first_blocked, SWEEP_FROM).blocked_at == 0.0


def test_coarse_step_misses_the_thin_plate(make_checker: MakeChecker) -> None:
    # The reason for the dense step: with one step only the two free ends are checked.
    coarse = make_checker([PLATE_ACROSS_THE_SWEEP], max_joint_step=1.0)

    check = coarse.check_segment(SWEEP_FROM, SWEEP_TO)

    assert check.checked == 2
    assert check.free
    assert check.blocked_at is None


def test_free_segment_reports_its_smallest_clearance(make_checker: MakeChecker) -> None:
    checker = make_checker([BOX_BESIDE_LINK_2])
    # Turning away from the box: the clearance is smallest at the start.
    q_to = np.array([-0.4, 0.0, 0.0])

    check = checker.check_segment(ZERO, q_to)

    assert check.free
    assert check.blocked_at is None
    assert checker.is_segment_free(ZERO, q_to)
    assert check.obstacle_clearance == pytest.approx(CLEARANCE_BESIDE_LINK_2, abs=1e-9)


def test_segment_that_leaves_the_joint_limits_is_blocked(make_checker: MakeChecker) -> None:
    checker = make_checker()

    check = checker.check_segment(np.array([2.9, 0.0, 0.0]), np.array([3.1, 0.0, 0.0]))

    assert not check.free
    assert check.blocked_at == pytest.approx(0.55, abs=0.05)


def test_checker_leaves_simulation_data_and_model_untouched(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    model = build_scene_model(arm3, [BOX_BESIDE_LINK_2], fixtures_root)
    simulation = mujoco.MjData(model)
    simulation.qpos[:] = [0.3, -0.2, 0.1]
    mujoco.mj_forward(model, simulation)
    qpos_before = simulation.qpos.copy()
    geom_positions_before = simulation.geom_xpos.copy()
    model_before = (model.geom_pos.copy(), model.geom_size.copy(), model.qpos0.copy())
    config = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=CUTOFF)
    checker = CollisionChecker(model, RobotModel.from_model(model, arm3), config)

    checker.check_segment(SWEEP_FROM, SWEEP_TO)
    checker.check_config(ZERO)

    assert np.array_equal(simulation.qpos, qpos_before)
    assert np.array_equal(simulation.geom_xpos, geom_positions_before)
    assert np.array_equal(model.geom_pos, model_before[0])
    assert np.array_equal(model.geom_size, model_before[1])
    assert np.array_equal(model.qpos0, model_before[2])


def test_visual_geoms_are_ignored(arm3: RobotConfig) -> None:
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <compiler angle="radian" autolimits="true"/>
          <worldbody>
            <geom name="backdrop" type="box" size="2 2 2" contype="0" conaffinity="0"/>
            <body name="base">
              <body name="link_1" pos="0 0 0.5">
                <joint name="joint_1" axis="0 0 1" range="-3 3"/>
                <geom name="shell" type="sphere" size="0.6" contype="0" conaffinity="0"/>
                <geom name="link_1_geom" type="capsule" fromto="0 0 0 0.4 0 0" size="0.05"/>
                <site name="tcp" pos="0.4 0 0"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = {
        "name": "arm1",
        "mjcf_path": "arm1.xml",
        "model_source": {"repository": "movefree/tests", "commit": "0" * 40, "directory": "arm1"},
        "base_body": "base",
        "mount_bodies": [],
        "collision": {"cylinders_as_capsules": False},
        "reachability": {"joint_count": 1, "max_cell_size": 0.02},
        "end_effector_site": "tcp",
        "joints": [
            {
                "name": "joint_1",
                "position_min": -3.0,
                "position_max": 3.0,
                "velocity_max": 2.0,
                "acceleration_max": 4.0,
                "start_goal_min": -3.0,
                "start_goal_max": 3.0,
            }
        ],
    }
    robot = RobotModel.from_model(model, from_dict(RobotConfig, data))
    config = CollisionConfig(max_joint_step=0.01, safety_margin=0.0, clearance_cutoff=CUTOFF)

    checker = CollisionChecker(model, robot, config)

    # Neither the backdrop that contains the arm nor the shell around it is a collision geom.
    assert checker.pair_count == 0
    assert checker.is_free(np.zeros(1))
    assert checker.check_config(np.zeros(1)).closest_pair is None


ONE_LINK_ROBOT = {
    "name": "one_link",
    "mjcf_path": "one_link.xml",
    "model_source": {"repository": "movefree/tests", "commit": "0" * 40, "directory": "arm"},
    "base_body": "base",
    "mount_bodies": [],
    "collision": {"cylinders_as_capsules": False},
    "reachability": {"joint_count": 1, "max_cell_size": 0.02},
    "end_effector_site": "tcp",
    "joints": [
        {
            "name": "joint_1",
            "position_min": -3.0,
            "position_max": 3.0,
            "velocity_max": 2.0,
            "acceleration_max": 4.0,
            "start_goal_min": -3.0,
            "start_goal_max": 3.0,
        }
    ],
}


def one_link_model(link_geom: str, world_geom: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        f"""
        <mujoco>
          <compiler angle="radian" autolimits="true"/>
          <worldbody>
            {world_geom}
            <body name="base">
              <body name="link_1" pos="0 0 0.5">
                <joint name="joint_1" axis="0 0 1" range="-3 3"/>
                {link_geom}
                <site name="tcp" pos="0.4 0 0"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )


CAPSULE_LINK = '<geom name="link" type="capsule" fromto="0 0 0 0.4 0 0" size="0.05"/>'
BOX_OBSTACLE = '<geom name="block" type="box" size="0.1 0.1 0.1" pos="1 0 0.5"/>'


@pytest.mark.parametrize(
    ("link_geom", "world_geom", "message"),
    [
        (
            '<geom name="link" type="cylinder" size="0.05 0.2"/>',
            BOX_OBSTACLE,
            "robot geom 'link' is mjGEOM_CYLINDER, but only a capsule is verified",
        ),
        (
            '<geom name="link" type="sphere" size="0.05"/>',
            BOX_OBSTACLE,
            "robot geom 'link' is mjGEOM_SPHERE, but only a capsule is verified",
        ),
        (
            CAPSULE_LINK,
            '<geom name="ball" type="sphere" size="0.1" pos="1 0 0.5"/>',
            "obstacle 'ball' is mjGEOM_SPHERE, but only a box is verified",
        ),
        (
            CAPSULE_LINK,
            '<geom name="post" type="cylinder" size="0.1 0.3" pos="1 0 0.5"/>',
            "obstacle 'post' is mjGEOM_CYLINDER, but only a box is verified",
        ),
    ],
)
def test_shapes_without_verified_distances_are_refused(
    link_geom: str, world_geom: str, message: str
) -> None:
    model = one_link_model(link_geom, world_geom)
    robot = RobotModel.from_model(model, from_dict(RobotConfig, ONE_LINK_ROBOT))
    config = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=CUTOFF)

    with pytest.raises(UnsupportedGeometryError, match=message):
        CollisionChecker(model, robot, config)


def test_only_a_refused_robot_cylinder_points_to_the_capsule_setting() -> None:
    robot = from_dict(RobotConfig, ONE_LINK_ROBOT)
    config = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=CUTOFF)
    hint = "set collision.cylinders_as_capsules in the robot config"
    messages = []
    for link_geom, world_geom in (
        ('<geom name="link" type="cylinder" size="0.05 0.2"/>', BOX_OBSTACLE),
        ('<geom name="link" type="sphere" size="0.05"/>', BOX_OBSTACLE),
        (CAPSULE_LINK, '<geom name="post" type="cylinder" size="0.1 0.3" pos="1 0 0.5"/>'),
    ):
        model = one_link_model(link_geom, world_geom)
        with pytest.raises(UnsupportedGeometryError) as error:
            CollisionChecker(model, RobotModel.from_model(model, robot), config)
        messages.append(str(error.value))

    assert [hint in message for message in messages] == [True, False, False]


def test_capsule_robot_with_box_obstacles_and_floor_is_accepted() -> None:
    model = one_link_model(
        CAPSULE_LINK, BOX_OBSTACLE + '<geom name="floor" type="plane" size="0 0 1"/>'
    )
    robot = RobotModel.from_model(model, from_dict(RobotConfig, ONE_LINK_ROBOT))
    config = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=CUTOFF)

    # One obstacle pair and one floor pair.
    assert CollisionChecker(model, robot, config).pair_count == 2


def upright_box_distance(
    first: Obstacle,
    second: Obstacle,
    segment_distance: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float],
) -> float | None:
    """Distance between two boxes that are turned about the vertical axis only.

    Independent of MuJoCo: the vertical gap and the distance between the two footprint
    rectangles. Returns ``None`` if the boxes overlap.
    """

    def corners(obstacle: Obstacle) -> list[np.ndarray]:
        along = (
            np.array([math.cos(obstacle.yaw), math.sin(obstacle.yaw), 0.0]) * obstacle.size[0] / 2
        )
        across = (
            np.array([-math.sin(obstacle.yaw), math.cos(obstacle.yaw), 0.0]) * obstacle.size[1] / 2
        )
        center = np.array([obstacle.position[0], obstacle.position[1], 0.0])
        return [center + a * along + b * across for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]

    def footprints_overlap(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
        # Separating axis test with the edge normals of both rectangles.
        for rectangle in (a, b):
            for index in range(2):
                edge = rectangle[index + 1] - rectangle[index]
                normal = np.array([-edge[1], edge[0], 0.0])
                span_a = [float(corner @ normal) for corner in a]
                span_b = [float(corner @ normal) for corner in b]
                if max(span_a) < min(span_b) or max(span_b) < min(span_a):
                    return False
        return True

    first_corners, second_corners = corners(first), corners(second)
    vertical_gap = max(
        0.0, abs(first.position[2] - second.position[2]) - (first.size[2] + second.size[2]) / 2
    )
    if footprints_overlap(first_corners, second_corners):
        horizontal_gap = 0.0
    else:
        horizontal_gap = min(
            segment_distance(
                first_corners[i],
                first_corners[(i + 1) % 4],
                second_corners[j],
                second_corners[(j + 1) % 4],
            )
            for i in range(4)
            for j in range(4)
        )
    if horizontal_gap == 0.0 and vertical_gap == 0.0:
        return None
    return math.hypot(horizontal_gap, vertical_gap)
