"""Tests of the random scene generator on the analytic test arm."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker, prefix_reachability
from movefree.config import (
    CollisionConfig,
    Interval,
    RobotConfig,
    RRTConnectConfig,
    SceneConfig,
    from_dict,
)
from movefree.planning import PlanStatus, rrt_connect
from movefree.robots import RobotModel
from movefree.scenes import (
    Obstacle,
    Scene,
    SceneGenerationError,
    SceneGenerator,
    build_scene_model,
    canonical_yaw,
    sort_obstacles,
)
from movefree.scenes import generator as generator_module
from movefree.scenes.encoding import horizontal_distance, wrap_angle
from movefree.scenes.generator import sample_from_intervals

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
SEEDS = range(25)

SCENE_DATA = {
    "obstacle_count": {"min": 1, "max": 3},
    "obstacle": {
        "thickness": [{"min": 0.02, "max": 0.08}],
        "width": [{"min": 0.2, "max": 0.4}],
        "height": [{"min": 0.5, "max": 0.7}],
        "distance_from_base": [{"min": 0.55, "max": 0.65}, {"min": 0.75, "max": 0.85}],
        "azimuth": [{"min": -math.pi, "max": math.pi}],
        "yaw": [{"min": -0.5, "max": -0.2}, {"min": 0.2, "max": 0.5}],
    },
    "direct_path": "blocked",
    "reject_unreachable_goal": False,
    "max_tool_angle_from_obstacle": 2.0,
    "max_layout_attempts": 20,
    "max_start_goal_attempts": 500,
}

MakeGenerator = Callable[..., SceneGenerator]


def scene_config(**changes: object) -> SceneConfig:
    return from_dict(SceneConfig, copy.deepcopy(SCENE_DATA) | changes)


@pytest.fixture
def make_generator(arm3: RobotConfig, fixtures_root: Path) -> MakeGenerator:
    def _make(**changes: object) -> SceneGenerator:
        return SceneGenerator(arm3, scene_config(**changes), COLLISION, fixtures_root)

    return _make


@pytest.fixture(scope="module")
def scenes(arm3: RobotConfig, fixtures_root: Path) -> list[Scene]:
    generator = SceneGenerator(arm3, scene_config(), COLLISION, fixtures_root)
    return [generator.generate(seed) for seed in SEEDS]


def fresh_checker(arm3: RobotConfig, fixtures_root: Path, scene: Scene) -> CollisionChecker:
    model = build_scene_model(arm3, scene.obstacles, fixtures_root)
    return CollisionChecker(model, RobotModel.from_model(model, arm3), COLLISION)


def in_any(value: float, intervals: tuple[Interval, ...]) -> bool:
    return any(interval.min - 1e-9 <= value <= interval.max + 1e-9 for interval in intervals)


def test_same_seed_gives_the_same_scene(make_generator: MakeGenerator) -> None:
    assert make_generator().generate(3) == make_generator().generate(3)


def test_scene_does_not_depend_on_earlier_calls(make_generator: MakeGenerator) -> None:
    generator = make_generator()
    first = generator.generate(5)
    generator.generate(6)

    assert generator.generate(5) == first


def test_different_seeds_give_different_scenes(scenes: list[Scene]) -> None:
    assert len({scene.q_start for scene in scenes}) == len(scenes)
    assert [scene.seed for scene in scenes] == list(SEEDS)


def test_obstacle_count_covers_the_configured_range(scenes: list[Scene]) -> None:
    assert {len(scene.obstacles) for scene in scenes} == {1, 2, 3}


def test_obstacle_count_is_uniform_although_crowded_layouts_are_rejected_more_often(
    make_generator: MakeGenerator,
) -> None:
    # Wide obstacles close to the base overlap often, so most layouts of three are rejected.
    crowded = copy.deepcopy(SCENE_DATA["obstacle"])
    crowded["width"] = [{"min": 0.5, "max": 0.6}]
    crowded["distance_from_base"] = [{"min": 0.55, "max": 0.6}]
    generator = make_generator(obstacle=crowded, direct_path="any", max_layout_attempts=200)
    seeds = range(240)

    counts = np.bincount([len(generator.generate(seed).obstacles) for seed in seeds], minlength=4)

    # The count is drawn once per scene, uniformly: 80 of each are expected. Drawing it anew
    # for every layout would leave about 30 scenes with three obstacles.
    assert counts[0] == 0
    assert all(60 <= count <= 100 for count in counts[1:])


def test_obstacles_lie_within_the_configured_ranges(
    scenes: list[Scene], make_generator: MakeGenerator
) -> None:
    ranges = scene_config().obstacle
    base = make_generator().base_position
    for scene in scenes:
        for obstacle in scene.obstacles:
            thickness, width, height = obstacle.size
            assert in_any(thickness, ranges.thickness)
            assert in_any(width, ranges.width)
            assert in_any(height, ranges.height)
            assert in_any(horizontal_distance(obstacle, base), ranges.distance_from_base)
            azimuth = math.atan2(obstacle.position[1], obstacle.position[0])
            assert in_any(wrap_angle(obstacle.yaw - azimuth), ranges.yaw)


def test_obstacles_stand_on_the_floor(scenes: list[Scene]) -> None:
    for scene in scenes:
        for obstacle in scene.obstacles:
            assert obstacle.position[2] == pytest.approx(obstacle.size[2] / 2.0)


def test_obstacles_are_stored_sorted_and_with_canonical_yaw(
    scenes: list[Scene], make_generator: MakeGenerator
) -> None:
    base = make_generator().base_position
    for scene in scenes:
        assert scene.obstacles == sort_obstacles(scene.obstacles, base)
        for obstacle in scene.obstacles:
            assert obstacle.yaw == pytest.approx(canonical_yaw(obstacle, base))


def test_obstacles_do_not_overlap(
    scenes: list[Scene], arm3: RobotConfig, fixtures_root: Path
) -> None:
    for scene in scenes:
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        geoms = [model.geom(f"obstacle_{index}").id for index in range(len(scene.obstacles))]
        for index, first in enumerate(geoms):
            for second in geoms[index + 1 :]:
                assert mujoco.mj_geomDistance(model, data, first, second, 1.0, None) >= 0.01


def test_start_and_goal_are_free_and_within_the_sampling_ranges(
    scenes: list[Scene], arm3: RobotConfig, fixtures_root: Path
) -> None:
    lower = np.array([joint.start_goal_min for joint in arm3.joints])
    upper = np.array([joint.start_goal_max for joint in arm3.joints])
    for scene in scenes:
        checker = fresh_checker(arm3, fixtures_root, scene)
        for q in (np.array(scene.q_start), np.array(scene.q_goal)):
            assert np.all(q >= lower) and np.all(q <= upper)
            assert checker.is_free(q)


def test_start_and_goal_clear_the_obstacles_by_independent_geometry(
    scenes: list[Scene],
    arm3: RobotConfig,
    fixtures_root: Path,
    capsule_obstacle_clearance: Callable[[mujoco.MjModel, np.ndarray], float],
) -> None:
    # Not through CollisionChecker: no link may pass through or come near an obstacle.
    for scene in scenes:
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        for q in (np.array(scene.q_start), np.array(scene.q_goal)):
            assert capsule_obstacle_clearance(model, q) >= COLLISION.safety_margin - 1e-9


def test_generated_yaw_is_canonical_when_the_configured_yaw_points_at_the_base(
    make_generator: MakeGenerator,
) -> None:
    # A yaw of 2.0 to 2.5 rad relative to facing the base turns the thickness axis toward
    # the base; the stored yaw is the equivalent one that points away from it.
    reversed_yaw = copy.deepcopy(SCENE_DATA["obstacle"])
    reversed_yaw["yaw"] = [{"min": 2.0, "max": 2.5}]
    generator = make_generator(obstacle=reversed_yaw, direct_path="any")

    for seed in range(10):
        for obstacle in generator.generate(seed).obstacles:
            azimuth = math.atan2(obstacle.position[1], obstacle.position[0])
            relative = wrap_angle(obstacle.yaw - azimuth)
            assert -math.pi / 2 < relative <= math.pi / 2
            assert 2.0 - 1e-9 <= wrap_angle(relative + math.pi) <= 2.5 + 1e-9


@pytest.mark.parametrize("seed", [None, -1, 1.5, "3", True])
def test_seed_must_be_a_non_negative_integer(make_generator: MakeGenerator, seed: object) -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        make_generator().generate(seed)


def test_numpy_integer_seed_is_accepted(make_generator: MakeGenerator) -> None:
    generator = make_generator()

    assert generator.generate(np.int64(4)) == generator.generate(4)


def test_tool_positions_lie_on_opposite_sides_of_the_nearest_obstacle(
    scenes: list[Scene], arm3: RobotConfig, fixtures_root: Path
) -> None:
    for scene in scenes:
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        data = mujoco.MjData(model)
        nearest = scene.obstacles[0]
        obstacle_azimuth = math.atan2(nearest.position[1], nearest.position[0])
        sides = []
        for q in (scene.q_start, scene.q_goal):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            tcp = data.site("tcp").xpos
            sides.append(wrap_angle(math.atan2(tcp[1], tcp[0]) - obstacle_azimuth))
        assert sides[0] * sides[1] < 0.0


def test_tool_positions_stay_within_the_configured_angle_of_the_obstacle(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    window = 0.6
    generator = make_generator(max_tool_angle_from_obstacle=window)

    for seed in range(15):
        scene = generator.generate(seed)
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        data = mujoco.MjData(model)
        nearest = scene.obstacles[0]
        obstacle_azimuth = math.atan2(nearest.position[1], nearest.position[0])
        for q in (scene.q_start, scene.q_goal):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            tcp = data.site("tcp").xpos
            assert abs(wrap_angle(math.atan2(tcp[1], tcp[0]) - obstacle_azimuth)) <= window


def test_tool_angle_of_half_a_turn_does_not_restrict_the_direction(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    generator = make_generator(max_tool_angle_from_obstacle=math.pi, direct_path="any")
    largest = 0.0
    for seed in range(40):
        scene = generator.generate(seed)
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        data = mujoco.MjData(model)
        nearest = scene.obstacles[0]
        obstacle_azimuth = math.atan2(nearest.position[1], nearest.position[0])
        for q in (scene.q_start, scene.q_goal):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            tcp = data.site("tcp").xpos
            angle = abs(wrap_angle(math.atan2(tcp[1], tcp[0]) - obstacle_azimuth))
            largest = max(largest, angle)

    # Without the restriction some tool positions lie behind the base, seen from the obstacle.
    assert largest > 2.5


def test_direct_path_is_blocked_by_an_obstacle(
    scenes: list[Scene], arm3: RobotConfig, fixtures_root: Path
) -> None:
    for scene in scenes:
        checker = fresh_checker(arm3, fixtures_root, scene)

        check = checker.check_segment(np.array(scene.q_start), np.array(scene.q_goal))

        assert not check.free
        assert check.obstacle_clearance < COLLISION.safety_margin


def test_free_filter_keeps_only_scenes_with_a_free_direct_path(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    generator = make_generator(direct_path="free")
    for seed in range(8):
        scene = generator.generate(seed)
        checker = fresh_checker(arm3, fixtures_root, scene)
        assert checker.is_segment_free(np.array(scene.q_start), np.array(scene.q_goal))


def test_any_filter_keeps_both_kinds_of_scenes(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    generator = make_generator(direct_path="any")
    outcomes = set()
    for seed in range(30):
        scene = generator.generate(seed)
        checker = fresh_checker(arm3, fixtures_root, scene)
        outcomes.add(checker.is_segment_free(np.array(scene.q_start), np.array(scene.q_goal)))

    assert outcomes == {True, False}


def test_generation_fails_loudly_when_no_scene_is_possible(make_generator: MakeGenerator) -> None:
    # Obstacles 3 m away can never block the arm, whose reach is 1 m.
    unreachable = copy.deepcopy(SCENE_DATA["obstacle"])
    unreachable["distance_from_base"] = [{"min": 3.0, "max": 3.1}]
    generator = make_generator(
        obstacle=unreachable, max_layout_attempts=2, max_start_goal_attempts=20
    )

    with pytest.raises(SceneGenerationError, match="seed 0: no valid scene within 2 layouts"):
        generator.generate(0)


def test_obstacle_that_touches_the_mount_is_never_generated(
    arm3_data: Callable[[], dict], fixtures_root: Path
) -> None:
    # Tall obstacles 0.2 m from the base in the +x direction always overlap link_1 at the
    # reference configuration, where it spans x in [0, 0.4] at z = 0.5.
    on_link_1 = copy.deepcopy(SCENE_DATA["obstacle"])
    on_link_1["distance_from_base"] = [{"min": 0.2, "max": 0.2}]
    on_link_1["azimuth"] = [{"min": 0.0, "max": 0.0}]
    config = scene_config(
        obstacle=on_link_1,
        obstacle_count={"min": 1, "max": 1},
        direct_path="any",
        max_layout_attempts=3,
    )
    with_mount = arm3_data()
    with_mount["mount_bodies"] = ["link_1"]

    # While link_1 is an ordinary link it can turn away, so scenes exist.
    plain = SceneGenerator(from_dict(RobotConfig, arm3_data()), config, COLLISION, fixtures_root)
    assert plain.generate(0).obstacles[0].position[:2] == pytest.approx((0.2, 0.0))
    # As a mount body it rules the layout out.
    mounted = SceneGenerator(from_dict(RobotConfig, with_mount), config, COLLISION, fixtures_root)
    with pytest.raises(SceneGenerationError):
        mounted.generate(0)


def test_base_position_is_read_from_the_model(make_generator: MakeGenerator) -> None:
    assert make_generator().base_position == (0.0, 0.0, 0.0)


def test_sampling_from_a_union_of_intervals_is_weighted_by_length() -> None:
    rng = np.random.default_rng(0)
    intervals = (Interval(0.0, 1.0), Interval(10.0, 13.0))

    values = np.array([sample_from_intervals(rng, intervals) for _ in range(4000)])

    assert np.all(((values >= 0.0) & (values <= 1.0)) | ((values >= 10.0) & (values <= 13.0)))
    assert np.mean(values >= 10.0) == pytest.approx(0.75, abs=0.03)


def test_sampling_from_fixed_values_chooses_among_them() -> None:
    rng = np.random.default_rng(0)
    intervals = (Interval(0.2, 0.2), Interval(0.5, 0.5))

    values = {sample_from_intervals(rng, intervals) for _ in range(50)}

    assert values == {0.2, 0.5}


def test_generated_obstacle_can_be_rebuilt_from_its_description(scenes: list[Scene]) -> None:
    obstacle = scenes[0].obstacles[0]

    assert Obstacle(position=obstacle.position, size=obstacle.size, yaw=obstacle.yaw) == obstacle


# A wall that stands radially, from 0.2 m to 1.4 m from the base axis and 1.5 m high, in
# the direction of 2 rad. link_1 cannot turn through it. Seen from the wall, joint_1
# angles from 0 to 2 rad lie on one side and angles above 2 rad on the other; angles
# below -2.28 rad point to that other side as well, and from the first side they are
# reached the long way round, through 0, without passing the wall. Start and goal on
# opposite sides are therefore sometimes unreachable from each other and sometimes not.
RADIAL_WALL = {
    "thickness": [{"min": 0.01, "max": 0.01}],
    "width": [{"min": 1.2, "max": 1.2}],
    "height": [{"min": 1.5, "max": 1.5}],
    "distance_from_base": [{"min": 0.8, "max": 0.8}],
    "azimuth": [{"min": 2.0, "max": 2.0}],
    "yaw": [{"min": math.pi / 2, "max": math.pi / 2}],
}
WALL_SCENES = {
    "obstacle_count": {"min": 1, "max": 1},
    "obstacle": RADIAL_WALL,
    "direct_path": "any",
}
WALL_SEEDS = range(12)


def goal_is_reachable(arm3: RobotConfig, fixtures_root: Path, scene: Scene) -> bool:
    """The reachability test of the test arm, computed apart from the generator."""
    model = build_scene_model(arm3, scene.obstacles, fixtures_root)
    return prefix_reachability(
        model,
        RobotModel.from_model(model, arm3),
        np.array(scene.q_start),
        np.array(scene.q_goal),
        joint_count=arm3.reachability.joint_count,
        max_cell_size=arm3.reachability.max_cell_size,
    ).connected


@pytest.fixture(scope="module")
def wall_scenes(arm3: RobotConfig, fixtures_root: Path) -> dict[bool, list]:
    """Scenes and rejection counts of the wall seeds, without and with the rejection."""
    return {
        reject: [
            SceneGenerator(
                arm3,
                scene_config(**WALL_SCENES, reject_unreachable_goal=reject),
                COLLISION,
                fixtures_root,
            ).generate_with_rejections(seed)
            for seed in WALL_SEEDS
        ]
        for reject in (False, True)
    }


def test_scene_with_a_proven_unreachable_goal_is_rejected_and_a_reachable_one_kept(
    wall_scenes: dict[bool, list], arm3: RobotConfig, fixtures_root: Path
) -> None:
    kept = replaced = 0
    for (plain, _), (filtered, rejections) in zip(
        wall_scenes[False], wall_scenes[True], strict=True
    ):
        assert goal_is_reachable(arm3, fixtures_root, filtered)
        # Another pair is drawn for the same obstacles.
        assert filtered.obstacles == plain.obstacles
        assert rejections.layouts_without_pair == 0
        if goal_is_reachable(arm3, fixtures_root, plain):
            assert filtered == plain
            assert rejections.pairs_unreachable_goal == 0
            kept += 1
        else:
            assert (filtered.q_start, filtered.q_goal) != (plain.q_start, plain.q_goal)
            assert rejections.pairs_unreachable_goal >= 1
            replaced += 1
    # The seeds hold both kinds of scenes.
    assert kept >= 2 and replaced >= 2


def test_rejected_goals_are_really_out_of_reach_of_the_planner(
    wall_scenes: dict[bool, list], arm3: RobotConfig, fixtures_root: Path
) -> None:
    for kept, scenes in ((False, wall_scenes[False]), (True, wall_scenes[True])):
        for scene, _ in scenes:
            model = build_scene_model(arm3, scene.obstacles, fixtures_root)
            robot = RobotModel.from_model(model, arm3)
            found = rrt_connect(
                CollisionChecker(model, robot, COLLISION),
                robot,
                np.array(scene.q_start),
                np.array(scene.q_goal),
                RRTConnectConfig(max_extension=0.2, max_iterations=400),
                seed=0,
                time_budget=math.inf,
            )
            solved = found.status is PlanStatus.SUCCESS
            if kept:
                assert solved, f"scene seed {scene.seed}"
            else:
                assert solved == goal_is_reachable(arm3, fixtures_root, scene)


def test_generation_with_rejection_is_a_pure_function_of_the_seed(
    wall_scenes: dict[bool, list], arm3: RobotConfig, fixtures_root: Path
) -> None:
    generator = SceneGenerator(
        arm3, scene_config(**WALL_SCENES, reject_unreachable_goal=True), COLLISION, fixtures_root
    )

    # In another order, and after other scenes, from a new generator.
    again = [generator.generate_with_rejections(seed) for seed in reversed(WALL_SEEDS)]

    assert again[::-1] == wall_scenes[True]
    assert generator.generate(5) == wall_scenes[True][5][0]


def test_rejections_are_counted_by_reason(wall_scenes: dict[bool, list]) -> None:
    for _, rejections in wall_scenes[False]:
        assert rejections.pairs_unreachable_goal == 0
    with_test = [rejections for _, rejections in wall_scenes[True]]
    without = [rejections for _, rejections in wall_scenes[False]]
    # A pair is rejected for its goal only after it has passed the other tests, so the
    # counts of the earlier reasons can only grow with the pairs that are drawn anew.
    for after, before in zip(with_test, without, strict=True):
        assert after.pairs_wrong_side >= before.pairs_wrong_side
        assert after.pairs_in_collision >= before.pairs_in_collision
        assert (after.layouts_overlapping, after.pairs_direct_path) == (0, 0)
    assert sum(rejections.pairs_wrong_side for rejections in with_test) > 0
    assert sum(rejections.pairs_in_collision for rejections in with_test) > 0


def test_every_drawn_pair_is_counted_once(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sides = []
    side = SceneGenerator._side

    def counting(self: SceneGenerator, *args: object) -> float:
        sides.append(1)
        return side(self, *args)

    monkeypatch.setattr(SceneGenerator, "_side", counting)
    generator = SceneGenerator(
        arm3, scene_config(**WALL_SCENES, reject_unreachable_goal=True), COLLISION, fixtures_root
    )

    replaced = 0
    for seed in WALL_SEEDS:
        sides.clear()
        _, rejections = generator.generate_with_rejections(seed)
        # The side of the tool is computed for the start and the goal of every drawn pair.
        # Each pair is rejected for exactly one reason, except the last, which is kept.
        rejected_pairs = (
            rejections.pairs_wrong_side
            + rejections.pairs_in_collision
            + rejections.pairs_direct_path
            + rejections.pairs_unreachable_goal
        )
        assert len(sides) == 2 * (rejected_pairs + 1)
        replaced += rejections.pairs_unreachable_goal > 0
    assert replaced >= 2


def test_layouts_that_are_given_up_are_counted_across_the_layouts_of_a_scene(
    make_generator: MakeGenerator,
) -> None:
    # One pair per layout: most layouts are given up before one has a valid pair at once.
    generator = make_generator(max_start_goal_attempts=1, max_layout_attempts=400)

    scene, rejections = generator.generate_with_rejections(0)

    assert rejections.layouts_without_pair >= 1
    # Every layout that was given up had its one pair rejected; the last layout had none.
    rejected_pairs = (
        rejections.pairs_wrong_side + rejections.pairs_in_collision + rejections.pairs_direct_path
    )
    assert rejected_pairs == rejections.layouts_without_pair
    assert scene.obstacles


def test_overlapping_layouts_are_counted(make_generator: MakeGenerator) -> None:
    # Wide obstacles close to each other: with three of them many layouts overlap.
    crowded = SCENE_DATA["obstacle"] | {
        "width": [{"min": 0.6, "max": 0.8}],
        "distance_from_base": [{"min": 0.55, "max": 0.6}],
    }
    generator = make_generator(
        obstacle=crowded, obstacle_count={"min": 3, "max": 3}, direct_path="any"
    )

    counts = [generator.generate_with_rejections(seed)[1] for seed in range(4)]

    assert sum(rejections.layouts_overlapping for rejections in counts) > 0


def test_pairs_that_fail_the_direct_path_filter_are_counted(
    make_generator: MakeGenerator,
) -> None:
    # Most direct motions of these scenes are blocked: the "free" filter rejects them.
    filtered = [
        make_generator(direct_path="free").generate_with_rejections(seed)[1] for seed in range(6)
    ]
    unfiltered = [
        make_generator(direct_path="any").generate_with_rejections(seed)[1] for seed in range(6)
    ]

    assert sum(rejections.pairs_direct_path for rejections in filtered) > 0
    assert all(rejections.pairs_direct_path == 0 for rejections in unfiltered)
    assert all(rejections.pairs_unreachable_goal == 0 for rejections in filtered + unfiltered)


def test_free_space_of_a_layout_is_searched_once(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    searches = []
    regions = generator_module.PrefixRegions

    def counting(*args: object, **kwargs: object) -> object:
        searches.append(1)
        return regions(*args, **kwargs)

    monkeypatch.setattr(generator_module, "PrefixRegions", counting)
    generator = SceneGenerator(
        arm3, scene_config(**WALL_SCENES, reject_unreachable_goal=True), COLLISION, fixtures_root
    )

    for seed in WALL_SEEDS:
        searches.clear()
        _, rejections = generator.generate_with_rejections(seed)
        # Once for the obstacles of the scene, however many pairs were tested against it.
        assert len(searches) == 1
        assert rejections.layouts_without_pair == 0


def test_layout_without_a_reachable_pair_uses_up_its_budget(
    make_generator: MakeGenerator,
) -> None:
    # In the direction of 0 rad the wall separates the two sides for every pair.
    wall_ahead = RADIAL_WALL | {"azimuth": [{"min": 0.0, "max": 0.0}]}
    scenes = WALL_SCENES | {"obstacle": wall_ahead, "max_layout_attempts": 2}

    assert make_generator(**scenes, max_start_goal_attempts=60).generate(0).obstacles
    with pytest.raises(SceneGenerationError, match="no valid scene within 2 layouts"):
        make_generator(**scenes, max_start_goal_attempts=60, reject_unreachable_goal=True).generate(
            0
        )
