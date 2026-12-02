"""Tests of the random scene generator on the analytic test arm.

Geometry (tests/fixtures/arm3/arm3.xml): link_1 is horizontal at z = 0.5 and
turns about the vertical axis with joint_1, within +-3.0 rad; link_2 and link_3
follow and pitch. The tool is the tip of link_3, up to 1 m from the base axis.
"""

from __future__ import annotations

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
    SceneConstructionError,
    SceneGenerationError,
    SceneGenerator,
    SceneRejections,
    build_scene_model,
    canonical_yaw,
    decode_scene,
    encode_scene,
    obstacle_geom_name,
)
from movefree.scenes import generator as generator_module
from movefree.scenes.encoding import wrap_angle
from movefree.scenes.generator import sample_from_intervals

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
# The clearance at start and goal of the scenes of the test arm (tests/conftest.py).
ENDPOINT_CLEARANCE = 0.02
SEEDS = range(20)

MakeGenerator = Callable[..., SceneGenerator]
Generated = list[tuple[Scene, SceneRejections]]


@pytest.fixture
def make_generator(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> MakeGenerator:
    """Builds a generator for the test arm; keyword arguments change the scene config.

    ``obstacle`` changes single ranges of the obstacle, the other keys replace
    top-level values.
    """

    def _make(obstacle: dict | None = None, **changes: object) -> SceneGenerator:
        data = arm3_scenes() | changes
        data["obstacle"] |= obstacle or {}
        return SceneGenerator(arm3, from_dict(SceneConfig, data), COLLISION, fixtures_root)

    return _make


@pytest.fixture(scope="module")
def generated(arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path) -> Generated:
    generator = SceneGenerator(
        arm3, from_dict(SceneConfig, arm3_scenes()), COLLISION, fixtures_root
    )
    return [generator.generate_with_rejections(seed) for seed in SEEDS]


def checker_of(arm3: RobotConfig, fixtures_root: Path, scene: Scene) -> CollisionChecker:
    """A checker of the scene that is built apart from the generator."""
    model = build_scene_model(arm3, scene.obstacles, fixtures_root)
    return CollisionChecker(model, RobotModel.from_model(model, arm3), COLLISION)


def without_obstacles(scene: Scene) -> Scene:
    return Scene(q_start=scene.q_start, q_goal=scene.q_goal, obstacles=(), seed=scene.seed)


def tool_position(arm3: RobotConfig, fixtures_root: Path, q: np.ndarray) -> np.ndarray:
    model = build_scene_model(arm3, (), fixtures_root)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    return data.site(arm3.end_effector_site).xpos.copy()


def in_box_frame(obstacle: Obstacle, point: np.ndarray) -> np.ndarray:
    """A world point in the frame of a box, in units of its half extents."""
    offset = point - np.array(obstacle.position)
    cos_yaw, sin_yaw = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
    local = np.array(
        [
            cos_yaw * offset[0] + sin_yaw * offset[1],
            -sin_yaw * offset[0] + cos_yaw * offset[1],
            offset[2],
        ]
    )
    return local / (np.array(obstacle.size) / 2.0)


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


def test_same_seed_gives_the_same_scene(make_generator: MakeGenerator) -> None:
    first = make_generator().generate_with_rejections(3)

    assert make_generator().generate_with_rejections(3) == first


def test_placement_tells_where_the_box_was_put_on_the_direct_motion(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    generator = make_generator(
        obstacle={"path_fraction": [{"min": 0.3, "max": 0.7}], "max_center_offset": 0.8}
    )
    empty_model = build_scene_model(arm3, (), fixtures_root)
    data = mujoco.MjData(empty_model)
    for seed in SEEDS:
        scene, rejections, placement = generator.generate_with_placement(seed)

        # The same scene and counts as without the placement.
        assert (scene, rejections) == generator.generate_with_rejections(seed)
        assert 0.3 <= placement.path_fraction <= 0.7
        assert -0.5 <= placement.relative_yaw <= 0.5
        assert all(abs(offset) <= 0.8 for offset in placement.center_offset)
        (box,) = scene.obstacles
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        data.qpos[:] = q_start + placement.path_fraction * (q_goal - q_start)
        mujoco.mj_kinematics(empty_model, data)
        tool = data.site(arm3.end_effector_site).xpos.copy()
        # The yaw as drawn: facing the base from that tool position, turned by the
        # relative yaw. The yaw of the box is the same, or half a turn away.
        base = generator.base_position
        drawn = math.atan2(tool[1] - base[1], tool[0] - base[0]) + placement.relative_yaw
        assert min(
            abs(wrap_angle(box.yaw - drawn)), math.pi - abs(wrap_angle(box.yaw - drawn))
        ) == pytest.approx(0.0, abs=1e-9)
        # The tool position lies at the stated offset from the box center, along the
        # axes of the box as drawn.
        offset = tool - np.array(box.position)
        cos_yaw, sin_yaw = math.cos(drawn), math.sin(drawn)
        along_box = np.array(
            [
                cos_yaw * offset[0] + sin_yaw * offset[1],
                -sin_yaw * offset[0] + cos_yaw * offset[1],
                offset[2],
            ]
        )
        expected = np.array(placement.center_offset) * np.array(box.size) / 2.0
        assert along_box == pytest.approx(expected, abs=1e-9)


def test_scene_does_not_depend_on_earlier_calls(
    make_generator: MakeGenerator, generated: Generated
) -> None:
    generator = make_generator()

    # In another order, from another generator.
    again = [generator.generate_with_rejections(seed) for seed in reversed(SEEDS)]

    assert again[::-1] == generated
    assert generator.generate(5) == generated[5][0]


def test_different_seeds_give_different_scenes(generated: Generated) -> None:
    scenes = [scene for scene, _ in generated]

    assert len({scene.q_start for scene in scenes}) == len(scenes)
    assert len({scene.obstacles for scene in scenes}) == len(scenes)
    assert [scene.seed for scene in scenes] == list(SEEDS)


def test_scene_has_one_obstacle_from_the_configured_ranges(
    generated: Generated, arm3_scenes: Callable[[], dict]
) -> None:
    ranges = from_dict(SceneConfig, arm3_scenes()).obstacle

    def within(value: float, intervals: tuple[Interval, ...]) -> bool:
        return any(interval.min - 1e-9 <= value <= interval.max + 1e-9 for interval in intervals)

    for scene, _ in generated:
        (obstacle,) = scene.obstacles
        thickness, width, height = obstacle.size
        assert within(thickness, ranges.thickness)
        assert within(width, ranges.width)
        assert within(height, ranges.height)
        # The stored yaw is the one of the two equal ones that the encoding uses.
        assert obstacle.yaw == canonical_yaw(obstacle, (0.0, 0.0, 0.0))


def test_start_and_goal_come_from_the_ranges_of_the_robot(
    generated: Generated, arm3: RobotConfig, fixtures_root: Path
) -> None:
    model = build_scene_model(arm3, (), fixtures_root)
    robot = RobotModel.from_model(model, arm3)
    for scene, _ in generated:
        for q in (np.array(scene.q_start), np.array(scene.q_goal)):
            assert np.all(q >= robot.start_goal_lower) and np.all(q <= robot.start_goal_upper)


def test_direct_motion_is_free_without_the_obstacle_and_blocked_by_it(
    generated: Generated, arm3: RobotConfig, fixtures_root: Path
) -> None:
    for scene, _ in generated:
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        empty = checker_of(arm3, fixtures_root, without_obstacles(scene))
        with_obstacle = checker_of(arm3, fixtures_root, scene)

        assert empty.is_segment_free(q_start, q_goal)
        direct = with_obstacle.check_segment(q_start, q_goal)
        assert not direct.free
        # It is the obstacle that blocks it, and not by a hair: the tool passes inside.
        assert direct.obstacle_clearance < 0.0


def test_start_and_goal_keep_the_endpoint_clearance_by_independent_geometry(
    generated: Generated,
    arm3_scenes: Callable[[], dict],
    arm3: RobotConfig,
    fixtures_root: Path,
    oracle: Callable[..., object],
) -> None:
    closest = []
    for scene, _ in generated:
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        checker = checker_of(arm3, fixtures_root, scene)
        for q in (np.array(scene.q_start), np.array(scene.q_goal)):
            assert checker.check_config(q).free
            # Not through the checker: obstacle, floor and the arm itself. The scenes
            # keep 2 cm there, twice the safety margin of the checker.
            closest.append(oracle(model, q, arm3.mount_bodies).smallest)
    # The clearance of the scene config of the test arm, as the generator of the scenes
    # was given it.
    assert min(closest) >= ENDPOINT_CLEARANCE - 1e-9
    assert (
        2.0 * COLLISION.safety_margin == ENDPOINT_CLEARANCE == arm3_scenes()["endpoint_clearance"]
    )


def test_endpoint_clearance_decides_which_scenes_are_kept(
    make_generator: MakeGenerator,
    arm3: RobotConfig,
    fixtures_root: Path,
    oracle: Callable[..., object],
) -> None:
    def closest(scene: Scene) -> float:
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        return min(
            oracle(model, np.array(q), arm3.mount_bodies).smallest
            for q in (scene.q_start, scene.q_goal)
        )

    at_the_margin = make_generator(endpoint_clearance=COLLISION.safety_margin)
    wide = make_generator(endpoint_clearance=0.08)
    seeds = range(40)
    close = [at_the_margin.generate(seed) for seed in seeds]
    clear = [wide.generate_with_rejections(seed) for seed in seeds]

    # With the safety margin as the clearance some scenes have a start or a goal closer
    # than 8 cm to something; with a clearance of 8 cm none has.
    assert min(closest(scene) for scene in close) < 0.08
    assert min(closest(scene) for scene, _ in clear) >= 0.08 - 1e-9
    # A scene that already kept the clearance is the same scene: the draws are the same,
    # only more of them are rejected.
    same = [first == second for first, (second, _) in zip(close, clear, strict=True)]
    assert any(same) and not all(same)
    assert same == [closest(scene) >= 0.08 - 1e-9 for scene in close]
    # What is rejected is counted: pairs that are too close without the box, and boxes.
    counted = sum(
        rejections.pairs_blocked_without_obstacle + rejections.obstacles_at_start_or_goal
        for _, rejections in clear
    )
    assert counted > sum(
        rejections.pairs_blocked_without_obstacle + rejections.obstacles_at_start_or_goal
        for _, rejections in (at_the_margin.generate_with_rejections(seed) for seed in seeds)
    )


def test_endpoint_clearance_must_lie_between_the_margin_and_the_cutoff_of_the_checker(
    make_generator: MakeGenerator,
) -> None:
    with pytest.raises(ValueError, match="must not be smaller than the safety margin"):
        make_generator(endpoint_clearance=COLLISION.safety_margin / 2.0)
    with pytest.raises(ValueError, match="must be smaller than the clearance cutoff"):
        make_generator(endpoint_clearance=COLLISION.clearance_cutoff)
    # The margin itself is allowed: start and goal are then just collision-free.
    make_generator(endpoint_clearance=COLLISION.safety_margin)


def test_pair_too_close_without_the_box_is_dropped_before_a_box_is_drawn(
    make_generator: MakeGenerator, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = make_generator()
    usual, usual_rejections = generator.generate_with_rejections(3)
    asked, boxes = [], []
    endpoint_checker = generator._empty_endpoint_checker
    is_free = endpoint_checker.is_free
    build = generator_module.build_scene_model

    def refuse_the_first_pair(q: np.ndarray) -> bool:
        asked.append(q)
        # The start of the first pair that gets this far counts as too close to the floor.
        return len(asked) > 1 and is_free(q)

    monkeypatch.setattr(endpoint_checker, "is_free", refuse_the_first_pair)
    monkeypatch.setattr(
        generator_module, "build_scene_model", lambda *args: boxes.append(1) or build(*args)
    )

    scene, rejections = generator.generate_with_rejections(3)

    # The pair is counted with the pairs that are blocked without the obstacle, no box
    # was built for it, and the scene of the seed is that of a later pair.
    assert asked
    assert (scene.q_start, scene.q_goal) != (usual.q_start, usual.q_goal)
    assert rejections.pairs_blocked_without_obstacle >= 1
    assert rejections.pairs_blocked_without_obstacle + rejections.pairs_without_obstacle > (
        usual_rejections.pairs_blocked_without_obstacle + usual_rejections.pairs_without_obstacle
    )
    assert len(boxes) == 1 + rejections.obstacles_at_start_or_goal


def test_obstacle_holds_the_tool_position_at_the_middle_of_the_direct_motion(
    generated: Generated, arm3: RobotConfig, fixtures_root: Path
) -> None:
    for scene, _ in generated:
        q_middle = (np.array(scene.q_start) + np.array(scene.q_goal)) / 2.0
        tool = tool_position(arm3, fixtures_root, q_middle)

        # Within half of each half extent of the center, as max_center_offset says.
        assert np.all(np.abs(in_box_frame(scene.obstacles[0], tool)) <= 0.5 + 1e-9)


def test_obstacle_follows_the_fraction_of_the_motion_and_the_offset(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    generator = make_generator(
        obstacle={"path_fraction": [{"min": 0.25, "max": 0.25}], "max_center_offset": 0.0}
    )
    for seed in range(6):
        scene = generator.generate(seed)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)

        tool = tool_position(arm3, fixtures_root, q_start + 0.25 * (q_goal - q_start))

        # Without an offset the box is centered on the tool position.
        assert scene.obstacles[0].position == pytest.approx(tuple(tool), abs=1e-12)


def test_tool_position_is_inside_the_box_as_mujoco_places_it(
    make_generator: MakeGenerator, arm3: RobotConfig, fixtures_root: Path
) -> None:
    # Any yaw, so that the stored yaw is often the sampled one turned by half a turn, and
    # an offset up to 0.9 of the half extents. The frame of the box is taken from the
    # compiled model, not computed here.
    generator = make_generator(
        obstacle={"yaw": [{"min": -math.pi, "max": math.pi}], "max_center_offset": 0.9}
    )
    largest = 0.0
    for seed in range(12):
        scene = generator.generate(seed)
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        box = model.geom("obstacle_0")
        q_middle = (np.array(scene.q_start) + np.array(scene.q_goal)) / 2.0
        tool = tool_position(arm3, fixtures_root, q_middle)

        in_frame = data.geom_xmat[box.id].reshape(3, 3).T @ (tool - data.geom_xpos[box.id])

        share = np.abs(in_frame) / box.size
        assert np.all(share <= 0.9 + 1e-9)
        largest = max(largest, float(share.max()))
    # The offsets use their range.
    assert largest > 0.6


def test_box_faces_the_base_turned_by_the_sampled_yaw(make_generator: MakeGenerator) -> None:
    generator = make_generator(
        obstacle={"yaw": [{"min": 0.3, "max": 0.3}], "max_center_offset": 0.0}
    )
    for seed in range(6):
        (obstacle,) = generator.generate(seed).obstacles

        direction = math.atan2(obstacle.position[1], obstacle.position[0])

        # A box turned by half a turn is the same box.
        difference = abs(wrap_angle(obstacle.yaw - direction - 0.3))
        assert min(difference, math.pi - difference) == pytest.approx(0.0, abs=1e-9)


def test_boxes_float(generated: Generated) -> None:
    bottoms = [
        scene.obstacles[0].position[2] - scene.obstacles[0].size[2] / 2.0 for scene, _ in generated
    ]

    # The tool of the test arm moves around z = 0.5; most boxes do not reach the floor.
    assert sum(bottom > 0.05 for bottom in bottoms) > len(bottoms) / 2


def test_every_drawn_pair_and_box_is_counted_once(
    make_generator: MakeGenerator, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = make_generator(obstacle={"width": [{"min": 0.3, "max": 0.6}]})
    pairs, boxes = [], []
    empty_checker = generator._empty_checker
    is_segment_free = empty_checker.is_segment_free
    build = generator_module.build_scene_model
    monkeypatch.setattr(
        empty_checker, "is_segment_free", lambda *args: pairs.append(1) or is_segment_free(*args)
    )
    monkeypatch.setattr(
        generator_module, "build_scene_model", lambda *args: boxes.append(1) or build(*args)
    )

    rejected_boxes = 0
    for seed in SEEDS:
        pairs.clear()
        boxes.clear()
        _, rejections = generator.generate_with_rejections(seed)

        # Every pair is tested once without the obstacle. It is then rejected for exactly
        # one reason, except the last one, which is kept.
        assert len(pairs) == 1 + (
            rejections.pairs_blocked_without_obstacle
            + rejections.pairs_without_obstacle
            + rejections.pairs_unreachable_goal
        )
        # Every box is built once; all but the kept one touched the start or the goal.
        assert len(boxes) == 1 + rejections.obstacles_at_start_or_goal
        assert rejections.pairs_unreachable_goal == 0
        rejected_boxes += rejections.obstacles_at_start_or_goal
    # The seeds exercise the count of the boxes.
    assert rejected_boxes > 0


def test_pair_is_given_up_after_the_budget_of_box_sizes(make_generator: MakeGenerator) -> None:
    # Wide boxes: for some pairs every size of a small budget touches the start or the goal.
    wide = {"width": [{"min": 0.5, "max": 0.9}], "height": [{"min": 0.5, "max": 0.9}]}
    generator = make_generator(obstacle=wide, max_size_attempts=2)

    counts = [generator.generate_with_rejections(seed)[1] for seed in SEEDS]

    given_up = sum(rejections.pairs_without_obstacle for rejections in counts)
    assert given_up > 0
    # A pair is given up after two boxes: the rejected boxes of the given-up pairs, and at
    # most one more before the box that was kept.
    for rejections in counts:
        tried_in_vain = rejections.obstacles_at_start_or_goal
        assert 2 * rejections.pairs_without_obstacle <= tried_in_vain
        assert tried_in_vain <= 2 * rejections.pairs_without_obstacle + 1


def test_scene_that_cannot_be_built_uses_up_the_budget_of_pairs(
    make_generator: MakeGenerator,
) -> None:
    # Boxes far larger than the arm: start and goal are always inside them.
    huge = {
        "thickness": [{"min": 2.0, "max": 3.0}],
        "width": [{"min": 2.0, "max": 3.0}],
        "height": [{"min": 2.0, "max": 3.0}],
    }
    generator = make_generator(obstacle=huge, max_pair_attempts=4, max_size_attempts=3)

    with pytest.raises(
        SceneGenerationError, match="seed 0: no valid scene within 4 start and"
    ) as error:
        generator.generate(0)

    # What was rejected on the way is not lost: four pairs in all, each either blocked
    # without the obstacle or given up after three boxes.
    rejections = error.value.rejections
    assert rejections.pairs_blocked_without_obstacle + rejections.pairs_without_obstacle == 4
    assert rejections.obstacles_at_start_or_goal == 3 * rejections.pairs_without_obstacle > 0
    assert rejections.pairs_unreachable_goal == 0


def test_direct_motion_that_misses_the_box_is_an_error_of_its_own(
    make_generator: MakeGenerator, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The construction rules this out; a checker that sees no obstacle stands in for a
    # robot whose tool is not part of its collision model.
    monkeypatch.setattr(
        generator_module.CollisionChecker, "obstacle_clearance", lambda self, q: 1.0
    )

    with pytest.raises(SceneConstructionError, match="does not collide with the obstacle"):
        make_generator().generate(0)
    # A survey records a used-up budget as a seed without a scene; this must not pass as one.
    assert not issubclass(SceneConstructionError, SceneGenerationError)


def test_pairs_whose_direct_motion_hits_the_floor_are_counted(generated: Generated) -> None:
    # The outer links of the test arm can pitch down to the floor; such pairs are redrawn.
    assert sum(rejections.pairs_blocked_without_obstacle for _, rejections in generated) > 0
    assert all(rejections.pairs_unreachable_goal == 0 for _, rejections in generated)


# A wall that stands radially through the tool position of the middle of the motion, 1 m
# wide and more than 1 m high: where it reaches in to link_1, which only turns at z = 0.5,
# joint_1 cannot pass, and its limits leave no way around the back. The goal is then
# proven unreachable. Where the wall ends beyond link_1, nothing is proven.
RADIAL_WALL = {
    "thickness": [{"min": 0.02, "max": 0.05}],
    "width": [{"min": 0.8, "max": 1.2}],
    "height": [{"min": 1.0, "max": 1.4}],
    "yaw": [{"min": math.pi / 2, "max": math.pi / 2}],
    "max_center_offset": 0.2,
}
WALL_SEEDS = range(16)


@pytest.fixture(scope="module")
def wall_scenes(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> dict[bool, Generated]:
    """Scenes and rejection counts of the wall seeds, without and with the rejection."""
    scenes = {}
    for reject in (False, True):
        data = arm3_scenes() | {"reject_unreachable_goal": reject}
        data["obstacle"] |= RADIAL_WALL
        generator = SceneGenerator(arm3, from_dict(SceneConfig, data), COLLISION, fixtures_root)
        scenes[reject] = [generator.generate_with_rejections(seed) for seed in WALL_SEEDS]
    return scenes


def test_scene_with_a_proven_unreachable_goal_is_rejected_and_a_reachable_one_kept(
    wall_scenes: dict[bool, Generated], arm3: RobotConfig, fixtures_root: Path
) -> None:
    kept = replaced = 0
    for (plain, plain_counts), (tested, counts) in zip(
        wall_scenes[False], wall_scenes[True], strict=True
    ):
        assert goal_is_reachable(arm3, fixtures_root, tested)
        assert plain_counts.pairs_unreachable_goal == 0
        if goal_is_reachable(arm3, fixtures_root, plain):
            # Nothing is drawn differently: the same scene and the same counts.
            assert (tested, counts) == (plain, plain_counts)
            kept += 1
        else:
            assert tested != plain
            assert counts.pairs_unreachable_goal >= 1
            replaced += 1
    # The seeds hold both kinds of scenes.
    assert kept >= 2 and replaced >= 2


def test_rejected_goals_are_really_out_of_reach_of_the_planner(
    wall_scenes: dict[bool, Generated], arm3: RobotConfig, fixtures_root: Path
) -> None:
    unreachable = [
        scene
        for scene, _ in wall_scenes[False]
        if not goal_is_reachable(arm3, fixtures_root, scene)
    ]
    assert len(unreachable) >= 2
    for scene in unreachable[:4]:
        model = build_scene_model(arm3, scene.obstacles, fixtures_root)
        found = rrt_connect(
            checker_of(arm3, fixtures_root, scene),
            RobotModel.from_model(model, arm3),
            np.array(scene.q_start),
            np.array(scene.q_goal),
            RRTConnectConfig(max_extension=0.2, max_iterations=300),
            seed=0,
            time_budget=math.inf,
        )
        assert found.status is PlanStatus.ITERATION_LIMIT, f"scene seed {scene.seed}"


def test_generation_with_rejection_is_a_pure_function_of_the_seed(
    wall_scenes: dict[bool, Generated],
    arm3: RobotConfig,
    arm3_scenes: Callable[[], dict],
    fixtures_root: Path,
) -> None:
    data = arm3_scenes() | {"reject_unreachable_goal": True}
    data["obstacle"] |= RADIAL_WALL
    generator = SceneGenerator(arm3, from_dict(SceneConfig, data), COLLISION, fixtures_root)

    again = [generator.generate_with_rejections(seed) for seed in reversed(WALL_SEEDS)]

    assert again[::-1] == wall_scenes[True]


def test_reachability_is_tested_with_the_settings_of_the_robot_config(
    make_generator: MakeGenerator, arm3: RobotConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = []
    regions = generator_module.PrefixRegions

    def recording(*args: object, **kwargs: object) -> object:
        settings.append(kwargs)
        return regions(*args, **kwargs)

    monkeypatch.setattr(generator_module, "PrefixRegions", recording)

    make_generator(reject_unreachable_goal=False).generate(0)
    assert settings == []
    make_generator(reject_unreachable_goal=True).generate(0)
    assert settings == [{"joint_count": 1, "max_cell_size": 0.02}]
    assert (arm3.reachability.joint_count, arm3.reachability.max_cell_size) == (1, 0.02)


def test_seed_must_be_a_non_negative_integer(make_generator: MakeGenerator) -> None:
    generator = make_generator()

    for seed in (-1, 1.5, "3", True):
        with pytest.raises(ValueError, match="seed must be a non-negative integer"):
            generator.generate(seed)
    assert generator.generate(np.int64(3)) == generator.generate(3)


def test_base_position_is_the_origin_of_the_base_body(make_generator: MakeGenerator) -> None:
    assert make_generator().base_position == (0.0, 0.0, 0.0)


def test_values_are_drawn_from_the_union_of_intervals_by_length() -> None:
    rng = np.random.default_rng(0)
    intervals = (Interval(0.0, 1.0), Interval(10.0, 13.0))

    values = np.array([sample_from_intervals(rng, intervals) for _ in range(4000)])

    assert np.all(((values >= 0.0) & (values <= 1.0)) | ((values >= 10.0) & (values <= 13.0)))
    # A quarter of the total length lies in the first interval.
    assert np.mean(values < 5.0) == pytest.approx(0.25, abs=0.03)


def test_intervals_of_zero_length_fix_the_value() -> None:
    rng = np.random.default_rng(0)
    intervals = (Interval(2.0, 2.0), Interval(5.0, 5.0))

    values = {sample_from_intervals(rng, intervals) for _ in range(50)}

    assert values == {2.0, 5.0}


@pytest.mark.parametrize("offset_base", [False, True])
def test_scene_rebuilt_from_its_encoding_is_the_scene_generated_from_its_seed(
    arm3: RobotConfig,
    arm3_scenes: Callable[[], dict],
    fixtures_root: Path,
    arm3_offset_root: Path,
    offset_base: bool,
) -> None:
    # The targets of a dataset are checked in the scene that is rebuilt from the encoding
    # of a scene, not in the scene generated from its seed: they must be the same. Once
    # with the base of the arm off the origin, where an encoding is not the world frame.
    root = arm3_offset_root if offset_base else fixtures_root
    generator = SceneGenerator(arm3, from_dict(SceneConfig, arm3_scenes()), COLLISION, root)
    base = generator.base_position
    assert (np.linalg.norm(base) > 1.0) == offset_base
    for seed in SEEDS:
        scene = generator.generate(seed)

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
            build_scene_model(arm3, obstacles, root).geom(obstacle_geom_name(0))
            for obstacles in (scene.obstacles, rebuilt.obstacles)
        ]
        assert geoms[1].pos == pytest.approx(geoms[0].pos, abs=1e-12)
        assert geoms[1].size == pytest.approx(geoms[0].size, abs=1e-12)
        assert geoms[1].quat == pytest.approx(geoms[0].quat, abs=1e-12)
