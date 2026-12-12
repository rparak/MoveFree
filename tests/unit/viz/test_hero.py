"""Tests of the parts of the hero animation that need no rendering."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from movefree.config import (
    HeroConfig,
    HeroLook,
    HeroTiming,
    HeroViews,
    RenderConfig,
    from_dict,
    hex_to_rgb,
    load_config,
)
from movefree.optim import PathSpline, Trajectory
from movefree.viz import hero as hero_module
from movefree.viz.camera import CameraPose, camera_axes
from movefree.viz.hero import (
    ViewScore,
    choose_view,
    compose_grid,
    counted_samples,
    covered,
    frame_configurations,
    frame_count,
    ghost_opacities,
    occluded,
    panel_overlays,
    panel_render_config,
    pick_view,
    project,
)

TIMING = HeroTiming(frames_per_second=10, start_hold=0.5, end_hold=1.0, ghost_fade=0.3)


@pytest.fixture(scope="module")
def look(repo_root: Path) -> HeroLook:
    config = load_config(repo_root / "configs" / "viz" / "hero.yaml", HeroConfig)
    return dataclasses.replace(config.look, panel_size=4, gap=2)


def trajectory(duration: float) -> Trajectory:
    """A straight motion of two joints from 0 to 1 at a constant speed, in ``duration`` s."""
    knots = np.array([[0.0, 0.0], [1.0, 1.0]])
    length = math.sqrt(2.0)
    spline = PathSpline(parameters=np.array([0.0, length]), knots=knots)
    speed = length / duration
    return Trajectory(spline, np.array([0.0, length]), np.array([speed, speed]))


def test_frames_run_to_the_end_of_the_longest_motion_then_the_end_hold() -> None:
    # Up to 0.5 + 2.0 s: 25 frames after the first, then 1.0 s of hold.
    assert frame_count([1.0, 2.0], TIMING) == 26 + 10
    # A motion that ends between two frames: up to the first frame after its end.
    assert frame_count([2.04], TIMING) == 27 + 10
    # Without an end hold the last frame still shows the longest robot at its goal.
    timing = dataclasses.replace(TIMING, end_hold=0.0)
    count = frame_count([2.04], timing)
    frames = frame_configurations(trajectory(2.04), count, timing)
    np.testing.assert_array_equal(frames[-1], [1.0, 1.0])


def test_last_motion_frame_is_at_the_goal_where_the_times_of_the_frames_round_below_it() -> None:
    # 31.8 s after a hold of 0.5 s at 20 fps: frame 646 lies at 31.799999999999997 s.
    timing = HeroTiming(frames_per_second=20, start_hold=0.5, end_hold=0.0, ghost_fade=0.3)
    count = frame_count([31.8], timing)
    assert count == 648
    frames = frame_configurations(trajectory(31.8), count, timing)
    np.testing.assert_array_equal(frames[-1], [1.0, 1.0])
    assert ghost_opacities(31.8, count, timing, 0.34)[-1] == 0.0


def test_end_hold_is_rounded_to_whole_frames() -> None:
    timing = HeroTiming(frames_per_second=100, start_hold=0.0, end_hold=0.29, ghost_fade=0.0)
    assert frame_count([1.0], timing) == 101 + 29
    timing = dataclasses.replace(timing, end_hold=0.295)
    assert frame_count([1.0], timing) == 101 + 30


def test_configurations_rest_at_the_start_then_move_in_real_time_then_rest_at_the_goal() -> None:
    motion = trajectory(1.0)
    frames = frame_configurations(motion, 25, TIMING)

    assert frames.shape == (25, 2)
    # The start hold: frames 0 to 5 (t <= 0.5 s), exactly at the first knot.
    np.testing.assert_array_equal(frames[:6], np.zeros((6, 2)))
    # Real time: at 0.8 s the motion has run 0.3 s.
    np.testing.assert_allclose(frames[8], motion.position(0.3))
    assert 0.0 < frames[8, 0] < 1.0
    # From 1.5 s on the goal, exactly.
    np.testing.assert_array_equal(frames[15:], np.ones((10, 2)))


def test_ghost_fades_out_linearly_and_is_gone_as_the_robot_arrives() -> None:
    # The robot arrives at 0.5 + 1.0 = 1.5 s, frame 15; the fade starts 0.3 s before.
    opacities = ghost_opacities(1.0, 20, TIMING, 0.4)

    np.testing.assert_allclose(opacities[:13], 0.4)
    np.testing.assert_allclose(opacities[13:16], [0.4 * 2 / 3, 0.4 / 3, 0.0], atol=1e-12)
    np.testing.assert_array_equal(opacities[15:], 0.0)
    assert np.all(np.diff(opacities) <= 0.0)


def test_ghost_without_a_fade_is_left_out_from_the_arrival_on() -> None:
    timing = dataclasses.replace(TIMING, ghost_fade=0.0)
    opacities = ghost_opacities(1.0, 20, timing, 0.4)
    np.testing.assert_array_equal(opacities, np.where(np.arange(20) < 15, 0.4, 0.0))


POSE = CameraPose(lookat=(1.0, 2.0, 0.5), distance=3.0)
VIEW = {"azimuth": 0.7, "elevation": -0.4, "field_of_view": math.radians(45.0)}


def test_point_looked_at_lies_in_the_middle_of_the_picture_at_the_distance() -> None:
    pixels, depth = project(np.array([POSE.lookat]), POSE, **VIEW, width=200, height=100)
    np.testing.assert_allclose(pixels, [[100.0, 50.0]])
    np.testing.assert_allclose(depth, [3.0])


def test_points_to_the_right_and_up_lie_right_and_higher_in_the_picture() -> None:
    _, right, up = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    center = np.asarray(POSE.lookat)
    points = np.array([center + 0.2 * right, center + 0.2 * up])

    pixels, depth = project(points, POSE, **VIEW, width=200, height=100)

    assert pixels[0, 0] > 100.0 and pixels[0, 1] == pytest.approx(50.0)
    assert pixels[1, 1] < 50.0 and pixels[1, 0] == pytest.approx(100.0)
    np.testing.assert_allclose(depth, [3.0, 3.0])


def test_point_at_half_the_field_of_view_above_the_middle_lies_at_the_top_edge() -> None:
    forward, _, up = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    eye = np.asarray(POSE.lookat) - POSE.distance * forward
    half = VIEW["field_of_view"] / 2.0
    point = eye + 2.0 * (math.cos(half) * forward + math.sin(half) * up)

    pixels, depth = project(point[None], POSE, **VIEW, width=200, height=100)

    np.testing.assert_allclose(pixels, [[100.0, 0.0]], atol=1e-9)
    np.testing.assert_allclose(depth, [2.0 * math.cos(half)])


DEPTH = np.full((4, 6), 2.0)
BOX = np.zeros((4, 6), dtype=bool)
BOX[:, 3:] = True


def test_points_behind_a_nearer_surface_or_outside_the_picture_are_hidden() -> None:
    pixels = np.array([[0.5, 0.5], [1.5, 1.5], [1.5, 1.5], [7.0, 1.0], [-0.5, 1.0], [2.0, 2.0]])
    depth = np.array([1.5, 2.005, 2.02, 1.0, 1.0, -1.0])

    hidden, over_box = occluded(pixels, depth, DEPTH, BOX, tolerance=0.01)

    # In front; behind within the tolerance; behind; right of; left of; behind the camera.
    np.testing.assert_array_equal(hidden, [False, False, True, True, True, True])
    assert not over_box.any()


def test_visible_points_where_the_box_is_nearest_are_over_the_box() -> None:
    pixels = np.array([[3.5, 1.0], [5.9, 3.9], [4.0, 2.0], [0.0, 0.0]])
    depth = np.array([1.0, 1.9, 2.5, 1.0])

    hidden, over_box = occluded(pixels, depth, DEPTH, BOX, tolerance=0.01)

    # The third is behind the box: hidden, not over it.
    np.testing.assert_array_equal(hidden, [False, False, True, False])
    np.testing.assert_array_equal(over_box, [True, True, False, False])


def test_points_on_a_mask_are_covered_and_points_outside_the_picture_are_not() -> None:
    pixels = np.array([[3.0, 0.0], [2.99, 0.0], [6.0, 0.0], [-1.0, 0.0], [3.0, -0.1], [4.0, 1.0]])
    depth = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
    # The last lies behind the camera: its projection is mirrored.
    np.testing.assert_array_equal(
        covered(pixels, depth, BOX), [True, False, False, False, False, False]
    )


def test_samples_near_either_end_of_the_path_are_not_counted() -> None:
    path = np.column_stack([np.linspace(0.0, 1.0, 11), np.zeros(11), np.zeros(11)])
    counted = counted_samples(path, 0.15)
    np.testing.assert_array_equal(counted, [False, False, *[True] * 7, False, False])


def scores(*totals: float) -> list[ViewScore]:
    return [ViewScore(0.0, -0.5, total, 0.0, 0.0) for total in totals]


@pytest.mark.parametrize(
    ("totals", "tolerance", "index"),
    [
        # The first within the tolerance of the least, not the least.
        ((0.05, 0.04, 0.0), 0.06, 0),
        ((0.05, 0.04, 0.0), 0.045, 1),
        ((0.05, 0.04, 0.0), 0.01, 2),
        # On a tie, the first.
        ((0.3, 0.0, 0.0), 0.0, 1),
    ],
)
def test_view_picked_is_the_first_within_the_tolerance_of_the_least(
    totals: tuple, tolerance: float, index: int
) -> None:
    assert pick_view(scores(*totals), tolerance) == index


def test_score_of_a_view_is_the_sum_of_its_shares() -> None:
    score = ViewScore(azimuth=0.1, elevation=-0.5, hidden=0.1, over_box=0.02, robot_hidden=0.05)
    assert score.total == pytest.approx(0.17)


def test_grid_places_the_panels_row_by_row_with_gaps_in_their_colour(look: HeroLook) -> None:
    panels = [np.full((4, 4, 3), index, dtype=np.uint8) for index in range(6)]

    frame = compose_grid(panels, look)

    # Three columns and two rows of 4 px with 2 px between them.
    assert frame.shape == (10, 16, 3)
    gap = np.rint(255.0 * np.array(hex_to_rgb(look.gap_color))).astype(np.uint8)
    np.testing.assert_array_equal(frame[0, 4], gap)
    np.testing.assert_array_equal(frame[4, 0], gap)
    for index in range(6):
        row, column = divmod(index, 3)
        top, left = 6 * row, 6 * column
        assert np.all(frame[top : top + 4, left : left + 4] == index)


def test_panels_of_another_size_or_that_do_not_fill_whole_rows_are_refused(
    look: HeroLook,
) -> None:
    panel = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="whole rows of 3"):
        compose_grid([panel] * 4, look)
    with pytest.raises(ValueError, match="whole rows of 3"):
        compose_grid([], look)
    with pytest.raises(ValueError, match="shape"):
        compose_grid([panel, panel, np.zeros((5, 4, 3), dtype=np.uint8)], look)


def test_panel_renders_at_its_size_with_its_margin_and_an_opaque_box_of_the_look(
    look: HeroLook, render_config_data: Callable[[], dict]
) -> None:
    render = from_dict(RenderConfig, render_config_data())

    config = panel_render_config(render, look)

    assert (config.image.width, config.image.height) == (look.panel_size, look.panel_size)
    assert config.camera.auto_frame
    assert config.camera.margin == look.camera_margin
    assert config.palette.obstacle == look.box
    assert config.palette.obstacle_edge == look.box_edge
    assert config.palette.obstacle_opacity == 1.0
    assert config.lighting == render.lighting
    assert config.palette.ghost == render.palette.ghost


def test_overlays_are_the_path_without_markers_a_ring_at_the_start_and_a_marker_at_the_goal(
    look: HeroLook,
) -> None:
    path = np.column_stack([np.linspace(0.0, 1.0, 5), np.zeros(5), np.full(5, 0.5)])
    hero = type("Hero", (), {"tool_positions": path})()

    line, ring, goal = panel_overlays(hero, look)

    np.testing.assert_array_equal(line.tool_positions, path)
    assert len(line.waypoints) == 0
    assert line.color == look.path and line.radius == look.path_radius
    distances = np.linalg.norm(ring.tool_positions - path[0], axis=1)
    np.testing.assert_allclose(distances, look.start_ring_radius)
    assert ring.color == look.marks
    np.testing.assert_array_equal(goal.tool_positions, path[-1:])
    assert goal.color == look.marks and goal.radius == look.goal_radius


class FakeScorer:
    """Stands in for an offscreen renderer; the fake renderer below draws nothing."""

    def __init__(self, model: object, height: int, width: int) -> None:
        self.size = (height, width)

    def __enter__(self) -> FakeScorer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeRenderer:
    """A renderer of a scene whose depth and box masks are given per configuration."""

    def __init__(self, pictures: dict[float, tuple] | None = None) -> None:
        self.pictures = pictures or {}
        self.model = SimpleNamespace(vis=SimpleNamespace(global_=SimpleNamespace(fovy=45.0)))
        self.data = SimpleNamespace(geom_xpos=np.empty((0, 3)))
        self.views: list[tuple[float, float]] = []
        self.framed = 0

    def look_from(self, azimuth: float, elevation: float) -> None:
        self.views.append((azimuth, elevation))

    def frame(self, configurations: list, overlays: list = ()) -> CameraPose:
        self.framed += 1
        return POSE

    def robot_geoms(self) -> np.ndarray:
        return np.arange(len(self.data.geom_xpos))

    def depth_and_box(self, q: np.ndarray, scorer: object) -> tuple[np.ndarray, np.ndarray]:
        depth_image, box, centers = self.pictures[float(q[0])]
        self.data.geom_xpos = centers
        return depth_image, box


START, GOAL = (0.0, 0.0), (1.0, 0.0)
SCENE = SimpleNamespace(q_start=START, q_goal=GOAL)


def test_views_are_tried_elevation_by_elevation_and_the_camera_is_left_at_the_chosen_one(
    look: HeroLook, monkeypatch: pytest.MonkeyPatch
) -> None:
    views = HeroViews(
        azimuth_offsets=(0.0, 0.5),
        elevations=(-0.5, -0.2),
        end_distance=0.08,
        depth_tolerance=0.01,
        tolerance=0.02,
    )
    totals = iter((0.5, 0.3, 0.29, 0.6))
    monkeypatch.setattr(hero_module.mujoco, "Renderer", FakeScorer)
    monkeypatch.setattr(
        hero_module,
        "_score_view",
        lambda renderer, scorer, hero, pose, azimuth, elevation, views, size: ViewScore(
            azimuth, elevation, next(totals), 0.0, 0.0
        ),
    )
    renderer = FakeRenderer()
    hero = SimpleNamespace(scene=SCENE, tool_positions=np.zeros((3, 3)))

    chosen, all_scores = choose_view(renderer, hero, 1.0, views, look)

    tried = [(1.0, -0.5), (1.5, -0.5), (1.0, -0.2), (1.5, -0.2)]
    assert [(score.azimuth, score.elevation) for score in all_scores] == tried
    # 0.3 is within 0.02 of the least, 0.29, and comes first.
    assert (chosen.azimuth, chosen.elevation) == (1.5, -0.5)
    assert renderer.views == [*tried, (1.5, -0.5)]
    assert renderer.framed == len(tried) + 1


def picture(**cells: float) -> np.ndarray:
    """A depth image of 4 x 4 pixels, far everywhere but at cells named ``r<row>c<column>``."""
    image = np.full((4, 4), 5.0)
    for cell, value in cells.items():
        image[int(cell[1]), int(cell[3])] = value
    return image


def mask(*cells: str) -> np.ndarray:
    image = np.zeros((4, 4), dtype=bool)
    for cell in cells:
        image[int(cell[1]), int(cell[3])] = True
    return image


def test_score_counts_what_either_pose_hides_and_only_what_stays_visible_over_the_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Points are given as (column, row, depth) of the picture.
    monkeypatch.setattr(
        hero_module,
        "project",
        lambda points, pose, **view: (np.asarray(points)[:, :2], np.asarray(points)[:, 2]),
    )
    # The ends of the path and three samples between them: a hidden at the goal only,
    # b at the start only, c over the box at the start but hidden at the goal.
    path = np.array([[3.5, 3.5, 9.0], [0.5, 0.5, 2.0], [1.5, 0.5, 2.0], [2.5, 0.5, 2.0]])
    path = np.vstack([path, [[0.5, 3.5, 9.0]]])
    # At the start: one part of the robot behind the box, one in front of it on the
    # box's pixel. At the goal: neither on the box.
    start_centers = np.array([[3.5, 3.5, 3.0], [3.5, 2.5, 1.5]])
    goal_centers = np.array([[0.5, 3.5, 3.0], [1.5, 3.5, 3.0]])
    renderer = FakeRenderer(
        {
            START[0]: (
                picture(r0c1=1.0, r0c2=3.0, r3c3=2.0, r2c3=2.0),
                mask("r0c2", "r3c3", "r2c3"),
                start_centers,
            ),
            # At the goal the robot's own surface lies in front of one part: not the box.
            GOAL[0]: (picture(r0c0=1.0, r0c2=1.0, r3c0=1.0), mask(), goal_centers),
        }
    )
    hero = SimpleNamespace(scene=SCENE, tool_positions=path)
    views = HeroViews(
        azimuth_offsets=(0.0,),
        elevations=(-0.5,),
        end_distance=0.5,
        depth_tolerance=0.01,
        tolerance=0.0,
    )

    score = hero_module._score_view(renderer, None, hero, POSE, 0.3, -0.5, views, 4)

    assert (score.azimuth, score.elevation) == (0.3, -0.5)
    assert score.hidden == pytest.approx(1.0)
    assert score.over_box == 0.0
    # One of the four parts: the one behind the box at the start.
    assert score.robot_hidden == pytest.approx(0.25)


def test_score_counts_a_sample_over_the_box_that_no_pose_hides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        hero_module,
        "project",
        lambda points, pose, **view: (np.asarray(points)[:, :2], np.asarray(points)[:, 2]),
    )
    path = np.array([[3.5, 3.5, 9.0], [2.5, 0.5, 2.0], [1.5, 1.5, 2.0], [0.5, 3.5, 9.0]])
    none = np.empty((0, 3))
    renderer = FakeRenderer(
        {
            START[0]: (picture(r0c2=3.0), mask("r0c2"), none),
            GOAL[0]: (picture(), mask(), none),
        }
    )
    hero = SimpleNamespace(scene=SCENE, tool_positions=path)
    views = HeroViews((0.0,), (-0.5,), end_distance=0.5, depth_tolerance=0.01, tolerance=0.0)

    score = hero_module._score_view(renderer, None, hero, POSE, 0.3, -0.5, views, 4)

    assert score.hidden == 0.0
    assert score.over_box == pytest.approx(0.5)
    # A robot without parts that are drawn has none behind the box.
    assert score.robot_hidden == 0.0


def test_score_of_several_paths_holds_the_largest_share_of_any_and_the_size_of_the_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes = []

    def project(points: np.ndarray, pose: CameraPose, **view: float) -> tuple:
        sizes.append((view["width"], view["height"]))
        return np.asarray(points)[:, :2], np.asarray(points)[:, 2]

    monkeypatch.setattr(hero_module, "project", project)
    # One path with a sample over the box and one free; the other with a sample
    # hidden behind a surface that is not the box, and one free.
    over = np.array([[3.5, 3.5, 9.0], [2.5, 0.5, 2.0], [1.5, 1.5, 2.0], [0.5, 3.5, 9.0]])
    hidden = np.array([[3.5, 3.5, 9.0], [0.5, 0.5, 4.0], [1.5, 2.5, 2.0], [0.5, 3.5, 9.0]])
    none = np.empty((0, 3))
    renderer = FakeRenderer(
        {
            START[0]: (picture(r0c2=3.0, r0c0=1.0), mask("r0c2"), none),
            GOAL[0]: (picture(), mask(), none),
        }
    )

    score = hero_module.score_view(
        renderer, None, SCENE, [over, hidden], POSE, (0.3, -0.5), (0.5, 0.01), (6, 4)
    )

    assert score.hidden == pytest.approx(0.5)
    assert score.over_box == pytest.approx(0.5)
    # Width and height reach the projection as they are given.
    assert set(sizes) == {(6, 4)}
    alone = hero_module.score_view(
        renderer, None, SCENE, [over], POSE, (0.3, -0.5), (0.5, 0.01), (6, 4)
    )
    assert (alone.hidden, alone.over_box) == (0.0, pytest.approx(0.5))
