"""Tests of the pure parts of scripts/replay.py on hand-made planned scenes."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from movefree.bench.homotopy import Passage
from movefree.bench.stored import PathStore
from movefree.config import RenderConfig, from_dict
from movefree.optim import PathSpline, PostProcessStatus, Trajectory
from movefree.planning import PlanResult, PlanStatus
from movefree.scenes import Obstacle, Scene
from movefree.viz import DirectMotion, DisplayPath, PlannedScene

SCENE = Scene(
    q_start=(0.0, 0.0),
    q_goal=(1.0, 2.0),
    obstacles=(Obstacle(position=(0.5, 0.0, 0.5), size=(0.1, 0.2, 0.3), yaw=0.0),),
    seed=7,
)
RAW = DisplayPath(
    waypoints=np.array([[0.0, 0.0], [0.5, 0.5], [0.2, 1.5], [1.0, 2.0]]),
    length=3.0,
    tool_positions=np.array([[0.0, 0.0, 1.0], [0.3, 0.1, 1.0], [0.6, 0.2, 1.0]]),
    waypoint_positions=np.zeros((4, 3)),
    passages=(Passage.LEFT,),
)
SHORTENED = DisplayPath(
    waypoints=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]]),
    length=3.0,
    tool_positions=np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.2], [1.0, 0.0, 1.0]]),
    waypoint_positions=np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.2], [1.0, 0.0, 1.0]]),
    passages=(Passage.OVER,),
)
SOLVED = PlannedScene(SCENE, 3, PlanStatus.SUCCESS, 40, RAW, SHORTENED)
# The same scene with a post-processing: a spline whose tool path is a curve, and a
# trajectory of 2 s along it, 1 s speeding up and 1 s slowing down.
SPLINE_POSITIONS = np.array([[0.0, 0.0, 1.0], [0.25, 0.0, 1.15], [0.5, 0.0, 1.2], [1.0, 0.0, 1.0]])
TRAJECTORY = Trajectory(
    PathSpline(parameters=np.array([0.0, 2.0]), knots=np.array([[0.0, 0.0], [1.0, 2.0]])),
    np.array([0.0, 1.0, 2.0]),
    np.array([0.0, 2.0, 0.0]),
)
TIMED = dataclasses.replace(
    SOLVED,
    postprocessing=PostProcessStatus.SUCCESS,
    spline_positions=SPLINE_POSITIONS,
    trajectory=TRAJECTORY,
)
NO_SPLINE = dataclasses.replace(SOLVED, postprocessing=PostProcessStatus.NO_SPLINE)
# A spline that could not be timed: there is a curve, but no motion along it.
NOT_TIMED = dataclasses.replace(
    SOLVED,
    postprocessing=PostProcessStatus.NOT_TIMED,
    spline_positions=SPLINE_POSITIONS,
    spline_passages=(Passage.OVER,),
)
DIRECT = DirectMotion(
    path_fraction=0.5,
    configuration=np.array([0.5, 1.0]),
    tool_positions=np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 0.6], [1.0, 0.0, 1.0]]),
    tool_position=np.array([0.5, 0.0, 0.6]),
    box_offset=np.array([0.0, 0.0, -0.1]),
    offset_in_box=np.array([0.0, 0.0, 2.0 / 3.0]),
    tool_inside_box=True,
    box_distance=-0.04,
)
UNSOLVED = PlannedScene(SCENE, 3, PlanStatus.ITERATION_LIMIT, 500, None, None)


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("replay")


@pytest.fixture(scope="module")
def render(render_config_data: Callable[[], dict]) -> RenderConfig:
    return from_dict(RenderConfig, render_config_data())


def test_shortened_path_is_drawn_in_the_one_path_colour_with_direction_marks(
    script: ModuleType, render: RenderConfig
) -> None:
    (overlay,) = script.overlays_of(SOLVED, render, with_raw_path=False)

    assert overlay.color == "#8fe3a0"
    assert overlay.radius == 0.006
    assert np.array_equal(overlay.tool_positions, SHORTENED.tool_positions)
    # A marker at every waypoint, the two ends of the path included.
    assert np.array_equal(overlay.waypoints, SHORTENED.waypoint_positions)
    assert overlay.waypoints[0].tolist() == SHORTENED.tool_positions[0].tolist()
    assert overlay.waypoints[-1].tolist() == SHORTENED.tool_positions[-1].tolist()
    assert overlay.waypoint_radius == 0.02
    assert overlay.direction is not None


def test_path_is_coloured_by_the_class_of_the_shortened_path_when_asked(
    script: ModuleType, render: RenderConfig
) -> None:
    by_class = dataclasses.replace(
        render, overlay=dataclasses.replace(render.overlay, color_path_by_class=True)
    )

    (overlay,) = script.overlays_of(SOLVED, by_class, with_raw_path=False)

    # Over, the label of the shortened path; the label of the raw path, left, does not count.
    assert overlay.color == "#00a888"


def test_camera_keeps_the_start_the_goal_and_the_whole_motion_in_the_picture(
    script: ModuleType, render: RenderConfig
) -> None:
    solved = script.shown_configurations(SOLVED, render)
    unsolved = script.shown_configurations(UNSOLVED, render)

    # The two ends, then every frame of the playback: also the robot between two
    # waypoints, and at the corner of the path.
    assert [q.tolist() for q in solved[:2]] == [[0.0, 0.0], [1.0, 2.0]]
    assert np.array_equal(np.array(solved[2:]), script.frames_of(SOLVED, render))
    assert any(q == pytest.approx([0.4, 0.0]) for q in solved)
    assert any(q == pytest.approx([1.0, 0.0]) for q in solved)
    assert {tuple(q.tolist()) for q in unsolved} == {(0.0, 0.0), (1.0, 2.0)}


class RecordingRenderer:
    """Stands in for a renderer: remembers what it was asked to draw."""

    def __init__(self) -> None:
        self.drawn: list[tuple[list[float], list[float], list]] = []
        self.more_ghosts: list[list] = []

    def render(
        self, q: np.ndarray, ghost: np.ndarray, overlays: list, more_ghosts: list = ()
    ) -> str:
        self.drawn.append((q.tolist(), ghost.tolist(), list(overlays)))
        self.more_ghosts.append(list(more_ghosts))
        return f"image {len(self.drawn)}"


def test_still_image_shows_the_robot_at_the_start_and_the_ghost_at_the_goal(
    script: ModuleType,
) -> None:
    renderer, overlays = RecordingRenderer(), ["path"]

    image = script.still_image(renderer, SOLVED, overlays)

    assert image == "image 1"
    # The solid robot is the start, the ghost is the goal; never the other way round.
    assert renderer.drawn == [([0.0, 0.0], [1.0, 2.0], ["path"])]


def test_motion_runs_from_the_start_to_the_goal_with_the_ghost_at_the_goal(
    script: ModuleType, render: RenderConfig
) -> None:
    renderer = RecordingRenderer()

    images = list(script.motion_images(renderer, SOLVED, render, ["path"]))

    assert images == [f"image {number}" for number in range(1, 21)]
    robots = [robot for robot, _, _ in renderer.drawn]
    assert robots == script.frames_of(SOLVED, render).tolist()
    assert (robots[0], robots[-1]) == ([0.0, 0.0], [1.0, 2.0])
    assert all(ghost == [1.0, 2.0] for _, ghost, _ in renderer.drawn)
    assert all(overlays == ["path"] for _, _, overlays in renderer.drawn)


def test_direct_motion_is_drawn_as_a_dashed_line_with_a_mark_and_a_faint_robot(
    script: ModuleType, render: RenderConfig
) -> None:
    line, ghost = script.direct_overlays(DIRECT, render)

    assert np.array_equal(line.tool_positions, DIRECT.tool_positions)
    # One mark: the tool position at q(s).
    assert line.waypoints.tolist() == [[0.5, 0.0, 0.6]]
    assert line.dash_length == 0.03 and line.color == "#e6c86e"
    # The robot at q(s), fainter than the ghost at the goal.
    assert ghost.configuration.tolist() == [0.5, 1.0]
    assert (ghost.color, ghost.opacity) == ("#e6c86e", 0.22)
    assert ghost.opacity < render.palette.ghost_opacity


def test_robot_on_the_direct_motion_is_drawn_in_every_image_and_kept_in_the_picture(
    script: ModuleType, render: RenderConfig
) -> None:
    renderer = RecordingRenderer()

    script.still_image(renderer, SOLVED, ["path"], ["robot at q(s)"])
    list(script.motion_images(renderer, SOLVED, render, ["path"], ["robot at q(s)"]))

    assert all(ghosts == ["robot at q(s)"] for ghosts in renderer.more_ghosts)
    # Without the option nothing more is drawn.
    plain = RecordingRenderer()
    script.still_image(plain, SOLVED, ["path"])
    assert plain.more_ghosts == [[]]
    shown = script.shown_configurations(SOLVED, render, DIRECT)
    assert [0.5, 1.0] in [q.tolist() for q in shown]
    assert len(shown) == len(script.shown_configurations(SOLVED, render)) + 1


def test_report_of_the_direct_motion_says_where_the_box_lies_and_whether_it_is_hit(
    script: ModuleType,
) -> None:
    report = script.direct_report(DIRECT, 0.7)

    assert report == {
        "s": 0.5,
        "tool_position": [0.5, 0.0, 0.6],
        "box_center_from_tool_position": [0.0, 0.0, -0.1],
        "tool_position_in_box": [0.0, 0.0, 2.0 / 3.0],
        "tool_position_inside_box": True,
        "tool_position_within_center_offset": True,
        "robot_to_box_distance": -0.04,
        "robot_collides_with_box": True,
    }
    assert json.loads(json.dumps(report)) == report
    # The tool position is two thirds of a half extent from the center: too far for a
    # scene config that allows half.
    assert script.direct_report(DIRECT, 0.5)["tool_position_within_center_offset"] is False
    # Touching counts as a collision, a gap does not.
    assert dataclasses.replace(DIRECT, box_distance=0.0).collides
    assert not dataclasses.replace(DIRECT, box_distance=0.001).collides


def test_log_line_of_the_direct_motion_shouts_what_the_generator_rules_out(
    script: ModuleType,
) -> None:
    fine = script.direct_message(7, DIRECT, 0.7)
    too_far = script.direct_message(7, DIRECT, 0.5)
    outside = dataclasses.replace(
        DIRECT, offset_in_box=np.array([0.0, 1.5, 0.0]), tool_inside_box=False, box_distance=0.012
    )

    assert fine == (
        "scene 7: direct path: s = 0.500; box centre from the tool position at q(s): "
        "[+0.0000, +0.0000, -0.1000] m; tool position in the box, as fractions of the half "
        "extents along thickness, width, height: [+0.000, +0.000, +0.667] (inside the box, "
        "within the configured offset of 0.7); robot at q(s) to the box: -0.0400 m (collision)"
    )
    assert "(inside the box, BEYOND the configured offset of 0.5)" in too_far
    assert too_far.endswith("(collision)")
    wrong = script.direct_message(7, outside, 0.5)
    assert "[+0.000, +1.500, +0.000] (OUTSIDE the box)" in wrong
    assert wrong.endswith("robot at q(s) to the box: +0.0120 m (NO COLLISION at q(s))")
    # Nothing in capitals where nothing is wrong.
    assert not any(word in fine for word in ("OUTSIDE", "BEYOND", "NO COLLISION"))


def test_drawing_of_a_scene_holds_the_direct_motion_only_when_it_is_asked_for(
    script: ModuleType, render: RenderConfig
) -> None:
    plain = script.drawing_of(SOLVED, render, with_raw_path=False, direct=None)
    drawing = script.drawing_of(SOLVED, render, with_raw_path=True, direct=DIRECT)

    assert len(plain.overlays) == 1 and plain.more_ghosts == []
    assert plain.overlays[0].dash_length is None
    # The dashed line first, then the raw and the planned path, which are drawn over it.
    assert [overlay.dash_length for overlay in drawing.overlays] == [0.03, None, None]
    assert [overlay.color for overlay in drawing.overlays] == ["#e6c86e", "#8a96a8", "#8fe3a0"]
    assert drawing.overlays[0].waypoints.tolist() == [[0.5, 0.0, 0.6]]
    (ghost,) = drawing.more_ghosts
    assert ghost.configuration.tolist() == [0.5, 1.0]
    # The camera keeps the robot at q(s) in the picture.
    assert [0.5, 1.0] in [q.tolist() for q in drawing.shown]
    assert [0.5, 1.0] not in [q.tolist() for q in plain.shown]
    assert len(drawing.shown) == len(plain.shown) + 1


def test_raw_path_is_drawn_first_and_only_when_asked(
    script: ModuleType, render: RenderConfig
) -> None:
    raw, shortened = script.overlays_of(SOLVED, render, with_raw_path=True)

    # The shortened path comes last, so it is drawn over the raw one.
    assert raw.color == "#8a96a8"
    assert raw.radius == 0.0025
    assert np.array_equal(raw.tool_positions, RAW.tool_positions)
    assert len(raw.waypoints) == 0
    assert raw.direction is None
    assert shortened.color == "#8fe3a0"


def test_unsolved_scene_has_nothing_to_draw_over_it(
    script: ModuleType, render: RenderConfig
) -> None:
    assert script.overlays_of(UNSOLVED, render, with_raw_path=True) == []
    assert script.overlays_of(UNSOLVED, render, with_raw_path=False) == []


def test_frames_follow_the_shortened_path(script: ModuleType, render: RenderConfig) -> None:
    frames = script.frames_of(SOLVED, render)

    # 3 rad at 2 rad/s and 10 frames per second: 15 steps, and 2 frames at rest at each end.
    assert frames.shape == (2 + 16 + 2, 2)
    assert frames[0].tolist() == [0.0, 0.0]
    assert frames[-1].tolist() == [1.0, 2.0]
    # Through the corner of the shortened path, which the raw path does not visit.
    assert frames[2 + 5] == pytest.approx([1.0, 0.0])


def test_unsolved_scene_is_shown_at_rest_at_the_start(
    script: ModuleType, render: RenderConfig
) -> None:
    frames = script.frames_of(UNSOLVED, render)

    assert frames.tolist() == [[0.0, 0.0]] * 5


def test_line_follows_the_spline_and_the_motion_is_the_timed_trajectory(
    script: ModuleType, render: RenderConfig
) -> None:
    (overlay,) = script.overlays_of(TIMED, render, with_raw_path=False)

    # The line is the tool path of the spline; the markers stay the waypoints of the
    # path after shortcut and prune.
    assert np.array_equal(overlay.tool_positions, SPLINE_POSITIONS)
    assert np.array_equal(overlay.waypoints, SHORTENED.waypoint_positions)
    # Without a timed trajectory the line is that path itself, with its corners: also
    # when there is a spline that could not be timed, since the motion that is played
    # then follows the path and not the spline.
    for untimed in (NO_SPLINE, NOT_TIMED):
        (corners,) = script.overlays_of(untimed, render, with_raw_path=False)
        assert np.array_equal(corners.tool_positions, SHORTENED.tool_positions)
        steps = np.linalg.norm(np.diff(script.frames_of(untimed, render)[2:-2], axis=0), axis=1)
        assert steps.max() - steps.min() < 1e-9
    # The frames are the trajectory in real time, 10 frames per second for 2 s, with
    # 0.2 s at rest at each end: slow at the ends, not the constant speed of a path.
    frames = script.frames_of(TIMED, render)
    assert len(frames) == 2 + 21 + 2
    assert frames[0].tolist() == [0.0, 0.0] and frames[-1] == pytest.approx([1.0, 2.0])
    moved = np.linalg.norm(np.diff(frames[2:-2], axis=0), axis=1)
    assert moved[0] < moved[9] / 5.0 and moved[-1] < moved[10] / 5.0
    untimed = np.linalg.norm(np.diff(script.frames_of(NOT_TIMED, render)[2:-2], axis=0), axis=1)
    assert untimed.max() - untimed.min() < 1e-9


def test_outcome_lists_both_paths_of_a_solved_scene(script: ModuleType) -> None:
    outcome = script.outcome_of(SOLVED)

    assert outcome == {
        "scene_seed": 7,
        "planner_seed": 3,
        "status": "success",
        "iterations": 40,
        "raw_path": {"waypoints": 4, "length": 3.0, "passages": ["left"]},
        "shortened_path": {"waypoints": 3, "length": 3.0, "passages": ["over"]},
        "spline_passages": None,
        "postprocessing": None,
        "trajectory_duration": None,
        "line": "path after shortcut and prune",
        "motion": script.UNTIMED_MOTION,
    }
    # With a timed trajectory the outcome says so, and how long it takes.
    timed = script.outcome_of(TIMED)
    assert (timed["postprocessing"], timed["trajectory_duration"]) == ("success", 2.0)
    assert (timed["line"], timed["motion"]) == ("spline", script.TIMED_MOTION)
    assert "timed trajectory" in script.TIMED_MOTION
    assert "not a timed trajectory" in script.UNTIMED_MOTION
    # Whatever went wrong after the path was found, line and motion are those of the path.
    for failed, status in ((NO_SPLINE, "no_spline"), (NOT_TIMED, "not_timed")):
        outcome = script.outcome_of(failed)
        assert outcome["postprocessing"] == status
        assert (outcome["line"], outcome["motion"]) == (
            "path after shortcut and prune",
            script.UNTIMED_MOTION,
        )
    assert script.outcome_of(NOT_TIMED)["spline_passages"] == ["over"]
    json.dumps(outcome, allow_nan=False)


def test_outcome_of_an_unsolved_scene_has_no_paths(script: ModuleType) -> None:
    assert script.outcome_of(UNSOLVED) == {
        "scene_seed": 7,
        "planner_seed": 3,
        "status": "iteration_limit",
        "iterations": 500,
        "raw_path": None,
        "shortened_path": None,
        "spline_passages": None,
        "postprocessing": None,
        "trajectory_duration": None,
        # Every scene says what its frames show: here the robot at rest at the start.
        "line": None,
        "motion": "none: the start at rest",
    }


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--mode", "image", "--name", "x", "--frames-per-second", "20"), "belongs to a motion"),
        (("--mode", "frames", "--name", "x", "--frames-per-second", "0"), "must be at least 1"),
        (("--mode", "frames", "--survey-run", "runs/s"), "use it with the image mode"),
        (("--mode", "image", "--survey-run", "runs/s", "--name", "x"), "cannot be combined"),
        (
            ("--mode", "image", "--survey-run", "runs/s", "--scenes", "ood.yaml"),
            "cannot be combined with --name, --scenes",
        ),
        (
            ("--mode", "image", "--survey-run", "runs/s", "--planner", "p.yaml"),
            "cannot be combined with --name, --planner",
        ),
        (("--mode", "image", "--survey-run", "runs/s", "--class-colors"), "takes plain images"),
        (("--mode", "image"), "writes a run and needs --name"),
        (("--mode", "frames", "--name", "x", "--evaluation-run", "runs/e"), "cannot be combined"),
    ],
)
def test_options_that_do_not_fit_together_are_refused(
    script: ModuleType, arguments: tuple[str, ...], message: str
) -> None:
    args = script._parse_arguments([*arguments, "--scene-seeds", "0", "--planner-seed", "0"])

    with pytest.raises(script.ReplayError, match=message):
        script._check_arguments(args)


def test_frame_rate_and_survey_run_are_accepted_where_they_belong(script: ModuleType) -> None:
    seeds = ("--scene-seeds", "0", "--planner-seed", "0")
    for arguments in (
        ("--mode", "frames", "--name", "x", "--frames-per-second", "20"),
        ("--mode", "window", "--frames-per-second", "20"),
        ("--mode", "image", "--survey-run", "runs/s", "--raw-path"),
    ):
        script._check_arguments(script._parse_arguments([*arguments, *seeds]))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--mode", "window"), "not the window mode"),
        (("--mode", "frames", "--name", "x", "--raw-path"), "with --raw-path"),
        (("--mode", "frames", "--name", "x", "--direct-path"), "with --direct-path"),
        (("--mode", "image", "--name", "x", "--scenes", "ood.yaml"), "with --scenes"),
        (("--mode", "image", "--name", "x", "--postprocessing", "p.yaml"), "--postprocessing"),
        (("--mode", "image", "--survey-run", "runs/s"), "--survey-run"),
    ],
)
def test_evaluation_run_draws_what_it_stored_with_its_own_configs(
    script: ModuleType, arguments: tuple[str, ...], message: str
) -> None:
    args = script._parse_arguments([*arguments, "--evaluation-run", "runs/e", "--scene-seeds", "0"])

    with pytest.raises(script.ReplayError, match=message):
        script._check_arguments(args)


def test_planner_seed_is_needed_unless_an_evaluation_run_gives_it(script: ModuleType) -> None:
    without = script._parse_arguments(["--mode", "image", "--name", "x", "--scene-seeds", "0"])
    with pytest.raises(script.ReplayError, match="--planner-seed is needed"):
        script._check_arguments(without)

    given = ["--mode", "frames", "--name", "x", "--scene-seeds", "0", "--evaluation-run", "r"]
    script._check_arguments(script._parse_arguments(given))


def write_evaluation_run(run_dir: Path, *, script_name: str = "evaluate.py") -> None:
    """A hand-made evaluation run with a solved query of scene 4 and a failed one of scene 5."""
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(f"script: {script_name}\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    records = [
        {
            "scene_seed": 4,
            "status": "success",
            "success": True,
            "planning_time": 0.012,
            "stage": "repair",
            "path_valid": True,
            "trajectory_valid": True,
            "duration": 2.0,
        },
        {
            "scene_seed": 5,
            "status": "no_free_candidate",
            "success": False,
            "planning_time": 0.003,
            "stage": None,
            "path_valid": False,
            "trajectory_valid": None,
        },
    ]
    (run_dir / "queries.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    store = PathStore(dof=2)
    path = np.array([[0.0, 0.0], [1.0, 2.0]])
    store.add(
        4,
        PlanResult(PlanStatus.SUCCESS, path, None, 0.012, 0, None, {}, trajectory=TRAJECTORY),
    )
    store.add(5, PlanResult(PlanStatus.NO_FREE_CANDIDATE, None, None, 0.003, 0, None, {}))
    store.write(run_dir / "paths.npz")


def test_queries_of_an_evaluation_run_are_read_with_their_paths(
    script: ModuleType, tmp_path: Path
) -> None:
    run_dir = tmp_path / "evaluation"
    write_evaluation_run(run_dir)

    queries = script.evaluation_queries(run_dir, [5, 4])

    assert list(queries) == [5, 4]
    solved, failed = queries[4], queries[5]
    assert solved.record["stage"] == "repair"
    assert solved.path.tolist() == [[0.0, 0.0], [1.0, 2.0]]
    assert solved.trajectory.duration == pytest.approx(TRAJECTORY.duration)
    assert failed.path is None and failed.trajectory is None
    assert script.evaluation_outcome(solved.record) == {
        "success": True,
        "status": "success",
        "planning_time": 0.012,
        "stage": "repair",
        "path_valid": True,
        "trajectory_valid": True,
    }
    with pytest.raises(script.ReplayError, match=r"no query of scene seed\(s\) \[6\]"):
        script.evaluation_queries(run_dir, [4, 6])


def test_only_a_finished_evaluation_run_gives_its_configs(
    script: ModuleType, tmp_path: Path
) -> None:
    other = tmp_path / "survey"
    write_evaluation_run(other, script_name="survey_scenes.py")
    with pytest.raises(script.ReplayError, match="is not a run of evaluate.py"):
        script.evaluation_configs(other)

    unfinished = tmp_path / "unfinished"
    write_evaluation_run(unfinished)
    (unfinished / "metrics.json").unlink()
    with pytest.raises(script.ReplayError, match="is not finished"):
        script.evaluation_configs(unfinished)

    bare = tmp_path / "bare"
    write_evaluation_run(bare)
    with pytest.raises(script.ReplayError, match="does not store its robot"):
        script.evaluation_configs(bare)


def test_stored_path_is_drawn_without_a_raw_path(script: ModuleType, render: RenderConfig) -> None:
    stored = dataclasses.replace(TIMED, raw=None, iterations=0)

    (overlay,) = script.overlays_of(stored, render, with_raw_path=True)

    assert np.array_equal(overlay.tool_positions, SPLINE_POSITIONS)
