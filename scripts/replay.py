"""Renders scenes with a planned path, as images, frame sequences or in a window.

For every scene seed the scene is generated from the scene config, a path is
searched with RRT-Connect and shortened by shortcut and prune (both without a
time limit, so what a picture shows is a pure function of its seeds), and the
path gets the post-processing of every method: a spline, and a timed
trajectory along it. The scene is drawn: the robot at the start, a
see-through ghost of the robot at the goal, the box, the floor, and the tool
path of the spline as a line, with the waypoints of the path after shortcut
and prune as markers. A ring marks the start of the path, a
filled marker its goal, and an arrow in its middle points toward the goal.
The box has lines along the edges that the camera sees.
``--raw-path`` adds the raw search path as a thin grey line, and
``--class-colors`` draws the path in the colour of its homotopy class instead
of the one path colour. The camera frames each scene on what it shows, unless
the render config sets a fixed camera.

``--direct-path`` is a diagnostic of the scene generator, which places the box
on the tool position of the configuration q(s) at a fraction s of the straight
joint-space motion from the start to the goal. It draws the tool path of that
motion as a thin dashed line, marks the tool position at q(s) on it and draws
a faint robot at q(s), and it reports for the scene: s, where the center of
the box lies from that tool position, whether the tool position is inside the
box and within the offset that the scene config allows, and the smallest
distance between the robot at q(s) and the box (zero or negative means that
they collide). What the generator rules out is written in capitals. The
generator itself asks for less than a collision at q(s): the direct motion
has to come closer to the box than the safety margin somewhere along it. The
box is drawn see-through in this mode, since the mark lies inside it.

``--evaluation-run`` draws, instead of planning, the paths that a finished run
of ``scripts/evaluate.py`` stored, of any method: the path that the method
returned and the timed trajectory that the run judged, for the scene seeds
given, with the robot, scene, collision and post-processing configs of that
run and its planner seed. Nothing is planned or post-processed again. A query
without a path is drawn as a scene without a path. ``metrics.json`` gives for
every scene what the run recorded of the query: its outcome, its planning
time and, for IL-Hybrid, the stage at which it ended.

If a path gets no timed trajectory, the scene is drawn with the path after
shortcut and prune, which has corners at its waypoints, and a warning says so:
the line that is drawn is always the curve of the motion that is played.

Modes:

* ``image``: one still image per scene, offscreen.
* ``frames``: the motion along the path as a sequence of images, offscreen.
* ``window``: the motion played in a viewer window, in a loop. Nothing is
  stored. The window draws the scene in one pass: its shadows have harder
  edges than those of the offscreen images, and an edge of the box shows
  through a ghost in front of it. The edges follow the camera when it is
  moved.
  On macOS this mode must be started with ``mjpython`` instead of ``python``,
  because the viewer has to run on the main thread there.

The motion that is played is the timed trajectory, in real time. A path
without one is played at a constant joint-space speed along its straight
segments (``playback`` in the render config), which is not a timed
trajectory; ``metrics.json`` says for every scene which of the two it shows.

The offscreen modes write a new run folder under ``runs/``: the resolved
configuration, the git commit, the environment, the images under ``figures/``
or ``frames/`` and, last, ``metrics.json`` with the outcome of every scene.
``--frames-per-second`` sets the frame rate of a motion for one run instead of
that of the render config.

``--survey-run`` writes the still images of scenes of a finished scene survey
into the folder of that survey instead of a new run: ``figures/`` with the
images and ``figures/replay.json`` with the configuration, the git commits of
the survey and of this replay, and the outcome of every scene. The robot,
scene, collision and planner configs are those that the survey stored, and
every scene is checked against the query of the survey with the same seeds:
the search must end as it did there, after as many samples and with the same
homotopy labels of its raw path. The survey counted that raw path; the line
of an image is the path after shortcut and prune and the post-processing,
which can pass the box otherwise, so ``--raw-path`` shows the counted one too.
The images are made in a work folder that becomes ``figures/`` only when all
of them and the record exist; a failure leaves the survey as it was, and a
survey that already has ``figures/`` is left as it is. ``--runs-dir`` plays no
part here.

Usage:
    python scripts/replay.py --mode image --name render_train --scene-seeds 0 1 2
        --planner-seed 0
    python scripts/replay.py --mode frames --name frames_ood
        --scenes configs/scenes/ood.yaml --scene-seeds 3 --planner-seed 0 --raw-path
    python scripts/replay.py --mode image --survey-run runs/<date>_survey_train
        --scene-seeds 4 17 --planner-seed 0
    python scripts/replay.py --mode frames --name frames_final_test_il
        --evaluation-run runs/<date>_final_test_il_n16_s0 --scene-seeds 121005
    mjpython scripts/replay.py --mode window --scene-seeds 0 --planner-seed 0
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import shutil
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from matplotlib import image as mpl_image

from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    RunError,
    create_run,
    git_state,
    stored_git_state,
    write_json,
)
from movefree.bench.stored import PATHS_FILE, StoredPathsError, read_paths
from movefree.bench.survey import QueryLogError, QueryRecord, read_queries
from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RenderConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.optim import PostProcessStatus, Trajectory
from movefree.planning import PlanStatus
from movefree.scenes import Scene, SceneGenerationError, SceneGenerator
from movefree.viz import (
    DirectMotion,
    GhostOverlay,
    PathOverlay,
    PlannedScene,
    SceneRenderer,
    direct_ghost,
    direct_motion,
    direct_path_overlay,
    plan_for_display,
    planned_path_overlay,
    playback_frames,
    raw_path_overlay,
    stored_for_display,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
FIGURES_DIR = "figures"
FRAMES_DIR = "frames"
MODES = ("image", "frames", "window")
# Config files, relative to configs/, unless the command line names others.
DEFAULT_CONFIGS = {
    "robot": (Path("robots") / "ur5e.yaml", RobotConfig),
    "scenes": (Path("scenes") / "train.yaml", SceneConfig),
    "collision": (Path("collision") / "checker.yaml", CollisionConfig),
    "planner": (Path("planners") / "rrt_connect.yaml", RRTConnectPlannerConfig),
    "postprocessing": (Path("planners") / "postprocessing.yaml", PostProcessingConfig),
    "render": (Path("viz") / "render.yaml", RenderConfig),
}
TIMED_MOTION = "timed trajectory along the spline, played in real time"
UNTIMED_MOTION = (
    "constant joint-space speed along the straight segments of the path after shortcut and "
    "prune; not a timed trajectory"
)
NO_MOTION = "none: the start at rest"
SPLINE_LINE = "spline"
PATH_LINE = "path after shortcut and prune"
SURVEY_SCRIPT = "survey_scenes.py"
REPLAY_RECORD = "replay.json"
SURVEY_QUERIES = "queries.jsonl"
# The images of a survey are made in this folder, which becomes figures/ at the end.
FIGURES_WORK_DIR = ".figures_in_progress"
# The configs that a survey stored and that decide its scenes and its searches.
SURVEY_CONFIGS = ("robot", "scenes", "collision", "planner")
EVALUATION_SCRIPT = "evaluate.py"
EVALUATION_QUERIES = "queries.jsonl"
# The configs that an evaluation run stored and that decide its scenes and its motions.
EVALUATION_CONFIGS = ("robot", "scenes", "collision", "postprocessing")

logger = logging.getLogger("replay")


class ReplayError(RuntimeError):
    """Raised when a replay cannot be started."""


def overlays_of(
    planned: PlannedScene, render: RenderConfig, with_raw_path: bool
) -> list[PathOverlay]:
    """The paths to draw for a planned scene: the planned path and, if asked, the raw one.

    Args:
        planned: The planned scene.
        render: Render config.
        with_raw_path: Also draw the raw search path.

    Returns:
        The overlays, the raw path first so that the planned one is drawn
        over it; empty if there is no path. A stored path has no raw path. The line of the planned
        path is the curve of the motion that is played: the spline if the
        path has a timed trajectory, and the path after shortcut and prune
        otherwise, also if it has a spline that could not be timed. Its
        markers are the waypoints of that path either way, and with class
        colours it has the colour of the label of that path, which is the
        label that a dataset stores.
    """
    if planned.shortened is None:
        return []
    overlays = []
    if with_raw_path and planned.raw is not None:
        overlays.append(raw_path_overlay(render, planned.raw.tool_positions))
    # A scene has one box; the label against it colours the path.
    passage = planned.shortened.passages[0] if planned.shortened.passages else None
    line = planned.shortened.tool_positions
    if planned.trajectory is not None and planned.spline_positions is not None:
        line = planned.spline_positions
    overlays.append(
        planned_path_overlay(render, line, planned.shortened.waypoint_positions, passage)
    )
    return overlays


def shown_configurations(
    planned: PlannedScene, render: RenderConfig, direct: DirectMotion | None = None
) -> list[np.ndarray]:
    """The configurations of the robot that the camera should keep in the picture.

    Args:
        planned: The planned scene.
        render: Render config; its playback decides the frames of a motion.
        direct: The direct motion of the scene, if it is drawn.

    Returns:
        The start, the goal and every frame of the playback, so that the
        robot stays in the picture also between two waypoints, and the
        configuration of the robot that is drawn on the direct motion [rad].
    """
    shown = [np.array(planned.scene.q_start), np.array(planned.scene.q_goal)]
    if direct is not None:
        shown.append(direct.configuration)
    return [*shown, *frames_of(planned, render)]


def direct_overlays(direct: DirectMotion, render: RenderConfig) -> tuple[PathOverlay, GhostOverlay]:
    """What is drawn for the direct motion of a scene.

    Args:
        direct: The direct motion.
        render: Render config.

    Returns:
        The dashed line of the motion with the mark at q(s), and the faint
        robot at q(s).
    """
    return (
        direct_path_overlay(render, direct.tool_positions, direct.tool_position),
        direct_ghost(render, direct.configuration),
    )


def direct_report(direct: DirectMotion, max_center_offset: float) -> dict[str, Any]:
    """What ``metrics.json`` says about the direct motion of a scene.

    Args:
        direct: The direct motion.
        max_center_offset: Largest offset of the tool position from the
            center of the box that the scene config allows, as a share of the
            half extents.

    Returns:
        JSON-serializable facts: ``s``, the tool position at q(s) [m], the
        offset from it to the center of the box in the world frame [m], where
        it lies in the box as fractions of the half extents along thickness,
        width and height, whether that is inside the box and within the
        configured offset, the smallest distance between the robot at q(s)
        and the box [m] and whether they collide.
    """
    return {
        "s": direct.path_fraction,
        "tool_position": direct.tool_position.tolist(),
        "box_center_from_tool_position": direct.box_offset.tolist(),
        "tool_position_in_box": direct.offset_in_box.tolist(),
        "tool_position_inside_box": direct.tool_inside_box,
        "tool_position_within_center_offset": direct.within_center_offset(max_center_offset),
        "robot_to_box_distance": direct.box_distance,
        "robot_collides_with_box": direct.collides,
    }


def direct_message(scene_seed: int, direct: DirectMotion, max_center_offset: float) -> str:
    """The line that the log holds about the direct motion of a scene.

    Args:
        scene_seed: Seed of the scene.
        direct: The direct motion.
        max_center_offset: Largest offset of the tool position from the
            center of the box that the scene config allows.

    Returns:
        ``s``, where the center of the box lies from the tool position at
        q(s), where that position lies in the box, and the distance between
        the robot at q(s) and the box. What the generator rules out is
        written in capitals: a tool position outside the box or beyond the
        configured offset, and a robot at q(s) that does not touch the box.
    """
    if not direct.tool_inside_box:
        place = "OUTSIDE the box"
    elif not direct.within_center_offset(max_center_offset):
        place = f"inside the box, BEYOND the configured offset of {max_center_offset:g}"
    else:
        place = f"inside the box, within the configured offset of {max_center_offset:g}"
    offset, in_box = direct.box_offset, direct.offset_in_box
    return (
        f"scene {scene_seed}: direct path: s = {direct.path_fraction:.3f}; box centre from "
        f"the tool position at q(s): [{offset[0]:+.4f}, {offset[1]:+.4f}, {offset[2]:+.4f}] m; "
        "tool position in the box, as fractions of the half extents along thickness, width, "
        f"height: [{in_box[0]:+.3f}, {in_box[1]:+.3f}, {in_box[2]:+.3f}] ({place}); robot at "
        f"q(s) to the box: {direct.box_distance:+.4f} m "
        f"({'collision' if direct.collides else 'NO COLLISION at q(s)'})"
    )


@dataclasses.dataclass(frozen=True)
class Drawing:
    """What is drawn for a planned scene.

    Attributes:
        overlays: The lines, in the order in which they are drawn.
        more_ghosts: See-through robots besides the ghost at the goal.
        shown: The configurations that the camera keeps in the picture [rad].
    """

    overlays: list[PathOverlay]
    more_ghosts: list[GhostOverlay]
    shown: list[np.ndarray]


def drawing_of(
    planned: PlannedScene,
    render: RenderConfig,
    *,
    with_raw_path: bool,
    direct: DirectMotion | None,
) -> Drawing:
    """Gathers what is drawn for a planned scene.

    Args:
        planned: The planned scene.
        render: Render config.
        with_raw_path: Also draw the raw search path.
        direct: The direct motion of the scene, or ``None`` if it is not drawn.

    Returns:
        The paths of ``overlays_of``; with a direct motion its dashed line
        before them, so that the planned path is drawn over it, and the faint
        robot at q(s), which the camera then keeps in the picture as well.
    """
    overlays, more_ghosts = overlays_of(planned, render, with_raw_path), []
    if direct is not None:
        line, ghost = direct_overlays(direct, render)
        overlays, more_ghosts = [line, *overlays], [ghost]
    return Drawing(overlays, more_ghosts, shown_configurations(planned, render, direct))


def still_image(
    renderer: SceneRenderer,
    planned: PlannedScene,
    overlays: Sequence[PathOverlay],
    more_ghosts: Sequence[GhostOverlay] = (),
) -> np.ndarray:
    """Draws a planned scene at rest: the robot at the start, the ghost at the goal.

    Args:
        renderer: Renderer of the scene.
        planned: The planned scene.
        overlays: Paths to draw.
        more_ghosts: Further see-through robots to draw.

    Returns:
        The image.
    """
    q_start, q_goal = np.array(planned.scene.q_start), np.array(planned.scene.q_goal)
    return renderer.render(q_start, ghost=q_goal, overlays=overlays, more_ghosts=more_ghosts)


def motion_images(
    renderer: SceneRenderer,
    planned: PlannedScene,
    render: RenderConfig,
    overlays: Sequence[PathOverlay],
    more_ghosts: Sequence[GhostOverlay] = (),
) -> Iterator[np.ndarray]:
    """Draws the frames of the motion of a planned scene, the ghost at the goal in each.

    Args:
        renderer: Renderer of the scene.
        planned: The planned scene.
        render: Render config; its playback decides the frames.
        overlays: Paths to draw.
        more_ghosts: Further see-through robots to draw.

    Yields:
        The image of every frame, from the robot at the start to the robot at the goal.
    """
    q_goal = np.array(planned.scene.q_goal)
    for q in frames_of(planned, render):
        yield renderer.render(q, ghost=q_goal, overlays=overlays, more_ghosts=more_ghosts)


def frames_of(planned: PlannedScene, render: RenderConfig) -> np.ndarray:
    """The configurations of the frames that show a planned scene in motion.

    Args:
        planned: The planned scene.
        render: Render config; its playback sets speed, frame rate and holds.

    Returns:
        The frames of the playback, shape ``(frames, dof)`` [rad]: the timed
        trajectory in real time, or without one the path after shortcut and
        prune at a constant speed, with the start and the goal at rest for
        the hold time. A scene without a path gives the start at rest, for
        the two hold times.
    """
    waypoints = np.array(planned.scene.q_start)[None, :]
    if planned.shortened is not None:
        waypoints = planned.shortened.waypoints
    return playback_frames(waypoints, render.playback, planned.trajectory)


def outcome_of(planned: PlannedScene) -> dict[str, Any]:
    """What ``metrics.json`` says about a planned scene.

    Args:
        planned: The planned scene.

    Returns:
        JSON-serializable facts: seeds, status and, for a solved scene, the
        waypoint counts, joint-space lengths [rad] and homotopy labels of the
        raw and of the shortened path, and the labels of the spline. For
        every scene: the outcome of the post-processing, the duration of the
        timed trajectory [s], which curve the line of the planned path
        follows and what kind of motion a playback of the scene shows.
    """
    outcome: dict[str, Any] = {
        "scene_seed": planned.scene.seed,
        "planner_seed": planned.planner_seed,
        "status": planned.status.value,
        "iterations": planned.iterations,
    }
    for name, path in (("raw_path", planned.raw), ("shortened_path", planned.shortened)):
        outcome[name] = None
        if path is not None:
            outcome[name] = {
                "waypoints": len(path.waypoints),
                "length": path.length,
                "passages": [passage.value for passage in path.passages],
            }
    trajectory = planned.trajectory
    outcome["spline_passages"] = (
        None
        if planned.spline_passages is None
        else [passage.value for passage in planned.spline_passages]
    )
    outcome["postprocessing"] = (
        None if planned.postprocessing is None else planned.postprocessing.value
    )
    outcome["trajectory_duration"] = None if trajectory is None else trajectory.duration
    if planned.shortened is None:
        outcome["line"], outcome["motion"] = None, NO_MOTION
    elif trajectory is None:
        outcome["line"], outcome["motion"] = PATH_LINE, UNTIMED_MOTION
    else:
        outcome["line"], outcome["motion"] = SPLINE_LINE, TIMED_MOTION
    return outcome


def survey_configs(survey_run: Path) -> dict[str, Any]:
    """Reads the configs that decide the scenes and the searches of a finished scene survey.

    Args:
        survey_run: Folder of the survey run.

    Returns:
        The robot, scene, collision and planner configs that the survey
        stored, as typed configs by their option names.

    Raises:
        ReplayError: If the folder is not a finished scene survey, or already
            has figures.
        ConfigError: If the stored configs do not match the schemas of today,
            as those of a survey of an earlier scene design do not.
    """
    try:
        stored = yaml.safe_load((survey_run / CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise ReplayError(f"cannot read the survey run {survey_run}: {err}") from err
    if not isinstance(stored, dict) or stored.get("script") != SURVEY_SCRIPT:
        raise ReplayError(f"{survey_run} is not a run of {SURVEY_SCRIPT}")
    if not (survey_run / METRICS_FILE).is_file():
        raise ReplayError(f"{survey_run} is not finished: it has no {METRICS_FILE}")
    if (survey_run / FIGURES_DIR).exists():
        raise ReplayError(
            f"{survey_run} already has {FIGURES_DIR}/; what a run holds is never overwritten"
        )
    missing = [option for option in SURVEY_CONFIGS if option not in stored]
    if missing:
        raise ReplayError(f"{survey_run} does not store its {', '.join(missing)} config")
    return {
        option: from_dict(DEFAULT_CONFIGS[option][1], stored[option], source=str(survey_run))
        for option in SURVEY_CONFIGS
    }


def survey_queries(
    survey_run: Path, scene_seeds: Sequence[int], planner_seed: int
) -> dict[int, QueryRecord]:
    """Finds the queries of a survey that the scenes of a replay repeat.

    Args:
        survey_run: Folder of the survey run.
        scene_seeds: Seeds of the scenes that are drawn.
        planner_seed: Seed of the search.

    Returns:
        The query of the survey for every scene seed, with that planner seed.

    Raises:
        ReplayError: If the log of the survey cannot be read, or the survey
            holds no query with these seeds.
    """
    try:
        queries = read_queries(survey_run / SURVEY_QUERIES)
    except QueryLogError as err:
        raise ReplayError(str(err)) from err
    stored = {(query.scene_seed, query.planner_seed): query for query in queries}
    missing = [seed for seed in scene_seeds if (seed, planner_seed) not in stored]
    if missing:
        raise ReplayError(
            f"{survey_run} holds no query of scene seed(s) {missing} with planner seed "
            f"{planner_seed}"
        )
    return {seed: stored[seed, planner_seed] for seed in scene_seeds}


def survey_mismatch(planned: PlannedScene, query: QueryRecord) -> str | None:
    """Tells how the search of a replayed scene differs from the query of its survey.

    Args:
        planned: The scene as it was planned now.
        query: The query of the survey with the same seeds.

    Returns:
        ``None`` if the search ended as in the survey, after as many samples
        and with the same homotopy labels of its raw path; otherwise what
        differs.
    """
    passages = None if planned.raw is None else tuple(p.value for p in planned.raw.passages)
    now = (planned.status.value, planned.iterations, passages)
    then = (query.status, query.iterations, query.passages)
    if now == then:
        return None
    return (
        f"the survey recorded status, samples and labels of the raw path as {then}, "
        f"the replay gives {now}"
    )


@dataclasses.dataclass(frozen=True)
class EvaluatedQuery:
    """What a run of ``scripts/evaluate.py`` holds of one query.

    Attributes:
        record: Its line of ``queries.jsonl``.
        path: The waypoints of the returned path [rad]; ``None`` without one.
        trajectory: The timed trajectory that the run judged; ``None`` without one.
    """

    record: dict[str, Any]
    path: np.ndarray | None
    trajectory: Trajectory | None


def evaluation_configs(evaluation_run: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reads the configs that decide the scenes and the motions of a finished evaluation run.

    Args:
        evaluation_run: Folder of the run of ``scripts/evaluate.py``.

    Returns:
        The robot, scene, collision and post-processing configs that the run
        stored, as typed configs by their option names; and what it measured:
        its ``method``, ``setting``, ``model`` and ``planner_seed``.

    Raises:
        ReplayError: If the folder is not a finished evaluation run, or does
            not store these configs.
        ConfigError: If the stored configs do not match the schemas of today.
    """
    try:
        stored = yaml.safe_load((evaluation_run / CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise ReplayError(f"cannot read the evaluation run {evaluation_run}: {err}") from err
    if not isinstance(stored, dict) or stored.get("script") != EVALUATION_SCRIPT:
        raise ReplayError(f"{evaluation_run} is not a run of {EVALUATION_SCRIPT}")
    if not (evaluation_run / METRICS_FILE).is_file():
        raise ReplayError(f"{evaluation_run} is not finished: it has no {METRICS_FILE}")
    missing = [option for option in EVALUATION_CONFIGS if option not in stored]
    if missing or not isinstance(stored.get("evaluation"), dict):
        raise ReplayError(
            f"{evaluation_run} does not store its {', '.join(missing) or 'evaluation'} config"
        )
    configs = {
        option: from_dict(DEFAULT_CONFIGS[option][1], stored[option], source=str(evaluation_run))
        for option in EVALUATION_CONFIGS
    }
    measured = {
        "method": stored.get("method"),
        "setting": stored.get("setting"),
        "model": stored.get("model"),
        "planner_seed": stored["evaluation"].get("planner_seed"),
    }
    if not isinstance(measured["planner_seed"], int):
        raise ReplayError(f"{evaluation_run} does not store its planner seed")
    return configs, measured


def evaluation_queries(
    evaluation_run: Path, scene_seeds: Sequence[int]
) -> dict[int, EvaluatedQuery]:
    """Finds what an evaluation run holds of the queries of some scenes.

    Args:
        evaluation_run: Folder of the run of ``scripts/evaluate.py``.
        scene_seeds: Seeds of the scenes that are drawn.

    Returns:
        The record, the path and the trajectory of the query of every scene seed.

    Raises:
        ReplayError: If the queries or the paths of the run cannot be read,
            or the run holds no query of a seed.
    """
    try:
        lines = (evaluation_run / EVALUATION_QUERIES).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        paths = read_paths(evaluation_run / PATHS_FILE)
    except (OSError, ValueError, StoredPathsError) as err:
        raise ReplayError(f"cannot read the queries of {evaluation_run}: {err}") from err
    by_seed = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("scene_seed"), int):
            raise ReplayError(f"{evaluation_run}: a query without a scene seed")
        by_seed[record["scene_seed"]] = record
    missing = [seed for seed in scene_seeds if seed not in by_seed or seed not in paths]
    if missing:
        raise ReplayError(f"{evaluation_run} holds no query of scene seed(s) {missing}")
    return {
        seed: EvaluatedQuery(by_seed[seed], paths[seed].path, paths[seed].trajectory)
        for seed in scene_seeds
    }


def evaluated_scene(
    configs: dict[str, Any], scene: Scene, query: EvaluatedQuery, planner_seed: int
) -> PlannedScene:
    """The planned scene of a stored query, for drawing.

    Raises:
        ReplayError: If the recorded outcome is not one that the planners
            give, or the stored path does not belong to the scene.
    """
    record = query.record
    try:
        status = PlanStatus(record.get("status"))
        processed = record.get("postprocessing_status")
        postprocessing = None if processed is None else PostProcessStatus(processed)
        return stored_for_display(
            configs["robot"],
            scene,
            configs["collision"],
            REPO_ROOT,
            path=query.path,
            trajectory=query.trajectory,
            status=status,
            postprocessing=postprocessing,
            planner_seed=planner_seed,
        )
    except ValueError as err:
        raise ReplayError(f"scene {scene.seed}: the stored query does not fit: {err}") from err


def evaluation_outcome(record: dict[str, Any]) -> dict[str, Any]:
    """What ``metrics.json`` repeats of the record of a stored query."""
    keys = ("success", "status", "planning_time", "stage", "path_valid", "trajectory_valid")
    return {key: record.get(key) for key in keys}


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, required=True, help="what to produce")
    parser.add_argument("--name", help="name of the run of an offscreen mode, e.g. render_train")
    for option, (default, _) in DEFAULT_CONFIGS.items():
        parser.add_argument(f"--{option}", type=Path, help=f"config file (default: {default})")
    parser.add_argument(
        "--scene-seeds", type=int, nargs="+", required=True, metavar="SEED", help="scene seeds"
    )
    parser.add_argument(
        "--planner-seed",
        type=int,
        help="seed of the search and of the shortcut; not with --evaluation-run",
    )
    parser.add_argument(
        "--raw-path", action="store_true", help="also draw the raw RRT-Connect path"
    )
    parser.add_argument(
        "--class-colors",
        action="store_true",
        help="draw the path in the colour of its homotopy class instead of the one path colour",
    )
    parser.add_argument(
        "--direct-path",
        action="store_true",
        help="diagnostic of the scene generator: also draw the straight joint-space motion "
        "from start to goal, mark the tool position at q(s) and draw a faint robot there, "
        "and report where the box lies from it",
    )
    parser.add_argument(
        "--frames-per-second",
        type=int,
        metavar="N",
        help="frames and window mode: frame rate of the motion instead of that of the "
        "render config",
    )
    parser.add_argument(
        "--survey-run",
        type=Path,
        metavar="RUN_DIR",
        help="image mode: write the images into figures/ of this finished scene survey, "
        "with its robot, scene and collision configs, instead of a new run",
    )
    parser.add_argument(
        "--evaluation-run",
        type=Path,
        metavar="RUN_DIR",
        help="image and frames mode: draw the paths and trajectories that this finished run "
        "of scripts/evaluate.py stored, with its configs and planner seed, instead of planning",
    )
    parser.add_argument(
        "--loops",
        type=int,
        help="window mode: close the window after this many playbacks "
        "(default: play until the window is closed)",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def _check_arguments(args: argparse.Namespace) -> None:
    """Checks the combination of the arguments."""
    if args.evaluation_run is None and args.planner_seed is None:
        raise ReplayError("--planner-seed is needed, unless --evaluation-run gives it")
    if any(seed < 0 for seed in args.scene_seeds) or (args.planner_seed or 0) < 0:
        raise ReplayError("seeds must not be negative")
    if len(set(args.scene_seeds)) != len(args.scene_seeds):
        raise ReplayError("--scene-seeds names a seed twice")
    if args.mode == "window":
        if len(args.scene_seeds) != 1:
            raise ReplayError("the window mode shows one scene: give one scene seed")
        if args.name is not None:
            raise ReplayError(
                "--name belongs to the offscreen modes; the window mode stores nothing"
            )
        if args.loops is not None and args.loops < 1:
            raise ReplayError("--loops must be at least 1")
    else:
        if args.loops is not None:
            raise ReplayError("--loops belongs to the window mode")
        if args.survey_run is None and args.name is None:
            raise ReplayError(f"the {args.mode} mode writes a run and needs --name")
    if args.frames_per_second is not None:
        if args.mode == "image":
            raise ReplayError("--frames-per-second belongs to a motion: the frames or window mode")
        if args.frames_per_second < 1:
            raise ReplayError("--frames-per-second must be at least 1")
    if args.evaluation_run is not None:
        if args.mode == "window":
            raise ReplayError("--evaluation-run draws images or frames: not the window mode")
        given = [
            f"--{option}"
            for option in (*EVALUATION_CONFIGS, "planner", "planner_seed")
            if getattr(args, option) is not None
        ]
        flags = [
            flag
            for flag, value in (
                ("--survey-run", args.survey_run is not None),
                ("--raw-path", args.raw_path),
                ("--direct-path", args.direct_path),
            )
            if value
        ]
        if given or flags:
            raise ReplayError(
                "--evaluation-run draws what the run stored, with its configs and planner seed: "
                f"it cannot be combined with {', '.join([*given, *flags]).replace('_', '-')}"
            )
    if args.survey_run is not None:
        if args.mode != "image":
            raise ReplayError("--survey-run takes still images: use it with the image mode")
        given = [f"--{option}" for option in SURVEY_CONFIGS if getattr(args, option) is not None]
        if args.direct_path or args.class_colors:
            raise ReplayError(
                "--survey-run takes plain images: without --direct-path and --class-colors"
            )
        if args.name is not None or given:
            raise ReplayError(
                "--survey-run writes into a survey with the configs of that survey: it cannot "
                f"be combined with --name{''.join(', ' + option for option in given)}"
            )


def _warn_if_labels_differ(scene_seed: int, planned: PlannedScene) -> None:
    """Warns if the spline that is drawn passes the box otherwise than the path does."""
    if planned.spline_passages is not None and planned.spline_passages != (
        planned.shortened.passages
    ):
        logger.warning(
            "warning: scene %d: the spline passes the obstacle %s, the path after shortcut "
            "and prune %s; labels and class colours are those of the path",
            scene_seed,
            [passage.value for passage in planned.spline_passages],
            [passage.value for passage in planned.shortened.passages],
        )


def _save(path: Path, image: np.ndarray) -> None:
    """Writes an image to a file that must not exist yet."""
    with path.open("xb") as file:
        mpl_image.imsave(file, image, format="png")


def _play_in_window(
    renderer: SceneRenderer,
    planned: PlannedScene,
    render: RenderConfig,
    overlays: Sequence[PathOverlay],
    more_ghosts: Sequence[GhostOverlay],
    loops: int | None,
) -> None:
    """Plays the motion of a planned scene in a viewer window until it is closed."""
    import mujoco.viewer  # Needs a display; imported only where a window is opened.

    q_goal = np.array(planned.scene.q_goal)
    frames = frames_of(planned, render)
    frame_time = 1.0 / render.playback.frames_per_second
    try:
        viewer = mujoco.viewer.launch_passive(
            renderer.model, renderer.data, show_left_ui=False, show_right_ui=False
        )
    except RuntimeError as err:
        raise ReplayError(f"cannot open a viewer window: {err}") from err
    with viewer:
        camera = renderer.camera()
        with viewer.lock():
            viewer.cam.type = camera.type
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
            viewer.opt.sitegroup[:] = renderer.option.sitegroup
        played = 0
        while viewer.is_running() and (loops is None or played < loops):
            for q in frames:
                if not viewer.is_running():
                    break
                shown = time.perf_counter()
                with viewer.lock():
                    renderer.set_configuration(q)
                    # Again for every frame: which edges of the box are seen depends on
                    # the camera, which can be moved in the window.
                    viewer.user_scn.ngeom = 0
                    renderer.decorate(
                        viewer.user_scn,
                        q_goal,
                        overlays,
                        camera=viewer.cam,
                        more_ghosts=more_ghosts,
                    )
                viewer.sync()
                time.sleep(max(0.0, frame_time - (time.perf_counter() - shown)))
            played += 1


def main(argv: list[str] | None = None) -> int:
    """Renders the scenes.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        _check_arguments(args)
        configs = {
            option: load_config(getattr(args, option) or CONFIGS_DIR / default, schema)
            for option, (default, schema) in DEFAULT_CONFIGS.items()
        }
        queries: dict[int, QueryRecord] = {}
        evaluated: dict[int, EvaluatedQuery] = {}
        measured: dict[str, Any] | None = None
        if args.evaluation_run is not None:
            stored_configs, measured = evaluation_configs(args.evaluation_run)
            configs |= stored_configs
            evaluated = evaluation_queries(args.evaluation_run, args.scene_seeds)
            args.planner_seed = measured["planner_seed"]
        if args.survey_run is not None:
            configs |= survey_configs(args.survey_run)
            queries = survey_queries(args.survey_run, args.scene_seeds, args.planner_seed)
        if args.frames_per_second is not None:
            playback = dataclasses.replace(
                configs["render"].playback, frames_per_second=args.frames_per_second
            )
            configs["render"] = dataclasses.replace(configs["render"], playback=playback)
        if args.class_colors:
            overlay = dataclasses.replace(configs["render"].overlay, color_path_by_class=True)
            configs["render"] = dataclasses.replace(configs["render"], overlay=overlay)
        if args.direct_path:
            palette = configs["render"].palette
            palette = dataclasses.replace(palette, obstacle_opacity=palette.direct_obstacle_opacity)
            configs["render"] = dataclasses.replace(configs["render"], palette=palette)
        generator = SceneGenerator(
            configs["robot"], configs["scenes"], configs["collision"], REPO_ROOT
        )
        run_dir = image_dir = work_dir = survey_record = None
        if args.mode != "window":
            config = {
                "script": Path(__file__).name,
                "mode": args.mode,
                "scene_seeds": args.scene_seeds,
                "planner_seed": args.planner_seed,
                "raw_path": args.raw_path,
                "direct_path": args.direct_path,
                # The searches end at the iteration limit; planner.time_limit is not applied.
                "time_limit_applied": False,
                **{option: to_data(loaded) for option, loaded in configs.items()},
            }
            if args.evaluation_run is not None:
                # Nothing is planned: the planner config plays no part.
                del config["planner"], config["time_limit_applied"]
                config["evaluation_run"] = {"run": args.evaluation_run.name, **measured}
            if args.survey_run is None:
                run_dir = create_run(
                    args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT
                )
                image_dir = run_dir / FIGURES_DIR
            else:
                code, survey_code = git_state(REPO_ROOT), stored_git_state(args.survey_run)
                survey_record = {
                    "config": config,
                    "git_commit": code.commit,
                    "work_tree_modified": code.modified,
                    "survey_git_commit": survey_code.commit,
                }
                run_dir = args.survey_run
                # Fails if another replay is at work on the survey.
                work_dir = image_dir = run_dir / FIGURES_WORK_DIR
                work_dir.mkdir()
    # Config and robot model errors are ValueErrors, and so is a scene config that the
    # generator refuses.
    except (OSError, ReplayError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    try:
        return _render(
            args, configs, generator, run_dir, image_dir, queries, survey_record, evaluated
        )
    finally:
        # Whatever went wrong on the way, a survey keeps no half-made figures.
        if work_dir is not None and work_dir.exists():
            shutil.rmtree(work_dir)


def _render(
    args: argparse.Namespace,
    configs: dict[str, Any],
    generator: SceneGenerator,
    run_dir: Path | None,
    image_dir: Path | None,
    queries: dict[int, QueryRecord],
    record_of_survey: dict[str, Any] | None,
    evaluated: dict[int, EvaluatedQuery],
) -> int:
    """Plans, or takes from an evaluation run, and draws every scene; returns the exit code."""
    robot, render = configs["robot"], configs["render"]
    outcomes = []
    for scene_seed in args.scene_seeds:
        try:
            scene, _, placement = generator.generate_with_placement(scene_seed)
        except SceneGenerationError as err:
            logger.error("error: %s", err)
            return 1
        if scene_seed in evaluated:
            try:
                planned = evaluated_scene(configs, scene, evaluated[scene_seed], args.planner_seed)
            except ReplayError as err:
                logger.error("error: %s", err)
                return 1
        else:
            planned = plan_for_display(
                robot,
                scene,
                configs["collision"],
                configs["planner"],
                REPO_ROOT,
                planner_seed=args.planner_seed,
                postprocessing=configs["postprocessing"],
            )
        outcome = outcome_of(planned)
        if scene_seed in evaluated:
            outcome["evaluation_query"] = evaluation_outcome(evaluated[scene_seed].record)
        if scene_seed in queries:
            mismatch = survey_mismatch(planned, queries[scene_seed])
            if mismatch is not None:
                logger.error(
                    "error: scene %d is not the scene of the survey: %s", scene_seed, mismatch
                )
                return 1
            query = queries[scene_seed]
            outcome["survey_query"] = {
                "status": query.status,
                "iterations": query.iterations,
                "raw_path_passages": None if query.passages is None else list(query.passages),
            }
        if planned.shortened is None and scene_seed in evaluated:
            logger.warning(
                "warning: scene %d: no path (%s in the evaluation run); it is drawn without "
                "a path and without a motion",
                scene_seed,
                planned.status.value,
            )
        elif planned.shortened is None:
            logger.warning(
                "warning: scene %d: no path (%s after %d samples); it is drawn without a "
                "path and without a motion",
                scene_seed,
                planned.status.value,
                planned.iterations,
            )
        else:
            logger.info(
                "scene %d: %s, passages %s",
                scene_seed,
                planned.status.value,
                [passage.value for passage in planned.shortened.passages],
            )
            if planned.trajectory is None:
                logger.warning(
                    "warning: scene %d: no timed trajectory (post-processing: %s); it is "
                    "drawn and played with the path after shortcut and prune",
                    scene_seed,
                    outcome["postprocessing"],
                )
            else:
                _warn_if_labels_differ(scene_seed, planned)
        direct = None
        if args.direct_path:
            direct = direct_motion(
                robot, scene, placement.path_fraction, configs["collision"], REPO_ROOT
            )
            max_center_offset = configs["scenes"].obstacle.max_center_offset
            outcome["direct_path"] = direct_report(direct, max_center_offset)
            logger.info("%s", direct_message(scene_seed, direct, max_center_offset))
        drawing = drawing_of(planned, render, with_raw_path=args.raw_path, direct=direct)
        overlays, more_ghosts = drawing.overlays, drawing.more_ghosts
        with SceneRenderer(robot, scene, render, REPO_ROOT) as renderer:
            renderer.frame(drawing.shown, overlays)
            if run_dir is None:
                try:
                    _play_in_window(renderer, planned, render, overlays, more_ghosts, args.loops)
                except ReplayError as err:
                    logger.error("error: %s", err)
                    return 1
            elif args.mode == "image":
                target = Path(FIGURES_DIR) / f"scene_{scene_seed:04d}.png"
                image_dir.mkdir(exist_ok=True)
                _save(
                    image_dir / target.name, still_image(renderer, planned, overlays, more_ghosts)
                )
                outcome["image"] = target.as_posix()
            else:
                target = Path(FRAMES_DIR) / f"scene_{scene_seed:04d}"
                (run_dir / target).mkdir(parents=True)
                count = 0
                for image in motion_images(renderer, planned, render, overlays, more_ghosts):
                    _save(run_dir / target / f"frame_{count:04d}.png", image)
                    count += 1
                outcome["frames"] = {"directory": target.as_posix(), "count": count}
        outcomes.append(outcome)

    if record_of_survey is not None:
        note = (
            "the line of an image is the path after shortcut and prune and the "
            "post-processing; the survey counted the raw search path (survey_query), "
            "which can pass the box otherwise"
        )
        write_json(
            image_dir / REPLAY_RECORD, {**record_of_survey, "note": note, "scenes": outcomes}
        )
        try:
            # The work folder becomes the figures of the survey in one step.
            image_dir.rename(run_dir / FIGURES_DIR)
        except OSError as err:
            logger.error("error: %s", err)
            return 1
        logger.info("wrote %s", run_dir / FIGURES_DIR)
    elif run_dir is not None:
        write_json(run_dir / METRICS_FILE, {"scenes": outcomes})
        logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
