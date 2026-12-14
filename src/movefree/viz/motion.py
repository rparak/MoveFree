"""What showing the result of one query needs: the frames of its motion and its path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.config import CollisionConfig, RenderConfig, RobotConfig
from movefree.planning import PlanResult
from movefree.scenes import Scene
from movefree.viz.planned import stored_for_display
from movefree.viz.playback import playback_frames
from movefree.viz.scene import PathOverlay, planned_path_overlay


@dataclass(frozen=True, eq=False)
class ResultMotion:
    """The motion of a planning result, ready to draw or to play.

    Attributes:
        frames: Configurations of the playback, shape ``(frames, dof)`` [rad]:
            the start at rest, the timed trajectory in real time, the goal at
            rest. A path without a timed trajectory is played at the constant
            speed of the render config.
        overlays: The path to draw: the tool path of the spline of the
            trajectory, or of the path itself without one, in the colour of
            the method.
        goal: Goal configuration of the query, drawn as a see-through robot [rad].
    """

    frames: np.ndarray
    overlays: tuple[PathOverlay, ...]
    goal: np.ndarray

    @property
    def shown(self) -> list[np.ndarray]:
        """The configurations that a picture of the motion must keep in view [rad]."""
        return [self.frames[0], self.goal, *self.frames]


def result_motion(
    robot: RobotConfig,
    scene: Scene,
    collision: CollisionConfig,
    render: RenderConfig,
    result: PlanResult,
    method: str,
    root: Path,
) -> ResultMotion:
    """The motion of the result of a query, as it is drawn and played.

    Nothing is planned or post-processed again: the path and the trajectory
    are those of the result.

    Args:
        robot: Robot config.
        scene: The scene of the query.
        collision: Parameters of the collision checker; its joint step sets how
            densely the tool path is sampled.
        render: Render config: the look of the path and the playback.
        result: The result of the query; it must have a path.
        method: The method that planned it, one of ``METHODS``; it colours
            the path.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The motion.

    Raises:
        ValueError: If the result has no path, or the method is not one of
            ``METHODS``.
    """
    if result.path is None:
        raise ValueError(f"the result has no path to show ({result.status.value})")
    planned = stored_for_display(
        robot,
        scene,
        collision,
        root,
        path=result.path,
        trajectory=result.trajectory,
        status=result.status,
        postprocessing=None if result.postprocessing is None else result.postprocessing.status,
        # Recorded with a stored path only; it changes nothing that is drawn or played.
        planner_seed=0,
    )
    shown = planned.shortened
    line = shown.tool_positions if planned.spline_positions is None else planned.spline_positions
    overlay = planned_path_overlay(render, line, method, None)
    frames = playback_frames(shown.waypoints, render.playback, planned.trajectory)
    return ResultMotion(frames=frames, overlays=(overlay,), goal=np.array(scene.q_goal))
