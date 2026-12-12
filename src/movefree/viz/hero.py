"""The hero animation of the README: MoveFree-IL-Hybrid on several scenes at once.

Every panel plays the stored timed trajectory of one query in real time, with
the path of the tool center point as a line, a ring at the start, a marker at
the goal and the robot at the goal as a see-through ghost, into which it moves;
the ghost fades out as the robot arrives.
All panels start together; each rests at its goal until the longest motion has
ended, and then all rest a while longer. The panels carry no text.

The camera of every panel frames its scene from the view, out of a fixed list,
that hides the least of the path: behind the robot at the start or at the goal,
behind the box, or over the box in the image, where a free path would read as
crossing it; and the least of the robot behind the box.

This module draws; the scenes and their trajectories come from
``scripts/render_hero.py``. It makes media only.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from movefree.config import HeroLook, HeroTiming, HeroViews, RenderConfig, RobotConfig
from movefree.config.viz import hex_to_rgb
from movefree.optim import Trajectory
from movefree.scenes import Scene
from movefree.viz.camera import CameraPose, camera_axes
from movefree.viz.how_it_works import dot_overlay, line_overlay, ring_overlay
from movefree.viz.scene import PathOverlay, SceneRenderer

_RGB = 3
_HALF = 0.5


@dataclass(frozen=True)
class HeroScene:
    """What one panel plays.

    Attributes:
        scene: The scene of the query.
        trajectory: The stored timed trajectory.
        tool_positions: The tool center point along the spline of the trajectory,
            shape ``(m, 3)`` [m].
    """

    scene: Scene
    trajectory: Trajectory
    tool_positions: np.ndarray


@dataclass(frozen=True)
class ViewScore:
    """How much of a path a view hides.

    Attributes:
        azimuth: Direction of view about the vertical [rad].
        elevation: Elevation of the direction of view [rad].
        hidden: Share of the counted path samples that something nearer hides.
        over_box: Share of them that are seen in front of the box.
        robot_hidden: Share of the parts of the robot, at the start and at the
            goal, whose centre the box hides.
    """

    azimuth: float
    elevation: float
    hidden: float
    over_box: float
    robot_hidden: float

    @property
    def total(self) -> float:
        """The sum of the three shares, the score of the view: lower is better."""
        return self.hidden + self.over_box + self.robot_hidden


def frame_count(durations: Sequence[float], timing: HeroTiming) -> int:
    """The number of frames of the animation.

    Args:
        durations: The durations of the trajectories [s].
        timing: Frame rate and holds.

    Returns:
        Frames up to the first one at or after the end of the longest motion,
        so that every robot is at its goal in it, then the end hold, rounded
        to whole frames (half a frame counts as one).
    """
    fps = timing.frames_per_second
    longest = max(durations)
    motion = math.ceil((timing.start_hold + longest) * fps) + 1
    # On the times of the frames, as the robots are placed: a rounding there may put
    # the last frame a hair before the end.
    while motion_times(motion, timing)[-1] < longest:
        motion += 1
    return motion + math.floor(timing.end_hold * fps + _HALF)


def motion_times(count: int, timing: HeroTiming) -> np.ndarray:
    """The time of every frame since the motions began, negative during the start hold [s]."""
    return np.arange(count) / timing.frames_per_second - timing.start_hold


def frame_configurations(trajectory: Trajectory, count: int, timing: HeroTiming) -> np.ndarray:
    """The configuration of the robot of one panel at every frame.

    Args:
        trajectory: The timed trajectory.
        count: Number of frames.
        timing: Frame rate and the hold at the start.

    Returns:
        Shape ``(count, dof)`` [rad]: the start during the hold, the trajectory
        in real time, then the goal; the start and the goal exactly.
    """
    times = motion_times(count, timing)
    knots = trajectory.spline.knots
    frames = trajectory.position(np.clip(times, 0.0, trajectory.duration))
    frames[times <= 0.0] = knots[0]
    frames[times >= trajectory.duration] = knots[-1]
    return frames


def ghost_opacities(duration: float, count: int, timing: HeroTiming, opacity: float) -> np.ndarray:
    """The opacity of the ghost at the goal of one panel at every frame.

    Args:
        duration: Duration of the panel's trajectory [s].
        count: Number of frames.
        timing: Frame rate, the hold at the start and the time of the fade.
        opacity: Opacity of the ghost before the robot reaches it.

    Returns:
        Shape ``(count,)``: ``opacity`` until the fade, then falling linearly to
        0 when the robot reaches its goal, then 0. The fade ends as the robot
        arrives: where the robot and the ghost coincide, a ghost would wash
        out the robot.
    """
    # On the times of the frames, so that the robot is at its goal from the frame on
    # in which the ghost is gone.
    left = duration - motion_times(count, timing)
    if timing.ghost_fade == 0.0:
        return np.where(left > 0.0, opacity, 0.0)
    return opacity * np.clip(left / timing.ghost_fade, 0.0, 1.0)


def project(
    points: np.ndarray,
    pose: CameraPose,
    *,
    azimuth: float,
    elevation: float,
    field_of_view: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects points into the picture of a free camera, as MuJoCo draws it.

    Args:
        points: Positions in the world frame, shape ``(n, 3)`` [m].
        pose: Where the camera looks and from how far.
        azimuth: Direction of view about the vertical [rad].
        elevation: Elevation of the direction of view [rad].
        field_of_view: Vertical field of view [rad].
        width: Width of the picture [px].
        height: Height of the picture [px].

    Returns:
        The column and row of every point, shape ``(n, 2)``, with pixel ``(i, j)``
        covering ``[i, i + 1) x [j, j + 1)`` and row 0 at the top; and the depth
        of every point along the direction of view [m].
    """
    forward, right, up = camera_axes(azimuth, elevation)
    eye = np.asarray(pose.lookat) - pose.distance * forward
    offsets = np.asarray(points, dtype=float) - eye
    depth = offsets @ forward
    focal = _HALF * height / math.tan(_HALF * field_of_view)
    columns = _HALF * width + focal * (offsets @ right) / depth
    rows = _HALF * height - focal * (offsets @ up) / depth
    return np.column_stack([columns, rows]), depth


def occluded(
    pixels: np.ndarray,
    depth: np.ndarray,
    depth_image: np.ndarray,
    box_mask: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Which points something nearer hides, and which are seen over the box.

    Args:
        pixels: Column and row of every point, shape ``(n, 2)``.
        depth: Depth of every point [m].
        depth_image: Depth of the nearest surface at every pixel, shape ``(h, w)`` [m].
        box_mask: Where the box is the nearest surface, shape ``(h, w)``.
        tolerance: Something must be this much nearer to hide a point [m].

    Returns:
        Two masks of shape ``(n,)``: hidden, which also holds for a point outside
        the picture or behind the camera; and seen in front of the box.
    """
    height, width = depth_image.shape
    columns = np.floor(pixels[:, 0]).astype(int)
    rows = np.floor(pixels[:, 1]).astype(int)
    inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height) & (depth > 0.0)
    hidden = ~inside
    over_box = np.zeros(len(depth), dtype=bool)
    at = (rows[inside], columns[inside])
    hidden[inside] = depth_image[at] < depth[inside] - tolerance
    over_box[inside] = box_mask[at] & ~hidden[inside]
    return hidden, over_box


def covered(pixels: np.ndarray, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Which points lie on a mask of the picture.

    Args:
        pixels: Column and row of every point, shape ``(n, 2)``.
        depth: Depth of every point [m].
        mask: Shape ``(h, w)``.

    Returns:
        A mask of shape ``(n,)``; a point outside the picture or behind the
        camera is not on it.
    """
    height, width = mask.shape
    columns = np.floor(pixels[:, 0]).astype(int)
    rows = np.floor(pixels[:, 1]).astype(int)
    inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height) & (depth > 0.0)
    on = np.zeros(len(pixels), dtype=bool)
    on[inside] = mask[rows[inside], columns[inside]]
    return on


def counted_samples(tool_positions: np.ndarray, end_distance: float) -> np.ndarray:
    """The path samples that count: those farther than a distance from both ends.

    Args:
        tool_positions: The path, shape ``(m, 3)`` [m].
        end_distance: Distance from the start and from the goal [m].

    Returns:
        A mask of shape ``(m,)``.
    """
    positions = np.asarray(tool_positions, dtype=float)
    to_start = np.linalg.norm(positions - positions[0], axis=1)
    to_goal = np.linalg.norm(positions - positions[-1], axis=1)
    return (to_start > end_distance) & (to_goal > end_distance)


class HeroRenderer(SceneRenderer):
    """A scene renderer whose view and ghost opacity can change, and that scores views."""

    def look_from(self, azimuth: float, elevation: float) -> None:
        """Sets the direction of view; the next ``frame`` places the camera.

        Args:
            azimuth: Direction of view about the vertical [rad].
            elevation: Elevation of the direction of view [rad].
        """
        self._render = dataclasses.replace(
            self._render,
            camera=dataclasses.replace(
                self._render.camera,
                azimuth=math.remainder(azimuth, 2.0 * math.pi),
                elevation=elevation,
            ),
        )

    @property
    def ghost_opacity(self) -> float:
        """The opacity of the ghost that ``render`` draws."""
        return self._render.palette.ghost_opacity

    @ghost_opacity.setter
    def ghost_opacity(self, opacity: float) -> None:
        self._render = dataclasses.replace(
            self._render,
            palette=dataclasses.replace(self._render.palette, ghost_opacity=opacity),
        )

    def robot_geoms(self) -> np.ndarray:
        """The geoms of the robot that are drawn: those of the bodies that are not the world."""
        model = self.model
        return np.array(
            [
                geom
                for geom in range(model.ngeom)
                if self.option.geomgroup[model.geom_group[geom]] and model.geom_bodyid[geom] != 0
            ],
            dtype=int,
        )

    def depth_and_box(
        self, q: np.ndarray, scorer: mujoco.Renderer
    ) -> tuple[np.ndarray, np.ndarray]:
        """The depth of the nearest surface and where the box is, with the robot at ``q``.

        Args:
            q: Configuration of the robot [rad].
            scorer: An offscreen renderer of this model at the size of the picture.

        Returns:
            The depth image [m] and the mask of the box, both of the picture's shape.
        """
        self.set_configuration(q)
        scorer.update_scene(self.data, self.camera(), self.option)
        scorer.enable_depth_rendering()
        try:
            depth = scorer.render().copy()
        finally:
            scorer.disable_depth_rendering()
        scorer.enable_segmentation_rendering()
        try:
            nearest = scorer.render()
        finally:
            scorer.disable_segmentation_rendering()
        model = self.model
        static = [
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == 0 and model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_PLANE
        ]
        box = (nearest[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(nearest[..., 0], static)
        return depth, box


def panel_render_config(render: RenderConfig, look: HeroLook) -> RenderConfig:
    """The render config of a panel: its size, the framing margin and the box of the look."""
    return dataclasses.replace(
        render,
        image=dataclasses.replace(render.image, width=look.panel_size, height=look.panel_size),
        camera=dataclasses.replace(render.camera, auto_frame=True, margin=look.camera_margin),
        palette=dataclasses.replace(
            render.palette, obstacle=look.box, obstacle_opacity=1.0, obstacle_edge=look.box_edge
        ),
    )


def panel_overlays(hero: HeroScene, look: HeroLook) -> list[PathOverlay]:
    """The path, the ring at the start and the marker at the goal of a panel."""
    path = hero.tool_positions
    return [
        line_overlay(path, look.path, look.path_radius),
        ring_overlay(path[0], look.marks, look.start_ring_radius, look.path_radius),
        dot_overlay(path[-1], look.marks, look.goal_radius),
    ]


def choose_view(
    renderer: HeroRenderer,
    hero: HeroScene,
    side: float,
    views: HeroViews,
    look: HeroLook,
) -> tuple[ViewScore, list[ViewScore]]:
    """Scores every view of a panel and sets the camera to the chosen one.

    Args:
        renderer: The renderer of the panel's scene.
        hero: What the panel plays.
        side: The direction across the motion, toward the robot base [rad].
        views: The views and how they are scored.
        look: The panel's look; its overlays are framed.

    Returns:
        The chosen view, the first in the order of the views (elevations in
        the outer, azimuths in the inner loop) whose score is within the
        tolerance of the least; and the scores of all views, in that order.
    """
    q_start, q_goal = np.asarray(hero.scene.q_start), np.asarray(hero.scene.q_goal)
    overlays = panel_overlays(hero, look)
    size = look.panel_size
    scores = []
    with mujoco.Renderer(renderer.model, size, size) as scorer:
        for elevation in views.elevations:
            for offset in views.azimuth_offsets:
                azimuth = math.remainder(side + offset, 2.0 * math.pi)
                renderer.look_from(azimuth, elevation)
                pose = renderer.frame([q_start, q_goal], overlays)
                scores.append(
                    _score_view(renderer, scorer, hero, pose, azimuth, elevation, views, size)
                )
    chosen = scores[pick_view(scores, views.tolerance)]
    renderer.look_from(chosen.azimuth, chosen.elevation)
    renderer.frame([q_start, q_goal], overlays)
    return chosen, scores


def pick_view(scores: Sequence[ViewScore], tolerance: float) -> int:
    """The index of the first view whose score is within a tolerance of the least.

    Args:
        scores: The scores of the views, in the order of preference.
        tolerance: How much higher a score may be than the least [share].

    Returns:
        The index of the chosen view.
    """
    least = min(score.total for score in scores)
    return next(index for index, score in enumerate(scores) if score.total <= least + tolerance)


def score_view(
    renderer: HeroRenderer,
    scorer: mujoco.Renderer,
    scene: Scene,
    tools: Sequence[np.ndarray],
    pose: CameraPose,
    view: tuple[float, float],
    tolerances: tuple[float, float],
    size: tuple[int, int],
) -> ViewScore:
    """The score of one view of a scene with one or more paths of the tool.

    Every path is scored as the hero scores its one path; the score of the view
    holds the largest share of any path that is hidden, and the largest that is
    shown over the box. The robot is scored at the start and at the goal.

    Args:
        renderer: The renderer of the scene, its camera placed for the view.
        scorer: An offscreen renderer of this model at the size of the picture.
        scene: The scene.
        tools: The tool positions along every path, each of shape ``(m, 3)`` [m].
        pose: Where the camera looks from and at.
        view: Its azimuth and elevation [rad].
        tolerances: The distance from the start and the goal within which path
            samples do not count [m], and the depth beyond which a sample
            counts as hidden [m].
        size: Width and height of the picture [px].

    Returns:
        The score of the view.
    """
    azimuth, elevation = view
    end_distance, depth_tolerance = tolerances
    width, height = size
    field_of_view = math.radians(float(renderer.model.vis.global_.fovy))

    def to_picture(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return project(
            points,
            pose,
            azimuth=azimuth,
            elevation=elevation,
            field_of_view=field_of_view,
            width=width,
            height=height,
        )

    images, robot_hidden = [], []
    for q in (scene.q_start, scene.q_goal):
        depth_image, box = renderer.depth_and_box(np.asarray(q), scorer)
        images.append((depth_image, box))
        # A part of the robot whose centre the box covers in the picture, nearer
        # to the camera than the centre.
        centers, center_depth = to_picture(renderer.data.geom_xpos[renderer.robot_geoms()])
        behind, _ = occluded(centers, center_depth, depth_image, box, depth_tolerance)
        robot_hidden.append(behind & covered(centers, center_depth, box))
    hidden_share, over_share = 0.0, 0.0
    for tool in tools:
        counted = counted_samples(tool, end_distance)
        pixels, depth = to_picture(tool)
        hidden = np.zeros(len(depth), dtype=bool)
        over_box = np.zeros(len(depth), dtype=bool)
        for depth_image, box in images:
            hides, over = occluded(pixels, depth, depth_image, box, depth_tolerance)
            hidden |= hides
            over_box |= over
        over_box &= ~hidden
        share = 1.0 / max(int(counted.sum()), 1)
        hidden_share = max(hidden_share, float(hidden[counted].sum() * share))
        over_share = max(over_share, float(over_box[counted].sum() * share))
    parts = np.concatenate(robot_hidden)
    return ViewScore(
        azimuth=azimuth,
        elevation=elevation,
        hidden=hidden_share,
        over_box=over_share,
        robot_hidden=float(parts.mean()) if len(parts) else 0.0,
    )


def _score_view(
    renderer: HeroRenderer,
    scorer: mujoco.Renderer,
    hero: HeroScene,
    pose: CameraPose,
    azimuth: float,
    elevation: float,
    views: HeroViews,
    size: int,
) -> ViewScore:
    """The score of one view of a hero panel, with the camera of the renderer placed for it."""
    return score_view(
        renderer,
        scorer,
        hero.scene,
        [hero.tool_positions],
        pose,
        (azimuth, elevation),
        (views.end_distance, views.depth_tolerance),
        (size, size),
    )


def compose_grid(panels: Sequence[np.ndarray], look: HeroLook) -> np.ndarray:
    """Puts the panels into a grid, row by row, with gaps between them.

    Args:
        panels: Panels of ``panel_size`` square, a whole number of rows.
        look: Columns, panel size, gap and its colour.

    Returns:
        The frame, ``uint8`` of shape ``(height, width, 3)``.

    Raises:
        ValueError: If a panel has another size, or they do not fill whole rows.
    """
    size, gap, columns = look.panel_size, look.gap, look.columns
    if not panels or len(panels) % columns:
        raise ValueError(f"the panels must fill whole rows of {columns}, got {len(panels)}")
    if any(panel.shape != (size, size, _RGB) for panel in panels):
        raise ValueError(f"every panel must have the shape {(size, size, _RGB)}")
    rows = len(panels) // columns
    width, height = columns * size + (columns - 1) * gap, rows * size + (rows - 1) * gap
    frame = np.empty((height, width, _RGB), dtype=np.uint8)
    frame[:] = np.rint(255.0 * np.array(hex_to_rgb(look.gap_color))).astype(np.uint8)
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        top, left = row * (size + gap), column * (size + gap)
        frame[top : top + size, left : left + size] = panel
    return frame


def open_renderers(
    robot: RobotConfig,
    heroes: Sequence[HeroScene],
    render: RenderConfig,
    look: HeroLook,
    root: Path,
) -> list[HeroRenderer]:
    """One renderer per panel, at the size of a panel; the caller closes them."""
    config = panel_render_config(render, look)
    return [HeroRenderer(robot, hero.scene, config, root) for hero in heroes]
