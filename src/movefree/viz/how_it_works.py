"""The four panels of "How it works", rendered from one scene of the final test.

The panels show, from one camera: the task (the robot at the start, the goal as a
see-through robot, the box); the one path of MoveFree-IL (MSE), with the stretch
inside the box in red; the 16 candidates of the CVAE; and the robot at the goal
with the shortest collision-free candidate, which MoveFree-IL and
MoveFree-IL-Hybrid both use, drawn over the other candidates.

This module draws; the scene, the paths and their checks come from
``scripts/render_how_it_works.py``. It makes media only.
"""

from __future__ import annotations

import dataclasses
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from movefree.config import FourPanelImage, FourPanelLook, RenderConfig, RobotConfig, SceneRuleLevel
from movefree.config.viz import FOUR_PANELS, hex_to_rgb
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, Scene
from movefree.viz.plots import plot_style
from movefree.viz.scene import PathOverlay, SceneRenderer

PNG, JPEG = "png", "jpg"
"""The formats of an image file: PNG, or JPEG for a PNG over the size budget."""

# A ring is drawn as a closed line of this many pieces.
_RING_PIECES = 48
# The image is two panels wide and two high.
_COLUMNS = 2
# Pixels per inch of the composed image: one inch is 100 px.
_DPI = 100
# The text sits this far from the edges of its panel, as a share of its width.
_INSET = 0.018
# The backing of a text: rounded, reaching this far beyond the text, in multiples of
# its font size.
_BACKING_STYLE = "round,pad=0.25"
KILO = 1000.0
"""Bytes per kilobyte, as the size budget counts them."""
_SPACE = 3
_NO_POINTS = np.empty((0, _SPACE))


@dataclass(frozen=True)
class StartFacts:
    """What the rule of a four-panel image asks of a scene before any path is drawn.

    Attributes:
        height: Height of the tool center point above the floor at the start [m].
        tool_angle: Angle between the tool axis and straight down at the start [rad].
        opposite_sides: Whether the tool center points at the start and at the
            goal lie on opposite sides of the box, along its thickness.
        box_bottom: Height of the bottom of the box [m].
    """

    height: float
    tool_angle: float
    opposite_sides: bool
    box_bottom: float


@dataclass(frozen=True)
class FourPanelPaths:
    """The paths of one scene as the panels draw them, as tool positions.

    Attributes:
        mse: The tool along the path of MoveFree-IL (MSE), densely sampled,
            shape ``(n, 3)`` [m].
        mse_inside: Which of those positions lie inside the box, shape ``(n,)``.
        candidates: The tool along every candidate of the CVAE, densely sampled,
            each of shape ``(m, 3)`` [m].
        chosen: Index of the chosen candidate.
    """

    mse: np.ndarray
    mse_inside: np.ndarray
    candidates: tuple[np.ndarray, ...]
    chosen: int

    def __post_init__(self) -> None:
        if self.mse.shape != (len(self.mse_inside), _SPACE):
            raise ValueError(
                f"the MSE path of shape {self.mse.shape} needs one inside flag per position, "
                f"got {self.mse_inside.shape}"
            )
        if not 0 <= self.chosen < len(self.candidates):
            raise ValueError(f"chosen must index one of {len(self.candidates)} candidates")


def tool_pose(
    model: mujoco.MjModel, robot: RobotModel, configuration: np.ndarray
) -> tuple[np.ndarray, float]:
    """The tool center point of a configuration and the angle of its tool from straight down.

    The tool axis is the z-axis of the tool center point site.

    Args:
        model: Model of the robot.
        robot: Binding of the robot to the model.
        configuration: Joint angles [rad].

    Returns:
        The position in the world frame [m] and the angle [rad].
    """
    data = mujoco.MjData(model)
    robot.set_configuration(data, robot.as_configuration(configuration))
    mujoco.mj_kinematics(model, data)
    site = robot.end_effector_site_id
    axis = data.site_xmat[site].reshape(3, 3)[:, 2]
    return data.site_xpos[site].copy(), math.acos(float(np.clip(-axis[2], -1.0, 1.0)))


def _box_frame(points: np.ndarray, obstacle: Obstacle) -> np.ndarray:
    """Positions in the frame of a box: its center, its thickness, width and height axes."""
    offset = np.atleast_2d(np.asarray(points, dtype=float)) - np.asarray(obstacle.position)
    cos_yaw, sin_yaw = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
    return np.column_stack(
        [
            cos_yaw * offset[:, 0] + sin_yaw * offset[:, 1],
            -sin_yaw * offset[:, 0] + cos_yaw * offset[:, 1],
            offset[:, 2],
        ]
    )


def inside_box(points: np.ndarray, obstacle: Obstacle) -> np.ndarray:
    """Which points lie inside a box, its surface included.

    Args:
        points: Positions in the world frame, shape ``(n, 3)`` [m].
        obstacle: The box.

    Returns:
        One flag per point.
    """
    half = np.asarray(obstacle.size) / 2.0
    return np.all(np.abs(_box_frame(points, obstacle)) <= half, axis=1)


def start_facts(model: mujoco.MjModel, robot: RobotModel, scene: Scene) -> StartFacts:
    """The facts of a scene that the levels of a rule ask before any path is drawn.

    Args:
        model: Model of the robot, without obstacles.
        robot: Binding of the robot to the model.
        scene: The scene, with one box.

    Returns:
        The facts.

    Raises:
        ValueError: If the scene has not exactly one box.
    """
    if len(scene.obstacles) != 1:
        raise ValueError(f"a four-panel scene has one box, got {len(scene.obstacles)}")
    (box,) = scene.obstacles
    start, angle = tool_pose(model, robot, np.asarray(scene.q_start))
    goal, _ = tool_pose(model, robot, np.asarray(scene.q_goal))
    along = _box_frame(np.stack([start, goal]), box)[:, 0]
    return StartFacts(
        height=float(start[2]),
        tool_angle=angle,
        opposite_sides=bool(along[0] * along[1] < 0.0),
        box_bottom=float(box.position[2] - box.size[2] / 2.0),
    )


def meets_level(facts: StartFacts, level: SceneRuleLevel) -> bool:
    """Whether a scene meets the conditions of a level that need no path.

    Args:
        facts: The facts of the scene.
        level: The level.

    Returns:
        Whether the start height, the tool angle, the sides and the box bottom
        meet the level; its passage is asked of the chosen path apart.
    """
    if level.start_height_max is not None and facts.height > level.start_height_max:
        return False
    if level.start_tool_angle_max is not None and facts.tool_angle > level.start_tool_angle_max:
        return False
    if level.opposite_sides and not facts.opposite_sides:
        return False
    if level.box_bottom is not None:
        low, high = level.box_bottom
        if not low <= facts.box_bottom <= high:
            return False
    return True


def inside_stretches(
    positions: np.ndarray, inside: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray]:
    """The stretches of a path inside a box, and the points where it enters and leaves.

    Args:
        positions: Dense positions along the path, shape ``(n, 3)`` [m].
        inside: Which of them lie inside the box.

    Returns:
        The runs of consecutive positions inside the box that are lines (two
        positions or more), and the first and the last position of every run,
        shape ``(2k, 3)``.
    """
    indices = np.flatnonzero(inside)
    if not len(indices):
        return [], _NO_POINTS.copy()
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    lines = [positions[run] for run in runs if len(run) >= 2]  # noqa: PLR2004 - a line
    ends = np.array([positions[run[index]] for run in runs for index in (0, -1)])
    return lines, ends


def side_azimuth(start: np.ndarray, goal: np.ndarray, obstacle: Obstacle) -> float:
    """The direction of view across the motion of a scene, toward the robot base.

    Args:
        start: Tool center point at the start [m].
        goal: Tool center point at the goal [m].
        obstacle: The box; the robot base stands at the origin.

    Returns:
        The azimuth, within [-pi, pi] [rad].
    """
    motion = np.asarray(goal[:2]) - np.asarray(start[:2])
    azimuth = math.atan2(motion[1], motion[0]) + math.pi / 2.0
    to_base = -np.asarray(obstacle.position[:2])
    if math.cos(azimuth) * to_base[0] + math.sin(azimuth) * to_base[1] < 0.0:
        azimuth += math.pi
    return math.remainder(azimuth, 2.0 * math.pi)


def line_overlay(positions: np.ndarray, color: str, radius: float) -> PathOverlay:
    """A plain line through tool positions, without markers [m]."""
    return PathOverlay(np.asarray(positions, dtype=float), _NO_POINTS, color, radius, color, radius)


def dot_overlay(position: np.ndarray, color: str, radius: float) -> PathOverlay:
    """A filled marker at one point [m]."""
    point = np.asarray(position, dtype=float)[None]
    return PathOverlay(point, point, color, radius, color, radius)


def ring_overlay(center: np.ndarray, color: str, radius: float, line_radius: float) -> PathOverlay:
    """A horizontal ring of a radius around a point [m]."""
    angles = np.linspace(0.0, 2.0 * math.pi, _RING_PIECES + 1)
    points = np.asarray(center) + radius * np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    )
    return line_overlay(points, color, line_radius)


class _SeeThroughRenderer(SceneRenderer):
    """A scene renderer that can draw the robot see-through, in the tint of the ghost.

    The robot is tinted as the ghost is: its moving bodies, in one flat colour. As
    behind a ghost, the edges of the box are left out where the see-through robot
    is nearest to the camera, so that an edge behind it does not read as in front.
    """

    see_through: float | None = None

    def render(
        self,
        q: np.ndarray,
        ghost: np.ndarray | None = None,
        overlays: Sequence[PathOverlay] = (),
    ) -> np.ndarray:
        """Draws the scene; see ``SceneRenderer.render``."""
        if self.see_through is None:
            return super().render(q, ghost, overlays)
        self.set_configuration(q)
        image, factor = self._render.image, self._render.image.supersampling
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self._model, image.height * factor, image.width * factor
            )
            # As in SceneRenderer.render: the first image of a renderer is dropped.
            self._draw(None, (), edges=False)
        picture = self._draw(ghost, overlays, edges=True)
        if self._obstacles:
            self._renderer.enable_segmentation_rendering()
            try:
                nearest = self._renderer.render()
            finally:
                self._renderer.disable_segmentation_rendering()
            # The tinted robot and a ghost are no objects of the model.
            is_tinted = (nearest[..., 0] >= 0) & (nearest[..., 1] == mujoco.mjtObj.mjOBJ_UNKNOWN)
            without_edges = self._draw(ghost, overlays, edges=False)
            picture = np.where(is_tinted[..., None], without_edges, picture)
        blocks = picture.reshape(image.height, factor, image.width, factor, picture.shape[2])
        return np.rint(blocks.mean(axis=(1, 3))).astype(np.uint8)

    def _draw(
        self, ghost: np.ndarray | None, overlays: Sequence[PathOverlay], *, edges: bool
    ) -> np.ndarray:
        if self.see_through is None:
            return super()._draw(ghost, overlays, edges=edges)
        renderer = self._renderer
        renderer.update_scene(self._data, self.camera(), self._option)
        scene = renderer.scene
        tint = np.array([*hex_to_rgb(self._render.palette.ghost), self.see_through], np.float32)
        for index in range(scene.ngeom):
            geom = scene.geoms[index]
            # The bodies that are not welded to the world, as for the ghost
            # (mjCAT_DYNAMIC): the robot without its fixed base.
            if (
                geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
                and self._model.body_weldid[self._model.geom_bodyid[geom.objid]] != 0
            ):
                geom.rgba[:] = tint
                # One flat tint, as for the ghost: no material, texture, highlight or shadow.
                geom.matid = -1
                geom.texid = -1
                geom.specular = 0.0
                geom.shininess = 0.0
                geom.reflectance = 0.0
                geom.castshadow = 0
                geom.transparent = 1
                # No object of the model, which the pass that hides the edges reads.
                geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
        self._decorate(scene, ghost, overlays, None, edges=edges)
        return renderer.render()


def render_panels(
    robot: RobotConfig,
    scene: Scene,
    paths: FourPanelPaths,
    render: RenderConfig,
    look: FourPanelLook,
    image: FourPanelImage,
    azimuth: float,
    root: Path,
) -> list[np.ndarray]:
    """Renders the four panels of a scene from one camera.

    The camera frames the robot at the start and at the goal, the box and
    every path, so that all four panels show the same view.

    Args:
        robot: Robot config.
        scene: The scene.
        paths: Its paths, as tool positions.
        render: Render config: the lights, the floor and the image quality.
        look: How the panels look; its box and size replace those of the render config.
        image: The image: its camera and whether the robot at the start is see-through.
        azimuth: Direction of view about the vertical [rad].
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The four panels, each of shape ``(panel_height, panel_width, 3)``.
    """
    look_render = dataclasses.replace(
        render,
        image=dataclasses.replace(render.image, width=look.panel_width, height=look.panel_height),
        camera=dataclasses.replace(
            render.camera,
            auto_frame=True,
            azimuth=math.remainder(azimuth, 2.0 * math.pi),
            elevation=image.elevation,
            margin=look.camera_margin,
        ),
        palette=dataclasses.replace(
            render.palette,
            obstacle=look.box,
            obstacle_opacity=look.box_opacity,
            obstacle_edge=look.box_edge,
        ),
    )
    q_start, q_goal = np.asarray(scene.q_start), np.asarray(scene.q_goal)
    start, goal = paths.mse[0], paths.mse[-1]
    marks = [
        ring_overlay(start, look.marks, look.start_ring_radius, look.path_radius),
        dot_overlay(goal, look.marks, look.goal_radius),
    ]
    mse = line_overlay(paths.mse, look.mse, look.path_radius)
    lines, ends = inside_stretches(paths.mse, paths.mse_inside)
    collision = [
        *(line_overlay(stretch, look.collision, look.collision_radius) for stretch in lines),
        *(dot_overlay(point, look.collision, look.collision_dot_radius) for point in ends),
    ]
    candidates = [
        line_overlay(tool, look.candidates, look.candidate_radius) for tool in paths.candidates
    ]
    others = [
        line_overlay(tool, look.other_candidates, look.other_radius)
        for index, tool in enumerate(paths.candidates)
        if index != paths.chosen
    ]
    chosen = line_overlay(paths.candidates[paths.chosen], look.candidates, look.chosen_radius)
    see_through = look.ghost_opacity if image.see_through_start else None
    with _SeeThroughRenderer(robot, scene, look_render, root) as renderer:
        renderer.frame([q_start, q_goal], [*candidates, mse, *marks])
        task = renderer.render(q_start, ghost=q_goal, overlays=marks)
        renderer.see_through = see_through
        mse_panel = renderer.render(q_start, overlays=[mse, *collision, *marks])
        candidates_panel = renderer.render(q_start, overlays=[*candidates, *marks])
        renderer.see_through = None
        # The chosen candidate last, over the others.
        chosen_panel = renderer.render(q_goal, overlays=[*others, *marks, chosen])
    return [task, mse_panel, candidates_panel, chosen_panel]


def compose(panels: Sequence[np.ndarray], look: FourPanelLook) -> Figure:
    """Puts four panels into a grid of two by two, with their labels and captions.

    The text is set in the dark plot style (Computer Modern), on the dark
    renders; there is no title bar.

    Args:
        panels: The four panels, all of one size.
        look: Their labels, captions and text.

    Returns:
        The figure, ``2 * panel_width`` by ``2 * panel_height`` pixels at 100 dpi.

    Raises:
        ValueError: If there are not four panels of the size of the look.
    """
    shape = (look.panel_height, look.panel_width, 3)
    if len(panels) != FOUR_PANELS or any(panel.shape != shape for panel in panels):
        raise ValueError(f"expected {FOUR_PANELS} panels of shape {shape}")
    width, height = _COLUMNS * look.panel_width, _COLUMNS * look.panel_height
    with plot_style(dark=True):
        figure = Figure(figsize=(width / _DPI, height / _DPI), dpi=_DPI)
        figure.set_layout_engine("none")
        for index, panel in enumerate(panels):
            column, row = index % _COLUMNS, index // _COLUMNS
            share = 1.0 / _COLUMNS
            axes = figure.add_axes((column * share, 1.0 - (row + 1) * share, share, share))
            axes.imshow(panel, interpolation="none")
            axes.set_axis_off()
            inset = _INSET
            backing = {
                "boxstyle": _BACKING_STYLE,
                "facecolor": look.text_background,
                "alpha": look.text_background_opacity,
                "edgecolor": "none",
            }
            if look.labels[index]:
                axes.text(
                    inset,
                    1.0 - inset * look.panel_width / look.panel_height,
                    look.labels[index],
                    transform=axes.transAxes,
                    ha="left",
                    va="top",
                    color=look.text,
                    bbox=backing,
                    fontsize=look.label_size,
                )
            axes.text(
                inset,
                inset * look.panel_width / look.panel_height,
                look.captions[index],
                transform=axes.transAxes,
                ha="left",
                va="bottom",
                color=look.text,
                bbox=backing,
                fontsize=look.caption_size,
            )
        # Drawn within the style, as the figures of the results are saved within theirs.
        FigureCanvasAgg(figure).draw()
    return figure


def encode_image(figure: Figure, look: FourPanelLook, name: str) -> tuple[str, bytes]:
    """Encodes a composed image within the size budget: PNG if it fits, else JPEG.

    Args:
        figure: The composed image.
        look: The size budget and the JPEG quality.
        name: Name of the image, for the error message.

    Returns:
        The format (``PNG`` or ``JPEG``) and the bytes of the file.

    Raises:
        ValueError: If even the JPEG is over the budget.
    """
    canvas = figure.canvas
    if not isinstance(canvas, FigureCanvasAgg):
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
    pixels = np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[..., :3])
    picture = Image.fromarray(pixels)
    budget = look.max_kilobytes * KILO
    encoded = io.BytesIO()
    picture.save(encoded, format="PNG", optimize=True)
    if len(encoded.getvalue()) <= budget:
        return PNG, encoded.getvalue()
    encoded = io.BytesIO()
    picture.save(encoded, format="JPEG", quality=look.jpeg_quality, optimize=True, subsampling=0)
    size = len(encoded.getvalue())
    if size > budget:
        raise ValueError(
            f"{name}: {size / KILO:.0f} KB at JPEG quality {look.jpeg_quality}, over the "
            f"budget of {look.max_kilobytes:g} KB"
        )
    return JPEG, encoded.getvalue()
