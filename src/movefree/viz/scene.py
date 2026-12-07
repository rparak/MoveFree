"""Renders a scene: the robot, a ghost at the goal, the box, the floor and paths.

The model that is drawn is the scene model of ``movefree.scenes`` with the
visual meshes of the robot, plus the look of the render config: a dark
background, a matte checkerboard floor that fades toward the horizon, and one
spot light from above. It is used for drawing only; collision checks never
run on it.

Drawing uses the classic MuJoCo renderer: ``mujoco.Renderer`` offscreen and
``mujoco.viewer`` in a window. Both draw an ``MjvScene``, and everything that
is not part of the model is appended to such a scene by ``SceneRenderer.decorate``:

* the ghost, by ``mujoco.mjv_addGeoms`` from a second ``MjData`` that holds the
  goal configuration, recoloured to one see-through tint; more robots can be
  drawn the same way, each in a tint of its own (``GhostOverlay``);
* a path, as capsules between neighbouring tool positions
  (``mujoco.mjv_connector``) and a sphere per waypoint (``mujoco.mjv_initGeom``);
* the direction of a path: a ring around its start, a filled marker at its
  goal and an arrow on it;
* lines along the edges of the box that the camera sees, which show its depth.

The ghost is see-through, so an edge of the box behind it would shine through
it and read as lying in front of it. An offscreen image with a ghost is
therefore put together from three passes: the scene with the edges, the scene
without them, and a pass that tells for every pixel which geom is nearest to
the camera; where a ghost is nearest, the picture without the edges is taken. A viewer
window draws one pass, so there an edge shows through a ghost in front of
it. An image is drawn larger than it is stored and averaged down, which
smooths the edges of shadows.

Units: angles in radians, lengths in meters. MuJoCo takes camera and light
angles in degrees; they are converted where they are handed over.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import mujoco
import numpy as np

from movefree.bench.homotopy import Passage
from movefree.config import RenderConfig, RobotConfig, hex_to_rgb
from movefree.robots import RobotModel
from movefree.scenes import (
    FLOOR_GEOM_NAME,
    Obstacle,
    Scene,
    build_scene_spec,
    obstacle_geom_name,
)
from movefree.viz.camera import CameraPose, camera_axes, fit_camera

_SKY_TEXTURE = "background"
_FLOOR_TEXTURE = "floor_tiles"
_FLOOR_MATERIAL = "floor"
_OBSTACLE_MATERIAL = "obstacle"
_KEY_LIGHT = "key"
# A builtin checker texture holds two by two tiles; this many pixels per tile keep the
# edge of a tile sharp close to the camera.
_TILE_PIXELS = 256
_TILES_PER_TEXTURE = 2
# A flat background needs no resolution; MuJoCo wants six square faces in one column.
_SKY_TEXTURE_WIDTH = 8
_SKY_FACES = 6
# A plane repeats a uniform texture once per 2 / texrepeat meters (measured with
# MuJoCo 4.0.1).
_PLANE_TEXTURE_PERIOD = 2.0
# Tool positions of shape (n, 3).
_POSITIONS_NDIM = 2
_SPACE = 3
# A line needs two ends.
_LINE_ENDS = 2
# Straight pieces that the ring at the start of a path is made of.
_RING_SEGMENTS = 32
# A dashed line repeats after a dash and a gap of the same length.
_DASH_PERIOD = 2
# Geoms of the direction marks: the ring, the marker at the goal and the arrow.
_MARK_GEOMS = _RING_SEGMENTS + 2
# The corners of a box, as signs along its three axes.
_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=_SPACE)))
# Pairs of corners that differ along one axis: the twelve edges of a box.
_EDGES = [
    (first, second)
    for first, second in itertools.combinations(range(len(_CORNERS)), 2)
    if np.count_nonzero(_CORNERS[first] != _CORNERS[second]) == 1
]
# The two faces that meet in an edge, each as its axis and its side of the box.
_EDGE_FACES = [
    [
        (axis, _CORNERS[first, axis])
        for axis in range(_SPACE)
        if _CORNERS[first, axis] == _CORNERS[second, axis]
    ]
    for first, second in _EDGES
]
# What a decoration says it is in a pass that tells the geoms apart: no object of the
# model. The lines along the edges of a box have a number of their own.
_DECORATION_ID = -1
_EDGE_ID = -2
_IDENTITY = np.eye(3).ravel()
_NO_SIZE = np.zeros(3)
_ORIGIN = np.zeros(3)


@dataclass(frozen=True)
class DirectionMarks:
    """Marks that show in which direction a path is travelled.

    Attributes:
        start_ring_radius: Radius of the horizontal ring around the start [m].
        goal_marker_radius: Radius of the filled marker at the goal [m].
        arrow_length: Length of the arrow in the middle of the path [m].
        arrow_radius: Radius of the shaft of the arrow [m].
        color: Colour of the marks as ``#rrggbb``.
    """

    start_ring_radius: float
    goal_marker_radius: float
    arrow_length: float
    arrow_radius: float
    color: str

    def __post_init__(self) -> None:
        hex_to_rgb(self.color)
        sizes = (
            self.start_ring_radius,
            self.goal_marker_radius,
            self.arrow_length,
            self.arrow_radius,
        )
        if not all(size > 0.0 for size in sizes):
            raise ValueError(f"the sizes of the direction marks must be positive, got {sizes}")


@dataclass(frozen=True, eq=False)
class PathOverlay:
    """A tool path that is drawn into a scene.

    Attributes:
        tool_positions: Tool positions along the path in the world frame, from
            its start to its goal, shape ``(n, 3)`` [m]. Neighbours are joined
            by straight lines, so a smooth line needs dense positions.
        waypoints: Positions of the waypoint markers, shape ``(k, 3)`` [m];
            ``k`` may be 0.
        color: Colour of the line as ``#rrggbb``.
        radius: Radius of the line [m].
        waypoint_color: Colour of the waypoint markers.
        waypoint_radius: Radius of a waypoint marker [m].
        direction: Marks of the direction of travel, or ``None`` for a line
            without them.
        dash_length: Length of a dash and of the gap after it [m], or
            ``None`` for a solid line.
    """

    tool_positions: np.ndarray
    waypoints: np.ndarray
    color: str
    radius: float
    waypoint_color: str
    waypoint_radius: float
    direction: DirectionMarks | None = None
    dash_length: float | None = None

    def __post_init__(self) -> None:
        if self.dash_length is not None and not self.dash_length > 0.0:
            raise ValueError(f"dash_length must be positive, got {self.dash_length}")
        for name in ("tool_positions", "waypoints"):
            positions = getattr(self, name)
            if positions.ndim != _POSITIONS_NDIM or positions.shape[1] != _SPACE:
                raise ValueError(f"{name} must have the shape (n, 3), got {positions.shape}")
            if not np.all(np.isfinite(positions)):
                raise ValueError(f"{name} must be finite")
        hex_to_rgb(self.color)
        hex_to_rgb(self.waypoint_color)
        if not (self.radius > 0.0 and self.waypoint_radius > 0.0):
            raise ValueError("radius and waypoint_radius must be positive")


@dataclass(frozen=True, eq=False)
class GhostOverlay:
    """A see-through robot that is drawn into a scene besides the ghost at the goal.

    Attributes:
        configuration: Configuration of the robot, one angle per joint [rad].
        color: Its one tint as ``#rrggbb``.
        opacity: Its opacity, within [0, 1].
    """

    configuration: np.ndarray
    color: str
    opacity: float

    def __post_init__(self) -> None:
        hex_to_rgb(self.color)
        if not 0.0 <= self.opacity <= 1.0:
            raise ValueError(f"opacity must lie within [0, 1], got {self.opacity}")


def path_color(render: RenderConfig, passage: Passage | None) -> str:
    """Colour of a planned path.

    Args:
        render: Render config; its palette holds the colours and its overlay
            says whether paths are coloured by class.
        passage: Homotopy label of the path, or ``None`` for a path without one.

    Returns:
        The one path colour, or the colour of the label if paths are coloured
        by class and the path has a label, as ``#rrggbb``.
    """
    if render.overlay.color_path_by_class and passage is not None:
        return getattr(render.palette.passages, passage.value)
    return render.palette.path


def planned_path_overlay(
    render: RenderConfig,
    tool_positions: np.ndarray,
    waypoints: np.ndarray,
    passage: Passage | None,
) -> PathOverlay:
    """The overlay of a planned path: a line with waypoints and the marks of its direction.

    Args:
        render: Render config.
        tool_positions: Dense tool positions along the path, from its start to
            its goal, shape ``(n, 3)`` [m].
        waypoints: Tool positions of the waypoints of the path, its two ends
            included, shape ``(k, 3)`` [m].
        passage: Homotopy label of the path, or ``None``; it colours the line
            only if the render config colours paths by class.

    Returns:
        The overlay.
    """
    overlay = render.overlay
    return PathOverlay(
        tool_positions=np.asarray(tool_positions, dtype=float),
        waypoints=np.asarray(waypoints, dtype=float),
        color=path_color(render, passage),
        radius=overlay.path_radius,
        waypoint_color=render.palette.waypoint,
        waypoint_radius=overlay.waypoint_radius,
        direction=DirectionMarks(
            start_ring_radius=overlay.start_ring_radius,
            goal_marker_radius=overlay.goal_marker_radius,
            arrow_length=overlay.arrow_length,
            arrow_radius=overlay.arrow_radius,
            color=render.palette.waypoint,
        ),
    )


def raw_path_overlay(render: RenderConfig, tool_positions: np.ndarray) -> PathOverlay:
    """The overlay of a raw search path: a thin neutral line without markers.

    Args:
        render: Render config.
        tool_positions: Dense tool positions along the path, shape ``(n, 3)`` [m].

    Returns:
        The overlay.
    """
    return PathOverlay(
        tool_positions=np.asarray(tool_positions, dtype=float),
        waypoints=np.empty((0, _SPACE)),
        color=render.palette.raw_path,
        radius=render.overlay.raw_path_radius,
        waypoint_color=render.palette.raw_path,
        waypoint_radius=render.overlay.waypoint_radius,
    )


def class_path_overlay(
    render: RenderConfig, tool_positions: np.ndarray, passage: Passage
) -> PathOverlay:
    """The overlay of a path that is shown for its homotopy class: a line in the class colour.

    For pictures that set paths of several classes next to each other, such
    as the paths of the expert around a box. The line has the colour of its
    class whatever the render config says about colouring paths, and neither
    waypoint markers nor marks of its direction.

    Args:
        render: Render config.
        tool_positions: Dense tool positions along the path, shape ``(n, 3)`` [m].
        passage: Homotopy label of the path.

    Returns:
        The overlay.
    """
    color = getattr(render.palette.passages, passage.value)
    return PathOverlay(
        tool_positions=np.asarray(tool_positions, dtype=float),
        waypoints=np.empty((0, _SPACE)),
        color=color,
        radius=render.overlay.path_radius,
        waypoint_color=color,
        waypoint_radius=render.overlay.waypoint_radius,
    )


def direct_path_overlay(
    render: RenderConfig, tool_positions: np.ndarray, mark: np.ndarray
) -> PathOverlay:
    """The overlay of the straight joint-space motion: a thin dashed line with one mark.

    Args:
        render: Render config.
        tool_positions: Dense tool positions along the motion, from the start
            to the goal, shape ``(n, 3)`` [m].
        mark: The tool position on the motion that is marked, shape ``(3,)`` [m].

    Returns:
        The overlay.
    """
    return PathOverlay(
        tool_positions=np.asarray(tool_positions, dtype=float),
        waypoints=np.asarray(mark, dtype=float)[None, :],
        color=render.palette.direct_path,
        radius=render.overlay.direct_path_radius,
        waypoint_color=render.palette.direct_path,
        waypoint_radius=render.overlay.waypoint_radius,
        dash_length=render.overlay.direct_path_dash,
    )


def direct_ghost(render: RenderConfig, configuration: np.ndarray) -> GhostOverlay:
    """The faint robot on the straight joint-space motion, in the colour of its line.

    Args:
        render: Render config.
        configuration: Configuration of the robot [rad].

    Returns:
        The ghost.
    """
    return GhostOverlay(
        configuration=np.asarray(configuration, dtype=float),
        color=render.palette.direct_path,
        opacity=render.palette.direct_ghost_opacity,
    )


def build_visual_model(
    robot: RobotConfig, obstacles: Sequence[Obstacle], root: Path, render: RenderConfig
) -> mujoco.MjModel:
    """Compiles the model of a scene for drawing.

    The geometry is that of ``movefree.scenes.build_scene_spec``, with the
    visual meshes of the robot. Added are the look of the render config: the
    background, the matte checkerboard floor with its haze, the colour of the
    boxes, the lights, and the size and quality of the offscreen image.

    Args:
        robot: Robot config.
        obstacles: Obstacles of the scene.
        root: Directory that ``robot.mjcf_path`` is relative to.
        render: Render config.

    Returns:
        The compiled model. It is for drawing only.

    Raises:
        RobotModelError: If the robot MJCF is missing.
    """
    spec = build_scene_spec(robot, obstacles, root, with_visuals=True)
    palette, lighting, floor = render.palette, render.lighting, render.floor
    background = list(hex_to_rgb(palette.background))

    # The offscreen buffer holds the image before it is averaged down.
    spec.visual.global_.offwidth = render.image.width * render.image.supersampling
    spec.visual.global_.offheight = render.image.height * render.image.supersampling
    spec.visual.global_.fovy = math.degrees(render.camera.field_of_view)
    spec.visual.quality.offsamples = render.image.antialiasing_samples
    spec.visual.quality.shadowsize = render.image.shadow_map_size
    # The headlight sits at the camera and casts no shadow: the fill light.
    spec.visual.headlight.ambient = [lighting.ambient] * 3
    spec.visual.headlight.diffuse = [lighting.fill] * 3
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    # The floor fades into the background toward the horizon, so it has no visible edge.
    spec.visual.rgba.haze = [*background, 1.0]
    spec.visual.map.haze = floor.haze
    # The shadow map covers this share of the cone of the spot light.
    spec.visual.map.shadowscale = lighting.shadow_cone

    spec.add_texture(
        name=_SKY_TEXTURE,
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=background,
        rgb2=background,
        width=_SKY_TEXTURE_WIDTH,
        height=_SKY_FACES * _SKY_TEXTURE_WIDTH,
    )
    spec.add_texture(
        name=_FLOOR_TEXTURE,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=list(hex_to_rgb(palette.floor)),
        rgb2=list(hex_to_rgb(palette.floor_alternate)),
        width=_TILES_PER_TEXTURE * _TILE_PIXELS,
        height=_TILES_PER_TEXTURE * _TILE_PIXELS,
    )
    repeat = _PLANE_TEXTURE_PERIOD / (_TILES_PER_TEXTURE * floor.tile_size)
    material = spec.add_material(
        name=_FLOOR_MATERIAL,
        texrepeat=[repeat, repeat],
        texuniform=True,
        specular=0.0,
        shininess=0.0,
    )
    textures = list(material.textures)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _FLOOR_TEXTURE
    material.textures = textures
    spec.geom(FLOOR_GEOM_NAME).material = _FLOOR_MATERIAL

    spec.add_material(
        name=_OBSTACLE_MATERIAL,
        rgba=[*hex_to_rgb(palette.obstacle), palette.obstacle_opacity],
        specular=0.0,
        shininess=0.0,
    )
    for index in range(len(obstacles)):
        spec.geom(obstacle_geom_name(index)).material = _OBSTACLE_MATERIAL

    position = np.array(lighting.key_position)
    direction = np.array(lighting.key_target) - position
    spec.worldbody.add_light(
        name=_KEY_LIGHT,
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        pos=position.tolist(),
        dir=(direction / np.linalg.norm(direction)).tolist(),
        cutoff=math.degrees(lighting.key_cutoff),
        exponent=lighting.key_exponent,
        diffuse=[lighting.key] * 3,
        specular=[lighting.key_specular] * 3,
        castshadow=True,
    )
    model = spec.compile()
    # MuJoCo gives the far end of what is drawn as a multiple of the extent of the model.
    model.vis.map.zfar = floor.view_distance / model.stat.extent
    return model


class SceneRenderer:
    """Draws one scene: offscreen into images, or into the scene of a viewer.

    Creating it compiles the visual model and needs no graphics context; the
    offscreen renderer is created with the first call of ``render``. Use it as
    a context manager, or call ``close``.
    """

    def __init__(self, robot: RobotConfig, scene: Scene, render: RenderConfig, root: Path) -> None:
        """Compiles the visual model of a scene.

        The robot is put at the start configuration of the scene, and the
        camera at the fixed place of the render config; ``frame`` moves it.

        Args:
            robot: Robot config.
            scene: The scene; its obstacles are drawn.
            render: Render config: image, camera, lights, palette.
            root: Directory that ``robot.mjcf_path`` is relative to.

        Raises:
            RobotModelError: If the robot model is missing or does not match
                the robot config.
        """
        self._render = render
        self._obstacles = tuple(scene.obstacles)
        self._model = build_visual_model(robot, scene.obstacles, root, render)
        self._robot = RobotModel.from_model(self._model, robot)
        self._data = mujoco.MjData(self._model)
        self._ghost_data = mujoco.MjData(self._model)
        # Sites are frames for computation, not part of the picture.
        self._option = mujoco.MjvOption()
        self._option.sitegroup[:] = 0
        self._renderer: mujoco.Renderer | None = None
        self._pose = CameraPose(lookat=render.camera.lookat, distance=render.camera.distance)
        self.set_configuration(np.array(scene.q_start))

    def __enter__(self) -> SceneRenderer:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def model(self) -> mujoco.MjModel:
        """The visual model of the scene."""
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        """The data that holds the configuration of the robot that is drawn."""
        return self._data

    @property
    def option(self) -> mujoco.MjvOption:
        """What of the model is drawn: the visual geoms, without sites."""
        return self._option

    def close(self) -> None:
        """Frees the offscreen renderer, if one was created."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def camera(self) -> mujoco.MjvCamera:
        """The camera of the scene, as a new free camera.

        It looks along the direction of the render config, at the point and
        from the distance of the config, or of the last call of ``frame``.
        """
        config = self._render.camera
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self._pose.lookat
        camera.distance = self._pose.distance
        camera.azimuth = math.degrees(config.azimuth)
        camera.elevation = math.degrees(config.elevation)
        return camera

    def frame(
        self, configurations: Sequence[np.ndarray], overlays: Sequence[PathOverlay] = ()
    ) -> CameraPose:
        """Points the camera at what a picture of the scene shows.

        If the render config asks for it (``camera.auto_frame``), the camera
        is placed so that the obstacles, the robot at every given
        configuration and the given paths lie inside the picture, with the
        margin of the config. Otherwise the fixed camera of the config stays.
        The robot and the obstacles are taken by the corners of the boxes
        that bound their geoms, the paths and their marks by spheres. The
        picture has the shape of the offscreen image; a viewer window of
        another shape shows more or less at its sides.

        Args:
            configurations: Configurations at which the robot is shown, for
                example the start, the goal and the waypoints of a path [rad].
            overlays: Paths that are drawn.

        Returns:
            Where the camera stands now.

        Raises:
            ValueError: If a configuration has the wrong shape or a value
                that is not finite, or there is nothing to frame: a scene
                without an obstacle, a configuration or a path.
        """
        config = self._render.camera
        if not config.auto_frame:
            return self._pose
        model = self._model
        shown = [
            geom
            for geom in range(model.ngeom)
            if self._option.geomgroup[model.geom_group[geom]]
            and model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_PLANE
        ]
        # The obstacles belong to the world body, the links of the robot to bodies that move.
        static = [geom for geom in shown if model.geom_bodyid[geom] == 0]
        moving = [geom for geom in shown if model.geom_bodyid[geom] != 0]
        centers = [self._box_corners(self._data, static)]
        for q in configurations:
            self._place(self._ghost_data, q)
            centers.append(self._box_corners(self._ghost_data, moving))
        radii = [np.zeros(len(points)) for points in centers]
        for overlay in overlays:
            centers.append(overlay.tool_positions)
            radii.append(np.full(len(overlay.tool_positions), overlay.radius))
            centers.append(overlay.waypoints)
            radii.append(np.full(len(overlay.waypoints), overlay.waypoint_radius))
            marks = overlay.direction
            if marks is not None and len(overlay.tool_positions):
                # The ring around the start and the marker at the goal.
                centers.append(overlay.tool_positions[[0, -1]])
                radii.append(
                    np.array([marks.start_ring_radius + overlay.radius, marks.goal_marker_radius])
                )
        image = self._render.image
        self._pose = fit_camera(
            np.concatenate(centers),
            np.concatenate(radii),
            azimuth=config.azimuth,
            elevation=config.elevation,
            field_of_view=config.field_of_view,
            aspect=image.width / image.height,
            margin=config.margin,
        )
        return self._pose

    def set_configuration(self, q: np.ndarray) -> None:
        """Puts the robot that is drawn into a configuration.

        Args:
            q: Joint angles, one per joint [rad].
        """
        self._place(self._data, q)

    def decorate(
        self,
        scene: mujoco.MjvScene,
        ghost: np.ndarray | None = None,
        overlays: Sequence[PathOverlay] = (),
        camera: mujoco.MjvCamera | None = None,
        more_ghosts: Sequence[GhostOverlay] = (),
    ) -> None:
        """Appends the edges of the box, the ghost and paths to a scene that MuJoCo draws.

        The scene is that of an offscreen renderer after its update, or the
        user scene of a viewer after its geoms were removed
        (``scene.ngeom = 0``).

        Of the edges of a box only those are drawn that the camera sees: the
        edges of the faces that are turned toward it. Whether something else
        stands in front of an edge is left to the renderer.

        Configurations are drawn as they are given; they are not checked
        against the joint limits or for collisions.

        Args:
            scene: Scene to append to; it must have been made for this model.
            ghost: Configuration of the see-through robot [rad], or ``None``
                for no ghost.
            overlays: Paths to draw.
            camera: The free camera that the scene is seen from, or ``None``
                for the camera of this renderer (``camera()``).
            more_ghosts: Further see-through robots, each in its own tint.

        Raises:
            ValueError: If the scene has no room for the geoms, or the
                configuration of a ghost has the wrong shape or a value that
                is not finite.
        """
        self._decorate(scene, ghost, overlays, camera, more_ghosts, edges=True)

    def _decorate(
        self,
        scene: mujoco.MjvScene,
        ghost: np.ndarray | None,
        overlays: Sequence[PathOverlay],
        camera: mujoco.MjvCamera | None,
        more_ghosts: Sequence[GhostOverlay],
        *,
        edges: bool,
    ) -> None:
        """Appends ghosts and paths to a scene and, if asked, the edges of the box."""
        if edges:
            self._add_obstacle_edges(scene, _eye(camera if camera is not None else self.camera()))
        palette = self._render.palette
        if ghost is not None:
            self._add_ghost(scene, ghost, palette.ghost, palette.ghost_opacity)
        for other in more_ghosts:
            self._add_ghost(scene, other.configuration, other.color, other.opacity)
        for overlay in overlays:
            self._add_path(scene, overlay)

    def render(
        self,
        q: np.ndarray,
        ghost: np.ndarray | None = None,
        overlays: Sequence[PathOverlay] = (),
        more_ghosts: Sequence[GhostOverlay] = (),
    ) -> np.ndarray:
        """Draws the scene offscreen.

        Args:
            q: Configuration of the robot [rad].
            ghost: Configuration of the see-through robot [rad], or ``None``.
            overlays: Paths to draw.
            more_ghosts: Further see-through robots, each in its own tint.

        Returns:
            The image, shape ``(height, width, 3)``, 8 bits per channel.

        Raises:
            ValueError: If the scene has no room for the geoms.
        """
        self.set_configuration(q)
        image, factor = self._render.image, self._render.image.supersampling
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self._model, image.height * factor, image.width * factor
            )
            # The first image of a renderer differs visibly from all later ones of the
            # same scene (seen with MuJoCo 4.0.1, in most pixels of the textured floor),
            # so one image is drawn and dropped.
            self._draw(None, (), (), edges=False)
        picture = self._draw(ghost, overlays, more_ghosts, edges=True)
        if (ghost is not None or more_ghosts) and self._obstacles:
            # The scene of the last pass is still that of the renderer: which geom is
            # nearest to the camera in every pixel. There a ghost counts as solid.
            self._renderer.enable_segmentation_rendering()
            try:
                nearest = self._renderer.render()
            finally:
                self._renderer.disable_segmentation_rendering()
            # A ghost geom keeps the number of its geom of the model, but is no object
            # of the model; decorations have negative numbers.
            is_ghost = (nearest[..., 0] >= 0) & (nearest[..., 1] == mujoco.mjtObj.mjOBJ_UNKNOWN)
            # Behind a ghost an edge would shine through and read as lying in front of it:
            # where a ghost is nearest, the picture without the edges is taken. Everywhere
            # else the edges keep their smoothed rims.
            without_edges = self._draw(ghost, overlays, more_ghosts, edges=False)
            picture = np.where(is_ghost[..., None], without_edges, picture)
        # The average of every block of factor by factor pixels.
        blocks = picture.reshape(image.height, factor, image.width, factor, picture.shape[2])
        return np.rint(blocks.mean(axis=(1, 3))).astype(np.uint8)

    def _draw(
        self,
        ghost: np.ndarray | None,
        overlays: Sequence[PathOverlay],
        more_ghosts: Sequence[GhostOverlay],
        *,
        edges: bool,
    ) -> np.ndarray:
        """One pass of the offscreen renderer, with or without the edges of the box."""
        self._renderer.update_scene(self._data, self.camera(), self._option)
        self._decorate(self._renderer.scene, ghost, overlays, None, more_ghosts, edges=edges)
        return self._renderer.render()

    def _place(self, data: mujoco.MjData, q: np.ndarray) -> None:
        """Writes a configuration into data and computes the poses of geoms and lights."""
        self._robot.set_configuration(data, self._robot.as_configuration(q))
        mujoco.mj_kinematics(self._model, data)
        mujoco.mj_camlight(self._model, data)

    def _box_corners(self, data: mujoco.MjData, geoms: Sequence[int]) -> np.ndarray:
        """The corners of the boxes that bound some geoms, in the world frame, shape ``(n, 3)``."""
        if not len(geoms):
            return np.empty((0, _SPACE))
        boxes = self._model.geom_aabb[geoms]
        # A bounding box is given by its center and its half sizes in the frame of its geom.
        local = boxes[:, None, :_SPACE] + _CORNERS[None, :, :] * boxes[:, None, _SPACE:]
        rotations = data.geom_xmat[geoms].reshape(-1, _SPACE, _SPACE)
        world = np.einsum("nij,nkj->nki", rotations, local) + data.geom_xpos[geoms][:, None, :]
        return world.reshape(-1, _SPACE)

    def _add_obstacle_edges(self, scene: mujoco.MjvScene, eye: np.ndarray) -> None:
        """Appends a line along every edge of every box that is seen from a point."""
        seen = []
        for obstacle in self._obstacles:
            cos_yaw, sin_yaw = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
            rotation = np.array(
                [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]]
            )
            center, half_size = np.array(obstacle.position), np.array(obstacle.size) / 2.0
            corners = center + (_CORNERS * half_size) @ rotation.T
            # A face is turned toward the eye if the eye is on its outer side; the box is
            # convex, so an edge is seen exactly if one of its two faces is.
            toward = (eye - center) @ rotation
            seen += [
                (corners[first], corners[second])
                for (first, second), faces in zip(_EDGES, _EDGE_FACES, strict=True)
                if any(side * toward[axis] > half_size[axis] for axis, side in faces)
            ]
        if scene.ngeom + len(seen) > scene.maxgeom:
            raise ValueError(
                f"the scene has no room for the {len(seen)} edges of the obstacles "
                f"({scene.ngeom} of {scene.maxgeom} are in use)"
            )
        color = _rgba(self._render.palette.obstacle_edge)
        radius = self._render.overlay.obstacle_edge_radius
        for start, end in seen:
            edge = self._add_connector(
                scene, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end, color
            )
            edge.objid = _EDGE_ID

    def _add_ghost(self, scene: mujoco.MjvScene, q: np.ndarray, color: str, opacity: float) -> None:
        """Appends the robot at a configuration, in one see-through tint."""
        # Asked before MuJoCo is: it would drop the geoms that do not fit with a warning
        # only. The geoms of the model are an upper bound of what is added, as long as the
        # robot is made of geoms only: tendons, skins and flexes would add more.
        if scene.ngeom + self._model.ngeom > scene.maxgeom:
            raise ValueError(
                f"the scene has no room for the ghost of up to {self._model.ngeom} geoms "
                f"({scene.ngeom} of {scene.maxgeom} are in use)"
            )
        self._place(self._ghost_data, q)
        first = scene.ngeom
        # The bodies that move, which are those of the robot; the floor and the box
        # belong to the world body and are in the scene already.
        mujoco.mjv_addGeoms(
            self._model,
            self._ghost_data,
            self._option,
            mujoco.MjvPerturb(),
            mujoco.mjtCatBit.mjCAT_DYNAMIC,
            scene,
        )
        tint = np.array([*hex_to_rgb(color), opacity], dtype=np.float32)
        for index in range(first, scene.ngeom):
            geom = scene.geoms[index]
            geom.rgba[:] = tint
            # One flat tint: no material, no texture, no highlight, no shadow.
            geom.matid = -1
            geom.texid = -1
            geom.specular = 0.0
            geom.shininess = 0.0
            geom.reflectance = 0.0
            geom.castshadow = 0
            geom.transparent = 1
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            # No object of the model, which a pass that tells the geoms apart reads; the
            # number of its geom stays.
            geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN

    def _add_path(self, scene: mujoco.MjvScene, overlay: PathOverlay) -> None:
        """Appends the line, the waypoint markers and the direction marks of a path."""
        line = _thinned(overlay.tool_positions, overlay.radius)
        marks = overlay.direction if len(line) else None
        pieces = list(zip(line[:-1], line[1:], strict=True))
        if overlay.dash_length is not None and pieces:
            # A piece belongs to a dash or to a gap by where its middle lies along the line.
            lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
            middles = np.cumsum(lengths) - lengths / 2.0
            in_dash = np.floor(middles / overlay.dash_length) % _DASH_PERIOD == 0
            pieces = [piece for piece, drawn in zip(pieces, in_dash, strict=True) if drawn]
        needed = len(pieces) + len(overlay.waypoints) + (_MARK_GEOMS if marks is not None else 0)
        if scene.ngeom + needed > scene.maxgeom:
            raise ValueError(
                f"the scene has no room for a path of {needed} geoms "
                f"({scene.ngeom} of {scene.maxgeom} are in use)"
            )
        color = _rgba(overlay.color)
        for start, end in pieces:
            self._add_connector(
                scene, mujoco.mjtGeom.mjGEOM_CAPSULE, overlay.radius, start, end, color
            )
        marker = _rgba(overlay.waypoint_color)
        size = np.array([overlay.waypoint_radius, 0.0, 0.0])
        for position in overlay.waypoints:
            self._new_decoration(scene, mujoco.mjtGeom.mjGEOM_SPHERE, size, position, marker)
        if marks is not None:
            self._add_direction_marks(scene, line, overlay.waypoints, marks, overlay.radius)

    def _add_direction_marks(
        self,
        scene: mujoco.MjvScene,
        line: np.ndarray,
        waypoints: np.ndarray,
        marks: DirectionMarks,
        radius: float,
    ) -> None:
        """Appends a ring at the start of a line, a marker at its end and an arrow between."""
        color = _rgba(marks.color)
        # A horizontal ring around the start: an ellipse from every direction of view
        # but straight from the side.
        angles = np.linspace(0.0, 2.0 * math.pi, _RING_SEGMENTS + 1)
        ring = line[0] + marks.start_ring_radius * np.column_stack(
            [np.cos(angles), np.sin(angles), np.zeros_like(angles)]
        )
        for start, end in zip(ring[:-1], ring[1:], strict=True):
            self._add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end, color)
        size = np.array([marks.goal_marker_radius, 0.0, 0.0])
        self._new_decoration(scene, mujoco.mjtGeom.mjGEOM_SPHERE, size, line[-1], color)
        # The arrow lies on the line and points toward the goal: in the middle of the
        # longest stretch between two waypoint markers, where it is not mistaken for one.
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        marked = sorted(
            {0.0, float(along[-1])}
            | {
                float(along[np.argmin(np.linalg.norm(line - waypoint, axis=1))])
                for waypoint in waypoints
            }
        )
        longest = int(np.argmax(np.diff(marked)))
        middle = (marked[longest] + marked[longest + 1]) / 2.0
        half = min(marks.arrow_length, marked[longest + 1] - marked[longest]) / 2.0
        tail, tip = (
            np.array([np.interp(distance, along, line[:, axis]) for axis in range(_SPACE)])
            for distance in (middle - half, middle + half)
        )
        self._add_connector(
            scene, mujoco.mjtGeom.mjGEOM_ARROW, marks.arrow_radius, tail, tip, color
        )

    def _add_connector(
        self,
        scene: mujoco.MjvScene,
        geom_type: mujoco.mjtGeom,
        radius: float,
        start: np.ndarray,
        end: np.ndarray,
        rgba: np.ndarray,
    ) -> mujoco.MjvGeom:
        """Appends a capsule or an arrow from one point to another."""
        geom = self._new_decoration(scene, geom_type, _NO_SIZE, _ORIGIN, rgba)
        # Sets the size and the pose of the geom between the two points.
        mujoco.mjv_connector(geom, geom_type, radius, start, end)
        return geom

    def _new_decoration(
        self,
        scene: mujoco.MjvScene,
        geom_type: mujoco.mjtGeom,
        size: np.ndarray,
        position: np.ndarray,
        rgba: np.ndarray,
    ) -> mujoco.MjvGeom:
        """Takes the next free geom of a scene as a glowing decoration without a shadow."""
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, geom_type, size, position, _IDENTITY, rgba)
        # mjv_initGeom leaves these as they were in memory (seen with MuJoCo 4.0.1); a
        # pass that tells the geoms apart reads them.
        geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
        geom.objid = _DECORATION_ID
        geom.segid = scene.ngeom
        geom.transparent = 0
        # The distance to the camera, by which see-through geoms are sorted; an opaque
        # decoration has no use for it.
        geom.camdist = 0.0
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.castshadow = 0
        geom.emission = self._render.overlay.emission
        scene.ngeom += 1
        return geom


def _eye(camera: mujoco.MjvCamera) -> np.ndarray:
    """Where a free camera stands, in the world frame [m]."""
    forward, _, _ = camera_axes(math.radians(camera.azimuth), math.radians(camera.elevation))
    return np.array(camera.lookat) - camera.distance * forward


def _rgba(color: str) -> np.ndarray:
    """An opaque colour as MuJoCo takes it."""
    return np.array([*hex_to_rgb(color), 1.0], dtype=np.float32)


def _thinned(positions: np.ndarray, spacing: float) -> np.ndarray:
    """Drops positions that are closer than a spacing to the last one kept.

    The first and the last position are always kept, so the line keeps its
    ends. Fewer than two positions, or positions that all coincide, give no
    line.
    """
    if len(positions) < _LINE_ENDS:
        return np.empty((0, _SPACE))
    kept = [positions[0]]
    for position in positions[1:-1]:
        if np.linalg.norm(position - kept[-1]) >= spacing:
            kept.append(position)
    if np.linalg.norm(positions[-1] - kept[-1]) > 0.0:
        kept.append(positions[-1])
    return np.array(kept) if len(kept) >= _LINE_ENDS else np.empty((0, _SPACE))
