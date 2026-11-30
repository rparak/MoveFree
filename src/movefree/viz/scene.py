"""Renders a scene: the robot, a ghost at the goal, the box, the floor and paths.

The model that is drawn is the scene model of ``movefree.scenes`` with the
visual meshes of the robot, plus lights, materials and a background from the
render config. It is used for drawing only; collision checks never run on it.

Drawing uses the classic MuJoCo renderer: ``mujoco.Renderer`` offscreen and
``mujoco.viewer`` in a window. Both draw an ``MjvScene``, and everything that
is not part of the model is appended to such a scene by ``SceneRenderer.decorate``:

* the ghost, by ``mujoco.mjv_addGeoms`` from a second ``MjData`` that holds the
  goal configuration, recoloured to one see-through tint;
* a path, as capsules between neighbouring tool positions
  (``mujoco.mjv_connector``) and a sphere per waypoint (``mujoco.mjv_initGeom``).

Units: angles in radians, lengths in meters. MuJoCo takes camera angles in
degrees; they are converted where they are handed over.
"""

from __future__ import annotations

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

_SKY_TEXTURE = "background"
_GRID_TEXTURE = "floor_grid"
_FLOOR_MATERIAL = "floor"
_OBSTACLE_MATERIAL = "obstacle"
_KEY_LIGHT = "key"
# A flat background needs no resolution; MuJoCo wants six square faces in one column.
_SKY_TEXTURE_WIDTH = 8
_SKY_FACES = 6
# A plane repeats a uniform texture once per 2 / texrepeat meters (measured with
# MuJoCo 4.0.1), so the cell borders are the grid lines; the origin lies in the
# middle of a cell.
_PLANE_TEXTURE_PERIOD = 2.0
# Tool positions of shape (n, 3).
_POSITIONS_NDIM = 2
_SPACE = 3
# A line needs two ends.
_LINE_ENDS = 2
_IDENTITY = np.eye(3).ravel()
_NO_SIZE = np.zeros(3)
_ORIGIN = np.zeros(3)


@dataclass(frozen=True, eq=False)
class PathOverlay:
    """A tool path that is drawn into a scene.

    Attributes:
        tool_positions: Tool positions along the path in the world frame,
            shape ``(n, 3)`` [m]. Neighbours are joined by straight lines, so
            a smooth line needs dense positions.
        waypoints: Positions of the waypoint markers, shape ``(k, 3)`` [m];
            ``k`` may be 0.
        color: Colour of the line as ``#rrggbb``.
        radius: Radius of the line [m].
        waypoint_color: Colour of the waypoint markers.
        waypoint_radius: Radius of a waypoint marker [m].
    """

    tool_positions: np.ndarray
    waypoints: np.ndarray
    color: str
    radius: float
    waypoint_color: str
    waypoint_radius: float

    def __post_init__(self) -> None:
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


def passage_color(render: RenderConfig, passage: Passage | None) -> str:
    """Colour of a path with a homotopy label.

    Args:
        render: Render config; its palette holds the colours.
        passage: Label of the path, or ``None`` for a path without a label.

    Returns:
        The colour as ``#rrggbb``.
    """
    if passage is None:
        return render.palette.unlabelled_path
    return getattr(render.palette.passages, passage.value)


def shaded(color: str, factor: float) -> str:
    """Darkens a colour.

    Args:
        color: Colour as ``#rrggbb``.
        factor: Factor in [0, 1] that every channel is multiplied by.

    Returns:
        The darker colour as ``#rrggbb``.

    Raises:
        ValueError: If the colour is malformed or the factor lies outside [0, 1].
    """
    if not 0.0 <= factor <= 1.0:
        raise ValueError(f"factor must lie within [0, 1], got {factor}")
    channels = (round(channel * factor * 255.0) for channel in hex_to_rgb(color))
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def planned_path_overlay(
    render: RenderConfig,
    tool_positions: np.ndarray,
    waypoints: np.ndarray,
    passage: Passage | None,
) -> PathOverlay:
    """The overlay of a planned path: a line in the colour of its label, with waypoints.

    Args:
        render: Render config.
        tool_positions: Dense tool positions along the path, shape ``(n, 3)`` [m].
        waypoints: Tool positions of the waypoints of the path, shape ``(k, 3)`` [m].
        passage: Homotopy label of the path, or ``None``.

    Returns:
        The overlay.
    """
    color = passage_color(render, passage)
    return PathOverlay(
        tool_positions=np.asarray(tool_positions, dtype=float),
        waypoints=np.asarray(waypoints, dtype=float),
        color=color,
        radius=render.overlay.path_radius,
        waypoint_color=shaded(color, render.palette.waypoint_shade),
        waypoint_radius=render.overlay.waypoint_radius,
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


def build_visual_model(
    robot: RobotConfig, obstacles: Sequence[Obstacle], root: Path, render: RenderConfig
) -> mujoco.MjModel:
    """Compiles the model of a scene for drawing.

    The geometry is that of ``movefree.scenes.build_scene_spec``, with the
    visual meshes of the robot. Added are the look of the render config: the
    background, the floor with its grid, the colour of the boxes, the lights,
    and the size and quality of the offscreen image.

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
    palette, lighting = render.palette, render.lighting
    background = list(hex_to_rgb(palette.background))

    spec.visual.global_.offwidth = render.image.width
    spec.visual.global_.offheight = render.image.height
    spec.visual.global_.fovy = math.degrees(render.camera.field_of_view)
    spec.visual.quality.offsamples = render.image.antialiasing_samples
    spec.visual.quality.shadowsize = render.image.shadow_map_size
    # The headlight sits at the camera and casts no shadow: the fill light.
    spec.visual.headlight.ambient = [lighting.ambient] * 3
    spec.visual.headlight.diffuse = [lighting.fill] * 3
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    # The floor fades into the background toward the horizon.
    spec.visual.rgba.haze = [*background, 1.0]

    spec.add_texture(
        name=_SKY_TEXTURE,
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=background,
        rgb2=background,
        width=_SKY_TEXTURE_WIDTH,
        height=_SKY_FACES * _SKY_TEXTURE_WIDTH,
    )
    floor_color = list(hex_to_rgb(palette.floor))
    spec.add_texture(
        name=_GRID_TEXTURE,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=floor_color,
        rgb2=floor_color,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=list(hex_to_rgb(palette.floor_grid)),
        width=render.overlay.floor_grid_cell_pixels,
        height=render.overlay.floor_grid_cell_pixels,
    )
    repeat = _PLANE_TEXTURE_PERIOD / render.overlay.floor_grid_spacing
    floor = spec.add_material(
        name=_FLOOR_MATERIAL,
        texrepeat=[repeat, repeat],
        texuniform=True,
        specular=0.0,
        shininess=0.0,
        reflectance=0.0,
    )
    textures = list(floor.textures)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _GRID_TEXTURE
    floor.textures = textures
    spec.geom(FLOOR_GEOM_NAME).material = _FLOOR_MATERIAL

    spec.add_material(
        name=_OBSTACLE_MATERIAL,
        rgba=[*hex_to_rgb(palette.obstacle), palette.obstacle_opacity],
        specular=0.0,
        shininess=0.0,
    )
    for index in range(len(obstacles)):
        spec.geom(obstacle_geom_name(index)).material = _OBSTACLE_MATERIAL

    # A directional light shines the same from everywhere, but MuJoCo casts its shadows
    # from its position: it is placed up the light direction from the point the camera
    # looks at, as far away as the camera, so that the whole picture lies in front of it.
    direction = np.array(lighting.key_direction)
    direction /= np.linalg.norm(direction)
    position = np.array(render.camera.lookat) - render.camera.distance * direction
    spec.worldbody.add_light(
        name=_KEY_LIGHT,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=position.tolist(),
        dir=direction.tolist(),
        diffuse=[lighting.key] * 3,
        specular=[lighting.key_specular] * 3,
        castshadow=True,
    )
    return spec.compile()


class SceneRenderer:
    """Draws one scene: offscreen into images, or into the scene of a viewer.

    Creating it compiles the visual model and needs no graphics context; the
    offscreen renderer is created with the first call of ``render``. Use it as
    a context manager, or call ``close``.
    """

    def __init__(self, robot: RobotConfig, scene: Scene, render: RenderConfig, root: Path) -> None:
        """Compiles the visual model of a scene.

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
        self._model = build_visual_model(robot, scene.obstacles, root, render)
        self._robot = RobotModel.from_model(self._model, robot)
        self._data = mujoco.MjData(self._model)
        self._ghost_data = mujoco.MjData(self._model)
        # Sites are frames for computation, not part of the picture.
        self._option = mujoco.MjvOption()
        self._option.sitegroup[:] = 0
        self._renderer: mujoco.Renderer | None = None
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
        """The fixed camera of the render config, as a new free camera."""
        config = self._render.camera
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = config.lookat
        camera.distance = config.distance
        camera.azimuth = math.degrees(config.azimuth)
        camera.elevation = math.degrees(config.elevation)
        return camera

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
    ) -> None:
        """Appends the ghost and paths to a scene that MuJoCo draws.

        The scene is that of an offscreen renderer after its update, or the
        user scene of a viewer after its geoms were removed
        (``scene.ngeom = 0``).

        Configurations are drawn as they are given; they are not checked
        against the joint limits or for collisions.

        Args:
            scene: Scene to append to; it must have been made for this model.
            ghost: Configuration of the see-through robot [rad], or ``None``
                for no ghost.
            overlays: Paths to draw.

        Raises:
            ValueError: If the scene has no room for the geoms, or the ghost
                configuration has the wrong shape or a value that is not finite.
        """
        if ghost is not None:
            self._add_ghost(scene, ghost)
        for overlay in overlays:
            self._add_path(scene, overlay)

    def render(
        self,
        q: np.ndarray,
        ghost: np.ndarray | None = None,
        overlays: Sequence[PathOverlay] = (),
    ) -> np.ndarray:
        """Draws the scene offscreen.

        Args:
            q: Configuration of the robot [rad].
            ghost: Configuration of the see-through robot [rad], or ``None``.
            overlays: Paths to draw.

        Returns:
            The image, shape ``(height, width, 3)``, 8 bits per channel.

        Raises:
            ValueError: If the scene has no room for the geoms.
        """
        if self._renderer is None:
            image = self._render.image
            self._renderer = mujoco.Renderer(self._model, image.height, image.width)
        self.set_configuration(q)
        self._renderer.update_scene(self._data, self.camera(), self._option)
        self.decorate(self._renderer.scene, ghost, overlays)
        return self._renderer.render()

    def _place(self, data: mujoco.MjData, q: np.ndarray) -> None:
        """Writes a configuration into data and computes the poses of geoms and lights."""
        self._robot.set_configuration(data, self._robot.as_configuration(q))
        mujoco.mj_kinematics(self._model, data)
        mujoco.mj_camlight(self._model, data)

    def _add_ghost(self, scene: mujoco.MjvScene, q: np.ndarray) -> None:
        """Appends the robot at a configuration, in the tint of the ghost."""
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
        palette = self._render.palette
        tint = np.array([*hex_to_rgb(palette.ghost), palette.ghost_opacity], dtype=np.float32)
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

    def _add_path(self, scene: mujoco.MjvScene, overlay: PathOverlay) -> None:
        """Appends the line and the waypoint markers of a path."""
        line = _thinned(overlay.tool_positions, overlay.radius)
        needed = max(len(line) - 1, 0) + len(overlay.waypoints)
        if scene.ngeom + needed > scene.maxgeom:
            raise ValueError(
                f"the scene has no room for a path of {needed} geoms "
                f"({scene.ngeom} of {scene.maxgeom} are in use)"
            )
        color = np.array([*hex_to_rgb(overlay.color), 1.0], dtype=np.float32)
        for start, end in zip(line[:-1], line[1:], strict=True):
            geom = self._new_decoration(
                scene, mujoco.mjtGeom.mjGEOM_CAPSULE, _NO_SIZE, _ORIGIN, color
            )
            # Sets the size and the pose of the capsule between the two points.
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, overlay.radius, start, end)
        marker = np.array([*hex_to_rgb(overlay.waypoint_color), 1.0], dtype=np.float32)
        size = np.array([overlay.waypoint_radius, 0.0, 0.0])
        for position in overlay.waypoints:
            self._new_decoration(scene, mujoco.mjtGeom.mjGEOM_SPHERE, size, position, marker)

    @staticmethod
    def _new_decoration(
        scene: mujoco.MjvScene,
        geom_type: mujoco.mjtGeom,
        size: np.ndarray,
        position: np.ndarray,
        rgba: np.ndarray,
    ) -> mujoco.MjvGeom:
        """Takes the next free geom of a scene as a decoration without a shadow."""
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, geom_type, size, position, _IDENTITY, rgba)
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.castshadow = 0
        scene.ngeom += 1
        return geom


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
