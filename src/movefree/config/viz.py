"""Configuration schemas of visualization (``configs/viz/``).

``render.yaml`` (``RenderConfig``) holds everything that decides how a rendered
scene looks: the image, the camera, the lights, the colour palette, the path
overlay and the playback. Plots take the colours of the homotopy classes from
the same palette. ``readme_assets.yaml`` (``ReadmeAssetsConfig``) names the
stored runs that the figures of the README are made from.

Units: angles in radians, lengths in meters, time in seconds. Colours are hex
strings ``#rrggbb``; opacities and light intensities lie within [0, 1].
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
_HEX_BASE = 16
_CHANNEL_MAX = 255.0


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """Converts a hex colour to red, green and blue within [0, 1].

    Args:
        color: Colour as ``#rrggbb``.

    Returns:
        The three channels.

    Raises:
        ValueError: If the string is not a colour of that form.
    """
    if not _HEX_COLOR.fullmatch(color):
        raise ValueError(f"expected a colour of the form #rrggbb, got {color!r}")
    return tuple(int(color[start : start + 2], _HEX_BASE) / _CHANNEL_MAX for start in (1, 3, 5))


def _require_colors(config: object, names: tuple[str, ...]) -> None:
    """Checks that the named fields of a config are hex colours."""
    for name in names:
        try:
            hex_to_rgb(getattr(config, name))
        except ValueError as err:
            raise ValueError(f"{name}: {err}") from err


def _require_unit_interval(config: object, names: tuple[str, ...]) -> None:
    """Checks that the named fields of a config lie within [0, 1]."""
    for name in names:
        value = getattr(config, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must lie within [0, 1], got {value}")


def _require_positive(config: object, names: tuple[str, ...]) -> None:
    """Checks that the named fields of a config are positive."""
    for name in names:
        value = getattr(config, name)
        if not value > 0:
            raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class ImageConfig:
    """Size and quality of an offscreen image.

    Attributes:
        width: Image width [pixels].
        height: Image height [pixels].
        antialiasing_samples: Samples per pixel of the multisample
            anti-aliasing of the offscreen buffer; 0 switches it off.
        shadow_map_size: Edge length of the shadow map [pixels]; larger maps
            give sharper shadow edges.
    """

    width: int
    height: int
    antialiasing_samples: int
    shadow_map_size: int

    def __post_init__(self) -> None:
        _require_positive(self, ("width", "height", "shadow_map_size"))
        if self.antialiasing_samples < 0:
            raise ValueError(
                f"antialiasing_samples must not be negative, got {self.antialiasing_samples}"
            )


@dataclass(frozen=True)
class CameraConfig:
    """The fixed default camera: it looks at a point from a distance and a direction.

    Attributes:
        lookat: Point in the world frame that the camera looks at [m].
        distance: Distance of the camera from that point [m].
        azimuth: Direction of view around the vertical axis; at 0 the camera
            looks along the world x-axis, at pi/2 along the y-axis [rad].
        elevation: Angle of the view direction above the horizontal plane;
            negative values look down [rad].
        field_of_view: Vertical field of view [rad].
    """

    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    field_of_view: float

    def __post_init__(self) -> None:
        _require_positive(self, ("distance",))
        if not -math.pi <= self.azimuth <= math.pi:
            raise ValueError(f"azimuth must lie within [-pi, pi], got {self.azimuth}")
        if not -math.pi / 2.0 <= self.elevation <= math.pi / 2.0:
            raise ValueError(f"elevation must lie within [-pi/2, pi/2], got {self.elevation}")
        if not 0.0 < self.field_of_view < math.pi:
            raise ValueError(f"field_of_view must lie within (0, pi), got {self.field_of_view}")


@dataclass(frozen=True)
class LightingConfig:
    """A soft fill light at the camera and one directional key light that casts shadows.

    Attributes:
        ambient: Ambient intensity, the same from every direction.
        fill: Diffuse intensity of the fill light, which sits at the camera
            and casts no shadow.
        key: Diffuse intensity of the key light. Shadows get darker with the
            share of the key light in the total.
        key_specular: Specular intensity of the key light (highlights).
        key_direction: Direction in which the key light shines, in the world
            frame; it need not be normalized, and it must point downward.
    """

    ambient: float
    fill: float
    key: float
    key_specular: float
    key_direction: tuple[float, float, float]

    def __post_init__(self) -> None:
        _require_unit_interval(self, ("ambient", "fill", "key", "key_specular"))
        if not self.key_direction[2] < 0.0:
            raise ValueError(f"key_direction must point downward, got {self.key_direction}")


@dataclass(frozen=True)
class PassageColors:
    """Colour of each homotopy label, for paths in a scene and for plots.

    The order left, right, over, under is fixed: plots draw the classes in
    this order, and the colours were validated for neighbours in it.

    Attributes:
        left: Colour of paths that pass the obstacle on the left.
        right: Colour of paths that pass on the right.
        over: Colour of paths that pass over the obstacle.
        under: Colour of paths that pass under it.
    """

    left: str
    right: str
    over: str
    under: str

    def __post_init__(self) -> None:
        _require_colors(self, ("left", "right", "over", "under"))


@dataclass(frozen=True)
class PaletteConfig:
    """The colours of everything in a rendered scene, in one place.

    The robot at the start keeps the colours of its model.

    Attributes:
        background: Colour of the background and of the haze toward the horizon.
        floor: Colour of the floor.
        floor_grid: Colour of the grid lines on the floor.
        obstacle: Colour of the box.
        obstacle_opacity: Opacity of the box; below 1 the path behind it shows.
        ghost: Colour of the robot at the goal configuration.
        ghost_opacity: Opacity of that robot.
        raw_path: Colour of the raw search path, drawn for comparison.
        unlabelled_path: Colour of a path without a homotopy label.
        passages: Colour of a labelled path, by its homotopy label.
        waypoint_shade: Factor in (0, 1] by which a waypoint marker is darker
            than its path.
    """

    background: str
    floor: str
    floor_grid: str
    obstacle: str
    obstacle_opacity: float
    ghost: str
    ghost_opacity: float
    raw_path: str
    unlabelled_path: str
    passages: PassageColors
    waypoint_shade: float

    def __post_init__(self) -> None:
        _require_colors(
            self,
            (
                "background",
                "floor",
                "floor_grid",
                "obstacle",
                "ghost",
                "raw_path",
                "unlabelled_path",
            ),
        )
        _require_unit_interval(self, ("obstacle_opacity", "ghost_opacity"))
        if not 0.0 < self.waypoint_shade <= 1.0:
            raise ValueError(f"waypoint_shade must lie within (0, 1], got {self.waypoint_shade}")


@dataclass(frozen=True)
class OverlayConfig:
    """Sizes of what is drawn on top of a scene.

    Attributes:
        floor_grid_spacing: Distance between two grid lines of the floor [m].
        floor_grid_cell_pixels: Edge length of the texture of one grid cell
            [pixels]. A grid line is the border of that texture, about two
            pixels wide, so fewer pixels give a thicker line.
        path_radius: Radius of the line that shows the tool path [m].
        raw_path_radius: Radius of the line of the raw search path [m].
        waypoint_radius: Radius of a waypoint marker [m].
    """

    floor_grid_spacing: float
    floor_grid_cell_pixels: int
    path_radius: float
    raw_path_radius: float
    waypoint_radius: float

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "floor_grid_spacing",
                "floor_grid_cell_pixels",
                "path_radius",
                "raw_path_radius",
                "waypoint_radius",
            ),
        )


@dataclass(frozen=True)
class PlaybackConfig:
    """How a path is played back as long as it has no time parametrization.

    Attributes:
        joint_speed: Constant speed along the path in joint space, as the
            Euclidean norm of the joint velocities [rad/s].
        frames_per_second: Frames per second of the playback.
        hold_time: Time for which the start and the goal are shown at rest [s].
    """

    joint_speed: float
    frames_per_second: int
    hold_time: float

    def __post_init__(self) -> None:
        _require_positive(self, ("joint_speed", "frames_per_second"))
        if not math.isfinite(self.joint_speed):
            raise ValueError(f"joint_speed must be finite, got {self.joint_speed}")
        if not (math.isfinite(self.hold_time) and self.hold_time >= 0.0):
            raise ValueError(f"hold_time must be finite and not negative, got {self.hold_time}")


@dataclass(frozen=True)
class RenderConfig:
    """Everything that decides how a rendered scene looks.

    Attributes:
        image: Size and quality of an offscreen image.
        camera: The fixed default camera.
        lighting: The lights.
        palette: The colours.
        overlay: Sizes of the floor grid, the path line and the markers.
        playback: Speed and frame rate of a played motion.
    """

    image: ImageConfig
    camera: CameraConfig
    lighting: LightingConfig
    palette: PaletteConfig
    overlay: OverlayConfig
    playback: PlaybackConfig


_RUN_FOLDER = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}_[a-z0-9]+(_[a-z0-9]+)*")


@dataclass(frozen=True)
class SurveyPlotsConfig:
    """The scene surveys that the survey plots of the README show.

    Attributes:
        train_run: Name of the run folder of the survey of the training scenes.
        ood_run: Name of the run folder of the survey of the OOD scenes.
    """

    train_run: str
    ood_run: str

    def __post_init__(self) -> None:
        for name in ("train_run", "ood_run"):
            run = getattr(self, name)
            if not _RUN_FOLDER.fullmatch(run):
                raise ValueError(
                    f"{name} must be the name of a run folder, "
                    f"<YYYY-MM-DD_HHMM>_<name>, got {run!r}"
                )


@dataclass(frozen=True)
class ReadmeAssetsConfig:
    """The stored runs that the assets of the README are made from.

    Attributes:
        survey_plots: Runs of the survey plots.
    """

    survey_plots: SurveyPlotsConfig
