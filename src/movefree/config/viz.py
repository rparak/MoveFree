"""Configuration schemas of visualization (``configs/viz/``).

``render.yaml`` (``RenderConfig``) holds everything that decides how a rendered
scene looks: the image, the camera, the lights, the colour palette, the floor,
the path overlay and the playback. It also holds the colours of plots.
``readme_assets.yaml`` (``ReadmeAssetsConfig``) names the stored runs that the
figures of the README are made from. ``results.yaml`` (``ResultsFiguresConfig``)
says which figures of the final results are drawn from the final report, and
in which colours.

Units: angles in radians, lengths in meters, time in seconds. Colours are hex
strings ``#rrggbb``; opacities and light intensities lie within [0, 1].
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from pathlib import Path

from movefree.config.analysis import ExampleScenesConfig

_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
_HEX_BASE = 16
# The highest quality of a JPEG that Pillow writes.
_MAX_JPEG_QUALITY = 95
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
        supersampling: The scene is drawn this many times larger in each
            direction and averaged down to the image. It smooths what the
            multisample anti-aliasing does not reach, the edges of shadows
            among them; 1 switches it off.
        shadow_map_size: Edge length of the shadow map [pixels]; larger maps
            give smoother shadow edges.
    """

    width: int
    height: int
    antialiasing_samples: int
    supersampling: int
    shadow_map_size: int

    def __post_init__(self) -> None:
        _require_positive(self, ("width", "height", "supersampling", "shadow_map_size"))
        if self.antialiasing_samples < 0:
            raise ValueError(
                f"antialiasing_samples must not be negative, got {self.antialiasing_samples}"
            )


@dataclass(frozen=True)
class CameraConfig:
    """The camera: a direction of view, and what it frames.

    Attributes:
        auto_frame: Frame every scene on what it shows: the robot at the
            start, the ghost at the goal, the box and the path. The camera
            keeps its direction and field of view and chooses the point it
            looks at and its distance. If false, ``lookat`` and ``distance``
            are used for every scene.
        margin: Free space around the framed content, as a factor of the
            distance that would just fit it; at least 1.
        lookat: Point in the world frame that the camera looks at when
            ``auto_frame`` is off [m].
        distance: Distance of the camera from that point when ``auto_frame``
            is off [m].
        azimuth: Direction of view around the vertical axis; at 0 the camera
            looks along the world x-axis, at pi/2 along the y-axis [rad].
        elevation: Angle of the view direction above the horizontal plane;
            negative values look down [rad].
        field_of_view: Vertical field of view [rad].
    """

    auto_frame: bool
    margin: float
    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    field_of_view: float

    def __post_init__(self) -> None:
        _require_positive(self, ("distance",))
        if not self.margin >= 1.0:
            raise ValueError(f"margin must be at least 1, got {self.margin}")
        if not -math.pi <= self.azimuth <= math.pi:
            raise ValueError(f"azimuth must lie within [-pi, pi], got {self.azimuth}")
        if not -math.pi / 2.0 <= self.elevation <= math.pi / 2.0:
            raise ValueError(f"elevation must lie within [-pi/2, pi/2], got {self.elevation}")
        if not 0.0 < self.field_of_view < math.pi:
            raise ValueError(f"field_of_view must lie within (0, pi), got {self.field_of_view}")


@dataclass(frozen=True)
class LightingConfig:
    """A dim fill light at the camera and one spot light from above that casts shadows.

    The spot lights the area around the robot and leaves the floor further
    out darker.

    Attributes:
        ambient: Ambient intensity, the same from every direction.
        fill: Diffuse intensity of the fill light, which sits at the camera
            and casts no shadow.
        key: Diffuse intensity of the spot light. Shadows get darker with
            its share in the total.
        key_specular: Specular intensity of the spot light (highlights).
        key_position: Position of the spot light in the world frame [m].
        key_target: Point in the world frame that the spot light shines at [m];
            it must lie below the light.
        key_cutoff: Half angle of the cone of the spot light [rad].
        key_exponent: How fast the light falls off from the axis of the cone
            toward its edge; 0 lights the whole cone evenly.
        shadow_cone: Half angle of the cone in which the spot light casts
            shadows, as a fraction of ``key_cutoff``, within (0, 1]. The
            shadow map covers this cone only, so a smaller cone gives
            smoother shadow edges; what lies outside it casts no shadow.
    """

    ambient: float
    fill: float
    key: float
    key_specular: float
    key_position: tuple[float, float, float]
    key_target: tuple[float, float, float]
    key_cutoff: float
    key_exponent: float
    shadow_cone: float

    def __post_init__(self) -> None:
        _require_unit_interval(self, ("ambient", "fill", "key", "key_specular"))
        if not self.key_target[2] < self.key_position[2]:
            raise ValueError(
                f"key_target must lie below key_position, got {self.key_target} "
                f"and {self.key_position}"
            )
        if not 0.0 < self.key_cutoff <= math.pi / 2.0:
            raise ValueError(f"key_cutoff must lie within (0, pi/2], got {self.key_cutoff}")
        if self.key_exponent < 0.0:
            raise ValueError(f"key_exponent must not be negative, got {self.key_exponent}")
        if not 0.0 < self.shadow_cone <= 1.0:
            raise ValueError(f"shadow_cone must lie within (0, 1], got {self.shadow_cone}")


@dataclass(frozen=True)
class PassageColors:
    """Colour of each homotopy label.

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
        background: Colour of the background above the horizon, into which
            the floor fades.
        floor: Colour of one half of the tiles of the floor.
        floor_alternate: Colour of the other half of the tiles.
        obstacle: Colour of the box.
        obstacle_opacity: Opacity of the box. At 1 the box hides what is
            behind it, also the ghost.
        obstacle_edge: Colour of the lines along the edges of the box, which
            show its depth when a face looks straight at the camera.
        ghost: Colour of the robot at the goal configuration.
        ghost_opacity: Opacity of that robot.
        path: Colour of a planned path, whatever its homotopy class.
        waypoint: Colour of the waypoint markers and of the marks at the
            start and at the goal of a path.
        raw_path: Colour of the raw search path, drawn for comparison.
        passages: Colour of a planned path by its homotopy label, used only
            when the overlay colours paths by class.
    """

    background: str
    floor: str
    floor_alternate: str
    obstacle: str
    obstacle_opacity: float
    obstacle_edge: str
    ghost: str
    ghost_opacity: float
    path: str
    waypoint: str
    raw_path: str
    passages: PassageColors

    def __post_init__(self) -> None:
        _require_colors(
            self,
            (
                "background",
                "floor",
                "floor_alternate",
                "obstacle",
                "obstacle_edge",
                "ghost",
                "path",
                "waypoint",
                "raw_path",
            ),
        )
        _require_unit_interval(self, ("obstacle_opacity", "ghost_opacity"))


@dataclass(frozen=True)
class FloorConfig:
    """The floor of a rendered scene: a matte checkerboard that fades toward the horizon.

    Attributes:
        tile_size: Edge length of a tile [m].
        haze: Share of the distance to the horizon over which the floor fades
            into the background, within [0, 1].
        view_distance: Distance from the camera up to which the floor is
            drawn [m]. The floor has faded into the background before it, so
            that no edge shows where it ends.
    """

    tile_size: float
    haze: float
    view_distance: float

    def __post_init__(self) -> None:
        _require_positive(self, ("tile_size", "view_distance"))
        _require_unit_interval(self, ("haze",))


@dataclass(frozen=True)
class OverlayConfig:
    """What is drawn on top of a scene for a path, and how large.

    Attributes:
        color_path_by_class: Draw a planned path in the colour of its
            homotopy label (``palette.passages``) instead of the one path
            colour. For checks of a dataset; off by default.
        emission: How much a path, its marks and the edges of the box glow in
            their own colour,
            within [0, 1]. At 0 they are lit like objects and go dark in a
            shadow; at 1 they keep their colour everywhere.
        path_radius: Radius of the line that shows the tool path [m].
        raw_path_radius: Radius of the line of the raw search path [m].
        waypoint_radius: Radius of a waypoint marker [m].
        start_ring_radius: Radius of the ring that marks the start of a
            path [m].
        goal_marker_radius: Radius of the filled marker at the goal of a
            path [m].
        arrow_length: Length of the arrow that shows the direction of motion
            in the middle of a path [m].
        arrow_radius: Radius of the shaft of that arrow [m].
        obstacle_edge_radius: Radius of the lines along the edges of the box [m].
    """

    color_path_by_class: bool
    emission: float
    path_radius: float
    raw_path_radius: float
    waypoint_radius: float
    start_ring_radius: float
    goal_marker_radius: float
    arrow_length: float
    arrow_radius: float
    obstacle_edge_radius: float

    def __post_init__(self) -> None:
        _require_unit_interval(self, ("emission",))
        _require_positive(
            self,
            (
                "path_radius",
                "raw_path_radius",
                "waypoint_radius",
                "start_ring_radius",
                "goal_marker_radius",
                "arrow_length",
                "arrow_radius",
                "obstacle_edge_radius",
            ),
        )


@dataclass(frozen=True)
class PlaybackConfig:
    """How a motion is played back: a timed trajectory, or a path without one.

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
class PlotPaletteConfig:
    """The colours of plots, which stay on a white background.

    Attributes:
        passages: Colour of each homotopy class.
        neutral: Colour of marks that belong to no class and are what a plot
            is about.
        neutral_light: Colour of marks that belong to no class and are context.
    """

    passages: PassageColors
    neutral: str
    neutral_light: str

    def __post_init__(self) -> None:
        _require_colors(self, ("neutral", "neutral_light"))


@dataclass(frozen=True)
class RenderConfig:
    """Everything that decides how a rendered scene looks, and the colours of plots.

    Attributes:
        image: Size and quality of an offscreen image.
        camera: The camera.
        lighting: The lights.
        palette: The colours of a rendered scene.
        floor: The floor.
        overlay: What is drawn for a path, and how large.
        playback: Speed and frame rate of a played motion.
        plots: The colours of plots.
    """

    image: ImageConfig
    camera: CameraConfig
    lighting: LightingConfig
    palette: PaletteConfig
    floor: FloorConfig
    overlay: OverlayConfig
    playback: PlaybackConfig
    plots: PlotPaletteConfig


_RUN_FOLDER = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}_[a-z0-9]+(_[a-z0-9]+)*")


PLOT_STYLES = ("light", "dark")
"""The variants of a figure: the light style, and the dark one on top of it
(``movefree.viz.plots.plot_style``)."""


def _check_styles(styles: tuple[str, ...]) -> None:
    """Checks a list of the variants in which a figure is drawn."""
    if not styles or len(set(styles)) != len(styles):
        raise ValueError(f"styles must name at least one of {PLOT_STYLES}, none twice")
    unknown = [style for style in styles if style not in PLOT_STYLES]
    if unknown:
        raise ValueError(f"styles must be among {PLOT_STYLES}, got {unknown}")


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


# A colour channel has this many levels.
_COLOR_LEVELS = 256


@dataclass(frozen=True)
class MotionGifConfig:
    """The stored run that the animated picture of a motion in the README is made from.

    Attributes:
        frames_run: Name of the run folder of ``scripts/replay.py --mode
            frames`` that holds the frames.
        scene_seed: Seed of the scene of that run that is shown.
        width: Width of the animation [px]; its height follows from the
            shape of the frames.
        frame_step: Every how many-th frame of the run is shown. The time of
            a frame of the animation is this many frames of the run.
        final_hold: Time for which the last frame is shown longer than the
            others, before the animation starts again [s].
        max_megabytes: Largest size of the file [MB, 10^6 bytes]; a larger
            animation is not written.
        dither_strength: Size of the fixed pattern of offsets that is added
            to every frame before its colours are reduced to the palette, in
            levels of 255 from the lowest to the highest offset; 0 for none.
            It hides the steps that 256 colours leave in the gradient of the
            floor, at the price of a fine texture.
        palette_frames: The palette is built from about this many frames,
            spread over the animation.
        palette_count_exponent: Power of the pixel count with which a colour
            counts when most of the palette is made, within [0, 1]. At 1 the
            palette follows the pixel counts and the large floor takes nearly
            all of it; at 0 every colour counts once.
        palette_outlier_colors: Number of palette entries that are filled
            with the colours that are furthest from the rest of the palette,
            so that small things get entries too; below 256.
        palette_refinements: How often every palette entry is moved to the
            weighted mean of the colours that are nearest to it; 0 leaves
            the palette as the median cut and the furthest colours made it.
    """

    frames_run: str
    scene_seed: int
    width: int
    frame_step: int
    final_hold: float
    max_megabytes: float
    dither_strength: float
    palette_frames: int
    palette_count_exponent: float
    palette_outlier_colors: int
    palette_refinements: int

    def __post_init__(self) -> None:
        if not _RUN_FOLDER.fullmatch(self.frames_run):
            raise ValueError(
                "frames_run must be the name of a run folder, <YYYY-MM-DD_HHMM>_<name>, "
                f"got {self.frames_run!r}"
            )
        if self.scene_seed < 0:
            raise ValueError(f"scene_seed must not be negative, got {self.scene_seed}")
        if self.width < 1 or self.frame_step < 1:
            raise ValueError(
                f"width and frame_step must be at least 1, got {self.width} and {self.frame_step}"
            )
        if not (math.isfinite(self.final_hold) and self.final_hold >= 0.0):
            raise ValueError(f"final_hold must be finite and not negative, got {self.final_hold}")
        _check_gif_settings(self)


# The highest frame rate that a GIF plays in real time: a GIF holds the time of a
# frame in hundredths of a second, and browsers show a frame of one hundredth for ten.
GIF_MAX_FRAMES_PER_SECOND = 50


def _check_gif_settings(
    config: MotionGifConfig | AnimationAssetConfig,
) -> None:
    """Checks the size limit, the dither and the palette settings of an animated picture."""
    if not (math.isfinite(config.max_megabytes) and config.max_megabytes > 0.0):
        raise ValueError(f"max_megabytes must be positive and finite, got {config.max_megabytes}")
    if not (
        math.isfinite(config.dither_strength) and 0.0 <= config.dither_strength < _COLOR_LEVELS
    ):
        raise ValueError(
            f"dither_strength must lie within [0, {_COLOR_LEVELS}), got {config.dither_strength}"
        )
    if config.palette_frames < 1:
        raise ValueError(f"palette_frames must be at least 1, got {config.palette_frames}")
    if not 0.0 <= config.palette_count_exponent <= 1.0:
        raise ValueError(
            f"palette_count_exponent must lie within [0, 1], got {config.palette_count_exponent}"
        )
    if config.palette_refinements < 0:
        raise ValueError(
            f"palette_refinements must not be negative, got {config.palette_refinements}"
        )
    # One entry of the 256 of a GIF is kept free for the transparent pixels, and the
    # median cut needs at least one entry.
    if not 0 <= config.palette_outlier_colors < _COLOR_LEVELS - 1:
        raise ValueError(
            f"palette_outlier_colors must lie within [0, {_COLOR_LEVELS - 1}), "
            f"got {config.palette_outlier_colors}"
        )


def _check_run_folder(name: str, run: str) -> None:
    """Checks that a field names a run folder."""
    if not _RUN_FOLDER.fullmatch(run):
        raise ValueError(
            f"{name} must be the name of a run folder, <YYYY-MM-DD_HHMM>_<name>, got {run!r}"
        )


@dataclass(frozen=True)
class GifReduction:
    """A smaller size and frame rate of an animation that is over its size limit.

    Attributes:
        width: Width of the animated picture [px].
        frames_per_second: Its frame rate.
    """

    width: int
    frames_per_second: int

    def __post_init__(self) -> None:
        if self.width < 1:
            raise ValueError(f"width must be at least 1, got {self.width}")
        if not 1 <= self.frames_per_second <= GIF_MAX_FRAMES_PER_SECOND:
            raise ValueError(
                f"frames_per_second must lie within [1, {GIF_MAX_FRAMES_PER_SECOND}], "
                f"got {self.frames_per_second}"
            )


def _check_gif_budget(config: AnimationAssetConfig) -> None:
    """Checks the steps by which an animation over its size limit is made smaller."""
    if not config.reductions:
        raise ValueError("reductions must list at least one step")
    for before, after in itertools.pairwise(config.reductions):
        if after.width > before.width or after.frames_per_second > before.frames_per_second:
            raise ValueError(
                "a step of reductions must not be larger in width or frame rate than the one "
                f"before, got {after} after {before}"
            )
        if after == before:
            raise ValueError(f"a step of reductions must differ from the one before, got {after}")
    _check_gif_settings(config)


@dataclass(frozen=True)
class AnimationAssetConfig:
    """The run that an animation of the README is made from, and its GIF.

    Attributes:
        run: Run folder of the render script that holds the frames.
        max_megabytes: Largest size of the animated picture [MB, 10^6 bytes].
        reductions: The smaller sizes and frame rates at which the animation is
            made, one after the other, while it is larger than ``max_megabytes``
            at full size and at the steps before.
        dither_strength: See ``MotionGifConfig``.
        palette_frames: See ``MotionGifConfig``.
        palette_count_exponent: See ``MotionGifConfig``.
        palette_outlier_colors: See ``MotionGifConfig``.
        palette_refinements: See ``MotionGifConfig``.
    """

    run: str
    max_megabytes: float
    reductions: tuple[GifReduction, ...]
    dither_strength: float
    palette_frames: int
    palette_count_exponent: float
    palette_outlier_colors: int
    palette_refinements: int

    def __post_init__(self) -> None:
        _check_run_folder("run", self.run)
        _check_gif_budget(self)


@dataclass(frozen=True)
class TrainingCurvesConfig:
    """The training runs that the figure of the training of the README shows.

    Attributes:
        cvae_run: Run folder of ``scripts/train.py`` of the CVAE.
        mse_run: Run folder of ``scripts/train.py`` of the MSE baseline.
        cvae_color: Colour of the CVAE, hex.
        mse_color: Colour of the MSE baseline, hex.
        styles: The variants the figure is drawn in, among ``PLOT_STYLES``;
            the colours are the same in each.
    """

    cvae_run: str
    mse_run: str
    cvae_color: str
    mse_color: str
    styles: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_run_folder("cvae_run", self.cvae_run)
        _check_run_folder("mse_run", self.mse_run)
        _require_colors(self, ("cvae_color", "mse_color"))
        _check_styles(self.styles)


@dataclass(frozen=True)
class ResultFiguresAssetConfig:
    """The figures of the results that the README shows, from a run of ``scripts/plot_results.py``.

    Attributes:
        run: Run folder of ``scripts/plot_results.py``.
        figures: Names of its figures that are copied, as PNG images in
            every style that the run drew them in.
    """

    run: str
    figures: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_run_folder("run", self.run)
        if not self.figures or len(set(self.figures)) != len(self.figures):
            raise ValueError("figures must name at least one figure, none twice")
        for figure in self.figures:
            if not _NAME.fullmatch(figure):
                raise ValueError(f"a figure name must be a name, got {figure!r}")


@dataclass(frozen=True)
class PathQualityFigureConfig:
    """The figure of the path quality, drawn from a run of ``scripts/analyze_path_quality.py``.

    Attributes:
        run: Run folder of the analysis.
        methods: Colour of each method, in every style.
        sets: The scene sets of the analysis that the figure shows, one
            column each, in order.
        styles: The variants the figure is drawn in, among ``PLOT_STYLES``.
    """

    run: str
    methods: MethodColors
    sets: tuple[ResultSet, ...]
    styles: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_run_folder("run", self.run)
        if not self.sets:
            raise ValueError("the figure of the path quality needs at least one set")
        _require_tables("sets", tuple(result.table for result in self.sets))
        _check_styles(self.styles)


# Every four-panel image is named with this prefix, which the README assets are told
# apart by.
FOUR_PANEL_PREFIX = "how_it_works_"


@dataclass(frozen=True)
class HowItWorksAssetConfig:
    """The four-panel images of "How it works", from a run of ``scripts/render_how_it_works.py``.

    Attributes:
        run: Run folder of the script.
        images: Names of its images that are copied as they are, none twice; each
            begins with ``FOUR_PANEL_PREFIX``.
    """

    run: str
    images: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_run_folder("run", self.run)
        if not self.images or len(set(self.images)) != len(self.images):
            raise ValueError("images must name at least one image, none twice")
        for image in self.images:
            if not _NAME.fullmatch(image) or not image.startswith(FOUR_PANEL_PREFIX):
                raise ValueError(
                    f"an image name must be a name that begins with {FOUR_PANEL_PREFIX!r}, "
                    f"got {image!r}"
                )


@dataclass(frozen=True)
class DiagramAssetConfig:
    """The diagram of "How it works", drawn from its own config as SVG.

    Attributes:
        config: Its config (``DiagramConfig``), a YAML file named relative to the
            directory of the config of the README assets.
        styles: The variants it is drawn in, among ``PLOT_STYLES``; each must be
            a style of its config.
        max_kilobytes: Largest size of each SVG file [kB, 10^3 bytes].
    """

    config: str
    styles: tuple[str, ...]
    max_kilobytes: float

    def __post_init__(self) -> None:
        path = Path(self.config)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".yaml":
            raise ValueError(
                "config must name a YAML file below the directory of the README assets "
                f"config, got {self.config!r}"
            )
        _check_styles(self.styles)
        _require_positive(self, ("max_kilobytes",))


@dataclass(frozen=True)
class ReadmeAssetsConfig:
    """The stored runs that the assets of the README are made from.

    Attributes:
        survey_plots: Runs of the survey plots; ``None`` for none.
        motion: Run of the animated picture of a motion; ``None`` for none.
        results: Run of the figures of the results; ``None`` for none.
        training: Runs of the figure of the training; ``None`` for none.
        methods: Run of the animation of the methods; ``None`` for none.
        path_quality: Run of the figure of the path quality; ``None`` for none.
        how_it_works: Run of the four-panel images of "How it works"; ``None`` for none.
        hero: Run of the hero animation; ``None`` for none.
        diagram: The diagram of "How it works"; ``None`` for none.
    """

    survey_plots: SurveyPlotsConfig | None
    motion: MotionGifConfig | None
    results: ResultFiguresAssetConfig | None = None
    training: TrainingCurvesConfig | None = None
    methods: AnimationAssetConfig | None = None
    path_quality: PathQualityFigureConfig | None = None
    how_it_works: HowItWorksAssetConfig | None = None
    hero: AnimationAssetConfig | None = None
    diagram: DiagramAssetConfig | None = None


# The accents a box of the diagram of "How it works" can carry.
DIAGRAM_ACCENTS = ("expert", "cvae", "check", "repair", "fallback")
_ALIGNMENTS = ("left", "center", "right")


@dataclass(frozen=True)
class DiagramAccents:
    """The accent colours of the diagram: the methods and the stages of MoveFree-IL-Hybrid.

    Attributes:
        expert: Colour of RRT-Connect, the expert.
        cvae: Colour of the CVAE.
        check: Colour of the collision check of the candidates.
        repair: Colour of the local repair.
        fallback: Colour of the fallback to full RRT-Connect.
    """

    expert: str
    cvae: str
    check: str
    repair: str
    fallback: str

    def __post_init__(self) -> None:
        _require_colors(self, DIAGRAM_ACCENTS)


@dataclass(frozen=True)
class DiagramStyle:
    """One colour variant of the diagram, for one theme of the README.

    Attributes:
        name: The variant, among ``PLOT_STYLES``.
        background: Colour of the background.
        text: Colour of the text of the boxes and the titles.
        muted: Colour of the labels of the arrows, the note and the brackets.
        box_face: Colour of the inside of a box.
        box_edge: Colour of the outline of a box.
        line: Colour of the arrows and the brackets.
        accents: The accent colours.
    """

    name: str
    background: str
    text: str
    muted: str
    box_face: str
    box_edge: str
    line: str
    accents: DiagramAccents

    def __post_init__(self) -> None:
        if self.name not in PLOT_STYLES:
            raise ValueError(f"name must be one of {PLOT_STYLES}, got {self.name!r}")
        _require_colors(self, ("background", "text", "muted", "box_face", "box_edge", "line"))


@dataclass(frozen=True)
class DiagramText:
    """A line of text of the diagram, left-aligned at a point.

    Attributes:
        text: The text.
        x: Left end of the text [SVG units].
        y: Baseline of the text [SVG units, from the bottom].
    """

    text: str
    x: float
    y: float

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("a text must not be empty")


@dataclass(frozen=True)
class DiagramBox:
    """A box of the diagram.

    Attributes:
        key: Name of the box, unique in the diagram.
        label: Its label; a newline breaks a line.
        x: Its centre, horizontally [SVG units].
        y: Its centre, vertically [SVG units, from the bottom].
        width: Its width [SVG units].
        accent: The accent of its top edge, among ``DIAGRAM_ACCENTS``, or
            ``None`` for none.
        detail: A second, smaller line under the label in the muted colour, or
            ``None`` for none.
    """

    key: str
    label: str
    x: float
    y: float
    width: float
    accent: str | None
    detail: str | None = None

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.key):
            raise ValueError(f"key must be a name, got {self.key!r}")
        if not self.label.strip():
            raise ValueError(f"the box {self.key!r} needs a label")
        _require_positive(self, ("width",))
        if self.detail is not None and not self.detail.strip():
            raise ValueError(f"the detail of the box {self.key!r} must not be empty")
        if self.accent is not None and self.accent not in DIAGRAM_ACCENTS:
            raise ValueError(
                f"accent must be one of {DIAGRAM_ACCENTS} or null, got {self.accent!r}"
            )


@dataclass(frozen=True)
class DiagramArrow:
    """An arrow of the diagram, a polyline from its tail to its head.

    Attributes:
        points: Its corners from the tail to the head [SVG units].
        label: Its label, or ``None`` for none.
        label_x: Where the label is anchored, horizontally [SVG units].
        label_y: Baseline of the label [SVG units].
        align: How the label sits at its anchor: left, center or right.
    """

    points: tuple[tuple[float, float], ...]
    label: str | None = None
    label_x: float | None = None
    label_y: float | None = None
    align: str = "left"

    def __post_init__(self) -> None:
        if len(self.points) < 2:  # noqa: PLR2004 - a tail and a head
            raise ValueError("an arrow needs at least two points")
        if any(a == b for a, b in itertools.pairwise(self.points)):
            raise ValueError(f"two following points of an arrow are equal: {self.points}")
        has_label = self.label is not None
        if has_label != (self.label_x is not None) or has_label != (self.label_y is not None):
            raise ValueError("label, label_x and label_y must be given together, or none")
        if has_label and not self.label.strip():
            raise ValueError("a label of an arrow must not be empty")
        if self.align not in _ALIGNMENTS:
            raise ValueError(f"align must be one of {_ALIGNMENTS}, got {self.align!r}")


@dataclass(frozen=True)
class DiagramNote:
    """A note of the diagram with a dashed line to what it is about.

    Attributes:
        text: The note.
        x: Left end of the text [SVG units].
        y: Baseline of the text [SVG units].
        line: The two ends of the dashed line [SVG units].
    """

    text: str
    x: float
    y: float
    line: tuple[tuple[float, float], tuple[float, float]]

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("a note must not be empty")


@dataclass(frozen=True)
class DiagramBracket:
    """A bracket under a stretch of the diagram, with its text below it.

    Attributes:
        start: Its left end [SVG units].
        end: Its right end [SVG units].
        y: Height of its line [SVG units].
        text: The text under it, centred.
    """

    start: float
    end: float
    y: float
    text: str

    def __post_init__(self) -> None:
        if not self.end > self.start:
            raise ValueError(f"end must be right of start, got {self.start} and {self.end}")
        if not self.text.strip():
            raise ValueError("a bracket needs a text")


@dataclass(frozen=True)
class DiagramConfig:
    """The diagram of "How it works", drawn as SVG with its text as outlines.

    Attributes:
        width: Width of the drawing [SVG units].
        height: Height of the drawing [SVG units].
        font_size: Size of the labels of the arrows, the details of the boxes,
            the notes, the ends and the brackets [SVG units].
        box_font_size: Size of the labels of the boxes [SVG units].
        title_font_size: Size of the titles [SVG units].
        box_height: Height of every box [SVG units].
        corner_radius: Radius of the corners of a box [SVG units].
        line_width: Width of the outlines, arrows and brackets [SVG units].
        accent_height: Height of the accent bar on top of a box [SVG units].
        arrow_head: Length of the head of an arrow [SVG units].
        label_gap: Gap between a bracket and its text [SVG units].
        styles: The colour variants, one per name, none twice.
        titles: The titles of the parts of the diagram.
        boxes: The boxes.
        arrows: The arrows.
        notes: The notes.
        ends: Where a query ends without a path, each at the head of an arrow.
        brackets: The brackets.
    """

    width: float
    height: float
    font_size: float
    box_font_size: float
    title_font_size: float
    box_height: float
    corner_radius: float
    line_width: float
    accent_height: float
    arrow_head: float
    label_gap: float
    styles: tuple[DiagramStyle, ...]
    titles: tuple[DiagramText, ...]
    boxes: tuple[DiagramBox, ...]
    arrows: tuple[DiagramArrow, ...]
    notes: tuple[DiagramNote, ...]
    ends: tuple[DiagramText, ...]
    brackets: tuple[DiagramBracket, ...]

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "width",
                "height",
                "font_size",
                "box_font_size",
                "title_font_size",
                "box_height",
                "corner_radius",
                "line_width",
                "accent_height",
                "arrow_head",
                "label_gap",
            ),
        )
        names = [variant.name for variant in self.styles]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"styles must hold at least one variant, none twice, got {names}")
        keys = [box.key for box in self.boxes]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f"boxes must hold at least one box, every key once, got {keys}")
        if 2 * self.corner_radius > self.box_height:
            raise ValueError("corner_radius must be at most half of box_height")


# Name of the files of a figure: lowercase letters, digits and underscores.
_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")

# The columns of a row of an evaluation table of the final report that a curve of
# the results can run along.
CURVE_COLUMNS = ("candidates", "training_scene_fraction")


def _require_tables(name: str, tables: tuple[str, ...]) -> None:
    """Checks that a field names at least one table of the report, none empty or twice."""
    if not tables or not all(tables) or len(set(tables)) != len(tables):
        raise ValueError(f"{name} must name at least one table, none empty and none twice")


@dataclass(frozen=True)
class MethodColors:
    """Colour of each method in the figures of the results.

    The order RRT-Connect, MoveFree-IL, MoveFree-IL-Hybrid is fixed; the colours were
    validated for every pair of them on white.

    Attributes:
        rrt_connect: Colour of RRT-Connect.
        il: Colour of MoveFree-IL.
        il_hybrid: Colour of MoveFree-IL-Hybrid.
    """

    rrt_connect: str
    il: str
    il_hybrid: str

    def __post_init__(self) -> None:
        _require_colors(self, ("rrt_connect", "il", "il_hybrid"))


@dataclass(frozen=True)
class StageColors:
    """Colour of each stage at which MoveFree-IL-Hybrid ends a query, one hue in their order.

    Attributes:
        check: The query ends when a candidate passes the check.
        repair: The query ends after a local repair.
        fallback: The query ends with RRT-Connect as the fallback.
    """

    check: str
    repair: str
    fallback: str

    def __post_init__(self) -> None:
        _require_colors(self, ("check", "repair", "fallback"))


@dataclass(frozen=True)
class ResultSet:
    """A scene set of the final report shown in the figure of the success rates.

    Attributes:
        table: Name of the evaluation table of the report.
        title: Title of its panel.
    """

    table: str
    title: str


@dataclass(frozen=True)
class StepName:
    """A step of a planner in the figure of the time by step.

    Attributes:
        key: Name of the step in the stored step times of a run, or
            ``postprocessing`` for the post-processing of every method.
        label: Its name in the figure.
    """

    key: str
    label: str


@dataclass(frozen=True)
class CurveFigure:
    """A figure of the success rate of the learned methods along one column of the runs.

    Attributes:
        name: Name of the files of the figure.
        title: Title of the figure.
        tables: The evaluation tables of the report whose runs of MoveFree-IL and
            of MoveFree-IL-Hybrid are the points.
        column: The column of a row that the curve runs along.
        label: Label of the axis along the curve.
        scale: Factor by which the column is shown, such as 100 for a share
            in percent.
        log_scale: Whether the axis along the curve is logarithmic.
        with_time: Whether a second panel shows the median planning time.
    """

    name: str
    title: str
    tables: tuple[str, ...]
    column: str
    label: str
    scale: float = 1.0
    log_scale: bool = False
    with_time: bool = False

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"name must be a name, got {self.name!r}")
        _require_tables("tables", self.tables)
        if self.column not in CURVE_COLUMNS:
            raise ValueError(f"column: expected one of {list(CURVE_COLUMNS)}, got {self.column!r}")
        if not (math.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(f"scale must be positive, got {self.scale}")


@dataclass(frozen=True)
class ResultsFiguresConfig:
    """The figures of the final results, drawn from the final report.

    Attributes:
        methods: Colour of each method, in every style.
        stages: Colour of each stage of MoveFree-IL-Hybrid in the light style, a ramp
            from light to dark.
        dark_stages: The same in the dark style, a ramp from dark to light,
            so that every stage stands out from the dark background.
        styles: The variants every figure is drawn in, among ``PLOT_STYLES``.
        sets: The scene sets of the figure of the success rates, in order.
        success_note: The note under the panels of the figure of the success
            rates, which says what the labels of the runs and the bars mean.
        time_table: The table whose runs the planning times and the time by
            step are taken from.
        steps: The steps of the figure of the time by step, from top to bottom.
        stage_table: The table whose runs of MoveFree-IL-Hybrid the figure of the
            stages is taken from.
        curves: The figures along a column of the runs, such as the number of
            candidates and the size of the training set.
    """

    methods: MethodColors
    stages: StageColors
    dark_stages: StageColors
    styles: tuple[str, ...]
    sets: tuple[ResultSet, ...]
    success_note: str
    time_table: str
    steps: tuple[StepName, ...]
    stage_table: str
    curves: tuple[CurveFigure, ...] = ()

    def __post_init__(self) -> None:
        _check_styles(self.styles)
        if not self.sets:
            raise ValueError("the figure of the success rates needs at least one set")
        _require_tables("sets", tuple(result.table for result in self.sets))
        if not self.success_note.strip():
            raise ValueError("success_note must say what the labels and the bars mean")
        _require_tables("time_table", (self.time_table,))
        _require_tables("stage_table", (self.stage_table,))
        keys = [step.key for step in self.steps]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("steps must name at least one step, and none twice")
        names = [curve.name for curve in self.curves]
        if len(set(names)) != len(names):
            raise ValueError(f"two curves have one name: {names}")


# The four panels of a "How it works" image, in their order.
FOUR_PANELS = 4
# The homotopy labels that a chosen path can be required to have.
_PASSAGES = ("left", "right", "over", "under")


@dataclass(frozen=True)
class SceneRuleLevel:
    """One level of the rule that picks the scene of a four-panel image.

    A condition that is ``None`` (or ``False``) is not asked. The conditions of
    every level come on top of the fixed ones of the image (the MSE path
    collides through the box, the candidates cover two classes or more, the
    chosen candidate passes directly).

    Attributes:
        start_height_max: Largest height of the tool center point above the
            floor at the start [m].
        start_tool_angle_max: Largest angle between the tool axis and straight
            down at the start [rad].
        opposite_sides: The tool center points at the start and at the goal lie
            on opposite sides of the box, along its thickness.
        box_bottom: Lowest and highest height of the bottom of the box [m].
        chosen_passage: Homotopy label that the chosen candidate must have.
    """

    start_height_max: float | None
    start_tool_angle_max: float | None
    opposite_sides: bool
    box_bottom: tuple[float, float] | None
    chosen_passage: str | None

    def __post_init__(self) -> None:
        if self.start_height_max is not None and not self.start_height_max > 0.0:
            raise ValueError(f"start_height_max must be positive, got {self.start_height_max}")
        angle = self.start_tool_angle_max
        if angle is not None and not 0.0 < angle <= math.pi:
            raise ValueError(f"start_tool_angle_max must lie within (0, pi], got {angle}")
        if self.box_bottom is not None and not self.box_bottom[0] < self.box_bottom[1]:
            raise ValueError(f"box_bottom must be a range (low, high), got {self.box_bottom}")
        if self.chosen_passage is not None and self.chosen_passage not in _PASSAGES:
            raise ValueError(
                f"chosen_passage must be one of {_PASSAGES}, got {self.chosen_passage!r}"
            )


@dataclass(frozen=True)
class FourPanelImage:
    """One four-panel image: its scene rule, the scene it finds and its camera.

    Attributes:
        name: Name of its file, without the suffix; it begins with ``FOUR_PANEL_PREFIX``.
        scene_seed: The scene that the rule must find; the image is not made
            if it finds another.
        levels: The levels of the rule, strictest first; the first level that
            finds a scene decides, and within it the lowest scene seed.
        azimuth_offset: Direction of view about the vertical, from the side
            direction of the scene (across the motion from the start to the
            goal, toward the robot base) [rad].
        elevation: Angle of the direction of view above the horizontal; negative
            looks down [rad].
        see_through_start: Draw the robot at the start see-through in the
            panels of the MSE path and of the candidates, where it would hide
            the start of a path.
    """

    name: str
    scene_seed: int
    levels: tuple[SceneRuleLevel, ...]
    azimuth_offset: float
    elevation: float
    see_through_start: bool

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name) or not self.name.startswith(FOUR_PANEL_PREFIX):
            raise ValueError(
                f"name must be lowercase words joined by _ that begin with "
                f"{FOUR_PANEL_PREFIX!r}, got {self.name!r}"
            )
        if self.scene_seed < 0:
            raise ValueError(f"scene_seed must not be negative, got {self.scene_seed}")
        if not self.levels:
            raise ValueError(f"{self.name}: the rule needs at least one level")
        if not -math.pi <= self.azimuth_offset <= math.pi:
            raise ValueError(f"azimuth_offset must lie within [-pi, pi], got {self.azimuth_offset}")
        if not -math.pi / 2.0 < self.elevation < 0.0:
            raise ValueError(f"elevation must look down, within (-pi/2, 0), got {self.elevation}")


@dataclass(frozen=True)
class FourPanelLook:
    """How the four-panel images look: sizes, colours, line radii and text.

    Attributes:
        panel_width: Width of one panel [px]; the image is two panels wide.
        panel_height: Height of one panel [px]; the image is two panels high.
        camera_margin: Free space around what a panel frames; 1 would just fit it.
        box: Colour of the box.
        box_opacity: Opacity of the box, so that the paths inside it show.
        box_edge: Colour of the edges of the box.
        marks: Colour of the ring at the start and of the marker at the goal.
        mse: Colour of the path of MoveFree-IL (MSE).
        candidates: Colour of the candidates of the CVAE and of the chosen one.
        other_candidates: Colour of the candidates that were not chosen.
        collision: Colour of the stretch of a path inside the box.
        path_radius: Radius of the line of the MSE path [m].
        candidate_radius: Radius of the line of a candidate [m].
        other_radius: Radius of the line of a candidate that was not chosen [m].
        chosen_radius: Radius of the line of the chosen candidate [m].
        collision_radius: Radius of the line inside the box [m].
        collision_dot_radius: Radius of the dots where a path enters and leaves the box [m].
        start_ring_radius: Radius of the ring at the start [m].
        goal_radius: Radius of the marker at the goal [m].
        ghost_opacity: Opacity of the see-through robot at the start.
        label_size: Size of the name of the method of a panel [pt].
        caption_size: Size of the caption of a panel [pt].
        text: Colour of the text.
        text_background: Colour of the faint backing of the text, which keeps it
            readable where it lies over the robot.
        text_background_opacity: Opacity of that backing.
        labels: The name of the method of every panel, in order; empty for none.
        captions: The caption of every panel, in order.
        max_kilobytes: Largest size of an image file [KB].
        jpeg_quality: Quality of the JPEG file of an image that a PNG would
            make larger than the budget, 1 to 95.
    """

    panel_width: int
    panel_height: int
    camera_margin: float
    box: str
    box_opacity: float
    box_edge: str
    marks: str
    mse: str
    candidates: str
    other_candidates: str
    collision: str
    path_radius: float
    candidate_radius: float
    other_radius: float
    chosen_radius: float
    collision_radius: float
    collision_dot_radius: float
    start_ring_radius: float
    goal_radius: float
    ghost_opacity: float
    label_size: float
    caption_size: float
    text: str
    text_background: str
    text_background_opacity: float
    labels: tuple[str, ...]
    captions: tuple[str, ...]
    max_kilobytes: float
    jpeg_quality: int

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "panel_width",
                "panel_height",
                "camera_margin",
                "path_radius",
                "candidate_radius",
                "other_radius",
                "chosen_radius",
                "collision_radius",
                "collision_dot_radius",
                "start_ring_radius",
                "goal_radius",
                "label_size",
                "caption_size",
                "max_kilobytes",
            ),
        )
        colors = ("box", "box_edge", "marks", "mse", "candidates", "other_candidates")
        _require_colors(self, (*colors, "collision", "text", "text_background"))
        _require_unit_interval(self, ("box_opacity", "ghost_opacity", "text_background_opacity"))
        if len(self.labels) != FOUR_PANELS or len(self.captions) != FOUR_PANELS:
            raise ValueError(
                f"labels and captions need one entry per panel ({FOUR_PANELS}), got "
                f"{len(self.labels)} and {len(self.captions)}"
            )
        if not all(self.captions):
            raise ValueError("every panel needs a caption")
        if not 1 <= self.jpeg_quality <= _MAX_JPEG_QUALITY:
            raise ValueError(
                f"jpeg_quality must lie within [1, {_MAX_JPEG_QUALITY}], got {self.jpeg_quality}"
            )


@dataclass(frozen=True)
class HowItWorksConfig:
    """The four-panel images of "How it works", made from the stored final test.

    Every panel is rendered from a stored run or recomputed from a stored
    model; nothing is planned. The MSE path and the 16 candidates, which the
    runs do not store, are drawn again from the models of the runs with the seed
    of the query, and the chosen candidate must equal the stored path bit for bit.

    Attributes:
        mse_run: Run of the evaluation of MoveFree-IL (MSE) on the final test.
        il_run: Run of MoveFree-IL (CVAE) on the final test, with the same model
            seed and planner seed.
        hybrid_run: Run of MoveFree-IL-Hybrid (CVAE) on the final test, with the
            same model.
        look: How the images look.
        images: The images.
    """

    mse_run: str
    il_run: str
    hybrid_run: str
    look: FourPanelLook
    images: tuple[FourPanelImage, ...]

    def __post_init__(self) -> None:
        for name in ("mse_run", "il_run", "hybrid_run"):
            _check_run_folder(name, getattr(self, name))
        if not self.images:
            raise ValueError("at least one image is needed")
        names = [image.name for image in self.images]
        if len(set(names)) != len(names):
            raise ValueError(f"every image needs a name of its own, got {names}")


# The stages of a query of MoveFree-IL-Hybrid, in the order of the pipeline.
HERO_STAGES = ("check", "repair", "fallback")


@dataclass(frozen=True)
class HeroSet:
    """A scene set of the hero animation and the run of MoveFree-IL-Hybrid on it.

    Attributes:
        key: Short name that the panels use, e.g. ``final_test``.
        run: Run of ``scripts/evaluate.py`` of MoveFree-IL-Hybrid on the set.
    """

    key: str
    run: str

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.key):
            raise ValueError(f"key must be lowercase words joined by '_', got {self.key!r}")
        _check_run_folder("run", self.run)


@dataclass(frozen=True)
class HeroPanel:
    """One panel of the hero animation: the scene that its rule picks.

    The rule is the lowest scene seed of the set, after the warm-up queries,
    whose query succeeded with a valid trajectory, ended at the stage and, if one
    is given, whose executed path has the homotopy label.

    Attributes:
        set: Key of the scene set.
        stage: Stage at which MoveFree-IL-Hybrid ended: check, repair or fallback.
        passage: Homotopy label of the executed path, or ``None`` for any.
        scene_seed: The seed that the rule finds; the script refuses another.
    """

    set: str
    stage: str
    passage: str | None
    scene_seed: int

    def __post_init__(self) -> None:
        if self.stage not in HERO_STAGES:
            raise ValueError(f"stage must be one of {HERO_STAGES}, got {self.stage!r}")
        if self.passage is not None and self.passage not in _PASSAGES:
            raise ValueError(f"passage must be one of {_PASSAGES} or null, got {self.passage!r}")


@dataclass(frozen=True)
class HeroLook:
    """How the hero animation looks.

    Attributes:
        columns: Panels per row of the grid.
        panel_size: Width and height of a panel [px].
        gap: Space between neighbouring panels [px].
        gap_color: Colour of that space.
        camera_margin: Free space around what a panel frames; 1 would just fit it.
        box: Colour of the box; it is opaque.
        box_edge: Colour of the edges of the box.
        path: Colour of the path, that of MoveFree-IL-Hybrid.
        path_radius: Radius of the line of the path [m].
        marks: Colour of the ring at the start and of the marker at the goal.
        start_ring_radius: Radius of the ring at the start [m].
        goal_radius: Radius of the marker at the goal [m].
    """

    columns: int
    panel_size: int
    gap: int
    gap_color: str
    camera_margin: float
    box: str
    box_edge: str
    path: str
    path_radius: float
    marks: str
    start_ring_radius: float
    goal_radius: float

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "columns",
                "panel_size",
                "camera_margin",
                "path_radius",
                "start_ring_radius",
                "goal_radius",
            ),
        )
        if self.gap < 0:
            raise ValueError(f"gap must not be negative, got {self.gap}")
        if self.camera_margin < 1.0:
            raise ValueError(f"camera_margin must be at least 1, got {self.camera_margin}")
        _require_colors(self, ("gap_color", "box", "box_edge", "path", "marks"))


@dataclass(frozen=True)
class HeroViews:
    """The views from which the camera of a panel is chosen.

    Every view is an azimuth, relative to the direction across the motion of the
    scene toward the robot base, and an elevation; the camera frames the scene
    from each and is scored by the share of the path that it hides: behind the
    robot at the start or at the goal, or behind the box; that it shows over the
    box in the image, where a free path would read as crossing it; and by the
    share of the robot that the box hides. The view chosen is the first, with the
    elevations in the outer and the azimuths in the inner loop, whose score is
    within ``tolerance`` of the least.

    Attributes:
        azimuth_offsets: Azimuths relative to the direction across the motion [rad].
        elevations: Elevations of the direction of view, below 0: from above [rad].
        end_distance: Path samples closer than this to the start or the goal are
            not counted; the wrist of the robot surrounds them [m].
        depth_tolerance: A path sample counts as hidden if something is more than
            this much nearer to the camera at its pixel [m].
        tolerance: A view is as good as the best if its score is at most this
            much higher, as a share of the path.
    """

    azimuth_offsets: tuple[float, ...]
    elevations: tuple[float, ...]
    end_distance: float
    depth_tolerance: float
    tolerance: float

    def __post_init__(self) -> None:
        if not self.azimuth_offsets or not self.elevations:
            raise ValueError("at least one azimuth and one elevation are needed")
        if any(abs(offset) > math.pi for offset in self.azimuth_offsets):
            raise ValueError("every azimuth offset must lie within [-pi, pi]")
        if any(not -math.pi / 2.0 < elevation < 0.0 for elevation in self.elevations):
            raise ValueError("every elevation must lie within (-pi/2, 0): a view from above")
        _require_positive(self, ("end_distance", "depth_tolerance"))
        if not 0.0 <= self.tolerance < 1.0:
            raise ValueError(f"tolerance must lie within [0, 1), got {self.tolerance}")


@dataclass(frozen=True)
class HeroTiming:
    """The timing of the hero animation; the motions are played in real time.

    Attributes:
        frames_per_second: Frame rate.
        start_hold: Every robot rests at its start this long [s].
        end_hold: After the longest motion, all rest at their goals this long [s].
        ghost_fade: The ghost at the goal fades out over this time, ending as the
            robot reaches the goal [s]; 0 leaves it out from then on.
    """

    frames_per_second: int
    start_hold: float
    end_hold: float
    ghost_fade: float

    def __post_init__(self) -> None:
        _require_positive(self, ("frames_per_second",))
        if self.start_hold < 0.0 or self.end_hold < 0.0 or self.ghost_fade < 0.0:
            raise ValueError("the holds and the fade must not be negative")


@dataclass(frozen=True)
class HeroConfig:
    """The hero animation of the README: MoveFree-IL-Hybrid on several scenes at once.

    Every panel plays the stored timed trajectory of one query; nothing is planned.

    Attributes:
        sets: The scene sets and their runs.
        panels: The panels, row by row.
        look: How the animation looks.
        views: The views from which each camera is chosen.
        timing: Its timing.
    """

    sets: tuple[HeroSet, ...]
    panels: tuple[HeroPanel, ...]
    look: HeroLook
    views: HeroViews
    timing: HeroTiming

    def __post_init__(self) -> None:
        keys = [entry.key for entry in self.sets]
        if len(set(keys)) != len(keys):
            raise ValueError(f"every set needs a key of its own, got {keys}")
        if not self.panels or len(self.panels) % self.look.columns:
            raise ValueError(
                f"the panels must fill whole rows of {self.look.columns}, got {len(self.panels)}"
            )
        unknown = sorted({panel.set for panel in self.panels} - set(keys))
        if unknown:
            raise ValueError(f"panels of unknown sets: {unknown}")
        picked = [(panel.set, panel.scene_seed) for panel in self.panels]
        if len(set(picked)) != len(picked):
            raise ValueError("every panel needs a scene of its own")


@dataclass(frozen=True)
class ExampleRuns:
    """The runs of ``scripts/evaluate.py`` of the three methods on one scene set.

    Attributes:
        rrt_connect: Run folder of RRT-Connect.
        il: Run folder of MoveFree-IL.
        il_hybrid: Run folder of MoveFree-IL-Hybrid.
    """

    rrt_connect: str
    il: str
    il_hybrid: str

    def __post_init__(self) -> None:
        for name in ("rrt_connect", "il", "il_hybrid"):
            _check_run_folder(name, getattr(self, name))


@dataclass(frozen=True)
class MethodsSet:
    """A scene set of the animation of the methods and its runs.

    Attributes:
        table: Name of the set as the rule of the example scenes names it,
            e.g. ``final_test``.
        runs: The runs of the three methods on it.
    """

    table: str
    runs: ExampleRuns

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.table):
            raise ValueError(f"table must be lowercase words joined by '_', got {self.table!r}")


@dataclass(frozen=True)
class AddedScene:
    """A scene of the animation of the methods that the rule does not choose.

    Attributes:
        name: Its name, lowercase words joined by ``_``; a clip shows it by it.
        table: The set it belongs to, one of the sets of the animation.
        scene_seed: Its scene seed.
        origin: Where it comes from, so that the choice stays traceable.
    """

    name: str
    table: str
    scene_seed: int
    origin: str

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"name must be lowercase words joined by '_', got {self.name!r}")
        if not _NAME.fullmatch(self.table):
            raise ValueError(f"table must be lowercase words joined by '_', got {self.table!r}")
        if self.scene_seed < 0:
            raise ValueError(f"scene_seed must not be negative, got {self.scene_seed}")
        if not self.origin.strip():
            raise ValueError(f"{self.name}: an added scene needs its origin")


@dataclass(frozen=True)
class MethodsClip:
    r"""One scene of the animation of the methods, seen from a fixed view.

    Attributes:
        example: The example scene that the clip shows: a homotopy class of
            the rule, the out-of-distribution set of the rule, or the name of
            an added scene.
        scene_seed: The seed that the rule finds, or that of the added scene;
            the script refuses another.
        azimuth_offset: Azimuth of the view, relative to the direction across
            the motion of RRT-Connect toward the robot base [rad].
        elevation: Elevation of the view, below 0: from above [rad].
        caption: The caption above the panels; ``$\cdot$`` sets a middle dot.
    """

    example: str
    scene_seed: int
    azimuth_offset: float
    elevation: float
    caption: str

    def __post_init__(self) -> None:
        if self.scene_seed < 0:
            raise ValueError(f"scene_seed must not be negative, got {self.scene_seed}")
        if not (math.isfinite(self.azimuth_offset) and abs(self.azimuth_offset) <= math.pi):
            raise ValueError(f"azimuth_offset must lie within [-pi, pi], got {self.azimuth_offset}")
        if not -math.pi / 2.0 < self.elevation < 0.0:
            raise ValueError(f"elevation must lie within (-pi/2, 0), got {self.elevation}")
        if not self.caption.strip():
            raise ValueError("a clip needs a caption")


@dataclass(frozen=True)
class MethodNames:
    """The short name of each method in the labels of the panels.

    Attributes:
        rrt_connect: Name of RRT-Connect.
        il: Name of MoveFree-IL.
        il_hybrid: Name of MoveFree-IL-Hybrid.
    """

    rrt_connect: str
    il: str
    il_hybrid: str

    def __post_init__(self) -> None:
        for name in ("rrt_connect", "il", "il_hybrid"):
            if not getattr(self, name).strip():
                raise ValueError(f"the name of {name} must not be empty")


@dataclass(frozen=True)
class MethodsLook:
    """How the animation of the methods looks.

    A frame is a row with the caption of its scene, a row with the label of
    every panel, and the three panels side by side.

    Attributes:
        panel_width: Width of a panel [px].
        panel_height: Height of a panel [px].
        gap: Space between neighbouring panels [px].
        gap_color: Colour of that space.
        background: Colour of the rows of text.
        text: Colour of the text.
        font_size: Size of the text [px].
        row_height: Height of a row of text [px].
        camera_margin: Free space around what a clip frames; 1 would just fit it.
        box: Colour of the box; it is opaque.
        box_edge: Colour of the edges of the box.
        colors: Colour of the path of each method.
        names: Short name of each method in the labels.
        marks: Colour of the ring at the start and of the marker at the goal.
        path_radius: Radius of the line of a path [m].
        start_ring_radius: Radius of the ring at the start [m].
        goal_radius: Radius of the marker at the goal [m].
        repaired: Word for MoveFree-IL-Hybrid's stage when it repaired a candidate.
        fell_back: Word for its stage when it fell back to RRT-Connect.
        no_path: Label text of a method without a path; ``{status}`` is its status.
    """

    panel_width: int
    panel_height: int
    gap: int
    gap_color: str
    background: str
    text: str
    font_size: int
    row_height: int
    camera_margin: float
    box: str
    box_edge: str
    colors: MethodColors
    names: MethodNames
    marks: str
    path_radius: float
    start_ring_radius: float
    goal_radius: float
    repaired: str
    fell_back: str
    no_path: str

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "panel_width",
                "panel_height",
                "font_size",
                "row_height",
                "camera_margin",
                "path_radius",
                "start_ring_radius",
                "goal_radius",
            ),
        )
        if self.gap < 0:
            raise ValueError(f"gap must not be negative, got {self.gap}")
        if self.camera_margin < 1.0:
            raise ValueError(f"camera_margin must be at least 1, got {self.camera_margin}")
        if self.font_size >= self.row_height:
            raise ValueError("font_size must be smaller than row_height")
        _require_colors(self, ("gap_color", "background", "text", "box", "box_edge", "marks"))
        if not (self.repaired.strip() and self.fell_back.strip()):
            raise ValueError("repaired and fell_back must not be empty")
        if "{status}" not in self.no_path:
            raise ValueError(f"no_path must hold {{status}}, got {self.no_path!r}")
        try:
            self.no_path.format(status="")
        except (IndexError, KeyError, ValueError) as err:
            raise ValueError(
                f"no_path may hold no other field than {{status}}, got {self.no_path!r}"
            ) from err


@dataclass(frozen=True)
class MethodsScoring:
    """How the fixed view of a clip is scored; the score is recorded, not used to choose.

    Attributes:
        end_distance: Path samples closer than this to the start or the goal are
            not counted [m].
        depth_tolerance: A path sample counts as hidden if something is more than
            this much nearer to the camera at its pixel [m].
    """

    end_distance: float
    depth_tolerance: float

    def __post_init__(self) -> None:
        _require_positive(self, ("end_distance", "depth_tolerance"))


@dataclass(frozen=True)
class MethodsStatic:
    """The still image of the animation: every clip at its end, as its last frame shows it.

    Attributes:
        width: Width of the image [px]; it is scaled to it.
        max_kilobytes: Largest size of the image [kB, 10^3 bytes]: a larger PNG
            is written as a JPEG.
        jpeg_quality: Quality of the JPEG, 1 to 95.
    """

    width: int
    max_kilobytes: float
    jpeg_quality: int

    def __post_init__(self) -> None:
        _require_positive(self, ("width", "max_kilobytes"))
        if not 1 <= self.jpeg_quality <= _MAX_JPEG_QUALITY:
            raise ValueError(
                f"jpeg_quality must lie within [1, {_MAX_JPEG_QUALITY}], got {self.jpeg_quality}"
            )


@dataclass(frozen=True)
class MethodsRenderConfig:
    """The animation of the three methods: one clip per example scene, each from a fixed view.

    Every panel plays the stored timed trajectory of one method in real time;
    nothing is planned. The scenes are those of the rule of the example scenes,
    which the script applies again and checks against the seeds of the clips,
    and the added scenes, each named with its origin.

    Attributes:
        sets: The scene sets of the rule and their runs.
        examples: The rule of the example scenes, as the path-quality analysis has it.
        added_scenes: The scenes that the rule does not choose.
        clips: The clips in the order in which they play: one per class of the
            rule and the out-of-distribution scene, in the order of the rule,
            and one per added scene anywhere among them.
        look: How the animation looks.
        scoring: How the views are scored.
        timing: The timing of every clip.
        static: The still image.
    """

    sets: tuple[MethodsSet, ...]
    examples: ExampleScenesConfig
    added_scenes: tuple[AddedScene, ...]
    clips: tuple[MethodsClip, ...]
    look: MethodsLook
    scoring: MethodsScoring
    timing: HeroTiming
    static: MethodsStatic

    def __post_init__(self) -> None:
        tables = [entry.table for entry in self.sets]
        if len(set(tables)) != len(tables):
            raise ValueError(f"every set needs a table of its own, got {tables}")
        for needed in (self.examples.table, self.examples.ood_table):
            if needed not in tables:
                raise ValueError(f"the rule names the set {needed}, which sets lack")
        expected = [*self.examples.passages, self.examples.ood_table]
        added = {scene.name: scene for scene in self.added_scenes}
        if len(added) != len(self.added_scenes) or set(added) & set(expected):
            raise ValueError(
                f"every added scene needs a name of its own, none of {expected}, "
                f"got {[scene.name for scene in self.added_scenes]}"
            )
        for scene in self.added_scenes:
            if scene.table not in tables:
                raise ValueError(
                    f"{scene.name}: the added scene names the set {scene.table}, which sets lack"
                )
        shown = [clip.example for clip in self.clips]
        if [example for example in shown if example not in added] != expected:
            raise ValueError(f"the clips must show the examples {expected} in order, got {shown}")
        if sorted(example for example in shown if example in added) != sorted(added):
            raise ValueError(f"the clips must show every added scene once, got {shown}")
        for clip in self.clips:
            if clip.example in added and clip.scene_seed != added[clip.example].scene_seed:
                raise ValueError(
                    f"{clip.example}: the clip names scene {clip.scene_seed}, the added scene "
                    f"is {added[clip.example].scene_seed}"
                )
