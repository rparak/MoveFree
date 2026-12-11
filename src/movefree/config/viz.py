"""Configuration schemas of visualization (``configs/viz/``).

``render.yaml`` (``RenderConfig``) holds everything that decides how a rendered
scene looks: the image, the camera, the lights, the colour palette, the floor,
the path overlay and the playback. It also holds the colours of plots.
``readme_assets.yaml`` (``ReadmeAssetsConfig``) names the stored runs that the
figures of the README are made from. ``mse_problem.yaml``
(``MseProblemFigureConfig``) says how the picture of the MSE problem is made.
``results.yaml`` (``ResultsFiguresConfig``) says which figures of the results of
phase 5 are drawn from the final report, and in which colours.

Units: angles in radians, lengths in meters, time in seconds. Colours are hex
strings ``#rrggbb``; opacities and light intensities lie within [0, 1].
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from pathlib import Path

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
        direct_path: Colour of the straight joint-space motion from the start
            to the goal, of the mark on it and of the robot that is drawn on
            it; a diagnostic of the scene generator.
        direct_ghost_opacity: Opacity of that robot.
        direct_obstacle_opacity: Opacity of the box while the direct motion is
            drawn: the mark on the motion lies inside the box and is seen
            only through it.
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
    direct_path: str
    direct_ghost_opacity: float
    direct_obstacle_opacity: float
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
                "direct_path",
            ),
        )
        _require_unit_interval(
            self,
            (
                "obstacle_opacity",
                "ghost_opacity",
                "direct_ghost_opacity",
                "direct_obstacle_opacity",
            ),
        )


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
        direct_path_radius: Radius of the dashed line of the straight
            joint-space motion from the start to the goal [m].
        direct_path_dash: Length of a dash of that line, and of the gap
            between two dashes [m].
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
    direct_path_radius: float
    direct_path_dash: float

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
                "direct_path_radius",
                "direct_path_dash",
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


def _check_gif_settings(config: MotionGifConfig | MethodsAnimationConfig) -> None:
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
    if not 0 <= config.palette_outlier_colors < _COLOR_LEVELS:
        raise ValueError(
            f"palette_outlier_colors must lie within [0, {_COLOR_LEVELS}), "
            f"got {config.palette_outlier_colors}"
        )


def _check_run_folder(name: str, run: str) -> None:
    """Checks that a field names a run folder."""
    if not _RUN_FOLDER.fullmatch(run):
        raise ValueError(
            f"{name} must be the name of a run folder, <YYYY-MM-DD_HHMM>_<name>, got {run!r}"
        )


@dataclass(frozen=True)
class MethodFramesRuns:
    """The frames runs of one scene, one per method.

    Each is a run of ``scripts/replay.py --mode frames --evaluation-run`` of an
    evaluation run of its method.

    Attributes:
        rrt_connect: Run folder of the frames of RRT-Connect.
        il: Run folder of the frames of pure IL.
        il_hybrid: Run folder of the frames of IL-Hybrid.
    """

    rrt_connect: str
    il: str
    il_hybrid: str

    def __post_init__(self) -> None:
        for name in ("rrt_connect", "il", "il_hybrid"):
            _check_run_folder(name, getattr(self, name))


@dataclass(frozen=True)
class MethodClip:
    """One scene of the animation of the methods: the three methods side by side.

    Attributes:
        title: Title of the scene, shown above the panels.
        scene_seed: Seed of the scene in the frames runs.
        frames_runs: The frames runs of the methods.
    """

    title: str
    scene_seed: int
    frames_runs: MethodFramesRuns

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("a clip needs a title")
        if self.scene_seed < 0:
            raise ValueError(f"scene_seed must not be negative, got {self.scene_seed}")


# The largest constant rate factor of the H.264 encoder.
_MAX_CRF = 51


@dataclass(frozen=True)
class MethodsAnimationConfig:
    """The animation of the three methods on a few scenes, as an animated picture and a video.

    Every clip shows one scene: the motions of the three methods side by side,
    each panel with the name of its method and its planning time above it,
    played together in real time; a panel whose motion has ended holds its
    last frame until the longest one ends.

    Attributes:
        clips: The scenes, in the order in which they are played.
        panel_width: Width of the picture of one method [px]; even, so that
            the video can be encoded.
        title_height: Height of the row of the title of a clip [px].
        label_height: Height of the row of the labels of the panels [px].
        font_size: Size of the text [px].
        background: Colour of the rows of the text, hex.
        text_color: Colour of the text, hex.
        clip_hold: Time for which the last frame of a clip is shown longer [s].
        max_megabytes: Largest size of the animated picture [MB, 10^6 bytes].
        video_crf: Constant rate factor of the H.264 video, 0 (lossless) to
            51; lower is better and larger.
        dither_strength: See ``MotionGifConfig``.
        palette_frames: See ``MotionGifConfig``.
        palette_count_exponent: See ``MotionGifConfig``.
        palette_outlier_colors: See ``MotionGifConfig``.
        palette_refinements: See ``MotionGifConfig``.
    """

    clips: tuple[MethodClip, ...]
    panel_width: int
    title_height: int
    label_height: int
    font_size: int
    background: str
    text_color: str
    clip_hold: float
    max_megabytes: float
    video_crf: int
    dither_strength: float
    palette_frames: int
    palette_count_exponent: float
    palette_outlier_colors: int
    palette_refinements: int

    def __post_init__(self) -> None:
        if not self.clips:
            raise ValueError("the animation of the methods needs at least one clip")
        if self.panel_width < _EVEN or self.panel_width % _EVEN:
            raise ValueError(f"panel_width must be even and positive, got {self.panel_width}")
        if self.title_height < 1 or self.label_height < 1 or self.font_size < 1:
            raise ValueError("title_height, label_height and font_size must be at least 1")
        _require_colors(self, ("background", "text_color"))
        if not (math.isfinite(self.clip_hold) and self.clip_hold >= 0.0):
            raise ValueError(f"clip_hold must be finite and not negative, got {self.clip_hold}")
        if not 0 <= self.video_crf <= _MAX_CRF:
            raise ValueError(f"video_crf must lie within [0, {_MAX_CRF}], got {self.video_crf}")
        _check_gif_settings(self)


# A video of H.264 in 4:2:0 needs an even width and height.
_EVEN = 2


@dataclass(frozen=True)
class TrainingCurvesConfig:
    """The training runs that the figure of the training of the README shows.

    Attributes:
        cvae_run: Run folder of ``scripts/train.py`` of the CVAE.
        mse_run: Run folder of ``scripts/train.py`` of the MSE baseline.
        cvae_color: Colour of the CVAE, hex.
        mse_color: Colour of the MSE baseline, hex.
    """

    cvae_run: str
    mse_run: str
    cvae_color: str
    mse_color: str

    def __post_init__(self) -> None:
        _check_run_folder("cvae_run", self.cvae_run)
        _check_run_folder("mse_run", self.mse_run)
        _require_colors(self, ("cvae_color", "mse_color"))


@dataclass(frozen=True)
class ResultFiguresAssetConfig:
    """The figures of the results that the README shows, from a run of ``scripts/plot_results.py``.

    Attributes:
        run: Run folder of ``scripts/plot_results.py``.
        figures: Names of its figures that are copied, as PDF and PNG.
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
class DirectPathFigureConfig:
    """The stored run that the figure of the direct motion of a scene is taken from.

    Attributes:
        run: Name of the run folder of ``scripts/replay.py --mode image
            --direct-path`` that holds the image.
        scene_seed: Seed of the scene of that run that is shown.
    """

    run: str
    scene_seed: int

    def __post_init__(self) -> None:
        if not _RUN_FOLDER.fullmatch(self.run):
            raise ValueError(
                f"run must be the name of a run folder, <YYYY-MM-DD_HHMM>_<name>, got {self.run!r}"
            )
        if self.scene_seed < 0:
            raise ValueError(f"scene_seed must not be negative, got {self.scene_seed}")


# The names of the homotopy classes, as the palettes name their colours.
_PASSAGE_NAMES = tuple(field.name for field in dataclasses.fields(PassageColors))
# Two ways around an obstacle are needed for a mean of them.
_MIN_CLASSES = 2


@dataclass(frozen=True)
class MseProblemFigureConfig:
    """The picture of the MSE problem: an averaged path through the box, next to the expert.

    The scene is chosen by a rule, not by eye: a validation scene in which
    the expert found every class of ``expert_classes`` and in which the path
    of the model has a link whose axis passes through the box; of the scenes
    that qualify, the one with the lowest seed.

    Attributes:
        render: Render config, as a path relative to ``configs/``.
        expert_classes: The homotopy classes that the expert must have found
            in the scene, at least two different ones of ``left``, ``right``,
            ``over`` and ``under``. One expert path of each is drawn: the one
            with the lowest planner seed.
        obstacle_opacity: Opacity of the box in the picture, within [0, 1];
            below 1 the link inside the box is seen.
        collision_ghost_opacity: Opacity of the robot that is drawn at a
            configuration of the path of the model at which a link passes
            through the box, within [0, 1].
    """

    render: Path
    expert_classes: tuple[str, ...]
    obstacle_opacity: float
    collision_ghost_opacity: float

    def __post_init__(self) -> None:
        classes = self.expert_classes
        unknown = [name for name in classes if name not in _PASSAGE_NAMES]
        if unknown or len(set(classes)) != len(classes) or len(classes) < _MIN_CLASSES:
            raise ValueError(
                f"expert_classes must name at least {_MIN_CLASSES} different classes of "
                f"{', '.join(_PASSAGE_NAMES)}, got {list(classes)}"
            )
        _require_unit_interval(self, ("obstacle_opacity", "collision_ghost_opacity"))


@dataclass(frozen=True)
class ReadmeAssetsConfig:
    """The stored runs that the assets of the README are made from.

    Attributes:
        survey_plots: Runs of the survey plots.
        motion: Run of the animated picture of a motion; ``None`` as long as
            the README has none.
        direct_path: Run of the figure of the direct motion of a scene;
            ``None`` as long as the README has none.
        results: Run of the figures of the results; ``None`` for none.
        training: Runs of the figure of the training; ``None`` for none.
        methods: Runs of the animation of the methods; ``None`` for none.
    """

    survey_plots: SurveyPlotsConfig
    motion: MotionGifConfig | None
    direct_path: DirectPathFigureConfig | None
    results: ResultFiguresAssetConfig | None = None
    training: TrainingCurvesConfig | None = None
    methods: MethodsAnimationConfig | None = None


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

    The order RRT-Connect, pure IL, IL-Hybrid is fixed; the colours were
    validated for every pair of them on white.

    Attributes:
        rrt_connect: Colour of RRT-Connect.
        il: Colour of pure IL.
        il_hybrid: Colour of IL-Hybrid.
    """

    rrt_connect: str
    il: str
    il_hybrid: str

    def __post_init__(self) -> None:
        _require_colors(self, ("rrt_connect", "il", "il_hybrid"))


@dataclass(frozen=True)
class StageColors:
    """Colour of each stage at which IL-Hybrid ends a query, a ramp from light to dark.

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
        tables: The evaluation tables of the report whose runs of pure IL and
            of IL-Hybrid are the points.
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
    """The figures of the results of phase 5, drawn from the final report.

    Attributes:
        methods: Colour of each method.
        stages: Colour of each stage of IL-Hybrid.
        sets: The scene sets of the figure of the success rates, in order.
        time_table: The table whose runs the planning times and the time by
            step are taken from.
        steps: The steps of the figure of the time by step, from top to bottom.
        stage_table: The table whose runs of IL-Hybrid the figure of the
            stages is taken from.
        curves: The figures along a column of the runs, such as the number of
            candidates and the size of the training set.
    """

    methods: MethodColors
    stages: StageColors
    sets: tuple[ResultSet, ...]
    time_table: str
    steps: tuple[StepName, ...]
    stage_table: str
    curves: tuple[CurveFigure, ...] = ()

    def __post_init__(self) -> None:
        if not self.sets:
            raise ValueError("the figure of the success rates needs at least one set")
        _require_tables("sets", tuple(result.table for result in self.sets))
        _require_tables("time_table", (self.time_table,))
        _require_tables("stage_table", (self.stage_table,))
        keys = [step.key for step in self.steps]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("steps must name at least one step, and none twice")
        names = [curve.name for curve in self.curves]
        if len(set(names)) != len(names):
            raise ValueError(f"two curves have one name: {names}")
