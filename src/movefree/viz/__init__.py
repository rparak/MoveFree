"""MuJoCo replay, plots and video."""

from movefree.viz.camera import CameraPose, camera_axes, fit_camera
from movefree.viz.direct import DirectMotion, direct_motion
from movefree.viz.planned import DisplayPath, PlannedScene, plan_for_display, stored_for_display
from movefree.viz.playback import constant_speed_frames, playback_frames, trajectory_frames
from movefree.viz.plots import (
    PlotStyleError,
    plot_deviations,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
)
from movefree.viz.scene import (
    DirectionMarks,
    GhostOverlay,
    PathOverlay,
    SceneRenderer,
    build_visual_model,
    class_path_overlay,
    direct_ghost,
    direct_path_overlay,
    path_color,
    planned_path_overlay,
    raw_path_overlay,
)

__all__ = [
    "CameraPose",
    "DirectMotion",
    "DirectionMarks",
    "DisplayPath",
    "GhostOverlay",
    "PathOverlay",
    "PlannedScene",
    "PlotStyleError",
    "SceneRenderer",
    "build_visual_model",
    "camera_axes",
    "class_path_overlay",
    "constant_speed_frames",
    "direct_ghost",
    "direct_motion",
    "direct_path_overlay",
    "fit_camera",
    "path_color",
    "plan_for_display",
    "stored_for_display",
    "plot_deviations",
    "plot_distinct_classes",
    "plot_passage_shares",
    "plot_style",
    "planned_path_overlay",
    "playback_frames",
    "raw_path_overlay",
    "save_figure",
    "trajectory_frames",
]
