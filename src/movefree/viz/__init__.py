"""MuJoCo replay, plots and video."""

from movefree.viz.camera import CameraPose, camera_axes, fit_camera
from movefree.viz.planned import DisplayPath, PlannedScene, plan_for_display, stored_for_display
from movefree.viz.playback import constant_speed_frames, playback_frames, trajectory_frames
from movefree.viz.plots import (
    PlotStyleError,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
)
from movefree.viz.scene import (
    DirectionMarks,
    PathOverlay,
    SceneRenderer,
    build_visual_model,
    path_color,
    planned_path_overlay,
    raw_path_overlay,
)
from movefree.viz.window import ViewerWindowError, play_in_window

__all__ = [
    "CameraPose",
    "DirectionMarks",
    "DisplayPath",
    "PathOverlay",
    "PlannedScene",
    "PlotStyleError",
    "SceneRenderer",
    "ViewerWindowError",
    "build_visual_model",
    "camera_axes",
    "constant_speed_frames",
    "fit_camera",
    "path_color",
    "plan_for_display",
    "stored_for_display",
    "plot_distinct_classes",
    "plot_passage_shares",
    "plot_style",
    "planned_path_overlay",
    "play_in_window",
    "playback_frames",
    "raw_path_overlay",
    "save_figure",
    "trajectory_frames",
]
