"""MuJoCo replay, plots and video."""

from movefree.viz.planned import DisplayPath, PlannedScene, plan_for_display
from movefree.viz.playback import constant_speed_frames, playback_frames
from movefree.viz.plots import (
    PlotStyleError,
    plot_distinct_classes,
    plot_passage_shares,
    plot_style,
    save_figure,
)
from movefree.viz.scene import (
    PathOverlay,
    SceneRenderer,
    build_visual_model,
    passage_color,
    planned_path_overlay,
    raw_path_overlay,
    shaded,
)

__all__ = [
    "DisplayPath",
    "PathOverlay",
    "PlannedScene",
    "PlotStyleError",
    "SceneRenderer",
    "build_visual_model",
    "constant_speed_frames",
    "passage_color",
    "plan_for_display",
    "plot_distinct_classes",
    "plot_passage_shares",
    "plot_style",
    "planned_path_overlay",
    "playback_frames",
    "raw_path_overlay",
    "save_figure",
    "shaded",
]
