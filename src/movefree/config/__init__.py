"""YAML configuration loaded into typed dataclasses with strict validation."""

from movefree.config.collision import CollisionConfig
from movefree.config.dataset import DatasetConfig, SplitConfig
from movefree.config.loader import ConfigError, from_dict, load_config, load_yaml, to_data
from movefree.config.planner import RRTConnectConfig, RRTConnectPlannerConfig, ShortcutConfig
from movefree.config.robot import (
    JointConfig,
    ModelSourceConfig,
    RobotCollisionConfig,
    RobotConfig,
    RobotReachabilityConfig,
)
from movefree.config.scene import MAX_OBSTACLES, Interval, ObstacleConfig, SceneConfig
from movefree.config.viz import (
    CameraConfig,
    FloorConfig,
    ImageConfig,
    LightingConfig,
    OverlayConfig,
    PaletteConfig,
    PassageColors,
    PlaybackConfig,
    PlotPaletteConfig,
    ReadmeAssetsConfig,
    RenderConfig,
    SurveyPlotsConfig,
    hex_to_rgb,
)

__all__ = [
    "MAX_OBSTACLES",
    "CameraConfig",
    "CollisionConfig",
    "ConfigError",
    "DatasetConfig",
    "FloorConfig",
    "ImageConfig",
    "Interval",
    "JointConfig",
    "LightingConfig",
    "ModelSourceConfig",
    "ObstacleConfig",
    "OverlayConfig",
    "PaletteConfig",
    "PassageColors",
    "PlaybackConfig",
    "PlotPaletteConfig",
    "RobotCollisionConfig",
    "RRTConnectConfig",
    "RRTConnectPlannerConfig",
    "ReadmeAssetsConfig",
    "RenderConfig",
    "RobotConfig",
    "RobotReachabilityConfig",
    "SceneConfig",
    "ShortcutConfig",
    "SplitConfig",
    "SurveyPlotsConfig",
    "from_dict",
    "hex_to_rgb",
    "load_config",
    "load_yaml",
    "to_data",
]
