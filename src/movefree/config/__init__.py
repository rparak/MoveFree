"""YAML configuration loaded into typed dataclasses with strict validation."""

from movefree.config.analysis import ClassSpreadConfig, ModelAnalysisConfig, OverfitCheckConfig
from movefree.config.collision import CollisionConfig
from movefree.config.dataset import DatasetConfig, SplitConfig
from movefree.config.evaluation import METHODS, EvaluationConfig
from movefree.config.loader import ConfigError, from_dict, load_config, load_yaml, to_data
from movefree.config.planner import RRTConnectConfig, RRTConnectPlannerConfig, ShortcutConfig
from movefree.config.postprocessing import (
    PostProcessingConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.config.robot import (
    JointConfig,
    ModelSourceConfig,
    RobotCollisionConfig,
    RobotConfig,
    RobotReachabilityConfig,
)
from movefree.config.scene import MAX_OBSTACLES, Interval, ObstacleConfig, SceneConfig
from movefree.config.training import (
    Device,
    Model,
    NetworkConfig,
    OptimizationConfig,
    Selection,
    TrainingConfig,
    TrainingDataConfig,
    ValidationConfig,
)
from movefree.config.viz import (
    CameraConfig,
    DirectPathFigureConfig,
    FloorConfig,
    ImageConfig,
    LightingConfig,
    MotionGifConfig,
    MseProblemFigureConfig,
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
    "METHODS",
    "CameraConfig",
    "ClassSpreadConfig",
    "CollisionConfig",
    "ConfigError",
    "DatasetConfig",
    "Device",
    "DirectPathFigureConfig",
    "EvaluationConfig",
    "FloorConfig",
    "ImageConfig",
    "Interval",
    "JointConfig",
    "LightingConfig",
    "ModelSourceConfig",
    "Model",
    "ModelAnalysisConfig",
    "MotionGifConfig",
    "MseProblemFigureConfig",
    "NetworkConfig",
    "ObstacleConfig",
    "OptimizationConfig",
    "OverfitCheckConfig",
    "OverlayConfig",
    "PaletteConfig",
    "PassageColors",
    "PlaybackConfig",
    "PlotPaletteConfig",
    "PostProcessingConfig",
    "RobotCollisionConfig",
    "RRTConnectConfig",
    "RRTConnectPlannerConfig",
    "ReadmeAssetsConfig",
    "RenderConfig",
    "RobotConfig",
    "RobotReachabilityConfig",
    "SceneConfig",
    "Selection",
    "ShortcutConfig",
    "SplineConfig",
    "SplitConfig",
    "SurveyPlotsConfig",
    "TimeParametrizationConfig",
    "TrainingConfig",
    "TrainingDataConfig",
    "ValidationConfig",
    "from_dict",
    "hex_to_rgb",
    "load_config",
    "load_yaml",
    "to_data",
]
