"""YAML configuration loaded into typed dataclasses with strict validation."""

from movefree.config.collision import CollisionConfig
from movefree.config.loader import ConfigError, from_dict, load_config, load_yaml, to_data
from movefree.config.planner import RRTConnectConfig, RRTConnectPlannerConfig
from movefree.config.robot import (
    JointConfig,
    ModelSourceConfig,
    RobotCollisionConfig,
    RobotConfig,
)
from movefree.config.scene import (
    MAX_OBSTACLES,
    CountRange,
    Interval,
    ObstacleConfig,
    SceneConfig,
)

__all__ = [
    "MAX_OBSTACLES",
    "CollisionConfig",
    "ConfigError",
    "CountRange",
    "Interval",
    "JointConfig",
    "ModelSourceConfig",
    "ObstacleConfig",
    "RobotCollisionConfig",
    "RRTConnectConfig",
    "RRTConnectPlannerConfig",
    "RobotConfig",
    "SceneConfig",
    "from_dict",
    "load_config",
    "load_yaml",
    "to_data",
]
