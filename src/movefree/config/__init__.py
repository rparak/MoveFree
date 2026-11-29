"""YAML configuration loaded into typed dataclasses with strict validation."""

from movefree.config.loader import ConfigError, from_dict, load_config, load_yaml
from movefree.config.robot import JointConfig, ModelSourceConfig, RobotConfig

__all__ = [
    "ConfigError",
    "JointConfig",
    "ModelSourceConfig",
    "RobotConfig",
    "from_dict",
    "load_config",
    "load_yaml",
]
