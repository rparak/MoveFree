"""Random scene generator and scene encoding with 3 obstacle slots and a mask."""

from movefree.scenes.encoding import (
    SLOT_EXTENTS,
    SLOT_FLAG,
    SLOT_GEOMETRY,
    SLOT_POSITION,
    SLOT_SIZE,
    SLOT_YAW,
    canonical_yaw,
    decode_scene,
    encode_scene,
    encoding_size,
    sort_obstacles,
)
from movefree.scenes.generator import (
    SceneConstructionError,
    SceneGenerationError,
    SceneGenerator,
)
from movefree.scenes.model import (
    FLOOR_GEOM_NAME,
    OBSTACLE_GEOM_PREFIX,
    build_scene_model,
    build_scene_spec,
    obstacle_geom_name,
)
from movefree.scenes.scene import Obstacle, ObstaclePlacement, Scene, SceneRejections

__all__ = [
    "FLOOR_GEOM_NAME",
    "OBSTACLE_GEOM_PREFIX",
    "SLOT_EXTENTS",
    "SLOT_FLAG",
    "SLOT_GEOMETRY",
    "SLOT_POSITION",
    "SLOT_SIZE",
    "SLOT_YAW",
    "Obstacle",
    "ObstaclePlacement",
    "Scene",
    "SceneConstructionError",
    "SceneGenerationError",
    "SceneGenerator",
    "SceneRejections",
    "build_scene_model",
    "build_scene_spec",
    "canonical_yaw",
    "decode_scene",
    "encode_scene",
    "encoding_size",
    "obstacle_geom_name",
    "sort_obstacles",
]
