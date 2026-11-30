"""Configuration schema of the shared collision checker (``configs/collision/*.yaml``).

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CollisionConfig:
    """Parameters of the collision checker.

    Attributes:
        max_joint_step: Largest change of any joint between two checked
            configurations of a segment [rad].
        safety_margin: Smallest allowed distance between two checked geoms [m].
            A configuration is free only if every checked pair is at least
            this far apart; 0 allows touching but no penetration.
        clearance_cutoff: Distance beyond which clearance is not measured [m].
            Reported clearances are capped at this value.
    """

    max_joint_step: float
    safety_margin: float
    clearance_cutoff: float

    def __post_init__(self) -> None:
        values = (self.max_joint_step, self.safety_margin, self.clearance_cutoff)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"all values must be finite, got {values}")
        if self.max_joint_step <= 0.0:
            raise ValueError(f"max_joint_step must be positive, got {self.max_joint_step}")
        if self.safety_margin < 0.0:
            raise ValueError(f"safety_margin must not be negative, got {self.safety_margin}")
        if self.clearance_cutoff <= self.safety_margin:
            raise ValueError(
                f"clearance_cutoff ({self.clearance_cutoff}) must be larger than "
                f"safety_margin ({self.safety_margin})"
            )
