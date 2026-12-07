"""Configuration schema of the benchmark (``configs/evaluation/*.yaml``).

A benchmark run measures one method on one set of scenes: the scenes of a
scene config with a range of scene seeds, one query per scene. Every method is
measured on the same sets with the same configs, so their runs can be compared
(docs/PROJECT.md, "Evaluation").

Units: angles in radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

METHODS = ("rrt_connect",)
"""The methods that can be measured; IL and IL-Hybrid join when they exist."""


@dataclass(frozen=True)
class EvaluationConfig:
    """What a benchmark run measures.

    Attributes:
        method: The method that is measured.
        robot: Robot config, as a path relative to ``configs/``.
        scenes: Scene config of the scene set, relative to ``configs/``.
        collision: Collision checker config of the evaluation, relative to
            ``configs/``. The checker that decides whether a path counts as
            collision-free uses it, and the planner plans with it.
        planner: Config of the planner of the method, relative to
            ``configs/``; its time limit is the time limit of every query.
        postprocessing: Post-processing config, relative to ``configs/``.
        first_scene_seed: Seed of the first scene of the set.
        scene_count: Number of scenes; their seeds follow one another.
        planner_seed: Seed of every query.
        warmup_queries: Number of queries at the start of the run whose times
            are left out of the timing statistics. Their outcomes count.
        goal_tolerance: Largest difference of any joint between the end of a
            path and the goal configuration at which the goal counts as
            reached [rad].
        trajectory_check_time_step: Time between two samples in time at
            which the evaluation checks a timed trajectory against the limits
            of the robot and, for information, measures its clearance [s].
            Its own value, apart from the step at which the post-processing
            checked the limits, so that the evaluation looks at other samples.
            Collisions are judged at samples of the spline of the trajectory.
    """

    method: str
    robot: Path
    scenes: Path
    collision: Path
    planner: Path
    postprocessing: Path
    first_scene_seed: int
    scene_count: int
    planner_seed: int
    warmup_queries: int
    goal_tolerance: float
    trajectory_check_time_step: float

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            allowed = ", ".join(repr(method) for method in METHODS)
            raise ValueError(f"method: expected one of {allowed}, got {self.method!r}")
        if not (
            math.isfinite(self.trajectory_check_time_step) and self.trajectory_check_time_step > 0.0
        ):
            raise ValueError(
                "trajectory_check_time_step must be positive and finite, "
                f"got {self.trajectory_check_time_step}"
            )
        if self.first_scene_seed < 0 or self.planner_seed < 0:
            raise ValueError(
                "first_scene_seed and planner_seed must not be negative, got "
                f"{self.first_scene_seed} and {self.planner_seed}"
            )
        if self.scene_count < 1:
            raise ValueError(f"scene_count must be at least 1, got {self.scene_count}")
        if self.warmup_queries < 0:
            raise ValueError(f"warmup_queries must not be negative, got {self.warmup_queries}")
        if not (math.isfinite(self.goal_tolerance) and self.goal_tolerance >= 0.0):
            raise ValueError(
                f"goal_tolerance must be finite and not negative, got {self.goal_tolerance}"
            )

    @property
    def scene_seeds(self) -> range:
        """The scene seeds of the set."""
        return range(self.first_scene_seed, self.first_scene_seed + self.scene_count)
