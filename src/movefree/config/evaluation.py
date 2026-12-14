"""Configuration schema of the benchmark (``configs/evaluation/*.yaml``).

A benchmark run measures one method on one set of scenes: the scenes of a
scene config with a range of scene seeds, one query per scene. Every method is
measured on the same sets with the same configs, so their runs can be compared
(docs/SPEC.md, "Evaluation protocol").

An evaluation config may also name planner settings and trained models. A run
then measures one setting, with one model for a learned method, in place of
the method and planner of the config (``scripts/evaluate.py --setting
--model``), so that one config holds a grid of settings on one scene set.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

METHODS = ("rrt_connect", "il", "il_hybrid")
"""The methods that can be measured: RRT-Connect, MoveFree-IL and MoveFree-IL-Hybrid."""

LEARNED_METHODS = ("il", "il_hybrid")
"""The methods that plan with a trained model."""

# The names of the methods for readers (docs/decisions/0002-compared-methods.md); the
# learned methods are named with the kind of their model. The keys above stay in code,
# configs and runs.
_DISPLAY_NAMES = {
    "rrt_connect": "RRT-Connect (baseline)",
    "il": "MoveFree-IL",
    "il_hybrid": "MoveFree-IL-Hybrid",
}
_MODEL_KINDS = ("mse", "cvae")


def display_name(method: str, model_kind: str | None = None) -> str:
    """The name of a method in the final report, its tables and figures, and the README.

    Args:
        method: The method, one of ``METHODS``.
        model_kind: The kind of the model of a learned method, ``mse`` or
            ``cvae``; ``None`` for RRT-Connect.

    Returns:
        For example ``RRT-Connect (baseline)``, ``MoveFree-IL (MSE)``,
        ``MoveFree-IL (CVAE)`` or ``MoveFree-IL-Hybrid (CVAE)``.

    Raises:
        ValueError: If the method is unknown, or a learned method is named
            without the kind of its model, or RRT-Connect with one.
    """
    if method not in _DISPLAY_NAMES:
        raise ValueError(f"method: expected one of {list(METHODS)}, got {method!r}")
    if method not in LEARNED_METHODS:
        if model_kind is not None:
            raise ValueError(f"{method} has no model, got the model kind {model_kind!r}")
        return _DISPLAY_NAMES[method]
    if model_kind not in _MODEL_KINDS:
        raise ValueError(f"model_kind: expected one of {list(_MODEL_KINDS)}, got {model_kind!r}")
    return f"{_DISPLAY_NAMES[method]} ({model_kind.upper()})"


_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")


@dataclass(frozen=True)
class PlannerSetting:
    """A method with its planner config and the values of it that a run changes.

    Attributes:
        name: Name of the setting: lowercase letters, digits and underscores.
        method: The method, one of ``METHODS``.
        planner: Config of the planner of the method, relative to ``configs/``.
        candidates: N of a learned method in place of that of its planner
            config; ``None`` keeps it.
        repair_budget: Repair budget of MoveFree-IL-Hybrid in place of that of its
            planner config [s]; ``None`` keeps it.
        planner_seed: Seed of every query in place of that of the evaluation
            config; ``None`` keeps it. It lets one config hold several
            planner seeds of a method.
    """

    name: str
    method: str
    planner: Path
    candidates: int | None = None
    repair_budget: float | None = None
    planner_seed: int | None = None

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(
                f"a setting name must consist of lowercase letters, digits and underscores, "
                f"got {self.name!r}"
            )
        _require_method(self.method)
        if self.candidates is not None and self.method not in LEARNED_METHODS:
            raise ValueError(f"setting {self.name}: only a learned method has candidates")
        if self.candidates is not None and self.candidates < 1:
            raise ValueError(f"setting {self.name}: candidates must be at least 1")
        if self.repair_budget is not None:
            if self.method != "il_hybrid":
                raise ValueError(
                    f"setting {self.name}: only MoveFree-IL-Hybrid has a repair budget"
                )
            if not (math.isfinite(self.repair_budget) and self.repair_budget > 0.0):
                raise ValueError(f"setting {self.name}: repair_budget must be positive")
        if self.planner_seed is not None and self.planner_seed < 0:
            raise ValueError(f"setting {self.name}: planner_seed must not be negative")


@dataclass(frozen=True)
class TrainedModel:
    """A trained model that a learned method can be measured with.

    Attributes:
        name: Name of the model: lowercase letters, digits and underscores.
        training_run: Folder of the finished run of ``scripts/train.py``,
            relative to the repository root, in place of that of the planner
            config.
    """

    name: str
    training_run: Path

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError(
                f"a model name must consist of lowercase letters, digits and underscores, "
                f"got {self.name!r}"
            )


def _require_method(method: str) -> None:
    if method not in METHODS:
        allowed = ", ".join(repr(known) for known in METHODS)
        raise ValueError(f"method: expected one of {allowed}, got {method!r}")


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
        settings: Planner settings that a run can measure in place of
            ``method`` and ``planner``, and of ``planner_seed`` where a
            setting names one; none by default.
        models: Trained models that a run of a learned method can use in
            place of the training run of its planner config; none by default.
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
    settings: tuple[PlannerSetting, ...] = ()
    models: tuple[TrainedModel, ...] = ()

    def __post_init__(self) -> None:
        _require_method(self.method)
        for kind, names in (
            ("setting", [setting.name for setting in self.settings]),
            ("model", [model.name for model in self.models]),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"every {kind} must have a name of its own, got {names}")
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

    def setting(self, name: str) -> PlannerSetting:
        """The planner setting of a name.

        Raises:
            ValueError: If the config has no setting of that name.
        """
        for setting in self.settings:
            if setting.name == name:
                return setting
        known = ", ".join(setting.name for setting in self.settings) or "none"
        raise ValueError(f"no planner setting {name!r} in the evaluation config (it has {known})")

    def model(self, name: str) -> TrainedModel:
        """The trained model of a name.

        Raises:
            ValueError: If the config has no model of that name.
        """
        for model in self.models:
            if model.name == name:
                return model
        known = ", ".join(model.name for model in self.models) or "none"
        raise ValueError(f"no model {name!r} in the evaluation config (it has {known})")

    @property
    def scene_seeds(self) -> range:
        """The scene seeds of the set."""
        return range(self.first_scene_seed, self.first_scene_seed + self.scene_count)
